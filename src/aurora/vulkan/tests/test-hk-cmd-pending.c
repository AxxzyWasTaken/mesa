/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "util/u_atomic.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool fail_allocations;
static unsigned allocation_attempts;

static void *VKAPI_CALL
test_alloc(void *user_data, size_t size, size_t alignment,
           VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   allocation_attempts++;
   return fail_allocations ? NULL : malloc(size);
}

static void *VKAPI_CALL
test_realloc(void *user_data, void *original, size_t size, size_t alignment,
             VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   allocation_attempts++;
   return fail_allocations ? NULL : realloc(original, size);
}

static void VKAPI_CALL
test_free(void *user_data, void *memory)
{
   (void)user_data;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_alloc,
   .pfnReallocation = test_realloc,
   .pfnFree = test_free,
};

static void
init_test_device(struct hk_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.fd = -1;
   dev->vk.alloc = test_allocator;
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   hk_cmd_pending_init(dev);
}

static void
init_test_pool(struct hk_cmd_pool *pool, struct hk_device *dev)
{
   memset(pool, 0, sizeof(*pool));
   pool->vk.base.device = &dev->vk;
   pool->vk.alloc = test_allocator;
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&pool->free_bos[t]);
      for (unsigned bucket = 0; bucket < HK_CMD_SPAN_BUCKET_COUNT; ++bucket)
         list_inithead(&pool->free_spans[t][bucket]);
   }
   for (unsigned b = 0; b < HK_CMD_LARGE_BUCKETS; ++b)
      list_inithead(&pool->free_large_bos[b]);
}

static void
init_test_cmd(struct hk_cmd_buffer *cmd, struct hk_cmd_pool *pool)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.pool = &pool->vk;
   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->uploader.root.bos);
   list_inithead(&cmd->vdm_allocations);
   util_dynarray_init(&cmd->large_bos, NULL);
   util_dynarray_init(&cmd->pool_large_bos, NULL);
}

static void
test_healthy_reuse(void)
{
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   init_test_device(&dev, AGX_CHIP_G17S);
   init_test_pool(&pool, &dev);
   init_test_cmd(&cmd, &pool);

   struct agx_bo backing = { .refcnt = 2 };
   struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->bo = &backing;
   list_addtail(&bo->link, &cmd.uploader.main.bos);

   /* An idle reap must also work while the current thread owns the lock. */
   simple_mtx_lock(&dev.cmd_pending_lock);
   hk_cmd_pending_reap(&dev);
   simple_mtx_unlock(&dev.cmd_pending_lock);

   hk_cmd_pending_retain_lost(&dev, &cmd);
   assert(list_is_empty(&dev.cmd_lost_bos));
   hk_cmd_pool_free_bo_list(&pool, HK_CMD_BO_MAIN, &cmd.uploader.main.bos);
   assert(pool.num_free_bos[HK_CMD_BO_MAIN] == 1);
   struct hk_cmd_bo *reused = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_MAIN, &reused) == VK_SUCCESS);
   assert(reused == bo);
   free(bo);
   simple_mtx_destroy(&dev.cmd_pending_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

static void
test_retained_set_growth(void)
{
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   init_test_device(&dev, AGX_CHIP_G17S);
   init_test_pool(&pool, &dev);
   init_test_cmd(&cmd, &pool);

   /* Fill the initial 256-slot table to its insertion threshold. */
   const unsigned count = 128;
   struct agx_bo *bos = calloc(count + 1, sizeof(*bos));
   assert(bos);
   for (unsigned i = 0; i <= count; ++i)
      bos[i].refcnt = 1;
   for (unsigned i = 0; i < count; ++i)
      hk_cmd_buffer_retain_bo(&cmd, &bos[i]);
   assert(cmd.retained_set_count == count);
   assert(cmd.retained_set_capacity == 2 * count);

   /* Force a lookup independent of pointer alignment and cache collisions. */
   memset(cmd.recent_retained_bos, 0, sizeof(cmd.recent_retained_bos));
   for (unsigned i = 0; i < count; ++i)
      hk_cmd_buffer_retain_bo(&cmd, &bos[i]);
   assert(cmd.retained_set_capacity == 2 * count);
   assert(cmd.retained_set_count == count);
   assert(util_dynarray_num_elements(&cmd.large_bos, struct agx_bo *) == count);

   /* Only a new BO grows the set. Probe every entry again, including the
    * one inserted after rehashing, without help from the recent cache. */
   hk_cmd_buffer_retain_bo(&cmd, &bos[count]);
   assert(cmd.retained_set_capacity == 4 * count);
   memset(cmd.recent_retained_bos, 0, sizeof(cmd.recent_retained_bos));
   for (unsigned i = 0; i <= count; ++i) {
      hk_cmd_buffer_retain_bo(&cmd, &bos[i]);
      assert(p_atomic_read(&bos[i].refcnt) == 2);
   }
   assert(cmd.retained_set_count == count + 1);
   assert(util_dynarray_num_elements(&cmd.large_bos, struct agx_bo *) ==
          count + 1);

   hk_cmd_buffer_release_bos(&cmd, &dev.dev);
   for (unsigned i = 0; i <= count; ++i)
      assert(p_atomic_read(&bos[i].refcnt) == 1);
   util_dynarray_fini(&cmd.large_bos);
   free(cmd.retained_set);
   free(bos);
   hk_cmd_pending_finish(&dev);
   simple_mtx_destroy(&dev.cmd_pending_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

static void
test_lost_quarantine(enum agx_chip chip, bool vm_status_loss)
{
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd, shared;
   init_test_device(&dev, chip);
   init_test_pool(&pool, &dev);
   init_test_cmd(&cmd, &pool);
   init_test_cmd(&shared, &pool);

   int32_t vm_error = -EIO;
   if (vm_status_loss)
      dev.vm_status_mirror.word = &vm_error;
   else
      p_atomic_set(&dev.vk._lost.lost, 1);

   struct agx_bo backing = { .refcnt = 2 };
   struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->bo = &backing;
   list_addtail(&bo->link, &cmd.uploader.main.bos);

   struct hk_vdm_allocation vdm = {0}, ioto = {0};
   list_addtail(&vdm.link, &cmd.vdm_allocations);
   cmd.ioto.span = &ioto;

   struct agx_bo large = { .refcnt = 3 };
   struct agx_bo *large_ptr = &large;
   util_dynarray_append(&cmd.large_bos, large_ptr);
   util_dynarray_append(&shared.large_bos, large_ptr);
   struct agx_bo owned = { .refcnt = 2 };
   struct agx_bo *owned_ptr = &owned;
   util_dynarray_append(&cmd.pool_large_bos, owned_ptr);

   allocation_attempts = 0;
   fail_allocations = true;
   hk_cmd_pending_retain_lost(&dev, &cmd);
   hk_cmd_pending_retain_lost(&dev, &shared);
   fail_allocations = false;
   assert(allocation_attempts == 0);

   assert(list_is_empty(&cmd.uploader.main.bos));
   assert(list_first_entry(&dev.cmd_lost_bos, struct hk_cmd_bo, link) == bo);
   hk_cmd_pool_free_bo_list(&pool, HK_CMD_BO_MAIN, &cmd.uploader.main.bos);
   assert(pool.num_free_bos[HK_CMD_BO_MAIN] == 0);
   assert(list_is_empty(&cmd.vdm_allocations));
   assert(cmd.ioto.span == NULL);
   assert(list_first_entry(&dev.cmd_lost_spans, struct hk_vdm_allocation,
                           link) == &vdm);
   assert(list_last_entry(&dev.cmd_lost_spans, struct hk_vdm_allocation,
                          link) == &ioto);

   assert(p_atomic_read(&large.refcnt) == 4);
   /* The pool allocation moves with the recording's own reference. */
   assert(cmd.pool_large_bos.size == 0);
   assert(p_atomic_read(&owned.refcnt) == 2);
   assert(list_first_entry(&dev.cmd_lost_large_bos, struct agx_bo,
                           lru_link) == &owned);
   assert(list_last_entry(&dev.cmd_lost_large_bos, struct agx_bo,
                          lru_link) == &large);
   hk_cmd_buffer_release_bos(&cmd, &dev.dev);
   hk_cmd_buffer_release_bos(&shared, &dev.dev);
   assert(p_atomic_read(&large.refcnt) == 2);
   util_dynarray_fini(&cmd.large_bos);
   util_dynarray_fini(&shared.large_bos);

   /* Stack-only test spans do not have backing slabs to release. */
   list_del(&vdm.link);
   list_del(&ioto.link);
   hk_cmd_pending_finish(&dev);
   assert(list_is_empty(&dev.cmd_lost_bos));
   assert(list_is_empty(&dev.cmd_lost_large_bos));
   assert(!list_is_linked(&large.lru_link));
   assert(p_atomic_read(&backing.refcnt) == 1);
   assert(backing.flags & AGX_BO_NO_CACHE);
   assert(p_atomic_read(&large.refcnt) == 1);
   assert(large.flags & AGX_BO_NO_CACHE);
   assert(p_atomic_read(&owned.refcnt) == 1);
   assert(owned.flags & AGX_BO_NO_CACHE);
   util_dynarray_fini(&cmd.pool_large_bos);

   simple_mtx_destroy(&dev.cmd_pending_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

static void
test_lost_post_loss_recording_recycled(bool vm_status_loss)
{
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   init_test_device(&dev, AGX_CHIP_G17S);
   init_test_pool(&pool, &dev);
   init_test_cmd(&cmd, &pool);

   int32_t vm_error = -EIO;
   if (vm_status_loss)
      dev.vm_status_mirror.word = &vm_error;
   else
      p_atomic_set(&dev.vk._lost.lost, 1);

   cmd.recorded_while_lost = true;

   struct agx_bo backing = { .refcnt = 2 };
   struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->bo = &backing;
   list_addtail(&bo->link, &cmd.uploader.main.bos);

   struct hk_vdm_allocation vdm = {0}, ioto = {0};
   list_addtail(&vdm.link, &cmd.vdm_allocations);
   cmd.ioto.span = &ioto;

   struct agx_bo large = { .refcnt = 2 };
   struct agx_bo *large_ptr = &large;
   util_dynarray_append(&cmd.large_bos, large_ptr);

   hk_cmd_pending_retain_lost(&dev, &cmd);

   assert(list_is_empty(&dev.cmd_lost_bos));
   assert(list_is_empty(&dev.cmd_lost_spans));
   assert(list_is_empty(&dev.cmd_lost_large_bos));
   assert(!list_is_empty(&cmd.uploader.main.bos));
   assert(!list_is_empty(&cmd.vdm_allocations));
   assert(cmd.ioto.span == &ioto);
   assert(p_atomic_read(&large.refcnt) == 2);

   hk_cmd_pool_free_bo_list(&pool, HK_CMD_BO_MAIN, &cmd.uploader.main.bos);
   assert(pool.num_free_bos[HK_CMD_BO_MAIN] == 1);
   struct hk_cmd_bo *reused = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_MAIN, &reused) == VK_SUCCESS);
   assert(reused == bo);

   list_del(&vdm.link);
   cmd.ioto.span = NULL;
   hk_cmd_buffer_release_bos(&cmd, &dev.dev);
   assert(p_atomic_read(&large.refcnt) == 1);
   util_dynarray_fini(&cmd.large_bos);
   free(bo);
   hk_cmd_pending_finish(&dev);
   simple_mtx_destroy(&dev.cmd_pending_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

static void
test_vm_status_mirror_fast_reap(void)
{
   /* Case 1: clean vm_status_mirror + reached signalled_value reaps a
    * single-chunk pending submit with zero DRM ioctls (fd == -1). */
   {
      struct hk_device dev;
      struct hk_queue queue;
      init_test_device(&dev, AGX_CHIP_G17S);
      memset(&queue, 0, sizeof(queue));
      list_inithead(&queue.cmd_pending);

      int32_t vm_ok = 0;
      dev.vm_status_mirror.word = &vm_ok;
      struct drm_aurora_vm_status_page status = {.deferred_ok = 1};
      struct agx_aurora_v2_state aurora = {.vm_status = &status};
      dev.dev.aurora_v2 = &aurora;
      dev.cmd_syncobjs[0] = 0xdead;
      dev.cmd_syncobj_count = 1;

      struct agx_bo extra = { .refcnt = 2 };
      struct agx_bo *extras[1] = { &extra };
      struct hk_cmd_pending *p = NULL;
      assert(hk_cmd_pending_begin(&dev, 1, extras, 1, &queue, NULL, NULL,
                                  false, &p) == VK_SUCCESS);
      assert(p != NULL);
      assert(hk_cmd_pending_signal(p) == 0xdead);
      queue.drm.timeline_value = 5;
      hk_cmd_pending_end(&dev, p, &queue, VK_SUCCESS);
      assert(p_atomic_read(&dev.cmd_pending_active) == 1);
      assert(p_atomic_read(&extra.refcnt) == 3);

      hk_queue_note_signalled(&queue, 5);
      hk_cmd_pending_reap(&dev);

      assert(list_is_empty(&queue.cmd_pending));
      assert(p_atomic_read(&dev.cmd_pending_active) == 0);
      assert(list_is_empty(&dev.cmd_pending_failed));
      assert(dev.cmd_syncobj_count == 1 && dev.cmd_syncobjs[0] == 0xdead);
      assert(p_atomic_read(&extra.refcnt) == 2);
      assert(!(extra.flags & AGX_BO_NO_CACHE));

      dev.cmd_syncobj_count = 0;
      hk_cmd_pending_finish(&dev);
      simple_mtx_destroy(&dev.cmd_pending_lock);
      simple_mtx_destroy(&dev.dev.bo_map_lock);
   }

   /* Case 2: cached timeline point reaps without touching drmSyncobjQuery. */
   {
      struct hk_device dev;
      struct hk_queue queue;
      init_test_device(&dev, AGX_CHIP_G17S);
      memset(&queue, 0, sizeof(queue));
      list_inithead(&queue.cmd_pending);

      int32_t vm_ok = 0;
      dev.vm_status_mirror.word = &vm_ok;
      dev.cmd_syncobjs[0] = 0xbeef;
      dev.cmd_syncobj_count = 1;

      struct agx_bo extra = { .refcnt = 2 };
      struct agx_bo *extras[1] = { &extra };
      struct hk_cmd_pending *p = NULL;
      assert(hk_cmd_pending_begin(&dev, 1, extras, 1, &queue, NULL, NULL,
                                  false, &p) == VK_SUCCESS);
      assert(hk_cmd_pending_signal(p) == 0xbeef);
      queue.drm.timeline_value = 7;
      hk_cmd_pending_end(&dev, p, &queue, VK_SUCCESS);

      bool cached_valid = true;
      uint64_t cached_done = 7;
      hk_cmd_pending_reap_cached(&dev, &queue, &cached_valid, &cached_done);

      assert(list_is_empty(&queue.cmd_pending));
      assert(p_atomic_read(&dev.cmd_pending_active) == 0);
      assert(dev.cmd_syncobj_count == 1 && dev.cmd_syncobjs[0] == 0xbeef);
      assert(p_atomic_read(&extra.refcnt) == 2);

      dev.cmd_syncobj_count = 0;
      hk_cmd_pending_finish(&dev);
      simple_mtx_destroy(&dev.cmd_pending_lock);
      simple_mtx_destroy(&dev.dev.bo_map_lock);
   }

   /* A VM error, device loss, multiple chunks, async submission or Aurora
    * cancellation each require polling. An invalid fd cannot prove success. */
   for (unsigned mode = 0; mode < 5; ++mode) {
      struct hk_device dev;
      struct hk_queue queue;
      init_test_device(&dev, AGX_CHIP_G17S);
      memset(&queue, 0, sizeof(queue));
      list_inithead(&queue.cmd_pending);

      int32_t vm_word = (mode == 0) ? -EIO : 0;
      dev.vm_status_mirror.word = &vm_word;
      if (mode == 1)
         p_atomic_set(&dev.vk._lost.lost, 1);
      if (mode == 3)
         queue.drm.async_submit = true;

      struct drm_aurora_vm_status_page status = {0};
      struct agx_aurora_v2_state aurora = {.vm_status = &status};
      if (mode == 4)
         dev.dev.aurora_v2 = &aurora;

      const unsigned chunks = (mode == 2) ? 2 : 1;
      for (unsigned i = 0; i < chunks; ++i)
         dev.cmd_syncobjs[i] = 0x100 + i;
      dev.cmd_syncobj_count = chunks;

      struct agx_bo extra = { .refcnt = 2 };
      struct agx_bo *extras[1] = { &extra };
      struct hk_cmd_pending *p = NULL;
      assert(hk_cmd_pending_begin(&dev, chunks, extras, 1, &queue, NULL, NULL,
                                  false, &p) == VK_SUCCESS);
      for (unsigned i = 0; i < chunks; ++i)
         (void)hk_cmd_pending_signal(p);
      queue.drm.timeline_value = 9;
      hk_cmd_pending_end(&dev, p, &queue, VK_SUCCESS);

      hk_queue_note_signalled(&queue, 9);
      hk_cmd_pending_reap(&dev);

      assert(!list_is_empty(&queue.cmd_pending));
      assert(p_atomic_read(&dev.cmd_pending_active) == 1);
      assert(p_atomic_read(&extra.refcnt) == 3);

      hk_cmd_pending_finish_queue(&dev, &queue);
      hk_cmd_pending_finish(&dev);
      assert(p_atomic_read(&extra.refcnt) == 2);
      assert(extra.flags & AGX_BO_NO_CACHE);
      simple_mtx_destroy(&dev.cmd_pending_lock);
      simple_mtx_destroy(&dev.dev.bo_map_lock);
   }

   /* Case 4: submit-path reap skips drmSyncobjQuery when signalled_value
    * already covers oldest->point, reaping oldest while leaving newer entries
    * queued and keeping cached_valid false. */
   {
      struct hk_device dev;
      struct hk_queue queue;
      init_test_device(&dev, AGX_CHIP_G17S);
      memset(&queue, 0, sizeof(queue));
      list_inithead(&queue.cmd_pending);

      int32_t vm_ok = 0;
      dev.vm_status_mirror.word = &vm_ok;
      dev.cmd_syncobjs[0] = 0x1111;
      dev.cmd_syncobjs[1] = 0x2222;
      dev.cmd_syncobj_count = 2;

      struct agx_bo extra1 = { .refcnt = 2 };
      struct agx_bo extra2 = { .refcnt = 2 };
      struct agx_bo *extras1[1] = { &extra1 };
      struct agx_bo *extras2[1] = { &extra2 };
      struct hk_cmd_pending *p1 = NULL, *p2 = NULL;

      assert(hk_cmd_pending_begin(&dev, 1, extras1, 1, &queue, NULL, NULL,
                                  true, &p1) == VK_SUCCESS);
      assert(hk_cmd_pending_signal(p1) == 0x2222);
      queue.drm.timeline_value = 5;
      hk_cmd_pending_end(&dev, p1, &queue, VK_SUCCESS);

      assert(hk_cmd_pending_begin(&dev, 1, extras2, 1, &queue, NULL, NULL,
                                  true, &p2) == VK_SUCCESS);
      assert(hk_cmd_pending_signal(p2) == 0x1111);
      queue.drm.timeline_value = 10;
      hk_cmd_pending_end(&dev, p2, &queue, VK_SUCCESS);

      hk_queue_note_signalled(&queue, 5);
      bool cached_valid = false;
      uint64_t cached_done = 0;
      hk_cmd_pending_reap_cached(&dev, &queue, &cached_valid, &cached_done);

      assert(!cached_valid);
      assert(p_atomic_read(&extra1.refcnt) == 2);
      assert(p_atomic_read(&extra2.refcnt) == 3);
      assert(dev.cmd_syncobj_count == 1 && dev.cmd_syncobjs[0] == 0x2222);
      assert(list_is_singular(&queue.cmd_pending));

      hk_queue_note_signalled(&queue, 10);
      hk_cmd_pending_reap_cached(&dev, &queue, &cached_valid, &cached_done);
      assert(list_is_empty(&queue.cmd_pending));
      assert(p_atomic_read(&dev.cmd_pending_active) == 0);
      assert(p_atomic_read(&extra2.refcnt) == 2);
      assert(dev.cmd_syncobj_count == 2);

      dev.cmd_syncobj_count = 0;
      hk_cmd_pending_finish(&dev);
      simple_mtx_destroy(&dev.cmd_pending_lock);
      simple_mtx_destroy(&dev.dev.bo_map_lock);
   }
}

/* Large pool allocations come back to their pool on reset and are handed
 * out again to a request of 1x-2x their size with the same flags. */
static void
test_large_bo_recycle(void)
{
   struct hk_device dev;
   struct hk_cmd_pool pool, other;
   struct hk_cmd_buffer cmd;
   init_test_device(&dev, AGX_CHIP_G17S);
   hk_device_init_cmd_bos(&dev);
   init_test_pool(&pool, &dev);
   init_test_pool(&other, &dev);
   init_test_cmd(&cmd, &pool);

   p_atomic_uint64_t live = { .value = 1 << 20 };
   dev.dev.live_bo_size_counter = &live;

   /* One reference for the recording, one held by the test. */
   struct agx_bo a = { .refcnt = 2, .size = 1 << 20, .live_counted = true };
   struct agx_bo b = { .refcnt = 2, .size = 3 << 20 };
   struct agx_bo *ptr = &a;
   util_dynarray_append(&cmd.pool_large_bos, ptr);

   /* Healthy device: nothing is quarantined. */
   hk_cmd_pending_retain_lost(&dev, &cmd);
   assert(list_is_empty(&dev.cmd_lost_large_bos));
   hk_cmd_pool_free_large_bos(&pool, &cmd.pool_large_bos);
   assert(cmd.pool_large_bos.size == 0);
   assert(p_atomic_read(&a.refcnt) == 2);
   /* Idle pool memory is not live driver memory, as in agx_bo_cache. */
   assert(!a.live_counted && p_atomic_read(&live.value) == 0);

   assert(!hk_cmd_pool_take_large_bo(&pool, 1 << 20, AGX_BO_WRITEBACK));
   assert(!hk_cmd_pool_take_large_bo(&pool, (1 << 19) - 16384, 0));
   assert(!hk_cmd_pool_take_large_bo(&pool, (1 << 20) + 16384, 0));
   assert(!hk_cmd_pool_take_large_bo(&other, 1 << 20, 0));
   assert(hk_cmd_pool_take_large_bo(&pool, 600 << 10, 0) == &a);
   assert(a.live_counted && p_atomic_read(&live.value) == 1 << 20);
   assert(!hk_cmd_pool_take_large_bo(&pool, 600 << 10, 0));

   /* A BO idle for more than the stale window goes when any pool returns
    * large BOs; the fresh one stays. */
   util_dynarray_append(&cmd.pool_large_bos, ptr);
   hk_cmd_pool_free_large_bos(&pool, &cmd.pool_large_bos);
   a.last_used -= 3;
   ptr = &b;
   util_dynarray_append(&cmd.pool_large_bos, ptr);
   hk_cmd_pool_free_large_bos(&other, &cmd.pool_large_bos);
   assert(p_atomic_read(&a.refcnt) == 1);
   assert(!list_is_linked(&a.bucket_link) && !list_is_linked(&a.lru_link));
   assert(!hk_cmd_pool_take_large_bo(&pool, 1 << 20, 0));
   assert(list_is_singular(&dev.cmd_bos.large_lru));

   /* Allocation failure releases every pool's idle BOs. */
   assert(hk_device_evict_cmd_large_bos(&dev));
   assert(p_atomic_read(&b.refcnt) == 1);
   assert(list_is_empty(&dev.cmd_bos.large_lru));
   assert(!hk_device_evict_cmd_large_bos(&dev));

   /* Virtio keeps returning them to agx_bo_cache. */
   dev.dev.is_virtio = true;
   ptr = &a;
   p_atomic_set(&a.refcnt, 2);
   util_dynarray_append(&cmd.pool_large_bos, ptr);
   hk_cmd_pool_free_large_bos(&pool, &cmd.pool_large_bos);
   assert(p_atomic_read(&a.refcnt) == 1);
   assert(list_is_empty(&dev.cmd_bos.large_lru));

   util_dynarray_fini(&cmd.pool_large_bos);
   util_dynarray_fini(&cmd.large_bos);
   hk_cmd_pending_finish(&dev);
   simple_mtx_destroy(&dev.cmd_pending_lock);
   hk_device_finish_cmd_bos(&dev);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

int
main(void)
{
   test_healthy_reuse();
   test_retained_set_growth();
   test_lost_quarantine(AGX_CHIP_G17S, false);
   test_lost_quarantine(AGX_CHIP_G16G, true);
   test_lost_post_loss_recording_recycled(false);
   test_lost_post_loss_recording_recycled(true);
   test_vm_status_mirror_fast_reap();
   test_large_bo_recycle();
   puts("hk_cmd_pending: ok");
   return 0;
}
