/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for exact single-VA binding-only sparse-buffer VA-alias tracking
 * (hk_sparse_alias.{h,c}), RO-shadow bind elision, and concurrency/lifetime
 * edge cases.
 */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sparse_alias.h"
#include "vk_alloc.h"
#include "../hk_queue.c"

static bool g_fail_next_bind;
static unsigned g_bind_calls;
static unsigned g_last_bind_op_count;
static uint64_t g_last_bind_addrs[8];
static struct drm_asahi_gem_bind_op g_last_bind_ops[8];
static pthread_barrier_t *g_bind_enter_barrier;
static pthread_barrier_t *g_bind_exit_barrier;
static unsigned g_bo_freed_count;

void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   int refcnt = p_atomic_dec_return(&bo->refcnt);
   assert(refcnt >= 0);
   if (refcnt == 0) {
      p_atomic_inc(&g_bo_freed_count);
      /* Poison and free heap-allocated test BOs so any subsequent dereference
       * (e.g. a stale e->bo pointer in sa->bo_table) is caught immediately. */
      memset(bo, 0xdd, sizeof(*bo));
      free(bo);
   }
}

static int
stub_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             unsigned count)
{
   (void)dev;
   if (g_bind_enter_barrier)
      pthread_barrier_wait(g_bind_enter_barrier);
   g_bind_calls++;
   g_last_bind_op_count = count;
   for (unsigned i = 0; i < count && i < 8; ++i) {
      g_last_bind_addrs[i] = ops[i].addr;
      g_last_bind_ops[i] = ops[i];
   }
   if (g_bind_exit_barrier)
      pthread_barrier_wait(g_bind_exit_barrier);
   if (g_fail_next_bind) {
      g_fail_next_bind = false;
      errno = ENOMEM;
      return -1;
   }
   return 0;
}

__typeof__(__vk_errorf) __wrap___vk_errorf;
VkResult
__wrap___vk_errorf(const void *object, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return result;
}

static struct hk_device *
make_test_device(struct agx_bo *fill, struct agx_bo *zero)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev != NULL);
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   dev->dev.sparse_ro_offset = UINT64_C(1) << 39;
   dev->sparse_fill = fill;
   dev->dev.zero_bo = zero;
   dev->dev.ops.bo_bind = stub_bo_bind;
   dev->host_alias.dynamic = true;
   dev->host_alias.flush_word = 0x6000157cu;
   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   hk_sparse_alias_init(&dev->sparse_alias);
   return dev;
}

static void
destroy_test_device(struct hk_device *dev)
{
   hk_sparse_alias_fini(&dev->sparse_alias);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->host_alias.lock);
   free(dev);
}

static void
register_patch_cmd(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                   uint32_t *barrier_word)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->alias_sites = UTIL_DYNARRAY_INIT;
   *barrier_word = 0x60000160u;
   struct hk_alias_site site = {
      .word = barrier_word,
      .value = dev->host_alias.flush_word,
   };
   util_dynarray_append(&cmd->alias_sites, site);
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   list_addtail(&cmd->alias_link, &dev->host_alias.cmd_buffers);
   cmd->alias_registered = 1;
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
}

static void
register_patch_cmd_triple(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                          uint32_t *mid_word, uint32_t *ro_word,
                          uint32_t *opt_word)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->alias_sites = UTIL_DYNARRAY_INIT;
   *mid_word = 0x60000160u;
   *ro_word = 0x60000160u;
   *opt_word = 0x60000160u;
   struct hk_alias_site mid_site = {
      .word = mid_word,
      .value = dev->host_alias.flush_word,
      .flags = 0,
   };
   struct hk_alias_site ro_site = {
      .word = ro_word,
      .value = dev->host_alias.flush_word,
      .flags = HK_ALIAS_SITE_RO_SHADOW,
   };
   struct hk_alias_site opt_site = {
      .word = opt_word,
      .value = dev->host_alias.flush_word,
      .flags = HK_ALIAS_SITE_OPT_IMG,
   };
   util_dynarray_append(&cmd->alias_sites, mid_site);
   util_dynarray_append(&cmd->alias_sites, ro_site);
   util_dynarray_append(&cmd->alias_sites, opt_site);
   cmd->has_ro_shadow_sites = true;
   cmd->has_opt_img_alias_sites = true;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   list_addtail(&cmd->alias_link, &dev->host_alias.cmd_buffers);
   cmd->alias_registered = 1;
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
}

static void
register_patch_cmd_dual(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                        uint32_t *mid_word, uint32_t *ro_word)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->alias_sites = UTIL_DYNARRAY_INIT;
   *mid_word = 0x60000160u;
   *ro_word = 0x60000160u;
   struct hk_alias_site mid_site = {
      .word = mid_word,
      .value = dev->host_alias.flush_word,
      .flags = 0,
   };
   struct hk_alias_site ro_site = {
      .word = ro_word,
      .value = dev->host_alias.flush_word,
      .flags = HK_ALIAS_SITE_RO_SHADOW,
   };
   util_dynarray_append(&cmd->alias_sites, mid_site);
   util_dynarray_append(&cmd->alias_sites, ro_site);
   cmd->has_ro_shadow_sites = true;
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   list_addtail(&cmd->alias_link, &dev->host_alias.cmd_buffers);
   cmd->alias_registered = 1;
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
}

static void
cleanup_patch_cmd(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (cmd->alias_registered) {
      list_del(&cmd->alias_link);
      cmd->alias_registered = 0;
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   util_dynarray_fini(&cmd->alias_sites);
}

static void
test_single_va_routing_ro_shadow_skip_and_canonical_sparse(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4000000000), .size_B = 16 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   /* 1. Single-VA binding-only buffer routes RO reads to primary VA (no +sparse_ro_offset). */
   assert(hk_buffer_single_va_sparse(dev, &buf));
   assert(hk_buffer_address_ro(&buf, 4096) == va0.addr + 4096);
   assert(hk_buffer_address_rw(&buf, 4096) == va0.addr + 4096);

   /* Residency buffer with capture/replay (or without dynamic host-alias tracking)
    * stays dual-VA: routes RO reads to +sparse_ro_offset and emits 2 VM_BIND ops. */
   struct hk_buffer cr_res_buf = buf;
   cr_res_buf.vk.create_flags |=
      VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
      VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
   cr_res_buf.sparse_alias_tracked = false;
   assert(!hk_buffer_single_va_sparse(dev, &cr_res_buf));
   assert(hk_buffer_address_ro(&cr_res_buf, 0) ==
          va0.addr + dev->dev.sparse_ro_offset);

   /* Non-dynamic host-alias mode also keeps residency buffers dual-VA. */
   struct hk_buffer res_nondyn = buf;
   res_nondyn.vk.create_flags |= VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   res_nondyn.sparse_alias_tracked = false;
   dev->host_alias.dynamic = false;
   assert(!hk_buffer_single_va_sparse(dev, &res_nondyn));
   assert(hk_buffer_address_ro(&res_nondyn, 0) ==
          va0.addr + dev->dev.sparse_ro_offset);
   dev->host_alias.dynamic = true;

   /* Non-soft-fault chip keeps residency buffers dual-VA. */
   dev->dev.params.features = 0;
   assert(!hk_buffer_single_va_sparse(dev, &res_nondyn));
   dev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;

   struct agx_bo bo0 = {.handle = 10, .uapi_handle = 10, .size = 8 * AIL_PAGESIZE};
   struct agx_bo bo1 = {.handle = 11, .uapi_handle = 11, .size = 8 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   struct hk_device_memory mem1 = {.bo = &bo1};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind single_bind = {
      .resourceOffset = 0,
      .size = 4 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo res_info = {
      .buffer = hk_buffer_to_handle(&cr_res_buf),
      .bindCount = 1,
      .pBinds = &single_bind,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &res_info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == va0.addr);
   assert(g_last_bind_addrs[1] == va0.addr + dev->dev.sparse_ro_offset);

   /* 2. Canonical 1:1 binds on single-VA sparse buffer skip the RO shadow (1 op
    *    per range) and keep alias_live == 0. */
   VkSparseMemoryBind binds[2] = {
      {.resourceOffset = 0,
       .size = 4 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem0),
       .memoryOffset = 0},
      {.resourceOffset = 4 * AIL_PAGESIZE,
       .size = 4 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem1),
       .memoryOffset = 0},
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 2,
      .pBinds = binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == va0.addr);
   assert(g_last_bind_addrs[1] == va0.addr + 4 * AIL_PAGESIZE);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* 3. Double-mapping page 2 of bo0 at a second VA escalates 0 -> 1 and patches
    *    live executable command buffers in place. */
   struct hk_cmd_buffer cmd;
   uint32_t barrier_word = 0;
   register_patch_cmd(dev, &cmd, &barrier_word);

   VkSparseMemoryBind alias_bind = {
      .resourceOffset = 8 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 2 * AIL_PAGESIZE,
   };
   info.bindCount = 1;
   info.pBinds = &alias_bind;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_addrs[0] == va0.addr + 8 * AIL_PAGESIZE);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->va_alias_resources) == 1);
   assert(hk_cdm_alias_scope(dev));
   assert(barrier_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   /* 4. Unbinding the duplicate VA drops alias_live cleanly back to 0. */
   alias_bind.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* 4b. Remapping the sole bound page of a BO to a different page of the SAME
    *     BO must preserve its entry cleanly without freeing/corrupting it. */
   struct agx_bo bo_solo = {.handle = 12, .uapi_handle = 12, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_solo = {.bo = &bo_solo};
   mem_solo.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   VkSparseMemoryBind solo_bind = {
      .resourceOffset = 12 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_solo),
      .memoryOffset = 0,
   };
   info.bindCount = 1;
   info.pBinds = &solo_bind;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   solo_bind.memoryOffset = AIL_PAGESIZE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   solo_bind.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   info.pBinds = &alias_bind;

   /* 5. Rebinding VA 8 to bo0 page 2, then destroying buffer drops alias_live to 0. */
   alias_bind.memory = hk_device_memory_to_handle(&mem0);
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   destroy_test_device(dev);
}

static void
test_concurrent_unbind_holds_alias_live_until_all_complete(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4100000000), .size_B = 8 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo0 = {.handle = 20, .uapi_handle = 20, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   /* Map page 0 at VA 0 and VA 1 (alias #1), and page 1 at VA 2 and VA 3 (alias #2). */
   VkSparseMemoryBind setup_binds[4] = {
      {.resourceOffset = 0, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem0), .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem0), .memoryOffset = 0},
      {.resourceOffset = 2 * AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem0), .memoryOffset = AIL_PAGESIZE},
      {.resourceOffset = 3 * AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem0), .memoryOffset = AIL_PAGESIZE},
   };
   VkSparseBufferMemoryBindInfo setup_info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 4,
      .pBinds = setup_binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &setup_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Simulate two concurrent unbind transactions overlapping before kernel VM_BIND finishes:
    * T1 unbinds alias #1 (alias_events 2 -> 1), T2 unbinds alias #2 (alias_events 1 -> 0).
    * Even if T2 finishes its kernel VM_BIND first, alias_live MUST stay 1 until T1 also commits! */
   VkSparseMemoryBind unbind1 = {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = VK_NULL_HANDLE};
   VkSparseMemoryBind unbind2 = {.resourceOffset = 3 * AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = VK_NULL_HANDLE};
   VkSparseBufferMemoryBindInfo info1 = {.buffer = hk_buffer_to_handle(&buf), .bindCount = 1, .pBinds = &unbind1};
   VkSparseBufferMemoryBindInfo info2 = {.buffer = hk_buffer_to_handle(&buf), .bindCount = 1, .pBinds = &unbind2};

   bool drop1 = false, drop2 = false;
   hk_sparse_alias_bind_buffer(dev, &buf, &info1, &drop1);
   assert(drop1);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_alias_bind_buffer(dev, &buf, &info2, &drop2);
   assert(drop2);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* T2 commits first: T1's old alias PTE may still be live in the kernel! */
   hk_sparse_alias_commit_drop(dev);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(hk_cdm_alias_scope(dev));

   /* T1 commits last: now both kernel VM_BINDs finished, so alias_live drops to 0. */
   hk_sparse_alias_commit_drop(dev);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(!hk_cdm_alias_scope(dev));

   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);
   destroy_test_device(dev);
}

static void
test_direct_mix_active_zero_cleanup_and_freed_handle_reuse(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4200000000), .size_B = 8 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   /* 1. Mixing a direct bind on a sparse-bound BO escalates 0 -> 1. */
   struct agx_bo bo_a = {.handle = 30, .uapi_handle = 30, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_a = {.bo = &bo_a};
   mem_a.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind bind_a = {
      .resourceOffset = 0,
      .size = 2 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_a),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 1,
      .pBinds = &bind_a,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   hk_sparse_alias_note_direct_bind(dev, &mem_a);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* 2. Destroy sparse buffer FIRST so active_objects drops to 0 while mem_a
    *    still holds direct_bind_count == 1; bo_entries_live MUST remain 1 so
    *    hk_FreeMemory() cleans up the entry cleanly. */
   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->sparse_alias.active_objects) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);
   assert(mem_a.sparse_direct_bind_counted);

   hk_sparse_alias_memory_free(dev, &mem_a);
   assert(!mem_a.sparse_direct_bind_counted);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   /* 3. Freeing VkDeviceMemory while still sparse-bound retires its bo_entry so
    *    reusing the same numeric GEM handle (31) for a brand-new BO never sees
    *    stale page_refs or gets decremented when the old sparse buffer dies. */
   struct hk_buffer buf_old = buf;
   memset(&buf_old.sparse_va_table, 0, sizeof(buf_old.sparse_va_table));
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo_old = {.handle = 31, .uapi_handle = 31, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_old = {.bo = &bo_old};
   mem_old.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind old_binds[2] = {
      {.resourceOffset = 0, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem_old), .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE, .memory = hk_device_memory_to_handle(&mem_old), .memoryOffset = 0},
   };
   VkSparseBufferMemoryBindInfo old_info = {
      .buffer = hk_buffer_to_handle(&buf_old),
      .bindCount = 2,
      .pBinds = old_binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &old_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Free mem_old while buf_old still has stale VA slots pointing to handle 31. */
   hk_sparse_alias_memory_free(dev, &mem_old);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   /* New BO reuses handle 31 and is bound cleanly on a new buffer. */
   struct agx_va va_new = {.addr = UINT64_C(0x4300000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf_new = buf_old;
   buf_new.va = &va_new;
   buf_new.vk.size = va_new.size_B;
   buf_new.vk.device_address = va_new.addr;
   memset(&buf_new.sparse_va_table, 0, sizeof(buf_new.sparse_va_table));
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo_reused = {.handle = 31, .uapi_handle = 31, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_reused = {.bo = &bo_reused};
   mem_reused.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   VkSparseMemoryBind new_bind = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_reused),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo new_info = {
      .buffer = hk_buffer_to_handle(&buf_new),
      .bindCount = 1,
      .pBinds = &new_bind,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &new_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Destroying buf_old MUST NOT decrement bo_reused's refcounts! */
   hk_sparse_va_table_fini(dev, &buf_old.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);

   /* Double-mapping bo_reused page 0 MUST still detect the alias (refs 1 -> 2)! */
   new_bind.resourceOffset = AIL_PAGESIZE;
   assert(hk_sparse_buffer_bind_memory(dev, &new_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_va_table_fini(dev, &buf_new.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   destroy_test_device(dev);
}

static void
test_failed_vm_bind_fails_safe(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4400000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo0 = {.handle = 40, .uapi_handle = 40, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind bind0 = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 1,
      .pBinds = &bind0,
   };
   g_fail_next_bind = true;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(hk_cdm_alias_scope(dev));

   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   destroy_test_device(dev);
}

static void
test_sparse_residency_single_va_and_lazy_ro_shadow(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   /* Backing storage for sparse_map residency bitmap (16 B header + 1 u32). */
   uint8_t map_mem[AIL_PAGESIZE];
   memset(map_mem, 0, sizeof(map_mem));
   struct agx_bo sparse_map_bo = {
      .dev = &dev->dev,
      .size = sizeof(map_mem),
      ._map = map_mem,
   };
   struct hk_sparse_buffer_map_header *hdr =
      (struct hk_sparse_buffer_map_header *)map_mem;
   uint32_t *bitmap = (uint32_t *)(hdr + 1);

   struct agx_va va0 = {
      .addr = UINT64_C(0x4500000000),
      .size_B = 8 * AIL_PAGESIZE,
   };
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                         VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   buf.va = &va0;
   buf.sparse_map = &sparse_map_bo;
   buf.sparse_map_entries = 8;
   hdr->resource_base = va0.addr;
   hdr->page_count = 8;
   simple_mtx_init(&buf.ro_shadow_lock, mtx_plain);
   buf.ro_shadow_lock_init = true;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   /* 1. Single-VA residency buffer starts unpromoted with alias_live == 0. */
   assert(hk_buffer_single_va_sparse(dev, &buf));
   assert(hk_buffer_address_ro(&buf, 4096) == va0.addr + 4096);
   assert(p_atomic_read(&dev->alias_live) == 0);

   struct agx_bo bo0 = {
      .dev = &dev->dev, .handle = 50, .uapi_handle = 50, .size = 8 * AIL_PAGESIZE};
   struct agx_bo bo1 = {
      .dev = &dev->dev, .handle = 51, .uapi_handle = 51, .size = 8 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   struct hk_device_memory mem1 = {.bo = &bo1};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   /* 2. Bind VA pages 0..1 -> bo0[0..1] and VA page 4 -> bo1[3], then bind
    *    VA pages 5..6 -> bo1[4..5] in a second call (single-VA mode): emits 1
    *    VM_BIND op per range and updates sparse_map bitmap with stride=1 while
    *    keeping alias_live == 0. */
   VkSparseMemoryBind binds[2] = {
      {.resourceOffset = 0,
       .size = 2 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem0),
       .memoryOffset = 0},
      {.resourceOffset = 4 * AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem1),
       .memoryOffset = 3 * AIL_PAGESIZE},
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 2,
      .pBinds = binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == va0.addr);
   assert(g_last_bind_addrs[1] == va0.addr + 4 * AIL_PAGESIZE);
   assert(bitmap[0] == (BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(4)));

   VkSparseMemoryBind bind_cont = {
      .resourceOffset = 5 * AIL_PAGESIZE,
      .size = 2 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem1),
      .memoryOffset = 4 * AIL_PAGESIZE,
   };
   info.bindCount = 1;
   info.pBinds = &bind_cont;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_addrs[0] == va0.addr + 5 * AIL_PAGESIZE);
   assert(bitmap[0] == (BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(4) |
                        BITFIELD_BIT(5) | BITFIELD_BIT(6)));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* 3. Unbind VA page 1 -> single op, bitmap bit 1 clears, alias_live stays 0. */
   VkSparseMemoryBind unbind1 = {
      .resourceOffset = AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = VK_NULL_HANDLE,
   };
   info.bindCount = 1;
   info.pBinds = &unbind1;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_ops[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(bitmap[0] == (BITFIELD_BIT(0) | BITFIELD_BIT(4) | BITFIELD_BIT(5) |
                        BITFIELD_BIT(6)));
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 4. Failed lazy RO-shadow promotion rolls back cleanly without setting
    *    ro_shadow_active/ro_shadow_scoped, raising alias_live/ro_shadow_live,
    *    or corrupting sparse_scratch_B on either G17P or M5 (G17S). */
   g_fail_next_bind = true;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(!buf.ro_shadow_active);
   assert(!buf.ro_shadow_scoped);
   assert(buf.sparse_alias_tracked);
   assert(hk_buffer_single_va_sparse(dev, &buf));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(buf.sparse_scratch_B == 0);
   assert(p_atomic_read(&dev->sparse_scratch_B) == 0);

   dev->dev.chip = AGX_CHIP_G17S;
   g_fail_next_bind = true;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(!buf.ro_shadow_active);
   assert(!buf.ro_shadow_scoped);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(buf.sparse_scratch_B == 0);
   assert(p_atomic_read(&dev->sparse_scratch_B) == 0);
   dev->dev.chip = AGX_CHIP_G17P;

   /* 5. Successful scoped lazy RO-shadow promotion fills zero_bo + replays
    *    coalesced bound pages (VA 0 -> bo0[0], VA 4..6 -> bo1[3..5] coalesced
    *    into one 3-page op), raises ro_shadow_live 0 -> 1 while keeping
    *    alias_live == 0 and per-page sparse VA-alias tracking active, keeps
    *    shader/descriptor/VBO RO reads on primary VA while routing VDM RO
    *    readers to +sparse_ro_offset, and selectively patches ONLY
    *    HK_ALIAS_SITE_RO_SHADOW sites in live executable CBs. */
   struct hk_cmd_buffer cmd;
   uint32_t mid_barrier_word = 0;
   uint32_t ro_shadow_barrier_word = 0x60000160u;
   register_patch_cmd(dev, &cmd, &mid_barrier_word);
   struct hk_alias_site ro_site = {
      .word = &ro_shadow_barrier_word,
      .value = dev->host_alias.flush_word,
      .flags = HK_ALIAS_SITE_RO_SHADOW,
   };
   util_dynarray_append(&cmd.alias_sites, ro_site);
   cmd.has_ro_shadow_sites = true;

   const uint64_t ro_base = va0.addr + dev->dev.sparse_ro_offset;
   assert(hk_buffer_require_ro_shadow(dev, &buf) == VK_SUCCESS);
   assert(g_last_bind_op_count == 3);
   assert(g_last_bind_ops[0].handle == zero.uapi_handle);
   assert(g_last_bind_ops[0].addr == ro_base);
   assert(g_last_bind_ops[0].range == va0.size_B);
   assert(g_last_bind_ops[1].handle == bo0.uapi_handle);
   assert(g_last_bind_ops[1].addr == ro_base);
   assert(g_last_bind_ops[1].offset == 0);
   assert(g_last_bind_ops[1].range == AIL_PAGESIZE);
   assert(g_last_bind_ops[2].handle == bo1.uapi_handle);
   assert(g_last_bind_ops[2].addr == ro_base + 4 * AIL_PAGESIZE);
   assert(g_last_bind_ops[2].offset == 3 * AIL_PAGESIZE);
   assert(g_last_bind_ops[2].range == 3 * AIL_PAGESIZE);

   assert(buf.ro_shadow_active);
   assert(buf.ro_shadow_scoped);
   assert(buf.sparse_alias_tracked);
   assert(!hk_buffer_single_va_sparse(dev, &buf));
   assert(hk_buffer_primary_ro_sparse(dev, &buf));
   assert(hk_buffer_reads_ro_shadow(dev, &buf));
   assert(hk_buffer_address_ro(&buf, 4096) == va0.addr + 4096);
   assert(hk_buffer_address_vdm_ro(&buf, 4096) == ro_base + 4096);
   assert(p_atomic_read(&dev->sparse_alias.active_objects) == 1);
   assert(buf.ro_shadow_writable);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 1);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(!hk_cdm_alias_scope(dev));
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(ro_shadow_barrier_word == dev->host_alias.flush_word);
   assert(mid_barrier_word == 0x60000160u);
   assert(p_atomic_read(&cmd.ro_shadow_patched) == 1);
   assert(p_atomic_read(&cmd.alias_patched) == 0);
   assert(p_atomic_read(&cmd.alias_registered) == 1);

   /* 6. Idempotent repeat call emits zero additional VM_BINDs. */
   const unsigned calls_before = g_bind_calls;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) == VK_SUCCESS);
   assert(g_bind_calls == calls_before);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 7. Post-promotion canonical bind emits 2 ops (RW + RO shadow), updates
    *    sparse_map with stride=2, and keeps alias_live == 0. */
   VkSparseMemoryBind post_bind = {
      .resourceOffset = 2 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 2 * AIL_PAGESIZE,
   };
   info.bindCount = 1;
   info.pBinds = &post_bind;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == va0.addr + 2 * AIL_PAGESIZE);
   assert(g_last_bind_addrs[1] == ro_base + 2 * AIL_PAGESIZE);
   assert(bitmap[0] == (BITFIELD_BIT(0) | BITFIELD_BIT(2) | BITFIELD_BIT(4) |
                        BITFIELD_BIT(5) | BITFIELD_BIT(6)));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(mid_barrier_word == 0x60000160u);

   /* 7b. A real multi-VA bind on the SAME scoped promoted buffer (VA page 3 ->
    *     bo0[0], aliasing VA page 0) still escalates alias_live 0 -> 1 and
    *     patches the remaining mid-stream barrier word in the registered CB;
    *     unbinding drops alias_live back to 0 while ro_shadow_live stays 1. */
   VkSparseMemoryBind real_alias = {
      .resourceOffset = 3 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 0,
   };
   info.pBinds = &real_alias;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->va_alias_resources) == 1);
   assert(hk_cdm_alias_scope(dev));
   assert(mid_barrier_word == dev->host_alias.flush_word);
   assert(p_atomic_read(&cmd.alias_patched) == 1);
   assert(p_atomic_read(&cmd.alias_registered) == 0);
   cleanup_patch_cmd(dev, &cmd);

   real_alias.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);

   /* Simulate hk_DestroyBuffer on a scoped promoted buffer. */
   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   if (buf.ro_shadow_writable)
      hk_device_ro_shadow_writable_put(dev);
   hk_device_ro_shadow_put(dev);
   simple_mtx_destroy(&buf.ro_shadow_lock);
   buf.ro_shadow_lock_init = false;
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(p_atomic_read(&dev->sparse_alias.active_objects) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   /* 8. Freed BO is NOT replayed during lazy RO-shadow promotion, and scoped
    *    promotion keeps alias_live == 0 once the freed alias is gone. */
   struct agx_va va1 = {
      .addr = UINT64_C(0x4600000000),
      .size_B = 4 * AIL_PAGESIZE,
   };
   struct hk_buffer buf2 = {0};
   buf2.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf2.vk.base.device = &dev->vk;
   buf2.vk.size = va1.size_B;
   buf2.vk.device_address = va1.addr;
   buf2.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                          VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf2.va = &va1;
   simple_mtx_init(&buf2.ro_shadow_lock, mtx_plain);
   buf2.ro_shadow_lock_init = true;
   buf2.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo_freed = {
      .dev = &dev->dev, .handle = 52, .uapi_handle = 52, .size = 2 * AIL_PAGESIZE};
   struct hk_device_memory mem_freed = {.bo = &bo_freed};
   mem_freed.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind freed_binds[2] = {
      {.resourceOffset = 0,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_freed),
       .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_freed),
       .memoryOffset = 0},
   };
   VkSparseBufferMemoryBindInfo info2 = {
      .buffer = hk_buffer_to_handle(&buf2),
      .bindCount = 2,
      .pBinds = freed_binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info2) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Free mem_freed while buf2 still has stale slots, then promote: only
    * zero_bo must be bound (stale freed handle 52 must be skipped). */
   hk_sparse_alias_memory_free(dev, &mem_freed);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(hk_buffer_ensure_ro_shadow(dev, &buf2) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_ops[0].handle == zero.uapi_handle);
   assert(buf2.ro_shadow_scoped);
   assert(buf2.ro_shadow_writable);
   assert(buf2.sparse_alias_tracked);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 1);
   assert(p_atomic_read(&dev->alias_live) == 0);
   hk_sparse_va_table_fini(dev, &buf2.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_device_ro_shadow_writable_put(dev);
   hk_device_ro_shadow_put(dev);
   simple_mtx_destroy(&buf2.ro_shadow_lock);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 9. Pre-existing sparse_overflow triggers immediate NON-scoped RO-shadow
    *    promotion inside hk_sparse_buffer_bind_memory() from the still-exact
    *    VA table before issuing the new bind batch with dual-VA (stride=2). */
   struct agx_va va2 = {
      .addr = UINT64_C(0x4700000000),
      .size_B = 4 * AIL_PAGESIZE,
   };
   struct hk_buffer buf3 = {0};
   buf3.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf3.vk.base.device = &dev->vk;
   buf3.vk.size = va2.size_B;
   buf3.vk.device_address = va2.addr;
   buf3.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                          VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf3.va = &va2;
   simple_mtx_init(&buf3.ro_shadow_lock, mtx_plain);
   buf3.ro_shadow_lock_init = true;
   buf3.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind b3_first = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo info3 = {
      .buffer = hk_buffer_to_handle(&buf3),
      .bindCount = 1,
      .pBinds = &b3_first,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info3) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(!buf3.ro_shadow_active);

   /* Force overflow as if another buffer's bind failed, then bind page 1. */
   hk_sparse_alias_mark_overflow(dev, false);
   assert(p_atomic_read(&dev->sparse_alias.overflowed) == 1);
   VkSparseMemoryBind b3_second = {
      .resourceOffset = AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem1),
      .memoryOffset = 0,
   };
   info3.pBinds = &b3_second;
   assert(hk_sparse_buffer_bind_memory(dev, &info3) == VK_SUCCESS);
   assert(buf3.ro_shadow_active);
   assert(!buf3.ro_shadow_scoped);
   assert(!buf3.sparse_alias_tracked);
   assert(hk_buffer_address_ro(&buf3, 0) ==
          va2.addr + dev->dev.sparse_ro_offset);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == va2.addr + AIL_PAGESIZE);
   assert(g_last_bind_addrs[1] ==
          va2.addr + dev->dev.sparse_ro_offset + AIL_PAGESIZE);
   hk_device_va_alias_put(dev);
   simple_mtx_destroy(&buf3.ro_shadow_lock);

   destroy_test_device(dev);
}

static void
test_sparse_image_single_va_opaque_tiled_and_cross_alias(void)
{
   struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
   struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
   struct hk_device *dev = make_test_device(&fill, &zero);
   dev->host_qcopy_enabled = true;

   /* Build a 2D sparse-resident image layout (512x512 RGBA8, 1 mip). */
   struct hk_image img = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.base.device = &dev->vk;
   img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   img.plane_count = 1;

   struct ail_layout *layout = &img.planes[0].layout;
   layout->width_px = 512;
   layout->height_px = 512;
   layout->depth_px = 1;
   layout->sample_count_sa = 1;
   layout->levels = 1;
   layout->tiling = AIL_TILING_GPU;
   layout->format = PIPE_FORMAT_R8G8B8A8_UNORM;
   layout->sparse_residency = true;
   layout->writeable_image = true;
   layout->renderable = true;
   ail_make_miptree(layout);

   struct agx_va img_va = {
      .addr = UINT64_C(0x4500000000),
      .size_B = align64(layout->size_B, 4u * AIL_PAGESIZE),
   };
   img.planes[0].va = &img_va;
   img.planes[0].addr = img_va.addr;
   img.planes[0].sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   uint8_t *metadata = calloc(1, align64(layout->sparse_table_size_B, AIL_PAGESIZE));
   assert(metadata != NULL);
   struct agx_bo map_bo = {
      .handle = 60,
      .uapi_handle = 60,
      .size = align64(layout->sparse_table_size_B, AIL_PAGESIZE),
      ._map = metadata,
   };
   img.planes[0].sparse_map = &map_bo;

   /* Single-VA predicate checks: dynamic sparse images qualify; capture/replay
    * or !host_alias.dynamic fall back to dual-VA. */
   assert(hk_image_single_va_sparse(dev, &img));
   struct hk_image cr_img = img;
   cr_img.vk.create_flags |=
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   assert(!hk_image_single_va_sparse(dev, &cr_img));
   dev->host_alias.dynamic = false;
   assert(!hk_image_single_va_sparse(dev, &img));
   dev->host_alias.dynamic = true;

   struct agx_bo tile_bo = {
      .handle = 50,
      .uapi_handle = 50,
      .size = 16 * AIL_PAGESIZE,
   };
   struct hk_device_memory tile_mem = {.bo = &tile_bo};
   tile_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   /* 1. Canonical 1:1 tiled binds of two standard tiles from a shared tile heap
    *    skip the RO shadow (1 op per coalesced range), populate SPARSE_BLOCK
    *    metadata cleanly (stride=1), and keep alias_live == 0 even though
    *    hk_sparse_note_mem_alias() sets tile_mem.has_image_binding = true. */
   struct ail_tile tile = layout->tilesize_el[0];
   assert(tile.width_el * tile.height_el * 4 == AIL_PAGESIZE);
   VkSparseImageMemoryBind tiles[2] = {
      {.subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
       .offset = {0, 0, 0},
       .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
       .memory = hk_device_memory_to_handle(&tile_mem),
       .memoryOffset = 0},
      {.subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
       .offset = {2 * tile.width_el, 0, 0},
       .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
       .memory = hk_device_memory_to_handle(&tile_mem),
       .memoryOffset = 4 * AIL_PAGESIZE},
   };
   VkSparseImageMemoryBindInfo img_info = {
      .image = hk_image_to_handle(&img),
      .bindCount = 2,
      .pBinds = tiles,
   };
   assert(hk_sparse_image_bind_memory(dev, &img_info) == VK_SUCCESS);
   assert(g_last_bind_op_count > 0);
   for (unsigned i = 0; i < g_last_bind_op_count && i < ARRAY_SIZE(g_last_bind_addrs); ++i)
      assert(g_last_bind_addrs[i] < img_va.addr + dev->dev.sparse_ro_offset);
   assert(tile_mem.has_image_binding);
   assert(!tile_mem.has_direct_image_binding);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* Verify tile 0 hardware page 0 residency entry was committed at primary VA. */
   uint64_t tile0_off = hk_sparse_image_tile_offset_B(
      dev->dev.chip, layout, 0, 0, 0, 0);
   uint64_t tile0_idx = ail_page_to_sparse_index_el(
      layout, 0, tile0_off / AIL_PAGESIZE);
   agx_unpack(stderr, (uint32_t *)metadata + tile0_idx, SPARSE_BLOCK, blk0);
   assert(blk0.enabled && blk0.address == img_va.addr + tile0_off);

   /* 2. A second sparse image (opaque bind) using disjoint pages of the SAME
    *    tile_mem (which now has has_image_binding == true) still keeps
    *    alias_live == 0! */
   struct hk_image img2 = {0};
   img2.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img2.vk.base.device = &dev->vk;
   img2.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   img2.plane_count = 1;
   struct agx_va img2_va = {.addr = UINT64_C(0x4600000000), .size_B = 8 * AIL_PAGESIZE};
   img2.planes[0].va = &img2_va;
   img2.planes[0].addr = img2_va.addr;
   img2.planes[0].sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind opaque_bind = {
      .resourceOffset = 0,
      .size = 4 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem),
      .memoryOffset = 8 * AIL_PAGESIZE,
   };
   VkSparseImageOpaqueMemoryBindInfo opaque_info = {
      .image = hk_image_to_handle(&img2),
      .bindCount = 1,
      .pBinds = &opaque_bind,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &opaque_info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_addrs[0] == img2_va.addr);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 3. Intra-image optimal tile alias (re-bind tile 1 onto tile 0's pages)
    *    escalates opt_img_alias_live 0 -> 1 (keeping alias_live == 0) and
    *    patches ONLY HK_ALIAS_SITE_OPT_IMG sites; unbinding tile 1 drops
    *    opt_img_alias_live 1 -> 0 and clears its SPARSE_BLOCK metadata. */
   struct hk_cmd_buffer cmd;
   uint32_t mid_word = 0, ro_word = 0, opt_word = 0;
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);

   tiles[1].memoryOffset = 0;
   VkSparseImageMemoryBindInfo alias_tile_info = {
      .image = hk_image_to_handle(&img),
      .bindCount = 1,
      .pBinds = &tiles[1],
   };
   assert(hk_sparse_image_bind_memory(dev, &alias_tile_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);
   assert(opt_word == dev->host_alias.flush_word);
   assert(mid_word == 0x60000160u);
   assert(ro_word == 0x60000160u);
   cleanup_patch_cmd(dev, &cmd);

   tiles[1].memory = VK_NULL_HANDLE;
   tiles[1].memoryOffset = 0;
   assert(hk_sparse_image_bind_memory(dev, &alias_tile_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   uint64_t tile1_off = hk_sparse_image_tile_offset_B(
      dev->dev.chip, layout, 0, 2 * tile.width_el, 0, 0);
   uint64_t tile1_idx = ail_page_to_sparse_index_el(
      layout, 0, tile1_off / AIL_PAGESIZE);
   agx_unpack(stderr, (uint32_t *)metadata + tile1_idx, SPARSE_BLOCK, blk1);
   assert(!blk1.enabled);

   /* 4. Shared tile heap across sparse image + sparse residency buffer:
    *    disjoint pages keep alias_live == 0 even though tile_mem has
    *    has_image_binding == true; overlapping the same BO page escalates
    *    alias_live 0 -> 1 and drops back to 0 on buffer destroy. */
   struct agx_va buf_va = {.addr = UINT64_C(0x4700000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = buf_va.size_B;
   buf.vk.device_address = buf_va.addr;
   buf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf.va = &buf_va;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind buf_disjoint = {
      .resourceOffset = 0,
      .size = 4 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem),
      .memoryOffset = 12 * AIL_PAGESIZE,
   };
   VkSparseBufferMemoryBindInfo buf_info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 1,
      .pBinds = &buf_disjoint,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &buf_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   VkSparseMemoryBind buf_overlap = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem),
      .memoryOffset = 0,
   };
   buf_info.pBinds = &buf_overlap;
   assert(hk_sparse_buffer_bind_memory(dev, &buf_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 5. Direct non-sparse image binding (has_direct_image_binding == true) on a
    *    BO later bound to a sparse image escalates alias_live 0 -> 1. */
   struct agx_bo direct_bo = {
      .handle = 51,
      .uapi_handle = 51,
      .size = 4 * AIL_PAGESIZE,
   };
   struct hk_device_memory direct_mem = {
      .bo = &direct_bo,
      .has_image_binding = true,
      .has_direct_image_binding = true,
   };
   direct_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   opaque_bind.memory = hk_device_memory_to_handle(&direct_mem);
   opaque_bind.memoryOffset = 0;
   assert(hk_sparse_image_opaque_bind_memory(dev, &opaque_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_va_table_fini(dev, &img2.planes[0].sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   hk_sparse_alias_memory_free(dev, &direct_mem);

   /* 6. Capture/replay sparse image keeps dual-VA (2 VM_BIND ops per range). */
   struct hk_image cr_opaque = img2;
   cr_opaque.vk.create_flags |=
      VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
   cr_opaque.planes[0].sparse_alias_tracked = false;
   opaque_bind.memory = hk_device_memory_to_handle(&tile_mem);
   opaque_bind.memoryOffset = 8 * AIL_PAGESIZE;
   opaque_info.image = hk_image_to_handle(&cr_opaque);
   assert(hk_sparse_image_opaque_bind_memory(dev, &opaque_info) == VK_SUCCESS);
   assert(g_last_bind_op_count == 2);
   assert(g_last_bind_addrs[0] == img2_va.addr);
   assert(g_last_bind_addrs[1] == img2_va.addr + dev->dev.sparse_ro_offset);

   /* 7. Failed sparse image VM_BIND fails safe into overflow (alias_live == 1
    *    and atomic overflowed == 1). */
   g_fail_next_bind = true;
   tiles[0].memory = VK_NULL_HANDLE;
   VkSparseImageMemoryBindInfo fail_info = {
      .image = hk_image_to_handle(&img),
      .bindCount = 1,
      .pBinds = &tiles[0],
   };
   assert(hk_sparse_image_bind_memory(dev, &fail_info) != VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->sparse_alias.overflowed) == 1);

   hk_sparse_va_table_fini(dev, &img.planes[0].sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   free(metadata);
   destroy_test_device(dev);
}

struct ro_promote_thread_args {
   struct hk_device *dev;
   struct hk_buffer *buf;
   VkResult res;
};

static void *
ro_promote_thread_fn(void *arg)
{
   struct ro_promote_thread_args *a = arg;
   a->res = hk_buffer_ensure_ro_shadow(a->dev, a->buf);
   return NULL;
}

static void
test_memory_free_transient_ro_ref_and_multi_owner(void)
{
   struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
   struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
   struct hk_device *dev = make_test_device(&fill, &zero);

   /* 1. Concurrent hk_buffer_ensure_ro_shadow() + hk_sparse_alias_memory_free()
    *    on a single-owner shareable/shared BO: while RO-shadow promotion holds
    *    a transient agx_bo_reference() across bo_bind() (refcnt == 2),
    *    freeing the sole VkDeviceMemory owner must still retire the BO entry
    *    immediately so no dangling e->bo / closed uapi_handle survives. */
   struct agx_va va1 = {.addr = UINT64_C(0x4800000000), .size_B = 4 * AIL_PAGESIZE};
   struct agx_va va2 = {.addr = UINT64_C(0x4900000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf1 = {0}, buf2 = {0};

   buf1.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf1.vk.base.device = &dev->vk;
   buf1.vk.size = va1.size_B;
   buf1.vk.device_address = va1.addr;
   buf1.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf1.va = &va1;
   simple_mtx_init(&buf1.ro_shadow_lock, mtx_plain);
   buf1.ro_shadow_lock_init = true;
   buf1.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   buf2.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf2.vk.base.device = &dev->vk;
   buf2.vk.size = va2.size_B;
   buf2.vk.device_address = va2.addr;
   buf2.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf2.va = &va2;
   simple_mtx_init(&buf2.ro_shadow_lock, mtx_plain);
   buf2.ro_shadow_lock_init = true;
   buf2.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo *heap_bo = calloc(1, sizeof(*heap_bo));
   assert(heap_bo != NULL);
   heap_bo->dev = &dev->dev;
   heap_bo->handle = 70;
   heap_bo->uapi_handle = 70;
   heap_bo->size = 2 * AIL_PAGESIZE;
   heap_bo->flags = AGX_BO_SHARED | AGX_BO_SHAREABLE;
   p_atomic_set(&heap_bo->refcnt, 1);

   struct hk_device_memory mem1 = {.bo = heap_bo};
   mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   /* Bind the same BO page in both buf1 and buf2 so alias_live == 1. */
   VkSparseMemoryBind bind_p0 = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem1),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo binfo1 = {
      .buffer = hk_buffer_to_handle(&buf1),
      .bindCount = 1,
      .pBinds = &bind_p0,
   };
   VkSparseBufferMemoryBindInfo binfo2 = {
      .buffer = hk_buffer_to_handle(&buf2),
      .bindCount = 1,
      .pBinds = &bind_p0,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &binfo1) == VK_SUCCESS);
   assert(hk_sparse_buffer_bind_memory(dev, &binfo2) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);
   assert(mem1.sparse_bo_owner_epoch != 0);

   /* Start RO-shadow promotion of buf1 on a worker thread and hold it inside
    * stub_bo_bind() while it holds the transient agx_bo_reference() (refcnt 2). */
   pthread_barrier_t enter_bar, exit_bar;
   assert(!pthread_barrier_init(&enter_bar, NULL, 2));
   assert(!pthread_barrier_init(&exit_bar, NULL, 2));
   g_bind_enter_barrier = &enter_bar;
   g_bind_exit_barrier = &exit_bar;
   const unsigned freed_before = p_atomic_read(&g_bo_freed_count);

   struct ro_promote_thread_args pargs = {.dev = dev, .buf = &buf1};
   pthread_t th;
   assert(!pthread_create(&th, NULL, ro_promote_thread_fn, &pargs));
   pthread_barrier_wait(&enter_bar);

   /* Worker now holds transient BO ref (refcnt == 2) across bo_bind(). */
   assert(p_atomic_read(&heap_bo->refcnt) == 2);

   /* Free the sole VkDeviceMemory owner concurrently (as in hk_FreeMemory). */
   hk_sparse_alias_memory_free(dev, &mem1);
   assert(mem1.sparse_bo_owner_epoch == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);
   agx_bo_unreference(&dev->dev, mem1.bo);
   assert(p_atomic_read(&heap_bo->refcnt) == 1);
   assert(p_atomic_read(&g_bo_freed_count) == freed_before);

   /* Let worker finish bo_bind() and drop the transient ref -> frees heap_bo. */
   pthread_barrier_wait(&exit_bar);
   assert(!pthread_join(th, NULL));
   g_bind_enter_barrier = NULL;
   g_bind_exit_barrier = NULL;
   pthread_barrier_destroy(&enter_bar);
   pthread_barrier_destroy(&exit_bar);
   assert(pargs.res == VK_SUCCESS);
   assert(p_atomic_read(&g_bo_freed_count) == freed_before + 1);

   /* Promote buf2's RO shadow AFTER heap_bo was poisoned and freed: stale VA
    * slots must NOT dereference freed heap_bo or replay closed handle 70. */
   assert(hk_buffer_ensure_ro_shadow(dev, &buf2) == VK_SUCCESS);
   assert(g_last_bind_op_count == 1);
   assert(g_last_bind_ops[0].handle == zero.uapi_handle);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   /* Reusing handle 70 for a fresh BO must create a fresh entry/epoch cleanly. */
   struct agx_bo bo_reused = {
      .dev = &dev->dev,
      .handle = 70,
      .uapi_handle = 70,
      .size = 2 * AIL_PAGESIZE,
      .flags = AGX_BO_SHARED | AGX_BO_SHAREABLE,
   };
   struct hk_device_memory mem_reused = {.bo = &bo_reused};
   mem_reused.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   bind_p0.memory = hk_device_memory_to_handle(&mem_reused);
   assert(hk_sparse_buffer_bind_memory(dev, &binfo1) == VK_SUCCESS);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);
   assert(p_atomic_read(&dev->alias_live) == 0);

   hk_sparse_va_table_fini(dev, &buf1.sparse_va_table);
   hk_sparse_va_table_fini(dev, &buf2.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_device_ro_shadow_writable_put(dev);
   hk_device_ro_shadow_writable_put(dev);
   hk_device_ro_shadow_put(dev);
   hk_device_ro_shadow_put(dev);
   simple_mtx_destroy(&buf1.ro_shadow_lock);
   simple_mtx_destroy(&buf2.ro_shadow_lock);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);

   /* 2. Multiple VkDeviceMemory objects sharing one agx_bo (imported dma-buf):
    *    - Freeing an unregistered sibling leaves the entry alive.
    *    - Freeing one registered owner while another remains keeps the entry
    *      alive and replayable in collect_ro_binds().
    *    - Freeing the final registered owner retires the entry even if a
    *      transient collect_ro_binds() ref holds bo->refcnt == 2. */
   struct agx_va va3 = {.addr = UINT64_C(0x4a00000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf3 = {0};
   buf3.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf3.vk.base.device = &dev->vk;
   buf3.vk.size = va3.size_B;
   buf3.vk.device_address = va3.addr;
   buf3.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   buf3.va = &va3;
   simple_mtx_init(&buf3.ro_shadow_lock, mtx_plain);
   buf3.ro_shadow_lock_init = true;
   buf3.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo *shared_bo = calloc(1, sizeof(*shared_bo));
   assert(shared_bo != NULL);
   shared_bo->dev = &dev->dev;
   shared_bo->handle = 71;
   shared_bo->uapi_handle = 71;
   shared_bo->size = 2 * AIL_PAGESIZE;
   shared_bo->flags = AGX_BO_SHARED | AGX_BO_SHAREABLE;
   p_atomic_set(&shared_bo->refcnt, 3); /* mem_a, mem_b, mem_unreg */

   struct hk_device_memory mem_a = {.bo = shared_bo};
   struct hk_device_memory mem_b = {.bo = shared_bo};
   struct hk_device_memory mem_unreg = {.bo = shared_bo};
   mem_a.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem_b.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem_unreg.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind shared_binds[2] = {
      {.resourceOffset = 0,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_a),
       .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_b),
       .memoryOffset = AIL_PAGESIZE},
   };
   VkSparseBufferMemoryBindInfo binfo3 = {
      .buffer = hk_buffer_to_handle(&buf3),
      .bindCount = 2,
      .pBinds = shared_binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &binfo3) == VK_SUCCESS);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);
   assert(mem_a.sparse_bo_owner_epoch != 0);
   assert(mem_b.sparse_bo_owner_epoch == mem_a.sparse_bo_owner_epoch);
   assert(mem_unreg.sparse_bo_owner_epoch == 0);

   /* Freeing unregistered sibling must not decrement owner count or retire. */
   hk_sparse_alias_memory_free(dev, &mem_unreg);
   agx_bo_unreference(&dev->dev, mem_unreg.bo);
   assert(p_atomic_read(&shared_bo->refcnt) == 2);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);

   /* Freeing mem_a while mem_b is still alive keeps entry alive & replayable. */
   hk_sparse_alias_memory_free(dev, &mem_a);
   agx_bo_unreference(&dev->dev, mem_a.bo);
   assert(p_atomic_read(&shared_bo->refcnt) == 1);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);

   struct util_dynarray ops = UTIL_DYNARRAY_INIT;
   struct util_dynarray refs = UTIL_DYNARRAY_INIT;
   assert(hk_sparse_alias_collect_ro_binds(
      dev, &buf3, va3.addr + dev->dev.sparse_ro_offset, va3.size_B, &ops,
      &refs));
   assert(util_dynarray_num_elements(&ops, struct drm_asahi_gem_bind_op) == 1);
   assert(util_dynarray_element(&ops, struct drm_asahi_gem_bind_op, 0)->handle ==
          71);
   assert(util_dynarray_num_elements(&refs, struct agx_bo *) == 1);
   /* Transient ref bumped shared_bo->refcnt from 1 -> 2. */
   assert(p_atomic_read(&shared_bo->refcnt) == 2);

   /* Freeing final registered owner mem_b while transient ref holds refcnt==2
    * MUST immediately retire the BO entry. */
   hk_sparse_alias_memory_free(dev, &mem_b);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);
   agx_bo_unreference(&dev->dev, mem_b.bo);
   assert(p_atomic_read(&shared_bo->refcnt) == 1);

   const unsigned freed_shared_before = p_atomic_read(&g_bo_freed_count);
   util_dynarray_foreach(&refs, struct agx_bo *, bo_ptr)
      agx_bo_unreference(&dev->dev, *bo_ptr);
   assert(p_atomic_read(&g_bo_freed_count) == freed_shared_before + 1);
   util_dynarray_fini(&ops);
   util_dynarray_fini(&refs);

   /* Subsequent collection sees no stale BO entry and touches nothing freed. */
   ops = UTIL_DYNARRAY_INIT;
   refs = UTIL_DYNARRAY_INIT;
   assert(hk_sparse_alias_collect_ro_binds(
      dev, &buf3, va3.addr + dev->dev.sparse_ro_offset, va3.size_B, &ops,
      &refs));
   assert(util_dynarray_num_elements(&ops, struct drm_asahi_gem_bind_op) == 0);
   assert(util_dynarray_num_elements(&refs, struct agx_bo *) == 0);
   util_dynarray_fini(&ops);
   util_dynarray_fini(&refs);

   hk_sparse_va_table_fini(dev, &buf3.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   simple_mtx_destroy(&buf3.ro_shadow_lock);

   destroy_test_device(dev);
}

static void
test_direct_page_range_exact_tracking_and_shared_bo(void)
{
   struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
   struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_bo heap_bo = {
      .handle = 70,
      .uapi_handle = 70,
      .size = 16 * AIL_PAGESIZE,
   };
   struct hk_device_memory heap_mem = {.bo = &heap_bo};
   heap_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   /* 1. Direct buffer (pages [0..1]) and direct image (pages [4..5]) bound to a
    *    shared heap BEFORE any tracked sparse object exists (active_objects==0). */
   struct hk_sparse_direct_bind dir_buf = {0};
   struct hk_sparse_direct_bind dir_img = {0};
   hk_sparse_alias_bind_direct(dev, &dir_buf, &heap_mem, 0, 2 * AIL_PAGESIZE);
   p_atomic_set(&heap_mem.has_buffer_binding, true);
   hk_sparse_alias_bind_direct(dev, &dir_img, &heap_mem, 4 * AIL_PAGESIZE,
                               2 * AIL_PAGESIZE);
   p_atomic_set(&heap_mem.has_direct_image_binding, true);
   assert(p_atomic_read(&heap_mem.sparse_direct_ever_tracked));
   assert(p_atomic_read(&heap_mem.sparse_direct_bind_live) == 2);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 2. Bind sparse RO image (pages [2..3]), sparse RW image (pages [6..7]),
    *    and sparse buffer (pages [10..11]) on DISJOINT pages of heap_mem ->
    *    alias_live stays 0! */
   struct hk_image ro_img = {0};
   ro_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   ro_img.vk.base.device = &dev->vk;
   ro_img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   ro_img.sparse_ro_only = true;
   ro_img.plane_count = 1;
   struct agx_va ro_va = {.addr = UINT64_C(0x5000000000), .size_B = 4 * AIL_PAGESIZE};
   ro_img.planes[0].va = &ro_va;
   ro_img.planes[0].addr = ro_va.addr;
   ro_img.planes[0].sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind ro_bind = {
      .resourceOffset = 0,
      .size = 2 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&heap_mem),
      .memoryOffset = 2 * AIL_PAGESIZE,
   };
   VkSparseImageOpaqueMemoryBindInfo ro_info = {
      .image = hk_image_to_handle(&ro_img),
      .bindCount = 1,
      .pBinds = &ro_bind,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);

   struct hk_image rw_img = {0};
   rw_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   rw_img.vk.base.device = &dev->vk;
   rw_img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   rw_img.sparse_ro_only = false;
   rw_img.plane_count = 1;
   struct agx_va rw_va = {.addr = UINT64_C(0x5100000000), .size_B = 4 * AIL_PAGESIZE};
   rw_img.planes[0].va = &rw_va;
   rw_img.planes[0].addr = rw_va.addr;
   rw_img.planes[0].sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind rw_bind = {
      .resourceOffset = 0,
      .size = 2 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&heap_mem),
      .memoryOffset = 6 * AIL_PAGESIZE,
   };
   VkSparseImageOpaqueMemoryBindInfo rw_info = {
      .image = hk_image_to_handle(&rw_img),
      .bindCount = 1,
      .pBinds = &rw_bind,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   struct agx_va sbuf_va = {.addr = UINT64_C(0x5200000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer sbuf = {0};
   sbuf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   sbuf.vk.base.device = &dev->vk;
   sbuf.vk.size = sbuf_va.size_B;
   sbuf.vk.device_address = sbuf_va.addr;
   sbuf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   sbuf.va = &sbuf_va;
   sbuf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind sbuf_bind = {
      .resourceOffset = 0,
      .size = 2 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&heap_mem),
      .memoryOffset = 10 * AIL_PAGESIZE,
   };
   VkSparseBufferMemoryBindInfo sbuf_info = {
      .buffer = hk_buffer_to_handle(&sbuf),
      .bindCount = 1,
      .pBinds = &sbuf_bind,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &sbuf_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 3. Direct buffer bound AFTER sparse binds on disjoint pages [8..9] ->
    *    still alias_live == 0. */
   struct hk_sparse_direct_bind dir_post = {0};
   hk_sparse_alias_bind_direct(dev, &dir_post, &heap_mem, 8 * AIL_PAGESIZE,
                               2 * AIL_PAGESIZE);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 4. Sub-page straddling direct bind overlapping page 2 (ro_img) escalates
    *    alias_live 0 -> 1 and patches ordinary mid-stream CB barriers! */
   struct hk_cmd_buffer cmd;
   uint32_t mid_word = 0, ro_word = 0;
   register_patch_cmd_dual(dev, &cmd, &mid_word, &ro_word);
   struct hk_sparse_direct_bind dir_straddle = {0};
   hk_sparse_alias_bind_direct(dev, &dir_straddle, &heap_mem,
                               2 * AIL_PAGESIZE - 4, 8);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(mid_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   /* Destroying the overlapping direct bind drops alias_live 1 -> 0. */
   hk_sparse_alias_unbind_direct(dev, &dir_straddle);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 5. Sparse bind overlapping an existing direct image page (page 4) raises
    *    alias_live 0 -> 1, and vkFreeMemory BEFORE vkDestroyImage cleanly
    *    drops alias_live and makes subsequent unbind_direct a safe no-op. */
   rw_bind.resourceOffset = 2 * AIL_PAGESIZE;
   rw_bind.size = AIL_PAGESIZE;
   rw_bind.memoryOffset = 4 * AIL_PAGESIZE;
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_alias_memory_free(dev, &heap_mem);
   assert(p_atomic_read(&heap_mem.sparse_direct_bind_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);
   /* Safe no-op after memory_free cleared bind->mem. */
   hk_sparse_alias_unbind_direct(dev, &dir_buf);
   hk_sparse_alias_unbind_direct(dev, &dir_img);
   hk_sparse_alias_unbind_direct(dev, &dir_post);

   hk_sparse_va_table_fini(dev, &ro_img.planes[0].sparse_va_table);
   hk_sparse_va_table_fini(dev, &rw_img.planes[0].sparse_va_table);
   hk_sparse_va_table_fini(dev, &sbuf.sparse_va_table);
   p_atomic_add(&dev->sparse_alias.active_objects, -3);

   /* 6. Shared BO (AGX_BO_SHARED) with two VkDeviceMemory wrappers: freeing
    *    mem1 preserves mem2's direct range in direct_page_refs. */
   struct agx_bo shared_bo = {
      .handle = 71,
      .uapi_handle = 71,
      .size = 8 * AIL_PAGESIZE,
      .flags = AGX_BO_SHARED,
      .refcnt = 2,
   };
   struct hk_device_memory smem1 = {.bo = &shared_bo};
   struct hk_device_memory smem2 = {.bo = &shared_bo};
   smem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   smem2.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   struct hk_sparse_direct_bind sdir1 = {0}, sdir2 = {0};
   hk_sparse_alias_bind_direct(dev, &sdir1, &smem1, 0, 2 * AIL_PAGESIZE);
   hk_sparse_alias_bind_direct(dev, &sdir2, &smem2, 2 * AIL_PAGESIZE,
                               2 * AIL_PAGESIZE);
   assert(smem1.sparse_bo_owner_epoch != 0);
   assert(smem2.sparse_bo_owner_epoch == smem1.sparse_bo_owner_epoch);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Sparse RO image binds page 4 (disjoint from both) -> alias_live == 0;
    * then binds page 0 (overlaps smem1) and page 2 (overlaps smem2). */
   p_atomic_inc(&dev->sparse_alias.active_objects);
   ro_bind.resourceOffset = 0;
   ro_bind.size = AIL_PAGESIZE;
   ro_bind.memory = hk_device_memory_to_handle(&smem2);
   ro_bind.memoryOffset = 4 * AIL_PAGESIZE;
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   VkSparseMemoryBind smem_ov[2] = {
      {.resourceOffset = AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&smem2),
       .memoryOffset = 0},
      {.resourceOffset = 2 * AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&smem2),
       .memoryOffset = 2 * AIL_PAGESIZE},
   };
   ro_info.bindCount = 2;
   ro_info.pBinds = smem_ov;
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Free smem1 (shared_bo still has refcnt=2): smem2's overlap on page 2 keeps
    * alias_live == 1! */
   hk_sparse_alias_memory_free(dev, &smem1);
   shared_bo.refcnt = 1;
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Unbind page 2 -> no more overlaps -> alias_live drops 1 -> 0. */
   smem_ov[1].memory = VK_NULL_HANDLE;
   ro_info.bindCount = 1;
   ro_info.pBinds = &smem_ov[1];
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   hk_sparse_alias_unbind_direct(dev, &sdir2);
   hk_sparse_va_table_fini(dev, &ro_img.planes[0].sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_sparse_alias_memory_free(dev, &smem2);

   /* 7. Untracked legacy direct bind (has_buffer_binding == true without
    *    hk_sparse_alias_bind_direct) fails closed to whole-BO aliasing. */
   struct agx_bo untracked_bo = {
      .handle = 72,
      .uapi_handle = 72,
      .size = 4 * AIL_PAGESIZE,
   };
   struct hk_device_memory untracked_mem = {
      .bo = &untracked_bo,
      .has_buffer_binding = true,
   };
   untracked_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   p_atomic_inc(&dev->sparse_alias.active_objects);
   ro_bind.resourceOffset = 0;
   ro_bind.size = AIL_PAGESIZE;
   ro_bind.memory = hk_device_memory_to_handle(&untracked_mem);
   ro_bind.memoryOffset = 3 * AIL_PAGESIZE;
   ro_info.bindCount = 1;
   ro_info.pBinds = &ro_bind;
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   hk_sparse_va_table_fini(dev, &ro_img.planes[0].sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_sparse_alias_memory_free(dev, &untracked_mem);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 8. Direct-bind owner registration + transient collect_ro_binds ref on a
    *    shared BO: freeing the sparse-bound owner first must keep the BO entry
    *    alive while the direct-only owner remains, and freeing the final
    *    direct-only owner while a transient ref holds refcnt==2 must retire
    *    the BO entry immediately. */
   struct agx_va sbuf2_va = {.addr = UINT64_C(0x5300000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer sbuf2 = {0};
   sbuf2.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   sbuf2.vk.base.device = &dev->vk;
   sbuf2.vk.size = sbuf2_va.size_B;
   sbuf2.vk.device_address = sbuf2_va.addr;
   sbuf2.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   sbuf2.va = &sbuf2_va;
   simple_mtx_init(&sbuf2.ro_shadow_lock, mtx_plain);
   sbuf2.ro_shadow_lock_init = true;
   sbuf2.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo *shared_bo2 = calloc(1, sizeof(*shared_bo2));
   assert(shared_bo2 != NULL);
   shared_bo2->dev = &dev->dev;
   shared_bo2->handle = 73;
   shared_bo2->uapi_handle = 73;
   shared_bo2->size = 4 * AIL_PAGESIZE;
   shared_bo2->flags = AGX_BO_SHARED | AGX_BO_SHAREABLE;
   p_atomic_set(&shared_bo2->refcnt, 2); /* dmem_sparse, dmem_direct */

   struct hk_device_memory dmem_sparse = {.bo = shared_bo2};
   struct hk_device_memory dmem_direct = {.bo = shared_bo2};
   dmem_sparse.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   dmem_direct.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind dsparse_bind = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&dmem_sparse),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo sbuf2_info = {
      .buffer = hk_buffer_to_handle(&sbuf2),
      .bindCount = 1,
      .pBinds = &dsparse_bind,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &sbuf2_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);
   assert(dmem_sparse.sparse_bo_owner_epoch != 0);

   struct hk_sparse_direct_bind ddir_only = {0};
   hk_sparse_alias_bind_direct(dev, &ddir_only, &dmem_direct, 2 * AIL_PAGESIZE,
                               AIL_PAGESIZE);
   assert(dmem_direct.sparse_bo_owner_epoch ==
          dmem_sparse.sparse_bo_owner_epoch);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Free sparse-bound owner first -> direct-only sibling keeps entry alive. */
   hk_sparse_alias_memory_free(dev, &dmem_sparse);
   agx_bo_unreference(&dev->dev, dmem_sparse.bo);
   assert(dmem_sparse.sparse_bo_owner_epoch == 0);
   assert(p_atomic_read(&shared_bo2->refcnt) == 1);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);

   struct util_dynarray ro_ops = UTIL_DYNARRAY_INIT;
   struct util_dynarray ro_refs = UTIL_DYNARRAY_INIT;
   assert(hk_sparse_alias_collect_ro_binds(
      dev, &sbuf2, sbuf2_va.addr + dev->dev.sparse_ro_offset, sbuf2_va.size_B,
      &ro_ops, &ro_refs));
   assert(util_dynarray_num_elements(&ro_ops, struct drm_asahi_gem_bind_op) == 1);
   assert(util_dynarray_num_elements(&ro_refs, struct agx_bo *) == 1);
   assert(p_atomic_read(&shared_bo2->refcnt) == 2);

   /* Free final direct-only owner while transient ref holds refcnt==2 -> must
    * retire immediately despite transient BO ref. */
   hk_sparse_alias_memory_free(dev, &dmem_direct);
   assert(dmem_direct.sparse_bo_owner_epoch == 0);
   assert(p_atomic_read(&dmem_direct.sparse_direct_bind_live) == 0);
   assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 0);
   agx_bo_unreference(&dev->dev, dmem_direct.bo);
   assert(p_atomic_read(&shared_bo2->refcnt) == 1);

   const unsigned freed_before2 = p_atomic_read(&g_bo_freed_count);
   util_dynarray_foreach(&ro_refs, struct agx_bo *, bo_ptr)
      agx_bo_unreference(&dev->dev, *bo_ptr);
   assert(p_atomic_read(&g_bo_freed_count) == freed_before2 + 1);
   util_dynarray_fini(&ro_ops);
   util_dynarray_fini(&ro_refs);

   ro_ops = UTIL_DYNARRAY_INIT;
   ro_refs = UTIL_DYNARRAY_INIT;
   assert(hk_sparse_alias_collect_ro_binds(
      dev, &sbuf2, sbuf2_va.addr + dev->dev.sparse_ro_offset, sbuf2_va.size_B,
      &ro_ops, &ro_refs));
   assert(util_dynarray_num_elements(&ro_ops, struct drm_asahi_gem_bind_op) == 0);
   assert(util_dynarray_num_elements(&ro_refs, struct agx_bo *) == 0);
   util_dynarray_fini(&ro_ops);
   util_dynarray_fini(&ro_refs);

   hk_sparse_alias_unbind_direct(dev, &ddir_only);
   hk_sparse_va_table_fini(dev, &sbuf2.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   simple_mtx_destroy(&sbuf2.ro_shadow_lock);

   destroy_test_device(dev);
}

static void
test_sparse_ro_only_tile_aliasing_and_writable_negatives(void)
{
   struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
   struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_bo tile_bo = {
      .handle = 80,
      .uapi_handle = 80,
      .size = 16 * AIL_PAGESIZE,
   };
   struct hk_device_memory tile_mem = {.bo = &tile_bo};
   tile_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   struct hk_image ro1 = {0}, ro2 = {0}, rw1 = {0};
   struct agx_va ro1_va = {.addr = UINT64_C(0x6000000000), .size_B = 8 * AIL_PAGESIZE};
   struct agx_va ro2_va = {.addr = UINT64_C(0x6100000000), .size_B = 8 * AIL_PAGESIZE};
   struct agx_va rw1_va = {.addr = UINT64_C(0x6200000000), .size_B = 8 * AIL_PAGESIZE};
   struct hk_image *imgs[3] = {&ro1, &ro2, &rw1};
   struct agx_va *vas[3] = {&ro1_va, &ro2_va, &rw1_va};
   bool ro_flags[3] = {true, true, false};
   for (unsigned i = 0; i < 3; ++i) {
      imgs[i]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
      imgs[i]->vk.base.device = &dev->vk;
      imgs[i]->vk.create_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
      imgs[i]->sparse_ro_only = ro_flags[i];
      imgs[i]->plane_count = 1;
      imgs[i]->planes[0].va = vas[i];
      imgs[i]->planes[0].addr = vas[i]->addr;
      imgs[i]->planes[0].sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);
   }

   /* 1. Single sparse_ro_only image aliasing page 0 across 3 virtual tiles
    *    (shared fallback/clear tile): alias_live stays 0, opt_img_alias_live
    *    stays 0, ro_shadow_live and ro_shadow_writable_live stay 0,
    *    sparse_ro_img_alias_live rises 0 -> 1, and NO alias sites are patched
    *    (writes to sparse_ro_only images self-flush via sparse_ro_xfer_write). */
   struct hk_cmd_buffer cmd;
   uint32_t mid_word = 0, ro_word = 0, opt_word = 0;
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);

   VkSparseMemoryBind fallback_binds[3] = {
      {.resourceOffset = 0, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
      {.resourceOffset = 2 * AIL_PAGESIZE, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
   };
   VkSparseImageOpaqueMemoryBindInfo ro1_info = {
      .image = hk_image_to_handle(&ro1),
      .bindCount = 3,
      .pBinds = fallback_binds,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro1_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
   assert(ro_word == 0x60000160u);
   assert(opt_word == 0x60000160u);
   assert(mid_word == 0x60000160u);

   /* 2. Cross-image sharing between two sparse_ro_only images also keeps
    *    alias_live == 0, opt_img_alias_live == 0, ro_shadow_writable_live == 0,
    *    and sparse_ro_img_alias_live == 1. */
   VkSparseMemoryBind ro2_bind = {
      .resourceOffset = 0, .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0,
   };
   VkSparseImageOpaqueMemoryBindInfo ro2_info = {
      .image = hk_image_to_handle(&ro2),
      .bindCount = 1,
      .pBinds = &ro2_bind,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &ro2_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
   assert(ro_word == 0x60000160u);
   assert(opt_word == 0x60000160u);
   assert(mid_word == 0x60000160u);

   /* 3. Optimal writable sparse image binding page 0 shared ONLY with optimal
    *    sparse images raises opt_img_alias_live 0 -> 1 (keeping alias_live == 0)
    *    and patches HK_ALIAS_SITE_OPT_IMG without patching pure-SSBO mid_word! */
   VkSparseMemoryBind rw1_bind = {
      .resourceOffset = 0, .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0,
   };
   VkSparseImageOpaqueMemoryBindInfo rw1_info = {
      .image = hk_image_to_handle(&rw1),
      .bindCount = 1,
      .pBinds = &rw1_bind,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw1_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(opt_word == dev->host_alias.flush_word);
   assert(ro_word == 0x60000160u);
   assert(mid_word == 0x60000160u);
   cleanup_patch_cmd(dev, &cmd);

   /* 4. Unbinding rw1 while ro1 & ro2 still share page 0 must drop
    *    opt_img_alias_live 1 -> 0 AND smoothly hold/re-raise
    *    sparse_ro_img_alias_live == 1 without patching ro_word. */
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);
   rw1_bind.memory = VK_NULL_HANDLE;
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw1_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
   assert(mid_word == 0x60000160u);
   assert(ro_word == 0x60000160u);
   assert(opt_word == 0x60000160u);
   cleanup_patch_cmd(dev, &cmd);

   /* 5. Optimal writable sparse image aliasing two of its own tiles on page 5
    *    raises opt_img_alias_live 0 -> 1 (alias_live stays 0); a LINEAR
    *    writable sparse image aliasing two of its own tiles escalates
    *    alias_live 0 -> 1! */
   VkSparseMemoryBind rw1_self[2] = {
      {.resourceOffset = 0, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 5 * AIL_PAGESIZE},
      {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 5 * AIL_PAGESIZE},
   };
   rw1_info.bindCount = 2;
   rw1_info.pBinds = rw1_self;
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw1_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);

   hk_sparse_va_table_fini(dev, &rw1.planes[0].sparse_va_table);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);

   rw1.vk.tiling = VK_IMAGE_TILING_LINEAR;
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);
   assert(hk_sparse_image_opaque_bind_memory(dev, &rw1_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(mid_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   hk_sparse_va_table_fini(dev, &rw1.planes[0].sparse_va_table);
   rw1.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);

   /* 6. NEGATIVE: sparse buffer binding onto page 0 shared with sparse_ro_only
    *    images MUST escalate alias_live 0 -> 1, and destroying the sparse
    *    buffer drops alias_live 1 -> 0 while re-raising
    *    sparse_ro_img_alias_live == 1 without raising ro_shadow_writable_live! */
   struct agx_va sbuf_va = {.addr = UINT64_C(0x6300000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer sbuf = {0};
   sbuf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   sbuf.vk.base.device = &dev->vk;
   sbuf.vk.size = sbuf_va.size_B;
   sbuf.vk.device_address = sbuf_va.addr;
   sbuf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   sbuf.va = &sbuf_va;
   sbuf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind sbuf_ov = {
      .resourceOffset = 0, .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo sbuf_info = {
      .buffer = hk_buffer_to_handle(&sbuf),
      .bindCount = 1,
      .pBinds = &sbuf_ov,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &sbuf_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Register a CB while sparse_ro_img_alias_live dropped to 0 and verify
    * va_table_fini on sbuf transitions cleanly to sparse_ro_img_alias_live == 1
    * without patching ro_word or mid_word. */
   register_patch_cmd_dual(dev, &cmd, &mid_word, &ro_word);
   hk_sparse_va_table_fini(dev, &sbuf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
   assert(mid_word == 0x60000160u);
   assert(ro_word == 0x60000160u);
   cleanup_patch_cmd(dev, &cmd);

   /* 7. NEGATIVE: direct buffer binding onto page 0 of tile_mem MUST escalate
    *    alias_live 0 -> 1; unbinding drops alias_live 1 -> 0 while keeping
    *    sparse_ro_img_alias_live == 1. */
   struct hk_sparse_direct_bind dir_ov = {0};
   hk_sparse_alias_bind_direct(dev, &dir_ov, &tile_mem, 0, AIL_PAGESIZE);
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_sparse_alias_unbind_direct(dev, &dir_ov);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);

   /* 8. Unbinding all remaining RO aliased tiles drops sparse_ro_img_alias_live
    *    1 -> 0. */
   hk_sparse_va_table_fini(dev, &ro1.planes[0].sparse_va_table);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);
   hk_sparse_va_table_fini(dev, &ro2.planes[0].sparse_va_table);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);

   p_atomic_add(&dev->sparse_alias.active_objects, -3);
   hk_sparse_alias_memory_free(dev, &tile_mem);
   destroy_test_device(dev);
}

static void
test_image_sparse_ro_only_usage_classification(void)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);

   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.supported_features.sparseBinding = true;
   pdev->vk.properties.framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   const struct {
      VkFormat format;
      VkImageUsageFlags usage;
      VkImageUsageFlags stencil_usage;
      bool expect_ro_only;
   } cases[] = {
      /* TRANSFER_DST adds COLOR_ATTACHMENT internally in hk_image_init(), but
       * sparse_ro_only must reflect the original app usage! */
      {VK_FORMAT_R16G16_SFLOAT,
       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
          VK_IMAGE_USAGE_SAMPLED_BIT,
       0, true},
      {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, 0, true},
      {VK_FORMAT_R8G8B8A8_UNORM,
       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, true},
      /* Any writable/attachment/host usage MUST clear sparse_ro_only. */
      {VK_FORMAT_R8G8_UNORM,
       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
       0, false},
      {VK_FORMAT_R8G8B8A8_UNORM,
       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
       0, false},
      {VK_FORMAT_D32_SFLOAT,
       VK_IMAGE_USAGE_SAMPLED_BIT |
          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
       0, false},
      {VK_FORMAT_R8G8B8A8_UNORM,
       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
          VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
       0, false},
      /* Stencil usage adding STORAGE_BIT on depth/stencil clears sparse_ro_only. */
      {VK_FORMAT_D32_SFLOAT_S8_UINT,
       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkImageStencilUsageCreateInfo stencil_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = cases[i].stencil_usage,
      };
      VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = cases[i].stencil_usage ? &stencil_ci : NULL,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = cases[i].format,
         .extent = {256, 256, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = cases[i].usage,
      };
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->sparse_ro_only == cases[i].expect_ro_only);
      /* Non-sparse image: hk_image_is_sparse_ro_only() must be false. */
      assert(!hk_image_is_sparse_ro_only(img));
      /* With SPARSE_BINDING_BIT: matches sparse_ro_only exactly. */
      img->vk.create_flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      assert(hk_image_is_sparse_ro_only(img) == cases[i].expect_ro_only);
      img->vk.create_flags &= ~VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      hk_DestroyImage(device, img_h, NULL);
   }

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(dev);
   free(pdev);
}

static void
test_failed_bo_bind_preserves_sparse_va_table_for_ro_shadow(void)
{
   /* 1. Failed new bind on a lazy-RO-shadow residency buffer must NOT leave
    *    the uncommitted page in sparse_va_table, so a later RO-shadow
    *    promotion replays only the committed RW mappings. */
   {
      struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
      struct hk_device *dev = make_test_device(&fill, &zero);

      struct agx_va va = {
         .addr = UINT64_C(0x4a00000000),
         .size_B = 4 * AIL_PAGESIZE,
      };
      struct hk_buffer buf = {0};
      buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf.vk.base.device = &dev->vk;
      buf.vk.size = va.size_B;
      buf.vk.device_address = va.addr;
      buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                            VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      buf.va = &va;
      simple_mtx_init(&buf.ro_shadow_lock, mtx_plain);
      buf.ro_shadow_lock_init = true;
      buf.sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);

      struct agx_bo bo0 = {.handle = 80, .uapi_handle = 80, .size = 2 * AIL_PAGESIZE};
      struct agx_bo bo1 = {.handle = 81, .uapi_handle = 81, .size = 2 * AIL_PAGESIZE};
      struct hk_device_memory mem0 = {.bo = &bo0};
      struct hk_device_memory mem1 = {.bo = &bo1};
      mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
      mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

      VkSparseMemoryBind b0 = {
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem0),
         .memoryOffset = 0,
      };
      VkSparseBufferMemoryBindInfo info = {
         .buffer = hk_buffer_to_handle(&buf),
         .bindCount = 1,
         .pBinds = &b0,
      };
      assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
      assert(!buf.ro_shadow_active);

      /* Bind page 1 -> mem1 fails in bo_bind(). */
      VkSparseMemoryBind b1 = {
         .resourceOffset = AIL_PAGESIZE,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem1),
         .memoryOffset = 0,
      };
      info.pBinds = &b1;
      g_fail_next_bind = true;
      assert(hk_sparse_buffer_bind_memory(dev, &info) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(p_atomic_read(&dev->alias_live) == 1);
      assert(p_atomic_read(&dev->sparse_alias.overflowed) == 1);
      assert(!buf.ro_shadow_active);

      /* Promote RO shadow: must replay zero_bo + page 0 (bo0) ONLY, never bo1. */
      assert(hk_buffer_ensure_ro_shadow(dev, &buf) == VK_SUCCESS);
      assert(g_last_bind_op_count == 2);
      assert(g_last_bind_ops[0].handle == zero.uapi_handle);
      assert(g_last_bind_ops[0].addr == va.addr + dev->dev.sparse_ro_offset);
      assert(g_last_bind_ops[1].handle == bo0.uapi_handle);
      assert(g_last_bind_ops[1].addr == va.addr + dev->dev.sparse_ro_offset);
      assert(g_last_bind_ops[1].range == AIL_PAGESIZE);

      hk_device_va_alias_put(dev);
      simple_mtx_destroy(&buf.ro_shadow_lock);
      destroy_test_device(dev);
   }

   /* 2. Failed overwrite (mem0 -> mem1) AND failed unbind (mem0 -> NULL) must
    *    keep mem0's slot AND bo_entry intact so RO shadow still maps mem0. */
   for (unsigned unbind = 0; unbind < 2; ++unbind) {
      struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
      struct hk_device *dev = make_test_device(&fill, &zero);

      struct agx_va va = {
         .addr = UINT64_C(0x4b00000000),
         .size_B = 4 * AIL_PAGESIZE,
      };
      struct hk_buffer buf = {0};
      buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf.vk.base.device = &dev->vk;
      buf.vk.size = va.size_B;
      buf.vk.device_address = va.addr;
      buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                            VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      buf.va = &va;
      simple_mtx_init(&buf.ro_shadow_lock, mtx_plain);
      buf.ro_shadow_lock_init = true;
      buf.sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);

      struct agx_bo bo0 = {.handle = 82, .uapi_handle = 82, .size = 2 * AIL_PAGESIZE};
      struct agx_bo bo1 = {.handle = 83, .uapi_handle = 83, .size = 2 * AIL_PAGESIZE};
      struct hk_device_memory mem0 = {.bo = &bo0};
      struct hk_device_memory mem1 = {.bo = &bo1};
      mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
      mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

      VkSparseMemoryBind b0 = {
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem0),
         .memoryOffset = 0,
      };
      VkSparseBufferMemoryBindInfo info = {
         .buffer = hk_buffer_to_handle(&buf),
         .bindCount = 1,
         .pBinds = &b0,
      };
      assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);

      VkSparseMemoryBind fail_op = {
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = unbind ? VK_NULL_HANDLE : hk_device_memory_to_handle(&mem1),
         .memoryOffset = 0,
      };
      info.pBinds = &fail_op;
      g_fail_next_bind = true;
      assert(hk_sparse_buffer_bind_memory(dev, &info) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      /* bo0 must still be live in sa->bo_table (and bo1 cleaned up). */
      assert(p_atomic_read(&dev->sparse_alias.bo_entries_live) == 1);

      /* Promoting RO shadow must still bind bo0 at page 0. */
      assert(hk_buffer_ensure_ro_shadow(dev, &buf) == VK_SUCCESS);
      assert(g_last_bind_op_count == 2);
      assert(g_last_bind_ops[0].handle == zero.uapi_handle);
      assert(g_last_bind_ops[1].handle == bo0.uapi_handle);
      assert(g_last_bind_ops[1].addr == va.addr + dev->dev.sparse_ro_offset);
      assert(g_last_bind_ops[1].range == AIL_PAGESIZE);

      hk_device_va_alias_put(dev);
      simple_mtx_destroy(&buf.ro_shadow_lock);
      destroy_test_device(dev);
   }

   /* 3. Same-batch unbind + rebind of the sole page of a BO (and same-batch
    *    self-alias failure cleanup) keeps pin_count and chunks balanced. */
   {
      struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
      struct hk_device *dev = make_test_device(&fill, &zero);

      struct agx_va va = {
         .addr = UINT64_C(0x4c00000000),
         .size_B = 4 * AIL_PAGESIZE,
      };
      struct hk_buffer buf = {0};
      buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf.vk.base.device = &dev->vk;
      buf.vk.size = va.size_B;
      buf.vk.device_address = va.addr;
      buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                            VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      buf.va = &va;
      simple_mtx_init(&buf.ro_shadow_lock, mtx_plain);
      buf.ro_shadow_lock_init = true;
      buf.sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);

      struct agx_bo bo0 = {.handle = 84, .uapi_handle = 84, .size = 2 * AIL_PAGESIZE};
      struct hk_device_memory mem0 = {.bo = &bo0};
      mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

      VkSparseMemoryBind init_bind = {
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem0),
         .memoryOffset = 0,
      };
      VkSparseBufferMemoryBindInfo info = {
         .buffer = hk_buffer_to_handle(&buf),
         .bindCount = 1,
         .pBinds = &init_bind,
      };
      assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);

      /* Unbind page 0 (last page in chunk 0 and sole bound page of bo0), then
       * rebind bo0 page 1 at VA page 2 in the same bind call. */
      VkSparseMemoryBind bounce[2] = {
         {.resourceOffset = 0, .size = AIL_PAGESIZE, .memory = VK_NULL_HANDLE},
         {.resourceOffset = 2 * AIL_PAGESIZE,
          .size = AIL_PAGESIZE,
          .memory = hk_device_memory_to_handle(&mem0),
          .memoryOffset = AIL_PAGESIZE},
      };
      info.bindCount = 2;
      info.pBinds = bounce;
      assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
      assert(p_atomic_read(&dev->alias_live) == 0);

      assert(hk_buffer_ensure_ro_shadow(dev, &buf) == VK_SUCCESS);
      assert(g_last_bind_op_count == 2);
      assert(g_last_bind_ops[0].handle == zero.uapi_handle);
      assert(g_last_bind_ops[1].handle == bo0.uapi_handle);
      assert(g_last_bind_ops[1].addr ==
             va.addr + dev->dev.sparse_ro_offset + 2 * AIL_PAGESIZE);
      assert(g_last_bind_ops[1].offset == AIL_PAGESIZE);

      hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
      p_atomic_dec(&dev->sparse_alias.active_objects);
      hk_device_ro_shadow_writable_put(dev);
      hk_device_ro_shadow_put(dev);
      simple_mtx_destroy(&buf.ro_shadow_lock);
      destroy_test_device(dev);
   }

   /* 4. Two-phase buffer bind interaction with RO-aliased sparse images:
    *    unbinding a sparse buffer via commit_buffer() drops alias_live 1 -> 0
    *    and re-raises sparse_ro_img_alias_live 0 -> 1 cleanly (leaving
    *    ro_shadow_live == 0 and ro_shadow_writable_live == 0), and a failed
    *    bo_bind() onto an RO-aliased page (abort_buffer) restores
    *    ro_alias_events while failing safe via overflow. */
   {
      struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
      struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
      struct hk_device *dev = make_test_device(&fill, &zero);

      struct agx_bo tile_bo = {
         .handle = 85,
         .uapi_handle = 85,
         .size = 4 * AIL_PAGESIZE,
      };
      struct hk_device_memory tile_mem = {.bo = &tile_bo};
      tile_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

      struct hk_image ro1 = {0};
      struct agx_va ro1_va = {.addr = UINT64_C(0x4d00000000), .size_B = 4 * AIL_PAGESIZE};
      ro1.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      ro1.vk.base.device = &dev->vk;
      ro1.vk.create_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
      ro1.sparse_ro_only = true;
      ro1.plane_count = 1;
      ro1.planes[0].va = &ro1_va;
      ro1.planes[0].addr = ro1_va.addr;
      ro1.planes[0].sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);

      VkSparseMemoryBind ro_binds[2] = {
         {.resourceOffset = 0, .size = AIL_PAGESIZE,
          .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
         {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE,
          .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
      };
      VkSparseImageOpaqueMemoryBindInfo ro_info = {
         .image = hk_image_to_handle(&ro1),
         .bindCount = 2,
         .pBinds = ro_binds,
      };
      assert(hk_sparse_image_opaque_bind_memory(dev, &ro_info) == VK_SUCCESS);
      assert(p_atomic_read(&dev->alias_live) == 0);
      assert(p_atomic_read(&dev->ro_shadow_live) == 0);
      assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
      assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);

      struct agx_va sbuf_va = {.addr = UINT64_C(0x4e00000000), .size_B = 4 * AIL_PAGESIZE};
      struct hk_buffer sbuf = {0};
      sbuf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      sbuf.vk.base.device = &dev->vk;
      sbuf.vk.size = sbuf_va.size_B;
      sbuf.vk.device_address = sbuf_va.addr;
      sbuf.vk.create_flags =
         VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      sbuf.va = &sbuf_va;
      simple_mtx_init(&sbuf.ro_shadow_lock, mtx_plain);
      sbuf.ro_shadow_lock_init = true;
      sbuf.sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);

      /* Bind sbuf page 0 -> tile_bo page 0: escalates alias_live 0 -> 1. */
      VkSparseMemoryBind buf_op = {
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&tile_mem),
         .memoryOffset = 0,
      };
      VkSparseBufferMemoryBindInfo sbuf_info = {
         .buffer = hk_buffer_to_handle(&sbuf),
         .bindCount = 1,
         .pBinds = &buf_op,
      };
      assert(hk_sparse_buffer_bind_memory(dev, &sbuf_info) == VK_SUCCESS);
      assert(p_atomic_read(&dev->alias_live) == 1);
      assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);

      /* Unbind via hk_sparse_buffer_bind_memory (commit_buffer): drops
       * alias_live 1 -> 0 and re-raises sparse_ro_img_alias_live 0 -> 1
       * without patching HK_ALIAS_SITE_RO_SHADOW sites. */
      struct hk_cmd_buffer cmd;
      uint32_t mid_word = 0, ro_word = 0;
      register_patch_cmd_dual(dev, &cmd, &mid_word, &ro_word);
      buf_op.memory = VK_NULL_HANDLE;
      assert(hk_sparse_buffer_bind_memory(dev, &sbuf_info) == VK_SUCCESS);
      assert(p_atomic_read(&dev->alias_live) == 0);
      assert(p_atomic_read(&dev->ro_shadow_live) == 0);
      assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
      assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
      assert(ro_word == 0x60000160u);
      assert(mid_word == 0x60000160u);
      cleanup_patch_cmd(dev, &cmd);

      /* Failed bo_bind() rebinding tile_bo page 0 aborts cleanly: restores
       * ro_alias_events (sparse_ro_img_alias_live == 1), sets overflow
       * (alias_live == 1), and leaves sbuf->sparse_va_table empty. */
      buf_op.memory = hk_device_memory_to_handle(&tile_mem);
      g_fail_next_bind = true;
      assert(hk_sparse_buffer_bind_memory(dev, &sbuf_info) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(p_atomic_read(&dev->alias_live) == 1);
      assert(p_atomic_read(&dev->sparse_alias.overflowed) == 1);
      assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
      assert(hk_buffer_ensure_ro_shadow(dev, &sbuf) == VK_SUCCESS);
      assert(g_last_bind_op_count == 1);
      assert(g_last_bind_ops[0].handle == zero.uapi_handle);

      hk_device_va_alias_put(dev);
      simple_mtx_destroy(&sbuf.ro_shadow_lock);
      hk_sparse_va_table_fini(dev, &ro1.planes[0].sparse_va_table);
      p_atomic_add(&dev->sparse_alias.active_objects, -1);
      assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);
      destroy_test_device(dev);
   }
}

static void
test_lazy_storage_promotion_and_opt_img_alias_scoping(void)
{
   /* 1. Usage classification for single-VA sparse images:
    *    - TRANSFER_SRC|DST|SAMPLED|STORAGE with OPTIMAL tiling gets
    *      sparse_lazy_storage_ro = true and starts with sparse_ro_only == 1.
    *    - COLOR_ATTACHMENT, DEPTH_STENCIL_ATTACHMENT, HOST_TRANSFER,
    *      LINEAR tiling, and capture/replay images do NOT. */
   {
      struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
      struct hk_instance instance = {0};
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      assert(pdev && dev);

      pdev->dev.chip = AGX_CHIP_G17S;
      pdev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
      pdev->dev.sparse_ro_offset = UINT64_C(1) << 39;
      pdev->vk.properties.maxImageDimension3D = 2048;
      pdev->vk.supported_features.sparseBinding = true;
      pdev->vk.supported_features.sparseResidencyImage2D = true;
      pdev->vk.supported_features.sparseResidencyAliased = true;
      pdev->vk.properties.framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
      pdev->vk.properties.framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT;
      pdev->vk.properties.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT;
      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
      pdev->vk.instance = &instance.vk;

      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      dev->dev.zero_bo = &zero;
      dev->dev.ops.bo_bind = stub_bo_bind;
      dev->dev.guard_size = AIL_PAGESIZE;
      dev->dev.main_heap_size = UINT64_C(0x40000000);
      simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
      util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x100000000),
                         UINT64_C(0x40000000));
      util_vma_heap_init(&dev->dev.replay_heap, UINT64_C(0x200000000),
                         UINT64_C(0x10000000));
      dev->dev.replay_heap_initialized = true;
      dev->sparse_fill = &fill;
      dev->host_alias.dynamic = true;
      dev->host_alias.flush_word = 0x6000157cu;
      simple_mtx_init(&dev->host_alias.lock, mtx_plain);
      simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
      list_inithead(&dev->host_alias.cmd_buffers);
      u_rwlock_init(&dev->host_alias.patch_lock);
      hk_sparse_alias_init(&dev->sparse_alias);
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      VkDevice device = hk_device_to_handle(dev);

      const VkImageCreateFlags sparse_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;

      const struct {
         VkImageCreateFlags flags;
         VkFormat format;
         VkImageTiling tiling;
         VkImageUsageFlags usage;
         bool expect_ro;
         bool expect_lazy;
      } cases[] = {
         {sparse_flags, VK_FORMAT_R8G8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          true, true},
         {sparse_flags, VK_FORMAT_R8G8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_STORAGE_BIT, true, true},
         /* Pure RO sparse image: sparse_ro_only == 1, NOT lazy (never promotes). */
         {sparse_flags, VK_FORMAT_R8G8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_SAMPLED_BIT,
          true, false},
         /* Attachment or host-transfer usage cannot be lazy-RO. */
         {sparse_flags, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
          false, false},
         {sparse_flags, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
             VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
          false, false},
         /* Capture/replay disables single-VA sparse -> not lazy-RO. */
         {sparse_flags |
             VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
          VK_FORMAT_R8G8_UNORM, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          false, false},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         VkImageCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .flags = cases[i].flags,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = cases[i].format,
            .extent = {512, 512, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = cases[i].tiling,
            .usage = cases[i].usage,
         };
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         assert(hk_image_is_sparse_ro_only(img) == cases[i].expect_ro);
         assert(img->sparse_lazy_storage_ro == cases[i].expect_lazy);
         hk_DestroyImage(device, img_h, NULL);
      }
      assert(p_atomic_read(&dev->alias_live) == 0);
      assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
      assert(p_atomic_read(&dev->ro_shadow_live) == 0);

      hk_sparse_alias_fini(&dev->sparse_alias);
      u_rwlock_destroy(&dev->host_alias.patch_lock);
      simple_mtx_destroy(&dev->host_alias.cmd_lock);
      simple_mtx_destroy(&dev->host_alias.lock);
      util_vma_heap_finish(&dev->dev.replay_heap);
      util_vma_heap_finish(&dev->dev.main_heap);
      simple_mtx_destroy(&dev->dev.vma_lock);
      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&pdev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      free(dev);
      free(pdev);
   }

   /* 2. End-to-end promotion + optimal-image alias scoping + escalation:
    *    - Two lazy-storage OPTIMAL sparse images sharing a fallback tile keep
    *      alias_live == 0, opt_img_alias_live == 0, ro_shadow_live == 1.
    *    - Promoting image 1 via hk_sparse_alias_promote_image_rw() atomically
    *      clears sparse_ro_only 1 -> 0, drops ro_shadow_live 1 -> 0, raises
    *      opt_img_alias_live 0 -> 1 while keeping alias_live == 0, and patches
    *      ONLY HK_ALIAS_SITE_OPT_IMG (leaving mid_word == 0x60000160u).
    *    - Binding a sparse buffer or direct bind onto the shared page escalates
    *      alias_live 0 -> 1 and patches mid_word; unbinding drops alias_live
    *      1 -> 0 while holding/re-raising opt_img_alias_live == 1.
    *    - Tearing down both images drops opt_img_alias_live 1 -> 0 cleanly. */
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_bo tile_bo = {
      .handle = 90,
      .uapi_handle = 90,
      .size = 8 * AIL_PAGESIZE,
   };
   struct hk_device_memory tile_mem = {.bo = &tile_bo};
   tile_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   struct hk_image lazy1 = {0}, lazy2 = {0};
   struct agx_va va1 = {.addr = UINT64_C(0x7000000000), .size_B = 4 * AIL_PAGESIZE};
   struct agx_va va2 = {.addr = UINT64_C(0x7100000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_image *imgs[2] = {&lazy1, &lazy2};
   struct agx_va *vas[2] = {&va1, &va2};
   for (unsigned i = 0; i < 2; ++i) {
      imgs[i]->vk.base.type = VK_OBJECT_TYPE_IMAGE;
      imgs[i]->vk.base.device = &dev->vk;
      imgs[i]->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      imgs[i]->vk.create_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
      imgs[i]->vk.usage =
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      imgs[i]->sparse_ro_only = 1u;
      imgs[i]->sparse_lazy_storage_ro = true;
      imgs[i]->plane_count = 1;
      imgs[i]->planes[0].va = vas[i];
      imgs[i]->planes[0].addr = vas[i]->addr;
      imgs[i]->planes[0].sparse_alias_tracked = true;
      p_atomic_inc(&dev->sparse_alias.active_objects);
   }

   struct hk_cmd_buffer cmd;
   uint32_t mid_word = 0, ro_word = 0, opt_word = 0;
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);

   /* Share page 0 across two virtual tiles of lazy1 and one tile of lazy2. */
   VkSparseMemoryBind b1[2] = {
      {.resourceOffset = 0, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE, .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0},
   };
   VkSparseImageOpaqueMemoryBindInfo info1 = {
      .image = hk_image_to_handle(&lazy1),
      .bindCount = 2,
      .pBinds = b1,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &info1) == VK_SUCCESS);

   VkSparseMemoryBind b2 = {
      .resourceOffset = 0, .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0,
   };
   VkSparseImageOpaqueMemoryBindInfo info2 = {
      .image = hk_image_to_handle(&lazy2),
      .bindCount = 1,
      .pBinds = &b2,
   };
   assert(hk_sparse_image_opaque_bind_memory(dev, &info2) == VK_SUCCESS);

   assert(hk_image_is_sparse_ro_only(&lazy1));
   assert(hk_image_is_sparse_ro_only(&lazy2));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 1);
   assert(ro_word == 0x60000160u);
   assert(opt_word == 0x60000160u);
   assert(mid_word == 0x60000160u);

   /* Promote lazy1 on first STORAGE_IMAGE descriptor write:
    * - sparse_ro_only drops 1 -> 0 on lazy1 (lazy2 stays 1).
    * - sparse_ro_img_alias_live drops 1 -> 0.
    * - opt_img_alias_live rises 0 -> 1, patching opt_word ONLY.
    * - alias_live stays 0 and mid_word / ro_word stay 0x60000160u. */
   hk_sparse_alias_promote_image_rw(dev, &lazy1);
   assert(!hk_image_is_sparse_ro_only(&lazy1));
   assert(hk_image_is_sparse_ro_only(&lazy2));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);
   assert(opt_word == dev->host_alias.flush_word);
   assert(ro_word == 0x60000160u);
   assert(mid_word == 0x60000160u);

   /* Idempotent repeat promotion is a safe no-op. */
   hk_sparse_alias_promote_image_rw(dev, &lazy1);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);

   /* Escalate with a sparse buffer overlapping page 0 -> alias_live 0 -> 1
    * patches mid_word; destroying sparse buffer drops alias_live 1 -> 0 and
    * restores opt_img_alias_live == 1. */
   struct agx_va sbuf_va = {.addr = UINT64_C(0x7200000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer sbuf = {0};
   sbuf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   sbuf.vk.base.device = &dev->vk;
   sbuf.vk.size = sbuf_va.size_B;
   sbuf.vk.device_address = sbuf_va.addr;
   sbuf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   sbuf.va = &sbuf_va;
   sbuf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   VkSparseMemoryBind sb = {
      .resourceOffset = 0, .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&tile_mem), .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo sinfo = {
      .buffer = hk_buffer_to_handle(&sbuf),
      .bindCount = 1,
      .pBinds = &sb,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &sinfo) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(mid_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   hk_sparse_va_table_fini(dev, &sbuf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);

   /* Direct bind on page 0 escalates alias_live 0 -> 1; unbind drops back to
    * alias_live == 0, opt_img_alias_live == 1. */
   struct hk_sparse_direct_bind db = {0};
   hk_sparse_alias_bind_direct(dev, &db, &tile_mem, 0, AIL_PAGESIZE);
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_sparse_alias_unbind_direct(dev, &db);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 1);

   /* Destroying lazy1 drops opt_img_alias_live 1 -> 0 (lazy2 only has 1 tile
    * on page 0, so sparse_ro_img_alias_live stays 0 too). */
   hk_sparse_va_table_fini(dev, &lazy1.planes[0].sparse_va_table);
   assert(p_atomic_read(&dev->opt_img_alias_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->sparse_ro_img_alias_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);

   hk_sparse_va_table_fini(dev, &lazy2.planes[0].sparse_va_table);
   p_atomic_add(&dev->sparse_alias.active_objects, -2);
   hk_sparse_alias_memory_free(dev, &tile_mem);
   destroy_test_device(dev);
}

static void
test_ro_shadow_writable_usage_classification_and_isolation(void)
{
   struct agx_bo fill = {.handle = 1, .uapi_handle = 1, .size = AIL_PAGESIZE};
   struct agx_bo zero = {.handle = 2, .uapi_handle = 2, .size = AIL_PAGESIZE};
   struct hk_device *dev = make_test_device(&fill, &zero);

   uint8_t map_storage[4096] = {0};
   struct agx_bo sparse_map_bo = {
      .dev = &dev->dev,
      .handle = 100,
      .uapi_handle = 100,
      .size = sizeof(map_storage),
      ._map = map_storage,
   };

   /* 1. Usage classification allowlist (fail-closed on unknown/0/writable): */
   assert(!hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT |
      VK_BUFFER_USAGE_2_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT));
   assert(!hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT |
      VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR |
      VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
      VK_BUFFER_USAGE_2_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT));

   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(0));
   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT));
   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT |
      VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT));
   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_2_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT));
   assert(hk_buffer_usage_ro_shadow_non_xfer_writable(
      VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));

   /* 2. Transfer-only / RO-only scoped RO-shadow buffer with sparse_map:
    *    raises ro_shadow_live 0 -> 1, keeps ro_shadow_writable_live == 0,
    *    and does NOT patch HK_ALIAS_SITE_RO_SHADOW sites in live CBs! */
   struct agx_va va_xfer = {
      .addr = UINT64_C(0x7400000000),
      .size_B = 4 * AIL_PAGESIZE,
   };
   struct hk_buffer xfer_buf = {0};
   xfer_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   xfer_buf.vk.base.device = &dev->vk;
   xfer_buf.vk.size = va_xfer.size_B;
   xfer_buf.vk.device_address = va_xfer.addr;
   xfer_buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                              VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   xfer_buf.vk.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
   xfer_buf.va = &va_xfer;
   xfer_buf.sparse_map = &sparse_map_bo;
   xfer_buf.sparse_map_entries = 4;
   simple_mtx_init(&xfer_buf.ro_shadow_lock, mtx_plain);
   xfer_buf.ro_shadow_lock_init = true;
   xfer_buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   assert(!hk_buffer_ro_shadow_requires_write_tracking(dev, &xfer_buf));

   /* Without sparse_map, even transfer-only usage fails closed to writable. */
   xfer_buf.sparse_map = NULL;
   assert(hk_buffer_ro_shadow_requires_write_tracking(dev, &xfer_buf));
   xfer_buf.sparse_map = &sparse_map_bo;

   struct hk_cmd_buffer cmd;
   uint32_t mid_word = 0, ro_word = 0, opt_word = 0;
   register_patch_cmd_triple(dev, &cmd, &mid_word, &ro_word, &opt_word);

   assert(hk_buffer_require_ro_shadow(dev, &xfer_buf) == VK_SUCCESS);
   assert(xfer_buf.ro_shadow_active);
   assert(xfer_buf.ro_shadow_scoped);
   assert(!xfer_buf.ro_shadow_writable);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(ro_word == 0x60000160u);
   assert(opt_word == 0x60000160u);
   assert(mid_word == 0x60000160u);
   assert(p_atomic_read(&cmd.ro_shadow_patched) == 0);

   /* 3. Non-xfer-writable scoped RO-shadow buffer (STORAGE | INDEX):
    *    raises ro_shadow_live 1 -> 2 AND ro_shadow_writable_live 0 -> 1,
    *    patching ONLY HK_ALIAS_SITE_RO_SHADOW sites! */
   struct agx_va va_ssbo = {
      .addr = UINT64_C(0x7500000000),
      .size_B = 4 * AIL_PAGESIZE,
   };
   struct hk_buffer ssbo_buf = {0};
   ssbo_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   ssbo_buf.vk.base.device = &dev->vk;
   ssbo_buf.vk.size = va_ssbo.size_B;
   ssbo_buf.vk.device_address = va_ssbo.addr;
   ssbo_buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                              VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   ssbo_buf.vk.usage =
      VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
   ssbo_buf.va = &va_ssbo;
   ssbo_buf.sparse_map = &sparse_map_bo;
   ssbo_buf.sparse_map_entries = 4;
   simple_mtx_init(&ssbo_buf.ro_shadow_lock, mtx_plain);
   ssbo_buf.ro_shadow_lock_init = true;
   ssbo_buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   assert(hk_buffer_ro_shadow_requires_write_tracking(dev, &ssbo_buf));
   assert(hk_buffer_require_ro_shadow(dev, &ssbo_buf) == VK_SUCCESS);
   assert(ssbo_buf.ro_shadow_active);
   assert(ssbo_buf.ro_shadow_scoped);
   assert(ssbo_buf.ro_shadow_writable);
   assert(p_atomic_read(&dev->ro_shadow_live) == 2);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 1);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(ro_word == dev->host_alias.flush_word);
   assert(opt_word == 0x60000160u);
   assert(mid_word == 0x60000160u);
   assert(p_atomic_read(&cmd.ro_shadow_patched) == 1);
   assert(p_atomic_read(&cmd.alias_patched) == 0);
   cleanup_patch_cmd(dev, &cmd);

   /* 4. Destroying ssbo_buf drops ro_shadow_writable_live 1 -> 0 while
    *    xfer_buf keeps ro_shadow_live == 1; destroying xfer_buf drops
    *    ro_shadow_live 1 -> 0. */
   hk_sparse_va_table_fini(dev, &ssbo_buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_device_ro_shadow_writable_put(dev);
   hk_device_ro_shadow_put(dev);
   simple_mtx_destroy(&ssbo_buf.ro_shadow_lock);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 1);

   hk_sparse_va_table_fini(dev, &xfer_buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_device_ro_shadow_put(dev);
   simple_mtx_destroy(&xfer_buf.ro_shadow_lock);
   assert(p_atomic_read(&dev->ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&dev->ro_shadow_live) == 0);

   destroy_test_device(dev);
}

int
main(void)
{
   test_single_va_routing_ro_shadow_skip_and_canonical_sparse();
   test_concurrent_unbind_holds_alias_live_until_all_complete();
   test_direct_mix_active_zero_cleanup_and_freed_handle_reuse();
   test_failed_vm_bind_fails_safe();
   test_sparse_residency_single_va_and_lazy_ro_shadow();
   test_sparse_image_single_va_opaque_tiled_and_cross_alias();
   test_memory_free_transient_ro_ref_and_multi_owner();
   test_direct_page_range_exact_tracking_and_shared_bo();
   test_sparse_ro_only_tile_aliasing_and_writable_negatives();
   test_image_sparse_ro_only_usage_classification();
   test_failed_bo_bind_preserves_sparse_va_table_for_ro_shadow();
   test_lazy_storage_promotion_and_opt_img_alias_scoping();
   test_ro_shadow_writable_usage_classification_and_isolation();
   puts("PASS: hk_sparse_alias_live exact single-VA sparse alias tracking");
   return 0;
}
