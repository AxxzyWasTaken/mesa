/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for exact single-VA binding-only sparse-buffer VA-alias tracking
 * (hk_sparse_alias.{h,c}), RO-shadow bind elision, and concurrency/lifetime
 * edge cases.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_sparse_alias.h"
#include "../hk_queue.c"

static bool g_fail_next_bind;
static unsigned g_bind_calls;
static unsigned g_last_bind_op_count;
static uint64_t g_last_bind_addrs[8];
static struct drm_asahi_gem_bind_op g_last_bind_ops[8];

static int
stub_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             unsigned count)
{
   (void)dev;
   g_bind_calls++;
   g_last_bind_op_count = count;
   for (unsigned i = 0; i < count && i < 8; ++i) {
      g_last_bind_addrs[i] = ops[i].addr;
      g_last_bind_ops[i] = ops[i];
   }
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
    *    ro_shadow_active, raising alias_live, or corrupting sparse_scratch_B
    *    on either G17P or M5 (G17S). */
   g_fail_next_bind = true;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(!buf.ro_shadow_active);
   assert(buf.sparse_alias_tracked);
   assert(hk_buffer_single_va_sparse(dev, &buf));
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(buf.sparse_scratch_B == 0);
   assert(p_atomic_read(&dev->sparse_scratch_B) == 0);

   dev->dev.chip = AGX_CHIP_G17S;
   g_fail_next_bind = true;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(!buf.ro_shadow_active);
   assert(buf.sparse_scratch_B == 0);
   assert(p_atomic_read(&dev->sparse_scratch_B) == 0);
   dev->dev.chip = AGX_CHIP_G17P;

   /* 5. Successful lazy RO-shadow promotion fills zero_bo + replays coalesced
    *    bound pages (VA 0 -> bo0[0], VA 4..6 -> bo1[3..5] coalesced into one
    *    3-page op), raises alias_live 0 -> 1, patches live executable CBs, and
    *    transitions buffer to dual-VA. */
   struct hk_cmd_buffer cmd;
   uint32_t barrier_word = 0;
   register_patch_cmd(dev, &cmd, &barrier_word);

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
   assert(!buf.sparse_alias_tracked);
   assert(!hk_buffer_single_va_sparse(dev, &buf));
   assert(hk_buffer_address_ro(&buf, 4096) == ro_base + 4096);
   assert(p_atomic_read(&dev->sparse_alias.active_objects) == 0);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->va_alias_resources) == 1);
   assert(barrier_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   /* 6. Idempotent repeat call emits zero additional VM_BINDs. */
   const unsigned calls_before = g_bind_calls;
   assert(hk_buffer_ensure_ro_shadow(dev, &buf) == VK_SUCCESS);
   assert(g_bind_calls == calls_before);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* 7. Post-promotion binds emit 2 ops (RW + RO shadow) and update sparse_map
    *    with stride=2. */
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

   /* Simulate hk_DestroyBuffer on a promoted buffer. */
   hk_device_va_alias_put(dev);
   simple_mtx_destroy(&buf.ro_shadow_lock);
   buf.ro_shadow_lock_init = false;
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);

   /* 8. Freed BO is NOT replayed during lazy RO-shadow promotion, and
    *    promoting an already-aliased residency buffer keeps alias_live >= 1. */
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
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_device_va_alias_put(dev);
   simple_mtx_destroy(&buf2.ro_shadow_lock);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* 9. Pre-existing sparse_overflow triggers immediate RO-shadow promotion
    *    inside hk_sparse_buffer_bind_memory() from the still-exact VA table
    *    before issuing the new bind batch with dual-VA (stride=2). */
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
   assert(!buf3.sparse_alias_tracked);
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

   /* 3. Intra-image tile alias (re-bind tile 1 onto tile 0's pages) escalates
    *    alias_live 0 -> 1 and patches recorded command buffers; unbinding tile 1
    *    drops alias_live 1 -> 0 and clears its SPARSE_BLOCK metadata. */
   struct hk_cmd_buffer cmd;
   uint32_t bar_word = 0x60000160u;
   register_patch_cmd(dev, &cmd, &bar_word);

   tiles[1].memoryOffset = 0;
   VkSparseImageMemoryBindInfo alias_tile_info = {
      .image = hk_image_to_handle(&img),
      .bindCount = 1,
      .pBinds = &tiles[1],
   };
   assert(hk_sparse_image_bind_memory(dev, &alias_tile_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(bar_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   tiles[1].memory = VK_NULL_HANDLE;
   tiles[1].memoryOffset = 0;
   assert(hk_sparse_image_bind_memory(dev, &alias_tile_info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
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

int
main(void)
{
   test_single_va_routing_ro_shadow_skip_and_canonical_sparse();
   test_concurrent_unbind_holds_alias_live_until_all_complete();
   test_direct_mix_active_zero_cleanup_and_freed_handle_reuse();
   test_failed_vm_bind_fails_safe();
   test_sparse_residency_single_va_and_lazy_ro_shadow();
   test_sparse_image_single_va_opaque_tiled_and_cross_alias();
   puts("PASS: hk_sparse_alias_live exact single-VA sparse alias tracking");
   return 0;
}
