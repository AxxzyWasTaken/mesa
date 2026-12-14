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

static int
stub_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             unsigned count)
{
   (void)dev;
   g_bind_calls++;
   g_last_bind_op_count = count;
   for (unsigned i = 0; i < count && i < 8; ++i)
      g_last_bind_addrs[i] = ops[i].addr;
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

   /* Residency buffer still routes RO reads to +sparse_ro_offset and emits 2 VM_BIND ops. */
   struct hk_buffer res_buf = buf;
   res_buf.vk.create_flags |= VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   res_buf.sparse_alias_tracked = false;
   assert(!hk_buffer_single_va_sparse(dev, &res_buf));
   assert(hk_buffer_address_ro(&res_buf, 0) ==
          va0.addr + dev->dev.sparse_ro_offset);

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
      .buffer = hk_buffer_to_handle(&res_buf),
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

int
main(void)
{
   test_single_va_routing_ro_shadow_skip_and_canonical_sparse();
   test_concurrent_unbind_holds_alias_live_until_all_complete();
   test_direct_mix_active_zero_cleanup_and_freed_handle_reuse();
   test_failed_vm_bind_fails_safe();
   puts("PASS: hk_sparse_alias_live exact single-VA sparse alias tracking");
   return 0;
}
