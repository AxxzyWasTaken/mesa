/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 * Production AS entrypoints with host-backed sparse-page/bind fixtures.
 * A million distinct objects exercise the reserved-ID gap, free-list reuse,
 * allocation rollback and teardown without DRM or native GPU execution.
 * Structures at unaligned offsets exercise traversal-base windows.
 */
#undef NDEBUG
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_query_pool.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_buffer.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "aurora/lib/agx_device_aurora.h"
#include "aurora/libagx/gen1_as.h"
#include "aurora/libagx/query.h"
#include "vk_acceleration_structure.h"
#include "vk_alloc.h"
#include "vk_instance.h"
#include "vk_sync.h"
#include "util/hash_table.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static struct hk_device dev;
static struct hk_physical_device pdev;
static struct vk_instance instance;
static bool fail_insert;
static unsigned fail_page;
static unsigned pages;
static struct agx_aurora_v2_state aurora;
static unsigned cached_bind_count;
static unsigned uncached_bind_count;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *d, size_t size, unsigned align,
                      enum agx_bo_flags flags, const char *label)
{
   if (fail_page && ++pages == fail_page)
      return NULL;
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->size = size;
   bo->flags = flags;
   if (!(flags & AGX_BO_GPU_CACHED)) {
      bo->_map = calloc(1, size);
      bo->_map_size = size;
      assert(bo->_map);
   }
   return bo;
}
__typeof__(agx_bo_bind) __wrap_agx_bo_bind;
int __wrap_agx_bo_bind(struct agx_device *d, struct agx_bo *b, uint64_t addr,
                      size_t size, uint64_t offset, uint32_t flags)
{
   if (flags & AGX_BIND_CACHED) {
      /* Only GPU-cached BOs (never CPU-mapped) may use cached binds. */
      assert(b && (b->flags & AGX_BO_GPU_CACHED) && b->_map == NULL);
      cached_bind_count++;
   } else {
      uncached_bind_count++;
   }
   return 0;
}
static uint64_t next_va = 0x1000000000;
struct agx_va *__wrap_agx_va_alloc(struct agx_device *, uint64_t, uint64_t,
                                   enum agx_va_flags, uint64_t);
struct agx_va *
__wrap_agx_va_alloc(struct agx_device *d, uint64_t size, uint64_t align,
                    enum agx_va_flags flags, uint64_t fixed)
{
   /* Only traversal-base windows allocate address space here. */
   assert((flags & AGX_VA_LOW) && !fixed && align == 16384);
   struct agx_va *va = calloc(1, sizeof(*va));
   assert(va);
   va->addr = next_va;
   va->size_B = size;
   next_va += ALIGN_POT(size, align);
   return va;
}
void __wrap_agx_va_free(struct agx_device *, struct agx_va *, bool);
void __wrap_agx_va_free(struct agx_device *d, struct agx_va *va, bool unbind)
{
   free(va);
}
struct hash_entry *__real__mesa_hash_table_insert(struct hash_table *, const void *, void *);
struct hash_entry *__wrap__mesa_hash_table_insert(struct hash_table *, const void *, void *);
struct hash_entry *
__wrap__mesa_hash_table_insert(struct hash_table *table, const void *key, void *data)
{
   if (table == dev.gen1_as_ids && fail_insert) {
      fail_insert = false;
      return NULL;
   }
   return __real__mesa_hash_table_insert(table, key, data);
}
static unsigned id(VkAccelerationStructureKHR handle)
{
   return (uintptr_t)_mesa_hash_table_search(dev.gen1_as_ids,
      vk_acceleration_structure_from_handle(handle))->data;
}
static void init_table(struct hk_gen1_sparse_table *t, unsigned entry_bytes)
{
   static struct agx_va va = {.addr = 0x1000000000};
   *t = (struct hk_gen1_sparse_table){.va = &va, .entry_bytes = entry_bytes};
   util_dynarray_init(&t->pages, NULL);
}
static void finish_table(struct hk_gen1_sparse_table *t)
{
   util_dynarray_foreach(&t->pages, struct agx_bo *, bo) {
      free((*bo)->_map);
      free(*bo);
   }
   util_dynarray_fini(&t->pages);
}
static VkResult create_at(VkAccelerationStructureKHR *out, uint64_t address,
                          uint64_t offset)
{
   static struct hk_buffer buffer;
   buffer.vk.device_address = address;
   vk_object_base_init(&dev.vk, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   const VkAccelerationStructureCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = hk_buffer_to_handle(&buffer),
      .offset = offset,
      .size = 20000,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
   };
   VkResult result = hk_CreateAccelerationStructureKHR(
      hk_device_to_handle(&dev), &info, NULL, out);
   vk_object_base_finish(&buffer.vk.base);
   return result;
}
static VkResult create(VkAccelerationStructureKHR *out)
{
   return create_at(out, 0x2000000000, 0);
}
static void destroy(VkAccelerationStructureKHR as)
{
   hk_DestroyAccelerationStructureKHR(hk_device_to_handle(&dev), as, NULL);
}
static uint64_t table_entry(unsigned as_id)
{
   const unsigned per_page = 16384 / 16;
   struct agx_bo *bo = *util_dynarray_element(&dev.gen1_as_table_pages.pages,
                                              struct agx_bo *, as_id / per_page);
   return *(uint64_t *)((uint8_t *)bo->_map + (as_id % per_page) * 16);
}
static uint64_t forward(const void *node, uint64_t base)
{
   const uint32_t *w = node;
   assert(libagx_gen1_as_is_node(w[0]) && (w[14] & 0xffff) == 0x1f01);
   return base + (uint64_t)libagx_gen1_as_child_slot(w[10], w[12]) * 64;
}
/* Follows base -> shared root -> trampoline -> structure as traversal does. */
static void windows(void)
{
   enum { COUNT = 300, PAGE = 16384 };
   const uint64_t buffer = 0x2000000000, first_window = next_va;
   VkAccelerationStructureKHR handles[COUNT];
   dev.dev.aurora_v2 = &aurora;
   for (unsigned i = 0; i < COUNT; ++i) {
      const uint64_t offset = 256 + (uint64_t)i * 512;
      assert(create_at(&handles[i], buffer, offset) == VK_SUCCESS);
      const unsigned w = i / 255, j = i % 255;
      const uint64_t window = first_window + (uint64_t)w * 256 * PAGE;
      const uint64_t base = table_entry(id(handles[i]));
      assert(base == window + (uint64_t)j * PAGE);
      const struct hk_gen1_as_window *win = util_dynarray_element(
         &dev.gen1_as_windows, struct hk_gen1_as_window, w);
      assert(win->va->addr == window);
      const uint8_t *roots = dev.gen1_as_window_roots->_map;
      const uint64_t trampoline = forward(roots + (uint64_t)j * PAGE, base);
      assert(trampoline == window + 255 * PAGE + j * 64);
      assert(forward((uint8_t *)win->trampolines->_map + j * 64, base) ==
             buffer + offset);
   }
   assert(util_dynarray_num_elements(&dev.gen1_as_windows,
                                     struct hk_gen1_as_window) == 2);
   dev.dev.aurora_v2 = NULL;
   assert(!agx_aurora_cache_mapping(dev.gen1_as_window_roots->flags));
   util_dynarray_foreach(&dev.gen1_as_windows, struct hk_gen1_as_window, win)
      assert(!agx_aurora_cache_mapping(win->trampolines->flags));
   /* An aligned structure is its own base; one below every window has none. */
   VkAccelerationStructureKHR aligned, below;
   assert(create_at(&aligned, buffer, 3 * PAGE) == VK_SUCCESS);
   assert(table_entry(id(aligned)) == buffer + 3 * PAGE);
   assert(create_at(&below, first_window - 4 * PAGE, 256) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   destroy(aligned);
   for (unsigned i = 0; i < COUNT; ++i)
      destroy(handles[i]);
   util_dynarray_foreach(&dev.gen1_as_windows, struct hk_gen1_as_window, win) {
      assert(win->live == 0);
      for (unsigned j = 0; j < 255 * 64; ++j)
         assert(!((uint8_t *)win->trampolines->_map)[j]);
   }
   /* Freed bases are reused before any new window. */
   assert(create_at(&handles[0], buffer, 256) == VK_SUCCESS);
   assert(table_entry(id(handles[0])) % (256 * PAGE) == first_window % (256 * PAGE));

   /* Structures at non-64B-aligned VAs (16/32/48 mod 64) must fail closed
    * rather than silently truncating into corrupt trampoline slots, leaving
    * existing windows, live counts, and trampoline memory untouched. */
   const uint32_t win_count =
      util_dynarray_num_elements(&dev.gen1_as_windows, struct hk_gen1_as_window);
   assert(win_count >= 2);
   uint32_t *saved_live = calloc(win_count, sizeof(*saved_live));
   uint32_t (*saved_used)[ARRAY_SIZE(((struct hk_gen1_as_window *)0)->used)] =
      calloc(win_count, sizeof(*saved_used));
   uint8_t (*saved_trampolines)[PAGE] =
      calloc(win_count, sizeof(*saved_trampolines));
   assert(saved_live && saved_used && saved_trampolines);
   uint32_t total_live = 0;
   for (unsigned w = 0; w < win_count; ++w) {
      const struct hk_gen1_as_window *win = util_dynarray_element(
         &dev.gen1_as_windows, struct hk_gen1_as_window, w);
      saved_live[w] = win->live;
      total_live += win->live;
      memcpy(saved_used[w], win->used, sizeof(saved_used[w]));
      memcpy(saved_trampolines[w], win->trampolines->_map, PAGE);
   }
   assert(total_live == 1);
   const uint32_t saved_entries = dev.gen1_as_ids->entries;

   const uint64_t mis_offsets[] = {16, 32, 48, 256 + 16, 256 + 32, 256 + 48};
   for (unsigned i = 0; i < ARRAY_SIZE(mis_offsets); ++i) {
      VkAccelerationStructureKHR bad = (VkAccelerationStructureKHR)(uintptr_t)0xdead;
      assert(create_at(&bad, buffer, mis_offsets[i]) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(bad == VK_NULL_HANDLE);
      assert(util_dynarray_num_elements(&dev.gen1_as_windows,
                                        struct hk_gen1_as_window) == win_count);
      assert(dev.gen1_as_ids->entries == saved_entries);
      for (unsigned w = 0; w < win_count; ++w) {
         const struct hk_gen1_as_window *win = util_dynarray_element(
            &dev.gen1_as_windows, struct hk_gen1_as_window, w);
         assert(win->live == saved_live[w]);
         assert(memcmp(win->used, saved_used[w], sizeof(saved_used[w])) == 0);
         assert(memcmp(win->trampolines->_map, saved_trampolines[w], PAGE) == 0);
      }
   }

   /* Misaligned buffer base address with offset 0 (suballocation case) and
    * deferred bind publication must both fail closed without touching windows. */
   const uint64_t mis_bases[] = {16, 32, 48};
   for (unsigned i = 0; i < ARRAY_SIZE(mis_bases); ++i) {
      VkAccelerationStructureKHR bad = (VkAccelerationStructureKHR)(uintptr_t)0xdead;
      assert(create_at(&bad, buffer + mis_bases[i], 0) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(bad == VK_NULL_HANDLE);

      struct hk_buffer unbound = {0};
      vk_object_base_init(&dev.vk, &unbound.vk.base, VK_OBJECT_TYPE_BUFFER);
      const VkAccelerationStructureCreateInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = hk_buffer_to_handle(&unbound),
         .offset = 0,
         .size = 20000,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      };
      VkAccelerationStructureKHR deferred = VK_NULL_HANDLE;
      assert(hk_CreateAccelerationStructureKHR(
                hk_device_to_handle(&dev), &info, NULL, &deferred) == VK_SUCCESS);
      unbound.vk.device_address = buffer + mis_bases[i];
      assert(!hk_gen1_publish_buffer_as_addresses(&dev, &unbound.vk));
      assert(util_dynarray_num_elements(&dev.gen1_as_windows,
                                        struct hk_gen1_as_window) == win_count);
      for (unsigned w = 0; w < win_count; ++w) {
         const struct hk_gen1_as_window *win = util_dynarray_element(
            &dev.gen1_as_windows, struct hk_gen1_as_window, w);
         assert(win->live == saved_live[w]);
         assert(memcmp(win->used, saved_used[w], sizeof(saved_used[w])) == 0);
         assert(memcmp(win->trampolines->_map, saved_trampolines[w], PAGE) == 0);
      }
      destroy(deferred);
      vk_object_base_finish(&unbound.vk.base);
      assert(dev.gen1_as_ids->entries == saved_entries);
   }

   free(saved_trampolines);
   free(saved_used);
   free(saved_live);

   destroy(handles[0]);
   printf("PASS: %u windowed structures over 2 windows, forwarding chain, reuse, misaligned rejection\n", COUNT);
}

static VkMemoryRequirements
buffer_mem_reqs(VkBufferUsageFlags usage, VkBufferUsageFlags2KHR usage2,
                bool use_usage2)
{
   VkBufferUsageFlags2CreateInfoKHR u2 = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR,
      .usage = usage2,
   };
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = use_usage2 ? &u2 : NULL,
      .size = 16,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkDeviceBufferMemoryRequirements info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
      .pCreateInfo = &bci,
   };
   VkMemoryRequirements2 reqs = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   hk_GetDeviceBufferMemoryRequirements(hk_device_to_handle(&dev), &info, &reqs);
   return reqs.memoryRequirements;
}

static void buffer_alignment(void)
{
   VkMemoryRequirements plain =
      buffer_mem_reqs(VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, false);
   assert(plain.alignment == 16 && plain.size == 16);

   VkMemoryRequirements as_v1 = buffer_mem_reqs(
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, 0, false);
   assert(as_v1.alignment >= 256 && (as_v1.alignment % 256) == 0);
   assert(as_v1.size == align64(16, as_v1.alignment));

   VkMemoryRequirements sbt_v1 = buffer_mem_reqs(
      VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, 0, false);
   assert(sbt_v1.alignment >= 64 && (sbt_v1.alignment % 64) == 0);
   assert(sbt_v1.size == align64(16, sbt_v1.alignment));

   VkMemoryRequirements as_v2 = buffer_mem_reqs(
      0, VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true);
   assert(as_v2.alignment >= 256 && (as_v2.alignment % 256) == 0);
   assert(as_v2.size == align64(16, as_v2.alignment));

   VkMemoryRequirements sbt_v2 = buffer_mem_reqs(
      0, VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR, true);
   assert(sbt_v2.alignment >= 64 && (sbt_v2.alignment % 64) == 0);
   assert(sbt_v2.size == align64(16, sbt_v2.alignment));

   VkMemoryRequirements both_v2 = buffer_mem_reqs(
      0,
      VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR,
      true);
   assert(both_v2.alignment >= 256 && (both_v2.alignment % 256) == 0);
   assert(both_v2.size == align64(16, both_v2.alignment));

   VkMemoryRequirements as_bda = buffer_mem_reqs(
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      0, false);
   assert(as_bda.alignment >= 256 && (as_bda.alignment % 256) == 0);

   VkMemoryRequirements sbt_bda = buffer_mem_reqs(
      VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      0, false);
   assert(sbt_bda.alignment >= 64 && (sbt_bda.alignment % 64) == 0);

   printf("PASS: AS storage (>= 256 B) and SBT (>= 64 B) buffer memory alignments (v1 + UsageFlags2)\n");
}
/* The launches of a copy and of a property batch, and the record each ends
 * in. */
static struct {
   enum libagx_program idx;
   enum agx_barrier barrier;
   bool xfer_global_store;
   bool mem_flush_before;
   uint64_t patch_table;
   uint64_t patch_buf;
   uint32_t patch_count;
} launches[16];
static unsigned launch_count, published_launches;
static bool published_xfer_global_store;
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(launch_count < ARRAY_SIZE(launches));
   launches[launch_count].idx = idx;
   launches[launch_count].barrier = barrier;
   launches[launch_count].xfer_global_store =
      cmd->state.xfer_global_store_recording;
   launches[launch_count].patch_table = 0;
   launches[launch_count].patch_buf = 0;
   launches[launch_count].patch_count = 0;
   if (idx == LIBAGX_GEN1_AS_PATCH_TABLE && data) {
      struct libagx_gen1_as_patch_table_args args;
      assert(data_size == sizeof(args));
      memcpy(&args, data, sizeof(args));
      launches[launch_count].patch_table = args.table;
      launches[launch_count].patch_buf = args.patches;
      launches[launch_count].patch_count = args.count;
   }
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs) {
      /* Nothing before the first launch may run beside it. */
      assert(launch_count || !hk_cdm_flush_recorded(&dev) ||
             cs->current == cs->strong_flush_end);
      launches[launch_count].mem_flush_before =
         cs->current == cs->memory_flush_end;
      if (idx == LIBAGX_WRITE_U32 || idx == LIBAGX_WRITE_U32S ||
          idx == LIBAGX_WRITE_U32S_ORDERED) {
         assert(cs->current == cs->strong_flush_end);
         published_launches = launch_count;
         published_xfer_global_store = cmd->state.xfer_global_store_recording;
      }
      cs->current = (uint32_t *)cs->current + 1;
      cs->weak_barrier_end = cs->current;
      cs->overlap_precomp_end = cs->current;
      cs->stats.cmds++;
   }
   launch_count++;
}
/* Fixture for GPU-cached AS table patching via hk_gen1_as_table_submit_prepare. */
static struct {
   uint64_t shadow_table[4096];
   uint8_t upload_mem[HK_GEN1_AS_PATCH_RING][65536];
   uint64_t upload_base[HK_GEN1_AS_PATCH_RING];
   uint64_t completed_gen;
   unsigned submits;
   unsigned quiesced_resets;
   bool fail_next_submit;
   VkAccelerationStructureKHR redirty_as_on_fail;
} patch_mock;

void __real_hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                                         VkCommandBufferResetFlags flags,
                                         bool already_reaped);
void __wrap_hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                                         VkCommandBufferResetFlags flags,
                                         bool already_reaped);
void
__wrap_hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                                    VkCommandBufferResetFlags flags,
                                    bool already_reaped)
{
   assert(flags == 0 && !already_reaped);
   patch_mock.quiesced_resets++;
   /* Mirror hk_reset_cmd_buffer_quiesced() returning the ring slot to pristine
    * initial state without tearing down the mock uploader pointers. */
   cmd->g17p_pristine = true;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_INITIAL;
   __real_hk_reset_cmd_buffer_quiesced(cmd, flags, already_reaped);
}

static VkResult
mock_sync_wait(struct vk_device *device, struct vk_sync *sync,
               uint64_t wait_value, enum vk_sync_wait_flags flags,
               uint64_t abs_timeout_ns)
{
   (void)device;
   (void)sync;
   (void)flags;
   if (wait_value > patch_mock.completed_gen)
      return abs_timeout_ns == 0 ? VK_TIMEOUT : VK_SUCCESS;
   return VK_SUCCESS;
}

static VkResult VKAPI_CALL
mock_begin_cmd(VkCommandBuffer commandBuffer,
               const VkCommandBufferBeginInfo *info)
{
   (void)info;
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   /* hk_gen1_as_table_submit_prepare() must have quiesced-reset the ring slot
    * before BeginCommandBuffer so hk_BeginCommandBuffer() never re-enters
    * hk_reset_cmd_buffer() / vk_queue_quiesce_pending_matching() inside
    * driver_submit. */
   assert(cmd->g17p_pristine);
   assert(cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   cmd->g17p_pristine = false;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->uploader.main.offset = 0;
   launch_count = 0;
   return VK_SUCCESS;
}

static VkResult VKAPI_CALL
mock_end_cmd(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   return vk_command_buffer_has_error(&cmd->vk) ? cmd->vk.record_result
                                                : VK_SUCCESS;
}

static VkResult
mock_patch_driver_submit(struct vk_queue *vk_q, struct vk_queue_submit *submit)
{
   (void)vk_q;
   patch_mock.submits++;
   assert(submit->command_buffer_count == 1);
   assert(submit->signal_count == 1);
   const uint64_t sig_val = submit->signals[0].signal_value;
   assert(sig_val >= 1);
   if (sig_val == 1) {
      assert(submit->wait_count == 0);
   } else {
      assert(submit->wait_count == 1);
      assert(submit->waits[0].sync == dev.gen1_as_patch.sync);
      assert(submit->waits[0].wait_value == sig_val - 1);
   }
   if (patch_mock.fail_next_submit) {
      patch_mock.fail_next_submit = false;
      if (patch_mock.redirty_as_on_fail != VK_NULL_HANDLE) {
         /* Simulate another thread destroying a slot while this submit is
          * failing, exercising rollback's superseded counter. */
         destroy(patch_mock.redirty_as_on_fail);
         patch_mock.redirty_as_on_fail = VK_NULL_HANDLE;
      }
      return VK_ERROR_DEVICE_LOST;
   }
   assert(launch_count == 1);
   assert(launches[0].idx == LIBAGX_GEN1_AS_PATCH_TABLE);
   assert(launches[0].barrier == AGX_BARRIER_ALL);
   assert(launches[0].xfer_global_store);
   assert(launches[0].patch_table == dev.gen1_as_table_pages.va->addr);
   const struct hk_cmd_buffer *cmd =
      container_of(submit->command_buffers[0], struct hk_cmd_buffer, vk);
   const uint64_t off = launches[0].patch_buf - cmd->uploader.main.base;
   const struct libagx_gen1_as_table_patch *patches =
      (const void *)((const uint8_t *)cmd->uploader.main.map + off);
   for (uint32_t i = 0; i < launches[0].patch_count; ++i) {
      assert(patches[i].resource_id < ARRAY_SIZE(patch_mock.shadow_table));
      patch_mock.shadow_table[patches[i].resource_id] = patches[i].base;
   }
   return VK_SUCCESS;
}

static void
gpu_patched_table(void)
{
   /* Swap in GPU-cached table & metadata sparse tables (CPU _map == NULL). */
   struct hk_gen1_sparse_table saved_table = dev.gen1_as_table_pages;
   struct hk_gen1_sparse_table saved_meta = dev.gen1_as_metadata_pages;
   static struct agx_va cached_table_va = {.addr = 0x3100000000ull};
   static struct agx_va cached_meta_va = {.addr = 0x3200000000ull};
   dev.gen1_as_table_pages = (struct hk_gen1_sparse_table){
      .va = &cached_table_va,
      .entry_bytes = 16,
      .bo_flags = AGX_BO_GPU_CACHED,
      .bind_flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED,
   };
   dev.gen1_as_metadata_pages = (struct hk_gen1_sparse_table){
      .va = &cached_meta_va,
      .entry_bytes = 64,
      .bo_flags = AGX_BO_GPU_CACHED,
      .bind_flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED,
   };
   util_dynarray_init(&dev.gen1_as_table_pages.pages, NULL);
   util_dynarray_init(&dev.gen1_as_metadata_pages.pages, NULL);

   memset(&patch_mock, 0, sizeof(patch_mock));
   cached_bind_count = 0;
   dev.gen1_as_table_gpu_patched = true;
   simple_mtx_init(&dev.gen1_as_patch.lock, mtx_plain);
   dev.gen1_as_patch.lock_ready = true;
   util_dynarray_init(&dev.gen1_as_table_dirty_ids, NULL);
   __atomic_store_n(&dev.gen1_as_table_dirty_count, 0, __ATOMIC_RELAXED);
   __atomic_store_n(&dev.gen1_as_table_patch_gen, 0, __ATOMIC_RELAXED);

   struct hk_queue patch_q = {0}, q1 = {0}, q2 = {0};
   vk_object_base_init(&dev.vk, &patch_q.vk.base, VK_OBJECT_TYPE_QUEUE);
   vk_object_base_init(&dev.vk, &q1.vk.base, VK_OBJECT_TYPE_QUEUE);
   vk_object_base_init(&dev.vk, &q2.vk.base, VK_OBJECT_TYPE_QUEUE);
   patch_q.vk.driver_submit = mock_patch_driver_submit;
   static const struct vk_sync_type mock_sync_type = {
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_CPU_WAIT,
      .wait = mock_sync_wait,
   };
   struct vk_sync mock_sync = {
      .type = &mock_sync_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct hk_cmd_buffer patch_cmds[HK_GEN1_AS_PATCH_RING];
   memset(patch_cmds, 0, sizeof(patch_cmds));
   for (unsigned i = 0; i < HK_GEN1_AS_PATCH_RING; ++i) {
      vk_object_base_init(&dev.vk, &patch_cmds[i].vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      patch_cmds[i].g17p_pristine = true;
      patch_cmds[i].vk.state = MESA_VK_COMMAND_BUFFER_STATE_INITIAL;
      patch_cmds[i].uploader.main.map = patch_mock.upload_mem[i];
      patch_cmds[i].uploader.main.capacity = sizeof(patch_mock.upload_mem[i]);
      patch_cmds[i].uploader.main.base = UINT64_C(0x60000000) + i * 0x100000ull;
      dev.gen1_as_patch.cmds[i] = hk_cmd_buffer_to_handle(&patch_cmds[i]);
   }
   dev.gen1_as_patch.queue = &patch_q;
   dev.gen1_as_patch.sync = &mock_sync;
   dev.gen1_as_patch.gen = 0;
   dev.gen1_as_patch.ring_cursor = 0;
   dev.vk.dispatch_table.BeginCommandBuffer = mock_begin_cmd;
   dev.vk.dispatch_table.EndCommandBuffer = mock_end_cmd;

   /* Reset free list so fresh slots start cleanly on this table. */
   struct util_dynarray saved_ases = dev.gen1_ases;
   uint32_t saved_free_head = dev.gen1_as_free_head;
   util_dynarray_init(&dev.gen1_ases, NULL);
   dev.gen1_as_free_head = UINT32_MAX;

   /* 1. Create, destroy, and reuse slot 0: must deduplicate to 1 dirty slot. */
   VkAccelerationStructureKHR a0, a1, a2;
   assert(create_at(&a0, 0x2000000000ull, 256) == VK_SUCCESS);
   const unsigned id0 = id(a0);
   destroy(a0);
   assert(create_at(&a0, 0x2000100000ull, 768) == VK_SUCCESS);
   assert(id(a0) == id0);
   const uint64_t expected_a0_base =
      util_dynarray_element(&dev.gen1_ases, struct hk_gen1_as_slot, 0)->base;
   assert(expected_a0_base != 0 && (expected_a0_base % 16384) == 0);
   assert(create_at(&a1, 0x2000200000ull, 0) == VK_SUCCESS);
   const unsigned id1 = id(a1);
   assert(cached_bind_count == 2); /* 1 table page + 1 metadata page */
   assert(__atomic_load_n(&dev.gen1_as_table_dirty_count, __ATOMIC_ACQUIRE) == 2);

   /* 2. Submit on q1 flushes both dirty slots and appends (mock_sync, 1). */
   struct vk_command_buffer dummy_cb = {0};
   struct vk_command_buffer *dummy_cbs[1] = {&dummy_cb};
   struct vk_queue_submit sub = {
      .command_buffers = dummy_cbs,
      .command_buffer_count = 1,
   };
   struct hk_gen1_as_table_submit_ctx ctx;
   struct vk_queue_submit *eff = NULL;
   assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(patch_mock.submits == 1);
   assert(ctx.wait_added && ctx.target_gen == 1);
   assert(eff->wait_count == 1 && eff->waits[0].sync == &mock_sync &&
          eff->waits[0].wait_value == 1);
   assert(patch_mock.shadow_table[id0] == expected_a0_base);
   assert(patch_mock.shadow_table[id1] == 0x2000200000ull);
   assert(__atomic_load_n(&dev.gen1_as_table_dirty_count, __ATOMIC_ACQUIRE) == 0);
   hk_gen1_as_table_submit_retire(&dev, &q1, &ctx, VK_SUCCESS);
   assert(q1.gen1_as_table_seen_gen == 1);

   /* 3. Steady-state fast path on q1: zero submits, zero waits. */
   assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(patch_mock.submits == 1 && !ctx.wait_added && eff == &sub);
   hk_gen1_as_table_submit_retire(&dev, &q1, &ctx, VK_SUCCESS);

   /* 4. Multi-queue visibility on q2 before and after patch completion. */
   assert(hk_gen1_as_table_submit_prepare(&dev, &q2, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(patch_mock.submits == 1 && ctx.wait_added && ctx.target_gen == 1);
   /* If q2's submit fails, seen_gen must NOT advance. */
   hk_gen1_as_table_submit_retire(&dev, &q2, &ctx, VK_ERROR_DEVICE_LOST);
   assert(q2.gen1_as_table_seen_gen == 0);
   /* Once GPU completes gen 1, q2 skips the wait and advances seen_gen. */
   patch_mock.completed_gen = 1;
   assert(hk_gen1_as_table_submit_prepare(&dev, &q2, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(!ctx.wait_added && q2.gen1_as_table_seen_gen == 1);
   hk_gen1_as_table_submit_retire(&dev, &q2, &ctx, VK_SUCCESS);

   /* 5. Submit failure rollback with concurrent re-dirty on a slot already in
    *    the failing batch (exercises rollback's superseded counter and
    *    synced_base invalidation). */
   assert(create_at(&a2, 0x2000300000ull, 512) == VK_SUCCESS);
   const unsigned id2 = id(a2);
   destroy(a0);
   assert(__atomic_load_n(&dev.gen1_as_table_dirty_count, __ATOMIC_ACQUIRE) == 2);
   patch_mock.fail_next_submit = true;
   patch_mock.redirty_as_on_fail = a2; /* destroys in-flight a2 during failure */
   assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
          VK_ERROR_DEVICE_LOST);
   /* Both slots (a0=0, a2=0) must remain dirty once without double-counting. */
   assert(__atomic_load_n(&dev.gen1_as_table_dirty_count, __ATOMIC_ACQUIRE) == 2);
   assert(util_dynarray_num_elements(&dev.gen1_as_table_dirty_ids, uint32_t) == 2);
   /* Retry succeeds and converges both entries to 0 while leaving a1 intact. */
   assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(ctx.wait_added && ctx.target_gen == 2);
   assert(patch_mock.shadow_table[id0] == 0);
   assert(patch_mock.shadow_table[id1] == 0x2000200000ull);
   assert(patch_mock.shadow_table[id2] == 0);
   assert(__atomic_load_n(&dev.gen1_as_table_dirty_count, __ATOMIC_ACQUIRE) == 0);
   hk_gen1_as_table_submit_retire(&dev, &q1, &ctx, VK_SUCCESS);
   /* 6. Back-to-back patch submit while gen 2 is still in flight chains onto
    *    (mock_sync, 2) -> (mock_sync, 3) (verified in mock_patch_driver_submit). */
   destroy(a1);
   assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
          VK_SUCCESS);
   assert(ctx.wait_added && ctx.target_gen == 3);
   assert(patch_mock.shadow_table[id1] == 0);
   hk_gen1_as_table_submit_retire(&dev, &q1, &ctx, VK_SUCCESS);

   /* 6. Wrap past HK_GEN1_AS_PATCH_RING so every previously recorded ring
    * entry (g17p_pristine == false) is reused. Each reuse must go through
    * hk_reset_cmd_buffer_quiesced() before BeginCommandBuffer. */
   const unsigned submits_before_wrap = patch_mock.submits;
   const unsigned resets_before_wrap = patch_mock.quiesced_resets;
   for (unsigned iter = 0; iter < HK_GEN1_AS_PATCH_RING + 2; ++iter) {
      VkAccelerationStructureKHR tmp;
      assert(create_at(&tmp, 0x2000400000ull + iter * 0x10000ull, 0) == VK_SUCCESS);
      const unsigned tmp_id = id(tmp);
      patch_mock.completed_gen = dev.gen1_as_patch.gen;
      assert(hk_gen1_as_table_submit_prepare(&dev, &q1, &sub, &ctx, &eff) ==
             VK_SUCCESS);
      assert(ctx.wait_added && ctx.target_gen == 4 + iter);
      assert(patch_mock.shadow_table[tmp_id] != 0);
      hk_gen1_as_table_submit_retire(&dev, &q1, &ctx, VK_SUCCESS);
      destroy(tmp);
   }
   assert(patch_mock.submits == submits_before_wrap + HK_GEN1_AS_PATCH_RING + 2);
   assert(patch_mock.quiesced_resets ==
          resets_before_wrap + HK_GEN1_AS_PATCH_RING + 2);

   /* Tear down GPU-patched fixture and restore CPU-written tables. */
   for (unsigned i = 0; i < HK_GEN1_AS_PATCH_RING; ++i)
      vk_object_base_finish(&patch_cmds[i].vk.base);
   vk_object_base_finish(&q2.vk.base);
   vk_object_base_finish(&q1.vk.base);
   vk_object_base_finish(&patch_q.vk.base);
   dev.gen1_as_patch.queue = NULL;
   dev.gen1_as_patch.sync = NULL;
   memset(dev.gen1_as_patch.cmds, 0, sizeof(dev.gen1_as_patch.cmds));
   dev.vk.dispatch_table.BeginCommandBuffer = NULL;
   dev.vk.dispatch_table.EndCommandBuffer = NULL;
   dev.gen1_as_table_gpu_patched = false;
   util_dynarray_fini(&dev.gen1_as_table_dirty_ids);
   simple_mtx_destroy(&dev.gen1_as_patch.lock);
   dev.gen1_as_patch.lock_ready = false;
   util_dynarray_fini(&dev.gen1_ases);
   dev.gen1_ases = saved_ases;
   dev.gen1_as_free_head = saved_free_head;
   finish_table(&dev.gen1_as_table_pages);
   finish_table(&dev.gen1_as_metadata_pages);
   dev.gen1_as_table_pages = saved_table;
   dev.gen1_as_metadata_pages = saved_meta;
   printf("PASS: GPU-cached AS table patching, dedup, multi-queue sync, and failure rollback\n");
}
void __wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void
__wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                              uint64_t address, uint64_t size, uint32_t value)
{
   /* Availability follows a strong flush behind every report. */
   assert((*target)->current == (*target)->strong_flush_end);
   published_launches = launch_count;
   published_xfer_global_store = cmd->state.xfer_global_store_recording;
}
static void check_copy(VkAccelerationStructureKHR src,
                       VkAccelerationStructureKHR dst, enum agx_barrier chain)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   vk_object_base_init(&dev.vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   const VkCopyAccelerationStructureInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = src, .dst = dst, .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
   };
   launch_count = 0;
   dev.cover_physical_writes = false;
   hk_CmdCopyAccelerationStructureKHR(hk_cmd_buffer_to_handle(cmd), &info);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   /* The copy may write a buffer that a coverage proof reads. */
   assert(dev.cover_physical_writes);
   assert(launch_count == 3);
   assert(launches[0].idx == LIBAGX_GEN1_AS_COPY && launches[0].barrier == chain);
   assert(launches[1].idx == LIBAGX_GEN1_AS_REBASE && launches[1].barrier == chain);
   /* Final launch ends with AGX_BARRIER_NONE (matching M5); as_build_recording
    * arms cdm_stream_has_as_build for subsequent traversal consumers. */
   assert(launches[2].idx == LIBAGX_GEN1_AS_RESTORE_RECORDS &&
          launches[2].barrier == AGX_BARRIER_NONE);
   /* Without a rebase, the copy itself is the final launch. */
   const VkCopyAccelerationStructureInfoKHR same = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = src, .dst = src, .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
   };
   launch_count = 0;
   hk_CmdCopyAccelerationStructureKHR(hk_cmd_buffer_to_handle(cmd), &same);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(launch_count == 1);
   assert(launches[0].idx == LIBAGX_GEN1_AS_COPY &&
          launches[0].barrier == AGX_BARRIER_NONE);
   /* So may a deserialization. Its mode is wrong here, to record nothing. */
   const VkCopyMemoryToAccelerationStructureInfoKHR load = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
      .dst = dst, .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
   };
   dev.cover_physical_writes = false;
   hk_CmdCopyMemoryToAccelerationStructureKHR(hk_cmd_buffer_to_handle(cmd),
                                              &load);
   assert(dev.cover_physical_writes);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);

   /* With bo_mmap_independent and tracked allocations, AS copies mark only
    * their destination memory without setting cover_physical_writes. */
   {
      VK_FROM_HANDLE(vk_acceleration_structure, dst_as, dst);
      const uint64_t dst_va_base = vk_acceleration_structure_get_va(dst_as);
      const uint64_t dst_mem_size = dst_as->size + 8192;
      struct agx_va dst_va = {.addr = dst_va_base, .size_B = dst_mem_size};
      struct agx_bo dst_bo = {.va = &dst_va, .size = dst_mem_size};
      struct hk_device_memory dst_mem = {
         .vk = {.size = dst_mem_size},
         .bo = &dst_bo,
         .cover_size = dst_mem_size,
         .cover_bda = true,
      };
      struct agx_va other_va = {.addr = UINT64_C(0x7000000000), .size_B = 65536};
      struct agx_bo other_bo = {.va = &other_va, .size = 65536};
      struct hk_device_memory other_mem = {
         .vk = {.size = 65536},
         .bo = &other_bo,
         .cover_size = 65536,
         .cover_bda = true,
      };
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&other_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dev.image_va_binds_lock, mtx_plain);
      rb_tree_init(&dev.cover_inputs);
      rb_tree_insert(&dev.cover_inputs, &dst_mem.cover_node,
                     hk_cover_input_order);
      rb_tree_insert(&dev.cover_inputs, &other_mem.cover_node,
                     hk_cover_input_order);
      dev.dev.ops.bo_mmap_independent = true;
      dev.cover_physical_writes = false;
      dev.cover_physical_writes_causes = 0;

      cmd->vk.record_result = VK_SUCCESS;
      hk_CmdCopyAccelerationStructureKHR(hk_cmd_buffer_to_handle(cmd), &info);
      assert(!dev.cover_physical_writes);
      assert(!dev.cover_physical_writes_causes);
      assert(hk_cover_range_miss(&dst_mem, 0, dst_as->size) != NULL);
      assert(hk_cover_range_miss(&dst_mem, dst_as->size, 4096) == NULL);
      assert(hk_cover_range_miss(&other_mem, 0, 65536) == NULL);

      const VkCopyAccelerationStructureToMemoryInfoKHR store = {
         .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = src,
         .dst = {.deviceAddress = dst_va_base + dst_as->size + 4096},
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
      };
      hk_CmdCopyAccelerationStructureToMemoryKHR(hk_cmd_buffer_to_handle(cmd),
                                                 &store);
      assert(!dev.cover_physical_writes);
      assert(!dev.cover_physical_writes_causes);
      assert(hk_cover_range_miss(&dst_mem, dst_as->size, 4096) == NULL);
      assert(hk_cover_range_miss(&dst_mem, dst_as->size + 4096, 4096) != NULL);
      assert(hk_cover_range_miss(&other_mem, 0, 65536) == NULL);

      rb_tree_remove(&dev.cover_inputs, &dst_mem.cover_node);
      rb_tree_remove(&dev.cover_inputs, &other_mem.cover_node);
      dev.dev.ops.bo_mmap_independent = false;
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&other_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&other_mem.shader_reach.lock);
      simple_mtx_destroy(&dev.image_va_binds_lock);
   }

   vk_object_base_finish(&cmd->vk.base);
   free(cmd);
}
static void check_properties(const VkAccelerationStructureKHR *as, unsigned count)
{
   static uint32_t stream[0x1000];
   static uint8_t main_buf[4096];
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   vk_object_base_init(&dev.vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->uploader.main.map = main_buf;
   cmd->uploader.main.capacity = sizeof(main_buf);
   cmd->uploader.main.base = UINT64_C(0x50000000);
   struct hk_cs cs = {
      .cmd = cmd, .type = HK_CS_CDM, .start = stream, .current = stream,
      .end = stream + ARRAY_SIZE(stream),
   };
   list_inithead(&cmd->control_streams);
   cmd->current_cs.cs = &cs;
   cs.sync.kind = hk_sync_general_cs_kind(cmd);
   struct agx_va va = {.addr = 0x4000000000};
   struct agx_bo bo = {.va = &va};
   struct hk_query_pool pool = {.bo = &bo, .query_start = 64, .query_stride = 8};
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   pool.vk.query_type = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
   pool.vk.query_count = 4;
   struct hk_as_pending_prop_write writes[4];
   assert(count <= ARRAY_SIZE(writes));
   for (unsigned i = 0; i < count; ++i) {
      writes[i] = (struct hk_as_pending_prop_write){
         .as = as[i], .query_type = pool.vk.query_type, .pool = &pool, .query = i,
      };
   }
   launch_count = published_launches = 0;
   published_xfer_global_store = false;
   hk_cmd_write_as_properties_batch(cmd, writes, count);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   const bool meta_fill =
      hk_query_reset_publish_meta_fill(dev.dev.chip, pool.avail_shift);
   const enum libagx_program expected_prop =
      dev.g17p_native_as ? LIBAGX_GEN1_AS_PROPERTY : LIBAGX_AGX3_AS_PROPERTY;
   const enum agx_barrier expected_barrier =
      hk_cdm_flush_recorded(&dev) && !HK_PERF(&dev, FULLCDMBARRIER)
         ? AGX_BARRIER_OVERLAP
         : AGX_BARRIER_ALL;
   assert(launch_count == (meta_fill ? count : count + 1));
   assert(published_launches == count);
   assert(cs.stats.flushes == 2);
   assert(launches[0].mem_flush_before ==
          (hk_cdm_memory_scope_form(&dev) && hk_va_tagged_caches(dev.dev.chip) &&
           dev.may_alias_memory));
   assert(published_xfer_global_store);
   assert(!cmd->state.xfer_global_store_recording);
   assert(!cmd->state.cs.cdm_stream_has_images);
   for (unsigned i = 0; i < count; ++i) {
      assert(launches[i].idx == expected_prop &&
             launches[i].barrier == expected_barrier &&
             launches[i].xfer_global_store);
   }
   if (!meta_fill) {
      const enum libagx_program expected_avail =
         count == 1 ? LIBAGX_WRITE_U32 : LIBAGX_WRITE_U32S;
      const enum agx_barrier expected_avail_bar =
         hk_cdm_flush_recorded(&dev) && !HK_PERF(&dev, FULLCDMBARRIER)
            ? AGX_BARRIER_NONE
            : AGX_BARRIER_ALL;
      assert(launches[count].idx == expected_avail &&
             launches[count].barrier == expected_avail_bar &&
             launches[count].xfer_global_store);
      assert(launches[count].mem_flush_before ==
             hk_cdm_memory_scope_form(&dev));
      assert(cs.has_unflushed_xfer_write);
   }
   vk_object_base_finish(&pool.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(cmd);
}
static void check_qcopy_batch(void)
{
   static uint32_t stream[0x1000];
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   vk_object_base_init(&dev.vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   struct hk_cs cs = {
      .cmd = cmd, .type = HK_CS_CDM, .start = stream, .current = stream,
      .end = stream + ARRAY_SIZE(stream),
   };
   list_inithead(&cmd->control_streams);
   cmd->current_cs.cs = &cs;
   cs.sync.kind = HK_SYNC_ALL;

   struct agx_va va0 = {.addr = 0x4100000000}, va1 = {.addr = 0x4200000000};
   struct agx_bo bo0 = {.va = &va0}, bo1 = {.va = &va1};
   struct hk_query_pool qp0 = {
      .bo = &bo0, .query_start = 64, .query_stride = 8,
   };
   struct hk_query_pool qp1 = {
      .bo = &bo1, .query_start = 64, .query_stride = 8,
   };
   vk_object_base_init(&dev.vk, &qp0.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   vk_object_base_init(&dev.vk, &qp1.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   qp0.vk.query_type = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
   qp0.vk.query_count = 8;
   qp1.vk.query_type = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR;
   qp1.vk.query_count = 8;

   struct hk_buffer dst = {0};
   vk_object_base_init(&dev.vk, &dst.vk.base, VK_OBJECT_TYPE_BUFFER);
   dst.vk.device_address = 0x4300000000ULL;
   dst.vk.size = 0x1000ULL;

   const struct hk_as_pending_qcopy qcopies[3] = {
      {
         .pool = &qp0, .first_query = 0, .query_count = 2,
         .dst_buffer = &dst, .dst_offset = 0, .stride = 8,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
         .dst_start = dst.vk.device_address,
         .dst_end = dst.vk.device_address + 16,
      },
      {
         .pool = &qp0, .first_query = 4, .query_count = 1,
         .dst_buffer = &dst, .dst_offset = 64, .stride = 8,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
         .dst_start = dst.vk.device_address + 64,
         .dst_end = dst.vk.device_address + 72,
      },
      {
         .pool = &qp1, .first_query = 1, .query_count = 3,
         .dst_buffer = &dst, .dst_offset = 128, .stride = 8,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
         .dst_start = dst.vk.device_address + 128,
         .dst_end = dst.vk.device_address + 152,
      },
   };

   launch_count = 0;
   hk_cmd_copy_query_pool_results_batch(cmd, qcopies, ARRAY_SIZE(qcopies));
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(launch_count == ARRAY_SIZE(qcopies));
   assert(cs.stats.query_copy_dispatches == 3);
   assert(cs.stats.query_copy_queries == 6);
   assert(!cmd->state.xfer_global_store_recording);
   assert(!cmd->state.cs.cdm_stream_has_images);
   const unsigned layout = libagx_query_layout_variant(1, true, false, 0);
   assert(cs.stats.flushes == 1);
   assert(launches[0].mem_flush_before ==
          (hk_cdm_memory_scope_form(&dev) && hk_va_tagged_caches(dev.dev.chip) &&
           dev.may_alias_memory));
   assert(cs.overlap_precomp_end == NULL);
   assert(cs.compute_attachments.count == 3);
   assert(cs.has_unflushed_xfer_write);
   const unsigned expected_idx = agx_chip_native_agx3(dev.dev.chip)
                                    ? LIBAGX_COPY_QUERY_G17P(layout)
                                    : LIBAGX_COPY_QUERY(layout);
   const enum agx_barrier expected_barrier =
      !HK_PERF(&dev, FULLCDMBARRIER) ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL;
   for (unsigned i = 0; i < ARRAY_SIZE(qcopies); ++i) {
      assert(launches[i].idx == expected_idx &&
             launches[i].barrier == expected_barrier &&
             launches[i].xfer_global_store);
   }

   vk_object_base_finish(&dst.vk.base);
   vk_object_base_finish(&qp1.vk.base);
   vk_object_base_finish(&qp0.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(cmd);
}
static void check_consecutive_qcopy_leading_flush(void)
{
   static uint32_t stream[0x1000];
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   vk_object_base_init(&dev.vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   struct hk_cs cs = {
      .cmd = cmd, .type = HK_CS_CDM, .start = stream, .current = stream,
      .end = stream + ARRAY_SIZE(stream),
   };
   list_inithead(&cmd->control_streams);
   cmd->current_cs.cs = &cs;
   cs.sync.kind = HK_SYNC_ALL;

   struct agx_va va0 = {.addr = 0x4400000000};
   struct agx_bo bo0 = {.va = &va0};
   struct hk_query_pool qp = {
      .bo = &bo0, .query_start = 64, .query_stride = 8,
   };
   vk_object_base_init(&dev.vk, &qp.vk.base, VK_OBJECT_TYPE_QUERY_POOL);
   qp.vk.query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS;
   qp.vk.query_count = 8;
   qp.vk.pipeline_statistics =
      VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;

   struct hk_buffer dst = {0};
   vk_object_base_init(&dev.vk, &dst.vk.base, VK_OBJECT_TYPE_BUFFER);
   dst.vk.device_address = 0x4500000000ULL;
   dst.vk.size = 0x1000ULL;

   const bool can_skip = agx_chip_cdm_pure_ssbo_weak(dev.dev.chip) &&
                         !hk_cmd_alias_scope(cmd) &&
                         !HK_PERF(&dev, FULLCDMBARRIER);
   launch_count = 0;
   for (unsigned i = 0; i < 3; ++i) {
      hk_CmdCopyQueryPoolResults(
         hk_cmd_buffer_to_handle(cmd), hk_query_pool_to_handle(&qp), i, 1,
         hk_buffer_to_handle(&dst), i * 16u, 8, VK_QUERY_RESULT_64_BIT);
   }
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(launch_count == 3);
   assert(cs.stats.query_copy_dispatches == 3);
   assert(cs.stats.flushes == (can_skip ? 1u : 3u));

   /* A pending deferred barrier between consecutive copies must force the
    * leading flush even on single-die coherent chips. */
   const uint32_t flushes_before = cs.stats.flushes;
   cs.pending_xfer_visibility_flush = true;
   hk_CmdCopyQueryPoolResults(
      hk_cmd_buffer_to_handle(cmd), hk_query_pool_to_handle(&qp), 3, 1,
      hk_buffer_to_handle(&dst), 48u, 8, VK_QUERY_RESULT_64_BIT);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(cs.stats.flushes == flushes_before + 1u);
   assert(!cs.pending_xfer_visibility_flush);

   vk_object_base_finish(&dst.vk.base);
   vk_object_base_finish(&qp.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   free(cmd);
}
static void meta_launches(void)
{
   const enum agx_chip saved_chip = dev.dev.chip;
   /* Structures with traversal bases of their own, which a copy rebases. */
   VkAccelerationStructureKHR as[3];
   for (unsigned i = 0; i < ARRAY_SIZE(as); ++i)
      assert(create_at(&as[i], 0x2000000000, 256 + i * 512) == VK_SUCCESS);
   dev.gen1_as_lock_ready = true;
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      dev.dev.chip = chips[i];
      check_copy(as[0], as[1], AGX_BARRIER_NONE);
      dev.perftest = HK_PERF_FULLCDMBARRIER;
      check_copy(as[0], as[1], AGX_BARRIER_ALL);
      dev.perftest = 0;
      /* Memory with a second address needs the flushes where the caches are
       * tagged by address. */
      dev.may_alias_memory = true;
      check_copy(as[0], as[1], hk_va_tagged_caches(chips[i]) ? AGX_BARRIER_ALL
                                                             : AGX_BARRIER_NONE);
      check_properties(as, ARRAY_SIZE(as));
      check_qcopy_batch();
      check_consecutive_qcopy_leading_flush();
      dev.may_alias_memory = false;
      check_properties(as, ARRAY_SIZE(as));
      check_qcopy_batch();
      check_consecutive_qcopy_leading_flush();
   }
   const enum agx_chip hal300_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };
   dev.g17p_native_as = false;
   dev.m5_native_as = true;
   for (unsigned i = 0; i < ARRAY_SIZE(hal300_chips); ++i) {
      dev.dev.chip = hal300_chips[i];
      dev.may_alias_memory = false;
      check_properties(as, ARRAY_SIZE(as));
      check_qcopy_batch();
      check_consecutive_qcopy_leading_flush();
      dev.may_alias_memory = true;
      check_properties(as, ARRAY_SIZE(as));
      check_qcopy_batch();
      check_consecutive_qcopy_leading_flush();
      dev.may_alias_memory = false;
      dev.perftest = HK_PERF_FULLCDMBARRIER;
      check_properties(as, ARRAY_SIZE(as));
      check_qcopy_batch();
      check_consecutive_qcopy_leading_flush();
      dev.perftest = 0;
   }
   dev.m5_native_as = false;
   dev.dev.chip = AGX_CHIP_G14G;
   dev.cdm_barrier_default_mask = agx2_cdm_barrier_default_word(dev.dev.chip);
   check_qcopy_batch();
   check_consecutive_qcopy_leading_flush();
   dev.g17p_native_as = true;
   dev.dev.chip = saved_chip;
   dev.gen1_as_lock_ready = false;
   for (unsigned i = 0; i < ARRAY_SIZE(as); ++i)
      destroy(as[i]);
   printf("PASS: records between the launches of copies and property batches\n");
}
static void free_fake_bo(struct agx_bo *bo)
{
   if (bo) {
      free(bo->_map);
      free(bo);
   }
}
static void m5_capture_replay(void)
{
   const enum agx_chip saved_chip = dev.dev.chip;
   const bool saved_g17p = dev.g17p_native_as;
   static struct agx_va m5_va = {.addr = 0x3000000000};
   dev.dev.chip = AGX_CHIP_G17G;
   dev.g17p_native_as = false;
   dev.m5_native_as = true;
   dev.m5_as_table_va = &m5_va;
   simple_mtx_init(&dev.m5_as_lock, mtx_plain);
   util_dynarray_init(&dev.m5_ases, NULL);
   util_dynarray_init(&dev.m5_as_table_pages, NULL);
   util_dynarray_init(&dev.m5_pending_as_ids, NULL);

   struct hk_buffer buffer = {0};
   buffer.vk.device_address = 0x2000000000;
   vk_object_base_init(&dev.vk, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);

   VkAccelerationStructureCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .createFlags =
         VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR,
      .buffer = hk_buffer_to_handle(&buffer),
      .offset = 256,
      .size = 20000,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .deviceAddress = 0x2000000100,
   };
   VkAccelerationStructureKHR as = VK_NULL_HANDLE;
   assert(hk_CreateAccelerationStructureKHR(
             hk_device_to_handle(&dev), &info, NULL, &as) == VK_SUCCESS);
   assert(as != VK_NULL_HANDLE);
   const VkAccelerationStructureDeviceAddressInfoKHR addr_info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = as,
   };
   assert(hk_GetAccelerationStructureDeviceAddressKHR(
             hk_device_to_handle(&dev), &addr_info) == 0x2000000100);
   struct vk_acceleration_structure *as_obj =
      vk_acceleration_structure_from_handle(as);
   assert(as_obj->driver_resource_id == 1);
   struct agx_bo *page0 = *util_dynarray_element(&dev.m5_as_table_pages,
                                                 struct agx_bo *, 0);
   assert(((uint64_t *)page0->_map)[2] == ALIGN_POT(0x2000000100ull, 1024ull));

   /* Wrong replay address must fail cleanly without leaking a table slot. */
   info.deviceAddress = 0x2000000200;
   VkAccelerationStructureKHR bad = (VkAccelerationStructureKHR)(uintptr_t)0xdead;
   assert(hk_CreateAccelerationStructureKHR(
             hk_device_to_handle(&dev), &info, NULL, &bad) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   assert(bad == VK_NULL_HANDLE);
   assert(util_dynarray_num_elements(&dev.m5_ases,
                                     struct vk_acceleration_structure *) == 1);

   /* An unbound buffer (device_address == 0) must not match offset alone. */
   buffer.vk.device_address = 0;
   info.deviceAddress = 256;
   bad = (VkAccelerationStructureKHR)(uintptr_t)0xdead;
   assert(hk_CreateAccelerationStructureKHR(
             hk_device_to_handle(&dev), &info, NULL, &bad) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   assert(bad == VK_NULL_HANDLE);
   assert(util_dynarray_num_elements(&dev.m5_ases,
                                     struct vk_acceleration_structure *) == 1);

   destroy(as);
   vk_object_base_finish(&buffer.vk.base);
   util_dynarray_foreach(&dev.m5_as_table_pages, struct agx_bo *, bo)
      free_fake_bo(*bo);
   util_dynarray_fini(&dev.m5_as_table_pages);
   util_dynarray_fini(&dev.m5_pending_as_ids);
   util_dynarray_fini(&dev.m5_ases);
   simple_mtx_destroy(&dev.m5_as_lock);
   dev.m5_as_table_va = NULL;
   dev.m5_native_as = false;
   dev.g17p_native_as = saved_g17p;
   dev.dev.chip = saved_chip;
   printf("PASS: M5 acceleration-structure capture/replay match and mismatch\n");
}
static double now(void)
{
   struct timespec ts;clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec + ts.tv_nsec * 1e-9;
}
int main(void)
{
   vk_object_base_init(NULL, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.vk.instance = &instance;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.g17p_native_as = true;
   simple_mtx_init(&dev.gen1_as_lock, mtx_plain);
   util_dynarray_init(&dev.gen1_ases, NULL);
   dev.gen1_as_free_head = UINT32_MAX;
   dev.gen1_as_ids = _mesa_pointer_hash_table_create(NULL);
   init_table(&dev.gen1_as_address_pages, 8);
   init_table(&dev.gen1_as_table_pages, 16);
   init_table(&dev.gen1_as_metadata_pages, 64);
   VkAccelerationStructureKHR as;
   fail_page = 1;
   assert(create(&as) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(util_dynarray_num_elements(&dev.gen1_ases, struct hk_gen1_as_slot) == 0);
   fail_page = 0;
   fail_insert = true;
   assert(create(&as) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(dev.gen1_as_free_head == 0);
   assert(create(&as) == VK_SUCCESS && id(as) == 1);
   destroy(as);
   const unsigned counts[] = {65536, 1048577};
   for (unsigned iteration = 0; iteration < 2; ++iteration) {
      unsigned count = counts[iteration];
      VkAccelerationStructureKHR *handles = calloc(count, sizeof(*handles));
      assert(handles);
      double start = now();
      for (unsigned i = 0; i < count; ++i) {
         assert(create(&handles[i]) == VK_SUCCESS);
         unsigned expected = i + 1;
         if (expected >= HK_GEN1_AS_TABLE_AS_SLOTS)
            expected += HK_GEN1_RQ_PHYSICAL_SLOTS;
         assert(id(handles[i]) == expected);
      }
      double created = now();
      for (unsigned i = 0; i < count; ++i)
         destroy(handles[i]);
      double destroyed = now();
      unsigned bound = util_dynarray_num_elements(&dev.gen1_ases, struct hk_gen1_as_slot);
      for (unsigned i = 0; i < count; ++i)
         assert(create(&handles[i]) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&dev.gen1_ases, struct hk_gen1_as_slot) == bound);
      /* A permutation crosses the reserved gap and all 16-bit boundaries. */
      for (unsigned i = 0; i < count; ++i)
         destroy(handles[(uint64_t)i * (count == 65536 ? 13 : 2) % count]);
      assert(dev.gen1_as_ids->entries == 0);
      printf("PASS: %u objects create %.3fs, ascending teardown %.3fs, complete ID reuse, permuted teardown\n",count,created-start,destroyed-created);
      free(handles);
      if (iteration == 0) {
         util_dynarray_clear(&dev.gen1_ases);
         dev.gen1_as_free_head = UINT32_MAX;
      }
   }
   buffer_alignment();
   windows();
   gpu_patched_table();
   meta_launches();
   m5_capture_replay();
   util_dynarray_foreach(&dev.gen1_as_windows, struct hk_gen1_as_window, win) {
      free_fake_bo(win->trampolines);
      free(win->va);
   }
   util_dynarray_fini(&dev.gen1_as_windows);
   free_fake_bo(dev.gen1_as_window_roots);
   finish_table(&dev.gen1_as_address_pages);
   finish_table(&dev.gen1_as_table_pages);
   finish_table(&dev.gen1_as_metadata_pages);
   _mesa_hash_table_destroy(dev.gen1_as_ids, NULL);
   util_dynarray_fini(&dev.gen1_ases);
   simple_mtx_destroy(&dev.gen1_as_lock);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   vk_object_base_finish(&instance.base);
   return 0;
}
