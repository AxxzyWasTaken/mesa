/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

extern const agx_device_ops_t agx_device_drm_ops;

static unsigned calls, remaining, limit, fail_at;
static struct drm_asahi_gem_bind_op *next;

__typeof__(drmIoctl) __wrap_drmIoctl;
int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   const struct drm_asahi_vm_bind *bind = arg;
   assert(request == DRM_IOCTL_ASAHI_VM_BIND);
   assert(bind->stride == sizeof(*next));
   assert(remaining && bind->num_binds == MIN2(remaining, limit));
   if (!next)
      next = (void *)(uintptr_t)bind->userptr;
   assert(bind->userptr == (uintptr_t)next);
   next += bind->num_binds;
   remaining -= bind->num_binds;

   if (++calls == fail_at) {
      errno = ENOMEM;
      return -1;
   }
   return 0;
}

static void
check_batches(enum agx_chip chip, unsigned count, unsigned expected_calls)
{
   static struct drm_asahi_gem_bind_op ops[32768];
   struct agx_device dev = {.chip = chip};
   next = ops;
   remaining = count;
   limit = expected_calls == 1 ? count : 4096;
   calls = fail_at = 0;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, count) == 0);
   assert(!remaining && calls == expected_calls);
}

static void
check_partial_failure(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.vk.base.client_visible = true;
   dev.dev.chip = AGX_CHIP_G16G;
   dev.dev.ops = agx_device_drm_ops;
   dev.dev.sparse_ro_offset = 1ull << 38;

   /* Reusing one memory page prevents coalescing. Each page adds a
    * writable mapping and its read-only shadow.
    */
   VkSparseMemoryBind binds[2049] = {0};
   struct agx_va va = {.addr = 0x10000};
   struct agx_bo bo = {.uapi_handle = 42}, fill = {0};
   dev.sparse_fill = &fill;
   struct hk_device_memory memory = {.bo = &bo};
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[DIV_ROUND_UP(ARRAY_SIZE(binds), 32)];
   } map = {0};
   struct agx_bo map_bo = {.dev = &dev.dev, ._map = &map, .size = sizeof(map)};
   struct hk_buffer buffer = {.va = &va,
                              .sparse_map = &map_bo,
                              .sparse_map_entries = ARRAY_SIZE(binds)};
   vk_object_base_init(&dev.vk, &memory.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&dev.vk, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   for (unsigned i = 0; i < ARRAY_SIZE(binds); ++i) {
      binds[i].memory = hk_device_memory_to_handle(&memory);
      binds[i].resourceOffset = i * 0x4000;
      binds[i].size = 0x4000;
   }
   VkSparseBufferMemoryBindInfo info = {.buffer = hk_buffer_to_handle(&buffer),
                                        .bindCount = ARRAY_SIZE(binds),
                                        .pBinds = binds};
   struct vk_queue_submit submit = {.buffer_bind_count = 1,
                                    .buffer_binds = &info};

   next = NULL;
   remaining = 2 * ARRAY_SIZE(binds);
   limit = 4096;
   calls = 0;
   fail_at = 2;
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 2 && !remaining);
   assert(vk_device_is_lost(&dev.vk));
   for (unsigned i = 0; i < ARRAY_SIZE(map.bits); ++i)
      assert(map.bits[i] == 0);
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 2);

   vk_object_base_finish(&buffer.vk.base);
   vk_object_base_finish(&memory.vk.base);
   vk_object_base_finish(&dev.vk.base);
}

int
main(void)
{
   check_batches(AGX_CHIP_G16G, 4096, 1);
   check_batches(AGX_CHIP_G16G, 4097, 2);
   check_batches(AGX_CHIP_G16G, 32768, 8);
   check_batches(AGX_CHIP_G15G, 32768, 1);
   check_batches(AGX_CHIP_G17P, 32768, 1);
   check_batches(AGX_CHIP_G18G, 32768, 1);
   check_partial_failure();
   return 0;
}
