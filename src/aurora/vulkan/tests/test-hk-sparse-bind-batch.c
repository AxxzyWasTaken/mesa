/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

extern const agx_device_ops_t agx_device_drm_ops;

static unsigned calls, remaining, kernel_limit, fail_at;
static int fail_errno, vm_sticky_error;
static struct drm_asahi_gem_bind_op *next;

__typeof__(drmIoctl) __wrap_drmIoctl;
int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GET_PARAMS) {
      struct drm_asahi_get_params *p = arg;
      assert(p->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS);
      struct drm_asahi_vm_status *st = (void *)(uintptr_t)p->pointer;
      st->error = vm_sticky_error;
      return 0;
   }

   const struct drm_asahi_vm_bind *bind = arg;
   assert(request == DRM_IOCTL_ASAHI_VM_BIND);
   assert(bind->stride == sizeof(*next));
   assert(remaining && bind->num_binds <= remaining);
   if (!next)
      next = (void *)(uintptr_t)bind->userptr;
   assert(bind->userptr == (uintptr_t)next);

   ++calls;
   if (calls == fail_at) {
      errno = fail_errno;
      return -1;
   }

   if (kernel_limit && bind->num_binds > kernel_limit) {
      errno = EINVAL;
      return -1;
   }

   next += bind->num_binds;
   remaining -= bind->num_binds;
   return 0;
}

static void
check_batches(enum agx_chip chip, unsigned count, unsigned limit,
              unsigned expected_calls, unsigned expected_second_calls)
{
   static struct drm_asahi_gem_bind_op ops[32768];
   struct agx_device dev = {.chip = chip};

   next = ops;
   remaining = count;
   kernel_limit = limit;
   calls = fail_at = 0;
   fail_errno = 0;
   vm_sticky_error = 0;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, count) == 0);
   assert(!remaining && calls == expected_calls);

   /* Second identical bind uses cached cap when kernel enforced one. */
   next = ops;
   remaining = count;
   calls = 0;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, count) == 0);
   assert(!remaining && calls == expected_second_calls);
}

static void
check_no_fallback_on_vm_error_or_enomem(void)
{
   static struct drm_asahi_gem_bind_op ops[4097];
   struct agx_device dev = {.chip = AGX_CHIP_G16G, .params = {.features = DRM_ASAHI_FEATURE_VM_STATUS}};

   /* Sticky VM error + EINVAL must not retry in chunks. */
   next = ops;
   remaining = ARRAY_SIZE(ops);
   kernel_limit = 4096;
   calls = fail_at = 0;
   vm_sticky_error = -EIO;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == -1);
   assert(errno == EINVAL && calls == 1 && remaining == ARRAY_SIZE(ops));
   assert(dev.vm_bind_limit == 0);

   /* Non-EINVAL (e.g. ENOMEM) on oversized bind must not split. */
   next = ops;
   remaining = ARRAY_SIZE(ops);
   kernel_limit = 0;
   vm_sticky_error = 0;
   calls = 0;
   fail_at = 1;
   fail_errno = ENOMEM;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == -1);
   assert(errno == ENOMEM && calls == 1 && remaining == ARRAY_SIZE(ops));
   assert(dev.vm_bind_limit == 0);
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
   dev.dev.chip = AGX_CHIP_G15S;
   dev.dev.ops = agx_device_drm_ops;
   dev.dev.sparse_ro_offset = 1ull << 38;

   /* Reusing one memory page prevents coalescing. Each page adds a
    * writable mapping and its read-only shadow (4098 ops total).
    */
   VkSparseMemoryBind binds[2049] = {0};
   struct agx_va va = {.addr = 0x10000};
   struct agx_bo bo = {.uapi_handle = 42}, fill = {0};
   dev.sparse_fill = &fill;
   struct hk_device_memory memory = {.bo = &bo};
   simple_mtx_init(&memory.shader_reach.lock, mtx_plain);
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

   /* Call 1: oversized single ioctl rejected with EINVAL.
    * Call 2: first 4096-op chunk succeeds.
    * Call 3: second 2-op chunk fails with ENOMEM -> AGX_BO_BIND_PARTIAL.
    */
   next = NULL;
   remaining = 2 * ARRAY_SIZE(binds);
   kernel_limit = 4096;
   vm_sticky_error = 0;
   calls = 0;
   fail_at = 3;
   fail_errno = ENOMEM;
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 3 && remaining == 2);
   assert(vk_device_is_lost(&dev.vk));
   for (unsigned i = 0; i < ARRAY_SIZE(map.bits); ++i)
      assert(map.bits[i] == 0);
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 3);

   /* Even a partially failed bind may have mapped this allocation. */
   assert(!hk_device_memory_writes_are_recorded(&memory, 0, 0x4000, false));
   simple_mtx_destroy(&memory.shader_reach.lock);
   vk_object_base_finish(&buffer.vk.base);
   vk_object_base_finish(&memory.vk.base);
   vk_object_base_finish(&dev.vk.base);
}

int
main(void)
{
   /* Kernels without the 4096 cap keep single-ioctl submission on all chips. */
   check_batches(AGX_CHIP_G16G, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G15G, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G17P, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G18G, 32768, 0, 1, 1);

   /* Kernels enforcing MAX_BINDS=4096 fall back to 4096-op chunks regardless of chip. */
   check_batches(AGX_CHIP_G16G, 4096, 4096, 1, 1);
   check_batches(AGX_CHIP_G16G, 4097, 4096, 3, 2);
   check_batches(AGX_CHIP_G16G, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15G, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15S, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15C, 32768, 4096, 9, 8);

   check_no_fallback_on_vm_error_or_enomem();
   check_partial_failure();
   return 0;
}
