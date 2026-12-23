/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The zero guard page behind a sparse buffer without GPU soft faults (run under
 * the no-op DRM shim, one run per chip).
 *
 * The hardware may read past the end of a buffer. Without soft faults, that
 * needs a mapped page, so the driver maps a read-only zero page behind each
 * range. The application binds memory up to the next 16 KiB, so the guard has
 * to follow there, though the address of the buffer sits on a 64 KiB boundary.
 *
 * Create sparse buffers, bind all of their memory, and check the last map of
 * each page up to and including the guard, in the writable range and in its
 * read-only alias.
 */
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static int (*real_bind)(struct agx_device *dev,
                        struct drm_asahi_gem_bind_op *ops, uint32_t count);
static struct drm_asahi_gem_bind_op recorded[64];
static unsigned recorded_count;
static int failed;

static int
record_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
            uint32_t count)
{
   CHECK(recorded_count + count <= ARRAY_SIZE(recorded));
   for (uint32_t i = 0; i < count; ++i)
      recorded[recorded_count++] = ops[i];
   return real_bind(dev, ops, count);
}

/* The last bind of the page at addr, NULL if there is none */
static const struct drm_asahi_gem_bind_op *
last_bind(uint64_t addr)
{
   for (unsigned i = recorded_count; i-- > 0;) {
      const struct drm_asahi_gem_bind_op *op = &recorded[i];
      if (addr >= op->addr && addr - op->addr < op->range)
         return op->flags & DRM_ASAHI_BIND_UNBIND ? NULL : op;
   }
   return NULL;
}

static void
check_buffer(VkQueue queue, uint64_t size, VkBufferCreateFlags flags)
{
   struct agx_device *dev = &hk_device_from_handle(device)->dev;
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .flags = flags,
      .size = size,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   recorded_count = 0;
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);

   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   CHECK(req.size == align64(size, AIL_PAGESIZE));
   const VkMemoryAllocateInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &memory_info, NULL, &memory) ==
         VK_SUCCESS);

   const VkSparseMemoryBind bind = {.size = req.size, .memory = memory};
   const VkSparseBufferMemoryBindInfo buffer_bind = {
      .buffer = buffer,
      .bindCount = 1,
      .pBinds = &bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .bufferBindCount = 1,
      .pBufferBinds = &buffer_bind,
   };
   CHECK(PROC(QueueBindSparse)(queue, 1, &bind_info, VK_NULL_HANDLE) ==
         VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);

   const struct agx_va *va = hk_buffer_from_handle(buffer)->va;
   CHECK(va && va->addr % (64 * 1024) == 0);
   for (unsigned alias = 0; alias < 2; ++alias) {
      const uint64_t base =
         alias ? agx_rw_addr_to_ro(dev, va->addr) : va->addr;
      for (uint64_t page = 0; page <= req.size; page += AIL_PAGESIZE) {
         const struct drm_asahi_gem_bind_op *op = last_bind(base + page);
         const bool guard = page == req.size;
         const struct agx_bo *bo =
            guard ? dev->zero_bo : hk_device_memory_from_handle(memory)->bo;
         const bool writable = !guard && !alias;
         if (op && op->handle == bo->uapi_handle &&
             !!(op->flags & DRM_ASAHI_BIND_WRITE) == writable)
            continue;
         fprintf(stderr,
                 "FAIL: flags 0x%x, size %llu, %s alias: %s at 0x%llx %s\n",
                 flags, (unsigned long long)size,
                 alias ? "read-only" : "writable",
                 guard ? "guard page" : "memory", (unsigned long long)page,
                 op ? "has another map" : "is not mapped");
         failed = 1;
      }
   }

   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceFeatures features = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyBuffer = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   VkQueue queue;
   PROC(GetDeviceQueue)(device, 0, 0, &queue);

   struct agx_device *dev = &hk_device_from_handle(device)->dev;
   printf("%s\n", agx_chip_name(dev->chip));
   CHECK(!agx_has_soft_fault(dev) && dev->guard_size == AIL_PAGESIZE);
   real_bind = dev->ops.bo_bind;
   dev->ops.bo_bind = record_bind;

   const uint64_t sizes[] = {4, AIL_PAGESIZE + 4, 64 * 1024, 64 * 1024 + 4};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      check_buffer(queue, sizes[i], VK_BUFFER_CREATE_SPARSE_BINDING_BIT);
      check_buffer(queue, sizes[i],
                   VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                      VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT);
   }

   dev->ops.bo_bind = real_bind;
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
