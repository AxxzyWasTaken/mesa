/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Sparse buffers bind in single 16 KiB pages. The program checks what the
 * driver reports for them, then binds the pages of one buffer to memory in
 * reverse order, leaves one page without memory, moves one to other memory, and
 * takes the memory of a third one away. Last, it binds a buffer that needs all
 * of its memory. Unless called with "bind-only", which also works without a
 * GPU, it fills each page through the buffer and looks for the values in the
 * memory.
 *
 * Addresses stay on 64 KiB boundaries, where D3D12 expects its tiles.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define PAGE_B    16384u
#define PAGES     16u
#define HOLE      5u
#define MOVED     9u
#define UNBOUND   2u
#define TIMEOUT   5000000000ull
#define UNTOUCHED 0xdeadbeefu

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL: %s: %d\n", #call, r_);                         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkFence fence;
static unsigned failures;

static void
expect(bool ok, const char *what, uint64_t got, uint64_t want)
{
   if (ok)
      return;
   fprintf(stderr, "FAIL: %s: got 0x%llx, want 0x%llx\n", what,
           (unsigned long long)got, (unsigned long long)want);
   failures++;
}

static void
finish(void)
{
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, TIMEOUT));
   CHECK(vkResetFences(dev, 1, &fence));
}

static VkBuffer
create_buffer(VkDeviceSize size, VkBufferCreateFlags flags)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .flags = flags,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev, &info, NULL, &buffer));
   return buffer;
}

static void
bind_pages(VkBuffer buffer, const VkSparseMemoryBind *binds, uint32_t count)
{
   const VkSparseBufferMemoryBindInfo buffer_bind = {
      .buffer = buffer,
      .bindCount = count,
      .pBinds = binds,
   };
   const VkBindSparseInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .bufferBindCount = 1,
      .pBufferBinds = &buffer_bind,
   };
   CHECK(vkQueueBindSparse(queue, 1, &info, fence));
   finish();
}

/* Fill page p of the buffer with base + p, and copy the buffer back. */
static void
fill_and_read(VkBuffer sparse, VkDeviceSize size, VkBuffer linear,
              uint32_t base)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &begin));
   for (uint32_t p = 0; p * PAGE_B < size; p++) {
      const VkDeviceSize left = size - p * PAGE_B;
      vkCmdFillBuffer(cmd, sparse, p * PAGE_B, left < PAGE_B ? left : PAGE_B,
                      base + p);
   }
   const VkMemoryBarrier to_copy = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_copy, 0, NULL,
                        0, NULL);
   const VkBufferCopy region = {.size = size};
   vkCmdCopyBuffer(cmd, sparse, linear, 1, &region);
   const VkMemoryBarrier to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, NULL, 0,
                        NULL);
   CHECK(vkEndCommandBuffer(cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &submit, fence));
   finish();
}

static void
expect_page(const uint32_t *map, uint32_t page, uint32_t want, const char *what)
{
   const uint32_t *words = map + page * (PAGE_B / 4);
   for (uint32_t i = 0; i < PAGE_B / 4; i++) {
      if (words[i] != want) {
         fprintf(stderr, "FAIL: %s, page %u, word %u: got 0x%x, want 0x%x\n",
                 what, page, i, words[i], want);
         failures++;
         return;
      }
   }
}

int
main(int argc, char **argv)
{
   const bool bind_only = argc > 1 && !strcmp(argv[1], "bind-only");

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      return 2;
   }

   VkPhysicalDeviceFeatures features;
   vkGetPhysicalDeviceFeatures(pdev, &features);
   if (!features.sparseBinding || !features.sparseResidencyBuffer) {
      fprintf(stderr, "sparseBinding or sparseResidencyBuffer missing\n");
      return 1;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("device: %s\n", props.deviceName);

   /* Else a page without memory may read as anything. */
   const bool strict = props.sparseProperties.residencyNonResidentStrict;
   printf("strict residency: %s\n", strict ? "yes" : "no, zeros not checked");

   const VkQueueFlags wanted = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
   VkQueueFamilyProperties families[8];
   uint32_t family_count = 8;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, families);
   uint32_t family = 0;
   while (family < family_count &&
          (families[family].queueFlags & wanted) != wanted)
      family++;
   if (family == family_count) {
      fprintf(stderr, "no compute queue with sparse binding\n");
      return 1;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features enabled12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures enabled = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyBuffer = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &enabled12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &enabled,
   };
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   vkGetDeviceQueue(dev, family, 0, &queue);
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   CHECK(vkCreateFence(dev, &fence_info, NULL, &fence));

   /* What the driver reports, with and without residency. The smallest
    * buffers come in pairs, so that their addresses are neighbours. */
   static const VkBufferCreateFlags kinds[] = {
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
   };
   static const VkDeviceSize sizes[] = {4, 4, PAGE_B + 4, PAGES * PAGE_B};
   for (unsigned k = 0; k < 2; k++) {
      VkBuffer buffers[4];
      for (unsigned s = 0; s < 4; s++) {
         buffers[s] = create_buffer(sizes[s], kinds[k]);
         VkMemoryRequirements reqs;
         vkGetBufferMemoryRequirements(dev, buffers[s], &reqs);
         const VkDeviceSize want = (sizes[s] + PAGE_B - 1) / PAGE_B * PAGE_B;
         expect(reqs.alignment == PAGE_B, "alignment", reqs.alignment, PAGE_B);
         expect(reqs.size == want, "size", reqs.size, want);
         const VkBufferDeviceAddressInfo address_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = buffers[s],
         };
         const VkDeviceAddress va = vkGetBufferDeviceAddress(dev, &address_info);
         expect(va && va % 65536 == 0, "address off a 64 KiB boundary", va,
                va & ~65535ull);
      }
      for (unsigned s = 0; s < 4; s++)
         vkDestroyBuffer(dev, buffers[s], NULL);
   }
   /* The pages below would break the bind rules of such a driver. */
   if (failures)
      return 1;

   VkBuffer sparse = create_buffer(PAGES * PAGE_B, kinds[1]);
   VkBuffer linear = create_buffer(PAGES * PAGE_B, 0);
   VkMemoryRequirements sparse_reqs, linear_reqs;
   vkGetBufferMemoryRequirements(dev, sparse, &sparse_reqs);
   vkGetBufferMemoryRequirements(dev, linear, &linear_reqs);

   VkPhysicalDeviceMemoryProperties mem_props;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          (!(sparse_reqs.memoryTypeBits & linear_reqs.memoryTypeBits &
             (1u << type)) ||
           (mem_props.memoryTypes[type].propertyFlags & host) != host))
      type++;
   if (type == mem_props.memoryTypeCount) {
      fprintf(stderr, "no host-visible memory for sparse buffers\n");
      return 1;
   }

   /* One page more than the buffer has, for the page that moves. */
   const VkMemoryAllocateFlagsInfo alloc_flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &alloc_flags,
      .allocationSize = (PAGES + 1) * PAGE_B,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory pages, readback;
   uint32_t *page_map, *linear_map;
   CHECK(vkAllocateMemory(dev, &alloc_info, NULL, &pages));
   CHECK(vkMapMemory(dev, pages, 0, VK_WHOLE_SIZE, 0, (void **)&page_map));
   alloc_info.allocationSize = linear_reqs.size;
   CHECK(vkAllocateMemory(dev, &alloc_info, NULL, &readback));
   CHECK(vkMapMemory(dev, readback, 0, VK_WHOLE_SIZE, 0, (void **)&linear_map));
   CHECK(vkBindBufferMemory(dev, linear, readback, 0));
   for (uint32_t i = 0; i < (PAGES + 1) * PAGE_B / 4; i++)
      page_map[i] = UNTOUCHED;

   VkSparseMemoryBind binds[PAGES];
   uint32_t bind_count = 0;
   for (uint32_t p = 0; p < PAGES; p++) {
      if (p == HOLE)
         continue;
      binds[bind_count++] = (VkSparseMemoryBind){
         .resourceOffset = p * PAGE_B,
         .size = PAGE_B,
         .memory = pages,
         .memoryOffset = (PAGES - 1 - p) * PAGE_B,
      };
   }
   bind_pages(sparse, binds, bind_count);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(vkAllocateCommandBuffers(dev, &cmd_info, &cmd));

   if (!bind_only) {
      fill_and_read(sparse, PAGES * PAGE_B, linear, 0x100);
      for (uint32_t p = 0; p < PAGES; p++) {
         expect_page(page_map, PAGES - 1 - p, p == HOLE ? UNTOUCHED : 0x100 + p,
                     "memory after the first fill");
         if (p != HOLE || strict)
            expect_page(linear_map, p, p == HOLE ? 0 : 0x100 + p,
                        "copy of the first fill");
      }
   }

   /* Only the moved page may change its memory. */
   binds[0] = (VkSparseMemoryBind){
      .resourceOffset = MOVED * PAGE_B,
      .size = PAGE_B,
      .memory = pages,
      .memoryOffset = PAGES * PAGE_B,
   };
   bind_pages(sparse, binds, 1);

   if (!bind_only) {
      fill_and_read(sparse, PAGES * PAGE_B, linear, 0x200);
      for (uint32_t p = 0; p < PAGES; p++) {
         const uint32_t want = p == HOLE    ? UNTOUCHED
                               : p == MOVED ? 0x100 + p
                                            : 0x200 + p;
         expect_page(page_map, PAGES - 1 - p, want, "memory after the move");
         if (p != HOLE || strict)
            expect_page(linear_map, p, p == HOLE ? 0 : 0x200 + p,
                        "copy after the move");
      }
      expect_page(page_map, PAGES, 0x200 + MOVED, "the moved page's memory");
   }

   /* A page whose memory is taken away leaves that memory alone. */
   binds[0] = (VkSparseMemoryBind){
      .resourceOffset = UNBOUND * PAGE_B,
      .size = PAGE_B,
   };
   bind_pages(sparse, binds, 1);

   if (!bind_only) {
      fill_and_read(sparse, PAGES * PAGE_B, linear, 0x300);
      for (uint32_t p = 0; p < PAGES; p++) {
         const bool none = p == HOLE || p == UNBOUND;
         const uint32_t want = p == HOLE      ? UNTOUCHED
                               : p == MOVED   ? 0x100 + p
                               : p == UNBOUND ? 0x200 + p
                                              : 0x300 + p;
         expect_page(page_map, PAGES - 1 - p, want, "memory after the unbind");
         if (!none || strict)
            expect_page(linear_map, p, none ? 0 : 0x300 + p,
                        "copy after the unbind");
      }
   }
   vkDestroyBuffer(dev, sparse, NULL);

   /* Without residency, a buffer needs memory for each page. The second page of
    * this one has a single word. */
   VkBuffer full = create_buffer(PAGE_B + 4, kinds[0]);
   for (uint32_t p = 0; p < 2; p++) {
      binds[p] = (VkSparseMemoryBind){
         .resourceOffset = p * PAGE_B,
         .size = PAGE_B,
         .memory = pages,
         .memoryOffset = (1 - p) * PAGE_B,
      };
   }
   bind_pages(full, binds, 2);

   if (!bind_only) {
      for (uint32_t i = 0; i < 2 * PAGE_B / 4; i++)
         page_map[i] = UNTOUCHED;
      fill_and_read(full, PAGE_B + 4, linear, 0x400);
      expect_page(page_map, 1, 0x400, "memory of the full buffer");
      expect_page(linear_map, 0, 0x400, "copy of the full buffer");
      expect(page_map[0] == 0x401, "its last word", page_map[0], 0x401);
      expect(page_map[1] == UNTOUCHED, "the word behind it", page_map[1],
             UNTOUCHED);
      expect(linear_map[PAGE_B / 4] == 0x401, "copy of its last word",
             linear_map[PAGE_B / 4], 0x401);
   }

   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyBuffer(dev, full, NULL);
   vkDestroyBuffer(dev, linear, NULL);
   vkFreeMemory(dev, pages, NULL);
   vkFreeMemory(dev, readback, NULL);
   vkDestroyFence(dev, fence, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   if (failures)
      return 1;
   printf("sparse buffer pages%s: ok\n", bind_only ? " (bind only)" : "");
   return 0;
}
