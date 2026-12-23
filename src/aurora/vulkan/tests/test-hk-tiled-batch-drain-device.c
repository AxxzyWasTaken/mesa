/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A drain of the queued tiled uploads keeps the state of the meta operation it
 * interrupts (run under the no-op DRM shim, one run per chip).
 *
 * vkCmdCopyBufferToImage() queues uploads to images without lossless
 * compression, and vkCmdDispatch() dispatches the queue before its own work.
 * An upload to a compressed image is a dispatch too: it binds a pipeline,
 * pushes the image and the source address, and dispatches. If the queue is
 * still open at that point, the drain binds the pipeline of the queue. Unless
 * it puts back what it found, the dispatch then runs the queue's shader again,
 * and nothing writes the compressed image. If its metadata is zero, G17P reads
 * the image as opaque magenta (mesa#3286).
 *
 * Record an upload that is queued and then one to a compressed image, first as
 * an application does, and then with the queue still open when the compressed
 * upload dispatches. Check that both launch the same shaders, and that each
 * dispatch keeps the push constants and descriptors it was recorded with.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE           256
#define MAX_LEVELS     2
#define MAX_DISPATCHES (1 + MAX_LEVELS)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkCommandPool pool;
static VkBuffer buffer;
static int failed;

/* What the hook of vkCmdDispatch() below sees. */
static struct {
   PFN_vkCmdDispatch dispatch;

   /* Uploads to put back into the queue ahead of the next dispatch. */
   struct hk_tiled_upload_pending reopen;

   /* The shaders launched, in order. */
   const struct hk_api_shader *shaders[MAX_DISPATCHES];
   unsigned dispatches, lost_push, lost_descriptors;
} hook;

/* The driver's own dispatches come through here. The state a dispatch leaves
 * is the state it launched with. */
static VKAPI_ATTR void VKAPI_CALL
hook_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (hook.reopen.count) {
      CHECK(cmd->in_meta && !cmd->tiled_upload_pending.count);
      cmd->tiled_upload_pending = hook.reopen;
      hook.reopen.count = 0;
   }

   uint8_t push[sizeof(desc->root.push)];
   memcpy(push, desc->root.push, sizeof(push));
   const uint32_t set_size = desc->push[0] ? desc->push[0]->size : 0;
   uint8_t *set = malloc(MAX2(set_size, 1));
   CHECK(set);
   if (set_size)
      memcpy(set, desc->push[0]->data, set_size);

   hook.dispatch(cb, x, y, z);

   CHECK(!cmd->tiled_upload_pending.count);
   CHECK(hook.dispatches < MAX_DISPATCHES);
   hook.shaders[hook.dispatches++] = cmd->state.cs.shader;
   hook.lost_push += memcmp(push, desc->root.push, sizeof(push)) != 0;
   hook.lost_descriptors +=
      set_size && (desc->push[0]->size != set_size ||
                   memcmp(set, desc->push[0]->data, set_size) != 0);
   free(set);
}

static VkImage
create_image(VkFormat format, VkImageUsageFlags usage, uint32_t levels)
{
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = levels,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | usage,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, &image) == VK_SUCCESS);
   return image;
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static VkDeviceMemory
bind_image(VkImage image)
{
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   const VkDeviceMemory memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, image, memory, 0) == VK_SUCCESS);
   return memory;
}

static void
discard(VkCommandBuffer cb, VkImage image, uint32_t levels)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

/* The levels go in one command: only the first one binds the pipeline. */
static void
upload(VkCommandBuffer cb, VkImage image, uint32_t levels)
{
   VkBufferImageCopy2 regions[MAX_LEVELS];
   CHECK(levels <= MAX_LEVELS);
   for (uint32_t l = 0; l < levels; ++l) {
      regions[l] = (VkBufferImageCopy2){
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = l * SIZE * SIZE * 4,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1},
         .imageExtent = {SIZE >> l, SIZE >> l, 1},
      };
   }
   const VkCopyBufferToImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = buffer,
      .dstImage = image,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = levels,
      .pRegions = regions,
   };
   PROC(CmdCopyBufferToImage2)(cb, &info);
}

static void
check(VkImage queued, VkImage compressed, uint32_t levels, bool open)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   discard(cb, queued, 1);
   discard(cb, compressed, levels);
   upload(cb, queued, 1);
   CHECK(cmd->tiled_upload_pending.count == 1);

   hook.dispatches = hook.lost_push = hook.lost_descriptors = 0;
   if (open) {
      hook.reopen = cmd->tiled_upload_pending;
      cmd->tiled_upload_pending.count = 0;
   }
   upload(cb, compressed, levels);
   CHECK(!hook.reopen.count && !cmd->tiled_upload_pending.count);

   /* One dispatch for the queue, then one for each level. The recording with
    * no queue left open says which shaders those are. */
   static const struct hk_api_shader *expected[MAX_DISPATCHES];
   CHECK(hook.dispatches == 1 + levels);
   if (!open)
      memcpy(expected, hook.shaders, sizeof(expected));
   unsigned lost_shader = 0;
   for (uint32_t l = 0; l < levels; ++l)
      lost_shader += hook.shaders[1 + l] != expected[1 + l] ||
                     hook.shaders[1 + l] == hook.shaders[0];
   const bool ok = hook.shaders[0] == expected[0] && !lost_shader &&
                   !hook.lost_push && !hook.lost_descriptors;
   printf("%s queue %s: of %u level(s), %u launched another shader, %u other "
          "push constants, %u other descriptors\n",
          ok ? "ok  " : "FAIL",
          open ? "open at the dispatch of a compressed upload"
               : "drained ahead of a compressed upload       ",
          levels, lost_shader, hook.lost_push, hook.lost_descriptors);
   if (!ok)
      failed = 1;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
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
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .textureCompressionBC = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 2 * SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkImage queued = create_image(VK_FORMAT_BC3_UNORM_BLOCK, 0, 1);
   const VkDeviceMemory queued_memory = bind_image(queued);
   CHECK(!hk_image_from_handle(queued)->planes[0].layout.compressed);

   struct hk_device *dev = hk_device_from_handle(device);
   printf("%s\n", agx_chip_name(dev->dev.chip));
   hook.dispatch = dev->vk.dispatch_table.CmdDispatch;
   dev->vk.dispatch_table.CmdDispatch = hook_CmdDispatch;

   for (uint32_t levels = 1; levels <= MAX_LEVELS; ++levels) {
      const VkImage compressed = create_image(
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, levels);
      const VkDeviceMemory memory = bind_image(compressed);
      CHECK(hk_image_from_handle(compressed)->planes[0].layout.compressed);

      check(queued, compressed, levels, false);
      check(queued, compressed, levels, true);

      PROC(DestroyImage)(device, compressed, NULL);
      PROC(FreeMemory)(device, memory, NULL);
   }

   dev->vk.dispatch_table.CmdDispatch = hook.dispatch;
   PROC(DestroyImage)(device, queued, NULL);
   PROC(FreeMemory)(device, queued_memory, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
