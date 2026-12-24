/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Uploads that streaming records one at a time share a launch (run under the
 * no-op DRM shim, one run per chip).
 *
 * vkd3d-proton records each D3D12 texture copy as a transition to the copy
 * layout, a vkCmdCopyBufferToImage2 with one region and a transition back, all
 * between copy stages. Those barriers order an upload only with transfers of
 * the same bytes, so the queue of tiled uploads stays open across them, also
 * while other memory of the device has a second GPU address.
 *
 * Record such sequences and count the launches. Then check that an upload
 * that does depend on a queued one gets a launch of its own, behind a barrier
 * record that it does not overwrite, and that barriers which reach beyond
 * transfers still dispatch the queue.
 */
#include "hk_buffer.h"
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

#define UPLOADS 16
#define SIZE    256
#define LAYERS  300

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkCommandPool pool;
static VkCommandBuffer cb;
static struct hk_cmd_buffer *cmd;
static int failed;

/* The source of the uploads, their images, and an image whose memory a buffer
 * shares. */
static VkBuffer buffer, shared_buffer;
static VkImage images[UPLOADS], shared_image;

/* What the hook of vkCmdDispatch() below sees. */
static struct {
   PFN_vkCmdDispatch dispatch;
   unsigned launches;
   /* Launches that overwrote the ordering record before them, and so run
    * beside the launch that it ended. */
   unsigned overlaps;
   /* The end of the stream behind the last launch. */
   const struct hk_cs *cs;
   uint64_t chunk;
   const uint32_t *end;
} hook;

static bool
is_launch(uint32_t word)
{
   return word >> 29 == AGX_CDM_BLOCK_TYPE_LAUNCH;
}

/* The driver's own dispatches come through here. */
static VKAPI_ATTR void VKAPI_CALL
hook_CmdDispatch(VkCommandBuffer handle, uint32_t x, uint32_t y, uint32_t z)
{
   hook.dispatch(handle, x, y, z);

   const struct hk_cs *cs = cmd->current_cs.cs;
   CHECK(cs);
   if (hook.launches && hook.cs == cs && hook.chunk == cs->chunk.gpu)
      hook.overlaps += is_launch(hook.end[-1]);
   hook.launches++;
   hook.cs = cs;
   hook.chunk = cs->chunk.gpu;
   hook.end = cs->current;
}

#define COPY  VK_PIPELINE_STAGE_2_COPY_BIT
#define ALL   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define WRITE VK_ACCESS_2_TRANSFER_WRITE_BIT
#define L(x)  VK_IMAGE_LAYOUT_##x

#define READ VK_ACCESS_2_TRANSFER_READ_BIT

static void
image_barrier(VkImage image, VkPipelineStageFlags2 src,
              VkAccessFlags2 src_access, VkImageLayout old,
              VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access,
              VkImageLayout new)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
      .oldLayout = old,
      .newLayout = new,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                           VK_REMAINING_MIP_LEVELS, 0,
                           VK_REMAINING_ARRAY_LAYERS},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
memory_barrier(VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
               VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
upload_region(VkBuffer src, VkDeviceSize offset, VkImage image, uint32_t level,
              uint32_t layer, uint32_t layers, VkOffset3D at, VkExtent3D extent)
{
   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = offset,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, layers},
      .imageOffset = at,
      .imageExtent = extent,
   };
   const VkCopyBufferToImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = src,
      .dstImage = image,
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   PROC(CmdCopyBufferToImage2)(cb, &info);
}

/* The whole first level of an image. */
static void
upload(VkBuffer src, VkDeviceSize offset, VkImage image)
{
   upload_region(src, offset, image, 0, 0, 1, (VkOffset3D){0},
                 (VkExtent3D){SIZE, SIZE, 1});
}

/* Whether what was recorded behind the last hooked launch kept its record. */
static bool
kept_record(void)
{
   const struct hk_cs *cs = cmd->current_cs.cs;
   const uint32_t *current = cs->current;
   return cs == hook.cs && cs->chunk.gpu == hook.chunk && current > hook.end &&
          !is_launch(hook.end[-1]);
}

/* The barriers of vkd3d-proton around an upload. */
static void
before(VkImage image, VkImageLayout old, VkImageLayout copy)
{
   image_barrier(image, COPY, 0, old, COPY, WRITE, copy);
}

static void
after(VkImage image, VkImageLayout copy, VkImageLayout new)
{
   image_barrier(image, COPY, WRITE, copy, COPY, 0, new);
}

/* An upload that touches the same bytes as the one before. */
static void
write_after_write(void)
{
   memory_barrier(COPY, WRITE, COPY, WRITE);
}

static void
begin(void)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   cmd = hk_cmd_buffer_from_handle(cb);
   hook.launches = hook.overlaps = 0;
   hook.cs = NULL;
}

static unsigned
queued(void)
{
   return cmd->tiled_upload_pending.count;
}

static void
end(const char *name, const char *detail, bool ok)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   printf("  %s %s%s\n", ok ? "ok  " : "FAIL", name, detail);
   failed |= !ok;
}

/* The uploads take this many launches, none beside another. */
static void
expect(const char *name, unsigned launches)
{
   hk_tiled_upload_pending_drain(cmd);
   char detail[64];
   snprintf(detail, sizeof(detail), ": %u launch(es), %u overlap",
            hook.launches, hook.overlaps);
   end(name, detail, hook.launches == launches && !hook.overlaps);
}

/* The last barrier leaves this many uploads queued. */
static void
expect_queued(const char *name, unsigned count)
{
   const unsigned left = queued();
   char detail[64];
   snprintf(detail, sizeof(detail), ": %u left in the queue", left);
   end(name, detail, left == count);
}

static const struct {
   const char *name;
   bool before;
   VkImageLayout old, copy;
   bool after, barrier;
} sequences[] = {
   {"discard, TRANSFER_DST and back", true, L(UNDEFINED),
    L(TRANSFER_DST_OPTIMAL), true},
   {"SHADER_READ_ONLY, TRANSFER_DST and back", true,
    L(SHADER_READ_ONLY_OPTIMAL), L(TRANSFER_DST_OPTIMAL), true},
   {"GENERAL, TRANSFER_DST and back", true, L(GENERAL), L(TRANSFER_DST_OPTIMAL),
    true},
   {"discard to GENERAL", true, L(UNDEFINED), L(GENERAL)},
   {"GENERAL throughout", true, L(GENERAL), L(GENERAL)},
   {"no transition, copy to copy barrier", false, L(GENERAL), L(GENERAL), false,
    true},
   {"discard to GENERAL, copy to copy barrier", true, L(UNDEFINED), L(GENERAL),
    false, true},
};

/* Uploads to different images. `flushed`: behind other transfers and a strong
 * flush in the same stream. */
static void
check_sequence(unsigned s, bool flushed)
{
   begin();
   if (flushed) {
      PROC(CmdFillBuffer)(cb, buffer, 0, 64, 0);
      memory_barrier(
         ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, ALL,
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      CHECK(cmd->current_cs.cs);
      hook.launches = 0;
   }
   for (unsigned i = 0; i < UPLOADS; ++i) {
      if (sequences[s].before)
         before(images[i], sequences[s].old, sequences[s].copy);
      upload(buffer, i * SIZE * SIZE, images[i]);
      if (sequences[s].after)
         after(images[i], sequences[s].copy, L(SHADER_READ_ONLY_OPTIMAL));
      if (sequences[s].barrier)
         write_after_write();
   }

   /* One flush for what came before the queue and one behind it, instead of
    * one for each upload. */
   hk_tiled_upload_pending_drain(cmd);
   const unsigned flushes = cmd->current_cs.cs->stats.flushes;
   char detail[96];
   snprintf(detail, sizeof(detail), "%s: %u launch(es), %u flush(es)",
            flushed ? ", behind a flush" : "", hook.launches, flushes);
   end(sequences[s].name, detail, hook.launches == 1 && flushes <= 1 + flushed);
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

static VkImage
create_image(VkFormat format, uint32_t size, uint32_t levels, uint32_t layers,
             VkDeviceMemory *memory)
{
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {size, size, 1},
      .mipLevels = levels,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, &image) == VK_SUCCESS);
   CHECK(!hk_image_from_handle(image)->planes[0].layout.compressed);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   *memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, image, *memory, 0) == VK_SUCCESS);
   return image;
}

static VkBuffer
create_buffer(VkDeviceSize size, VkDeviceMemory memory)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage =
         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer b;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &b) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, b, &req);
   if (!memory)
      memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, b, memory, 0) == VK_SUCCESS);
   return b;
}

/* Uploads to every level and layer of an image, down to levels smaller than a
 * block, and of a few blocks off the tile edges share a launch: they write
 * different bytes. */
static void
check_shapes(void)
{
   static const struct {
      const char *name;
      VkFormat format;
      uint32_t block_B;
   } formats[] = {
      {"BC1", VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8},
      {"BC2", VK_FORMAT_BC2_UNORM_BLOCK, 16},
      {"BC3", VK_FORMAT_BC3_SRGB_BLOCK, 16},
      {"BC4", VK_FORMAT_BC4_UNORM_BLOCK, 8},
      {"BC5", VK_FORMAT_BC5_SNORM_BLOCK, 16},
      {"BC6H", VK_FORMAT_BC6H_UFLOAT_BLOCK, 16},
      {"BC7", VK_FORMAT_BC7_UNORM_BLOCK, 16},
   };
   const uint32_t levels = 9, layers = 3;
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      VkDeviceMemory memory;
      const VkImage image =
         create_image(formats[f].format, SIZE, levels, layers, &memory);
      char name[96];

      begin();
      uint64_t offset = 0;
      for (uint32_t layer = 0; layer < layers; ++layer) {
         for (uint32_t l = 0; l < levels; ++l) {
            const uint32_t size = MAX2(SIZE >> l, 1);
            before(image, L(GENERAL), L(GENERAL));
            upload_region(buffer, offset, image, l, layer, 1, (VkOffset3D){0},
                          (VkExtent3D){size, size, 1});
            offset += DIV_ROUND_UP(size, 4) * DIV_ROUND_UP(size, 4) *
                      formats[f].block_B;
         }
      }
      snprintf(name, sizeof(name), "%s: %u levels of %u layers",
               formats[f].name, levels, layers);
      expect(name, 1);

      /* A row of three blocks away from every tile edge, from a source that
       * is aligned to nothing but a block, then the partial block that ends
       * the 2x2 level. */
      begin();
      before(image, L(GENERAL), L(GENERAL));
      upload_region(buffer, formats[f].block_B, image, 0, 1, 1,
                    (VkOffset3D){4, 12, 0}, (VkExtent3D){12, 4, 1});
      before(image, L(GENERAL), L(GENERAL));
      upload_region(buffer, 5 * formats[f].block_B, image, 7, 1, 1,
                    (VkOffset3D){0}, (VkExtent3D){2, 2, 1});
      snprintf(name, sizeof(name), "%s: single blocks", formats[f].name);
      expect(name, 1);

      PROC(DestroyImage)(device, image, NULL);
      PROC(FreeMemory)(device, memory, NULL);
   }

   /* The queue holds HK_TILED_UPLOAD_BATCH_REGIONS uploads. */
   VkDeviceMemory memory;
   const VkImage image =
      create_image(VK_FORMAT_BC7_UNORM_BLOCK, 16, 1, LAYERS, &memory);
   begin();
   for (uint32_t layer = 0; layer < LAYERS; ++layer) {
      before(image, L(GENERAL), L(GENERAL));
      upload_region(buffer, layer * 256, image, 0, layer, 1, (VkOffset3D){0},
                    (VkExtent3D){16, 16, 1});
   }
   expect("more uploads than a batch holds",
          DIV_ROUND_UP(LAYERS, HK_TILED_UPLOAD_BATCH_REGIONS));
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, memory, NULL);
}

/* An upload that depends on a queued one takes a launch of its own behind the
 * barrier between the two. */
static void
check_dependent(void)
{
   const VkDeviceSize half = UPLOADS / 2 * SIZE * SIZE;

   begin();
   upload(buffer, 0, images[0]);
   write_after_write();
   upload(buffer, half, images[0]);
   expect("write after write of a level", 2);

   /* Transitions alone order the two, and the first one makes the write
    * available. */
   begin();
   before(images[0], L(UNDEFINED), L(TRANSFER_DST_OPTIMAL));
   upload(buffer, 0, images[0]);
   after(images[0], L(TRANSFER_DST_OPTIMAL), L(SHADER_READ_ONLY_OPTIMAL));
   before(images[0], L(SHADER_READ_ONLY_OPTIMAL), L(TRANSFER_DST_OPTIMAL));
   upload(buffer, half, images[0]);
   after(images[0], L(TRANSFER_DST_OPTIMAL), L(SHADER_READ_ONLY_OPTIMAL));
   expect("write after write behind a chain of transitions", 2);

   /* The queue is not only the upload that the dependent one follows. */
   begin();
   for (unsigned i = 0; i < UPLOADS; ++i) {
      before(images[i], L(GENERAL), L(GENERAL));
      upload(buffer, i * SIZE * SIZE, images[i]);
   }
   write_after_write();
   upload(buffer, half, images[3]);
   expect("write after write of an earlier upload", 2);

   begin();
   upload(buffer, 0, shared_image);
   memory_barrier(COPY, WRITE, COPY, READ);
   upload(shared_buffer, 0, images[0]);
   expect("read after write through a buffer", 2);

   begin();
   upload(shared_buffer, 0, images[0]);
   memory_barrier(COPY, 0, COPY, WRITE);
   upload(buffer, 0, shared_image);
   expect("write after read through a buffer", 2);

   /* Other transfers run behind the queue and keep the record between. */
   begin();
   upload(buffer, 0, images[0]);
   memory_barrier(COPY, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, WRITE);
   CHECK(queued() == 1);
   PROC(CmdFillBuffer)(cb, buffer, 0, 64, 0);
   CHECK(!queued());
   expect("a fill of the source", 2);

   /* All layers at once take a launch that may overlap the one before. */
   VkDeviceMemory memory;
   const VkImage layers =
      create_image(VK_FORMAT_BC7_UNORM_BLOCK, SIZE, 1, 3, &memory);
   begin();
   upload(buffer, 0, layers);
   write_after_write();
   CHECK(queued() == 1);
   upload_region(buffer, 0, layers, 0, 0, 3, (VkOffset3D){0},
                 (VkExtent3D){SIZE, SIZE, 1});
   end("write after write by an upload of all layers", "",
       !queued() && hook.launches == 1 && kept_record());
   PROC(DestroyImage)(device, layers, NULL);
   PROC(FreeMemory)(device, memory, NULL);
}

/* What the queue may stay open across, and what it may not. */
static void
check_barriers(bool alias)
{
   const VkPipelineStageFlags2 fs = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkAccessFlags2 sampled = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

   begin();
   upload(buffer, 0, images[0]);
   memory_barrier(
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, WRITE | READ,
      VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT,
      WRITE | READ);
   expect_queued("any transfer to any transfer", 1);

   begin();
   upload(buffer, 0, images[0]);
   memory_barrier(COPY, WRITE, VK_PIPELINE_STAGE_2_HOST_BIT,
                  VK_ACCESS_2_HOST_READ_BIT);
   expect_queued("copy to host", 0);

   begin();
   upload(buffer, 0, images[0]);
   image_barrier(images[0], COPY, WRITE, L(TRANSFER_DST_OPTIMAL), COPY, READ,
                 L(TRANSFER_SRC_OPTIMAL));
   expect_queued("transition to TRANSFER_SRC", 0);

   /* While memory has a second address, shaders and other work may read the
    * upload through it: only transfers are known not to. */
   begin();
   upload(buffer, 0, images[0]);
   memory_barrier(COPY, WRITE, fs, sampled);
   expect_queued("copy to fragment shader",
                 !alias && agx_chip_cdm_pure_ssbo_weak(
                              hk_cmd_buffer_device(cmd)->dev.chip));

   /* A barrier that the queue stayed open across counts from the uploads on:
    * the dependency behind the queue is flushed for work after it. */
   begin();
   for (unsigned i = 0; i < 2; ++i) {
      upload(buffer, i * SIZE * SIZE, images[i]);
      after(images[i], L(TRANSFER_DST_OPTIMAL), L(SHADER_READ_ONLY_OPTIMAL));
   }
   memory_barrier(COPY, WRITE, ALL,
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   const struct hk_cs *cs = cmd->current_cs.cs;
   const bool flushed = !queued() && cs &&
                        cs->current == cs->strong_flush_end &&
                        (!alias || cs->current == cs->memory_flush_end);
   end("the uploads are flushed for work that is no transfer", "",
       hook.launches == 1 && flushed);
}

/* Uploads from memory that may have a second address: overlaps do not show in
 * the addresses, so a barrier ends the batch. */
static void
check_shared_source(void)
{
   struct hk_buffer *src = hk_buffer_from_handle(buffer);
   const __typeof__(src->storage_backing_handle) handle =
      src->storage_backing_handle;
   src->storage_backing_handle = 0;
   begin();
   for (unsigned i = 0; i < UPLOADS; ++i) {
      upload(buffer, i * SIZE * SIZE, images[i]);
      write_after_write();
   }
   src->storage_backing_handle = handle;
   expect("uploads from memory with a second address", UPLOADS);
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
      .sparseBinding = VK_TRUE,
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
   VkDeviceMemory memory;
   buffer = create_buffer(UPLOADS * SIZE * SIZE, VK_NULL_HANDLE);
   for (unsigned i = 0; i < UPLOADS; ++i)
      images[i] = create_image(VK_FORMAT_BC7_UNORM_BLOCK, SIZE, 1, 1, &memory);
   shared_image = create_image(VK_FORMAT_BC7_UNORM_BLOCK, SIZE, 1, 1, &memory);
   shared_buffer = create_buffer(SIZE * SIZE, memory);

   struct hk_device *dev = hk_device_from_handle(device);
   printf("%s\n", agx_chip_name(dev->dev.chip));
   hook.dispatch = dev->vk.dispatch_table.CmdDispatch;
   dev->vk.dispatch_table.CmdDispatch = hook_CmdDispatch;

   for (unsigned alias = 0; alias < 2; ++alias) {
      if (alias)
         hk_device_alias_get(dev, 1, HK_ALIAS_CAUSE_SPARSE);
      const bool scope = hk_cdm_alias_scope(dev);
      printf(
         " memory has a second address: %s, barriers take memory scope: %s\n",
         alias ? "yes" : "no", scope ? "yes" : "no");
      for (unsigned s = 0; s < ARRAY_SIZE(sequences); ++s) {
         check_sequence(s, false);
         check_sequence(s, true);
      }
      check_shapes();
      check_dependent();
      check_barriers(scope);
      check_shared_source();
   }

   return failed;
}
