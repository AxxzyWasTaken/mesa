/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The compute streams of uploads that a chain of barriers orders (run under
 * the no-op DRM shim, one run per chip).
 *
 * ALL_GRAPHICS includes DRAW_INDIRECT, which is also a stage of dispatches,
 * ahead of COMPUTE_SHADER. So COPY -> ALL_GRAPHICS then COMPUTE_SHADER -> COPY
 * orders the upload behind the two barriers after the one ahead of them. The
 * flush between the two only orders them within a stream: in a stream of its
 * own, the second upload would start with no wait for the first.
 *
 * Record uploads to compressed textures with that pair between them, and check
 * that all are in one stream and that each pair is a flush, whatever the first
 * barrier makes the upload visible to: that decides whether its flush is
 * recorded at once or waits for the next command. Then record a render between
 * the two barriers, which ends the stream, and check that the second upload's
 * stream waits for the first one's.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"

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

#define UPLOADS 16
#define SIZE    256

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkCommandPool pool;
static VkBuffer buffer;
static VkImage images[UPLOADS];
static VkImageView target;
static int failed;

/* What the first barrier of a chain makes an upload visible to. */
static const struct {
   const char *name;
   VkAccessFlags2 access;
} visible[] = {
   {"SHADER_SAMPLED_READ", VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
   {"MEMORY_READ", VK_ACCESS_2_MEMORY_READ_BIT},
   {"nothing", 0},
};

struct stream_stats {
   unsigned streams, launches, flushes;

   /* Streams that do not wait for the one before. */
   unsigned unordered;
};

static struct stream_stats
stream_stats(struct hk_cmd_buffer *cmd)
{
   struct stream_stats s = {0};
   const struct hk_cs *prev = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      /* No upload may take a render pass. */
      CHECK(cs->type == HK_CS_CDM);
      s.streams++;
      s.launches += cs->stats.cmds;
      s.flushes += cs->stats.flushes;
      s.unordered += prev && cs->sync.dep[HK_SYNC_CDM].cut != prev;
      prev = cs;
   }
   return s;
}

/* A barrier for one image, or for all memory if there is none. */
static void
barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage,
        VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
        VkAccessFlags2 dst_access, VkImage image, VkImageLayout old_layout,
        VkImageLayout new_layout)
{
   const VkMemoryBarrier2 memory_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   const VkImageMemoryBarrier2 image_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const bool for_image = image != VK_NULL_HANDLE;
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = for_image ? 0 : 1,
      .pMemoryBarriers = &memory_barrier,
      .imageMemoryBarrierCount = for_image ? 1 : 0,
      .pImageMemoryBarriers = &image_barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
upload(VkCommandBuffer cb, VkImage image)
{
   const VkBufferImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   const VkCopyBufferToImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = buffer,
      .dstImage = image,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   PROC(CmdCopyBufferToImage2)(cb, &info);
}

static VkCommandBuffer
begin(void)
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
   return cb;
}

/* first_stage is the first scope of the barriers ahead of the first upload.
 * With COMPUTE_SHADER there, uploads already wait for compute work when the
 * first chain comes. */
static void
check_uploads(VkPipelineStageFlags2 first_stage, unsigned v,
              bool image_barriers, unsigned image_count)
{
   const VkCommandBuffer cb = begin();
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   for (unsigned i = 0; i < image_count; ++i) {
      barrier(cb, first_stage, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
              VK_ACCESS_2_TRANSFER_WRITE_BIT, images[i],
              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   }

   for (unsigned i = 0; i < UPLOADS; ++i) {
      if (i) {
         const VkImage prev = images[(i - 1) % image_count];
         const VkImage next = images[i % image_count];
         barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, visible[v].access,
                 image_barriers ? prev : VK_NULL_HANDLE,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
         barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 image_barriers ? next : VK_NULL_HANDLE,
                 prev == next ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                              : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      }
      upload(cb, images[i % image_count]);
      /* The upload is recorded, not queued, and wrote through the image
       * hardware. */
      CHECK(stream_stats(cmd).launches == i + 1);
      CHECK(cmd->state.cs.cdm_stream_has_images);
   }

   /* The end of the command buffer may flush once more, and merges streams.
    * Each one left is a compute command. */
   const struct stream_stats s = stream_stats(cmd);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const struct stream_stats end = stream_stats(cmd);

   const bool ok =
      s.streams == 1 && end.streams == 1 && s.flushes == UPLOADS - 1;
   printf("%s %s first, %s barriers, visible to %s, %2u image(s): %u uploads "
          "in %u streams, %u flushes; %u commands, %u with no wait for the one "
          "before\n",
          ok ? "ok  " : "FAIL",
          first_stage == VK_PIPELINE_STAGE_2_NONE ? "NONE -> COPY          "
                                                  : "COMPUTE_SHADER -> COPY",
          image_barriers ? "image " : "memory", visible[v].name, image_count,
          s.launches, s.streams, s.flushes, end.streams, end.unordered);
   if (!ok)
      failed = 1;

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* A render that draws: the driver turns an empty one into compute work. */
static void
render(VkCommandBuffer cb)
{
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = target,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   const VkClearAttachment clear = {VK_IMAGE_ASPECT_COLOR_BIT};
   const VkClearRect rect = {.rect = {{8, 8}, {16, 16}}, .layerCount = 1};
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdClearAttachments)(cb, 1, &clear, 1, &rect);
   PROC(CmdEndRendering)(cb);
}

/* Two uploads to images[0], with a render to another image between the two
 * barriers of the chain. The render does not depend on them, so nothing but
 * the chain orders the second upload after the first. */
static void
check_render_between(unsigned v, bool image_barriers)
{
   const VkCommandBuffer cb = begin();
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkImage image = image_barriers ? images[0] : VK_NULL_HANDLE;

   barrier(cb, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, images[0], VK_IMAGE_LAYOUT_UNDEFINED,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   barrier(cb, VK_PIPELINE_STAGE_2_NONE, 0,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, images[1],
           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   upload(cb, images[0]);
   const struct hk_cs *first = cmd->current_cs.cs;
   CHECK(first && first->type == HK_CS_CDM && first->stats.cmds == 1);

   barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
           VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, visible[v].access, image,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

   render(cb);
   unsigned renders = 0, computes = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      renders += cs->type == HK_CS_VDM;
      computes += cs->type == HK_CS_CDM && cs->stats.cmds;
   }
   CHECK(renders == 1 && computes == 1);

   barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, image,
           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   upload(cb, images[0]);
   const struct hk_cs *second = cmd->current_cs.cs;
   CHECK(second && second->type == HK_CS_CDM);

   CHECK(second != first);
   const bool ok = second->sync.dep[HK_SYNC_CDM].cut == first;
   printf("%s render between, %s barriers, visible to %s: the second upload "
          "%s\n",
          ok ? "ok  " : "FAIL", image_barriers ? "image " : "memory",
          visible[v].name,
          ok ? "waits for the first" : "has no wait for the first");
   if (!ok)
      failed = 1;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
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
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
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
      .size = SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkDeviceMemory image_memory[UPLOADS];
   for (unsigned i = 0; i < UPLOADS; ++i) {
      CHECK(PROC(CreateImage)(device, &image_info, NULL, &images[i]) ==
            VK_SUCCESS);
      PROC(GetImageMemoryRequirements)(device, images[i], &req);
      image_memory[i] = allocate(&req);
      CHECK(PROC(BindImageMemory)(device, images[i], image_memory[i], 0) ==
            VK_SUCCESS);
      CHECK(hk_image_from_handle(images[i])->planes[0].layout.compressed);
   }

   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = images[1],
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = image_info.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &target) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));
   const VkPipelineStageFlags2 first_stages[] = {
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_2_NONE,
   };
   for (unsigned v = 0; v < ARRAY_SIZE(visible); ++v) {
      for (unsigned i = 0; i < ARRAY_SIZE(first_stages); ++i) {
         check_uploads(first_stages[i], v, true, UPLOADS);
         check_uploads(first_stages[i], v, true, 1);
         check_uploads(first_stages[i], v, false, UPLOADS);
         check_uploads(first_stages[i], v, false, 1);
      }
      check_render_between(v, true);
      check_render_between(v, false);
   }

   PROC(DestroyImageView)(device, target, NULL);
   for (unsigned i = 0; i < UPLOADS; ++i) {
      PROC(DestroyImage)(device, images[i], NULL);
      PROC(FreeMemory)(device, image_memory[i], NULL);
   }
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
