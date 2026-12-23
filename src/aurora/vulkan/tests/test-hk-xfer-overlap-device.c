/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Which buffer copies, fills and updates run beside the launch before them
 * (run under the no-op DRM shim, one run per chip).
 *
 * A launch ends in a record that holds the next launch until it has finished.
 * Vulkan orders transfers only through dependencies, so a transfer with none
 * before it overwrites that record. It must stay, or become a flush, where a
 * dependency was recorded, and where two transfers touch the same bytes.
 * Record both through the API and read the record from the stream.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"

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

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static enum agx_chip chip;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

/* layout(set = 0, binding = 0) buffer B { uint v[]; } b;
 * void main() { b.v[0] = b.v[1]; } */
static const uint32_t copy_word[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006,
   0x00000004, 0x00030047, 0x00000008, 0x00000003, 0x00050048, 0x00000008,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000a, 0x00000021,
   0x00000000, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047,
   0x00000014, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
   0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
   0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007,
   0x00040020, 0x00000009, 0x00000002, 0x00000008, 0x0004003b, 0x00000009,
   0x0000000a, 0x00000002, 0x00040015, 0x0000000b, 0x00000020, 0x00000001,
   0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x0004002b, 0x0000000b,
   0x0000000d, 0x00000001, 0x00040020, 0x0000000e, 0x00000002, 0x00000006,
   0x00040017, 0x00000012, 0x00000006, 0x00000003, 0x0004002b, 0x00000006,
   0x00000013, 0x00000001, 0x0006002c, 0x00000012, 0x00000014, 0x00000013,
   0x00000013, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x00060041, 0x0000000e, 0x0000000f,
   0x0000000a, 0x0000000c, 0x0000000d, 0x0004003d, 0x00000006, 0x00000010,
   0x0000000f, 0x00060041, 0x0000000e, 0x00000011, 0x0000000a, 0x0000000c,
   0x0000000c, 0x0003003e, 0x00000011, 0x00000010, 0x000100fd, 0x00010038,
};

#define STAGE(name)  VK_PIPELINE_STAGE_2_##name##_BIT
#define ACCESS(name) VK_ACCESS_2_##name##_BIT

#define SMALL_SIZE 65536
#define BIG_SIZE   (32u << 20)

static VkBuffer a, b, big;
static VkImage texture;
static VkDeviceMemory memory[4];
static unsigned nr_memory;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline pipeline;
static VkCommandPool pool;
static bool failed;

/* The command buffer being recorded, and the end of its compute stream when
 * mark() was last called. */
static VkCommandBuffer cb;
static struct {
   const struct hk_cs *cs;
   uint64_t chunk;
   const uint32_t *end;
   unsigned launches;
} last;

static struct hk_cs *
stream(void)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(cmd->current_cs.cs);
   return cmd->current_cs.cs;
}

static bool
is_launch(uint32_t word)
{
   return word >> 29 == AGX_CDM_BLOCK_TYPE_LAUNCH;
}

static void
mark(void)
{
   const struct hk_cs *cs = stream();
   last.cs = cs;
   last.chunk = cs->chunk.gpu;
   last.end = cs->current;
   last.launches = cs->stats.cmds;
   CHECK(!is_launch(last.end[-1]));
}

/* Whether the first launch since mark() overwrote the record before it. One in
 * a stream of its own does not, but then its stream has to wait for the other. */
static bool
overlaps(void)
{
   const struct hk_cs *cs = stream();
   if (cs != last.cs) {
      CHECK(cs->sync.dep[HK_SYNC_CDM].cut == last.cs);
      return false;
   }
   CHECK(cs->chunk.gpu == last.chunk && cs->stats.cmds > last.launches);
   return is_launch(last.end[-1]);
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
}

static void
end(const char *name, bool ok)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   printf("%s %s\n", ok ? "ok  " : "FAIL", name);
   failed |= !ok;
}

/* The case ends with the launch since mark(). */
static void
expect(const char *name, bool overlap)
{
   end(name, overlaps() == overlap);
}

/* 48 bytes in two regions with a gap, which are dispatched at once. */
static void
copy(VkBuffer src, VkDeviceSize src_offset, VkBuffer dst,
     VkDeviceSize dst_offset)
{
   const VkBufferCopy2 regions[] = {
      {VK_STRUCTURE_TYPE_BUFFER_COPY_2, NULL, src_offset, dst_offset, 16},
      {VK_STRUCTURE_TYPE_BUFFER_COPY_2, NULL, src_offset + 32, dst_offset + 32,
       16},
   };
   const VkCopyBufferInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = src,
      .dstBuffer = dst,
      .regionCount = ARRAY_SIZE(regions),
      .pRegions = regions,
   };
   PROC(CmdCopyBuffer2)(cb, &info);
}

/* One region, which waits for a command that is no such copy. */
static void
queued_copy(VkBuffer src, VkDeviceSize src_offset, VkBuffer dst,
            VkDeviceSize dst_offset)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkBufferCopy2 region = {VK_STRUCTURE_TYPE_BUFFER_COPY_2, NULL,
                                 src_offset, dst_offset, 64};
   const VkCopyBufferInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = src,
      .dstBuffer = dst,
      .regionCount = 1,
      .pRegions = &region,
   };
   PROC(CmdCopyBuffer2)(cb, &info);
   CHECK(cmd->copy_pending.batch.count);
}

static void
fill(VkBuffer dst, VkDeviceSize offset, VkDeviceSize size)
{
   PROC(CmdFillBuffer)(cb, dst, offset, size, 0x01020304);
}

static void
update(VkBuffer dst, VkDeviceSize offset, VkDeviceSize size)
{
   static const uint32_t data[256];
   CHECK(size <= sizeof(data));
   PROC(CmdUpdateBuffer)(cb, dst, offset, size, data);
}

static void
dispatch(void)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdBindDescriptorSets)
   (cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

static void
barrier(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
        bool with_image)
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
      .srcStageMask = STAGE(COPY),
      .srcAccessMask = ACCESS(TRANSFER_WRITE),
      .dstStageMask = STAGE(COMPUTE_SHADER),
      .dstAccessMask = ACCESS(SHADER_SAMPLED_READ),
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = texture,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory_barrier,
      .imageMemoryBarrierCount = with_image,
      .pImageMemoryBarriers = &image_barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
copy_to_dispatch_barrier(bool with_image)
{
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE), STAGE(COMPUTE_SHADER),
           ACCESS(SHADER_STORAGE_READ), with_image);
}

static void
check_no_dependency(void)
{
   begin();
   copy(a, 0, b, 0);
   mark();
   copy(a, 1024, b, 1024);
   expect("copies of different bytes overlap", true);

   begin();
   copy(a, 0, b, 0);
   mark();
   copy(a, 0, b, 1024);
   expect("copies that read the same bytes overlap", true);

   begin();
   fill(b, 0, 64);
   mark();
   fill(b, 64, 64);
   expect("adjacent fills overlap", true);

   begin();
   update(b, 0, 256);
   mark();
   update(b, 256, 256);
   expect("adjacent updates overlap", true);

   begin();
   fill(b, 0, 64);
   mark();
   update(b, 1024, 256);
   expect("a fill and an update overlap", true);

   begin();
   copy(a, 0, b, 0);
   mark();
   dispatch();
   expect("a dispatch overlaps a copy", true);

   begin();
   dispatch();
   mark();
   copy(a, 0, b, 1024);
   expect("a copy overlaps a dispatch", true);

   begin();
   fill(b, 1024, 64);
   mark();
   queued_copy(a, 0, b, 0);
   fill(b, 2048, 64);
   expect("queued copies overlap a fill", true);
}

static void
check_same_bytes(void)
{
   begin();
   copy(a, 0, b, 0);
   mark();
   copy(b, 32, a, 1024);
   expect("a copy waits for the copy of its source", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   copy(a, 1024, b, 32);
   expect("a copy waits for a copy to the same bytes", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   copy(b, 1024, a, 32);
   expect("a copy waits for a copy from its destination", false);

   begin();
   copy(a, 0, b, 0);
   copy(a, 0, b, 1024);
   mark();
   copy(b, 0, a, 1024);
   expect("a copy waits for one before the last", false);

   begin();
   copy(a, 0, b, 0);
   dispatch();
   mark();
   copy(b, 0, a, 1024);
   expect("a copy waits for one before a dispatch", false);

   begin();
   fill(b, 0, 64);
   mark();
   fill(b, 60, 64);
   expect("a fill waits for a fill of the same bytes", false);

   begin();
   fill(b, 0, 64);
   mark();
   copy(b, 0, a, 0);
   expect("a copy waits for a fill of its source", false);

   begin();
   update(b, 0, 256);
   mark();
   update(b, 128, 256);
   expect("an update waits for an update of the same bytes", false);

   begin();
   fill(b, 0, 64);
   mark();
   queued_copy(b, 0, a, 0);
   fill(b, 2048, 64);
   expect("queued copies wait for a fill of their source", false);

   /* The launch that waited starts over: nothing before it still runs. */
   begin();
   copy(a, 0, b, 0);
   copy(b, 0, a, 1024);
   mark();
   copy(a, 4096, a, 0);
   expect("a copy need not wait twice for the same one", true);
}

static void
check_dependencies(void)
{
   begin();
   copy(a, 0, b, 0);
   mark();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE), STAGE(COPY),
           ACCESS(TRANSFER_READ) | ACCESS(TRANSFER_WRITE), false);
   copy(a, 1024, b, 1024);
   expect("COPY -> COPY orders copies", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   barrier(STAGE(COPY), 0, STAGE(COPY), 0, false);
   copy(a, 1024, b, 1024);
   expect("COPY -> COPY orders copies without accesses", false);

   begin();
   update(b, 0, 256);
   mark();
   barrier(STAGE(ALL_TRANSFER), ACCESS(TRANSFER_WRITE), STAGE(COMPUTE_SHADER),
           ACCESS(SHADER_STORAGE_READ), false);
   dispatch();
   expect("ALL_TRANSFER -> COMPUTE_SHADER orders an update", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   copy_to_dispatch_barrier(false);
   dispatch();
   expect("COPY -> COMPUTE_SHADER orders a dispatch", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   copy_to_dispatch_barrier(true);
   dispatch();
   expect("COPY -> COMPUTE_SHADER with an image orders a dispatch", false);

   begin();
   dispatch();
   mark();
   barrier(STAGE(COMPUTE_SHADER), ACCESS(SHADER_STORAGE_WRITE), STAGE(COPY),
           ACCESS(TRANSFER_READ), false);
   copy(b, 0, a, 0);
   expect("COMPUTE_SHADER -> COPY orders a copy", false);

   begin();
   copy(a, 0, b, 0);
   mark();
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE), STAGE(FRAGMENT_SHADER),
           ACCESS(SHADER_SAMPLED_READ), true);
   barrier(STAGE(FRAGMENT_SHADER), 0, STAGE(COPY), ACCESS(TRANSFER_WRITE),
           false);
   copy(a, 1024, b, 1024);
   expect("COPY -> FRAGMENT_SHADER -> COPY orders copies", false);

   /* The copies stay queued across the first barrier, and a barrier follows
    * them. */
   begin();
   queued_copy(a, 0, b, 0);
   barrier(STAGE(COPY), ACCESS(TRANSFER_WRITE), STAGE(COPY),
           ACCESS(TRANSFER_WRITE), false);
   queued_copy(a, 1024, b, 1024);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   hk_copy_pending_flush(cmd);
   mark();
   CHECK(last.launches == 1);
   fill(b, 2048, 64);
   expect("queued copies that crossed a barrier order a fill", false);
}

/* The dispatch depends on the second copy. The first barrier lets it start
 * without the flush, and the second one, which names an image too, may not let
 * it start beside that copy. */
static void
check_skipped_flush(void)
{
   begin();
   copy(a, 0, b, 1024);
   copy_to_dispatch_barrier(false);
   copy(a, 0, b, 0);
   mark();
   const struct hk_cs *cs = stream();
   const unsigned flushes = cs->stats.flushes;
   const bool skips = cs->pending_xfer_requires_global_store;
   copy_to_dispatch_barrier(true);
   dispatch();
   /* The case is what it claims to be where the chip can skip the flush. */
   if (agx_chip_cdm_pure_ssbo_weak(chip))
      CHECK(skips && cs->stats.flushes == flushes);
   expect("a dispatch that skips the flush waits for each copy", false);
}

static void
check_updates(void)
{
   /* G18G ends every launch in a flush. */
   begin();
   update(b, 0, 256);
   const struct hk_cs *cs = stream();
   const bool one = cs->stats.cmds == 1 && !cs->stats.flushes &&
                    (agx_chip_is_agx3d(chip) ||
                     cs->current != cs->strong_flush_end);
   end("an update is one launch with no flush", one);

   begin();
   update(b, 0, 100);
   cs = stream();
   const bool two = cs->stats.cmds == 2 && !cs->stats.flushes;
   end("an update with a tail is two launches with no flush", two);
}

static void
check_limits(void)
{
   unsigned kept = 0;
   begin();
   fill(b, 0, 64);
   for (unsigned i = 1; i <= 2 * HK_XFER_OVERLAP_MAX; ++i) {
      mark();
      fill(b, i * 64, 64);
      const bool overlap = overlaps();
      CHECK(overlap == (i % HK_XFER_OVERLAP_MAX != 0));
      kept += !overlap;
   }
   end("many fills wait once per group", kept == 2);

   /* A fill of this size writes through the image hardware, whose launch
    * neither overlaps the one before it nor lets the next one overlap. */
   begin();
   fill(b, 0, 64);
   mark();
   fill(big, 0, BIG_SIZE);
   const bool before = overlaps();
   mark();
   fill(b, 1024, 64);
   const bool after = overlaps();
   end("a fill through the image hardware stays alone", !before && !after);
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   CHECK(nr_memory < ARRAY_SIZE(memory));
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory[nr_memory]) ==
         VK_SUCCESS);
   return memory[nr_memory++];
}

static VkBuffer
create_buffer(VkDeviceSize size)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   CHECK(PROC(BindBufferMemory)(device, buffer, allocate(&req), 0) ==
         VK_SUCCESS);
   return buffer;
}

static void
create_texture(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &texture) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, texture, &req);
   CHECK(PROC(BindImageMemory)(device, texture, allocate(&req), 0) ==
         VK_SUCCESS);
}

/* The pipeline, and a set that names buffer b. The pool and the layout of the
 * set live as long as the device. */
static void
create_pipeline(VkDescriptorPool *set_pool, VkDescriptorSetLayout *set_layout)
{
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_info, NULL,
                                         set_layout) == VK_SUCCESS);
   const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &pool_info, NULL, set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = *set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &allocate_info, &set) ==
         VK_SUCCESS);
   const VkDescriptorBufferInfo buffer_info = {b, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(copy_word),
      .pCode = copy_word,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &module_info, NULL, &module) ==
         VK_SUCCESS);
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, module, NULL);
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
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   chip = hk_device_from_handle(device)->dev.chip;
   printf("%s\n", agx_chip_name(chip));

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   a = create_buffer(SMALL_SIZE);
   b = create_buffer(SMALL_SIZE);
   big = create_buffer(BIG_SIZE);
   create_texture();
   VkDescriptorPool set_pool;
   VkDescriptorSetLayout set_layout;
   create_pipeline(&set_pool, &set_layout);

   check_no_dependency();
   check_same_bytes();
   check_dependencies();
   check_skipped_flush();
   check_updates();
   check_limits();

   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyImage)(device, texture, NULL);
   PROC(DestroyBuffer)(device, a, NULL);
   PROC(DestroyBuffer)(device, b, NULL);
   PROC(DestroyBuffer)(device, big, NULL);
   for (unsigned i = 0; i < nr_memory; ++i)
      PROC(FreeMemory)(device, memory[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
