/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Sparse residency buffer transfer destination deferred memory-scoped
 * writeback and fast-path regression checks (run under the no-op DRM shim,
 * one run per chip).
 *
 * On soft-fault AGX3 chips with single-VA sparse residency
 * (hk_sparse_buffer_unmapped()), unbound pages are left unmapped in GPU page
 * tables and dev->alias_live stays 0, so a subsequent TRANSFER -> COMPUTE
 * barrier may stay weak or omit memory-scoped writeback. Global stores to an
 * unmapped VA populate dirty GPU cache lines that a later compute/transfer read
 * can hit before MMU eviction, causing
 * dEQP-VK.sparse_resources.buffer.non_resident_buffer_strict_copy_dest_alloc_*
 * to read back written bytes instead of zero.
 *
 * Instead of running slow per-element software residency bitmap shaders or
 * emitting eager per-command CDM drains, transfers into sparse residency
 * buffers keep their full fast paths (hk_copy_batch, xfer_upload_recording
 * overlap, vk_meta_copy_buffer_addresses, vk_meta_fill_buffer_addr, imm_writes)
 * without poisoning cdm_stream_has_images, and record
 * cs->has_unflushed_sparse_xfer_dst so ONE deferred memory-scoped CDM flush
 * (0x6000157c / 0x600215fe) evicts dirty cache lines through the MMU at the
 * consumer barrier or stream close.
 */
#include "agx3_cmdstream.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "vk_meta.h"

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

static unsigned copy_addr_calls;
static unsigned fill_addr_calls;

void __real_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          VkDeviceAddress src_addr,
                                          VkDeviceAddress dst_addr,
                                          VkDeviceSize size);
void __wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          VkDeviceAddress src_addr,
                                          VkDeviceAddress dst_addr,
                                          VkDeviceSize size);

void
__wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress src_addr,
                                     VkDeviceAddress dst_addr,
                                     VkDeviceSize size)
{
   copy_addr_calls++;
   __real_vk_meta_copy_buffer_addresses(cmd, meta, src_addr, dst_addr, size);
}

void __real_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress address, VkDeviceSize size,
                                     uint32_t data);
void __wrap_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress address, VkDeviceSize size,
                                     uint32_t data);

void
__wrap_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                struct vk_meta_device *meta,
                                VkDeviceAddress address, VkDeviceSize size,
                                uint32_t data)
{
   fill_addr_calls++;
   __real_vk_meta_fill_buffer_addr(cmd, meta, address, size, data);
}

/* layout(set = 0, binding = 0) buffer B { uint v[]; } b;
 * void main() { b.v[0] = b.v[1]; } */
static const uint32_t read_word_spv[] = {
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

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkDeviceMemory memory[8];
static unsigned nr_memory;
static VkCommandPool pool;
static VkCommandBuffer cb;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline pipeline;
static uint32_t expected_mem_flush_word;
static bool failed;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   CHECK(nr_memory < ARRAY_SIZE(memory));
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory mem;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &mem) == VK_SUCCESS);
   memory[nr_memory++] = mem;
   return mem;
}

static VkBuffer
create_ordinary_buffer(VkDeviceSize size)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buf, &req);
   CHECK(PROC(BindBufferMemory)(device, buf, allocate(&req), 0) == VK_SUCCESS);
   return buf;
}

static VkBuffer
create_sparse_residency_buffer(VkDeviceSize size)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
               VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buf) == VK_SUCCESS);
   CHECK(hk_buffer_from_handle(buf)->sparse_map != NULL);
   return buf;
}

static VkImage
create_src_image(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {16, 16, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage img;
   CHECK(PROC(CreateImage)(device, &info, NULL, &img) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, img, &req);
   CHECK(PROC(BindImageMemory)(device, img, allocate(&req), 0) == VK_SUCCESS);
   return img;
}

static void
create_pipeline(VkBuffer target_buf, VkDescriptorPool *set_pool,
                VkDescriptorSetLayout *set_layout)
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
   const VkDescriptorBufferInfo buffer_info = {target_buf, 0, VK_WHOLE_SIZE};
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
      .codeSize = sizeof(read_word_spv),
      .pCode = read_word_spv,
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

static void
begin_cb(void)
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
end_cb(const char *name, bool ok)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   printf("%s %s\n", ok ? "ok  " : "FAIL", name);
   failed |= !ok;
}

static unsigned
cmd_cs_cmds(void)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   unsigned total = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         total += cs->stats.cmds;
   }
   return total;
}

/* Check whether a memory-scoped visibility flush word (0x6000157c /
 * 0x600215fe) stands at the boundary where the preceding transfer ended:
 * either upgraded in place at (boundary - 4) or appended at boundary. */
static bool
boundary_has_mem_flush(const struct hk_cs *cs, const uint8_t *boundary)
{
   if (!cs || !boundary || !expected_mem_flush_word)
      return false;
   if (boundary >= (const uint8_t *)cs->start + AGX3_CDM_BARRIER_SIZE &&
       agx3_cmdstream_load_le32(boundary - AGX3_CDM_BARRIER_SIZE) ==
          expected_mem_flush_word)
      return true;
   if (boundary + AGX3_CDM_BARRIER_SIZE <= (const uint8_t *)cs->current &&
       agx3_cmdstream_load_le32(boundary) == expected_mem_flush_word)
      return true;
   return false;
}

static void
cts_transfer_to_compute_barrier(VkBuffer buf)
{
   const VkBufferMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buf,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   PROC(CmdPipelineBarrier)(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1,
                            &barrier, 0, NULL);
}

static void
transfer_to_transfer_barrier(VkBuffer buf)
{
   const VkBufferMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buf,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   PROC(CmdPipelineBarrier)(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1,
                            &barrier, 0, NULL);
}

static void
dispatch_read(void)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdBindDescriptorSets)
   (cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
   PROC(CmdDispatch)(cb, 1, 1, 1);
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

   struct hk_device *dev = hk_device_from_handle(device);
   const enum agx_chip chip = dev->dev.chip;
   const bool unmapped = hk_sparse_buffer_unmapped(&dev->dev);
   const bool single_va = dev->host_alias.dynamic && unmapped;
   uint8_t packed_mem_flush[AGX3_CDM_BARRIER_SIZE];
   CHECK(hk_cdm_pack_visibility_flush(dev, true, packed_mem_flush));
   expected_mem_flush_word = agx3_cmdstream_load_le32(packed_mem_flush);
   printf("%s (unmapped=%d single_va=%d mem_flush=0x%08x)\n",
          agx_chip_name(chip), unmapped, single_va, expected_mem_flush_word);
   if (chip == AGX_CHIP_G17P || chip == AGX_CHIP_G17S)
      CHECK(single_va);

   VkQueue queue;
   PROC(GetDeviceQueue)(device, 0, 0, &queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   VkBuffer input_buf = create_ordinary_buffer(65536);
   VkBuffer ordinary_dst = create_ordinary_buffer(65536);
   VkBuffer sparse_1024 = create_sparse_residency_buffer(1024);
   VkBuffer sparse_none = create_sparse_residency_buffer(65536);
   VkBuffer sparse_partial = create_sparse_residency_buffer(65536);
   VkBuffer sparse_src = create_sparse_residency_buffer(65536);
   VkImage src_img = create_src_image();

   /* Bind only page 0 of sparse_partial (matches alloc_partial_*). */
   VkMemoryRequirements partial_req;
   PROC(GetBufferMemoryRequirements)(device, sparse_partial, &partial_req);
   partial_req.size = AIL_PAGESIZE;
   VkDeviceMemory partial_mem = allocate(&partial_req);
   const VkSparseMemoryBind partial_bind = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = partial_mem,
   };
   const VkSparseBufferMemoryBindInfo partial_buf_bind = {
      .buffer = sparse_partial,
      .bindCount = 1,
      .pBinds = &partial_bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .bufferBindCount = 1,
      .pBufferBinds = &partial_buf_bind,
   };
   CHECK(PROC(QueueBindSparse)(queue, 1, &bind_info, VK_NULL_HANDLE) ==
         VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);

   if (single_va)
      CHECK(p_atomic_read(&dev->alias_live) == 0);

   /* On single-VA soft-fault chips (G17P / G17S), alias_scope stays false so
    * ordinary transfers stay weak while sparse-dest transfers defer a single
    * memory-scoped writeback. On non-single-VA chips (G15S / G16G / G17D /
    * G18G), alias_scope is active for the sparse shadow VA and already asks
    * for memory scope at barriers (and inline on G18G launches). */
   const bool alias_scope = hk_cdm_alias_scope(dev);
   const bool expect_sparse_mem = unmapped || alias_scope;
   const bool inline_g18_mem = agx_chip_is_agx3d(chip) && alias_scope;
   if (single_va)
      CHECK(!alias_scope);

   VkDescriptorPool set_pool;
   VkDescriptorSetLayout set_layout;
   create_pipeline(sparse_none, &set_pool, &set_layout);

   const VkQueryPoolCreateInfo qpool_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 4,
   };
   VkQueryPool qpool;
   CHECK(PROC(CreateQueryPool)(device, &qpool_info, NULL, &qpool) ==
         VK_SUCCESS);

   /* 1. Exact CTS sequence:
    * non_resident_buffer_strict_copy_dest_alloc_none_1024. Keeps fast
    * vk_meta_copy_buffer_addresses + clean cdm_stream_has_images and defers ONE
    * memory-scoped flush to the consumer dispatch. */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r1024 = {0, 0, 1024};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_1024, 1, &r1024);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool copy_fast =
         copy_addr_calls == 1 && cs && cs->stats.cmds == 1 &&
         cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_1024);
      const bool bar_deferred =
         inline_g18_mem ||
         (cs->stats.flushes == 0 && cs->memory_flush_end == NULL);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copy ordinary -> sparse_none (1024 B) fast path + deferred mem flush",
         copy_fast && bar_deferred && disp_flushed);
   }

   /* 2. Exact CTS sequence: non_resident_buffer_strict_copy_dest_alloc_none_65536 */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r64k = {0, 0, 65536};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &r64k);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool copy_fast =
         copy_addr_calls == 1 && cs && cs->stats.cmds == 1 &&
         cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copy ordinary -> sparse_none (65536 B) fast path + deferred mem flush",
         copy_fast && disp_flushed);
   }

   /* 3. Exact CTS sequence: non_resident_buffer_strict_copy_dest_alloc_partial_65536 */
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_partial, 1, &r64k);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool copy_fast =
         copy_addr_calls == 1 && cs && cs->stats.cmds == 1 &&
         cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_partial);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copy ordinary -> sparse_partial (65536 B) fast path + deferred mem flush",
         copy_fast && disp_flushed);
   }

   /* 4. Bulk + unaligned scalar tail into sparse residency stays batched into
    *    one fast hk_copy_batch dispatch (instead of per-element software dst
    *    bitmap shaders) with deferred memory-scoped flush. */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy rtail = {0, 0, 1029};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &rtail);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool copy_fast =
         cs && cs->stats.cmds == 1 && cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copy ordinary -> sparse_none (1029 B bulk+tail) batched fast path + mem flush",
         copy_fast && disp_flushed);
   }

   /* 5. Performance regression guard: multi-region vkCmdCopyBuffer targeting a
    *    sparse residency buffer stays batched in hk_copy_batch (1 dispatch,
    *    zero per-region flushes, cdm_stream_has_images == false). */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy multi_regions[4] = {
      {0, 0, 256},
      {1024, 1024, 256},
      {2048, 2048, 256},
      {3072, 3072, 256},
   };
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 4, multi_regions);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool batched =
         cs && cs->stats.cmds == 1 && copy_addr_calls == 0 &&
         cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "multi-region copy -> sparse_none stays batched (1 dispatch, 0 eager flushes)",
         batched && disp_flushed);
   }

   /* 6. Performance regression guard: back-to-back sparse uploads separated by
    *    TRANSFER_WRITE -> SHADER_READ barriers emit ZERO flushes between
    *    uploads and ONE memory-scoped flush before the consumer dispatch. */
   begin_cb();
   const VkBufferCopy r4k_a = {0, 0, 4096};
   const VkBufferCopy r4k_b = {4096, 4096, 4096};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &r4k_a);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool after_copy1 =
         cs && cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images;
      cts_transfer_to_compute_barrier(sparse_none);
      const bool after_bar1 = inline_g18_mem || (cs->stats.flushes == 0 &&
                                                 cs->memory_flush_end == NULL);
      PROC(CmdCopyBuffer)(cb, input_buf, sparse_partial, 1, &r4k_b);
      const bool after_copy2 =
         cmd->current_cs.cs == cs && cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images;
      cts_transfer_to_compute_barrier(sparse_partial);
      const bool after_bar2 = inline_g18_mem || (cs->stats.flushes == 0 &&
                                                 cs->memory_flush_end == NULL);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "back-to-back sparse Copy->Barrier->Copy->Barrier->Dispatch keeps upload overlap",
         after_copy1 && after_bar1 && after_copy2 && after_bar2 &&
            disp_flushed);
   }

   /* 7. Sparse residency source -> sparse residency destination reuses the
    *    SRC-only guarded shader without poisoning cdm_stream_has_images, and
    *    defers the destination memory-scoped flush to the consumer barrier. */
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdCopyBuffer)(cb, sparse_src, ordinary_dst, 1, &r64k);
   const uint32_t meta_entries_after_src_only = dev->meta.cache->entries;
   PROC(CmdCopyBuffer)(cb, sparse_src, sparse_none, 1, &r64k);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const uint32_t meta_entries_after_src_dst = dev->meta.cache->entries;
      const bool src_only_reused =
         copy_addr_calls == 0 && cs && cs->stats.cmds >= 2 &&
         meta_entries_after_src_dst == meta_entries_after_src_only &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copy sparse_src -> sparse_none reuses SRC-only shader + deferred mem flush",
         src_only_reused && disp_flushed);
   }

   /* 8. Control: ordinary -> ordinary copy keeps zero-overhead weak path */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r256 = {0, 0, 256};
   PROC(CmdCopyBuffer)(cb, input_buf, ordinary_dst, 1, &r256);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      cts_transfer_to_compute_barrier(ordinary_dst);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool copy_fast = copy_addr_calls == 1 && cs &&
                             !cs->has_unflushed_sparse_xfer_dst &&
                             !cmd->state.cs.cdm_stream_has_images;
      const uint8_t *boundary = cs ? (const uint8_t *)cs->current : NULL;
      dispatch_read();
      const bool expected_ord_flush =
         boundary_has_mem_flush(cs, boundary) == alias_scope;
      end_cb(
         "copy ordinary -> ordinary keeps unguarded fast path + zero extra mem flush",
         copy_fast && expected_ord_flush);
   }

   /* 9. TRANSFER_WRITE -> TRANSFER_READ barrier after sparse copy flushes
    *    memory immediately when unmapped or alias-scoped. */
   begin_cb();
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &r1024);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      transfer_to_transfer_barrier(sparse_none);
      const bool ok =
         cs && ((cs->memory_flush_end == cs->current) == expect_sparse_mem) &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb("TRANSFER_WRITE -> TRANSFER_READ after sparse copy flushes memory",
             ok);
   }

   /* 10. CS end without explicit barrier flushes memory and protects against
    *     submit-time FLUSH_MEMORY stripping on soft-fault unmapped chips. */
   begin_cb();
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &r1024);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      const uint8_t *pre_term =
         cs ? (const uint8_t *)cs->current - AGX3_CDM_STREAM_TERMINATE_SIZE
            : NULL;
      const bool ok =
         cs && !cs->has_unflushed_sparse_xfer_dst &&
         cs->sparse_xfer_dst_end_flush == (unmapped && !inline_g18_mem) &&
         (!expect_sparse_mem || (cs->memory_flush_end == pre_term &&
                                 boundary_has_mem_flush(cs, pre_term)));
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      printf("%s CS end after sparse copy flushes memory and pins end flush\n",
             ok ? "ok  " : "FAIL");
      failed |= !ok;
   }

   /* 11. vkCmdFillBuffer into sparse residency keeps vk_meta_fill_buffer_addr
    *     fast path and defers ONE memory-scoped flush to the consumer. */
   begin_cb();
   fill_addr_calls = 0;
   PROC(CmdFillBuffer)(cb, sparse_none, 0, 65536, 0x11223344);
   PROC(CmdFillBuffer)(cb, sparse_partial, 0, 20, 0x55667788);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool fill_fast =
         fill_addr_calls >= 2 && cs && cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "fill sparse residency keeps vk_meta_fill_buffer_addr + deferred mem flush",
         fill_fast && disp_flushed);
   }

   /* 12a. Small vkCmdUpdateBuffer into sparse residency keeps imm_writes fast
    *      path and flushes memory after draining at the consumer barrier. */
   static const uint32_t upd_data[512] = {1, 2, 3, 4};
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdUpdateBuffer)(cb, sparse_none, 0, 64, upd_data);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool queued_imm =
         copy_addr_calls == 0 && cs &&
         cs->imm_writes.size == 16 * sizeof(struct libagx_imm_write) &&
         cs->imm_writes_sparse_dst == unmapped && cmd_cs_cmds() == 0;
      cts_transfer_to_compute_barrier(sparse_none);
      cs = cmd->current_cs.cs;
      const bool drained_deferred =
         cs && cs->imm_writes.size == 0 && !cs->imm_writes_sparse_dst &&
         cs->stats.cmds > 0 &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "small update sparse residency keeps imm_writes + deferred mem flush",
         queued_imm && drained_deferred && disp_flushed);
   }

   /* 12b. Large vkCmdUpdateBuffer into sparse residency keeps fast copy path
    *      and defers ONE memory-scoped flush to the consumer barrier. */
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdUpdateBuffer)(cb, sparse_none, 64, 276, upd_data);
   PROC(CmdUpdateBuffer)(cb, sparse_none, 512, 2048, upd_data);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool upd_fast =
         copy_addr_calls >= 2 && cs && cs->stats.flushes == 0 &&
         (inline_g18_mem || cs->memory_flush_end == NULL) &&
         !cmd->state.cs.cdm_stream_has_images &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "large update sparse residency keeps fast copy + deferred mem flush",
         upd_fast && disp_flushed);
   }

   /* 13. vkCmdCopyImageToBuffer into sparse residency emits NO eager per-command
    *     memory flush, deferring ONE memory-scoped flush to the consumer. */
   begin_cb();
   const VkBufferImageCopy img_region = {
      .bufferOffset = 0,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {16, 16, 1},
   };
   PROC(CmdCopyImageToBuffer)(cb, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              sparse_none, 1, &img_region);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool no_eager_flush =
         cs && cs->stats.cmds > 0 &&
         (inline_g18_mem || cs->g18_dispatch_sealed ||
          cs->memory_flush_end != cs->current) &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb("copyImageToBuffer -> sparse residency defers mem flush (0 eager)",
             no_eager_flush && disp_flushed);
   }

   /* 14. vkCmdCopyQueryPoolResults into sparse residency emits NO eager
    *     per-command memory flush, deferring ONE memory-scoped flush to the
    *     consumer. */
   begin_cb();
   PROC(CmdResetQueryPool)(cb, qpool, 0, 4);
   PROC(CmdCopyQueryPoolResults)(cb, qpool, 0, 4, sparse_none, 0, 8,
                                 VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WAIT_BIT);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool no_eager_flush =
         cs && cs->stats.cmds > 0 &&
         (inline_g18_mem || cs->g18_dispatch_sealed ||
          cs->memory_flush_end != cs->current) &&
         cs->has_unflushed_sparse_xfer_dst == (unmapped && !inline_g18_mem);
      cts_transfer_to_compute_barrier(sparse_none);
      const uint8_t *boundary = (const uint8_t *)cs->current;
      dispatch_read();
      const bool disp_flushed =
         boundary_has_mem_flush(cs, boundary) == expect_sparse_mem &&
         !cs->has_unflushed_sparse_xfer_dst;
      end_cb(
         "copyQueryPoolResults -> sparse residency defers mem flush (0 eager)",
         no_eager_flush && disp_flushed);
   }

   /* 15. Single-VA sparse residency fast path (#4512) stays intact. */
   if (single_va) {
      const bool ok = p_atomic_read(&dev->alias_live) == 0;
      printf("%s single-VA sparse residency keeps alias_live == 0\n",
             ok ? "ok  " : "FAIL");
      failed |= !ok;
   }

   PROC(DestroyQueryPool)(device, qpool, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyImage)(device, src_img, NULL);
   PROC(DestroyBuffer)(device, sparse_src, NULL);
   PROC(DestroyBuffer)(device, sparse_partial, NULL);
   PROC(DestroyBuffer)(device, sparse_none, NULL);
   PROC(DestroyBuffer)(device, sparse_1024, NULL);
   PROC(DestroyBuffer)(device, ordinary_dst, NULL);
   PROC(DestroyBuffer)(device, input_buf, NULL);
   for (unsigned i = 0; i < nr_memory; ++i)
      PROC(FreeMemory)(device, memory[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
