/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A barrier for shader memory in a render pass that was suspended and resumed
 * (run under the no-op DRM shim, one run per chip).
 *
 * Draws of one render are not ordered by the memory their fragment shaders use,
 * so the driver ends the render at such a barrier. If the barrier comes before
 * the first draw of a resumed part, that part has no render to end yet. A
 * submission may then still pack it into one render with the part before
 * (hk_render_pack_runs()), and the barrier is lost.
 *
 * Record a pass in parts, one command buffer for each, run the driver's own
 * packing on them, and count the renders that are left. As a control, record
 * the passes that store before the barrier in one command buffer too: there the
 * barrier ends the render.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_render_stores_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

static const char *context = "setup";
static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE      256
#define FORMAT    VK_FORMAT_R32_UINT
#define BYTES     (SIZE * SIZE * 4)
#define MAX_PARTS 3

/* What each part of the pass records: a draw whose fragment shader stores to
 * the buffer (W), one that reads it (R), one that does neither (P), and the
 * barrier (B). */
static const struct test {
   const char *name;
   const char *parts[MAX_PARTS];
   /* The barrier orders two draws, at least one of which stores. The first and
    * the last draw of the pass then have to be in different renders. */
   bool split;
} tests[] = {
   {"store, barrier in the next part, read", {"W", "BR"}, true},
   {"store, barrier in the next part, store", {"W", "BW"}, true},
   {"read, barrier in the next part, store", {"R", "BW"}, true},
   {"store, plain part, barrier in the last, read", {"W", "P", "BR"}, true},
   {"store, barrier in a part of its own, read", {"W", "B", "R"}, true},
   {"store, barrier before a plain draw, read", {"W", "BP", "R"}, true},
   {"read, barrier before a plain draw, store", {"R", "BP", "W"}, true},
   {"store, barrier behind a plain draw, read", {"W", "PBR"}, true},
   {"store and barrier, read in the next part", {"WB", "R"}, true},
   /* These may stay in one render, and the driver packs them. */
   {"store, read without a barrier", {"W", "R"}, false},
   {"no store, barrier in the next part, read", {"P", "BR"}, false},
   {"no store, barrier in the next part, plain", {"P", "BP"}, false},
   {"no store, three parts, barrier in the last", {"P", "P", "BR"}, false},
};

enum draw { PLAIN, READS, WRITES, DRAWS };
static VkPipeline pipelines[DRAWS];

static VkBuffer buffer;
static VkImageView target;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;

static VkCommandBuffer
begin_commands(void)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static void
barrier(VkCommandBuffer cb, bool whole_memory)
{
   const VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkAccessFlags2 access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   const VkMemoryBarrier2 memory_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = stage,
      .srcAccessMask = access,
      .dstStageMask = stage,
      .dstAccessMask = access,
   };
   const VkBufferMemoryBarrier2 buffer_barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = stage,
      .srcAccessMask = access,
      .dstStageMask = stage,
      .dstAccessMask = access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = whole_memory,
      .pMemoryBarriers = &memory_barrier,
      .bufferMemoryBarrierCount = !whole_memory,
      .pBufferMemoryBarriers = &buffer_barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

static void
record_part(VkCommandBuffer cb, const char *ops, VkRenderingFlags flags,
            bool whole_memory)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = target,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
   for (; *ops; ++ops) {
      if (*ops == 'B') {
         barrier(cb, whole_memory);
         continue;
      }
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelines[*ops == 'W'   ? WRITES
                                      : *ops == 'R' ? READS
                                                    : PLAIN]);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                  0, 1, &set, 0, NULL);
      /* The driver may run a render of one plain triangle as a dispatch. */
      PROC(CmdDraw)(cb, 3, 2, 0, 0);
   }
   PROC(CmdEndRendering)(cb);
}

/* The renders of a submission of these command buffers. */
static unsigned
count_renders(const VkCommandBuffer *cbs, unsigned count)
{
   VkQueue handle;
   PROC(GetDeviceQueue)(device, 0, 0, &handle);
   struct hk_queue *queue =
      container_of(vk_queue_from_handle(handle), struct hk_queue, vk);
   struct vk_command_buffer *cmds[MAX_PARTS];
   for (unsigned i = 0; i < count; ++i)
      cmds[i] = vk_command_buffer_from_handle(cbs[i]);
   const struct vk_queue_submit submit = {
      .command_buffers = cmds,
      .command_buffer_count = count,
   };
   struct vk_queue_submit packed;
   const bool any = hk_render_pack_runs(dev, queue, &submit, &packed);
   const struct vk_queue_submit *result = any ? &packed : &submit;
   unsigned renders = 0;
   for (unsigned i = 0; i < result->command_buffer_count; ++i) {
      const struct hk_cmd_buffer *cmd = (void *)result->command_buffers[i];
      list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node)
         renders += cs->type == HK_CS_VDM;
   }
   if (any)
      hk_queue_rpack_free_packets(queue);
   return renders;
}

/* Whether the last render of a command buffer waits for renders before it, with
 * its vertex and its fragment work. */
static bool
last_render_waits(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   list_for_each_entry_rev(const struct hk_cs, cs, &cmd->control_streams,
                           node) {
      if (cs->type != HK_CS_VDM)
         continue;
      const struct hk_sync_dep *frag = &cs->sync.dep[HK_SYNC_VDM];
      const struct hk_sync_dep *vert = &cs->sync.dep_ta[HK_SYNC_VDM];
      return (frag->cut || (frag->prior & HK_SYNC_GFX)) &&
             (vert->cut || (vert->prior & HK_SYNC_GFX));
   }
   return false;
}

static void
check(const struct test *t, bool one_buffer, bool whole_memory)
{
   unsigned parts = 0;
   while (parts < MAX_PARTS && t->parts[parts])
      parts++;

   VkCommandBuffer cbs[MAX_PARTS];
   unsigned count = 0;
   for (unsigned i = 0; i < parts; ++i) {
      if (!i || !one_buffer)
         cbs[count++] = begin_commands();
      record_part(cbs[count - 1], t->parts[i],
                  (i ? VK_RENDERING_RESUMING_BIT : 0) |
                     (i + 1 < parts ? VK_RENDERING_SUSPENDING_BIT : 0),
                  whole_memory);
      if (i + 1 == parts || !one_buffer)
         CHECK(PROC(EndCommandBuffer)(cbs[count - 1]) == VK_SUCCESS);
   }

   const unsigned renders = count_renders(cbs, count);
   const bool waits = last_render_waits(cbs[count - 1]);
   const bool ok = t->split ? renders > 1 && waits : renders == 1;
   printf("%s %-46s %s, %s: %u render%s%s%s\n", agx_chip_name(dev->dev.chip),
          t->name, one_buffer ? "1 command buffer " : "a buffer per part",
          whole_memory ? "memory barrier" : "buffer barrier", renders,
          renders == 1 ? "" : "s",
          t->split && !waits ? ", the last doesn't wait" : "",
          ok ? "" : "   WRONG");
   failures += !ok;

   for (unsigned i = 0; i < count; ++i)
      PROC(FreeCommandBuffers)(device, pool, 1, &cbs[i]);
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}
#define MODULE(name) shader_module(name, sizeof(name))

static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(
            &instance_info, NULL, &instance) == VK_SUCCESS);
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
   /* A barrier in a pass that vkCmdBeginRendering() began needs it. */
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &local_read,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extension =
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){
            .fragmentStoresAndAtomics = VK_TRUE,
         },
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   const VkDeviceMemory image_memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, image, image_memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &target) ==
         VK_SUCCESS);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                           1};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool set_pool;
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &set_info, &set) == VK_SUCCESS);
   const VkDescriptorBufferInfo range = {buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &range,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   const VkShaderModule vs = MODULE(hk_render_stores_vert);
   const VkShaderModule fs[DRAWS] = {
      [PLAIN] = MODULE(hk_render_stores_frag),
      [READS] = MODULE(hk_render_stores_frag_reads),
      [WRITES] = MODULE(hk_render_stores_frag_writes),
   };
   for (unsigned i = 0; i < DRAWS; ++i)
      pipelines[i] = create_pipeline(vs, fs[i]);

   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      context = tests[i].name;
      for (unsigned whole_memory = 0; whole_memory < 2; ++whole_memory) {
         check(&tests[i], false, whole_memory);
         if (tests[i].split && tests[i].parts[0][0] == 'W')
            check(&tests[i], true, whole_memory);
      }
   }

   context = "teardown";
   for (unsigned i = 0; i < DRAWS; ++i) {
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
      PROC(DestroyShaderModule)(device, fs[i], NULL);
   }
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyImageView)(device, target, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, image_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
