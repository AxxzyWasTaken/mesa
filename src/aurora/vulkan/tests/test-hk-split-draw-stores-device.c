/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A draw that stores to a buffer and that also makes the driver split its
 * render pass (run under the no-op DRM shim, one run per chip).
 *
 * Some state can't change inside a render, so the driver ends the render before
 * such a draw and records the draw in a new one. What it notes about the draw
 * has to be on the new render: the barriers behind it ask which renders wrote
 * memory (HK_SYNC_GFX_MEM, hk_cs::m5_shader_writes_memory). Without the note, a
 * vertex shader that reads the buffer doesn't wait, or a later pass continues
 * the same render, and the barrier between the two is lost.
 *
 * Record a pass with such a draw, a barrier for the buffer and a pass that
 * reads it. Check that the reading pass is a render of its own and that the
 * half that reads waits for the render with the store. As a control, record
 * the same with a draw that doesn't split its pass.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_render_stores_shaders.h"
#include "hk_split_draw_stores_shaders.h"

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

#define SIZE         256
#define COLOR_FORMAT VK_FORMAT_R32_UINT
#define DEPTH_FORMAT VK_FORMAT_D32_SFLOAT
#define BYTES        (SIZE * SIZE * 4)

/* What makes the driver split the pass before the draw that stores. */
enum split { NO_SPLIT, DEPTH_BIAS, CLEARED_INPUT, DRAWN_INPUT, SPLITS };
static const char *const splits[SPLITS] = {
   [NO_SPLIT] = "no split",
   /* The representation of the depth bias changes. */
   [DEPTH_BIAS] = "depth bias",
   /* The draw reads an attachment that the pass cleared, and not in the tile. */
   [CLEARED_INPUT] = "cleared input",
   /* The same after a draw and a barrier for it. */
   [DRAWN_INPUT] = "drawn input",
};

static bool
reads_input(enum split split)
{
   return split == CLEARED_INPUT || split == DRAWN_INPUT;
}

static const struct reader {
   const char *name;
   /* The stage that reads the buffer. */
   VkShaderStageFlagBits stage;
   /* The reading pass has the attachments of the pass before. */
   bool same_target;
   /* It is in a command buffer of its own. */
   bool two_buffers;
} readers[] = {
   {"vertex shader, other target", VK_SHADER_STAGE_VERTEX_BIT, false, false},
   {"fragment shader, other target", VK_SHADER_STAGE_FRAGMENT_BIT, false,
    false},
   {"vertex shader, same target", VK_SHADER_STAGE_VERTEX_BIT, true, false},
   {"fragment shader, same target", VK_SHADER_STAGE_FRAGMENT_BIT, true, false},
   {"vertex shader, next command buffer", VK_SHADER_STAGE_VERTEX_BIT, true,
    true},
   {"fragment shader, next command buffer", VK_SHADER_STAGE_FRAGMENT_BIT, true,
    true},
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

enum draw {
   PLAIN,
   STORES,
   STORES_AND_READS_INPUT,
   READS_VERT,
   READS_FRAG,
   DRAWS
};
static VkPipeline pipelines[DRAWS];

static VkBuffer buffer;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;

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

static struct target
create_target(VkFormat format, VkImageAspectFlags aspect,
              VkImageUsageFlags usage)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   t.memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_target(struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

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
barrier(VkCommandBuffer cb, const struct reader *r, bool whole_memory)
{
   const VkPipelineStageFlags2 src = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 dst =
      r->stage == VK_SHADER_STAGE_VERTEX_BIT
         ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
         : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 att_writes =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   VkMemoryBarrier2 memory_barriers[2];
   unsigned count = 0;
   if (whole_memory) {
      memory_barriers[count++] = (VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = dst,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
   }
   /* The attachments need a barrier too if both passes have them. */
   if (r->same_target) {
      memory_barriers[count++] = (VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = att_stages,
         .srcAccessMask = att_writes,
         .dstStageMask = att_stages,
         .dstAccessMask = att_writes | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      };
   }
   const VkBufferMemoryBarrier2 buffer_barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = dst,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = count,
      .pMemoryBarriers = memory_barriers,
      .bufferMemoryBarrierCount = !whole_memory,
      .pBufferMemoryBarriers = &buffer_barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

/* In a pass, between a draw and one that reads its colour. */
static void
input_barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier2 memory_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory_barrier,
   };
   PROC(CmdPipelineBarrier2)(cb, &info);
}

static void
begin_pass(VkCommandBuffer cb, const struct target *color,
           const struct target *depth, enum split split, bool clears)
{
   const VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color->view,
      .imageLayout = reads_input(split)
                        ? VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ
                        : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp =
         clears ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = depth->view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
      .pDepthAttachment = &depth_att,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
draw(VkCommandBuffer cb, enum draw which, bool float_bias)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[which]);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   const VkDepthBiasRepresentationInfoEXT representation = {
      .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
      .depthBiasRepresentation =
         float_bias
            ? VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT
            : VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT,
   };
   const VkDepthBiasInfoEXT bias = {
      .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT,
      .pNext = &representation,
      .depthBiasConstantFactor = 1,
   };
   PROC(CmdSetDepthBias2EXT)(cb, &bias);
   PROC(CmdDraw)(cb, 3, 2, 0, 0);
}

static const struct hk_cs *
last_render(VkCommandBuffer cb, unsigned *renders)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const struct hk_cs *last = NULL;
   *renders = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_VDM)
         continue;
      (*renders)++;
      if (!last || cs->sync.seq > last->sync.seq)
         last = cs;
   }
   CHECK(last && last->stats.cmds);
   return last;
}

/* The renders of a submission of two command buffers. */
static unsigned
submitted_renders(VkCommandBuffer first, VkCommandBuffer second)
{
   VkQueue handle;
   PROC(GetDeviceQueue)(device, 0, 0, &handle);
   struct hk_queue *queue =
      container_of(vk_queue_from_handle(handle), struct hk_queue, vk);
   struct vk_command_buffer *cmds[] = {
      vk_command_buffer_from_handle(first),
      vk_command_buffer_from_handle(second),
   };
   const struct vk_queue_submit submit = {
      .command_buffers = cmds,
      .command_buffer_count = ARRAY_SIZE(cmds),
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

static void
check(enum split split, const struct reader *r, bool whole_memory)
{
   const VkImageUsageFlags usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      (reads_input(split) ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0);
   struct target color[2], depth[2];
   for (unsigned i = 0; i < 2; ++i) {
      color[i] = create_target(COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT, usage);
      depth[i] = create_target(DEPTH_FORMAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
   }
   if (reads_input(split)) {
      const VkDescriptorImageInfo input = {
         .imageView = color[0].view,
         .imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
         .pImageInfo = &input,
      };
      PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   }

   VkCommandBuffer first = begin_commands();
   begin_pass(first, &color[0], &depth[0], split, split == CLEARED_INPUT);
   if (split != CLEARED_INPUT)
      draw(first, PLAIN, false);
   if (split == DRAWN_INPUT)
      input_barrier(first);
   draw(first, reads_input(split) ? STORES_AND_READS_INPUT : STORES,
        split == DEPTH_BIAS);
   PROC(CmdEndRendering)(first);
   unsigned first_renders, renders;
   const struct hk_cs *store = last_render(first, &first_renders);
   /* What is left of a pass that only cleared before the split can be a fill of
    * the image instead of a render. */
   CHECK(store->g17p_pass_begins == (split == NO_SPLIT));

   VkCommandBuffer second = first;
   if (r->two_buffers) {
      CHECK(PROC(EndCommandBuffer)(first) == VK_SUCCESS);
      second = begin_commands();
   }
   barrier(second, r, whole_memory);
   begin_pass(second, &color[!r->same_target], &depth[!r->same_target], split,
              false);
   draw(second,
        r->stage == VK_SHADER_STAGE_VERTEX_BIT ? READS_VERT : READS_FRAG,
        split == DEPTH_BIAS);
   PROC(CmdEndRendering)(second);
   const struct hk_cs *read = last_render(second, &renders);
   CHECK(PROC(EndCommandBuffer)(second) == VK_SUCCESS);

   /* Two command buffers can still become one render at their submission. */
   const bool own_render = r->two_buffers ? submitted_renders(first, second) ==
                                               first_renders + renders
                                          : read != store;
   const struct hk_sync_dep *dep = r->stage == VK_SHADER_STAGE_VERTEX_BIT
                                      ? &read->sync.dep_ta[HK_SYNC_VDM]
                                      : &read->sync.dep[HK_SYNC_VDM];
   /* Across command buffers a stream waits for kinds of streams. */
   const bool waits = r->two_buffers
                         ? (dep->prior & store->sync.kind) != 0
                         : dep->cut && dep->cut->sync.seq >= store->sync.seq;
   const bool ok = own_render && waits;
   printf("%s %-16s %-36s %s: %s%s\n", agx_chip_name(dev->dev.chip),
          splits[split], r->name,
          whole_memory ? "memory barrier" : "buffer barrier",
          !own_render ? "in the render that stores"
          : waits     ? "waits"
                      : "doesn't wait",
          ok ? "" : "   WRONG");
   failures += !ok;

   if (r->two_buffers)
      PROC(FreeCommandBuffers)(device, pool, 1, &second);
   PROC(FreeCommandBuffers)(device, pool, 1, &first);
   for (unsigned i = 0; i < 2; ++i) {
      destroy_target(&color[i]);
      destroy_target(&depth[i]);
   }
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
      .depthBiasEnable = VK_TRUE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState bias = VK_DYNAMIC_STATE_DEPTH_BIAS;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &bias,
   };
   const VkFormat format = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = DEPTH_FORMAT,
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
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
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
   VkPhysicalDeviceDepthBiasControlFeaturesEXT bias_control = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT,
      .depthBiasControl = VK_TRUE,
      .floatRepresentation = VK_TRUE,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .pNext = &bias_control,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &local_read,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extensions[] = {
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
      VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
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

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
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
   const VkDescriptorPoolSize pool_sizes[] = {
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
      {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1},
   };
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = ARRAY_SIZE(pool_sizes),
      .pPoolSizes = pool_sizes,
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
   const VkShaderModule vs_reads = MODULE(hk_split_draw_stores_vert);
   const VkShaderModule fs = MODULE(hk_render_stores_frag);
   const VkShaderModule fs_stores = MODULE(hk_render_stores_frag_writes);
   const VkShaderModule fs_input = MODULE(hk_split_draw_stores_frag_input);
   const VkShaderModule fs_reads = MODULE(hk_split_draw_stores_frag_reads);
   pipelines[PLAIN] = create_pipeline(vs, fs);
   pipelines[STORES] = create_pipeline(vs, fs_stores);
   pipelines[STORES_AND_READS_INPUT] = create_pipeline(vs, fs_input);
   pipelines[READS_VERT] = create_pipeline(vs_reads, fs);
   pipelines[READS_FRAG] = create_pipeline(vs, fs_reads);

   for (unsigned split = 0; split < SPLITS; ++split) {
      context = splits[split];
      for (unsigned i = 0; i < ARRAY_SIZE(readers); ++i) {
         check(split, &readers[i], false);
         check(split, &readers[i], true);
      }
   }

   context = "teardown";
   for (unsigned i = 0; i < DRAWS; ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, vs_reads, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyShaderModule)(device, fs_stores, NULL);
   PROC(DestroyShaderModule)(device, fs_input, NULL);
   PROC(DestroyShaderModule)(device, fs_reads, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
