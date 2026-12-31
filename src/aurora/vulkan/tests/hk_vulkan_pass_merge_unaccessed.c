/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pass that leaves a colour render target alone (LOAD_OP_NONE, STORE_OP_NONE)
 * keeps the tiles of the pass before it when intra-pass local read is
 * impossible, whichever target Pass 1 wrote. DXVK records this on tilers when a
 * game leaves a target bound for draws that only test depth, including with the
 * draws in a secondary command buffer.
 *
 * Regression coverage:
 *  - NONE/NONE colour with dynamicRenderingLocalRead disabled merges across
 *    inline and secondary passes, whether masked or written.
 *  - NONE/NONE depth must NOT be stripped (intra-pass depth clear/write +
 *    depth test into a stored colour target stays active).
 *  - NONE/NONE stencil must NOT be stripped (intra-pass stencil clear/write +
 *    stencil test into a stored colour target stays active).
 *  - NONE/NONE colour with dynamicRenderingLocalRead enabled must NOT drop
 *    writes read back via BY_REGION + subpassLoad() into another colour target.
 *  - NONE/NONE colour in a legacy VkRenderPass subpass with input attachments
 *    must NOT be stripped even with dynamicRenderingLocalRead disabled.
 *
 * Usage: hk-vulkan-pass-merge-unaccessed [--shim]
 * --shim checks merge/split decisions from the frame anatomy.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_pass_merge_unaccessed_vert.spv.h"
#include "hk_vulkan_pass_merge_unaccessed_frag_write1.spv.h"
#include "hk_vulkan_pass_merge_unaccessed_frag_write_red.spv.h"
#include "hk_vulkan_pass_merge_unaccessed_frag_local_read.spv.h"

#define SIZE 64u
#define COLOR VK_FORMAT_R8G8B8A8_UNORM
#define DEPTH VK_FORMAT_D32_SFLOAT
#define DEPTH_STENCIL VK_FORMAT_D32_SFLOAT_S8_UINT

#define VK_CHECK(call)                                                         \
   do {                                                                        \
      const VkResult _r = (call);                                              \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_CHECK failed at line %d: %d\n", __LINE__, _r);    \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

struct dev_ctx {
   VkDevice dev;
   VkQueue queue;
   VkCommandPool pool;
   VkPipelineLayout layout;
   VkDescriptorSetLayout ia_dsl;
   VkPipelineLayout ia_layout;
   VkDescriptorPool desc_pool;
   VkShaderModule vert, frag_write1, frag_write_red, frag_local_read;
};

static VkPhysicalDevice phys;

struct image {
   VkImage image;
   VkDeviceMemory mem;
   VkImageView view;
};

static VkDeviceMemory
alloc_mem(VkDevice dev, VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i)) ||
          (mp.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      const VkMemoryAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = i,
      };
      VkDeviceMemory mem;
      VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
      return mem;
   }
   fprintf(stderr, "no matching memory type\n");
   exit(1);
}

static struct image
create_image(VkDevice dev, VkFormat format, VkImageUsageFlags usage,
             VkImageAspectFlags view_aspect)
{
   struct image r;
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
   };
   VK_CHECK(vkCreateImage(dev, &ci, NULL, &r.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, r.image, &req);
   r.mem = alloc_mem(dev, req, 0);
   VK_CHECK(vkBindImageMemory(dev, r.image, r.mem, 0));
   const VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = r.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {view_aspect, 0, 1, 0, 1},
   };
   VK_CHECK(vkCreateImageView(dev, &vci, NULL, &r.view));
   return r;
}

static void
destroy_image(VkDevice dev, struct image r)
{
   vkDestroyImageView(dev, r.view, NULL);
   vkDestroyImage(dev, r.image, NULL);
   vkFreeMemory(dev, r.mem, NULL);
}

static VkShaderModule
create_module(VkDevice dev, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule m;
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
   return m;
}

static struct dev_ctx
create_dev_ctx(bool local_read)
{
   struct dev_ctx c = {0};
   const float priority = 1;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *extensions[2] = {
      VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME,
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR lr = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = local_read ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = local_read ? &lr : NULL,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = local_read ? 2 : 1,
      .ppEnabledExtensionNames = extensions,
   };
   VK_CHECK(vkCreateDevice(phys, &dci, NULL, &c.dev));
   vkGetDeviceQueue(c.dev, 0, 0, &c.queue);

   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK_CHECK(vkCreateCommandPool(c.dev, &pci, NULL, &c.pool));

   const VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &lci, NULL, &c.layout));

   const VkDescriptorSetLayoutBinding ia_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &ia_binding,
   };
   VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dsl_ci, NULL, &c.ia_dsl));

   const VkPipelineLayoutCreateInfo ia_lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &c.ia_dsl,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &ia_lci, NULL, &c.ia_layout));

   const VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .descriptorCount = 4,
   };
   const VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 4,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dp_ci, NULL, &c.desc_pool));

   c.vert = create_module(c.dev, vert_spv, sizeof(vert_spv));
   c.frag_write1 =
      create_module(c.dev, frag_write1_spv, sizeof(frag_write1_spv));
   c.frag_write_red =
      create_module(c.dev, frag_write_red_spv, sizeof(frag_write_red_spv));
   c.frag_local_read =
      create_module(c.dev, frag_local_read_spv, sizeof(frag_local_read_spv));
   return c;
}

static void
destroy_dev_ctx(struct dev_ctx *c)
{
   vkDestroyShaderModule(c->dev, c->frag_local_read, NULL);
   vkDestroyShaderModule(c->dev, c->frag_write_red, NULL);
   vkDestroyShaderModule(c->dev, c->frag_write1, NULL);
   vkDestroyShaderModule(c->dev, c->vert, NULL);
   vkDestroyDescriptorPool(c->dev, c->desc_pool, NULL);
   vkDestroyPipelineLayout(c->dev, c->ia_layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, c->ia_dsl, NULL);
   vkDestroyPipelineLayout(c->dev, c->layout, NULL);
   vkDestroyCommandPool(c->dev, c->pool, NULL);
   vkDestroyDevice(c->dev, NULL);
}

struct pipe_cfg {
   VkShaderModule frag;
   VkPipelineLayout layout;
   VkRenderPass render_pass;
   uint32_t color_count;
   VkColorComponentFlags write_mask[2];
   VkFormat depth_format;
   VkFormat stencil_format;
   bool depth_test;
   bool depth_write;
   VkCompareOp depth_op;
   bool stencil_test;
   VkCompareOp stencil_op;
   uint32_t stencil_ref;
};

static VkPipeline
create_pipeline_ex(const struct dev_ctx *c, const struct pipe_cfg *cfg)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = c->vert,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = cfg->frag ? cfg->frag : c->frag_write1,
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
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkStencilOpState stencil_state = {
      .failOp = VK_STENCIL_OP_KEEP,
      .passOp = VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP,
      .compareOp = cfg->stencil_op ? cfg->stencil_op : VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0,
      .reference = cfg->stencil_ref,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = cfg->depth_test ? VK_TRUE : VK_FALSE,
      .depthWriteEnable = cfg->depth_write ? VK_TRUE : VK_FALSE,
      .depthCompareOp =
         cfg->depth_op ? cfg->depth_op : VK_COMPARE_OP_LESS_OR_EQUAL,
      .stencilTestEnable = cfg->stencil_test ? VK_TRUE : VK_FALSE,
      .front = stencil_state,
      .back = stencil_state,
   };
   const VkPipelineColorBlendAttachmentState blends[2] = {
      {.colorWriteMask = cfg->write_mask[0]},
      {.colorWriteMask = cfg->write_mask[1]},
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = cfg->color_count,
      .pAttachments = blends,
   };
   const VkFormat formats[2] = {COLOR, COLOR};
   const VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = cfg->color_count,
      .pColorAttachmentFormats = formats,
      .depthAttachmentFormat = cfg->depth_format,
      .stencilAttachmentFormat = cfg->stencil_format,
   };
   const VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = cfg->render_pass ? NULL : &ri,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = cfg->layout ? cfg->layout : c->layout,
      .renderPass = cfg->render_pass,
      .subpass = 0,
   };
   VkPipeline p;
   VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
   return p;
}

static VkCommandBuffer
begin_cmd(const struct dev_ctx *c, VkCommandBufferLevel level)
{
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(c->dev, &ai, &cmd));

   const VkFormat format = COLOR;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = DEPTH,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &rendering,
   };
   const bool secondary = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags =
         secondary ? VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT : 0,
      .pInheritanceInfo = secondary ? &inheritance : NULL,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

/* One pass with one draw, in a secondary command buffer or inline. */
static void
record_pass(const struct dev_ctx *c, VkCommandBuffer cmd,
            const VkRenderingAttachmentInfo *color,
            const VkRenderingAttachmentInfo *depth, VkPipeline pipeline,
            bool secondary)
{
   VkCommandBuffer draws = cmd;
   if (secondary) {
      draws = begin_cmd(c, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      vkCmdBindPipeline(draws, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(draws, 3, 1, 0, 0);
      VK_CHECK(vkEndCommandBuffer(draws));
   }
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags =
         secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = color,
      .pDepthAttachment = depth,
   };
   vkCmdBeginRendering(cmd, &ri);
   if (secondary) {
      vkCmdExecuteCommands(cmd, 1, &draws);
   } else {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);
}

static void
barrier_ex(VkCommandBuffer cmd, VkDependencyFlags flags,
           VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
           VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = flags,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
        VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   barrier_ex(cmd, 0, src, src_access, dst, dst_access);
}

static bool
is_near(const uint8_t *px, unsigned r, unsigned g, unsigned b)
{
   return abs((int)px[0] - (int)r) <= 1 && abs((int)px[1] - (int)g) <= 1 &&
          abs((int)px[2] - (int)b) <= 1;
}

static long
file_end_offset(const char *path)
{
   if (!path)
      return 0;
   FILE *f = fopen(path, "r");
   if (!f)
      return 0;
   fseek(f, 0, SEEK_END);
   const long pos = ftell(f);
   fclose(f);
   return pos < 0 ? 0 : pos;
}

/* Check merge notes appended to `path` since `start_offset`. */
static bool
check_case_notes(const char *name, const char *path, long start_offset,
                 unsigned expect_merges, const char *expect_end_substr)
{
   FILE *f = fopen(path, "r");
   if (!f) {
      perror(path);
      return false;
   }
   fseek(f, start_offset, SEEK_SET);
   char line[4096];
   unsigned merged = 0;
   bool saw_end = false;
   while (fgets(line, sizeof(line), f)) {
      if (strstr(line, "pass-merge continue:"))
         merged++;
      if (expect_end_substr && strstr(line, expect_end_substr))
         saw_end = true;
      if (expect_merges > 0 &&
          (strstr(line, "pass-merge end:") ||
           strstr(line, "pass-merge split:")))
         fputs(line, stderr);
   }
   fclose(f);

   bool ok = true;
   if (merged != expect_merges) {
      fprintf(stderr, "FAIL %s: expected %u merges, got %u\n", name,
              expect_merges, merged);
      ok = false;
   }
   if (expect_end_substr && !saw_end) {
      fprintf(stderr, "FAIL %s: missing expected note '%s'\n", name,
              expect_end_substr);
      f = fopen(path, "r");
      if (f) {
         fseek(f, start_offset, SEEK_SET);
         while (fgets(line, sizeof(line), f))
            fprintf(stderr, "  note: %s", line);
         fclose(f);
      }
      ok = false;
   }
   return ok;
}

static void
transition_to_general(VkCommandBuffer cmd, unsigned count,
                      const VkImage *images, const VkImageAspectFlags *aspects)
{
   VkImageMemoryBarrier2 init[4];
   for (unsigned i = 0; i < count; ++i) {
      init[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = images[i],
         .subresourceRange = {aspects[i], 0, 1, 0, 1},
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = count,
      .pImageMemoryBarriers = init,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static bool
run_color_unaccessed(const struct dev_ctx *c, const char *name, bool secondary,
                     bool writes, bool shim, const char *notes)
{
   const long note_pos = shim ? file_end_offset(notes) : 0;
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct image a = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image b = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image z =
      create_image(c->dev, DEPTH, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT);
   /* Pass 1 writes only depth, so A keeps its clear colour. */
   const struct pipe_cfg p1_cfg = {
      .color_count = 1,
      .write_mask = {0},
      .depth_format = DEPTH,
      .depth_test = true,
      .depth_write = true,
      .depth_op = VK_COMPARE_OP_LESS_OR_EQUAL,
   };
   const struct pipe_cfg p2_cfg = {
      .color_count = 1,
      .write_mask = {writes ? 0xf : 0},
      .depth_format = DEPTH,
      .depth_test = true,
      .depth_write = false,
      .depth_op = VK_COMPARE_OP_LESS_OR_EQUAL,
   };
   VkPipeline first = create_pipeline_ex(c, &p1_cfg);
   VkPipeline second = create_pipeline_ex(c, &p2_cfg);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 2 * SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   VK_CHECK(vkCreateBuffer(c->dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(c->dev, buf, &req);
   VkDeviceMemory mem = alloc_mem(c->dev, req,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkBindBufferMemory(c->dev, buf, mem, 0));

   VkCommandBuffer cmd = begin_cmd(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkImage images[3] = {a.image, b.image, z.image};
   const VkImageAspectFlags aspects[3] = {
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_ASPECT_DEPTH_BIT};
   transition_to_general(cmd, 3, images, aspects);

   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   const VkClearColorValue red = {.float32 = {1, 0, 0, 1}};
   vkCmdClearColorImage(cmd, b.image, VK_IMAGE_LAYOUT_GENERAL, &red, 1, &range);
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

   VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = a.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0, 1, 0, 1},
   };
   VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = z.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil.depth = 1,
   };
   record_pass(c, cmd, &color, &depth, first, secondary);

   barrier(cmd,
           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

   color.imageView = b.view;
   color.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
   color.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   record_pass(c, cmd, &color, &depth, second, secondary);

   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_READ_BIT);
   for (unsigned i = 0; i < 2; ++i) {
      const VkBufferImageCopy copy = {
         .bufferOffset = i * SIZE * SIZE * 4,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      };
      vkCmdCopyImageToBuffer(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
                             &copy);
   }
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
           VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (shim) {
      ok = check_case_notes(name, notes, note_pos, 1, NULL);
   } else {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));
      const uint8_t *px;
      VK_CHECK(vkMapMemory(c->dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
      for (unsigned i = 0; ok && i < SIZE * SIZE; ++i) {
         const uint8_t *pa = px + i * 4, *pb = pa + SIZE * SIZE * 4;
         if (!is_near(pa, 0, 255, 0)) {
            fprintf(stderr, "FAIL %s: pass 1 target at %u,%u is %u,%u,%u\n",
                    name, i % SIZE, i / SIZE, pa[0], pa[1], pa[2]);
            ok = false;
         } else if (!writes && !is_near(pb, 255, 0, 0)) {
            fprintf(stderr, "FAIL %s: untouched target at %u,%u is %u,%u,%u\n",
                    name, i % SIZE, i / SIZE, pb[0], pb[1], pb[2]);
            ok = false;
         }
      }
      vkUnmapMemory(c->dev, mem);
   }

   vkDestroyPipeline(c->dev, second, NULL);
   vkDestroyPipeline(c->dev, first, NULL);
   VK_CHECK(vkResetCommandPool(c->dev, c->pool, 0));
   vkDestroyBuffer(c->dev, buf, NULL);
   vkFreeMemory(c->dev, mem, NULL);
   destroy_image(c->dev, z);
   destroy_image(c->dev, b);
   destroy_image(c->dev, a);
   if (ok)
      printf("PASS %s\n", name);
   return ok;
}

/* Regression: Pass 2 binds depth with LOAD_OP_NONE + STORE_OP_NONE, clears
 * depth to 0.0 inside Pass 2, and runs a depth-tested draw (z = 0.5, LESS)
 * into stored colour target A. Depth must remain active (Pass 2 must NOT strip
 * pDepthAttachment and merge with active_depth = false). */
static bool
run_depth_none_none(const struct dev_ctx *c, bool shim, const char *notes)
{
   const char *name = "depth_none_none";
   const long note_pos = shim ? file_end_offset(notes) : 0;
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   struct image a = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image z =
      create_image(c->dev, DEPTH, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT);
   const struct pipe_cfg p1_cfg = {
      .color_count = 1,
      .write_mask = {0},
      .depth_format = DEPTH,
      .depth_test = true,
      .depth_write = true,
      .depth_op = VK_COMPARE_OP_LESS_OR_EQUAL,
   };
   const struct pipe_cfg p2_cfg = {
      .color_count = 1,
      .write_mask = {0xf},
      .depth_format = DEPTH,
      .depth_test = true,
      .depth_write = false,
      .depth_op = VK_COMPARE_OP_LESS,
   };
   VkPipeline first = create_pipeline_ex(c, &p1_cfg);
   VkPipeline second = create_pipeline_ex(c, &p2_cfg);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   VK_CHECK(vkCreateBuffer(c->dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(c->dev, buf, &req);
   VkDeviceMemory mem = alloc_mem(c->dev, req,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkBindBufferMemory(c->dev, buf, mem, 0));

   VkCommandBuffer cmd = begin_cmd(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkImage images[2] = {a.image, z.image};
   const VkImageAspectFlags aspects[2] = {
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT};
   transition_to_general(cmd, 2, images, aspects);

   VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = a.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0, 1, 0, 1},
   };
   VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = z.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil.depth = 1,
   };
   record_pass(c, cmd, &color, &depth, first, false);

   barrier(cmd,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

   color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   depth.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
   depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthAttachment = &depth,
   };
   vkCmdBeginRendering(cmd, &ri);
   const VkClearAttachment clear_z = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
      .clearValue.depthStencil.depth = 0.0f,
   };
   const VkClearRect rect = {
      .rect = {{0, 0}, {SIZE, SIZE}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   vkCmdClearAttachments(cmd, 1, &clear_z, 1, &rect);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, second);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_READ_BIT);
   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vkCmdCopyImageToBuffer(cmd, a.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &copy);
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
           VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (shim) {
      ok = check_case_notes(name, notes, note_pos, 0,
                            "pass-merge end: depth load op");
   } else {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));
      const uint8_t *px;
      VK_CHECK(vkMapMemory(c->dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
      for (unsigned i = 0; ok && i < SIZE * SIZE; ++i) {
         const uint8_t *pa = px + i * 4;
         if (!is_near(pa, 0, 255, 0)) {
            fprintf(stderr, "FAIL %s: pixel at %u,%u is %u,%u,%u (expected green)\n",
                    name, i % SIZE, i / SIZE, pa[0], pa[1], pa[2]);
            ok = false;
         }
      }
      vkUnmapMemory(c->dev, mem);
   }

   vkDestroyPipeline(c->dev, second, NULL);
   vkDestroyPipeline(c->dev, first, NULL);
   VK_CHECK(vkResetCommandPool(c->dev, c->pool, 0));
   vkDestroyBuffer(c->dev, buf, NULL);
   vkFreeMemory(c->dev, mem, NULL);
   destroy_image(c->dev, z);
   destroy_image(c->dev, a);
   if (ok)
      printf("PASS %s\n", name);
   return ok;
}

/* Regression: Pass 2 binds stencil with LOAD_OP_NONE + STORE_OP_NONE, clears
 * stencil to 1 inside Pass 2, and runs a stencil-tested draw (EQUAL 0) into
 * stored colour target A. Stencil must remain active (Pass 2 must NOT strip
 * pStencilAttachment and merge with active_stencil = false). */
static bool
run_stencil_none_none(const struct dev_ctx *c, bool shim, const char *notes)
{
   const char *name = "stencil_none_none";
   const long note_pos = shim ? file_end_offset(notes) : 0;
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   struct image a = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image s = create_image(c->dev, DEPTH_STENCIL,
                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                 VK_IMAGE_ASPECT_STENCIL_BIT);
   const struct pipe_cfg p1_cfg = {
      .color_count = 1,
      .write_mask = {0},
      .stencil_format = DEPTH_STENCIL,
   };
   const struct pipe_cfg p2_cfg = {
      .color_count = 1,
      .write_mask = {0xf},
      .stencil_format = DEPTH_STENCIL,
      .stencil_test = true,
      .stencil_op = VK_COMPARE_OP_EQUAL,
      .stencil_ref = 0,
   };
   VkPipeline first = create_pipeline_ex(c, &p1_cfg);
   VkPipeline second = create_pipeline_ex(c, &p2_cfg);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   VK_CHECK(vkCreateBuffer(c->dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(c->dev, buf, &req);
   VkDeviceMemory mem = alloc_mem(c->dev, req,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkBindBufferMemory(c->dev, buf, mem, 0));

   VkCommandBuffer cmd = begin_cmd(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkImage images[2] = {a.image, s.image};
   const VkImageAspectFlags aspects[2] = {
      VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT};
   transition_to_general(cmd, 2, images, aspects);

   VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = a.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0, 1, 0, 1},
   };
   VkRenderingAttachmentInfo stencil = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = s.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil.stencil = 0,
   };
   const VkRenderingInfo ri1 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pStencilAttachment = &stencil,
   };
   vkCmdBeginRendering(cmd, &ri1);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, first);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   barrier(cmd,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

   color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
   stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   const VkRenderingInfo ri2 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pStencilAttachment = &stencil,
   };
   vkCmdBeginRendering(cmd, &ri2);
   const VkClearAttachment clear_s = {
      .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
      .clearValue.depthStencil.stencil = 1,
   };
   const VkClearRect rect = {
      .rect = {{0, 0}, {SIZE, SIZE}},
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   vkCmdClearAttachments(cmd, 1, &clear_s, 1, &rect);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, second);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_READ_BIT);
   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vkCmdCopyImageToBuffer(cmd, a.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &copy);
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
           VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (shim) {
      ok = check_case_notes(name, notes, note_pos, 0,
                            "pass-merge end: stencil load op");
   } else {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));
      const uint8_t *px;
      VK_CHECK(vkMapMemory(c->dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
      for (unsigned i = 0; ok && i < SIZE * SIZE; ++i) {
         const uint8_t *pa = px + i * 4;
         if (!is_near(pa, 0, 255, 0)) {
            fprintf(stderr, "FAIL %s: pixel at %u,%u is %u,%u,%u (expected green)\n",
                    name, i % SIZE, i / SIZE, pa[0], pa[1], pa[2]);
            ok = false;
         }
      }
      vkUnmapMemory(c->dev, mem);
   }

   vkDestroyPipeline(c->dev, second, NULL);
   vkDestroyPipeline(c->dev, first, NULL);
   VK_CHECK(vkResetCommandPool(c->dev, c->pool, 0));
   vkDestroyBuffer(c->dev, buf, NULL);
   vkFreeMemory(c->dev, mem, NULL);
   destroy_image(c->dev, s);
   destroy_image(c->dev, a);
   if (ok)
      printf("PASS %s\n", name);
   return ok;
}

/* Regression: Pass 1 writes A (slot 0, red) and B (slot 1, black). Pass 2
 * binds C at slot 0 with LOAD_OP_NONE + STORE_OP_NONE and B at slot 1 with
 * LOAD + STORE, writes blue to C, issues a BY_REGION barrier, and reads C via
 * subpassLoad() to write B.
 *
 * Tested both via dynamic rendering with dynamicRenderingLocalRead enabled
 * (`legacy_rp == false`) and via a legacy VkRenderPass subpass with input
 * attachments while dynamicRenderingLocalRead is disabled (`legacy_rp == true`).
 * Slot 0 (C) must NOT be stripped, so Pass 2 splits and B receives blue. */
static bool
run_color_local_read(const struct dev_ctx *c, const char *name, bool legacy_rp,
                     bool shim, const char *notes)
{
   const long note_pos = shim ? file_end_offset(notes) : 0;
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct image a = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image b = create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image img_c =
      create_image(c->dev, COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);

   VkRenderPass rp = VK_NULL_HANDLE;
   VkFramebuffer fb = VK_NULL_HANDLE;
   if (legacy_rp) {
      const VkAttachmentDescription atts[2] = {
         {
            .format = COLOR,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_NONE,
            .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
            .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
         },
         {
            .format = COLOR,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
            .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
         },
      };
      const VkAttachmentReference color_refs[2] = {
         {.attachment = 0, .layout = VK_IMAGE_LAYOUT_GENERAL},
         {.attachment = 1, .layout = VK_IMAGE_LAYOUT_GENERAL},
      };
      const VkAttachmentReference input_ref = {
         .attachment = 0,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkSubpassDescription subpass = {
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .inputAttachmentCount = 1,
         .pInputAttachments = &input_ref,
         .colorAttachmentCount = 2,
         .pColorAttachments = color_refs,
      };
      const VkSubpassDependency deps[2] = {
         {
            .srcSubpass = VK_SUBPASS_EXTERNAL,
            .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         },
         {
            .srcSubpass = 0,
            .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         },
      };
      const VkRenderPassCreateInfo rp_ci = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2,
         .pAttachments = atts,
         .subpassCount = 1,
         .pSubpasses = &subpass,
         .dependencyCount = 2,
         .pDependencies = deps,
      };
      VK_CHECK(vkCreateRenderPass(c->dev, &rp_ci, NULL, &rp));
      const VkImageView views[2] = {img_c.view, b.view};
      const VkFramebufferCreateInfo fb_ci = {
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp,
         .attachmentCount = 2,
         .pAttachments = views,
         .width = SIZE,
         .height = SIZE,
         .layers = 1,
      };
      VK_CHECK(vkCreateFramebuffer(c->dev, &fb_ci, NULL, &fb));
   }

   const struct pipe_cfg p1_cfg = {
      .frag = c->frag_write_red,
      .color_count = 2,
      .write_mask = {0xf, 0},
   };
   const struct pipe_cfg write_c_cfg = {
      .frag = c->frag_write1,
      .render_pass = rp,
      .color_count = 2,
      .write_mask = {0xf, 0},
   };
   const struct pipe_cfg read_c_cfg = {
      .frag = c->frag_local_read,
      .layout = c->ia_layout,
      .render_pass = rp,
      .color_count = 2,
      .write_mask = {0, 0xf},
   };
   VkPipeline p_noop = create_pipeline_ex(c, &p1_cfg);
   VkPipeline p_write_c = create_pipeline_ex(c, &write_c_cfg);
   VkPipeline p_read_c = create_pipeline_ex(c, &read_c_cfg);

   const VkDescriptorSetAllocateInfo ds_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c->desc_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &c->ia_dsl,
   };
   VkDescriptorSet ds;
   VK_CHECK(vkAllocateDescriptorSets(c->dev, &ds_ai, &ds));
   const VkDescriptorImageInfo di = {
      .imageView = img_c.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .pImageInfo = &di,
   };
   vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 2 * SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   VK_CHECK(vkCreateBuffer(c->dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(c->dev, buf, &req);
   VkDeviceMemory mem = alloc_mem(c->dev, req,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkBindBufferMemory(c->dev, buf, mem, 0));

   VkCommandBuffer cmd = begin_cmd(c, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkImage images[3] = {a.image, b.image, img_c.image};
   const VkImageAspectFlags aspects[3] = {
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_ASPECT_COLOR_BIT};
   transition_to_general(cmd, 3, images, aspects);

   const VkRenderingAttachmentInfo p1_colors[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = a.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.color.float32 = {1, 0, 0, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = b.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.color.float32 = {0, 0, 0, 1},
      },
   };
   const VkRenderingInfo ri1 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments = p1_colors,
   };
   vkCmdBeginRendering(cmd, &ri1);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_noop);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

   if (legacy_rp) {
      const VkRenderPassBeginInfo rpbi = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp,
         .framebuffer = fb,
         .renderArea = {{0, 0}, {SIZE, SIZE}},
      };
      vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   } else {
      const VkRenderingAttachmentInfo p2_colors[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = img_c.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_NONE,
            .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = b.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      const VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = p2_colors,
      };
      vkCmdBeginRendering(cmd, &ri2);
   }

   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_write_c);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   barrier_ex(cmd, VK_DEPENDENCY_BY_REGION_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_read_c);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c->ia_layout,
                           0, 1, &ds, 0, NULL);
   vkCmdDraw(cmd, 3, 1, 0, 0);

   if (legacy_rp)
      vkCmdEndRenderPass(cmd);
   else
      vkCmdEndRendering(cmd);

   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_READ_BIT);
   for (unsigned i = 0; i < 2; ++i) {
      const VkBufferImageCopy copy = {
         .bufferOffset = i * SIZE * SIZE * 4,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      };
      vkCmdCopyImageToBuffer(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
                             &copy);
   }
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
           VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (shim) {
      ok = check_case_notes(name, notes, note_pos, 0,
                            "pass-merge end: color view");
   } else {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));
      const uint8_t *px;
      VK_CHECK(vkMapMemory(c->dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
      for (unsigned i = 0; ok && i < SIZE * SIZE; ++i) {
         const uint8_t *pa = px + i * 4, *pb = pa + SIZE * SIZE * 4;
         if (!is_near(pa, 255, 0, 0)) {
            fprintf(stderr, "FAIL %s: A at %u,%u is %u,%u,%u (expected red)\n",
                    name, i % SIZE, i / SIZE, pa[0], pa[1], pa[2]);
            ok = false;
         } else if (!is_near(pb, 0, 0, 255)) {
            fprintf(stderr, "FAIL %s: B at %u,%u is %u,%u,%u (expected blue)\n",
                    name, i % SIZE, i / SIZE, pb[0], pb[1], pb[2]);
            ok = false;
         }
      }
      vkUnmapMemory(c->dev, mem);
   }

   vkFreeDescriptorSets(c->dev, c->desc_pool, 1, &ds);
   vkDestroyPipeline(c->dev, p_read_c, NULL);
   vkDestroyPipeline(c->dev, p_write_c, NULL);
   vkDestroyPipeline(c->dev, p_noop, NULL);
   if (fb)
      vkDestroyFramebuffer(c->dev, fb, NULL);
   if (rp)
      vkDestroyRenderPass(c->dev, rp, NULL);
   VK_CHECK(vkResetCommandPool(c->dev, c->pool, 0));
   vkDestroyBuffer(c->dev, buf, NULL);
   vkFreeMemory(c->dev, mem, NULL);
   destroy_image(c->dev, img_c);
   destroy_image(c->dev, b);
   destroy_image(c->dev, a);
   if (ok)
      printf("PASS %s\n", name);
   return ok;
}

int
main(int argc, char **argv)
{
   const bool shim = argc == 2 && !strcmp(argv[1], "--shim");
   if (argc > 1 && !shim) {
      fprintf(stderr, "Usage: %s [--shim]\n", argv[0]);
      return 2;
   }

   char notes_plain[] = "/tmp/hk-pass-merge-unaccessed-XXXXXX";
   char notes_lr[] = "/tmp/hk-pass-merge-unaccessed-lr-XXXXXX";
   if (shim) {
      int fd = mkstemp(notes_plain);
      if (fd < 0) {
         perror("mkstemp");
         return 1;
      }
      close(fd);
      fd = mkstemp(notes_lr);
      if (fd < 0) {
         perror("mkstemp");
         unlink(notes_plain);
         return 1;
      }
      close(fd);
      setenv("BRL_FRAME_ANATOMY", notes_plain, 1);
      setenv("BRL_FRAME_ANATOMY_MERGE_NOTES", "1", 1);
   }

   const VkApplicationInfo ai = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &ai,
   };
   VkInstance instance;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   const VkResult r = vkEnumeratePhysicalDevices(instance, &count, &phys);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !count) {
      fprintf(stderr, "no device\n");
      return 1;
   }

   bool ok = true;
   {
      struct dev_ctx plain = create_dev_ctx(false);
      static const struct {
         const char *name;
         bool secondary, writes;
      } cases[] = {
         {"inline_masked", false, false},
         {"inline_written", false, true},
         {"secondary_masked", true, false},
         {"secondary_written", true, true},
      };
      for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
         ok &= run_color_unaccessed(&plain, cases[i].name, cases[i].secondary,
                                    cases[i].writes, shim,
                                    shim ? notes_plain : NULL);
      }
      ok &= run_depth_none_none(&plain, shim, shim ? notes_plain : NULL);
      ok &= run_stencil_none_none(&plain, shim, shim ? notes_plain : NULL);
      ok &= run_color_local_read(&plain, "color_legacy_rp_input", true, shim,
                                 shim ? notes_plain : NULL);
      destroy_dev_ctx(&plain);
   }

   if (shim)
      setenv("BRL_FRAME_ANATOMY", notes_lr, 1);
   {
      struct dev_ctx lr = create_dev_ctx(true);
      ok &= run_color_local_read(&lr, "color_local_read", false, shim,
                                 shim ? notes_lr : NULL);
      destroy_dev_ctx(&lr);
   }

   vkDestroyInstance(instance, NULL);
   if (shim) {
      unlink(notes_plain);
      unlink(notes_lr);
   }
   return ok ? 0 : 1;
}
