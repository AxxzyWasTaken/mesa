/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Test that a render pass continued across an image layout transition to a
 * descriptor-readable layout (e.g. COLOR_ATTACHMENT_OPTIMAL -> GENERAL with
 * dstStageMask=COMPUTE_SHADER, chained via a memory barrier to FRAGMENT_SHADER)
 * does not sample stale memory from an attachment still resident in tile memory.
 *
 * Usage: hk-vulkan-pass-merge-barrier-layout [--shim] [--only=TEXT]
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_pass_merge_barrier_layout_vert.spv.h"
#include "hk_vulkan_pass_merge_barrier_layout_frag_write2.spv.h"
#include "hk_vulkan_pass_merge_barrier_layout_frag_write1.spv.h"
#include "hk_vulkan_pass_merge_barrier_layout_frag_sample.spv.h"

#define W 64u
#define H 64u

#define VK_CHECK(call)                                                         \
   do {                                                                        \
      const VkResult _r = (call);                                              \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_CHECK failed at line %d: %d\n", __LINE__, _r);    \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static uint32_t
find_mem(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags req)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   fprintf(stderr, "no matching memory type\n");
   exit(1);
}

struct img_res {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
};

static struct img_res
create_img(VkDevice dev, VkPhysicalDevice phys, VkFormat fmt,
           VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
   struct img_res r = {0};
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VK_CHECK(vkCreateImage(dev, &ci, NULL, &r.img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, r.img, &mr);
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex =
         find_mem(phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &r.mem));
   VK_CHECK(vkBindImageMemory(dev, r.img, r.mem, 0));
   const VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = r.img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VK_CHECK(vkCreateImageView(dev, &vi, NULL, &r.view));
   return r;
}

static void
destroy_img(VkDevice dev, struct img_res r)
{
   if (r.view)
      vkDestroyImageView(dev, r.view, NULL);
   if (r.img)
      vkDestroyImage(dev, r.img, NULL);
   if (r.mem)
      vkFreeMemory(dev, r.mem, NULL);
}

static VkShaderModule
make_module(VkDevice dev, const uint32_t *code, size_t size)
{
   VkShaderModule m;
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
   return m;
}

struct ctx {
   VkInstance inst;
   VkPhysicalDevice phys;
   VkDevice dev;
   VkQueue queue;
   uint32_t qfam;
   VkCommandPool pool;
   VkShaderModule vert_mod;
   VkShaderModule write2_mod;
   VkShaderModule write1_mod;
   VkShaderModule sample_mod;
   VkDescriptorSetLayout dsl;
   VkDescriptorPool dp;
   VkDescriptorSet ds;
   VkPipelineLayout empty_layout;
   VkPipelineLayout sample_layout;
   VkPipeline pipe_write2;
   VkPipeline pipe_write1;
   VkPipeline pipe_write1_depth;
   VkPipeline pipe_sample;
   VkSampler sampler;
   VkBuffer read_buf;
   VkDeviceMemory read_mem;
   uint8_t *read_ptr;
   bool shim;
};

static VkPipeline
make_pipe(struct ctx *c, VkShaderModule fs, VkPipelineLayout layout,
          unsigned color_count, VkFormat depth_fmt)
{
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = c->vert_mod,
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
   const VkViewport vp = {0, 0, (float)W, (float)H, 0.0f, 1.0f};
   const VkRect2D sc = {{0, 0}, {W, H}};
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &sc,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1.0f,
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
   VkPipelineColorBlendAttachmentState cba[2] = {
      {.colorWriteMask = 0xFu},
      {.colorWriteMask = 0xFu},
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color_count,
      .pAttachments = cba,
   };
   VkFormat fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
   const VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color_count,
      .pColorAttachmentFormats = fmts,
      .depthAttachmentFormat = depth_fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &ri,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = depth_fmt != VK_FORMAT_UNDEFINED ? &ds : NULL,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &pci, NULL, &p));
   return p;
}

enum variant {
   VAR_COLOR_GENERAL_PREBIND,
   VAR_COLOR_GENERAL_INPASS_BIND,
   VAR_COLOR_SHADER_RO_PREBIND,
   VAR_COLOR_3PASS_GENERAL,
   VAR_DEPTH_GENERAL_PREBIND,
};

static bool
run_variant(struct ctx *c, const char *name, enum variant var)
{
   const bool is_depth = (var == VAR_DEPTH_GENERAL_PREBIND);
   struct img_res img_x = create_img(
      c->dev, c->phys, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      VK_IMAGE_ASPECT_COLOR_BIT);
   struct img_res img_y = create_img(
      c->dev, c->phys,
      is_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM,
      (is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
         VK_IMAGE_USAGE_SAMPLED_BIT,
      is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);

   const VkImageLayout target_layout =
      var == VAR_COLOR_SHADER_RO_PREBIND
         ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
         : VK_IMAGE_LAYOUT_GENERAL;

   const VkDescriptorImageInfo dii = {
      .sampler = c->sampler,
      .imageView = img_y.view,
      .imageLayout = target_layout,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = c->ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &dii,
   };
   vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);

   VkCommandBuffer cmd;
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };

   if (!c->shim) {
      VK_CHECK(vkAllocateCommandBuffers(c->dev, &cbai, &cmd));
      VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
      const VkImageMemoryBarrier2 init_bar[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = img_x.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .dstStageMask = is_depth
                               ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                               : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = is_depth
                                ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = is_depth
                            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = img_y.img,
            .subresourceRange = {is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                          : VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, 1, 0, 1},
         },
      };
      const VkDependencyInfo dep0 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = init_bar,
      };
      vkCmdPipelineBarrier2(cmd, &dep0);

      const VkRenderingAttachmentInfo seed_col = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_y.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}}},
      };
      const VkRenderingAttachmentInfo seed_dep = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_y.view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.depthStencil = {.depth = 0.75f}},
      };
      const VkRenderingInfo sri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {W, H}},
         .layerCount = 1,
         .colorAttachmentCount = is_depth ? 0 : 1,
         .pColorAttachments = is_depth ? NULL : &seed_col,
         .pDepthAttachment = is_depth ? &seed_dep : NULL,
      };
      vkCmdBeginRendering(cmd, &sri);
      vkCmdEndRendering(cmd);
      VK_CHECK(vkEndCommandBuffer(cmd));
      const VkSubmitInfo si0 = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si0, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));
      vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
   }

   VK_CHECK(vkAllocateCommandBuffers(c->dev, &cbai, &cmd));
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

   if (c->shim) {
      const VkImageMemoryBarrier2 shim_init[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = img_x.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
            .dstStageMask = is_depth
                               ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                               : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = is_depth
                                ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = is_depth
                            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = img_y.img,
            .subresourceRange = {is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                          : VK_IMAGE_ASPECT_COLOR_BIT,
                                 0, 1, 0, 1},
         },
      };
      const VkDependencyInfo dep_s = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = shim_init,
      };
      vkCmdPipelineBarrier2(cmd, &dep_s);
   }

   const VkRenderingAttachmentInfo p1_cols[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_x.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 1.0f, 1.0f}}},
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_y.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.0f, 1.0f, 0.0f, 1.0f}}},
      },
   };
   const VkRenderingAttachmentInfo p1_dep = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = img_y.view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo p1_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = 1,
      .colorAttachmentCount = is_depth ? 1 : 2,
      .pColorAttachments = p1_cols,
      .pDepthAttachment = is_depth ? &p1_dep : NULL,
   };
   vkCmdBeginRendering(cmd, &p1_ri);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                     is_depth ? c->pipe_write1_depth : c->pipe_write2);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   const VkImageMemoryBarrier2 bar1 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = is_depth
                         ? VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
                         : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = is_depth
                          ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = is_depth
                      ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                      : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = target_layout,
      .image = img_y.img,
      .subresourceRange = {is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                    : VK_IMAGE_ASPECT_COLOR_BIT,
                           0, 1, 0, 1},
   };
   const VkDependencyInfo dep1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar1,
   };
   vkCmdPipelineBarrier2(cmd, &dep1);

   const VkMemoryBarrier2 bar2 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo dep2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar2,
   };
   vkCmdPipelineBarrier2(cmd, &dep2);

   const VkRenderingAttachmentInfo p2_col = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = img_x.view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo p2_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &p2_col,
   };

   if (var == VAR_COLOR_3PASS_GENERAL) {
      /* Intermediate pass on X only with no descriptor bound; Pass 3 binds Y. */
      vkCmdBeginRendering(cmd, &p2_ri);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c->pipe_write1);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
   }

   if (var != VAR_COLOR_GENERAL_INPASS_BIND) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              c->sample_layout, 0, 1, &c->ds, 0, NULL);
   }

   vkCmdBeginRendering(cmd, &p2_ri);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c->pipe_sample);
   if (var == VAR_COLOR_GENERAL_INPASS_BIND) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              c->sample_layout, 0, 1, &c->ds, 0, NULL);
   }
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRendering(cmd);

   const VkImageMemoryBarrier2 to_src = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .image = img_x.img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep_src = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_src,
   };
   vkCmdPipelineBarrier2(cmd, &dep_src);

   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageOffset = {16, 16, 0},
      .imageExtent = {1, 1, 1},
   };
   vkCmdCopyImageToBuffer(cmd, img_x.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          c->read_buf, 1, &region);

   const VkMemoryBarrier2 to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo dep_h = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &to_host,
   };
   vkCmdPipelineBarrier2(cmd, &dep_h);

   VkResult end_r = vkEndCommandBuffer(cmd);
   bool ok = (end_r == VK_SUCCESS);
   if (!ok) {
      fprintf(stderr, "FAIL %s: vkEndCommandBuffer returned %d\n", name, end_r);
      goto cleanup;
   }

   if (!c->shim) {
      memset(c->read_ptr, 0, 16);
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(c->queue));

      const uint8_t r = c->read_ptr[0];
      const uint8_t g = c->read_ptr[1];
      const uint8_t b = c->read_ptr[2];
      const uint8_t a = c->read_ptr[3];
      if (is_depth) {
         if (abs((int)r - 64) > 4) {
            fprintf(stderr, "FAIL %s: got (%u,%u,%u,%u) expected R~64 (stale=191)\n",
                    name, r, g, b, a);
            ok = false;
         }
      } else {
         if (r > 4 || g < 250 || b > 4 || a < 250) {
            fprintf(stderr, "FAIL %s: got (%u,%u,%u,%u) expected (0,255,0,255)\n",
                    name, r, g, b, a);
            ok = false;
         }
      }
   }

   if (ok)
      printf("PASS %s\n", name);

cleanup:
   vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
   destroy_img(c->dev, img_y);
   destroy_img(c->dev, img_x);
   return ok;
}

int
main(int argc, char **argv)
{
   struct ctx c = {0};
   const char *only = NULL;
   for (int i = 1; i < argc; ++i) {
      if (strcmp(argv[i], "--shim") == 0)
         c.shim = true;
      else if (strncmp(argv[i], "--only=", 7) == 0)
         only = argv[i] + 7;
      else {
         fprintf(stderr, "Usage: hk-vulkan-pass-merge-barrier-layout [--shim] [--only=TEXT]\n");
         return 2;
      }
   }

   const VkApplicationInfo ai = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-pass-merge-barrier-layout",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &ai,
   };
   VK_CHECK(vkCreateInstance(&ici, NULL, &c.inst));

   uint32_t pd_count = 1;
   VK_CHECK(vkEnumeratePhysicalDevices(c.inst, &pd_count, &c.phys));

   uint32_t qf_count = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &qf_count, NULL);
   VkQueueFamilyProperties *qfp = calloc(qf_count, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &qf_count, qfp);
   c.qfam = UINT32_MAX;
   for (uint32_t i = 0; i < qf_count; ++i) {
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
         c.qfam = i;
         break;
      }
   }
   free(qfp);

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c.qfam,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VK_CHECK(vkCreateDevice(c.phys, &dci, NULL, &c.dev));
   vkGetDeviceQueue(c.dev, c.qfam, 0, &c.queue);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = c.qfam,
   };
   VK_CHECK(vkCreateCommandPool(c.dev, &cpci, NULL, &c.pool));

   c.vert_mod = make_module(c.dev, vert_spv, sizeof(vert_spv));
   c.write2_mod = make_module(c.dev, frag_write2_spv, sizeof(frag_write2_spv));
   c.write1_mod = make_module(c.dev, frag_write1_spv, sizeof(frag_write1_spv));
   c.sample_mod = make_module(c.dev, frag_sample_spv, sizeof(frag_sample_spv));

   const VkDescriptorSetLayoutBinding bind = {
      0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &bind,
   };
   VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &c.dsl));
   const VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &c.dp));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c.dp,
      .descriptorSetCount = 1,
      .pSetLayouts = &c.dsl,
   };
   VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &c.ds));

   const VkPipelineLayoutCreateInfo elci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &elci, NULL, &c.empty_layout));
   const VkPipelineLayoutCreateInfo slci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &c.dsl,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &slci, NULL, &c.sample_layout));

   c.pipe_write2 = make_pipe(&c, c.write2_mod, c.empty_layout, 2, VK_FORMAT_UNDEFINED);
   c.pipe_write1 = make_pipe(&c, c.write1_mod, c.empty_layout, 1, VK_FORMAT_UNDEFINED);
   c.pipe_write1_depth = make_pipe(&c, c.write1_mod, c.empty_layout, 1, VK_FORMAT_D32_SFLOAT);
   c.pipe_sample = make_pipe(&c, c.sample_mod, c.sample_layout, 1, VK_FORMAT_UNDEFINED);

   const VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
   VK_CHECK(vkCreateSampler(c.dev, &sci, NULL, &c.sampler));

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 64,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VK_CHECK(vkCreateBuffer(c.dev, &bci, NULL, &c.read_buf));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(c.dev, c.read_buf, &bmr);
   const VkMemoryAllocateInfo bai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bmr.size,
      .memoryTypeIndex = find_mem(c.phys, bmr.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VK_CHECK(vkAllocateMemory(c.dev, &bai, NULL, &c.read_mem));
   VK_CHECK(vkBindBufferMemory(c.dev, c.read_buf, c.read_mem, 0));
   VK_CHECK(vkMapMemory(c.dev, c.read_mem, 0, VK_WHOLE_SIZE, 0, (void **)&c.read_ptr));

   const struct {
      const char *name;
      enum variant var;
   } tests[] = {
      {"color_general_prebind", VAR_COLOR_GENERAL_PREBIND},
      {"color_general_inpass_bind", VAR_COLOR_GENERAL_INPASS_BIND},
      {"color_shader_ro_prebind", VAR_COLOR_SHADER_RO_PREBIND},
      {"color_3pass_general", VAR_COLOR_3PASS_GENERAL},
      {"depth_general_prebind", VAR_DEPTH_GENERAL_PREBIND},
   };

   unsigned passed = 0, total = 0;
   for (unsigned i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
      if (only && !strstr(tests[i].name, only))
         continue;
      total++;
      if (run_variant(&c, tests[i].name, tests[i].var))
         passed++;
   }

   vkUnmapMemory(c.dev, c.read_mem);
   vkDestroyBuffer(c.dev, c.read_buf, NULL);
   vkFreeMemory(c.dev, c.read_mem, NULL);
   vkDestroySampler(c.dev, c.sampler, NULL);
   vkDestroyPipeline(c.dev, c.pipe_sample, NULL);
   vkDestroyPipeline(c.dev, c.pipe_write1_depth, NULL);
   vkDestroyPipeline(c.dev, c.pipe_write1, NULL);
   vkDestroyPipeline(c.dev, c.pipe_write2, NULL);
   vkDestroyPipelineLayout(c.dev, c.sample_layout, NULL);
   vkDestroyPipelineLayout(c.dev, c.empty_layout, NULL);
   vkDestroyDescriptorPool(c.dev, c.dp, NULL);
   vkDestroyDescriptorSetLayout(c.dev, c.dsl, NULL);
   vkDestroyShaderModule(c.dev, c.sample_mod, NULL);
   vkDestroyShaderModule(c.dev, c.write1_mod, NULL);
   vkDestroyShaderModule(c.dev, c.write2_mod, NULL);
   vkDestroyShaderModule(c.dev, c.vert_mod, NULL);
   vkDestroyCommandPool(c.dev, c.pool, NULL);
   vkDestroyDevice(c.dev, NULL);
   vkDestroyInstance(c.inst, NULL);

   printf("SUMMARY: %u/%u passed\n", passed, total);
   return passed == total ? 0 : 1;
}
