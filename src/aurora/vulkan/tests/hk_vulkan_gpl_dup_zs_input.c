/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression test for aurora-silicon/mesa#4020:
 * A fragment shader compiled in a graphics pipeline library (linked without
 * LTO) that reads input attachment 0 while the render pass subpass lists its
 * depth/stencil attachment twice in pInputAttachments (e.g. indices 0 and 1,
 * or 0 and 8) must still select the late-Z/S feedback-loop twin so the read
 * returns pre-draw depth/stencil rather than the draw's own write.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_gpl_dup_zs_input_vert.spv.h"
#include "hk_vulkan_gpl_dup_zs_input_frag_depth.spv.h"
#include "hk_vulkan_gpl_dup_zs_input_frag_stencil.spv.h"

#define VK_CHECK(x)                                                            \
   do {                                                                        \
      VkResult _r = (x);                                                       \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_CHECK failed at line %d: %d (%s)\n", __LINE__,    \
                 _r, #x);                                                      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define W 64
#define H 64

static uint32_t
find_mem(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & props) == props)
         return i;
   }
   fprintf(stderr, "no matching memory type\n");
   exit(1);
}

static VkShaderModule
make_mod(VkDevice dev, const uint32_t *code, size_t bytes)
{
   VkShaderModule m;
   VK_CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = bytes,
         .pCode = code,
      },
      NULL, &m));
   return m;
}

static bool
run_case(VkPhysicalDevice phys, VkDevice dev, VkQueue q, VkCommandPool pool,
         VkShaderModule vs, VkShaderModule fs, const char *name,
         bool stencil_mode, bool shim, uint32_t input_count,
         const uint32_t *input_atts)
{
   const VkFormat color_fmt =
      stencil_mode ? VK_FORMAT_R32_UINT : VK_FORMAT_R32_SFLOAT;
   const VkFormat ds_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;

   VkImage color_img, ds_img;
   VK_CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = color_fmt,
         .extent = {W, H, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      },
      NULL, &color_img));
   VK_CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = ds_fmt,
         .extent = {W, H, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      },
      NULL, &ds_img));

   VkMemoryRequirements mr_c, mr_d;
   vkGetImageMemoryRequirements(dev, color_img, &mr_c);
   vkGetImageMemoryRequirements(dev, ds_img, &mr_d);
   VkDeviceMemory mem_c, mem_d;
   VK_CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr_c.size,
         .memoryTypeIndex =
            find_mem(phys, mr_c.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
      },
      NULL, &mem_c));
   VK_CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr_d.size,
         .memoryTypeIndex =
            find_mem(phys, mr_d.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
      },
      NULL, &mem_d));
   VK_CHECK(vkBindImageMemory(dev, color_img, mem_c, 0));
   VK_CHECK(vkBindImageMemory(dev, ds_img, mem_d, 0));

   VkImageView color_view, ds_fb_view, ds_input_view;
   VK_CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = color_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = color_fmt,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, &color_view));
   VK_CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ds_fmt,
         .subresourceRange =
            {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1},
      },
      NULL, &ds_fb_view));
   VK_CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ds_fmt,
         .subresourceRange = {stencil_mode ? VK_IMAGE_ASPECT_STENCIL_BIT
                                           : VK_IMAGE_ASPECT_DEPTH_BIT,
                              0, 1, 0, 1},
      },
      NULL, &ds_input_view));

   VkAttachmentDescription atts[2] = {
      {
         .format = color_fmt,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      },
      {
         .format = ds_fmt,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      },
   };
   VkAttachmentReference in_refs[16];
   for (uint32_t i = 0; i < input_count; i++) {
      in_refs[i] = (VkAttachmentReference){
         .attachment = input_atts[i],
         .layout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }
   VkAttachmentReference color_ref = {.attachment = 0,
                                      .layout = VK_IMAGE_LAYOUT_GENERAL};
   VkAttachmentReference ds_ref = {.attachment = 1,
                                   .layout = VK_IMAGE_LAYOUT_GENERAL};
   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = input_count,
      .pInputAttachments = in_refs,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_ref,
      .pDepthStencilAttachment = &ds_ref,
   };
   VkSubpassDependency self_dep = {
      .srcSubpass = 0,
      .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
   };
   VkRenderPass rp;
   VK_CHECK(vkCreateRenderPass(
      dev,
      &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2,
         .pAttachments = atts,
         .subpassCount = 1,
         .pSubpasses = &subpass,
         .dependencyCount = 1,
         .pDependencies = &self_dep,
      },
      NULL, &rp));

   VkImageView fb_views[2] = {color_view, ds_fb_view};
   VkFramebuffer fb;
   VK_CHECK(vkCreateFramebuffer(
      dev,
      &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp,
         .attachmentCount = 2,
         .pAttachments = fb_views,
         .width = W,
         .height = H,
         .layers = 1,
      },
      NULL, &fb));

   VkDescriptorSetLayout dsl;
   VK_CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            },
      },
      NULL, &dsl));
   VkPipelineLayout pl;
   VK_CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &pl));

   /* 4 GPL libraries linked WITHOUT LTO. */
   VkPipeline lib_vi, lib_pre, lib_fs, lib_fo, pipe;
   VK_CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkGraphicsPipelineLibraryCreateInfoEXT){
               .sType =
                  VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags =
                  VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
            },
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
      },
      NULL, &lib_vi));

   VkViewport vp = {0, 0, W, H, 0.0f, 1.0f};
   VkRect2D sc = {{0, 0}, {W, H}};
   VK_CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkGraphicsPipelineLibraryCreateInfoEXT){
               .sType =
                  VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags =
                  VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
            },
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .stageCount = 1,
         .pStages =
            &(VkPipelineShaderStageCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_VERTEX_BIT,
               .module = vs,
               .pName = "main",
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports = &vp,
               .scissorCount = 1,
               .pScissors = &sc,
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1.0f,
            },
         .layout = pl,
         .renderPass = rp,
         .subpass = 0,
      },
      NULL, &lib_pre));

   VkStencilOpState sop = {
      .failOp = VK_STENCIL_OP_KEEP,
      .passOp = stencil_mode ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 0xaa,
   };
   VK_CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkGraphicsPipelineLibraryCreateInfoEXT){
               .sType =
                  VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
            },
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .stageCount = 1,
         .pStages =
            &(VkPipelineShaderStageCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
               .module = fs,
               .pName = "main",
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = !stencil_mode,
               .depthWriteEnable = !stencil_mode,
               .depthCompareOp = VK_COMPARE_OP_LESS,
               .stencilTestEnable = stencil_mode,
               .front = sop,
               .back = sop,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
         .layout = pl,
         .renderPass = rp,
         .subpass = 0,
      },
      NULL, &lib_fs));

   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VK_CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkGraphicsPipelineLibraryCreateInfoEXT){
               .sType =
                  VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags =
                  VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
            },
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments = &cba,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
         .renderPass = rp,
         .subpass = 0,
      },
      NULL, &lib_fo));

   VkPipeline libs[4] = {lib_vi, lib_pre, lib_fs, lib_fo};
   VK_CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineLibraryCreateInfoKHR){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
               .libraryCount = 4,
               .pLibraries = libs,
            },
         .layout = pl,
         .renderPass = rp,
         .subpass = 0,
      },
      NULL, &pipe));

   VkDescriptorPool dpool;
   VK_CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1},
      },
      NULL, &dpool));
   VkDescriptorSet dset;
   VK_CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &dset));
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
         .pImageInfo =
            &(VkDescriptorImageInfo){
               .imageView = ds_input_view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            },
      },
      0, NULL);

   VkBuffer rb_color, rb_ds;
   const VkDeviceSize sz_color = W * H * 4;
   const VkDeviceSize sz_ds = W * H * (stencil_mode ? 1 : 4);
   VK_CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sz_color,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      },
      NULL, &rb_color));
   VK_CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sz_ds,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      },
      NULL, &rb_ds));
   VkMemoryRequirements mr_bc, mr_bd;
   vkGetBufferMemoryRequirements(dev, rb_color, &mr_bc);
   vkGetBufferMemoryRequirements(dev, rb_ds, &mr_bd);
   VkDeviceMemory mem_bc, mem_bd;
   VK_CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr_bc.size,
         .memoryTypeIndex =
            find_mem(phys, mr_bc.memoryTypeBits,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
      },
      NULL, &mem_bc));
   VK_CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr_bd.size,
         .memoryTypeIndex =
            find_mem(phys, mr_bd.memoryTypeBits,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
      },
      NULL, &mem_bd));
   VK_CHECK(vkBindBufferMemory(dev, rb_color, mem_bc, 0));
   VK_CHECK(vkBindBufferMemory(dev, rb_ds, mem_bd, 0));

   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cmd));
   VK_CHECK(vkBeginCommandBuffer(
      cmd,
      &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      }));
   VkClearValue clears[2] = {
      {.color = {.uint32 = {0, 0, 0, 0}}},
      {.depthStencil = {.depth = 1.0f, .stencil = 0x55}},
   };
   vkCmdBeginRenderPass(
      cmd,
      &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp,
         .framebuffer = fb,
         .renderArea = {{0, 0}, {W, H}},
         .clearValueCount = 2,
         .pClearValues = clears,
      },
      VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                           &dset, 0, NULL);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);

   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1,
      &(VkMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      },
      0, NULL, 0, NULL);

   vkCmdCopyImageToBuffer(
      cmd, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_color, 1,
      &(VkBufferImageCopy){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {W, H, 1},
      });
   vkCmdCopyImageToBuffer(
      cmd, ds_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_ds, 1,
      &(VkBufferImageCopy){
         .imageSubresource = {stencil_mode ? VK_IMAGE_ASPECT_STENCIL_BIT
                                           : VK_IMAGE_ASPECT_DEPTH_BIT,
                              0, 0, 1},
         .imageExtent = {W, H, 1},
      });
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (!shim) {
      VK_CHECK(vkQueueSubmit(
         q, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
         },
         VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(q));

      void *pc, *pd;
      VK_CHECK(vkMapMemory(dev, mem_bc, 0, sz_color, 0, &pc));
      VK_CHECK(vkMapMemory(dev, mem_bd, 0, sz_ds, 0, &pd));
      if (!stencil_mode) {
         float got_c = ((float *)pc)[0];
         float got_d = ((float *)pd)[0];
         ok = fabsf(got_c - 1.0f) < 1e-4f && fabsf(got_d - 0.5f) < 1e-4f;
         printf("%s %s: color=%.3f (exp 1.000), depth=%.3f (exp 0.500)\n",
                ok ? "PASS" : "FAIL", name, got_c, got_d);
      } else {
         uint32_t got_c = ((uint32_t *)pc)[0];
         uint8_t got_s = ((uint8_t *)pd)[0];
         ok = got_c == 0x55 && got_s == 0xaa;
         printf("%s %s: color=0x%x (exp 0x55), stencil=0x%x (exp 0xaa)\n",
                ok ? "PASS" : "FAIL", name, got_c, got_s);
      }
      vkUnmapMemory(dev, mem_bc);
      vkUnmapMemory(dev, mem_bd);
   }

   vkFreeCommandBuffers(dev, pool, 1, &cmd);
   vkDestroyBuffer(dev, rb_color, NULL);
   vkDestroyBuffer(dev, rb_ds, NULL);
   vkFreeMemory(dev, mem_bc, NULL);
   vkFreeMemory(dev, mem_bd, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipeline(dev, lib_vi, NULL);
   vkDestroyPipeline(dev, lib_pre, NULL);
   vkDestroyPipeline(dev, lib_fs, NULL);
   vkDestroyPipeline(dev, lib_fo, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyFramebuffer(dev, fb, NULL);
   vkDestroyRenderPass(dev, rp, NULL);
   vkDestroyImageView(dev, color_view, NULL);
   vkDestroyImageView(dev, ds_fb_view, NULL);
   vkDestroyImageView(dev, ds_input_view, NULL);
   vkDestroyImage(dev, color_img, NULL);
   vkDestroyImage(dev, ds_img, NULL);
   vkFreeMemory(dev, mem_c, NULL);
   vkFreeMemory(dev, mem_d, NULL);
   return ok;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   VkInstance inst;
   VK_CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .pApplicationName = "hk-vulkan-gpl-dup-zs-input",
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice phys;
   VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, &phys));
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(phys, &props);
   printf("GPU: %s\n", props.deviceName);

   const char *exts[] = {
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .graphicsPipelineLibrary = VK_TRUE,
   };
   float prio = 1.0f;
   VkDevice dev;
   VK_CHECK(vkCreateDevice(
      phys,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &gpl_feat,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = 0,
               .queueCount = 1,
               .pQueuePriorities = &prio,
            },
         .enabledExtensionCount = 2,
         .ppEnabledExtensionNames = exts,
      },
      NULL, &dev));
   VkQueue q;
   vkGetDeviceQueue(dev, 0, 0, &q);
   VkCommandPool pool;
   VK_CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = 0,
      },
      NULL, &pool));

   VkShaderModule vs = make_mod(dev, vert_spv, sizeof(vert_spv));
   VkShaderModule fs_d = make_mod(dev, frag_depth_spv, sizeof(frag_depth_spv));
   VkShaderModule fs_s =
      make_mod(dev, frag_stencil_spv, sizeof(frag_stencil_spv));

   const uint32_t single_ds[] = {1};
   const uint32_t dup_ds[] = {1, 1};
   const uint32_t dup9_ds[] = {1, 0, 0, 0, 0, 0, 0, 0, 1};
   int pass = 0, total = 0;
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_d, "depth_single_control", false,
                    shim, 1, single_ds);
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_d, "depth_dup_0_1", false, shim,
                    2, dup_ds);
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_d, "depth_dup_0_8", false, shim,
                    9, dup9_ds);
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_s, "stencil_single_control",
                    true, shim, 1, single_ds);
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_s, "stencil_dup_0_1", true, shim,
                    2, dup_ds);
   total++;
   pass += run_case(phys, dev, q, pool, vs, fs_s, "stencil_dup_0_8", true, shim,
                    9, dup9_ds);
   printf("SUMMARY: %d/%d passed\n", pass, total);

   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs_d, NULL);
   vkDestroyShaderModule(dev, fs_s, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return pass == total ? 0 : 1;
}
