/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Test layered and multiview render passes that store (or resolve) only one
 * colour attachment sitting at a non-zero tilebuffer offset across 1x/2x/4x
 * MSAA, mixed format pairs, 8-attachment layouts, and all AGX3 EOT selector
 * classes.
 *
 * Usage: hk-vulkan-layered-single-store [--shim]
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_layered_single_store_vert_layer.spv.h"
#include "hk_vulkan_layered_single_store_vert_multiview.spv.h"
#include "hk_vulkan_layered_single_store_frag.spv.h"

#define W 32u
#define H 32u

#define VK_CHECK(call)                                                         \
   do {                                                                        \
      const VkResult _r = (call);                                              \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_CHECK failed at line %d: %d\n", __LINE__, _r);    \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static uint32_t
find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "No matching memory type (bits=0x%x flags=0x%x)\n", bits, flags);
   exit(1);
}

static float
fp16_to_f32(uint16_t h)
{
   uint32_t s = (uint32_t)(h >> 15) << 31;
   uint32_t e = (h >> 10) & 0x1fu;
   uint32_t m = h & 0x3ffu;
   uint32_t u;
   if (e == 0) {
      if (m == 0) {
         u = s;
      } else {
         e = 127 - 14;
         while ((m & 0x400u) == 0) {
            m <<= 1;
            e--;
         }
         u = s | (e << 23) | ((m & 0x3ffu) << 13);
      }
   } else if (e == 31) {
      u = s | 0x7f800000u | (m << 13);
   } else {
      u = s | ((e + 112u) << 23) | (m << 13);
   }
   float f;
   memcpy(&f, &u, sizeof(f));
   return f;
}

typedef struct {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
} TestImg;

static TestImg
create_img(VkDevice dev, VkPhysicalDevice pd, VkFormat fmt,
           VkSampleCountFlagBits samples, uint32_t layers,
           VkImageUsageFlags usage)
{
   TestImg o = {0};
   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   VK_CHECK(vkCreateImage(dev, &ici, NULL, &o.img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, o.img, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex =
         find_mem(pd, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &o.mem));
   VK_CHECK(vkBindImageMemory(dev, o.img, o.mem, 0));
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = o.img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .format = fmt,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers},
   };
   VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &o.view));
   return o;
}

static void
destroy_img(VkDevice dev, TestImg *o)
{
   if (o->view)
      vkDestroyImageView(dev, o->view, NULL);
   if (o->img)
      vkDestroyImage(dev, o->img, NULL);
   if (o->mem)
      vkFreeMemory(dev, o->mem, NULL);
   memset(o, 0, sizeof(*o));
}

static int
run_shim_matrix(VkDevice dev, VkPhysicalDevice pd, VkCommandBuffer cb)
{
   static const struct {
      VkFormat fmt;
      const char *name;
   } pair_fmts[] = {
      {VK_FORMAT_R8G8B8A8_UNORM, "RGBA8"},
      {VK_FORMAT_R16G16B16A16_SFLOAT, "RGBA16F"},
      {VK_FORMAT_R16G16_SFLOAT, "RG16F"},
      {VK_FORMAT_R32_SFLOAT, "R32F"},
   };
   static const VkSampleCountFlagBits samps[] = {
      VK_SAMPLE_COUNT_1_BIT,
      VK_SAMPLE_COUNT_2_BIT,
      VK_SAMPLE_COUNT_4_BIT,
   };

   int fails = 0, total = 0;

   for (unsigned si = 0; si < 3; ++si) {
      const VkSampleCountFlagBits s = samps[si];
      TestImg imgs[4] = {0}, res_imgs[4] = {0};
      for (unsigned i = 0; i < 4; ++i) {
         imgs[i] = create_img(dev, pd, pair_fmts[i].fmt, s, 2,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
         if (s > 1) {
            res_imgs[i] =
               create_img(dev, pd, pair_fmts[i].fmt, VK_SAMPLE_COUNT_1_BIT, 2,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
         }
      }

      for (unsigned mv = 0; mv < 2; ++mv) {
         for (unsigned a = 0; a < 4; ++a) {
            for (unsigned b = 0; b < 4; ++b) {
               for (unsigned store_idx = 0; store_idx < 2; ++store_idx) {
                  total++;
                  VK_CHECK(vkResetCommandBuffer(cb, 0));
                  const VkCommandBufferBeginInfo bi = {
                     .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                  };
                  VK_CHECK(vkBeginCommandBuffer(cb, &bi));
                  const VkRenderingAttachmentInfo atts[2] = {
                     {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .imageView = imgs[a].view,
                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                        .storeOp = store_idx == 0 ? VK_ATTACHMENT_STORE_OP_STORE
                                                  : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     },
                     {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .imageView = imgs[b].view,
                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                        .storeOp = store_idx == 1 ? VK_ATTACHMENT_STORE_OP_STORE
                                                  : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     },
                  };
                  const VkRenderingInfo ri = {
                     .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                     .renderArea = {{0, 0}, {W, H}},
                     .layerCount = mv ? 1u : 2u,
                     .viewMask = mv ? 0x3u : 0u,
                     .colorAttachmentCount = 2,
                     .pColorAttachments = atts,
                  };
                  vkCmdBeginRendering(cb, &ri);
                  vkCmdEndRendering(cb);
                  const VkResult r = vkEndCommandBuffer(cb);
                  if (r != VK_SUCCESS) {
                     fails++;
                     fprintf(stderr, "FAIL %ux %s store_rt%u (%s, %s): %d\n",
                             (unsigned)s, mv ? "multiview" : "layered",
                             store_idx, pair_fmts[a].name, pair_fmts[b].name, r);
                  }
               }

               if (s > 1) {
                  for (unsigned res_idx = 0; res_idx < 2; ++res_idx) {
                     total++;
                     VK_CHECK(vkResetCommandBuffer(cb, 0));
                     const VkCommandBufferBeginInfo bi = {
                        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                     };
                     VK_CHECK(vkBeginCommandBuffer(cb, &bi));
                     const VkRenderingAttachmentInfo atts[2] = {
                        {
                           .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                           .imageView = imgs[a].view,
                           .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                           .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                           .resolveMode = res_idx == 0 ? VK_RESOLVE_MODE_AVERAGE_BIT
                                                       : VK_RESOLVE_MODE_NONE,
                           .resolveImageView = res_idx == 0 ? res_imgs[a].view
                                                            : VK_NULL_HANDLE,
                           .resolveImageLayout =
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        },
                        {
                           .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                           .imageView = imgs[b].view,
                           .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                           .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                           .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                           .resolveMode = res_idx == 1 ? VK_RESOLVE_MODE_AVERAGE_BIT
                                                       : VK_RESOLVE_MODE_NONE,
                           .resolveImageView = res_idx == 1 ? res_imgs[b].view
                                                            : VK_NULL_HANDLE,
                           .resolveImageLayout =
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        },
                     };
                     const VkRenderingInfo ri = {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                        .renderArea = {{0, 0}, {W, H}},
                        .layerCount = mv ? 1u : 2u,
                        .viewMask = mv ? 0x3u : 0u,
                        .colorAttachmentCount = 2,
                        .pColorAttachments = atts,
                     };
                     vkCmdBeginRendering(cb, &ri);
                     vkCmdEndRendering(cb);
                     const VkResult r = vkEndCommandBuffer(cb);
                     if (r != VK_SUCCESS) {
                        fails++;
                        fprintf(stderr, "FAIL %ux %s resolve_rt%u (%s, %s): %d\n",
                                (unsigned)s, mv ? "multiview" : "layered",
                                res_idx, pair_fmts[a].name, pair_fmts[b].name, r);
                     }
                  }
               }
            }
         }
      }

      for (unsigned i = 0; i < 4; ++i) {
         destroy_img(dev, &imgs[i]);
         if (s > 1)
            destroy_img(dev, &res_imgs[i]);
      }
   }

   /* 8x RGBA32F layered storing only RT k (offsets 0..112B) */
   {
      TestImg imgs[8] = {0};
      for (unsigned i = 0; i < 8; ++i) {
         imgs[i] = create_img(dev, pd, VK_FORMAT_R32G32B32A32_SFLOAT,
                              VK_SAMPLE_COUNT_1_BIT, 2,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      }
      for (unsigned k = 0; k < 8; ++k) {
         total++;
         VK_CHECK(vkResetCommandBuffer(cb, 0));
         const VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         };
         VK_CHECK(vkBeginCommandBuffer(cb, &bi));
         VkRenderingAttachmentInfo atts[8] = {0};
         for (unsigned i = 0; i < 8; ++i) {
            atts[i] = (VkRenderingAttachmentInfo){
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = imgs[i].view,
               .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = i == k ? VK_ATTACHMENT_STORE_OP_STORE
                                 : VK_ATTACHMENT_STORE_OP_DONT_CARE,
            };
         }
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {W, H}},
            .layerCount = 2,
            .colorAttachmentCount = 8,
            .pColorAttachments = atts,
         };
         vkCmdBeginRendering(cb, &ri);
         vkCmdEndRendering(cb);
         const VkResult r = vkEndCommandBuffer(cb);
         if (r != VK_SUCCESS) {
            fails++;
            fprintf(stderr, "FAIL 8xRGBA32F layered store_rt%u: %d\n", k, r);
         }
      }
      for (unsigned i = 0; i < 8; ++i)
         destroy_img(dev, &imgs[i]);
   }

   /* All 5 AGX3 EOT selector classes at non-zero offset */
   {
      static const struct {
         VkFormat fmt;
         const char *name;
      } cls[] = {
         {VK_FORMAT_R8G8B8A8_UNORM, "RGBA8_UNORM"},
         {VK_FORMAT_R8G8B8A8_SRGB, "RGBA8_SRGB"},
         {VK_FORMAT_R8G8B8A8_UINT, "RGBA8_UINT"},
         {VK_FORMAT_R16G16B16A16_SFLOAT, "RGBA16F"},
         {VK_FORMAT_R16G16B16A16_UNORM, "RGBA16_UNORM"},
         {VK_FORMAT_R32_SFLOAT, "R32F"},
         {VK_FORMAT_R32G32B32A32_SINT, "RGBA32_SINT"},
         {VK_FORMAT_B10G11R11_UFLOAT_PACK32, "R11G11B10F"},
      };
      TestImg big = create_img(dev, pd, VK_FORMAT_R32G32B32A32_SFLOAT,
                               VK_SAMPLE_COUNT_1_BIT, 2,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      for (unsigned i = 0; i < sizeof(cls) / sizeof(cls[0]); ++i) {
         TestImg im = create_img(dev, pd, cls[i].fmt, VK_SAMPLE_COUNT_1_BIT, 2,
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
         for (unsigned pos = 0; pos < 2; ++pos) {
            total++;
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            const VkCommandBufferBeginInfo bi = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            };
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            const VkRenderingAttachmentInfo atts[2] = {
               {
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = pos == 0 ? im.view : big.view,
                  .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                  .storeOp = pos == 0 ? VK_ATTACHMENT_STORE_OP_STORE
                                      : VK_ATTACHMENT_STORE_OP_DONT_CARE,
               },
               {
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = pos == 1 ? im.view : big.view,
                  .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                  .storeOp = pos == 1 ? VK_ATTACHMENT_STORE_OP_STORE
                                      : VK_ATTACHMENT_STORE_OP_DONT_CARE,
               },
            };
            const VkRenderingInfo ri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {{0, 0}, {W, H}},
               .layerCount = 2,
               .colorAttachmentCount = 2,
               .pColorAttachments = atts,
            };
            vkCmdBeginRendering(cb, &ri);
            vkCmdEndRendering(cb);
            const VkResult r = vkEndCommandBuffer(cb);
            if (r != VK_SUCCESS) {
               fails++;
               fprintf(stderr, "FAIL selector %s pos=%u: %d\n", cls[i].name,
                       pos, r);
            }
         }
         destroy_img(dev, &im);
      }
      destroy_img(dev, &big);
   }

   printf("SHIM MATRIX: %d/%d PASS (%d fail)\n", total - fails, total, fails);
   return fails;
}

static int
run_live_case(VkDevice dev, VkPhysicalDevice pd, VkQueue q, VkCommandBuffer cb,
              VkShaderModule vs, VkShaderModule fs, const char *label,
              VkFormat fmt0, VkFormat fmt1, VkSampleCountFlagBits samples,
              unsigned target_idx, bool resolve_only, bool use_multiview)
{
   TestImg rt0 = create_img(
      dev, pd, fmt0, samples, 2,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   TestImg rt1 = create_img(
      dev, pd, fmt1, samples, 2,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   const VkFormat dst_fmt = target_idx == 0 ? fmt0 : fmt1;
   TestImg res = {0};
   if (samples > 1) {
      res = create_img(dev, pd, dst_fmt, VK_SAMPLE_COUNT_1_BIT, 2,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   }

   VkBuffer buf;
   VkDeviceMemory bmem;
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = W * H * 2u * 16u,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
   VkMemoryRequirements breq;
   vkGetBufferMemoryRequirements(dev, buf, &breq);
   const VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breq.size,
      .memoryTypeIndex = find_mem(pd, breq.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VK_CHECK(vkAllocateMemory(dev, &bmai, NULL, &bmem));
   VK_CHECK(vkBindBufferMemory(dev, buf, bmem, 0));

   VkPipelineLayout layout;
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

   const VkFormat fmts[2] = {fmt0, fmt1};
   const VkPipelineRenderingCreateInfo prci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = use_multiview ? 0x3u : 0u,
      .colorAttachmentCount = 2,
      .pColorAttachmentFormats = fmts,
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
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
   const VkViewport vp = {0, 0, (float)W, (float)H, 0, 1};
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
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   const VkPipelineColorBlendAttachmentState cba[2] = {
      {.colorWriteMask = 0xf},
      {.colorWriteMask = 0xf},
   };
   const VkPipelineColorBlendStateCreateInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = cba,
   };
   const VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &prci,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cbs,
      .layout = layout,
   };
   VkPipeline pipe;
   VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   VK_CHECK(vkResetCommandBuffer(cb, 0));
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK_CHECK(vkBeginCommandBuffer(cb, &bi));

   VkImageMemoryBarrier barriers[3];
   uint32_t nb = 0;
   const VkImage imgs_tr[3] = {rt0.img, rt1.img, res.img};
   for (unsigned i = 0; i < (samples > 1 ? 3u : 2u); ++i) {
      barriers[nb++] = (VkImageMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .image = imgs_tr[i],
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      };
   }
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                        NULL, 0, NULL, nb, barriers);

   const VkRenderingAttachmentInfo atts[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .clearValue.color.float32 = {0.9f, 0.1f, 0.2f, 1.0f},
         .storeOp = (target_idx == 0 && !resolve_only)
                       ? VK_ATTACHMENT_STORE_OP_STORE
                       : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .resolveMode = (target_idx == 0 && resolve_only)
                           ? VK_RESOLVE_MODE_AVERAGE_BIT
                           : VK_RESOLVE_MODE_NONE,
         .resolveImageView =
            (target_idx == 0 && resolve_only) ? res.view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt1.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .clearValue.color.float32 = {0.1f, 0.8f, 0.3f, 1.0f},
         .storeOp = (target_idx == 1 && !resolve_only)
                       ? VK_ATTACHMENT_STORE_OP_STORE
                       : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .resolveMode = (target_idx == 1 && resolve_only)
                           ? VK_RESOLVE_MODE_AVERAGE_BIT
                           : VK_RESOLVE_MODE_NONE,
         .resolveImageView =
            (target_idx == 1 && resolve_only) ? res.view : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = use_multiview ? 1u : 2u,
      .viewMask = use_multiview ? 0x3u : 0u,
      .colorAttachmentCount = 2,
      .pColorAttachments = atts,
   };
   vkCmdBeginRendering(cb, &ri);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdDraw(cb, 3, use_multiview ? 1u : 2u, 0, 0);
   vkCmdEndRendering(cb);

   VkImage read_img = target_idx == 0 ? rt0.img : rt1.img;
   if (samples > 1 && !resolve_only) {
      const VkImageMemoryBarrier rb[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .image = read_img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image = res.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         },
      };
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                           2, rb);
      const VkImageResolve reg = {
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .extent = {W, H, 1},
      };
      vkCmdResolveImage(cb, read_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        res.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
      const VkImageMemoryBarrier rb2 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .image = res.img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      };
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                           1, &rb2);
      read_img = res.img;
   } else {
      if (resolve_only)
         read_img = res.img;
      const VkImageMemoryBarrier tb = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .image = read_img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      };
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                           1, &tb);
   }

   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
      .imageExtent = {W, H, 1},
   };
   vkCmdCopyImageToBuffer(cb, read_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          buf, 1, &copy);

   int failed = 0;
   const VkResult r = vkEndCommandBuffer(cb);
   if (r != VK_SUCCESS) {
      fprintf(stderr, "FAIL %-42s: vkEndCommandBuffer=%d\n", label, r);
      failed = 1;
      goto cleanup;
   }

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
   VK_CHECK(vkQueueWaitIdle(q));

   void *ptr = NULL;
   VK_CHECK(vkMapMemory(dev, bmem, 0, VK_WHOLE_SIZE, 0, &ptr));
   static const float exp_rt[2][2][4] = {
      {{0.25f, 0.50f, 0.75f, 1.0f}, {0.75f, 0.25f, 0.50f, 1.0f}},
      {{0.50f, 0.75f, 0.25f, 1.0f}, {0.25f, 0.75f, 0.50f, 1.0f}},
   };
   unsigned bad = 0;
   float sample[2][4] = {{0}};
   for (unsigned layer = 0; layer < 2; ++layer) {
      for (unsigned p = 0; p < W * H; ++p) {
         float got[4] = {0, 0, 0, 1};
         unsigned nch = 4;
         if (dst_fmt == VK_FORMAT_R8G8B8A8_UNORM) {
            const uint8_t *px = (const uint8_t *)ptr + (layer * W * H + p) * 4u;
            for (unsigned c = 0; c < 4; ++c)
               got[c] = px[c] / 255.0f;
         } else if (dst_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            const uint16_t *px = (const uint16_t *)ptr + (layer * W * H + p) * 4u;
            for (unsigned c = 0; c < 4; ++c)
               got[c] = fp16_to_f32(px[c]);
         } else if (dst_fmt == VK_FORMAT_R16G16_SFLOAT) {
            const uint16_t *px = (const uint16_t *)ptr + (layer * W * H + p) * 2u;
            got[0] = fp16_to_f32(px[0]);
            got[1] = fp16_to_f32(px[1]);
            nch = 2;
         } else if (dst_fmt == VK_FORMAT_R32_SFLOAT) {
            const float *px = (const float *)ptr + (layer * W * H + p);
            got[0] = px[0];
            nch = 1;
         }
         if (p == 0)
            memcpy(sample[layer], got, sizeof(got));
         for (unsigned c = 0; c < nch; ++c) {
            if (fabsf(got[c] - exp_rt[target_idx][layer][c]) > 0.02f) {
               bad++;
               break;
            }
         }
      }
   }
   vkUnmapMemory(dev, bmem);
   if (bad == 0) {
      printf("PASS %-42s (%u/%u px, L0=[%.2f,%.2f,%.2f] L1=[%.2f,%.2f,%.2f])\n",
             label, W * H * 2u, W * H * 2u, sample[0][0], sample[0][1],
             sample[0][2], sample[1][0], sample[1][1], sample[1][2]);
   } else {
      fprintf(stderr, "FAIL %-42s (%u/%u bad, L0=[%.2f,%.2f,%.2f] L1=[%.2f,%.2f,%.2f])\n",
              label, bad, W * H * 2u, sample[0][0], sample[0][1], sample[0][2],
              sample[1][0], sample[1][1], sample[1][2]);
      failed = 1;
   }

cleanup:
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, bmem, NULL);
   destroy_img(dev, &rt0);
   destroy_img(dev, &rt1);
   destroy_img(dev, &res);
   return failed;
}

int
main(int argc, char **argv)
{
   bool shim = false;
   for (int i = 1; i < argc; ++i) {
      if (strcmp(argv[i], "--shim") == 0)
         shim = true;
   }

   const VkApplicationInfo ai = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &ai,
   };
   VkInstance inst;
   VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

   uint32_t n = 1;
   VkPhysicalDevice pd;
   VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, &pd));
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("GPU: %s (%s)\n", props.deviceName, shim ? "shim" : "live");

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &qprio,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .shaderOutputLayer = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .multiview = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VkDevice dev;
   VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue q;
   vkGetDeviceQueue(dev, 0, 0, &q);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VkCommandPool pool;
   VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

   int fails = run_shim_matrix(dev, pd, cb);

   if (!shim) {
      VkShaderModule vs_layer, vs_mv, fs;
      VK_CHECK(vkCreateShaderModule(
         dev,
         &(VkShaderModuleCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(vert_layer_spv),
            .pCode = vert_layer_spv,
         },
         NULL, &vs_layer));
      VK_CHECK(vkCreateShaderModule(
         dev,
         &(VkShaderModuleCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(vert_multiview_spv),
            .pCode = vert_multiview_spv,
         },
         NULL, &vs_mv));
      VK_CHECK(vkCreateShaderModule(
         dev,
         &(VkShaderModuleCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(frag_spv),
            .pCode = frag_spv,
         },
         NULL, &fs));

      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, RGBA16F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, RGBA16F) resolve RT0",
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, true, false);
      fails += run_live_case(dev, pd, q, cb, vs_mv, fs,
                             "4x multiview (RGBA8, RGBA16F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, true);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "2x layered (RGBA8, RGBA16F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_SAMPLE_COUNT_2_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, RG16F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, R32F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA16F, R32F) store RT0",
                             VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RG16F, R32F) store RT0",
                             VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_SFLOAT,
                             VK_SAMPLE_COUNT_4_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "1x layered (RGBA8, RGBA8) store RT1",
                             VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_1_BIT, 1, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "1x layered (RGBA8, RGBA16F) store RT0",
                             VK_FORMAT_R8G8B8A8_UNORM,
                             VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_SAMPLE_COUNT_1_BIT, 0, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, RGBA8) store RT1",
                             VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_4_BIT, 1, false, false);
      fails += run_live_case(dev, pd, q, cb, vs_layer, fs,
                             "4x layered (RGBA8, RGBA8) resolve RT1",
                             VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_SAMPLE_COUNT_4_BIT, 1, true, false);

      vkDestroyShaderModule(dev, vs_layer, NULL);
      vkDestroyShaderModule(dev, vs_mv, NULL);
      vkDestroyShaderModule(dev, fs, NULL);
   }

   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return fails ? 1 : 0;
}
