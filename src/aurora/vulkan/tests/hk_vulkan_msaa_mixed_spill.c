/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Test 2x and 4x MSAA render passes whose colour attachments mix narrow
 * formats (RGBA8 / RGBA16F) with RGBA32F so that attachments spill while
 * the resident tile sample size is 40 bytes (must pad to 48 bytes on G18G).
 *
 * Usage: hk-vulkan-msaa-mixed-spill [--shim] [--only=TEXT]
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_msaa_mixed_spill_vert.spv.h"
#include "hk_vulkan_msaa_mixed_spill_frag.spv.h"
#include "hk_vulkan_msaa_mixed_spill_comp_read.spv.h"

#define W       64u
#define H       64u
#define MAX_RTS 8u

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
           VkSampleCountFlagBits samples)
{
   struct img_res r = {0};
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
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
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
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

static void
expected_color(unsigned rt, float scale, float out[4])
{
   static const float base[MAX_RTS][4] = {
      {0.125f, 0.250f, 0.375f, 0.500f},
      {0.250f, 0.375f, 0.500f, 0.625f},
      {0.375f, 0.500f, 0.625f, 0.750f},
      {0.500f, 0.625f, 0.750f, 0.875f},
      {0.625f, 0.750f, 0.875f, 1.000f},
      {0.750f, 0.875f, 0.125f, 0.250f},
      {0.875f, 0.125f, 0.250f, 0.375f},
      {0.500f, 0.250f, 0.750f, 0.125f},
   };
   for (unsigned c = 0; c < 4; ++c)
      out[c] = base[rt][c] * scale;
}

struct ctx {
   VkInstance inst;
   VkPhysicalDevice phys;
   VkDevice dev;
   VkQueue queue;
   uint32_t qfam;
   VkCommandPool pool;
   VkShaderModule vert_mod;
   VkShaderModule frag_mod;
   VkShaderModule comp_mod;
   VkPipelineLayout gfx_layout;
   VkDescriptorSetLayout comp_dsl;
   VkDescriptorPool comp_dp;
   VkDescriptorSet comp_ds;
   VkPipelineLayout comp_layout;
   VkPipeline comp_pipe;
   VkSampler sampler;
   VkBuffer read_buf;
   VkDeviceMemory read_mem;
   float *read_ptr;
   bool shim;
};

struct case_spec {
   const char *name;
   VkSampleCountFlagBits samples;
   unsigned count;
   VkFormat formats[MAX_RTS];
   VkAttachmentLoadOp load_op;
   bool draw;
};

static VkPipeline
make_gfx_pipeline(struct ctx *c, const struct case_spec *s)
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
         .module = c->frag_mod,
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
      .rasterizationSamples = s->samples,
   };
   VkPipelineColorBlendAttachmentState cba[MAX_RTS] = {0};
   for (unsigned i = 0; i < s->count; ++i)
      cba[i].colorWriteMask = 0xFu;
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = s->count,
      .pAttachments = cba,
   };
   const VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = s->count,
      .pColorAttachmentFormats = s->formats,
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
      .pColorBlendState = &cb,
      .layout = c->gfx_layout,
   };
   VkPipeline pipe;
   VK_CHECK(vkCreateGraphicsPipelines(c->dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));
   return pipe;
}

static bool
run_case(struct ctx *c, const struct case_spec *s)
{
   struct img_res imgs[MAX_RTS] = {0};
   for (unsigned i = 0; i < s->count; ++i)
      imgs[i] = create_img(c->dev, c->phys, s->formats[i], s->samples);

   VkPipeline pipe = make_gfx_pipeline(c, s);

   VkCommandBuffer cmd;
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_CHECK(vkAllocateCommandBuffers(c->dev, &cbai, &cmd));

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

   VkImageMemoryBarrier2 to_att[MAX_RTS];
   for (unsigned i = 0; i < s->count; ++i) {
      to_att[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .image = imgs[i].img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
   }
   const VkDependencyInfo dep_init = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = s->count,
      .pImageMemoryBarriers = to_att,
   };
   vkCmdPipelineBarrier2(cmd, &dep_init);

   /* For LOAD tests, first seed every attachment with a known single-attachment
    * clear pass so the pass under test loads real non-zero values. */
   if (s->load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
      for (unsigned i = 0; i < s->count; ++i) {
         float seed[4];
         expected_color(i, 0.5f, seed);
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = imgs[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.color = {.float32 = {seed[0], seed[1], seed[2], seed[3]}}},
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {W, H}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         vkCmdBeginRendering(cmd, &ri);
         vkCmdEndRendering(cmd);
      }

      VkImageMemoryBarrier2 seed_bar[MAX_RTS];
      for (unsigned i = 0; i < s->count; ++i) {
         seed_bar[i] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = imgs[i].img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
      }
      const VkDependencyInfo dep_seed = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = s->count,
         .pImageMemoryBarriers = seed_bar,
      };
      vkCmdPipelineBarrier2(cmd, &dep_seed);
   }

   /* Pass under test. */
   VkRenderingAttachmentInfo atts[MAX_RTS];
   for (unsigned i = 0; i < s->count; ++i) {
      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = imgs[i].view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = s->load_op,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
   }
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}},
      .layerCount = 1,
      .colorAttachmentCount = s->count,
      .pColorAttachments = atts,
   };
   vkCmdBeginRendering(cmd, &ri);
   if (s->draw) {
      const float scale = 1.0f;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdPushConstants(cmd, c->gfx_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, sizeof(scale), &scale);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);

   VkResult end_r = vkEndCommandBuffer(cmd);
   bool ok = (end_r == VK_SUCCESS);
   if (!ok) {
      fprintf(stderr, "FAIL %s: vkEndCommandBuffer returned %d\n", s->name, end_r);
      goto cleanup;
   }

   if (!c->shim) {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VkResult sub_r = vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
      if (sub_r != VK_SUCCESS) {
         fprintf(stderr, "FAIL %s: vkQueueSubmit returned %d\n", s->name, sub_r);
         ok = false;
         goto cleanup;
      }
      VK_CHECK(vkQueueWaitIdle(c->queue));
      const float exp_scale = s->draw ? 1.0f : 0.5f;
      for (unsigned i = 0; i < s->count; ++i) {
         const VkDescriptorImageInfo dii = {
            .sampler = c->sampler,
            .imageView = imgs[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         };
         const VkDescriptorBufferInfo dbi = {
            .buffer = c->read_buf,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
         };
         const VkWriteDescriptorSet writes[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = c->comp_ds,
               .dstBinding = 0,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .pImageInfo = &dii,
            },
            {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = c->comp_ds,
               .dstBinding = 1,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .pBufferInfo = &dbi,
            },
         };
         vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

         VkCommandBuffer rcmd;
         VK_CHECK(vkAllocateCommandBuffers(c->dev, &cbai, &rcmd));
         VK_CHECK(vkBeginCommandBuffer(rcmd, &bi));

         const VkImageMemoryBarrier2 to_ro = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = imgs[i].img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo dep_ro = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &to_ro,
         };
         vkCmdPipelineBarrier2(rcmd, &dep_ro);
         vkCmdBindPipeline(rcmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->comp_pipe);
         vkCmdBindDescriptorSets(rcmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 c->comp_layout, 0, 1, &c->comp_ds, 0, NULL);
         const int32_t rpc[3] = {17, 23, (int32_t)s->samples};
         vkCmdPushConstants(rcmd, c->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(rpc), rpc);
         vkCmdDispatch(rcmd, 1, 1, 1);

         const VkMemoryBarrier2 to_host = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
         };
         const VkDependencyInfo dep_host = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &to_host,
         };
         vkCmdPipelineBarrier2(rcmd, &dep_host);
         VK_CHECK(vkEndCommandBuffer(rcmd));

         memset(c->read_ptr, 0, 16 * sizeof(float));
         const VkSubmitInfo rsi = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &rcmd,
         };
         VK_CHECK(vkQueueSubmit(c->queue, 1, &rsi, VK_NULL_HANDLE));
         VK_CHECK(vkQueueWaitIdle(c->queue));
         vkFreeCommandBuffers(c->dev, c->pool, 1, &rcmd);

         float exp[4];
         expected_color(i, exp_scale, exp);
         const float tol = s->formats[i] == VK_FORMAT_R8G8B8A8_UNORM ? 0.01f : 0.002f;
         for (unsigned smp = 0; smp < (unsigned)s->samples; ++smp) {
            const float *got = c->read_ptr + smp * 4;
            for (unsigned ch = 0; ch < 4; ++ch) {
               if (fabsf(got[ch] - exp[ch]) > tol) {
                  fprintf(stderr,
                          "FAIL %s: rt%u sample %u ch%u got %.4f expected %.4f\n",
                          s->name, i, smp, ch, got[ch], exp[ch]);
                  ok = false;
               }
            }
         }
      }
   }

   if (ok)
      printf("PASS %s\n", s->name);

cleanup:
   vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
   vkDestroyPipeline(c->dev, pipe, NULL);
   for (unsigned i = 0; i < s->count; ++i)
      destroy_img(c->dev, imgs[i]);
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
         fprintf(stderr, "Usage: hk-vulkan-msaa-mixed-spill [--shim] [--only=TEXT]\n");
         return 2;
      }
   }

   const VkApplicationInfo ai = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-msaa-mixed-spill",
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
      if ((qfp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
          (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
         c.qfam = i;
         break;
      }
   }
   free(qfp);
   if (c.qfam == UINT32_MAX) {
      fprintf(stderr, "no graphics+compute queue family\n");
      return 1;
   }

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
   c.frag_mod = make_module(c.dev, frag_spv, sizeof(frag_spv));
   c.comp_mod = make_module(c.dev, comp_read_spv, sizeof(comp_read_spv));

   const VkPushConstantRange gfx_pcr = {
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = sizeof(float),
   };
   const VkPipelineLayoutCreateInfo glci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &gfx_pcr,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &glci, NULL, &c.gfx_layout));

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
   };
   VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dslci, NULL, &c.comp_dsl));

   const VkDescriptorPoolSize dps[2] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = dps,
   };
   VK_CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &c.comp_dp));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c.comp_dp,
      .descriptorSetCount = 1,
      .pSetLayouts = &c.comp_dsl,
   };
   VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &c.comp_ds));

   const VkPushConstantRange comp_pcr = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = 3 * sizeof(int32_t),
   };
   const VkPipelineLayoutCreateInfo clci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &c.comp_dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &comp_pcr,
   };
   VK_CHECK(vkCreatePipelineLayout(c.dev, &clci, NULL, &c.comp_layout));
   const VkComputePipelineCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = c.comp_mod,
         .pName = "main",
      },
      .layout = c.comp_layout,
   };
   VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &c.comp_pipe));

   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VK_CHECK(vkCreateSampler(c.dev, &sci, NULL, &c.sampler));

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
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

#define F32 VK_FORMAT_R32G32B32A32_SFLOAT
#define F16 VK_FORMAT_R16G16B16A16_SFLOAT
#define U8  VK_FORMAT_R8G8B8A8_UNORM

   const struct case_spec cases[] = {
      /* Exact #4028 reproducer: 4x RGBA32F + RGBA8, LOAD/STORE, no draw */
      {"2x_4xF32_U8_load_empty", VK_SAMPLE_COUNT_2_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_LOAD, false},
      {"4x_4xF32_U8_load_empty", VK_SAMPLE_COUNT_4_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_LOAD, false},
      /* Same layout with CLEAR + draw + full readback of all 5 colours */
      {"2x_4xF32_U8_clear_draw", VK_SAMPLE_COUNT_2_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"4x_4xF32_U8_clear_draw", VK_SAMPLE_COUNT_4_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      /* Same layout with LOAD + draw + full readback */
      {"2x_4xF32_U8_load_draw", VK_SAMPLE_COUNT_2_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_LOAD, true},
      {"4x_4xF32_U8_load_draw", VK_SAMPLE_COUNT_4_BIT, 5, {F32, F32, F32, F32, U8}, VK_ATTACHMENT_LOAD_OP_LOAD, true},
      /* RGBA8 + 7x RGBA32F (all 8 colour slots) */
      {"2x_U8_7xF32_clear_draw", VK_SAMPLE_COUNT_2_BIT, 8, {U8, F32, F32, F32, F32, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"4x_U8_7xF32_clear_draw", VK_SAMPLE_COUNT_4_BIT, 8, {U8, F32, F32, F32, F32, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      /* RGBA16F + 3x RGBA32F (8 + 16 + 16 = 40 B resident + 1 spilled) */
      {"2x_F16_3xF32_clear_draw", VK_SAMPLE_COUNT_2_BIT, 4, {F16, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"4x_F16_3xF32_clear_draw", VK_SAMPLE_COUNT_4_BIT, 4, {F16, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      /* Controls from #4028 table */
      {"2x_8xF32_clear_draw", VK_SAMPLE_COUNT_2_BIT, 8, {F32, F32, F32, F32, F32, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"4x_8xF32_clear_draw", VK_SAMPLE_COUNT_4_BIT, 8, {F32, F32, F32, F32, F32, F32, F32, F32}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"2x_4xF32_2xF16_clear_draw", VK_SAMPLE_COUNT_2_BIT, 6, {F32, F32, F32, F32, F16, F16}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
      {"4x_4xF32_2xF16_clear_draw", VK_SAMPLE_COUNT_4_BIT, 6, {F32, F32, F32, F32, F16, F16}, VK_ATTACHMENT_LOAD_OP_CLEAR, true},
   };

   unsigned passed = 0, total = 0;
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      if (only && !strstr(cases[i].name, only))
         continue;
      total++;
      if (run_case(&c, &cases[i]))
         passed++;
   }

   vkUnmapMemory(c.dev, c.read_mem);
   vkDestroyBuffer(c.dev, c.read_buf, NULL);
   vkFreeMemory(c.dev, c.read_mem, NULL);
   vkDestroySampler(c.dev, c.sampler, NULL);
   vkDestroyPipeline(c.dev, c.comp_pipe, NULL);
   vkDestroyPipelineLayout(c.dev, c.comp_layout, NULL);
   vkDestroyDescriptorPool(c.dev, c.comp_dp, NULL);
   vkDestroyDescriptorSetLayout(c.dev, c.comp_dsl, NULL);
   vkDestroyPipelineLayout(c.dev, c.gfx_layout, NULL);
   vkDestroyShaderModule(c.dev, c.comp_mod, NULL);
   vkDestroyShaderModule(c.dev, c.frag_mod, NULL);
   vkDestroyShaderModule(c.dev, c.vert_mod, NULL);
   vkDestroyCommandPool(c.dev, c.pool, NULL);
   vkDestroyDevice(c.dev, NULL);
   vkDestroyInstance(c.inst, NULL);

   printf("SUMMARY: %u/%u passed\n", passed, total);
   return passed == total ? 0 : 1;
}
