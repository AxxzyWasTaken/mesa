/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Verify under the no-op DRM shim across all chips that merging a subpass into
 * the previous subpass's control stream re-evaluates hk_select_fbl_fs() when
 * the subpass's depth/stencil input-attachment indices change even though
 * ial->depth_att / ial->stencil_att (the last index) stayed unchanged.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   CHECK(p);
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

static const uint32_t vertex_code[] = {
	// 1116.6.0
	0x07230203,0x00010600,0x0008000b,0x0000002a,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0007000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x00000018,0x0000001c,0x00030047,
	0x00000016,0x00000002,0x00050048,0x00000016,0x00000000,0x0000000b,0x00000000,0x00050048,
	0x00000016,0x00000001,0x0000000b,0x00000001,0x00050048,0x00000016,0x00000002,0x0000000b,
	0x00000003,0x00050048,0x00000016,0x00000003,0x0000000b,0x00000004,0x00040047,0x0000001c,
	0x0000000b,0x0000002a,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,
	0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000002,0x00040015,0x00000008,
	0x00000020,0x00000000,0x0004002b,0x00000008,0x00000009,0x00000003,0x0004001c,0x0000000a,
	0x00000007,0x00000009,0x00040020,0x0000000b,0x00000007,0x0000000a,0x0004002b,0x00000006,
	0x0000000d,0xbf800000,0x0005002c,0x00000007,0x0000000e,0x0000000d,0x0000000d,0x0004002b,
	0x00000006,0x0000000f,0x40400000,0x0005002c,0x00000007,0x00000010,0x0000000f,0x0000000d,
	0x0005002c,0x00000007,0x00000011,0x0000000d,0x0000000f,0x0006002c,0x0000000a,0x00000012,
	0x0000000e,0x00000010,0x00000011,0x00040017,0x00000013,0x00000006,0x00000004,0x0004002b,
	0x00000008,0x00000014,0x00000001,0x0004001c,0x00000015,0x00000006,0x00000014,0x0006001e,
	0x00000016,0x00000013,0x00000006,0x00000015,0x00000015,0x00040020,0x00000017,0x00000003,
	0x00000016,0x0004003b,0x00000017,0x00000018,0x00000003,0x00040015,0x00000019,0x00000020,
	0x00000001,0x0004002b,0x00000019,0x0000001a,0x00000000,0x00040020,0x0000001b,0x00000001,
	0x00000019,0x0004003b,0x0000001b,0x0000001c,0x00000001,0x0004002b,0x00000019,0x0000001e,
	0x00000003,0x00040020,0x00000020,0x00000007,0x00000007,0x0004002b,0x00000006,0x00000023,
	0x3f000000,0x0004002b,0x00000006,0x00000024,0x3f800000,0x00040020,0x00000028,0x00000003,
	0x00000013,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,
	0x0004003b,0x0000000b,0x0000000c,0x00000007,0x0003003e,0x0000000c,0x00000012,0x0004003d,
	0x00000019,0x0000001d,0x0000001c,0x0005008b,0x00000019,0x0000001f,0x0000001d,0x0000001e,
	0x00050041,0x00000020,0x00000021,0x0000000c,0x0000001f,0x0004003d,0x00000007,0x00000022,
	0x00000021,0x00050051,0x00000006,0x00000025,0x00000022,0x00000000,0x00050051,0x00000006,
	0x00000026,0x00000022,0x00000001,0x00070050,0x00000013,0x00000027,0x00000025,0x00000026,
	0x00000023,0x00000024,0x00050041,0x00000028,0x00000029,0x00000018,0x0000001a,0x0003003e,
	0x00000029,0x00000027,0x000100fd,0x00010038

};

static const uint32_t fragment_code[] = {
	// 1116.6.0
	0x07230203,0x00010600,0x0008000b,0x00000013,0x00000000,0x00020011,0x00000001,0x00020011,
	0x00000028,0x0006000b,0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,
	0x00000000,0x00000001,0x0007000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,
	0x0000000c,0x00030010,0x00000004,0x00000007,0x00040047,0x00000009,0x0000001e,0x00000000,
	0x00040047,0x0000000c,0x00000021,0x00000000,0x00040047,0x0000000c,0x00000022,0x00000000,
	0x00040047,0x0000000c,0x0000002b,0x00000000,0x00020013,0x00000002,0x00030021,0x00000003,
	0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,
	0x00040020,0x00000008,0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,0x00000003,
	0x00090019,0x0000000a,0x00000006,0x00000006,0x00000000,0x00000000,0x00000000,0x00000002,
	0x00000000,0x00040020,0x0000000b,0x00000000,0x0000000a,0x0004003b,0x0000000b,0x0000000c,
	0x00000000,0x00040015,0x0000000e,0x00000020,0x00000001,0x0004002b,0x0000000e,0x0000000f,
	0x00000000,0x00040017,0x00000010,0x0000000e,0x00000002,0x0005002c,0x00000010,0x00000011,
	0x0000000f,0x0000000f,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,
	0x00000005,0x0004003d,0x0000000a,0x0000000d,0x0000000c,0x00050062,0x00000007,0x00000012,
	0x0000000d,0x00000011,0x0003003e,0x00000009,0x00000012,0x000100fd,0x00010038

};

static VkImage
make_image(VkFormat fmt, VkImageUsageFlags usage, VkDeviceMemory *mem_out)
{
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   CHECK(PROC(CreateImage)(device, &ci, NULL, &img) == VK_SUCCESS);

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, img, &req);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, mem_out) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, img, *mem_out, 0) == VK_SUCCESS);
   return img;
}

static VkImageView
make_view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect)
{
   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VkImageView iv = VK_NULL_HANDLE;
   CHECK(PROC(CreateImageView)(device, &ci, NULL, &iv) == VK_SUCCESS);
   return iv;
}

static VkPipeline
make_gpl_pipeline(VkPipelineCache cache, VkPipelineLayout layout,
                  VkRenderPass rp, uint32_t subpass, VkShaderModule vs_mod,
                  VkShaderModule fs_mod, bool stencil_write,
                  VkPipeline out_libs[4])
{
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkGraphicsPipelineLibraryCreateInfoEXT gpl_vi = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
   };
   VkGraphicsPipelineCreateInfo ci_vi = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &gpl_vi,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
   };
   CHECK(PROC(CreateGraphicsPipelines)(device, cache, 1, &ci_vi, NULL,
                                       &out_libs[0]) == VK_SUCCESS);

   VkViewport vp = {0, 0, 64, 64, 0, 1};
   VkRect2D sc = {{0, 0}, {64, 64}};
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   VkPipelineShaderStageCreateInfo vs_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .module = vs_mod,
      .pName = "main",
   };
   VkGraphicsPipelineLibraryCreateInfoEXT gpl_pre = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   VkGraphicsPipelineCreateInfo ci_pre = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &gpl_pre,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1,
      .pStages = &vs_stage,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .layout = layout,
      .renderPass = rp,
      .subpass = subpass,
   };
   CHECK(PROC(CreateGraphicsPipelines)(device, cache, 1, &ci_pre, NULL,
                                       &out_libs[1]) == VK_SUCCESS);

   VkStencilOpState sop = {
      .failOp = VK_STENCIL_OP_KEEP,
      .passOp = stencil_write ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = stencil_write ? 0xff : 0x00,
      .reference = 0xaa,
   };
   VkPipelineDepthStencilStateCreateInfo dss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_FALSE,
      .depthWriteEnable = VK_FALSE,
      .stencilTestEnable = stencil_write ? VK_TRUE : VK_FALSE,
      .front = sop,
      .back = sop,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineShaderStageCreateInfo fs_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = fs_mod,
      .pName = "main",
   };
   VkGraphicsPipelineLibraryCreateInfoEXT gpl_fs = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
   };
   VkGraphicsPipelineCreateInfo ci_fs = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &gpl_fs,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1,
      .pStages = &fs_stage,
      .pDepthStencilState = &dss,
      .pMultisampleState = &ms,
      .layout = layout,
      .renderPass = rp,
      .subpass = subpass,
   };
   CHECK(PROC(CreateGraphicsPipelines)(device, cache, 1, &ci_fs, NULL,
                                       &out_libs[2]) == VK_SUCCESS);

   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkGraphicsPipelineLibraryCreateInfoEXT gpl_fo = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
   };
   VkGraphicsPipelineCreateInfo ci_fo = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &gpl_fo,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .renderPass = rp,
      .subpass = subpass,
   };
   CHECK(PROC(CreateGraphicsPipelines)(device, cache, 1, &ci_fo, NULL,
                                       &out_libs[3]) == VK_SUCCESS);

   VkPipelineLibraryCreateInfoKHR link_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 4,
      .pLibraries = out_libs,
   };
   VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &link_info,
      .layout = layout,
      .renderPass = rp,
      .subpass = subpass,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(device, cache, 1, &ci, NULL, &pipe) ==
         VK_SUCCESS);
   return pipe;
}

static void
run_merged_case(VkCommandPool pool, VkPipelineLayout layout,
                VkDescriptorSet dset, VkShaderModule vs_mod,
                VkShaderModule fs_mod, VkImageView color_iv, VkImageView ds_iv,
                VkImageView other_iv, bool subpass0_dup_ds,
                bool subpass1_dup_ds)
{
   VkAttachmentDescription2 atts[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      },
   };
   VkAttachmentReference2 color_ref = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkAttachmentReference2 ds_ref = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 1,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkAttachmentReference2 in_other = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 2,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   };
   VkAttachmentReference2 in_ds = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
      .attachment = 1,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
   };
   VkAttachmentReference2 sp0_in[2] = {subpass0_dup_ds ? in_ds : in_other,
                                       in_ds};
   VkAttachmentReference2 sp1_in[2] = {subpass1_dup_ds ? in_ds : in_other,
                                       in_ds};
   VkSubpassDescription2 subpasses[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .inputAttachmentCount = 2,
         .pInputAttachments = sp0_in,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color_ref,
         .pDepthStencilAttachment = &ds_ref,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .inputAttachmentCount = 2,
         .pInputAttachments = sp1_in,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color_ref,
         .pDepthStencilAttachment = &ds_ref,
      },
   };
   VkSubpassDependency2 dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = 0,
      .dstSubpass = 1,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
   };
   VkRenderPassCreateInfo2 rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = 3,
      .pAttachments = atts,
      .subpassCount = 2,
      .pSubpasses = subpasses,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   CHECK(PROC(CreateRenderPass2)(device, &rp_ci, NULL, &rp) == VK_SUCCESS);

   VkImageView fb_ivs[3] = {color_iv, ds_iv, other_iv};
   VkFramebufferCreateInfo fb_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 3,
      .pAttachments = fb_ivs,
      .width = 64,
      .height = 64,
      .layers = 1,
   };
   VkFramebuffer fb = VK_NULL_HANDLE;
   CHECK(PROC(CreateFramebuffer)(device, &fb_ci, NULL, &fb) == VK_SUCCESS);

   VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineCache)(device, &pc_ci, NULL, &cache) == VK_SUCCESS);

   VkPipeline libs0[4], libs1[4];
   VkPipeline pipe0 = make_gpl_pipeline(cache, layout, rp, 0, vs_mod, fs_mod,
                                        subpass0_dup_ds, libs0);
   VkPipeline pipe1 = make_gpl_pipeline(cache, layout, rp, 1, vs_mod, fs_mod,
                                        subpass1_dup_ds, libs1);

   VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb_h = VK_NULL_HANDLE;
   CHECK(PROC(AllocateCommandBuffers)(device, &cb_ai, &cb_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb_h);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb_h, &bi) == VK_SUCCESS);

   VkClearValue clear = {.color.float32 = {0, 0, 0, 1}};
   VkRenderPassBeginInfo rp_bi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp,
      .framebuffer = fb,
      .renderArea = {{0, 0}, {64, 64}},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   VkSubpassBeginInfo sp_bi = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   VkSubpassEndInfo sp_ei = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO,
   };
   PROC(CmdBeginRenderPass2)(cb_h, &rp_bi, &sp_bi);
   PROC(CmdBindDescriptorSets)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &dset, 0, NULL);
   PROC(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe0);
   PROC(CmdDraw)(cb_h, 9, 1, 0, 0);

   struct hk_cs *cs0 = cmd->current_cs.gfx;
   struct hk_api_shader *fs0 = cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT];
   CHECK(cs0 != NULL);
   CHECK(fs0 != NULL);
   CHECK((cmd->state.gfx.fbl_fs != NULL) == subpass0_dup_ds);

   PROC(CmdNextSubpass2)(cb_h, &sp_bi, &sp_ei);
   /* Subpass 1 must have merged into subpass 0's control stream. */
   CHECK(cmd->current_cs.gfx == cs0);

   PROC(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe1);
   /* Confirm both pipelines actually share the same FS object via cache. */
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs0);
   PROC(CmdDraw)(cb_h, 9, 1, 0, 0);
   CHECK((cmd->state.gfx.fbl_fs != NULL) == subpass1_dup_ds);

   PROC(CmdEndRenderPass2)(cb_h, &sp_ei);
   CHECK(PROC(EndCommandBuffer)(cb_h) == VK_SUCCESS);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb_h);
   PROC(DestroyPipeline)(device, pipe0, NULL);
   PROC(DestroyPipeline)(device, pipe1, NULL);
   for (unsigned i = 0; i < 4; ++i) {
      PROC(DestroyPipeline)(device, libs0[i], NULL);
      PROC(DestroyPipeline)(device, libs1[i], NULL);
   }
   PROC(DestroyPipelineCache)(device, cache, NULL);
   PROC(DestroyFramebuffer)(device, fb, NULL);
   PROC(DestroyRenderPass)(device, rp, NULL);
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   CHECK(create_instance);

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   CHECK(create_instance(&ici, NULL, &instance) == VK_SUCCESS);

   PFN_vkEnumeratePhysicalDevices enum_phys =
      (PFN_vkEnumeratePhysicalDevices)vk_icdGetInstanceProcAddr(
         instance, "vkEnumeratePhysicalDevices");
   PFN_vkCreateDevice create_device =
      (PFN_vkCreateDevice)vk_icdGetInstanceProcAddr(instance, "vkCreateDevice");
   gdpa = (PFN_vkGetDeviceProcAddr)vk_icdGetInstanceProcAddr(
      instance, "vkGetDeviceProcAddr");
   PFN_vkDestroyInstance destroy_instance =
      (PFN_vkDestroyInstance)vk_icdGetInstanceProcAddr(instance,
                                                       "vkDestroyInstance");

   uint32_t count = 1;
   VkPhysicalDevice phys = VK_NULL_HANDLE;
   CHECK(enum_phys(instance, &count, &phys) == VK_SUCCESS && count == 1);

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .graphicsPipelineLibrary = VK_TRUE,
   };
   const char *exts[] = {
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &gpl_feat,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   CHECK(create_device(phys, &dci, NULL, &device) == VK_SUCCESS);

   VkDeviceMemory mem_c, mem_ds, mem_o;
   VkImage img_c = make_image(
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
      &mem_c);
   VkImage img_ds = make_image(VK_FORMAT_D32_SFLOAT_S8_UINT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                               &mem_ds);
   VkImage img_o = make_image(
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
      &mem_o);

   VkImageView iv_c =
      make_view(img_c, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
   VkImageView iv_ds = make_view(
      img_ds, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   VkImageView iv_ds_d =
      make_view(img_ds, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT);
   VkImageView iv_o =
      make_view(img_o, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);

   VkDescriptorSetLayoutBinding dslb = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dslb,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &dsl_ci, NULL, &dsl) ==
         VK_SUCCESS);

   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout layout = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineLayout)(device, &pl_ci, NULL, &layout) ==
         VK_SUCCESS);

   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
   VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorPool)(device, &dp_ci, NULL, &dpool) ==
         VK_SUCCESS);
   VkDescriptorSetAllocateInfo ds_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   CHECK(PROC(AllocateDescriptorSets)(device, &ds_ai, &dset) == VK_SUCCESS);
   VkDescriptorImageInfo dii = {
      .imageView = iv_ds_d,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .pImageInfo = &dii,
   };
   PROC(UpdateDescriptorSets)(device, 1, &wds, 0, NULL);

   VkShaderModuleCreateInfo vs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vertex_code),
      .pCode = vertex_code,
   };
   VkShaderModuleCreateInfo fs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fragment_code),
      .pCode = fragment_code,
   };
   VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
   CHECK(PROC(CreateShaderModule)(device, &vs_ci, NULL, &vs_mod) == VK_SUCCESS);
   CHECK(PROC(CreateShaderModule)(device, &fs_ci, NULL, &fs_mod) == VK_SUCCESS);

   VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   CHECK(PROC(CreateCommandPool)(device, &cp_ci, NULL, &pool) == VK_SUCCESS);

   /* Forward (#4080): subpass 0 {other, DS} -> merged subpass 1 {DS, DS}. */
   run_merged_case(pool, layout, dset, vs_mod, fs_mod, iv_c, iv_ds, iv_o,
                   false, true);
   /* Reverse: subpass 0 {DS, DS} -> merged subpass 1 {other, DS}. */
   run_merged_case(pool, layout, dset, vs_mod, fs_mod, iv_c, iv_ds, iv_o,
                   true, false);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyShaderModule)(device, vs_mod, NULL);
   PROC(DestroyShaderModule)(device, fs_mod, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroyImageView)(device, iv_o, NULL);
   PROC(DestroyImageView)(device, iv_ds_d, NULL);
   PROC(DestroyImageView)(device, iv_ds, NULL);
   PROC(DestroyImageView)(device, iv_c, NULL);
   PROC(DestroyImage)(device, img_o, NULL);
   PROC(DestroyImage)(device, img_ds, NULL);
   PROC(DestroyImage)(device, img_c, NULL);
   PROC(FreeMemory)(device, mem_o, NULL);
   PROC(FreeMemory)(device, mem_ds, NULL);
   PROC(FreeMemory)(device, mem_c, NULL);
   PROC(DestroyDevice)(device, NULL);
   destroy_instance(instance, NULL);
   return 0;
}
