/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * End-to-end drm-shim device tests for FS2CS admission of single-draw
 * fullscreen passes with untouched depth/stencil attachments, covering:
 *  - intended wins (D32S8/D32F/S8 LOAD/STORE, DONT_CARE, NONE, read-only DS
 *    layouts, ALWAYS+!write / ALWAYS+KEEP, multi-pass CDM coalescing with zero
 *    spurious flushes, and zero bogus VDM->CDM waits on pruned DS footprints),
 *  - depth/stencil texture-sampling RAW and WAR barrier ordering across FS2CS,
 *  - refusal correctness (CLEAR loadOp, active depth test/write/NEVER/bounds,
 *    active stencil test/write, mid-pass vkCmdClearAttachments(DEPTH), 2-draw
 *    flush back to VDM),
 *  - adversarial contrasting workloads (0->1->0 oscillation stress loop,
 *    active-DS fast-refusal loop with zero mid-pass flushes, pass-merge
 *    preservation on same-target (Color, Depth) sequences, and aliased D/S
 *    safety).
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs_order_shaders.h"
#include "hk_image.h"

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

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

/* 128x128 = 16,384 px fits within every chip's standalone FS2CS pixel budget
 * (including AGX3D / G18G's 32,768 px standalone cap). */
#define SIZE         128
#define COLOR_FORMAT VK_FORMAT_R32_UINT

enum color_img { COL_SRC, COL_A, COL_B, COL_C, NUM_COLOR };

static VkImage color_imgs[NUM_COLOR];
static VkDeviceMemory color_mems[NUM_COLOR];
static VkImageView color_views[NUM_COLOR];

static VkImage ds_d32s8_img, ds_d32_img, ds_s8_img, ds_alias_img, ds_alias_twin;
static VkDeviceMemory ds_d32s8_mem, ds_d32_mem, ds_s8_mem, ds_alias_mem;
static VkImageView ds_d32s8_view, ds_d32s8_d_view, ds_d32s8_s_view,
   ds_d32_view, ds_s8_view, ds_alias_view;

static VkSampler sampler;
static VkDescriptorSetLayout dsl;
static VkDescriptorPool dpool;
static VkDescriptorSet ds_col_src, ds_stencil_src, ds_depth_src, ds_col_b;
static VkPipelineLayout pipe_layout;

enum pipe_kind {
   PIPE_DS_OFF,
   PIPE_DS_ALWAYS_KEEP,
   PIPE_D_LESS_RO,
   PIPE_D_NEVER,
   PIPE_D_ALWAYS_WRITE,
   PIPE_D_BOUNDS,
   PIPE_S_EQUAL,
   PIPE_S_REPLACE,
   NUM_PIPES,
};
static VkPipeline pipes_d32s8[NUM_PIPES];
static VkPipeline pipe_depthless;
static VkPipeline pipe_d32_off;
static VkPipeline pipe_d32_less;
static VkPipeline pipe_s8_off;
static VkPipeline pipe_s8_equal;

static VkShaderModule
create_shader(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule mod;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &mod) == VK_SUCCESS);
   return mod;
}

static void
create_image_2d_sized(VkFormat fmt, uint32_t size, VkImageUsageFlags usage,
                      VkImageCreateFlags create_flags,
                      VkImageAspectFlags view_aspect, VkImage *img_out,
                      VkDeviceMemory *mem_out, VkImageView *view_out,
                      VkDeviceMemory shared_mem)
{
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = create_flags,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {size, size, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   CHECK(PROC(CreateImage)(device, &ci, NULL, img_out) == VK_SUCCESS);
   VkDeviceMemory mem = shared_mem;
   if (mem == VK_NULL_HANDLE) {
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, *img_out, &req);
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
      };
      CHECK(PROC(AllocateMemory)(device, &mai, NULL, &mem) == VK_SUCCESS);
      *mem_out = mem;
   }
   CHECK(PROC(BindImageMemory)(device, *img_out, mem, 0) == VK_SUCCESS);
   if (view_out) {
      const VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = *img_out,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmt,
         .subresourceRange = {view_aspect, 0, 1, 0, 1},
      };
      CHECK(PROC(CreateImageView)(device, &vi, NULL, view_out) == VK_SUCCESS);
   }
}

static void
create_image_2d(VkFormat fmt, VkImageUsageFlags usage,
                VkImageCreateFlags create_flags, VkImageAspectFlags view_aspect,
                VkImage *img_out, VkDeviceMemory *mem_out,
                VkImageView *view_out, VkDeviceMemory shared_mem)
{
   create_image_2d_sized(fmt, SIZE, usage, create_flags, view_aspect, img_out,
                         mem_out, view_out, shared_mem);
}

static VkPipeline
create_ds_pipeline(VkShaderModule vs, VkShaderModule fs, VkFormat depth_fmt,
                   VkFormat stencil_fmt, enum pipe_kind kind)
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
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states),
      .pDynamicStates = dyn_states,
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
   const VkStencilOpState keep_always = {
      .failOp = VK_STENCIL_OP_KEEP,
      .passOp = VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .front = keep_always,
      .back = keep_always,
      .minDepthBounds = 0.0f,
      .maxDepthBounds = 1.0f,
   };
   switch (kind) {
   case PIPE_DS_OFF:
      break;
   case PIPE_DS_ALWAYS_KEEP:
      ds.depthTestEnable = VK_TRUE;
      ds.depthWriteEnable = VK_FALSE;
      ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
      ds.stencilTestEnable = VK_TRUE;
      break;
   case PIPE_D_LESS_RO:
      ds.depthTestEnable = VK_TRUE;
      ds.depthWriteEnable = VK_FALSE;
      ds.depthCompareOp = VK_COMPARE_OP_LESS;
      break;
   case PIPE_D_NEVER:
      ds.depthTestEnable = VK_TRUE;
      ds.depthWriteEnable = VK_FALSE;
      ds.depthCompareOp = VK_COMPARE_OP_NEVER;
      break;
   case PIPE_D_ALWAYS_WRITE:
      ds.depthTestEnable = VK_TRUE;
      ds.depthWriteEnable = VK_TRUE;
      ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
      break;
   case PIPE_D_BOUNDS:
      ds.depthBoundsTestEnable = VK_TRUE;
      ds.minDepthBounds = 0.2f;
      ds.maxDepthBounds = 0.8f;
      break;
   case PIPE_S_EQUAL:
      ds.stencilTestEnable = VK_TRUE;
      ds.front.compareOp = VK_COMPARE_OP_EQUAL;
      ds.back.compareOp = VK_COMPARE_OP_EQUAL;
      break;
   case PIPE_S_REPLACE:
      ds.stencilTestEnable = VK_TRUE;
      ds.front.passOp = VK_STENCIL_OP_REPLACE;
      ds.back.passOp = VK_STENCIL_OP_REPLACE;
      break;
   default:
      CHECK(!"unexpected pipe_kind");
   }
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat cfmt = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &cfmt,
      .depthAttachmentFormat = depth_fmt,
      .stencilAttachmentFormat = stencil_fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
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
      .pDynamicState = &dyn_ci,
      .layout = pipe_layout,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static VkCommandBuffer
begin_cb(VkCommandPool pool)
{
   VkCommandBuffer cb;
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
   return cb;
}

static void
count_streams(const struct hk_cmd_buffer *cmd, unsigned *vdm_out,
              unsigned *cdm_out)
{
   unsigned vdm = 0, cdm = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         vdm++;
      else if (cs->type == HK_CS_CDM)
         cdm++;
   }
   *vdm_out = vdm;
   *cdm_out = cdm;
}

static void
set_viewport_scissor(VkCommandBuffer cb, uint32_t size)
{
   const VkViewport vp = {.width = (float)size, .height = (float)size, .maxDepth = 1.0f};
   const VkRect2D sc = {.extent = {size, size}};
   PROC(CmdSetViewport)(cb, 0, 1, &vp);
   PROC(CmdSetScissor)(cb, 0, 1, &sc);
}

static void
record_pass_sized(VkCommandBuffer cb, uint32_t size, VkImageView color_view,
                  VkImageView depth_view, VkAttachmentLoadOp d_load,
                  VkAttachmentStoreOp d_store, VkImageLayout d_layout,
                  VkImageView stencil_view, VkAttachmentLoadOp s_load,
                  VkAttachmentStoreOp s_store, VkImageLayout s_layout,
                  VkPipeline pipe, VkDescriptorSet dset, unsigned draws)
{
   const VkRenderingAttachmentInfo catt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo datt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = depth_view,
      .imageLayout = d_layout,
      .loadOp = d_load,
      .storeOp = d_store,
   };
   const VkRenderingAttachmentInfo satt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = stencil_view,
      .imageLayout = s_layout,
      .loadOp = s_load,
      .storeOp = s_store,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {size, size},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &catt,
      .pDepthAttachment = depth_view ? &datt : NULL,
      .pStencilAttachment = stencil_view ? &satt : NULL,
   };
   PROC(CmdBeginRendering)(cb, &ri);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   set_viewport_scissor(cb, size);
   PROC(CmdBindDescriptorSets)
   (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &dset, 0, NULL);
   for (unsigned i = 0; i < draws; ++i)
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
   PROC(CmdEndRendering)(cb);
}

static void
record_pass(VkCommandBuffer cb, VkImageView color_view,
            VkImageView depth_view, VkAttachmentLoadOp d_load,
            VkAttachmentStoreOp d_store, VkImageLayout d_layout,
            VkImageView stencil_view, VkAttachmentLoadOp s_load,
            VkAttachmentStoreOp s_store, VkImageLayout s_layout,
            VkPipeline pipe, VkDescriptorSet dset, unsigned draws)
{
   record_pass_sized(cb, SIZE, color_view, depth_view, d_load, d_store,
                     d_layout, stencil_view, s_load, s_store, s_layout, pipe,
                     dset, draws);
}

static void
check_intended_wins(VkCommandPool pool)
{
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);

   /* 1. D32S8 LOAD/STORE with depthTest=0, stencilTest=0 -> FS2CS hit,
    * zls_first_cs cleared, and D32S8 pruned from sync_pass_records. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      record_pass(cb, color_views[COL_A], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 0 && cdm == 1);
      CHECK(dev->fs2cs.stats.hits == hits_before + 1);
      CHECK(cmd->state.gfx.render.zls_first_cs == NULL);
      struct hk_cs *cdm_cs = cmd->current_cs.cs;
      CHECK(cdm_cs && cdm_cs->type == HK_CS_CDM);
      CHECK(cdm_cs->sync.att_bloom ==
            hk_image_att_bloom(&hk_image_from_handle(color_imgs[COL_A])->vk));

      /* Only COL_A was recorded in sync_pass_records; ds_d32s8_img was pruned. */
      const struct hk_image *ds_hk = hk_image_from_handle(ds_d32s8_img);
      unsigned rec_count = 0;
      util_dynarray_foreach(&cmd->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         CHECK(rec->fp.image != &ds_hk->vk);
         rec_count++;
      }
      CHECK(rec_count == 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* 2. NMS read-only DS layouts (DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
    * and DEPTH_STENCIL_READ_ONLY_OPTIMAL) with ALWAYS+!write & ALWAYS+KEEP. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      record_pass(cb, color_views[COL_A], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_ALWAYS_KEEP], ds_col_src, 1);
      record_pass(cb, color_views[COL_B], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 0 && cdm == 1);
      CHECK(dev->fs2cs.stats.hits == hits_before + 2);
      if (!agx2) {
         struct hk_cs *cs = cmd->current_cs.cs;
         CHECK(cs && cs->stats.flushes == 0);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* 3. Depth-only D32F (DONT_CARE/DONT_CARE) and stencil-only S8 (NONE/NONE). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      record_pass(cb, color_views[COL_A], ds_d32_view,
                  VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                  VK_ATTACHMENT_STORE_OP_DONT_CARE,
                  VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_NULL_HANDLE,
                  VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                  VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
                  pipe_d32_off, ds_col_src, 1);
      record_pass(cb, color_views[COL_B], VK_NULL_HANDLE,
                  VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                  VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
                  ds_s8_view, VK_ATTACHMENT_LOAD_OP_NONE,
                  VK_ATTACHMENT_STORE_OP_NONE,
                  VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL, pipe_s8_off,
                  ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 0 && cdm == 1);
      CHECK(dev->fs2cs.stats.hits == hits_before + 2);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* 4. 3D VDM1 (writes D32S8) -> two consecutive untouched-DS FS2CS passes
    * (COL_A, COL_B) coalesce into 1 CDM with 0 in-stream flushes on AGX3 ->
    * subsequent 3D VDM2 (COL_C, D32S8) has NO cross-engine wait on CDM! */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_pass(cb, color_views[COL_C], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_CLEAR,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
      record_pass(cb, color_views[COL_A], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      record_pass(cb, color_views[COL_B], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      struct hk_cs *cdm_cs = cmd->current_cs.cs;
      CHECK(cdm_cs && cdm_cs->type == HK_CS_CDM);
      if (!agx2)
         CHECK(cdm_cs->stats.flushes == 0);

      record_pass(cb, color_views[COL_C], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 2 && cdm == 1);
      struct hk_cs *vdm2 =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdm2->type == HK_CS_VDM);
      if (!agx2)
         CHECK(vdm2->sync.dep[HK_SYNC_CDM].cut == NULL);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* 5. RAW + WAR barrier ordering when an untouched-DS FS2CS pass samples
    * the bound D32S8 attachment as a texture (stencil aspect). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_pass(cb, color_views[COL_C], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_CLEAR,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_S_REPLACE], ds_col_src, 1);
      struct hk_cs *vdm1 =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdm1->type == HK_CS_VDM);

      const VkImageMemoryBarrier2 raw_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = ds_d32s8_img,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                              0, 1, 0, 1},
      };
      PROC(CmdPipelineBarrier2)
      (cb, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .imageMemoryBarrierCount = 1,
              .pImageMemoryBarriers = &raw_bar,
           });

      record_pass(cb, color_views[COL_A], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_stencil_src, 1);
      /* Coalesced second pass sampling the depth aspect of the bound D32S8. */
      record_pass(cb, color_views[COL_B], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_depth_src, 1);

      const VkImageMemoryBarrier2 war_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = ds_d32s8_img,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT,
                              0, 1, 0, 1},
      };
      PROC(CmdPipelineBarrier2)
      (cb, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .imageMemoryBarrierCount = 1,
              .pImageMemoryBarriers = &war_bar,
           });

      record_pass(cb, color_views[COL_C], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_S_REPLACE], ds_col_src, 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 2 && cdm == 1);
      struct hk_cs *cdm_cs = NULL;
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type == HK_CS_CDM)
            cdm_cs = it;
      }
      CHECK(cdm_cs != NULL);
      CHECK(cdm_cs->sync.dep[HK_SYNC_VDM].cut == vdm1);
      struct hk_cs *vdm2 =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdm2->type == HK_CS_VDM);
      CHECK(vdm2->sync.dep[HK_SYNC_CDM].cut == cdm_cs);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* 6. AGX3D standalone cap & stream_follows guard:
    *  - 6a: standalone 256x256 (65,536 px > 32k cap) untouched-DS stays on VDM.
    *  - 6b: 256x256 pass (depthless or untouched-DS) followed by a distinct-RT
    *        256x256 depth-LOAD/STORE active-DS geometry pass must NOT falsely
    *        set stream_follows (both stay on VDM, avoiding a lone >32k CDM).
    *  - 6c: 256x256 untouched-DS pass following an already-open FS2CS CDM
    *        stream (128x128 Pass 1) still coalesces (can_coalesce == true). */
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      const uint32_t med = 256;
      const VkImageUsageFlags color_usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      const VkImageUsageFlags ds_usage =
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_SAMPLED_BIT;
      VkImage ca, cb_img, ds_img;
      VkDeviceMemory ma, mb, mds;
      VkImageView va, vb, vds;
      create_image_2d_sized(COLOR_FORMAT, med, color_usage, 0,
                            VK_IMAGE_ASPECT_COLOR_BIT, &ca, &ma, &va,
                            VK_NULL_HANDLE);
      create_image_2d_sized(COLOR_FORMAT, med, color_usage, 0,
                            VK_IMAGE_ASPECT_COLOR_BIT, &cb_img, &mb, &vb,
                            VK_NULL_HANDLE);
      create_image_2d_sized(
         VK_FORMAT_D32_SFLOAT_S8_UINT, med, ds_usage, 0,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, &ds_img, &mds,
         &vds, VK_NULL_HANDLE);

      /* 6a. Standalone 256x256 untouched-DS stays on VDM. */
      {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits_before = dev->fs2cs.stats.hits;
         record_pass_sized(cb, med, va, vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm);
         CHECK(vdm == 1 && cdm == 0);
         CHECK(dev->fs2cs.stats.hits == hits_before);
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }

      /* 6b. Depthless or untouched-DS 256x256 pass followed by a distinct-RT
       * depth-LOAD/STORE active-DS 2-draw geometry pass stays on VDM. */
      for (unsigned first_has_ds = 0; first_has_ds < 2; ++first_has_ds) {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits_before = dev->fs2cs.stats.hits;
         if (first_has_ds) {
            record_pass_sized(
               cb, med, va, vds, VK_ATTACHMENT_LOAD_OP_LOAD,
               VK_ATTACHMENT_STORE_OP_STORE,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vds,
               VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         } else {
            record_pass_sized(cb, med, va, VK_NULL_HANDLE,
                              VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                              VK_ATTACHMENT_STORE_OP_DONT_CARE,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_NULL_HANDLE,
                              VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                              VK_ATTACHMENT_STORE_OP_DONT_CARE,
                              VK_IMAGE_LAYOUT_UNDEFINED, pipe_depthless,
                              ds_col_src, 1);
         }
         record_pass_sized(cb, med, vb, vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 2);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm);
         CHECK(vdm == 2 && cdm == 0);
         CHECK(dev->fs2cs.stats.hits == hits_before);
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }

      /* 6c. 128x128 Pass 1 opens CDM, then 256x256 untouched-DS Pass 2
       * coalesces into it via can_coalesce (<= 262k coalesced cap). */
      {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits_before = dev->fs2cs.stats.hits;
         const uint64_t coal_before = dev->fs2cs.stats.coalesced;
         record_pass(cb, color_views[COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         record_pass_sized(cb, med, vb, vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           vds, VK_ATTACHMENT_LOAD_OP_LOAD,
                           VK_ATTACHMENT_STORE_OP_STORE,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm);
         CHECK(vdm == 0 && cdm == 1);
         CHECK(dev->fs2cs.stats.hits == hits_before + 2);
         CHECK(dev->fs2cs.stats.coalesced == coal_before + 1);
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }

      PROC(DestroyImageView)(device, vds, NULL);
      PROC(DestroyImage)(device, ds_img, NULL);
      PROC(FreeMemory)(device, mds, NULL);
      PROC(DestroyImageView)(device, vb, NULL);
      PROC(DestroyImage)(device, cb_img, NULL);
      PROC(FreeMemory)(device, mb, NULL);
      PROC(DestroyImageView)(device, va, NULL);
      PROC(DestroyImage)(device, ca, NULL);
      PROC(FreeMemory)(device, ma, NULL);
   }

   /* 7. Pure WAR weak ordering vs WAW strong flush with untouched D32S8:
    *  - 7a: Pass 1 writes COL_A sampling COL_B, memory barrier, Pass 2 writes
    *        COL_B -> single-die AGX3 keeps Pass 1's weak ordering record with
    *        0 strong flushes (proving the WAR record was kept, not dropped).
    *  - 7b: Pass 1 writes COL_A, memory barrier, Pass 2 writes COL_A ->
    *        same-target WAW emits a strong visibility flush. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      record_pass(cb, color_views[COL_A], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_b, 1);
      hk_fs2cs_release_end(cmd);
      struct hk_cs *cdm_cs = cmd->current_cs.cs;
      CHECK(cdm_cs && cdm_cs->type == HK_CS_CDM);
      const size_t full_launch_B =
         (size_t)((const uint8_t *)cdm_cs->current -
                  (const uint8_t *)cdm_cs->start);
      const uint32_t flushes_before = cdm_cs->stats.flushes;
      const VkMemoryBarrier2 mbar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      };
      PROC(CmdPipelineBarrier2)
      (cb, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .memoryBarrierCount = 1,
              .pMemoryBarriers = &mbar,
           });
      const uint8_t *const before_p2 = (const uint8_t *)cdm_cs->current;
      uint32_t tail_before = 0;
      const bool have_tail =
         !agx2 && before_p2 >= (const uint8_t *)cdm_cs->start + AGX3_CDM_BARRIER_SIZE;
      if (have_tail)
         memcpy(&tail_before, before_p2 - AGX3_CDM_BARRIER_SIZE,
                sizeof(tail_before));
      const VkRenderingAttachmentInfo p2_catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = color_views[COL_B],
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo p2_datt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_d32s8_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo p2_ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {SIZE, SIZE},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &p2_catt,
         .pDepthAttachment = &p2_datt,
         .pStencilAttachment = &p2_datt,
      };
      PROC(CmdBeginRendering)(cb, &p2_ri);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipes_d32s8[PIPE_DS_OFF]);
      set_viewport_scissor(cb, SIZE);
      PROC(CmdBindDescriptorSets)
      (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &ds_col_src, 0,
       NULL);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      PROC(CmdEndRendering)(cb);
      hk_fs2cs_release_end(cmd);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 0 && cdm == 1);
      CHECK(cmd->current_cs.cs == cdm_cs);
      CHECK(dev->fs2cs.stats.hits == hits_before + 2);
      if (!agx2 && agx_chip_is_agx3_single_die(dev->dev.chip) &&
          !agx_cdm_ordering_memory_scope(&dev->dev)) {
         CHECK(cdm_cs->stats.flushes == flushes_before);
         CHECK(have_tail);
         uint32_t tail_after = 0;
         memcpy(&tail_after, before_p2 - AGX3_CDM_BARRIER_SIZE,
                sizeof(tail_after));
         CHECK((size_t)((const uint8_t *)cdm_cs->current - before_p2) ==
               full_launch_B);
         CHECK(tail_after == tail_before);
      }

      /* 7b: same-target WAW on COL_B must emit a strong visibility flush. */
      const uint32_t flushes_before_waw = cdm_cs->stats.flushes;
      PROC(CmdPipelineBarrier2)
      (cb, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .memoryBarrierCount = 1,
              .pMemoryBarriers = &mbar,
           });
      record_pass(cb, color_views[COL_B], ds_d32s8_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      CHECK(cmd->current_cs.cs == cdm_cs);
      if (!agx_chip_is_agx3d(dev->dev.chip))
         CHECK(cdm_cs->stats.flushes > flushes_before_waw);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
}

static void
check_refusals(VkCommandPool pool)
{
   struct refusal_case {
      VkAttachmentLoadOp d_load;
      VkAttachmentLoadOp s_load;
      enum pipe_kind pipe;
   } cases[] = {
      {VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_DS_OFF},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_CLEAR, PIPE_DS_OFF},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_D_LESS_RO},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_D_NEVER},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD,
       PIPE_D_ALWAYS_WRITE},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_D_BOUNDS},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_S_EQUAL},
      {VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, PIPE_S_REPLACE},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t ds_ref_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL];
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];

      record_pass(cb, color_views[COL_A], ds_d32s8_view, cases[i].d_load,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_d32s8_view, cases[i].s_load, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[cases[i].pipe], ds_col_src, 1);

      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(cdm == 0);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL] ==
            ds_ref_before + 1);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before);
      if (cases[i].pipe == PIPE_D_BOUNDS) {
         /* Borealis VDM rejects non-identity depth bounds with
          * VK_ERROR_FEATURE_NOT_PRESENT; verify FS2CS refused it instead of
          * silently ignoring the depth-bounds test. */
         CHECK(PROC(EndCommandBuffer)(cb) == VK_ERROR_FEATURE_NOT_PRESENT);
      } else {
         CHECK(vdm == 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* vkCmdClearAttachments(DEPTH) after draw 1 (untouched DS) must flush draw 1
    * back to VDM cleanly. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];

      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = color_views[COL_A],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo datt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_d32s8_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {SIZE, SIZE},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
         .pDepthAttachment = &datt,
         .pStencilAttachment = &datt,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipes_d32s8[PIPE_DS_OFF]);
      set_viewport_scissor(cb, SIZE);
      PROC(CmdBindDescriptorSets)
      (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &ds_col_src, 0,
       NULL);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      CHECK(cmd->state.fs2cs.pending);
      const VkClearAttachment clear_z = {
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .clearValue.depthStencil.depth = 1.0f,
      };
      const VkClearRect rect = {
         .rect.extent = {SIZE, SIZE},
         .layerCount = 1,
      };
      PROC(CmdClearAttachments)(cb, 1, &clear_z, 1, &rect);
      CHECK(!cmd->state.fs2cs.pending);
      PROC(CmdEndRendering)(cb);

      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 1 && cdm == 0);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before + 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* Depth/stencil feedback-loop layouts (ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
    * and GENERAL + VkAttachmentFeedbackLoopInfoEXT) must be refused at
    * try_defer_draw() so feedback-loop passes record straight into VDM with
    * zero mid-pass flush overhead (regression test for feedback-loop-clear). */
   for (unsigned mode = 0; mode < 2; ++mode) {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t ds_ref_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL];
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];

      const VkAttachmentFeedbackLoopInfoEXT fbl_info = {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT,
         .feedbackLoopEnable = VK_TRUE,
      };
      const VkRenderingAttachmentInfo catt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = color_views[COL_A],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo datt = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = mode == 1 ? &fbl_info : NULL,
         .imageView = ds_d32s8_view,
         .imageLayout =
            mode == 0 ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                      : VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea.extent = {SIZE, SIZE},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &catt,
         .pDepthAttachment = &datt,
         .pStencilAttachment = &datt,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      struct hk_cs *first = cmd->current_cs.gfx;
      CHECK(first && first->stats.cmds == 0);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipes_d32s8[PIPE_DS_OFF]);
      set_viewport_scissor(cb, SIZE);
      PROC(CmdBindDescriptorSets)
      (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &ds_col_src, 0,
       NULL);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      CHECK(!cmd->state.fs2cs.pending);
      CHECK(first->stats.cmds == 1);
      PROC(CmdEndRendering)(cb);

      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 1 && cdm == 0);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL] ==
            ds_ref_before + 1);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* Depth-only (D32_SFLOAT) and stencil-only (S8_UINT) active tests must be
    * refused immediately at try_defer_draw() with zero mid-pass flushes. */
   for (unsigned which = 0; which < 2; ++which) {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t ds_ref_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL];
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];

      if (which == 0) {
         record_pass(cb, color_views[COL_A], ds_d32_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_NULL_HANDLE,
                     VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                     VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_IMAGE_LAYOUT_UNDEFINED, pipe_d32_less, ds_col_src, 1);
      } else {
         record_pass(cb, color_views[COL_A], VK_NULL_HANDLE,
                     VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                     VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_IMAGE_LAYOUT_UNDEFINED, ds_s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL, pipe_s8_equal,
                     ds_col_src, 1);
      }
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 1 && cdm == 0);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL] ==
            ds_ref_before + 1);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
}

static void
check_adversarial_contrasting_workloads(VkCommandPool pool)
{
   /* A. 0->1->0 oscillation stress loop: 32 passes where draw 1 has untouched
    * D32S8 (deferred) and draw 2 has active depth test (forces mid-pass flush). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];

      for (unsigned it = 0; it < 32; ++it) {
         const VkRenderingAttachmentInfo catt = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = color_views[it & 1 ? COL_B : COL_A],
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingAttachmentInfo datt = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_d32s8_view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = {SIZE, SIZE},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &catt,
            .pDepthAttachment = &datt,
            .pStencilAttachment = &datt,
         };
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipes_d32s8[PIPE_DS_OFF]);
         set_viewport_scissor(cb, SIZE);
         PROC(CmdBindDescriptorSets)
         (cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, 0, 1, &ds_col_src,
          0, NULL);
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         CHECK(cmd->state.fs2cs.pending);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipes_d32s8[PIPE_D_LESS_RO]);
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         CHECK(!cmd->state.fs2cs.pending);
         PROC(CmdEndRendering)(cb);
      }
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(cdm == 0 && vdm == 32);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before + 32);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* B. Active-DS fast-refusal loop (64 passes): zero deferrals, zero mid-pass
    * flushes, zero FS2CS compiles/hits. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits_before = dev->fs2cs.stats.hits;
      const uint64_t flush_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS];
      const uint64_t ds_ref_before =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL];

      for (unsigned it = 0; it < 64; ++it) {
         record_pass(cb, color_views[it & 1 ? COL_B : COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
      }
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(cdm == 0 && vdm == 64);
      CHECK(dev->fs2cs.stats.hits == hits_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS] ==
            flush_before);
      CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL] ==
            ds_ref_before + 64);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* C. Pass-merge preservation on AGX3 in BOTH directions on the same
    * (COL_A, D32S8) targets:
    *  - C1: multi-draw 3D pass -> 1-draw untouched-DS pass merges into VDM
    *  - C2: 1-draw untouched-DS pass -> 1-draw active-DS pass refuses FS2CS
    *        via HK_FS2CS_REFUSE_MERGED and stays in 1 VDM, 0 CDM. */
   if (hk_pass_merge_supported(dev->dev.chip)) {
      {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits_before = dev->fs2cs.stats.hits;

         record_pass(cb, color_views[COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 2);
         record_pass(cb, color_views[COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm);
         CHECK(vdm == 1 && cdm == 0);
         CHECK(dev->fs2cs.stats.hits == hits_before);
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }

      {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits_before = dev->fs2cs.stats.hits;
         const uint64_t merged_before =
            dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_MERGED];

         record_pass(cb, color_views[COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
         record_pass(cb, color_views[COL_A], ds_d32s8_view,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     ds_d32s8_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                     VK_ATTACHMENT_STORE_OP_STORE,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm);
         CHECK(vdm == 1 && cdm == 0);
         CHECK(dev->fs2cs.stats.hits == hits_before);
         CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_MERGED] ==
               merged_before + 1);
         /* Rollback integrity: DS att_bloom and sync_pass_records survive when
          * execute_pending() refuses and replays onto VDM. */
         struct hk_cs *vdm_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         const struct hk_image *ds_hk = hk_image_from_handle(ds_d32s8_img);
         const uint64_t ds_bloom = hk_image_att_bloom(&ds_hk->vk);
         CHECK((vdm_cs->sync.att_bloom & ds_bloom) == ds_bloom);
         bool saw_ds_rec = false;
         util_dynarray_foreach(&cmd->sync_pass_records,
                               struct hk_sync_pass_record, rec) {
            if (rec->fp.image == &ds_hk->vk)
               saw_ds_rec = true;
         }
         CHECK(saw_ds_rec);
         PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      }
   }

   /* D. Aliased D/S safety: VK_IMAGE_CREATE_ALIAS_BIT on D32S8 preserves
    * conservative inexact sync when coalescing across VDM1 -> FS2CS -> VDM2
    * without leaking the untouched aliased DS into cdm_cs->sync.att_bloom. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      record_pass(cb, color_views[COL_C], ds_alias_view,
                  VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_alias_view, VK_ATTACHMENT_LOAD_OP_CLEAR,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
      struct hk_cs *vdm1 =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdm1->type == HK_CS_VDM);
      record_pass(cb, color_views[COL_A], ds_alias_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_alias_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      record_pass(cb, color_views[COL_B], ds_alias_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_alias_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_DS_OFF], ds_col_src, 1);
      hk_fs2cs_release_end(cmd);
      struct hk_cs *cdm_cs = cmd->current_cs.cs;
      CHECK(cdm_cs && cdm_cs->type == HK_CS_CDM);
      CHECK(__atomic_load_n(&hk_image_from_handle(ds_alias_img)->has_va_alias,
                            __ATOMIC_SEQ_CST) != 0);
      const uint64_t expected_color_bloom =
         hk_image_att_bloom(&hk_image_from_handle(color_imgs[COL_A])->vk) |
         hk_image_att_bloom(&hk_image_from_handle(color_imgs[COL_B])->vk);
      CHECK(cdm_cs->sync.att_bloom == expected_color_bloom);
      if (!agx_chip_is_agx3d(dev->dev.chip))
         CHECK(cdm_cs->stats.flushes >= 1);
      record_pass(cb, color_views[COL_C], ds_alias_view,
                  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  ds_alias_view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE,
                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  pipes_d32s8[PIPE_D_LESS_RO], ds_col_src, 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm);
      CHECK(vdm == 2 && cdm == 1);
      struct hk_cs *vdm2 =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(vdm2->type == HK_CS_VDM);
      CHECK(vdm2->sync.dep[HK_SYNC_VDM].cut == vdm1);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);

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
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   CHECK(PROC(CreateSampler)(device, &sampler_info, NULL, &sampler) ==
         VK_SUCCESS);

   const VkImageUsageFlags color_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   for (unsigned i = 0; i < NUM_COLOR; ++i) {
      create_image_2d(COLOR_FORMAT, color_usage, 0, VK_IMAGE_ASPECT_COLOR_BIT,
                      &color_imgs[i], &color_mems[i], &color_views[i],
                      VK_NULL_HANDLE);
   }

   const VkImageUsageFlags ds_usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   create_image_2d(VK_FORMAT_D32_SFLOAT_S8_UINT, ds_usage, 0,
                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                   &ds_d32s8_img, &ds_d32s8_mem, &ds_d32s8_view,
                   VK_NULL_HANDLE);
   const VkImageViewCreateInfo d_view_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ds_d32s8_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &d_view_ci, NULL, &ds_d32s8_d_view) ==
         VK_SUCCESS);
   const VkImageViewCreateInfo s_view_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ds_d32s8_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &s_view_ci, NULL, &ds_d32s8_s_view) ==
         VK_SUCCESS);

   create_image_2d(VK_FORMAT_D32_SFLOAT, ds_usage, 0, VK_IMAGE_ASPECT_DEPTH_BIT,
                   &ds_d32_img, &ds_d32_mem, &ds_d32_view, VK_NULL_HANDLE);
   create_image_2d(VK_FORMAT_S8_UINT, ds_usage, 0, VK_IMAGE_ASPECT_STENCIL_BIT,
                   &ds_s8_img, &ds_s8_mem, &ds_s8_view, VK_NULL_HANDLE);

   /* Two images bound to the same VkDeviceMemory with ALIAS_BIT to exercise
    * has_va_alias / alias_image_render conservative handling. */
   create_image_2d(VK_FORMAT_D32_SFLOAT_S8_UINT, ds_usage,
                   VK_IMAGE_CREATE_ALIAS_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                   &ds_alias_img, &ds_alias_mem, &ds_alias_view,
                   VK_NULL_HANDLE);
   create_image_2d(VK_FORMAT_D32_SFLOAT_S8_UINT, ds_usage,
                   VK_IMAGE_CREATE_ALIAS_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                   &ds_alias_twin, NULL, NULL, ds_alias_mem);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = &sampler,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &dsl_ci, NULL, &dsl) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize psize = {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 4,
   };
   const VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 4,
      .poolSizeCount = 1,
      .pPoolSizes = &psize,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &dp_ci, NULL, &dpool) ==
         VK_SUCCESS);
   const VkDescriptorSetLayout layouts[4] = {dsl, dsl, dsl, dsl};
   VkDescriptorSet sets[4];
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 4,
      .pSetLayouts = layouts,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &dsai, sets) == VK_SUCCESS);
   ds_col_src = sets[0];
   ds_stencil_src = sets[1];
   ds_depth_src = sets[2];
   ds_col_b = sets[3];

   const VkDescriptorImageInfo img_infos[4] = {
      {.imageView = color_views[COL_SRC],
       .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {.imageView = ds_d32s8_s_view,
       .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
      {.imageView = ds_d32s8_d_view,
       .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
      {.imageView = color_views[COL_B],
       .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
   };
   const VkWriteDescriptorSet writes[4] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_col_src,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &img_infos[0]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_stencil_src,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &img_infos[1]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_depth_src,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &img_infos[2]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_col_b,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &img_infos[3]},
   };
   PROC(UpdateDescriptorSets)(device, 4, writes, 0, NULL);

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &pl_ci, NULL, &pipe_layout) ==
         VK_SUCCESS);

   VkShaderModule vs =
      create_shader(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule fs =
      create_shader(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   for (unsigned k = 0; k < NUM_PIPES; ++k) {
      pipes_d32s8[k] = create_ds_pipeline(
         vs, fs, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, k);
   }
   pipe_depthless = create_ds_pipeline(vs, fs, VK_FORMAT_UNDEFINED,
                                       VK_FORMAT_UNDEFINED, PIPE_DS_OFF);
   pipe_d32_off = create_ds_pipeline(vs, fs, VK_FORMAT_D32_SFLOAT,
                                     VK_FORMAT_UNDEFINED, PIPE_DS_OFF);
   pipe_d32_less = create_ds_pipeline(vs, fs, VK_FORMAT_D32_SFLOAT,
                                      VK_FORMAT_UNDEFINED, PIPE_D_LESS_RO);
   pipe_s8_off = create_ds_pipeline(vs, fs, VK_FORMAT_UNDEFINED,
                                    VK_FORMAT_S8_UINT, PIPE_DS_OFF);
   pipe_s8_equal = create_ds_pipeline(vs, fs, VK_FORMAT_UNDEFINED,
                                      VK_FORMAT_S8_UINT, PIPE_S_EQUAL);

   const VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &cp_ci, NULL, &pool) == VK_SUCCESS);

   printf("fs2cs-ds %s: running intended wins, refusals, adversarial tests\n",
          agx_chip_name(dev->dev.chip));
   check_intended_wins(pool);
   check_refusals(pool);
   check_adversarial_contrasting_workloads(pool);
   printf("fs2cs-ds %s: PASS (hits=%" PRIu64 " coalesced=%" PRIu64
          " ds_refused=%" PRIu64 " flushed_midpass=%" PRIu64 ")\n",
          agx_chip_name(dev->dev.chip), dev->fs2cs.stats.hits,
          dev->fs2cs.stats.coalesced,
          dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_DEPTH_STENCIL],
          dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_FLUSHED_MIDPASS]);

   PROC(DestroyCommandPool)(device, pool, NULL);
   for (unsigned k = 0; k < NUM_PIPES; ++k)
      PROC(DestroyPipeline)(device, pipes_d32s8[k], NULL);
   PROC(DestroyPipeline)(device, pipe_depthless, NULL);
   PROC(DestroyPipeline)(device, pipe_d32_off, NULL);
   PROC(DestroyPipeline)(device, pipe_d32_less, NULL);
   PROC(DestroyPipeline)(device, pipe_s8_off, NULL);
   PROC(DestroyPipeline)(device, pipe_s8_equal, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyPipelineLayout)(device, pipe_layout, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroyImageView)(device, ds_alias_view, NULL);
   PROC(DestroyImage)(device, ds_alias_twin, NULL);
   PROC(DestroyImage)(device, ds_alias_img, NULL);
   PROC(FreeMemory)(device, ds_alias_mem, NULL);
   PROC(DestroyImageView)(device, ds_s8_view, NULL);
   PROC(DestroyImage)(device, ds_s8_img, NULL);
   PROC(FreeMemory)(device, ds_s8_mem, NULL);
   PROC(DestroyImageView)(device, ds_d32_view, NULL);
   PROC(DestroyImage)(device, ds_d32_img, NULL);
   PROC(FreeMemory)(device, ds_d32_mem, NULL);
   PROC(DestroyImageView)(device, ds_d32s8_d_view, NULL);
   PROC(DestroyImageView)(device, ds_d32s8_s_view, NULL);
   PROC(DestroyImageView)(device, ds_d32s8_view, NULL);
   PROC(DestroyImage)(device, ds_d32s8_img, NULL);
   PROC(FreeMemory)(device, ds_d32s8_mem, NULL);
   for (unsigned i = 0; i < NUM_COLOR; ++i) {
      PROC(DestroyImageView)(device, color_views[i], NULL);
      PROC(DestroyImage)(device, color_imgs[i], NULL);
      PROC(FreeMemory)(device, color_mems[i], NULL);
   }
   PROC(DestroySampler)(device, sampler, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
