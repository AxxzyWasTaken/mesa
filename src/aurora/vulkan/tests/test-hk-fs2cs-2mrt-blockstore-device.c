/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * End-to-end multi-chip drm-shim device test for AGX3B 2-MRT compressed
 * block-store FS2CS (dual-compressed, mixed compressed/uncompressed, untouched
 * compressed RT1, CDM coalescing, and adversarial contrasting refusals).
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs.h"
#include "hk_fs2cs_2mrt_shaders.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_shader.h"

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

struct dispatch_record {
   struct hk_cs *cs;
   uint16_t imageblock_stride;
   uint16_t nr_gprs;
   uint32_t scratch_size;
   uint32_t spills;
   uint32_t fills;
   uint32_t wg_sz;
   bool g17p;
   bool m5;
};

struct pbe_pack_record {
   uint32_t base_mip_level;
   bool force_uncompressed;
   struct hk_native_pbe_descriptor pbe;
};

static struct dispatch_record recorded[32];
static unsigned recorded_count;
static unsigned replayed_count;
static struct pbe_pack_record pbe_packs[32];
static unsigned pbe_pack_count;

__typeof__(hk_fs2cs_dispatch_m5) __real_hk_fs2cs_dispatch_m5,
   __wrap_hk_fs2cs_dispatch_m5;
__typeof__(hk_fs2cs_dispatch_g17p) __real_hk_fs2cs_dispatch_g17p,
   __wrap_hk_fs2cs_dispatch_g17p;
__typeof__(hk_fs2cs_dispatch_agx2) __real_hk_fs2cs_dispatch_agx2,
   __wrap_hk_fs2cs_dispatch_agx2;
__typeof__(hk_fs2cs_replay_draw) __real_hk_fs2cs_replay_draw,
   __wrap_hk_fs2cs_replay_draw;
__typeof__(hk_image_view_pack_fs2cs_pbe_ex)
   __real_hk_image_view_pack_fs2cs_pbe_ex,
   __wrap_hk_image_view_pack_fs2cs_pbe_ex;

static void
log_dispatch(struct hk_cs *cs, const struct hk_shader *s, uint32_t wg_sz,
             bool g17p, bool m5)
{
   if (recorded_count < ARRAY_SIZE(recorded)) {
      recorded[recorded_count] = (struct dispatch_record){
         .cs = cs,
         .imageblock_stride = s->b.info.imageblock_stride,
         .nr_gprs = s->b.info.nr_gprs,
         .scratch_size = s->b.info.scratch_size,
         .spills = s->b.info.stats.spills,
         .fills = s->b.info.stats.fills,
         .wg_sz = wg_sz,
         .g17p = g17p,
         .m5 = m5,
      };
   }
   recorded_count++;
}

bool
__wrap_hk_fs2cs_dispatch_m5(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s,
                            const struct hk_root_descriptor_table *root_copy,
                            uint64_t root_gpu, uint32_t tiles_x,
                            uint32_t tiles_y, uint32_t wg_sz, void **record_out)
{
   const bool ok = __real_hk_fs2cs_dispatch_m5(
      cmd, cs, s, root_copy, root_gpu, tiles_x, tiles_y, wg_sz, record_out);
   if (ok)
      log_dispatch(cs, s, wg_sz, false, true);
   return ok;
}

bool
__wrap_hk_fs2cs_dispatch_g17p(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              struct hk_shader *s,
                              const struct hk_root_descriptor_table *root_copy,
                              uint64_t root_gpu, uint32_t tiles_x,
                              uint32_t tiles_y, uint32_t wg_sz,
                              void **record_out)
{
   const bool ok = __real_hk_fs2cs_dispatch_g17p(
      cmd, cs, s, root_copy, root_gpu, tiles_x, tiles_y, wg_sz, record_out);
   if (ok)
      log_dispatch(cs, s, wg_sz, true, false);
   return ok;
}

bool
__wrap_hk_fs2cs_dispatch_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              struct hk_shader *s, uint64_t root_gpu,
                              uint32_t tiles_x, uint32_t tiles_y,
                              uint32_t wg_sz, void **record_out)
{
   const bool ok = __real_hk_fs2cs_dispatch_agx2(
      cmd, cs, s, root_gpu, tiles_x, tiles_y, wg_sz, record_out);
   if (ok)
      log_dispatch(cs, s, wg_sz, false, false);
   return ok;
}

void
__wrap_hk_fs2cs_replay_draw(struct hk_cmd_buffer *cmd, bool indexed,
                            uint32_t count, uint32_t first,
                            int32_t vertex_offset, uint32_t first_instance)
{
   replayed_count++;
   __real_hk_fs2cs_replay_draw(cmd, indexed, count, first, vertex_offset,
                               first_instance);
}

bool
__wrap_hk_image_view_pack_fs2cs_pbe_ex(struct hk_device *d,
                                       const struct hk_image_view *view,
                                       bool force_uncompressed,
                                       struct hk_native_pbe_descriptor *out)
{
   const bool ok =
      __real_hk_image_view_pack_fs2cs_pbe_ex(d, view, force_uncompressed, out);
   if (ok && view && out) {
      if (pbe_pack_count < ARRAY_SIZE(pbe_packs)) {
         pbe_packs[pbe_pack_count] = (struct pbe_pack_record){
            .base_mip_level = view->vk.base_mip_level,
            .force_uncompressed = force_uncompressed,
            .pbe = *out,
         };
      }
      pbe_pack_count++;
   }
   return ok;
}

static void
check_gen9_uncomp_tail_pbe(const struct pbe_pack_record *rec,
                           uint32_t expect_level, uint32_t expect_max_level)
{
   CHECK(rec->base_mip_level == expect_level);
   CHECK(rec->force_uncompressed);
   uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
   memcpy(&w0, &rec->pbe.opaque[0], 8);
   memcpy(&w1, &rec->pbe.opaque[2], 8);
   memcpy(&w2, &rec->pbe.opaque[4], 8);
   memcpy(&w3, &rec->pbe.opaque[6], 8);
   CHECK((w0 & (UINT64_C(1) << 59)) == 0);
   CHECK((w0 & (UINT64_C(1) << 58)) != 0);
   CHECK((w1 & (UINT64_C(1) << 63)) != 0);
   CHECK((w2 & ((UINT64_C(1) << 44) - 1)) == 0);
   CHECK(((w2 >> 44) & 0xfu) == expect_level);
   CHECK(((w2 >> 48) & 0xfu) == expect_max_level);
   CHECK(w3 == 0);
}

struct img_slot {
   VkImage img;
   VkImageView view;
   VkDeviceMemory mem;
   bool owns_mem;
   VkFormat format;
   uint32_t width, height;
};

static struct img_slot
create_image_slot(VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                  VkImageTiling tiling, VkImageCreateFlags flags,
                  VkDeviceMemory shared_mem)
{
   struct img_slot s = {
      .format = fmt,
      .width = w,
      .height = h,
   };
   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = flags,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = tiling,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(PROC(CreateImage)(device, &ici, NULL, &s.img) == VK_SUCCESS);

   if (shared_mem != VK_NULL_HANDLE) {
      s.mem = shared_mem;
      s.owns_mem = false;
   } else {
      VkMemoryRequirements req;
      PROC(GetImageMemoryRequirements)(device, s.img, &req);
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = 0,
      };
      CHECK(PROC(AllocateMemory)(device, &mai, NULL, &s.mem) == VK_SUCCESS);
      s.owns_mem = true;
   }
   CHECK(PROC(BindImageMemory)(device, s.img, s.mem, 0) == VK_SUCCESS);

   const VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = s.img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &vci, NULL, &s.view) == VK_SUCCESS);
   return s;
}

static void
destroy_image_slot(struct img_slot *s)
{
   PROC(DestroyImageView)(device, s->view, NULL);
   PROC(DestroyImage)(device, s->img, NULL);
   if (s->owns_mem)
      PROC(FreeMemory)(device, s->mem, NULL);
}

static VkShaderModule
create_shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule mod;
   CHECK(PROC(CreateShaderModule)(device, &ci, NULL, &mod) == VK_SUCCESS);
   return mod;
}

static VkPipeline
create_gfx_pipeline_ex(VkPipelineLayout layout, VkShaderModule vs,
                       VkShaderModule fs, uint32_t att_count,
                       const VkFormat *fmts, VkPrimitiveTopology topo,
                       bool blend_rt0, bool blend_rt1,
                       VkColorComponentFlags mask_rt0,
                       VkColorComponentFlags mask_rt1)
{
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
      .topology = topo,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkColorComponentFlags full_mask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   VkPipelineColorBlendAttachmentState cb_atts[4] = {0};
   for (uint32_t i = 0; i < att_count; ++i) {
      const bool blend = (i == 0 && blend_rt0) || (i == 1 && blend_rt1);
      const VkColorComponentFlags wmask =
         i == 0 ? mask_rt0 : (i == 1 ? mask_rt1 : full_mask);
      cb_atts[i] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = blend ? VK_TRUE : VK_FALSE,
         .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
         .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .colorBlendOp = VK_BLEND_OP_ADD,
         .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
         .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .alphaBlendOp = VK_BLEND_OP_ADD,
         .colorWriteMask = wmask,
      };
   }
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = att_count,
      .pAttachments = cb_atts,
   };
   const VkDynamicState dyn_states[2] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states),
      .pDynamicStates = dyn_states,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = att_count,
      .pColorAttachmentFormats = fmts,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = layout,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static VkPipeline
create_gfx_pipeline(VkPipelineLayout layout, VkShaderModule vs,
                    VkShaderModule fs, uint32_t att_count,
                    const VkFormat *fmts, VkPrimitiveTopology topo,
                    bool blend_rt0, bool blend_rt1)
{
   const VkColorComponentFlags full_mask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   return create_gfx_pipeline_ex(layout, vs, fs, att_count, fmts, topo,
                                 blend_rt0, blend_rt1, full_mask, full_mask);
}

static void
count_streams(VkCommandBuffer cb, unsigned *vdms_out, unsigned *cdms_out)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   unsigned vdms = 0, cdms = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         vdms++;
      else if (cs->type == HK_CS_CDM)
         cdms++;
   }
   *vdms_out = vdms;
   *cdms_out = cdms;
}

static void
record_draw_pass_ops(VkCommandBuffer cb, VkPipeline pipe,
                     VkPipelineLayout layout, VkDescriptorSet set,
                     uint32_t att_count, const VkImageView *views,
                     const VkAttachmentLoadOp *load_ops, VkRect2D render_area,
                     uint32_t vert_count)
{
   VkRenderingAttachmentInfo atts[4] = {0};
   for (uint32_t i = 0; i < att_count; ++i) {
      atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = views[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = load_ops[i],
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render_area,
      .layerCount = 1,
      .colorAttachmentCount = att_count,
      .pColorAttachments = atts,
   };
   const VkViewport vp = {
      .x = (float)render_area.offset.x,
      .y = (float)render_area.offset.y,
      .width = (float)render_area.extent.width,
      .height = (float)render_area.extent.height,
      .maxDepth = 1.0f,
   };
   PROC(CmdBeginRendering)(cb, &ri);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   PROC(CmdSetViewportWithCount)(cb, 1, &vp);
   PROC(CmdSetScissorWithCount)(cb, 1, &render_area);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   PROC(CmdDraw)(cb, vert_count, 1, 0, 0);
   PROC(CmdEndRendering)(cb);
}

static void
record_draw_pass(VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout,
                 VkDescriptorSet set, uint32_t att_count,
                 const VkImageView *views, VkAttachmentLoadOp load_op,
                 VkRect2D render_area, uint32_t vert_count)
{
   VkAttachmentLoadOp ops[4] = {load_op, load_op, load_op, load_op};
   record_draw_pass_ops(cb, pipe, layout, set, att_count, views, ops,
                        render_area, vert_count);
}

static void
emit_color_barrier(VkCommandBuffer cb)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static VkCommandBuffer
begin_cb(VkCommandPool pool)
{
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &ai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   recorded_count = 0;
   replayed_count = 0;
   pbe_pack_count = 0;
   return cb;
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
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&ici, NULL, &instance) == VK_SUCCESS);

#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features.independentBlend = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(IPROC(CreateDevice)(pdev, &dci, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(hk_fs2cs_stats_enabled());

   const bool agx3b = agx_chip_native_agx3(dev->dev.chip);
   const bool agx3b_2mrt =
      agx3b && hk_fs2cs_block_store_max_rts(&dev->dev) >= 2u;
   printf("%s (agx3b=%d 2mrt=%d)\n", agx_chip_name(dev->dev.chip),
          agx3b ? 1 : 0, agx3b_2mrt ? 1 : 0);

   /* Sampled source texture + color attachment targets (compressed & linear). */
   const VkImageUsageFlags comp_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags lin_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   struct img_slot src = create_image_slot(
      VK_FORMAT_R16G16B16A16_SFLOAT, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r11_0 = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r11_1 = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r11_2 = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_f16_4 = create_image_slot(
      VK_FORMAT_R16G16B16A16_SFLOAT, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_f16_4_b = create_image_slot(
      VK_FORMAT_R16G16B16A16_SFLOAT, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_f16_1 = create_image_slot(
      VK_FORMAT_R16_SFLOAT, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot u_f16_4 = create_image_slot(
      VK_FORMAT_R16G16B16A16_SFLOAT, 256, 256, lin_usage,
      VK_IMAGE_TILING_LINEAR, 0, VK_NULL_HANDLE);
   struct img_slot c_f32_4 = create_image_slot(
      VK_FORMAT_R32G32B32A32_SFLOAT, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r11_small = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 128, 128, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r16g16b16a16_unorm = create_image_slot(
      VK_FORMAT_R16G16B16A16_UNORM, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_r8g8 = create_image_slot(
      VK_FORMAT_R8G8_UNORM, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, 0, VK_NULL_HANDLE);
   struct img_slot c_alias0 = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_CREATE_ALIAS_BIT, VK_NULL_HANDLE);
   struct img_slot c_alias1 = create_image_slot(
      VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, comp_usage,
      VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_CREATE_ALIAS_BIT, c_alias0.mem);

   /* Verify target compression states match expectations on AGX3B. */
   if (agx3b) {
      VK_FROM_HANDLE(hk_image, hk_r11, c_r11_0.img);
      VK_FROM_HANDLE(hk_image, hk_f16, c_f16_4.img);
      VK_FROM_HANDLE(hk_image, hk_lin, u_f16_4.img);
      CHECK(hk_r11->planes[0].layout.compressed);
      CHECK(hk_f16->planes[0].layout.compressed);
      CHECK(!hk_lin->planes[0].layout.compressed);
   }

   /* Sampler + descriptor set. */
   VkSampler sampler;
   const VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
   CHECK(PROC(CreateSampler)(device, &sci, NULL, &sampler) == VK_SUCCESS);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayout dsl;
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &dslci, NULL, &dsl) ==
         VK_SUCCESS);

   const VkDescriptorPoolSize pool_sz = {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
   };
   VkDescriptorPool dpool;
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_sz,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &dpci, NULL, &dpool) == VK_SUCCESS);

   VkDescriptorSet dset;
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &dsai, &dset) == VK_SUCCESS);

   const VkDescriptorImageInfo dii = {
      .sampler = sampler,
      .imageView = src.view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &dii,
   };
   PROC(UpdateDescriptorSets)(device, 1, &wds, 0, NULL);

   VkPipelineLayout playout;
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &plci, NULL, &playout) ==
         VK_SUCCESS);

   VkShaderModule mod_vs =
      create_shader_module(hk_fs2cs_2mrt_vert, sizeof(hk_fs2cs_2mrt_vert));
   VkShaderModule mod_fs_light = create_shader_module(
      hk_fs2cs_2mrt_light_frag, sizeof(hk_fs2cs_2mrt_light_frag));
   VkShaderModule mod_fs_rt0 = create_shader_module(
      hk_fs2cs_2mrt_rt0_only_frag, sizeof(hk_fs2cs_2mrt_rt0_only_frag));
   VkShaderModule mod_fs_heavy = create_shader_module(
      hk_fs2cs_2mrt_heavy_frag, sizeof(hk_fs2cs_2mrt_heavy_frag));
   VkShaderModule mod_fs_postgate = create_shader_module(
      hk_fs2cs_2mrt_postgate_frag, sizeof(hk_fs2cs_2mrt_postgate_frag));
   VkShaderModule mod_fs_3mrt = create_shader_module(
      hk_fs2cs_3mrt_light_frag, sizeof(hk_fs2cs_3mrt_light_frag));

   const VkFormat fmts_2r11[2] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
   };
   const VkFormat fmts_f16_4_1[2] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16_SFLOAT,
   };
   const VkFormat fmts_2f16[2] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16G16B16A16_SFLOAT,
   };
   const VkFormat fmts_f16_r11[2] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
   };
   const VkFormat fmts_f32_r11[2] = {
      VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
   };
   const VkFormat fmts_r11_u16[2] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R16G16B16A16_UNORM,
   };
   const VkFormat fmts_r11_r8g8[2] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R8G8_UNORM,
   };
   const VkFormat fmts_3r11[3] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
   };

   VkPipeline p_2r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_2r11_strip = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false, false);
   VkPipeline p_f16_4_1 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_f16_4_1,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_2f16_blend1 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_2f16,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, true);
   VkPipeline p_2f16_mask1 = create_gfx_pipeline_ex(
      playout, mod_vs, mod_fs_light, 2, fmts_2f16,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false,
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT);
   VkPipeline p_postgate_2f16_blend = create_gfx_pipeline(
      playout, mod_vs, mod_fs_postgate, 2, fmts_2f16,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, true);
   VkPipeline p_postgate_2r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_postgate, 2, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_f16_r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_f16_r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_rt0_only_blend0 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_rt0, 2, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, false);
   VkPipeline p_1r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_rt0, 1, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_heavy = create_gfx_pipeline(
      playout, mod_vs, mod_fs_heavy, 2, fmts_2r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_3mrt = create_gfx_pipeline(
      playout, mod_vs, mod_fs_3mrt, 3, fmts_3r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_f32_r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_f32_r11,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_r11_u16 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_r11_u16,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);
   VkPipeline p_r11_r8g8 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, 2, fmts_r11_r8g8,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false);

   VkCommandPool cpool;
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(device, &cpci, NULL, &cpool) == VK_SUCCESS);

   const VkRect2D full256 = {{0, 0}, {256, 256}};
   const VkRect2D full128 = {{0, 0}, {128, 128}};
   const VkRect2D partial = {{8, 8}, {120, 120}};

   /* 1. Intended win: two chained dual-compressed 2-MRT passes (2x R11G11B10F
    * then RGBA16F + R16F, both LOAD) coalesce into ONE CDM stream with ZERO
    * VDM streams, full occupancy (<= 104 GPRs), and zero spills. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v0[2] = {c_r11_0.view, c_r11_1.view};
      const VkImageView v1[2] = {c_f16_4.view, c_f16_1.view};
      record_draw_pass(cb, p_2r11, playout, dset, 2, v0,
                       VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
      emit_color_barrier(cb);
      record_draw_pass(cb, p_f16_4_1, playout, dset, 2, v1,
                       VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_2mrt) {
         /* G15 refuses 2-MRT compressed upfront with zero cold compiles. */
         CHECK(recorded_count == 0);
         CHECK(replayed_count == 0);
         CHECK(vdms == 2);
         CHECK(cdms == 0);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == 0);
      } else {
         CHECK(recorded_count == 2);
         CHECK(replayed_count == 0);
         CHECK(vdms == 0);
         CHECK(cdms == 1);
         CHECK(recorded[0].cs == recorded[1].cs);
         if (agx3b_2mrt) {
            CHECK(recorded[0].g17p && recorded[1].g17p);
            CHECK(recorded[0].wg_sz == 16 && recorded[1].wg_sz == 16);
            CHECK(recorded[0].imageblock_stride == 8);
            CHECK(recorded[1].imageblock_stride == 12);
            for (unsigned i = 0; i < 2; ++i) {
               CHECK(hk_fs2cs_block_store_cs_ok(
                  recorded[i].nr_gprs, recorded[i].scratch_size,
                  recorded[i].spills, recorded[i].fills));
            }
         } else {
            CHECK(recorded[0].m5 && recorded[1].m5);
            CHECK(recorded[0].imageblock_stride == 0 &&
                  recorded[1].imageblock_stride == 0);
         }
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 2. Intended win: mixed compressed + uncompressed 2-MRT (both RT orders,
    * including blended uncompressed RT1) coalesces into CDM with 0 VDM. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v_cu[2] = {c_f16_4.view, u_f16_4.view};
      const VkImageView v_uc[2] = {u_f16_4.view, c_r11_0.view};
      record_draw_pass(cb, p_2f16_blend1, playout, dset, 2, v_cu,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
      emit_color_barrier(cb);
      record_draw_pass(cb, p_f16_r11, playout, dset, 2, v_uc,
                       VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_2mrt) {
         CHECK(recorded_count == 0 && vdms == 2 && cdms == 0);
      } else {
         CHECK(recorded_count == 2);
         CHECK(replayed_count == 0);
         CHECK(vdms == 0);
         CHECK(cdms == 1);
         if (agx3b_2mrt) {
            CHECK(recorded[0].g17p && recorded[1].g17p);
            CHECK(recorded[0].imageblock_stride == 8);
            CHECK(recorded[1].imageblock_stride == 4);
            for (unsigned i = 0; i < 2; ++i) {
               CHECK(hk_fs2cs_block_store_cs_ok(
                  recorded[i].nr_gprs, recorded[i].scratch_size,
                  recorded[i].spills, recorded[i].fills));
            }
         }
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 3. Intended win: untouched compressed RT1 (FS writes only RT0 with blend,
    * RT1 LOAD/unwritten) takes 4B single-RT imageblock stride and 0 VDM.
    * Use 128x128 renderArea so standalone AGX3D (<= 32k px) also exercises CDM. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v[2] = {c_r11_0.view, c_r11_1.view};
      record_draw_pass(cb, p_rt0_only_blend0, playout, dset, 2, v,
                       VK_ATTACHMENT_LOAD_OP_LOAD, full128, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_2mrt) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      } else {
         CHECK(recorded_count == 1);
         CHECK(replayed_count == 0);
         CHECK(vdms == 0);
         if (agx3b_2mrt) {
            CHECK(recorded[0].g17p);
            CHECK(recorded[0].imageblock_stride == 4);
            CHECK(hk_fs2cs_block_store_cs_ok(
               recorded[0].nr_gprs, recorded[0].scratch_size,
               recorded[0].spills, recorded[0].fills));
         }
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 4. Adversarial: high-GPR 2-MRT FS refused on AGX3B (no occupancy cliff /
    * zero spills, stays cleanly on VDM). */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v[2] = {c_r11_0.view, c_r11_1.view};
      record_draw_pass(cb, p_heavy, playout, dset, 2, v,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, full128, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0);
         CHECK(vdms == 1);
         CHECK(cdms == 0);
      } else {
         CHECK(recorded_count == 1 && vdms == 0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 5. Adversarial: 3-RT compressed refused on AGX3B, admitted on M5/G18G. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v[3] = {c_r11_0.view, c_r11_1.view, c_r11_2.view};
      record_draw_pass(cb, p_3mrt, playout, dset, 3, v,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, full128, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      } else {
         CHECK(recorded_count == 1 && vdms == 0 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 6. Adversarial: >16B total stride (RGBA32F + R11G11B10F), aliased VA
    * images, mismatched extents, unsupported format (R16G16B16A16_UNORM), and
    * unaligned partial renderArea 4-vert strip all refused on AGX3B. */
   if (agx3b_2mrt) {
      /* >16B stride */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_f32_4.view, c_r11_0.view};
         record_draw_pass(cb, p_f32_r11, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      /* Aliased VA images */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_alias0.view, c_alias1.view};
         record_draw_pass(cb, p_2r11, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      /* Mismatched extents (256x256 + 128x128) */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_r11_0.view, c_r11_small.view};
         record_draw_pass(cb, p_2r11, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full128, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      /* Unsupported compressed format on RT1 (R16G16B16A16_UNORM) */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_r11_0.view, c_r16g16b16a16_unorm.view};
         record_draw_pass(cb, p_r11_u16, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      /* Supported 2-channel 8-bit compressed format on RT1 (R8G8_UNORM):
       * R11G11B10F (4B) + R8G8_UNORM (4B padded slot) = 8B total stride. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_r11_0.view, c_r8g8.view};
         record_draw_pass(cb, p_r11_r8g8, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && vdms == 0 && cdms == 1 &&
               recorded[0].imageblock_stride == 8);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      /* Unaligned partial renderArea: 4-vert strip refused, 3-vert admitted */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_r11_0.view, c_r11_1.view};
         record_draw_pass(cb, p_2r11_strip, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, partial, 4);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      {
         VkCommandBuffer cb = begin_cb(cpool);
         const VkImageView v[2] = {c_r11_0.view, c_r11_1.view};
         record_draw_pass(cb, p_2r11, playout, dset, 2, v,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, partial, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && vdms == 0 &&
               recorded[0].imageblock_stride == 8);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
   }

   /* 7. Adversarial cache oscillation: alternate 1-RT compressed, 2-MRT dual
    * compressed, and 2-MRT mixed compressed/uncompressed 6 times; after the
    * first warm pass, zero recompiles occur and every dispatch preserves its
    * exact imageblock_stride. */
   {
      const VkImageView v1rt[1] = {c_r11_0.view};
      const VkImageView v2dual[2] = {c_r11_0.view, c_r11_1.view};
      const VkImageView v2mix[2] = {u_f16_4.view, c_r11_0.view};
      const unsigned expect_per_iter = (agx3b && !agx3b_2mrt) ? 1u : 3u;

      /* Warm once so all admitted variants are in cache. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_1r11, playout, dset, 1, v1rt,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         emit_color_barrier(cb);
         record_draw_pass(cb, p_2r11, playout, dset, 2, v2dual,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         emit_color_barrier(cb);
         record_draw_pass(cb, p_f16_r11, playout, dset, 2, v2mix,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         CHECK(recorded_count == expect_per_iter);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      const uint64_t compiled_before =
         p_atomic_read(&dev->fs2cs.stats.compiled);
      const uint64_t hits_before = p_atomic_read(&dev->fs2cs.stats.cache_hits);

      for (unsigned iter = 0; iter < 6; ++iter) {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_1r11, playout, dset, 1, v1rt,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         emit_color_barrier(cb);
         record_draw_pass(cb, p_2r11, playout, dset, 2, v2dual,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         emit_color_barrier(cb);
         record_draw_pass(cb, p_f16_r11, playout, dset, 2, v2mix,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         CHECK(recorded_count == expect_per_iter);
         if (agx3b_2mrt) {
            CHECK(recorded[0].imageblock_stride == 4);
            CHECK(recorded[1].imageblock_stride == 8);
            CHECK(recorded[2].imageblock_stride == 4);
         } else if (agx3b) {
            CHECK(recorded[0].imageblock_stride == 4);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      const uint64_t compiled_after = p_atomic_read(&dev->fs2cs.stats.compiled);
      const uint64_t hits_after = p_atomic_read(&dev->fs2cs.stats.cache_hits);
      CHECK(compiled_after == compiled_before);
      CHECK(hits_after == hits_before + 6u * expect_per_iter);
   }

   /* 8. Additional AGX3B 2-MRT coverage: CLEAR+CLEAR, mixed CLEAR+LOAD, mixed
    * partial colorWriteMask on uncompressed RT1, and DONT_CARE+unwritten RT1
    * (must NOT be treated as a no-op -> takes full 8B stride). */
   if (agx3b_2mrt) {
      VkCommandBuffer cb = begin_cb(cpool);
      const VkImageView v_2r11[2] = {c_r11_0.view, c_r11_1.view};
      const VkImageView v_cu[2] = {c_f16_4.view, u_f16_4.view};
      const VkAttachmentLoadOp ops_clear_load[2] = {
         VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_LOAD_OP_LOAD,
      };
      const VkAttachmentLoadOp ops_load_dc[2] = {
         VK_ATTACHMENT_LOAD_OP_LOAD,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      };
      record_draw_pass(cb, p_2r11, playout, dset, 2, v_2r11,
                       VK_ATTACHMENT_LOAD_OP_CLEAR, full256, 3);
      emit_color_barrier(cb);
      record_draw_pass_ops(cb, p_2r11, playout, dset, 2, v_2r11, ops_clear_load,
                           full256, 3);
      emit_color_barrier(cb);
      record_draw_pass(cb, p_2f16_mask1, playout, dset, 2, v_cu,
                       VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
      emit_color_barrier(cb);
      record_draw_pass_ops(cb, p_rt0_only_blend0, playout, dset, 2, v_2r11,
                           ops_load_dc, full256, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      CHECK(recorded_count == 4);
      CHECK(replayed_count == 0);
      CHECK(vdms == 0 && cdms == 1);
      CHECK(recorded[0].imageblock_stride == 8);
      CHECK(recorded[1].imageblock_stride == 8);
      CHECK(recorded[2].imageblock_stride == 8);
      CHECK(recorded[3].imageblock_stride == 8);
      for (unsigned i = 0; i < 4; ++i) {
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[i].nr_gprs, recorded[i].scratch_size,
            recorded[i].spills, recorded[i].fills));
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 9. Adversarial M1: FS passes the <= 32 FS GPR pre-gate, yet its 2x RGBA16F
    * LOAD+blended 4-quadrant CS exceeds 104 GPRs. Pass 1 compiles once and
    * replays to VDM; passes 2..4 must be refused upfront in try_defer_draw()
    * with ZERO additional compiles, ZERO cache lookups, and ZERO replays. The
    * same FS on a cheaper 2x R11G11B10F CLEAR pass must still coalesce. */
   if (agx3b_2mrt) {
      const VkImageView v_2f16[2] = {c_f16_4.view, c_f16_4_b.view};
      const VkImageView v_2r11[2] = {c_r11_0.view, c_r11_1.view};

      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      const uint64_t hits0 = p_atomic_read(&dev->fs2cs.stats.cache_hits);
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_2f16_blend, playout, dset, 2, v_2f16,
                          VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && replayed_count == 1 && vdms == 1 &&
               cdms == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      const uint64_t comp1 = p_atomic_read(&dev->fs2cs.stats.compiled);
      const uint64_t hits1 = p_atomic_read(&dev->fs2cs.stats.cache_hits);
      CHECK(comp1 == comp0 + 1);
      CHECK(hits1 == hits0);

      for (unsigned iter = 0; iter < 3; ++iter) {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_2f16_blend, playout, dset, 2, v_2f16,
                          VK_ATTACHMENT_LOAD_OP_LOAD, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && replayed_count == 0 && vdms == 1 &&
               cdms == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp1);
      CHECK(p_atomic_read(&dev->fs2cs.stats.cache_hits) == hits1);

      /* The rejection signature must NOT suppress a cheaper pass shape using
       * the exact same fragment shader. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_2r11, playout, dset, 2, v_2r11,
                          VK_ATTACHMENT_LOAD_OP_CLEAR, full256, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
               cdms == 1 && recorded[0].imageblock_stride == 8);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
   }

   /* 10. Per-level uncompressed tail mips on 256x128 9-mip compressed images:
    * verify fs2cs_prepare_draw() wires force_uncompressed into
    * hk_image_view_pack_fs2cs_pbe_ex() end-to-end across AGX3B (G15/G16/G17P)
    * and preserves native compressed PBEs on M5/M6 (G17S/G18G). */
   {
      VkImage mip_imgs[3] = {VK_NULL_HANDLE};
      VkDeviceMemory mip_mems[3] = {VK_NULL_HANDLE};
      VkImageView mip_v0[3] = {VK_NULL_HANDLE};
      VkImageView mip_v3[3] = {VK_NULL_HANDLE};
      VkImageView mip_v4[3] = {VK_NULL_HANDLE};
      VkImageView mip_v5[3] = {VK_NULL_HANDLE};
      for (unsigned i = 0; i < 3; ++i) {
         const VkImageCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
            .extent = {256, 128, 1},
            .mipLevels = 9,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = comp_usage,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         };
         CHECK(PROC(CreateImage)(device, &ici, NULL, &mip_imgs[i]) ==
               VK_SUCCESS);
         VkMemoryRequirements req;
         PROC(GetImageMemoryRequirements)(device, mip_imgs[i], &req);
         const VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = 0,
         };
         CHECK(PROC(AllocateMemory)(device, &mai, NULL, &mip_mems[i]) ==
               VK_SUCCESS);
         CHECK(PROC(BindImageMemory)(device, mip_imgs[i], mip_mems[i], 0) ==
               VK_SUCCESS);
         const uint32_t lvls[4] = {0, 3, 4, 5};
         VkImageView *dst_views[4] = {
            &mip_v0[i], &mip_v3[i], &mip_v4[i], &mip_v5[i],
         };
         for (unsigned k = 0; k < 4; ++k) {
            const VkImageViewCreateInfo vci = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = mip_imgs[i],
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, lvls[k], 1, 0, 1},
            };
            CHECK(PROC(CreateImageView)(device, &vci, NULL, dst_views[k]) ==
                  VK_SUCCESS);
         }
         VK_FROM_HANDLE(hk_image, hk_m, mip_imgs[i]);
         CHECK(hk_m->planes[0].layout.compressed);
         CHECK(ail_is_level_logically_compressed(&hk_m->planes[0].layout, 0));
         CHECK(ail_is_level_logically_compressed(&hk_m->planes[0].layout, 3));
         CHECK(!ail_is_level_logically_compressed(&hk_m->planes[0].layout, 4));
         CHECK(!ail_is_level_logically_compressed(&hk_m->planes[0].layout, 5));
      }

      const VkRect2D area_l0 = {{0, 0}, {256, 128}};
      const VkRect2D area_l4 = {{0, 0}, {16, 8}};
      const VkRect2D area_l5 = {{0, 0}, {8, 4}};

      /* 10a. Level 0 (compressed) vs level 4 (16x8 narrow tail) and level 5
       * (8x4 tail) on 1-RT: AGX3B uses block-store on level 0 and scalar
       * force_uncompressed=true PBE on levels 4 and 5; M5/M6 keep
       * force_uncompressed=false across all levels. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_1r11, playout, dset, 1, &mip_v0[0],
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, area_l0, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
               cdms == 1);
         if (agx3b) {
            CHECK(recorded[0].imageblock_stride > 0 && recorded[0].wg_sz == 16);
            CHECK(pbe_pack_count == 0);
         } else {
            CHECK(recorded[0].imageblock_stride == 0);
            CHECK(pbe_pack_count == 1 && !pbe_packs[0].force_uncompressed);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      const uint32_t expect_scalar_wg =
         hk_compute_preamble_enabled(&dev->dev) ? 8u : 16u;
      const VkImageView tail_views[2] = {mip_v4[0], mip_v5[0]};
      const VkRect2D tail_areas[2] = {area_l4, area_l5};
      const uint32_t tail_lvls[2] = {4, 5};
      for (unsigned t = 0; t < 2; ++t) {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_1r11, playout, dset, 1, &tail_views[t],
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, tail_areas[t], 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
               cdms == 1);
         CHECK(recorded[0].imageblock_stride == 0 &&
               recorded[0].wg_sz == expect_scalar_wg);
         CHECK(pbe_pack_count == 1);
         if (agx3b)
            check_gen9_uncomp_tail_pbe(&pbe_packs[0], tail_lvls[t], 8);
         else
            CHECK(!pbe_packs[0].force_uncompressed);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* 10b. Heavy 2-MRT (>32 GPRs) and 3-RT on narrow 16x8 tail mip (level 4):
       * admitted as scalar FS2CS on all 5 chips (including G15), with
       * force_uncompressed=true Gen9 PBEs on AGX3B. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_heavy, playout, dset, 2, mip_v4,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, area_l4, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
               cdms == 1);
         CHECK(recorded[0].imageblock_stride == 0 &&
               recorded[0].wg_sz == expect_scalar_wg);
         CHECK(pbe_pack_count == 2);
         for (unsigned i = 0; i < 2; ++i) {
            if (agx3b)
               check_gen9_uncomp_tail_pbe(&pbe_packs[i], 4, 8);
            else
               CHECK(!pbe_packs[i].force_uncompressed);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_3mrt, playout, dset, 3, mip_v4,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, area_l4, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
               cdms == 1);
         CHECK(recorded[0].imageblock_stride == 0 &&
               recorded[0].wg_sz == expect_scalar_wg);
         CHECK(pbe_pack_count == 3);
         for (unsigned i = 0; i < 3; ++i) {
            if (agx3b)
               check_gen9_uncomp_tail_pbe(&pbe_packs[i], 4, 8);
            else
               CHECK(!pbe_packs[i].force_uncompressed);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* 10c. 2-MRT compressed no-op (RT1 level 3 unwritten + LOAD) paired with
       * written blended narrow tail mip (RT0 level 4): G16/G17P admit scalar
       * FS2CS with force_uncompressed=true on RT0 and eot on no-op RT1; G15
       * refuses upfront; M5/M6 admit with force_uncompressed=false. */
      {
         const VkImageView v_tail_noop[2] = {mip_v4[0], mip_v3[1]};
         const VkAttachmentLoadOp ops_dc_load[2] = {
            VK_ATTACHMENT_LOAD_OP_LOAD,
            VK_ATTACHMENT_LOAD_OP_LOAD,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass_ops(cb, p_rt0_only_blend0, playout, dset, 2,
                              v_tail_noop, ops_dc_load, area_l4, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (agx3b && !agx3b_2mrt) {
            CHECK(recorded_count == 0 && replayed_count == 0 && vdms == 1 &&
                  cdms == 0);
         } else {
            CHECK(recorded_count == 1 && replayed_count == 0 && vdms == 0 &&
                  cdms == 1);
            CHECK(recorded[0].imageblock_stride == 0 &&
                  recorded[0].wg_sz == 16);
            if (agx3b) {
               CHECK(pbe_pack_count == 1);
               check_gen9_uncomp_tail_pbe(&pbe_packs[0], 4, 8);
            } else {
               CHECK(pbe_pack_count == 2);
               CHECK(!pbe_packs[0].force_uncompressed &&
                     !pbe_packs[1].force_uncompressed);
            }
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      for (unsigned i = 0; i < 3; ++i) {
         PROC(DestroyImageView)(device, mip_v5[i], NULL);
         PROC(DestroyImageView)(device, mip_v4[i], NULL);
         PROC(DestroyImageView)(device, mip_v3[i], NULL);
         PROC(DestroyImageView)(device, mip_v0[i], NULL);
         PROC(DestroyImage)(device, mip_imgs[i], NULL);
         PROC(FreeMemory)(device, mip_mems[i], NULL);
      }
   }

   PROC(DestroyCommandPool)(device, cpool, NULL);
   PROC(DestroyPipeline)(device, p_2r11, NULL);
   PROC(DestroyPipeline)(device, p_2r11_strip, NULL);
   PROC(DestroyPipeline)(device, p_f16_4_1, NULL);
   PROC(DestroyPipeline)(device, p_2f16_blend1, NULL);
   PROC(DestroyPipeline)(device, p_2f16_mask1, NULL);
   PROC(DestroyPipeline)(device, p_postgate_2f16_blend, NULL);
   PROC(DestroyPipeline)(device, p_postgate_2r11, NULL);
   PROC(DestroyPipeline)(device, p_f16_r11, NULL);
   PROC(DestroyPipeline)(device, p_rt0_only_blend0, NULL);
   PROC(DestroyPipeline)(device, p_1r11, NULL);
   PROC(DestroyPipeline)(device, p_heavy, NULL);
   PROC(DestroyPipeline)(device, p_3mrt, NULL);
   PROC(DestroyPipeline)(device, p_f32_r11, NULL);
   PROC(DestroyPipeline)(device, p_r11_u16, NULL);
   PROC(DestroyPipeline)(device, p_r11_r8g8, NULL);
   PROC(DestroyShaderModule)(device, mod_vs, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_light, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_rt0, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_heavy, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_postgate, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_3mrt, NULL);
   PROC(DestroyPipelineLayout)(device, playout, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   destroy_image_slot(&c_alias1);
   destroy_image_slot(&c_alias0);
   destroy_image_slot(&c_r16g16b16a16_unorm);
   destroy_image_slot(&c_r8g8);
   destroy_image_slot(&c_r11_small);
   destroy_image_slot(&c_f32_4);
   destroy_image_slot(&u_f16_4);
   destroy_image_slot(&c_f16_1);
   destroy_image_slot(&c_f16_4_b);
   destroy_image_slot(&c_f16_4);
   destroy_image_slot(&c_r11_2);
   destroy_image_slot(&c_r11_1);
   destroy_image_slot(&c_r11_0);
   destroy_image_slot(&src);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
