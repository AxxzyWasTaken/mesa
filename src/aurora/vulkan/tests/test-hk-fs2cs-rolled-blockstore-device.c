/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * End-to-end multi-chip drm-shim device test for AGX3B >48-GPR 1-RT compressed
 * block-store FS2CS with rolled quadrant loops on compute-CProg chips:
 * coalescing admission, tiny standalone admission, large standalone refusal
 * before compile, 4-vertex strip support, G15 non-regression, >104-GPR pre-gate
 * refusal, and post-compile rejection caching.
 */
#include "hk_agx3b_compression.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs.h"
#include "hk_fs2cs_rolled_shaders.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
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

static struct dispatch_record recorded[32];
static unsigned recorded_count;
static unsigned replayed_count;

__typeof__(hk_fs2cs_dispatch_m5) __real_hk_fs2cs_dispatch_m5,
   __wrap_hk_fs2cs_dispatch_m5;
__typeof__(hk_fs2cs_dispatch_g17p) __real_hk_fs2cs_dispatch_g17p,
   __wrap_hk_fs2cs_dispatch_g17p;
__typeof__(hk_fs2cs_dispatch_agx2) __real_hk_fs2cs_dispatch_agx2,
   __wrap_hk_fs2cs_dispatch_agx2;
__typeof__(hk_fs2cs_replay_draw) __real_hk_fs2cs_replay_draw,
   __wrap_hk_fs2cs_replay_draw;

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

struct img_slot {
   VkImage img;
   VkImageView view;
   VkDeviceMemory mem;
   VkFormat format;
   uint32_t width, height;
};

static struct img_slot
create_image_slot(VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage)
{
   struct img_slot s = {.format = fmt, .width = w, .height = h};
   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(PROC(CreateImage)(device, &ici, NULL, &s.img) == VK_SUCCESS);

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, s.img, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = 0,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &s.mem) == VK_SUCCESS);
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
create_gfx_pipeline_opts(VkPipelineLayout layout, VkShaderModule vs,
                         VkShaderModule fs, VkFormat fmt,
                         VkPrimitiveTopology topo, bool blend,
                         VkPipelineCreateFlags flags, bool prim_restart,
                         uint32_t vp_count)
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
      .primitiveRestartEnable = prim_restart ? VK_TRUE : VK_FALSE,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = vp_count,
      .scissorCount = vp_count,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState att = {
      .blendEnable = blend ? VK_TRUE : VK_FALSE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
   };
   const VkDynamicState dyn_states[2] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   const VkPipelineRenderingCreateInfo rci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rci,
      .flags = flags,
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
create_gfx_pipeline_ex(VkPipelineLayout layout, VkShaderModule vs,
                       VkShaderModule fs, VkFormat fmt,
                       VkPrimitiveTopology topo, bool blend,
                       VkPipelineCreateFlags flags)
{
   return create_gfx_pipeline_opts(layout, vs, fs, fmt, topo, blend, flags,
                                   false, 1);
}

static VkPipeline
create_gfx_pipeline(VkPipelineLayout layout, VkShaderModule vs,
                    VkShaderModule fs, VkFormat fmt, VkPrimitiveTopology topo,
                    bool blend)
{
   return create_gfx_pipeline_ex(layout, vs, fs, fmt, topo, blend, 0);
}

static VkPipeline
create_comp_pipeline(VkPipelineLayout layout, VkShaderModule cs)
{
   const VkComputePipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = cs,
            .pName = "main",
         },
      .layout = layout,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                      &pipe) == VK_SUCCESS);
   return pipe;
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
   return cb;
}

static void
record_barrier_cs_to_fs(VkCommandBuffer cb, VkImage img)
{
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
record_barrier_att_to_fs(VkCommandBuffer cb, VkImage img)
{
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
record_draw_pass_ex(VkCommandBuffer cb, VkPipeline pipe,
                    VkPipelineLayout layout, VkDescriptorSet dset,
                    VkImageView view, VkAttachmentLoadOp load_op,
                    VkExtent2D ext, uint32_t verts, uint32_t instances)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, ext},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &ri);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &dset, 0, NULL);
   const VkViewport vp = {0.0f, 0.0f, (float)ext.width, (float)ext.height,
                          0.0f, 1.0f};
   const VkRect2D sc = {{0, 0}, ext};
   PROC(CmdSetViewport)(cb, 0, 1, &vp);
   PROC(CmdSetScissor)(cb, 0, 1, &sc);
   PROC(CmdDraw)(cb, verts, instances, 0, 0);
   PROC(CmdEndRendering)(cb);
}

static void
record_draw_pass(VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout,
                 VkDescriptorSet dset, VkImageView view,
                 VkAttachmentLoadOp load_op, VkExtent2D ext, uint32_t verts)
{
   record_draw_pass_ex(cb, pipe, layout, dset, view, load_op, ext, verts, 1);
}

static void
count_streams(VkCommandBuffer cb, unsigned *vdms, unsigned *cdms)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   *vdms = 0;
   *cdms = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         (*cdms)++;
      else if (cs->type == HK_CS_VDM)
         (*vdms)++;
   }
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE,
                                                      "vkCreateInstance");
   CHECK(create_instance != NULL);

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

   PFN_vkGetInstanceProcAddr gipa =
      (PFN_vkGetInstanceProcAddr)vk_icdGetInstanceProcAddr(
         instance, "vkGetInstanceProcAddr");
   CHECK(gipa != NULL);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))

   uint32_t pdev_count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &pdev_count, &pdev) ==
         VK_SUCCESS);
   CHECK(pdev_count == 1);

   uint32_t ext_count = 0;
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &ext_count,
                                                   NULL) == VK_SUCCESS);
   VkExtensionProperties *exts = calloc(ext_count, sizeof(*exts));
   CHECK(exts != NULL);
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &ext_count,
                                                   exts) == VK_SUCCESS);
   bool desc_buf_supported = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      if (!strcmp(exts[i].extensionName,
                  VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
         desc_buf_supported = true;
         break;
      }
   }
   free(exts);

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceDescriptorBufferFeaturesEXT fdb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = desc_buf_supported ? &fdb : NULL,
      .bufferDeviceAddress = desc_buf_supported ? VK_TRUE : VK_FALSE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *desc_buf_ext = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = desc_buf_supported ? 1 : 0,
      .ppEnabledExtensionNames = &desc_buf_ext,
   };
   CHECK(IPROC(CreateDevice)(pdev, &dci, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const enum agx_chip chip = dev->dev.chip;
   const bool agx3b = agx_chip_native_agx3(chip);
   const bool agx3b_cprog = agx3b && agx_dev_native_compute_preamble(&dev->dev);
   const bool m5_pbe = hk_chip_supports_compressed_storage_pbe(chip);

   /* Shared images. */
   const VkImageUsageFlags rt_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   struct img_slot src_tex =
      create_image_slot(VK_FORMAT_R8G8B8A8_UNORM, 64, 64,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
   struct img_slot cs_out =
      create_image_slot(VK_FORMAT_R8G8B8A8_UNORM, 64, 64,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
   struct img_slot rt_small =
      create_image_slot(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 128, 64, rt_usage);
   struct img_slot rt_small_f16 =
      create_image_slot(VK_FORMAT_R16G16B16A16_SFLOAT, 128, 64, rt_usage);
   struct img_slot rt_large_a =
      create_image_slot(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 864, 558, rt_usage);
   struct img_slot rt_large_b =
      create_image_slot(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 864, 558, rt_usage);
   struct img_slot rt_srgb_0 =
      create_image_slot(VK_FORMAT_R8G8B8A8_SRGB, 128, 128, rt_usage);
   struct img_slot rt_srgb_1 =
      create_image_slot(VK_FORMAT_R8G8B8A8_SRGB, 128, 128, rt_usage);
   struct img_slot rt_srgb_2 =
      create_image_slot(VK_FORMAT_R8G8B8A8_SRGB, 128, 128, rt_usage);

   if (agx3b) {
      CHECK(hk_image_from_handle(rt_small.img)->planes[0].layout.compressed);
      CHECK(hk_image_from_handle(rt_large_a.img)->planes[0].layout.compressed);
      CHECK(hk_image_from_handle(rt_srgb_0.img)->planes[0].layout.compressed);
   }

   VkSampler sampler;
   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
   };
   CHECK(PROC(CreateSampler)(device, &sci, NULL, &sampler) == VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dslb[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   VkDescriptorSetLayout dsl;
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = dslb,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &dslci, NULL, &dsl) ==
         VK_SUCCESS);

   const VkDescriptorPoolSize dps[2] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
   };
   VkDescriptorPool dpool;
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 2,
      .pPoolSizes = dps,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &dpci, NULL, &dpool) == VK_SUCCESS);

   VkDescriptorSet dset_cs, dset_fs;
   const VkDescriptorSetLayout dsls[2] = {dsl, dsl};
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 2,
      .pSetLayouts = dsls,
   };
   VkDescriptorSet dsets[2];
   CHECK(PROC(AllocateDescriptorSets)(device, &dsai, dsets) == VK_SUCCESS);
   dset_cs = dsets[0];
   dset_fs = dsets[1];

   const VkDescriptorImageInfo di_src = {
      .sampler = sampler,
      .imageView = src_tex.view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo di_cs_out_s = {
      .imageView = cs_out.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorImageInfo di_cs_out_r = {
      .sampler = sampler,
      .imageView = cs_out.view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet wds[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset_cs,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &di_src,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset_cs,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &di_cs_out_s,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset_fs,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &di_cs_out_r,
      },
   };
   PROC(UpdateDescriptorSets)(device, 3, wds, 0, NULL);

   VkPipelineLayout playout;
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &plci, NULL, &playout) ==
         VK_SUCCESS);

   VkShaderModule mod_vs = create_shader_module(hk_fs2cs_rolled_vert,
                                                sizeof(hk_fs2cs_rolled_vert));
   VkShaderModule mod_cs = create_shader_module(
      hk_fs2cs_rolled_prep_comp, sizeof(hk_fs2cs_rolled_prep_comp));
   VkShaderModule mod_fs_light = create_shader_module(
      hk_fs2cs_rolled_light_frag, sizeof(hk_fs2cs_rolled_light_frag));
   VkShaderModule mod_fs_tap9 = create_shader_module(
      hk_fs2cs_rolled_tap9_frag, sizeof(hk_fs2cs_rolled_tap9_frag));
   VkShaderModule mod_fs_postgate = create_shader_module(
      hk_fs2cs_rolled_postgate_frag, sizeof(hk_fs2cs_rolled_postgate_frag));
   VkShaderModule mod_fs_over104 = create_shader_module(
      hk_fs2cs_rolled_over104_frag, sizeof(hk_fs2cs_rolled_over104_frag));

   VkPipeline p_comp = create_comp_pipeline(playout, mod_cs);
   VkPipeline p_light = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
   VkPipeline p_tap9 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_tap9, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
   VkPipeline p_tap9_strip = create_gfx_pipeline(
      playout, mod_vs, mod_fs_tap9, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false);
   VkPipeline p_postgate_f16_blend = create_gfx_pipeline(
      playout, mod_vs, mod_fs_postgate, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
   VkPipeline p_postgate_r11 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_postgate, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
   VkPipeline p_over104 = create_gfx_pipeline(
      playout, mod_vs, mod_fs_over104, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
   VkPipeline p_srgb_blend = create_gfx_pipeline(
      playout, mod_vs, mod_fs_light, VK_FORMAT_R8G8B8A8_SRGB,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
   VkPipeline p_srgb_tap9_blend = create_gfx_pipeline(
      playout, mod_vs, mod_fs_tap9, VK_FORMAT_R8G8B8A8_SRGB,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
   VkPipeline p_srgb_pr_list = create_gfx_pipeline_opts(
      playout, mod_vs, mod_fs_light, VK_FORMAT_R8G8B8A8_SRGB,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, 0, true, 2);
   VkPipeline p_srgb_pr_strip = create_gfx_pipeline_opts(
      playout, mod_vs, mod_fs_light, VK_FORMAT_R8G8B8A8_SRGB,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, true, 0, true, 2);

   /* Small host-visible index buffer containing:
    * - [0..5]   6-vert TRIANGLE_LIST quad ({0, 1, 2, 2, 1, 3})
    * - [6..11]  6-vert TRIANGLE_LIST with 0xFFFF restart sentinel in tri 1
    * - [12..15] 4-vert TRIANGLE_STRIP quad ({0, 1, 2, 3})
    * - [16..24] 9-vert multi-tri TRIANGLE_STRIP with 0xFFFF restart sentinel */
   VkBuffer idx_buf = VK_NULL_HANDLE;
   VkDeviceMemory idx_mem = VK_NULL_HANDLE;
   {
      const uint16_t indices[25] = {
         0, 1, 2, 2, 1, 3,
         0, 1, 2, 0xffffu, 1, 3,
         0, 1, 2, 3,
         0, 1, 2, 3, 0xffffu, 0, 1, 2, 3,
      };
      const VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(indices),
         .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
      };
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &idx_buf) == VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, idx_buf, &req);
      const struct hk_physical_device *hk_pdev = hk_device_physical(dev);
      uint32_t mtype = 0;
      while (!(req.memoryTypeBits & BITFIELD_BIT(mtype)) ||
             !(hk_pdev->mem_types[mtype].propertyFlags &
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
         ++mtype;
         CHECK(mtype < hk_pdev->mem_type_count);
      }
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = mtype,
      };
      CHECK(PROC(AllocateMemory)(device, &mai, NULL, &idx_mem) == VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, idx_buf, idx_mem, 0) == VK_SUCCESS);
      void *map = NULL;
      CHECK(PROC(MapMemory)(device, idx_mem, 0, sizeof(indices), 0, &map) ==
            VK_SUCCESS);
      memcpy(map, indices, sizeof(indices));
      PROC(UnmapMemory)(device, idx_mem);
   }

   /* Optional VK_EXT_descriptor_buffer resources for multi-draw FS2CS test. */
   VkDescriptorSetLayout dsl_db = VK_NULL_HANDLE;
   VkPipelineLayout playout_db = VK_NULL_HANDLE;
   VkPipeline p_srgb_blend_db = VK_NULL_HANDLE;
   VkBuffer db_buf = VK_NULL_HANDLE;
   VkDeviceMemory db_mem = VK_NULL_HANDLE;
   VkDescriptorBufferBindingInfoEXT db_binding = {0};
   VkDeviceSize db_slot_stride = 0;
   if (desc_buf_supported) {
      VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
      };
      VkPhysicalDeviceProperties2 p2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &db_props,
      };
      IPROC(GetPhysicalDeviceProperties2)(pdev, &p2);

      const VkDescriptorSetLayoutCreateInfo db_dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
         .bindingCount = 1,
         .pBindings = dslb,
      };
      CHECK(PROC(CreateDescriptorSetLayout)(device, &db_dslci, NULL, &dsl_db) ==
            VK_SUCCESS);
      const VkPipelineLayoutCreateInfo db_plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl_db,
      };
      CHECK(PROC(CreatePipelineLayout)(device, &db_plci, NULL, &playout_db) ==
            VK_SUCCESS);
      p_srgb_blend_db = create_gfx_pipeline_ex(
         playout_db, mod_vs, mod_fs_light, VK_FORMAT_R8G8B8A8_SRGB,
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true,
         VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);

      VkDeviceSize set_sz = 0, bind_off = 0;
      PROC(GetDescriptorSetLayoutSizeEXT)(device, dsl_db, &set_sz);
      PROC(GetDescriptorSetLayoutBindingOffsetEXT)(device, dsl_db, 0, &bind_off);
      const VkDeviceSize align =
         MAX2(db_props.descriptorBufferOffsetAlignment, 1u);
      db_slot_stride = align64(set_sz, align);
      const VkBufferUsageFlags db_usage =
         VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
      const VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = db_slot_stride * 2,
         .usage = db_usage,
      };
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &db_buf) == VK_SUCCESS);
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, db_buf, &req);
      const struct hk_physical_device *hk_pdev = hk_device_physical(dev);
      uint32_t mtype = 0;
      while (!(req.memoryTypeBits & BITFIELD_BIT(mtype)) ||
             !(hk_pdev->mem_types[mtype].propertyFlags &
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
         ++mtype;
         CHECK(mtype < hk_pdev->mem_type_count);
      }
      const VkMemoryAllocateFlagsInfo mafi = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &mafi,
         .allocationSize = req.size,
         .memoryTypeIndex = mtype,
      };
      CHECK(PROC(AllocateMemory)(device, &mai, NULL, &db_mem) == VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, db_buf, db_mem, 0) == VK_SUCCESS);

      void *map = NULL;
      CHECK(PROC(MapMemory)(device, db_mem, 0, VK_WHOLE_SIZE, 0, &map) ==
            VK_SUCCESS);
      const VkDescriptorGetInfoEXT get0 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &di_cs_out_r,
      };
      const VkDescriptorGetInfoEXT get1 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &di_src,
      };
      PROC(GetDescriptorEXT)(device, &get0,
                             db_props.combinedImageSamplerDescriptorSize,
                             (char *)map + bind_off);
      PROC(GetDescriptorEXT)(device, &get1,
                             db_props.combinedImageSamplerDescriptorSize,
                             (char *)map + db_slot_stride + bind_off);
      PROC(UnmapMemory)(device, db_mem);

      const VkBufferDeviceAddressInfo bdai = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = db_buf,
      };
      db_binding = (VkDescriptorBufferBindingInfoEXT){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
         .address = PROC(GetBufferDeviceAddress)(device, &bdai),
         .usage = db_usage,
      };
   }

   /* Drain background Tier-1 shader reoptimization before exercising the
    * steady-state GPR-gated FS2CS paths and post-compile reject cache. Without
    * waiting, p_tap9 can still be at Tier-0 (<=48 GPRs) on test 1 or
    * p_postgate_f16_blend can promote to its Tier-1 twin (fresh fs2cs_id and
    * empty reject cache) between pass 1 and passes 2..4 of test 8. */
   if (dev->reopt.initialized) {
      util_queue_finish(&dev->reopt.queue);
      util_queue_finish(&dev->reopt.recover_queue);
   }
   if (dev->fs_mono_queue_ok)
      util_queue_finish(&dev->fs_mono_queue);

   VkCommandPool cpool;
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   CHECK(PROC(CreateCommandPool)(device, &cpci, NULL, &cpool) == VK_SUCCESS);

   const VkExtent2D ext_small = {128, 64};
   const VkExtent2D ext_large = {864, 558};

   /* 1. Contrasting workload: standalone LARGE (864x558 > 256x256) >48-GPR
    * 9-tap pass MUST be refused BEFORE compiling on AGX3B compute-CProg chips
    * (0 extra compiles, cleanly stays on VDM), while G15 also refuses pre-gate
    * with 0 compiles. */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0);
         CHECK(vdms == 1 && cdms == 0);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      } else if (m5_pbe) {
         CHECK(recorded_count == 1 && recorded[0].m5 && vdms == 0 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 1b. Contrasting workload: false stream_follows (an 864x558 >48-GPR pass
    * followed by a colour-only >104-GPR graphics pass) MUST NOT bypass the
    * 256x256 standalone heavy cap and MUST refuse BEFORE compiling (0 extra
    * compiles, 2 VDMs, 0 CDMs). */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      record_barrier_att_to_fs(cb, rt_large_a.img);
      record_draw_pass(cb, p_over104, playout, dset_fs, rt_large_b.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0);
         CHECK(vdms == 2 && cdms == 0);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 1c. Contrasting workload: open coalesceable CDM stream whose reuse check
    * fails (intervening independent VDM render leaves current_cs.cs open and
    * coalesceable, but no longer immediately preceding the 864x558 >48-GPR
    * pass) MUST refuse BEFORE compiling (0 extra compiles, no wasted uploads). */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      record_draw_pass(cb, p_over104, playout, dset_fs, rt_large_b.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      record_barrier_att_to_fs(cb, rt_large_b.img);
      if (agx3b)
         CHECK(hk_fs2cs_cs_coalesceable(cmd->current_cs.cs));
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0);
         CHECK(vdms == 2 && cdms == 1);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 1d. Contrasting workload: heavy (>48-GPR) multi-triangle draw (instanced)
    * keeps the 48-GPR cap even on tiny coalesced targets (0 compiles, 0
    * replays). */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      record_barrier_cs_to_fs(cb, cs_out.img);
      record_draw_pass_ex(cb, p_tap9, playout, dset_fs, rt_small.view,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3, 2);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0 && replayed_count == 0);
         CHECK(vdms == 1 && cdms == 1);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 2. Contrasting workload: <=48-GPR shader standalone at 864x558 MUST
    * still take FS2CS standalone on every chip (no regression to existing fast
    * path). */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      record_draw_pass(cb, p_light, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      CHECK(recorded_count == 1 && vdms == 0 && cdms == 1);
      if (agx3b) {
         CHECK(recorded[0].g17p && recorded[0].imageblock_stride == 4 &&
               recorded[0].wg_sz == 16);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 3. Intended win: coalesced LARGE (864x558) >48-GPR 9-tap pass after an
    * open compute pass coalesces into the SAME CDM stream on G16/G17P with
    * <=104 CS GPRs and 0 spills, while G15 refuses pre-compile with 0 wasted
    * compiles. */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      record_barrier_cs_to_fs(cb, cs_out.img);
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b_cprog) {
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         CHECK(recorded[0].g17p && recorded[0].imageblock_stride == 4 &&
               recorded[0].wg_sz == 16);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
      } else if (agx3b) {
         /* G15 (no compute CProg): refused pre-compile with 0 compiles. */
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 1);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      } else if (m5_pbe) {
         CHECK(recorded_count == 1 && vdms == 0 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 4. Intended win: LARGE (864x558) >48-GPR pass followed by a compute
    * dispatch (compute_follows == true) folds into ONE CDM stream with 0 VDMs
    * on G16/G17P (bridging R -> C cleanly without speculative stream_follows). */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
      const VkImageMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .image = rt_large_a.img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b,
      };
      PROC(CmdPipelineBarrier2)(cb, &dep);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b_cprog) {
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
      } else if (agx3b) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 5. Intended win: tiny standalone (128x64 <= 256x256) >48-GPR pass is
    * admitted even without an open compute stream on G16/G17P. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      record_draw_pass(cb, p_tap9, playout, dset_fs, rt_small.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b_cprog) {
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
      } else if (agx3b) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 6. 4-vertex TRIANGLE_STRIP (has_tri1) coalesced 864x558 >48-GPR pass
    * rolls both fast_loop and slow_loop cleanly within 104 CS GPRs on G16/G17P. */
   {
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      record_barrier_cs_to_fs(cb, cs_out.img);
      record_draw_pass(cb, p_tap9_strip, playout, dset_fs, rt_large_a.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 4);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b_cprog) {
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
      } else if (agx3b) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 7. Adversarial: >104-GPR FS is refused pre-compile on ALL AGX3B chips
    * even when tiny and coalesced (0 wasted compiles, 0 replays). */
   {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                  0, 1, &dset_cs, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      record_barrier_cs_to_fs(cb, cs_out.img);
      record_draw_pass(cb, p_over104, playout, dset_fs, rt_small.view,
                       VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b) {
         CHECK(recorded_count == 0 && replayed_count == 0);
         CHECK(vdms == 1 && cdms == 1);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp0);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 8. Adversarial post-compile reject + lockless reject cache: a <=104-GPR
    * FS whose RGBA16F LOAD+blended CS exceeds 104 GPRs compiles once and
    * replays on pass 1, then passes 2..4 skip defer/compile/replay completely;
    * any cheaper format pass using the same FS still stays <=104 GPRs. */
   if (agx3b_cprog) {
      const uint64_t comp0 = p_atomic_read(&dev->fs2cs.stats.compiled);
      bool rejected_first = false;
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_f16_blend, playout, dset_fs,
                          rt_small_f16.view, VK_ATTACHMENT_LOAD_OP_LOAD,
                          ext_small, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (recorded_count == 0) {
            rejected_first = true;
            CHECK(vdms == 1 && cdms == 0);
         } else {
            CHECK(vdms == 0 && cdms == 1);
            CHECK(hk_fs2cs_block_store_cs_ok(
               recorded[0].nr_gprs, recorded[0].scratch_size,
               recorded[0].spills, recorded[0].fills));
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      const uint64_t comp1 = p_atomic_read(&dev->fs2cs.stats.compiled);
      CHECK(rejected_first);
      if (hk_fs2cs_stats_enabled())
         CHECK(comp1 == comp0 + 1);
      const uint64_t hits1 = p_atomic_read(&dev->fs2cs.stats.cache_hits);
      for (unsigned iter = 0; iter < 3; ++iter) {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_f16_blend, playout, dset_fs,
                          rt_small_f16.view, VK_ATTACHMENT_LOAD_OP_LOAD,
                          ext_small, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && replayed_count == 0 && vdms == 1 &&
               cdms == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
      CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp1);
      CHECK(p_atomic_read(&dev->fs2cs.stats.cache_hits) == hits1);
      /* Ensure a cheaper R11G11B10F DONT_CARE pass with the same FS is not
       * blocked by the RGBA16F LOAD+blend reject entry and obeys CS<=104. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_postgate_r11, playout, dset_fs, rt_small.view,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         if (recorded_count == 1) {
            CHECK(hk_fs2cs_block_store_cs_ok(
               recorded[0].nr_gprs, recorded[0].scratch_size,
               recorded[0].spills, recorded[0].fills));
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
   }

   /* 9. Subrect vkCmdClearAttachments + blended 6-vertex TRIANGLE_LIST quads
    * across 3 consecutive 128x128 R8G8B8A8_SRGB compressed LOAD_OP_LOAD passes
    * (indexed quad + overlapping non-indexed 6-vert list): all 3 passes
    * coalesce into ONE CDM stream with 0 VDMs, <=104 CS GPRs, and 0 spills on
    * compute-CProg AGX3B chips (G15 27.2, G16, G17P) and M5 (G17S), while
    * legacy G15 without compute CProg rejects >104-GPR block-store RMW onto
    * VDM (caching rejection after pass 0 so passes 1..2 skip compile). */
   {
      const VkExtent2D ext_128 = {128, 128};
      const VkImageView srgb_views[3] = {
         rt_srgb_0.view, rt_srgb_1.view, rt_srgb_2.view
      };
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{0, 0}, {28, 56}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
      for (unsigned p = 0; p < 3; ++p) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = srgb_views[p],
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, ext_128},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
         const VkRect2D sc = {{0, 0}, {28, 56}};
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         if (p < 2)
            PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
         else
            PROC(CmdDraw)(cb, 6, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_cprog) {
         CHECK(recorded_count == 0 && replayed_count == 1);
         CHECK(vdms == 3 && cdms == 0);
      } else {
         CHECK(recorded_count == 3 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         for (unsigned i = 0; i < 3; ++i) {
            if (agx3b) {
               CHECK(recorded[i].g17p && recorded[i].imageblock_stride == 4 &&
                     recorded[i].wg_sz == 16);
               CHECK(hk_fs2cs_block_store_cs_ok(
                  recorded[i].nr_gprs, recorded[i].scratch_size,
                  recorded[i].spills, recorded[i].fills));
            }
         }
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 9b. Heavy (>48-GPR) blended 6-vert TRIANGLE_LIST quad on compressed
    * R8G8B8A8_SRGB with subrect clear: compiles cleanly within <=104 CS GPRs
    * and 0 spills on compute-CProg chips (including G15 27.2), while legacy
    * G15 without compute CProg refuses pre-compile cleanly. */
   {
      const VkExtent2D ext_128 = {128, 128};
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{0, 0}, {28, 56}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt_srgb_0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, ext_128},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            p_srgb_tap9_blend);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  playout, 0, 1, &dset_fs, 0, NULL);
      const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
      const VkRect2D sc = {{0, 0}, {28, 56}};
      PROC(CmdSetViewport)(cb, 0, 1, &vp);
      PROC(CmdSetScissor)(cb, 0, 1, &sc);
      PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b_cprog) {
         if (recorded_count == 1) {
            CHECK(vdms == 0 && cdms == 1);
            CHECK(hk_fs2cs_block_store_cs_ok(
               recorded[0].nr_gprs, recorded[0].scratch_size,
               recorded[0].spills, recorded[0].fills));
         } else {
            CHECK(vdms == 1 && cdms == 0);
         }
      } else if (agx3b) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      } else if (m5_pbe) {
         CHECK(recorded_count == 1 && vdms == 0 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 10. VK_EXT_descriptor_buffer multi-draw FS2CS pass (2 blended 6-vert
    * draws with distinct descriptor-buffer offsets inside one pass + subrect
    * clear): executes both draws in ONE CDM stream with 0 VDMs on
    * compute-CProg AGX3B chips and M5, and replays cleanly to VDM on legacy
    * G15 without compute CProg. */
   if (desc_buf_supported) {
      const VkExtent2D ext_128 = {128, 128};
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{0, 0}, {32, 32}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      const uint32_t buf_idx = 0;
      const VkDeviceSize off0 = 0;
      const VkDeviceSize off1 = db_slot_stride;

      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt_srgb_0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, ext_128},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            p_srgb_blend_db);
      PROC(CmdBindDescriptorBuffersEXT)(cb, 1, &db_binding);
      PROC(CmdSetDescriptorBufferOffsetsEXT)(
         cb, VK_PIPELINE_BIND_POINT_GRAPHICS, playout_db, 0, 1, &buf_idx,
         &off0);
      const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
      const VkRect2D sc = {{0, 0}, {32, 32}};
      PROC(CmdSetViewport)(cb, 0, 1, &vp);
      PROC(CmdSetScissor)(cb, 0, 1, &sc);
      PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
      PROC(CmdSetDescriptorBufferOffsetsEXT)(
         cb, VK_PIPELINE_BIND_POINT_GRAPHICS, playout_db, 0, 1, &buf_idx,
         &off1);
      PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_cprog) {
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      } else {
         CHECK(recorded_count == 2 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 11. Subrect vkCmdClearAttachments fallback paths:
    * (a) clear-only pass (no draw before EndRendering) flushes cleanly to VDM.
    * (b) subrect clear + non-FS2CS draw (> HK_FS2CS_MAX_TRIS) flushes clear
    *     then draws cleanly on VDM. */
   {
      const VkExtent2D ext_128 = {128, 128};
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{0, 0}, {28, 56}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt_srgb_0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, ext_128},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };

      /* (a) Clear-only pass. */
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);

      /* (b) Clear + 30-vertex draw (> HK_FS2CS_MAX_TRIS). */
      cb = begin_cb(cpool);
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_srgb_blend);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, playout,
                                  0, 1, &dset_fs, 0, NULL);
      const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
      const VkRect2D sc = {{0, 0}, {28, 56}};
      PROC(CmdSetViewport)(cb, 0, 1, &vp);
      PROC(CmdSetScissor)(cb, 0, 1, &sc);
      PROC(CmdDraw)(cb, 30, 1, 0, 0);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      count_streams(cb, &vdms, &cdms);
      CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 12. Cross-pass pending_clear carry & multi-pass coalescing:
    * Pass A (LOAD_OP_LOAD + subrect CmdClearAttachments, 0 draws) retires its
    * unused VDM across safe barriers (unrelated image or color->color) and
    * carries the clear directly into Pass B (LOAD_OP_LOAD + blended 6-vert
    * draw on the same RT), coalescing consecutive UI passes into ONE CDM. */
   {
      const VkExtent2D ext_128 = {128, 128};
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{0, 0}, {64, 64}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      const VkImageMemoryBarrier2 unrelated_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .image = rt_srgb_2.img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkMemoryBarrier2 color_to_color_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      };
      const VkDependencyInfo safe_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &color_to_color_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &unrelated_ib,
      };

      /* (12a) Single Pass A -> safe barrier -> Pass B pair. */
      {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rt_srgb_0.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, ext_128},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         PROC(CmdPipelineBarrier2)(cb, &safe_dep);
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
         const VkRect2D sc = {{0, 0}, {64, 64}};
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (agx3b && !agx3b_cprog) {
            CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         } else {
            CHECK(recorded_count == 1 && replayed_count == 0);
            CHECK(vdms == 0 && cdms == 1);
            if (agx3b) {
               CHECK(hk_fs2cs_block_store_cs_ok(
                  recorded[0].nr_gprs, recorded[0].scratch_size,
                  recorded[0].spills, recorded[0].fills));
            }
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* (12b) 4 consecutive Pass A+B pairs with inter-pass barriers ->
       * 0 VDMs, 1 coalesced CDM stream on compute-CProg AGX3B & M5. */
      {
         const VkImageView views[4] = {
            rt_srgb_0.view, rt_srgb_1.view, rt_srgb_0.view, rt_srgb_1.view,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
         for (unsigned p = 0; p < 4; ++p) {
            const VkRenderingAttachmentInfo att = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = views[p],
               .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo ri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {{0, 0}, ext_128},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &att,
            };
            PROC(CmdBeginRendering)(cb, &ri);
            PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
            PROC(CmdEndRendering)(cb);
            PROC(CmdPipelineBarrier2)(cb, &safe_dep);
            PROC(CmdBeginRendering)(cb, &ri);
            PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  p_srgb_blend);
            PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        playout, 0, 1, &dset_fs, 0, NULL);
            const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
            const VkRect2D sc = {{0, 0}, {64, 64}};
            PROC(CmdSetViewport)(cb, 0, 1, &vp);
            PROC(CmdSetScissor)(cb, 0, 1, &sc);
            PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
            PROC(CmdEndRendering)(cb);
         }
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (agx3b && !agx3b_cprog) {
            CHECK(recorded_count == 0 && vdms >= 1 && vdms <= 4 && cdms == 0);
         } else {
            CHECK(recorded_count == 4 && replayed_count == 0);
            CHECK(vdms == 0 && cdms == 1);
            for (unsigned i = 0; i < 4; ++i) {
               if (agx3b) {
                  CHECK(hk_fs2cs_block_store_cs_ok(
                     recorded[i].nr_gprs, recorded[i].scratch_size,
                     recorded[i].spills, recorded[i].fills));
               }
            }
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* (12c) Adversarial / fallback Pass A+B cases: unsafe barriers,
       * mismatched RT, intervening dispatch, and Pass B non-FS2CS draw. */
      {
         const VkRenderingAttachmentInfo att0 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rt_srgb_0.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingAttachmentInfo att1 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rt_srgb_1.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo ri0 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, ext_128},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att0,
         };
         const VkRenderingInfo ri1 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, ext_128},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att1,
         };

         /* Same-image layout-transition barrier must block carry. */
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         record_barrier_att_to_fs(cb, rt_srgb_0.img);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
         const VkRect2D sc = {{0, 0}, {64, 64}};
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDraw)(cb, 6, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(vdms >= 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);

         /* Global COLOR_ATTACHMENT_WRITE -> SHADER_READ barrier blocks carry. */
         cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         const VkMemoryBarrier2 unsafe_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         const VkDependencyInfo unsafe_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &unsafe_mb,
         };
         PROC(CmdPipelineBarrier2)(cb, &unsafe_dep);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDraw)(cb, 6, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         count_streams(cb, &vdms, &cdms);
         CHECK(vdms >= 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);

         /* Mismatched RT flushes Pass A to VDM; Pass B still uses FS2CS. */
         cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         PROC(CmdBeginRendering)(cb, &ri1);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDraw)(cb, 6, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         count_streams(cb, &vdms, &cdms);
         CHECK(vdms >= 1);
         if (!(agx3b && !agx3b_cprog))
            CHECK(recorded_count == 1 && cdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);

         /* Compute dispatch immediately after Pass A flushes Pass A to VDM. */
         cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_comp);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                     0, 1, &dset_cs, 0, NULL);
         PROC(CmdDispatch)(cb, 8, 8, 1);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);

         /* Pass B with non-FS2CS 30-vert draw replays carried clear + draw on
          * ONE VDM cleanly (Pass A retired, Pass B emits clear then draw). */
         cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
         PROC(CmdEndRendering)(cb);
         PROC(CmdBeginRendering)(cb, &ri0);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDraw)(cb, 30, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
   }

   /* 13. Incomplete renderArea LOAD_OP_CLEAR deferral (hk_fs2cs_try_defer_begin_clear):
    * (a) 64x64 aligned and 28x56 unaligned subrect LOAD_OP_CLEAR passes on
    *     128x128 compressed R8G8B8A8_SRGB take FS2CS with 0 VDMs, 1 CDM.
    * (b) Clear-only incomplete renderArea LOAD_OP_CLEAR Pass A carries into
    *     LOAD_OP_LOAD Pass B with 0 VDMs, 1 CDM.
    * (c) Standalone clear-only incomplete renderArea LOAD_OP_CLEAR pass at end
    *     of CB flushes cleanly onto VDM. */
   {
      const VkRenderingAttachmentInfo att_clear = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt_srgb_0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkRenderingAttachmentInfo att_load = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = rt_srgb_0.view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRect2D areas[2] = {
         {{0, 0}, {64, 64}},
         {{4, 8}, {28, 56}},
      };
      for (unsigned a = 0; a < 2; ++a) {
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = areas[a],
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att_clear,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &areas[a]);
         PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (agx3b && !agx3b_cprog) {
            CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         } else {
            CHECK(recorded_count == 1 && replayed_count == 0);
            CHECK(vdms == 0 && cdms == 1);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* (13b) Clear-only incomplete renderArea Pass A carried into Pass B. */
      {
         const VkRenderingInfo ri_a = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {64, 64}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att_clear,
         };
         const VkRenderingInfo ri_b = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {128, 128}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att_load,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
         PROC(CmdBeginRendering)(cb, &ri_a);
         PROC(CmdEndRendering)(cb);
         PROC(CmdBeginRendering)(cb, &ri_b);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               p_srgb_blend);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         const VkViewport vp = {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
         const VkRect2D sc = {{0, 0}, {64, 64}};
         PROC(CmdSetViewport)(cb, 0, 1, &vp);
         PROC(CmdSetScissor)(cb, 0, 1, &sc);
         PROC(CmdDrawIndexed)(cb, 6, 1, 0, 0, 0);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         if (agx3b && !agx3b_cprog) {
            CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         } else {
            CHECK(recorded_count == 1 && replayed_count == 0);
            CHECK(vdms == 0 && cdms == 1);
         }
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* (13c) Clear-only incomplete renderArea LOAD_OP_CLEAR pass at CB end. */
      {
         const VkRenderingInfo ri_a = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {64, 64}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att_clear,
         };
         VkCommandBuffer cb = begin_cb(cpool);
         PROC(CmdBeginRendering)(cb, &ri_a);
         PROC(CmdEndRendering)(cb);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }
   }

   /* 14. primitiveRestartEnable = VK_TRUE + multi-viewport/scissor (count=2):
    * 6-vert list (normal + with 0xFFFF sentinel), 4-vert strip, and 9-vert
    * multi-tri strip with 0xFFFF restart all coalesce into ONE CDM with 0 VDMs
    * on compute-CProg AGX3B & M5. */
   {
      const VkExtent2D ext_128 = {128, 128};
      const VkViewport vps[2] = {
         {0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f},
         {0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f},
      };
      const VkRect2D scs[2] = {
         {{0, 0}, {64, 64}},
         {{0, 0}, {32, 32}},
      };
      const struct {
         VkPipeline pipe;
         uint32_t count;
         uint32_t first_idx;
         VkImageView view;
      } draws[4] = {
         {p_srgb_pr_list, 6, 0, rt_srgb_0.view},
         {p_srgb_pr_list, 6, 6, rt_srgb_1.view},
         {p_srgb_pr_strip, 4, 12, rt_srgb_2.view},
         {p_srgb_pr_strip, 9, 16, rt_srgb_0.view},
      };
      VkCommandBuffer cb = begin_cb(cpool);
      PROC(CmdBindIndexBuffer)(cb, idx_buf, 0, VK_INDEX_TYPE_UINT16);
      for (unsigned i = 0; i < 4; ++i) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = draws[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, ext_128},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &att,
         };
         PROC(CmdBeginRendering)(cb, &ri);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               draws[i].pipe);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     playout, 0, 1, &dset_fs, 0, NULL);
         PROC(CmdSetViewport)(cb, 0, 2, vps);
         PROC(CmdSetScissor)(cb, 0, 2, scs);
         PROC(CmdDrawIndexed)(cb, draws[i].count, 1, draws[i].first_idx, 0, 0);
         PROC(CmdEndRendering)(cb);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

      unsigned vdms = 0, cdms = 0;
      count_streams(cb, &vdms, &cdms);
      if (agx3b && !agx3b_cprog) {
         CHECK(recorded_count == 0 && vdms >= 1 && vdms <= 4 && cdms == 0);
      } else {
         CHECK(recorded_count == 4 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         for (unsigned i = 0; i < 4; ++i) {
            if (agx3b) {
               CHECK(hk_fs2cs_block_store_cs_ok(
                  recorded[i].nr_gprs, recorded[i].scratch_size,
                  recorded[i].spills, recorded[i].fills));
            }
         }
      }
      PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
   }

   /* 15. Rolled-loop retry on <=48-GPR FS whose 4x unrolled block-store exceeds
    * 104 GPRs: recovers via roll_block_fast_loop = 1, remembers signature in
    * fs2cs_block_roll_sig without blacklisting in fs2cs_block_reject_sig, and
    * enforces the rolled-heavy standalone pixel cap on subsequent large passes
    * with zero extra compiles. */
   if (agx3b_cprog) {
      VkShaderModule mod_fs_retry = create_shader_module(
         hk_fs2cs_rolled_retry_frag, sizeof(hk_fs2cs_rolled_retry_frag));
      VkPipeline p_retry = create_gfx_pipeline(
         playout, mod_vs, mod_fs_retry, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
      if (dev->reopt.initialized) {
         util_queue_finish(&dev->reopt.queue);
         util_queue_finish(&dev->reopt.recover_queue);
      }
      if (dev->fs_mono_queue_ok)
         util_queue_finish(&dev->fs_mono_queue);

      /* Bind once to locate the live FS shader variant, clamp its reported
       * nr_gprs to 44 (<= 48) so unrolled 4x is attempted first. */
      struct hk_shader *retry_fs = NULL;
      {
         VkCommandBuffer cb = begin_cb(cpool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_retry);
         struct hk_api_shader *fs_api =
            cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT];
         CHECK(fs_api != NULL);
         retry_fs = hk_fs_variant(fs_api, 1);
         CHECK(retry_fs != NULL);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      const uint16_t saved_gprs = retry_fs->b.info.nr_gprs;
      retry_fs->b.info.nr_gprs = HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS - 4u;
      p_atomic_set(&retry_fs->fs2cs_block_roll_sig[0], 0);
      p_atomic_set(&retry_fs->fs2cs_block_roll_sig[1], 0);
      p_atomic_set(&retry_fs->fs2cs_block_reject_sig[0], 0);
      p_atomic_set(&retry_fs->fs2cs_block_reject_sig[1], 0);

      /* Pass 1 (tiny 128x64): unrolled 4x exceeds 104 GPRs -> retries rolled ->
       * succeeds with 0 VDMs, 1 CDM, <=104 GPRs, 0 spills, no blacklist. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_retry, playout, dset_fs, rt_small.view,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         CHECK(hk_fs2cs_block_store_cs_ok(
            recorded[0].nr_gprs, recorded[0].scratch_size,
            recorded[0].spills, recorded[0].fills));
         CHECK(p_atomic_read(&retry_fs->fs2cs_block_roll_sig[0]) != 0);
         CHECK(p_atomic_read(&retry_fs->fs2cs_block_reject_sig[0]) == 0);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* Pass 2 (tiny 128x64): hits roll_sig cache -> 0 extra compiles. */
      const uint64_t comp_after_p1 = p_atomic_read(&dev->fs2cs.stats.compiled);
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_retry, playout, dset_fs, rt_small.view,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_small, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 1 && replayed_count == 0);
         CHECK(vdms == 0 && cdms == 1);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp_after_p1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      /* Pass 3 (large 864x558 standalone): roll_sig triggers rolled-heavy
       * pixel cap pre-compile -> 0 extra compiles, cleanly stays on VDM. */
      {
         VkCommandBuffer cb = begin_cb(cpool);
         record_draw_pass(cb, p_retry, playout, dset_fs, rt_large_a.view,
                          VK_ATTACHMENT_LOAD_OP_DONT_CARE, ext_large, 3);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdms = 0, cdms = 0;
         count_streams(cb, &vdms, &cdms);
         CHECK(recorded_count == 0 && vdms == 1 && cdms == 0);
         CHECK(p_atomic_read(&dev->fs2cs.stats.compiled) == comp_after_p1);
         PROC(FreeCommandBuffers)(device, cpool, 1, &cb);
      }

      retry_fs->b.info.nr_gprs = saved_gprs;
      PROC(DestroyPipeline)(device, p_retry, NULL);
      PROC(DestroyShaderModule)(device, mod_fs_retry, NULL);
   }

   PROC(DestroyCommandPool)(device, cpool, NULL);
   if (desc_buf_supported) {
      PROC(DestroyBuffer)(device, db_buf, NULL);
      PROC(FreeMemory)(device, db_mem, NULL);
      PROC(DestroyPipeline)(device, p_srgb_blend_db, NULL);
      PROC(DestroyPipelineLayout)(device, playout_db, NULL);
      PROC(DestroyDescriptorSetLayout)(device, dsl_db, NULL);
   }
   PROC(DestroyBuffer)(device, idx_buf, NULL);
   PROC(FreeMemory)(device, idx_mem, NULL);
   PROC(DestroyPipeline)(device, p_srgb_pr_strip, NULL);
   PROC(DestroyPipeline)(device, p_srgb_pr_list, NULL);
   PROC(DestroyPipeline)(device, p_srgb_tap9_blend, NULL);
   PROC(DestroyPipeline)(device, p_srgb_blend, NULL);
   PROC(DestroyPipeline)(device, p_comp, NULL);
   PROC(DestroyPipeline)(device, p_light, NULL);
   PROC(DestroyPipeline)(device, p_tap9, NULL);
   PROC(DestroyPipeline)(device, p_tap9_strip, NULL);
   PROC(DestroyPipeline)(device, p_postgate_f16_blend, NULL);
   PROC(DestroyPipeline)(device, p_postgate_r11, NULL);
   PROC(DestroyPipeline)(device, p_over104, NULL);
   PROC(DestroyShaderModule)(device, mod_vs, NULL);
   PROC(DestroyShaderModule)(device, mod_cs, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_light, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_tap9, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_postgate, NULL);
   PROC(DestroyShaderModule)(device, mod_fs_over104, NULL);
   PROC(DestroyPipelineLayout)(device, playout, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   destroy_image_slot(&rt_srgb_2);
   destroy_image_slot(&rt_srgb_1);
   destroy_image_slot(&rt_srgb_0);
   destroy_image_slot(&rt_large_b);
   destroy_image_slot(&rt_large_a);
   destroy_image_slot(&rt_small_f16);
   destroy_image_slot(&rt_small);
   destroy_image_slot(&cs_out);
   destroy_image_slot(&src_tex);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
