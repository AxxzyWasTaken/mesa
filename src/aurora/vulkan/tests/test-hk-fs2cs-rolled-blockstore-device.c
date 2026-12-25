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
create_gfx_pipeline(VkPipelineLayout layout, VkShaderModule vs,
                    VkShaderModule fs, VkFormat fmt, VkPrimitiveTopology topo,
                    bool blend)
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
      .viewportCount = 1,
      .scissorCount = 1,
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

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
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
   CHECK(IPROC(CreateDevice)(pdev, &dci, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const enum agx_chip chip = dev->dev.chip;
   const bool agx3b = agx_chip_native_agx3(chip);
   const bool agx3b_cprog = agx3b && !agx_chip_native_g15(chip);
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

   if (agx3b) {
      CHECK(hk_image_from_handle(rt_small.img)->planes[0].layout.compressed);
      CHECK(hk_image_from_handle(rt_large_a.img)->planes[0].layout.compressed);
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

   PROC(DestroyCommandPool)(device, cpool, NULL);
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
