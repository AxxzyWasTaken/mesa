/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Verify under the no-op DRM shim on AGX2 (G13G, G14G) that
 * hk_flush_ppp_state() sets Cull 2 rasterizer_discard and re-emits Cull 2 when
 * dynamic rasterizerDiscardEnable toggles between draws with unchanged
 * shaders/varyings.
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

/* void main() { gl_Position = vec4(gl_VertexIndex & 1, gl_VertexIndex >> 1, 0, 1); } */
static const uint32_t vertex_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000001e, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000011, 0x00030047,
   0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b,
   0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001,
   0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
   0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000011,
   0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
   0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
   0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006,
   0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b,
   0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e,
   0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000,
   0x00040020, 0x00000010, 0x00000001, 0x0000000e, 0x0004003b, 0x00000010,
   0x00000011, 0x00000001, 0x0004002b, 0x0000000e, 0x00000013, 0x00000001,
   0x0004002b, 0x00000006, 0x00000019, 0x00000000, 0x0004002b, 0x00000006,
   0x0000001a, 0x3f800000, 0x00040020, 0x0000001c, 0x00000003, 0x00000007,
   0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003d, 0x0000000e, 0x00000012, 0x00000011, 0x000500c7,
   0x0000000e, 0x00000014, 0x00000012, 0x00000013, 0x0004006f, 0x00000006,
   0x00000015, 0x00000014, 0x0004003d, 0x0000000e, 0x00000016, 0x00000011,
   0x000500c3, 0x0000000e, 0x00000017, 0x00000016, 0x00000013, 0x0004006f,
   0x00000006, 0x00000018, 0x00000017, 0x00070050, 0x00000007, 0x0000001b,
   0x00000015, 0x00000018, 0x00000019, 0x0000001a, 0x00050041, 0x0000001c,
   0x0000001d, 0x0000000d, 0x0000000f, 0x0003003e, 0x0000001d, 0x0000001b,
   0x000100fd, 0x00010038,
};

/* layout(location = 0) out vec4 color; void main() { color = vec4(1.0); } */
static const uint32_t fragment_code[] = {
	// 1116.6.0
	0x07230203,0x00010600,0x0008000b,0x0000000c,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
	0x00000007,0x00040047,0x00000009,0x0000001e,0x00000000,0x00020013,0x00000002,0x00030021,
	0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,
	0x00000004,0x00040020,0x00000008,0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,
	0x00000003,0x0004002b,0x00000006,0x0000000a,0x3f800000,0x0007002c,0x00000007,0x0000000b,
	0x0000000a,0x0000000a,0x0000000a,0x0000000a,0x00050036,0x00000002,0x00000004,0x00000000,
	0x00000003,0x000200f8,0x00000005,0x0003003e,0x00000009,0x0000000b,0x000100fd,0x00010038
};

struct ppp_cull_seen {
   bool has_cull;
   bool cull_discard;
   bool has_cull_2;
   bool cull_2_discard;
};

static const uint8_t *
cmd_lookup_gpu(struct hk_cmd_buffer *cmd, uint64_t addr, size_t len)
{
   struct hk_uploader *uploaders[] = {
      &cmd->uploader.main,
      &cmd->uploader.vdm,
      &cmd->uploader.streams,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(uploaders); ++i) {
      list_for_each_entry(struct hk_cmd_bo, cbo, &uploaders[i]->bos, link) {
         struct agx_bo *bo = cbo->bo;
         if (addr >= bo->va->addr && addr + len <= bo->va->addr + bo->size)
            return (const uint8_t *)agx_bo_map(bo) + (addr - bo->va->addr);
      }
   }

   return NULL;
}

static void
inspect_ppp_record(const uint8_t *rec, size_t len, struct ppp_cull_seen *out)
{
   CHECK(len >= AGX_PPP_HEADER_LENGTH);
   agx_unpack(NULL, rec, PPP_HEADER, hdr);
   size_t off = AGX_PPP_HEADER_LENGTH;

#define SKIP(field, STRUCT)                                                    \
   if (hdr.field)                                                              \
      off += AGX_##STRUCT##_LENGTH;
   SKIP(fragment_control, FRAGMENT_CONTROL);
   SKIP(fragment_control_2, FRAGMENT_CONTROL);
   SKIP(fragment_front_face, FRAGMENT_FACE);
   SKIP(fragment_front_face_2, FRAGMENT_FACE_2);
   SKIP(fragment_front_stencil, FRAGMENT_STENCIL);
   SKIP(fragment_back_face, FRAGMENT_FACE);
   SKIP(fragment_back_face_2, FRAGMENT_FACE_2);
   SKIP(fragment_back_stencil, FRAGMENT_STENCIL);
   SKIP(depth_bias_scissor, DEPTH_BIAS_SCISSOR);
   if (hdr.region_clip)
      off += hdr.viewport_count * AGX_REGION_CLIP_LENGTH;
   if (hdr.viewport)
      off += AGX_VIEWPORT_CONTROL_LENGTH +
             hdr.viewport_count * AGX_VIEWPORT_LENGTH;
   SKIP(w_clamp, W_CLAMP);
   SKIP(output_select, OUTPUT_SELECT);
   SKIP(varying_counts_32, VARYING_COUNTS);
   SKIP(varying_counts_16, VARYING_COUNTS);
#undef SKIP

   if (hdr.cull) {
      CHECK(off + AGX_CULL_LENGTH <= len);
      agx_unpack(NULL, rec + off, CULL, cull);
      out->has_cull = true;
      out->cull_discard = cull.rasterizer_discard;
      off += AGX_CULL_LENGTH;
   }
   if (hdr.cull_2) {
      CHECK(off + AGX_CULL_2_LENGTH <= len);
      agx_unpack(NULL, rec + off, CULL_2, cull2);
      out->has_cull_2 = true;
      out->cull_2_discard = cull2.rasterizer_discard;
      off += AGX_CULL_2_LENGTH;
   }
}

static void
walk_agx2_vdm(struct hk_cmd_buffer *cmd, const uint8_t *begin,
              const uint8_t *end, struct ppp_cull_seen *out)
{
   memset(out, 0, sizeof(*out));
   const uint8_t *p = begin;
   while (p < end) {
      enum agx_vdm_block_type type = p[3] >> 5;
      switch (type) {
      case AGX_VDM_BLOCK_TYPE_BARRIER:
         p += AGX_VDM_BARRIER_LENGTH;
         break;
      case AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE: {
         agx_unpack(NULL, p, PPP_STATE, st);
         const uint64_t addr = ((uint64_t)st.pointer_hi << 32) | st.pointer_lo;
         const size_t bytes = st.size_words * 4u;
         const uint8_t *rec = cmd_lookup_gpu(cmd, addr, bytes);
         CHECK(rec);
         inspect_ppp_record(rec, bytes, out);
         p += AGX_PPP_STATE_LENGTH;
         break;
      }
      case AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE: {
         agx_unpack(NULL, p, VDM_STATE, hdr);
         size_t len = AGX_VDM_STATE_LENGTH;
         if (hdr.restart_index_present)
            len += AGX_VDM_STATE_RESTART_INDEX_LENGTH;
         if (hdr.vertex_shader_word_0_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH;
         if (hdr.vertex_shader_word_1_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH;
         if (hdr.vertex_outputs_present)
            len += AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH;
         if (hdr.tessellation_present)
            len += AGX_VDM_STATE_TESSELLATION_LENGTH;
         if (hdr.vertex_unknown_present)
            len += AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH;
         if (hdr.tessellation_scale_present)
            len += AGX_VDM_STATE_TESSELLATION_SCALE_LENGTH;
         p += hdr.tessellation_scale_present ? len : ALIGN_POT(len, 8);
         break;
      }
      case AGX_VDM_BLOCK_TYPE_INDEX_LIST: {
         agx_unpack(NULL, p, INDEX_LIST, hdr);
         size_t len = AGX_INDEX_LIST_LENGTH;
         if (hdr.index_buffer_present)
            len += AGX_INDEX_LIST_BUFFER_LO_LENGTH;
         if (hdr.index_count_present)
            len += AGX_INDEX_LIST_COUNT_LENGTH;
         if (hdr.instance_count_present)
            len += AGX_INDEX_LIST_INSTANCES_LENGTH;
         if (hdr.start_present)
            len += AGX_INDEX_LIST_START_LENGTH;
         if (hdr.indirect_buffer_present)
            len += AGX_INDEX_LIST_INDIRECT_BUFFER_LENGTH;
         if (hdr.index_buffer_size_present)
            len += AGX_INDEX_LIST_BUFFER_SIZE_LENGTH;
         p += len;
         break;
      }
      default:
         fprintf(stderr, "unexpected AGX2 VDM block type %u\n", type);
         exit(1);
      }
   }
   CHECK(p == end);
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
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(create_device(phys, &dci, NULL, &device) == VK_SUCCESS);

   VkImageCreateInfo img_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   CHECK(PROC(CreateImage)(device, &img_ci, NULL, &img) == VK_SUCCESS);

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, img, &req);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &mem) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, img, mem, 0) == VK_SUCCESS);

   VkImageViewCreateInfo iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView iv = VK_NULL_HANDLE;
   CHECK(PROC(CreateImageView)(device, &iv_ci, NULL, &iv) == VK_SUCCESS);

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

   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineLayout)(device, &pl_ci, NULL, &layout) ==
         VK_SUCCESS);

   VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_mod,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_mod,
         .pName = "main",
      },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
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
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
   };
   VkPipelineDynamicStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states),
      .pDynamicStates = dyn_states,
   };
   VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo rend_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   VkGraphicsPipelineCreateInfo pipe_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend_ci,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &ds,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pipe_ci,
                                       NULL, &pipe) == VK_SUCCESS);

   VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   CHECK(PROC(CreateCommandPool)(device, &cp_ci, NULL, &pool) == VK_SUCCESS);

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

   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = iv,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb_h, &ri);
   PROC(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

   struct hk_cs *cs = cmd->current_cs.gfx;
   CHECK(cs);
   struct ppp_cull_seen seen;

   /* Draw 1: rasterizerDiscardEnable = VK_FALSE. */
   PROC(CmdSetRasterizerDiscardEnable)(cb_h, VK_FALSE);
   uint8_t *vdm0 = cs->current;
   PROC(CmdDraw)(cb_h, 27, 1, 0, 0);
   if (!vdm0)
      vdm0 = cs->start;
   CHECK(cmd->current_cs.gfx == cs && vdm0 && (uint8_t *)cs->current > vdm0);
   walk_agx2_vdm(cmd, vdm0, cs->current, &seen);
   CHECK(seen.has_cull && !seen.cull_discard);
   CHECK(seen.has_cull_2 && !seen.cull_2_discard);

   /* Draw 2: toggle rasterizerDiscardEnable = VK_TRUE with unchanged varyings. */
   PROC(CmdSetRasterizerDiscardEnable)(cb_h, VK_TRUE);
   uint8_t *vdm1 = cs->current;
   PROC(CmdDraw)(cb_h, 27, 1, 0, 0);
   CHECK(cmd->current_cs.gfx == cs && (uint8_t *)cs->current > vdm1);
   walk_agx2_vdm(cmd, vdm1, cs->current, &seen);
   CHECK(seen.has_cull && seen.cull_discard);
   CHECK(seen.has_cull_2 && seen.cull_2_discard);

   /* Draw 3: toggle rasterizerDiscardEnable = VK_FALSE with unchanged varyings. */
   PROC(CmdSetRasterizerDiscardEnable)(cb_h, VK_FALSE);
   uint8_t *vdm2 = cs->current;
   PROC(CmdDraw)(cb_h, 27, 1, 0, 0);
   CHECK(cmd->current_cs.gfx == cs && (uint8_t *)cs->current > vdm2);
   walk_agx2_vdm(cmd, vdm2, cs->current, &seen);
   CHECK(seen.has_cull && !seen.cull_discard);
   CHECK(seen.has_cull_2 && !seen.cull_2_discard);

   PROC(CmdEndRendering)(cb_h);
   CHECK(PROC(EndCommandBuffer)(cb_h) == VK_SUCCESS);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, pipe, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyShaderModule)(device, vs_mod, NULL);
   PROC(DestroyShaderModule)(device, fs_mod, NULL);
   PROC(DestroyImageView)(device, iv, NULL);
   PROC(DestroyImage)(device, img, NULL);
   PROC(FreeMemory)(device, mem, NULL);
   PROC(DestroyDevice)(device, NULL);
   destroy_instance(instance, NULL);
   return 0;
}
