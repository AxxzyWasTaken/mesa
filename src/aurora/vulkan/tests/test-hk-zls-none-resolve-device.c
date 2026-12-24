/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Verify under the no-op DRM shim across all chips that a multisample depth or
 * stencil attachment with loadOp=NONE, storeOp=NONE, and a non-NONE resolveMode
 * loads its tile before storing (preserving memory contents when no draw writes
 * it), while DONT_CARE/DONT_CARE with a resolveMode does not force a load.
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
	0x07230203,0x00010600,0x0008000b,0x0000000d,0x00000000,0x00020011,0x00000001,0x0006000b,
	0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
	0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
	0x00000007,0x00040047,0x00000009,0x0000001e,0x00000000,0x00020013,0x00000002,0x00030021,
	0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,
	0x00000004,0x00040020,0x00000008,0x00000003,0x00000007,0x0004003b,0x00000008,0x00000009,
	0x00000003,0x0004002b,0x00000006,0x0000000a,0x3f800000,0x0004002b,0x00000006,0x0000000b,
	0x00000000,0x0007002c,0x00000007,0x0000000c,0x0000000a,0x0000000b,0x0000000b,0x0000000a,
	0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x0003003e,
	0x00000009,0x0000000c,0x000100fd,0x00010038

};

static VkImage
make_image(VkFormat fmt, VkSampleCountFlagBits samples,
           VkImageUsageFlags usage, VkDeviceMemory *mem_out)
{
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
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

static void
check_case(VkCommandPool pool, VkPipeline pipe, VkImageView col_ms_iv,
           VkImageView ds_ms_iv, VkImageView ds_res_iv,
           VkAttachmentLoadOp z_load, VkAttachmentStoreOp z_store,
           VkResolveModeFlagBits z_res, VkAttachmentLoadOp s_load,
           VkAttachmentStoreOp s_store, VkResolveModeFlagBits s_res,
           bool expect_z_load, bool expect_s_load)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb_h = VK_NULL_HANDLE;
   CHECK(PROC(AllocateCommandBuffers)(device, &ai, &cb_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb_h);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb_h, &bi) == VK_SUCCESS);

   VkRenderingAttachmentInfo col_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = col_ms_iv,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ds_ms_iv,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .resolveMode = z_res,
      .resolveImageView =
         z_res != VK_RESOLVE_MODE_NONE ? ds_res_iv : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = z_load,
      .storeOp = z_store,
   };
   VkRenderingAttachmentInfo s_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ds_ms_iv,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .resolveMode = s_res,
      .resolveImageView =
         s_res != VK_RESOLVE_MODE_NONE ? ds_res_iv : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = s_load,
      .storeOp = s_store,
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &col_att,
      .pDepthAttachment = &z_att,
      .pStencilAttachment = &s_att,
   };

   PROC(CmdBeginRendering)(cb_h, &ri);
   PROC(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   PROC(CmdDraw)(cb_h, 9, 1, 0, 0);
   struct hk_cs *cs = cmd->current_cs.gfx;
   CHECK(cs != NULL);
   PROC(CmdEndRendering)(cb_h);

   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zc);
   if (z_res != VK_RESOLVE_MODE_NONE) {
      CHECK(zc.z_store);
      CHECK(zc.z_load == expect_z_load);
   }
   if (s_res != VK_RESOLVE_MODE_NONE) {
      CHECK(zc.s_store);
      CHECK(zc.s_load == expect_s_load);
   }

   CHECK(PROC(EndCommandBuffer)(cb_h) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb_h);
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

   VkDeviceMemory mem_c, mem_ds, mem_res;
   VkImage col_ms = make_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &mem_c);
   VkImage ds_ms = make_image(VK_FORMAT_D32_SFLOAT_S8_UINT,
                              VK_SAMPLE_COUNT_4_BIT,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                              &mem_ds);
   VkImage ds_res = make_image(VK_FORMAT_D32_SFLOAT_S8_UINT,
                               VK_SAMPLE_COUNT_1_BIT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               &mem_res);

   VkImageView col_ms_iv =
      make_view(col_ms, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
   VkImageView ds_ms_iv = make_view(
      ds_ms, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   VkImageView ds_res_iv = make_view(
      ds_res, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);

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
      .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
   };
   /* The draw has to be able to write depth and stencil: a plane that nothing
    * changed is neither loaded nor stored. */
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
      .stencilTestEnable = VK_TRUE,
      .front = replace,
      .back = replace,
   };
   VkPipelineColorBlendAttachmentState cba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkFormat col_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo rend_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &col_fmt,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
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
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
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

   /* Depth NONE/NONE + resolve must load depth before storing. */
   check_case(pool, pipe, col_ms_iv, ds_ms_iv, ds_res_iv,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_NONE, true, false);

   /* Stencil NONE/NONE + resolve must load stencil before storing. */
   check_case(pool, pipe, col_ms_iv, ds_ms_iv, ds_res_iv,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_NONE,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, false, true);

   /* Both depth and stencil NONE/NONE + resolve must load both. */
   check_case(pool, pipe, col_ms_iv, ds_ms_iv, ds_res_iv,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
              VK_ATTACHMENT_LOAD_OP_NONE, VK_ATTACHMENT_STORE_OP_NONE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, true, true);

   /* Control: DONT_CARE/DONT_CARE + resolve must NOT force a load. */
   check_case(pool, pipe, col_ms_iv, ds_ms_iv, ds_res_iv,
              VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
              VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
              VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, false, false);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, pipe, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyShaderModule)(device, vs_mod, NULL);
   PROC(DestroyShaderModule)(device, fs_mod, NULL);
   PROC(DestroyImageView)(device, ds_res_iv, NULL);
   PROC(DestroyImageView)(device, ds_ms_iv, NULL);
   PROC(DestroyImageView)(device, col_ms_iv, NULL);
   PROC(DestroyImage)(device, ds_res, NULL);
   PROC(DestroyImage)(device, ds_ms, NULL);
   PROC(DestroyImage)(device, col_ms, NULL);
   PROC(FreeMemory)(device, mem_res, NULL);
   PROC(FreeMemory)(device, mem_ds, NULL);
   PROC(FreeMemory)(device, mem_c, NULL);
   PROC(DestroyDevice)(device, NULL);
   destroy_instance(instance, NULL);
   return 0;
}
