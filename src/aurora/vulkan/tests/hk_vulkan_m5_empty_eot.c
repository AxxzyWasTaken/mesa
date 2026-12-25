/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Test HAL300 (M5 / M6) render passes whose colour attachments are never
 * stored (STORE_OP_DONT_CARE / STORE_OP_NONE with no resolve), including
 * layered, multiview, multisampled, and spilled colour tile layouts.
 *
 * Usage: hk-vulkan-m5-empty-eot [--shim] [--only=TEXT]
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_m5_empty_eot_vert_layer.spv.h"
#include "hk_vulkan_m5_empty_eot_vert_multiview.spv.h"
#include "hk_vulkan_m5_empty_eot_frag.spv.h"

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
           VkSampleCountFlagBits samples, uint32_t layers,
           VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
   struct img_res r = {0};
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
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
      .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {aspect, 0, 1, 0, layers},
   };
   VK_CHECK(vkCreateImageView(dev, &vi, NULL, &r.view));
   return r;
}

static void
destroy_img(VkDevice dev, struct img_res *r)
{
   if (r->view)
      vkDestroyImageView(dev, r->view, NULL);
   if (r->img)
      vkDestroyImage(dev, r->img, NULL);
   if (r->mem)
      vkFreeMemory(dev, r->mem, NULL);
   memset(r, 0, sizeof(*r));
}

static VkShaderModule
make_shader(VkDevice dev, const uint32_t *code, size_t size_B)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size_B,
      .pCode = code,
   };
   VkShaderModule mod = VK_NULL_HANDLE;
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &mod));
   return mod;
}

static VkPipeline
make_pipe(VkDevice dev, VkPipelineLayout layout, VkShaderModule vs,
          VkShaderModule fs, uint32_t rt_count, const VkFormat *rt_fmts,
          VkFormat depth_fmt, VkSampleCountFlagBits samples, uint32_t view_mask)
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
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED,
      .depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   VkPipelineColorBlendAttachmentState blends[MAX_RTS] = {0};
   for (uint32_t i = 0; i < rt_count; ++i)
      blends[i].colorWriteMask = 0xf;
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = rt_count,
      .pAttachments = blends,
   };
   const VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = view_mask,
      .colorAttachmentCount = rt_count,
      .pColorAttachmentFormats = rt_fmts,
      .depthAttachmentFormat = depth_fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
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
   VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe));
   return pipe;
}

struct test_case {
   const char *name;
   uint32_t rt_count;
   VkFormat rt_fmt;
   VkSampleCountFlagBits samples;
   uint32_t layers;
   bool multiview;
   bool has_depth;
   bool draw;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   float z0, z1;
};

static const struct test_case CASES[] = {
   {"rgba8 1-layer 1x depth",           1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_1_BIT, 1, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.0f},
   {"rgba8 2-layer 1x depth",           1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_1_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"rgba8 2-layer 1x nodraw none",     1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_1_BIT, 2, false, false, false, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_NONE,      0.0f,  0.0f},
   {"rgba8 2-layer 2x depth",           1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_2_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"rgba8 2-layer 4x depth",           1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_4_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"2x rgba8 2-layer 1x depth",        2, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_1_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"2x rgba8 2-layer 4x depth",        2, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_4_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"2x rgba16f 2-layer 4x depth",      2, VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_4_BIT, 2, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"2x rgba16f multiview 4x depth",    2, VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_4_BIT, 2, true,  true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
   {"8x rgba32f 1-layer 4x depth",      8, VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, 1, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.375f, 0.0f},
   {"8x rgba32f 1-layer 1x depth",      8, VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, 1, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.625f, 0.0f},
   {"1x rgba32f 1-layer 4x depth",      1, VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, 1, false, true,  true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.50f, 0.0f},
   {"rgba8 2-layer 1x ssbo nodepth",    1, VK_FORMAT_R8G8B8A8_UNORM,      VK_SAMPLE_COUNT_1_BIT, 2, false, false, true,  VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, 0.25f, 0.75f},
};

int
main(int argc, char **argv)
{
   bool shim = false;
   const char *only = NULL;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--shim")) {
         shim = true;
      } else if (!strncmp(argv[i], "--only=", 7)) {
         only = argv[i] + 7;
      } else {
         fprintf(stderr,
                 "Usage: hk-vulkan-m5-empty-eot [--shim] [--only=TEXT]\n");
         return 2;
      }
   }

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-m5-empty-eot",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst = VK_NULL_HANDLE;
   VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

   uint32_t n = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, NULL));
   if (!n) {
      vkDestroyInstance(inst, NULL);
      return 77;
   }
   VkPhysicalDevice *devs = calloc(n, sizeof(*devs));
   VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, devs));
   VkPhysicalDevice phys = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(devs[i], &p);
      if (p.vendorID == 0x106b) {
         phys = devs[i];
         break;
      }
   }
   free(devs);
   if (!phys) {
      vkDestroyInstance(inst, NULL);
      return 77;
   }

   VkPhysicalDeviceDriverProperties drv = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &drv,
   };
   vkGetPhysicalDeviceProperties2(phys, &props2);
   printf("%s, %s\n", props2.properties.deviceName, drv.driverInfo);

   uint32_t qn = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, NULL);
   VkQueueFamilyProperties *qp = calloc(qn, sizeof(*qp));
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qp);
   uint32_t qfam = 0;
   for (uint32_t i = 0; i < qn; ++i) {
      if (qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
         qfam = i;
         break;
      }
   }
   free(qp);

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
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f11,
      .features.fragmentStoresAndAtomics = VK_TRUE,
   };
   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qfam,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VkDevice dev = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
   VkQueue queue = VK_NULL_HANDLE;
   vkGetDeviceQueue(dev, qfam, 0, &queue);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = qfam,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

   VkShaderModule vs_layer =
      make_shader(dev, vert_layer_spv, sizeof(vert_layer_spv));
   VkShaderModule vs_mv =
      make_shader(dev, vert_multiview_spv, sizeof(vert_multiview_spv));
   VkShaderModule fs_mod = make_shader(dev, frag_spv, sizeof(frag_spv));

   const VkDeviceSize rb_size = 2u * W * H * sizeof(float);
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = rb_size,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb_buf = VK_NULL_HANDLE, ssbo_buf = VK_NULL_HANDLE;
   VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &rb_buf));
   bci.size = 64;
   bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
   VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &ssbo_buf));

   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, rb_buf, &mr);
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex =
         find_mem(phys, mr.memoryTypeBits,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory rb_mem = VK_NULL_HANDLE, ssbo_mem = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &rb_mem));
   VK_CHECK(vkBindBufferMemory(dev, rb_buf, rb_mem, 0));
   float *rb_ptr = NULL;
   VK_CHECK(vkMapMemory(dev, rb_mem, 0, rb_size, 0, (void **)&rb_ptr));

   vkGetBufferMemoryRequirements(dev, ssbo_buf, &mr);
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = find_mem(phys, mr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &ssbo_mem));
   VK_CHECK(vkBindBufferMemory(dev, ssbo_buf, ssbo_mem, 0));
   uint32_t *ssbo_ptr = NULL;
   VK_CHECK(vkMapMemory(dev, ssbo_mem, 0, 64, 0, (void **)&ssbo_ptr));

   const VkDescriptorSetLayoutBinding bind = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &bind,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   const VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
   const VkDescriptorBufferInfo dbi = {ssbo_buf, 0, 64};
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi,
   };
   vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

   const VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .offset = 0,
      .size = 2 * sizeof(float),
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

   unsigned run = 0, failed = 0;
   const size_t ncases = sizeof(CASES) / sizeof(CASES[0]);
   for (size_t ci = 0; ci < ncases; ++ci) {
      const struct test_case *tc = &CASES[ci];
      if (only && !strstr(tc->name, only))
         continue;
      ++run;
      printf("%s: ", tc->name);
      fflush(stdout);

      struct img_res rts[MAX_RTS] = {0};
      VkFormat rt_fmts[MAX_RTS];
      for (uint32_t i = 0; i < tc->rt_count; ++i) {
         rt_fmts[i] = tc->rt_fmt;
         rts[i] = create_img(dev, phys, tc->rt_fmt, tc->samples, tc->layers,
                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
      }
      struct img_res depth = {0}, depth_res = {0};
      if (tc->has_depth) {
         depth = create_img(dev, phys, VK_FORMAT_D32_SFLOAT, tc->samples,
                            tc->layers,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_DEPTH_BIT);
         if (tc->samples != VK_SAMPLE_COUNT_1_BIT) {
            depth_res =
               create_img(dev, phys, VK_FORMAT_D32_SFLOAT,
                          VK_SAMPLE_COUNT_1_BIT, tc->layers,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT);
         }
      }

      const uint32_t view_mask = tc->multiview ? ((1u << tc->layers) - 1u) : 0u;
      VkPipeline pipe = VK_NULL_HANDLE;
      if (tc->draw) {
         pipe = make_pipe(dev, pl, tc->multiview ? vs_mv : vs_layer, fs_mod,
                          tc->rt_count, rt_fmts,
                          tc->has_depth ? VK_FORMAT_D32_SFLOAT
                                        : VK_FORMAT_UNDEFINED,
                          tc->samples, view_mask);
      }

      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd = VK_NULL_HANDLE;
      VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
      const VkCommandBufferBeginInfo cbbi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

      VkImageMemoryBarrier barriers[MAX_RTS + 2];
      uint32_t nb = 0;
      for (uint32_t i = 0; i < tc->rt_count; ++i) {
         barriers[nb++] = (VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = rts[i].img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, tc->layers},
         };
      }
      if (tc->has_depth) {
         barriers[nb++] = (VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = depth.img,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, tc->layers},
         };
         if (depth_res.img) {
            barriers[nb++] = (VkImageMemoryBarrier){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
               .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               .image = depth_res.img,
               .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, tc->layers},
            };
         }
      }
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, 0, NULL, 0,
                           NULL, nb, barriers);

      VkRenderingAttachmentInfo color_atts[MAX_RTS] = {0};
      for (uint32_t i = 0; i < tc->rt_count; ++i) {
         color_atts[i] = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = rts[i].view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = tc->load_op,
            .storeOp = tc->store_op,
            .clearValue.color.float32 = {0.1f, 0.2f, 0.3f, 1.0f},
         };
      }
      const VkRenderingAttachmentInfo depth_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = depth.view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .resolveMode =
            depth_res.img ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE,
         .resolveImageView = depth_res.view,
         .resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil = {1.0f, 0},
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {W, H}},
         .layerCount = tc->multiview ? 1 : tc->layers,
         .viewMask = view_mask,
         .colorAttachmentCount = tc->rt_count,
         .pColorAttachments = color_atts,
         .pDepthAttachment = tc->has_depth ? &depth_att : NULL,
      };
      vkCmdBeginRendering(cmd, &ri);
      if (tc->draw) {
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1,
                                 &dset, 0, NULL);
         const float zs[2] = {tc->z0, tc->z1};
         vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(zs),
                            zs);
         vkCmdDraw(cmd, 3, tc->multiview ? 1 : tc->layers, 0, 0);
      }
      vkCmdEndRendering(cmd);

      if (tc->has_depth) {
         VkImage src_img = depth_res.img ? depth_res.img : depth.img;
         const VkImageMemoryBarrier b = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .image = src_img,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, tc->layers},
         };
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0,
                              NULL, 1, &b);
         const VkBufferImageCopy bic = {
            .bufferOffset = 0,
            .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, tc->layers},
            .imageExtent = {W, H, 1},
         };
         vkCmdCopyImageToBuffer(cmd, src_img,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1,
                                &bic);
      }

      const VkResult end_r = vkEndCommandBuffer(cmd);
      if (end_r != VK_SUCCESS) {
         printf("FAIL, vkEndCommandBuffer returned %d\n", end_r);
         ++failed;
      } else if (shim) {
         printf("recorded\n");
      } else {
         memset(rb_ptr, 0, rb_size);
         memset(ssbo_ptr, 0, 64);
         const VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
         };
         VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
         VK_CHECK(vkQueueWaitIdle(queue));

         bool ok = true;
         if (tc->has_depth) {
            for (uint32_t l = 0; l < tc->layers; ++l) {
               const float want = l == 0 ? tc->z0 : tc->z1;
               unsigned bad = 0;
               float first_bad = 0.0f;
               for (uint32_t p = 0; p < W * H; ++p) {
                  const float got = rb_ptr[l * W * H + p];
                  if (fabsf(got - want) > 1e-4f) {
                     if (!bad)
                        first_bad = got;
                     ++bad;
                  }
               }
               if (bad) {
                  printf("FAIL, layer %u depth %u/%u wrong (first %f, want %f)\n",
                         l, bad, W * H, first_bad, want);
                  ok = false;
               }
            }
         } else if (tc->draw) {
            for (uint32_t l = 0; l < tc->layers; ++l) {
               if (ssbo_ptr[l] != W * H) {
                  printf("FAIL, layer %u ssbo %u (want %u)\n", l, ssbo_ptr[l],
                         W * H);
                  ok = false;
               }
            }
         }
         if (ok)
            printf("ok\n");
         else
            ++failed;
      }

      vkFreeCommandBuffers(dev, pool, 1, &cmd);
      if (pipe)
         vkDestroyPipeline(dev, pipe, NULL);
      for (uint32_t i = 0; i < tc->rt_count; ++i)
         destroy_img(dev, &rts[i]);
      destroy_img(dev, &depth);
      destroy_img(dev, &depth_res);
   }

   if (!run)
      printf("no case ran\n");
   printf("%s\n", (failed || !run) ? "FAIL" : "pass");
   return (failed || !run) ? 1 : 0;
}
