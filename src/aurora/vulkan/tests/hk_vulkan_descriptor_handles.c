/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Descriptors used on both sides of a point where the compiler splits a
 * shader. The compiler's handle for a descriptor is not a value, so the two
 * sides cannot share one through a phi (mesa#3700: a null dereference while
 * compiling, or a sampler that is never set).
 *
 * Cases: a mesh shader whose workgroup M5 pads, with every pair of a storage
 * image store, load and atomic, a sampled image and a uniform texel buffer
 * around a barrier; a task shader that launches from inside a loop; a fragment
 * shader that discards inside an if. Each draws one triangle over the whole
 * attachment and checks what the shaders read and wrote.
 *
 * --shim: the no-op DRM shim runs no shaders, so only check that everything
 * compiles and records.
 *
 * Exit status 0 pass, 1 fail (wrong value or lost device), 2 setup error, 77
 * without mesh shaders.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_descriptor_handles_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(r_ == VK_ERROR_DEVICE_LOST ? 1 : 2);                             \
      }                                                                        \
   } while (0)

#define SIZE 8

/* Byte offsets in the one buffer. */
#define TEXELS_AT 1024
#define IMAGE_AT  2048
#define COLOR_AT  3072
#define BUFFER_B  4096

/* What the images and the texel buffer hold. */
#define IMAGE_TEXEL 3
static const uint32_t texture_texel[2] = {5, 7};
static const uint32_t buffer_texel[2] = {9, 10};

enum use { STORE, LOAD, ATOMIC, SAMPLE, TEXEL_BUFFER, USES, NONE = USES };
static const char *const use_name[] = {"store", "load", "atomic", "sample",
                                       "texel buffer"};

static VkDevice dev;

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CHECK(vkCreateShaderModule(dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size, .pCode = code},
      NULL, &m));
   return m;
}

static uint32_t
memory_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
            VkMemoryPropertyFlags flags)
{
   for (uint32_t type = 0; type < mp->memoryTypeCount; ++type) {
      if ((bits & (1u << type)) &&
          (mp->memoryTypes[type].propertyFlags & flags) == flags)
         return type;
   }
   exit(2);
}

static VkImage
image(const VkPhysicalDeviceMemoryProperties *mp, uint32_t w, uint32_t h,
      uint32_t layers, VkImageUsageFlags usage)
{
   VkImage img;
   CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R32_UINT,
      .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage}, NULL, &img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img, &req);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(mp, req.memoryTypeBits, 0)}, NULL, &mem));
   CHECK(vkBindImageMemory(dev, img, mem, 0));
   return img;
}

static VkImageView
view(VkImage img, uint32_t layer)
{
   VkImageView v;
   CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_UINT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, layer, 1}},
      NULL, &v));
   return v;
}

/* Everything before is visible to everything after, the host included. */
static void
full_barrier(VkCommandBuffer cmd)
{
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &(VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT |
                          VK_ACCESS_2_HOST_READ_BIT}});
}

static void
to_general(VkCommandBuffer cmd, VkImage img, uint32_t layers)
{
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &(VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = img,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}}});
}

static void
copy_layer(VkCommandBuffer cmd, VkImage img, uint32_t w, uint32_t h,
           VkBuffer buf, VkDeviceSize at)
{
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_GENERAL, buf, 1,
      &(VkBufferImageCopy){
         .bufferOffset = at,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {w, h, 1}});
}

/* What use_descriptor() in the mesh shader does. */
static uint32_t
expected_use(enum use use, unsigned i, uint32_t x, uint32_t texel[2])
{
   switch (use) {
   case STORE:
      texel[i] = x + 11;
      return x;
   case LOAD:
      return x * 16 + texel[i];
   case ATOMIC:
      return x * 16 + texel[i]++;
   case SAMPLE:
      return x * 16 + texture_texel[i];
   default:
      return x * 16 + buffer_texel[i];
   }
}

static uint32_t
expected_discard_color(void)
{
   uint32_t x = buffer_texel[0];
   for (unsigned i = 0; i < 32; ++i)
      x = (x ^ (x >> 7)) * 1664525u + 1013904223u;
   return x ^ buffer_texel[1];
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   VkInstance inst;
   CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3}},
      NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   if (vkEnumeratePhysicalDevices(inst, &n, &pdev) < 0 || n == 0)
      return 2;

   VkPhysicalDeviceMeshShaderFeaturesEXT have = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
   vkGetPhysicalDeviceFeatures2(pdev, &(VkPhysicalDeviceFeatures2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &have});
   if (!have.meshShader) {
      printf("no mesh shaders\n");
      return 77;
   }

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .meshShader = true, .taskShader = have.taskShader};
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &mesh_features, .dynamicRendering = true,
      .synchronization2 = true};
   const char *ext = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   const float prio = 1;
   CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio},
      .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .vertexPipelineStoresAndAtomics = true,
         .shaderSampledImageArrayDynamicIndexing = true}},
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);

   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = BUFFER_B,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(&mp, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
      NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   uint8_t *map;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   volatile uint32_t *words = (volatile uint32_t *)map;
   const volatile uint32_t *image_out = (volatile uint32_t *)(map + IMAGE_AT);
   const volatile uint32_t *color_out = (volatile uint32_t *)(map + COLOR_AT);
   VkBufferView texels;
   CHECK(vkCreateBufferView(dev, &(VkBufferViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = buf,
      .format = VK_FORMAT_R32_UINT, .offset = TEXELS_AT,
      .range = sizeof(buffer_texel)}, NULL, &texels));

   /* Layer 0 is the storage image, layers 1 and 2 are sampled. */
   const VkImage storage = image(&mp, 2, 1, 3,
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   const VkImage target = image(&mp, SIZE, SIZE, 1,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   const VkImageView target_view = view(target, 0);
   VkSampler nearest;
   CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE}, NULL, &nearest));

   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER};
   VkDescriptorSetLayoutBinding bindings[5];
   VkDescriptorPoolSize sizes[5];
   for (unsigned i = 0; i < 5; ++i) {
      const uint32_t count = types[i] == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ? 2 : 1;
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i, .descriptorType = types[i], .descriptorCount = count,
         .stageFlags = VK_SHADER_STAGE_ALL};
      sizes[i] = (VkDescriptorPoolSize){types[i], count};
   }
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 5, .pBindings = bindings}, NULL, &set_layout));
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout}, NULL, &layout));
   VkDescriptorPool desc_pool;
   CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 5, .pPoolSizes = sizes}, NULL, &desc_pool));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = desc_pool, .descriptorSetCount = 1,
      .pSetLayouts = &set_layout}, &set));
   const VkDescriptorImageInfo storage_info = {
      .imageView = view(storage, 0), .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
   const VkDescriptorImageInfo sampled_info[2] = {
      {.imageView = view(storage, 1), .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      {.imageView = view(storage, 2), .imageLayout = VK_IMAGE_LAYOUT_GENERAL}};
   const VkDescriptorImageInfo sampler_info = {.sampler = nearest};
   VkWriteDescriptorSet writes[5];
   for (unsigned i = 0; i < 5; ++i) {
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
         .dstBinding = i, .descriptorCount = bindings[i].descriptorCount,
         .descriptorType = types[i]};
   }
   writes[0].pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, 256};
   writes[1].pImageInfo = &storage_info;
   writes[2].pTexelBufferView = &texels;
   writes[3].pImageInfo = sampled_info;
   writes[4].pImageInfo = &sampler_info;
   vkUpdateDescriptorSets(dev, 5, writes, 0, NULL);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1}, &cmd));
   PFN_vkCmdDrawMeshTasksEXT draw_mesh = (PFN_vkCmdDrawMeshTasksEXT)
      vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksEXT");

   const VkShaderModule task = have.taskShader
      ? module(dh_task, sizeof(dh_task)) : VK_NULL_HANDLE;
   const VkShaderModule mesh = module(dh_mesh, sizeof(dh_mesh));
   const VkShaderModule frag = module(dh_frag, sizeof(dh_frag));

   /* Every pair of uses, then the two launches and the discard. */
   const unsigned pairs = USES * USES;
   unsigned failed = 0, ran = 0;
   for (unsigned c = 0; c < pairs + 3; ++c) {
      const bool is_task = c == pairs || c == pairs + 1;
      const bool is_discard = c == pairs + 2;
      if (is_task && !have.taskShader)
         continue;

      char name[64];
      uint32_t use[2] = {NONE, NONE};
      uint32_t texel[2] = {IMAGE_TEXEL, IMAGE_TEXEL};
      uint32_t start = 0, result = 0, left = 1;
      if (is_task) {
         /* 0, 3, 6: launch from the loop. 1, 4, 7: leave it and launch. */
         start = c - pairs;
         result = start ? 7 * 16 + IMAGE_TEXEL : 6;
         snprintf(name, sizeof(name), "task launch %s a loop",
                  start ? "behind" : "in");
      } else if (is_discard) {
         left = expected_discard_color();
         snprintf(name, sizeof(name), "discard in an if");
      } else {
         use[0] = c / USES;
         use[1] = c % USES;
         for (unsigned i = 0; i < 2; ++i)
            result = expected_use((enum use)use[i], i, result, texel);
         snprintf(name, sizeof(name), "mesh %s, barrier, %s", use_name[use[0]],
                  use_name[use[1]]);
      }

      const uint32_t discard = is_discard;
      const VkSpecializationMapEntry entries[2] = {{0, 0, 4}, {1, 4, 4}};
      const VkSpecializationInfo mesh_spec = {2, entries, sizeof(use), use};
      const VkSpecializationInfo frag_spec = {1, entries, 4, &discard};
      const VkPipelineShaderStageCreateInfo stages[3] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_MESH_BIT_EXT, .module = mesh,
          .pName = "main", .pSpecializationInfo = &mesh_spec},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag,
          .pName = "main", .pSpecializationInfo = &frag_spec},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_TASK_BIT_EXT, .module = task,
          .pName = "main"},
      };
      const VkFormat format = VK_FORMAT_R32_UINT;
      const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
      const VkRect2D area = {{0, 0}, {SIZE, SIZE}};
      VkPipeline pipeline;
      CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = 1, .pColorAttachmentFormats = &format},
            .stageCount = is_task ? 3 : 2, .pStages = stages,
            .pViewportState = &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1, .pViewports = &viewport,
               .scissorCount = 1, .pScissors = &area},
            .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1},
            .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
            .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments = &(VkPipelineColorBlendAttachmentState){
                  .colorWriteMask = VK_COLOR_COMPONENT_R_BIT}},
            .layout = layout}, NULL, &pipeline));

      memset(map, 0, BUFFER_B);
      words[1] = start;
      memcpy(map + TEXELS_AT, buffer_texel, sizeof(buffer_texel));

      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      to_general(cmd, storage, 3);
      to_general(cmd, target, 1);
      const uint32_t fill[3] = {IMAGE_TEXEL, texture_texel[0], texture_texel[1]};
      for (uint32_t layer = 0; layer < 3; ++layer) {
         vkCmdClearColorImage(cmd, storage, VK_IMAGE_LAYOUT_GENERAL,
            &(VkClearColorValue){.uint32 = {fill[layer]}}, 1,
            &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, layer,
                                       1});
      }
      full_barrier(cmd);
      vkCmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = area, .layerCount = 1, .colorAttachmentCount = 1,
         .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = target_view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                              &set, 0, NULL);
      draw_mesh(cmd, 1, 1, 1);
      vkCmdEndRendering(cmd);
      full_barrier(cmd);
      copy_layer(cmd, storage, 2, 1, buf, IMAGE_AT);
      copy_layer(cmd, target, SIZE, SIZE, buf, COLOR_AT);
      full_barrier(cmd);
      CHECK(vkEndCommandBuffer(cmd));
      CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkDestroyPipeline(dev, pipeline, NULL);
      ran++;
      if (shim) {
         printf("%-42s recorded\n", name);
         continue;
      }

      bool ok = words[2] == result && image_out[0] == texel[0] &&
                image_out[1] == texel[1];
      unsigned wrong_pixels = 0;
      for (unsigned i = 0; i < SIZE * SIZE; ++i)
         wrong_pixels += color_out[i] != (i % SIZE < SIZE / 2 ? left : 1);
      ok &= wrong_pixels == 0;
      printf("%-42s %s\n", name, ok ? "PASS" : "FAIL");
      if (!ok) {
         printf("   result %#x (%#x), image %u %u (%u %u), %u wrong pixels, "
                "first %#x (%#x)\n", words[2], result, image_out[0],
                image_out[1], texel[0], texel[1], wrong_pixels, color_out[0],
                left);
      }
      failed += !ok;
   }
   printf("%u cases, %u failed\n", ran, failed);
   return failed != 0;
}
