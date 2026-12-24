/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pipeline must be created when its vertex shader stores to and loads from a
 * storage image and also writes the point size.
 *
 * Each store to an image that the shader reads has a fence behind it. With the
 * image bounds left to the hardware, the stores, fences and loads share one
 * block with the vertex outputs, and the scheduler can put the outputs ahead of
 * them. AGX3B writes the point size only from a bundle right before the end of
 * the program, so vkCreateGraphicsPipelines returned VK_ERROR_UNKNOWN if the
 * compiler could not move the outputs back.
 *
 * Usage: hk-vulkan-vertex-storage-image
 * Exit status 0 = pass, 77 = a feature is missing.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_vertex_storage_image_1d.spv.h"
#include "hk_vulkan_vertex_storage_image_1d_array.spv.h"
#include "hk_vulkan_vertex_storage_image_1d_array_format.spv.h"
#include "hk_vulkan_vertex_storage_image_1d_format.spv.h"
#include "hk_vulkan_vertex_storage_image_2d.spv.h"
#include "hk_vulkan_vertex_storage_image_2d_array.spv.h"
#include "hk_vulkan_vertex_storage_image_2d_array_format.spv.h"
#include "hk_vulkan_vertex_storage_image_2d_format.spv.h"
#include "hk_vulkan_vertex_storage_image_3d.spv.h"
#include "hk_vulkan_vertex_storage_image_3d_format.spv.h"
#include "hk_vulkan_vertex_storage_image_cube.spv.h"
#include "hk_vulkan_vertex_storage_image_cube_format.spv.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define CASE(name) {#name, name##_spv, sizeof(name##_spv)}

static const struct {
   const char *name;
   const uint32_t *code;
   size_t size;
} cases[] = {
   CASE(image_1d),       CASE(image_1d_format),
   CASE(image_1d_array), CASE(image_1d_array_format),
   CASE(image_2d),       CASE(image_2d_format),
   CASE(image_2d_array), CASE(image_2d_array_format),
   CASE(image_3d),       CASE(image_3d_format),
   CASE(image_cube),     CASE(image_cube_format),
};

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-vertex-storage-image",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);

   VkPhysicalDeviceImageRobustnessFeatures robustness = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &robustness,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   if (!robustness.robustImageAccess ||
       !features.features.vertexPipelineStoresAndAtomics ||
       !features.features.shaderStorageImageReadWithoutFormat ||
       !features.features.shaderStorageImageWriteWithoutFormat) {
      printf("%s: a feature is missing, skipping\n", props.deviceName);
      vkDestroyInstance(instance, NULL);
      return 77;
   }
   features.features = (VkPhysicalDeviceFeatures){
      .vertexPipelineStoresAndAtomics = VK_TRUE,
      .shaderStorageImageReadWithoutFormat = VK_TRUE,
      .shaderStorageImageWriteWithoutFormat = VK_TRUE,
   };

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));

   VkDescriptorSetLayoutBinding bindings[2];
   for (uint32_t i = 0; i < 2; ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      };
   }
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &set_layout));
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
   };
   const VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass pass;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &pass));

   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .rasterizerDiscardEnable = VK_TRUE,
      .lineWidth = 1.0f,
   };

   printf("%s\n", props.deviceName);
   unsigned failed = 0;
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      const VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = cases[i].size,
         .pCode = cases[i].code,
      };
      VkShaderModule module;
      CHECK(vkCreateShaderModule(dev, &smci, NULL, &module));
      const VkPipelineShaderStageCreateInfo stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = module,
         .pName = "main",
      };
      const VkGraphicsPipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 1,
         .pStages = &stage,
         .pVertexInputState = &vertex_input,
         .pInputAssemblyState = &input_assembly,
         .pRasterizationState = &rasterization,
         .layout = layout,
         .renderPass = pass,
      };
      VkPipeline pipeline = VK_NULL_HANDLE;
      r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                    &pipeline);
      printf("%s %s: %d\n", r == VK_SUCCESS ? "ok  " : "FAIL", cases[i].name, r);
      failed += r != VK_SUCCESS;
      vkDestroyPipeline(dev, pipeline, NULL);
      vkDestroyShaderModule(dev, module, NULL);
   }

   vkDestroyRenderPass(dev, pass, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "pass");
   return failed ? 1 : 0;
}
