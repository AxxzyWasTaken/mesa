/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The Direct3D 12 feature level that an unmodified vkd3d-proton derives from
 * the driver, by the rules of its d3d12_device_caps_init_feature_level(), up
 * to 12_1. Games refuse to start on a level that is too low, and each level
 * takes many features at once, so losing one of them goes unnoticed here.
 *
 * Usage: hk-vulkan-d3d12-feature-level <expected level, e.g. 12_1>
 *
 * Also checks that the pixel interlock, which the hardware orders by covered
 * sample, is reported to vkd3d-proton only, and that a pipeline with a
 * rasterizer ordered view compiles. Nothing is submitted.
 *
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "agx3b_vulkan_gpl_fast_link_shaders.h"
#include "hk_rov_shaders.h"

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s:%d: %s: %d\n", __FILE__, __LINE__, #call, r);     \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

/* D3D12_UAV_SLOT_COUNT */
#define UAV_SLOTS 64

static VkInstance
open_instance(const char *engine, VkPhysicalDevice *pdev)
{
   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo = &(VkApplicationInfo){
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "d3d12-feature-level",
            .pEngineName = engine,
            .apiVersion = VK_API_VERSION_1_3}},
      NULL, &instance));
   uint32_t n = 1;
   vkEnumeratePhysicalDevices(instance, &n, pdev);
   if (n == 0) {
      fprintf(stderr, "no Vulkan device\n");
      exit(2);
   }
   return instance;
}

static bool
has_extension(VkPhysicalDevice pdev, const char *name)
{
   uint32_t n = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, NULL));
   VkExtensionProperties *ext = calloc(n, sizeof(*ext));
   if (!ext)
      exit(2);
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, ext));
   bool found = false;
   for (uint32_t i = 0; i < n; ++i)
      found |= !strcmp(ext[i].extensionName, name);
   free(ext);
   return found;
}

static bool
has_sparse_queue(VkPhysicalDevice pdev)
{
   VkQueueFamilyProperties families[8];
   uint32_t n = ARRAY_LEN(families);
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &n, families);
   for (uint32_t i = 0; i < n; ++i) {
      if (families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)
         return true;
   }
   return false;
}

/* TypedUAVLoadAdditionalFormats: all of the formats or none. */
static bool
has_typed_uav_loads(VkPhysicalDevice pdev)
{
   static const VkFormat formats[] = {
      VK_FORMAT_R32_SFLOAT,          VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,            VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_UINT,   VK_FORMAT_R32G32B32A32_SINT,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UINT,
      VK_FORMAT_R16G16B16A16_SINT,   VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_UINT,       VK_FORMAT_R8G8B8A8_SINT,
      VK_FORMAT_R16_SFLOAT,          VK_FORMAT_R16_UINT,
      VK_FORMAT_R16_SINT,            VK_FORMAT_R8_UNORM,
      VK_FORMAT_R8_UINT,             VK_FORMAT_R8_SINT,
   };
   const VkFormatFeatureFlags2 need =
      VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
   for (unsigned i = 0; i < ARRAY_LEN(formats); ++i) {
      VkFormatProperties3 props3 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
      VkFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &props3};
      vkGetPhysicalDeviceFormatProperties2(pdev, formats[i], &props);
      if ((props3.optimalTilingFeatures & need) != need)
         return false;
   }
   return true;
}

static void
get_interlock(VkPhysicalDevice pdev,
              VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT *interlock)
{
   *interlock = (VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT){
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = interlock};
   vkGetPhysicalDeviceFeatures2(pdev, &features);
}

/* A level stops at the first thing it lacks, which is named. */
#define NEED(level, condition)                                                 \
   do {                                                                        \
      if (!(condition)) {                                                      \
         printf("no feature level " level ": %s\n", #condition);               \
         return reached;                                                       \
      }                                                                        \
   } while (0)

static const char *
feature_level(VkPhysicalDevice pdev)
{
   VkPhysicalDeviceVulkan12Properties props12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &props12};
   vkGetPhysicalDeviceProperties2(pdev, &props2);
   const VkPhysicalDeviceLimits limits = props2.properties.limits;
   const VkPhysicalDeviceSparseProperties sparse =
      props2.properties.sparseProperties;

   VkPhysicalDeviceFeatures features;
   vkGetPhysicalDeviceFeatures(pdev, &features);
   VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock;
   get_interlock(pdev, &interlock);

   const char *reached = "11_0";
   NEED("11_1", features.logicOp);
   NEED("11_1", features.vertexPipelineStoresAndAtomics);
   NEED("11_1", limits.maxPerStageDescriptorStorageBuffers >= UAV_SLOTS);
   NEED("11_1", limits.maxPerStageDescriptorStorageImages >= UAV_SLOTS);
   reached = "11_1";

   /* Tiled resources tier 2 */
   NEED("12_0", features.sparseBinding);
   NEED("12_0", features.sparseResidencyAliased);
   NEED("12_0", features.sparseResidencyBuffer);
   NEED("12_0", features.sparseResidencyImage2D);
   NEED("12_0", sparse.residencyStandard2DBlockShape);
   NEED("12_0", has_sparse_queue(pdev));
   NEED("12_0", features.shaderResourceResidency);
   NEED("12_0", features.shaderResourceMinLod);
   NEED("12_0", !sparse.residencyAlignedMipSize);
   NEED("12_0", sparse.residencyNonResidentStrict);
   NEED("12_0", props12.filterMinmaxSingleComponentFormats);
   NEED("12_0", has_typed_uav_loads(pdev));
   reached = "12_0";

   /* Rasterizer ordered views and conservative rasterization tier 1 */
   NEED("12_1", interlock.fragmentShaderSampleInterlock);
   NEED("12_1", interlock.fragmentShaderPixelInterlock);
   NEED("12_1", has_extension(pdev, "VK_EXT_conservative_rasterization"));
   return "12_1";
}

static VkResult
create_rov_pipeline(VkDevice dev, VkSampleCountFlagBits samples)
{
   VkShaderModule vs, fs;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(gpl_fast_link_vert),
         .pCode = gpl_fast_link_vert},
      NULL, &vs));
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(hk_rov_frag),
         .pCode = hk_rov_frag},
      NULL, &fs));

   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &(VkDescriptorSetLayoutBinding){
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT}},
      NULL, &set_layout));
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout},
      NULL, &layout));

   const VkPipelineShaderStageCreateInfo stages[] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = vs,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = fs,
       .pName = "main"},
   };
   VkPipeline pipeline = VK_NULL_HANDLE;
   const VkResult result = vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &(VkPipelineRenderingCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO},
         .stageCount = ARRAY_LEN(stages),
         .pStages = stages,
         .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
         .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
         .pViewportState = &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .pViewports = &(VkViewport){0, 0, 64, 64, 0, 1},
            .scissorCount = 1,
            .pScissors = &(VkRect2D){{0, 0}, {64, 64}}},
         .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .lineWidth = 1},
         .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = samples},
         .layout = layout},
      NULL, &pipeline);

   vkDestroyPipeline(dev, pipeline, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   return result;
}

int
main(int argc, char **argv)
{
   if (argc != 2) {
      fprintf(stderr, "usage: %s <expected feature level>\n", argv[0]);
      return 2;
   }

   unsigned failures = 0;
   VkPhysicalDevice pdev;
   VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock;

   VkInstance instance = open_instance("other", &pdev);
   get_interlock(pdev, &interlock);
   if (!interlock.fragmentShaderSampleInterlock ||
       interlock.fragmentShaderPixelInterlock) {
      fprintf(stderr, "FAIL: any engine: sample interlock %u, pixel %u\n",
              interlock.fragmentShaderSampleInterlock,
              interlock.fragmentShaderPixelInterlock);
      failures++;
   }
   vkDestroyInstance(instance, NULL);

   /* The engine name that vkd3d-proton passes. */
   instance = open_instance("vkd3d", &pdev);
   const char *level = feature_level(pdev);
   if (strcmp(level, argv[1])) {
      fprintf(stderr, "FAIL: feature level %s, expected %s\n", level, argv[1]);
      failures++;
   }

   get_interlock(pdev, &interlock);
   VkDevice dev;
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &(VkPhysicalDeviceVulkan13Features){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .pNext = &interlock,
            .dynamicRendering = VK_TRUE},
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueCount = 1,
            .pQueuePriorities = (float[]){1}},
         .enabledExtensionCount = 1,
         .ppEnabledExtensionNames =
            (const char *[]){"VK_EXT_fragment_shader_interlock"},
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){.fragmentStoresAndAtomics = VK_TRUE}},
      NULL, &dev));
   static const VkSampleCountFlagBits samples[] = {VK_SAMPLE_COUNT_1_BIT,
                                                   VK_SAMPLE_COUNT_4_BIT};
   for (unsigned i = 0; i < ARRAY_LEN(samples); ++i) {
      const VkResult result = create_rov_pipeline(dev, samples[i]);
      if (result != VK_SUCCESS) {
         fprintf(stderr, "FAIL: ordered view at %u samples: %d\n", samples[i],
                 result);
         failures++;
      }
   }
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return failures ? 1 : 0;
}
