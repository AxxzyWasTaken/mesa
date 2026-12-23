/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The BVH planners solve the budgets of a tree node in straight code. The only
 * loop of their collapse programs goes up the tree, one node at a time.
 *
 * Solving takes 28 sums of two array elements. As a loop nest over the budgets
 * and their splits, which NIR does not unroll, every element is a select over
 * the whole array, and a node costs eight to thirteen times the instructions.
 *
 * Usage: hk-vulkan-plan-loops
 * Exit status 0 = pass. Nothing is submitted.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "bvh/hk_build_interface.h"

static const uint32_t gen1_collapse[] = {
#include "bvh/hk_agx3_gen1_plan_collapse.spv.h"
};
static const uint32_t m5_collapse[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse.spv.h"
};

static const struct {
   const char *name;
   const uint32_t *code;
   size_t size;
} programs[] = {
   {"gen1", gen1_collapse, sizeof(gen1_collapse)},
   {"m5", m5_collapse, sizeof(m5_collapse)},
};

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

/* The statistic `name` of a pipeline of one shader. */
static uint64_t
statistic(VkDevice dev, VkPipeline pipeline, const char *name)
{
   PFN_vkGetPipelineExecutableStatisticsKHR get =
      (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
         dev, "vkGetPipelineExecutableStatisticsKHR");
   const VkPipelineExecutableInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
      .pipeline = pipeline,
   };
   uint32_t count = 0;
   CHECK(get(dev, &info, &count, NULL));
   VkPipelineExecutableStatisticKHR *stats = calloc(count, sizeof(*stats));
   if (!stats)
      exit(2);
   for (uint32_t i = 0; i < count; ++i)
      stats[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
   CHECK(get(dev, &info, &count, stats));
   for (uint32_t i = 0; i < count; ++i) {
      if (!strcmp(stats[i].name, name)) {
         const uint64_t value = stats[i].value.u64;
         free(stats);
         return value;
      }
   }
   fprintf(stderr, "no statistic %s\n", name);
   exit(2);
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-plan-loops",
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

   /* The planners use many features: enable what the device has. */
   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executables = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &executables,
   };
   VkPhysicalDeviceVulkan11Features vk11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &vk12,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk11,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   /* The driver builds its own programs without bounds checks. */
   features.features.robustBufferAccess = VK_FALSE;
   if (!executables.pipelineExecutableInfo) {
      fprintf(stderr, "no pipeline statistics\n");
      return 2;
   }

   const char *extension = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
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
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));

   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct hk_agx3_plan_args),
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

   bool passed = true;
   for (unsigned i = 0; i < COUNT(programs); ++i) {
      const VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = programs[i].size,
         .pCode = programs[i].code,
      };
      VkShaderModule module;
      CHECK(vkCreateShaderModule(dev, &smci, NULL, &module));
      const VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
         .layout = layout,
      };
      VkPipeline pipeline;
      CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                     &pipeline));
      const uint64_t loops = statistic(dev, pipeline, "Loops");
      printf("%s collapse: %u loops, %u instructions, %u threads\n",
             programs[i].name, (unsigned)loops,
             (unsigned)statistic(dev, pipeline, "Instructions"),
             (unsigned)statistic(dev, pipeline, "Threads"));
      passed &= loops == 1;
      vkDestroyPipeline(dev, pipeline, NULL);
      vkDestroyShaderModule(dev, module, NULL);
   }
   if (!passed)
      fprintf(stderr, "only the loop up the tree may remain\n");

   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return passed ? 0 : 1;
}
