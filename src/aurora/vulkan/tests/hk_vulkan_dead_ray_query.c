/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A compute pipeline must be created when the optimizer removes every ray
 * query of its shader: one behind a specialization constant that is off, in a
 * loop that runs zero times, or whose result nothing reads. The driver counts
 * the queries before it drops the dead ones, and the Gen1 lowering refuses a
 * shader without any, so vkCreateComputePipelines returned VK_ERROR_UNKNOWN.
 *
 * The same shaders are also created with the query on. The acceleration
 * structure binding is a null descriptor, which every query misses, so the
 * test then dispatches each pipeline and checks what it wrote. The no-op DRM
 * shim runs nothing, so --shim stops after pipeline creation.
 *
 * Usage: hk-vulkan-dead-ray-query [--shim]
 * Exit status 0 = pass, 77 = no ray queries on this device.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_dead_ray_query_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define INVOCATIONS 64u
#define UNWRITTEN   0xdeadbeefu
#define WRITTEN     0x600d0000u

static const struct {
   const char *name;
   const uint32_t *code;
   size_t size;
   uint32_t query;
} cases[] = {
   {"branch, off", dead_ray_query_branch, sizeof(dead_ray_query_branch), 0},
   {"branch, on", dead_ray_query_branch, sizeof(dead_ray_query_branch), 1},
   {"loop, off", dead_ray_query_loop, sizeof(dead_ray_query_loop), 0},
   {"loop, on", dead_ray_query_loop, sizeof(dead_ray_query_loop), 1},
   {"unread", dead_ray_query_unread, sizeof(dead_ray_query_unread), 0},
};

static bool
has_extension(VkPhysicalDevice pdev, const char *name)
{
   uint32_t count = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *props = calloc(count, sizeof(*props));
   if (!props)
      exit(2);
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, props));
   bool found = false;
   for (uint32_t i = 0; i < count; ++i)
      found |= !strcmp(props[i].extensionName, name);
   free(props);
   return found;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-dead-ray-query",
      .apiVersion = VK_API_VERSION_1_2,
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

   const char *extensions[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
   };
   const uint32_t extension_count = sizeof(extensions) / sizeof(extensions[0]);
   for (uint32_t i = 0; i < extension_count; ++i) {
      if (!has_extension(pdev, extensions[i])) {
         printf("%s: no %s, skipping\n", props.deviceName, extensions[i]);
         vkDestroyInstance(instance, NULL);
         return 77;
      }
   }

   VkPhysicalDeviceRobustness2FeaturesEXT robustness2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
      .nullDescriptor = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &robustness2,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &ray_query,
      .accelerationStructure = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &as_features,
      .bufferDeviceAddress = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = extension_count,
      .ppEnabledExtensionNames = extensions,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = INVOCATIONS * sizeof(uint32_t),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev, buffer, &reqs);
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & host) != host))
      type++;
   if (type == mem.memoryTypeCount) {
      fprintf(stderr, "no host-coherent memory\n");
      return 2;
   }
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &memory));
   CHECK(vkBindBufferMemory(dev, buffer, memory, 0));
   uint32_t *words;
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&words));

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {.binding = 0,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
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

   const VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = sizes,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
   const VkAccelerationStructureKHR null_as = VK_NULL_HANDLE;
   const VkWriteDescriptorSetAccelerationStructureKHR as_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &null_as,
   };
   const VkDescriptorBufferInfo buffer_info = {buffer, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_write,
       .dstSet = set,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &buffer_info},
   };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cpool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));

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
      const VkSpecializationMapEntry entry = {
         .constantID = 0,
         .offset = 0,
         .size = sizeof(uint32_t),
      };
      const VkSpecializationInfo spec = {
         .mapEntryCount = 1,
         .pMapEntries = &entry,
         .dataSize = sizeof(uint32_t),
         .pData = &cases[i].query,
      };
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage =
            {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = module,
               .pName = "main",
               .pSpecializationInfo = &spec,
            },
         .layout = layout,
      };
      VkPipeline pipeline = VK_NULL_HANDLE;
      r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                   &pipeline);
      vkDestroyShaderModule(dev, module, NULL);
      if (r != VK_SUCCESS) {
         printf("FAIL %s: vkCreateComputePipelines returned %d\n",
                cases[i].name, r);
         failed++;
         continue;
      }
      if (shim) {
         printf("ok   %s\n", cases[i].name);
         vkDestroyPipeline(dev, pipeline, NULL);
         continue;
      }

      for (uint32_t w = 0; w < INVOCATIONS; ++w)
         words[w] = UNWRITTEN;

      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cpool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK(vkBeginCommandBuffer(cmd, &begin));
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                              1, &set, 0, NULL);
      vkCmdDispatch(cmd, 1, 1, 1);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, NULL,
                           0, NULL);
      CHECK(vkEndCommandBuffer(cmd));
      const VkSubmitInfo submit = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      uint32_t bad = 0;
      for (uint32_t w = 0; w < INVOCATIONS; ++w) {
         if (words[w] == WRITTEN)
            continue;
         if (!bad++)
            printf("  word %u is 0x%08x, not 0x%08x\n", w, words[w], WRITTEN);
      }
      printf("%s %s\n", bad ? "FAIL" : "ok  ", cases[i].name);
      failed += bad != 0;
      vkFreeCommandBuffers(dev, cpool, 1, &cmd);
      vkDestroyPipeline(dev, pipeline, NULL);
   }

   vkDestroyCommandPool(dev, cpool, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyBuffer(dev, buffer, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "pass");
   return failed ? 1 : 0;
}
