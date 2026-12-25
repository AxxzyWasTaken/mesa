/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Clamping an absolute value to [0, 1] in a compute, a vertex and a fragment
 * shader. The compiler folds the absolute value into the add that saturates,
 * and refused that add for G18G, so vkCreateComputePipelines and
 * vkCreateGraphicsPipelines failed.
 *
 * On a GPU the compute shader also runs, and its results are checked for
 * numbers of both signs, both zeros, the infinities and NaN. The no-op DRM
 * shim runs nothing, so --shim stops after pipeline creation.
 *
 * Usage: hk-vulkan-abs-clamp [--shim]
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_abs_clamp_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define NUM_VALUES 16

static const float values[NUM_VALUES] = {
   0.0f, -0.0f, 0.25f, -0.25f, 0.5f,    -0.5f,     0.999f, -0.999f,
   1.0f, -1.0f, 1.5f,  -1.5f,  INFINITY, -INFINITY, NAN,    -NAN,
};

/* FORM of hk_vulkan_abs_clamp.glsl. */
enum { CLAMP_ABS, NCLAMP_ABS, NCLAMP_NEG_ABS, NCLAMP_ONE_MINUS_ABS, NUM_FORMS };
static const char *const forms[NUM_FORMS] = {
   "clamp(abs(x), 0, 1)",
   "NClamp(abs(x), 0, 1)",
   "NClamp(-abs(x), 0, 1)",
   "NClamp(1 - abs(x), 0, 1)",
};

static float
expected(unsigned form, float x)
{
   float v = fabsf(x);
   if (form == NCLAMP_NEG_ABS)
      v = -v;
   else if (form == NCLAMP_ONE_MINUS_ABS)
      v = 1.0f - v;
   /* fmaxf and fminf return the number of a number and a NaN, as NClamp. */
   return fminf(fmaxf(v, 0.0f), 1.0f);
}

static VkDevice dev;

static VkPipelineShaderStageCreateInfo
stage_info(VkShaderStageFlagBits stage, const uint32_t *code, size_t size,
           const VkSpecializationInfo *spec)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkPipelineShaderStageCreateInfo out = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .pName = "main",
      .pSpecializationInfo = spec,
   };
   CHECK(vkCreateShaderModule(dev, &info, NULL, &out.module));
   return out;
}

static VkResult
create_compute(VkPipelineLayout layout, const VkSpecializationInfo *spec,
               VkPipeline *pipeline)
{
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage_info(VK_SHADER_STAGE_COMPUTE_BIT, abs_clamp_comp,
                          sizeof(abs_clamp_comp), spec),
      .layout = layout,
   };
   const VkResult r =
      vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, pipeline);
   vkDestroyShaderModule(dev, info.stage.module, NULL);
   return r;
}

static VkResult
create_graphics(VkPipelineLayout layout, const VkSpecializationInfo *vs_spec,
                const VkSpecializationInfo *fs_spec, VkPipeline *pipeline)
{
   const VkPipelineShaderStageCreateInfo stages[2] = {
      stage_info(VK_SHADER_STAGE_VERTEX_BIT, abs_clamp_vert,
                 sizeof(abs_clamp_vert), vs_spec),
      stage_info(VK_SHADER_STAGE_FRAGMENT_BIT, abs_clamp_frag,
                 sizeof(abs_clamp_frag), fs_spec),
   };
   const VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
   };
   const VkViewport viewport = {.width = 16, .height = 16, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {16, 16}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState attachment = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &attachment,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &assembly,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blend,
      .layout = layout,
   };
   const VkResult r =
      vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, pipeline);
   vkDestroyShaderModule(dev, stages[0].module, NULL);
   vkDestroyShaderModule(dev, stages[1].module, NULL);
   return r;
}

static bool
created(const char *stage, unsigned form, VkResult r)
{
   if (r == VK_SUCCESS)
      printf("ok   %s %s\n", stage, forms[form]);
   else
      printf("FAIL %s %s: pipeline creation returned %d\n", stage, forms[form],
             r);
   return r == VK_SUCCESS;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-abs-clamp",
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
   const VkResult found = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((found != VK_SUCCESS && found != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   /* The inputs, then the clamped values, then 3 x. */
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096 + 2 * sizeof(values),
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
   void *map;
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &map));
   memcpy(map, values, sizeof(values));
   float *results = (float *)((char *)map + 4096);

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {.binding = 0,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT},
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
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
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
   const VkDescriptorBufferInfo infos[2] = {
      {buffer, 0, sizeof(values)},
      {buffer, 4096, 2 * sizeof(values)},
   };
   VkWriteDescriptorSet writes[2];
   for (unsigned i = 0; i < 2; ++i)
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &infos[i],
      };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cpool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));

   unsigned failed = 0;
   for (uint32_t form = 0; form < NUM_FORMS; ++form) {
      const VkSpecializationMapEntry entry = {.size = sizeof(uint32_t)};
      const uint32_t plain_form = NCLAMP_NEG_ABS;
      const VkSpecializationInfo spec = {1, &entry, sizeof(form), &form};
      const VkSpecializationInfo plain = {1, &entry, sizeof(form), &plain_form};
      VkPipeline pipeline = VK_NULL_HANDLE;

      /* One stage at a time, next to one that always compiled. */
      failed += !created("fragment", form,
                         create_graphics(layout, &plain, &spec, &pipeline));
      vkDestroyPipeline(dev, pipeline, NULL);
      pipeline = VK_NULL_HANDLE;
      failed += !created("vertex", form,
                         create_graphics(layout, &spec, &plain, &pipeline));
      vkDestroyPipeline(dev, pipeline, NULL);

      pipeline = VK_NULL_HANDLE;
      if (!created("compute", form, create_compute(layout, &spec, &pipeline))) {
         failed++;
         continue;
      }
      if (shim) {
         vkDestroyPipeline(dev, pipeline, NULL);
         continue;
      }

      memset(results, 0xff, 2 * sizeof(values));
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
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                              &set, 0, NULL);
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

      for (unsigned i = 0; i < NUM_VALUES; ++i) {
         /* clamp() of a NaN is undefined. Either zero is a zero. */
         const float want = expected(form, values[i]);
         const float want3 = values[i] * 3.0f, got3 = results[NUM_VALUES + i];
         if ((form == CLAMP_ABS && isnan(values[i])) || results[i] == want) {
            if (got3 == want3 || (isnan(got3) && isnan(want3)))
               continue;
         }
         printf("FAIL %s for %g: %g, not %g (3 x: %g)\n", forms[form],
                values[i], results[i], want, got3);
         failed++;
      }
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
