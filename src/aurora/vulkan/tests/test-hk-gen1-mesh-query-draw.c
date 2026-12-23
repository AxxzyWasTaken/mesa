/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Draws of mesh shaders with ray queries on AGX3B, next to state their compute
 * variant has to follow the hardware mesh stage in: storage images, textures,
 * task payloads and stippled Bresenham lines. Each command buffer must record,
 * with the ray query and without it. Conservative rasterization draws through
 * the compute variant as well, also without a ray query, and so does a geometry
 * shader through one of its own.
 *
 * A stippled line needs a record of where its pattern starts, which the mesh
 * stage computes itself. Behind the compute variant a kernel writes it, once
 * the vertices are there and before the geometry kernel reads it.
 *
 * On a GPU the draws also run, and a line must be the same with the ray query
 * and without. The no-op DRM shim runs nothing, so --shim leaves that out.
 *
 * Usage: hk_gen1_mesh_query_draw_test [--shim]
 * Exit status 0 = pass, 77 = no ray queries or mesh shaders on this device.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "libagx_shaders.h"

#include "hk_gen1_mesh_query_draw_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

#define SIZE 64

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumerateDeviceExtensionProperties)    \
   X(EnumeratePhysicalDevices) X(GetDeviceProcAddr)                            \
   X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties)          \
   X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateDescriptorSets) X(AllocateMemory)       \
   X(BeginCommandBuffer) X(BindBufferMemory) X(BindImageMemory)                \
   X(CmdBeginRendering) X(CmdBindDescriptorSets) X(CmdBindPipeline)            \
   X(CmdClearColorImage) X(CmdCopyImageToBuffer) X(CmdDraw)                    \
   X(CmdDrawMeshTasksEXT) X(CmdDrawMeshTasksIndirectEXT) X(CmdEndRendering)    \
   X(CmdPipelineBarrier) X(CmdUpdateBuffer) X(CreateBuffer)                    \
   X(CreateCommandPool) X(CreateDescriptorPool) X(CreateDescriptorSetLayout)   \
   X(CreateGraphicsPipelines) X(CreateImage) X(CreateImageView)                \
   X(CreatePipelineLayout) X(CreateSampler) X(CreateShaderModule)              \
   X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDescriptorPool)             \
   X(DestroyDescriptorSetLayout) X(DestroyDevice) X(DestroyImage)              \
   X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout)             \
   X(DestroySampler) X(DestroyShaderModule) X(EndCommandBuffer)                \
   X(FreeCommandBuffers) X(FreeMemory) X(GetBufferMemoryRequirements)          \
   X(GetDeviceQueue) X(GetImageMemoryRequirements) X(MapMemory)                \
   X(QueueSubmit) X(QueueWaitIdle) X(UpdateDescriptorSets)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

/* The kernels a draw launches. */
static unsigned stipple_setups;
static unsigned task_setups;
static unsigned mesh_skip_patches;
static bool task_setup_used_heap;
static enum libagx_program last_program;

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (idx == LIBAGX_LINE_STIPPLE_SETUP) {
      CHECK(last_program == LIBAGX_MESH_CONSERVATIVE_FINISH);
      stipple_setups++;
   }
   if (idx == LIBAGX_TASK_SETUP) {
      task_setups++;
      task_setup_used_heap |= cmd->uses_heap;
   }
   if (idx == LIBAGX_G17P_PATCH_MESH_SKIP)
      mesh_skip_patches++;
   last_program = idx;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

static VkDeviceMemory
allocate(VkMemoryRequirements reqs, VkMemoryPropertyFlags flags)
{
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           (mem_props.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

/* What a draw writes, and the texture it samples. */
enum { COLOR, STORE_R32UI, STORE_RGBA8UI, TEXTURE, IMAGES };

static struct {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
} images[IMAGES];

static void
create_images(void)
{
   static const struct {
      VkFormat format;
      VkImageUsageFlags usage;
   } info[IMAGES] = {
      [COLOR] = {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT},
      [STORE_R32UI] = {VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT},
      [STORE_RGBA8UI] = {VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_USAGE_STORAGE_BIT},
      [TEXTURE] = {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT},
   };
   for (unsigned i = 0; i < IMAGES; ++i) {
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = info[i].format,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = info[i].usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VK(vk.CreateImage(dev, &ici, NULL, &images[i].image));
      VkMemoryRequirements reqs;
      vk.GetImageMemoryRequirements(dev, images[i].image, &reqs);
      images[i].memory = allocate(reqs, 0);
      VK(vk.BindImageMemory(dev, images[i].image, images[i].memory, 0));
      const VkImageViewCreateInfo vci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = images[i].image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = info[i].format,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VK(vk.CreateImageView(dev, &vci, NULL, &images[i].view));
   }
}

struct test_case {
   const char *name;
   const uint32_t *mesh; /* or the geometry shader */
   size_t size;
   const uint32_t *task;
   size_t task_size;
   bool stipple, conservative, geometry;
};

static const struct test_case cases[] = {
   {"line", draw_line, sizeof(draw_line)},
   {"r32ui store", draw_line_r32ui, sizeof(draw_line_r32ui)},
   {"rgba8ui store", draw_line_rgba8ui, sizeof(draw_line_rgba8ui)},
   {"texture", draw_line_texture, sizeof(draw_line_texture)},
   {"stippled line", draw_line, sizeof(draw_line), .stipple = true},
   {"stippled line, task shader", draw_line, sizeof(draw_line),
    .task = draw_task, .task_size = sizeof(draw_task), .stipple = true},
   {"task payload", draw_triangle_payload, sizeof(draw_triangle_payload),
    .task = draw_task_payload, .task_size = sizeof(draw_task_payload)},
   {"conservative, task payload", draw_triangle_payload,
    sizeof(draw_triangle_payload), .task = draw_task_payload,
    .task_size = sizeof(draw_task_payload), .conservative = true},
   {"conservative, r32ui store", draw_triangle_r32ui,
    sizeof(draw_triangle_r32ui), .conservative = true},
   {"conservative geometry shader, texture", draw_geom, sizeof(draw_geom),
    .conservative = true, .geometry = true},
};

static VkPipeline
create_pipeline(const struct test_case *t, VkPipelineLayout layout, bool query)
{
   const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } code[] = {
      {VK_SHADER_STAGE_FRAGMENT_BIT, draw_frag, sizeof(draw_frag)},
      {t->geometry ? VK_SHADER_STAGE_GEOMETRY_BIT : VK_SHADER_STAGE_MESH_BIT_EXT,
       t->mesh, t->size},
      {t->geometry ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_TASK_BIT_EXT,
       t->geometry ? draw_vert : t->task,
       t->geometry ? sizeof(draw_vert) : t->task_size},
   };
   const VkBool32 enable = query;
   const VkSpecializationMapEntry entry = {.size = sizeof(enable)};
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1,
      .pMapEntries = &entry,
      .dataSize = sizeof(enable),
      .pData = &enable,
   };
   VkShaderModule modules[3];
   VkPipelineShaderStageCreateInfo stages[3];
   const unsigned stage_count = t->geometry || t->task ? 3 : 2;
   for (unsigned i = 0; i < stage_count; ++i) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = code[i].size,
         .pCode = code[i].code,
      };
      VK(vk.CreateShaderModule(dev, &info, NULL, &modules[i]));
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = code[i].stage,
         .module = modules[i],
         .pName = "main",
         .pSpecializationInfo = &spec,
      };
   }

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationLineStateCreateInfoEXT line = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
      .lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT,
      .stippledLineEnable = t->stipple,
      .lineStippleFactor = 2,
      .lineStipplePattern = 0x2f35,
   };
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = t->conservative ? (const void *)&conservative : &line,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blending = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &pipeline));
   for (unsigned i = 0; i < stage_count; ++i)
      vk.DestroyShaderModule(dev, modules[i], NULL);
   return pipeline;
}

static void
barrier(VkCommandBuffer cmd)
{
   const VkMemoryBarrier all = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   };
   vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                            VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &all, 0, NULL, 0, NULL);
}

/* The grid of the indirect draws, then what the shaders wrote: the images up
 * to TEXTURE, 4 bytes a texel. */
#define GRID_B  256
#define IMAGE_B (SIZE * SIZE * 4)
#define READ_B  (TEXTURE * IMAGE_B)

static void
record(VkCommandBuffer cmd, const struct test_case *t, VkPipeline pipeline,
       VkPipelineLayout layout, VkDescriptorSet set, VkBuffer buffer,
       bool indirect)
{
   const uint32_t grid[3] = {1, 1, 1};
   vk.CmdUpdateBuffer(cmd, buffer, 0, sizeof(grid), grid);
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   for (unsigned i = 0; i < IMAGES; ++i) {
      const VkImageMemoryBarrier general = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i].image,
         .subresourceRange = range,
      };
      vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                            1, &general);
      VkClearColorValue clear = {0};
      if (i == TEXTURE)
         clear.float32[0] = 1.0f;
      vk.CmdClearColorImage(cmd, images[i].image, VK_IMAGE_LAYOUT_GENERAL, &clear,
                            1, &range);
   }
   barrier(cmd);

   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = images[COLOR].view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   vk.CmdBeginRendering(cmd, &rendering);
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                            &set, 0, NULL);
   if (t->geometry)
      vk.CmdDraw(cmd, 3, 1, 0, 0);
   else if (indirect)
      vk.CmdDrawMeshTasksIndirectEXT(cmd, buffer, 0, 1, sizeof(grid));
   else
      vk.CmdDrawMeshTasksEXT(cmd, 1, 1, 1);
   vk.CmdEndRendering(cmd);
   barrier(cmd);
   for (unsigned i = 0; i < TEXTURE; ++i) {
      const VkBufferImageCopy copy = {
         .bufferOffset = GRID_B + i * IMAGE_B,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      };
      vk.CmdCopyImageToBuffer(cmd, images[i].image, VK_IMAGE_LAYOUT_GENERAL,
                              buffer, 1, &copy);
   }
   barrier(cmd);
}

/* The result with the ray query, against the one without. */
static bool
same_result(const struct test_case *t, const uint8_t *result, const uint8_t *want)
{
   unsigned drawn = 0;
   for (unsigned i = 0; i < SIZE * SIZE; ++i)
      drawn += result[4 * i] != 0;
   if (!drawn || (t->stipple && drawn >= SIZE)) {
      printf("  %u pixels drawn\n", drawn);
      return false;
   }
   for (unsigned i = 0; i < READ_B; ++i) {
      if (result[i] != want[i]) {
         printf("  image %u, byte %u: 0x%02x, without the query 0x%02x\n",
                i / IMAGE_B, i % IMAGE_B, result[i], want[i]);
         return false;
      }
   }
   return true;
}

static bool
has_extensions(VkPhysicalDevice pdev, const char *const *names, unsigned count)
{
   uint32_t n = 0;
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &n, NULL));
   VkExtensionProperties *props = calloc(n, sizeof(*props));
   CHECK(props);
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &n, props));
   bool all = true;
   for (unsigned i = 0; i < count; ++i) {
      bool found = false;
      for (uint32_t p = 0; p < n; ++p)
         found |= !strcmp(props[p].extensionName, names[i]);
      if (!found)
         printf("no %s, skipping\n", names[i]);
      all &= found;
   }
   free(props);
   return all;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");

   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(create_instance(&ici, NULL, &instance));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name);    \
   CHECK(vk.name);
   INSTANCE_FUNCTIONS(X)
#undef X
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   VkPhysicalDeviceProperties props;
   vk.GetPhysicalDeviceProperties(pdev, &props);
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   printf("%s\n", props.deviceName);

   static const char *const extensions[] = {
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
   };
   if (!has_extensions(pdev, extensions, ARRAY_SIZE(extensions))) {
      vk.DestroyInstance(instance, NULL);
      return 77;
   }

   VkPhysicalDeviceRobustness2FeaturesEXT robustness2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
      .nullDescriptor = VK_TRUE,
   };
   VkPhysicalDeviceLineRasterizationFeaturesEXT lines = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT,
      .pNext = &robustness2,
      .bresenhamLines = VK_TRUE,
      .stippledBresenhamLines = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &lines,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR structures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &ray_query,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = &structures,
      .taskShader = VK_TRUE,
      .meshShader = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &mesh,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk13,
      .features = {.geometryShader = VK_TRUE,
                   .tessellationShader = VK_TRUE,
                   .vertexPipelineStoresAndAtomics = VK_TRUE},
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
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   VK(vk.CreateDevice(pdev, &dci, NULL, &dev));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
#undef X
   VkQueue queue;
   vk.GetDeviceQueue(dev, 0, 0, &queue);

   create_images();
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = GRID_B + READ_B,
      .usage =
         VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VkBuffer buffer;
   VK(vk.CreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   VkDeviceMemory memory = allocate(reqs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vk.BindBufferMemory(dev, buffer, memory, 0));
   uint8_t *map;
   VK(vk.MapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler;
   VK(vk.CreateSampler(dev, &sci, NULL, &sampler));

   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };
   VkDescriptorSetLayoutBinding bindings[ARRAY_SIZE(types)];
   VkDescriptorPoolSize sizes[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = types[i],
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
      };
      sizes[i] = (VkDescriptorPoolSize){types[i], 1};
   }
   const VkDescriptorSetLayoutCreateInfo slci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout;
   VK(vk.CreateDescriptorSetLayout(dev, &slci, NULL, &set_layout));
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout layout;
   VK(vk.CreatePipelineLayout(dev, &plci, NULL, &layout));
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = ARRAY_SIZE(sizes),
      .pPoolSizes = sizes,
   };
   VkDescriptorPool dpool;
   VK(vk.CreateDescriptorPool(dev, &dpci, NULL, &dpool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set;
   VK(vk.AllocateDescriptorSets(dev, &dsai, &set));
   const VkAccelerationStructureKHR null_as = VK_NULL_HANDLE;
   const VkWriteDescriptorSetAccelerationStructureKHR as_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &null_as,
   };
   VkWriteDescriptorSet writes[ARRAY_SIZE(types)];
   VkDescriptorImageInfo image_infos[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      /* Bindings 1 to 3 are the images of the same number. */
      image_infos[i] = (VkDescriptorImageInfo){
         sampler, images[i].view, VK_IMAGE_LAYOUT_GENERAL};
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = i == 0 ? &as_write : NULL,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = types[i],
         .pImageInfo = &image_infos[i],
      };
   }
   vk.UpdateDescriptorSets(dev, ARRAY_SIZE(writes), writes, 0, NULL);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cpool;
   VK(vk.CreateCommandPool(dev, &cpci, NULL, &cpool));

   uint8_t *want = malloc(READ_B);
   CHECK(want);
   unsigned failed = 0;
   for (unsigned run = 0; run < ARRAY_SIZE(cases) * 4; ++run) {
      const struct test_case *t = &cases[run / 4];
      const bool query = run & 1, indirect = run & 2;
      if (t->geometry && (query || indirect))
         continue;

      VkPipeline pipeline = create_pipeline(t, layout, query);
      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cpool,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd;
      VK(vk.AllocateCommandBuffers(dev, &cbai, &cmd));
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      VK(vk.BeginCommandBuffer(cmd, &begin));
      stipple_setups = 0;
      record(cmd, t, pipeline, layout, set, buffer, indirect);
      const VkResult end = vk.EndCommandBuffer(cmd);
      const unsigned want_setups = t->stipple && query;
      bool ok = end == VK_SUCCESS && stipple_setups == want_setups;
      if (end != VK_SUCCESS)
         printf("  vkEndCommandBuffer returned %d\n", end);
      else if (!ok)
         printf("  %u kernels write the stipple records, not %u\n",
                stipple_setups, want_setups);
      if (ok && !shim) {
         const VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
         };
         VK(vk.QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
         VK(vk.QueueWaitIdle(queue));
         if (!query)
            memcpy(want, map + GRID_B, READ_B);
         ok = same_result(t, map + GRID_B, want);
      }
      printf("%s %s%s, %s\n", ok ? "ok  " : "FAIL", t->name,
             t->geometry ? ""
             : query     ? ", ray query"
                         : ", no ray query",
             indirect ? "indirect" : "direct");
      failed += !ok;
      vk.FreeCommandBuffers(dev, cpool, 1, &cmd);
      vk.DestroyPipeline(dev, pipeline, NULL);
   }
   /* Simultaneous-use direct software-task draws must allocate task entries
    * from the geometry heap so overlapping submissions are ordered and cannot
    * overwrite each other's payloads, while one-time direct recordings keep
    * pool entries. Conservative rasterization launches the task kernel from a
    * path of its own. */
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct test_case *t = &cases[i];
      if (!t->task)
         continue;
      VkPipeline pipeline = create_pipeline(t, layout, false);
      for (unsigned sim = 0; sim < 2; ++sim) {
         const VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = cpool,
            .commandBufferCount = 1,
         };
         VkCommandBuffer cmd;
         VK(vk.AllocateCommandBuffers(dev, &cbai, &cmd));
         const VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = sim ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
                         : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
         };
         VK(vk.BeginCommandBuffer(cmd, &begin));
         task_setups = 0;
         task_setup_used_heap = false;
         record(cmd, t, pipeline, layout, set, buffer, false);
         const VkResult end = vk.EndCommandBuffer(cmd);
         const bool ok = end == VK_SUCCESS && task_setups == sim &&
                         task_setup_used_heap == (bool)sim;
         printf("%s %s, direct %s (task_setups=%u used_heap=%u)\n",
                ok ? "ok  " : "FAIL", t->name,
                sim ? "SIMULTANEOUS_USE" : "ONE_TIME_SUBMIT",
                task_setups, task_setup_used_heap);
         failed += !ok;
         vk.FreeCommandBuffers(dev, cpool, 1, &cmd);
      }
      vk.DestroyPipeline(dev, pipeline, NULL);
   }

   /* Regression test for mesa#4032: a direct geometry-shader draw followed by
    * an indirect mesh draw in the same render pass flushes gs_batch into
    * pre_gfx while pre_gfx holds pending G17P mesh-skip jobs. Recording must
    * succeed without asserting and still flush the queued mesh-skip patch. */
   {
      const struct test_case gs_plain = {
         "geometry shader, texture", draw_geom, sizeof(draw_geom),
         .geometry = true,
      };
      VkPipeline gs_pipe = create_pipeline(&gs_plain, layout, false);
      VkPipeline mesh_pipe = create_pipeline(&cases[0], layout, false);
      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cpool,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd;
      VK(vk.AllocateCommandBuffers(dev, &cbai, &cmd));
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      VK(vk.BeginCommandBuffer(cmd, &begin));
      const uint32_t grid[3] = {1, 1, 1};
      vk.CmdUpdateBuffer(cmd, buffer, 0, sizeof(grid), grid);
      barrier(cmd);
      const VkRenderingAttachmentInfo color = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = images[COLOR].view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {SIZE, SIZE}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color,
      };
      mesh_skip_patches = 0;
      vk.CmdBeginRendering(cmd, &rendering);
      vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gs_pipe);
      vk.CmdDraw(cmd, 3, 1, 0, 0);
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe);
      vk.CmdDrawMeshTasksIndirectEXT(cmd, buffer, 0, 1, sizeof(grid));
      vk.CmdEndRendering(cmd);
      const VkResult end = vk.EndCommandBuffer(cmd);
      const bool ok = end == VK_SUCCESS && mesh_skip_patches > 0;
      printf("%s gs + indirect mesh in one pass (end=%d mesh_skip_patches=%u)\n",
             ok ? "ok  " : "FAIL", end, mesh_skip_patches);
      failed += !ok;
      vk.FreeCommandBuffers(dev, cpool, 1, &cmd);

      /* Also test direct tessellation draw -> indirect mesh draw in one pass. */
      const struct {
         VkShaderStageFlagBits stage;
         const uint32_t *code;
         size_t size;
      } tcode[] = {
         {VK_SHADER_STAGE_VERTEX_BIT, draw_vert, sizeof(draw_vert)},
         {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, draw_tesc, sizeof(draw_tesc)},
         {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, draw_tese, sizeof(draw_tese)},
         {VK_SHADER_STAGE_FRAGMENT_BIT, draw_frag, sizeof(draw_frag)},
      };
      VkShaderModule tmods[4];
      VkPipelineShaderStageCreateInfo tstages[4];
      for (unsigned i = 0; i < 4; ++i) {
         const VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = tcode[i].size,
            .pCode = tcode[i].code,
         };
         VK(vk.CreateShaderModule(dev, &smci, NULL, &tmods[i]));
         tstages[i] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = tcode[i].stage,
            .module = tmods[i],
            .pName = "main",
         };
      }
      const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
      const VkPipelineRenderingCreateInfo prend = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &fmt,
      };
      const VkPipelineVertexInputStateCreateInfo tvi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      };
      const VkPipelineInputAssemblyStateCreateInfo tia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
      };
      const VkPipelineTessellationStateCreateInfo ttess = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
         .patchControlPoints = 3,
      };
      const VkViewport tvp = {.width = SIZE, .height = SIZE, .maxDepth = 1};
      const VkRect2D tsc = {.extent = {SIZE, SIZE}};
      const VkPipelineViewportStateCreateInfo tvps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1,
         .pViewports = &tvp,
         .scissorCount = 1,
         .pScissors = &tsc,
      };
      const VkPipelineRasterizationStateCreateInfo trs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo tms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineColorBlendAttachmentState tcba = {.colorWriteMask = 0xf};
      const VkPipelineColorBlendStateCreateInfo tcb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &tcba,
      };
      const VkGraphicsPipelineCreateInfo tgpci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &prend,
         .stageCount = 4,
         .pStages = tstages,
         .pVertexInputState = &tvi,
         .pInputAssemblyState = &tia,
         .pTessellationState = &ttess,
         .pViewportState = &tvps,
         .pRasterizationState = &trs,
         .pMultisampleState = &tms,
         .pColorBlendState = &tcb,
         .layout = layout,
      };
      VkPipeline tess_pipe;
      VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &tgpci, NULL,
                                    &tess_pipe));
      for (unsigned i = 0; i < 4; ++i)
         vk.DestroyShaderModule(dev, tmods[i], NULL);

      VK(vk.AllocateCommandBuffers(dev, &cbai, &cmd));
      VK(vk.BeginCommandBuffer(cmd, &begin));
      vk.CmdUpdateBuffer(cmd, buffer, 0, sizeof(grid), grid);
      barrier(cmd);
      mesh_skip_patches = 0;
      vk.CmdBeginRendering(cmd, &rendering);
      vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, tess_pipe);
      vk.CmdDraw(cmd, 3, 1, 0, 0);
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe);
      vk.CmdDrawMeshTasksIndirectEXT(cmd, buffer, 0, 1, sizeof(grid));
      vk.CmdEndRendering(cmd);
      const VkResult tend = vk.EndCommandBuffer(cmd);
      const bool tok = tend == VK_SUCCESS && mesh_skip_patches > 0;
      printf("%s tess + indirect mesh in one pass (end=%d mesh_skip_patches=%u)\n",
             tok ? "ok  " : "FAIL", tend, mesh_skip_patches);
      failed += !tok;
      vk.FreeCommandBuffers(dev, cpool, 1, &cmd);
      vk.DestroyPipeline(dev, tess_pipe, NULL);
      vk.DestroyPipeline(dev, mesh_pipe, NULL);
      vk.DestroyPipeline(dev, gs_pipe, NULL);
   }

   free(want);

   vk.DestroyCommandPool(dev, cpool, NULL);
   vk.DestroyDescriptorPool(dev, dpool, NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyDescriptorSetLayout(dev, set_layout, NULL);
   vk.DestroySampler(dev, sampler, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, memory, NULL);
   for (unsigned i = 0; i < IMAGES; ++i) {
      vk.DestroyImageView(dev, images[i].view, NULL);
      vk.DestroyImage(dev, images[i].image, NULL);
      vk.FreeMemory(dev, images[i].memory, NULL);
   }
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "PASS: test-hk-gen1-mesh-query-draw");
   return failed ? 1 : 0;
}
