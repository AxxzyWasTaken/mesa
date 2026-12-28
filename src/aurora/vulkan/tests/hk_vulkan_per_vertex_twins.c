/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Twins of shaders that store PerVertexKHR inputs (hk_compile_twin()).
 *
 * A mesh or geometry shader linked with a fragment shader that reads
 * PerVertexKHR inputs stores the values that fragment shader reads: a G17P
 * mesh shader in the vertex area of its per-primitive storage, a geometry
 * shader in poly_geometry_params::per_vertex_buffer. When the device starts
 * emulating border colours, drawing with a descriptor set that uses a
 * custom-border sampler swaps in its border twin, and the linked fragment
 * shader then reads what the twin stores. So the twin must store the same
 * values at the same layout.
 *
 * Linked shader objects whose mesh or geometry shader samples a texture are
 * created first. A sampler that needs border emulation (clamp to a custom
 * border colour) is then created and written into a descriptor set, and a
 * recorded draw swaps in the twins (while bind stays border-lean), which this
 * test compares with the shaders they stand in for. Records a command buffer;
 * never submits work. The disk cache is off, so the device does not remember
 * border emulation from an earlier run.
 *
 * usage: hk-vulkan-per-vertex-twins
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "hk_cmd_buffer.h"
#include "hk_shader.h"
#include "hk_vulkan_per_vertex_cache_shaders.h"
#include "hk_vulkan_per_vertex_twins_shaders.h"

#define REQUIRE(x)                                                             \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK_CHECK(x)                                                            \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #x, r_);                                  \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static VkDevice dev;
static VkDescriptorSetLayout set_layout;
static PFN_vkCreateShadersEXT create_shaders;
static PFN_vkDestroyShaderEXT destroy_shader;
static PFN_vkCmdBindShadersEXT bind_shaders;
static PFN_vkCmdDrawMeshTasksEXT draw_mesh_tasks;
static unsigned failures;

static void
check(bool ok, const char *name, const char *what)
{
   printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, what);
   failures += !ok;
}

static struct hk_api_shader *
api_shader(VkShaderEXT handle)
{
   return container_of(vk_shader_from_handle(handle), struct hk_api_shader,
                       vk);
}

struct stage {
   VkShaderStageFlagBits stage;
   const uint32_t *code;
   size_t size;
};

/* Linked shader objects, all with the one set layout. */
static void
create_linked(const struct stage *stages, unsigned count, VkShaderEXT *out)
{
   VkShaderCreateInfoEXT infos[3];
   for (unsigned i = 0; i < count; ++i) {
      infos[i] = (VkShaderCreateInfoEXT){
         .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
         .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT |
                  (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT
                      ? VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT
                      : 0),
         .stage = stages[i].stage,
         .nextStage = i + 1 < count ? stages[i + 1].stage : 0,
         .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
         .codeSize = stages[i].size,
         .pCode = stages[i].code,
         .pName = "main",
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
      };
   }
   VK_CHECK(create_shaders(dev, count, infos, NULL, out));
}

int
main(void)
{
   /* Without a disk cache the device neither recalls nor remembers that a
    * program needed border emulation. */
   setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkPhysicalDevice physical;
   VkResult result = vkEnumeratePhysicalDevices(instance, &count, &physical);
   REQUIRE((result == VK_SUCCESS || result == VK_INCOMPLETE) && count == 1);
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(physical, &props);
   fprintf(stderr, "Device: %s\n", props.deviceName);

   const VkPhysicalDeviceCustomBorderColorFeaturesEXT border = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = true,
   };
   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&border,
      .dynamicRendering = true,
   };
   const VkPhysicalDeviceShaderObjectFeaturesEXT object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = (void *)&vk13,
      .shaderObject = true,
   };
   const VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = (void *)&object,
      .fragmentShaderBarycentric = true,
   };
   const VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = (void *)&bary,
      .meshShader = true,
   };
   const VkPhysicalDeviceFeatures2 on = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = (void *)&mesh,
      .features.geometryShader = true,
   };
   const char *exts[] = {
      VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
      VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
   };
   const float priority = 1;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &on,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   VK_CHECK(vkCreateDevice(physical, &dci, NULL, &dev));
   create_shaders =
      (PFN_vkCreateShadersEXT)vkGetDeviceProcAddr(dev, "vkCreateShadersEXT");
   destroy_shader =
      (PFN_vkDestroyShaderEXT)vkGetDeviceProcAddr(dev, "vkDestroyShaderEXT");
   bind_shaders =
      (PFN_vkCmdBindShadersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindShadersEXT");
   draw_mesh_tasks = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(
      dev, "vkCmdDrawMeshTasksEXT");
   PFN_vkCmdSetVertexInputEXT set_vertex_input =
      (PFN_vkCmdSetVertexInputEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetVertexInputEXT");
   PFN_vkCmdSetPolygonModeEXT set_polygon_mode =
      (PFN_vkCmdSetPolygonModeEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetPolygonModeEXT");
   PFN_vkCmdSetRasterizationSamplesEXT set_samples =
      (PFN_vkCmdSetRasterizationSamplesEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetRasterizationSamplesEXT");
   PFN_vkCmdSetSampleMaskEXT set_sample_mask =
      (PFN_vkCmdSetSampleMaskEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetSampleMaskEXT");
   PFN_vkCmdSetAlphaToCoverageEnableEXT set_alpha_to_coverage =
      (PFN_vkCmdSetAlphaToCoverageEnableEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetAlphaToCoverageEnableEXT");
   PFN_vkCmdSetColorBlendEnableEXT set_color_blend_enable =
      (PFN_vkCmdSetColorBlendEnableEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetColorBlendEnableEXT");
   PFN_vkCmdSetColorWriteMaskEXT set_color_write_mask =
      (PFN_vkCmdSetColorWriteMaskEXT)vkGetDeviceProcAddr(
         dev, "vkCmdSetColorWriteMaskEXT");
   REQUIRE(create_shaders && destroy_shader && bind_shaders &&
           draw_mesh_tasks && set_vertex_input && set_polygon_mode &&
           set_samples && set_sample_mask && set_alpha_to_coverage &&
           set_color_blend_enable && set_color_write_mask);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VK_CHECK(vkCreateDescriptorSetLayout(dev, &lci, NULL, &set_layout));

   const struct stage ms = {VK_SHADER_STAGE_MESH_BIT_EXT, tw_mesh,
                            sizeof(tw_mesh)};
   const struct stage vs = {VK_SHADER_STAGE_VERTEX_BIT, pv_vert,
                            sizeof(pv_vert)};
   const struct stage gs = {VK_SHADER_STAGE_GEOMETRY_BIT, tw_geom,
                            sizeof(tw_geom)};
   const struct stage pv = {VK_SHADER_STAGE_FRAGMENT_BIT, pv_frag,
                            sizeof(pv_frag)};

   /* Compiled before border emulation starts, so each keeps a border twin's
    * source. */
   VkShaderEXT mesh_set[2], geom_set[3];
   create_linked((struct stage[]){ms, pv}, 2, mesh_set);
   create_linked((struct stage[]){vs, gs, pv}, 3, geom_set);
   struct hk_api_shader *mesh_base = api_shader(mesh_set[0]);
   struct hk_api_shader *geom_base = api_shader(geom_set[1]);
   REQUIRE(mesh_base->border_source && geom_base->border_source);

   /* Opaque black no longer starts border emulation on native AGX3 until
    * an RGBA4 image exists; a custom colour always does. */
   const VkSamplerCustomBorderColorCreateInfoEXT custom = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      .format = VK_FORMAT_R8G8B8A8_UNORM,
   };
   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &custom,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
   };
   VkSampler sampler;
   VK_CHECK(vkCreateSampler(dev, &sci, NULL, &sampler));

   /* Create a 1x1 image, descriptor set referencing the custom-border sampler,
    * and pipeline layout so recorded draws trigger scoped border-twin
    * promotion. */
   const VkImageCreateInfo ici_img = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {1, 1, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   VK_CHECK(vkCreateImage(dev, &ici_img, NULL, &image));
   VkMemoryRequirements mem_reqs;
   vkGetImageMemoryRequirements(dev, image, &mem_reqs);
   VkPhysicalDeviceMemoryProperties mem_props;
   vkGetPhysicalDeviceMemoryProperties(physical, &mem_props);
   uint32_t mem_type = UINT32_MAX;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if (mem_reqs.memoryTypeBits & (1u << i)) {
         mem_type = i;
         break;
      }
   }
   REQUIRE(mem_type != UINT32_MAX);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mem_reqs.size,
      .memoryTypeIndex = mem_type,
   };
   VkDeviceMemory image_mem;
   VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &image_mem));
   VK_CHECK(vkBindImageMemory(dev, image, image_mem, 0));
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView image_view;
   VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &image_view));

   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout pipe_layout;
   VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

   const VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
   };
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool desc_pool;
   VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &desc_pool));
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = desc_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet desc_set;
   VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &desc_set));
   const VkDescriptorImageInfo desc_img = {
      .sampler = sampler,
      .imageView = image_view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet desc_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = desc_set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &desc_img,
   };
   vkUpdateDescriptorSets(dev, 1, &desc_write, 0, NULL);

   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd_handle;
   VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd_handle));
   const VkCommandBufferBeginInfo cbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd_handle, &cbi));
   struct hk_cmd_buffer *cmd = container_of(
      vk_command_buffer_from_handle(cmd_handle), struct hk_cmd_buffer, vk);

   const VkViewport viewport = {0, 0, 1, 1, 0, 1};
   const VkRect2D scissor = {{0, 0}, {1, 1}};
   const VkSampleMask sample_mask = ~0u;
   const VkBool32 blend_enable = VK_FALSE;
   const VkColorComponentFlags color_write_mask = 0xf;
   vkCmdSetViewportWithCount(cmd_handle, 1, &viewport);
   vkCmdSetScissorWithCount(cmd_handle, 1, &scissor);
   set_vertex_input(cmd_handle, 0, NULL, 0, NULL);
   vkCmdSetPrimitiveTopology(cmd_handle, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   vkCmdSetPrimitiveRestartEnable(cmd_handle, VK_FALSE);
   vkCmdSetRasterizerDiscardEnable(cmd_handle, VK_FALSE);
   set_polygon_mode(cmd_handle, VK_POLYGON_MODE_FILL);
   vkCmdSetCullMode(cmd_handle, VK_CULL_MODE_NONE);
   vkCmdSetFrontFace(cmd_handle, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   set_samples(cmd_handle, VK_SAMPLE_COUNT_1_BIT);
   set_sample_mask(cmd_handle, VK_SAMPLE_COUNT_1_BIT, &sample_mask);
   set_alpha_to_coverage(cmd_handle, VK_FALSE);
   vkCmdSetDepthTestEnable(cmd_handle, VK_FALSE);
   vkCmdSetDepthWriteEnable(cmd_handle, VK_FALSE);
   vkCmdSetDepthBiasEnable(cmd_handle, VK_FALSE);
   vkCmdSetStencilTestEnable(cmd_handle, VK_FALSE);
   set_color_blend_enable(cmd_handle, 0, 1, &blend_enable);
   set_color_write_mask(cmd_handle, 0, 1, &color_write_mask);
   vkCmdBindDescriptorSets(cmd_handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           pipe_layout, 0, 1, &desc_set, 0, NULL);

   const VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = image_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   const VkRenderingInfo render_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {1, 1}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
   };
   vkCmdBeginRendering(cmd_handle, &render_info);

   const VkShaderStageFlagBits mesh_stages[] = {VK_SHADER_STAGE_MESH_BIT_EXT,
                                                VK_SHADER_STAGE_FRAGMENT_BIT};
   bind_shaders(cmd_handle, 2, mesh_stages, mesh_set);
   check(cmd->state.gfx.shaders[MESA_SHADER_MESH] == mesh_base, "linked mesh",
         "bind stays border-lean before draw");
   draw_mesh_tasks(cmd_handle, 1, 1, 1);
   const struct hk_api_shader *mesh_twin =
      cmd->state.gfx.shaders[MESA_SHADER_MESH];
   REQUIRE(mesh_twin);
   check(mesh_twin != mesh_base, "linked mesh", "draw swaps in the border twin");
   bool stored = false;
   for (unsigned slot = 0; slot < 64; ++slot)
      stored |= mesh_base->variants[0].g17p_mesh_vertex_comps[slot] != 0;
   check(stored, "linked mesh", "stores the values PerVertexKHR inputs read");
   check(!memcmp(mesh_twin->variants[0].g17p_mesh_vertex_comps,
                 mesh_base->variants[0].g17p_mesh_vertex_comps,
                 sizeof(mesh_base->variants[0].g17p_mesh_vertex_comps)) &&
            mesh_twin->variants[0].info.mesh.g17p_storage_B ==
               mesh_base->variants[0].info.mesh.g17p_storage_B,
         "linked mesh", "border twin stores the same per-vertex layout");

   const VkShaderStageFlagBits geom_stages[] = {
      VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_MESH_BIT_EXT};
   const VkShaderEXT geom_handles[] = {geom_set[0], geom_set[1], geom_set[2],
                                       VK_NULL_HANDLE};
   bind_shaders(cmd_handle, 4, geom_stages, geom_handles);
   check(cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] == geom_base,
         "linked geometry", "bind stays border-lean before draw");
   vkCmdDraw(cmd_handle, 3, 1, 0, 0);
   const struct hk_api_shader *geom_twin =
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   REQUIRE(geom_twin);
   check(geom_twin != geom_base, "linked geometry",
         "draw swaps in the border twin");
   const uint32_t base_stride =
      geom_base->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B;
   check(base_stride != 0, "linked geometry",
         "stores the values PerVertexKHR inputs read");
   check(geom_twin->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B ==
            base_stride,
         "linked geometry", "border twin stores the same per-vertex values");

   vkCmdEndRendering(cmd_handle);
   VK_CHECK(vkEndCommandBuffer(cmd_handle));
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDescriptorPool(dev, desc_pool, NULL);
   vkDestroyPipelineLayout(dev, pipe_layout, NULL);
   vkDestroyImageView(dev, image_view, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, image_mem, NULL);
   vkDestroySampler(dev, sampler, NULL);
   for (unsigned i = 0; i < 2; ++i)
      destroy_shader(dev, mesh_set[i], NULL);
   for (unsigned i = 0; i < 3; ++i)
      destroy_shader(dev, geom_set[i], NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s: %u failure(s)\n", failures ? "FAIL" : "PASS", failures);
   return failures ? 1 : 0;
}
