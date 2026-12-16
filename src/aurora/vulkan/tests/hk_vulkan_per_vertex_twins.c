/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Twins of shaders that store PerVertexKHR inputs (hk_compile_twin()).
 *
 * A mesh or geometry shader linked with a fragment shader that reads
 * PerVertexKHR inputs stores the values that fragment shader reads: a G17P
 * mesh shader in the vertex area of its per-primitive storage, a geometry
 * shader in poly_geometry_params::per_vertex_buffer. When the device starts
 * emulating border colours, binding the shader swaps in its border twin, and
 * the linked fragment shader then reads what the twin stores. So the twin
 * must store the same values at the same layout.
 *
 * Linked shader objects whose mesh or geometry shader samples a texture are
 * created first. A sampler that needs border emulation (clamp to a custom
 * border colour) is then created, and binding the shaders
 * swaps in the twins, which this test compares with the shaders they stand
 * in for. Records a command buffer; never submits work. The disk cache is off,
 * so the device does not remember border emulation from an earlier run.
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
   const VkPhysicalDeviceShaderObjectFeaturesEXT object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = (void *)&border,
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
   REQUIRE(create_shaders && destroy_shader && bind_shaders);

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

   const VkShaderStageFlagBits mesh_stages[] = {VK_SHADER_STAGE_MESH_BIT_EXT,
                                                VK_SHADER_STAGE_FRAGMENT_BIT};
   bind_shaders(cmd_handle, 2, mesh_stages, mesh_set);
   const struct hk_api_shader *mesh_twin =
      cmd->state.gfx.shaders[MESA_SHADER_MESH];
   REQUIRE(mesh_twin);
   check(mesh_twin != mesh_base, "linked mesh", "bind swaps in the border twin");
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
      VK_SHADER_STAGE_FRAGMENT_BIT};
   bind_shaders(cmd_handle, 3, geom_stages, geom_set);
   const struct hk_api_shader *geom_twin =
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY];
   REQUIRE(geom_twin);
   check(geom_twin != geom_base, "linked geometry",
         "bind swaps in the border twin");
   const uint32_t base_stride =
      geom_base->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B;
   check(base_stride != 0, "linked geometry",
         "stores the values PerVertexKHR inputs read");
   check(geom_twin->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B ==
            base_stride,
         "linked geometry", "border twin stores the same per-vertex values");

   VK_CHECK(vkEndCommandBuffer(cmd_handle));
   vkDestroyCommandPool(dev, pool, NULL);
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
