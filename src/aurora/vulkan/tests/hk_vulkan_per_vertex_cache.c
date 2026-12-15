/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Cache round trips of shaders that keep the NIR for their PerVertexKHR
 * twin (hk_shader.c: hk_per_vertex_twin(), variant_flags bit 6).
 *
 * A G17P mesh shader or a geometry shader compiled without its fragment
 * shader keeps that NIR (mesh_source); one compiled with it does not. Each
 * pipeline below is created once into a VkPipelineCache, the cache's data
 * loaded into a new cache, and the pipeline created again from that cache
 * with FAIL_ON_PIPELINE_COMPILE_REQUIRED: a binary that no longer
 * deserializes turns that into VK_PIPELINE_COMPILE_REQUIRED. Shader objects
 * check what the binaries carry: an unlinked mesh or geometry shader keeps
 * mesh_source through export and import, a linked one never has it. An
 * unlinked vertex shader likewise keeps the source of its compute variant
 * (sw_vs_source) instead of compiling it, and exports the same bytes whether
 * or not fragmentShaderBarycentric is enabled.
 *
 * Creates pipelines and shader objects; never records or submits work.
 * Runs on a G17P device or under the no-op DRM shim (ASAHI_SHIM_CHIP=g17p).
 * The disk cache is turned off so only the VkPipelineCache can hit.
 *
 * usage: hk-vulkan-per-vertex-cache
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "hk_shader.h"
#include "hk_vulkan_per_vertex_cache_shaders.h"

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
static VkPipelineLayout layout;
static PFN_vkCreateShadersEXT create_shaders;
static PFN_vkDestroyShaderEXT destroy_shader;
static PFN_vkGetShaderBinaryDataEXT get_binary;
static unsigned failures;

static void
check(bool ok, const char *name, const char *what)
{
   printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, what);
   failures += !ok;
}

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule m;
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
   return m;
}

struct stage {
   VkShaderStageFlagBits stage;
   const uint32_t *code;
   size_t size;
};

static VkResult
create_pipeline(VkPipelineCache cache, const struct stage *stages,
                unsigned count, bool library, bool must_hit,
                VkPipeline *pipeline)
{
   VkPipelineShaderStageCreateInfo infos[3];
   bool fragment = false, vertex = false;
   for (unsigned i = 0; i < count; ++i) {
      infos[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = stages[i].stage,
         .module = module(stages[i].code, stages[i].size),
         .pName = "main",
      };
      fragment |= stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT;
      vertex |= stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT;
   }

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineLibraryCreateInfoEXT library_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .pNext = &rendering,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineDynamicStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dynamic,
   };
   const VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = library ? (const void *)&library_info : &rendering,
      .flags = (library ? VK_PIPELINE_CREATE_LIBRARY_BIT_KHR : 0) |
               (must_hit
                   ? VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT
                   : 0),
      .stageCount = count,
      .pStages = infos,
      .pVertexInputState = vertex && !library ? &vi : NULL,
      .pInputAssemblyState = vertex && !library ? &ia : NULL,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = fragment ? &ms : NULL,
      .pColorBlendState = fragment ? &cb : NULL,
      .pDynamicState = &ds,
      .layout = layout,
   };
   *pipeline = VK_NULL_HANDLE;
   VkResult result =
      vkCreateGraphicsPipelines(dev, cache, 1, &ci, NULL, pipeline);
   for (unsigned i = 0; i < count; ++i)
      vkDestroyShaderModule(dev, infos[i].module, NULL);
   return result;
}

/* Compile into one cache, reload its data into another, create again from
 * that with compilation forbidden. */
static void
check_pipeline(const char *name, const struct stage *stages, unsigned count,
               bool library)
{
   const VkPipelineCacheCreateInfo empty = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache first, second;
   VkPipeline pipeline;
   VK_CHECK(vkCreatePipelineCache(dev, &empty, NULL, &first));
   VK_CHECK(create_pipeline(first, stages, count, library, false, &pipeline));
   vkDestroyPipeline(dev, pipeline, NULL);

   size_t size = 0;
   VK_CHECK(vkGetPipelineCacheData(dev, first, &size, NULL));
   void *data = malloc(size);
   REQUIRE(data);
   VK_CHECK(vkGetPipelineCacheData(dev, first, &size, data));
   vkDestroyPipelineCache(dev, first, NULL);

   const VkPipelineCacheCreateInfo loaded = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = size,
      .pInitialData = data,
   };
   VK_CHECK(vkCreatePipelineCache(dev, &loaded, NULL, &second));
   free(data);
   VkResult result =
      create_pipeline(second, stages, count, library, true, &pipeline);
   if (result != VK_SUCCESS)
      fprintf(stderr, "%s: reload from the cache data gave %d\n", name,
              result);
   check(result == VK_SUCCESS, name, "pipeline cache hit after reload");
   vkDestroyPipeline(dev, pipeline, NULL);
   vkDestroyPipelineCache(dev, second, NULL);
}

static const struct hk_api_shader *
api_shader(VkShaderEXT handle)
{
   return container_of(vk_shader_from_handle(handle), struct hk_api_shader,
                       vk);
}

static VkShaderCreateInfoEXT
object_info(const struct stage *s, VkShaderStageFlags next,
            VkShaderCreateFlagsEXT flags)
{
   return (VkShaderCreateInfoEXT){
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .flags = flags | (s->stage == VK_SHADER_STAGE_MESH_BIT_EXT
                           ? VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT
                           : 0),
      .stage = s->stage,
      .nextStage = next,
      .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize = s->size,
      .pCode = s->code,
      .pName = "main",
   };
}

/* What an unlinked shader keeps for a later PerVertexKHR draw: a vertex
 * shader the source of its compute variant, which it has not compiled, any
 * other stage the source of its PerVertexKHR twin. */
static bool
keeps_source(const struct hk_api_shader *obj)
{
   if (obj->vk.stage == MESA_SHADER_VERTEX)
      return obj->sw_vs_source != NULL &&
             !obj->variants[HK_VS_VARIANT_SW].compiled;
   return obj->mesh_source != NULL;
}

/* An unlinked shader keeps its source, and its binary imports again with
 * it and exports the same bytes. Returns those bytes. */
static uint8_t *
check_unlinked_object(const char *name, const struct stage *s, size_t *size_out)
{
   VkShaderCreateInfoEXT info =
      object_info(s, VK_SHADER_STAGE_FRAGMENT_BIT, 0);
   VkShaderEXT shader;
   VK_CHECK(create_shaders(dev, 1, &info, NULL, &shader));
   check(keeps_source(api_shader(shader)), name,
         "unlinked shader object keeps its PerVertexKHR source");

   size_t size = 0;
   VK_CHECK(get_binary(dev, shader, &size, NULL));
   uint8_t *bin = malloc(size);
   REQUIRE(bin);
   VK_CHECK(get_binary(dev, shader, &size, bin));
   destroy_shader(dev, shader, NULL);

   info.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
   info.codeSize = size;
   info.pCode = bin;
   VkShaderEXT imported = VK_NULL_HANDLE;
   VkResult result = create_shaders(dev, 1, &info, NULL, &imported);
   check(result == VK_SUCCESS, name, "binary imports");
   if (result == VK_SUCCESS) {
      check(keeps_source(api_shader(imported)), name,
            "imported binary keeps its PerVertexKHR source");
      size_t size2 = 0;
      VK_CHECK(get_binary(dev, imported, &size2, NULL));
      uint8_t *bin2 = malloc(size2);
      REQUIRE(bin2);
      VK_CHECK(get_binary(dev, imported, &size2, bin2));
      check(size2 == size && !memcmp(bin, bin2, size), name,
            "import exports the same bytes");
      free(bin2);
      destroy_shader(dev, imported, NULL);
   }
   *size_out = size;
   return bin;
}

/* A shader linked with its fragment shader never needs the twin. */
static void
check_linked_objects(const char *name, const struct stage *stages,
                     unsigned count)
{
   VkShaderCreateInfoEXT infos[3];
   VkShaderEXT shaders[3];
   for (unsigned i = 0; i < count; ++i)
      infos[i] = object_info(&stages[i],
                             i + 1 < count ? stages[i + 1].stage : 0,
                             VK_SHADER_CREATE_LINK_STAGE_BIT_EXT);
   VK_CHECK(create_shaders(dev, count, infos, NULL, shaders));
   bool none = true;
   for (unsigned i = 0; i < count; ++i) {
      none &= api_shader(shaders[i])->mesh_source == NULL;
      destroy_shader(dev, shaders[i], NULL);
   }
   check(none, name, "linked shader objects keep no PerVertexKHR source");
}

static VkDevice
create_device(VkPhysicalDevice physical, bool barycentric)
{
   /* Enable only what the shaders use. */
   const VkPhysicalDeviceShaderObjectFeaturesEXT on_object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = true,
   };
   const VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT on_gpl = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .pNext = (void *)&on_object,
      .graphicsPipelineLibrary = true,
   };
   const VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR on_bary = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = (void *)&on_gpl,
      .fragmentShaderBarycentric = barycentric,
   };
   const VkPhysicalDeviceMeshShaderFeaturesEXT on_mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = (void *)&on_bary,
      .meshShader = true,
   };
   const VkPhysicalDeviceVulkan13Features on_v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&on_mesh,
      .dynamicRendering = true,
   };
   const VkPhysicalDeviceFeatures2 on = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = (void *)&on_v13,
      .features.geometryShader = true,
   };
   const char *exts[] = {
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
      VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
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
   VkDevice d;
   VK_CHECK(vkCreateDevice(physical, &dci, NULL, &d));
   return d;
}

int
main(void)
{
   /* Only the VkPipelineCache may satisfy the second creation. */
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

   VkPhysicalDeviceShaderObjectFeaturesEXT object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
   };
   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .pNext = &object,
   };
   VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = &gpl,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = &bary,
   };
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &mesh,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v13,
   };
   vkGetPhysicalDeviceFeatures2(physical, &features);
   REQUIRE(object.shaderObject && gpl.graphicsPipelineLibrary &&
           bary.fragmentShaderBarycentric && mesh.meshShader &&
           v13.dynamicRendering && features.features.geometryShader);

   dev = create_device(physical, true);
   create_shaders =
      (PFN_vkCreateShadersEXT)vkGetDeviceProcAddr(dev, "vkCreateShadersEXT");
   destroy_shader =
      (PFN_vkDestroyShaderEXT)vkGetDeviceProcAddr(dev, "vkDestroyShaderEXT");
   get_binary = (PFN_vkGetShaderBinaryDataEXT)vkGetDeviceProcAddr(
      dev, "vkGetShaderBinaryDataEXT");
   REQUIRE(create_shaders && destroy_shader && get_binary);

   const VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &layout));

   const struct stage ms = {VK_SHADER_STAGE_MESH_BIT_EXT, pv_mesh,
                            sizeof(pv_mesh)};
   const struct stage vs = {VK_SHADER_STAGE_VERTEX_BIT, pv_vert,
                            sizeof(pv_vert)};
   const struct stage gs = {VK_SHADER_STAGE_GEOMETRY_BIT, pv_geom,
                            sizeof(pv_geom)};
   const struct stage pv = {VK_SHADER_STAGE_FRAGMENT_BIT, pv_frag,
                            sizeof(pv_frag)};
   const struct stage plain = {VK_SHADER_STAGE_FRAGMENT_BIT, plain_frag,
                               sizeof(plain_frag)};

   check_pipeline("mesh library", (struct stage[]){ms}, 1, true);
   check_pipeline("vertex+geometry library", (struct stage[]){vs, gs}, 2,
                  true);
   check_pipeline("mesh+PerVertexKHR fs", (struct stage[]){ms, pv}, 2, false);
   check_pipeline("mesh+plain fs", (struct stage[]){ms, plain}, 2, false);
   check_pipeline("vertex+geometry+PerVertexKHR fs",
                  (struct stage[]){vs, gs, pv}, 3, false);

   size_t size;
   free(check_unlinked_object("mesh object", &ms, &size));
   free(check_unlinked_object("geometry object", &gs, &size));
   uint8_t *vs_bin = check_unlinked_object("vertex object", &vs, &size);
   check_linked_objects("linked mesh+plain fs", (struct stage[]){ms, plain},
                        2);
   check_linked_objects("linked mesh+PerVertexKHR fs",
                        (struct stage[]){ms, pv}, 2);
   check_linked_objects("linked vertex+geometry+PerVertexKHR fs",
                        (struct stage[]){vs, gs, pv}, 3);

   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDevice(dev, NULL);

   /* A shader object is compiled for what the device supports, not for the
    * features enabled (hk_may_meet_per_vertex()). */
   dev = create_device(physical, false);
   size_t plain_size;
   uint8_t *plain_bin =
      check_unlinked_object("vertex object, barycentrics off", &vs, &plain_size);
   check(plain_size == size && !memcmp(plain_bin, vs_bin, size),
         "vertex object", "same bytes whether or not barycentrics are on");
   free(plain_bin);
   free(vs_bin);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s: %u failure(s)\n", failures ? "FAIL" : "PASS", failures);
   return failures ? 1 : 0;
}
