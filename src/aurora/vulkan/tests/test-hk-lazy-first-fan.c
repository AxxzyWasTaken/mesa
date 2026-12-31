/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify lazy compilation of hk_shader::first_fan_variant on AGX3 (and AGX2
 * invariance) under the no-op DRM shim:
 *  - Flat-varying FS with dynamic topology defers first_fan_variant compilation
 *    (keeping a compressed hk_first_fan_source) so non-fan draws never compile
 *    a duplicate Tier-1 shader.
 *  - Static non-fan and smooth-only FS skip even source capture.
 *  - First-provoking TRIANGLE_FAN draws lazily compile and publish
 *    first_fan_variant, switching hk_bound_fs() back and forth cleanly.
 *  - VkPipelineCache + VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT
 *    and disk-cache round-trips preserve lazy semantics without recompiling.
 *  - Shader binary serialize/deserialize handles both deferred source and
 *    compiled trailers, shader_binary_cache cloning, and corrupt trailers.
 *  - Pipeline cache size queries and shader binary reads stay consistent when a
 *    fan draw replaces the deferred source with the larger compiled form.
 *  - Pipeline cache size queries also stay consistent when a sample variant is
 *    built for a shader without a fan form.
 *  - Concurrent draw-time publication compiles first_fan_variant exactly once.
 *  - Dynamic sample-count fragment shaders defer first_fan_variant per sample
 *    variant.
 */
#include <ftw.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "vulkan/runtime/vk_graphics_state.h"
#include "vulkan/runtime/vk_shader.h"
#include "vk_common_entrypoints.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, step,    \
                 #cond);                                                       \
         cleanup_cache_dir();                                                  \
         _exit(1);                                                             \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static const char *step = "init";
static char *cache_dir;
static uint32_t fs_compiles;

static int
remove_entry(const char *path, const struct stat *st, int type, struct FTW *ftw)
{
   return remove(path);
}

static void
cleanup_cache_dir(void)
{
   if (cache_dir)
      nftw(cache_dir, remove_entry, 16, FTW_DEPTH | FTW_PHYS);
   free(cache_dir);
   cache_dir = NULL;
}

static void
count_compile(const nir_shader *nir, const struct agx_shader_key *key)
{
   /* Standalone fragment main compiles (main + first_fan_variant) set
    * key->no_stop = true, whereas draw-time inline-blend / epilog compiles
    * set key->no_stop = false. */
   if (nir && nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       key && key->no_stop)
      p_atomic_inc(&fs_compiles);
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   count_compile(nir, key);
   return __real_agx_compile_shader_nir(nir, key, out);
}

__typeof__(agx_compile_shader_nir_capture) __real_agx_compile_shader_nir_capture,
                                           __wrap_agx_compile_shader_nir_capture;
bool
__wrap_agx_compile_shader_nir_capture(nir_shader *nir,
                                      struct agx_shader_key *key,
                                      struct agx_shader_part *out,
                                      struct blob *blob)
{
   count_compile(nir, key);
   return __real_agx_compile_shader_nir_capture(nir, key, out, blob);
}

__typeof__(agx_compile_shader_nir_capture_ex)
   __real_agx_compile_shader_nir_capture_ex,
   __wrap_agx_compile_shader_nir_capture_ex;
bool
__wrap_agx_compile_shader_nir_capture_ex(nir_shader *nir,
                                         struct agx_shader_key *key,
                                         struct agx_shader_part *out,
                                         struct blob *blob,
                                         nir_shader **post_opt)
{
   count_compile(nir, key);
   return __real_agx_compile_shader_nir_capture_ex(nir, key, out, blob,
                                                   post_opt);
}

/* layout(location = 0) flat out vec4 v_flat; */
static const uint32_t flat_vs_spv[] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x00000024u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x0000001eu,
   0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
   0x00000000u, 0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u, 0x78657472u,
   0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u, 0x7469736fu,
   0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu,
   0x657a6953u, 0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u, 0x435f6c67u,
   0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu, 0x00000003u,
   0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x0000000du,
   0x00000000u, 0x00060005u, 0x00000011u, 0x565f6c67u, 0x65747265u, 0x646e4978u,
   0x00007865u, 0x00040005u, 0x0000001eu, 0x6c665f76u, 0x00007461u, 0x00030047u,
   0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu,
   0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u,
   0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
   0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x00000011u,
   0x0000000bu, 0x0000002au, 0x00030047u, 0x0000001eu, 0x0000000eu, 0x00040047u,
   0x0000001eu, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
   0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
   0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u, 0x00000008u, 0x00000020u,
   0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu,
   0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u,
   0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u,
   0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000003u, 0x00040015u,
   0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000eu, 0x0000000fu,
   0x00000000u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000eu, 0x0004003bu,
   0x00000010u, 0x00000011u, 0x00000001u, 0x0004002bu, 0x0000000eu, 0x00000013u,
   0x00000001u, 0x0004002bu, 0x00000006u, 0x00000019u, 0x00000000u, 0x0004002bu,
   0x00000006u, 0x0000001au, 0x3f800000u, 0x00040020u, 0x0000001cu, 0x00000003u,
   0x00000007u, 0x0004003bu, 0x0000001cu, 0x0000001eu, 0x00000003u, 0x0004002bu,
   0x00000006u, 0x00000021u, 0x3e800000u, 0x0004002bu, 0x00000006u, 0x00000022u,
   0x3f000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000eu, 0x00000012u, 0x00000011u,
   0x000500c7u, 0x0000000eu, 0x00000014u, 0x00000012u, 0x00000013u, 0x0004006fu,
   0x00000006u, 0x00000015u, 0x00000014u, 0x0004003du, 0x0000000eu, 0x00000016u,
   0x00000011u, 0x000500c3u, 0x0000000eu, 0x00000017u, 0x00000016u, 0x00000013u,
   0x0004006fu, 0x00000006u, 0x00000018u, 0x00000017u, 0x00070050u, 0x00000007u,
   0x0000001bu, 0x00000015u, 0x00000018u, 0x00000019u, 0x0000001au, 0x00050041u,
   0x0000001cu, 0x0000001du, 0x0000000du, 0x0000000fu, 0x0003003eu, 0x0000001du,
   0x0000001bu, 0x0004003du, 0x0000000eu, 0x0000001fu, 0x00000011u, 0x0004006fu,
   0x00000006u, 0x00000020u, 0x0000001fu, 0x00070050u, 0x00000007u, 0x00000023u,
   0x00000020u, 0x00000021u, 0x00000022u, 0x0000001au, 0x0003003eu, 0x0000001eu,
   0x00000023u, 0x000100fdu, 0x00010038u,
};

/* layout(location = 0) flat in vec4 v_flat; layout(location = 0) out vec4 color; */
static const uint32_t flat_fs_spv[] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000bu, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f6c6f63u,
   0x00000072u, 0x00040005u, 0x0000000bu, 0x6c665f76u, 0x00007461u, 0x00040047u,
   0x00000009u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x0000000bu, 0x0000000eu,
   0x00040047u, 0x0000000bu, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
   0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
   0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
   0x00040020u, 0x0000000au, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000000au,
   0x0000000bu, 0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
   0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000007u, 0x0000000cu,
   0x0000000bu, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x000100fdu, 0x00010038u,
};

/* layout(location = 0) in vec4 v_smooth; layout(location = 0) out vec4 color; */
static const uint32_t smooth_fs_spv[] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000bu, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f6c6f63u,
   0x00000072u, 0x00050005u, 0x0000000bu, 0x6d735f76u, 0x68746f6fu, 0x00000000u,
   0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000bu,
   0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
   0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
   0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
   0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00040020u, 0x0000000au,
   0x00000001u, 0x00000007u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u,
   0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
   0x00000005u, 0x0004003du, 0x00000007u, 0x0000000cu, 0x0000000bu, 0x0003003eu,
   0x00000009u, 0x0000000cu, 0x000100fdu, 0x00010038u,
};

/* smooth_fs_spv with: if (v_smooth.x < 0.0) discard; */
static const uint32_t discard_fs_spv[] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000016u, 0x00030010u,
   0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u, 0x6d735f76u,
   0x68746f6fu, 0x00000000u, 0x00040005u, 0x00000016u, 0x6f6c6f63u, 0x00000072u,
   0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000016u,
   0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
   0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
   0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000001u, 0x00000007u,
   0x0004003bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x00040015u, 0x0000000au,
   0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u,
   0x00040020u, 0x0000000cu, 0x00000001u, 0x00000006u, 0x0004002bu, 0x00000006u,
   0x0000000fu, 0x00000000u, 0x00020014u, 0x00000010u, 0x00040020u, 0x00000015u,
   0x00000003u, 0x00000007u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000003u,
   0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
   0x00000005u, 0x00050041u, 0x0000000cu, 0x0000000du, 0x00000009u, 0x0000000bu,
   0x0004003du, 0x00000006u, 0x0000000eu, 0x0000000du, 0x000500b8u, 0x00000010u,
   0x00000011u, 0x0000000eu, 0x0000000fu, 0x000300f7u, 0x00000013u, 0x00000000u,
   0x000400fau, 0x00000011u, 0x00000012u, 0x00000013u, 0x000200f8u, 0x00000012u,
   0x000100fcu, 0x000200f8u, 0x00000013u, 0x0004003du, 0x00000007u, 0x00000017u,
   0x00000009u, 0x0003003eu, 0x00000016u, 0x00000017u, 0x000100fdu, 0x00010038u,
};

static struct {
   VkInstance instance;
   VkDevice device;
   struct hk_device *dev;
   PFN_vkGetDeviceProcAddr gdpa;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkPipelineLayout layout;
   VkShaderModule vs, flat_fs, smooth_fs, discard_fs;
   VkImage color_img;
   VkDeviceMemory color_mem;
   VkImageView color_view;
} ctx;

#define PROC(name) ((PFN_vk##name)ctx.gdpa(ctx.device, "vk" #name))

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule mod = VK_NULL_HANDLE;
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   CHECK(PROC(CreateShaderModule)(ctx.device, &ci, NULL, &mod) == VK_SUCCESS);
   return mod;
}

static VkPipeline
create_pipeline(VkShaderModule fs_mod, bool dynamic_topo,
                bool dynamic_provoking, bool dynamic_samples,
                VkPipelineCache cache, VkPipelineCreateFlags flags)
{
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = ctx.vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_mod,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport vp = { .width = 16, .height = 16, .maxDepth = 1.0f };
   const VkRect2D sc = { .extent = { 16, 16 } };
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &sc,
   };
   const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
      .provokingVertexMode = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = &pv,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState att = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
   };
   VkDynamicState dyn_states[3];
   uint32_t dyn_count = 0;
   if (dynamic_topo)
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
   if (dynamic_provoking)
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT;
   if (dynamic_samples)
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT;
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = dyn_count,
      .pDynamicStates = dyn_states,
   };
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
      .flags = flags,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = dyn_count ? &dyn : NULL,
      .layout = ctx.layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(ctx.device, cache, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static struct hk_api_shader *
pipeline_fs(VkPipeline pipe)
{
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(ResetCommandBuffer)(ctx.cmd, 0) == VK_SUCCESS);
   CHECK(PROC(BeginCommandBuffer)(ctx.cmd, &bi) == VK_SUCCESS);
   PROC(CmdBindPipeline)(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   struct hk_api_shader *fs =
      hk_cmd_buffer_from_handle(ctx.cmd)->state.gfx.shaders[MESA_SHADER_FRAGMENT];
   CHECK(PROC(EndCommandBuffer)(ctx.cmd) == VK_SUCCESS);
   CHECK(fs != NULL);
   return fs;
}

static struct hk_shader *
record_draw(VkPipeline pipe, VkPrimitiveTopology topo,
            VkProvokingVertexModeEXT pv_mode, bool set_pv)
{
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ctx.color_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { .extent = { 16, 16 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
   };
   CHECK(PROC(ResetCommandBuffer)(ctx.cmd, 0) == VK_SUCCESS);
   CHECK(PROC(BeginCommandBuffer)(ctx.cmd, &bi) == VK_SUCCESS);
   PROC(CmdBeginRendering)(ctx.cmd, &ri);
   PROC(CmdBindPipeline)(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   PROC(CmdSetPrimitiveTopology)(ctx.cmd, topo);
   if (set_pv)
      PROC(CmdSetProvokingVertexModeEXT)(ctx.cmd, pv_mode);
   PROC(CmdDraw)(ctx.cmd, 64, 1, 0, 0);
   struct hk_cmd_buffer *hk_cmd = hk_cmd_buffer_from_handle(ctx.cmd);
   struct hk_shader *bound = hk_bound_fs(hk_cmd);
   PROC(CmdEndRendering)(ctx.cmd);
   CHECK(PROC(EndCommandBuffer)(ctx.cmd) == VK_SUCCESS);
   return bound;
}

static struct hk_api_shader *
compile_nir_flat_fs(bool dynamic_samples, float salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy_first_fan_nir");
   b.shader->info.internal = false;
   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in0");
   in->data.location = VARYING_SLOT_VAR0;
   in->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_def *val = nir_fadd(&b, nir_load_var(&b, in), nir_imm_float(&b, salt));
   if (dynamic_samples) {
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, val, 0), 0.0f);
      nir_demote_if(&b, cond);
   }
   nir_store_var(&b, out, val, 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_input_assembly_state ia = {
      .primitive_topology = MESA_PRIM_TRIANGLES,
   };
   struct vk_rasterization_state rs = {
      .provoking_vertex = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };
   struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 0xf,
   };
   struct vk_render_pass_state rp = {
      .attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0),
      .color_attachment_count = 1,
      .color_attachment_formats = { VK_FORMAT_R8G8B8A8_UNORM },
   };
   struct vk_graphics_pipeline_state state = {
      .shader_stages =
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .ia = &ia,
      .rs = &rs,
      .ms = &ms,
      .rp = &rp,
   };
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   if (dynamic_samples)
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *fs = NULL;
   CHECK(hk_compile_shader(ctx.dev, &info, &state, &ctx.dev->vk.enabled_features,
                           &ctx.dev->vk.alloc, &fs) == VK_SUCCESS);
   CHECK(fs != NULL);
   return fs;
}

/* The size query must be large enough for the fill call that follows it. */
static void *
get_cache_data(VkPipelineCache cache, size_t *size)
{
   size_t queried = 0;
   CHECK(PROC(GetPipelineCacheData)(ctx.device, cache, &queried, NULL) ==
         VK_SUCCESS);
   void *data = malloc(queried);
   CHECK(data != NULL);
   *size = queried;
   CHECK(PROC(GetPipelineCacheData)(ctx.device, cache, size, data) ==
         VK_SUCCESS);
   CHECK(*size == queried);
   return data;
}

static VkPipelineCache
create_cache(const void *data, size_t size)
{
   const VkPipelineCacheCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = size,
      .pInitialData = data,
   };
   VkPipelineCache cache = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineCache)(ctx.device, &ci, NULL, &cache) ==
         VK_SUCCESS);
   return cache;
}

/* Grow a shader that is already in a pipeline cache, once compiled and once
 * loaded from another cache: with a fan draw, or with multisample by building
 * the 4x variant as the first 4x draw does. */
static void
check_cache_size(VkShaderModule fs_mod, bool multisample)
{
   VkPipelineCache compiled = create_cache(NULL, 0);
   VkPipeline pipe =
      create_pipeline(fs_mod, true, true, multisample, compiled, 0);
   size_t source_size = 0;
   void *source_data = get_cache_data(compiled, &source_size);
   VkPipelineCache loaded = create_cache(source_data, source_size);
   free(source_data);
   VkPipeline loaded_pipe = create_pipeline(
      fs_mod, true, true, multisample, loaded,
      VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);

   const struct {
      const char *step;
      VkPipelineCache cache;
      VkPipeline pipe;
   } cases[] = {
      { multisample ? "cache_size_after_sample_variant_compiled"
                    : "cache_size_after_fan_draw_compiled", compiled, pipe },
      { multisample ? "cache_size_after_sample_variant_loaded"
                    : "cache_size_after_fan_draw_loaded", loaded, loaded_pipe },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      step = cases[i].step;
      struct hk_api_shader *fs = pipeline_fs(cases[i].pipe);
      CHECK((fs->sample_source != NULL) == multisample);
      CHECK((fs->variants[0].first_fan_source != NULL) == !multisample);
      CHECK(fs->variants[0].first_fan_variant == NULL);

      /* This makes the runtime remember the size before the change. */
      size_t old_size = 0;
      free(get_cache_data(cases[i].cache, &old_size));
      if (multisample) {
         CHECK(!hk_fs_sample_variant_ready(fs, 2));
         CHECK(hk_fs_build_sample_variant(ctx.dev, fs, 4) == VK_SUCCESS);
      } else {
         record_draw(cases[i].pipe, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                     VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
      }

      size_t size = 0;
      void *data = get_cache_data(cases[i].cache, &size);
      CHECK(size != old_size);

      /* The data holds the form that was just built. */
      VkPipelineCache copy = create_cache(data, size);
      free(data);
      VkPipeline copy_pipe = create_pipeline(
         fs_mod, true, true, multisample, copy,
         VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
      struct hk_api_shader *copy_fs = pipeline_fs(copy_pipe);
      CHECK(multisample ? hk_fs_sample_variant_ready(copy_fs, 2)
                        : copy_fs->variants[0].first_fan_variant != NULL);
      PROC(DestroyPipeline)(ctx.device, copy_pipe, NULL);
      PROC(DestroyPipelineCache)(ctx.device, copy, NULL);
   }

   PROC(DestroyPipeline)(ctx.device, loaded_pipe, NULL);
   PROC(DestroyPipeline)(ctx.device, pipe, NULL);
   PROC(DestroyPipelineCache)(ctx.device, loaded, NULL);
   PROC(DestroyPipelineCache)(ctx.device, compiled, NULL);
}

/* Publish the fan form right after a serialization, where a draw on another
 * thread could. */
static const struct vk_shader_ops *real_shader_ops;

static bool
serialize_then_publish_fan(struct vk_device *device,
                           const struct vk_shader *shader, struct blob *blob)
{
   const bool ok = real_shader_ops->serialize(device, shader, blob);
   struct hk_api_shader *fs = container_of(shader, struct hk_api_shader, vk);
   CHECK(hk_fs_build_first_fan_variant(ctx.dev, &fs->variants[0]) ==
         VK_SUCCESS);
   return ok;
}

struct race_ctx {
   pthread_barrier_t barrier;
   struct hk_shader *main;
   VkResult results[8];
};

struct race_slot {
   struct race_ctx *rc;
   unsigned idx;
};

static void *
race_slot_worker(void *arg)
{
   struct race_slot *slot = arg;
   pthread_barrier_wait(&slot->rc->barrier);
   slot->rc->results[slot->idx] =
      hk_fs_build_first_fan_variant(ctx.dev, slot->rc->main);
   return NULL;
}

static void
setup_device(void)
{
   char tmpl[] = "/tmp/hk-lazy-first-fan-XXXXXX";
   char *dir = mkdtemp(tmpl);
   CHECK(dir != NULL);
   cache_dir = strdup(dir);
   CHECK(cache_dir != NULL);
   CHECK(setenv("MESA_SHADER_CACHE_DIR", cache_dir, 1) == 0);
   CHECK(unsetenv("MESA_SHADER_CACHE_DISABLE") == 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
      .pApplicationName = "test-hk-lazy-first-fan",
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   CHECK(((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(
            &ici, NULL, &ctx.instance) == VK_SUCCESS);

   uint32_t count = 1;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   CHECK(((PFN_vkEnumeratePhysicalDevices)gipa(
            ctx.instance, "vkEnumeratePhysicalDevices"))(
            ctx.instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .extendedDynamicState3ProvokingVertexMode = VK_TRUE,
      .extendedDynamicState3RasterizationSamples = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &eds3,
      .dynamicRendering = VK_TRUE,
      .pipelineCreationCacheControl = VK_TRUE,
   };
   const char *exts[] = {
      VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   CHECK(((PFN_vkCreateDevice)gipa(ctx.instance, "vkCreateDevice"))(
            pdev, &dci, NULL, &ctx.device) == VK_SUCCESS);
   ctx.gdpa = (PFN_vkGetDeviceProcAddr)gipa(ctx.instance, "vkGetDeviceProcAddr");
   ctx.dev = hk_device_from_handle(ctx.device);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(ctx.device, &cpci, NULL, &ctx.pool) ==
         VK_SUCCESS);
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx.pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(ctx.device, &cbai, &ctx.cmd) ==
         VK_SUCCESS);

   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   CHECK(PROC(CreatePipelineLayout)(ctx.device, &plci, NULL, &ctx.layout) ==
         VK_SUCCESS);

   ctx.vs = create_module(flat_vs_spv, sizeof(flat_vs_spv));
   ctx.flat_fs = create_module(flat_fs_spv, sizeof(flat_fs_spv));
   ctx.smooth_fs = create_module(smooth_fs_spv, sizeof(smooth_fs_spv));
   ctx.discard_fs = create_module(discard_fs_spv, sizeof(discard_fs_spv));

   const VkImageCreateInfo img_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 16, 16, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   CHECK(PROC(CreateImage)(ctx.device, &img_ci, NULL, &ctx.color_img) ==
         VK_SUCCESS);
   VkMemoryRequirements req = {0};
   PROC(GetImageMemoryRequirements)(ctx.device, ctx.color_img, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = 0,
   };
   CHECK(PROC(AllocateMemory)(ctx.device, &mai, NULL, &ctx.color_mem) ==
         VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(ctx.device, ctx.color_img, ctx.color_mem, 0) ==
         VK_SUCCESS);
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ctx.color_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   CHECK(PROC(CreateImageView)(ctx.device, &ivci, NULL, &ctx.color_view) ==
         VK_SUCCESS);
}

static void
teardown_device(void)
{
   PROC(DestroyImageView)(ctx.device, ctx.color_view, NULL);
   PROC(DestroyImage)(ctx.device, ctx.color_img, NULL);
   PROC(FreeMemory)(ctx.device, ctx.color_mem, NULL);
   PROC(DestroyShaderModule)(ctx.device, ctx.vs, NULL);
   PROC(DestroyShaderModule)(ctx.device, ctx.flat_fs, NULL);
   PROC(DestroyShaderModule)(ctx.device, ctx.smooth_fs, NULL);
   PROC(DestroyShaderModule)(ctx.device, ctx.discard_fs, NULL);
   PROC(DestroyPipelineLayout)(ctx.device, ctx.layout, NULL);
   PROC(DestroyCommandPool)(ctx.device, ctx.pool, NULL);
   PROC(DestroyDevice)(ctx.device, NULL);
   ((PFN_vkDestroyInstance)vk_icdGetInstanceProcAddr(
      ctx.instance, "vkDestroyInstance"))(ctx.instance, NULL);
   cleanup_cache_dir();
}

int
main(void)
{
   setup_device();
   const bool is_agx3 = agx_chip_agx3_path(ctx.dev->dev.chip);

   /* 1. Static non-fan and smooth-only FS never need first_fan_variant. */
   step = "static_non_fan_and_smooth";
   {
      p_atomic_set(&fs_compiles, 0);
      VkPipeline static_pipe =
         create_pipeline(ctx.flat_fs, false, false, false, VK_NULL_HANDLE, 0);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      struct hk_api_shader *s_fs = pipeline_fs(static_pipe);
      CHECK(!s_fs->variants[0].info.fs.needs_first_fan_variant);
      CHECK(!s_fs->variants[0].first_fan_variant);
      CHECK(!s_fs->variants[0].first_fan_source);
      PROC(DestroyPipeline)(ctx.device, static_pipe, NULL);

      p_atomic_set(&fs_compiles, 0);
      VkPipeline smooth_pipe =
         create_pipeline(ctx.smooth_fs, true, true, false, VK_NULL_HANDLE, 0);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      struct hk_api_shader *sm_fs = pipeline_fs(smooth_pipe);
      CHECK(!sm_fs->variants[0].info.fs.needs_first_fan_variant);
      CHECK(!sm_fs->variants[0].first_fan_variant);
      CHECK(!sm_fs->variants[0].first_fan_source);
      PROC(DestroyPipeline)(ctx.device, smooth_pipe, NULL);
   }

   /* 2. Dynamic-topology flat FS: deferred compile + non-fan draws never
    * compile + first-provoking TRIANGLE_FAN lazily compiles + cache & disk
    * cache round-trip + FAIL_ON_PIPELINE_COMPILE_REQUIRED. */
   step = "pipeline_cache_and_draws";
   {
      const VkPipelineCacheCreateInfo pcci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      };
      VkPipelineCache cache1 = VK_NULL_HANDLE;
      CHECK(PROC(CreatePipelineCache)(ctx.device, &pcci, NULL, &cache1) ==
            VK_SUCCESS);

      p_atomic_set(&fs_compiles, 0);
      VkPipeline pipe1 =
         create_pipeline(ctx.flat_fs, true, true, false, cache1, 0);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      struct hk_api_shader *fs1 = pipeline_fs(pipe1);
      struct hk_shader *main1 = &fs1->variants[0];
      CHECK(main1->info.fs.needs_first_fan_variant == is_agx3);
      CHECK(main1->first_fan_variant == NULL);
      CHECK((main1->first_fan_source != NULL) == is_agx3);

      /* Serialize pipeline cache BEFORE any fan draw and import into a second
       * pipeline with FAIL_ON_PIPELINE_COMPILE_REQUIRED. */
      size_t cache_sz = 0;
      CHECK(PROC(GetPipelineCacheData)(ctx.device, cache1, &cache_sz, NULL) ==
            VK_SUCCESS);
      CHECK(cache_sz > 0);
      void *cache_bytes = malloc(cache_sz);
      CHECK(cache_bytes != NULL);
      CHECK(PROC(GetPipelineCacheData)(ctx.device, cache1, &cache_sz,
                                       cache_bytes) == VK_SUCCESS);

      const VkPipelineCacheCreateInfo pcci2 = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .initialDataSize = cache_sz,
         .pInitialData = cache_bytes,
      };
      VkPipelineCache cache2 = VK_NULL_HANDLE;
      CHECK(PROC(CreatePipelineCache)(ctx.device, &pcci2, NULL, &cache2) ==
            VK_SUCCESS);
      free(cache_bytes);

      p_atomic_set(&fs_compiles, 0);
      VkPipeline pipe2 = create_pipeline(
         ctx.flat_fs, true, true, false, cache2,
         VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      struct hk_api_shader *fs2 = pipeline_fs(pipe2);
      struct hk_shader *main2 = &fs2->variants[0];
      CHECK(main2->info.fs.needs_first_fan_variant == is_agx3);
      CHECK(main2->first_fan_variant == NULL);
      CHECK((main2->first_fan_source != NULL) == is_agx3);

      /* Non-fan draw (TRIANGLE_LIST + FIRST_VERTEX): never compiles fan form. */
      p_atomic_set(&fs_compiles, 0);
      struct hk_shader *b = record_draw(
         pipe1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      CHECK(b == main1);
      CHECK(main1->first_fan_variant == NULL);

      /* Last-provoking TRIANGLE_FAN draw: still never compiles fan form. */
      b = record_draw(pipe1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                      VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT, true);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      CHECK(b == main1);
      CHECK(main1->first_fan_variant == NULL);

      /* First-provoking TRIANGLE_FAN draw: lazily compiles & caches on AGX3. */
      b = record_draw(pipe1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                      VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
      if (is_agx3) {
         CHECK(p_atomic_read(&fs_compiles) == 1);
         CHECK(main1->first_fan_variant != NULL);
         CHECK(b == main1->first_fan_variant);
      } else {
         CHECK(p_atomic_read(&fs_compiles) == 0);
         CHECK(main1->first_fan_variant == NULL);
         CHECK(b == main1);
      }

      /* Switch back to TRIANGLE_LIST, then back to TRIANGLE_FAN: 0 compiles. */
      p_atomic_set(&fs_compiles, 0);
      b = record_draw(pipe1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                      VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      CHECK(b == main1);

      b = record_draw(pipe1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                      VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      CHECK(b == (is_agx3 ? main1->first_fan_variant : main1));

      /* Pipeline 2 (deserialized with deferred source) hits the disk cache
       * populated by pipeline 1's fan draw: 0 compiles! */
      if (is_agx3 && hk_device_physical(ctx.dev)->vk.disk_cache) {
         p_atomic_set(&fs_compiles, 0);
         b = record_draw(pipe2, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
                         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT, true);
         CHECK(p_atomic_read(&fs_compiles) == 0);
         CHECK(main2->first_fan_variant != NULL);
         CHECK(b == main2->first_fan_variant);
      }

      PROC(DestroyPipeline)(ctx.device, pipe2, NULL);
      PROC(DestroyPipeline)(ctx.device, pipe1, NULL);
      PROC(DestroyPipelineCache)(ctx.device, cache2, NULL);
      PROC(DestroyPipelineCache)(ctx.device, cache1, NULL);
   }

   if (!is_agx3) {
      teardown_device();
      return 0;
   }

   /* 3. Binary serialize/deserialize: source trailer, binary-cache clone
    * independence, compiled trailer, and corrupt trailer rejection. */
   step = "binary_roundtrip_and_clone";
   {
      p_atomic_set(&fs_compiles, 0);
      struct hk_api_shader *orig = compile_nir_flat_fs(false, 1.25f);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(orig->variants[0].info.fs.needs_first_fan_variant);
      CHECK(orig->variants[0].first_fan_variant == NULL);
      CHECK(orig->variants[0].first_fan_source != NULL);

      struct blob src_blob;
      blob_init(&src_blob);
      CHECK(orig->vk.ops->serialize(&ctx.dev->vk, &orig->vk, &src_blob));
      CHECK(!src_blob.out_of_memory);

      /* Two deserializations exercise hk_shader_binary_cache_clone. */
      struct vk_shader *vk_c1 = NULL, *vk_c2 = NULL;
      struct blob_reader r1, r2;
      blob_reader_init(&r1, src_blob.data, src_blob.size);
      blob_reader_init(&r2, src_blob.data, src_blob.size);
      const uint32_t ver = hk_shader_binary_version(ctx.dev->dev.chip);
      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_device_shader_ops.deserialize(&ctx.dev->vk, &r1, ver,
                                             &ctx.dev->vk.alloc, &vk_c1) ==
            VK_SUCCESS);
      CHECK(hk_device_shader_ops.deserialize(&ctx.dev->vk, &r2, ver,
                                             &ctx.dev->vk.alloc, &vk_c2) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 0);

      struct hk_api_shader *c1 = container_of(vk_c1, struct hk_api_shader, vk);
      struct hk_api_shader *c2 = container_of(vk_c2, struct hk_api_shader, vk);
      CHECK(c1->variants[0].first_fan_variant == NULL);
      CHECK(c1->variants[0].first_fan_source != NULL);
      CHECK(c2->variants[0].first_fan_variant == NULL);
      CHECK(c2->variants[0].first_fan_source != NULL);
      CHECK(c1->variants[0].first_fan_source !=
            c2->variants[0].first_fan_source);

      /* Building on clone 1 leaves clone 2 untouched; clone 2 then hits disk cache. */
      CHECK(hk_fs_build_first_fan_variant(ctx.dev, &c1->variants[0]) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(c1->variants[0].first_fan_variant != NULL);
      CHECK(c2->variants[0].first_fan_variant == NULL);

      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_fs_build_first_fan_variant(ctx.dev, &c2->variants[0]) ==
            VK_SUCCESS);
      if (hk_device_physical(ctx.dev)->vk.disk_cache)
         CHECK(p_atomic_read(&fs_compiles) == 0);
      CHECK(c2->variants[0].first_fan_variant != NULL);
      CHECK(c1->variants[0].first_fan_variant !=
            c2->variants[0].first_fan_variant);

      /* Serialize AFTER lazy build (compiled trailer) and deserialize. */
      struct blob comp_blob;
      blob_init(&comp_blob);
      CHECK(c1->vk.ops->serialize(&ctx.dev->vk, &c1->vk, &comp_blob));
      CHECK(!comp_blob.out_of_memory);

      struct vk_shader *vk_c3 = NULL;
      struct blob_reader r3;
      blob_reader_init(&r3, comp_blob.data, comp_blob.size);
      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_device_shader_ops.deserialize(&ctx.dev->vk, &r3, ver,
                                             &ctx.dev->vk.alloc, &vk_c3) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 0);
      struct hk_api_shader *c3 = container_of(vk_c3, struct hk_api_shader, vk);
      CHECK(c3->variants[0].first_fan_variant != NULL);

      /* Corrupt the ZNIR payload inside the first_fan_source trailer (first
       * ZNIR magic in the serialized blob) and verify deserialize rejects it. */
      uint8_t *corrupt = malloc(src_blob.size);
      CHECK(corrupt != NULL);
      memcpy(corrupt, src_blob.data, src_blob.size);
      bool found_znir = false;
      for (size_t off = 0; off + 20 <= src_blob.size; ++off) {
         uint32_t magic;
         memcpy(&magic, corrupt + off, sizeof(magic));
         if (magic == 0x5A4E4952u) {
            corrupt[off + 16] ^= 0xffu;
            found_znir = true;
            break;
         }
      }
      CHECK(found_znir);
      struct blob_reader bad;
      blob_reader_init(&bad, corrupt, src_blob.size);
      struct vk_shader *vk_bad = NULL;
      CHECK(hk_device_shader_ops.deserialize(&ctx.dev->vk, &bad, ver,
                                             &ctx.dev->vk.alloc, &vk_bad) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      CHECK(vk_bad == NULL);
      free(corrupt);

      blob_finish(&comp_blob);
      blob_finish(&src_blob);
      hk_api_shader_destroy(&ctx.dev->vk, &c3->vk, &ctx.dev->vk.alloc);
      hk_api_shader_destroy(&ctx.dev->vk, &c2->vk, &ctx.dev->vk.alloc);
      hk_api_shader_destroy(&ctx.dev->vk, &c1->vk, &ctx.dev->vk.alloc);
      hk_api_shader_destroy(&ctx.dev->vk, &orig->vk, &ctx.dev->vk.alloc);
   }

   /* 4. A fan draw or a new sample variant changes the size of a shader that is
    * already in a pipeline cache. */
   step = "cache_size";
   {
      /* Another generator word gives a new shader: the device may still hold
       * the one of step 2, whose fan form is built. */
      uint32_t spv[ARRAY_SIZE(flat_fs_spv)];
      memcpy(spv, flat_fs_spv, sizeof(spv));
      spv[2] ^= 1;
      VkShaderModule fs_mod = create_module(spv, sizeof(spv));
      check_cache_size(fs_mod, false);
      PROC(DestroyShaderModule)(ctx.device, fs_mod, NULL);

      check_cache_size(ctx.discard_fs, true);
   }

   /* 5. vkGetShaderBinaryDataEXT() serializes once, so a fan draw on another
    * thread cannot change the size between its check and its write. */
   step = "shader_binary_single_snapshot";
   {
      struct hk_api_shader *orig = compile_nir_flat_fs(false, 5.25f);
      struct blob blob;
      blob_init(&blob);
      CHECK(orig->vk.ops->serialize(&ctx.dev->vk, &orig->vk, &blob));
      CHECK(!blob.out_of_memory);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct vk_shader *vk = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &ctx.dev->vk, &reader,
               hk_shader_binary_version(ctx.dev->dev.chip),
               &ctx.dev->vk.alloc, &vk) == VK_SUCCESS);
      blob_finish(&blob);
      struct hk_api_shader *fs = container_of(vk, struct hk_api_shader, vk);
      CHECK(fs->variants[0].first_fan_source != NULL);

      const VkShaderEXT handle = vk_shader_to_handle(vk);
      size_t queried = 0;
      CHECK(vk_common_GetShaderBinaryDataEXT(ctx.device, handle, &queried,
                                             NULL) == VK_SUCCESS);
      void *data = malloc(queried);
      CHECK(data != NULL);

      real_shader_ops = vk->ops;
      struct vk_shader_ops ops = *real_shader_ops;
      ops.serialize = serialize_then_publish_fan;
      vk->ops = &ops;
      size_t size = queried;
      const VkResult result =
         vk_common_GetShaderBinaryDataEXT(ctx.device, handle, &size, data);
      vk->ops = real_shader_ops;

      CHECK(result == VK_SUCCESS);
      CHECK(size == queried);
      CHECK(fs->variants[0].first_fan_variant != NULL);
      free(data);

      hk_api_shader_destroy(&ctx.dev->vk, vk, &ctx.dev->vk.alloc);
      hk_api_shader_destroy(&ctx.dev->vk, &orig->vk, &ctx.dev->vk.alloc);
   }

   /* 6. Concurrent draw-time publication: 8 threads race on the same shader
    * and compile first_fan_variant exactly once. */
   step = "concurrent_publication";
   {
      struct hk_api_shader *fs = compile_nir_flat_fs(false, 7.75f);
      CHECK(fs->variants[0].first_fan_variant == NULL);
      CHECK(fs->variants[0].first_fan_source != NULL);

      struct race_ctx rc = { .main = &fs->variants[0] };
      CHECK(pthread_barrier_init(&rc.barrier, NULL, 8) == 0);
      pthread_t threads[8];
      struct race_slot slots[8];

      p_atomic_set(&fs_compiles, 0);
      for (unsigned i = 0; i < 8; ++i) {
         slots[i] = (struct race_slot){ .rc = &rc, .idx = i };
         CHECK(pthread_create(&threads[i], NULL, race_slot_worker, &slots[i]) ==
               0);
      }
      for (unsigned i = 0; i < 8; ++i) {
         CHECK(pthread_join(threads[i], NULL) == 0);
         CHECK(rc.results[i] == VK_SUCCESS);
      }
      pthread_barrier_destroy(&rc.barrier);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(fs->variants[0].first_fan_variant != NULL);

      hk_api_shader_destroy(&ctx.dev->vk, &fs->vk, &ctx.dev->vk.alloc);
   }

   /* 7. Dynamic sample-count FS: both 1x and 4x sample variants defer
    * first_fan_variant until requested. */
   step = "dynamic_sample_variants";
   {
      p_atomic_set(&fs_compiles, 0);
      struct hk_api_shader *fs = compile_nir_flat_fs(true, 3.5f);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(fs->sample_source != NULL);
      struct hk_shader *v1 = hk_fs_variant(fs, 1);
      CHECK(v1->info.fs.needs_first_fan_variant);
      CHECK(v1->first_fan_variant == NULL);
      CHECK(v1->first_fan_source != NULL);

      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_fs_build_sample_variant(ctx.dev, fs, 4) == VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      struct hk_shader *v4 = hk_fs_variant(fs, 4);
      CHECK(v4->info.fs.needs_first_fan_variant);
      CHECK(v4->first_fan_variant == NULL);
      CHECK(v4->first_fan_source != NULL);

      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_fs_build_first_fan_variant(ctx.dev, v1) == VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(v1->first_fan_variant != NULL);
      CHECK(v4->first_fan_variant == NULL);

      p_atomic_set(&fs_compiles, 0);
      CHECK(hk_fs_build_first_fan_variant(ctx.dev, v4) == VK_SUCCESS);
      CHECK(p_atomic_read(&fs_compiles) == 1);
      CHECK(v4->first_fan_variant != NULL);

      hk_api_shader_destroy(&ctx.dev->vk, &fs->vk, &ctx.dev->vk.alloc);
   }

   teardown_device();
   return 0;
}
