/*
 * Copyright © 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that VK_EXT_shader_module_identifier lookups (stage->module ==
 * VK_NULL_HANDLE with VkPipelineShaderStageModuleIdentifierCreateInfoEXT)
 * recover the exact same SPIR-V pipeline state hash hints as VkShaderModule
 * and inline VkShaderModuleCreateInfo pipelines for both graphics and compute,
 * without introducing false cache hits across state, layout, specialization,
 * subgroup size, robustness, or tampered/short identifiers.
 */
#undef NDEBUG

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_graphics_state.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_shader.h"
#include "vk_shader_module.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/GLSL.std.450.h"
#include "compiler/spirv/spirv.h"
#include "util/blob.h"
#include "util/mesa-blake3.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPV_OP(op, count) (((uint32_t)(count) << SpvWordCountShift) | (uint32_t)(op))

/* Minimal valid SPIR-V 1.5 vertex shader without image or ray-query types. */
static const uint32_t spv_vs_plain[] = {
   SpvMagicNumber, 0x00010500u, 0, 10, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 5), SpvExecutionModelVertex, 4, 0x6e69616du, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader writing float vec4 to location 0, without discard,
 * FragDepth, signed-zero preserve, image types, or ray-query types. */
static const uint32_t spv_fs_plain[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 6), SpvExecutionModelFragment, 4, 0x6e69616du, 0, 9,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpDecorate, 4), 9, SpvDecorationLocation, 0,
   SPV_OP(SpvOpDecorate, 4), 12, SpvDecorationSpecId, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeVector, 4), 7, 6, 4,
   SPV_OP(SpvOpTypePointer, 4), 8, SpvStorageClassOutput, 7,
   SPV_OP(SpvOpVariable, 4), 8, 9, SpvStorageClassOutput,
   SPV_OP(SpvOpConstant, 4), 6, 10, 0x3f800000u,
   SPV_OP(SpvOpConstantComposite, 7), 7, 11, 10, 10, 10, 10,
   SPV_OP(SpvOpSpecConstant, 4), 6, 12, 0x3f800000u,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpStore, 3), 9, 11,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader that discards and requests SignedZeroInfNanPreserve while
 * writing float vec4 to location 0 (no FragDepth). */
static const uint32_t spv_fs_discard_sz_loc0[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpCapability, 2), SpvCapabilitySignedZeroInfNanPreserve,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 6), SpvExecutionModelFragment, 4, 0x6e69616du, 0, 9,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpExecutionMode, 4), 4, SpvExecutionModeSignedZeroInfNanPreserve, 32,
   SPV_OP(SpvOpDecorate, 4), 9, SpvDecorationLocation, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeVector, 4), 7, 6, 4,
   SPV_OP(SpvOpTypePointer, 4), 8, SpvStorageClassOutput, 7,
   SPV_OP(SpvOpVariable, 4), 8, 9, SpvStorageClassOutput,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpKill, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader calling GLSL.std.450 Atan2 (must clear
 * FS_NO_SIGNED_ZERO_PRESERVE_BIT because nir_atan2 sets
 * nir_fp_preserve_signed_zero). */
static const uint32_t spv_fs_atan2[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpExtInstImport, 6), 1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 6), SpvExecutionModelFragment, 4, 0x6e69616du, 0, 9,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpDecorate, 4), 9, SpvDecorationLocation, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeVector, 4), 7, 6, 4,
   SPV_OP(SpvOpTypePointer, 4), 8, SpvStorageClassOutput, 7,
   SPV_OP(SpvOpVariable, 4), 8, 9, SpvStorageClassOutput,
   SPV_OP(SpvOpConstant, 4), 6, 10, 0x3f800000u,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpExtInst, 7), 6, 11, 1, GLSLstd450Atan2, 10, 10,
   SPV_OP(SpvOpCompositeConstruct, 7), 7, 12, 11, 11, 11, 11,
   SPV_OP(SpvOpStore, 3), 9, 12,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader calling GLSL.std.450 Sin (keeps FS_NO_SIGNED_ZERO_PRESERVE_BIT). */
static const uint32_t spv_fs_sin[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpExtInstImport, 6), 1, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 6), SpvExecutionModelFragment, 4, 0x6e69616du, 0, 9,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpDecorate, 4), 9, SpvDecorationLocation, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeVector, 4), 7, 6, 4,
   SPV_OP(SpvOpTypePointer, 4), 8, SpvStorageClassOutput, 7,
   SPV_OP(SpvOpVariable, 4), 8, 9, SpvStorageClassOutput,
   SPV_OP(SpvOpConstant, 4), 6, 10, 0x3f800000u,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpExtInst, 6), 6, 11, 1, GLSLstd450Sin, 10,
   SPV_OP(SpvOpCompositeConstruct, 7), 7, 12, 11, 11, 11, 11,
   SPV_OP(SpvOpStore, 3), 9, 12,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader invoking opcode 25 on a non-GLSL.std.450 import (must keep
 * FS_NO_SIGNED_ZERO_PRESERVE_BIT). */
static const uint32_t spv_fs_other_ext25[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpExtInstImport, 5), 1, 0x6568744fu, 0x74786572u, 0u,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 6), SpvExecutionModelFragment, 4, 0x6e69616du, 0, 9,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpDecorate, 4), 9, SpvDecorationLocation, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeVector, 4), 7, 6, 4,
   SPV_OP(SpvOpTypePointer, 4), 8, SpvStorageClassOutput, 7,
   SPV_OP(SpvOpVariable, 4), 8, 9, SpvStorageClassOutput,
   SPV_OP(SpvOpConstant, 4), 6, 10, 0x3f800000u,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpExtInst, 7), 6, 11, 1, GLSLstd450Atan2, 10, 10,
   SPV_OP(SpvOpCompositeConstruct, 7), 7, 12, 11, 11, 11, 11,
   SPV_OP(SpvOpStore, 3), 9, 12,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Fragment shader declaring an OpTypeImage to exercise partition hint
 * intersection with spv_vs_plain. */
static const uint32_t spv_fs_image[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 5), SpvExecutionModelFragment, 4, 0x6e69616du, 0,
   SPV_OP(SpvOpExecutionMode, 3), 4, SpvExecutionModeOriginUpperLeft,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeImage, 9), 7, 6, SpvDim2D, 0, 0, 0, 1, SpvImageFormatUnknown,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Compute shader without image or ray-query types, with a SpecConstant. */
static const uint32_t spv_cs_plain[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 5), SpvExecutionModelGLCompute, 4, 0x6e69616du, 0,
   SPV_OP(SpvOpExecutionMode, 6), 4, SpvExecutionModeLocalSize, 1, 1, 1,
   SPV_OP(SpvOpDecorate, 4), 7, SpvDecorationSpecId, 0,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeInt, 4), 6, 32, 0,
   SPV_OP(SpvOpSpecConstant, 4), 6, 7, 0,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Compute shader declaring OpTypeImage (NO_IMAGE clear, NO_RAY_QUERY set). */
static const uint32_t spv_cs_image[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 5), SpvExecutionModelGLCompute, 4, 0x6e69616du, 0,
   SPV_OP(SpvOpExecutionMode, 6), 4, SpvExecutionModeLocalSize, 1, 1, 1,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeFloat, 3), 6, 32,
   SPV_OP(SpvOpTypeImage, 9), 7, 6, SpvDim2D, 0, 0, 0, 1, SpvImageFormatUnknown,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

/* Compute shader declaring OpTypeRayQueryKHR (NO_RAY_QUERY clear, NO_IMAGE set). */
static const uint32_t spv_cs_rayquery[] = {
   SpvMagicNumber, 0x00010500u, 0, 16, 0,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityShader,
   SPV_OP(SpvOpCapability, 2), SpvCapabilityRayQueryKHR,
   SPV_OP(SpvOpExtension, 6),
      0x5f565053u, 0x5f52484bu, 0x5f796172u, 0x72657571u, 0x00000079u,
   SPV_OP(SpvOpMemoryModel, 3), SpvAddressingModelLogical, SpvMemoryModelGLSL450,
   SPV_OP(SpvOpEntryPoint, 5), SpvExecutionModelGLCompute, 4, 0x6e69616du, 0,
   SPV_OP(SpvOpExecutionMode, 6), 4, SpvExecutionModeLocalSize, 1, 1, 1,
   SPV_OP(SpvOpTypeVoid, 2), 2,
   SPV_OP(SpvOpTypeFunction, 3), 3, 2,
   SPV_OP(SpvOpTypeRayQueryKHR, 2), 6,
   SPV_OP(SpvOpFunction, 5), 2, 4, SpvFunctionControlMaskNone, 3,
   SPV_OP(SpvOpLabel, 2), 5,
   SPV_OP(SpvOpReturn, 1),
   SPV_OP(SpvOpFunctionEnd, 1),
};

struct test_shader {
   struct vk_shader vk;
   uint32_t magic;
};

static nir_shader_compiler_options nir_options;
static int compiles;
static uint32_t last_hash_hints;
static struct vk_physical_device pdev;
static struct vk_device dev;
static VkDevice dev_h;

static void
test_shader_destroy(struct vk_device *device, struct vk_shader *shader,
                    const VkAllocationCallbacks *alloc)
{
   vk_shader_free(device, alloc, shader);
}

static bool
test_shader_serialize(struct vk_device *device, const struct vk_shader *shader,
                      struct blob *blob)
{
   const struct test_shader *s = container_of(shader, struct test_shader, vk);
   blob_write_uint32(blob, shader->stage);
   blob_write_uint32(blob, s->magic);
   return !blob->out_of_memory;
}

static const struct vk_shader_ops test_shader_ops = {
   .destroy = test_shader_destroy,
   .serialize = test_shader_serialize,
};

static const nir_shader_compiler_options *
get_nir_options(struct vk_physical_device *phys, mesa_shader_stage stage,
                const struct vk_pipeline_robustness_state *rs)
{
   return &nir_options;
}

static struct spirv_to_nir_options
get_spirv_options(struct vk_physical_device *phys, mesa_shader_stage stage,
                  const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options) { 0 };
}

/* Realistic driver state hasher exercising all type and fragment hash hints. */
static void
hash_state_with_hints(struct vk_physical_device *phys,
                      const struct vk_graphics_pipeline_state *state,
                      const struct vk_features *features,
                      VkShaderStageFlags stages, uint32_t hints,
                      blake3_hash blake3_out)
{
   last_hash_hints = hints;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &stages, sizeof(stages));

   uint32_t effective_features = 0;
   if (features->rayQuery && !(hints & VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT))
      effective_features |= BITFIELD_BIT(0);
   if ((features->customBorderColors ||
        features->descriptorBindingSampledImageUpdateAfterBind ||
        features->descriptorBindingStorageImageUpdateAfterBind) &&
       !(hints & VK_SHADER_HASH_STATE_NO_IMAGE_BIT))
      effective_features |= BITFIELD_BIT(1);
   _mesa_blake3_update(&ctx, &effective_features, sizeof(effective_features));

   if (state != NULL) {
      bool dyn_cull = BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_CULL_MODE);
      VkCullModeFlags cull = dyn_cull ? 0 : (state->rs ? state->rs->cull_mode : 0);
      _mesa_blake3_update(&ctx, &dyn_cull, sizeof(dyn_cull));
      _mesa_blake3_update(&ctx, &cull, sizeof(cull));

      if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
         bool depth_test = state->ds ? state->ds->depth.test_enable : false;
         bool a2c = state->ms ? state->ms->alpha_to_coverage_enable : false;
         if (hints & VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT) {
            depth_test = false;
            a2c = false;
         }
         _mesa_blake3_update(&ctx, &depth_test, sizeof(depth_test));
         _mesa_blake3_update(&ctx, &a2c, sizeof(a2c));

         VkFormat depth_fmt = state->rp ? state->rp->depth_attachment_format
                                        : VK_FORMAT_UNDEFINED;
         VkFormat color_fmts[8] = { 0 };
         uint32_t color_count = state->rp ? state->rp->color_attachment_count : 0;
         if (color_count > 8)
            color_count = 8;
         for (uint32_t i = 0; i < color_count; i++)
            color_fmts[i] = state->rp->color_attachment_formats[i];

         if (hints & VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT) {
            depth_fmt = VK_FORMAT_UNDEFINED;
            memset(color_fmts, 0, sizeof(color_fmts));
         } else {
            if (hints & VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT)
               depth_fmt = VK_FORMAT_UNDEFINED;
            const uint8_t no_locs =
               (uint8_t)((hints & VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_MASK) >>
                         VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT);
            for (uint32_t i = 0; i < 8; i++) {
               if (no_locs & BITFIELD_BIT(i))
                  color_fmts[i] = VK_FORMAT_UNDEFINED;
            }
         }
         _mesa_blake3_update(&ctx, &depth_fmt, sizeof(depth_fmt));
         _mesa_blake3_update(&ctx, color_fmts, sizeof(color_fmts));
      }
   }

   _mesa_blake3_final(&ctx, blake3_out);
}

static void
hash_state(struct vk_physical_device *phys,
           const struct vk_graphics_pipeline_state *state,
           const struct vk_features *features,
           VkShaderStageFlags stages, blake3_hash blake3_out)
{
   hash_state_with_hints(phys, state, features, stages, 0, blake3_out);
}

static struct vk_shader *
create_test_shader(struct vk_device *device, mesa_shader_stage stage,
                   uint32_t magic, const VkAllocationCallbacks *alloc)
{
   struct test_shader *s =
      vk_shader_zalloc(device, &test_shader_ops, stage, alloc, sizeof(*s));
   assert(s != NULL);
   s->magic = magic;
   return &s->vk;
}

static VkResult
deserialize(struct vk_device *device, struct blob_reader *blob, uint32_t version,
            const VkAllocationCallbacks *alloc, struct vk_shader **out)
{
   const uint32_t stage = blob_read_uint32(blob);
   const uint32_t magic = blob_read_uint32(blob);
   assert(!blob->overrun);
   *out = create_test_shader(device, (mesa_shader_stage)stage, magic, alloc);
   return VK_SUCCESS;
}

static VkResult
compile(struct vk_device *device, uint32_t shader_count,
        struct vk_shader_compile_info *infos,
        const struct vk_graphics_pipeline_state *state,
        const struct vk_features *enabled_features,
        const VkAllocationCallbacks *alloc, struct vk_shader **shaders_out)
{
   compiles++;
   for (uint32_t i = 0; i < shader_count; i++) {
      shaders_out[i] = create_test_shader(device, infos[i].stage,
                                          0x51a00000u | infos[i].stage, alloc);
      ralloc_free(infos[i].nir);
   }
   return VK_SUCCESS;
}

static const struct vk_device_shader_ops test_device_shader_ops = {
   .get_nir_options = get_nir_options,
   .get_spirv_options = get_spirv_options,
   .hash_state = hash_state,
   .hash_state_with_hints = hash_state_with_hints,
   .compile = compile,
   .deserialize = deserialize,
};

static void
get_physical_device_properties(VkPhysicalDevice phys,
                               VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
   memset(props->pipelineCacheUUID, 0x5a, VK_UUID_SIZE);
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule mod = VK_NULL_HANDLE;
   VkResult res = vk_common_CreateShaderModule(dev_h, &ci, NULL, &mod);
   assert(res == VK_SUCCESS && mod != VK_NULL_HANDLE);
   return mod;
}

static VkPipelineCache
create_cache(const void *initial_data, size_t initial_size)
{
   const VkPipelineCacheCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = initial_size,
      .pInitialData = initial_data,
   };
   VkPipelineCache cache = VK_NULL_HANDLE;
   VkResult res = vk_common_CreatePipelineCache(dev_h, &ci, NULL, &cache);
   assert(res == VK_SUCCESS && cache != VK_NULL_HANDLE);
   return cache;
}

static VkPipelineLayout
create_layout(uint32_t push_size, VkShaderStageFlags push_stages)
{
   const VkPushConstantRange range = {
      .stageFlags = push_stages,
      .offset = 0,
      .size = push_size,
   };
   const VkPipelineLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = push_size ? 1 : 0,
      .pPushConstantRanges = push_size ? &range : NULL,
   };
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkResult res = vk_common_CreatePipelineLayout(dev_h, &ci, NULL, &layout);
   assert(res == VK_SUCCESS && layout != VK_NULL_HANDLE);
   return layout;
}

struct gfx_opts {
   VkPipelineCreateFlags flags;
   VkPipelineLayout layout;
   VkCullModeFlags cull_mode;
   bool dynamic_cull;
   bool depth_test;
   VkFormat depth_format;
   VkFormat color_formats[2];
   const VkSpecializationInfo *fs_spec;
   uint32_t fs_req_subgroup;
   const VkPipelineRobustnessCreateInfoEXT *robustness;
};

static VkResult
create_gfx_pipeline(VkPipelineCache cache,
                    const VkPipelineShaderStageCreateInfo *vs_stage,
                    const VkPipelineShaderStageCreateInfo *fs_stage_in,
                    const struct gfx_opts *opts,
                    VkPipelineCreationFeedback *feedback_out,
                    VkPipeline *pipeline_out)
{
   VkPipelineShaderStageCreateInfo stages[2] = { *vs_stage, *fs_stage_in };
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      .pNext = (void *)stages[1].pNext,
      .requiredSubgroupSize = opts->fs_req_subgroup,
   };
   if (opts->fs_req_subgroup)
      stages[1].pNext = &rss;
   if (opts->fs_spec)
      stages[1].pSpecializationInfo = opts->fs_spec;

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
      .cullMode = opts->cull_mode,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = opts->depth_test,
   };
   const VkPipelineColorBlendAttachmentState att[2] = { { 0 }, { 0 } };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = att,
   };
   const VkDynamicState dyn_states[3] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_CULL_MODE,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = opts->dynamic_cull ? 3 : 2,
      .pDynamicStates = dyn_states,
   };
   VkPipelineCreationFeedback local_fb = { 0 };
   VkPipelineCreationFeedback stage_fb[2] = { { 0 }, { 0 } };
   VkPipelineCreationFeedbackCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pNext = opts->robustness,
      .pPipelineCreationFeedback = feedback_out ? feedback_out : &local_fb,
      .pipelineStageCreationFeedbackCount = 2,
      .pPipelineStageCreationFeedbacks = stage_fb,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &fb_info,
      .colorAttachmentCount = 2,
      .pColorAttachmentFormats = opts->color_formats,
      .depthAttachmentFormat = opts->depth_format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .flags = opts->flags,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = opts->layout,
   };

   return vk_common_CreateGraphicsPipelines(dev_h, cache, 1, &info, NULL,
                                            pipeline_out);
}

static VkPipelineBinaryKeyKHR
get_gfx_pipeline_key(const VkPipelineShaderStageCreateInfo *vs_stage,
                     const VkPipelineShaderStageCreateInfo *fs_stage,
                     const struct gfx_opts *opts)
{
   const VkPipelineShaderStageCreateInfo stages[2] = { *vs_stage, *fs_stage };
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
      .cullMode = opts->cull_mode,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = opts->depth_test,
   };
   const VkPipelineColorBlendAttachmentState att[2] = { { 0 }, { 0 } };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = att,
   };
   const VkDynamicState dyn_states[2] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 2,
      .pColorAttachmentFormats = opts->color_formats,
      .depthAttachmentFormat = opts->depth_format,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = opts->layout,
   };
   const VkPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
      .pNext = &gpci,
   };
   VkPipelineBinaryKeyKHR key = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
   };
   VkResult res = vk_common_GetPipelineKeyKHR(dev_h, &pci, &key);
   assert(res == VK_SUCCESS && key.keySize == sizeof(blake3_hash));
   return key;
}

static void
test_identifier_encoding(void)
{
   assert(strcmp((const char *)vk_shaderModuleIdentifierAlgorithmUUID,
                 "MESA-BLAKE3-H2") == 0);

   const struct {
      const uint32_t *code;
      size_t size;
      uint32_t expected_hints;
   } cases[] = {
      {
         spv_vs_plain, sizeof(spv_vs_plain),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT,
      },
      {
         spv_fs_plain, sizeof(spv_fs_plain),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) <<
          VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT),
      },
      {
         spv_fs_discard_sz_loc0, sizeof(spv_fs_discard_sz_loc0),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) <<
          VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT),
      },
      {
         spv_fs_atan2, sizeof(spv_fs_atan2),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) <<
          VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT),
      },
      {
         spv_fs_sin, sizeof(spv_fs_sin),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) <<
          VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT),
      },
      {
         spv_fs_other_ext25, sizeof(spv_fs_other_ext25),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) <<
          VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT),
      },
      {
         spv_fs_image, sizeof(spv_fs_image),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT |
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT |
         VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_MASK,
      },
      {
         spv_cs_plain, sizeof(spv_cs_plain),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT,
      },
      {
         spv_cs_image, sizeof(spv_cs_image),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT,
      },
      {
         spv_cs_rayquery, sizeof(spv_cs_rayquery),
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT,
      },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      VkShaderModule mod = create_module(cases[i].code, cases[i].size);
      VkShaderModuleIdentifierEXT id_mod = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
      };
      vk_common_GetShaderModuleIdentifierEXT(dev_h, mod, &id_mod);

      const VkShaderModuleCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = cases[i].size,
         .pCode = cases[i].code,
      };
      VkShaderModuleIdentifierEXT id_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
      };
      vk_common_GetShaderModuleCreateInfoIdentifierEXT(dev_h, &ci, &id_ci);

      assert(id_mod.identifierSize == sizeof(blake3_hash));
      assert(id_ci.identifierSize == sizeof(blake3_hash));
      assert(memcmp(id_mod.identifier, id_ci.identifier,
                    sizeof(blake3_hash)) == 0);
      assert(vk_shader_module_hash_decode_hints(id_mod.identifier,
                                                id_mod.identifierSize) ==
             cases[i].expected_hints);

      vk_common_DestroyShaderModule(dev_h, mod, NULL);
   }

   /* Short and NULL identifiers decode to zero hints conservatively. */
   const uint8_t short_id[16] = { 0xff };
   assert(vk_shader_module_hash_decode_hints(NULL, 0) == 0);
   assert(vk_shader_module_hash_decode_hints(short_id, sizeof(short_id)) == 0);
   assert(vk_shader_module_hash_decode_hints(short_id, 0) == 0);
}

static void
test_graphics_identifier_cache(void)
{
   VkPipelineCache cache = create_cache(NULL, 0);
   VkPipelineLayout layout_a = create_layout(16, VK_SHADER_STAGE_FRAGMENT_BIT);
   VkPipelineLayout layout_b = create_layout(32, VK_SHADER_STAGE_FRAGMENT_BIT);

   VkShaderModule vs_mod = create_module(spv_vs_plain, sizeof(spv_vs_plain));
   VkShaderModule fs_mod = create_module(spv_fs_plain, sizeof(spv_fs_plain));
   VkShaderModule fs_sz_mod =
      create_module(spv_fs_discard_sz_loc0, sizeof(spv_fs_discard_sz_loc0));
   VkShaderModule fs_img_mod = create_module(spv_fs_image, sizeof(spv_fs_image));

   VkShaderModuleIdentifierEXT vs_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };
   VkShaderModuleIdentifierEXT fs_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };
   VkShaderModuleIdentifierEXT fs_ci_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };
   VkShaderModuleIdentifierEXT fs_sz_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };
   VkShaderModuleIdentifierEXT fs_img_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };
   vk_common_GetShaderModuleIdentifierEXT(dev_h, vs_mod, &vs_id);
   vk_common_GetShaderModuleIdentifierEXT(dev_h, fs_mod, &fs_id);
   const VkShaderModuleCreateInfo fs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_fs_plain),
      .pCode = spv_fs_plain,
   };
   vk_common_GetShaderModuleCreateInfoIdentifierEXT(dev_h, &fs_ci, &fs_ci_id);
   vk_common_GetShaderModuleIdentifierEXT(dev_h, fs_sz_mod, &fs_sz_id);
   vk_common_GetShaderModuleIdentifierEXT(dev_h, fs_img_mod, &fs_img_id);

   const VkPipelineShaderStageCreateInfo vs_mod_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .module = vs_mod,
      .pName = "main",
   };
   const VkPipelineShaderStageCreateInfo fs_mod_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = fs_mod,
      .pName = "main",
   };
   const VkPipelineShaderStageCreateInfo fs_inline_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_ci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };

   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT vs_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = vs_id.identifierSize,
      .pIdentifier = vs_id.identifier,
   };
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT fs_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = fs_ci_id.identifierSize,
      .pIdentifier = fs_ci_id.identifier,
   };
   const VkPipelineShaderStageCreateInfo vs_id_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &vs_id_ci,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .pName = "main",
   };
   const VkPipelineShaderStageCreateInfo fs_id_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_id_ci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };

   const struct gfx_opts base = {
      .layout = layout_a,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .depth_test = false,
      .depth_format = VK_FORMAT_D32_SFLOAT,
      .color_formats = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT },
   };

   /* vkGetPipelineKeyKHR must agree across module, inline, and identifier. */
   VkPipelineBinaryKeyKHR k_mod =
      get_gfx_pipeline_key(&vs_mod_stage, &fs_mod_stage, &base);
   VkPipelineBinaryKeyKHR k_inline =
      get_gfx_pipeline_key(&vs_mod_stage, &fs_inline_stage, &base);
   VkPipelineBinaryKeyKHR k_id =
      get_gfx_pipeline_key(&vs_id_stage, &fs_id_stage, &base);
   assert(memcmp(k_mod.key, k_inline.key, sizeof(blake3_hash)) == 0);
   assert(memcmp(k_mod.key, k_id.key, sizeof(blake3_hash)) == 0);

   /* 1. Compile graphics pipeline with VkShaderModule. */
   compiles = 0;
   VkPipeline p = VK_NULL_HANDLE;
   VkPipelineCreationFeedback fb = { 0 };
   assert(create_gfx_pipeline(cache, &vs_mod_stage, &fs_mod_stage, &base,
                              &fb, &p) == VK_SUCCESS);
   assert(compiles == 1);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* 2. Identifier lookup with FAIL_ON_PIPELINE_COMPILE_REQUIRED hits cache. */
   struct gfx_opts id_opts = base;
   id_opts.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   memset(&fb, 0, sizeof(fb));
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &id_opts,
                              &fb, &p) == VK_SUCCESS);
   assert(compiles == 1);
   assert(fb.flags &
          VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* 3. Varying masked-out depth/format state still hits via identifier. */
   struct gfx_opts masked_opts = id_opts;
   masked_opts.depth_test = true;
   masked_opts.depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
   masked_opts.color_formats[0] = VK_FORMAT_B8G8R8A8_SRGB;
   masked_opts.color_formats[1] = VK_FORMAT_R32G32B32A32_SFLOAT;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &masked_opts,
                              &fb, &p) == VK_SUCCESS);
   assert(compiles == 1);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* 4. Unmasked state differences MUST miss via identifier lookup. */
   struct gfx_opts diff_cull = id_opts;
   diff_cull.cull_mode = VK_CULL_MODE_FRONT_BIT;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_cull,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   struct gfx_opts diff_dyn = id_opts;
   diff_dyn.dynamic_cull = true;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_dyn,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   struct gfx_opts diff_layout = id_opts;
   diff_layout.layout = layout_b;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_layout,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   const float spec_val = 2.0f;
   const VkSpecializationMapEntry spec_entry = {
      .constantID = 0, .offset = 0, .size = sizeof(spec_val),
   };
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1, .pMapEntries = &spec_entry,
      .dataSize = sizeof(spec_val), .pData = &spec_val,
   };
   struct gfx_opts diff_spec = id_opts;
   diff_spec.fs_spec = &spec;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_spec,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   struct gfx_opts diff_subg = id_opts;
   diff_subg.fs_req_subgroup = 16;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_subg,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   const VkPipelineRobustnessCreateInfoEXT robust_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT,
      .storageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
   };
   struct gfx_opts diff_robust = id_opts;
   diff_robust.robustness = &robust_ci;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_id_stage, &diff_robust,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);
   assert(compiles == 1);

   /* 5. Discarding + SignedZeroInfNanPreserve FS: respects unmasked depth test
    * and location 0 format while masking unused depth format and location 1. */
   const VkPipelineShaderStageCreateInfo fs_sz_mod_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = fs_sz_mod,
      .pName = "main",
   };
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT fs_sz_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = fs_sz_id.identifierSize,
      .pIdentifier = fs_sz_id.identifier,
   };
   const VkPipelineShaderStageCreateInfo fs_sz_id_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_sz_id_ci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   assert(create_gfx_pipeline(cache, &vs_mod_stage, &fs_sz_mod_stage, &base,
                              NULL, &p) == VK_SUCCESS);
   assert(compiles == 2);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* Same state hits via identifier. */
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_sz_id_stage, &id_opts,
                              NULL, &p) == VK_SUCCESS);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* Unused depth format and unwritten color location 1 still hit. */
   struct gfx_opts sz_masked = id_opts;
   sz_masked.depth_format = VK_FORMAT_D16_UNORM;
   sz_masked.color_formats[1] = VK_FORMAT_R32_SFLOAT;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_sz_id_stage, &sz_masked,
                              NULL, &p) == VK_SUCCESS);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* Active depth test (FS discards) and written loc 0 format (FS preserves SZ)
    * MUST miss. */
   struct gfx_opts sz_diff_depth = id_opts;
   sz_diff_depth.depth_test = true;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_sz_id_stage,
                              &sz_diff_depth, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   struct gfx_opts sz_diff_loc0 = id_opts;
   sz_diff_loc0.color_formats[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_sz_id_stage,
                              &sz_diff_loc0, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* 6. Partition hint intersection: plain VS + image FS clears NO_IMAGE. */
   const VkPipelineShaderStageCreateInfo fs_img_mod_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = fs_img_mod,
      .pName = "main",
   };
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT fs_img_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = fs_img_id.identifierSize,
      .pIdentifier = fs_img_id.identifier,
   };
   const VkPipelineShaderStageCreateInfo fs_img_id_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &fs_img_id_ci,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   assert(create_gfx_pipeline(cache, &vs_mod_stage, &fs_img_mod_stage, &base,
                              NULL, &p) == VK_SUCCESS);
   assert(compiles == 3);
   assert(!(last_hash_hints & VK_SHADER_HASH_STATE_NO_IMAGE_BIT));
   assert(last_hash_hints & VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   assert(create_gfx_pipeline(cache, &vs_id_stage, &fs_img_id_stage, &id_opts,
                              NULL, &p) == VK_SUCCESS);
   assert(compiles == 3);
   assert(!(last_hash_hints & VK_SHADER_HASH_STATE_NO_IMAGE_BIT));
   vk_common_DestroyPipeline(dev_h, p, NULL);

   /* 7. Tampered hint bits and short/null identifiers MUST miss. */
   uint8_t tampered[sizeof(blake3_hash)];
   memcpy(tampered, fs_id.identifier, sizeof(tampered));
   tampered[VK_SHADER_MODULE_HASH_HINTS_OFFSET] ^=
      (uint8_t)VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT;
   VkPipelineShaderStageModuleIdentifierCreateInfoEXT bad_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = sizeof(tampered),
      .pIdentifier = tampered,
   };
   VkPipelineShaderStageCreateInfo bad_fs_stage = fs_id_stage;
   bad_fs_stage.pNext = &bad_id_ci;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &bad_fs_stage, &id_opts,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   /* Flipping reserved upper hint bits MUST also miss. */
   memcpy(tampered, fs_id.identifier, sizeof(tampered));
   tampered[VK_SHADER_MODULE_HASH_HINTS_OFFSET + 3] ^= 0x80u;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &bad_fs_stage, &id_opts,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   /* Short and zero-length identifiers MUST miss safely. */
   bad_id_ci.identifierSize = 1;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &bad_fs_stage, &id_opts,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);
   bad_id_ci.identifierSize = 28;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &bad_fs_stage, &id_opts,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);
   bad_id_ci.identifierSize = 0;
   bad_id_ci.pIdentifier = NULL;
   assert(create_gfx_pipeline(cache, &vs_id_stage, &bad_fs_stage, &id_opts,
                              NULL, &p) == VK_PIPELINE_COMPILE_REQUIRED);

   /* 8. Serialized VkPipelineCache reload without mem_cache still hits. */
   size_t blob_size = 0;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &blob_size, NULL) ==
          VK_SUCCESS && blob_size > 0);
   void *blob_data = malloc(blob_size);
   assert(blob_data != NULL);
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &blob_size, blob_data) ==
          VK_SUCCESS);

   struct vk_pipeline_cache *saved_mem = dev.mem_cache;
   dev.mem_cache = NULL;
   VkPipelineCache reloaded = create_cache(blob_data, blob_size);
   free(blob_data);

   memset(&fb, 0, sizeof(fb));
   assert(create_gfx_pipeline(reloaded, &vs_id_stage, &fs_id_stage, &id_opts,
                              &fb, &p) == VK_SUCCESS);
   assert(compiles == 3);
   assert(fb.flags &
          VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
   vk_common_DestroyPipeline(dev_h, p, NULL);

   vk_common_DestroyPipelineCache(dev_h, reloaded, NULL);
   dev.mem_cache = saved_mem;

   vk_common_DestroyShaderModule(dev_h, vs_mod, NULL);
   vk_common_DestroyShaderModule(dev_h, fs_mod, NULL);
   vk_common_DestroyShaderModule(dev_h, fs_sz_mod, NULL);
   vk_common_DestroyShaderModule(dev_h, fs_img_mod, NULL);
   vk_common_DestroyPipelineLayout(dev_h, layout_a, NULL);
   vk_common_DestroyPipelineLayout(dev_h, layout_b, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
}

static void
test_compute_identifier_cache(void)
{
   VkPipelineCache cache = create_cache(NULL, 0);
   VkPipelineLayout layout_a = create_layout(16, VK_SHADER_STAGE_COMPUTE_BIT);
   VkPipelineLayout layout_b = create_layout(32, VK_SHADER_STAGE_COMPUTE_BIT);

   const struct {
      const uint32_t *code;
      size_t size;
      uint32_t expected_hints;
   } cs_cases[] = {
      {
         spv_cs_plain, sizeof(spv_cs_plain),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT |
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT,
      },
      {
         spv_cs_image, sizeof(spv_cs_image),
         VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT,
      },
      {
         spv_cs_rayquery, sizeof(spv_cs_rayquery),
         VK_SHADER_HASH_STATE_NO_IMAGE_BIT,
      },
   };

   compiles = 0;
   VkShaderModuleIdentifierEXT plain_id = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cs_cases); i++) {
      VkShaderModule mod = create_module(cs_cases[i].code, cs_cases[i].size);
      VkShaderModuleIdentifierEXT id = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
      };
      vk_common_GetShaderModuleIdentifierEXT(dev_h, mod, &id);
      if (i == 0)
         plain_id = id;

      const VkShaderModuleCreateInfo inline_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = cs_cases[i].size,
         .pCode = cs_cases[i].code,
      };
      const VkPipelineShaderStageModuleIdentifierCreateInfoEXT id_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
         .identifierSize = id.identifierSize,
         .pIdentifier = id.identifier,
      };

      VkComputePipelineCreateInfo ci_mod = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
         },
         .layout = layout_a,
      };
      VkComputePipelineCreateInfo ci_inline = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &inline_ci,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
         .layout = layout_a,
      };
      VkPipelineCreationFeedback fb = { 0 };
      VkPipelineCreationFeedback stage_fb = { 0 };
      VkPipelineCreationFeedbackCreateInfo fb_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
         .pPipelineCreationFeedback = &fb,
         .pipelineStageCreationFeedbackCount = 1,
         .pPipelineStageCreationFeedbacks = &stage_fb,
      };
      VkComputePipelineCreateInfo ci_id = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .pNext = &fb_info,
         .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &id_ci,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
         .layout = layout_a,
      };

      /* vkGetPipelineKeyKHR matches across module, inline, and identifier. */
      VkPipelineBinaryKeyKHR k_mod = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      };
      VkPipelineBinaryKeyKHR k_inline = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      };
      VkPipelineBinaryKeyKHR k_id = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      };
      const VkPipelineCreateInfoKHR p_mod = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
         .pNext = &ci_mod,
      };
      const VkPipelineCreateInfoKHR p_inline = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
         .pNext = &ci_inline,
      };
      const VkPipelineCreateInfoKHR p_id = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
         .pNext = &ci_id,
      };
      assert(vk_common_GetPipelineKeyKHR(dev_h, &p_mod, &k_mod) == VK_SUCCESS);
      assert(vk_common_GetPipelineKeyKHR(dev_h, &p_inline, &k_inline) == VK_SUCCESS);
      assert(vk_common_GetPipelineKeyKHR(dev_h, &p_id, &k_id) == VK_SUCCESS);
      assert(memcmp(k_mod.key, k_inline.key, sizeof(blake3_hash)) == 0);
      assert(memcmp(k_mod.key, k_id.key, sizeof(blake3_hash)) == 0);

      VkPipeline p = VK_NULL_HANDLE;
      assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &ci_mod, NULL,
                                              &p) == VK_SUCCESS);
      assert(compiles == (int)(i + 1));
      assert(last_hash_hints == cs_cases[i].expected_hints);
      vk_common_DestroyPipeline(dev_h, p, NULL);

      assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &ci_id, NULL,
                                              &p) == VK_SUCCESS);
      assert(compiles == (int)(i + 1));
      assert(last_hash_hints == cs_cases[i].expected_hints);
      assert(fb.flags &
             VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
      vk_common_DestroyPipeline(dev_h, p, NULL);

      vk_common_DestroyShaderModule(dev_h, mod, NULL);
   }

   /* Negative tests for compute identifier lookups. */
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT plain_id_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = plain_id.identifierSize,
      .pIdentifier = plain_id.identifier,
   };
   VkComputePipelineCreateInfo base_id = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &plain_id_ci,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = layout_a,
   };
   VkPipeline p = VK_NULL_HANDLE;

   /* Different layout misses. */
   VkComputePipelineCreateInfo diff = base_id;
   diff.layout = layout_b;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Different specialization constant misses. */
   const uint32_t spec_val = 42;
   const VkSpecializationMapEntry spec_entry = {
      .constantID = 0, .offset = 0, .size = sizeof(spec_val),
   };
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1, .pMapEntries = &spec_entry,
      .dataSize = sizeof(spec_val), .pData = &spec_val,
   };
   diff = base_id;
   diff.stage.pSpecializationInfo = &spec;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Different required subgroup size misses. */
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      .pNext = (void *)&plain_id_ci,
      .requiredSubgroupSize = 16,
   };
   diff = base_id;
   diff.stage.pNext = &rss;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Different robustness misses. */
   const VkPipelineRobustnessCreateInfoEXT robust_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT,
      .storageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
   };
   diff = base_id;
   diff.pNext = &robust_ci;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Different dispatch-base flag misses. */
   diff = base_id;
   diff.flags |= VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Tampered hint byte in identifier misses. */
   uint8_t tampered[sizeof(blake3_hash)];
   memcpy(tampered, plain_id.identifier, sizeof(tampered));
   tampered[VK_SHADER_MODULE_HASH_HINTS_OFFSET] ^=
      (uint8_t)VK_SHADER_HASH_STATE_NO_IMAGE_BIT;
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT bad_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = sizeof(tampered),
      .pIdentifier = tampered,
   };
   diff = base_id;
   diff.stage.pNext = &bad_ci;
   assert(vk_common_CreateComputePipelines(dev_h, cache, 1, &diff, NULL, &p) ==
          VK_PIPELINE_COMPILE_REQUIRED);

   /* Serialized VkPipelineCache reload without mem_cache hits compute identifier. */
   size_t blob_size = 0;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &blob_size, NULL) ==
          VK_SUCCESS && blob_size > 0);
   void *blob_data = malloc(blob_size);
   assert(blob_data != NULL);
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &blob_size, blob_data) ==
          VK_SUCCESS);

   struct vk_pipeline_cache *saved_mem = dev.mem_cache;
   dev.mem_cache = NULL;
   VkPipelineCache reloaded = create_cache(blob_data, blob_size);
   free(blob_data);

   assert(vk_common_CreateComputePipelines(dev_h, reloaded, 1, &base_id, NULL,
                                           &p) == VK_SUCCESS);
   assert(compiles == (int)ARRAY_SIZE(cs_cases));
   vk_common_DestroyPipeline(dev_h, p, NULL);

   vk_common_DestroyPipelineCache(dev_h, reloaded, NULL);
   dev.mem_cache = saved_mem;

   vk_common_DestroyPipelineLayout(dev_h, layout_a, NULL);
   vk_common_DestroyPipelineLayout(dev_h, layout_b, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   static struct vk_instance instance;
   vk_object_base_instance_init(&instance, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   instance.app_info.api_version = VK_API_VERSION_1_3;
   list_inithead(&instance.debug_utils.instance_callbacks);
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);

   vk_object_base_instance_init(&instance, &pdev.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.instance = &instance;
   pdev.dispatch_table.GetPhysicalDeviceProperties =
      get_physical_device_properties;
   pdev.properties.subgroupSize = 32;
   pdev.properties.minSubgroupSize = 16;
   pdev.properties.maxSubgroupSize = 64;
   pdev.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   pdev.supported_extensions.KHR_ray_query = true;
   pdev.supported_extensions.KHR_shader_float_controls = true;

   vk_object_base_init(&dev, &dev.base, VK_OBJECT_TYPE_DEVICE);
   dev.alloc = *vk_default_allocator();
   dev.physical = &pdev;
   dev.shader_ops = &test_device_shader_ops;
   dev.enabled_features = (struct vk_features) {
      .rayQuery = true,
      .customBorderColors = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .pipelineRobustness = true,
      .robustBufferAccess = true,
      .robustBufferAccess2 = true,
      .shaderModuleIdentifier = true,
   };
   pdev.supported_features = dev.enabled_features;
   dev_h = vk_device_to_handle(&dev);

   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .weak_ref = true,
   };
   dev.mem_cache = vk_pipeline_cache_create(&dev, &mem_cache_info, NULL);
   assert(dev.mem_cache != NULL);

   test_identifier_encoding();
   test_graphics_identifier_cache();
   test_compute_identifier_cache();

   vk_pipeline_cache_destroy(dev.mem_cache, NULL);
   vk_object_base_finish(&dev.base);
   vk_object_base_finish(&pdev.base);
   vk_object_base_finish(&instance.base);
   glsl_type_singleton_decref();

   printf("vk_pipeline_identifier_cache: ok\n");
   return 0;
}
