/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Compare the inputs used by the pipeline, saved-source and tier-1 caches.
 */
#include "../hk_shader.c"
#include "compiler/spirv/spirv.h"
#include "vk_pipeline.h"
#include "vk_shader_module.h"

#define CHECK(cond) do {                                                       \
   if (!(cond)) {                                                              \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      abort();                                                                 \
   }                                                                           \
} while (0)

static const struct vk_features replay = {
   .customBorderColors = true,
   .descriptorBindingSampledImageUpdateAfterBind = true,
   .descriptorBindingStorageImageUpdateAfterBind = true,
   .rayQuery = true,
   .depthClipControl = true,
   .robustBufferAccess = true,
   .robustBufferAccess2 = true,
   .pipelineRobustness = true,
};

static const uint32_t no_query = VK_SHADER_HASH_STATE_NO_RAY_QUERY_BIT;
static const uint32_t no_image = VK_SHADER_HASH_STATE_NO_IMAGE_BIT;

static void
check_hints(void)
{
   /* Only the declaration prefix is scanned. */
   uint32_t words[] = {
      SpvMagicNumber, 0x10000, 0, 6, 0,
      (2 << 16) | SpvOpTypeVoid, 1,
      (5 << 16) | SpvOpFunction, 1, 2, 0, 3,
   };
   CHECK(vk_spirv_type_hints(words, sizeof(words)) == (no_query | no_image));
   words[5] = (2 << 16) | SpvOpTypeRayQueryKHR;
   CHECK(vk_spirv_type_hints(words, sizeof(words)) == no_image);
   const uint32_t image[] = {
      SpvMagicNumber, 0x10000, 0, 6, 0,
      (9 << 16) | SpvOpTypeImage, 1, 2, SpvDim2D, 0, 0, 0, 1, SpvImageFormatUnknown,
      (5 << 16) | SpvOpFunction, 3, 4, 0, 5,
   };
   CHECK(vk_spirv_type_hints(image, sizeof(image)) == no_query);
   CHECK(!vk_spirv_type_hints(words, sizeof(words) - 4));
   CHECK(!vk_spirv_type_hints(NULL, 0));
   words[5] = 0;
   CHECK(!vk_spirv_type_hints(words, sizeof(words)));

   VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pCode = words, .codeSize = sizeof(words),
   };
   VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main", .pNext = &module,
   };
   words[5] = (2 << 16) | SpvOpTypeVoid;
   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   blake3_hash a, b;
   vk_pipeline_hash_shader_stage(0, &stage, &rs, a);
   rs.vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
   vk_pipeline_hash_shader_stage(0, &stage, &rs, b);
   CHECK(memcmp(a, b, sizeof(a)));

   /* Module hashes embed SPIR-V hints so identifier lookups produce identical
    * stage hashes and decode the exact same type/fragment hints. */
   blake3_hash mod_hash;
   vk_shader_module_hash(&module, mod_hash);
   CHECK((vk_shader_module_hash_decode_hints(mod_hash, sizeof(mod_hash)) &
          VK_SHADER_HASH_STATE_TYPE_HINTS_MASK) == (no_query | no_image));
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT mod_id = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = sizeof(mod_hash),
      .pIdentifier = mod_hash,
   };
   VkPipelineShaderStageCreateInfo id_stage = stage;
   id_stage.pNext = &mod_id;
   vk_pipeline_hash_shader_stage(0, &stage, &vk_robustness_disabled, a);
   vk_pipeline_hash_shader_stage(0, &id_stage, &vk_robustness_disabled, b);
   CHECK(!memcmp(a, b, sizeof(a)));

   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "builtin robustness");
   const VkPipelineShaderStageNirCreateInfoMESA builtin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build.shader,
   };
   stage.pNext = &builtin;
   vk_pipeline_hash_shader_stage(0, &stage, &vk_robustness_disabled, a);
   vk_pipeline_hash_shader_stage(0, &stage, &rs, b);
   CHECK(memcmp(a, b, sizeof(a)));
   ralloc_free(build.shader);
}

static void
check_stages(void)
{
   const struct vk_features app = {0};
   const enum agx_chip chip = AGX_CHIP_G17P;
   struct vk_viewport_state vp = {0};
   struct vk_graphics_pipeline_state state = {.vp = &vp};
   const VkShaderStageFlags vs = VK_SHADER_STAGE_VERTEX_BIT;
   const VkShaderStageFlags fs = VK_SHADER_STAGE_FRAGMENT_BIT;
   const VkShaderStageFlags cs = VK_SHADER_STAGE_COMPUTE_BIT;
   const VkShaderStageFlags gs = VK_SHADER_STAGE_GEOMETRY_BIT;
   const VkShaderStageFlags ms = VK_SHADER_STAGE_MESH_BIT_EXT;
   const VkShaderStageFlags tes = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
   const uint32_t plain = no_query | no_image;

   CHECK(hk_make_feature_key(chip, &replay, &state, vs, no_query) ==
         hk_make_feature_key(chip, &app, &state, vs, no_query));
   CHECK(hk_make_feature_key(chip, &replay, &state, vs | fs, plain) ==
         hk_make_feature_key(chip, &app, &state, vs | fs, plain));
   CHECK(hk_make_feature_key(chip, &replay, NULL, fs, no_query) ==
         HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND);
   CHECK(hk_make_feature_key(chip, &replay, NULL, cs, no_query) ==
         HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND);
   CHECK(hk_make_feature_key(AGX_CHIP_G17S, &replay, NULL, cs, no_query) ==
         HK_FEAT_CUSTOM_BORDER);
   CHECK(hk_make_feature_key(AGX_CHIP_G18G, &replay, NULL, cs, no_query) ==
         (HK_FEAT_CUSTOM_BORDER | HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND |
          HK_FEAT_STORAGE_IMAGE_UPDATE_AFTER_BIND));
   CHECK(hk_make_feature_key(AGX_CHIP_G18G, &replay, NULL, fs, no_query) ==
         (HK_FEAT_CUSTOM_BORDER | HK_FEAT_SAMPLED_IMAGE_UPDATE_AFTER_BIND));
   CHECK(hk_image_uab_key(chip, &replay, gs | ms, 0));
   CHECK(!hk_image_uab_key(chip, &replay, vs | tes | VK_SHADER_STAGE_TASK_BIT_EXT |
                          VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 0));
   CHECK(hk_make_feature_key(chip, &replay, NULL, cs, no_image) ==
         HK_FEAT_RAY_TRACING);
   CHECK(hk_make_feature_key(chip, &replay, NULL, gs | tes, plain) &
         HK_FEAT_RAY_TRACING);

   const VkShaderStageFlags exporters[] = {vs, gs, ms, tes};
   for (unsigned i = 0; i < ARRAY_SIZE(exporters); ++i) {
      const VkShaderStageFlags stage = exporters[i];
      const struct vk_features enabled = {.depthClipControl = true};
      CHECK(hk_make_feature_key(chip, &enabled, &state, stage, 0) ==
            hk_make_feature_key(chip, &app, &state, stage, 0));
      vp.depth_clip_negative_one_to_one = true;
      CHECK(hk_make_feature_key(chip, &enabled, &state, stage, 0) ==
            HK_FEAT_DEPTH_CLIP_CONTROL);
      vp.depth_clip_negative_one_to_one = false;
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
      CHECK(hk_make_feature_key(chip, &enabled, &state, stage, 0) ==
            HK_FEAT_DEPTH_CLIP_CONTROL);
      CHECK(!hk_make_feature_key(chip, &app, &state, stage, 0));
      BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
   }

   /* legacyVertexAttributes separates vertex shaders only. Without a state, the
    * viewports are not known. */
   const struct vk_features legacy_va = {.legacyVertexAttributes = true};
   CHECK(hk_make_feature_key(chip, &legacy_va, NULL, vs, plain) ==
         (HK_FEAT_LEGACY_VERTEX_ATTRIBUTES | HK_FEAT_DYNAMIC_VIEWPORT));
   CHECK(hk_make_feature_key(chip, &legacy_va, &state, vs, plain) ==
         (hk_make_feature_key(chip, &app, &state, vs, plain) |
          HK_FEAT_LEGACY_VERTEX_ATTRIBUTES));
   CHECK(hk_make_feature_key(chip, &legacy_va, &state, vs | fs, plain) ==
         (hk_make_feature_key(chip, &app, &state, vs | fs, plain) |
          HK_FEAT_LEGACY_VERTEX_ATTRIBUTES));
   CHECK(hk_make_feature_key(chip, &legacy_va, NULL, fs, plain) == 0);
   CHECK(hk_make_feature_key(chip, &legacy_va, NULL, cs, plain) == 0);

   /* rayTracingPositionFetch separates ray-query / GS / TES shaders only. */
   const struct vk_features pos_fetch = {
      .rayQuery = true,
      .rayTracingPositionFetch = true,
   };
   const struct vk_features rq_only = {.rayQuery = true};
   CHECK(hk_make_feature_key(chip, &pos_fetch, NULL, cs, no_image) ==
         (HK_FEAT_RAY_TRACING | HK_FEAT_RAY_TRACING_POSITION_FETCH));
   CHECK(hk_make_feature_key(chip, &pos_fetch, NULL, cs, no_image) !=
         hk_make_feature_key(chip, &rq_only, NULL, cs, no_image));
   CHECK(hk_make_feature_key(chip, &pos_fetch, NULL, cs, plain) == 0);
   CHECK(hk_make_feature_key(chip, &pos_fetch, NULL, fs, plain) == 0);
   CHECK(hk_make_feature_key(chip, &pos_fetch, NULL, gs, plain) ==
         (HK_FEAT_RAY_TRACING | HK_FEAT_RAY_TRACING_POSITION_FETCH |
          HK_FEAT_DYNAMIC_VIEWPORT));
}

static void
check_cache(struct hk_physical_device *pdev, struct hk_device *a,
            struct hk_device *b, mesa_shader_stage stage)
{
   const uint32_t hints = no_query | no_image;
   const VkShaderStageFlags stages = mesa_to_vk_shader_stage(stage);
   blake3_hash ha, hb;
   hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &a->vk.enabled_features,
                                      stages, hints, ha);
   hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &b->vk.enabled_features,
                                      stages, hints, hb);
   CHECK(!memcmp(ha, hb, sizeof(ha)));

   nir_builder build = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                      "feature key");
   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   cache_key ka, kb;
   enum hk_feature_key fa = hk_make_feature_key(
      pdev->dev.chip, &a->vk.enabled_features, NULL, stages, hints);
   enum hk_feature_key fb = hk_make_feature_key(
      pdev->dev.chip, &b->vk.enabled_features, NULL, stages, hints);
   CHECK(fa == fb);
   CHECK(hk_tier1_variant_cache_key(a, build.shader, 0, &rs, NULL, fa, hints,
                                    stage, 0, 0, false, 0u, false, ka, NULL));
   CHECK(hk_tier1_variant_cache_key(b, build.shader, 0, &rs, NULL, fb, hints,
                                    stage, 0, 0, false, 0u, false, kb, NULL));
   CHECK(!memcmp(ka, kb, sizeof(ka)));

   const struct vk_features null = {.nullDescriptor = true};
   const enum hk_feature_key features[] = {
      hk_make_feature_key(pdev->dev.chip, &null, NULL, stages, hints),
      HK_FEAT_DESCRIPTOR_BUFFER,
      HK_FEAT_RAY_TRACING,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(features); ++i) {
      CHECK(hk_tier1_variant_cache_key(b, build.shader, 0, &rs, NULL,
                                       features[i], 0, stage, 0, 0, false, 0u,
                                       false, kb, NULL));
      CHECK(memcmp(ka, kb, sizeof(ka)));
   }
   rs.storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
   CHECK(hk_tier1_variant_cache_key(b, build.shader, 0, &rs, NULL, fb, hints,
                                    stage, 0, 0, false, 0u, false, kb, NULL));
   CHECK(memcmp(ka, kb, sizeof(ka)));
   ralloc_free(build.shader);
}

static void
check_tier1_fs_key_canonical(struct hk_device *dev)
{
   static const uint8_t nir_a[32] = { 1, 2, 3, 4, 5, 6, 7, 8 };
   static const uint8_t nir_b[32] = { 1, 2, 3, 4, 5, 6, 7, 9 };
   const struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   const uint32_t hints = no_query | no_image;

   /* Dirty tail and bitfield padding bytes must not perturb the cache key. */
   union hk_key key_a, key_b;
   memset(&key_a, 0xaa, sizeof(key_a));
   memset(&key_b, 0x55, sizeof(key_b));
   key_a.fs.zs_self_dep = key_b.fs.zs_self_dep = false;
   key_a.fs.force_sample_shading = key_b.fs.force_sample_shading = false;
   key_a.fs.g17p_samples = key_b.fs.g17p_samples = 1;
   key_a.fs.m5_position_samples = key_b.fs.m5_position_samples = 1;
   key_a.fs.static_tests = key_b.fs.static_tests = false;
   key_a.fs.dynamic_tests = key_b.fs.dynamic_tests = true;
   key_a.fs.static_non_first_fan = key_b.fs.static_non_first_fan = false;
   key_a.fs.first_fan_select = key_b.fs.first_fan_select = false;
   key_a.fs.discard_color_outputs = key_b.fs.discard_color_outputs = false;
   key_a.fs.static_a2c = key_b.fs.static_a2c = false;
   key_a.fs.dynamic_zs_self_dep = key_b.fs.dynamic_zs_self_dep = false;
   key_a.fs.output_interface_later = key_b.fs.output_interface_later = false;
   key_a.fs.default_layer = key_b.fs.default_layer = false;
   key_a.fs.depth_no_signed_zero = key_b.fs.depth_no_signed_zero = false;
   key_a.fs.static_full_sample_mask = key_b.fs.static_full_sample_mask = false;
   key_a.fs.color_no_signed_zero = key_b.fs.color_no_signed_zero = 0x3;

   cache_key base, padded;
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, false, false, 0u, base));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_b, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, false, false, 0u, padded));
   CHECK(!memcmp(base, padded, sizeof(base)));

   /* Every codegen-relevant field must change the cache key. */
   cache_key mod;
#define CHECK_FS_FIELD_CHANGES(mutate_stmt)                                    \
   do {                                                                        \
      union hk_key k = key_a;                                                  \
      mutate_stmt;                                                             \
      CHECK(hk_tier1_variant_cache_key_bytes(                                  \
         dev, nir_a, sizeof(nir_a), 0, &rs, &k, 0, hints,                      \
         MESA_SHADER_FRAGMENT, 2, 0x1, false, 0u, false, false, false, false,  \
         0u, mod));                                                                \
      CHECK(memcmp(base, mod, sizeof(base)));                                  \
   } while (0)

   CHECK_FS_FIELD_CHANGES(k.fs.zs_self_dep = true);
   CHECK_FS_FIELD_CHANGES(k.fs.force_sample_shading = true);
   CHECK_FS_FIELD_CHANGES(k.fs.g17p_samples = 4);
   CHECK_FS_FIELD_CHANGES(k.fs.m5_position_samples = 4);
   CHECK_FS_FIELD_CHANGES(k.fs.static_tests = true);
   CHECK_FS_FIELD_CHANGES(k.fs.dynamic_tests = false);
   CHECK_FS_FIELD_CHANGES(k.fs.static_non_first_fan = true);
   CHECK_FS_FIELD_CHANGES(k.fs.first_fan_select = true);
   CHECK_FS_FIELD_CHANGES(k.fs.discard_color_outputs = true);
   CHECK_FS_FIELD_CHANGES(k.fs.static_a2c = true);
   CHECK_FS_FIELD_CHANGES(k.fs.dynamic_zs_self_dep = true);
   CHECK_FS_FIELD_CHANGES(k.fs.output_interface_later = true);
   CHECK_FS_FIELD_CHANGES(k.fs.default_layer = true);
   CHECK_FS_FIELD_CHANGES(k.fs.depth_no_signed_zero = true);
   CHECK_FS_FIELD_CHANGES(k.fs.static_full_sample_mask = true);
   CHECK_FS_FIELD_CHANGES(k.fs.color_no_signed_zero = 0x7);
#undef CHECK_FS_FIELD_CHANGES

   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_b, sizeof(nir_b), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), VK_SHADER_CREATE_LINK_STAGE_BIT_EXT, &rs,
      &key_a, 0, hints, MESA_SHADER_FRAGMENT, 2, 0x1, false, 0u, false, false,
      false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      3, 0x1, false, 0u, false, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x3, false, 0u, false, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, true, 0u, false, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0x2u, false, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, true, false, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, true, false, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, true, false, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, false, true, 0u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_FRAGMENT,
      2, 0x1, false, 0u, false, false, false, false, 1u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
}

static void
check_tier1_vs_key_canonical(struct hk_device *dev)
{
   static const uint8_t nir_a[32] = { 1, 2, 3, 4, 5, 6, 7, 8 };
   const struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   const uint32_t hints = no_query | no_image;

   /* Dirty tail, padding, and attribute bytes must not perturb the VS key. */
   union hk_key key_a, key_b;
   memset(&key_a, 0xaa, sizeof(key_a));
   memset(&key_b, 0x55, sizeof(key_b));
   key_a.vs.skip_prolog = key_b.vs.skip_prolog = false;
   key_a.vs.static_strides = key_b.vs.static_strides = false;
   key_a.vs.points = key_b.vs.points = HK_VS_POINTS_UNKNOWN;
   key_a.vs.no_default_layer = key_b.vs.no_default_layer = false;

   cache_key base, padded;
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_VERTEX,
      2, 0x1, false, 0u, false, false, false, false, 1u, base));
   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_b, 0, hints, MESA_SHADER_VERTEX,
      2, 0x1, false, 0u, false, false, false, false, 1u, padded));
   CHECK(!memcmp(base, padded, sizeof(base)));

   /* Every canonical VS key field and vs_nr_vbos must change the cache key. */
   cache_key mod;
#define CHECK_VS_FIELD_CHANGES(mutate_stmt)                                    \
   do {                                                                        \
      union hk_key k = key_a;                                                  \
      mutate_stmt;                                                             \
      CHECK(hk_tier1_variant_cache_key_bytes(                                  \
         dev, nir_a, sizeof(nir_a), 0, &rs, &k, 0, hints, MESA_SHADER_VERTEX,  \
         2, 0x1, false, 0u, false, false, false, false, 1u, mod));             \
      CHECK(memcmp(base, mod, sizeof(base)));                                  \
   } while (0)

   CHECK_VS_FIELD_CHANGES(k.vs.skip_prolog = true);
   CHECK_VS_FIELD_CHANGES(k.vs.static_strides = true);
   CHECK_VS_FIELD_CHANGES(k.vs.points = HK_VS_POINTS_NEVER);
   CHECK_VS_FIELD_CHANGES(k.vs.points = HK_VS_POINTS_EXPECTED);
   CHECK_VS_FIELD_CHANGES(k.vs.no_default_layer = true);
#undef CHECK_VS_FIELD_CHANGES

   CHECK(hk_tier1_variant_cache_key_bytes(
      dev, nir_a, sizeof(nir_a), 0, &rs, &key_a, 0, hints, MESA_SHADER_VERTEX,
      2, 0x1, false, 0u, false, false, false, false, 2u, mod));
   CHECK(memcmp(base, mod, sizeof(base)));
}

/* Fragment shaders use the M5 intersector only when the kernel takes a render's
 * ray-query state and the device has its tables. Every cache of fragment
 * variants keeps the two forms apart, on the M5 alone. */
static void
check_fragment_rq_keys(enum agx_chip chip, struct hk_device *dev)
{
   static const uint8_t nir[16] = {5, 6, 7, 8};
   struct hk_fs_sample_source sample_src = {
      .nir = (void *)nir, .nir_size = sizeof(nir),
   };
   struct hk_first_fan_source fan_src = {
      .nir = (void *)nir, .nir_size = sizeof(nir),
   };
   struct hk_border_source twin_src = {0};
   struct vk_pipeline_robustness_state rs = {0};
   const union hk_key key = {0};
   struct {
      struct hk_api_shader s;
      struct hk_shader v[4];
   } *fs = calloc(1, sizeof(*fs)), *cs = calloc(1, sizeof(*cs));
   struct hk_shader *main_fs = calloc(1, sizeof(*main_fs));
   CHECK(fs && cs && main_fs);
   fs->s.vk.stage = MESA_SHADER_FRAGMENT;
   cs->s.vk.stage = MESA_SHADER_COMPUTE;

   const struct vk_features features = dev->vk.enabled_features;
   const uint64_t kernel = dev->dev.params.features;
   dev->vk.enabled_features = (struct vk_features){.rayQuery = true};
   dev->dev.params.features = UINT64_MAX;
   dev->m5_rt.enabled = true;
   dev->m5_rt.as_table_uniform = (struct agx_bo *)&rs;

   cache_key sample[2], fan[2], twin[2], cs_twin[2], tier1[2], no_rq[2], cs1[2];
   for (unsigned on = 0; on < 2; ++on) {
      dev->m5_as_table_va = on ? (struct agx_va *)&rs : NULL;
      CHECK(hk_m5_fragment_rq(dev) == (on && chip == AGX_CHIP_G17S));
      CHECK(hk_fs_sample_variant_cache_key(dev, &sample_src, 4, sample[on]));
      CHECK(hk_first_fan_variant_cache_key(dev, main_fs, &fan_src, fan[on]));
      CHECK(hk_emulation_twin_cache_key(dev, &fs->s, &twin_src, HK_TWIN_BORDER,
                                        true, false, 0, false, false, 0,
                                        twin[on]));
      CHECK(hk_emulation_twin_cache_key(dev, &cs->s, &twin_src, HK_TWIN_BORDER,
                                        true, false, 0, false, false, 0,
                                        cs_twin[on]));
      CHECK(hk_tier1_variant_cache_key_bytes(
         dev, nir, sizeof(nir), 0, &rs, &key, 0, 0, MESA_SHADER_FRAGMENT, 1, 0,
         false, 0u, false, false, false, false, 0u,
         tier1[on]));
      CHECK(hk_tier1_variant_cache_key_bytes(
         dev, nir, sizeof(nir), 0, &rs, &key, 0, no_query, MESA_SHADER_FRAGMENT,
         1, 0, false, 0u, false, false, false, false, 0u,
         no_rq[on]));
      CHECK(hk_tier1_variant_cache_key_bytes(
         dev, nir, sizeof(nir), 0, &rs, &key, 0, 0, MESA_SHADER_COMPUTE, 1, 0,
         false, 0u, false, false, false, false, 0u,
         cs1[on]));
   }
   const bool apart = chip == AGX_CHIP_G17S;
   CHECK(!!memcmp(sample[0], sample[1], sizeof(sample[0])) == apart);
   CHECK(!!memcmp(fan[0], fan[1], sizeof(fan[0])) == apart);
   CHECK(!!memcmp(twin[0], twin[1], sizeof(twin[0])) == apart);
   CHECK(!!memcmp(tier1[0], tier1[1], sizeof(tier1[0])) == apart);
   CHECK(!memcmp(no_rq[0], no_rq[1], sizeof(no_rq[0])));
   CHECK(!memcmp(cs1[0], cs1[1], sizeof(cs1[0])));
   CHECK(!memcmp(cs_twin[0], cs_twin[1], sizeof(cs_twin[0])));

   dev->vk.enabled_features = features;
   dev->dev.params.features = kernel;
   dev->m5_rt.enabled = false;
   dev->m5_rt.as_table_uniform = NULL;
   dev->m5_as_table_va = NULL;
   free(main_fs);
   free(cs);
   free(fs);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_hints();
   check_stages();
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *a = calloc(1, sizeof(*a)), *b = calloc(1, sizeof(*b));
   CHECK(pdev && a && b);
   a->vk.physical = b->vk.physical = &pdev->vk;
   a->vk.enabled_features = replay;
   pdev->vk.disk_cache = disk_cache_create("hk-features", "test", 0);
   CHECK(pdev->vk.disk_cache);
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      a->dev.chip = b->dev.chip = pdev->dev.chip = chips[i];
      a->gen1_native_rq = chips[i] == AGX_CHIP_G17P;
      a->m5_rt.enabled = chips[i] == AGX_CHIP_G17S;
      check_cache(pdev, a, b, MESA_SHADER_FRAGMENT);
      check_cache(pdev, a, b, MESA_SHADER_COMPUTE);
      check_tier1_fs_key_canonical(a);
      check_tier1_vs_key_canonical(a);
      check_fragment_rq_keys(chips[i], b);

      /* Graphics state hash and emulation twin cache key both separate
       * legacyVertexAttributes (VS) and rayTracingPositionFetch. */
      struct vk_features base_f = {0}, lva_f = {.legacyVertexAttributes = true};
      struct vk_features rq_f = {.rayQuery = true};
      struct vk_features pf_f = {.rayQuery = true,
                                 .rayTracingPositionFetch = true};
      blake3_hash h0, h1, h2, h3;

      /* Graphics state hash separates multiview (view_mask == 0 vs != 0) for
       * depth-only / pre-rasterization GPL mesh pipelines. */
      struct vk_multiview_state mv_off = {.view_mask = 0};
      struct vk_multiview_state mv_on = {.view_mask = 0x3};
      struct vk_graphics_pipeline_state st_off = {.mv = &mv_off};
      struct vk_graphics_pipeline_state st_on = {.mv = &mv_on};
      hk_hash_graphics_state_with_hints(&pdev->vk, &st_off, &base_f,
                                        VK_SHADER_STAGE_MESH_BIT_EXT,
                                        no_query | no_image, h0);
      hk_hash_graphics_state_with_hints(&pdev->vk, &st_on, &base_f,
                                        VK_SHADER_STAGE_MESH_BIT_EXT,
                                        no_query | no_image, h1);
      CHECK(memcmp(h0, h1, sizeof(h0)));
      hk_hash_graphics_state_with_hints(
         &pdev->vk, &st_off, &base_f,
         VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
         no_query | no_image, h2);
      hk_hash_graphics_state_with_hints(
         &pdev->vk, &st_on, &base_f,
         VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
         no_query | no_image, h3);
      CHECK(memcmp(h2, h3, sizeof(h2)));

      /* Descriptor set layout hash distinguishes UPDATE_AFTER_BIND_POOL_BIT. */
      struct hk_descriptor_set_layout *lay_static =
         calloc(1, sizeof(*lay_static) + sizeof(lay_static->binding[0]));
      struct hk_descriptor_set_layout *lay_uab =
         calloc(1, sizeof(*lay_uab) + sizeof(lay_uab->binding[0]));
      CHECK(lay_static && lay_uab);
      lay_static->binding_count = lay_uab->binding_count = 1;
      lay_static->binding[0].type = lay_uab->binding[0].type =
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      lay_static->binding[0].array_size = lay_uab->binding[0].array_size = 1;
      lay_static->binding[0].stride = lay_uab->binding[0].stride = 32;
      lay_uab->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      hk_descriptor_set_layout_hash(lay_static);
      hk_descriptor_set_layout_hash(lay_uab);
      CHECK(memcmp(lay_static->vk.blake3, lay_uab->vk.blake3,
                   sizeof(lay_static->vk.blake3)));
      free(lay_uab);
      free(lay_static);

      hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &base_f,
                                        VK_SHADER_STAGE_VERTEX_BIT,
                                        no_query | no_image, h0);
      hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &lva_f,
                                        VK_SHADER_STAGE_VERTEX_BIT,
                                        no_query | no_image, h1);
      CHECK(memcmp(h0, h1, sizeof(h0)));
      hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &rq_f,
                                        VK_SHADER_STAGE_COMPUTE_BIT,
                                        no_image, h2);
      hk_hash_graphics_state_with_hints(&pdev->vk, NULL, &pf_f,
                                        VK_SHADER_STAGE_COMPUTE_BIT,
                                        no_image, h3);
      CHECK(memcmp(h2, h3, sizeof(h2)));

      struct {
         struct hk_api_shader s;
         struct hk_shader v[4];
      } fake_vs_buf = {0}, fake_fs_buf = {0};
      fake_vs_buf.s.vk.stage = MESA_SHADER_VERTEX;
      fake_fs_buf.s.vk.stage = MESA_SHADER_FRAGMENT;
      struct hk_api_shader *fake_vs = &fake_vs_buf.s;
      struct hk_api_shader *fake_fs = &fake_fs_buf.s;
      struct hk_border_source fake_src = {0};
      cache_key tk0, tk1, tk2, tk3;
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_vs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk0));
      b->vk.enabled_features = lva_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_vs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      /* FS twin key is unaffected by legacyVertexAttributes. */
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk2));
      b->vk.enabled_features = lva_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk3));
      CHECK(!memcmp(tk2, tk3, sizeof(tk2)));
      /* rayTracingPositionFetch separates twin keys. */
      b->vk.enabled_features = rq_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk2));
      b->vk.enabled_features = pf_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk3));
      CHECK(memcmp(tk2, tk3, sizeof(tk2)));
      b->vk.enabled_features = base_f;

      /* M3: hk_fs_sample_variant_cache_key() separates per-device toggles
       * read by hk_compile_nir_impl() for dynamic-sample-count FS shader
       * objects: descriptorBindingSampledImageUpdateAfterBind (when not
       * using descriptor buffers), gen1_native_rq, and m5_rt.enabled. */
      static const uint8_t sample_nir[16] = {1, 2, 3, 4};
      struct hk_fs_sample_source sample_src = {
         .nir = (void *)sample_nir,
         .nir_size = sizeof(sample_nir),
      };
      cache_key sk0, sk1;
      b->vk.enabled_features = base_f;
      b->gen1_native_rq = false;
      b->m5_rt.enabled = false;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk0));

      b->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      /* Indexed-sampler chips (G17P, G18G) separate keys; M5 (G17S) does not. */
      if (agx_chip_uses_indexed_sampler_path(chips[i]))
         CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      else
         CHECK(!memcmp(sk0, sk1, sizeof(sk0)));

      /* With HK_FEAT_DESCRIPTOR_BUFFER, sampled-image UAB does not apply. */
      sample_src.features = HK_FEAT_DESCRIPTOR_BUFFER;
      b->vk.enabled_features = base_f;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk0));
      b->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(!memcmp(sk0, sk1, sizeof(sk0)));
      sample_src.features = 0;

      b->vk.enabled_features = base_f;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk0));
      b->gen1_native_rq = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->gen1_native_rq = false;

      b->m5_rt.enabled = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->m5_rt.enabled = false;

      b->m5_native_as = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->m5_native_as = false;

      b->vk.enabled_features.sparseResidencyBuffer = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->vk.enabled_features = base_f;

      b->vk.enabled_features.rayTracingPositionFetch = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->vk.enabled_features = base_f;

      b->vk.enabled_features.rayTracingInvocationReorder = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(memcmp(sk0, sk1, sizeof(sk0)));
      b->vk.enabled_features = base_f;

      /* M4: hk_emulation_twin_cache_key() separates G18G storage-image UAB
       * for compute-table stages (CS/GS/MS) and RT device toggles. */
      struct {
         struct hk_api_shader s;
         struct hk_shader v[4];
      } fake_cs_buf = {0};
      fake_cs_buf.s.vk.stage = MESA_SHADER_COMPUTE;
      struct hk_api_shader *fake_cs = &fake_cs_buf.s;
      struct vk_features storage_uab_f = {
         .descriptorBindingStorageImageUpdateAfterBind = true,
      };
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk0));
      b->vk.enabled_features = storage_uab_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      if (agx_chip_is_agx3d(chips[i]))
         CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      else
         CHECK(!memcmp(tk0, tk1, sizeof(tk0)));

      /* Fragment stage is unaffected by storage-image UAB even on G18G. */
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk2));
      b->vk.enabled_features = storage_uab_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk3));
      CHECK(!memcmp(tk2, tk3, sizeof(tk2)));

      /* Descriptor-buffer layouts bypass record-time tables on G18G too. */
      fake_src.features = HK_FEAT_DESCRIPTOR_BUFFER;
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk0));
      b->vk.enabled_features = storage_uab_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(!memcmp(tk0, tk1, sizeof(tk0)));
      fake_src.features = 0;

      /* RT device toggles separate twin keys as well. */
      b->vk.enabled_features = base_f;
      b->gen1_native_rq = false;
      b->m5_rt.enabled = false;
      b->m5_native_as = false;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk0));
      b->gen1_native_rq = true;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      b->gen1_native_rq = false;
      b->m5_rt.enabled = true;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      b->m5_rt.enabled = false;
      b->m5_native_as = true;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      b->m5_native_as = false;
      b->vk.enabled_features.rayTracingInvocationReorder = true;
      CHECK(hk_emulation_twin_cache_key(b, fake_cs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, 0, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      b->vk.enabled_features = base_f;
   }

   /* On AGX2 (no indexed sampler path), sampled-image UAB does not affect
    * FS sample-variant compilation. */
   {
      static const uint8_t sample_nir[16] = {5, 6, 7, 8};
      struct hk_fs_sample_source sample_src = {
         .nir = (void *)sample_nir,
         .nir_size = sizeof(sample_nir),
      };
      cache_key sk0, sk1;
      b->dev.chip = pdev->dev.chip = AGX_CHIP_G13G;
      b->vk.enabled_features = (struct vk_features){0};
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk0));
      b->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
      CHECK(hk_fs_sample_variant_cache_key(b, &sample_src, 4, sk1));
      CHECK(!memcmp(sk0, sk1, sizeof(sk0)));
   }
   disk_cache_destroy(pdev->vk.disk_cache);
   free(b);
   free(a);
   free(pdev);
   glsl_type_singleton_decref();
   return 0;
}
