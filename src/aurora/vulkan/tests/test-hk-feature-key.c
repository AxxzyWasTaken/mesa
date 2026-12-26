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

      /* Graphics state hash and emulation twin cache key both separate
       * legacyVertexAttributes (VS) and rayTracingPositionFetch. */
      struct vk_features base_f = {0}, lva_f = {.legacyVertexAttributes = true};
      struct vk_features rq_f = {.rayQuery = true};
      struct vk_features pf_f = {.rayQuery = true,
                                 .rayTracingPositionFetch = true};
      blake3_hash h0, h1, h2, h3;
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
                                        false, tk0));
      b->vk.enabled_features = lva_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_vs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, tk1));
      CHECK(memcmp(tk0, tk1, sizeof(tk0)));
      /* FS twin key is unaffected by legacyVertexAttributes. */
      b->vk.enabled_features = base_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, tk2));
      b->vk.enabled_features = lva_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, tk3));
      CHECK(!memcmp(tk2, tk3, sizeof(tk2)));
      /* rayTracingPositionFetch separates twin keys. */
      b->vk.enabled_features = rq_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, tk2));
      b->vk.enabled_features = pf_f;
      CHECK(hk_emulation_twin_cache_key(b, fake_fs, &fake_src,
                                        HK_TWIN_BORDER, true, false, 0, false,
                                        false, tk3));
      CHECK(memcmp(tk2, tk3, sizeof(tk2)));
      b->vk.enabled_features = base_f;
   }
   disk_cache_destroy(pdev->vk.disk_cache);
   free(b);
   free(a);
   free(pdev);
   glsl_type_singleton_decref();
   return 0;
}
