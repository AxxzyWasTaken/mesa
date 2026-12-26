/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[256];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

/* Uniform push-constant RGBA fragment shader (matches render.heavy kind=fill). */
static nir_shader *
build_push_color_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "push_color_fs");
   b.shader->info.internal = false;
   nir_def *color = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                           .base = 0, .range = 16);
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, color, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_fast_link_key_fs
make_fs_key(enum agx_chip chip, const struct hk_shader *fs,
            enum pipe_format rt_format, enum pipe_format blend_format,
            uint8_t colormask, unsigned blend_mode)
{
   struct hk_fast_link_key_fs key = {0};
   key.prolog.api_sample_mask = 0xff;
   key.prolog.nr_samples = 1;
   key.epilog.link = fs->info.fs.epilog_key;
   key.epilog.nr_samples = 1;
   key.epilog.max_sample_size_B = 64;
   key.epilog.max_bytes_per_tile = 32768;
   key.epilog.max_samples_per_tile = 1024;
   agx_fs_epilog_apply_device_policy(chip, &key.epilog);
   for (unsigned i = 0; i < ARRAY_SIZE(key.epilog.remap); ++i)
      key.epilog.remap[i] = -1;
   key.epilog.remap[0] = 0;
   key.epilog.rt_formats[0] = rt_format;
   key.epilog.blend_formats[0] = blend_format;
   key.epilog.blend.rt[0] = (struct agx_blend_rt_key){
      .colormask = colormask,
      .mode = blend_mode,
   };
   return key;
}

struct blend_case {
   const char *name;
   enum pipe_format format;
   enum pipe_format blend_format;
   uint8_t colormask;
   unsigned mode;
   bool expect_uniform_blend;
};

static void
check_chip(enum agx_chip chip, uint64_t features, bool expect_cprog_supported)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.features = features;
   pdev->dev.params.num_clusters_total =
      chip == AGX_CHIP_G15S || chip == AGX_CHIP_G17S ? 2 : 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = build_push_color_fs(),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *fs = &api_shader->variants[0];
   CHECK(fs->compiled);
   CHECK(fs->g17p_mono_nir != NULL);
   CHECK(!fs->g17p_mono_preoptimized);

   const unsigned std_alpha = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   const unsigned std_alpha_sa = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   const unsigned std_alpha_keep_src_a = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   const unsigned premul_alpha = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   const unsigned additive_one = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE);
   const unsigned additive_sa = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_ONE,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_ONE);
   const unsigned opaque = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   const unsigned const_blend = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_CONST_COLOR, PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA);

   const struct blend_case cases[] = {
      {"rgba8_std_alpha", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, 0xf,
       std_alpha, true},
      {"bgra8_std_alpha", PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_NONE, 0xf,
       std_alpha, true},
      {"rgba8_srgb_std_alpha", PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_NONE, 0xf,
       std_alpha, true},
      {"bgra8_srgb_std_alpha", PIPE_FORMAT_B8G8R8A8_SRGB, PIPE_FORMAT_NONE, 0xf,
       std_alpha, true},
      {"rgba16f_std_alpha", PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_NONE,
       0xf, std_alpha, true},
      {"rgba8_std_alpha_sa", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, 0xf,
       std_alpha_sa, true},
      {"rgba8_std_alpha_one_zero", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE,
       0xf, std_alpha_keep_src_a, true},
      {"bgra8_premul", PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_NONE, 0xf,
       premul_alpha, true},
      {"rgba8_srgb_premul", PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_NONE, 0xf,
       premul_alpha, true},
      {"rgba16f_premul", PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_NONE, 0xf,
       premul_alpha, true},
      {"rgba8_add_one", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, 0xf,
       additive_one, true},
      {"rgba16f_add_sa", PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_NONE, 0xf,
       additive_sa, true},
      {"rgba8_opaque_excluded", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE,
       0xf, opaque, false},
      {"rgba8_const_blend_excluded", PIPE_FORMAT_R8G8B8A8_UNORM,
       PIPE_FORMAT_NONE, 0xf, const_blend, false},
      {"rgba8_partial_mask_excluded", PIPE_FORMAT_R8G8B8A8_UNORM,
       PIPE_FORMAT_NONE, 0x7, std_alpha, false},
      {"rgba32f_excluded", PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_NONE,
       0xf, std_alpha, false},
      {"padded_rgbx_excluded", PIPE_FORMAT_R8G8B8A8_UNORM,
       PIPE_FORMAT_R8G8B8X8_UNORM, 0xf, std_alpha, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_fast_link_key_fs key = make_fs_key(
         chip, fs, cases[i].format, cases[i].blend_format, cases[i].colormask,
         cases[i].mode);
      struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
      CHECK(linked != NULL);

      const bool want_variant =
         expect_cprog_supported && cases[i].expect_uniform_blend;
      if (want_variant) {
         if (!linked->variant_source) {
            fprintf(stderr, "chip=%d case=%s expected uniform_blend variant\n",
                    chip, cases[i].name);
            abort();
         }
         CHECK(linked->variant_source->b.info.has_preamble);
         CHECK(hk_g17p_native_cprog_qualified(&linked->variant_source->b.info));
         CHECK(linked->host_unif.n_out == 0);
      } else {
         if (linked->variant_source != NULL) {
            fprintf(stderr, "chip=%d case=%s unexpectedly used variant_source\n",
                    chip, cases[i].name);
            abort();
         }
         if (!expect_cprog_supported) {
            struct hk_shader *src = hk_linked_shader_source(fs, linked);
            CHECK(!src->b.info.has_preamble);
         }
      }
   }

   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   /* M3 / M3 Pro / M3 Max on 27.2+ firmware (TI-spill launch advertises native
    * graphics preambles): uniform_blend must form a native CProg variant
    * without colliding with host_eval (host_unif). */
   check_chip(AGX_CHIP_G15G, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true);
   check_chip(AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true);
   check_chip(AGX_CHIP_G15C, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true);

   /* Legacy G15 firmware (RTKit 2419, no TI-spill launch): must stay off
    * native graphics preambles cleanly. */
   check_chip(AGX_CHIP_G15S, 0, false);

   /* M4, M4 Pro/Max / A18 Pro, M5 Pro: broadened uniform_blend formats/modes
    * must form native CProg variants. */
   check_chip(AGX_CHIP_G16G, 0, true);
   check_chip(AGX_CHIP_G17P, 0, true);
   check_chip(AGX_CHIP_G17S, 0, true);

   printf("hk_agx3_uniform_blend: all checks passed\n");
   return 0;
}
