/* SPDX-License-Identifier: MIT */
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_nir_lower_sampler_minmax.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "vk_alloc.h"

/* Keep assert() active in NDEBUG builds, while letting NIR headers above see
 * the build's NDEBUG so nir_validate_shader() matches libnir (inline no-op
 * when NDEBUG is defined). */
#undef NDEBUG
#include <assert.h>

/* Capture descriptors added by hk_CreateSampler without a GPU heap. */
static struct hk_native_sampler_descriptor packed[4];
static struct hk_rc_sampler entries[4];
static unsigned packed_count;

__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   assert(packed_count < ARRAY_SIZE(packed));
   packed[packed_count] = *desc;
   entries[packed_count].index = packed_count + 1;
   memcpy(&entries[packed_count].key, desc->opaque,
          sizeof(entries[packed_count].key));
   *out = &entries[packed_count];
   packed_count++;
   return VK_SUCCESS;
}

__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;
void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   assert(rc >= &entries[0] && rc < &entries[ARRAY_SIZE(entries)]);
}

static void
check_sampler_creation(struct hk_device *dev, enum agx_chip chip,
                       VkFilter filter, VkSamplerMipmapMode mipmap,
                       VkSamplerReductionMode mode,
                       bool expect_emulated)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->dev.chip = dev->dev.chip = chip;
   p_atomic_set(&pdev->minmax_emulation, 0);
   packed_count = 0;

   const VkSamplerReductionModeCreateInfo reduction = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = mode,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &reduction,
      .magFilter = filter,
      .minFilter = filter,
      .mipmapMode = mipmap,
   };
   VkSampler vk_samp;
   VkResult result =
      hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &vk_samp);
   assert(result == VK_SUCCESS);

   struct hk_sampler *sampler = hk_sampler_from_handle(vk_samp);
   if (expect_emulated) {
      const uint16_t expected_flag =
         mode == VK_SAMPLER_REDUCTION_MODE_MIN ? HK_SAMPLER_REDUCTION_MODE_MIN
                                               : HK_SAMPLER_REDUCTION_MODE_MAX;
      assert(sampler->minmax_flags == expected_flag);
      assert(p_atomic_read(&pdev->minmax_emulation) == 1);
      if (hk_descriptor_generation_is_agx2(
             agx_chip_descriptor_generation(chip))) {
         assert(packed_count == 1);
         assert(sampler->minmax_orig_word.opaque[0] != 0 || sampler->minmax_orig_word.opaque[1] != 0);
      } else {
         /* Gen9 keeps original state in planes[0].hw and point-tap in unbiased. */
         assert(packed_count == 2);
         assert(sampler->planes[0].unbiased != NULL);
      }
   } else {
      assert(sampler->minmax_flags == 0);
      assert(p_atomic_read(&pdev->minmax_emulation) == 0);
      assert(packed_count == 1);
      if (hk_chip_has_native_sampler_minmax(chip) &&
          mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
         const struct hk_native_sampler_state expected = {
            .maximum_anisotropy = 1,
            .magnify = filter == VK_FILTER_LINEAR ? AGX_FILTER_LINEAR
                                                  : AGX_FILTER_NEAREST,
            .minify = filter == VK_FILTER_LINEAR ? AGX_FILTER_LINEAR
                                                 : AGX_FILTER_NEAREST,

            .wrap_s = AGX_WRAP_REPEAT,
            .wrap_t = AGX_WRAP_REPEAT,
            .wrap_r = AGX_WRAP_REPEAT,
            .reduction_mode =
               mode == VK_SAMPLER_REDUCTION_MODE_MIN
                  ? HK_SAMPLER_REDUCTION_MINIMUM
                  : HK_SAMPLER_REDUCTION_MAXIMUM,
         };
         struct hk_native_sampler_descriptor reference;
         assert(hk_pack_native_sampler(chip, &reference, &expected));
         assert(memcmp(&packed[0], &reference, sizeof(reference)) == 0);
      }
   }

   hk_DestroySampler(hk_device_to_handle(dev), vk_samp, NULL);
}

static void
check_nir_lowering(enum agx_chip chip, bool expect_lowered)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &opts, "minmax_test");

   nir_def *tex_handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                                .desc_set = 0);
   nir_def *samp_handle = nir_bindless_sampler_agx(&b, nir_imm_int(&b, 0),
                                                   nir_imm_intN_t(&b, 0, 16),
                                                   .desc_set = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.75f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .io_semantics.location = FRAG_RESULT_DATA0);
   nir_validate_shader(b.shader, "before minmax");

   assert(hk_nir_has_minmax_candidates(b.shader));
   bool progress = hk_nir_lower_sampler_minmax(b.shader, chip, false);
   assert(progress == expect_lowered);
   nir_validate_shader(b.shader, "after minmax");

   ralloc_free(b.shader);
}

int
main(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const enum agx_chip gen4_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   const enum agx_chip gen5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(gen4_chips); ++i) {
      for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
           mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
         /* Non-point MIN/MAX activates software emulation on Gen4/Gen4_HAL200. */
         check_sampler_creation(&dev, gen4_chips[i], VK_FILTER_LINEAR,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, true);
         /* Point MIN/MAX needs no software emulation (single tap). */
         check_sampler_creation(&dev, gen4_chips[i], VK_FILTER_NEAREST,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, false);
      }
      check_nir_lowering(gen4_chips[i], true);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(gen5_chips); ++i) {
      for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
           mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
         /* Gen5 (M5/M6) uses native hardware reduction; never sets minmax_emulation. */
         check_sampler_creation(&dev, gen5_chips[i], VK_FILTER_LINEAR,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, false);
      }
      check_nir_lowering(gen5_chips[i], false);
   }

   vk_object_base_finish(&dev.vk.base);
   return 0;
}
