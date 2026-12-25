/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_native_descriptor_pack.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

struct agx3b_test_env {
   struct hk_instance instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
};

static void
agx3b_env_init(struct agx3b_test_env *env, enum agx_chip chip)
{
   memset(env, 0, sizeof(*env));
   env->pdev = calloc(1, sizeof(*env->pdev));
   assert(env->pdev);
   env->pdev->dev.chip = chip;
   if (agx_chip_native_g15(chip))
      env->pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   env->pdev->vk.properties.maxImageDimension3D = 2048;
   env->pdev->vk.supported_features.sparseBinding = true;
   env->pdev->vk.properties.framebufferColorSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   env->pdev->vk.properties.framebufferDepthSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   env->pdev->vk.properties.framebufferStencilSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   vk_object_base_init(NULL, &env->instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   env->instance.vk.base.client_visible = true;
   list_inithead(&env->instance.vk.debug_utils.callbacks);
   list_inithead(&env->instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &env->pdev->vk.base,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   env->pdev->vk.instance = &env->instance.vk;

   env->dev = calloc(1, sizeof(*env->dev));
   assert(env->dev);
   env->dev->vk.physical = &env->pdev->vk;
   env->dev->vk.alloc = *vk_default_allocator();
   env->dev->dev = env->pdev->dev;
   vk_object_base_init(&env->dev->vk, &env->dev->vk.base,
                       VK_OBJECT_TYPE_DEVICE);
   hk_g17p_storage_decomp_device_init(env->dev, chip);
}

static void
agx3b_env_finish(struct agx3b_test_env *env)
{
   hk_g17p_storage_decomp_device_finish(env->dev);
   vk_object_base_finish(&env->dev->vk.base);
   vk_object_base_finish(&env->pdev->vk.base);
   vk_object_base_finish(&env->instance.vk.base);
   env->pdev->vk.instance = NULL;
   free(env->dev);
   free(env->pdev);
}

static VkImageCreateInfo
make_ci(VkFormat fmt, uint32_t w, uint32_t h, uint32_t mips,
        VkImageUsageFlags usage)
{
   return (VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = mips,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
}

static bool
query_hic_compressed(struct hk_physical_device *pdev, VkFormat fmt,
                     VkImageCreateFlags flags, VkImageUsageFlags usage)
{
   VkHostImageCopyDevicePerformanceQueryEXT hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &hic,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .flags = flags,
      .format = fmt,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &info, &props) == VK_SUCCESS);
   assert(hic.identicalMemoryLayout == hic.optimalDeviceAccess);
   return !hic.identicalMemoryLayout;
}

static void
check_gen9_r11g11b10_descriptors(const struct ail_layout *layout)
{
   assert(layout->compressed);
   assert(layout->format == PIPE_FORMAT_R11G11B10_FLOAT);

   uint32_t pack_mode = UINT32_MAX;
   assert(hk_g17p_decompress_pack_mode(AGX_CHANNELS_R11G11B10, &pack_mode));
   assert(pack_mode == LIBAGX_AGX3_DECOMPRESS_R11G11B10);

   struct AGX_TEXTURE tex = {AGX_TEXTURE_header};
   tex.dimension = layout->depth_px > 1 ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                                        : AGX_TEXTURE_DIMENSION_2D;
   tex.layout = AGX_LAYOUT_GPU;
   tex.channels = AGX_CHANNELS_R11G11B10;
   tex.width = layout->width_px;
   tex.height = layout->height_px;
   tex.depth = layout->depth_px;
   tex.address = UINT64_C(0x4000100000);
   tex.first_level = 0;
   tex.last_level = layout->levels - 1;
   tex.unk_mipmapped = layout->levels > 1;
   tex.compressed = true;
   tex.extended = true;
   tex.acceleration_buffer = UINT64_C(0x4000100000) + layout->metadata_offset_B;
   tex.page_aligned_layers = layout->page_aligned_layers;
   hk_agx3_decompress_texture_format(9, AGX_CHANNELS_R11G11B10, &tex);
   assert(tex.type == AGX_TEXTURE_TYPE_FLOAT);
   assert(tex.swizzle_r == AGX_CHANNEL_R);
   assert(tex.swizzle_g == AGX_CHANNEL_G);
   assert(tex.swizzle_b == AGX_CHANNEL_B);
   assert(tex.swizzle_a == AGX_CHANNEL_1);

   struct hk_native_texture_descriptor packed_tex = {0};
   assert(hk_pack_native_texture(9, &packed_tex, &tex));

   struct AGX_PBE pbe = {AGX_PBE_header};
   pbe.dimension = AGX_TEXTURE_DIMENSION_2D;
   pbe.layout = AGX_LAYOUT_GPU;
   pbe.channels = AGX_CHANNELS_R11G11B10;
   pbe.type = AGX_TEXTURE_TYPE_FLOAT;
   pbe.swizzle_r = AGX_CHANNEL_R;
   pbe.swizzle_g = AGX_CHANNEL_G;
   pbe.swizzle_b = AGX_CHANNEL_B;
   pbe.swizzle_a = AGX_CHANNEL_A;
   pbe.width = layout->width_px;
   pbe.height = layout->height_px;
   pbe.layers = 1;
   pbe.levels = layout->levels;
   pbe.level = 0;
   pbe.buffer = UINT64_C(0x4000100000);
   pbe.compressed = true;
   pbe.extended = true;
   pbe.acceleration_buffer = UINT64_C(0x4000100000) + layout->metadata_offset_B;
   struct hk_native_pbe_descriptor packed_pbe = {0};
   assert(hk_pack_native_pbe(9, &packed_pbe, &pbe));
}

static void
check_agx3b_chip_uniformity(void)
{
   static const enum agx_chip agx3b_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   const VkImageUsageFlags color_rt =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageUsageFlags storage_rt = color_rt | VK_IMAGE_USAGE_STORAGE_BIT;
   const VkImageUsageFlags ds_rt =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   static const VkFormat unlocked_color_fmts[] = {
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R8_SRGB,
      VK_FORMAT_R8G8_SRGB,
      VK_FORMAT_B8G8R8A8_SNORM,
      VK_FORMAT_B8G8R8A8_UINT,
      VK_FORMAT_B8G8R8A8_SINT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
   };

   /* Every AGX3B / Gen9 part must make identical compression decisions on all
    * attachment and storage+RT shapes (zero per-chip gates). */
   for (unsigned i = 0; i < ARRAY_SIZE(unlocked_color_fmts); ++i) {
      VkImageCreateInfo rt = make_ci(unlocked_color_fmts[i], 256, 256, 5, color_rt);
      rt.arrayLayers = 6;
      rt.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT | VK_IMAGE_CREATE_ALIAS_BIT |
                 VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

      VkImageCreateInfo srt = make_ci(unlocked_color_fmts[i], 256, 256, 4, storage_rt);
      srt.arrayLayers = 6;
      srt.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

      for (unsigned c = 0; c < ARRAY_SIZE(agx3b_chips); ++c) {
         assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &rt, 0));
         assert(hk_g17p_storage_rt_compression_eligible(agx3b_chips[c], 0, &srt));
      }
   }

   /* 16-byte single-level 3D volumes and 16-byte storage+RT across all AGX3B. */
   static const VkFormat fmts_16b[] = {
      VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_UINT,
      VK_FORMAT_R32G32B32A32_SINT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fmts_16b); ++i) {
      VkImageCreateInfo vol = make_ci(fmts_16b[i], 64, 64, 1, color_rt);
      vol.imageType = VK_IMAGE_TYPE_3D;
      vol.extent.depth = 16;
      vol.flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;

      VkImageCreateInfo srt = make_ci(fmts_16b[i], 128, 128, 3, storage_rt);
      srt.arrayLayers = 4;
      srt.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                  VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

      for (unsigned c = 0; c < ARRAY_SIZE(agx3b_chips); ++c) {
         assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &vol, 0));
         assert(hk_g17p_storage_rt_compression_eligible(agx3b_chips[c], 0, &srt));
      }
   }

   /* D16_UNORM_S8_UINT (planes 0 & 1 at 1x; plane 0 at 2x/4x) and standalone
    * S8_UINT (plane 0 at 1x only) across all AGX3B. */
   VkImageCreateInfo d16s8 = make_ci(VK_FORMAT_D16_UNORM_S8_UINT, 512, 512, 1, ds_rt);
   d16s8.arrayLayers = 6;
   d16s8.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                 VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                 VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;

   VkImageCreateInfo d16s8_ms = make_ci(VK_FORMAT_D16_UNORM_S8_UINT, 512, 512, 1, ds_rt);
   d16s8_ms.samples = VK_SAMPLE_COUNT_4_BIT;
   d16s8_ms.arrayLayers = 4;
   d16s8_ms.flags = VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;

   VkImageCreateInfo s8 = make_ci(VK_FORMAT_S8_UINT, 512, 512, 1, ds_rt);
   s8.arrayLayers = 6;
   s8.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
              VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
              VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;

   for (unsigned c = 0; c < ARRAY_SIZE(agx3b_chips); ++c) {
      const uint64_t feat = agx_chip_native_g15(agx3b_chips[c])
                               ? DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH
                               : 0;
      assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &d16s8, feat));
      assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 1, &d16s8, feat));
      assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &d16s8_ms,
                                            feat));
      assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 1, &d16s8_ms,
                                             feat));
      assert(hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &s8, feat));
      assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 1, &s8, feat));

      if (agx_chip_native_g15(agx3b_chips[c])) {
         assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &d16s8,
                                                0));
         assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 1, &d16s8,
                                                0));
         assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &d16s8_ms,
                                                0));
         assert(!hk_hal200_compression_eligible(agx3b_chips[c], 0, 0, &s8, 0));
      }
   }
}

static void
check_agx3b_end_to_end(enum agx_chip chip)
{
   struct agx3b_test_env env;
   agx3b_env_init(&env, chip);
   VkDevice device = hk_device_to_handle(env.dev);

   const VkImageUsageFlags color_rt =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageUsageFlags storage_rt = color_rt | VK_IMAGE_USAGE_STORAGE_BIT;
   const VkImageUsageFlags ds_rt =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   /* 1. B10G11R11_UFLOAT_PACK32: 2D RT, mipmapped array, cube, and storage+RT. */
   {
      VkImageCreateInfo ci =
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1920, 1080, 4, color_rt);
      ci.arrayLayers = 4;
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->planes[0].layout.compressed);
      assert(!img->g17p_storage_decomp);
      check_gen9_r11g11b10_descriptors(&img->planes[0].layout);
      hk_DestroyImage(device, img_h, NULL);

      VkImageCreateInfo srt =
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 256, 256, 4, storage_rt);
      srt.arrayLayers = 6;
      srt.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
      assert(hk_CreateImage(device, &srt, NULL, &img_h) == VK_SUCCESS);
      img = hk_image_from_handle(img_h);
      assert(img->planes[0].layout.compressed);
      assert(img->g17p_storage_decomp);
      check_gen9_r11g11b10_descriptors(&img->planes[0].layout);
      hk_DestroyImage(device, img_h, NULL);

      /* HIC query reflects private compression for B10G11R11 colour targets. */
      assert(query_hic_compressed(env.pdev, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0,
                                  color_rt));
      assert(!query_hic_compressed(
         env.pdev, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0,
         color_rt | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT));

      /* ALIAS_BIT on storage+RT B10G11R11 compresses via lazy decompression. */
      {
         VkImageCreateInfo alias_ci =
            make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1, storage_rt);
         alias_ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         assert(hk_CreateImage(device, &alias_ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *aimg = hk_image_from_handle(img_h);
         assert(aimg->g17p_storage_decomp);
         assert(aimg->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* Negative exclusions for B10G11R11: 3D, MSAA, storage-only, host
       * transfer, disjoint. */
      VkImageCreateInfo negs[5] = {
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1, color_rt),
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1, color_rt),
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT),
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1,
                 color_rt | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT),
         make_ci(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 64, 64, 1, color_rt),
      };
      negs[0].imageType = VK_IMAGE_TYPE_3D;
      negs[0].extent.depth = 4;
      negs[1].samples = VK_SAMPLE_COUNT_2_BIT;
      negs[4].flags = VK_IMAGE_CREATE_DISJOINT_BIT;
      for (unsigned n = 0; n < ARRAY_SIZE(negs); ++n) {
         assert(hk_CreateImage(device, &negs[n], NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }
   }

   /* 2. Newly unlocked 1-4B sRGB / BGRA / A2R10G10B10_UINT color formats. */
   static const VkFormat new_color_fmts[] = {
      VK_FORMAT_R8_SRGB,
      VK_FORMAT_R8G8_SRGB,
      VK_FORMAT_B8G8R8A8_SNORM,
      VK_FORMAT_B8G8R8A8_UINT,
      VK_FORMAT_B8G8R8A8_SINT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(new_color_fmts); ++i) {
      VkImageCreateInfo ci = make_ci(new_color_fmts[i], 128, 128, 3, color_rt);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      VkImageCreateInfo ms = make_ci(new_color_fmts[i], 128, 128, 1, color_rt);
      ms.samples = VK_SAMPLE_COUNT_4_BIT;
      assert(hk_CreateImage(device, &ms, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      VkImageCreateInfo srt = make_ci(new_color_fmts[i], 128, 128, 2, storage_rt);
      assert(hk_CreateImage(device, &srt, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      hk_DestroyImage(device, img_h, NULL);

      assert(hk_can_compress_format(&env.dev->dev, new_color_fmts[i]));
   }

   /* 3. 16-byte single-level 3D volumes and 16-byte storage+RT. */
   {
      VkImageCreateInfo vol =
         make_ci(VK_FORMAT_R32G32B32A32_SFLOAT, 64, 64, 1, color_rt);
      vol.imageType = VK_IMAGE_TYPE_3D;
      vol.extent.depth = 8;
      vol.flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &vol, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      assert(hk_g17p_decompress_image_level_supported(VK_IMAGE_TYPE_3D, 1, 0));
      hk_DestroyImage(device, img_h, NULL);

      /* Mipmapped 3D and MSAA 16-byte remain uncompressed. */
      vol.mipLevels = 2;
      assert(hk_CreateImage(device, &vol, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      VkImageCreateInfo ms16 =
         make_ci(VK_FORMAT_R32G32B32A32_SFLOAT, 64, 64, 1, color_rt);
      ms16.samples = VK_SAMPLE_COUNT_2_BIT;
      assert(hk_CreateImage(device, &ms16, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      VkImageCreateInfo srt16 =
         make_ci(VK_FORMAT_R32G32B32A32_SFLOAT, 128, 128, 3, storage_rt);
      srt16.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                    VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
      assert(hk_CreateImage(device, &srt16, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 4. D16_UNORM_S8_UINT and standalone S8_UINT (ZLS + upload + stencilUsage). */
   {
      VkImageCreateInfo d16s8 =
         make_ci(VK_FORMAT_D16_UNORM_S8_UINT, 256, 256, 1, ds_rt);
      d16s8.arrayLayers = 4;
      d16s8.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                    VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &d16s8, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->plane_count == 2);
      assert(img->planes[0].layout.compressed);
      assert(img->planes[1].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      d16s8.samples = VK_SAMPLE_COUNT_4_BIT;
      assert(hk_CreateImage(device, &d16s8, NULL, &img_h) == VK_SUCCESS);
      img = hk_image_from_handle(img_h);
      assert(img->planes[0].layout.compressed);
      assert(!img->planes[1].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      assert(query_hic_compressed(env.pdev, VK_FORMAT_D16_UNORM_S8_UINT, 0,
                                  ds_rt));

      VkImageCreateInfo s8 = make_ci(VK_FORMAT_S8_UINT, 256, 256, 1, ds_rt);
      s8.arrayLayers = 4;
      s8.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                 VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT;
      assert(hk_CreateImage(device, &s8, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      assert(query_hic_compressed(env.pdev, VK_FORMAT_S8_UINT, 0, ds_rt));

      /* Standalone S8_UINT must honor VkImageStencilUsageCreateInfo when it
       * adds HOST_TRANSFER_BIT_EXT or STORAGE_BIT. */
      VkImageStencilUsageCreateInfo st_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = ds_rt | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
      };
      s8.pNext = &st_usage;
      assert(hk_CreateImage(device, &s8, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      st_usage.stencilUsage = ds_rt | VK_IMAGE_USAGE_STORAGE_BIT;
      assert(hk_CreateImage(device, &s8, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      /* Standalone S8_UINT graphics buffer-to-image upload planner accepts
       * single-level 2D and 2D arrays (plane_count == 1). */
      const struct hk_g17p_buffer_to_image_copy s8_copy = {
         .chip = chip,
         .format = VK_FORMAT_S8_UINT,
         .plane_format_renderable = true,
         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .image_type = VK_IMAGE_TYPE_2D,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .plane_count = 1,
         .mip_levels = 1,
         .array_layers = 4,
         .image_extent = {256, 256, 1},
         .aspect = VK_IMAGE_ASPECT_STENCIL_BIT,
         .mip_level = 0,
         .base_array_layer = 0,
         .layer_count = 4,
         .image_offset = {0, 0, 0},
         .copy_extent = {256, 256, 1},
      };
      assert(hk_g17p_buffer_to_image_copy_supported(&s8_copy));

      /* Standalone S8_UINT stays plain at 2x/4x MSAA and mipLevels > 1. */
      s8.pNext = NULL;
      s8.samples = VK_SAMPLE_COUNT_2_BIT;
      assert(hk_CreateImage(device, &s8, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      s8.samples = VK_SAMPLE_COUNT_1_BIT;
      s8.mipLevels = 2;
      assert(hk_CreateImage(device, &s8, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* 5. Preserved hardware-unsafe / contract-excluded cases. */
   {
      static const VkFormat excluded_fmts[] = {
         VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
         VK_FORMAT_R4G4B4A4_UNORM_PACK16,
         VK_FORMAT_A1R5G5B5_UNORM_PACK16,
         VK_FORMAT_R8G8B8_UNORM,
         VK_FORMAT_R32G32B32_SFLOAT,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(excluded_fmts); ++i) {
         VkImageCreateInfo ci = make_ci(excluded_fmts[i], 64, 64, 1, color_rt);
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* Global exclusions: STORAGE without COLOR_ATTACHMENT, HOST_TRANSFER,
       * DISJOINT, color FEEDBACK_LOOP, EXTERNAL_MEMORY, and SPARSE. */
      VkExternalMemoryImageCreateInfo ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      VkImageCreateInfo negs[5] = {
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT),
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                 color_rt | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT),
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, color_rt),
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                 color_rt | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT),
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, color_rt),
      };
      negs[2].flags = VK_IMAGE_CREATE_DISJOINT_BIT;
      negs[4].pNext = &ext;
      for (unsigned n = 0; n < ARRAY_SIZE(negs); ++n) {
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &negs[n], NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* Sparse images stay excluded from private, storage+RT, and shared
       * compression policies. */
      VkImageCreateInfo sparse =
         make_ci(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, color_rt);
      sparse.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      assert(!hk_hal200_compression_eligible(chip, 0, 0, &sparse, 0));
      assert(!hk_g17p_storage_rt_compression_eligible(chip, 0, &sparse));
      sparse.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
      assert(!hk_g17p_shared_compression_eligible(chip, 0, &sparse));
   }

   agx3b_env_finish(&env);
}

int
main(void)
{
   check_agx3b_chip_uniformity();
   check_agx3b_end_to_end(AGX_CHIP_G15S);
   check_agx3b_end_to_end(AGX_CHIP_G16G);
   check_agx3b_end_to_end(AGX_CHIP_G17P);
   return 0;
}
