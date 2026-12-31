/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The metadata tile indexing the G17P compute mip path writes with
 * (hk_g17p_metadata_tile_index) against libagx_fast_clear's index_metadata,
 * and against the metadata AIL allocates for each compressed level: every
 * tile of a level has its own word inside that level's metadata.
 */
#include "hk_agx3b_meta_copy_core.h"
#include "layout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

#define EXPECT(cond, ...)                                                      \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
         failures++;                                                           \
      }                                                                        \
   } while (0)

/* libagx/compression.cl index_metadata(), with a bit-by-bit interleave */
static uint32_t
reference_index(uint32_t x, uint32_t y, uint32_t width, uint32_t height)
{
   const uint32_t major = width > height ? x : y;
   const uint32_t minor = width < height ? width : height;
   uint32_t bits = 0;
   while ((1u << bits) < minor)
      bits++;
   const uint32_t mask = (1u << bits) - 1;

   uint32_t interleaved = 0;
   for (uint32_t i = 0; i < 16; ++i) {
      interleaved |= ((x & mask) >> i & 1) << (2 * i);
      interleaved |= ((y & mask) >> i & 1) << (2 * i + 1);
   }
   return interleaved + ((major & ~mask) << bits);
}

static void
check_grid(uint32_t width_tl, uint32_t height_tl)
{
   struct hk_g17p_metadata_grid grid;
   EXPECT(hk_g17p_metadata_grid_init(width_tl, height_tl, &grid),
          "grid %ux%u refused", width_tl, height_tl);
   for (uint32_t y = 0; y < height_tl; ++y) {
      for (uint32_t x = 0; x < width_tl; ++x) {
         const uint32_t got = hk_g17p_metadata_tile_index(&grid, x, y);
         const uint32_t want = reference_index(x, y, width_tl, height_tl);
         if (got != want) {
            EXPECT(false, "grid %ux%u tile (%u,%u): index %u, want %u",
                   width_tl, height_tl, x, y, got, want);
            return;
         }
      }
   }
}

/* Every logically compressed level of an RGBA8 image: distinct words, all
 * inside the level's own metadata. */
static void
check_layout(uint32_t width, uint32_t height)
{
   struct ail_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = util_logbase2(MAX2(width, height)) + 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .compressed = true,
   };
   ail_make_miptree(&layout);

   for (uint32_t l = 0; l < layout.levels; ++l) {
      if (!ail_is_level_logically_compressed(&layout, l))
         continue;

      const uint64_t end_B =
         l + 1 < layout.levels && ail_is_level_allocated_compressed(&layout, l + 1)
            ? layout.level_offsets_compressed_B[l + 1]
            : layout.compression_layer_stride_B;
      const uint32_t words =
         (uint32_t)((end_B - layout.level_offsets_compressed_B[l]) / 8);

      struct hk_g17p_metadata_grid grid;
      const uint32_t w_tl = ail_metadata_width_tl(&layout, l);
      const uint32_t h_tl = ail_metadata_height_tl(&layout, l);
      EXPECT(hk_g17p_metadata_grid_init(w_tl, h_tl, &grid),
             "%ux%u level %u: grid refused", width, height, l);

      uint8_t *seen = calloc(words, 1);
      for (uint32_t y = 0; y < h_tl; ++y) {
         for (uint32_t x = 0; x < w_tl; ++x) {
            const uint32_t index = hk_g17p_metadata_tile_index(&grid, x, y);
            if (index >= words || seen[index]) {
               EXPECT(false,
                      "%ux%u level %u tile (%u,%u): word %u of %u%s", width,
                      height, l, x, y, index, words,
                      index < words ? " written twice" : "");
               free(seen);
               return;
            }
            seen[index] = 1;
         }
      }
      free(seen);
   }
}

/* Which levels of common chains are stored compressed by a render pass */
static void
check_mip_split(void)
{
   EXPECT(hk_g17p_mip_level_through_pbe(1920, 1080),
          "3840x2160 level 1 should take a render pass");
   EXPECT(hk_g17p_mip_level_through_pbe(2048, 2048),
          "4096x4096 level 1 should take a render pass");
   EXPECT(hk_g17p_mip_level_through_pbe(1280, 720),
          "2560x1440 level 1 should take a render pass");
   EXPECT(hk_g17p_mip_level_through_pbe(960, 540),
          "1920x1080 level 1 should take a render pass");
   EXPECT(hk_g17p_mip_level_through_pbe(640, 360),
          "1280x720 level 1 should take a render pass");
   EXPECT(!hk_g17p_mip_level_through_pbe(480, 270),
          "1920x1080 level 2 should take compute");
   EXPECT(!hk_g17p_mip_level_through_pbe(256, 256),
          "512x512 level 1 should take compute");
   EXPECT(!hk_g17p_mip_level_through_pbe(1, 1), "1x1 should take compute");

   /* Exact 2x2 compressed levels stay in compute via compressed block-mip on
    * HAL200/AGX3B (G17P and G16G) at all sizes, while odd levels and AGX2
    * keep the raw-compute render-pass crossover. */
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 1280, 720, 640, 360),
          "G17P exact 2x2 640x360 should use compute block-mip");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 2560, 1440, 1280, 720),
          "G17P exact 2x2 1280x720 should use compute block-mip");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 2048, 2048, 1024, 1024),
          "G17P exact 2x2 1024x1024 should use compute block-mip");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 3840, 2160, 1920, 1080),
          "G17P exact 2x2 1920x1080 should use compute block-mip");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 4096, 4096, 2048, 2048),
          "G17P exact 2x2 2048x2048 should use compute block-mip");
   EXPECT(hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 1281, 720, 640, 360),
          "G17P odd 640x360 should keep render pass");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G17P, 961, 540, 480, 270),
          "G17P odd 480x270 below crossover should use raw compute");

   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G16G, 2048, 2048, 1024, 1024),
          "G16G exact 2x2 1024x1024 should use compute block-mip");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G16G, 4096, 4096, 2048, 2048),
          "G16G exact 2x2 2048x2048 should use compute block-mip");
   EXPECT(hk_compressed_mip_level_through_pbe(AGX_CHIP_G16G, 2049, 2048, 1024, 1024),
          "G16G odd 1024x1024 should keep render pass");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G16G, 2561, 1440, 1280, 720),
          "G16G odd 1280x720 below classic crossover should use raw compute");

   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G14G, 2048, 2048, 1024, 1024),
          "AGX2 exact 2x2 1024x1024 should use compute block-mip");
   EXPECT(hk_compressed_mip_level_through_pbe(AGX_CHIP_G14G, 2049, 2048, 1024, 1024),
          "AGX2 odd 1024x1024 should keep render pass");
   EXPECT(!hk_compressed_mip_level_through_pbe(AGX_CHIP_G14G, 1280, 720, 640, 360),
          "AGX2 640x360 should use compute");
}

/* A layer owns a complete metadata miptree, including 3D Z slots whose
 * higher levels are unused. Samples expand X/Y, never the layer count. */
static void
check_layered_layout(uint32_t width, uint32_t height, unsigned layers,
                     unsigned samples, unsigned levels, bool three_d)
{
   struct ail_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .sample_count_sa = samples,
      .levels = levels,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .compressed = true,
      .renderable = true,
      .mipmapped_z = three_d,
   };
   ail_make_miptree(&layout);

   unsigned a = (width * (samples == 4 ? 2 : 1) + 15) & ~15u;
   unsigned b = (height * (samples >= 2 ? 2 : 1) + 15) & ~15u;
   uint64_t stride = 0;
   unsigned allocated = 0;
   for (unsigned l = 0; l < levels && MAX2(a, b) >= 16; ++l) {
      const unsigned tw = MAX2(util_next_power_of_two(a), 16) / 16;
      const unsigned th = MAX2(util_next_power_of_two(b), 16) / 16;
      const uint64_t size = ((uint64_t)tw * th * 8 + 127) & ~UINT64_C(127);
      EXPECT(layout.level_offsets_compressed_B[l] == stride,
             "%ux%u, %ux, level %u: offset mismatch", width, height, samples,
             l);
      stride += size;
      a = (a + 1) / 2;
      b = (b + 1) / 2;
      allocated++;
   }
   EXPECT(layout.compression_layer_stride_B == stride,
          "%ux%u, %ux: metadata stride mismatch", width, height, samples);
   EXPECT(layout.size_B == layout.metadata_offset_B + layers * stride,
          "%ux%u, %ux, %u layers: metadata reserve mismatch", width, height,
          samples, layers);
   EXPECT(layers == 1 ||
             (layout.page_aligned_layers && layout.layer_stride_B % 16384 == 0),
          "renderable data layers must be page aligned");
   for (unsigned l = 0; l < allocated; ++l) {
      const unsigned valid_layers = three_d ? MAX2(layers >> l, 1) : layers;
      const uint64_t level_offset = layout.level_offsets_compressed_B[l];
      for (unsigned k = 0; k < valid_layers; ++k) {
         const uint64_t address =
            layout.metadata_offset_B + k * stride + level_offset;
         EXPECT(address % 128 == 0 && address < layout.size_B,
                "metadata layer/level outside allocation");
         EXPECT(k == 0 || address >= layout.metadata_offset_B + k * stride,
                "metadata layers overlap");
      }
   }
}

static void
check_layered_layouts(void)
{
   static const unsigned sizes[][2] = {
      {16, 16}, {17, 31}, {129, 127}, {300, 17}, {17, 4096}, {1920, 1080},
   };
   for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      const unsigned w = sizes[i][0], h = sizes[i][1];
      for (unsigned samples = 1; samples <= 4; samples *= 2) {
         check_layered_layout(w, h, 1, samples, 1, false);
         check_layered_layout(w, h, 6, samples, 1, false);
         check_layered_layout(w, h, 12, samples, 1, false);
      }
      const unsigned levels = util_logbase2(MAX2(w, h)) + 1;
      check_layered_layout(w, h, 12, 1, levels, false);
      check_layered_layout(w, h, 9, 1, levels, true);
   }
}

/* Exact 2x2 fast-path rounding in build_g17p_mip_shader() must match the
 * general fixed4 ties-toward-128 formula bit-for-bit across all 2x2 sums. */
static void
check_exact_2x2_rounding(void)
{
   for (uint32_t sum = 0; sum <= 4u * 255u; ++sum) {
      const uint32_t value = sum * 16384u;
      const uint32_t fixed4 = (value + 2048u) >> 12;
      const uint32_t ref_out = fixed4 >> 4;
      const uint32_t rem = fixed4 & 15u;
      const uint32_t up = rem > 8u || (rem == 8u && ref_out < 128u);
      const uint32_t want = ref_out + up;
      const uint32_t got = (sum + 2u - (sum >> 9)) >> 2;
      if (got != want) {
         EXPECT(false, "exact_2x2 sum %u: got %u, want %u", sum, got, want);
         return;
      }
   }
}

static uint32_t
compact_bits_8(uint32_t v)
{
   v &= 0x55u;
   v = (v | (v >> 1)) & 0x33u;
   return (v | (v >> 2)) & 0x0fu;
}

/* Verify that build_g17p_mip_shader()'s 16x16 Morton workgroup dispatch maps
 * 1:1 to 16x16 metadata tiles and matches AIL's 64x64 tiled element offset
 * for every pixel without spread_bits. */
static void
check_mip_16x16_tile64_morton(void)
{
   static const uint32_t dims[][2] = {
      {2560, 1440}, {1920, 1080}, {1280, 720}, {160, 90},
   };

   for (unsigned d = 0; d < sizeof(dims) / sizeof(dims[0]); ++d) {
      struct ail_layout layout = {
         .width_px = dims[d][0],
         .height_px = dims[d][1],
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = util_logbase2(MAX2(dims[d][0], dims[d][1])) + 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .compressed = true,
      };
      ail_make_miptree(&layout);

      for (uint32_t l = 1; l < layout.levels; ++l) {
         const uint32_t w = u_minify(layout.width_px, l);
         const uint32_t h = u_minify(layout.height_px, l);
         const uint32_t gx = DIV_ROUND_UP(w, 16u);
         const uint32_t gy = DIV_ROUND_UP(h, 16u);

         if (ail_is_level_logically_compressed(&layout, l)) {
            EXPECT(gx == ail_metadata_width_tl(&layout, l) &&
                      gy == ail_metadata_height_tl(&layout, l),
                   "%ux%u level %u: 16x16 groups (%ux%u) != metadata grid (%ux%u)",
                   dims[d][0], dims[d][1], l, gx, gy,
                   ail_metadata_width_tl(&layout, l),
                   ail_metadata_height_tl(&layout, l));
         }

         const struct ail_tile tile = layout.tilesize_el[l];
         if (tile.width_el != 64 || tile.height_el != 64)
            continue;

         struct hk_g17p_tile_address_config cfg;
         EXPECT(hk_g17p_tile_address_config_init(layout.stride_el[l],
                                                 tile.width_el, tile.height_el,
                                                 &cfg),
                "%ux%u level %u: tile config refused", dims[d][0], dims[d][1],
                l);

         /* Check full pixel coverage and address identity on levels up to
          * 320x180, and border/interior workgroups on larger levels. */
         const bool full_scan = w <= 320 && h <= 180;
         uint8_t *seen = full_scan ? calloc((size_t)w * h, 1) : NULL;
         for (uint32_t wy = 0; wy < gy; ++wy) {
            if (!full_scan && wy > 4 && wy + 2 < gy)
               continue;
            for (uint32_t wx = 0; wx < gx; ++wx) {
               if (!full_scan && wx > 4 && wx + 2 < gx)
                  continue;
               const uint32_t tile_idx =
                  (wy >> 2) * cfg.tiles_per_row + (wx >> 2);
               const uint32_t morton_hi =
                  ((wx & 1u) << 8) | ((wy & 1u) << 9) |
                  ((wx & 2u) << 9) | ((wy & 2u) << 10);
               for (uint32_t idx = 0; idx < 256u; ++idx) {
                  const uint32_t x = (wx << 4) | compact_bits_8(idx);
                  const uint32_t y = (wy << 4) | compact_bits_8(idx >> 1);
                  if (x >= w || y >= h)
                     continue;
                  const uint32_t got = (tile_idx << 12) | morton_hi | idx;
                  const uint32_t ref_tile =
                     (y >> 6) * cfg.tiles_per_row + (x >> 6);
                  const uint32_t ref_morton =
                     ail_space_bits(x & 63u) | (ail_space_bits(y & 63u) << 1);
                  const uint32_t want = (ref_tile << 12) | ref_morton;
                  if (got != want) {
                     EXPECT(false,
                            "%ux%u level %u (%u,%u): element %u, want %u",
                            dims[d][0], dims[d][1], l, x, y, got, want);
                     free(seen);
                     return;
                  }
                  if (seen)
                     seen[y * w + x]++;
               }
            }
         }
         if (seen) {
            for (uint32_t p = 0; p < w * h; ++p) {
               if (seen[p] != 1) {
                  EXPECT(false, "%ux%u level %u pixel %u hit %u times",
                         dims[d][0], dims[d][1], l, p, seen[p]);
                  free(seen);
                  return;
               }
            }
            free(seen);
         }
      }
   }
}

static void
check_g18g_meta_copy_admission(void)
{
   const struct hk_g17p_buffer_to_image_copy comp = {
      .chip = AGX_CHIP_G18G,
      .format = VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
      .plane_format_renderable = false,
      .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .image_type = VK_IMAGE_TYPE_3D,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .plane_count = 1,
      .mip_levels = 1,
      .array_layers = 1,
      .image_extent = {16, 16, 4},
      .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
      .mip_level = 0,
      .base_array_layer = 0,
      .layer_count = 1,
      .image_offset = {0, 0, 0},
      .copy_extent = {16, 16, 4},
   };
   struct hk_g17p_compressed_copy_plan plan;
   EXPECT(hk_g17p_compressed_buffer_to_image_copy_plan(&comp, 0, 16384, &plan),
          "G18G compressed 3D buffer-to-image plan refused");

   struct hk_g17p_buffer_to_image_copy color = comp;
   color.format = VK_FORMAT_R8G8B8A8_UNORM;
   color.plane_format_renderable = true;
   EXPECT(hk_g17p_buffer_to_image_copy_supported(&color),
          "G18G graphics buffer-to-image copy refused");

   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {16, 16, 4},
   };
   VkImageCopy2 slice;
   EXPECT(hk_g17p_image_copy_slice(AGX_CHIP_G18G, VK_IMAGE_TYPE_3D,
                                   VK_IMAGE_TYPE_3D, 4, 4, &region, 2, &slice) &&
             slice.extent.depth == 1 && slice.srcOffset.z == 2 &&
             slice.dstOffset.z == 2,
          "G18G 3D image copy slice helper refused");

   /* AGX2 admits B10G11R11_UFLOAT_PACK32 in the bit-exact compressed R11
    * transfer path while continuing to refuse other AGX2 formats here. */
   struct hk_g17p_buffer_to_image_copy agx2_r11 = color;
   agx2_r11.chip = AGX_CHIP_G14G;
   agx2_r11.image_type = VK_IMAGE_TYPE_2D;
   agx2_r11.image_extent = (VkExtent3D){64, 64, 1};
   agx2_r11.copy_extent = (VkExtent3D){64, 64, 1};
   agx2_r11.array_layers = 2;
   agx2_r11.layer_count = 2;
   agx2_r11.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   EXPECT(hk_g17p_buffer_to_image_copy_supported(&agx2_r11),
          "AGX2 B10G11R11 buffer-to-image copy refused");
   agx2_r11.image_type = VK_IMAGE_TYPE_3D;
   agx2_r11.array_layers = 1;
   agx2_r11.layer_count = 1;
   EXPECT(!hk_g17p_buffer_to_image_copy_supported(&agx2_r11),
          "AGX2 3D B10G11R11 unexpectedly accepted");
   agx2_r11.image_type = VK_IMAGE_TYPE_2D;
   agx2_r11.array_layers = 2;
   agx2_r11.layer_count = 2;
   agx2_r11.format = VK_FORMAT_R8G8B8A8_UNORM;
   EXPECT(!hk_g17p_buffer_to_image_copy_supported(&agx2_r11),
          "AGX2 non-B10G11R11 unexpectedly accepted");
   EXPECT(hk_g17p_image_copy_slice(AGX_CHIP_G14G, VK_IMAGE_TYPE_3D,
                                   VK_IMAGE_TYPE_3D, 4, 4, &region, 2, &slice) &&
             slice.extent.depth == 1 && slice.srcOffset.z == 2 &&
             slice.dstOffset.z == 2,
          "AGX2 image copy slice helper refused");

   const VkImageCopy2 array_1d_2d = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 4},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 4},
      .extent = {16, 1, 1},
   };
   EXPECT(hk_g17p_image_copy_slice(AGX_CHIP_G14G, VK_IMAGE_TYPE_1D,
                                   VK_IMAGE_TYPE_2D, 4, 4, &array_1d_2d, 3,
                                   &slice) &&
             slice.extent.depth == 1 &&
             slice.srcSubresource.baseArrayLayer == 4 &&
             slice.srcSubresource.layerCount == 1 &&
             slice.dstSubresource.baseArrayLayer == 5 &&
             slice.dstSubresource.layerCount == 1,
          "AGX2 1D_ARRAY -> 2D_ARRAY image copy slice refused");
   EXPECT(hk_g17p_image_copy_slice(AGX_CHIP_G14G, VK_IMAGE_TYPE_2D,
                                   VK_IMAGE_TYPE_1D, 4, 4, &array_1d_2d, 2,
                                   &slice) &&
             slice.srcSubresource.baseArrayLayer == 3 &&
             slice.dstSubresource.baseArrayLayer == 4,
          "AGX2 2D_ARRAY -> 1D_ARRAY image copy slice refused");
   EXPECT(hk_g17p_image_copy_slice(AGX_CHIP_G18G, VK_IMAGE_TYPE_1D,
                                   VK_IMAGE_TYPE_2D, 4, 4, &array_1d_2d, 1,
                                   &slice) &&
             slice.srcSubresource.baseArrayLayer == 2 &&
             slice.dstSubresource.baseArrayLayer == 3,
          "G18G 1D_ARRAY -> 2D_ARRAY image copy slice refused");
   EXPECT(!hk_g17p_image_copy_slice(AGX_CHIP_G14G, VK_IMAGE_TYPE_1D,
                                    VK_IMAGE_TYPE_2D, 4, 2, &array_1d_2d, 0,
                                    &slice),
          "mismatched 1D_ARRAY -> 2D_ARRAY layer count accepted");
}

static void
check_resolve_slice(void)
{
   /* Multi-layer 2D array resolve on native AGX3: splits into single-layer
    * passes. The sample count comes from srcSubresource.layerCount. */
   const VkImageResolve2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 3},
      .srcOffset = {0, 0, 0},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 3},
      .dstOffset = {0, 0, 0},
      .extent = {64, 64, 1},
   };
   VkImageResolve2 out;

   EXPECT(hk_g17p_image_resolve_slice(AGX_CHIP_G16G, VK_IMAGE_TYPE_2D,
                                      VK_IMAGE_TYPE_2D, 3, 3, &region, 0,
                                      &out) &&
             out.srcSubresource.baseArrayLayer == 2 &&
             out.srcSubresource.layerCount == 1 &&
             out.dstSubresource.baseArrayLayer == 2 &&
             out.dstSubresource.layerCount == 1 &&
             out.extent.width == 64 && out.extent.height == 64,
          "G16G resolve slice helper refused slice 0");

   EXPECT(hk_g17p_image_resolve_slice(AGX_CHIP_G17P, VK_IMAGE_TYPE_2D,
                                      VK_IMAGE_TYPE_2D, 5, 5, &region, 2,
                                      &out) &&
             out.srcSubresource.baseArrayLayer == 4 &&
             out.srcSubresource.layerCount == 1 &&
             out.dstSubresource.baseArrayLayer == 4 &&
             out.dstSubresource.layerCount == 1,
          "G17P resolve slice helper refused slice 2");

   /* Non-native-AGX3 chips, 3D image types, mismatched layer counts and
    * out-of-range slices are refused. */
   EXPECT(!hk_g17p_image_resolve_slice(AGX_CHIP_G13G, VK_IMAGE_TYPE_2D,
                                       VK_IMAGE_TYPE_2D, 3, 3, &region, 0,
                                       &out),
          "AGX2 should refuse resolve slice helper");
   EXPECT(!hk_g17p_image_resolve_slice(AGX_CHIP_G17P, VK_IMAGE_TYPE_3D,
                                       VK_IMAGE_TYPE_2D, 3, 3, &region, 0,
                                       &out),
          "3D source should refuse resolve slice helper");
   EXPECT(!hk_g17p_image_resolve_slice(AGX_CHIP_G17P, VK_IMAGE_TYPE_2D,
                                       VK_IMAGE_TYPE_2D, 3, 4, &region, 0,
                                       &out),
          "mismatched layer counts should refuse resolve slice helper");
   EXPECT(!hk_g17p_image_resolve_slice(AGX_CHIP_G17P, VK_IMAGE_TYPE_2D,
                                       VK_IMAGE_TYPE_2D, 3, 3, &region, 3,
                                       &out),
          "slice past layer count should refuse resolve slice helper");

   /* Non-zero z offsets are refused: VkImageResolve addresses 2D arrays
    * through baseArrayLayer, not z. */
   VkImageResolve2 bad_z_src = region;
   bad_z_src.srcOffset.z = 1;
   EXPECT(!hk_g17p_image_resolve_slice(AGX_CHIP_G17P, VK_IMAGE_TYPE_2D,
                                       VK_IMAGE_TYPE_2D, 3, 3, &bad_z_src, 0,
                                       &out),
          "non-zero srcOffset.z should refuse resolve slice helper");
}

static void
check_r11_422_element_plan(void)
{
   static const VkFormat yuv_fmts[] = {
      VK_FORMAT_G8B8G8R8_422_UNORM,
      VK_FORMAT_B8G8R8G8_422_UNORM,
   };

   for (unsigned i = 0; i < sizeof(yuv_fmts) / sizeof(yuv_fmts[0]); ++i) {
      const VkImageCopy2 r11_to_422 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {5, 7, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {6, 5, 0},
         .extent = {37, 29, 1},
      };
      struct hk_g17p_image_copy_element_plan plan;
      EXPECT(hk_g17p_image_copy_element_plan(
                VK_FORMAT_B10G11R11_UFLOAT_PACK32, yuv_fmts[i], &r11_to_422,
                &plan) &&
                plan.block_size_B == 4 && plan.src_x_el == 5 &&
                plan.src_y_el == 7 && plan.dst_x_el == 3 &&
                plan.dst_y_el == 5 && plan.width_el == 37 &&
                plan.height_el == 29,
             "B10G11R11 -> 422 element plan mismatch");

      const VkImageCopy2 yuv_to_r11 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {6, 5, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {5, 7, 0},
         .extent = {74, 29, 1},
      };
      EXPECT(hk_g17p_image_copy_element_plan(
                yuv_fmts[i], VK_FORMAT_B10G11R11_UFLOAT_PACK32, &yuv_to_r11,
                &plan) &&
                plan.block_size_B == 4 && plan.src_x_el == 3 &&
                plan.src_y_el == 5 && plan.dst_x_el == 5 &&
                plan.dst_y_el == 7 && plan.width_el == 37 &&
                plan.height_el == 29,
             "422 -> B10G11R11 element plan mismatch");
   }
}

static void
check_fp16_mip_blit_core(void)
{
   /* UNORM8x4 stays admitted on both AGX2 and native AGX3; R16G16B16A16_SFLOAT
    * is native AGX3 (HAL200/Gen9) only. */
   EXPECT(hk_g17p_mip_blit_format_supported(AGX_CHIP_G17P,
                                            VK_FORMAT_R8G8B8A8_UNORM),
          "G17P RGBA8_UNORM mip blit should be supported");
   EXPECT(hk_g17p_mip_blit_format_supported(AGX_CHIP_G17P,
                                            VK_FORMAT_B8G8R8A8_UNORM),
          "G17P BGRA8_UNORM mip blit should be supported");
   EXPECT(hk_g17p_mip_blit_format_supported(AGX_CHIP_G17P,
                                            VK_FORMAT_R16G16B16A16_SFLOAT),
          "G17P R16G16B16A16_SFLOAT mip blit should be supported");
   EXPECT(hk_g17p_mip_blit_format_supported(AGX_CHIP_G16G,
                                            VK_FORMAT_R16G16B16A16_SFLOAT),
          "G16G R16G16B16A16_SFLOAT mip blit should be supported");
   EXPECT(!hk_g17p_mip_blit_format_supported(AGX_CHIP_G14G,
                                             VK_FORMAT_R16G16B16A16_SFLOAT),
          "AGX2 must not admit R16G16B16A16_SFLOAT mip blit");
   EXPECT(!hk_g17p_mip_blit_format_supported(AGX_CHIP_G17G,
                                             VK_FORMAT_R16G16B16A16_SFLOAT),
          "M5/Gen10 must not admit G17P R16G16B16A16_SFLOAT mip blit");
   EXPECT(!hk_g17p_mip_blit_format_supported(AGX_CHIP_G18G,
                                             VK_FORMAT_R16G16B16A16_SFLOAT),
          "G18G must not admit G17P R16G16B16A16_SFLOAT mip blit");
   EXPECT(!hk_g17p_mip_blit_format_supported(AGX_CHIP_G17P,
                                             VK_FORMAT_R32G32B32A32_SFLOAT),
          "R32G32B32A32_SFLOAT mip blit must be rejected");
   EXPECT(!hk_g17p_mip_blit_format_supported(AGX_CHIP_G17P,
                                             VK_FORMAT_R16G16_SFLOAT),
          "R16G16_SFLOAT mip blit must be rejected");

   /* Format-aware PBE crossover: R16G16B16A16_SFLOAT keeps compute below
    * HK_G17P_MIP_PBE_MIN_TEXELS (e.g. 1x1..256x256 cubemap mips) and falls
    * back to a render pass at or above the crossover (e.g. 512x512). */
   EXPECT(!hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R16G16B16A16_SFLOAT, 512, 512, 256, 256),
          "G17P FP16 256x256 exact 2x2 should run in compute");
   EXPECT(!hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R16G16B16A16_SFLOAT, 256, 256, 128, 128),
          "G17P FP16 128x128 exact 2x2 should run in compute");
   EXPECT(!hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R16G16B16A16_SFLOAT, 3, 3, 1, 1),
          "G17P FP16 1x1 odd should run in compute");
   EXPECT(hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R16G16B16A16_SFLOAT, 1024, 1024, 512,
             512),
          "G17P FP16 512x512 compressed level should stay on render pass");
   EXPECT(hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R16G16B16A16_SFLOAT, 1280, 720, 640, 360),
          "G17P FP16 640x360 compressed level should stay on render pass");
   EXPECT(!hk_g17p_compressed_mip_level_through_pbe_format(
             AGX_CHIP_G17P, VK_FORMAT_R8G8B8A8_UNORM, 1024, 1024, 512, 512),
          "G17P RGBA8 exact 2x2 512x512 should keep compute block-mip");

   /* Gen9 8-byte uncompressed metadata tile mode and 16x16 metadata grid for
    * compressed R16G16B16A16_FLOAT cubemap mip chains. */
   EXPECT(ail_subtile_uncompressed_mode(PIPE_FORMAT_R16G16B16A16_FLOAT) ==
             AIL_COMP_UNCOMPRESSED_8_16,
          "R16G16B16A16_FLOAT must use AIL_COMP_UNCOMPRESSED_8_16");
   EXPECT(ail_tile_mode_uncompressed(PIPE_FORMAT_R16G16B16A16_FLOAT) ==
             UINT64_C(0xffffffffffffffff),
          "R16G16B16A16_FLOAT replicated tile mode must be 0xffffffffffffffff");

   static const uint32_t fp16_sizes[][2] = {
      {256, 256}, {512, 512}, {257, 129}, {129, 65}, {33, 17},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fp16_sizes); ++i) {
      struct ail_layout layout = {
         .width_px = fp16_sizes[i][0],
         .height_px = fp16_sizes[i][1],
         .depth_px = 6,
         .sample_count_sa = 1,
         .levels = util_logbase2(MAX2(fp16_sizes[i][0], fp16_sizes[i][1])) + 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R16G16B16A16_FLOAT,
         .compressed = true,
         .renderable = true,
      };
      ail_make_miptree(&layout);
      const struct ail_tile mt = ail_metadata_tile(&layout);
      EXPECT(mt.width_el == 16 && mt.height_el == 16,
             "Gen9 FP16 metadata tile must be 16x16");

      for (uint32_t l = 0; l < layout.levels; ++l) {
         if (!ail_is_level_logically_compressed(&layout, l))
            continue;
         const uint32_t w_tl = ail_metadata_width_tl(&layout, l);
         const uint32_t h_tl = ail_metadata_height_tl(&layout, l);
         EXPECT(w_tl == DIV_ROUND_UP(u_minify(layout.width_px, l), 16) &&
                   h_tl == DIV_ROUND_UP(u_minify(layout.height_px, l), 16),
                "FP16 metadata tile grid mismatch");
         struct hk_g17p_metadata_grid grid;
         EXPECT(hk_g17p_metadata_grid_init(w_tl, h_tl, &grid),
                "FP16 metadata grid init failed");
      }
   }
}

static void
check_comp_src_copy_core(void)
{
   static const struct {
      VkFormat src_vk;
      enum pipe_format src_pipe;
      enum hk_g17p_comp_src_copy_mode mode;
      VkFormat view_vk;
      enum pipe_format view_pipe;
      uint32_t block_B;
   } admitted[] = {
      {VK_FORMAT_R8_UNORM, PIPE_FORMAT_R8_UNORM, HK_G17P_COMP_SRC_COPY_R8,
       VK_FORMAT_R8_UINT, PIPE_FORMAT_R8_UINT, 1},
      {VK_FORMAT_R8_SRGB, PIPE_FORMAT_R8_SRGB, HK_G17P_COMP_SRC_COPY_R8,
       VK_FORMAT_R8_UINT, PIPE_FORMAT_R8_UINT, 1},
      {VK_FORMAT_R8G8_SNORM, PIPE_FORMAT_R8G8_SNORM, HK_G17P_COMP_SRC_COPY_R8G8,
       VK_FORMAT_R8G8_UINT, PIPE_FORMAT_R8G8_UINT, 2},
      {VK_FORMAT_R16_SFLOAT, PIPE_FORMAT_R16_FLOAT, HK_G17P_COMP_SRC_COPY_R16,
       VK_FORMAT_R16_UINT, PIPE_FORMAT_R16_UINT, 2},
      {VK_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_R8G8B8A8_SRGB,
       HK_G17P_COMP_SRC_COPY_R8G8B8A8, VK_FORMAT_R8G8B8A8_UINT,
       PIPE_FORMAT_R8G8B8A8_UINT, 4},
      {VK_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM,
       HK_G17P_COMP_SRC_COPY_R8G8B8A8, VK_FORMAT_R8G8B8A8_UINT,
       PIPE_FORMAT_R8G8B8A8_UINT, 4},
      {VK_FORMAT_A8B8G8R8_SRGB_PACK32, PIPE_FORMAT_R8G8B8A8_SRGB,
       HK_G17P_COMP_SRC_COPY_R8G8B8A8, VK_FORMAT_R8G8B8A8_UINT,
       PIPE_FORMAT_R8G8B8A8_UINT, 4},
      {VK_FORMAT_R16G16_SFLOAT, PIPE_FORMAT_R16G16_FLOAT,
       HK_G17P_COMP_SRC_COPY_R16G16, VK_FORMAT_R16G16_UINT,
       PIPE_FORMAT_R16G16_UINT, 4},
      {VK_FORMAT_R32_SFLOAT, PIPE_FORMAT_R32_FLOAT, HK_G17P_COMP_SRC_COPY_R32,
       VK_FORMAT_R32_UINT, PIPE_FORMAT_R32_UINT, 4},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, PIPE_FORMAT_R10G10B10A2_UNORM,
       HK_G17P_COMP_SRC_COPY_R10G10B10A2, VK_FORMAT_A2B10G10R10_UINT_PACK32,
       PIPE_FORMAT_R10G10B10A2_UINT, 4},
      {VK_FORMAT_A2R10G10B10_UNORM_PACK32, PIPE_FORMAT_B10G10R10A2_UNORM,
       HK_G17P_COMP_SRC_COPY_R10G10B10A2, VK_FORMAT_A2B10G10R10_UINT_PACK32,
       PIPE_FORMAT_R10G10B10A2_UINT, 4},
      {VK_FORMAT_R16G16B16A16_SFLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
       HK_G17P_COMP_SRC_COPY_R16G16B16A16, VK_FORMAT_R16G16B16A16_UINT,
       PIPE_FORMAT_R16G16B16A16_UINT, 8},
      {VK_FORMAT_R32G32_SFLOAT, PIPE_FORMAT_R32G32_FLOAT,
       HK_G17P_COMP_SRC_COPY_R32G32, VK_FORMAT_R32G32_UINT,
       PIPE_FORMAT_R32G32_UINT, 8},
      {VK_FORMAT_R32G32B32A32_SFLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
       HK_G17P_COMP_SRC_COPY_R32G32B32A32, VK_FORMAT_R32G32B32A32_UINT,
       PIPE_FORMAT_R32G32B32A32_UINT, 16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(admitted); ++i) {
      enum hk_g17p_comp_src_copy_mode mode = HK_G17P_COMP_SRC_COPY_UNSUPPORTED;
      VkFormat view = VK_FORMAT_UNDEFINED;
      uint32_t block_B = 0;
      EXPECT(hk_g17p_comp_src_copy_format(admitted[i].src_vk, &mode, &view,
                                          &block_B),
             "comp_src_copy_format refused admitted format index %u", i);
      EXPECT(mode == admitted[i].mode && view == admitted[i].view_vk &&
                block_B == admitted[i].block_B,
             "comp_src_copy_format mismatch for index %u", i);
      EXPECT(ail_formats_compatible(admitted[i].src_pipe,
                                    admitted[i].view_pipe),
             "comp_src_copy view format not AIL-compatible for index %u", i);
      EXPECT(util_format_get_blocksize(admitted[i].src_pipe) == block_B &&
                util_format_get_blocksize(admitted[i].view_pipe) == block_B,
             "comp_src_copy blocksize mismatch for index %u", i);
   }

   static const VkFormat rejected[] = {
      VK_FORMAT_UNDEFINED,
      VK_FORMAT_R5G6B5_UNORM_PACK16,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D24_UNORM_S8_UINT,
      VK_FORMAT_S8_UINT,
      VK_FORMAT_BC7_UNORM_BLOCK,
      VK_FORMAT_R8G8B8_UNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rejected); ++i) {
      enum hk_g17p_comp_src_copy_mode mode = HK_G17P_COMP_SRC_COPY_R32;
      VkFormat view = VK_FORMAT_R32_UINT;
      uint32_t block_B = 4;
      EXPECT(!hk_g17p_comp_src_copy_format(rejected[i], &mode, &view, &block_B),
             "comp_src_copy_format must reject format index %u", i);
      EXPECT(mode == HK_G17P_COMP_SRC_COPY_UNSUPPORTED &&
                view == VK_FORMAT_UNDEFINED && block_B == 0,
             "rejected format must zero outputs for index %u", i);
   }

   /* VA overlap checks: disjoint, adjacent, overlapping, invalid, overflow. */
   EXPECT(!hk_g17p_va_ranges_overlap(0x1000, 0x1000, 0x2000, 0x1000),
          "adjacent ranges must not overlap");
   EXPECT(!hk_g17p_va_ranges_overlap(0x3000, 0x1000, 0x1000, 0x1000),
          "disjoint ranges must not overlap");
   EXPECT(hk_g17p_va_ranges_overlap(0x1000, 0x1000, 0x1000, 0x1000),
          "identical ranges must overlap");
   EXPECT(hk_g17p_va_ranges_overlap(0x1000, 0x2000, 0x2000, 0x1000),
          "partial overlap must be detected");
   EXPECT(hk_g17p_va_ranges_overlap(0x1000, 0x4000, 0x2000, 0x1000),
          "contained range must overlap");
   EXPECT(hk_g17p_va_ranges_overlap(0, 0x1000, 0x2000, 0x1000),
          "zero address must fail closed as overlapping");
   EXPECT(hk_g17p_va_ranges_overlap(0x1000, 0, 0x2000, 0x1000),
          "zero size must fail closed as overlapping");
   EXPECT(hk_g17p_va_ranges_overlap(UINT64_MAX - 0x10, 0x100, 0x2000, 0x1000),
          "64-bit overflow must fail closed as overlapping");

   /* Compressed-source -> uncompressed-destination compute copy applies across
    * every admitted AGX3 family (Gen9/HAL200, M5/AGX3C, M6/AGX3D), while AGX2
    * keeps its compute imageblock copy path and unadmitted parts fail closed. */
   static const enum agx_chip agx3_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G17D,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      EXPECT(hk_agx3_comp_src_copy_chip_supported(agx3_chips[i]),
             "comp_src_copy must admit AGX3 chip index %u", i);
   }
   static const enum agx_chip rejected_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G13X,
      AGX_CHIP_G14G,
      AGX_CHIP_G14X,
      AGX_CHIP_G17A,
      AGX_CHIP_UNKNOWN,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rejected_chips); ++i) {
      EXPECT(!hk_agx3_comp_src_copy_chip_supported(rejected_chips[i]),
             "comp_src_copy must exclude non-AGX3/unadmitted chip index %u", i);
   }
}

static void
check_raw_resolve_unorm8x4_formats(void)
{
   static const VkFormat admitted[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_A8B8G8R8_UNORM_PACK32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(admitted); ++i) {
      EXPECT(hk_raw_resolve_unorm8x4_format_supported(admitted[i]),
             "raw_resolve_unorm8x4 must admit format index %u", i);
   }

   static const VkFormat rejected[] = {
      VK_FORMAT_UNDEFINED,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_A8B8G8R8_SRGB_PACK32,
      VK_FORMAT_R8G8B8A8_SNORM,
      VK_FORMAT_R8G8B8A8_UINT,
      VK_FORMAT_R8G8B8A8_SINT,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8_UNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rejected); ++i) {
      EXPECT(!hk_raw_resolve_unorm8x4_format_supported(rejected[i]),
             "raw_resolve_unorm8x4 must reject format index %u", i);
   }
}

/* Verify strict VUID-VkCopyBufferToImageInfo2-dstImage-07975 validation stays
 * intact in the core planners while the bounded unaligned-compat planners
 * accept spec-invalid unaligned offsets (such as stock RTX Remix / HL2 RTX
 * streaming .rtex.dds staging uploads with a 148-byte DDS+DX10 header) without
 * weakening extent, stride, or buffer-size bounds checks. */
static void
check_unaligned_buffer_offset_compat_planners(void)
{
   static const struct {
      const char *name;
      VkFormat format;
      uint32_t block_B;
      uint32_t w, h;
      uint64_t offsets[5];
      uint32_t row_lens[5];
      uint32_t expected_blocks_x[5];
      uint32_t expected_blocks_y[5];
   } hl2rtx_cases[] = {
      {
         "BC7 16x16 5-mip (1024+148)",
         VK_FORMAT_BC7_UNORM_BLOCK, 16, 16, 16,
         { 1172, 1428, 1492, 1508, 1524 },
         { 16, 8, 4, 4, 4 },
         { 4, 2, 1, 1, 1 },
         { 4, 2, 1, 1, 1 },
      },
      {
         "BC5 16x16 5-mip (5120+148)",
         VK_FORMAT_BC5_UNORM_BLOCK, 16, 16, 16,
         { 5268, 5524, 5588, 5604, 5620 },
         { 16, 8, 4, 4, 4 },
         { 4, 2, 1, 1, 1 },
         { 4, 2, 1, 1, 1 },
      },
      {
         "BC4 16x16 5-mip (10752+148)",
         VK_FORMAT_BC4_UNORM_BLOCK, 8, 16, 16,
         { 10900, 11028, 11060, 11068, 11076 },
         { 16, 8, 4, 4, 4 },
         { 4, 2, 1, 1, 1 },
         { 4, 2, 1, 1, 1 },
      },
      {
         "BC7 16x8 5-mip (18944+148)",
         VK_FORMAT_BC7_UNORM_BLOCK, 16, 16, 8,
         { 19092, 19220, 19252, 19268, 19284 },
         { 16, 8, 4, 4, 4 },
         { 4, 2, 1, 1, 1 },
         { 2, 1, 1, 1, 1 },
      },
   };

   const uint64_t buf_va = 0x10000000ull;
   const uint64_t dst_va = 0x20000000ull;

   for (unsigned c = 0; c < ARRAY_SIZE(hl2rtx_cases); ++c) {
      for (uint32_t mip = 0; mip < 5; ++mip) {
         const uint32_t mw = (hl2rtx_cases[c].w >> mip) ? (hl2rtx_cases[c].w >> mip) : 1;
         const uint32_t mh = (hl2rtx_cases[c].h >> mip) ? (hl2rtx_cases[c].h >> mip) : 1;
         const uint64_t off = hl2rtx_cases[c].offsets[mip];
         const uint64_t expected_span =
            (uint64_t)hl2rtx_cases[c].expected_blocks_x[mip] *
            hl2rtx_cases[c].expected_blocks_y[mip] * hl2rtx_cases[c].block_B;

         const struct hk_g17p_buffer_to_image_copy b2i = {
            .chip = AGX_CHIP_G17P,
            .format = hl2rtx_cases[c].format,
            .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image_type = VK_IMAGE_TYPE_2D,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .plane_count = 1,
            .mip_levels = 5,
            .array_layers = 1,
            .image_extent = { hl2rtx_cases[c].w, hl2rtx_cases[c].h, 1 },
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mip_level = mip,
            .base_array_layer = 0,
            .layer_count = 1,
            .image_offset = { 0, 0, 0 },
            .copy_extent = { mw, mh, 1 },
            .buffer_row_length = hl2rtx_cases[c].row_lens[mip],
            .buffer_image_height = 0,
         };
         struct hk_g17p_buffer_to_image_copy i2b = b2i;
         i2b.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

         struct hk_g17p_compressed_copy_plan plan;
         /* Strict planners must continue rejecting block-unaligned offsets. */
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan(
                   &b2i, off, off + expected_span + 64, &plan),
                "%s mip %u: strict B2I planner must reject unaligned offset %llu",
                hl2rtx_cases[c].name, mip, (unsigned long long)off);
         EXPECT(!hk_g17p_compressed_image_to_buffer_copy_plan(
                   &i2b, off, off + expected_span + 64, &plan),
                "%s mip %u: strict I2B planner must reject unaligned offset %llu",
                hl2rtx_cases[c].name, mip, (unsigned long long)off);

         /* Aligned control offset must continue passing strict planners. */
         const uint64_t aligned_off = off - 148;
         EXPECT(hk_g17p_compressed_buffer_to_image_copy_plan(
                   &b2i, aligned_off, aligned_off + expected_span, &plan),
                "%s mip %u: strict B2I planner rejected aligned control",
                hl2rtx_cases[c].name, mip);
         EXPECT(hk_copy_image_width_variant(
                   plan.block_size_B, buf_va + aligned_off,
                   (uint32_t)plan.buffer_row_stride_B, dst_va, 0) ==
                   (hl2rtx_cases[c].block_B == 16 ? 5u : 4u),
                "%s mip %u: aligned control must keep wide copy variant",
                hl2rtx_cases[c].name, mip);

         /* Bounded compat planners accept the exact tight-fit unaligned span
          * and route to general byte-safe variant 0. */
         EXPECT(hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &b2i, off, off + expected_span, &plan),
                "%s mip %u: compat B2I planner rejected valid unaligned offset",
                hl2rtx_cases[c].name, mip);
         EXPECT(plan.block_size_B == hl2rtx_cases[c].block_B &&
                   plan.blocks_x == hl2rtx_cases[c].expected_blocks_x[mip] &&
                   plan.blocks_y == hl2rtx_cases[c].expected_blocks_y[mip] &&
                   plan.buffer_span_B == expected_span,
                "%s mip %u: compat B2I plan geometry mismatch",
                hl2rtx_cases[c].name, mip);
         EXPECT(hk_copy_image_width_variant(
                   plan.block_size_B, buf_va + off,
                   (uint32_t)plan.buffer_row_stride_B, dst_va, 0) == 0,
                "%s mip %u: unaligned B2I must select general variant 0",
                hl2rtx_cases[c].name, mip);

         EXPECT(hk_g17p_compressed_image_to_buffer_copy_plan_unaligned_compat(
                   &i2b, off, off + expected_span, &plan),
                "%s mip %u: compat I2B planner rejected valid unaligned offset",
                hl2rtx_cases[c].name, mip);
         EXPECT(plan.buffer_span_B == expected_span,
                "%s mip %u: compat I2B span mismatch", hl2rtx_cases[c].name,
                mip);
         EXPECT(hk_copy_image_width_variant(
                   plan.block_size_B, dst_va, 0, buf_va + off,
                   (uint32_t)plan.buffer_row_stride_B) == 0,
                "%s mip %u: unaligned I2B must select general variant 0",
                hl2rtx_cases[c].name, mip);

         /* Off-by-1 OOB and overflow offsets must still be rejected. */
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &b2i, off, off + expected_span - 1, &plan),
                "%s mip %u: compat B2I accepted off-by-1 OOB",
                hl2rtx_cases[c].name, mip);
         EXPECT(!hk_g17p_compressed_image_to_buffer_copy_plan_unaligned_compat(
                   &i2b, off, off + expected_span - 1, &plan),
                "%s mip %u: compat I2B accepted off-by-1 OOB",
                hl2rtx_cases[c].name, mip);
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &b2i, UINT64_MAX, UINT64_MAX, &plan),
                "%s mip %u: compat B2I accepted UINT64_MAX offset",
                hl2rtx_cases[c].name, mip);
      }
   }

   /* Odd byte-aligned offsets (3, 17) across compressed & uncompressed
    * formats, plus strict rejection of invalid rowLength / imageHeight / OOB. */
   const uint64_t odd_offsets[] = { 3, 17 };
   const VkFormat comp_fmts[] = {
      VK_FORMAT_BC4_UNORM_BLOCK,
      VK_FORMAT_BC5_UNORM_BLOCK,
      VK_FORMAT_BC7_UNORM_BLOCK,
      VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
      VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
   };
   for (unsigned f = 0; f < ARRAY_SIZE(comp_fmts); ++f) {
      for (unsigned o = 0; o < ARRAY_SIZE(odd_offsets); ++o) {
         const struct hk_g17p_buffer_to_image_copy copy = {
            .chip = AGX_CHIP_G17P,
            .format = comp_fmts[f],
            .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image_type = VK_IMAGE_TYPE_2D,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .plane_count = 1,
            .mip_levels = 1,
            .array_layers = 1,
            .image_extent = { 16, 16, 1 },
            .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            .mip_level = 0,
            .base_array_layer = 0,
            .layer_count = 1,
            .image_offset = { 0, 0, 0 },
            .copy_extent = { 16, 16, 1 },
            .buffer_row_length = 0,
            .buffer_image_height = 0,
         };
         struct hk_g17p_compressed_copy_plan plan;
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan(
                   &copy, odd_offsets[o], 4096, &plan),
                "strict compressed planner accepted odd offset %llu",
                (unsigned long long)odd_offsets[o]);
         EXPECT(hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &copy, odd_offsets[o], 4096, &plan),
                "compat compressed planner rejected odd offset %llu",
                (unsigned long long)odd_offsets[o]);
         EXPECT(hk_copy_image_width_variant(
                   plan.block_size_B, buf_va + odd_offsets[o],
                   (uint32_t)plan.buffer_row_stride_B, dst_va, 0) == 0,
                "odd compressed offset must select general variant 0");

         /* Invalid bufferRowLength / bufferImageHeight / imageOffset. */
         struct hk_g17p_buffer_to_image_copy bad = copy;
         bad.buffer_row_length = 12; /* < width */
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &bad, odd_offsets[o], 4096, &plan),
                "compat compressed planner accepted bufferRowLength < width");
         bad = copy;
         bad.buffer_row_length = 18; /* not multiple of block_w=4 */
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &bad, odd_offsets[o], 4096, &plan),
                "compat compressed planner accepted misaligned bufferRowLength");
         bad = copy;
         bad.buffer_image_height = 12; /* < height */
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &bad, odd_offsets[o], 4096, &plan),
                "compat compressed planner accepted bufferImageHeight < height");
         bad = copy;
         bad.image_offset.x = 2; /* not multiple of block_w=4 */
         bad.copy_extent.width = 12;
         EXPECT(!hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
                   &bad, odd_offsets[o], 4096, &plan),
                "compat compressed planner accepted misaligned imageOffset.x");
      }
   }

   /* Uncompressed formats: strict vs bounded compat planners (B2I & I2B). */
   static const struct {
      VkFormat format;
      uint32_t block_B;
   } uncomp_fmts[] = {
      { VK_FORMAT_R16_UINT, 2 },
      { VK_FORMAT_R8G8B8A8_UNORM, 4 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, 8 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
   };
   for (unsigned f = 0; f < ARRAY_SIZE(uncomp_fmts); ++f) {
      const struct hk_g17p_buffer_to_image_copy b2i = {
         .chip = AGX_CHIP_G17P,
         .plane_format_renderable = true,
         .format = uncomp_fmts[f].format,
         .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .image_type = VK_IMAGE_TYPE_2D,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .plane_count = 1,
         .mip_levels = 5,
         .array_layers = 1,
         .image_extent = { 16, 16, 1 },
         .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
         .mip_level = 0,
         .base_array_layer = 0,
         .layer_count = 1,
         .image_offset = { 0, 0, 0 },
         .copy_extent = { 16, 16, 1 },
         .buffer_row_length = 0,
         .buffer_image_height = 0,
      };
      struct hk_g17p_buffer_to_image_copy i2b = b2i;
      i2b.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

      const uint64_t expected_span = 16ull * 16ull * uncomp_fmts[f].block_B;
      for (unsigned o = 0; o < ARRAY_SIZE(odd_offsets); ++o) {
         struct hk_g17p_uncompressed_copy_plan uplan;
         EXPECT(!hk_g17p_uncompressed_buffer_to_image_copy_plan(
                   &b2i, odd_offsets[o], odd_offsets[o] + expected_span, &uplan),
                "strict uncompressed B2I accepted odd offset %llu",
                (unsigned long long)odd_offsets[o]);
         EXPECT(hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
                   &b2i, odd_offsets[o], odd_offsets[o] + expected_span, &uplan),
                "compat uncompressed B2I rejected tight-fit odd offset %llu",
                (unsigned long long)odd_offsets[o]);
         EXPECT(uplan.buffer_span_B == expected_span,
                "compat uncompressed B2I span mismatch");
         EXPECT(!hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
                   &b2i, odd_offsets[o], odd_offsets[o] + expected_span - 1, &uplan),
                "compat uncompressed B2I accepted off-by-1 OOB");
         EXPECT(hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
                   &i2b, odd_offsets[o], odd_offsets[o] + expected_span, &uplan),
                "compat uncompressed I2B rejected tight-fit odd offset %llu",
                (unsigned long long)odd_offsets[o]);
         EXPECT(!hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
                   &i2b, odd_offsets[o], odd_offsets[o] + expected_span - 1, &uplan),
                "compat uncompressed I2B accepted off-by-1 OOB");
         EXPECT(!hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
                   &b2i, odd_offsets[o], odd_offsets[o] + expected_span, &uplan),
                "compat uncompressed I2B accepted TRANSFER_DST layout");
         EXPECT(hk_copy_image_width_variant(
                   uplan.block_size_B, buf_va + odd_offsets[o],
                   (uint32_t)uplan.buffer_row_stride_B, dst_va, 0) == 0,
                "odd uncompressed offset must select general variant 0");
      }
   }
}

int
main(void)
{
   check_g18g_meta_copy_admission();
   check_resolve_slice();
   check_r11_422_element_plan();
   check_fp16_mip_blit_core();
   check_comp_src_copy_core();
   check_raw_resolve_unorm8x4_formats();
   check_unaligned_buffer_offset_compat_planners();
   check_layered_layouts();
   check_mip_split();
   check_exact_2x2_rounding();
   check_mip_16x16_tile64_morton();
   for (uint32_t h = 1; h <= 70; ++h) {
      for (uint32_t w = 1; w <= 70; ++w)
         check_grid(w, h);
   }
   check_grid(240, 135);
   check_grid(135, 240);
   check_grid(4096, 1);

   static const uint32_t sizes[][2] = {
      {1920, 1080}, {3840, 2160}, {256, 256}, {129, 127}, {1000, 40},
      {40, 1000},   {300, 17},    {16, 16},   {17, 4096}, {960, 540},
   };
   for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
      check_layout(sizes[i][0], sizes[i][1]);

   if (failures) {
      fprintf(stderr, "%u failure(s)\n", failures);
      return 1;
   }
   printf("hk_g17p_metadata_grid: OK\n");
   return 0;
}
