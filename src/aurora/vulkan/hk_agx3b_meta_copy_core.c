/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_agx3b_meta_copy_core.h"
#include "aurora/lib/agx_tile_mip.h"
#include "util/compiler.h"
#include "util/u_math.h"
#include "vk_format.h"

#include <limits.h>
#include <string.h>

bool
hk_g17p_build_mip_axis(uint32_t src_extent, uint32_t dst_extent,
                       uint32_t *entries)
{
   return agx_build_mip_axis(src_extent, dst_extent, entries);
}

unsigned
hk_copy_image_width_variant(uint32_t block_B,
                            uint64_t src, uint32_t src_pitch_B,
                            uint64_t dst, uint32_t dst_pitch_B)
{
   if (block_B == 0 || block_B > 16 || !util_is_power_of_two_nonzero(block_B))
      return 0;

   /* The element X and tiled offsets are multiples of block_B. For linear
    * copies, the row pitches must preserve alignment at every Y as well. */
   if ((src | dst | src_pitch_B | dst_pitch_B) & (block_B - 1))
      return 0;

   return util_logbase2(block_B) + 1;
}

bool
hk_g17p_tile_address_config_init(
   uint32_t stride_el, uint32_t tile_width_el, uint32_t tile_height_el,
   struct hk_g17p_tile_address_config *config)
{
   if (config)
      memset(config, 0, sizeof(*config));

   struct agx_tile_address_config shared;
   if (!config || !agx_tile_address_config_init(stride_el, tile_width_el,
                                                tile_height_el, &shared))
      return false;

   *config = (struct hk_g17p_tile_address_config){
      .tiles_per_row = shared.tiles_per_row,
      .tile_width_log2 = shared.tile_width_log2,
      .tile_height_log2 = shared.tile_height_log2,
   };
   return true;
}

bool
hk_g17p_copy_aspect_plan(VkImageAspectFlags src, VkImageAspectFlags dst,
                         struct hk_g17p_copy_aspect_plan *plan)
{
   if (plan)
      memset(plan, 0, sizeof(*plan));
   if (!plan)
      return false;

   const VkImageAspectFlags color = VK_IMAGE_ASPECT_COLOR_BIT;
   const VkImageAspectFlags depth = VK_IMAGE_ASPECT_DEPTH_BIT;
   const VkImageAspectFlags stencil = VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool src_single = src == color || src == depth || src == stencil;
   const bool dst_single = dst == color || dst == depth || dst == stencil;
   if (src == (depth | stencil) && dst == src) {
      *plan = (struct hk_g17p_copy_aspect_plan){
         .count = 2, .src = {depth, stencil}, .dst = {depth, stencil},
      };
   } else if (src_single && dst_single &&
              (src == dst || src == color || dst == color)) {
      *plan = (struct hk_g17p_copy_aspect_plan){
         .count = 1, .src = {src}, .dst = {dst},
      };
   } else {
      return false;
   }
   return true;
}

bool
hk_g17p_image_copy_element_plan(
   VkFormat src_format, VkFormat dst_format, const VkImageCopy2 *region,
   struct hk_g17p_image_copy_element_plan *plan)
{
   if (plan)
      memset(plan, 0, sizeof(*plan));

   const uint32_t src_block_B = vk_format_get_blocksize(src_format);
   const uint32_t dst_block_B = vk_format_get_blocksize(dst_format);
   const uint32_t src_block_w = vk_format_get_blockwidth(src_format);
   const uint32_t src_block_h = vk_format_get_blockheight(src_format);
   const uint32_t dst_block_w = vk_format_get_blockwidth(dst_format);
   const uint32_t dst_block_h = vk_format_get_blockheight(dst_format);
   if (!plan || !region || !src_block_B || src_block_B != dst_block_B ||
       !src_block_w || !src_block_h || !dst_block_w || !dst_block_h ||
       region->srcOffset.x < 0 || region->srcOffset.y < 0 ||
       region->dstOffset.x < 0 || region->dstOffset.y < 0 ||
       ((uint32_t)region->srcOffset.x % src_block_w) ||
       ((uint32_t)region->srcOffset.y % src_block_h) ||
       ((uint32_t)region->dstOffset.x % dst_block_w) ||
       ((uint32_t)region->dstOffset.y % dst_block_h) ||
       !region->extent.width || !region->extent.height)
      return false;

   *plan = (struct hk_g17p_image_copy_element_plan){
      .block_size_B = src_block_B,
      .src_x_el = (uint32_t)region->srcOffset.x / src_block_w,
      .src_y_el = (uint32_t)region->srcOffset.y / src_block_h,
      .dst_x_el = (uint32_t)region->dstOffset.x / dst_block_w,
      .dst_y_el = (uint32_t)region->dstOffset.y / dst_block_h,
      .width_el = (uint32_t)(((uint64_t)region->extent.width + src_block_w - 1) /
                             src_block_w),
      .height_el =
         (uint32_t)(((uint64_t)region->extent.height + src_block_h - 1) /
                    src_block_h),
   };
   return true;
}

bool
hk_g17p_image_copy_storage_block(uint32_t api_block_B, uint32_t src_storage_B,
                                 uint32_t dst_storage_B, uint32_t *storage_B)
{
   if (storage_B)
      *storage_B = 0;
   if (!storage_B || !api_block_B || src_storage_B != dst_storage_B ||
       src_storage_B < api_block_B)
      return false;

   *storage_B = src_storage_B;
   return true;
}

bool
hk_g17p_transfer_dst_layout_supported(VkImageLayout layout)
{
   return layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
          layout == VK_IMAGE_LAYOUT_GENERAL ||
          layout == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR;
}

bool
hk_g17p_transfer_src_layout_supported(VkImageLayout layout)
{
   return layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
          layout == VK_IMAGE_LAYOUT_GENERAL ||
          layout == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR;
}

bool
hk_g17p_bc_format_supported(VkFormat format)
{
   return hk_g17p_block_format_family(format) == HK_G17P_BLOCK_FORMAT_BC;
}

enum hk_g17p_block_format_family
hk_g17p_block_format_family(VkFormat format)
{
   if (format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK &&
       format <= VK_FORMAT_BC7_SRGB_BLOCK)
      return HK_G17P_BLOCK_FORMAT_BC;

   if (format >= VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK &&
       format <= VK_FORMAT_EAC_R11G11_SNORM_BLOCK)
      return HK_G17P_BLOCK_FORMAT_ETC2_EAC;

   if (format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK &&
       format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK)
      return HK_G17P_BLOCK_FORMAT_ASTC_LDR;

   if (format >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK &&
       format <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK)
      return HK_G17P_BLOCK_FORMAT_ASTC_HDR;

   return HK_G17P_BLOCK_FORMAT_NONE;
}

static bool
hk_u64_mul(uint64_t a, uint64_t b, uint64_t *out)
{
   if (a && b > UINT64_MAX / a)
      return false;

   *out = a * b;
   return true;
}

static bool
hk_u64_add(uint64_t a, uint64_t b, uint64_t *out)
{
   if (b > UINT64_MAX - a)
      return false;

   *out = a + b;
   return true;
}

static uint32_t
hk_minify(uint32_t value, uint32_t level)
{
   const uint32_t minified = value >> level;
   return minified ? minified : 1;
}

static bool
hk_g17p_compressed_copy_plan(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   bool image_is_source, bool allow_unaligned_buffer_offset,
   struct hk_g17p_compressed_copy_plan *plan)
{
   if (plan)
      memset(plan, 0, sizeof(*plan));

   if (!copy || !plan ||
       !agx_chip_agx3_path(copy->chip) ||
       hk_g17p_block_format_family(copy->format) ==
          HK_G17P_BLOCK_FORMAT_NONE ||
       !(image_is_source
            ? hk_g17p_transfer_src_layout_supported(copy->layout)
            : hk_g17p_transfer_dst_layout_supported(copy->layout)) ||
       copy->samples != VK_SAMPLE_COUNT_1_BIT || copy->plane_count != 1 ||
       copy->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
       copy->mip_levels == 0 || copy->mip_level >= copy->mip_levels ||
       copy->mip_level >= 32 || copy->array_layers == 0 ||
       copy->image_extent.width == 0 || copy->image_extent.height == 0 ||
       copy->image_extent.depth == 0 || copy->copy_extent.width == 0 ||
       copy->copy_extent.height == 0 || copy->copy_extent.depth == 0 ||
       copy->image_offset.x < 0 || copy->image_offset.y < 0 ||
       copy->image_offset.z < 0)
      return false;

   const uint32_t block_w = vk_format_get_blockwidth(copy->format);
   const uint32_t block_h = vk_format_get_blockheight(copy->format);
   const uint32_t block_B = vk_format_get_blocksize(copy->format);
   if (!block_w || !block_h || (block_B != 8 && block_B != 16))
      return false;

   const uint32_t mip_w =
      hk_minify(copy->image_extent.width, copy->mip_level);
   const uint32_t mip_h =
      hk_minify(copy->image_extent.height, copy->mip_level);
   const uint32_t mip_d =
      hk_minify(copy->image_extent.depth, copy->mip_level);
   const uint32_t x = copy->image_offset.x;
   const uint32_t y = copy->image_offset.y;
   const uint32_t z = copy->image_offset.z;
   const uint32_t width = copy->copy_extent.width;
   const uint32_t height = copy->copy_extent.height;

   uint32_t first_slice, slice_count;
   switch (copy->image_type) {
   case VK_IMAGE_TYPE_1D:
      if (copy->image_extent.height != 1 || copy->image_extent.depth != 1 ||
          y != 0 || z != 0 || height != 1 || copy->copy_extent.depth != 1)
         return false;
      FALLTHROUGH;
   case VK_IMAGE_TYPE_2D:
      if (copy->image_extent.depth != 1 || z != 0 ||
          copy->copy_extent.depth != 1 ||
          copy->base_array_layer >= copy->array_layers ||
          copy->layer_count == 0)
         return false;

      first_slice = copy->base_array_layer;
      slice_count = copy->layer_count == VK_REMAINING_ARRAY_LAYERS
                       ? copy->array_layers - copy->base_array_layer
                       : copy->layer_count;
      if (slice_count > copy->array_layers - copy->base_array_layer)
         return false;
      break;

   case VK_IMAGE_TYPE_3D:
      if (copy->array_layers != 1 || copy->base_array_layer != 0 ||
          copy->layer_count != 1 || z >= mip_d ||
          copy->copy_extent.depth > mip_d - z)
         return false;

      first_slice = z;
      slice_count = copy->copy_extent.depth;
      break;

   default:
      return false;
   }

   /* A copy covers whole blocks. As on AGX2, whose compute copy converts
    * the region with util_format_get_nblocks{x,y}, an extent that is not a
    * multiple of the block and does not reach the level edge still copies
    * every block it touches. The offset is block-aligned and the extent stays
    * inside the level, so the rounded-up blocks stay inside it too. */
   if (x >= mip_w || y >= mip_h || width > mip_w - x ||
       height > mip_h - y || (x % block_w) || (y % block_h) ||
       (copy->buffer_row_length &&
        (copy->buffer_row_length < width ||
         copy->buffer_row_length % block_w)) ||
       (copy->buffer_image_height &&
        (copy->buffer_image_height < height ||
         copy->buffer_image_height % block_h)) ||
       (!allow_unaligned_buffer_offset && (buffer_offset % block_B)))
      return false;

   const uint32_t row_px =
      copy->buffer_row_length ? copy->buffer_row_length : width;
   const uint32_t image_h_px =
      copy->buffer_image_height ? copy->buffer_image_height : height;
   const uint32_t blocks_x =
      ((uint64_t)width + block_w - 1) / block_w;
   const uint32_t blocks_y =
      ((uint64_t)height + block_h - 1) / block_h;
   if (blocks_x > UINT32_MAX / blocks_y)
      return false;

   const uint64_t buffer_row_blocks =
      ((uint64_t)row_px + block_w - 1) / block_w;
   const uint64_t buffer_image_rows =
      ((uint64_t)image_h_px + block_h - 1) / block_h;
   uint64_t buffer_row_B, buffer_slice_B;
   if (!hk_u64_mul(buffer_row_blocks, block_B, &buffer_row_B) ||
       buffer_row_B > INT32_MAX ||
       !hk_u64_mul(buffer_image_rows, buffer_row_B, &buffer_slice_B))
      return false;

   uint64_t span = 0, term;
   if (!hk_u64_mul(slice_count - 1, buffer_slice_B, &span) ||
       !hk_u64_mul(blocks_y - 1, buffer_row_B, &term) ||
       !hk_u64_add(span, term, &span) ||
       !hk_u64_mul(blocks_x, block_B, &term) ||
       !hk_u64_add(span, term, &span) || buffer_offset > buffer_size ||
       span > buffer_size - buffer_offset)
      return false;

   *plan = (struct hk_g17p_compressed_copy_plan){
      .block_width = block_w,
      .block_height = block_h,
      .block_size_B = block_B,
      .base_x_el = x / block_w,
      .base_y_el = y / block_h,
      .blocks_x = blocks_x,
      .blocks_y = blocks_y,
      .first_slice = first_slice,
      .slice_count = slice_count,
      .buffer_row_stride_B = buffer_row_B,
      .buffer_slice_stride_B = buffer_slice_B,
      .buffer_span_B = span,
   };
   return true;
}

bool
hk_g17p_compressed_buffer_to_image_copy_plan(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_compressed_copy_plan *plan)
{
   return hk_g17p_compressed_copy_plan(copy, buffer_offset, buffer_size,
                                       false, false, plan);
}

bool
hk_g17p_compressed_buffer_to_image_copy_plan_unaligned_compat(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_compressed_copy_plan *plan)
{
   return hk_g17p_compressed_copy_plan(copy, buffer_offset, buffer_size,
                                       false, true, plan);
}

bool
hk_g17p_compressed_image_to_buffer_copy_plan(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_compressed_copy_plan *plan)
{
   return hk_g17p_compressed_copy_plan(copy, buffer_offset, buffer_size,
                                       true, false, plan);
}

bool
hk_g17p_compressed_image_to_buffer_copy_plan_unaligned_compat(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_compressed_copy_plan *plan)
{
   return hk_g17p_compressed_copy_plan(copy, buffer_offset, buffer_size,
                                       true, true, plan);
}

static bool
hk_g17p_uncompressed_upload_format(VkFormat format)
{
   const uint32_t block_B = vk_format_get_blocksize(format);

   /* This path copies raw format elements and never interprets their colour
    * channels.  Admit every ordinary power-of-two format through 16 bytes;
    * the caller separately excludes depth/stencil and multi-plane images.
    *
    * A single-plane 4:2:2 element is an ordinary element too -- one 2x1 pixel
    * block of eight bytes -- and ail lays those images out on that same grid
    * (ail_initialize_linear/miptree size every level with
    * util_format_get_nblocksx, and the linear assert admits
    * UTIL_FORMAT_LAYOUT_SUBSAMPLED), so the raw copy walks it unchanged once
    * the region is converted to elements below.  Block-compressed formats are
    * excluded: hk_CmdCopyBufferToImage2 routes them to their own planner
    * before reaching this one.
    */
   return !vk_format_is_block_compressed(format) &&
          (block_B == 1 || block_B == 2 || block_B == 4 || block_B == 8 ||
           block_B == 16);
}

static bool
hk_g17p_uncompressed_copy_plan(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   bool image_is_source, bool allow_unaligned_buffer_offset,
   struct hk_g17p_uncompressed_copy_plan *plan)
{
   if (plan)
      memset(plan, 0, sizeof(*plan));

   if (!copy || !plan || !hk_g17p_uncompressed_upload_format(copy->format) ||
       (copy->image_type != VK_IMAGE_TYPE_1D &&
        copy->image_type != VK_IMAGE_TYPE_2D &&
        copy->image_type != VK_IMAGE_TYPE_3D) ||
       copy->plane_count != 1 ||
       copy->aspect != VK_IMAGE_ASPECT_COLOR_BIT)
      return false;

   struct hk_g17p_buffer_to_image_copy validated = *copy;
   if (image_is_source) {
      if (!hk_g17p_transfer_src_layout_supported(copy->layout))
         return false;
      validated.layout = VK_IMAGE_LAYOUT_GENERAL;
   }
   if (!hk_g17p_buffer_to_image_copy_supported(&validated))
      return false;

   const uint32_t block_B = vk_format_get_blocksize(copy->format);
   if ((block_B != 1 && block_B != 2 && block_B != 4 && block_B != 8 &&
        block_B != 16) ||
       (!allow_unaligned_buffer_offset && (buffer_offset % block_B)))
      return false;

   const uint32_t width = copy->copy_extent.width;
   const uint32_t height = copy->copy_extent.height;
   if (width > UINT32_MAX / height)
      return false;

   /* Everything below this point counts elements, not pixels.  For every plain
    * format the block is 1x1 and the two are the same; for a single-plane
    * 4:2:2 format one element spans two pixels horizontally.  Vulkan requires
    * the image offset to be block-aligned, and bufferRowLength/
    * bufferImageHeight -- which are in pixels -- to be block multiples too, so
    * reject anything that is not rather than silently rounding it. */
   const uint32_t block_w = vk_format_get_blockwidth(copy->format);
   const uint32_t block_h = vk_format_get_blockheight(copy->format);
   if (!block_w || !block_h ||
       (copy->image_offset.x % block_w) || (copy->image_offset.y % block_h) ||
       (copy->buffer_row_length &&
        (copy->buffer_row_length < width ||
         copy->buffer_row_length % block_w)) ||
       (copy->buffer_image_height &&
        (copy->buffer_image_height < height ||
         copy->buffer_image_height % block_h)))
      return false;

   const uint32_t row_px =
      copy->buffer_row_length ? copy->buffer_row_length : width;
   const uint32_t image_height_px =
      copy->buffer_image_height ? copy->buffer_image_height : height;
   /* A copy covers whole elements: an extent that stops mid-element still
    * transfers the element it touches, exactly as the compressed planner
    * above rounds its block counts up. */
   const uint32_t width_el = ((uint64_t)width + block_w - 1) / block_w;
   const uint32_t height_el = ((uint64_t)height + block_h - 1) / block_h;
   const uint32_t row_el = ((uint64_t)row_px + block_w - 1) / block_w;
   const uint32_t image_height_el =
      ((uint64_t)image_height_px + block_h - 1) / block_h;
   const bool volume = copy->image_type == VK_IMAGE_TYPE_3D;
   const uint32_t first_slice =
      volume ? copy->image_offset.z : copy->base_array_layer;
   const uint32_t slice_count = volume
      ? copy->copy_extent.depth
      : (copy->layer_count == VK_REMAINING_ARRAY_LAYERS
            ? copy->array_layers - copy->base_array_layer
            : copy->layer_count);

   uint64_t row_B, slice_B, span = 0, term;
   if (!hk_u64_mul(row_el, block_B, &row_B) || row_B > UINT32_MAX ||
       !hk_u64_mul(image_height_el, row_B, &slice_B) ||
       !hk_u64_mul(slice_count - 1, slice_B, &span) ||
       !hk_u64_mul(height_el - 1, row_B, &term) ||
       !hk_u64_add(span, term, &span) ||
       !hk_u64_mul(width_el, block_B, &term) ||
       !hk_u64_add(span, term, &span) || buffer_offset > buffer_size ||
       span > buffer_size - buffer_offset)
      return false;

   *plan = (struct hk_g17p_uncompressed_copy_plan){
      .block_size_B = block_B,
      .base_x_el = (uint32_t)copy->image_offset.x / block_w,
      .base_y_el = (uint32_t)copy->image_offset.y / block_h,
      .width_el = width_el,
      .height_el = height_el,
      .first_slice = first_slice,
      .slice_count = slice_count,
      .buffer_row_stride_B = row_B,
      .buffer_slice_stride_B = slice_B,
      .buffer_span_B = span,
   };
   return true;
}

bool
hk_g17p_uncompressed_buffer_to_image_copy_plan(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_uncompressed_copy_plan *plan)
{
   return hk_g17p_uncompressed_copy_plan(copy, buffer_offset, buffer_size,
                                         false, false, plan);
}

bool
hk_g17p_uncompressed_buffer_to_image_copy_plan_unaligned_compat(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_uncompressed_copy_plan *plan)
{
   return hk_g17p_uncompressed_copy_plan(copy, buffer_offset, buffer_size,
                                         false, true, plan);
}

bool
hk_g17p_uncompressed_image_to_buffer_copy_plan_unaligned_compat(
   const struct hk_g17p_buffer_to_image_copy *copy,
   VkDeviceSize buffer_offset, VkDeviceSize buffer_size,
   struct hk_g17p_uncompressed_copy_plan *plan)
{
   return hk_g17p_uncompressed_copy_plan(copy, buffer_offset, buffer_size,
                                         true, true, plan);
}

bool
hk_g17p_buffer_to_image_copy_supported(
   const struct hk_g17p_buffer_to_image_copy *copy)
{
   const bool one_dimensional =
      copy && copy->image_type == VK_IMAGE_TYPE_1D;
   const bool volume = copy && copy->image_type == VK_IMAGE_TYPE_3D;
   const bool agx2_r11 = copy && agx_chip_is_agx2(copy->chip) &&
                         copy->image_type == VK_IMAGE_TYPE_2D &&
                         copy->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   if (!copy || (!agx_chip_agx3_path(copy->chip) && !agx2_r11) ||
       !hk_g17p_transfer_dst_layout_supported(copy->layout) ||
       (!one_dimensional && copy->image_type != VK_IMAGE_TYPE_2D && !volume) ||
       copy->samples != VK_SAMPLE_COUNT_1_BIT ||
       copy->mip_levels == 0 || copy->array_layers == 0 ||
       copy->mip_level >= copy->mip_levels || copy->mip_level >= 32 ||
       copy->base_array_layer >= copy->array_layers ||
       copy->layer_count == 0 ||
       (copy->layer_count != VK_REMAINING_ARRAY_LAYERS &&
        copy->layer_count > copy->array_layers - copy->base_array_layer) ||
       (volume && (copy->array_layers != 1 || copy->base_array_layer != 0 ||
                   copy->layer_count != 1)) ||
       copy->image_offset.x < 0 || copy->image_offset.y < 0 ||
       (volume ? copy->image_offset.z < 0 : copy->image_offset.z != 0) ||
       (!volume && copy->image_extent.depth != 1) ||
       (!volume && copy->copy_extent.depth != 1) ||
       (one_dimensional &&
        (copy->image_extent.height != 1 || copy->image_offset.y != 0 ||
         copy->copy_extent.height != 1)) ||
       copy->image_extent.width == 0 || copy->image_extent.height == 0 ||
       copy->image_extent.depth == 0 || copy->copy_extent.width == 0 ||
       copy->copy_extent.height == 0 || copy->copy_extent.depth == 0 ||
       (volume && copy->copy_extent.depth - 1 >
                     (uint32_t)(INT32_MAX - copy->image_offset.z)))
      return false;

   VkFormat plane_format = copy->format;
   uint32_t width_scale = 1, height_scale = 1;
   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(copy->format);

   if (ycbcr && ycbcr->n_planes > 1) {
      if (one_dimensional || volume)
         return false;
      uint32_t plane;
      switch (copy->aspect) {
      case VK_IMAGE_ASPECT_PLANE_0_BIT:
         plane = 0;
         break;
      case VK_IMAGE_ASPECT_PLANE_1_BIT:
         plane = 1;
         break;
      case VK_IMAGE_ASPECT_PLANE_2_BIT:
         plane = 2;
         break;
      default:
         return false;
      }

      if (copy->plane_count != ycbcr->n_planes || plane >= ycbcr->n_planes ||
          copy->mip_levels != 1)
         return false;

      plane_format = ycbcr->planes[plane].format;
      width_scale = ycbcr->planes[plane].denominator_scales[0];
      height_scale = ycbcr->planes[plane].denominator_scales[1];
      if (!width_scale || !height_scale ||
          copy->image_extent.width % width_scale ||
          copy->image_extent.height % height_scale)
         return false;
   } else if ((copy->format == VK_FORMAT_D32_SFLOAT ||
               copy->format == VK_FORMAT_D16_UNORM ||
               copy->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
               copy->format == VK_FORMAT_D16_UNORM_S8_UINT) &&
              copy->aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      /* Compressed D32/D16 cannot use the raw AIL upload kernel. The graphics
       * copy writes its bit-compatible R32_UINT/R16_UINT view through the
       * PBE, which also updates compression metadata. Keep this fallback
       * bounded to the single-level 2D shapes depth compression admits
       * (hk_g17p_compression.h): arrays only where the caller uploads them
       * one layer per pass (native AGX3 or M5). A combined depth/stencil
       * image is split into a depth plane and a stencil plane; the stencil
       * aspect is the branch below. */
      const bool split = copy->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                         copy->format == VK_FORMAT_D16_UNORM_S8_UINT;
      if (copy->plane_count != (split ? 2 : 1) ||
          copy->image_type != VK_IMAGE_TYPE_2D || copy->mip_levels != 1 ||
          (copy->array_layers != 1 && !agx_chip_agx3_path(copy->chip)))
         return false;
      plane_format = (copy->format == VK_FORMAT_D32_SFLOAT ||
                      copy->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
                        ? VK_FORMAT_R32_UINT
                        : VK_FORMAT_R16_UINT;
   } else if ((copy->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
               copy->format == VK_FORMAT_D16_UNORM_S8_UINT ||
               copy->format == VK_FORMAT_S8_UINT) &&
              copy->aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* A compressed stencil plane (split or standalone S8_UINT) takes the
       * same graphics copy through its bit-compatible R8_UINT view, in the
       * same single-level 2D shapes. */
      const unsigned expected_planes =
         copy->format == VK_FORMAT_S8_UINT ? 1 : 2;
      if (copy->plane_count != expected_planes ||
          copy->image_type != VK_IMAGE_TYPE_2D || copy->mip_levels != 1 ||
          (copy->array_layers != 1 && !agx_chip_agx3_path(copy->chip)))
         return false;
      plane_format = VK_FORMAT_R8_UINT;
   } else if (copy->plane_count != 1 ||
              copy->aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
      return false;
   }

   /* A hardcoded allowlist here refused copies the driver advertises as
    * supported, and the consequence is far worse than one lost image: the
    * refusal fails vkEndCommandBuffer, so Zink skips vkQueueSubmit for the
    * WHOLE frame and latches device_lost, after which nothing that process
    * draws ever reaches the GPU again -- with no GL error at any point.
    * SuperTuxKart hangs that way, and vkQuake's black world was one refused
    * R32_UINT lightmap upload invalidating the staging batch it shares with
    * every other texture.
    *
    * What the generic vk_meta path below actually needs is colour-attachment
    * support, which is exactly ail_pixel_format[].renderable -- the same bit
    * hk_get_format_features() reports as COLOR_ATTACHMENT. Ask that instead.
    * Formats that are not renderable still fail closed and fall back to the
    * ordinary copy path. */
   if (!copy->plane_format_renderable)
      return false;
   /* Multi-plane destinations select their plane format above; a renderable
    * plane is still required for each one. */
   (void)plane_format;

   const uint32_t width =
      (copy->image_extent.width / width_scale) >> copy->mip_level;
   const uint32_t height =
      (copy->image_extent.height / height_scale) >> copy->mip_level;
   const uint32_t depth = copy->image_extent.depth >> copy->mip_level;
   const uint32_t mip_width = width ? width : 1;
   const uint32_t mip_height = height ? height : 1;
   const uint32_t mip_depth = depth ? depth : 1;
   const uint32_t x = copy->image_offset.x, y = copy->image_offset.y,
                  z = copy->image_offset.z;
   if (x >= mip_width || y >= mip_height ||
       copy->copy_extent.width > mip_width - x ||
       copy->copy_extent.height > mip_height - y ||
       (volume &&
        (z >= mip_depth || copy->copy_extent.depth > mip_depth - z)))
      return false;

   const uint32_t slices =
      volume ? copy->copy_extent.depth
             : (copy->layer_count == VK_REMAINING_ARRAY_LAYERS
                   ? copy->array_layers - copy->base_array_layer
                   : copy->layer_count);

   return ((copy->copy_extent.height == 1 && slices == 1) ||
           copy->buffer_row_length == 0 ||
           copy->buffer_row_length >= copy->copy_extent.width) &&
          (slices == 1 || copy->buffer_image_height == 0 ||
           copy->buffer_image_height >= copy->copy_extent.height);
}

bool
hk_g17p_image_copy_slice(enum agx_chip chip, VkImageType src_type,
                         VkImageType dst_type, uint32_t src_layers,
                         uint32_t dst_layers, const VkImageCopy2 *region,
                         uint32_t slice, VkImageCopy2 *out)
{
   if (out)
      *out = (VkImageCopy2){0};

   const bool src_3d = src_type == VK_IMAGE_TYPE_3D;
   const bool dst_3d = dst_type == VK_IMAGE_TYPE_3D;
   const bool src_1d_or_2d = src_type == VK_IMAGE_TYPE_1D ||
                             src_type == VK_IMAGE_TYPE_2D;
   const bool dst_1d_or_2d = dst_type == VK_IMAGE_TYPE_1D ||
                             dst_type == VK_IMAGE_TYPE_2D;
   const bool valid_types = (src_1d_or_2d || src_3d) &&
                            (dst_1d_or_2d || dst_3d);
   const bool same_type = src_type == dst_type;
   const bool one_d_two_d =
      (src_type == VK_IMAGE_TYPE_1D && dst_type == VK_IMAGE_TYPE_2D) ||
      (dst_type == VK_IMAGE_TYPE_1D && src_type == VK_IMAGE_TYPE_2D);
   const bool two_d_three_d = (src_1d_or_2d && dst_3d) ||
                              (dst_1d_or_2d && src_3d);
   const bool valid_pair = same_type || one_d_two_d || two_d_three_d;
   if ((!agx_chip_agx3_path(chip) && !agx_chip_is_agx2(chip)) ||
       !region || !out || !valid_types ||
       !valid_pair || src_layers == 0 ||
       src_layers != dst_layers || slice >= src_layers ||
       ((src_3d || dst_3d) && region->extent.depth != src_layers) ||
       (!src_3d && !dst_3d && region->extent.depth != 1) ||
       (!src_3d && region->srcOffset.z != 0) ||
       (!dst_3d && region->dstOffset.z != 0) ||
       (src_3d &&
        (region->srcOffset.z < 0 ||
         slice > (uint32_t)(INT32_MAX - region->srcOffset.z))) ||
       (!src_3d &&
        slice > UINT32_MAX - region->srcSubresource.baseArrayLayer) ||
       (dst_3d &&
        (region->dstOffset.z < 0 ||
         slice > (uint32_t)(INT32_MAX - region->dstOffset.z))) ||
       (!dst_3d &&
        slice > UINT32_MAX - region->dstSubresource.baseArrayLayer))
      return false;

   *out = *region;
   out->extent.depth = 1;
   if (src_3d)
      out->srcOffset.z += slice;
   else
      out->srcSubresource.baseArrayLayer += slice;
   out->srcSubresource.layerCount = 1;
   if (dst_3d)
      out->dstOffset.z += slice;
   else
      out->dstSubresource.baseArrayLayer += slice;
   out->dstSubresource.layerCount = 1;
   return true;
}

bool
hk_g17p_image_blit_slice(enum agx_chip chip, VkImageType src_type,
                         VkImageType dst_type, uint32_t src_layers,
                         uint32_t dst_layers, const VkImageBlit2 *region,
                         uint32_t slice, VkImageBlit2 *out)
{
   if (out)
      *out = (VkImageBlit2){0};

   if (!agx_chip_native_agx3(chip) || !region || !out ||
       src_type != VK_IMAGE_TYPE_2D || dst_type != VK_IMAGE_TYPE_2D ||
       src_layers == 0 || src_layers != dst_layers || slice >= src_layers ||
       region->srcOffsets[0].z != 0 || region->srcOffsets[1].z != 1 ||
       region->dstOffsets[0].z != 0 || region->dstOffsets[1].z != 1 ||
       slice > UINT32_MAX - region->srcSubresource.baseArrayLayer ||
       slice > UINT32_MAX - region->dstSubresource.baseArrayLayer)
      return false;

   *out = *region;
   out->srcSubresource.baseArrayLayer += slice;
   out->srcSubresource.layerCount = 1;
   out->dstSubresource.baseArrayLayer += slice;
   out->dstSubresource.layerCount = 1;
   return true;
}

bool
hk_g17p_image_resolve_slice(enum agx_chip chip, VkImageType src_type,
                            VkImageType dst_type, uint32_t src_layers,
                            uint32_t dst_layers,
                            const VkImageResolve2 *region, uint32_t slice,
                            VkImageResolve2 *out)
{
   if (out)
      *out = (VkImageResolve2){0};

   if (!agx_chip_native_agx3(chip) || !region || !out ||
       src_type != VK_IMAGE_TYPE_2D || dst_type != VK_IMAGE_TYPE_2D ||
       src_layers == 0 || src_layers != dst_layers || slice >= src_layers ||
       region->srcOffset.z != 0 || region->dstOffset.z != 0 ||
       region->extent.depth != 1 ||
       slice > UINT32_MAX - region->srcSubresource.baseArrayLayer ||
       slice > UINT32_MAX - region->dstSubresource.baseArrayLayer)
      return false;

   *out = *region;
   out->srcSubresource.baseArrayLayer += slice;
   out->srcSubresource.layerCount = 1;
   out->dstSubresource.baseArrayLayer += slice;
   out->dstSubresource.layerCount = 1;
   return true;
}

bool
hk_g17p_metadata_grid_init(uint32_t width_tl, uint32_t height_tl,
                           struct hk_g17p_metadata_grid *grid)
{
   if (grid)
      memset(grid, 0, sizeof(*grid));
   if (!grid || !width_tl || !height_tl || width_tl > UINT16_MAX ||
       height_tl > UINT16_MAX)
      return false;

   *grid = (struct hk_g17p_metadata_grid){
      .width_tl = width_tl,
      .height_tl = height_tl,
      .interleave_bits = util_logbase2_ceil(MIN2(width_tl, height_tl)),
      .major_is_x = width_tl > height_tl,
   };
   return true;
}

static uint32_t
hk_g17p_spread_bits(uint32_t v)
{
   v &= 0xffff;
   v = (v | (v << 8)) & 0x00ff00ff;
   v = (v | (v << 4)) & 0x0f0f0f0f;
   v = (v | (v << 2)) & 0x33333333;
   return (v | (v << 1)) & 0x55555555;
}

uint32_t
hk_g17p_metadata_tile_index(const struct hk_g17p_metadata_grid *grid,
                            uint32_t x_tl, uint32_t y_tl)
{
   if (!grid || grid->interleave_bits > 16)
      return 0;

   const uint32_t mask = (1u << grid->interleave_bits) - 1;
   const uint32_t major = grid->major_is_x ? x_tl : y_tl;

   return (hk_g17p_spread_bits(x_tl & mask) |
           (hk_g17p_spread_bits(y_tl & mask) << 1)) +
          ((major & ~mask) << grid->interleave_bits);
}

bool
hk_agx3_compressed_buf2img_view_format_supported(VkFormat view_format)
{
   switch (view_format) {
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32B32A32_UINT:
      return true;
   default:
      return false;
   }
}

bool
hk_agx3_gen10_copy_view_format_supported(VkFormat view_format)
{
   switch (view_format) {
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32B32A32_UINT:
      return true;
   default:
      return false;
   }
}

bool
hk_agx3_gen10_blit_dst_format_supported(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return true;
   default:
      return false;
   }
}

bool
hk_agx3_gen10_copy_grid_init(uint32_t x0, uint32_t y0, uint32_t width,
                             uint32_t height, uint32_t max_groups_x,
                             uint32_t max_groups_y,
                             struct hk_agx3_gen10_copy_grid *grid)
{
   if (grid)
      memset(grid, 0, sizeof(*grid));
   if (!grid || !width || !height || width - 1 > UINT32_MAX - x0 ||
       height - 1 > UINT32_MAX - y0)
      return false;

   const uint32_t tile_x0 = x0 & ~15u;
   const uint32_t tile_y0 = y0 & ~15u;
   const uint32_t x1 = x0 + width - 1;
   const uint32_t y1 = y0 + height - 1;
   const uint64_t groups_x = ((uint64_t)x1 - tile_x0) / 16 + 1;
   const uint64_t groups_y = ((uint64_t)y1 - tile_y0) / 16 + 1;
   if (groups_x > max_groups_x || groups_y > max_groups_y)
      return false;

   *grid = (struct hk_agx3_gen10_copy_grid){
      .tile_x0 = tile_x0,
      .tile_y0 = tile_y0,
      .groups_x = (uint32_t)groups_x,
      .groups_y = (uint32_t)groups_y,
   };
   return true;
}

bool
hk_agx3_compressed_buf2img_grid_init(
   uint32_t x0, uint32_t y0, uint32_t width, uint32_t height,
   uint32_t max_groups_x, uint32_t max_groups_y,
   struct hk_agx3_compressed_buf2img_grid *grid)
{
   if (grid)
      memset(grid, 0, sizeof(*grid));
   if (!grid || !width || !height || width - 1 > UINT32_MAX - x0 ||
       height - 1 > UINT32_MAX - y0)
      return false;

   const uint32_t tile_x0 = x0 & ~15u;
   const uint32_t tile_y0 = y0 & ~15u;
   const uint32_t x1 = x0 + width - 1;
   const uint32_t y1 = y0 + height - 1;
   const uint64_t groups_x = ((uint64_t)x1 - tile_x0) / 32 + 1;
   const uint64_t groups_y = ((uint64_t)y1 - tile_y0) / 16 + 1;
   if (groups_x > max_groups_x || groups_y > max_groups_y)
      return false;

   *grid = (struct hk_agx3_compressed_buf2img_grid){
      .tile_x0 = tile_x0,
      .tile_y0 = tile_y0,
      .groups_x = (uint32_t)groups_x,
      .groups_y = (uint32_t)groups_y,
   };
   return true;
}

uint64_t
hk_g17p_linear_tiled_slice_bytes(
   const struct hk_g17p_linear_tiled_slice_copy *desc)
{
   if (!desc || !desc->src_tiled || !desc->dst_tiled || desc->src_compressed ||
       desc->dst_compressed || desc->src_sparse || desc->dst_sparse)
      return 0;

   if (desc->src_type == VK_IMAGE_TYPE_3D || desc->dst_type == VK_IMAGE_TYPE_3D)
      return 0;

   if (!desc->src_samples || desc->src_samples != desc->dst_samples ||
       !desc->raw_block_size_B)
      return 0;

   if (!desc->src_tile_w_el || !desc->src_tile_h_el ||
       desc->src_tile_w_el != desc->dst_tile_w_el ||
       desc->src_tile_h_el != desc->dst_tile_h_el ||
       !desc->src_tiles_per_row ||
       desc->src_tiles_per_row != desc->dst_tiles_per_row)
      return 0;

   if (desc->plan.src_x_el || desc->plan.src_y_el || desc->plan.dst_x_el ||
       desc->plan.dst_y_el || !desc->plan.width_el || !desc->plan.height_el ||
       desc->plan.width_el != desc->src_w_el ||
       desc->plan.width_el != desc->dst_w_el ||
       desc->plan.height_el != desc->src_h_el ||
       desc->plan.height_el != desc->dst_h_el)
      return 0;

   if (desc->src_level >= desc->src_levels ||
       desc->dst_level >= desc->dst_levels)
      return 0;

   const uint64_t min_tiles_x =
      ((uint64_t)desc->plan.width_el + desc->src_tile_w_el - 1) /
      desc->src_tile_w_el;
   if (desc->src_tiles_per_row < min_tiles_x)
      return 0;

   uint64_t tile_bytes = 0;
   if (!hk_u64_mul((uint64_t)desc->src_tile_w_el * desc->src_tile_h_el,
                   desc->raw_block_size_B, &tile_bytes))
      return 0;

   const uint64_t tiles_y =
      ((uint64_t)desc->plan.height_el + desc->src_tile_h_el - 1) /
      desc->src_tile_h_el;
   uint64_t tiles = 0, slice_B = 0;
   if (!tile_bytes || !hk_u64_mul(tiles_y, desc->src_tiles_per_row, &tiles) ||
       !tiles || !hk_u64_mul(tiles, tile_bytes, &slice_B))
      return 0;
   if ((slice_B & 15) != 0)
      return 0;

   const uint64_t uint4s = slice_B >> 4;
   if (uint4s == 0 || uint4s > UINT32_MAX)
      return 0;

   const uint64_t groups_x = DIV_ROUND_UP(uint4s, 32);
   if (desc->max_groups_x && groups_x > desc->max_groups_x)
      return 0;

   if (slice_B > desc->src_level_size_B || slice_B > desc->dst_level_size_B)
      return 0;

   return slice_B;
}

bool
hk_g17p_linear_tiled_slice_addrs_valid(uint64_t dst_addr, uint64_t dst_off,
                                       uint64_t dst_layout_size_B,
                                       uint64_t src_addr, uint64_t src_off,
                                       uint64_t src_layout_size_B,
                                       uint64_t slice_B)
{
   if (!dst_addr || !src_addr || !slice_B || (dst_addr & 15) != 0 ||
       (src_addr & 15) != 0)
      return false;

   if (dst_off > dst_layout_size_B || slice_B > dst_layout_size_B - dst_off ||
       src_off > src_layout_size_B || slice_B > src_layout_size_B - src_off)
      return false;

   if (dst_addr > UINT64_MAX - slice_B || src_addr > UINT64_MAX - slice_B)
      return false;

   return dst_addr + slice_B <= src_addr || src_addr + slice_B <= dst_addr;
}

VkFormat
hk_g17p_block_upload_view_format(VkFormat image_format)
{
   switch (image_format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      return VK_FORMAT_R8G8B8A8_UINT;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
      return VK_FORMAT_R32_UINT;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

bool
hk_g17p_block_upload_row_pitch(uint32_t width, uint32_t buffer_row_length,
                               uint32_t *pitch_B)
{
   if (pitch_B)
      *pitch_B = 0;

   const uint32_t row_texels = buffer_row_length ? buffer_row_length : width;
   const uint64_t pitch = (uint64_t)row_texels * 4;
   if (!pitch_B || !width || row_texels < width || pitch > UINT32_MAX)
      return false;

   *pitch_B = (uint32_t)pitch;
   return true;
}

bool
hk_g17p_block_upload_region_aligned(uint32_t mip_w, uint32_t mip_h, int32_t x,
                                    int32_t y, uint32_t width, uint32_t height)
{
   if (!mip_w || !mip_h || x < 0 || y < 0 || !width || !height)
      return false;

   const uint32_t ux = (uint32_t)x;
   const uint32_t uy = (uint32_t)y;
   if (ux >= mip_w || uy >= mip_h || width > mip_w - ux || height > mip_h - uy)
      return false;

   if ((ux & 31u) != 0 || (uy & 31u) != 0)
      return false;

   const bool x_ok = (width & 31u) == 0 || ux + width == mip_w;
   const bool y_ok = (height & 31u) == 0 || uy + height == mip_h;
   return x_ok && y_ok;
}

bool
hk_g17p_block_upload_use_vec4(uint64_t src_addr, uint32_t row_pitch_B,
                              uint32_t width, uint32_t height)
{
   if (!src_addr || (src_addr & 15u) != 0 || (row_pitch_B & 15u) != 0 ||
       width < 4u || (width & 3u) != 0 || !height)
      return false;

   const uint64_t pitch_vec4 = row_pitch_B >> 4;
   const uint64_t row_vec4 = width >> 2;
   if (pitch_vec4 < row_vec4)
      return false;

   uint64_t last_row = 0;
   if (!hk_u64_mul(height - 1u, pitch_vec4, &last_row))
      return false;

   uint64_t last_idx = 0;
   if (!hk_u64_add(last_row, row_vec4 - 1u, &last_idx))
      return false;

   if (last_idx > UINT32_MAX)
      return false;

   const uint64_t last_byte_off = (last_idx << 4) + 15u;
   return src_addr <= UINT64_MAX - last_byte_off;
}

bool
hk_g17p_comp_src_copy_format(VkFormat src_format,
                             enum hk_g17p_comp_src_copy_mode *mode_out,
                             VkFormat *view_format_out,
                             uint32_t *blocksize_B_out)
{
   enum hk_g17p_comp_src_copy_mode mode = HK_G17P_COMP_SRC_COPY_UNSUPPORTED;
   VkFormat view = VK_FORMAT_UNDEFINED;
   uint32_t block_B = 0;

   switch (src_format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8_SRGB:
      mode = HK_G17P_COMP_SRC_COPY_R8;
      view = VK_FORMAT_R8_UINT;
      block_B = 1;
      break;
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
   case VK_FORMAT_R8G8_SRGB:
      mode = HK_G17P_COMP_SRC_COPY_R8G8;
      view = VK_FORMAT_R8G8_UINT;
      block_B = 2;
      break;
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R16;
      view = VK_FORMAT_R16_UINT;
      block_B = 2;
      break;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      mode = HK_G17P_COMP_SRC_COPY_R8G8B8A8;
      view = VK_FORMAT_R8G8B8A8_UINT;
      block_B = 4;
      break;
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
   case VK_FORMAT_R16G16_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R16G16;
      view = VK_FORMAT_R16G16_UINT;
      block_B = 4;
      break;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R32;
      view = VK_FORMAT_R32_UINT;
      block_B = 4;
      break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UINT_PACK32:
      mode = HK_G17P_COMP_SRC_COPY_R10G10B10A2;
      view = VK_FORMAT_A2B10G10R10_UINT_PACK32;
      block_B = 4;
      break;
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R16G16B16A16;
      view = VK_FORMAT_R16G16B16A16_UINT;
      block_B = 8;
      break;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R32G32;
      view = VK_FORMAT_R32G32_UINT;
      block_B = 8;
      break;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      mode = HK_G17P_COMP_SRC_COPY_R32G32B32A32;
      view = VK_FORMAT_R32G32B32A32_UINT;
      block_B = 16;
      break;
   default:
      break;
   }

   if (mode_out)
      *mode_out = mode;
   if (view_format_out)
      *view_format_out = view;
   if (blocksize_B_out)
      *blocksize_B_out = block_B;
   return mode != HK_G17P_COMP_SRC_COPY_UNSUPPORTED;
}

bool
hk_g17p_va_ranges_overlap(uint64_t a_addr, uint64_t a_size,
                          uint64_t b_addr, uint64_t b_size)
{
   if (!a_addr || !a_size || !b_addr || !b_size)
      return true;
   if (a_addr > UINT64_MAX - a_size || b_addr > UINT64_MAX - b_size)
      return true;
   const uint64_t a_end = a_addr + a_size;
   const uint64_t b_end = b_addr + b_size;
   return a_addr < b_end && b_addr < a_end;
}

static bool
hk_1to1_rgba8_classify_format(VkFormat format, bool *is_srgb, bool *is_bgra)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
      *is_srgb = false;
      *is_bgra = false;
      return true;
   case VK_FORMAT_B8G8R8A8_UNORM:
      *is_srgb = false;
      *is_bgra = true;
      return true;
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      *is_srgb = true;
      *is_bgra = false;
      return true;
   case VK_FORMAT_B8G8R8A8_SRGB:
      *is_srgb = true;
      *is_bgra = true;
      return true;
   default:
      return false;
   }
}

bool
hk_1to1_rgba8_blit_formats(VkFormat src_format, VkFormat dst_format,
                           bool *swap_rb_out)
{
   bool src_srgb = false, src_bgra = false;
   bool dst_srgb = false, dst_bgra = false;
   if (!hk_1to1_rgba8_classify_format(src_format, &src_srgb, &src_bgra) ||
       !hk_1to1_rgba8_classify_format(dst_format, &dst_srgb, &dst_bgra) ||
       src_srgb != dst_srgb) {
      if (swap_rb_out)
         *swap_rb_out = false;
      return false;
   }

   if (swap_rb_out)
      *swap_rb_out = src_bgra != dst_bgra;
   return true;
}

static bool
hk_1to1_blit_axis_bounds(int32_t a, int32_t b, uint32_t limit,
                         uint32_t *min_out, uint32_t *len_out, bool *rev_out)
{
   if (a < 0 || b < 0 || a == b)
      return false;

   const bool rev = a > b;
   const uint32_t lo = (uint32_t)(rev ? b : a);
   const uint32_t hi = (uint32_t)(rev ? a : b);
   if (hi > limit)
      return false;

   *min_out = lo;
   *len_out = hi - lo;
   *rev_out = rev;
   return true;
}

bool
hk_1to1_rgba8_blit_region_plan(const VkImageBlit2 *region,
                               uint32_t src_mip_w, uint32_t src_mip_h,
                               uint32_t dst_mip_w, uint32_t dst_mip_h,
                               struct hk_1to1_rgba8_blit_plan *plan)
{
   if (plan)
      memset(plan, 0, sizeof(*plan));
   if (!region || !plan || !src_mip_w || !src_mip_h || !dst_mip_w || !dst_mip_h)
      return false;

   const VkOffset3D s0 = region->srcOffsets[0];
   const VkOffset3D s1 = region->srcOffsets[1];
   const VkOffset3D d0 = region->dstOffsets[0];
   const VkOffset3D d1 = region->dstOffsets[1];
   if (s0.z != 0 || s1.z != 1 || d0.z != 0 || d1.z != 1)
      return false;

   uint32_t sx_min, sw, sy_min, sh, dx_min, dw, dy_min, dh;
   bool sx_rev, sy_rev, dx_rev, dy_rev;
   if (!hk_1to1_blit_axis_bounds(s0.x, s1.x, src_mip_w, &sx_min, &sw,
                                 &sx_rev) ||
       !hk_1to1_blit_axis_bounds(s0.y, s1.y, src_mip_h, &sy_min, &sh,
                                 &sy_rev) ||
       !hk_1to1_blit_axis_bounds(d0.x, d1.x, dst_mip_w, &dx_min, &dw,
                                 &dx_rev) ||
       !hk_1to1_blit_axis_bounds(d0.y, d1.y, dst_mip_h, &dy_min, &dh,
                                 &dy_rev))
      return false;

   if (sw != dw || sh != dh)
      return false;

   const bool flip_x = sx_rev != dx_rev;
   const bool flip_y = sy_rev != dy_rev;
   *plan = (struct hk_1to1_rgba8_blit_plan){
      .src_x0 = flip_x ? (sx_min + sw - 1u) : sx_min,
      .src_y0 = flip_y ? (sy_min + sh - 1u) : sy_min,
      .dst_x0 = dx_min,
      .dst_y0 = dy_min,
      .width = dw,
      .height = dh,
      .flip_x = flip_x,
      .flip_y = flip_y,
      .exact_tile = (dw & 31u) == 0 && (dh & 31u) == 0,
   };
   return true;
}

bool
hk_1to1_rgba8_blit_linear_use_vec4(uint64_t dst_row0_addr,
                                   uint32_t dst_pitch_B, uint32_t width,
                                   uint32_t height)
{
   if (!width || !height || (dst_row0_addr & 15u) != 0 ||
       (dst_pitch_B & 15u) != 0 || (width & 3u) != 0)
      return false;

   const uint64_t row_stride_vec4 = (uint64_t)(dst_pitch_B >> 4);
   const uint64_t width_vec4 = (uint64_t)(width >> 2);
   if (row_stride_vec4 < width_vec4)
      return false;
   uint64_t last_row_off = 0, last_end = 0;
   if (!hk_u64_mul(height - 1u, row_stride_vec4, &last_row_off) ||
       !hk_u64_add(last_row_off, width_vec4, &last_end) ||
       last_end > UINT32_MAX)
      return false;

   return true;
}

bool
hk_g17p_block_tile_rects_overlap(const struct hk_g17p_block_tile_rect *a,
                                 const struct hk_g17p_block_tile_rect *b)
{
   if (!a || !b || a->level != b->level || !a->layer_count || !b->layer_count ||
       !a->width || !a->height || !b->width || !b->height)
      return false;

   const uint64_t a_layer_end = (uint64_t)a->base_layer + a->layer_count;
   const uint64_t b_layer_end = (uint64_t)b->base_layer + b->layer_count;
   if (a->base_layer >= b_layer_end || b->base_layer >= a_layer_end)
      return false;

   const uint64_t ax0 = a->x0 & ~UINT64_C(31);
   const uint64_t ay0 = a->y0 & ~UINT64_C(31);
   const uint64_t ax1 = ((uint64_t)a->x0 + a->width + 31u) & ~UINT64_C(31);
   const uint64_t ay1 = ((uint64_t)a->y0 + a->height + 31u) & ~UINT64_C(31);

   const uint64_t bx0 = b->x0 & ~UINT64_C(31);
   const uint64_t by0 = b->y0 & ~UINT64_C(31);
   const uint64_t bx1 = ((uint64_t)b->x0 + b->width + 31u) & ~UINT64_C(31);
   const uint64_t by1 = ((uint64_t)b->y0 + b->height + 31u) & ~UINT64_C(31);

   return ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1;
}

bool
hk_g17p_block_copy_dst_mode_supported(enum hk_g17p_comp_src_copy_mode mode,
                                      uint32_t *tile_stride_B_out)
{
   uint32_t stride_B = 0;
   switch (mode) {
   case HK_G17P_COMP_SRC_COPY_R8:
   case HK_G17P_COMP_SRC_COPY_R8G8:
   case HK_G17P_COMP_SRC_COPY_R16:
   case HK_G17P_COMP_SRC_COPY_R8G8B8A8:
   case HK_G17P_COMP_SRC_COPY_R16G16:
   case HK_G17P_COMP_SRC_COPY_R32:
      stride_B = 4;
      break;
   case HK_G17P_COMP_SRC_COPY_R16G16B16A16:
   case HK_G17P_COMP_SRC_COPY_R32G32:
      stride_B = 8;
      break;
   case HK_G17P_COMP_SRC_COPY_R32G32B32A32:
      stride_B = 16;
      break;
   default:
      break;
   }

   if (tile_stride_B_out)
      *tile_stride_B_out = stride_B;
   return stride_B != 0;
}

bool
hk_g17p_block_xfer_format_info(VkFormat format,
                               struct hk_g17p_block_xfer_format_desc *out)
{
   struct hk_g17p_block_xfer_format_desc desc = {
      .fmt = HK_G17P_BLOCK_XFER_NONE,
      .pbe_view_format = VK_FORMAT_UNDEFINED,
      .tile_stride_B = 0,
      .is_int = false,
      .is_sint = false,
   };

   switch (format) {
   case VK_FORMAT_R8_UNORM:
      desc.fmt = HK_G17P_BLOCK_XFER_U8NORM_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8_SNORM:
      desc.fmt = HK_G17P_BLOCK_XFER_S8NORM_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8_SRGB:
      desc.fmt = HK_G17P_BLOCK_XFER_SRGBA8_1;
      desc.pbe_view_format = VK_FORMAT_R8_UNORM;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8_UNORM:
      desc.fmt = HK_G17P_BLOCK_XFER_U8NORM_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8_SNORM:
      desc.fmt = HK_G17P_BLOCK_XFER_S8NORM_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8_SRGB:
      desc.fmt = HK_G17P_BLOCK_XFER_SRGBA8_2;
      desc.pbe_view_format = VK_FORMAT_R8G8_UNORM;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_U8NORM_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_S8NORM_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R8G8B8A8_SRGB:
      desc.fmt = HK_G17P_BLOCK_XFER_SRGBA8_4;
      desc.pbe_view_format = VK_FORMAT_R8G8B8A8_UNORM;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_B8G8R8A8_SRGB:
      desc.fmt = HK_G17P_BLOCK_XFER_SRGBA8_4;
      desc.pbe_view_format = VK_FORMAT_B8G8R8A8_UNORM;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_SRGBA8_4;
      desc.pbe_view_format = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_RGB10A2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_RG11B10F;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R16_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F16_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R16G16_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F16_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F16_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 8;
      break;
   case VK_FORMAT_R32_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F32_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      break;
   case VK_FORMAT_R32G32_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F32_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 8;
      break;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      desc.fmt = HK_G17P_BLOCK_XFER_F32_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 16;
      break;
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I8_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R8_SINT;
      break;
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I8_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R8G8_SINT;
      break;
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      desc.fmt = HK_G17P_BLOCK_XFER_I8_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R8G8B8A8_SINT ||
                     format == VK_FORMAT_B8G8R8A8_SINT ||
                     format == VK_FORMAT_A8B8G8R8_SINT_PACK32;
      break;
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I16_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R16_SINT;
      break;
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I16_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R16G16_SINT;
      break;
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I16_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 8;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R16G16B16A16_SINT;
      break;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I32_1;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 4;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R32_SINT;
      break;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I32_2;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 8;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R32G32_SINT;
      break;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      desc.fmt = HK_G17P_BLOCK_XFER_I32_4;
      desc.pbe_view_format = format;
      desc.tile_stride_B = 16;
      desc.is_int = true;
      desc.is_sint = format == VK_FORMAT_R32G32B32A32_SINT;
      break;
   default:
      break;
   }

   if (out)
      *out = desc;
   return desc.fmt != HK_G17P_BLOCK_XFER_NONE;
}

bool
hk_blit_plan_region(const VkImageBlit2 *region, uint32_t src_mip_w,
                    uint32_t src_mip_h, uint32_t dst_mip_w, uint32_t dst_mip_h,
                    struct hk_blit_region_plan *plan)
{
   if (!region || !plan || !src_mip_w || !src_mip_h || !dst_mip_w || !dst_mip_h)
      return false;

   if (region->srcOffsets[0].z != 0 || region->srcOffsets[1].z != 1 ||
       region->dstOffsets[0].z != 0 || region->dstOffsets[1].z != 1)
      return false;

   if (region->srcOffsets[0].x < 0 || region->srcOffsets[1].x < 0 ||
       region->srcOffsets[0].y < 0 || region->srcOffsets[1].y < 0 ||
       region->dstOffsets[0].x < 0 || region->dstOffsets[1].x < 0 ||
       region->dstOffsets[0].y < 0 || region->dstOffsets[1].y < 0)
      return false;

   uint32_t sx0 = (uint32_t)region->srcOffsets[0].x;
   uint32_t sx1 = (uint32_t)region->srcOffsets[1].x;
   uint32_t sy0 = (uint32_t)region->srcOffsets[0].y;
   uint32_t sy1 = (uint32_t)region->srcOffsets[1].y;
   uint32_t dx0 = (uint32_t)region->dstOffsets[0].x;
   uint32_t dx1 = (uint32_t)region->dstOffsets[1].x;
   uint32_t dy0 = (uint32_t)region->dstOffsets[0].y;
   uint32_t dy1 = (uint32_t)region->dstOffsets[1].y;

   if (sx0 > src_mip_w || sx1 > src_mip_w || sy0 > src_mip_h ||
       sy1 > src_mip_h || dx0 > dst_mip_w || dx1 > dst_mip_w ||
       dy0 > dst_mip_h || dy1 > dst_mip_h || sx0 == sx1 || sy0 == sy1 ||
       dx0 == dx1 || dy0 == dy1)
      return false;

   if (dx0 > dx1) {
      uint32_t tmp = dx0;
      dx0 = dx1;
      dx1 = tmp;
      tmp = sx0;
      sx0 = sx1;
      sx1 = tmp;
   }
   if (dy0 > dy1) {
      uint32_t tmp = dy0;
      dy0 = dy1;
      dy1 = tmp;
      tmp = sy0;
      sy0 = sy1;
      sy1 = tmp;
   }

   const uint32_t width = dx1 - dx0;
   const uint32_t height = dy1 - dy0;

   const double x_src_size = (double)sx1 - (double)sx0;
   const double x_dst_size = (double)width;
   const double x_scale = x_src_size / ((double)src_mip_w * x_dst_size);
   const double x_off = (double)sx0 / (double)src_mip_w - (double)dx0 * x_scale;

   const double y_src_size = (double)sy1 - (double)sy0;
   const double y_dst_size = (double)height;
   const double y_scale = y_src_size / ((double)src_mip_h * y_dst_size);
   const double y_off = (double)sy0 / (double)src_mip_h - (double)dy0 * y_scale;

   *plan = (struct hk_blit_region_plan){
      .dst_x0 = dx0,
      .dst_y0 = dy0,
      .width = width,
      .height = height,
      .x_off = (float)x_off,
      .y_off = (float)y_off,
      .x_scale = (float)x_scale,
      .y_scale = (float)y_scale,
   };
   return true;
}

bool
hk_g17p_block_blit_plan_region(const VkImageBlit2 *region, uint32_t src_mip_w,
                               uint32_t src_mip_h, uint32_t dst_mip_w,
                               uint32_t dst_mip_h,
                               struct hk_blit_region_plan *plan)
{
   return hk_blit_plan_region(region, src_mip_w, src_mip_h, dst_mip_w,
                              dst_mip_h, plan) &&
          hk_g17p_block_upload_region_aligned(
             dst_mip_w, dst_mip_h, (int32_t)plan->dst_x0,
             (int32_t)plan->dst_y0, plan->width, plan->height);
}
