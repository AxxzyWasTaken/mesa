/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include "layout.h"

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"

/* libagx_fill_uint4() and libagx_fast_clear() index body/metadata arrays with
 * 32-bit unsigned offsets. Check whether all layers of a dispatch fit in
 * uint32_t without wrapping so oversized clears can split across 64-bit base
 * addresses. */
static bool
hk_stride_span_fits_u32(uint64_t elem_count, uint64_t layer_stride,
                        uint32_t layer_count)
{
   if (elem_count == 0 || layer_count == 0)
      return true;
   if (elem_count - 1 > UINT32_MAX)
      return false;
   if (layer_count == 1)
      return true;
   if (layer_stride > UINT32_MAX)
      return false;

   const uint64_t max_layer_offset = UINT32_MAX - (elem_count - 1);
   return layer_stride == 0 ||
          (uint64_t)(layer_count - 1) <= max_layer_offset / layer_stride;
}

bool
hk_whole_layer_uses_fast_clear(struct hk_cmd_buffer *cmd,
                               struct hk_image *image, unsigned plane,
                               uint32_t level, uint32_t base_layer,
                               uint32_t layer_count, bool record)
{
   const bool uncompressed =
      record ? hk_g17p_storage_should_write_uncompressed(
                  cmd, image, level, 1, base_layer, layer_count)
             : hk_g17p_storage_will_write_uncompressed(
                  cmd, image, level, 1, base_layer, layer_count);
   return !uncompressed &&
          ail_is_level_logically_compressed(&image->planes[plane].layout,
                                            level);
}

static void
hk_clear_image_planes(struct hk_cmd_buffer *cmd, struct hk_image *image,
                      enum pipe_format view_format, const uint32_t *clear_value,
                      const VkImageSubresourceRange *range, bool whole_3d,
                      bool compressed_only, bool layout_hidden)
{
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);

   bool z = (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT);
   bool s = (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);

   unsigned first_plane = (s && !z) ? 1 : 0;
   unsigned last_plane = s ? 1 : 0;

   if (image->plane_count == 1) {
      first_plane = 0;
      last_plane = 0;
   }

   /* Planes, mips, and split layers of one clear occupy disjoint byte ranges;
    * let every backend that supports overlapping precompiled launches elide
    * intermediate barriers and materialize one flush at the consumer boundary. */
   const enum agx_barrier barrier = AGX_BARRIER_OVERLAP;

   hk_cclear_note_image_non_att_use(cmd, image);

   /* The fills below write the layers they are given and nothing else
    * (struct hk_zclear_state). */
   hk_zclear_internal_begin(cmd);

   for (unsigned plane = first_plane; plane <= last_plane; ++plane) {
      struct ail_layout *layout = &image->planes[plane].layout;
      if (compressed_only && !layout->compressed)
         continue;
      perf_debug(cmd, "Image clear (%scompressed)",
                 layout->compressed ? "" : "un");
      if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy)) {
         hk_frame_anatomy_note(
            hk_cmd_buffer_device(cmd),
            "image clear %ux%ux%u %s samples=%u levels=%u plane=%u "
            "compressed=%u usage=0x%x empty_pass=%u",
            image->vk.extent.width, image->vk.extent.height,
            image->vk.array_layers, util_format_short_name(layout->format),
            layout->sample_count_sa, level_count, plane, layout->compressed,
            (unsigned)image->vk.usage, cmd->sync.kind_override != 0);
      }

      for (uint32_t l = 0; l < level_count; l++) {
         const uint32_t level = range->baseMipLevel + l;
         if (compressed_only &&
             !ail_is_level_logically_compressed(layout, level))
            continue;

         const VkExtent3D level_extent =
            vk_image_mip_level_extent(&image->vk, level);

         uint32_t base_array_layer, layer_count;
         if (image->vk.image_type == VK_IMAGE_TYPE_3D && whole_3d) {
            base_array_layer = 0;
            layer_count = level_extent.depth;
         } else {
            base_array_layer = range->baseArrayLayer;
            layer_count = vk_image_subresource_layer_count(&image->vk, range);
         }

         enum pipe_format format = view_format ? view_format : layout->format;

         /* G17P stores optimal three-component images in four-component
          * allocations. Attachment clears arrive with the logical view
          * format, but the memory fill must use the physical format just as
          * M1/M2's render clear does through the image view. */
         if (view_format != PIPE_FORMAT_NONE &&
             hk_padded_image_format(view_format) == layout->format)
            format = layout->format;
         bool stencil = format == PIPE_FORMAT_S8_UINT;

         if (stencil) {
            format = PIPE_FORMAT_R8_UINT;
         } else if (format == PIPE_FORMAT_Z16_UNORM) {
            format = PIPE_FORMAT_R16_UNORM;
         } else if (format == PIPE_FORMAT_Z32_FLOAT) {
            format = PIPE_FORMAT_R32_FLOAT;
         } else if (format == PIPE_FORMAT_R64_UINT ||
                    format == PIPE_FORMAT_R64_SINT) {
            /* Vulkan packs a 64-bit integer clear value across uint32[0..1],
             * whereas u_format treats R64_{UINT,SINT} as a single 32-bit
             * channel and drops the upper 32 bits. Reinterpret as R32G32_UINT,
             * which has the same 8-byte blocksize and solid tile mode. */
            format = PIPE_FORMAT_R32G32_UINT;
         }

         const uint32_t *source = &clear_value[stencil ? 1 : 0];

         /* A scaled format has no numeric type the Vulkan clear union names,
          * and CTS fills the integer members for it (its tcu channel class is
          * an integer one).  u_format packs a scaled format through its float
          * entry point, because the format is not pure-integer, so reinterpret
          * the supplied integers as the float values they stand for.  Without
          * this an unsigned clear of 178 packs float 2.5e-43 and the image
          * clears to zero. */
         float scaled_value[4];
         if (hk_scaled_texture_format(format) != PIPE_FORMAT_NONE) {
            const struct util_format_description *desc =
               util_format_description(format);
            const int chan = util_format_get_first_non_void_channel(format);
            const bool is_signed =
               chan >= 0 && desc->channel[chan].type == UTIL_FORMAT_TYPE_SIGNED;

            for (unsigned i = 0; i < 4; ++i) {
               scaled_value[i] = is_signed ? (float)(int32_t)source[i]
                                           : (float)source[i];
            }
            source = (const uint32_t *)scaled_value;
         }

         unsigned blocksize_B = util_format_get_blocksize(format);
         assert(util_is_power_of_two_nonzero(blocksize_B) && blocksize_B <= 16);
         uint64_t size = ail_get_level_size_B(layout, level);
         if (size == 0 || layer_count == 0)
            continue;
         uint64_t size_uint4 = DIV_ROUND_UP(size, 16);

         uint32_t c[4] = {0};
         if (!compressed_only) {
            if (layout->format == PIPE_FORMAT_Z16_UNORM &&
                format == PIPE_FORMAT_R16_UNORM) {
               const uint16_t z16 = hk_pack_z16_unorm(uif(source[0]));
               const uint32_t splat = (uint32_t)z16 | ((uint32_t)z16 << 16);
               c[0] = c[1] = c[2] = c[3] = splat;
            } else {
               util_format_pack_rgba(format, c, source, 1);

               /* Splat out to 128-bit */
               uint8_t *bytes = (uint8_t *)c;
               for (unsigned i = 1; i < 16; ++i) {
                  bytes[i] = bytes[i % blocksize_B];
               }
            }
         }
         /* The packed depth or stencil word, which is also the background
          * word of a pass that starts from it. */
         const bool depth_fill =
            !compressed_only &&
            (format == PIPE_FORMAT_R16_UNORM
                ? layout->format == PIPE_FORMAT_Z16_UNORM
                : format == PIPE_FORMAT_R32_FLOAT &&
                     layout->format == PIPE_FORMAT_Z32_FLOAT);
         const bool stencil_fill =
            !compressed_only && stencil && layout->format == PIPE_FORMAT_S8_UINT;
         const uint32_t zs_word =
            stencil_fill                    ? (c[0] & 0xffu)
            : format == PIPE_FORMAT_R16_UNORM ? (c[0] & 0xffffu)
                                              : c[0];

         uint64_t address =
            image->planes[plane].addr +
            ail_get_layer_level_B(layout, base_array_layer, level);

         hk_zclear_write_layers(
            cmd, image, plane,
            image->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : base_array_layer,
            image->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : layer_count);

         assert((layout->layer_stride_B % 16) == 0 && "aligned");
         const uint64_t layer_stride_uint4_64 = layout->layer_stride_B / 16;

         const bool fast_clear =
            compressed_only
               ? ail_is_level_logically_compressed(layout, level)
               : hk_whole_layer_uses_fast_clear(cmd, image, plane, level,
                                                base_array_layer, layer_count,
                                                true);
         if (fast_clear) {
            assert((layout->compression_layer_stride_B % 16) == 0 && "aligned");
            const uint64_t meta_layer_stride_tl_64 =
               layout->compression_layer_stride_B / 8;

            uint64_t meta_addr =
               image->planes[plane].addr + layout->metadata_offset_B +
               ((uint64_t)base_array_layer *
                layout->compression_layer_stride_B) +
               layout->level_offsets_compressed_B[level];

            uint32_t word = (uint32_t)ail_tile_mode_solid(format);
            const uint32_t meta_w = ail_metadata_width_tl(layout, level);
            const uint32_t meta_h = ail_metadata_height_tl(layout, level);
            const uint64_t meta_level_tl =
               (uint64_t)util_next_power_of_two(meta_w) *
               util_next_power_of_two(meta_h);
            struct ail_tile tilesize = layout->tilesize_el[level];
            const uint32_t meta_tile_h_log2 =
               util_logbase2(ail_metadata_tile(layout).height_el);
            const uint32_t blocksize_log2 = util_logbase2(blocksize_B);
            const uint32_t samples_log2 = util_logbase2(layout->sample_count_sa);

            if (hk_stride_span_fits_u32(size_uint4, layer_stride_uint4_64,
                                        layer_count) &&
                hk_stride_span_fits_u32(meta_level_tl, meta_layer_stride_tl_64,
                                        layer_count)) {
               const uint32_t layer_stride_uint4 =
                  layer_stride_uint4_64 <= UINT32_MAX
                     ? (uint32_t)layer_stride_uint4_64
                     : 0;
               const uint32_t meta_layer_stride_tl =
                  meta_layer_stride_tl_64 <= UINT32_MAX
                     ? (uint32_t)meta_layer_stride_tl_64
                     : 0;
               struct agx_grid grid = agx_3d(meta_w, meta_h, layer_count);
               libagx_fast_clear(cmd, grid, barrier, meta_addr, address,
                                 meta_w, meta_h, tilesize.width_el,
                                 tilesize.height_el, meta_layer_stride_tl,
                                 layer_stride_uint4, meta_tile_h_log2,
                                 blocksize_log2, samples_log2, c[0], c[1], c[2],
                                 c[3], word, 0, 0);
            } else {
               for (uint32_t layer = 0; layer < layer_count; ++layer) {
                  const uint64_t layer_meta_addr =
                     meta_addr +
                     (uint64_t)layer * layout->compression_layer_stride_B;
                  const uint64_t layer_addr =
                     address + (uint64_t)layer * layout->layer_stride_B;
                  struct agx_grid grid = agx_3d(meta_w, meta_h, 1);
                  libagx_fast_clear(cmd, grid, barrier, layer_meta_addr,
                                    layer_addr, meta_w, meta_h,
                                    tilesize.width_el, tilesize.height_el, 0, 0,
                                    meta_tile_h_log2, blocksize_log2,
                                    samples_log2, c[0], c[1], c[2], c[3], word,
                                    0, 0);
               }
            }
            if (image->g17p_storage_decomp) {
               hk_g17p_storage_cmd_mark_dirty_ex(cmd, image, level, 1,
                                                 base_array_layer, layer_count,
                                                 layout_hidden);
            } else {
               hk_g17p_storage_cmd_note_alias_write(cmd, image);
            }
            if ((depth_fill || stencil_fill) && level == 0 &&
                !cmd->state.deferred_clear_flushing &&
                !vk_command_buffer_has_error(&cmd->vk)) {
               hk_zclear_set_ex(cmd, image, plane, base_array_layer,
                                layer_count, zs_word, layout_hidden);
            }
         } else if (size_uint4 <= UINT32_MAX &&
                    hk_stride_span_fits_u32(size_uint4, layer_stride_uint4_64,
                                            layer_count)) {
            const uint32_t count_uint4 = (uint32_t)size_uint4;
            const uint32_t layer_stride_uint4 =
               layer_stride_uint4_64 <= UINT32_MAX
                  ? (uint32_t)layer_stride_uint4_64
                  : 0;
            libagx_fill_uint4(
               cmd, agx_2d(agx_fill_uint4_threads_x(count_uint4), layer_count),
               barrier, address, layer_stride_uint4, count_uint4, c[0], c[1],
               c[2], c[3]);
            if (image->g17p_storage_decomp) {
               hk_g17p_storage_cmd_note_alias_write_ex(cmd, image, true, true);
               hk_g17p_storage_cmd_mark_clean(cmd, image, level, 1,
                                              base_array_layer, layer_count);
            } else {
               hk_g17p_storage_cmd_note_alias_write(cmd, image);
            }
            if ((depth_fill || stencil_fill) && level == 0 &&
                !cmd->state.deferred_clear_flushing &&
                !vk_command_buffer_has_error(&cmd->vk)) {
               hk_zclear_set_ex(cmd, image, plane, base_array_layer,
                                layer_count, zs_word, layout_hidden);
            }
         } else {
            for (uint32_t layer = 0; layer < layer_count; ++layer) {
               uint64_t chunk_addr =
                  address + (uint64_t)layer * layout->layer_stride_B;
               uint64_t remaining = size_uint4;
               while (remaining > 0) {
                  const uint32_t chunk =
                     (uint32_t)MIN2(remaining, (uint64_t)UINT32_MAX);
                  libagx_fill_uint4(
                     cmd, agx_2d(agx_fill_uint4_threads_x(chunk), 1), barrier,
                     chunk_addr, 0, chunk, c[0], c[1], c[2], c[3]);
                  chunk_addr += (uint64_t)chunk * 16;
                  remaining -= chunk;
               }
            }
            if (image->g17p_storage_decomp) {
               hk_g17p_storage_cmd_note_alias_write_ex(cmd, image, true, true);
               hk_g17p_storage_cmd_mark_clean(cmd, image, level, 1,
                                              base_array_layer, layer_count);
            } else {
               hk_g17p_storage_cmd_note_alias_write(cmd, image);
            }
            if ((depth_fill || stencil_fill) && level == 0 &&
                !cmd->state.deferred_clear_flushing &&
                !vk_command_buffer_has_error(&cmd->vk)) {
               hk_zclear_set_ex(cmd, image, plane, base_array_layer,
                                layer_count, zs_word, layout_hidden);
            }
         }
      }
   }

   hk_zclear_internal_end(cmd);
}

void
hk_clear_image_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                  enum pipe_format view_format, const uint32_t *clear_value,
                  const VkImageSubresourceRange *range, bool whole_3d,
                  bool layout_hidden)
{
   hk_clear_image_planes(cmd, image, view_format, clear_value, range, whole_3d,
                         false, layout_hidden);
}

void
hk_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
               enum pipe_format view_format, const uint32_t *clear_value,
               const VkImageSubresourceRange *range, bool whole_3d)
{
   hk_clear_image_ex(cmd, image, view_format, clear_value, range, whole_3d,
                     false);
}

bool
hk_clear_image_rect(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    VkImageAspectFlags aspect, uint32_t level, uint32_t layer,
                    const VkRect2D *rect, const uint32_t *clear_value)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (aspect != VK_IMAGE_ASPECT_DEPTH_BIT ||
       image->plane_count == 0 || !image->planes[0].addr ||
       image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->vk.create_flags &
        (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       level >= image->vk.mip_levels || layer >= image->vk.array_layers ||
       !rect || !clear_value || rect->offset.x < 0 || rect->offset.y < 0 ||
       !rect->extent.width || !rect->extent.height)
      return false;

   struct ail_layout *layout = &image->planes[0].layout;
   if (layout->sample_count_sa != 1 ||
       !ail_is_level_logically_compressed(layout, level) ||
       hk_image_clear_leaves_stale_metadata(dev, image, aspect, level))
      return false;

   enum pipe_format format;
   if (layout->format == PIPE_FORMAT_Z16_UNORM)
      format = PIPE_FORMAT_R16_UNORM;
   else if (layout->format == PIPE_FORMAT_Z32_FLOAT)
      format = PIPE_FORMAT_R32_FLOAT;
   else
      return false;

   const VkExtent3D level_extent = vk_image_mip_level_extent(&image->vk, level);
   const uint64_t x0 = (uint64_t)rect->offset.x;
   const uint64_t y0 = (uint64_t)rect->offset.y;
   const uint64_t x1 = x0 + rect->extent.width;
   const uint64_t y1 = y0 + rect->extent.height;
   if (x1 > level_extent.width || y1 > level_extent.height)
      return false;

   const struct ail_tile meta_tile = ail_metadata_tile(layout);
   if (meta_tile.width_el != 16 ||
       !util_is_power_of_two_nonzero(meta_tile.height_el))
      return false;
   if ((x0 % meta_tile.width_el) != 0 || (y0 % meta_tile.height_el) != 0 ||
       (x1 != level_extent.width && (x1 % meta_tile.width_el) != 0) ||
       (y1 != level_extent.height && (y1 % meta_tile.height_el) != 0))
      return false;

   const uint64_t size = ail_get_level_size_B(layout, level);
   if (size == 0)
      return false;
   const uint64_t size_uint4 = DIV_ROUND_UP(size, 16);
   const uint32_t meta_w = ail_metadata_width_tl(layout, level);
   const uint32_t meta_h = ail_metadata_height_tl(layout, level);
   const uint64_t meta_level_tl =
      (uint64_t)util_next_power_of_two(meta_w) * util_next_power_of_two(meta_h);
   if (!hk_stride_span_fits_u32(size_uint4, 0, 1) ||
       !hk_stride_span_fits_u32(meta_level_tl, 0, 1))
      return false;

   const uint32_t tile_x_off = (uint32_t)(x0 / meta_tile.width_el);
   const uint32_t tile_y_off = (uint32_t)(y0 / meta_tile.height_el);
   const uint32_t rect_w_tl =
      (uint32_t)(DIV_ROUND_UP(x1, meta_tile.width_el) - tile_x_off);
   const uint32_t rect_h_tl =
      (uint32_t)(DIV_ROUND_UP(y1, meta_tile.height_el) - tile_y_off);
   if (!rect_w_tl || !rect_h_tl ||
       tile_x_off + rect_w_tl > meta_w || tile_y_off + rect_h_tl > meta_h)
      return false;

   const unsigned blocksize_B = util_format_get_blocksize(format);
   assert(util_is_power_of_two_nonzero(blocksize_B) && blocksize_B <= 16);

   uint32_t c[4] = {0};
   uint32_t depth_word;
   if (layout->format == PIPE_FORMAT_Z16_UNORM) {
      const uint16_t z16 = hk_pack_z16_unorm(uif(clear_value[0]));
      depth_word = z16;
      const uint32_t splat = (uint32_t)z16 | ((uint32_t)z16 << 16);
      c[0] = c[1] = c[2] = c[3] = splat;
   } else {
      assert(layout->format == PIPE_FORMAT_Z32_FLOAT);
      depth_word = clear_value[0];
      c[0] = c[1] = c[2] = c[3] = depth_word;
   }
   const uint64_t address =
      image->planes[0].addr + ail_get_layer_level_B(layout, layer, level);
   const uint64_t meta_addr =
      image->planes[0].addr + layout->metadata_offset_B +
      ((uint64_t)layer * layout->compression_layer_stride_B) +
      layout->level_offsets_compressed_B[level];
   const uint32_t word = (uint32_t)ail_tile_mode_solid(format);
   const struct ail_tile tilesize = layout->tilesize_el[level];
   const uint32_t meta_tile_h_log2 = util_logbase2(meta_tile.height_el);
   const uint32_t blocksize_log2 = util_logbase2(blocksize_B);
   const enum agx_barrier barrier =
      (agx_chip_is_agx2(dev->dev.chip) ||
       agx_chip_elide_app_dispatch_barrier(dev->dev.chip)) &&
      hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER)
         ? AGX_BARRIER_OVERLAP
         : AGX_BARRIER_ALL;

   hk_cclear_note_image_non_att_use(cmd, image);
   hk_g17p_storage_cmd_note_alias_write(cmd, image);
   hk_zclear_internal_begin(cmd);
   hk_zclear_write_layers(cmd, image, 0, layer, 1);

   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note(
         dev,
         "image rect fast-clear (%u,%u)+%ux%u/%ux%u %s level=%u layer=%u",
         (unsigned)x0, (unsigned)y0, rect->extent.width, rect->extent.height,
         level_extent.width, level_extent.height,
         util_format_short_name(layout->format), level, layer);
   }

   struct agx_grid grid = agx_3d(rect_w_tl, rect_h_tl, 1);
   libagx_fast_clear(cmd, grid, barrier, meta_addr, address, meta_w, meta_h,
                     tilesize.width_el, tilesize.height_el, 0, 0,
                     meta_tile_h_log2, blocksize_log2, 0, c[0], c[1], c[2],
                     c[3], word, tile_x_off, tile_y_off);

   const bool full_level =
      x0 == 0 && y0 == 0 && x1 == level_extent.width &&
      y1 == level_extent.height;
   if (full_level && level == 0 && !vk_command_buffer_has_error(&cmd->vk))
      hk_zclear_set(cmd, image, 0, layer, 1, depth_word);

   hk_zclear_internal_end(cmd);
   return true;
}

void
hk_init_zero_compressed_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                              const VkImageSubresourceRange *range)
{
   const uint32_t zero[4] = {0};
   hk_clear_image_planes(cmd, image, PIPE_FORMAT_NONE, zero, range, true, true,
                         false);
}

/* Clear one level of an image with a render of its own for every layer: the
 * clear is its load op, and it draws nothing. */
void
hk_clear_image_with_render(struct hk_cmd_buffer *cmd, struct hk_image *image,
                           const VkClearValue *value,
                           const VkImageSubresourceRange *range)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_meta_save save;

   assert(vk_image_subresource_level_count(&image->vk, range) == 1);
   perf_debug(cmd, "Image clear (render)");

   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   if (range->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
      vk_meta_clear_color_image(&cmd->vk, &dev->meta, &image->vk,
                                VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                image->vk.format, &value->color, 1, range);
   } else {
      vk_meta_clear_depth_stencil_image(&cmd->vk, &dev->meta, &image->vk,
                                        VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                        &value->depthStencil, 1, range);
   }
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

/* Clear a batch of disjoint same-extent whole-subresource deferred clears
 * (up to HK_MAX_RTS colour targets plus an optional depth/stencil image) in a
 * single empty render pass so M5/M6 compressed clear metadata is written via
 * native EOT/ZLS without paying one VDM kick per attachment. */
struct hk_cs *
hk_clear_deferred_batch_with_render(
   struct hk_cmd_buffer *cmd,
   const struct hk_deferred_clear *const *color_entries, unsigned color_count,
   const struct hk_deferred_clear *depth_entry,
   const struct hk_deferred_clear *stencil_entry, uint32_t width,
   uint32_t height, bool from_gfx)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   if (!disp->CreateImageView || !disp->CmdBeginRendering ||
       !disp->CmdEndRendering)
      return NULL;

   assert(color_count <= HK_MAX_RTS);
   assert(color_count > 0 || depth_entry || stencil_entry);

   VkRenderingAttachmentInfo color_atts[HK_MAX_RTS];
   for (unsigned i = 0; i < color_count; ++i) {
      const struct hk_deferred_clear *e = color_entries[i];
      const VkFormat view_fmt =
         e->format != VK_FORMAT_UNDEFINED ? e->format : e->image->vk.format;
      const VkImageViewUsageCreateInfo view_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &view_usage,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .image = hk_image_to_handle(e->image),
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = view_fmt,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = e->base_mip_level,
            .levelCount = 1,
            .baseArrayLayer = e->base_array_layer,
            .layerCount = 1,
         },
      };
      VkImageView view = VK_NULL_HANDLE;
      VkResult res =
         vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info, &view);
      if (unlikely(res != VK_SUCCESS))
         return NULL;

      color_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = e->value,
      };
   }

   VkRenderingAttachmentInfo depth_att = {0}, stencil_att = {0};
   if (depth_entry || stencil_entry) {
      const struct hk_deferred_clear *ds =
         depth_entry ? depth_entry : stencil_entry;
      const VkImageAspectFlags ds_aspects =
         (depth_entry ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
         (stencil_entry ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
      const VkImageViewUsageCreateInfo view_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &view_usage,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .image = hk_image_to_handle(ds->image),
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ds->image->vk.format,
         .subresourceRange = {
            .aspectMask = ds_aspects,
            .baseMipLevel = ds->base_mip_level,
            .levelCount = 1,
            .baseArrayLayer = ds->base_array_layer,
            .layerCount = 1,
         },
      };
      VkImageView ds_view = VK_NULL_HANDLE;
      VkResult res =
         vk_meta_create_image_view(&cmd->vk, &dev->meta, &view_info, &ds_view);
      if (unlikely(res != VK_SUCCESS))
         return NULL;

      if (depth_entry) {
         depth_att = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_view,
            .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = depth_entry->value,
         };
      }
      if (stencil_entry) {
         stencil_att = (VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_view,
            .imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = stencil_entry->value,
         };
      }
   }

   const VkRenderingInfo render_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {
         .offset = {0, 0},
         .extent = {width, height},
      },
      .layerCount = 1,
      .colorAttachmentCount = color_count,
      .pColorAttachments = color_count ? color_atts : NULL,
      .pDepthAttachment = depth_entry ? &depth_att : NULL,
      .pStencilAttachment = stencil_entry ? &stencil_att : NULL,
   };

   const unsigned saved_dc_count = cmd->state.deferred_clear_count;
   const struct hk_pending_z_store saved_pending_z = cmd->state.pending_z_store;
   const struct hk_pending_msaa_resolve saved_pending_resolve =
      cmd->state.pending_msaa_resolve;
   const struct hk_pending_dual_store saved_pending_dual =
      cmd->state.pending_dual_store;
   const struct hk_pass_merge_candidate saved_pass_merge = cmd->pass_merge;
   const uint32_t saved_undef_count = cmd->undef_contents.count;
   const uint32_t saved_oq_begin_seq =
      cmd->used_gfx ? cmd->state.gfx.occlusion.begin_render_seq : UINT32_MAX;
   struct list_head *const before_new = cmd->control_streams.prev;

   cmd->state.deferred_clear_count = 0;
   cmd->pass_merge.valid = false;
   cmd->state.coalescing_clear_vdm = true;

   if (!from_gfx) {
      uint64_t lo = UINT64_MAX, hi = 0, bloom = 0;
      bool va_ok = true;
      for (unsigned i = 0; i < color_count; ++i) {
         uint64_t ilo, ihi;
         hk_image_va_range(color_entries[i]->image, &ilo, &ihi);
         if (ilo < ihi) {
            lo = MIN2(lo, ilo);
            hi = MAX2(hi, ihi);
         } else {
            va_ok = false;
         }
         bloom |= hk_image_att_bloom_cmd(cmd, &color_entries[i]->image->vk);
      }
      if (depth_entry || stencil_entry) {
         const struct hk_image *ds_img =
            (depth_entry ? depth_entry : stencil_entry)->image;
         uint64_t ilo, ihi;
         hk_image_va_range(ds_img, &ilo, &ihi);
         if (ilo < ihi) {
            lo = MIN2(lo, ilo);
            hi = MAX2(hi, ihi);
         } else {
            va_ok = false;
         }
         bloom |= hk_image_att_bloom_cmd(cmd, &ds_img->vk);
      }
      if (!va_ok || lo >= hi)
         lo = hi = 0;
      hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false, bloom);
   }

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   disp->CmdBeginRendering(hk_cmd_buffer_to_handle(cmd), &render_info);
   disp->CmdEndRendering(hk_cmd_buffer_to_handle(cmd));
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (!from_gfx)
      hk_sync_xfer_end(cmd);

   cmd->state.coalescing_clear_vdm = false;
   cmd->state.deferred_clear_count = saved_dc_count;
   cmd->state.pending_z_store = saved_pending_z;
   cmd->state.pending_msaa_resolve = saved_pending_resolve;
   cmd->state.pending_dual_store = saved_pending_dual;
   cmd->pass_merge = saved_pass_merge;
   cmd->undef_contents.count = saved_undef_count;
   if (cmd->used_gfx)
      cmd->state.gfx.occlusion.begin_render_seq = saved_oq_begin_seq;

   if (vk_command_buffer_has_error(&cmd->vk) ||
       before_new->next == &cmd->control_streams ||
       before_new->next != cmd->control_streams.prev) {
      while (cmd->control_streams.prev != before_new) {
         struct hk_cs *extra =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         hk_drop_deferred_clear_vdm(cmd, extra);
      }
      return NULL;
   }

   struct hk_cs *new_cs = list_entry(before_new->next, struct hk_cs, node);
   if (new_cs->type != HK_CS_VDM) {
      hk_drop_deferred_clear_vdm(cmd, new_cs);
      return NULL;
   }
   return new_cs;
}

static void
hk_xfer_note_image_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                         const VkClearValue *value,
                         const VkImageSubresourceRange *range,
                         bool render_clear, bool layout_hidden,
                         uint8_t sync_reach)
{
   if (vk_command_buffer_has_error(&cmd->vk) || range->baseMipLevel != 0)
      return;

   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (range->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
      if (layer_count <= HK_CCLEAR_LAYERS) {
         for (uint32_t l = 0; l < layer_count; ++l) {
            hk_cclear_note_clear_layer_sync(
               cmd, image, range->baseArrayLayer + l, PIPE_FORMAT_NONE,
               &value->color, false, layout_hidden, sync_reach, false, 0,
               false);
         }
      }
   } else if (render_clear) {
      hk_zclear_note_clear_aspect_sync(cmd, image, range->aspectMask,
                                       range->baseArrayLayer, layer_count,
                                       &value->depthStencil, false,
                                       layout_hidden, sync_reach, false, 0,
                                       false);
   }
}

/* vkCmdClear*Image(), if it isn't deferred */
static void
hk_xfer_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    VkImageLayout imageLayout, const VkClearValue *value,
                    uint32_t range_count, const VkImageSubresourceRange *ranges)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cclear_note_image_non_att_use(cmd, image);
   const bool layout_hidden =
      !cmd->in_meta &&
      hk_cclear_image_layout_hides_storage(image, image->vk.usage, imageLayout);
   const uint8_t sync_reach =
      (!cmd->in_meta && !layout_hidden &&
       imageLayout == VK_IMAGE_LAYOUT_GENERAL)
         ? HK_CSYNC_TRANSFER
         : 0;

   for (uint32_t r = 0; r < range_count; r++) {
      VkImageSubresourceRange range = ranges[r];
      uint32_t words[4];
      if (range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
         memcpy(words, value->color.uint32, sizeof(words));
      } else {
         words[0] = fui(value->depthStencil.depth);
         words[1] = value->depthStencil.stencil;
         words[2] = words[3] = 0;
      }

      if (!agx_chip_raw_metadata_writes_stale(dev->dev.chip)) {
         hk_clear_image_ex(cmd, image, PIPE_FORMAT_NONE, words, &range,
                           true /* whole 3D */, layout_hidden);
         hk_xfer_note_image_clear(cmd, image, value, &range, false,
                                  layout_hidden, sync_reach);
         continue;
      }

      const uint32_t level_count =
         vk_image_subresource_level_count(&image->vk, &range);
      range.levelCount = 1;
      for (uint32_t l = 0; l < level_count; l++, range.baseMipLevel++) {
         if (hk_image_clear_leaves_stale_metadata(dev, image, range.aspectMask,
                                                  range.baseMipLevel)) {
            hk_clear_image_with_render(cmd, image, value, &range);
            hk_xfer_note_image_clear(cmd, image, value, &range, true,
                                     layout_hidden, sync_reach);
         } else {
            hk_clear_image_ex(cmd, image, PIPE_FORMAT_NONE, words, &range,
                              true /* whole 3D */, layout_hidden);
            hk_xfer_note_image_clear(cmd, image, value, &range, false,
                                     layout_hidden, sync_reach);
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain_keep_markers(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);
   hk_cmd_note_alias_fd_image(cmd, image);

   const VkClearValue value = {.color = *pColor};
   const bool layout_hidden =
      !cmd->in_meta && hk_clear_layout_hides_storage(imageLayout);
   if (hk_defer_clear_ex(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, &value,
                         rangeCount, pRanges, layout_hidden))
      return;

   if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy)) {
      hk_frame_anatomy_note(
         hk_cmd_buffer_device(cmd),
         "clear not deferred: %ux%u %s ranges=%u levels=%u layers=%u usage=0x%x compressed=%u",
         image->vk.extent.width, image->vk.extent.height,
         util_format_short_name(hk_format_to_pipe_format(image->vk.format)),
         rangeCount, image->vk.mip_levels, image->vk.array_layers,
         (unsigned)image->vk.usage, image->planes[0].layout.compressed);
   }

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(image);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false,
                                hk_image_att_bloom_cmd(cmd, &image->vk));
   hk_xfer_clear_image(cmd, image, imageLayout, &value, rangeCount, pRanges);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain_keep_markers(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);
   hk_cmd_note_alias_fd_image(cmd, image);

   const VkClearValue value = {.depthStencil = *pDepthStencil};
   const bool layout_hidden =
      !cmd->in_meta && hk_clear_layout_hides_storage(imageLayout);
   if (rangeCount == 1 &&
       hk_defer_clear_ex(cmd, image, pRanges[0].aspectMask, &value, rangeCount,
                         pRanges, layout_hidden))
      return;

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   const bool sparse_ro_dst = hk_image_is_sparse_ro_only(image);
   const bool prev_sparse_ro_xfer = cmd->state.sparse_ro_xfer_write;
   if (unlikely(sparse_ro_dst))
      cmd->state.sparse_ro_xfer_write = true;
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false,
                                hk_image_att_bloom_cmd(cmd, &image->vk));
   hk_xfer_clear_image(cmd, image, imageLayout, &value, rangeCount, pRanges);
   hk_sync_xfer_end(cmd);
   if (unlikely(sparse_ro_dst))
      hk_cmd_finish_sparse_ro_xfer_write(cmd, prev_sparse_ro_xfer);
}
