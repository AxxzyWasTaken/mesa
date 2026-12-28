/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include <string.h>

#include "util/format/u_format.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"

#include "hk_agx3b_storage_decomp.h"
#include "hk_attachment_footprint.h"
#include "hk_buffer.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_sync.h"

static_assert(HK_CCLEAR_ATTACHMENTS <= HK_MAX_RTS,
              "HK_CCLEAR_ATTACHMENTS must fit in HK_MAX_RTS");
static_assert(HK_DEAD_CLEAR_MAX_PLANES >= HK_MAX_RTS + 2,
              "HK_DEAD_CLEAR_MAX_PLANES must hold HK_MAX_RTS + depth + stencil");

bool
hk_cclear_texel_value(enum pipe_format format, const VkClearColorValue *clear,
                      VkClearColorValue *texel)
{
   if (format == PIPE_FORMAT_NONE)
      return false;

   /* R11G11B10_FLOAT has UTIL_FORMAT_LAYOUT_OTHER: admit finite non-negative
    * normal or zero values that are exact in the packed format so CPU pack and
    * GPU tile conversion match bit-for-bit without rounding ambiguity or
    * denormal flushing. */
   if (format == PIPE_FORMAT_R11G11B10_FLOAT) {
      for (unsigned i = 0; i < 3; ++i) {
         const float raw = clear->float32[i];
         const float limit = i < 2 ? 65024.0f : 64512.0f;
         if (!isfinite(raw) || raw < 0.0f || raw > limit)
            return false;
      }
      uint32_t packed[4] = {0};
      util_format_pack_rgba(format, packed, clear, 1);
      util_format_unpack_rgba(format, texel, packed, 1);
      for (unsigned i = 0; i < 3; ++i) {
         const float v = texel->float32[i];
         if (!isfinite(v) || (v != 0.0f && v < 0x1p-14f) ||
             v != clear->float32[i])
            return false;
      }
      return true;
   }

   const struct util_format_description *desc = util_format_description(format);
   const int first = util_format_get_first_non_void_channel(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN || first < 0 ||
       (desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB &&
        desc->colorspace != UTIL_FORMAT_COLORSPACE_SRGB))
      return false;

   /* Pure integer formats (array or packed, up to 32 bits per channel): the
    * tile takes the masked integers bit-for-bit identically to a fill. */
   if (util_format_is_pure_integer(format)) {
      if (desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB || desc->is_mixed)
         return false;
      for (unsigned i = 0; i < desc->nr_channels; ++i) {
         if (desc->channel[i].type != UTIL_FORMAT_TYPE_VOID &&
             desc->channel[i].size > 32)
            return false;
      }
      uint32_t packed[4] = {0};
      util_format_pack_rgba(format, packed, clear, 1);
      util_format_unpack_rgba(format, texel, packed, 1);
      return true;
   }

   const struct util_format_channel_description *chan = &desc->channel[first];

   /* Array floating-point formats (F16 / F32). */
   if (desc->is_array && desc->colorspace == UTIL_FORMAT_COLORSPACE_RGB &&
       chan->type == UTIL_FORMAT_TYPE_FLOAT && chan->size >= 16 &&
       chan->size <= 32) {
      uint32_t packed[4] = {0};
      util_format_pack_rgba(format, packed, clear, 1);
      util_format_unpack_rgba(format, texel, packed, 1);

      /* Shaders may flush denormals, of the format or of a 32-bit float, and
       * change the bits of a NaN. */
      const float smallest = chan->size == 16 ? 0x1p-14f : FLT_MIN;
      for (unsigned i = 0; i < 4; ++i) {
         const float v = texel->float32[i];
         if (!isfinite(v) || (v != 0.0f && fabsf(v) < smallest))
            return false;
      }
      return true;
   }

   /* Normalized RGB/sRGB formats (UNORM, SNORM, SRGB; array or packed such as
    * R10G10B10A2_UNORM): exact 0.0 and 1.0 endpoints map identically across
    * CPU packing, texture load, and hardware tile clear (avoiding intermediate
    * rounding differences and SNORM -1.0 bit-pattern ambiguity). */
   if (desc->is_mixed)
      return false;
   for (unsigned i = 0; i < desc->nr_channels; ++i) {
      const struct util_format_channel_description *c = &desc->channel[i];
      if (c->type == UTIL_FORMAT_TYPE_VOID)
         continue;
      if (!c->normalized ||
          (c->type != UTIL_FORMAT_TYPE_UNSIGNED &&
           c->type != UTIL_FORMAT_TYPE_SIGNED) ||
          c->size > 16)
         return false;
   }
   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] >= 4)
         continue;
      const float v = clear->float32[c];
      if (v != 0.0f && v != 1.0f)
         return false;
   }

   uint32_t packed[4] = {0};
   util_format_pack_rgba(format, packed, clear, 1);
   util_format_unpack_rgba(format, texel, packed, 1);
   return true;
}

/* Mip 0 of one layer of a plain two-dimensional colour image (compressed or
 * not). */
bool
hk_cclear_describe_layer(const struct hk_image *image, unsigned layer,
                         struct hk_cclear_layer *out)
{
   const struct hk_image_plane *plane = &image->planes[0];
   const struct ail_layout *layout = &plane->layout;

   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->plane_count != 1 ||
       image->vk.mip_levels < 1 || layer >= image->vk.array_layers ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       !plane->addr || !plane->mem || plane->va ||
       layout->sparse_residency || layout->mipmapped_z || !layout->size_B ||
       layout->depth_px != image->vk.array_layers)
      return false;

   const uint64_t base = plane->addr;
   uint64_t lo = 0, hi = 0, meta_lo = 0, meta_hi = 0;

   if (image->vk.mip_levels == 1) {
      if (layout->depth_px == 1) {
         lo = base;
         hi = base + layout->size_B;
      } else {
         const uint64_t data_limit =
            layout->compressed ? layout->metadata_offset_B : layout->size_B;
         if (!layout->layer_stride_B || data_limit > layout->size_B ||
             layout->layer_stride_B > data_limit / layout->depth_px)
            return false;
         lo = base + (uint64_t)layer * layout->layer_stride_B;
         hi = lo + layout->layer_stride_B;
         if (layout->compressed) {
            if (!layout->metadata_offset_B ||
                layout->metadata_offset_B > layout->size_B ||
                !layout->compression_layer_stride_B ||
                layout->compression_layer_stride_B >
                   (layout->size_B - layout->metadata_offset_B) /
                      layout->depth_px)
               return false;
            meta_lo = base + layout->metadata_offset_B +
                      (uint64_t)layer * layout->compression_layer_stride_B;
            meta_hi = meta_lo + layout->compression_layer_stride_B;
         }
      }
   } else {
      if (layout->levels != image->vk.mip_levels)
         return false;
      struct hk_attachment_spans spans;
      if (!hk_attachment_plane_spans(layout, base, 0, 1, layer, 1, true,
                                     &spans))
         return false;
      const uint64_t expected_data_lo =
         base + ail_get_layer_level_B(layout, layer, 0);
      if (!layout->compressed) {
         if (spans.count != 1 || spans.list[0].pointer != expected_data_lo ||
             !spans.list[0].size || spans.list[0].size >= layout->size_B)
            return false;
         lo = spans.list[0].pointer;
         hi = lo + spans.list[0].size;
      } else {
         const uint64_t expected_meta_lo =
            base + layout->metadata_offset_B +
            (uint64_t)layer * layout->compression_layer_stride_B +
            layout->level_offsets_compressed_B[0];
         if (spans.count != 2 || spans.list[0].pointer != expected_data_lo ||
             !spans.list[0].size || spans.list[1].pointer != expected_meta_lo ||
             !spans.list[1].size)
            return false;
         lo = spans.list[0].pointer;
         hi = lo + spans.list[0].size;
         meta_lo = spans.list[1].pointer;
         meta_hi = meta_lo + spans.list[1].size;
      }
   }

   *out = (struct hk_cclear_layer){
      .lo = lo,
      .hi = hi,
      .meta_lo = meta_lo,
      .meta_hi = meta_hi,
      .format = layout->format,
      .width = image->vk.extent.width,
      .height = image->vk.extent.height,
      .layer = layer,
      .mem = plane->mem,
      .compressed = layout->compressed,
   };
   return true;
}

static inline bool
hk_cclear_overlaps(const struct hk_cclear_layer *layer, uint64_t lo,
                   uint64_t hi)
{
   return (layer->lo < hi && lo < layer->hi) ||
          (layer->meta_lo < layer->meta_hi && layer->meta_lo < hi &&
           lo < layer->meta_hi);
}

static bool
hk_cclear_same(const struct hk_cclear_layer *a, const struct hk_cclear_layer *b)
{
   return a->lo == b->lo && a->hi == b->hi && a->meta_lo == b->meta_lo &&
          a->meta_hi == b->meta_hi && a->layer == b->layer &&
          a->format == b->format && a->width == b->width &&
          a->height == b->height && a->compressed == b->compressed;
}

static void
hk_cclear_drop_range(struct hk_cclear_layer *layers, uint8_t *count,
                     uint64_t lo, uint64_t hi)
{
   if (lo >= hi)
      return;
   unsigned kept = 0;
   for (unsigned i = 0; i < *count; ++i) {
      if (hk_cclear_overlaps(&layers[i], lo, hi))
         continue;
      if (kept != i)
         layers[kept] = layers[i];
      kept++;
   }
   *count = kept;
}

void
hk_cclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!c->layer_count || lo >= hi)
      return;
   hk_cclear_drop_range(c->layers, &c->layer_count, lo, hi);
}

void
hk_cclear_fills_begin(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
}

bool
hk_cclear_image_is_non_aliased(const struct hk_image *image)
{
   if (!image || !image->va_bind_tracked || image->disjoint ||
       image->swapchain_memory || image->ax03 ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types != 0 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       (image->plane_count != 1 &&
        !(image->plane_count == 2 &&
          hk_split_depth_stencil(image->vk.format))))
      return false;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *plane = &image->planes[p];
      const struct hk_device_memory *mem = plane->mem;
      if (!plane->addr || plane->va || !plane->layout.size_B || !mem ||
          mem->alias_import || mem->alias_fd || mem->host_alias_tracked ||
          mem->vk.export_handle_types != 0 ||
          mem->vk.import_handle_type != 0 || mem->vk.host_ptr != NULL ||
          (mem->bo && (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                         AGX_BO_HOST_PTR))))
         return false;
   }

   return __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) == 0;
}

void
hk_cclear_note_clear_layer_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                              unsigned layer_idx, enum pipe_format format,
                              const VkClearColorValue *value, bool exposed,
                              bool layout_hidden, bool hidden_shader,
                              uint64_t alias_gen, bool alias_gen_valid)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!cmd->zclear.enabled)
      return;

   struct hk_cclear_layer layer;
   const bool described =
      value != NULL && hk_cclear_describe_layer(image, layer_idx, &layer);
   if (c->layer_count) {
      if (described) {
         hk_cclear_drop_range(c->layers, &c->layer_count, layer.lo, layer.hi);
         hk_cclear_drop_range(c->layers, &c->layer_count, layer.meta_lo,
                              layer.meta_hi);
      } else {
         uint64_t lo, hi;
         hk_image_va_range(image, &lo, &hi);
         hk_cclear_drop_range(c->layers, &c->layer_count, lo, hi);
      }
   }

   /* A user deferred clear recorded outside meta already checked cmd->in_meta
    * into e->zclear_tainted and may flush when a later disjoint meta transfer
    * requests a control stream after noting its own destination write. */
   if (!described || cmd->state.conditional.active || cmd->zclear.pass_depth ||
       (cmd->in_meta && !cmd->state.deferred_clear_flushing) ||
       cmd->sync.brl_transition_active)
      return;

   const struct hk_cs *open[] = {cmd->current_cs.cs, cmd->current_cs.pre_gfx,
                                 cmd->current_cs.post_gfx};
   for (unsigned i = 0; i < ARRAY_SIZE(open); ++i) {
      if (open[i] && open[i]->imm_writes.size)
         return;
   }

   if ((format != PIPE_FORMAT_NONE && format != layer.format) ||
       !hk_cclear_texel_value(layer.format, value, &layer.value))
      return;
   layer.exposed = exposed;
   if (hidden_shader) {
      if (alias_gen_valid) {
         layer.hidden_shader = true;
         layer.alias_gen = alias_gen;
         layer.alias_gen_valid = true;
         if (layout_hidden && hk_cclear_image_is_non_aliased(image))
            layer.layout_hidden = true;
      } else {
         layer.exposed = true;
      }
   } else if (layout_hidden) {
      struct hk_device *dev =
         cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
      if (dev) {
         /* Dekker order paired with hk_sync_note_*_va_bind() (store
          * has_va_alias=1 then fetch_add image_va_alias_gen): load
          * image_va_alias_gen BEFORE has_va_alias so any concurrent or later
          * overlapping image/buffer bind either shows up here or mismatches at
          * submit. */
         const uint64_t gen =
            __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
         if (hk_cclear_image_is_non_aliased(image)) {
            layer.layout_hidden = true;
            layer.alias_gen = gen;
            layer.alias_gen_valid = true;
         }
      }
   }

   if (c->layer_count == HK_CCLEAR_LAYERS) {
      memmove(&c->layers[0], &c->layers[1],
              (HK_CCLEAR_LAYERS - 1) * sizeof(c->layers[0]));
      c->layer_count--;
   }
   c->layers[c->layer_count++] = layer;

   /* For the passes recorded from now on. A pass that reads a mix of two
    * values builds a program no submission uses. */
   for (unsigned i = 0; i < ARRAY_SIZE(image->cclear_value); ++i)
      p_atomic_set(&image->cclear_value[i], layer.value.uint32[i]);
   p_atomic_set(&image->cclear_passes, HK_CCLEAR_PASSES);
}

void
hk_cclear_note_clear_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                        enum pipe_format format, const VkClearColorValue *value,
                        bool exposed, bool layout_hidden, bool hidden_shader,
                        uint64_t alias_gen, bool alias_gen_valid)
{
   hk_cclear_note_clear_layer_ex(cmd, image, 0, format, value, exposed,
                                 layout_hidden, hidden_shader, alias_gen,
                                 alias_gen_valid);
}

void
hk_cclear_note_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                     enum pipe_format format, const VkClearColorValue *value,
                     bool exposed)
{
   hk_cclear_note_clear_ex(cmd, image, format, value, exposed, false, false, 0,
                           false);
}

void
hk_cclear_note_fill(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    enum pipe_format format, const VkClearColorValue *value)
{
   hk_cclear_note_clear(cmd, image, format, value, false);
}

void
hk_cclear_fills_end(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
}

static void
hk_cclear_record_expose_range(struct hk_cclear_state *c, uint64_t lo,
                              uint64_t hi)
{
   if (c->expose_all || lo >= hi)
      return;
   for (unsigned i = 0; i < c->expose_range_count; ++i) {
      if (c->expose_ranges[i].lo <= lo && hi <= c->expose_ranges[i].hi)
         return;
   }
   if (c->expose_range_count == HK_CCLEAR_EXPOSE_RANGES) {
      c->expose_all = true;
      return;
   }
   c->expose_ranges[c->expose_range_count++] =
      (struct hk_cclear_range){lo, hi};
}

/* Always append (never deduplicate against earlier indices) because VDMs
 * snapshot att_only_expose_count as a monotonic watermark. */
static void
hk_cclear_record_att_only_expose_range(struct hk_cclear_state *c, uint64_t lo,
                                       uint64_t hi)
{
   if (lo >= hi)
      return;
   if (c->att_only_expose_count == HK_CCLEAR_EXPOSE_RANGES) {
      c->att_only_expose_all_gen++;
      return;
   }
   c->att_only_expose_ranges[c->att_only_expose_count++] =
      (struct hk_cclear_range){lo, hi};
}

static void
hk_cclear_clear_all_hidden(struct hk_cmd_buffer *cmd)
{
   struct hk_cclear_state *c = &cmd->cclear;
   struct hk_zclear_state *z = &cmd->zclear;
   for (unsigned k = 0; k < c->layer_count; ++k)
      c->layers[k].layout_hidden = false;
   for (unsigned k = 0; k < z->layer_count; ++k)
      z->layers[k].layout_hidden = false;
}

static void
hk_cclear_clear_hidden_range(struct hk_cmd_buffer *cmd, uint64_t lo,
                             uint64_t hi)
{
   if (lo >= hi)
      return;
   struct hk_cclear_state *c = &cmd->cclear;
   struct hk_zclear_state *z = &cmd->zclear;
   for (unsigned k = 0; k < c->layer_count; ++k) {
      if (hk_cclear_overlaps(&c->layers[k], lo, hi))
         c->layers[k].layout_hidden = false;
   }
   for (unsigned k = 0; k < z->layer_count; ++k) {
      if ((z->layers[k].data.lo < hi && lo < z->layers[k].data.hi) ||
          (z->layers[k].meta.lo < z->layers[k].meta.hi &&
           z->layers[k].meta.lo < hi && lo < z->layers[k].meta.hi))
         z->layers[k].layout_hidden = false;
   }
}

void
hk_cclear_note_image_exposed(struct hk_cmd_buffer *cmd,
                             const struct hk_image *image)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!image) {
      c->expose_all = true;
      c->att_only_expose_all_gen++;
      hk_cclear_clear_all_hidden(cmd);
      return;
   }

   uint64_t lo = 0, hi = 0;
   hk_image_va_range(image, &lo, &hi);
   if (lo >= hi || image->disjoint || image->ax03 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))) {
      c->expose_all = true;
      c->att_only_expose_all_gen++;
      hk_cclear_clear_all_hidden(cmd);
      return;
   }

   hk_cclear_record_expose_range(c, lo, hi);
   hk_cclear_record_att_only_expose_range(c, lo, hi);
   hk_cclear_clear_hidden_range(cmd, lo, hi);
}

void
hk_cclear_note_image_non_att_use(struct hk_cmd_buffer *cmd,
                                 const struct hk_image *image)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!image) {
      c->att_only_expose_all_gen++;
      return;
   }
   uint64_t lo = 0, hi = 0;
   hk_image_va_range(image, &lo, &hi);
   if (lo >= hi || image->disjoint || image->ax03 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))) {
      c->att_only_expose_all_gen++;
      return;
   }
   hk_cclear_record_att_only_expose_range(c, lo, hi);
}

void
hk_cclear_note_barrier(struct hk_cmd_buffer *cmd,
                       const VkDependencyInfo *info)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!info ||
       (!info->bufferMemoryBarrierCount && !info->imageMemoryBarrierCount))
      return;

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->buffer == VK_NULL_HANDLE) {
         c->expose_all = true;
         c->att_only_expose_all_gen++;
         hk_cclear_clear_all_hidden(cmd);
         return;
      }
      VK_FROM_HANDLE(hk_buffer, buf, b->buffer);
      if ((buf->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
          buf->va != NULL || buf->raw_addr_wrapper ||
          !buf->vk.device_address || b->offset > buf->vk.size) {
         c->expose_all = true;
         c->att_only_expose_all_gen++;
         hk_cclear_clear_all_hidden(cmd);
         return;
      }
      const uint64_t size =
         b->size == VK_WHOLE_SIZE ? (buf->vk.size - b->offset) : b->size;
      if (!size)
         continue;
      if (size > buf->vk.size - b->offset ||
          buf->vk.device_address > UINT64_MAX - b->offset ||
          buf->vk.device_address + b->offset > UINT64_MAX - size) {
         c->expose_all = true;
         c->att_only_expose_all_gen++;
         hk_cclear_clear_all_hidden(cmd);
         return;
      }
      const uint64_t blo = buf->vk.device_address + b->offset;
      const uint64_t bhi = blo + size;
      hk_cclear_record_expose_range(c, blo, bhi);
      hk_cclear_record_att_only_expose_range(c, blo, bhi);
      hk_cclear_clear_hidden_range(cmd, blo, bhi);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->image == VK_NULL_HANDLE) {
         c->expose_all = true;
         c->att_only_expose_all_gen++;
         hk_cclear_clear_all_hidden(cmd);
         return;
      }
      VK_FROM_HANDLE(hk_image, b_img, b->image);
      uint64_t ilo = 0, ihi = 0;
      hk_image_va_range(b_img, &ilo, &ihi);
      const bool unknown_va =
         ilo >= ihi || b_img->disjoint || b_img->ax03 ||
         (b_img->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT));
      if (unknown_va) {
         c->expose_all = true;
         c->att_only_expose_all_gen++;
         hk_cclear_clear_all_hidden(cmd);
         return;
      }

      const VkImageAspectFlags b_aspects = b->subresourceRange.aspectMask;
      const uint32_t b_mips =
         vk_image_subresource_level_count(&b_img->vk, &b->subresourceRange);
      const uint32_t b_layers =
         vk_image_subresource_layer_count(&b_img->vk, &b->subresourceRange);
      const bool split_ds =
         b_img->plane_count == 2 && hk_split_depth_stencil(b_img->vk.format);

      for (unsigned p = 0; p < b_img->plane_count; ++p) {
         const struct hk_image_plane *plane = &b_img->planes[p];
         const VkImageAspectFlags plane_aspect =
            split_ds
               ? (p == 0 ? VK_IMAGE_ASPECT_DEPTH_BIT
                         : VK_IMAGE_ASPECT_STENCIL_BIT)
               : b_img->vk.aspects;
         if (b_aspects != 0 && plane_aspect != 0 &&
             (b_aspects & plane_aspect) == 0)
            continue;

         const uint64_t plo = plane->addr;
         const uint64_t phi = plo + plane->layout.size_B;
         if (!plo || plo >= phi) {
            c->expose_all = true;
            c->att_only_expose_all_gen++;
            hk_cclear_clear_all_hidden(cmd);
            return;
         }

         const VkImageAspectFlags hit_aspects =
            b_aspects ? (b_aspects & plane_aspect) : plane_aspect;
         const bool exposes_storage =
            b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
            b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
            !hk_clear_layout_hides_storage(b->newLayout);
         const bool exposes_att_only =
            b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
            b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
            !hk_clear_layout_att_only(b->newLayout, hit_aspects);

         struct hk_attachment_spans spans;
         if (b_mips > 0 && b_layers > 0 &&
             hk_attachment_plane_spans(&plane->layout, plo,
                                       b->subresourceRange.baseMipLevel, b_mips,
                                       b->subresourceRange.baseArrayLayer,
                                       b_layers, true, &spans)) {
            /* Narrowed spans ready. */
         } else {
            spans.count = 1;
            spans.list[0] = (struct drm_asahi_attachment){
               .pointer = plo,
               .size = plane->layout.size_B,
            };
         }

         if (exposes_storage) {
            for (unsigned s = 0; s < spans.count; ++s) {
               const uint64_t slo = spans.list[s].pointer;
               const uint64_t shi = slo + spans.list[s].size;
               hk_cclear_record_expose_range(c, slo, shi);
               hk_cclear_clear_hidden_range(cmd, slo, shi);
            }
         } else {
            /* Conservatively clear layout_hidden on any tracked layer that
             * partially aliases this plane outside [plo, phi). */
            struct hk_zclear_state *z = &cmd->zclear;
            for (unsigned k = 0; k < c->layer_count; ++k) {
               if (!c->layers[k].layout_hidden ||
                   !hk_cclear_overlaps(&c->layers[k], plo, phi))
                  continue;
               const bool inside =
                  c->layers[k].lo >= plo && c->layers[k].hi <= phi &&
                  (c->layers[k].meta_lo >= c->layers[k].meta_hi ||
                   (c->layers[k].meta_lo >= plo &&
                    c->layers[k].meta_hi <= phi));
               if (!inside)
                  c->layers[k].layout_hidden = false;
            }
            for (unsigned k = 0; k < z->layer_count; ++k) {
               if (!z->layers[k].layout_hidden)
                  continue;
               const bool ov =
                  (z->layers[k].data.lo < phi && plo < z->layers[k].data.hi) ||
                  (z->layers[k].meta.lo < z->layers[k].meta.hi &&
                   z->layers[k].meta.lo < phi && plo < z->layers[k].meta.hi);
               if (!ov)
                  continue;
               const bool inside =
                  z->layers[k].data.lo >= plo && z->layers[k].data.hi <= phi &&
                  (z->layers[k].meta.lo >= z->layers[k].meta.hi ||
                   (z->layers[k].meta.lo >= plo &&
                    z->layers[k].meta.hi <= phi));
               if (!inside)
                  z->layers[k].layout_hidden = false;
            }
         }

         if (exposes_att_only) {
            for (unsigned s = 0; s < spans.count; ++s) {
               const uint64_t slo = spans.list[s].pointer;
               const uint64_t shi = slo + spans.list[s].size;
               hk_cclear_record_att_only_expose_range(c, slo, shi);
            }
         }
      }
   }
}

struct hk_dead_clear_info *
hk_dead_clear_add(struct hk_cmd_buffer *cmd)
{
   struct hk_dead_clear_info *dc =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*dc),
                alignof(struct hk_dead_clear_info),
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!dc)
      return NULL;
   dc->next = cmd->cclear.dead_clears;
   cmd->cclear.dead_clears = dc;
   return dc;
}

bool
hk_dead_clear_plane_init_color(const struct hk_device *dev,
                               const struct hk_image *image, unsigned layer,
                               enum pipe_format format,
                               const VkClearColorValue *clear_value,
                               uint64_t alias_gen, bool alias_gen_valid,
                               struct hk_dead_clear_plane *out)
{
   if (!dev || !image || !clear_value || !out ||
       !hk_cclear_image_is_non_aliased(image))
      return false;

   if (!alias_gen_valid)
      alias_gen = __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return false;

   struct hk_cclear_layer cl;
   if (!hk_cclear_describe_layer(image, layer, &cl) || cl.format != format)
      return false;

   VkClearColorValue texel;
   if (!hk_cclear_texel_value(format, clear_value, &texel))
      return false;

   *out = (struct hk_dead_clear_plane){
      .kind = HK_DEAD_CLEAR_COLOR,
      .layer = cl.layer,
      .width = cl.width,
      .height = cl.height,
      .format = cl.format,
      .lo = cl.lo,
      .hi = cl.hi,
      .meta_lo = cl.meta_lo,
      .meta_hi = cl.meta_hi,
      .att_bloom = hk_image_att_bloom(&image->vk),
      .mem = cl.mem,
      .compressed = cl.compressed,
      .alias_gen_valid = true,
      .alias_gen = alias_gen,
      .value.color = texel,
   };
   return true;
}

bool
hk_dead_clear_plane_init_zs(const struct hk_device *dev,
                            const struct hk_image *image,
                            VkImageAspectFlags aspect, unsigned layer,
                            const VkClearDepthStencilValue *clear_value,
                            uint64_t alias_gen, bool alias_gen_valid,
                            struct hk_dead_clear_plane *out)
{
   if (!dev || !image || !clear_value || !out ||
       !hk_cclear_image_is_non_aliased(image))
      return false;

   unsigned plane;
   uint8_t kind;
   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      plane = 0;
      kind = HK_DEAD_CLEAR_DEPTH;
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      plane = (image->plane_count > 1 &&
               hk_split_depth_stencil(image->vk.format))
                 ? 1
                 : 0;
      kind = HK_DEAD_CLEAR_STENCIL;
   } else {
      return false;
   }

   if (!alias_gen_valid)
      alias_gen = __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return false;

   struct hk_zclear_layer zl;
   if (!hk_zclear_describe_layer(image, plane, layer, &zl))
      return false;

   uint32_t zs_word = 0;
   if (kind == HK_DEAD_CLEAR_DEPTH) {
      if (zl.format == PIPE_FORMAT_Z16_UNORM) {
         zs_word = hk_pack_z16_unorm(clear_value->depth);
      } else if (zl.format == PIPE_FORMAT_Z32_FLOAT) {
         zs_word = fui(clear_value->depth);
      } else {
         return false;
      }
   } else {
      if (zl.format != PIPE_FORMAT_S8_UINT)
         return false;
      zs_word = clear_value->stencil & 0xffu;
   }

   *out = (struct hk_dead_clear_plane){
      .kind = kind,
      .layer = zl.layer,
      .width = zl.width_px,
      .height = zl.height_px,
      .format = zl.format,
      .lo = zl.data.lo,
      .hi = zl.data.hi,
      .meta_lo = zl.meta.lo,
      .meta_hi = zl.meta.hi,
      .att_bloom = hk_image_att_bloom(&image->vk),
      .mem = zl.mem,
      .compressed = zl.compressed,
      .alias_gen_valid = true,
      .alias_gen = alias_gen,
      .value.zs_word = zs_word,
   };
   return true;
}

/* A pass begins: note the attachments that may start from the value their
 * image was last cleared to. Call it before hk_zclear_begin_rendering()
 * notes that the pass writes them. */
void
hk_cclear_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct hk_cclear_state *c = &cmd->cclear;
   const struct hk_zclear_state *z = &cmd->zclear;

   c->pending_count = 0;
   if (!z->enabled || z->internal_depth || cmd->in_meta ||
       cmd->sync.xfer_depth || (info->flags & VK_RENDERING_RESUMING_BIT) ||
       info->viewMask || info->layerCount != 1)
      return;

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      if (!view)
         continue;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      struct hk_cclear_layer layer;
      if (c->pending_count == HK_CCLEAR_ATTACHMENTS ||
          att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
          (att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
           att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE &&
           att->storeOp != VK_ATTACHMENT_STORE_OP_NONE) ||
          att->resolveMode != VK_RESOLVE_MODE_NONE ||
          (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
          view->vk.base_mip_level || view->vk.layer_count != 1 ||
          !hk_cclear_describe_layer(image, view->vk.base_array_layer, &layer) ||
          hk_format_to_pipe_format(view->vk.format) != layer.format ||
          info->renderArea.offset.x || info->renderArea.offset.y ||
          info->renderArea.extent.width != layer.width ||
          info->renderArea.extent.height != layer.height)
         continue;

      const bool att_layout_hides =
         hk_clear_layout_hides_storage(att->imageLayout);
      bool found_local = false;
      for (unsigned k = 0; k < c->layer_count; ++k) {
         if (hk_cclear_same(&c->layers[k], &layer)) {
            layer = c->layers[k];
            layer.local = true;
            layer.layout_hidden &= att_layout_hides;
            found_local = true;
            break;
         }
      }

      if (!found_local) {
         if (z->wrote_unknown)
            continue;
         const uint32_t passes = p_atomic_read(&image->cclear_passes);
         if (likely(!passes))
            continue;

         bool written = false;
         for (unsigned r = 0; r < z->range_count && !written; ++r) {
            written =
               hk_cclear_overlaps(&layer, z->ranges[r].lo, z->ranges[r].hi);
         }
         if (written)
            continue;

         for (unsigned v = 0; v < ARRAY_SIZE(image->cclear_value); ++v)
            layer.value.uint32[v] = p_atomic_read(&image->cclear_value[v]);
         layer.local = false;
         layer.exposed = z->wrote_shader;
         layer.layout_hidden =
            att_layout_hides && !c->expose_all &&
            !hk_cclear_ranges_overlap(c->expose_ranges, c->expose_range_count,
                                      layer.lo, layer.hi, layer.meta_lo,
                                      layer.meta_hi);
         /* If another thread changed it meanwhile, that is as good. */
         p_atomic_cmpxchg(&image->cclear_passes, passes, passes - 1);
      }

      c->pending_rt[c->pending_count] = i;
      c->pending[c->pending_count++] = layer;
   }
}

/* A pass of this command buffer with room for `programs` programs, or NULL. */
struct hk_cclear_pass *
hk_cclear_add_pass(struct hk_cmd_buffer *cmd, unsigned programs)
{
   struct hk_cclear_pass *pass;
   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &pass, struct hk_cclear_pass, 1);
   VK_MULTIALLOC_DECL(&ma, struct hk_bg_eot, bg, programs);
   if (!vk_multialloc_zalloc(&ma, &cmd->vk.pool->alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT))
      return NULL;

   pass->programs = bg;
   pass->next = cmd->cclear.passes;
   cmd->cclear.passes = pass;
   return pass;
}

void
hk_cclear_end_cmd(struct hk_cmd_buffer *cmd)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (c->layer_count && (!cmd->zclear.enabled || cmd->current_cs.gfx ||
                          vk_command_buffer_has_error(&cmd->vk)))
      c->layer_count = 0;
}

void
hk_cclear_reset(struct hk_cmd_buffer *cmd)
{
   struct hk_cclear_pass *pass = cmd->cclear.passes;
   while (pass) {
      struct hk_cclear_pass *next = pass->next;
      vk_free(&cmd->vk.pool->alloc, pass);
      pass = next;
   }
   struct hk_dead_clear_info *dc = cmd->cclear.dead_clears;
   while (dc) {
      struct hk_dead_clear_info *next = dc->next;
      vk_free(&cmd->vk.pool->alloc, dc);
      dc = next;
   }
   cmd->cclear.passes = NULL;
   cmd->cclear.dead_clears = NULL;
   cmd->cclear.layer_count = 0;
   cmd->cclear.pending_count = 0;
   cmd->cclear.expose_all = false;
   cmd->cclear.expose_range_count = 0;
   cmd->cclear.att_only_expose_all_gen = 0;
   cmd->cclear.att_only_expose_count = 0;
}

static bool
hk_cclear_alias_gen_matches(const struct hk_device *dev, uint64_t alias_gen,
                            bool alias_gen_valid)
{
   if (!dev || !alias_gen_valid)
      return false;
   return __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) ==
          alias_gen;
}

static bool
hk_cclear_hidden_shader_exposed(const struct hk_device *dev,
                                const struct hk_cclear_layer *layer)
{
   if (!layer->hidden_shader)
      return false;
   return !hk_cclear_alias_gen_matches(dev, layer->alias_gen,
                                       layer->alias_gen_valid);
}

static bool
hk_cclear_layer_recorded(const struct hk_cclear_layer *layer, bool exposed)
{
   const uint64_t base = hk_device_memory_addr(layer->mem);
   if (layer->lo < base ||
       !hk_device_memory_writes_are_recorded(layer->mem, layer->lo - base,
                                             layer->hi - base, exposed))
      return false;
   if (layer->meta_lo < layer->meta_hi &&
       (layer->meta_lo < base ||
        !hk_device_memory_writes_are_recorded(
           layer->mem, layer->meta_lo - base, layer->meta_hi - base, exposed)))
      return false;
   return true;
}

static void
hk_cclear_decide(const struct hk_device *dev, struct hk_cclear_pass *pass,
                 const struct hk_cclear_layer *live, unsigned live_count)
{
   unsigned filled = 0, first = 0, filled_hidden = 0;
   bool first_hidden = false;
   for (unsigned i = 0; i < pass->count; ++i) {
      const struct hk_cclear_layer *want = &pass->layers[i];

      if (want->local) {
         const bool exposed =
            want->exposed || hk_cclear_hidden_shader_exposed(dev, want);
         if (!hk_cclear_layer_recorded(want, exposed)) {
            pass->miss = "reachable";
         } else {
            const bool hidden =
               want->layout_hidden && !want->exposed &&
               hk_cclear_alias_gen_matches(dev, want->alias_gen,
                                           want->alias_gen_valid);
            if (!filled++) {
               first = i;
               first_hidden = hidden;
            }
            if (hidden)
               filled_hidden++;
         }
         continue;
      }

      const struct hk_cclear_layer *have = NULL;
      for (unsigned l = 0; l < live_count && !have; ++l) {
         if (hk_cclear_same(&live[l], want))
            have = &live[l];
      }

      if (!have) {
         pass->miss = "not filled";
      } else if (memcmp(&have->value, &want->value, sizeof(want->value))) {
         pass->miss = "other value";
      } else {
         const bool gen_ok = hk_cclear_alias_gen_matches(dev, have->alias_gen,
                                                         have->alias_gen_valid);
         const bool still_hidden =
            have->layout_hidden && want->layout_hidden && gen_ok;
         const bool have_exposed =
            have->exposed || (have->hidden_shader && !gen_ok);
         const bool exposed =
            have_exposed || (want->exposed && !still_hidden);
         if (!hk_cclear_layer_recorded(want, exposed)) {
            pass->miss = "reachable";
         } else {
            const bool hidden = still_hidden && !have_exposed;
            if (!filled++) {
               first = i;
               first_hidden = hidden;
            }
            if (hidden)
               filled_hidden++;
         }
      }
   }

   if (!filled)
      return;
   if (filled == pass->count) {
      pass->chosen = &pass->programs[filled > 1 ? filled : 0];
      pass->chosen_hidden = filled_hidden == filled;
      for (unsigned i = 0; i < pass->count; ++i)
         pass->chosen_rts |= BITFIELD_BIT(pass->rt[i]);
   } else {
      pass->chosen = &pass->programs[first];
      pass->chosen_rts = BITFIELD_BIT(pass->rt[first]);
      pass->chosen_hidden = first_hidden;
   }
}

/* Decide, for one submission, which passes start attachments from a value.
 * Every pass gets a decision each time, so none is left from an earlier
 * submission of its command buffer. */
void
hk_cclear_resolve(struct vk_command_buffer *const *cmds, unsigned count,
                  bool bindings_ready)
{
   /* hk_cclear_decide() rejects memory used for sparse bindings. */
   struct hk_cclear_layer live[HK_CCLEAR_LAYERS];
   uint8_t live_count = 0;

   for (unsigned i = 0; i < count; ++i)
      ((struct hk_cmd_buffer *)cmds[i])->cclear.resolved = false;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[i];
      const struct hk_device *dev =
         cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
      const struct hk_zclear_state *z = &cmd->zclear;
      struct hk_cclear_state *c = &cmd->cclear;

      /* Events can synchronize with the host inside a submission. */
      if (!z->enabled || cmd->state.uses_events)
         live_count = 0;

      /* A pass has one decision: a command buffer that is there twice loads
       * both times. */
      const bool again = c->resolved;
      c->resolved = true;
      for (struct hk_cclear_pass *pass = c->passes; pass; pass = pass->next) {
         pass->chosen = NULL;
         pass->chosen_rts = 0;
         pass->chosen_hidden = false;
         pass->miss = NULL;
         if (bindings_ready && !again && z->enabled && !cmd->state.uses_events)
            hk_cclear_decide(dev, pass, live, live_count);
      }

      if (z->wrote_unknown)
         live_count = 0;
      for (unsigned r = 0; r < z->range_count && live_count; ++r) {
         hk_cclear_drop_range(live, &live_count, z->ranges[r].lo,
                              z->ranges[r].hi);
      }
      /* Apply any storage exposure barriers in this command buffer before
       * accounting for shaders dispatched in this command buffer. */
      for (unsigned l = 0; l < live_count; ++l) {
         if (live[l].layout_hidden &&
             (c->expose_all ||
              hk_cclear_ranges_overlap(c->expose_ranges, c->expose_range_count,
                                       live[l].lo, live[l].hi, live[l].meta_lo,
                                       live[l].meta_hi)))
            live[l].layout_hidden = false;
         if (z->wrote_shader) {
            if (live[l].layout_hidden &&
                hk_cclear_alias_gen_matches(dev, live[l].alias_gen,
                                            live[l].alias_gen_valid))
               live[l].hidden_shader = true;
            else
               live[l].exposed = true;
         }
      }

      if (!z->enabled || cmd->state.uses_events)
         continue;
      for (unsigned l = 0; l < c->layer_count; ++l) {
         hk_cclear_drop_range(live, &live_count, c->layers[l].lo,
                              c->layers[l].hi);
         hk_cclear_drop_range(live, &live_count, c->layers[l].meta_lo,
                              c->layers[l].meta_hi);
         if (live_count == HK_CCLEAR_LAYERS) {
            memmove(&live[0], &live[1],
                    (HK_CCLEAR_LAYERS - 1) * sizeof(live[0]));
            live_count--;
         }
         struct hk_cclear_layer out = c->layers[l];
         if (hk_cclear_hidden_shader_exposed(dev, &out)) {
            out.exposed = true;
            out.layout_hidden = false;
         } else if (out.layout_hidden &&
                    !hk_cclear_alias_gen_matches(dev, out.alias_gen,
                                                 out.alias_gen_valid)) {
            out.layout_hidden = false;
         }
         live[live_count++] = out;
      }
   }
}

const struct hk_bg_eot *
hk_cclear_background(const struct hk_cs *cs)
{
   const struct hk_cclear_pass *pass = cs->cclear;

   /* The programs of the pass may have changed since: a load of an attachment
    * that the pass covers or never touches was dropped, or a draw writes
    * memory without a layout-hidden proof. */
   if (pass && pass->chosen &&
       (!cs->m5_shader_writes_memory ||
        (pass->chosen_hidden && !cs->cclear_hidden_blocked)) &&
       pass->base_usc == cs->cr.bg.main.usc)
      return pass->chosen;
   return &cs->cr.bg.main;
}
