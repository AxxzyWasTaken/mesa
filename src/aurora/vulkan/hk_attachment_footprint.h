/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/layout/layout.h"
#include "hk_drm_render_core.h"

#include <stdbool.h>
#include <stdint.h>

#define HK_ATTACHMENT_MAX_SPANS 2

struct hk_attachment_spans {
   struct drm_asahi_attachment list[HK_ATTACHMENT_MAX_SPANS];
   uint32_t count;
};

/*
 * Compute the byte-exact GPU VA spans covering subresources
 * [base_level, base_level + level_count) x [base_layer, base_layer + layer_count)
 * of `layout` at `plane_addr`.
 *
 * Returns a 1-span (uncompressed or whole-plane) or 2-span (compressed data +
 * compression metadata) cover in `out`. Every narrowed span is guaranteed to be
 * a non-empty, cacheline-aligned subset of [plane_addr, plane_addr + size_B)
 * that covers all data and compression metadata bytes the hardware may read or
 * write for the requested subresources.
 *
 * Fails closed to the single whole-plane span [plane_addr, size_B) whenever:
 *  - `allow_narrow` is false (e.g. sparse, AX03, 3D view, or pass layer count
 *    unknown/out of view bounds),
 *  - the layout is 3D (mipmapped_z), sparse_residency, interchange, or has
 *    uninitialized/unexpected dimensions or non-cacheline alignment,
 *  - the requested subresources already cover the whole plane, or
 *  - any offset/size calculation would overflow or fall outside the plane.
 *
 * Multi-layer views (layer_count > 1) cover whole layers
 * [base_layer, base_layer + layer_count) across all mip levels (plus their
 * contiguous compression metadata layers when compressed) so non-contiguous
 * multi-layer mip slices never under-cover intermediate bytes while disjoint
 * layer ranges remain disjoint.
 *
 * Returns false only if `plane_addr` or `layout->size_B` is zero (or
 * `plane_addr + layout->size_B` overflows uint64_t), leaving `out->count = 0`.
 */
static inline bool
hk_attachment_plane_spans(const struct ail_layout *layout, uint64_t plane_addr,
                          uint32_t base_level, uint32_t level_count,
                          uint32_t base_layer, uint32_t layer_count,
                          bool allow_narrow, struct hk_attachment_spans *out)
{
   if (!layout || !out)
      return false;

   out->count = 0;

   const uint64_t size_B = layout->size_B;
   if (!plane_addr || !size_B || size_B > UINT64_MAX - plane_addr)
      return false;

   /* Whole-plane fallback; any early return below stays conservative. */
   out->list[0] = (struct drm_asahi_attachment){
      .pointer = plane_addr,
      .size = size_B,
   };
   out->count = 1;

   if (!allow_narrow || layout->mipmapped_z || layout->sparse_residency)
      return true;

   /* Guarantee narrowed spans cannot share a 128-byte cacheline across
    * adjacent subresources (also matching Classic FS 128-byte rounding). */
   if ((plane_addr % AIL_CACHELINE) != 0)
      return true;

   if (layout->levels == 0 ||
       layout->levels >= ARRAY_SIZE(layout->level_offsets_B) ||
       layout->depth_px == 0)
      return true;

   if (level_count == 0 || base_level >= layout->levels ||
       level_count > layout->levels - base_level)
      return true;

   if (layer_count == 0 || base_layer >= layout->depth_px ||
       layer_count > layout->depth_px - base_layer)
      return true;

   /* Whole-plane request needs only a single span. */
   if (base_layer == 0 && layer_count == layout->depth_px &&
       base_level == 0 && level_count == layout->levels)
      return true;

   if (layout->tiling == AIL_TILING_LINEAR) {
      if (layout->compressed || layout->levels != 1 || layout->depth_px <= 1)
         return true;
      if (!layout->layer_stride_B ||
          (layout->layer_stride_B % AIL_CACHELINE) != 0 ||
          (layout->level_offsets_B[0] % AIL_CACHELINE) != 0)
         return true;
      if (layout->level_offsets_B[0] > size_B ||
          layout->layer_stride_B >
             (size_B - layout->level_offsets_B[0]) / layout->depth_px)
         return true;

      const uint64_t data_off =
         layout->level_offsets_B[0] +
         (uint64_t)base_layer * layout->layer_stride_B;
      const uint64_t data_size = (uint64_t)layer_count * layout->layer_stride_B;
      if (!data_size || data_off > size_B || data_size > size_B - data_off)
         return true;

      out->list[0] = (struct drm_asahi_attachment){
         .pointer = plane_addr + data_off,
         .size = data_size,
      };
      out->count = 1;
      return true;
   }

   if (layout->tiling != AIL_TILING_GPU && layout->tiling != AIL_TILING_TWIDDLED)
      return true;

   /* Data region occupies [0, data_limit). */
   uint64_t data_limit = size_B;
   if (layout->compressed) {
      if (!layout->metadata_offset_B || layout->metadata_offset_B > size_B ||
          (layout->metadata_offset_B % AIL_CACHELINE) != 0 ||
          !layout->compression_layer_stride_B ||
          (layout->compression_layer_stride_B % AIL_CACHELINE) != 0 ||
          layout->compression_layer_stride_B >
             (size_B - layout->metadata_offset_B) / layout->depth_px)
         return true;
      data_limit = layout->metadata_offset_B;
   }

   if (layout->depth_px > 1) {
      if (!layout->layer_stride_B ||
          (layout->layer_stride_B % AIL_CACHELINE) != 0 ||
          layout->level_offsets_B[layout->levels] > layout->layer_stride_B ||
          layout->layer_stride_B > data_limit / layout->depth_px)
         return true;
   }

   /* A multi-layer view covering all layers already spans every layer's
    * data and metadata; keep the single whole-plane span. */
   if (layer_count > 1 && base_layer == 0 && layer_count == layout->depth_px)
      return true;

   uint64_t data_off = 0;
   uint64_t data_size = 0;
   if (layer_count == 1) {
      const uint32_t l0 = base_level;
      const uint32_t l1 = base_level + level_count;
      const uint64_t lo_off = layout->level_offsets_B[l0];
      const uint64_t hi_off = layout->level_offsets_B[l1];
      const uint64_t layer_bound =
         layout->depth_px > 1 ? layout->layer_stride_B : data_limit;
      if (hi_off <= lo_off || hi_off > layer_bound ||
          (lo_off % AIL_CACHELINE) != 0 || (hi_off % AIL_CACHELINE) != 0)
         return true;

      const uint64_t layer_off =
         base_layer ? (uint64_t)base_layer * layout->layer_stride_B : 0;
      data_off = layer_off + lo_off;
      data_size = hi_off - lo_off;
   } else {
      data_off = (uint64_t)base_layer * layout->layer_stride_B;
      data_size = (uint64_t)layer_count * layout->layer_stride_B;
   }

   if (!data_size || data_off > data_limit || data_size > data_limit - data_off)
      return true;

   if (!layout->compressed) {
      out->list[0] = (struct drm_asahi_attachment){
         .pointer = plane_addr + data_off,
         .size = data_size,
      };
      out->count = 1;
      return true;
   }

   const uint64_t cstride = layout->compression_layer_stride_B;
   uint64_t meta_off = 0;
   uint64_t meta_size = 0;
   if (layer_count == 1) {
      const uint32_t l0 = base_level;
      const uint32_t l1 = base_level + level_count;
      const uint64_t meta_layer_off =
         layout->metadata_offset_B + (uint64_t)base_layer * cstride;

      if (ail_is_level_allocated_compressed(layout, l1 - 1)) {
         /* Every level in [l0, l1) has a dedicated cacheline-aligned slice in
          * this layer's compression metadata buffer. */
         const uint64_t m_lo = layout->level_offsets_compressed_B[l0];
         const uint64_t m_hi =
            (l1 < layout->levels && ail_is_level_allocated_compressed(layout, l1))
               ? layout->level_offsets_compressed_B[l1]
               : cstride;
         if (m_hi <= m_lo || m_hi > cstride ||
             (m_lo % AIL_CACHELINE) != 0 || (m_hi % AIL_CACHELINE) != 0)
            return true;

         meta_off = meta_layer_off + m_lo;
         meta_size = m_hi - m_lo;
      } else {
         /* At least one level in [l0, l1) lies in the uncompressed mip tail
          * of a compressed image, where level_offsets_compressed_B[l] is 0
          * while ZLS/PBE descriptors still carry the layer's base metadata
          * pointer. Cover the whole layer's metadata conservatively: still
          * disjoint across distinct layers, while overlapping compressed mips
          * of the same layer. */
         meta_off = meta_layer_off;
         meta_size = cstride;
      }
   } else {
      meta_off = layout->metadata_offset_B + (uint64_t)base_layer * cstride;
      meta_size = (uint64_t)layer_count * cstride;
   }

   if (!meta_size || meta_off < layout->metadata_offset_B ||
       meta_off > size_B || meta_size > size_B - meta_off)
      return true;

   /* If data and metadata spans are adjacent, emit one coalesced span. */
   if (data_off + data_size == meta_off) {
      out->list[0] = (struct drm_asahi_attachment){
         .pointer = plane_addr + data_off,
         .size = data_size + meta_size,
      };
      out->count = 1;
      return true;
   }

   out->list[0] = (struct drm_asahi_attachment){
      .pointer = plane_addr + data_off,
      .size = data_size,
   };
   out->list[1] = (struct drm_asahi_attachment){
      .pointer = plane_addr + meta_off,
      .size = meta_size,
   };
   out->count = 2;
   return true;
}

/*
 * Add the spans of one attachment subresource range to `set`, reserving at
 * least one slot per remaining attachment view (`remaining_views`) inside
 * `max_slots`.
 *
 * When a narrowed compressed attachment requires two spans (data + metadata)
 * and splitting would exceed the slot budget, falls back to the single
 * whole-plane span [plane_addr, plane_addr + layout->size_B) so no attachment
 * is dropped and no unrelated BOs are bridged by hk_drm_attachment_cover().
 */
static inline bool
hk_drm_attachment_set_add_subresource(struct hk_drm_attachment_set *set,
                                      const struct ail_layout *layout,
                                      uint64_t plane_addr,
                                      uint32_t base_level, uint32_t level_count,
                                      uint32_t base_layer, uint32_t layer_count,
                                      bool allow_narrow, uint32_t max_slots,
                                      uint32_t remaining_views)
{
   if (!set || !layout || !plane_addr || !layout->size_B) {
      if (set)
         set->complete = false;
      return false;
   }

   struct hk_attachment_spans spans;
   if (!hk_attachment_plane_spans(layout, plane_addr, base_level, level_count,
                                  base_layer, layer_count, allow_narrow,
                                  &spans)) {
      set->complete = false;
      return false;
   }

   const uint32_t cap =
      max_slots && max_slots < HK_DRM_MAX_FRAGMENT_ATTACHMENTS
         ? max_slots
         : HK_DRM_MAX_FRAGMENT_ATTACHMENTS;

   if (spans.count > 1) {
      const uint32_t split_limit =
         remaining_views < cap ? cap - remaining_views : 0;
      if (split_limit >= spans.count &&
          hk_drm_attachment_set_can_add(set, spans.list, spans.count,
                                        split_limit)) {
         bool ok = true;
         for (uint32_t i = 0; i < spans.count; ++i)
            ok &= hk_drm_attachment_set_add(set, spans.list[i].pointer,
                                            spans.list[i].size);
         return ok;
      }
      return hk_drm_attachment_set_add(set, plane_addr, layout->size_B);
   }

   return hk_drm_attachment_set_add(set, spans.list[0].pointer,
                                    spans.list[0].size);
}
