/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_agx3b_storage_decomp.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_sync.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "vk_command_buffer.h"
#include "vk_drm_syncobj.h"
#include "vk_image.h"
#include "vk_queue.h"

static inline bool
range_covers(uint32_t a_start, uint32_t a_count,
             uint32_t b_start, uint32_t b_count)
{
   return a_start <= b_start &&
          (a_start + a_count) >= (b_start + b_count);
}

static inline bool
range_overlaps(uint32_t a_start, uint32_t a_count,
               uint32_t b_start, uint32_t b_count)
{
   return a_start < (b_start + b_count) && b_start < (a_start + a_count);
}

static inline bool
entry_covers(const struct hk_g17p_storage_dirty_entry *a,
             const struct hk_g17p_storage_dirty_entry *b)
{
   return a->image == b->image &&
          range_covers(a->base_mip, a->mip_count, b->base_mip, b->mip_count) &&
          range_covers(a->base_layer, a->layer_count,
                       b->base_layer, b->layer_count);
}

static inline bool
entry_overlaps(const struct hk_g17p_storage_dirty_entry *a,
               const struct hk_g17p_storage_dirty_entry *b)
{
   return a->image == b->image &&
          range_overlaps(a->base_mip, a->mip_count,
                         b->base_mip, b->mip_count) &&
          range_overlaps(a->base_layer, a->layer_count,
                         b->base_layer, b->layer_count);
}

static bool
hk_g17p_storage_ail_layouts_identical(const struct hk_image *a,
                                      const struct hk_image *b)
{
   if (!a || !b || a->plane_count != 1 || b->plane_count != 1)
      return false;
   const struct hk_image_plane *pa = &a->planes[0];
   const struct hk_image_plane *pb = &b->planes[0];
   if (!pa->mem || pa->mem != pb->mem || pa->bo_offset_B != pb->bo_offset_B)
      return false;
   const struct ail_layout *la = &pa->layout;
   const struct ail_layout *lb = &pb->layout;
   if (!la->compressed || !lb->compressed)
      return false;
   if (la->width_px != lb->width_px || la->height_px != lb->height_px ||
       la->depth_px != lb->depth_px || la->levels != lb->levels ||
       la->sample_count_sa != lb->sample_count_sa || la->tiling != lb->tiling ||
       la->policy != lb->policy || la->mipmapped_z != lb->mipmapped_z ||
       la->page_aligned_layers != lb->page_aligned_layers ||
       la->size_B != lb->size_B ||
       la->metadata_offset_B != lb->metadata_offset_B ||
       la->compression_layer_stride_B != lb->compression_layer_stride_B ||
       util_format_linear(la->format) != util_format_linear(lb->format))
      return false;
   if (la->depth_px > 1 && la->layer_stride_B != lb->layer_stride_B)
      return false;
   if (a->vk.array_layers != b->vk.array_layers ||
       a->vk.mip_levels != b->vk.mip_levels ||
       a->vk.image_type != b->vk.image_type)
      return false;
   for (uint32_t l = 0; l < la->levels; ++l) {
      if (la->level_offsets_B[l] != lb->level_offsets_B[l] ||
          la->level_offsets_compressed_B[l] != lb->level_offsets_compressed_B[l])
         return false;
   }
   return true;
}

static inline bool
entries_same_storage(const struct hk_g17p_storage_dirty_entry *a,
                     const struct hk_g17p_storage_dirty_entry *b)
{
   return a->image && b->image &&
          (a->image == b->image ||
           hk_g17p_storage_ail_layouts_identical(a->image, b->image));
}

static inline bool
entry_storage_overlaps(const struct hk_g17p_storage_dirty_entry *a,
                       const struct hk_g17p_storage_dirty_entry *b)
{
   return entries_same_storage(a, b) &&
          range_overlaps(a->base_mip, a->mip_count,
                         b->base_mip, b->mip_count) &&
          range_overlaps(a->base_layer, a->layer_count,
                         b->base_layer, b->layer_count);
}

static inline bool
entry_storage_covers(const struct hk_g17p_storage_dirty_entry *a,
                     const struct hk_g17p_storage_dirty_entry *b)
{
   return entries_same_storage(a, b) &&
          range_covers(a->base_mip, a->mip_count, b->base_mip, b->mip_count) &&
          range_covers(a->base_layer, a->layer_count,
                       b->base_layer, b->layer_count);
}

static inline bool
entry_va_overlaps(const struct hk_g17p_storage_dirty_entry *a,
                  const struct hk_g17p_storage_dirty_entry *b)
{
   return a->va_lo < a->va_hi && b->va_lo < b->va_hi &&
          a->va_lo < b->va_hi && b->va_lo < a->va_hi;
}

static inline void
entry_refresh_producer(struct hk_g17p_storage_dirty_entry *dst,
                       const struct hk_g17p_storage_dirty_entry *src)
{
   if (src->producer_point > dst->producer_point ||
       src->producer_submit_id > dst->producer_submit_id) {
      dst->producer_point = src->producer_point;
      dst->producer_submit_id = src->producer_submit_id;
   }
}

static unsigned
dirty_entry_subtract_2d(const struct hk_g17p_storage_dirty_entry *e,
                        const struct hk_g17p_storage_dirty_entry *range,
                        struct hk_g17p_storage_dirty_entry pieces[4])
{
   /* Exact 2D rectangle difference e \ range into up to 4 disjoint rects. */
   const uint32_t em0 = e->base_mip, em1 = em0 + e->mip_count;
   const uint32_t el0 = e->base_layer, el1 = el0 + e->layer_count;
   const uint32_t rm0 = range->base_mip, rm1 = rm0 + range->mip_count;
   const uint32_t rl0 = range->base_layer, rl1 = rl0 + range->layer_count;
   const uint32_t im0 = MAX2(em0, rm0);
   const uint32_t im1 = MIN2(em1, rm1);

   unsigned n_pieces = 0;
   if (em0 < im0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)em0;
      pieces[n_pieces].mip_count = (uint16_t)(im0 - em0);
      n_pieces++;
   }
   if (im1 < em1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im1;
      pieces[n_pieces].mip_count = (uint16_t)(em1 - im1);
      n_pieces++;
   }
   if (el0 < rl0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)el0;
      pieces[n_pieces].layer_count = (uint16_t)(MIN2(el1, rl0) - el0);
      n_pieces++;
   }
   if (rl1 < el1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)MAX2(el0, rl1);
      pieces[n_pieces].layer_count = (uint16_t)(el1 - MAX2(el0, rl1));
      n_pieces++;
   }
   return n_pieces;
}

static void
dynarray_subtract_range(struct util_dynarray *arr,
                        const struct hk_g17p_storage_dirty_entry *range,
                        bool filter_producer_queue,
                        struct hk_queue *producer_queue, bool only_reset_only)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image ||
          (filter_producer_queue && e.producer_queue != producer_queue) ||
          (only_reset_only && !e.reset_only) || !entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      if (entry_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dynarray_subtract_storage_range(struct util_dynarray *arr,
                                const struct hk_g17p_storage_dirty_entry *range,
                                struct util_dynarray *removed_imgs_out)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (!entry_storage_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      if (entry_storage_covers(range, &e)) {
         if (removed_imgs_out && e.image && e.image != range->image) {
            util_dynarray_append_typed(removed_imgs_out, struct hk_image *,
                                       e.image);
         }
         continue;
      }

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dynarray_add_single_entry(struct util_dynarray *arr,
                          const struct hk_g17p_storage_dirty_entry *entry)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);

   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue != entry->producer_queue)
         continue;

      if (items[i].image != entry->image)
         continue;

      if (entry_covers(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         if (!entry->layout_hidden)
            items[i].layout_hidden = false;
         if (entry->force_flush)
            items[i].force_flush = true;
         if (entry->dirty_in_cb)
            items[i].dirty_in_cb = true;
         if (!items[i].reset_only || entry->reset_only) {
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }

      if (items[i].reset_only != entry->reset_only ||
          items[i].layout_hidden != entry->layout_hidden ||
          items[i].force_flush != entry->force_flush ||
          items[i].dirty_in_cb != entry->dirty_in_cb)
         continue;

      /* Coalesce entries with identical mip span and adjacent/overlapping
       * layers, or identical layer span and adjacent/overlapping mips. */
      if (items[i].base_mip == entry->base_mip &&
          items[i].mip_count == entry->mip_count) {
         const uint32_t a0 = items[i].base_layer;
         const uint32_t a1 = a0 + items[i].layer_count;
         const uint32_t b0 = entry->base_layer;
         const uint32_t b1 = b0 + entry->layer_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_layer = (uint16_t)lo;
            items[i].layer_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
      if (items[i].base_layer == entry->base_layer &&
          items[i].layer_count == entry->layer_count) {
         const uint32_t a0 = items[i].base_mip;
         const uint32_t a1 = a0 + items[i].mip_count;
         const uint32_t b0 = entry->base_mip;
         const uint32_t b1 = b0 + entry->mip_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_mip = (uint16_t)lo;
            items[i].mip_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
   }

   util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *entry);
}

static void
dynarray_add_entry(struct util_dynarray *arr,
                   const struct hk_g17p_storage_dirty_entry *entry)
{
   /* Maintain the invariant that for any (image, producer_queue), a
    * reset_only=true entry never overlaps a reset_only=false (full decompress)
    * entry, so a broader metadata reset can never overwrite compressed tiles
    * before or after a narrower decompress. */
   if (!entry->reset_only) {
      dynarray_subtract_range(arr, entry, true, entry->producer_queue,
                              true /* only_reset_only */);
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   bool overlaps_full = false;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          items[i].image == entry->image && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (!entry->layout_hidden)
            items[i].layout_hidden = false;
         if (entry->force_flush)
            items[i].force_flush = true;
         if (entry->dirty_in_cb)
            items[i].dirty_in_cb = true;
         if (entry_covers(&items[i], entry)) {
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
         overlaps_full = true;
      }
   }

   if (!overlaps_full) {
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct util_dynarray rem = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry, *entry);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          items[i].image == entry->image && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         entry_refresh_producer(&items[i], entry);
         dynarray_subtract_range(&rem, &items[i], false, NULL, false);
      }
   }
   util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r)
      dynarray_add_single_entry(arr, r);
   util_dynarray_fini(&rem);
}

/* `range` is now in a layout that hides it from storage shaders, or in one
 * that does not. Hiding needs to know that this is the latest layout, which
 * only holds against entries of the same queue. */
static void
dynarray_set_layout_hidden(struct util_dynarray *arr,
                           const struct hk_g17p_storage_dirty_entry *range,
                           bool hidden)
{
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach(arr, struct hk_g17p_storage_dirty_entry, e) {
      if (e->layout_hidden == hidden || !entry_overlaps(e, range) ||
          (hidden && e->producer_queue != range->producer_queue))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(e, range, pieces);
      for (unsigned p = 0; p < n_pieces; ++p) {
         util_dynarray_append_typed(&extras, struct hk_g17p_storage_dirty_entry,
                                    pieces[p]);
      }

      const uint32_t mip0 = MAX2(e->base_mip, range->base_mip);
      const uint32_t mip1 = MIN2(e->base_mip + e->mip_count,
                                 range->base_mip + range->mip_count);
      const uint32_t layer0 = MAX2(e->base_layer, range->base_layer);
      const uint32_t layer1 = MIN2(e->base_layer + e->layer_count,
                                   range->base_layer + range->layer_count);
      e->base_mip = (uint16_t)mip0;
      e->mip_count = (uint16_t)(mip1 - mip0);
      e->base_layer = (uint16_t)layer0;
      e->layer_count = (uint16_t)(layer1 - layer0);
      e->layout_hidden = hidden;
   }

   util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, e)
      util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *e);
   util_dynarray_fini(&extras);
}

static void
dynarray_remove_range(struct util_dynarray *arr,
                      const struct hk_g17p_storage_dirty_entry *range,
                      bool remove_any_overlap)
{
   if (arr->size == 0)
      return;

   if (!remove_any_overlap) {
      dynarray_subtract_range(arr, range, false, NULL, false);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image || !entry_overlaps(&e, range))
         items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
}

static void
dynarray_add_va_range_ex(struct util_dynarray *arr, uint64_t va_lo,
                         uint64_t va_hi, const struct hk_image *keep_image,
                         struct hk_device_memory *mem, uint64_t bo_lo,
                         uint64_t bo_hi, bool only_if_aliased,
                         bool preserve_identical_dirty,
                         bool preserve_identical_uncomp, uint16_t sub_base_mip,
                         uint16_t sub_mip_count, uint16_t sub_base_layer,
                         uint16_t sub_layer_count)
{
   if (va_lo >= va_hi && (!mem || bo_lo >= bo_hi))
      return;

   struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);
   for (size_t i = 0; i < count; ++i) {
      const bool va_covered =
         va_lo >= va_hi || (items[i].va_lo <= va_lo && items[i].va_hi >= va_hi);
      const bool bo_covered =
         !mem || bo_lo >= bo_hi ||
         (items[i].mem == mem && items[i].bo_lo <= bo_lo &&
          items[i].bo_hi >= bo_hi);
      const bool keep_ok =
         items[i].keep_image == NULL || items[i].keep_image == keep_image;
      const bool sub_ok =
         (items[i].sub_mip_count == 0 && !items[i].preserve_identical_dirty) ||
         (items[i].sub_base_mip == sub_base_mip &&
          items[i].sub_mip_count == sub_mip_count &&
          items[i].sub_base_layer == sub_base_layer &&
          items[i].sub_layer_count == sub_layer_count);
      if (va_covered && bo_covered && keep_ok && sub_ok) {
         if (!only_if_aliased)
            items[i].only_if_aliased = false;
         if (!preserve_identical_dirty)
            items[i].preserve_identical_dirty = false;
         if (!preserve_identical_uncomp)
            items[i].preserve_identical_uncomp = false;
         return;
      }
   }
   util_dynarray_append_typed(
      arr, struct hk_g17p_storage_va_range,
      ((struct hk_g17p_storage_va_range){
         .va_lo = va_lo < va_hi ? va_lo : 0,
         .va_hi = va_lo < va_hi ? va_hi : 0,
         .keep_image = keep_image,
         .mem = (mem && bo_lo < bo_hi) ? mem : NULL,
         .bo_lo = (mem && bo_lo < bo_hi) ? bo_lo : 0,
         .bo_hi = (mem && bo_lo < bo_hi) ? bo_hi : 0,
         .sub_base_mip = sub_base_mip,
         .sub_mip_count = sub_mip_count,
         .sub_base_layer = sub_base_layer,
         .sub_layer_count = sub_layer_count,
         .only_if_aliased = only_if_aliased,
         .preserve_identical_dirty = preserve_identical_dirty,
         .preserve_identical_uncomp = preserve_identical_uncomp,
      }));
}

static void
dynarray_add_va_range(struct util_dynarray *arr, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image)
{
   dynarray_add_va_range_ex(arr, va_lo, va_hi, keep_image, NULL, 0, 0, false,
                            false, false, 0, 0, 0, 0);
}

static inline uint64_t
va_range_hash_key(uint64_t va_lo, uint64_t va_hi,
                  const struct hk_image *keep_image,
                  const struct hk_device_memory *mem, uint64_t bo_lo,
                  uint64_t bo_hi, uint16_t sub_base_mip, uint16_t sub_mip_count,
                  uint16_t sub_base_layer, uint16_t sub_layer_count)
{
   const uint64_t sub_packed =
      ((uint64_t)sub_base_mip << 48) | ((uint64_t)sub_mip_count << 32) |
      ((uint64_t)sub_base_layer << 16) | (uint64_t)sub_layer_count;
   uint64_t h = (uintptr_t)keep_image;
   h ^= ((uintptr_t)mem * UINT64_C(0x9e3779b97f4a7c15));
   h ^= (va_lo * UINT64_C(0xbf58476d1ce4e5b9)) ^ (va_hi >> 12);
   h ^= (bo_lo * UINT64_C(0x94d049bb133111eb)) ^ (bo_hi >> 12);
   h ^= (sub_packed * UINT64_C(0x9e3779b97f4a7c15));
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   h ^= h >> 31;
   return h;
}

static bool
va_list_hash_grow(const struct util_dynarray *arr, uint32_t **hash_p,
                  uint32_t *cap_p, uint32_t new_cap)
{
   uint32_t *tbl = calloc(new_cap, sizeof(uint32_t));
   if (!tbl)
      return false;

   const uint32_t mask = new_cap - 1;
   const struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);
   for (size_t i = 0; i < count; ++i) {
      uint32_t slot =
         (uint32_t)va_range_hash_key(
            items[i].va_lo, items[i].va_hi, items[i].keep_image, items[i].mem,
            items[i].bo_lo, items[i].bo_hi, items[i].sub_base_mip,
            items[i].sub_mip_count, items[i].sub_base_layer,
            items[i].sub_layer_count) &
         mask;
      while (tbl[slot] != 0)
         slot = (slot + 1) & mask;
      tbl[slot] = (uint32_t)(i + 1);
   }
   free(*hash_p);
   *hash_p = tbl;
   *cap_p = new_cap;
   return true;
}

static void
cmd_add_evict_va_list(struct hk_g17p_storage_cmd_state *st,
                      const struct hk_g17p_storage_dev_state *dev_st,
                      struct util_dynarray *arr, uint32_t **hash_p,
                      uint32_t *cap_p, bool *active_flag, uint64_t va_lo,
                      uint64_t va_hi, const struct hk_image *keep_image,
                      struct hk_device_memory *mem, uint64_t bo_lo,
                      uint64_t bo_hi, bool only_if_aliased,
                      bool preserve_identical_dirty,
                      bool preserve_identical_uncomp, uint16_t sub_base_mip,
                      uint16_t sub_mip_count, uint16_t sub_base_layer,
                      uint16_t sub_layer_count, bool aliased_now)
{
   if (va_lo >= va_hi && (!mem || bo_lo >= bo_hi))
      return;

   if (!only_if_aliased || !keep_image || aliased_now)
      *active_flag = true;
   else if (!st->alias_write_gen_valid && dev_st) {
      st->alias_write_gen =
         __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE);
      st->alias_write_gen_valid = true;
      if (__atomic_load_n(&keep_image->g17p_storage_has_va_alias,
                          __ATOMIC_ACQUIRE) != 0)
         *active_flag = true;
   }

   const uint64_t n_va_lo = va_lo < va_hi ? va_lo : 0;
   const uint64_t n_va_hi = va_lo < va_hi ? va_hi : 0;
   struct hk_device_memory *n_mem = (mem && bo_lo < bo_hi) ? mem : NULL;
   const uint64_t n_bo_lo = n_mem ? bo_lo : 0;
   const uint64_t n_bo_hi = n_mem ? bo_hi : 0;

   struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);

   /* O(1) last-hit check catches consecutive writes to the same image. */
   if (count > 0) {
      struct hk_g17p_storage_va_range *last = &items[count - 1];
      const bool va_covered =
         n_va_lo >= n_va_hi ||
         (last->va_lo <= n_va_lo && last->va_hi >= n_va_hi);
      const bool bo_covered =
         !n_mem || (last->mem == n_mem && last->bo_lo <= n_bo_lo &&
                    last->bo_hi >= n_bo_hi);
      const bool keep_ok =
         last->keep_image == NULL || last->keep_image == keep_image;
      const bool sub_ok =
         (last->sub_mip_count == 0 && !last->preserve_identical_dirty) ||
         (last->sub_base_mip == sub_base_mip &&
          last->sub_mip_count == sub_mip_count &&
          last->sub_base_layer == sub_base_layer &&
          last->sub_layer_count == sub_layer_count);
      if (va_covered && bo_covered && keep_ok && sub_ok) {
         if (!only_if_aliased)
            last->only_if_aliased = false;
         if (!preserve_identical_dirty)
            last->preserve_identical_dirty = false;
         if (!preserve_identical_uncomp)
            last->preserve_identical_uncomp = false;
         return;
      }
   }

   /* Small CBs use a tiny linear scan with zero extra heap allocations. */
   if (!*hash_p && count < 8) {
      dynarray_add_va_range_ex(arr, va_lo, va_hi, keep_image, mem, bo_lo, bo_hi,
                               only_if_aliased, preserve_identical_dirty,
                               preserve_identical_uncomp, sub_base_mip,
                               sub_mip_count, sub_base_layer, sub_layer_count);
      return;
   }

   if (!*hash_p || (count + 1) * 2 > *cap_p) {
      uint32_t new_cap = *cap_p ? *cap_p : 32;
      while (new_cap < (count + 1) * 2 && new_cap < (1u << 30))
         new_cap <<= 1;
      if (new_cap < (count + 1) * 2 ||
          !va_list_hash_grow(arr, hash_p, cap_p, new_cap)) {
         free(*hash_p);
         *hash_p = NULL;
         *cap_p = 0;
      }
   }

   if (*hash_p && count + 1 < *cap_p) {
      const uint32_t mask = *cap_p - 1;
      uint32_t slot = (uint32_t)va_range_hash_key(
                         n_va_lo, n_va_hi, keep_image, n_mem, n_bo_lo, n_bo_hi,
                         sub_base_mip, sub_mip_count, sub_base_layer,
                         sub_layer_count) &
                      mask;
      while ((*hash_p)[slot] != 0) {
         const uint32_t idx = (*hash_p)[slot] - 1;
         struct hk_g17p_storage_va_range *cur = &items[idx];
         if (cur->va_lo == n_va_lo && cur->va_hi == n_va_hi &&
             cur->keep_image == keep_image && cur->mem == n_mem &&
             cur->bo_lo == n_bo_lo && cur->bo_hi == n_bo_hi &&
             cur->sub_base_mip == sub_base_mip &&
             cur->sub_mip_count == sub_mip_count &&
             cur->sub_base_layer == sub_base_layer &&
             cur->sub_layer_count == sub_layer_count) {
            if (!only_if_aliased)
               cur->only_if_aliased = false;
            if (!preserve_identical_dirty)
               cur->preserve_identical_dirty = false;
            if (!preserve_identical_uncomp)
               cur->preserve_identical_uncomp = false;
            return;
         }
         slot = (slot + 1) & mask;
      }
      util_dynarray_append_typed(
         arr, struct hk_g17p_storage_va_range,
         ((struct hk_g17p_storage_va_range){
            .va_lo = n_va_lo,
            .va_hi = n_va_hi,
            .keep_image = keep_image,
            .mem = n_mem,
            .bo_lo = n_bo_lo,
            .bo_hi = n_bo_hi,
            .sub_base_mip = sub_base_mip,
            .sub_mip_count = sub_mip_count,
            .sub_base_layer = sub_base_layer,
            .sub_layer_count = sub_layer_count,
            .only_if_aliased = only_if_aliased,
            .preserve_identical_dirty = preserve_identical_dirty,
            .preserve_identical_uncomp = preserve_identical_uncomp,
         }));
      (*hash_p)[slot] = (uint32_t)(count + 1);
      return;
   }

   util_dynarray_append_typed(
      arr, struct hk_g17p_storage_va_range,
      ((struct hk_g17p_storage_va_range){
         .va_lo = n_va_lo,
         .va_hi = n_va_hi,
         .keep_image = keep_image,
         .mem = n_mem,
         .bo_lo = n_bo_lo,
         .bo_hi = n_bo_hi,
         .sub_base_mip = sub_base_mip,
         .sub_mip_count = sub_mip_count,
         .sub_base_layer = sub_base_layer,
         .sub_layer_count = sub_layer_count,
         .only_if_aliased = only_if_aliased,
         .preserve_identical_dirty = preserve_identical_dirty,
         .preserve_identical_uncomp = preserve_identical_uncomp,
      }));
}

static void
cmd_add_evict_va_after(struct hk_g17p_storage_cmd_state *st,
                       const struct hk_g17p_storage_dev_state *dev_st,
                       uint64_t va_lo, uint64_t va_hi,
                       const struct hk_image *keep_image,
                       struct hk_device_memory *mem, uint64_t bo_lo,
                       uint64_t bo_hi, bool only_if_aliased,
                       bool preserve_identical_dirty,
                       bool preserve_identical_uncomp, uint16_t sub_base_mip,
                       uint16_t sub_mip_count, uint16_t sub_base_layer,
                       uint16_t sub_layer_count, bool aliased_now)
{
   cmd_add_evict_va_list(st, dev_st, &st->evict_vas_after, &st->evict_va_hash,
                         &st->evict_va_hash_cap, &st->has_active_alias_write,
                         va_lo, va_hi, keep_image, mem, bo_lo, bo_hi,
                         only_if_aliased, preserve_identical_dirty,
                         preserve_identical_uncomp, sub_base_mip, sub_mip_count,
                         sub_base_layer, sub_layer_count, aliased_now);
}

static void
cmd_add_evict_va_before(struct hk_g17p_storage_cmd_state *st,
                        const struct hk_g17p_storage_dev_state *dev_st,
                        uint64_t va_lo, uint64_t va_hi,
                        const struct hk_image *keep_image,
                        struct hk_device_memory *mem, uint64_t bo_lo,
                        uint64_t bo_hi, bool only_if_aliased,
                        bool preserve_identical_dirty,
                        bool preserve_identical_uncomp, uint16_t sub_base_mip,
                        uint16_t sub_mip_count, uint16_t sub_base_layer,
                        uint16_t sub_layer_count, bool aliased_now)
{
   cmd_add_evict_va_list(st, dev_st, &st->evict_vas_before_storage,
                         &st->evict_va_before_hash,
                         &st->evict_va_before_hash_cap,
                         &st->has_active_before_alias_write, va_lo, va_hi,
                         keep_image, mem, bo_lo, bo_hi, only_if_aliased,
                         preserve_identical_dirty, preserve_identical_uncomp,
                         sub_base_mip, sub_mip_count, sub_base_layer,
                         sub_layer_count, aliased_now);
}

static bool
va_ranges_any_active(const struct util_dynarray *arr)
{
   util_dynarray_foreach(arr, struct hk_g17p_storage_va_range, vr) {
      if (!vr->only_if_aliased || !vr->keep_image ||
          __atomic_load_n(&vr->keep_image->g17p_storage_has_va_alias,
                          __ATOMIC_ACQUIRE) != 0)
         return true;
   }
   return false;
}

static bool
cmd_evict_va_list_active(const struct hk_g17p_storage_dev_state *dev_st,
                         const struct hk_g17p_storage_cmd_state *st,
                         const struct util_dynarray *arr, bool active_flag)
{
   if (arr->size == 0)
      return false;
   if (active_flag)
      return true;
   if (dev_st && st->alias_write_gen_valid &&
       __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE) ==
          st->alias_write_gen)
      return false;
   return va_ranges_any_active(arr);
}

static bool
cmd_evict_vas_after_active(const struct hk_g17p_storage_dev_state *dev_st,
                           const struct hk_g17p_storage_cmd_state *st)
{
   return cmd_evict_va_list_active(dev_st, st, &st->evict_vas_after,
                                   st->has_active_alias_write);
}

static bool
cmd_evict_vas_before_active(const struct hk_g17p_storage_dev_state *dev_st,
                            const struct hk_g17p_storage_cmd_state *st)
{
   return cmd_evict_va_list_active(dev_st, st, &st->evict_vas_before_storage,
                                   st->has_active_before_alias_write);
}

static uint32_t
dynarray_evict_alias_va_sub(struct util_dynarray *arr, uint64_t va_lo,
                            uint64_t va_hi, const struct hk_image *keep_image,
                            const struct hk_device_memory *mem, uint64_t bo_lo,
                            uint64_t bo_hi, bool preserve_identical,
                            uint16_t sub_base_mip, uint16_t sub_mip_count,
                            uint16_t sub_base_layer, uint16_t sub_layer_count)
{
   if ((va_lo >= va_hi && (!mem || bo_lo >= bo_hi)) || arr->size == 0)
      return 0;

   const bool has_sub = sub_mip_count != 0 && sub_layer_count != 0;
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   uint32_t evicted = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != keep_image) {
         const bool va_ov =
            va_lo < va_hi && e.va_lo < e.va_hi &&
            e.va_lo < va_hi && va_lo < e.va_hi;
         const bool bo_ov =
            mem && bo_lo < bo_hi && e.image &&
            e.image->planes[0].mem == mem &&
            e.image->planes[0].bo_offset_B < bo_hi &&
            bo_lo < e.image->planes[0].bo_offset_B +
                       e.image->planes[0].layout.size_B;
         if (va_ov || bo_ov) {
            const bool identical =
               keep_image && e.image && e.image->g17p_storage_decomp &&
               hk_g17p_storage_ail_layouts_identical(keep_image, e.image);
            if (identical && preserve_identical &&
                keep_image->g17p_storage_decomp) {
               items[out++] = e;
               continue;
            }
            if (identical && has_sub) {
               const struct hk_g17p_storage_dirty_entry sub = {
                  .image = e.image,
                  .base_mip = sub_base_mip,
                  .mip_count = sub_mip_count,
                  .base_layer = sub_base_layer,
                  .layer_count = sub_layer_count,
               };
               if (!entry_overlaps(&e, &sub)) {
                  items[out++] = e;
                  continue;
               }
               if (entry_covers(&sub, &e)) {
                  evicted++;
                  continue;
               }
               struct hk_g17p_storage_dirty_entry pieces[4];
               const unsigned n_pieces =
                  dirty_entry_subtract_2d(&e, &sub, pieces);
               if (n_pieces > 0) {
                  items[out++] = pieces[0];
                  for (unsigned p = 1; p < n_pieces; ++p) {
                     util_dynarray_append_typed(
                        &extras, struct hk_g17p_storage_dirty_entry, pieces[p]);
                  }
               }
               evicted++;
               continue;
            }
            evicted++;
            continue;
         }
      }
      items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry,
                                    *ep);
      util_dynarray_fini(&extras);
   }
   return evicted;
}

static uint32_t
dynarray_evict_alias_va_ex(struct util_dynarray *arr, uint64_t va_lo,
                           uint64_t va_hi, const struct hk_image *keep_image,
                           const struct hk_device_memory *mem, uint64_t bo_lo,
                           uint64_t bo_hi, bool preserve_identical)
{
   return dynarray_evict_alias_va_sub(arr, va_lo, va_hi, keep_image, mem, bo_lo,
                                      bo_hi, preserve_identical, 0, 0, 0, 0);
}

static uint32_t
dynarray_evict_alias_va(struct util_dynarray *arr, uint64_t va_lo,
                        uint64_t va_hi, const struct hk_image *keep_image)
{
   return dynarray_evict_alias_va_ex(arr, va_lo, va_hi, keep_image, NULL, 0, 0,
                                     false);
}

static bool
image_range_has_compressed_level(const struct hk_image *image,
                                 uint32_t base_mip, uint32_t mip_count)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   if (!layout->compressed)
      return false;
   for (uint32_t i = 0; i < mip_count; ++i) {
      if (ail_is_level_logically_compressed(layout, base_mip + i))
         return true;
   }
   return false;
}

static bool
entry_has_buf_alias(const struct hk_g17p_storage_dirty_entry *entry)
{
   return hk_g17p_storage_image_may_alias_buffer(entry->image);
}

static bool
layout_hides_storage(VkImageLayout layout)
{
   return hk_g17p_storage_layout_hides_storage(layout);
}

/* Whether a storage shader can skip decompressing the entry. A buffer or
 * another image over the same memory has no part in this image's layout. */
static bool
entry_is_hidden(const struct hk_g17p_storage_dirty_entry *entry)
{
   return entry->layout_hidden && !entry->force_flush && entry->image &&
          !__atomic_load_n(&entry->image->g17p_storage_has_va_alias,
                           __ATOMIC_ACQUIRE) &&
          !entry_has_buf_alias(entry);
}

static uint32_t
mip_range_bitmask(uint32_t base_mip, uint32_t mip_count)
{
   uint32_t mask = 0;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (lvl < 32)
         mask |= BITFIELD_BIT(lvl);
   }
   return mask;
}

static uint64_t
layer_range_bitmask(uint32_t base_layer, uint32_t layer_count)
{
   if (base_layer >= 64 || !layer_count)
      return 0;
   const uint32_t count = MIN2(layer_count, 64u - base_layer);
   return count == 64u ? ~0ull : (((1ull << count) - 1ull) << base_layer);
}

static void
image_clear_uncomp_all(struct hk_image *image)
{
   if (!image)
      return;
   __atomic_store_n(&image->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
   __atomic_store_n(&image->g17p_storage_reset_only_mips, 0u, __ATOMIC_RELEASE);
   __atomic_store_n(&image->g17p_storage_uncomp_layers_m0, 0ull,
                    __ATOMIC_RELEASE);
}

static void
image_clear_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count)
{
   if (!image || !mip_count || !layer_count)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask) {
      __atomic_fetch_and(&image->g17p_storage_uncomp_mips, ~mask,
                         __ATOMIC_RELEASE);
      __atomic_fetch_and(&image->g17p_storage_reset_only_mips, ~mask,
                         __ATOMIC_RELEASE);
   }
   if (base_mip == 0 && image->vk.array_layers > 1 &&
       image->vk.array_layers <= 64 &&
       base_layer < image->vk.array_layers) {
      const uint32_t eff_layers =
         MIN2(layer_count, image->vk.array_layers - base_layer);
      const uint64_t lmask = layer_range_bitmask(base_layer, eff_layers);
      if (lmask)
         __atomic_fetch_and(&image->g17p_storage_uncomp_layers_m0, ~lmask,
                            __ATOMIC_RELEASE);
   }
}

static void
image_set_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count, uint32_t base_layer,
                      uint32_t layer_count)
{
   if (!image || !mip_count || !layer_count ||
       base_layer >= image->vk.array_layers)
      return;
   const uint32_t eff_layers =
      MIN2(layer_count, image->vk.array_layers - base_layer);
   const bool all_layers =
      base_layer == 0 && eff_layers >= image->vk.array_layers;
   if (base_mip == 0 && image->vk.array_layers > 1 &&
       image->vk.array_layers <= 64) {
      const uint64_t lmask = layer_range_bitmask(base_layer, eff_layers);
      const uint64_t all_lmask =
         layer_range_bitmask(0, image->vk.array_layers);
      const uint64_t now = __atomic_or_fetch(
         &image->g17p_storage_uncomp_layers_m0, lmask, __ATOMIC_RELEASE);
      if ((now & all_lmask) == all_lmask)
         __atomic_fetch_or(&image->g17p_storage_uncomp_mips, BITFIELD_BIT(0),
                           __ATOMIC_RELEASE);
   }
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask)
      __atomic_fetch_and(&image->g17p_storage_reset_only_mips, ~mask,
                         __ATOMIC_RELEASE);
   if (!all_layers)
      return;
   if (mask)
      __atomic_fetch_or(&image->g17p_storage_uncomp_mips, mask,
                        __ATOMIC_RELEASE);
}

static bool
image_range_meta_uncomp(const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count)
{
   if (!image || !image->planes[0].layout.compressed || !mip_count ||
       !layer_count || base_layer >= image->vk.array_layers)
      return false;
   const struct ail_layout *layout = &image->planes[0].layout;
   const bool per_layer_m0 =
      image->vk.array_layers > 1 && image->vk.array_layers <= 64;
   const uint32_t eff_layers =
      MIN2(layer_count, image->vk.array_layers - base_layer);
   const uint64_t req_lmask =
      per_layer_m0 ? layer_range_bitmask(base_layer, eff_layers) : 0ull;
   const uint32_t uncomp =
      __atomic_load_n(&image->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
   const uint64_t uncomp_l0 =
      per_layer_m0
         ? __atomic_load_n(&image->g17p_storage_uncomp_layers_m0,
                           __ATOMIC_ACQUIRE)
         : 0ull;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (!ail_is_level_logically_compressed(layout, lvl))
         continue;
      if (lvl == 0 && per_layer_m0) {
         if ((uncomp_l0 & req_lmask) != req_lmask)
            return false;
         continue;
      }
      if (lvl >= 32 || !(uncomp & BITFIELD_BIT(lvl)))
         return false;
   }
   return true;
}

static bool
image_can_trust_cross_cb_uncomp(const struct hk_image *image)
{
   if (!image ||
       __atomic_load_n(&image->g17p_storage_has_external_alias,
                       __ATOMIC_ACQUIRE) != 0 ||
       hk_g17p_storage_image_may_alias_buffer(image))
      return false;
   const struct hk_device_memory *mem = image->planes[0].mem;
   const bool has_va_alias =
      __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) != 0;
   if (mem &&
       (mem->alias_import || mem->alias_fd ||
        mem->vk.export_handle_types != 0 ||
        __atomic_load_n(&mem->g17p_storage_mem_binds_all_aliased,
                        __ATOMIC_ACQUIRE) ||
        (has_va_alias && mem->host_visible)))
      return false;
   return true;
}

static bool
image_range_meta_uncomp_safe(const struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count, uint32_t base_layer,
                             uint32_t layer_count)
{
   return image_can_trust_cross_cb_uncomp(image) &&
          image_range_meta_uncomp(image, base_mip, mip_count, base_layer,
                                  layer_count);
}

static bool
image_range_is_dev_reset_only(const struct hk_image *image, uint32_t base_mip,
                              uint32_t mip_count, uint32_t base_layer,
                              uint32_t layer_count)
{
   if (!image || !image->planes[0].layout.compressed || !mip_count ||
       !layer_count || !image_can_trust_cross_cb_uncomp(image))
      return false;
   const struct ail_layout *layout = &image->planes[0].layout;
   const uint32_t ro =
      __atomic_load_n(&image->g17p_storage_reset_only_mips, __ATOMIC_ACQUIRE);
   if (!ro)
      return false;
   bool any_ro = false;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (!ail_is_level_logically_compressed(layout, lvl))
         continue;
      if (lvl < 32 && (ro & BITFIELD_BIT(lvl))) {
         any_ro = true;
         continue;
      }
      if (image_range_meta_uncomp(image, lvl, 1, base_layer, layer_count))
         continue;
      return false;
   }
   return any_ro;
}

static bool
cmd_alias_write_overlaps(const struct hk_g17p_storage_cmd_state *st,
                         const struct hk_image *image)
{
   if (!st || !image || st->evict_vas_after.size == 0 ||
       !__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE))
      return false;
   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);
   const struct hk_device_memory *mem = image->planes[0].mem;
   const uint64_t bo_lo = image->planes[0].bo_offset_B;
   const uint64_t bo_hi = bo_lo + image->planes[0].layout.size_B;
   util_dynarray_foreach(&st->evict_vas_after,
                         struct hk_g17p_storage_va_range, vr) {
      if (vr->keep_image == image)
         continue;
      const bool va_ov = va_lo < va_hi && vr->va_lo < vr->va_hi &&
                         va_lo < vr->va_hi && vr->va_lo < va_hi;
      const bool bo_ov = mem && vr->mem == mem && bo_lo < bo_hi &&
                         vr->bo_lo < vr->bo_hi && bo_lo < vr->bo_hi &&
                         vr->bo_lo < bo_hi;
      if (!va_ov && !bo_ov)
         continue;
      if (vr->preserve_identical_uncomp && vr->keep_image &&
          image->g17p_storage_decomp && image->planes[0].layout.compressed &&
          hk_g17p_storage_ail_layouts_identical(vr->keep_image, image))
         continue;
      return true;
   }
   return false;
}

static bool
image_range_skip_missed(const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, bool reset_only)
{
   if (!image || !mip_count)
      return false;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (!mask)
      return false;
   const uint32_t *field = reset_only
                              ? &image->g17p_storage_skip_miss_reset_mips
                              : &image->g17p_storage_skip_miss_decomp_mips;
   return (__atomic_load_n(field, __ATOMIC_ACQUIRE) & mask) != 0;
}

static void
image_note_skip_miss_mask(struct hk_image *image, uint32_t mask,
                          bool reset_only)
{
   if (!image || !mask ||
       __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) != 0)
      return;
   uint32_t *field = reset_only ? &image->g17p_storage_skip_miss_reset_mips
                                : &image->g17p_storage_skip_miss_decomp_mips;
   __atomic_fetch_or(field, mask, __ATOMIC_RELEASE);
}

static void
image_clear_skip_miss(struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count)
{
   if (!image || !mip_count)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (!mask)
      return;
   const uint32_t decomp_clear =
      mask &
      ~__atomic_load_n(&image->g17p_storage_skip_recovered_decomp_mips,
                       __ATOMIC_ACQUIRE) &
      __atomic_load_n(&image->g17p_storage_skip_miss_decomp_mips,
                      __ATOMIC_RELAXED);
   if (decomp_clear) {
      __atomic_fetch_or(&image->g17p_storage_skip_recovered_decomp_mips,
                        decomp_clear, __ATOMIC_RELEASE);
      __atomic_fetch_and(&image->g17p_storage_skip_miss_decomp_mips,
                         ~decomp_clear, __ATOMIC_RELEASE);
   }
   const uint32_t reset_clear =
      mask &
      ~__atomic_load_n(&image->g17p_storage_skip_recovered_reset_mips,
                       __ATOMIC_ACQUIRE) &
      __atomic_load_n(&image->g17p_storage_skip_miss_reset_mips,
                      __ATOMIC_RELAXED);
   if (reset_clear) {
      __atomic_fetch_or(&image->g17p_storage_skip_recovered_reset_mips,
                        reset_clear, __ATOMIC_RELEASE);
      __atomic_fetch_and(&image->g17p_storage_skip_miss_reset_mips,
                         ~reset_clear, __ATOMIC_RELEASE);
   }
}

static bool
cmd_dirty_overlaps(const struct hk_g17p_storage_cmd_state *st,
                   const struct hk_image *image, uint32_t base_mip,
                   uint32_t mip_count, uint32_t base_layer,
                   uint32_t layer_count)
{
   if (!st || !image)
      return false;
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_storage_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (!e->reset_only && entry_storage_overlaps(e, &query))
         return true;
   }
   return false;
}

static bool
cmd_clean_before_storage_overlaps(const struct hk_g17p_storage_cmd_state *st,
                                  const struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count)
{
   if (!st || !image || st->clean_before_storage.size == 0)
      return false;
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   return false;
}

static bool
dev_dormant_contains_image(const struct hk_g17p_storage_dev_state *st,
                           const struct hk_image *image)
{
   util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry, e) {
      if (e->image == image)
         return true;
   }
   return false;
}

static void
dev_sync_dirty_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dirty, struct hk_g17p_storage_dirty_entry);
   uint32_t ff = 0;
   const struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
   for (uint32_t i = 0; i < n; ++i) {
      if (items[i].force_flush)
         ff++;
   }
   p_atomic_set(&st->dirty_count, n);
   p_atomic_set(&st->force_flush_count, ff);
}

static void
dev_sync_dormant_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dormant, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dormant_count, n);
}

static void
dev_sync_inflight_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->inflight, struct hk_g17p_storage_inflight);
   p_atomic_set(&st->inflight_count, n);
}

static bool
dev_dirty_contains_image(const struct hk_g17p_storage_dev_state *st,
                         const struct hk_image *image)
{
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (e->image == image)
         return true;
   }
   return false;
}

/* 512-byte interval-tree units with an INT32_MAX cap cover up to 1 TiB per
 * VkDeviceMemory while keeping (b->start - a->start) strictly inside signed
 * 32-bit range for uinterval_node_cmp() in src/util/rb_tree.c. Exact byte
 * [lo, hi) checks eliminate any intra-unit false positives. */
#define HK_G17P_STORAGE_BIND_SHIFT 9u

static inline bool
hk_g17p_storage_bind_units(uint64_t lo, uint64_t hi, struct uinterval *out)
{
   assert(lo < hi);
   const uint64_t start_u = lo >> HK_G17P_STORAGE_BIND_SHIFT;
   const uint64_t end_u = (hi - 1u) >> HK_G17P_STORAGE_BIND_SHIFT;
   if (end_u > (uint64_t)INT32_MAX)
      return false;
   *out = (struct uinterval){
      .start = (uint32_t)start_u,
      .end = (uint32_t)end_u,
   };
   return true;
}

static void
image_set_uncomp_mips_and_siblings_locked(struct hk_image *image,
                                          uint32_t base_mip, uint32_t mip_count,
                                          uint32_t base_layer,
                                          uint32_t layer_count)
{
   if (!image)
      return;
   image_set_uncomp_mips(image, base_mip, mip_count, base_layer, layer_count);
   if (likely(!__atomic_load_n(&image->g17p_storage_has_va_alias,
                               __ATOMIC_ACQUIRE)) ||
       !image->g17p_storage_decomp || !image->planes[0].layout.compressed ||
       !image_can_trust_cross_cb_uncomp(image))
      return;

   struct hk_g17p_storage_mem_bind *slot = &image->g17p_storage_mem_binds[0];
   if (!slot->mem ||
       __atomic_load_n(&slot->mem->g17p_storage_mem_binds_all_aliased,
                       __ATOMIC_ACQUIRE) ||
       slot->lo >= slot->hi)
      return;
   struct uinterval units;
   if (!hk_g17p_storage_bind_units(slot->lo, slot->hi, &units))
      return;
   uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                          &slot->mem->g17p_storage_mem_binds, node) {
      if (!b->image || b->image == image)
         continue;
      if (!(b->lo < slot->hi && slot->lo < b->hi))
         continue;
      if (b->image->g17p_storage_decomp &&
          b->image->planes[0].layout.compressed &&
          hk_g17p_storage_ail_layouts_identical(image, b->image) &&
          image_can_trust_cross_cb_uncomp(b->image)) {
         image_set_uncomp_mips(b->image, base_mip, mip_count, base_layer,
                               layer_count);
      }
   }
}

static void
image_clear_uncomp_mips_and_siblings_locked(struct hk_image *image,
                                            uint32_t base_mip,
                                            uint32_t mip_count,
                                            uint32_t base_layer,
                                            uint32_t layer_count)
{
   if (!image)
      return;
   image_clear_uncomp_mips(image, base_mip, mip_count, base_layer, layer_count);
   if (likely(!__atomic_load_n(&image->g17p_storage_has_va_alias,
                               __ATOMIC_ACQUIRE)))
      return;

   for (unsigned s = 0; s < ARRAY_SIZE(image->g17p_storage_mem_binds); ++s) {
      struct hk_g17p_storage_mem_bind *slot = &image->g17p_storage_mem_binds[s];
      if (!slot->mem || slot->lo >= slot->hi)
         continue;
      if (__atomic_load_n(&slot->mem->g17p_storage_mem_binds_all_aliased,
                          __ATOMIC_ACQUIRE)) {
         rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                         &slot->mem->g17p_storage_mem_binds, node.node) {
            if (b->image && b->image != image)
               image_clear_uncomp_all(b->image);
         }
         continue;
      }
      struct uinterval units;
      if (!hk_g17p_storage_bind_units(slot->lo, slot->hi, &units))
         continue;
      uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                             &slot->mem->g17p_storage_mem_binds, node) {
         if (!b->image || b->image == image)
            continue;
         if (!(b->lo < slot->hi && slot->lo < b->hi))
            continue;
         if (hk_g17p_storage_ail_layouts_identical(image, b->image)) {
            image_clear_uncomp_mips(b->image, base_mip, mip_count, base_layer,
                                    layer_count);
         } else {
            image_clear_uncomp_all(b->image);
         }
      }
   }
}

static uint32_t
dev_evict_alias_va_array(struct util_dynarray *arr,
                         const struct hk_g17p_storage_va_range *vr,
                         bool is_dirty,
                         struct hk_g17p_storage_dev_state *dev_st)
{
   if (arr->size == 0)
      return 0;

   const uint64_t va_lo = vr->va_lo;
   const uint64_t va_hi = vr->va_hi;
   const struct hk_image *keep_image = vr->keep_image;
   const struct hk_device_memory *mem = vr->mem;
   const uint64_t bo_lo = vr->bo_lo;
   const uint64_t bo_hi = vr->bo_hi;
   const bool has_sub = vr->sub_mip_count != 0 && vr->sub_layer_count != 0;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   uint32_t evicted = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;
   struct util_dynarray affected = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != keep_image) {
         const bool va_ov =
            va_lo < va_hi && e.va_lo < e.va_hi &&
            e.va_lo < va_hi && va_lo < e.va_hi;
         const bool bo_ov =
            mem && bo_lo < bo_hi && e.image &&
            e.image->planes[0].mem == mem &&
            e.image->planes[0].bo_offset_B < bo_hi &&
            bo_lo < e.image->planes[0].bo_offset_B +
                       e.image->planes[0].layout.size_B;
         if (va_ov || bo_ov) {
            const bool identical =
               keep_image && e.image && e.image->g17p_storage_decomp &&
               hk_g17p_storage_ail_layouts_identical(keep_image, e.image);
            if (identical && vr->preserve_identical_dirty &&
                keep_image->g17p_storage_decomp) {
               items[out++] = e;
               continue;
            }
            if (identical && has_sub) {
               const struct hk_g17p_storage_dirty_entry sub = {
                  .image = e.image,
                  .base_mip = vr->sub_base_mip,
                  .mip_count = vr->sub_mip_count,
                  .base_layer = vr->sub_base_layer,
                  .layer_count = vr->sub_layer_count,
               };
               if (!entry_overlaps(&e, &sub)) {
                  items[out++] = e;
                  continue;
               }
               if (!vr->preserve_identical_uncomp) {
                  image_clear_uncomp_mips(e.image, vr->sub_base_mip,
                                          vr->sub_mip_count, vr->sub_base_layer,
                                          vr->sub_layer_count);
               }
               if (entry_covers(&sub, &e)) {
                  util_dynarray_append_typed(&affected, struct hk_image *,
                                             e.image);
                  evicted++;
                  continue;
               }
               struct hk_g17p_storage_dirty_entry pieces[4];
               const unsigned n_pieces =
                  dirty_entry_subtract_2d(&e, &sub, pieces);
               if (n_pieces > 0) {
                  items[out++] = pieces[0];
                  for (unsigned p = 1; p < n_pieces; ++p) {
                     util_dynarray_append_typed(
                        &extras, struct hk_g17p_storage_dirty_entry, pieces[p]);
                  }
               }
               evicted++;
               continue;
            }
            if (e.image) {
               image_clear_uncomp_all(e.image);
               util_dynarray_append_typed(&affected, struct hk_image *,
                                          e.image);
            }
            evicted++;
            continue;
         }
      }
      items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry,
                                    *ep);
   }
   util_dynarray_fini(&extras);

   util_dynarray_foreach(&affected, struct hk_image *, img_p) {
      struct hk_image *img = *img_p;
      if (is_dirty) {
         if (!dev_dirty_contains_image(dev_st, img))
            p_atomic_set(&img->g17p_storage_dev_dirty, 0);
      } else {
         if (!dev_dormant_contains_image(dev_st, img))
            __atomic_store_n(&img->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
   }
   util_dynarray_fini(&affected);

   return evicted;
}

static uint32_t
dev_evict_alias_va_ex(struct hk_g17p_storage_dev_state *dev_st,
                      const struct hk_g17p_storage_va_range *vr)
{
   if (vr->only_if_aliased && vr->keep_image &&
       __atomic_load_n(&vr->keep_image->g17p_storage_has_va_alias,
                       __ATOMIC_ACQUIRE) == 0)
      return 0;

   const uint64_t va_lo = vr->va_lo;
   const uint64_t va_hi = vr->va_hi;
   const struct hk_image *keep_image = vr->keep_image;
   struct hk_device_memory *mem = vr->mem;
   const uint64_t bo_lo = vr->bo_lo;
   const uint64_t bo_hi = vr->bo_hi;

   if (va_lo >= va_hi && (!mem || bo_lo >= bo_hi))
      return 0;

   uint32_t evicted =
      dev_evict_alias_va_array(&dev_st->dirty, vr, true, dev_st) +
      dev_evict_alias_va_array(&dev_st->dormant, vr, false, dev_st);

   /* Clear uncomp_mips on any overlapping live sibling image tracked in
    * mem->g17p_storage_mem_binds (even if clean / not in dirty or dormant). */
   if (mem && bo_lo < bo_hi) {
      const bool has_sub = vr->sub_mip_count != 0 && vr->sub_layer_count != 0;
      if (__atomic_load_n(&mem->g17p_storage_mem_binds_all_aliased,
                          __ATOMIC_ACQUIRE)) {
         rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                         &mem->g17p_storage_mem_binds, node.node) {
            if (b->image && b->image != keep_image)
               image_clear_uncomp_all(b->image);
         }
      } else {
         struct uinterval units;
         if (hk_g17p_storage_bind_units(bo_lo, bo_hi, &units)) {
            uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                                   &mem->g17p_storage_mem_binds, node) {
               if (!b->image || b->image == keep_image)
                  continue;
               if (!(b->lo < bo_hi && bo_lo < b->hi))
                  continue;
               if (keep_image && b->image->g17p_storage_decomp &&
                   b->image->planes[0].layout.compressed &&
                   hk_g17p_storage_ail_layouts_identical(keep_image,
                                                         b->image)) {
                  if (vr->preserve_identical_uncomp)
                     continue;
                  if (has_sub) {
                     image_clear_uncomp_mips(b->image, vr->sub_base_mip,
                                             vr->sub_mip_count,
                                             vr->sub_base_layer,
                                             vr->sub_layer_count);
                     continue;
                  }
               }
               image_clear_uncomp_all(b->image);
            }
         }
      }
   }

   return evicted;
}

void
hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason)
{
   if (!dev || !dev->g17p_storage_decomp.stats_enabled)
      return;

   const struct hk_g17p_storage_stats *s = &dev->g17p_storage_decomp.stats;
   mesa_logi(
      "hk: g17p_storage_rt_compress [%s]: admitted=%" PRIu64
      " storage_views=%" PRIu64 " demoted=%" PRIu64 " promoted=%" PRIu64
      " zero_overhead_renders=%" PRIu64 " decompresses=%" PRIu64
      " resets=%" PRIu64 " skipped_srv=%" PRIu64 " submit_prepends=%" PRIu64
      " alias_evicts=%" PRIu64 " submits=%" PRIu64
      " uncomp_bind(img=%" PRIu64 " buf=%" PRIu64 " host=%" PRIu64
      " ext=%" PRIu64 ") pinned_alias=%" PRIu64,
      reason ? reason : "stats",
      p_atomic_read_relaxed(&s->admitted),
      p_atomic_read_relaxed(&s->storage_views),
      p_atomic_read_relaxed(&s->demoted),
      p_atomic_read_relaxed(&s->promoted),
      p_atomic_read_relaxed(&s->zero_overhead_renders),
      p_atomic_read_relaxed(&s->decompresses),
      p_atomic_read_relaxed(&s->resets),
      p_atomic_read_relaxed(&s->skipped_srv),
      p_atomic_read_relaxed(&s->submit_prepends),
      p_atomic_read_relaxed(&s->alias_evicts),
      p_atomic_read_relaxed(&s->submits),
      p_atomic_read_relaxed(&s->uncomp_bind_img_alias),
      p_atomic_read_relaxed(&s->uncomp_bind_buf_alias),
      p_atomic_read_relaxed(&s->uncomp_bind_host_vis),
      p_atomic_read_relaxed(&s->uncomp_bind_ext_alias),
      p_atomic_read_relaxed(&s->pinned_alias));
}

static void
dev_clear_sync_signals(struct hk_g17p_storage_dev_state *st)
{
   util_dynarray_foreach(&st->sync_signals, struct hk_g17p_storage_sync_signal,
                         sig) {
      util_dynarray_fini(&sig->clocks);
   }
   util_dynarray_clear(&st->sync_signals);
}

void
hk_g17p_storage_decomp_device_init(struct hk_device *dev, enum agx_chip chip)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   memset(st, 0, sizeof(*st));
   simple_mtx_init(&st->lock, mtx_plain);
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant = UTIL_DYNARRAY_INIT;
   st->inflight = UTIL_DYNARRAY_INIT;
   st->sync_signals = UTIL_DYNARRAY_INIT;
   st->demote_threshold = 2;
   st->stats_enabled = (dev->dev.debug & AGX_DBG_PERF) != 0;
   st->enabled = agx_chip_native_agx3(chip);
   st->initialized = true;
}

void
hk_g17p_storage_decomp_device_finish(struct hk_device *dev)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized)
      return;

   hk_g17p_storage_stats_log(dev, "destroy");

   simple_mtx_lock(&st->lock);
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant);
   util_dynarray_fini(&st->inflight);
   dev_clear_sync_signals(st);
   util_dynarray_fini(&st->sync_signals);
   p_atomic_set(&st->dirty_count, 0);
   p_atomic_set(&st->dormant_count, 0);
   p_atomic_set(&st->inflight_count, 0);
   simple_mtx_unlock(&st->lock);

   simple_mtx_destroy(&st->lock);
   st->initialized = false;
}

static void
wait_and_prune_inflight(struct hk_device *dev, struct hk_image *image,
                        struct hk_device_memory *mem)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;

   for (;;) {
      struct hk_queue *wait_queue = NULL;
      uint64_t wait_point = 0;
      bool pending_submit = false;

      simple_mtx_lock(&st->lock);
      const bool device_lost = vk_device_is_lost_no_report(&dev->vk);
      struct hk_g17p_storage_inflight *items = st->inflight.data;
      const size_t count =
         util_dynarray_num_elements(&st->inflight,
                                    struct hk_g17p_storage_inflight);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_inflight e = items[i];
         const bool done =
            e.point == 0 ||
            (e.point != UINT64_MAX && e.queue &&
             p_atomic_read(&e.queue->drm.signalled_value) >= e.point);
         if (done)
            continue;

         const bool matches =
            (image && e.image == image) || (mem && e.mem == mem);
         if (matches) {
            if (device_lost)
               continue;
            if (e.point == UINT64_MAX) {
               pending_submit = true;
               items[out++] = e;
               continue;
            }
            if (!e.queue || !e.queue->drm.syncobj)
               continue;
            if (!wait_queue) {
               wait_queue = e.queue;
               wait_point = e.point;
            }
         }
         items[out++] = e;
      }
      st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
      dev_sync_inflight_count(st);
      simple_mtx_unlock(&st->lock);

      if (device_lost)
         break;

      if (wait_queue && wait_queue->drm.syncobj && wait_point) {
         int ret;
         do {
            ret = drmSyncobjTimelineWait(
               dev->dev.fd, &wait_queue->drm.syncobj, &wait_point, 1,
               INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL);
         } while (ret == -EINTR);
         if (!ret) {
            hk_queue_note_signalled(wait_queue, wait_point);
            continue;
         }
         break;
      }

      if (pending_submit) {
         sched_yield();
         continue;
      }
      break;
   }
}

static bool make_dirty_entry(struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count, uint32_t base_layer,
                             uint32_t layer_count,
                             struct hk_g17p_storage_dirty_entry *out);

static void
note_storage_view_locked(struct hk_g17p_storage_dev_state *st,
                         struct hk_image *image, bool count_stat)
{
   if (!image || !image->g17p_storage_decomp)
      return;
   if (__atomic_load_n(&image->g17p_storage_view_created,
                       __ATOMIC_RELAXED) == 2u)
      return;

   /* Dekker store (B1): publish storage_view_created != 0 BEFORE checking
    * ever_compressed / dormant entries (B2), paired with SEQ_CST store-load
    * in submit_prepare so neither ordering can miss dirtying this image. */
   __atomic_store_n(&image->g17p_storage_view_created, 1u, __ATOMIC_SEQ_CST);
   __atomic_add_fetch(&st->storage_view_gen, 1u, __ATOMIC_SEQ_CST);
   if (count_stat)
      p_atomic_inc(&st->stats.storage_views);

   const bool ever_comp =
      __atomic_load_n(&image->g17p_storage_ever_compressed,
                      __ATOMIC_SEQ_CST) != 0;
   const bool demoted =
      __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) != 0;

   bool promoted = false;
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image == image) {
            const bool skip_reset =
               items[i].reset_only &&
               image_range_meta_uncomp_safe(image, items[i].base_mip,
                                            items[i].mip_count,
                                            items[i].base_layer,
                                            items[i].layer_count);
            if (!skip_reset) {
               dynarray_add_entry(&st->dirty, &items[i]);
               promoted = true;
            }
         } else {
            items[out++] = items[i];
         }
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   }

   if (ever_comp && !promoted &&
       (!demoted || __atomic_load_n(&image->g17p_storage_has_va_alias,
                                    __ATOMIC_ACQUIRE))) {
      struct hk_g17p_storage_dirty_entry full;
      if (make_dirty_entry(image, 0, image->vk.mip_levels, 0,
                           image->vk.array_layers, &full)) {
         dynarray_add_entry(&st->dirty, &full);
         promoted = true;
      }
   }

   if (promoted) {
      p_atomic_set(&image->g17p_storage_dev_dirty, 1);
      dev_sync_dirty_count(st);
   }
   dev_sync_dormant_count(st);

   __atomic_store_n(&image->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);
}

void
hk_g17p_storage_note_storage_view(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image || !image->g17p_storage_decomp)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (likely(__atomic_load_n(&image->g17p_storage_view_created,
                              __ATOMIC_ACQUIRE) == 2u))
      return;

   simple_mtx_lock(&st->lock);
   note_storage_view_locked(st, image, true);
   simple_mtx_unlock(&st->lock);
}

static void
pin_demote_locked(struct hk_g17p_storage_dev_state *st, struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp)
      return;
   if (__atomic_exchange_n(&image->g17p_storage_demote_pinned, 1u,
                           __ATOMIC_RELEASE) == 0u &&
       st) {
      p_atomic_inc(&st->stats.pinned_alias);
   }
   if (st && st->demote_threshold &&
       __atomic_exchange_n(&image->g17p_storage_demoted, 1u,
                           __ATOMIC_RELEASE) == 0u) {
      p_atomic_inc(&st->stats.demoted);
   }
}

static void
hk_g17p_storage_uncompress_image_on_bind(struct hk_image *image)
{
   assert(image && image->plane_count == 1);
   struct ail_layout *layout = &image->planes[0].layout;
   assert(layout->compressed);

   /* On Gen9 (AIL_LAYOUT_POLICY_LEGACY), pixel level_offsets_B, tilesize_el,
    * stride_el, layer_stride_B (renderable + depth_px > 1 already sets
    * page_aligned_layers), and undefined_reads_zero (false for
    * g17p_storage_decomp) are identical with compressed = false. Keep
    * layout->size_B unchanged so vkGetImageMemoryRequirements,
    * hk_sync_note_image_bind(), and hk_image_va_range() stay consistent. */
   layout->compressed = false;
   layout->writeable_image = true;
   layout->metadata_offset_B = 0;
   layout->compression_layer_stride_B = 0;
   memset(layout->level_offsets_compressed_B, 0,
          sizeof(layout->level_offsets_compressed_B));

   image->g17p_storage_decomp = false;
   __atomic_store_n(&image->g17p_storage_demoted, 0u, __ATOMIC_RELEASE);
   __atomic_store_n(&image->g17p_storage_demote_pinned, 0u, __ATOMIC_RELEASE);
   __atomic_store_n(&image->g17p_storage_view_created, 0u, __ATOMIC_RELEASE);
   image_clear_uncomp_all(image);
}

static void
poison_image_buf_alias_locked(struct hk_g17p_storage_dev_state *st,
                              const struct hk_device_memory *mem,
                              struct hk_image *img)
{
   if (!img)
      return;
   __atomic_store_n(&img->g17p_storage_has_buf_alias, 1u, __ATOMIC_RELEASE);
   image_clear_uncomp_all(img);
   if (!img->g17p_storage_decomp)
      return;
   pin_demote_locked(st, img);
   note_storage_view_locked(st, img, false);
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (e->image == img) {
         e->layout_hidden = false;
         if (!mem || !mem->host_visible)
            e->force_flush = true;
      }
   }
   dev_sync_dirty_count(st);
}

static bool
has_identical_comp_storage_sibling_locked(struct hk_device_memory *mem,
                                          const struct hk_image *image,
                                          uint64_t lo, uint64_t hi,
                                          bool units_ok,
                                          struct uinterval units)
{
   if (!image->g17p_storage_decomp || image->plane_count != 1 ||
       !image->planes[0].layout.compressed ||
       rb_tree_is_empty(&mem->g17p_storage_mem_binds))
      return false;

   if (units_ok) {
      uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                             &mem->g17p_storage_mem_binds, node) {
         if (b->image && b->image != image && b->lo < hi && lo < b->hi &&
             b->image->g17p_storage_decomp &&
             b->image->planes[0].layout.compressed &&
             hk_g17p_storage_ail_layouts_identical(image, b->image))
            return true;
      }
   } else {
      rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                      &mem->g17p_storage_mem_binds, node.node) {
         if (b->image && b->image != image && b->lo < hi && lo < b->hi &&
             b->image->g17p_storage_decomp &&
             b->image->planes[0].layout.compressed &&
             hk_g17p_storage_ail_layouts_identical(image, b->image))
            return true;
      }
   }
   return false;
}

void
hk_g17p_storage_note_image_bind_ex(struct hk_device *dev,
                                   struct hk_device_memory *mem,
                                   struct hk_image *image, uint64_t lo,
                                   uint64_t hi, bool allow_uncompress_on_bind)
{
   if (!dev || !mem || !image || lo >= hi)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   struct uinterval units;
   const bool units_ok = hk_g17p_storage_bind_units(lo, hi, &units);

   simple_mtx_lock(&st->lock);

   bool img_aliased = false;
   bool buf_aliased = false;
   bool external_aliased = false;
   bool has_identical_comp_storage = false;
   const bool mem_all_aliased = __atomic_load_n(
      &mem->g17p_storage_mem_binds_all_aliased, __ATOMIC_ACQUIRE);

   if (!units_ok) {
      img_aliased = true;
      external_aliased = true;
      __atomic_store_n(&image->g17p_storage_has_va_alias, 1u,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&image->g17p_storage_has_external_alias, 1u,
                       __ATOMIC_RELEASE);
      image_clear_uncomp_all(image);
      has_identical_comp_storage = has_identical_comp_storage_sibling_locked(
         mem, image, lo, hi, false, units);
      if (!mem_all_aliased) {
         rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                         &mem->g17p_storage_mem_binds, node.node) {
            if (b->image && b->image != image) {
               __atomic_store_n(&b->image->g17p_storage_has_va_alias, 1u,
                                __ATOMIC_RELEASE);
               __atomic_store_n(&b->image->g17p_storage_has_external_alias, 1u,
                                __ATOMIC_RELEASE);
               image_clear_uncomp_all(b->image);
               pin_demote_locked(st, b->image);
               note_storage_view_locked(st, b->image, false);
            }
         }
         __atomic_store_n(&mem->g17p_storage_mem_binds_all_aliased, true,
                          __ATOMIC_RELEASE);
      }
   } else if (mem_all_aliased) {
      img_aliased = true;
      external_aliased = true;
      __atomic_store_n(&image->g17p_storage_has_va_alias, 1u,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&image->g17p_storage_has_external_alias, 1u,
                       __ATOMIC_RELEASE);
      image_clear_uncomp_all(image);
      /* Preserve layout agreement with any identical-layout compressed sibling
       * already bound on this memory (e.g. after a sparse bind set
       * mem_binds_all_aliased). */
      has_identical_comp_storage = has_identical_comp_storage_sibling_locked(
         mem, image, lo, hi, true, units);
   } else {
      uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                             &mem->g17p_storage_mem_binds, node) {
         if (b->image == image)
            continue;
         if (b->lo < hi && lo < b->hi) {
            img_aliased = true;
            __atomic_store_n(&image->g17p_storage_has_va_alias, 1u,
                             __ATOMIC_RELEASE);
            image_clear_uncomp_all(image);
            if (b->image) {
               if (image->g17p_storage_decomp &&
                   b->image->g17p_storage_decomp &&
                   b->image->planes[0].layout.compressed &&
                   hk_g17p_storage_ail_layouts_identical(image, b->image))
                  has_identical_comp_storage = true;
               __atomic_store_n(&b->image->g17p_storage_has_va_alias, 1u,
                                __ATOMIC_RELEASE);
               image_clear_uncomp_all(b->image);
               pin_demote_locked(st, b->image);
               note_storage_view_locked(st, b->image, false);
            }
         }
      }
   }

   if (!units_ok ||
       __atomic_load_n(&mem->g17p_storage_buf_binds_all_aliased,
                       __ATOMIC_ACQUIRE) ||
       __atomic_load_n(&mem->buf_va_binds_all_aliased, __ATOMIC_ACQUIRE) ||
       __atomic_load_n(&image->has_buf_va_alias, __ATOMIC_ACQUIRE) != 0) {
      buf_aliased = true;
   } else if (!rb_tree_is_empty(&mem->g17p_storage_buf_binds)) {
      uinterval_tree_foreach(struct hk_g17p_storage_buf_bind, bb, units,
                             &mem->g17p_storage_buf_binds, node) {
         if (bb->lo < hi && lo < bb->hi) {
            buf_aliased = true;
            break;
         }
      }
   }
   if (buf_aliased) {
      __atomic_store_n(&image->g17p_storage_has_buf_alias, 1u,
                       __ATOMIC_RELEASE);
      image_clear_uncomp_all(image);
   }

   if (mem->alias_import || mem->alias_fd ||
       mem->vk.export_handle_types != 0) {
      external_aliased = true;
      __atomic_store_n(&image->g17p_storage_has_va_alias, 1u,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&image->g17p_storage_has_external_alias, 1u,
                       __ATOMIC_RELEASE);
      image_clear_uncomp_all(image);
   }

   if (img_aliased || external_aliased)
      __atomic_add_fetch(&st->va_alias_gen, 1ull, __ATOMIC_RELEASE);

   const bool any_alias = img_aliased || buf_aliased || external_aliased;
   const bool can_uncompress =
      allow_uncompress_on_bind && image->g17p_storage_decomp &&
      image->plane_count == 1 && image->planes[0].layout.compressed &&
      (image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0 &&
      !(image->vk.create_flags &
        VK_IMAGE_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT);
   /* On HOST_VISIBLE memory an ALIAS_BIT target would otherwise have to drain
    * compressed tiles on every submit (and cannot trust cross-CB uncomp_mips
    * for LOAD_OP_LOAD), paying decompress cost without benefit; uncompress it
    * at bind time unless an identical-layout compressed sibling already lives
    * at this offset. */
   if (any_alias || (mem->host_visible && can_uncompress)) {
      if (can_uncompress && !has_identical_comp_storage) {
         hk_g17p_storage_uncompress_image_on_bind(image);
         if (buf_aliased)
            p_atomic_inc(&st->stats.uncomp_bind_buf_alias);
         else if (img_aliased)
            p_atomic_inc(&st->stats.uncomp_bind_img_alias);
         else if (external_aliased)
            p_atomic_inc(&st->stats.uncomp_bind_ext_alias);
         else if (mem->host_visible)
            p_atomic_inc(&st->stats.uncomp_bind_host_vis);
      } else if (any_alias) {
         pin_demote_locked(st, image);
         note_storage_view_locked(st, image, false);
      }
   }

   if (units_ok) {
      struct hk_g17p_storage_mem_bind *slot = NULL;
      bool already_recorded = false;
      for (unsigned s = 0; s < ARRAY_SIZE(image->g17p_storage_mem_binds); ++s) {
         struct hk_g17p_storage_mem_bind *cand = &image->g17p_storage_mem_binds[s];
         if (cand->mem == mem && cand->lo == lo && cand->hi == hi) {
            already_recorded = true;
            break;
         }
         if (!cand->mem && !slot)
            slot = cand;
      }
      if (!already_recorded) {
         assert(slot != NULL);
         if (slot) {
            slot->mem = mem;
            slot->image = image;
            slot->lo = lo;
            slot->hi = hi;
            slot->node.interval = units;
            uinterval_tree_insert(&mem->g17p_storage_mem_binds, &slot->node);
            p_atomic_inc(&mem->g17p_storage_mem_bind_count);
            p_atomic_inc(&image->g17p_storage_mem_bind_count);
         }
      }
   }
   simple_mtx_unlock(&st->lock);
}

void
hk_g17p_storage_note_image_bind(struct hk_device *dev,
                                struct hk_device_memory *mem,
                                struct hk_image *image, uint64_t lo,
                                uint64_t hi)
{
   hk_g17p_storage_note_image_bind_ex(dev, mem, image, lo, hi, false);
}

void
hk_g17p_storage_note_buffer_bind(struct hk_device *dev,
                                 struct hk_device_memory *mem,
                                 struct hk_buffer *buffer, uint64_t offset,
                                 uint64_t size)
{
   if (!dev || !mem || !buffer)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   /* A dedicated-buffer allocation can never legally bind a VkImage
    * (VUID-VkBindImageMemoryInfo-memory-01509), so it can never alias any
    * compressed storage image. Skip taking st->lock on bind and destroy. */
   if (mem->dedicated_buffer != VK_NULL_HANDLE)
      return;

   if (__atomic_load_n(&mem->g17p_storage_buf_binds_all_aliased,
                       __ATOMIC_ACQUIRE))
      return;

   const uint64_t lo = offset;
   const bool overflow = size == 0 || offset > UINT64_MAX - size;
   const uint64_t hi = overflow ? UINT64_MAX : offset + size;
   struct uinterval units;
   const bool units_ok =
      !overflow && !buffer->va && hk_g17p_storage_bind_units(lo, hi, &units);

   simple_mtx_lock(&st->lock);

   if (__atomic_load_n(&mem->g17p_storage_buf_binds_all_aliased,
                       __ATOMIC_RELAXED)) {
      simple_mtx_unlock(&st->lock);
      return;
   }

   if (!units_ok ||
       __atomic_load_n(&mem->g17p_storage_mem_binds_all_aliased,
                       __ATOMIC_ACQUIRE)) {
      __atomic_store_n(&mem->g17p_storage_buf_binds_all_aliased, true,
                       __ATOMIC_RELEASE);
      rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                      &mem->g17p_storage_mem_binds, node.node) {
         poison_image_buf_alias_locked(st, mem, b->image);
      }
   } else {
      uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                             &mem->g17p_storage_mem_binds, node) {
         if (b->lo < hi && lo < b->hi)
            poison_image_buf_alias_locked(st, mem, b->image);
      }
      struct hk_g17p_storage_buf_bind *slot = &buffer->g17p_storage_buf_bind;
      if (!slot->mem) {
         slot->mem = mem;
         slot->buffer = buffer;
         slot->lo = lo;
         slot->hi = hi;
         slot->node.interval = units;
         uinterval_tree_insert(&mem->g17p_storage_buf_binds, &slot->node);
         p_atomic_inc(&mem->g17p_storage_buf_bind_count);
         __atomic_store_n(&buffer->g17p_storage_buf_bind_tracked, 1u,
                          __ATOMIC_RELEASE);
      }
   }

   simple_mtx_unlock(&st->lock);
}

void
hk_g17p_storage_note_memory_sparse_alias(struct hk_device *dev,
                                         struct hk_device_memory *mem,
                                         bool is_buffer)
{
   if (!dev || !mem)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   simple_mtx_lock(&st->lock);
   __atomic_store_n(&mem->g17p_storage_mem_binds_all_aliased, true,
                    __ATOMIC_RELEASE);
   if (is_buffer) {
      __atomic_store_n(&mem->g17p_storage_buf_binds_all_aliased, true,
                       __ATOMIC_RELEASE);
   }
   rb_tree_foreach(struct hk_g17p_storage_mem_bind, b,
                   &mem->g17p_storage_mem_binds, node.node) {
      if (!b->image)
         continue;
      __atomic_store_n(&b->image->g17p_storage_has_va_alias, 1u,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&b->image->g17p_storage_has_external_alias, 1u,
                       __ATOMIC_RELEASE);
      if (is_buffer) {
         poison_image_buf_alias_locked(st, mem, b->image);
      } else {
         image_clear_uncomp_all(b->image);
         pin_demote_locked(st, b->image);
         note_storage_view_locked(st, b->image, false);
      }
   }
   __atomic_add_fetch(&st->va_alias_gen, 1ull, __ATOMIC_RELEASE);
   simple_mtx_unlock(&st->lock);
}

void
hk_g17p_storage_note_host_image_write(struct hk_device *dev,
                                      const struct hk_image *image)
{
   if (!dev || !image)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (!image->g17p_storage_decomp &&
       !__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE))
      return;

   simple_mtx_lock(&st->lock);
   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *pl = &image->planes[p];
      const uint64_t sz = pl->layout.size_B;
      if (!sz)
         continue;
      const uint64_t base = hk_image_base_address(image, p);
      const uint64_t va_hi =
         base && base <= UINT64_MAX - sz ? base + sz : (base ? UINT64_MAX : 0);
      const struct hk_g17p_storage_va_range vr = {
         .va_lo = base,
         .va_hi = va_hi,
         .keep_image = NULL,
         .mem = pl->mem,
         .bo_lo = pl->bo_offset_B,
         .bo_hi = pl->bo_offset_B <= UINT64_MAX - sz ? pl->bo_offset_B + sz
                                                     : UINT64_MAX,
         .only_if_aliased = false,
         .preserve_identical_uncomp = false,
      };
      const uint32_t ev = dev_evict_alias_va_ex(st, &vr);
      if (ev) {
         p_atomic_add(&st->stats.alias_evicts, ev);
         dev_sync_dirty_count(st);
         dev_sync_dormant_count(st);
      }
   }
   simple_mtx_unlock(&st->lock);
}

/* Maximum average compressed render tile load/store sweeps per decompress
 * below which adaptive demotion triggers. A multi-pass render target (e.g.
 * >= 2 LOAD+STORE passes = 4 sweeps per decompress, such as HDR scene color
 * targets with 5 full-res LS:LS passes and 1 post-process decompress) saves
 * far more memory bandwidth staying compressed than the single decompress
 * costs; single-pass UAV-hot ping-pong targets (1-2 sweeps/decompress) still
 * demote at demote_threshold. */
#define HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP 4u

/* A demoted image is compressed again once its passes make this many sweeps
 * for each decompress that would take, over at least so many decompresses.
 * The gap to the ratio above keeps a workload between them from alternating. */
#define HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP 6u
#define HK_G17P_STORAGE_PROMOTE_MIN_DECOMPS       8u

/* Both counts are halved when this many decompresses are reached, and the
 * sweeps are bounded, so that how an application used an image while it loaded
 * or showed a menu does not decide for the rest of the image's life. */
#define HK_G17P_STORAGE_DECOMP_WINDOW 16u
#define HK_G17P_STORAGE_MAX_SWEEPS                                             \
   (HK_G17P_STORAGE_DECOMP_WINDOW * 2 * HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP)

static void
update_demotion(struct hk_g17p_storage_dev_state *st, struct hk_image *image,
                uint32_t new_decomps, uint32_t new_sweeps)
{
   if (!st || !st->demote_threshold || !image || !image->g17p_storage_decomp)
      return;

   const uint32_t decomps = __atomic_add_fetch(
      &image->g17p_storage_decompress_count, new_decomps, __ATOMIC_RELAXED);
   const uint64_t sweeps = __atomic_add_fetch(
      &image->g17p_storage_render_sweeps, new_sweeps, __ATOMIC_RELAXED);

   const bool pinned =
      __atomic_load_n(&image->g17p_storage_demote_pinned, __ATOMIC_ACQUIRE) !=
         0 ||
      __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) !=
         0 ||
      __atomic_load_n(&image->g17p_storage_has_buf_alias, __ATOMIC_ACQUIRE) !=
         0;

   if (!__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_RELAXED)) {
      if ((pinned ||
           (new_decomps && decomps >= st->demote_threshold &&
            sweeps < (uint64_t)decomps *
                        HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP)) &&
          __atomic_exchange_n(&image->g17p_storage_demoted, 1u,
                              __ATOMIC_RELEASE) == 0u)
         p_atomic_inc(&st->stats.demoted);
   } else if (!pinned &&
              sweeps >=
                 (uint64_t)MAX2(decomps, HK_G17P_STORAGE_PROMOTE_MIN_DECOMPS) *
                    HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP) {
      if (__atomic_exchange_n(&image->g17p_storage_demoted, 0u,
                              __ATOMIC_RELEASE) == 1u)
         p_atomic_inc(&st->stats.promoted);
   }

   /* Subtract, so that a sweep another thread records meanwhile still counts. */
   uint64_t keep = MIN2(sweeps, HK_G17P_STORAGE_MAX_SWEEPS);
   if (decomps >= HK_G17P_STORAGE_DECOMP_WINDOW) {
      __atomic_sub_fetch(&image->g17p_storage_decompress_count,
                         decomps - decomps / 2, __ATOMIC_RELAXED);
      keep /= 2;
   }
   if (keep != sweeps)
      __atomic_sub_fetch(&image->g17p_storage_render_sweeps, sweeps - keep,
                         __ATOMIC_RELAXED);
}

static void
note_decompress_count(struct hk_g17p_storage_dev_state *st,
                      struct hk_image *image)
{
   update_demotion(st, image, 1, 0);
}

static struct hk_g17p_storage_use *
cmd_find_use(const struct hk_g17p_storage_cmd_state *st,
             const struct hk_image *image)
{
   util_dynarray_foreach(&st->uses, struct hk_g17p_storage_use, u) {
      if (u->image == image)
         return u;
   }
   return NULL;
}

static struct hk_g17p_storage_use *
cmd_get_use(struct hk_g17p_storage_cmd_state *st, struct hk_image *image)
{
   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (u)
      return u;
   util_dynarray_append_typed(&st->uses, struct hk_g17p_storage_use,
                              ((struct hk_g17p_storage_use){.image = image}));
   return util_dynarray_top_ptr(&st->uses, struct hk_g17p_storage_use);
}

/* The functions below follow a demoted image through a command buffer and
 * count the decompresses it would need if it were compressed. They keep one
 * state for the whole image and count too many where that is not exact: too few
 * would promote an image that its real decompresses then demote again. */
static void
cmd_note_uncompressed_render(struct hk_g17p_storage_cmd_state *st,
                             struct hk_image *image, uint32_t layer_count,
                             uint32_t sweeps, bool hidden)
{
   struct hk_g17p_storage_use *u = cmd_get_use(st, image);
   const bool whole =
      image->vk.mip_levels == 1 && layer_count >= image->vk.array_layers;

   u->sweeps += sweeps;
   u->rendered = true;
   u->clean = false;
   u->exposed = !hidden || (u->exposed && !whole);
   st->any_use_exposed |= u->exposed;
}

static void
cmd_note_use_decompress(struct hk_g17p_storage_use *u, bool whole)
{
   u->exposures++;
   u->rendered = false;
   u->exposed = false;
   u->clean = whole;
}

static void
cmd_note_storage_shader(struct hk_g17p_storage_cmd_state *st)
{
   st->uses_storage_shader = true;

   util_dynarray_foreach(&st->exposing, struct hk_g17p_storage_dirty_entry, e) {
      if (st->deferred_undef_trimmed.size != 0) {
         util_dynarray_foreach(&st->deferred_undef_trimmed,
                               struct hk_g17p_storage_dirty_entry, tr) {
            if (!entry_overlaps(tr, e))
               continue;
            struct hk_g17p_storage_dirty_entry inter = *tr;
            const uint32_t mip0 = MAX2(tr->base_mip, e->base_mip);
            const uint32_t mip1 =
               MIN2(tr->base_mip + tr->mip_count, e->base_mip + e->mip_count);
            const uint32_t layer0 = MAX2(tr->base_layer, e->base_layer);
            const uint32_t layer1 = MIN2(tr->base_layer + tr->layer_count,
                                         e->base_layer + e->layer_count);
            inter.base_mip = (uint16_t)mip0;
            inter.mip_count = (uint16_t)(mip1 - mip0);
            inter.base_layer = (uint16_t)layer0;
            inter.layer_count = (uint16_t)(layer1 - layer0);
            inter.reset_only = true;
            inter.layout_hidden = false;
            inter.dirty_in_cb = false;
            dynarray_add_entry(&st->uncomp_writes, &inter);
         }
         dynarray_remove_range(&st->deferred_undef_trimmed, e, false);
      }
      dynarray_add_entry(&st->exposed, e);
   }
   util_dynarray_clear(&st->exposing);

   if (likely(!st->any_use_exposed))
      return;

   util_dynarray_foreach(&st->uses, struct hk_g17p_storage_use, u) {
      if (u->exposed)
         cmd_note_use_decompress(u, u->image->vk.mip_levels == 1 &&
                                       u->image->vk.array_layers == 1);
   }
   st->any_use_exposed = false;
}

static void
note_decompress_with_state(struct hk_g17p_storage_dev_state *st,
                           struct hk_image *image, uint32_t base_mip,
                           uint32_t mip_count, uint32_t base_layer,
                           uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return;

   image_set_uncomp_mips(image, base_mip, mip_count, base_layer, layer_count);
   note_decompress_count(st, image);
}

void
hk_g17p_storage_note_decompress(struct hk_device *dev, struct hk_image *image,
                                uint32_t base_mip, uint32_t mip_count,
                                uint32_t base_layer, uint32_t layer_count)
{
   note_decompress_with_state(dev ? &dev->g17p_storage_decomp : NULL, image,
                              base_mip, mip_count, base_layer, layer_count);
}

static bool
should_write_uncompressed(const struct hk_cmd_buffer *cmd,
                          struct hk_image *image, uint32_t base_mip,
                          uint32_t mip_count, uint32_t base_layer,
                          uint32_t layer_count, bool *clean)
{
   if (!image || !image->g17p_storage_decomp)
      return false;
   if (__atomic_load_n(&image->g17p_storage_has_external_alias,
                       __ATOMIC_ACQUIRE))
      return false;
   /* A submit can promote the image while this CB is recorded. Passes that
    * continue or merge with one that already wrote it uncompressed need the
    * same choice, so it holds for the rest of the CB. */
   if (!__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE)) {
      const struct hk_g17p_storage_use *u =
         cmd ? cmd_find_use(&cmd->g17p_storage, image) : NULL;
      if (!u || !u->sweeps)
         return false;
   }
   /* Never switch to uncompressed mid-CB over this CB's own dirty compressed
    * writes. */
   if (cmd && cmd_dirty_overlaps(&cmd->g17p_storage, image, base_mip, mip_count,
                                 base_layer, layer_count))
      return false;

   const bool cmd_clean =
      cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                          mip_count, base_layer, layer_count);
   if (!cmd_clean &&
       ((cmd && cmd_clean_before_storage_overlaps(&cmd->g17p_storage, image,
                                                  base_mip, mip_count,
                                                  base_layer, layer_count)) ||
        (cmd && cmd_alias_write_overlaps(&cmd->g17p_storage, image)) ||
        !image_range_meta_uncomp_safe(image, base_mip, mip_count, base_layer,
                                      layer_count)))
      return false;

   *clean = cmd_clean;
   return true;
}

bool
hk_g17p_storage_will_write_uncompressed(const struct hk_cmd_buffer *cmd,
                                        struct hk_image *image,
                                        uint32_t base_mip, uint32_t mip_count,
                                        uint32_t base_layer,
                                        uint32_t layer_count)
{
   bool clean;
   return should_write_uncompressed(cmd, image, base_mip, mip_count,
                                    base_layer, layer_count, &clean);
}

bool
hk_g17p_storage_should_write_uncompressed(struct hk_cmd_buffer *cmd,
                                          struct hk_image *image,
                                          uint32_t base_mip, uint32_t mip_count,
                                          uint32_t base_layer,
                                          uint32_t layer_count)
{
   bool cmd_clean;
   if (!should_write_uncompressed(cmd, image, base_mip, mip_count, base_layer,
                                  layer_count, &cmd_clean))
      return false;

   /* If this CB did not itself decompress/reset this range earlier, record an
    * uncompressed-write guard so submit-time prep flushes any prior compressed
    * write (e.g. from a pre-demotion or SIMULTANEOUS_USE CB submitted right
    * before this CB) before uncompressed tiles overwrite compressed metadata. */
   if (cmd && !cmd_clean) {
      struct hk_g17p_storage_dirty_entry entry;
      if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                           &entry)) {
         entry.reset_only =
            __atomic_load_n(&image->g17p_storage_has_va_alias,
                            __ATOMIC_ACQUIRE) == 0 &&
            !(image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT);
         dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
      }
   }
   return true;
}

static struct hk_image *
find_identical_live_sibling_locked(struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp ||
       !__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE))
      return NULL;
   struct hk_g17p_storage_mem_bind *slot = &image->g17p_storage_mem_binds[0];
   if (!slot->mem || slot->lo >= slot->hi)
      return NULL;
   struct uinterval units;
   if (!hk_g17p_storage_bind_units(slot->lo, slot->hi, &units))
      return NULL;
   uinterval_tree_foreach(struct hk_g17p_storage_mem_bind, b, units,
                          &slot->mem->g17p_storage_mem_binds, node) {
      if (!b->image || b->image == image)
         continue;
      if (!(b->lo < slot->hi && slot->lo < b->hi))
         continue;
      if (b->image->g17p_storage_decomp &&
          b->image->planes[0].layout.compressed &&
          hk_g17p_storage_ail_layouts_identical(image, b->image))
         return b->image;
   }
   return NULL;
}

void
hk_g17p_storage_dev_forget_image(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image)
      return;

   const bool has_mem_binds =
      p_atomic_read(&image->g17p_storage_mem_bind_count) != 0;
   if (!image->g17p_storage_decomp && !has_mem_binds)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (!has_mem_binds &&
       p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0 &&
       !p_atomic_read(&image->g17p_storage_dev_dirty) &&
       !__atomic_load_n(&image->g17p_storage_ever_compressed,
                        __ATOMIC_ACQUIRE))
      return;

   simple_mtx_lock(&st->lock);
   bool check_inflight = false;
   if (image->g17p_storage_decomp) {
      struct hk_image *sib = (st->dirty.size != 0 || st->dormant.size != 0)
                                ? find_identical_live_sibling_locked(image)
                                : NULL;
      bool transferred_dirty = false;
      if (st->dirty.size != 0) {
         struct util_dynarray moved = UTIL_DYNARRAY_INIT;
         struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
         const size_t count =
            util_dynarray_num_elements(&st->dirty,
                                       struct hk_g17p_storage_dirty_entry);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (items[i].image == image) {
               if (sib) {
                  struct hk_g17p_storage_dirty_entry m = items[i];
                  m.image = sib;
                  util_dynarray_append_typed(
                     &moved, struct hk_g17p_storage_dirty_entry, m);
                  image_clear_uncomp_mips(sib, m.base_mip, m.mip_count,
                                          m.base_layer, m.layer_count);
                  transferred_dirty = true;
               }
            } else {
               if (out != i)
                  items[out] = items[i];
               out++;
            }
         }
         st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
         util_dynarray_foreach(&moved, struct hk_g17p_storage_dirty_entry, m)
            dynarray_add_entry(&st->dirty, m);
         util_dynarray_fini(&moved);
         if (transferred_dirty)
            p_atomic_set(&sib->g17p_storage_dev_dirty, 1);
         dev_sync_dirty_count(st);
      }
      if (st->dormant.size != 0) {
         struct util_dynarray moved = UTIL_DYNARRAY_INIT;
         struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
         const size_t count =
            util_dynarray_num_elements(&st->dormant,
                                       struct hk_g17p_storage_dirty_entry);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (items[i].image == image) {
               if (sib) {
                  struct hk_g17p_storage_dirty_entry m = items[i];
                  m.image = sib;
                  util_dynarray_append_typed(
                     &moved, struct hk_g17p_storage_dirty_entry, m);
                  __atomic_store_n(&sib->g17p_storage_ever_compressed, 1u,
                                   __ATOMIC_RELEASE);
                  image_clear_uncomp_mips(sib, m.base_mip, m.mip_count,
                                          m.base_layer, m.layer_count);
               }
            } else {
               if (out != i)
                  items[out] = items[i];
               out++;
            }
         }
         st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
         util_dynarray_foreach(&moved, struct hk_g17p_storage_dirty_entry, m)
            dynarray_add_entry(&st->dormant, m);
         util_dynarray_fini(&moved);
         dev_sync_dormant_count(st);
      }
      if (transferred_dirty && sib)
         note_storage_view_locked(st, sib, false);
      p_atomic_set(&image->g17p_storage_dev_dirty, 0);
      __atomic_store_n(&image->g17p_storage_ever_compressed, 0u,
                       __ATOMIC_RELEASE);
      util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight,
                            inf) {
         if (inf->image == image)
            inf->forgotten = true;
      }
      check_inflight = st->inflight.size != 0;
   }
   if (p_atomic_read(&image->g17p_storage_mem_bind_count) != 0) {
      for (unsigned s = 0; s < ARRAY_SIZE(image->g17p_storage_mem_binds); ++s) {
         struct hk_g17p_storage_mem_bind *slot =
            &image->g17p_storage_mem_binds[s];
         if (slot->mem) {
            uinterval_tree_remove(&slot->mem->g17p_storage_mem_binds,
                                  &slot->node);
            assert(p_atomic_read(&slot->mem->g17p_storage_mem_bind_count) > 0);
            p_atomic_dec(&slot->mem->g17p_storage_mem_bind_count);
            slot->mem = NULL;
            slot->image = NULL;
         }
      }
      p_atomic_set(&image->g17p_storage_mem_bind_count, 0);
   }
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, image, NULL);
}

void
hk_g17p_storage_dev_forget_buffer(struct hk_device *dev,
                                  struct hk_buffer *buffer)
{
   if (!dev || !buffer ||
       !__atomic_load_n(&buffer->g17p_storage_buf_bind_tracked,
                        __ATOMIC_ACQUIRE))
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   simple_mtx_lock(&st->lock);
   struct hk_g17p_storage_buf_bind *slot = &buffer->g17p_storage_buf_bind;
   if (slot->mem) {
      uinterval_tree_remove(&slot->mem->g17p_storage_buf_binds, &slot->node);
      assert(p_atomic_read(&slot->mem->g17p_storage_buf_bind_count) > 0);
      p_atomic_dec(&slot->mem->g17p_storage_buf_bind_count);
      slot->mem = NULL;
      slot->buffer = NULL;
   }
   __atomic_store_n(&buffer->g17p_storage_buf_bind_tracked, 0u,
                    __ATOMIC_RELEASE);
   simple_mtx_unlock(&st->lock);
}

void
hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (p_atomic_read(&mem->g17p_storage_mem_bind_count) == 0 &&
       p_atomic_read(&mem->g17p_storage_buf_bind_count) == 0 &&
       !__atomic_load_n(&mem->g17p_storage_buf_binds_all_aliased,
                        __ATOMIC_ACQUIRE) &&
       p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->dormant_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0)
      return;

   simple_mtx_lock(&st->lock);
   if (st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            p_atomic_set(&img->g17p_storage_dev_dirty, 0);
            continue;
         }
         if (out != i)
            items[out] = items[i];
         out++;
      }
      st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dirty_count(st);
   }
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            __atomic_store_n(&img->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
            continue;
         }
         if (out != i)
            items[out] = items[i];
         out++;
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dormant_count(st);
   }
   while (!rb_tree_is_empty(&mem->g17p_storage_mem_binds)) {
      struct hk_g17p_storage_mem_bind *b = rb_node_data(
         struct hk_g17p_storage_mem_bind, mem->g17p_storage_mem_binds.root,
         node.node);
      uinterval_tree_remove(&mem->g17p_storage_mem_binds, &b->node);
      struct hk_image *image = b->image;
      b->mem = NULL;
      b->image = NULL;
      if (image) {
         assert(p_atomic_read(&image->g17p_storage_mem_bind_count) > 0);
         p_atomic_dec(&image->g17p_storage_mem_bind_count);
      }
   }
   p_atomic_set(&mem->g17p_storage_mem_bind_count, 0);
   __atomic_store_n(&mem->g17p_storage_mem_binds_all_aliased, false,
                    __ATOMIC_RELEASE);
   while (!rb_tree_is_empty(&mem->g17p_storage_buf_binds)) {
      struct hk_g17p_storage_buf_bind *b = rb_node_data(
         struct hk_g17p_storage_buf_bind, mem->g17p_storage_buf_binds.root,
         node.node);
      uinterval_tree_remove(&mem->g17p_storage_buf_binds, &b->node);
      struct hk_buffer *buf = b->buffer;
      b->mem = NULL;
      b->buffer = NULL;
      if (buf) {
         __atomic_store_n(&buf->g17p_storage_buf_bind_tracked, 0u,
                          __ATOMIC_RELEASE);
      }
   }
   p_atomic_set(&mem->g17p_storage_buf_bind_count, 0);
   __atomic_store_n(&mem->g17p_storage_buf_binds_all_aliased, false,
                    __ATOMIC_RELEASE);
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->mem == mem)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, NULL, mem);
}

void
hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st)
{
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant_dirty = UTIL_DYNARRAY_INIT;
   st->dormant_intra_cb = UTIL_DYNARRAY_INIT;
   st->uncomp_writes = UTIL_DYNARRAY_INIT;
   st->decompresses = UTIL_DYNARRAY_INIT;
   st->clean = UTIL_DYNARRAY_INIT;
   st->clean_before_storage = UTIL_DYNARRAY_INIT;
   st->discard_before_storage = UTIL_DYNARRAY_INIT;
   st->discard_trimmed_before_storage = UTIL_DYNARRAY_INIT;
   st->deferred_undef_trimmed = UTIL_DYNARRAY_INIT;
   st->clean_after = UTIL_DYNARRAY_INIT;
   st->exposing = UTIL_DYNARRAY_INIT;
   st->exposed = UTIL_DYNARRAY_INIT;
   st->uses = UTIL_DYNARRAY_INIT;
   st->evict_vas_before_storage = UTIL_DYNARRAY_INIT;
   st->evict_vas_after = UTIL_DYNARRAY_INIT;
   st->barrier_ops = UTIL_DYNARRAY_INIT;
   st->evict_va_hash = NULL;
   st->evict_va_hash_cap = 0;
   st->evict_va_before_hash = NULL;
   st->evict_va_before_hash_cap = 0;
   st->dormant_open_cs = NULL;
   st->alias_write_gen = 0;
   st->checked_view_gen = 0;
   st->alias_write_gen_valid = false;
   st->has_active_alias_write = false;
   st->has_active_before_alias_write = false;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
}

void
hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_clear(&st->dirty);
   util_dynarray_clear(&st->dormant_dirty);
   util_dynarray_clear(&st->dormant_intra_cb);
   util_dynarray_clear(&st->uncomp_writes);
   util_dynarray_clear(&st->decompresses);
   util_dynarray_clear(&st->clean);
   util_dynarray_clear(&st->clean_before_storage);
   util_dynarray_clear(&st->discard_before_storage);
   util_dynarray_clear(&st->discard_trimmed_before_storage);
   util_dynarray_clear(&st->deferred_undef_trimmed);
   util_dynarray_clear(&st->clean_after);
   util_dynarray_clear(&st->exposing);
   util_dynarray_clear(&st->exposed);
   util_dynarray_clear(&st->uses);
   util_dynarray_clear(&st->evict_vas_before_storage);
   util_dynarray_clear(&st->evict_vas_after);
   util_dynarray_clear(&st->barrier_ops);
   if (st->evict_va_hash) {
      if (st->evict_va_hash_cap > 256) {
         free(st->evict_va_hash);
         st->evict_va_hash = NULL;
         st->evict_va_hash_cap = 0;
      } else {
         memset(st->evict_va_hash, 0,
                st->evict_va_hash_cap * sizeof(uint32_t));
      }
   }
   if (st->evict_va_before_hash) {
      if (st->evict_va_before_hash_cap > 256) {
         free(st->evict_va_before_hash);
         st->evict_va_before_hash = NULL;
         st->evict_va_before_hash_cap = 0;
      } else {
         memset(st->evict_va_before_hash, 0,
                st->evict_va_before_hash_cap * sizeof(uint32_t));
      }
   }
   st->dormant_open_cs = NULL;
   st->alias_write_gen = 0;
   st->checked_view_gen = 0;
   st->alias_write_gen_valid = false;
   st->has_active_alias_write = false;
   st->has_active_before_alias_write = false;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
}

void
hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant_dirty);
   util_dynarray_fini(&st->dormant_intra_cb);
   util_dynarray_fini(&st->uncomp_writes);
   util_dynarray_fini(&st->decompresses);
   util_dynarray_fini(&st->clean);
   util_dynarray_fini(&st->clean_before_storage);
   util_dynarray_fini(&st->discard_before_storage);
   util_dynarray_fini(&st->discard_trimmed_before_storage);
   util_dynarray_fini(&st->deferred_undef_trimmed);
   util_dynarray_fini(&st->clean_after);
   util_dynarray_fini(&st->exposing);
   util_dynarray_fini(&st->exposed);
   util_dynarray_fini(&st->uses);
   util_dynarray_fini(&st->evict_vas_before_storage);
   util_dynarray_fini(&st->evict_vas_after);
   util_dynarray_fini(&st->barrier_ops);
   free(st->evict_va_hash);
   st->evict_va_hash = NULL;
   st->evict_va_hash_cap = 0;
   free(st->evict_va_before_hash);
   st->evict_va_before_hash = NULL;
   st->evict_va_before_hash_cap = 0;
   st->dormant_open_cs = NULL;
   st->alias_write_gen = 0;
   st->checked_view_gen = 0;
   st->alias_write_gen_valid = false;
   st->has_active_alias_write = false;
   st->has_active_before_alias_write = false;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
}

static bool
make_dirty_entry(struct hk_image *image, uint32_t base_mip, uint32_t mip_count,
                 uint32_t base_layer, uint32_t layer_count,
                 struct hk_g17p_storage_dirty_entry *out)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   if (base_mip >= image->vk.mip_levels || base_layer >= image->vk.array_layers)
      return false;

   if (mip_count == VK_REMAINING_MIP_LEVELS ||
       mip_count > image->vk.mip_levels - base_mip)
      mip_count = image->vk.mip_levels - base_mip;
   if (layer_count == VK_REMAINING_ARRAY_LAYERS ||
       layer_count > image->vk.array_layers - base_layer)
      layer_count = image->vk.array_layers - base_layer;

   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return false;

   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);
   if (va_lo >= va_hi) {
      va_lo = 0;
      va_hi = 0;
   }

   *out = (struct hk_g17p_storage_dirty_entry){
      .image = image,
      .producer_queue = NULL,
      .producer_point = 0,
      .producer_submit_id = 0,
      .va_lo = va_lo,
      .va_hi = va_hi,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
      .reset_only = false,
   };
   return true;
}

static void
cmd_promote_dormant_if_needed(struct hk_cmd_buffer *cmd)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (st->dormant_dirty.size == 0)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   uint32_t cur_gen = 0;
   if (dev) {
      cur_gen = __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                __ATOMIC_ACQUIRE);
      if (cur_gen == st->checked_view_gen)
         return;
   }

   struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dormant_dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].image &&
          __atomic_load_n(&items[i].image->g17p_storage_view_created,
                          __ATOMIC_ACQUIRE) != 0) {
         dynarray_add_entry(&st->dirty, &items[i]);
      } else {
         items[out++] = items[i];
      }
   }
   st->dormant_dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   if (dev)
      st->checked_view_gen = cur_gen;
}

bool
hk_g17p_storage_cmd_needs_flush(const struct hk_g17p_storage_cmd_state *st)
{
   if (st->any_use_exposed || st->exposing.size != 0)
      return true;
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (!entry_is_hidden(e))
         return true;
   }
   return false;
}

bool
hk_g17p_storage_cmd_has_pending_dirty(struct hk_cmd_buffer *cmd)
{
   if (hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage))
      return true;
   if (unlikely(cmd->g17p_storage.dormant_dirty.size != 0)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (unlikely(__atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                   __ATOMIC_ACQUIRE) !=
                   cmd->g17p_storage.checked_view_gen)) {
         cmd_promote_dormant_if_needed(cmd);
         return hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage);
      }
   }
   return false;
}

static void
cmd_mark_dirty(struct hk_cmd_buffer *cmd, struct hk_image *image,
               uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
               uint32_t layer_count, bool layout_hidden)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;

   /* Read storage_view_gen BEFORE storage_view_created: note_storage_view()
    * writes storage_view_created=1 before incrementing storage_view_gen, so
    * observing view_created==0 guarantees checked_view_gen lags any concurrent
    * or future view creation. */
   const uint32_t gen =
      dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                            __ATOMIC_ACQUIRE)
          : 0;
   const bool has_va_alias =
      __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) != 0;
   const bool has_view =
      has_va_alias ||
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE) != 0;

   dynarray_remove_range(&st->clean, &entry, true);
   dynarray_remove_range(&st->clean_after, &entry, true);
   dynarray_remove_range(&st->deferred_undef_trimmed, &entry, false);
   if (has_va_alias && entry.va_lo < entry.va_hi) {
      dynarray_evict_alias_va(&st->clean, entry.va_lo, entry.va_hi, image);
      dynarray_evict_alias_va(&st->clean_after, entry.va_lo, entry.va_hi,
                              image);
   }
   hk_g17p_storage_cmd_note_alias_write_ex(cmd, image, true, true);
   if (has_view) {
      /* Exact subtraction preserves sibling mips/layers (e.g. an earlier
       * dormant UNDEFINED reset on mips 0..1 when mip 0 is rendered). Promote
       * any remaining dormant_dirty ranges for this now-active image. */
      dynarray_remove_range(&st->dormant_dirty, &entry, false);
      if (st->dormant_dirty.size != 0) {
         struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
         const size_t count = util_dynarray_num_elements(
            &st->dormant_dirty, struct hk_g17p_storage_dirty_entry);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (items[i].image == image)
               dynarray_add_entry(&st->dirty, &items[i]);
            else
               items[out++] = items[i];
         }
         st->dormant_dirty.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
      }
      if (st->dormant_dirty.size == 0) {
         st->dormant_untracked = false;
         st->dormant_open_cs = NULL;
      }
      entry.layout_hidden = layout_hidden;
      dynarray_set_layout_hidden(&st->dirty, &entry, layout_hidden);
      dynarray_add_entry(&st->dirty, &entry);
   } else {
      if (st->dormant_dirty.size == 0)
         st->checked_view_gen = gen;
      entry.covered_by_intra_cb = false;
      dynarray_add_entry(&st->dormant_dirty, &entry);
      st->dormant_untracked = true;
      if (cmd->current_cs.cs)
         st->dormant_open_cs = cmd->current_cs.cs;
      if (dev)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.zero_overhead_renders);
   }
}

void
hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   cmd_mark_dirty(cmd, image, base_mip, mip_count, base_layer, layer_count,
                  false);
}

static bool
cmd_range_is_exposed(const struct hk_g17p_storage_cmd_state *st,
                     const struct hk_image *image, uint32_t base_mip,
                     uint32_t mip_count, uint32_t base_layer,
                     uint32_t layer_count)
{
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->layout_hidden && entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->exposing, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->exposed, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   return false;
}

void
hk_g17p_storage_cmd_mark_dirty_ex(struct hk_cmd_buffer *cmd,
                                  struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count,
                                  bool layout_hidden)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!cmd || !make_dirty_entry(image, base_mip, mip_count, base_layer,
                                 layer_count, &entry))
      return;

   const bool hidden =
      layout_hidden && !cmd->in_meta &&
      !cmd_range_is_exposed(&cmd->g17p_storage, image, entry.base_mip,
                            entry.mip_count, entry.base_layer,
                            entry.layer_count);
   cmd_mark_dirty(cmd, image, entry.base_mip, entry.mip_count,
                  entry.base_layer, entry.layer_count, hidden);
}

void
hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                  const struct hk_rendering_state *render,
                                  bool mid_pass_split)
{
   if (!cmd || !render)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   const bool suspending_pass =
      (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const uint32_t pass_layers =
      render->view_mask ? util_last_bit(render->view_mask) : render->layer_count;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      if (att->iview && att->iview->vk.image &&
          (mid_pass_split || att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           suspending_pass)) {
         struct hk_image *img =
            container_of(att->iview->vk.image, struct hk_image, vk);
         const bool spilled = render->tilebuffer.spilled[i];
         const uint32_t layers =
            MIN2(pass_layers, att->iview->vk.layer_count);
         if (img->g17p_storage_decomp && spilled) {
            /* Spilled color attachments always store uncompressed via eMRT
             * after pre-gfx decompression of the full subresource. Mark the
             * written subresource clean so any identical dirty sibling is
             * subtracted on this subresource and updated in uncomp_mips
             * without disturbing disjoint dirty mips, while non-identical
             * aliases are evicted. */
            hk_g17p_storage_cmd_note_alias_write_ex(cmd, img, true, true);
            hk_g17p_storage_cmd_mark_clean(cmd, img,
                                           att->iview->vk.base_mip_level, 1,
                                           att->iview->vk.base_array_layer,
                                           layers);
         } else {
            const bool comp_storage =
               img->g17p_storage_decomp && img->planes[0].layout.compressed;
            hk_g17p_storage_cmd_note_alias_write_ex(cmd, img, comp_storage,
                                                    comp_storage);
         }
         if (img->g17p_storage_decomp && !spilled) {
            const uint32_t sweep_weight =
               mid_pass_split                               ? 0u
               : att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ? 2u
                                                            : 1u;
            const bool active =
               (render->active_color_mask & BITFIELD_BIT(i)) != 0;
            /* The driver's own passes need not name the layout the
             * application has the image in. An inactive attachment carried
             * over from an earlier half of a merged pass may already have been
             * moved to a storage-capable layout by a barrier since that half
             * ended, so do not re-hide it. */
            const bool hidden =
               !cmd->in_meta && layout_hides_storage(att->layout) &&
               (active ||
                !cmd_range_is_exposed(&cmd->g17p_storage, img,
                                      att->iview->vk.base_mip_level, 1,
                                      att->iview->vk.base_array_layer, layers));
            if (att->g17p_uncompressed_eot) {
               cmd_note_uncompressed_render(&cmd->g17p_storage, img, layers,
                                            sweep_weight, hidden);
            } else {
               if (__atomic_load_n(&img->g17p_storage_view_created,
                                   __ATOMIC_RELAXED) != 0) {
                  __atomic_add_fetch(&img->g17p_storage_render_sweeps,
                                     (uint64_t)sweep_weight, __ATOMIC_RELAXED);
               }
               cmd_mark_dirty(cmd, img, att->iview->vk.base_mip_level, 1,
                              att->iview->vk.base_array_layer, layers, hidden);
            }
         }
      }
      if (!mid_pass_split && att->resolve_mode != VK_RESOLVE_MODE_NONE &&
          att->resolve_iview && att->resolve_iview->vk.image) {
         struct hk_image *res_img =
            container_of(att->resolve_iview->vk.image, struct hk_image, vk);
         const bool direct_res =
            render->g17p_direct_color_resolve ||
            (render->agx2_resolve_mask & BITFIELD_BIT(i));
         const bool res_comp_storage =
            res_img->g17p_storage_decomp &&
            res_img->planes[0].layout.compressed;
         hk_g17p_storage_cmd_note_alias_write_ex(
            cmd, res_img, res_comp_storage,
            res_comp_storage && direct_res);
         if (res_img->g17p_storage_decomp && direct_res) {
            const uint32_t layers =
               MIN2(pass_layers, att->resolve_iview->vk.layer_count);
            if (att->g17p_uncompressed_resolve_eot) {
               cmd_note_uncompressed_render(&cmd->g17p_storage, res_img, layers,
                                            1, false);
            } else {
               if (__atomic_load_n(&res_img->g17p_storage_view_created,
                                   __ATOMIC_RELAXED) != 0) {
                  __atomic_add_fetch(&res_img->g17p_storage_render_sweeps, 1u,
                                     __ATOMIC_RELAXED);
               }
               hk_g17p_storage_cmd_mark_dirty(
                  cmd, res_img, att->resolve_iview->vk.base_mip_level, 1,
                  att->resolve_iview->vk.base_array_layer, layers);
            }
         }
      }
   }

   if (render->depth_att.iview && render->depth_att.iview->vk.image &&
       (mid_pass_split ||
        render->depth_att.store_op == VK_ATTACHMENT_STORE_OP_STORE ||
        suspending_pass)) {
      struct hk_image *dimg =
         container_of(render->depth_att.iview->vk.image, struct hk_image, vk);
      hk_g17p_storage_cmd_note_alias_write_ex(cmd, dimg, false, false);
   }
   if (!mid_pass_split && render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
       render->depth_att.resolve_iview &&
       render->depth_att.resolve_iview->vk.image) {
      struct hk_image *drimg = container_of(
         render->depth_att.resolve_iview->vk.image, struct hk_image, vk);
      hk_g17p_storage_cmd_note_alias_write_ex(cmd, drimg, false, false);
   }
   if (render->stencil_att.iview && render->stencil_att.iview->vk.image &&
       (mid_pass_split ||
        render->stencil_att.store_op == VK_ATTACHMENT_STORE_OP_STORE ||
        suspending_pass)) {
      struct hk_image *simg =
         container_of(render->stencil_att.iview->vk.image, struct hk_image, vk);
      hk_g17p_storage_cmd_note_alias_write_ex(cmd, simg, false, false);
   }
   if (!mid_pass_split &&
       render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
       render->stencil_att.resolve_iview &&
       render->stencil_att.resolve_iview->vk.image) {
      struct hk_image *srimg = container_of(
         render->stencil_att.resolve_iview->vk.image, struct hk_image, vk);
      hk_g17p_storage_cmd_note_alias_write_ex(cmd, srimg, false, false);
   }
}

static bool entry_overlaps_or_va_alias_any(
   const struct hk_g17p_storage_dirty_entry *e,
   const struct util_dynarray *ranges);

void
hk_g17p_storage_cmd_mark_clean(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_subtract_storage_range(&st->dirty, &entry, NULL);
   dynarray_subtract_storage_range(&st->exposing, &entry, NULL);
   dynarray_subtract_storage_range(&st->dormant_dirty, &entry, NULL);
   dynarray_remove_range(&st->deferred_undef_trimmed, &entry, false);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_add_entry(&st->clean, &entry);
   dynarray_add_entry(&st->clean_after, &entry);
   if (!st->uses_storage_shader &&
       !entry_overlaps_or_va_alias_any(&entry, &st->uncomp_writes))
      dynarray_add_entry(&st->clean_before_storage, &entry);
}

bool
hk_g17p_storage_cmd_is_clean(const struct hk_g17p_storage_cmd_state *st,
                             const struct hk_image *image,
                             uint32_t base_mip, uint32_t mip_count,
                             uint32_t base_layer, uint32_t layer_count)
{
   if (!st || !image || !mip_count || !layer_count)
      return false;

   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };

   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_storage_overlaps(e, &query))
         return false;
   }

   util_dynarray_foreach(&st->clean, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_covers(e, &query))
         return true;
   }

   return false;
}

static bool
va_range_overlaps_any_entry(const struct util_dynarray *ranges, uint64_t va_lo,
                            uint64_t va_hi)
{
   if (va_lo >= va_hi || ranges->size == 0)
      return false;
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (r->va_lo < r->va_hi && r->va_lo < va_hi && va_lo < r->va_hi)
         return true;
   }
   return false;
}

void
hk_g17p_storage_cmd_evict_alias_va(struct hk_cmd_buffer *cmd,
                                   uint64_t va_lo, uint64_t va_hi,
                                   const struct hk_image *keep_image)
{
   if (!cmd || va_lo >= va_hi)
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   const uint32_t evicted =
      dynarray_evict_alias_va(&st->dirty, va_lo, va_hi, keep_image) +
      dynarray_evict_alias_va(&st->dormant_dirty, va_lo, va_hi, keep_image);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_evict_alias_va(&st->clean, va_lo, va_hi, keep_image);
   dynarray_evict_alias_va(&st->clean_after, va_lo, va_hi, keep_image);
   dynarray_evict_alias_va(&st->deferred_undef_trimmed, va_lo, va_hi,
                           keep_image);

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (evicted && dev)
      p_atomic_add(&dev->g17p_storage_decomp.stats.alias_evicts, evicted);

   cmd_add_evict_va_after(st, dev ? &dev->g17p_storage_decomp : NULL, va_lo,
                          va_hi, keep_image, NULL, 0, 0, false, false, false, 0,
                          0, 0, 0, true);
   if (!st->uses_storage_shader &&
       !va_range_overlaps_any_entry(&st->uncomp_writes, va_lo, va_hi))
      cmd_add_evict_va_before(st, dev ? &dev->g17p_storage_decomp : NULL, va_lo,
                              va_hi, keep_image, NULL, 0, 0, false, false,
                              false, 0, 0, 0, 0, true);
}

void
hk_g17p_storage_cmd_note_alias_write_ex(struct hk_cmd_buffer *cmd,
                                        const struct hk_image *image,
                                        bool preserve_identical_dirty,
                                        bool preserve_identical_uncomp)
{
   if (!cmd || !image)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   struct hk_g17p_storage_dev_state *dev_st =
      dev ? &dev->g17p_storage_decomp : NULL;
   if (dev_st && !dev_st->enabled)
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;

   /* Snapshot va_alias_gen with acquire BEFORE reading has_va_alias so any
    * bind that advances va_alias_gen after this point forces submit-time scan,
    * while any bind already reflected in va_alias_gen is visible below. */
   if (!st->alias_write_gen_valid && dev_st) {
      st->alias_write_gen =
         __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE);
      st->alias_write_gen_valid = true;
   }
   const bool aliased_now =
      __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) != 0;
   const bool identical_comp_storage =
      image->g17p_storage_decomp && image->planes[0].layout.compressed;
   preserve_identical_dirty =
      preserve_identical_dirty && identical_comp_storage;
   preserve_identical_uncomp =
      preserve_identical_uncomp && identical_comp_storage;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *pl = &image->planes[p];
      const uint64_t sz = pl->layout.size_B;
      if (!sz)
         continue;
      const uint64_t base = hk_image_base_address(image, p);
      const uint64_t va_hi =
         base && base <= UINT64_MAX - sz ? base + sz : (base ? UINT64_MAX : 0);
      struct hk_device_memory *mem = pl->mem;
      const uint64_t bo_lo = pl->bo_offset_B;
      const uint64_t bo_hi =
         mem ? (bo_lo <= UINT64_MAX - sz ? bo_lo + sz : UINT64_MAX) : 0;
      if (!base && !mem)
         continue;

      if (aliased_now) {
         const uint32_t evicted =
            dynarray_evict_alias_va_ex(&st->dirty, base, va_hi, image, mem,
                                       bo_lo, bo_hi,
                                       preserve_identical_dirty) +
            dynarray_evict_alias_va_ex(&st->dormant_dirty, base, va_hi, image,
                                       mem, bo_lo, bo_hi,
                                       preserve_identical_dirty);
         if (st->dormant_dirty.size == 0) {
            st->dormant_untracked = false;
            st->dormant_open_cs = NULL;
         }
         dynarray_evict_alias_va_ex(&st->clean, base, va_hi, image, mem, bo_lo,
                                    bo_hi, preserve_identical_uncomp);
         dynarray_evict_alias_va_ex(&st->clean_after, base, va_hi, image, mem,
                                    bo_lo, bo_hi, preserve_identical_uncomp);
         dynarray_evict_alias_va_ex(&st->deferred_undef_trimmed, base, va_hi,
                                    image, mem, bo_lo, bo_hi,
                                    preserve_identical_dirty);
         if (evicted && dev_st)
            p_atomic_add(&dev_st->stats.alias_evicts, evicted);
      }

      cmd_add_evict_va_after(st, dev_st, base, va_hi, image, mem, bo_lo, bo_hi,
                             true /* only_if_aliased */,
                             preserve_identical_dirty,
                             preserve_identical_uncomp, 0, 0, 0, 0,
                             aliased_now);
   }
}

void
hk_g17p_storage_cmd_note_alias_write(struct hk_cmd_buffer *cmd,
                                     const struct hk_image *image)
{
   hk_g17p_storage_cmd_note_alias_write_ex(cmd, image, false, false);
}

/* Whether a barrier to GENERAL needs a compressed image decompressed. One that
 * names only accesses that work natively on compressed Gen9 surfaces does not,
 * and a storage shader after it decompresses lazily. */
static bool
barrier_needs_decompress(const VkImageMemoryBarrier2 *bar)
{
   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return false;

   const VkAccessFlags2 storage_access =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT;

   if (bar->dstAccessMask & storage_access)
      return true;

   /* Explicit transition into GENERAL from a non-GENERAL layout (e.g.
    * COLOR_ATTACHMENT_OPTIMAL -> GENERAL) unless dstAccessMask names only
    * non-storage accesses that work natively on compressed Gen9 surfaces.
    * Empty dstAccessMask (layout-only / QFOT) and legacy SHADER_READ_BIT
    * (which encompasses storage reads) remain conservative and decompress. */
   const VkAccessFlags2 non_storage_access =
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   return bar->oldLayout != VK_IMAGE_LAYOUT_GENERAL &&
          (bar->dstAccessMask == 0 ||
           (bar->dstAccessMask & ~non_storage_access) != 0);
}

/* A barrier moved `range` of `image`, compressed or not. */
static void
cmd_note_layout(struct hk_g17p_storage_cmd_state *st, struct hk_image *image,
                const VkImageMemoryBarrier2 *bar)
{
   const VkImageSubresourceRange *r = &bar->subresourceRange;
   struct hk_g17p_storage_dirty_entry range;
   if (!make_dirty_entry(image, r->baseMipLevel,
                         vk_image_subresource_level_count(&image->vk, r),
                         r->baseArrayLayer,
                         vk_image_subresource_layer_count(&image->vk, r),
                         &range))
      return;

   const bool hidden = layout_hides_storage(bar->newLayout);
   if (!hidden) {
      dynarray_set_layout_hidden(&st->dirty, &range, false);
      dynarray_set_layout_hidden(&st->deferred_undef_trimmed, &range, false);
      /* Earlier CBs may have rendered it too, which only the submit knows. A
       * barrier from UNDEFINED drops what they rendered: it resets the
       * metadata, or hk_g17p_storage_cmd_note_skipped_undef() guards it. */
      if (bar->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED)
         dynarray_add_entry(&st->exposing, &range);
   } else {
      /* Hidden again before any storage shader ran. */
      dynarray_remove_range(&st->exposing, &range, false);
      dynarray_set_layout_hidden(&st->deferred_undef_trimmed, &range, true);
   }

   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (!u) {
      if (hidden ||
          !__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE))
         return;
      u = cmd_get_use(st, image);
   }

   const bool whole = range.base_mip == 0 && range.base_layer == 0 &&
                      range.mip_count >= image->vk.mip_levels &&
                      range.layer_count >= image->vk.array_layers;
   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      /* Its contents go, and a metadata reset is not a decompress. */
      if (whole) {
         u->rendered = false;
         u->exposed = false;
         u->clean = true;
      }
   } else if (!hidden && !u->clean) {
      if (barrier_needs_decompress(bar)) {
         cmd_note_use_decompress(u, whole);
      } else {
         u->exposed = true;
         st->any_use_exposed = true;
      }
   }
}

static bool
cmd_range_is_reset_only(const struct hk_g17p_storage_cmd_state *st,
                        const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count)
{
   if (!st || !image || !mip_count || !layer_count)
      return false;

   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };

   util_dynarray_foreach(&st->dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_storage_overlaps(e, &query))
         return false;
   }

   bool single_cover = false;
   uint32_t reset_overlaps = 0;
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (!entry_storage_overlaps(e, &query))
         continue;
      if (!e->reset_only)
         return false;
      if (!entry_overlaps(e, &query))
         continue;
      reset_overlaps++;
      if (entry_covers(e, &query))
         single_cover = true;
   }
   if (single_cover)
      return true;
   const bool has_trimmed = st->deferred_undef_trimmed.size != 0;
   if (reset_overlaps == 0 && !has_trimmed)
      return false;

   /* Multiple adjacent/split reset_only entries (e.g. differing dirty_in_cb or
    * layout_hidden), trimmed already-uncompressed ranges from deferred
    * UNDEFINED barriers, and non-compressed tail mips collectively cover
    * query. */
   struct util_dynarray rem = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry, query);
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (e->reset_only && entry_overlaps(e, &query))
         dynarray_subtract_range(&rem, e, false, NULL, false);
   }
   if (has_trimmed && rem.size != 0) {
      util_dynarray_foreach(&st->deferred_undef_trimmed,
                            struct hk_g17p_storage_dirty_entry, t) {
         if (entry_overlaps(t, &query))
            dynarray_subtract_range(&rem, t, false, NULL, false);
      }
   }
   bool covered = true;
   util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r) {
      if (image_range_has_compressed_level(image, r->base_mip, r->mip_count)) {
         covered = false;
         break;
      }
   }
   util_dynarray_fini(&rem);
   return covered;
}

static bool
undef_layout_can_defer_reset(VkImageLayout new_layout)
{
   return new_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
          new_layout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
}

static bool
image_can_defer_undef_reset(const struct hk_g17p_storage_cmd_state *st,
                            const struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return false;
   if (__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) != 0)
      return false;
   if (st) {
      const struct hk_g17p_storage_use *u = cmd_find_use(st, image);
      if (u && u->sweeps != 0)
         return false;
   }
   if (__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) !=
       0)
      return false;
   return image_can_trust_cross_cb_uncomp(image);
}

static bool
range_can_elide_barrier(const struct hk_g17p_storage_cmd_state *st,
                        const struct hk_image *image, uint32_t view_state,
                        bool has_deferred_clear, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count, bool reset_only)
{
   /* Never elide an UNDEFINED metadata reset when VA-aliased: a fallback
    * submit-time prep runs at the CB head, where an overlapping alias may still
    * be live and read earlier in the same CB. Emit the tiny metadata reset in
    * place at the barrier instead. Disjoint ALIAS_BIT images (has_va_alias == 0)
    * keep UNDEFINED-reset elision so placed targets avoid extra compute-stream
    * splits and ALL_COMMANDS barrier widenings.
    * Note: if an overlapping alias J is bound *after* I's barrier is elided
    * while I has has_va_alias == 0, emit_uncomp_write_prep() upgrades the
    * CB-head fallback from reset_only to a full decompress (preserving an
    * identical compressed sibling J read earlier in the CB). If J is instead a
    * late-bound *non-identical* alias read earlier in the same CB via an
    * update-after-bind descriptor, any CB-head op on I still runs before J's
    * read. */
   if (reset_only &&
       __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) !=
          0)
      return false;

   const bool cmd_clean =
      st && hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count,
                                         base_layer, layer_count);
   return view_state == 2u && !has_deferred_clear &&
          (!reset_only || cmd_clean ||
           !cmd_clean_before_storage_overlaps(st, image, base_mip, mip_count,
                                              base_layer, layer_count)) &&
          (cmd_clean || !cmd_alias_write_overlaps(st, image)) &&
          (!image_range_skip_missed(image, base_mip, mip_count, reset_only) ||
           __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) !=
              0) &&
          !cmd_dirty_overlaps(st, image, base_mip, mip_count, base_layer,
                              layer_count) &&
          image_range_meta_uncomp_safe(image, base_mip, mip_count, base_layer,
                                       layer_count);
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier_ex(const struct hk_g17p_storage_cmd_state *st,
                                    const struct hk_image *image,
                                    const VkImageMemoryBarrier2 *bar,
                                    uint32_t queue_family_index,
                                    bool has_deferred_clear,
                                    bool *acquire_out,
                                    bool *skipped_guard_out,
                                    bool *skipped_reset_only_out)
{
   if (acquire_out)
      *acquire_out = false;
   if (skipped_guard_out)
      *skipped_guard_out = false;
   if (skipped_reset_only_out)
      *skipped_reset_only_out = false;

   if (!image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return HK_G17P_STORAGE_BAR_NONE;

   const VkImageSubresourceRange *range = &bar->subresourceRange;
   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return HK_G17P_STORAGE_BAR_NONE;

   bool acquire = false;
   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex) {
      if (bar->dstQueueFamilyIndex != queue_family_index)
         return HK_G17P_STORAGE_BAR_NONE;
      acquire = true;
   }
   if (acquire_out)
      *acquire_out = acquire;

   /* ZERO_INITIALIZED_EXT requires valid tile_uncompressed metadata on Gen9
    * even before a STORAGE_BIT view exists (zeroed metadata does not decode
    * as zero on Gen9). */
   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
      return (bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
                ? HK_G17P_STORAGE_BAR_RESET
                : HK_G17P_STORAGE_BAR_NONE;
   }

   /* Prong 1: while no application STORAGE_BIT VkImageView has been created
    * for this image, shaders cannot legally access it as a storage image.
    * Stay zero-overhead compressed (no UNDEFINED metadata reset, no decompress). */
   const uint32_t view_state =
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE);
   if (!view_state)
      return HK_G17P_STORAGE_BAR_NONE;

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      if (bar->newLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         return HK_G17P_STORAGE_BAR_NONE;
      /* For non-demoted, non-aliased compressed images entering an attachment
       * layout, defer the UNDEFINED metadata reset lazily: the subsequent
       * compressed render pass overwrites tile metadata via EOT without
       * needing a CDM reset or ALL_COMMANDS stall, while a reset_only +
       * layout_hidden dirty entry guarantees metadata is reset if the image is
       * later exposed to storage without rendering. */
      if (undef_layout_can_defer_reset(bar->newLayout) &&
          image_can_defer_undef_reset(st, image))
         return HK_G17P_STORAGE_BAR_NONE;
      /* If every compressed mip/layer in this range is already proven
       * tile_uncompressed (view registration complete, no VA/buffer alias, no
       * in-CB dirty writes or deferred clears overlapping this range, and no
       * prior submit-time guard miss on these mips while non-demoted), skip the
       * metadata reset and rely on the submit-time uncomp_writes guard to
       * re-verify before execution. */
      if (range_can_elide_barrier(st, image, view_state, has_deferred_clear,
                                  base_mip, mip_count, base_layer,
                                  layer_count, true /* reset_only */)) {
         if (skipped_guard_out)
            *skipped_guard_out = true;
         if (skipped_reset_only_out)
            *skipped_reset_only_out = true;
         return HK_G17P_STORAGE_BAR_NONE;
      }
      return HK_G17P_STORAGE_BAR_RESET;
   }

   /* Most non-GENERAL layouts cannot be bound as storage images (keeping
    * RTV->SRV, RTV->TRANSFER_SRC, TRANSFER_DST->RTV, etc. 100% compressed).
    * VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR can bind storage images; it
    * stays compressed across the transition and relies on lazy storage-shader
    * flushes and mid-pass render-end dirty tracking if accessed via storage. */
   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return HK_G17P_STORAGE_BAR_NONE;

   if (st && hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count,
                                          base_layer, layer_count))
      return HK_G17P_STORAGE_BAR_NONE;

   if (!barrier_needs_decompress(bar)) {
      /* Under VK_KHR_unified_image_layouts (GENERAL -> GENERAL) with only
       * SHADER_SAMPLED_READ_BIT / SHADER_READ_BIT / COLOR_ATTACHMENT_* / etc.,
       * stay compressed with zero decompresses; any subsequent shader that
       * actually accesses a storage image flushes the dirty set lazily. */
      return HK_G17P_STORAGE_BAR_NONE;
   }

   /* Per-mip / per-layer tile_uncompressed elision: even when other mips or
    * layers of the image remain compressed/dirty (e.g. mip 0 rendered
    * compressed while mips 1..N are compute-only storage pyramids), any range
    * already proven tile_uncompressed (without prior guard misses while
    * non-demoted) needs zero decompresses; a full decompress guard in
    * uncomp_writes re-verifies at submit time. */
   if (range_can_elide_barrier(st, image, view_state, has_deferred_clear,
                               base_mip, mip_count, base_layer, layer_count,
                               false /* reset_only */)) {
      if (skipped_guard_out)
         *skipped_guard_out = true;
      if (skipped_reset_only_out)
         *skipped_reset_only_out = false;
      return HK_G17P_STORAGE_BAR_NONE;
   }

   /* Cross-CB no-render UNDEFINED -> COLOR_ATTACHMENT followed by
    * COLOR_ATTACHMENT -> GENERAL(STORAGE): route through a submit-time
    * uncomp_writes guard (reset_only=false) so submit_prepare runs a
    * metadata-only reset if no compressed render intervened (avoiding
    * BAR_DECOMPRESS + spurious demotion), or a full decompress if another CB
    * rendered compressed between record and submit. */
   if (view_state == 2u && !has_deferred_clear &&
       !cmd_dirty_overlaps(st, image, base_mip, mip_count, base_layer,
                           layer_count) &&
       !cmd_alias_write_overlaps(st, image) &&
       image_can_defer_undef_reset(st, image) &&
       !image_range_skip_missed(image, base_mip, mip_count, false) &&
       image_range_is_dev_reset_only(image, base_mip, mip_count, base_layer,
                                     layer_count)) {
      if (skipped_guard_out)
         *skipped_guard_out = true;
      if (skipped_reset_only_out)
         *skipped_reset_only_out = false;
      return HK_G17P_STORAGE_BAR_NONE;
   }

   /* If an earlier deferred UNDEFINED -> attachment barrier in this CB covers
    * the entire range with no intervening compressed writes or deferred clears,
    * reset metadata directly instead of reading discarded contents via
    * BAR_DECOMPRESS (and without counting a decompress toward demotion). */
   if (!has_deferred_clear && !cmd_alias_write_overlaps(st, image) &&
       cmd_range_is_reset_only(st, image, base_mip, mip_count, base_layer,
                               layer_count))
      return HK_G17P_STORAGE_BAR_RESET;

   return HK_G17P_STORAGE_BAR_DECOMPRESS;
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier(const struct hk_g17p_storage_cmd_state *st,
                                 const struct hk_image *image,
                                 const VkImageMemoryBarrier2 *bar,
                                 uint32_t queue_family_index,
                                 bool *acquire_out)
{
   return hk_g17p_storage_classify_barrier_ex(st, image, bar,
                                              queue_family_index, false,
                                              acquire_out, NULL, NULL);
}

void
hk_g17p_storage_cmd_note_skipped_range(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       const VkImageSubresourceRange *range,
                                       bool reset_only)
{
   if (!cmd || !image || !range || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return;
   if (!__atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE))
      return;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count) ||
       hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
      return;

   struct hk_g17p_storage_dirty_entry entry;
   if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                        &entry)) {
      entry.reset_only = reset_only;
      dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
   }
}

void
hk_g17p_storage_cmd_note_skipped_undef(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       const VkImageSubresourceRange *range)
{
   hk_g17p_storage_cmd_note_skipped_range(cmd, image, range, true);
}

void
hk_g17p_storage_cmd_note_skipped_barrier(struct hk_cmd_buffer *cmd,
                                         struct hk_image *image,
                                         const VkImageMemoryBarrier2 *bar,
                                         uint32_t queue_family_index)
{
   if (!cmd || !image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return;
   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex &&
       bar->dstQueueFamilyIndex != queue_family_index)
      return;

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      if (bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
         hk_g17p_storage_cmd_note_skipped_range(cmd, image,
                                                &bar->subresourceRange, true);
      return;
   }

   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT)
      return;

   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return;

   if (barrier_needs_decompress(bar))
      hk_g17p_storage_cmd_note_skipped_range(cmd, image, &bar->subresourceRange,
                                             false);
}

static bool
memory_barrier_flushes_buf_alias(const VkMemoryBarrier2 *mb)
{
   const VkAccessFlags2 buf_alias_access =
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   return (mb->dstAccessMask & buf_alias_access) != 0;
}

bool
hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return false;

   bool has_buf_alias = false;
   util_dynarray_foreach(&cmd->g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_has_buf_alias(e)) {
         has_buf_alias = true;
         break;
      }
   }
   if (!has_buf_alias && cmd->g17p_storage.dormant_dirty.size != 0) {
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias) {
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
         const struct hk_image *img = cmd->state.deferred_clear[i].image;
         if (img && img->g17p_storage_decomp &&
             hk_g17p_storage_image_may_alias_buffer(img)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i]))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[i];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      util_dynarray_foreach(&cmd->g17p_storage.dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         const struct hk_image *img = cmd->state.deferred_clear[k].image;
         if (!img || !img->g17p_storage_decomp ||
             !hk_g17p_storage_image_may_alias_buffer(img))
            continue;
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(img, &va_lo, &va_hi);
         if (va_lo < va_hi && va_lo < b_hi && b_lo < va_hi)
            return true;
      }
   }

   return false;
}

static bool
piece_has_dormant_dirty(const struct hk_g17p_storage_cmd_state *st,
                        const struct hk_g17p_storage_dirty_entry *piece)
{
   util_dynarray_foreach(&st->dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_storage_overlaps(e, piece))
         return true;
   }
   return false;
}

static bool
piece_has_in_cb_dirty(const struct hk_g17p_storage_cmd_state *st,
                      const struct hk_g17p_storage_dirty_entry *piece)
{
   if (piece_has_dormant_dirty(st, piece))
      return true;
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if ((!e->reset_only || e->dirty_in_cb) &&
          entry_storage_overlaps(e, piece))
         return true;
   }
   return false;
}

static void
cmd_note_deferred_undef_piece(struct hk_cmd_buffer *cmd,
                              struct hk_image *image, uint32_t base_mip,
                              uint32_t mip_count, uint32_t base_layer,
                              uint32_t layer_count, bool deferred_clear,
                              bool from_prepare)
{
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return;

   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   const bool had_in_cb_dirty =
      deferred_clear || piece_has_in_cb_dirty(st, &entry);
   if (!had_in_cb_dirty &&
       hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count, base_layer,
                                    layer_count))
      return;

   entry.reset_only = true;
   entry.layout_hidden = true;
   entry.covered_by_intra_cb = false;
   entry.dirty_in_cb = had_in_cb_dirty;

   if (!st->uses_storage_shader &&
       !entry_overlaps_or_va_alias_any(&entry, &st->uncomp_writes)) {
      struct hk_g17p_storage_dirty_entry disc = entry;
      disc.dirty_in_cb = false;
      dynarray_add_entry(&st->discard_before_storage, &disc);
   }

   if (from_prepare) {
      /* Fast stack-only path: on steady-state compressed RT loops where
       * note_barrier already inserted a covering entry in st->dirty, return
       * with zero heap allocations. */
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         if (entry_covers(e, &entry)) {
            if (had_in_cb_dirty && e->reset_only)
               e->dirty_in_cb = true;
            return;
         }
      }
      /* brl_discard_init_prepare() runs AFTER hk_g17p_storage_cmd_note_barrier()
       * has already processed all barriers in this VkDependencyInfo. Only
       * fill in subresources not already tracked in st->dirty (e.g. a
       * demoted 1->0 or view_state 0->1/2 race between the two passes, or
       * direct brl_discard_init_prepare() callers), and replay st->exposing
       * so a later barrier in the same VkDependencyInfo that exposed this
       * range to GENERAL is never clobbered back to layout_hidden=true. */
      struct util_dynarray rem = UTIL_DYNARRAY_INIT;
      util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry,
                                 entry);
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         if (entry_overlaps(e, &entry)) {
            if (had_in_cb_dirty && e->reset_only)
               e->dirty_in_cb = true;
            dynarray_subtract_range(&rem, e, false, NULL, false);
         }
      }
      if (rem.size != 0) {
         util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r) {
            dynarray_remove_range(&st->clean, r, false);
            dynarray_remove_range(&st->clean_after, r, false);
            dynarray_remove_range(&st->dormant_dirty, r, false);
            dynarray_remove_range(&st->deferred_undef_trimmed, r, false);
            dynarray_add_entry(&st->dirty, r);
         }
         if (st->dormant_dirty.size == 0) {
            st->dormant_untracked = false;
            st->dormant_open_cs = NULL;
         }
         util_dynarray_foreach(&st->exposing,
                               struct hk_g17p_storage_dirty_entry, ex) {
            if (entry_overlaps(ex, &entry))
               dynarray_set_layout_hidden(&st->dirty, ex, false);
         }
      }
      util_dynarray_fini(&rem);
      return;
   }

   dynarray_remove_range(&st->dirty, &entry, false);
   dynarray_remove_range(&st->clean, &entry, false);
   dynarray_remove_range(&st->clean_after, &entry, false);
   dynarray_remove_range(&st->dormant_dirty, &entry, false);
   dynarray_remove_range(&st->deferred_undef_trimmed, &entry, false);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_add_entry(&st->dirty, &entry);
}

void
hk_g17p_storage_cmd_note_deferred_undef_reset(struct hk_cmd_buffer *cmd,
                                              struct hk_image *image,
                                              const VkImageMemoryBarrier2 *bar,
                                              bool has_deferred_clear,
                                              bool from_prepare)
{
   if (!cmd || !image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed ||
       bar->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
       !undef_layout_can_defer_reset(bar->newLayout))
      return;

   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex && cmd->vk.pool &&
       bar->dstQueueFamilyIndex != cmd->vk.pool->queue_family_index)
      return;

   const uint32_t view_state =
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE);
   if (!view_state)
      return;

   /* Re-check eligibility here as well: brl_discard_init_prepare() can reach
    * this helper after classify_barrier_ex() observed view_state == 0 and a
    * concurrent thread created a STORAGE_BIT view on an ineligible image
    * (external/import/export/buffer/VA-aliased, demoted, or sweeps > 0). */
   if (!image_can_defer_undef_reset(&cmd->g17p_storage, image))
      return;

   const VkImageSubresourceRange *range = &bar->subresourceRange;
   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return;

   struct hk_g17p_storage_dirty_entry full_entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &full_entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   const bool deferred_clear =
      has_deferred_clear ||
      (!from_prepare && hk_deferred_clears_overlap_image(cmd, image));
   if (!deferred_clear && !piece_has_dormant_dirty(st, &full_entry) &&
       hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count, base_layer,
                                    layer_count))
      return;

   /* Trim subresources that are already proven tile_uncompressed (with no
    * prior in-CB dirty writes, no clean_before_storage overlap, and no latched
    * decompress skip-miss). Trimming per-mip (and per-layer on mip 0) keeps
    * steady-state mip pyramids (e.g. mip 0 compressed RT, mips 1..N storage
    * downsample) and mixed-layer arrays at zero redundant resets, stalls, or
    * compute stream splits instead of emitting N per-mip BAR_RESETs.
    * Untrimmed pieces are recorded in st->discard_before_storage inside
    * cmd_note_deferred_undef_piece(); trimmed pieces are recorded separately
    * in st->discard_trimmed_before_storage so submit Step 2b can leave them
    * unconverted whenever they overlap cmd_st->exposed or uncomp_writes. */
   const bool can_trim =
      view_state == 2u && !deferred_clear &&
      !cmd_alias_write_overlaps(st, image) &&
      image_can_trust_cross_cb_uncomp(image);
   if (can_trim) {
      const struct ail_layout *layout = &image->planes[0].layout;
      const bool per_layer_m0 =
         image->vk.array_layers > 1 && image->vk.array_layers <= 64;
      const uint32_t uncomp =
         __atomic_load_n(&image->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
      const uint64_t uncomp_l0 =
         per_layer_m0
            ? __atomic_load_n(&image->g17p_storage_uncomp_layers_m0,
                              __ATOMIC_ACQUIRE)
            : 0ull;
      if (uncomp != 0 || (base_mip == 0 && uncomp_l0 != 0)) {
         const uint32_t skip_miss =
            __atomic_load_n(&image->g17p_storage_skip_miss_decomp_mips,
                            __ATOMIC_ACQUIRE) |
            __atomic_load_n(&image->g17p_storage_skip_miss_reset_mips,
                            __ATOMIC_ACQUIRE);
         uint32_t mip_start = base_mip;
         const uint32_t mip_end = base_mip + mip_count;
         if (mip_start == 0 && per_layer_m0 &&
             base_layer < image->vk.array_layers) {
            const uint32_t eff_layers =
               MIN2(layer_count, image->vk.array_layers - base_layer);
            const uint32_t layer_end = base_layer + eff_layers;
            if (ail_is_level_logically_compressed(layout, 0)) {
               uint32_t run_start = layer_end;
               uint32_t trim_start = layer_end;
               for (uint32_t l = base_layer; l < layer_end; ++l) {
                  bool skip_layer = false;
                  if ((uncomp_l0 & (1ull << l)) && !(skip_miss & 1u)) {
                     struct hk_g17p_storage_dirty_entry sub;
                     if (make_dirty_entry(image, 0, 1, l, 1, &sub) &&
                         !piece_has_in_cb_dirty(st, &sub) &&
                         !cmd_clean_before_storage_overlaps(st, image, 0, 1, l,
                                                            1))
                        skip_layer = true;
                  }
                  if (!skip_layer) {
                     if (run_start == layer_end)
                        run_start = l;
                     if (trim_start != layer_end) {
                        struct hk_g17p_storage_dirty_entry tr;
                        if (make_dirty_entry(image, 0, 1, trim_start,
                                             l - trim_start, &tr)) {
                           tr.reset_only = true;
                           tr.layout_hidden = true;
                           tr.dirty_in_cb = false;
                           dynarray_add_entry(&st->deferred_undef_trimmed, &tr);
                           if (!st->uses_storage_shader &&
                               !entry_overlaps_or_va_alias_any(
                                  &tr, &st->uncomp_writes))
                              dynarray_add_entry(
                                 &st->discard_trimmed_before_storage, &tr);
                        }
                        trim_start = layer_end;
                     }
                  } else {
                     if (trim_start == layer_end)
                        trim_start = l;
                     if (run_start != layer_end) {
                        cmd_note_deferred_undef_piece(cmd, image, 0, 1,
                                                      run_start, l - run_start,
                                                      false, from_prepare);
                        run_start = layer_end;
                     }
                  }
               }
               if (run_start != layer_end) {
                  cmd_note_deferred_undef_piece(cmd, image, 0, 1, run_start,
                                                layer_end - run_start, false,
                                                from_prepare);
               }
               if (trim_start != layer_end) {
                  struct hk_g17p_storage_dirty_entry tr;
                  if (make_dirty_entry(image, 0, 1, trim_start,
                                       layer_end - trim_start, &tr)) {
                     tr.reset_only = true;
                     tr.layout_hidden = true;
                     tr.dirty_in_cb = false;
                     dynarray_add_entry(&st->deferred_undef_trimmed, &tr);
                     if (!st->uses_storage_shader &&
                         !entry_overlaps_or_va_alias_any(&tr,
                                                         &st->uncomp_writes))
                        dynarray_add_entry(&st->discard_trimmed_before_storage,
                                           &tr);
                  }
               }
            }
            mip_start = 1;
         }
         uint32_t run_start = mip_end;
         uint32_t trim_start = mip_end;
         for (uint32_t m = mip_start; m < mip_end; ++m) {
            bool skip_mip = !ail_is_level_logically_compressed(layout, m);
            if (!skip_mip && m < 32 && (uncomp & BITFIELD_BIT(m)) &&
                !(skip_miss & BITFIELD_BIT(m))) {
               struct hk_g17p_storage_dirty_entry sub;
               if (make_dirty_entry(image, m, 1, base_layer, layer_count,
                                    &sub) &&
                   !piece_has_in_cb_dirty(st, &sub) &&
                   !cmd_clean_before_storage_overlaps(st, image, m, 1,
                                                      base_layer, layer_count))
                  skip_mip = true;
            }
            if (!skip_mip) {
               if (run_start == mip_end)
                  run_start = m;
               if (trim_start != mip_end) {
                  struct hk_g17p_storage_dirty_entry tr;
                  if (make_dirty_entry(image, trim_start, m - trim_start,
                                       base_layer, layer_count, &tr)) {
                     tr.reset_only = true;
                     tr.layout_hidden = true;
                     tr.dirty_in_cb = false;
                     dynarray_add_entry(&st->deferred_undef_trimmed, &tr);
                     if (!st->uses_storage_shader &&
                         !entry_overlaps_or_va_alias_any(&tr,
                                                         &st->uncomp_writes))
                        dynarray_add_entry(&st->discard_trimmed_before_storage,
                                           &tr);
                  }
                  trim_start = mip_end;
               }
            } else {
               if (trim_start == mip_end)
                  trim_start = m;
               if (run_start != mip_end) {
                  cmd_note_deferred_undef_piece(cmd, image, run_start,
                                                m - run_start, base_layer,
                                                layer_count, false,
                                                from_prepare);
                  run_start = mip_end;
               }
            }
         }
         if (run_start != mip_end) {
            cmd_note_deferred_undef_piece(cmd, image, run_start,
                                          mip_end - run_start, base_layer,
                                          layer_count, false, from_prepare);
         }
         if (trim_start != mip_end) {
            struct hk_g17p_storage_dirty_entry tr;
            if (make_dirty_entry(image, trim_start, mip_end - trim_start,
                                 base_layer, layer_count, &tr)) {
               tr.reset_only = true;
               tr.layout_hidden = true;
               tr.dirty_in_cb = false;
               dynarray_add_entry(&st->deferred_undef_trimmed, &tr);
               if (!st->uses_storage_shader &&
                   !entry_overlaps_or_va_alias_any(&tr, &st->uncomp_writes))
                  dynarray_add_entry(&st->discard_trimmed_before_storage, &tr);
            }
         }
         return;
      }
   }

   cmd_note_deferred_undef_piece(cmd, image, base_mip, mip_count, base_layer,
                                 layer_count, deferred_clear, from_prepare);
}

void
hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, bar->image);
      if (!image)
         continue;

      /* Any image transitioning out of UNDEFINED or ZERO_INITIALIZED activates
       * this handle over its VA range (disjoint-lifetime memory reuse does not
       * require VK_IMAGE_CREATE_ALIAS_BIT); evict any OTHER overlapping
       * g17p_storage_decomp image so a later lazy decompress never writes
       * stale tiles into the newly activated image's memory. */
      const bool from_undef =
         bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_preinit =
         bar->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_zero =
         bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      if (from_undef || from_preinit || from_zero) {
         struct hk_g17p_storage_cmd_state *cst = &cmd->g17p_storage;
         struct hk_g17p_storage_dev_state *dev_st =
            dev ? &dev->g17p_storage_decomp : NULL;
         if (!cst->alias_write_gen_valid && dev_st) {
            cst->alias_write_gen =
               __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE);
            cst->alias_write_gen_valid = true;
         }
         const bool img_aliased =
            __atomic_load_n(&image->g17p_storage_has_va_alias,
                            __ATOMIC_ACQUIRE) != 0;
         const bool tracked_bind =
            p_atomic_read(&image->g17p_storage_mem_bind_count) > 0;
         const bool sub_identical =
            from_undef && image->plane_count == 1 &&
            image->planes[0].layout.compressed;
         uint16_t sub_base_mip = 0, sub_mip_count = 0;
         uint16_t sub_base_layer = 0, sub_layer_count = 0;
         if (sub_identical) {
            const VkImageSubresourceRange *r = &bar->subresourceRange;
            sub_base_mip = (uint16_t)r->baseMipLevel;
            sub_mip_count =
               (uint16_t)vk_image_subresource_level_count(&image->vk, r);
            sub_base_layer = (uint16_t)r->baseArrayLayer;
            sub_layer_count =
               (uint16_t)vk_image_subresource_layer_count(&image->vk, r);
         }
         for (unsigned p = 0; p < image->plane_count; ++p) {
            const struct hk_image_plane *pl = &image->planes[p];
            const uint64_t sz = pl->layout.size_B;
            if (!sz)
               continue;
            const uint64_t va_lo = hk_image_base_address(image, p);
            const uint64_t va_hi =
               va_lo && va_lo <= UINT64_MAX - sz ? va_lo + sz
                                                 : (va_lo ? UINT64_MAX : 0);
            struct hk_device_memory *mem = pl->mem;
            const uint64_t bo_lo = pl->bo_offset_B;
            const uint64_t bo_hi =
               mem ? (bo_lo <= UINT64_MAX - sz ? bo_lo + sz : UINT64_MAX) : 0;
            if (va_lo >= va_hi && (!mem || bo_lo >= bo_hi))
               continue;

            /* Real bound images track overlap via note_image_bind_ex() and
             * va_alias_gen; synthetic raw-VA images without a tracked bind
             * remain unconditionally active. */
            const bool only_if_aliased = (mem != NULL && tracked_bind);
            const bool aliased_now = img_aliased || !only_if_aliased;

            if (aliased_now) {
               const uint32_t evicted =
                  dynarray_evict_alias_va_sub(&cst->dirty, va_lo, va_hi, image,
                                              mem, bo_lo, bo_hi, false,
                                              sub_base_mip, sub_mip_count,
                                              sub_base_layer, sub_layer_count) +
                  dynarray_evict_alias_va_sub(&cst->dormant_dirty, va_lo, va_hi,
                                              image, mem, bo_lo, bo_hi, false,
                                              sub_base_mip, sub_mip_count,
                                              sub_base_layer, sub_layer_count);
               if (cst->dormant_dirty.size == 0) {
                  cst->dormant_untracked = false;
                  cst->dormant_open_cs = NULL;
               }
               dynarray_evict_alias_va_sub(&cst->clean, va_lo, va_hi, image,
                                           mem, bo_lo, bo_hi, false,
                                           sub_base_mip, sub_mip_count,
                                           sub_base_layer, sub_layer_count);
               dynarray_evict_alias_va_sub(&cst->clean_after, va_lo, va_hi,
                                           image, mem, bo_lo, bo_hi, false,
                                           sub_base_mip, sub_mip_count,
                                           sub_base_layer, sub_layer_count);
               dynarray_evict_alias_va_sub(&cst->deferred_undef_trimmed, va_lo,
                                           va_hi, image, mem, bo_lo, bo_hi,
                                           false, sub_base_mip, sub_mip_count,
                                           sub_base_layer, sub_layer_count);
               if (evicted && dev_st)
                  p_atomic_add(&dev_st->stats.alias_evicts, evicted);
            }

            cmd_add_evict_va_after(cst, dev_st, va_lo, va_hi, image, mem, bo_lo,
                                   bo_hi, only_if_aliased, false, false,
                                   sub_base_mip, sub_mip_count, sub_base_layer,
                                   sub_layer_count, aliased_now);
            if (!cst->uses_storage_shader &&
                !va_range_overlaps_any_entry(&cst->uncomp_writes, va_lo, va_hi))
               cmd_add_evict_va_before(cst, dev_st, va_lo, va_hi, image, mem,
                                       bo_lo, bo_hi, only_if_aliased, false,
                                       false, sub_base_mip, sub_mip_count,
                                       sub_base_layer, sub_layer_count,
                                       aliased_now);
         }
      }

      /* If an admitted image transitions out of UNDEFINED while dormant (no
       * STORAGE_BIT VkImageView yet), remember the skipped metadata reset so
       * a late STORAGE_BIT VkImageView initializes metadata to
       * tile_uncompressed before any direct storage shader write. */
      const uint32_t view_state =
         image->g17p_storage_decomp
            ? __atomic_load_n(&image->g17p_storage_view_created,
                              __ATOMIC_ACQUIRE)
            : 0u;
      if (from_undef && image->g17p_storage_decomp &&
          image->planes[0].layout.compressed && !view_state) {
         const VkImageSubresourceRange *range = &bar->subresourceRange;
         struct hk_g17p_storage_dirty_entry entry;
         if (make_dirty_entry(
                image, range->baseMipLevel,
                vk_image_subresource_level_count(&image->vk, range),
                range->baseArrayLayer,
                vk_image_subresource_layer_count(&image->vk, range), &entry)) {
            entry.reset_only = true;
            entry.covered_by_intra_cb = false;
            const uint32_t gen =
               dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                     __ATOMIC_ACQUIRE)
                   : 0;
            if (cmd->g17p_storage.dormant_dirty.size == 0)
               cmd->g17p_storage.checked_view_gen = gen;
            dynarray_add_entry(&cmd->g17p_storage.dormant_dirty, &entry);
            cmd->g17p_storage.dormant_untracked = true;
            if (cmd->current_cs.cs)
               cmd->g17p_storage.dormant_open_cs = cmd->current_cs.cs;
         }
      } else if (from_undef && view_state &&
                 undef_layout_can_defer_reset(bar->newLayout) &&
                 image_can_defer_undef_reset(&cmd->g17p_storage, image)) {
         hk_g17p_storage_cmd_note_deferred_undef_reset(cmd, image, bar, false,
                                                       false);
      }

      if (image->g17p_storage_decomp)
         cmd_note_layout(&cmd->g17p_storage, image, bar);

      if (dev && image->g17p_storage_decomp) {
         const bool srv_layout =
            bar->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
            bar->newLayout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
         const bool unified_srv =
            bar->oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
            bar->newLayout == VK_IMAGE_LAYOUT_GENERAL &&
            (bar->dstAccessMask & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                   VK_ACCESS_2_SHADER_READ_BIT)) != 0 &&
            !(bar->dstAccessMask & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_SHADER_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_READ_BIT));
         if (srv_layout || unified_srv)
            p_atomic_inc(&dev->g17p_storage_decomp.stats.skipped_srv);
      }
   }
}

void
hk_g17p_storage_cmd_note_initial_transition(struct hk_cmd_buffer *cmd,
                                            struct hk_image *image,
                                            uint32_t base_mip,
                                            uint32_t base_layer,
                                            uint32_t layer_count,
                                            VkImageLayout new_layout)
{
   if (!cmd || !image || !image->g17p_storage_decomp ||
       layout_hides_storage(new_layout))
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   struct hk_g17p_storage_dirty_entry range;
   if (!make_dirty_entry(image, base_mip, 1, base_layer, layer_count, &range))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_set_layout_hidden(&st->dirty, &range, false);
   dynarray_set_layout_hidden(&st->deferred_undef_trimmed, &range, false);
   dynarray_add_entry(&st->exposing, &range);

   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (!u && __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE))
      u = cmd_get_use(st, image);
   if (u && !u->clean) {
      u->exposed = true;
      st->any_use_exposed = true;
   }
}

static struct hk_cs *
storage_target_cs(const struct hk_cmd_buffer *cmd, unsigned target)
{
   return (target & AGX_PREGFX)    ? cmd->current_cs.pre_gfx
          : (target & AGX_POSTGFX) ? cmd->current_cs.post_gfx
                                   : cmd->current_cs.cs;
}

/* The plain strong flush an AGX_BARRIER_ALL launch ends in. */
static void
storage_batch_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!cs || !hk_cdm_visibility_flush_needed(dev, cs, false))
      return;

   hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
   hk_cdm_visibility_flush(dev, cs, false);
}

/* Launch one level. Launches that touch separate levels, layers or images run
 * side by side (hk_storage_batch.h), and the caller flushes behind the last. */
static bool
emit_layout_level(struct hk_cmd_buffer *cmd, struct hk_storage_batch *batch,
                  VkImageType image_type, const struct ail_layout *layout,
                  uint64_t base, uint32_t level, uint32_t base_layer,
                  uint32_t layer_count, bool reset_only, unsigned target)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_storage_batch_op op = {
      .layout = layout,
      .base = base,
      .level = level,
      .layer = base_layer,
      .layer_count = layer_count,
   };

   /* The batch compares addresses, which tells nothing about memory that may
    * be mapped at a second one. */
   const bool overlap =
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
      hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER) &&
      !hk_cmd_alias_scope(cmd);
   const bool first = batch->count == 0;
   const bool disjoint = hk_storage_batch_add(batch, &op);

   struct hk_cs *target_cs = storage_target_cs(cmd, target);
   if (!disjoint || (!overlap && !first))
      storage_batch_flush(cmd, target_cs);

   /* The first launch keeps the ordering record of whatever precedes it: clear
    * overlap_precomp_end before launch 0 so it cannot rewind an unrelated prior
    * launch, while passing AGX_BARRIER_OVERLAP on every launch so AGX3D (G18)
    * also sets overlap_precomp_end on launch 0 and overlaps the batch. */
   if (overlap && (first || !disjoint) && target_cs)
      target_cs->overlap_precomp_end = NULL;

   const unsigned barrier = overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL;
   if (!hk_agx3_decompress_layout_level(cmd, image_type, layout, base, level,
                                        base_layer, layer_count, reset_only,
                                        barrier | target) ||
       vk_command_buffer_has_error(&cmd->vk))
      return false;

   return true;
}

static bool
emit_layout_entry(struct hk_cmd_buffer *cmd, struct hk_storage_batch *batch,
                  VkImageType image_type, const struct ail_layout *layout,
                  uint64_t base, uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  bool reset_only, unsigned target, bool *emitted_out)
{
   if (emitted_out)
      *emitted_out = false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool any = false;

   for (uint32_t l = 0; l < mip_count; ++l) {
      const uint32_t level = base_mip + l;
      if (!ail_is_level_logically_compressed(layout, level))
         continue;
      if (!emit_layout_level(cmd, batch, image_type, layout, base, level,
                             base_layer, layer_count, reset_only, target)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return false;
      }
      any = true;
   }

   if (any) {
      struct hk_cs *cs = storage_target_cs(cmd, target);
      if (cs && agx_chip_uses_attachment_hints(dev->dev.chip))
         hk_drm_attachment_set_add(&cs->compute_attachments, base,
                                   layout->size_B);
      const uint64_t hi =
         base <= UINT64_MAX - layout->size_B ? base + layout->size_B : UINT64_MAX;
      hk_cclear_note_va_non_att_use(cmd, cs, base, hi);
      if (reset_only)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.resets);
      else
         p_atomic_inc(&dev->g17p_storage_decomp.stats.decompresses);
   }

   if (emitted_out)
      *emitted_out = any;
   return true;
}

void
hk_g17p_storage_batch_end(struct hk_cmd_buffer *cmd,
                          struct hk_storage_batch *batch)
{
   if (batch->count)
      storage_batch_flush(cmd, cmd->current_cs.cs);
   batch->count = 0;
}

bool
hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                 struct hk_storage_batch *batch,
                                 struct hk_image *image,
                                 const VkImageSubresourceRange *range,
                                 bool reset_only)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   const uint64_t base = hk_image_base_address(image, 0);
   if (!base || !mip_count || !layer_count) {
      if (!base && mip_count && layer_count &&
          image_range_has_compressed_level(image, base_mip, mip_count) &&
          !vk_command_buffer_has_error(&cmd->vk))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return false;
   }

   bool emitted = false;
   if (!emit_layout_entry(cmd, batch, image->vk.image_type,
                          &image->planes[0].layout, base, base_mip, mip_count,
                          base_layer, layer_count, reset_only, 0, &emitted))
      return false;

   if (emitted && !reset_only) {
      struct hk_g17p_storage_dirty_entry dec;
      if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                           &dec)) {
         util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                    struct hk_g17p_storage_dirty_entry, dec);
      }
   }

   hk_g17p_storage_cmd_mark_clean(cmd, image, base_mip, mip_count,
                                  base_layer, layer_count);
   return emitted;
}

static bool
buf_alias_entry_matches_dep(const struct hk_g17p_storage_dirty_entry *e,
                            bool flush_all_buf_alias,
                            const VkDependencyInfo *info)
{
   if (!entry_has_buf_alias(e))
      return false;
   if (flush_all_buf_alias)
      return true;
   if (!info || e->va_lo >= e->va_hi)
      return false;
   for (uint32_t b = 0; b < info->bufferMemoryBarrierCount; ++b) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[b];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      if (e->va_lo < b_hi && b_lo < e->va_hi)
         return true;
   }
   return false;
}

void
hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                      struct hk_storage_batch *batch,
                                      const VkDependencyInfo *info)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_promote_dormant_if_needed(cmd);
   if (cmd->g17p_storage.dirty.size == 0 &&
       cmd->g17p_storage.dormant_dirty.size == 0)
      return;

   bool flush_all_buf_alias = false;
   for (uint32_t i = 0; info && i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i])) {
         flush_all_buf_alias = true;
         break;
      }
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   if (cmd->g17p_storage.dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = cmd->g17p_storage.dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
   }
   if (cmd->g17p_storage.dormant_dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items =
         cmd->g17p_storage.dormant_dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dormant_dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dormant_dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (cmd->g17p_storage.dormant_dirty.size == 0) {
         cmd->g17p_storage.dormant_untracked = false;
         cmd->g17p_storage.dormant_open_cs = NULL;
      }
   }

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, 0,
                                       &entry_emitted)) {
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            hk_g17p_storage_cmd_mark_clean(cmd, e->image, e->base_mip,
                                           e->mip_count, e->base_layer,
                                           e->layer_count);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
}

static bool
cmd_has_g17p_storage_deferred_clear(const struct hk_cmd_buffer *cmd)
{
   const uint64_t cs_bloom = hk_deferred_clear_active_compute_bloom(cmd);
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->image && e->image->g17p_storage_decomp &&
          !hk_deferred_clear_can_retain_across_compute_bloom(cmd, e, cs_bloom))
         return true;
   }
   return false;
}

static void
cmd_record_dormant_intra_cb(struct hk_cmd_buffer *cmd, bool is_gfx)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (st->dormant_dirty.size == 0 || !st->dormant_untracked)
      return;

   struct hk_cs *after_cs = NULL;
   const bool list_valid = cmd->control_streams.next != NULL;

   if (!is_gfx) {
      /* If a dormant CDM write (e.g. fast clear or meta copy) is still open in
       * current_cs.cs, close it so this storage shader starts in a strictly
       * later control stream. Normal render-pass writes are VDM streams and do
       * not trigger this split. */
      if (cmd->current_cs.cs && cmd->current_cs.cs == st->dormant_open_cs) {
         hk_cmd_buffer_end_compute(cmd);
         st->dormant_open_cs = NULL;
      }
      if (cmd->current_cs.cs && list_valid) {
         if (cmd->current_cs.cs->node.prev != &cmd->control_streams)
            after_cs = list_entry(cmd->current_cs.cs->node.prev, struct hk_cs,
                                  node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   } else {
      struct hk_cs *target =
         cmd->current_cs.pre_gfx ? cmd->current_cs.pre_gfx : cmd->current_cs.gfx;
      if (target && list_valid) {
         if (target->node.prev != &cmd->control_streams)
            after_cs = list_entry(target->node.prev, struct hk_cs, node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   }

   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->covered_by_intra_cb)
         continue;

      bool dup = false;
      util_dynarray_foreach(&st->dormant_intra_cb,
                            struct hk_g17p_storage_intra_cb_entry, prev) {
         if (prev->after_cs == after_cs && entry_covers(&prev->entry, e) &&
             (!prev->entry.reset_only || e->reset_only)) {
            dup = true;
            break;
         }
      }
      if (!dup) {
         if (after_cs)
            after_cs->g17p_storage_no_merge = true;
         util_dynarray_append_typed(&st->dormant_intra_cb,
                                    struct hk_g17p_storage_intra_cb_entry,
                                    ((struct hk_g17p_storage_intra_cb_entry){
                                       .entry = *e,
                                       .after_cs = after_cs,
                                    }));
      }
      e->covered_by_intra_cb = true;
   }
   st->dormant_untracked = false;
}

/* Take the entries that a storage shader could reach. An image in a layout
 * that hides it stays compressed: the barrier to one that does not either
 * decompresses it or exposes its entries here. */
static struct util_dynarray
cmd_take_exposed_dirty(struct hk_g17p_storage_cmd_state *st)
{
   struct util_dynarray taken = UTIL_DYNARRAY_INIT;
   struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dirty, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (entry_is_hidden(&e))
         items[out++] = e;
      else
         util_dynarray_append_typed(&taken, struct hk_g17p_storage_dirty_entry,
                                    e);
   }
   st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   return taken;
}

void
hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_note_storage_shader(&cmd->g17p_storage);
   cmd_promote_dormant_if_needed(cmd);

   if (!hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage) &&
       !cmd_has_g17p_storage_deferred_clear(cmd)) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   if (cmd->state.deferred_clear_count) {
      hk_flush_deferred_clears_for_compute_no_carry(cmd);
      cmd_promote_dormant_if_needed(cmd);
   }

   struct util_dynarray to_flush = cmd_take_exposed_dirty(&cmd->g17p_storage);
   if (to_flush.size == 0) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   if (cmd->state.deferred_clear_count) {
      bool overlaps_dc = false;
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (hk_deferred_clears_overlap_image(cmd, e->image)) {
            overlaps_dc = true;
            break;
         }
      }
      if (overlaps_dc)
         hk_flush_deferred_clears(cmd);
   }

   hk_cmd_buffer_end_compute(cmd);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   const bool saved_dc_retain = cmd->state.deferred_clear_compute_retain;
   cmd->state.deferred_clear_compute_retain = true;
   struct hk_storage_batch batch = {0};
   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, &batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, 0,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            clean_e.dirty_in_cb = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   cmd->state.deferred_clear_compute_retain = saved_dc_retain;
   util_dynarray_fini(&to_flush);

   if (emitted && cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
      cmd->pass_merge.valid = false;
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_why = "storage decompress";
      cmd->g17p_cs_fast.valid = false;
   }

   cmd_record_dormant_intra_cb(cmd, false);
}

void
hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_note_storage_shader(&cmd->g17p_storage);
   cmd_promote_dormant_if_needed(cmd);

   struct util_dynarray to_flush = cmd_take_exposed_dirty(&cmd->g17p_storage);
   if (to_flush.size == 0) {
      cmd_record_dormant_intra_cb(cmd, true);
      return;
   }

   cmd->state.g17p_storage_decomp_recording = true;
   if (cmd->current_cs.pre_gfx)
      hk_sync_pre_gfx_wait_all(cmd, cmd->current_cs.pre_gfx);

   struct hk_storage_batch batch = {0};
   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, &batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, AGX_PREGFX,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            clean_e.dirty_in_cb = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
   cmd->state.g17p_storage_decomp_recording = false;

   if (emitted && cmd->current_cs.pre_gfx) {
      struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, pre_gfx, alias_scope)) {
         hk_ensure_cs_has_space(cmd, pre_gfx, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, pre_gfx, alias_scope);
      }
      /* Ensure later passes that read this image without an app barrier from
       * pre_gfx (e.g. concurrent read-only imageLoad vs sampled pass) wait
       * until in-place decompression completes. */
      hk_sync_after_stream(cmd, pre_gfx, HK_SYNC_ALL);
   }

   cmd_record_dormant_intra_cb(cmd, true);
}

static bool
entry_producer_retired(struct hk_device *dev,
                       const struct hk_g17p_storage_dirty_entry *e)
{
   if (!e->producer_queue || e->producer_point == 0)
      return true;
   if (e->producer_point == UINT64_MAX)
      return false;
   if (p_atomic_read(&e->producer_queue->drm.signalled_value) >=
       e->producer_point)
      return true;
   if (dev && dev->dev.fd > 0 && e->producer_queue->drm.syncobj) {
      uint64_t queried = 0;
      if (!drmSyncobjQuery2(dev->dev.fd, &e->producer_queue->drm.syncobj,
                            &queried, 1, 0) &&
          queried >= e->producer_point) {
         hk_queue_note_signalled(e->producer_queue, queried);
         return true;
      }
   }
   return false;
}

static void
queue_clock_merge(struct util_dynarray *clocks,
                  const struct hk_g17p_storage_queue_clock *src)
{
   if (!src->queue)
      return;
   util_dynarray_foreach(clocks, struct hk_g17p_storage_queue_clock, dst) {
      if (dst->queue == src->queue && dst->queue_id == src->queue_id) {
         if (src->point != 0 && src->point != UINT64_MAX &&
             src->point > dst->point)
            dst->point = src->point;
         if (src->submit_id > dst->submit_id)
            dst->submit_id = src->submit_id;
         return;
      }
   }
   struct hk_g17p_storage_queue_clock copy = *src;
   if (copy.point == UINT64_MAX)
      copy.point = 0;
   util_dynarray_append_typed(clocks, struct hk_g17p_storage_queue_clock, copy);
}

static void
dev_prune_sync_signals(struct hk_g17p_storage_dev_state *dev_st)
{
   if (!dev_st || dev_st->sync_signals.size == 0)
      return;

   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0) {
      dev_clear_sync_signals(dev_st);
      return;
   }

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t count = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
      const size_t ccount = util_dynarray_num_elements(
         &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
      size_t cout = 0;
      for (size_t k = 0; k < ccount; ++k) {
         const struct hk_g17p_storage_queue_clock c = clks[k];
         if (c.point != 0 && c.point != UINT64_MAX && c.queue &&
             p_atomic_read(&c.queue->drm.signalled_value) >= c.point)
            continue;
         clks[cout++] = c;
      }
      sigs[i].clocks.size = cout * sizeof(struct hk_g17p_storage_queue_clock);
      if (cout == 0) {
         util_dynarray_fini(&sigs[i].clocks);
         continue;
      }
      sigs[out++] = sigs[i];
   }
   dev_st->sync_signals.size =
      out * sizeof(struct hk_g17p_storage_sync_signal);
}

void
hk_g17p_storage_dev_observe_waits(struct hk_g17p_storage_dev_state *dev_st,
                                  struct hk_queue *queue,
                                  const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->wait_count ||
       dev_st->sync_signals.size == 0)
      return;

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t scount = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);

   for (uint32_t i = 0; i < submit->wait_count; ++i) {
      const struct vk_sync *wsync = submit->waits[i].sync;
      if (!wsync)
         continue;
      const bool is_timeline =
         wsync->type && (vk_sync_get_flags(wsync) & VK_SYNC_IS_TIMELINE);
      const uint64_t wval = is_timeline ? submit->waits[i].wait_value : 0;

      for (size_t s = 0; s < scount; ++s) {
         if (sigs[s].sync != wsync || sigs[s].is_timeline != is_timeline)
            continue;
         if (is_timeline) {
            if (sigs[s].signal_value == 0 || wval < sigs[s].signal_value)
               continue;
         } else {
            if (sigs[s].signal_value != 0)
               continue;
         }
         util_dynarray_foreach(&sigs[s].clocks,
                               struct hk_g17p_storage_queue_clock, clk) {
            if (clk->queue == queue &&
                clk->queue_id == queue->g17p_storage.queue_id)
               continue;
            queue_clock_merge(&queue->g17p_storage.observed, clk);
         }
      }
   }
}

void
hk_g17p_storage_dev_note_signals(struct hk_g17p_storage_dev_state *dev_st,
                                 struct hk_queue *queue, uint64_t submit_id,
                                 const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->signal_count)
      return;

   if (util_dynarray_num_elements(&dev_st->sync_signals,
                                  struct hk_g17p_storage_sync_signal) >= 32)
      dev_prune_sync_signals(dev_st);

   const struct hk_g17p_storage_queue_clock self_clk = {
      .queue = queue,
      .queue_id = queue->g17p_storage.queue_id,
      .point = UINT64_MAX,
      .submit_id = submit_id,
   };

   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      const bool is_timeline =
         sync->type && (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE);
      const uint64_t val = is_timeline ? submit->signals[i].signal_value : 0;

      struct hk_g17p_storage_sync_signal *dst = NULL;
      util_dynarray_foreach(&dev_st->sync_signals,
                            struct hk_g17p_storage_sync_signal, existing) {
         if (existing->sync == sync && existing->is_timeline == is_timeline &&
             (!is_timeline || existing->signal_value == val)) {
            dst = existing;
            dst->owner_queue = queue;
            dst->owner_submit_id = submit_id;
            util_dynarray_clear(&dst->clocks);
            break;
         }
      }
      if (!dst) {
         util_dynarray_append_typed(
            &dev_st->sync_signals, struct hk_g17p_storage_sync_signal,
            ((struct hk_g17p_storage_sync_signal){
               .sync = sync,
               .owner_queue = queue,
               .owner_submit_id = submit_id,
               .signal_value = val,
               .is_timeline = is_timeline,
               .clocks = UTIL_DYNARRAY_INIT,
            }));
         dst = util_dynarray_top_ptr(&dev_st->sync_signals,
                                     struct hk_g17p_storage_sync_signal);
      }

      util_dynarray_append_typed(&dst->clocks,
                                 struct hk_g17p_storage_queue_clock, self_clk);
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, obs) {
         if (obs->queue == queue &&
             obs->queue_id == queue->g17p_storage.queue_id)
            continue;
         util_dynarray_append_typed(&dst->clocks,
                                    struct hk_g17p_storage_queue_clock, *obs);
      }
   }
}

static bool
queue_observed_covers_producer(const struct hk_queue *queue,
                               const struct hk_g17p_storage_dirty_entry *e)
{
   if (!queue || !e->producer_queue)
      return false;
   if (e->producer_point == 0)
      return true;

   const uint64_t pq_id = e->producer_queue->g17p_storage.queue_id;
   util_dynarray_foreach(&queue->g17p_storage.observed,
                         struct hk_g17p_storage_queue_clock, obs) {
      if (obs->queue != e->producer_queue || obs->queue_id != pq_id)
         continue;
      if (e->producer_point != UINT64_MAX && obs->point >= e->producer_point)
         return true;
      if (e->producer_submit_id != 0 && obs->submit_id >= e->producer_submit_id)
         return true;
   }
   return false;
}

static void
dynarray_subtract_superseded(struct hk_device *dev, struct util_dynarray *arr,
                             const struct hk_queue *queue,
                             const struct hk_g17p_storage_dirty_entry *range,
                             bool include_same_queue)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (!entry_storage_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      const bool same_queue = e.producer_queue == queue;
      const bool superseded =
         same_queue
            ? include_same_queue
            : (entry_producer_retired(dev, &e) ||
               queue_observed_covers_producer(queue, &e));
      if (!superseded) {
         items[out++] = e;
         continue;
      }
      if (entry_storage_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dynarray_mark_discarded_superseded(
   struct hk_device *dev, struct util_dynarray *arr,
   const struct hk_queue *queue,
   const struct hk_g17p_storage_dirty_entry *range)
{
   if (arr->size == 0)
      return;

   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach(arr, struct hk_g17p_storage_dirty_entry, e) {
      if ((e->reset_only && e->layout_hidden) || !entry_overlaps(e, range))
         continue;
      if (e->force_flush || !e->image ||
          __atomic_load_n(&e->image->g17p_storage_has_va_alias,
                          __ATOMIC_ACQUIRE) != 0 ||
          entry_has_buf_alias(e) ||
          !image_can_trust_cross_cb_uncomp(e->image))
         continue;

      const bool same_queue = e->producer_queue == queue;
      const bool superseded =
         same_queue || entry_producer_retired(dev, e) ||
         queue_observed_covers_producer(queue, e);
      if (!superseded)
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(e, range, pieces);
      for (unsigned p = 0; p < n_pieces; ++p) {
         util_dynarray_append_typed(&extras,
                                    struct hk_g17p_storage_dirty_entry,
                                    pieces[p]);
      }

      const uint32_t mip0 = MAX2(e->base_mip, range->base_mip);
      const uint32_t mip1 =
         MIN2(e->base_mip + e->mip_count, range->base_mip + range->mip_count);
      const uint32_t layer0 = MAX2(e->base_layer, range->base_layer);
      const uint32_t layer1 = MIN2(e->base_layer + e->layer_count,
                                   range->base_layer + range->layer_count);
      e->base_mip = (uint16_t)mip0;
      e->mip_count = (uint16_t)(mip1 - mip0);
      e->base_layer = (uint16_t)layer0;
      e->layer_count = (uint16_t)(layer1 - layer0);
      e->reset_only = true;
      e->layout_hidden = true;
   }

   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry,
                                    *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dev_supersede_overlapping(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          const struct hk_queue *queue,
                          const struct hk_g17p_storage_dirty_entry *tagged,
                          bool target_is_dirty)
{
   dynarray_subtract_superseded(dev, &dev_st->dirty, queue, tagged,
                                !target_is_dirty);
   dynarray_subtract_superseded(dev, &dev_st->dormant, queue, tagged,
                                target_is_dirty);
   if (!target_is_dirty && tagged->image &&
       !dev_dirty_contains_image(dev_st, tagged->image))
      p_atomic_set(&tagged->image->g17p_storage_dev_dirty, 0);
}

static bool
entry_has_live_foreign_overlap_slice(
   struct hk_device *dev, const struct hk_g17p_storage_dirty_entry *items,
   size_t start, size_t end, const struct hk_queue *queue,
   const struct hk_g17p_storage_dirty_entry *e)
{
   for (size_t j = start; j < end; ++j) {
      const struct hk_g17p_storage_dirty_entry *other = &items[j];
      if (other->producer_queue == queue)
         continue;
      if (!entry_storage_overlaps(other, e) &&
          !(!entries_same_storage(other, e) && entry_va_overlaps(other, e)))
         continue;
      if (!entry_producer_retired(dev, other) &&
          !queue_observed_covers_producer(queue, other))
         return true;
   }
   return false;
}

static void
subtract_live_foreign_slice(struct hk_device *dev,
                            const struct hk_g17p_storage_dirty_entry *items,
                            size_t count, const struct hk_queue *queue,
                            const struct hk_g17p_storage_dirty_entry *uw,
                            struct util_dynarray *rem)
{
   for (size_t j = 0; j < count && rem->size != 0; ++j) {
      const struct hk_g17p_storage_dirty_entry *other = &items[j];
      if (other->producer_queue == queue)
         continue;
      const bool same_storage = entry_storage_overlaps(other, uw);
      const bool diff_va =
         !same_storage && !entries_same_storage(other, uw) &&
         entry_va_overlaps(other, uw);
      if (!same_storage && !diff_va)
         continue;
      if (entry_producer_retired(dev, other) ||
          queue_observed_covers_producer(queue, other))
         continue;
      struct hk_g17p_storage_dirty_entry sub = same_storage ? *other : *uw;
      sub.image = uw->image;
      dynarray_subtract_range(rem, &sub, false, NULL, false);
   }
}

static bool
entry_overlaps_any_in(const struct hk_g17p_storage_dirty_entry *e,
                      const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_overlaps(e, r))
         return true;
   }
   return false;
}

static bool
entry_storage_overlaps_any_in(const struct hk_g17p_storage_dirty_entry *e,
                              const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_storage_overlaps(e, r))
         return true;
   }
   return false;
}

static bool
uncomp_writes_overlap_kinds(const struct hk_g17p_storage_dirty_entry *e,
                            const struct util_dynarray *uncomp_writes,
                            uint32_t *reset_mask_out,
                            uint32_t *decomp_mask_out)
{
   bool any = false;
   uint32_t reset_mask = 0u;
   uint32_t decomp_mask = 0u;
   const uint32_t e_end = (uint32_t)e->base_mip + e->mip_count;
   util_dynarray_foreach(uncomp_writes, struct hk_g17p_storage_dirty_entry, r) {
      uint32_t hit_mask = 0u;
      if (entry_storage_overlaps(e, r)) {
         const uint32_t r_end = (uint32_t)r->base_mip + r->mip_count;
         const uint32_t lo = MAX2((uint32_t)e->base_mip, (uint32_t)r->base_mip);
         const uint32_t hi = MIN2(e_end, r_end);
         if (lo < hi)
            hit_mask = mip_range_bitmask(lo, hi - lo);
         any = true;
      } else if (!entries_same_storage(e, r) && entry_va_overlaps(e, r)) {
         hit_mask = mip_range_bitmask(e->base_mip, e->mip_count);
         any = true;
      } else {
         continue;
      }
      if (r->reset_only)
         reset_mask |= hit_mask;
      else
         decomp_mask |= hit_mask;
   }
   if (reset_mask_out)
      *reset_mask_out = reset_mask;
   if (decomp_mask_out)
      *decomp_mask_out = decomp_mask;
   return any;
}

static bool
entry_blocked_by_foreign(struct hk_device *dev,
                         const struct hk_g17p_storage_dirty_entry *cur_items,
                         size_t cur_out, size_t cur_idx, size_t cur_count,
                         const struct util_dynarray *other_arr,
                         const struct hk_queue *queue,
                         const struct hk_g17p_storage_dirty_entry *e)
{
   if (entry_has_live_foreign_overlap_slice(dev, cur_items, 0, cur_out, queue,
                                            e) ||
       entry_has_live_foreign_overlap_slice(dev, cur_items, cur_idx + 1,
                                            cur_count, queue, e))
      return true;
   if (other_arr && other_arr->size != 0) {
      const struct hk_g17p_storage_dirty_entry *other_items = other_arr->data;
      const size_t other_count = util_dynarray_num_elements(
         other_arr, struct hk_g17p_storage_dirty_entry);
      if (entry_has_live_foreign_overlap_slice(dev, other_items, 0, other_count,
                                               queue, e))
         return true;
   }
   return false;
}

static bool
prep_covers_entry(const struct util_dynarray *prep,
                  const struct hk_g17p_storage_dirty_entry *target)
{
   if (!prep || prep->size == 0)
      return false;
   util_dynarray_foreach(prep, struct hk_g17p_storage_dirty_entry, p) {
      if (entry_storage_covers(p, target) &&
          (!p->reset_only || target->reset_only))
         return true;
   }
   return false;
}

static void
prep_add_storage_entry(struct util_dynarray *prep_out,
                       const struct hk_g17p_storage_dirty_entry *e)
{
   if (!prep_out || prep_covers_entry(prep_out, e))
      return;
   if (!e->reset_only) {
      struct hk_g17p_storage_dirty_entry *items = prep_out->data;
      const size_t count = util_dynarray_num_elements(
         prep_out, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      struct util_dynarray extras = UTIL_DYNARRAY_INIT;
      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry p = items[i];
         if (!p.reset_only || !entry_storage_overlaps(&p, e)) {
            items[out++] = p;
            continue;
         }
         if (entry_storage_covers(e, &p))
            continue;
         struct hk_g17p_storage_dirty_entry pieces[4];
         const unsigned n_pieces = dirty_entry_subtract_2d(&p, e, pieces);
         if (n_pieces > 0) {
            items[out++] = pieces[0];
            for (unsigned k = 1; k < n_pieces; ++k) {
               util_dynarray_append_typed(
                  &extras, struct hk_g17p_storage_dirty_entry, pieces[k]);
            }
         }
      }
      prep_out->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (extras.size != 0) {
         util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
            util_dynarray_append_typed(
               prep_out, struct hk_g17p_storage_dirty_entry, *ep);
      }
      util_dynarray_fini(&extras);
   }
   dynarray_add_entry(prep_out, e);
}

static void
emit_uncomp_write_prep(struct util_dynarray *prep_out,
                       const struct hk_g17p_storage_dirty_entry *uw)
{
   if (!uw->image ||
       image_range_meta_uncomp_safe(uw->image, uw->base_mip, uw->mip_count,
                                    uw->base_layer, uw->layer_count) ||
       prep_covers_entry(prep_out, uw))
      return;
   struct hk_g17p_storage_dirty_entry prep_e = *uw;
   prep_e.producer_queue = NULL;
   prep_e.producer_point = 0;
   prep_e.producer_submit_id = 0;
   /* Never emit a destructive CB-head metadata-only reset once VA-aliased: if
    * an identical compressed sibling bound between record and submit and is
    * live/read earlier in this CB, a full decompress preserves its pixels while
    * leaving tile_uncompressed metadata valid for the later write. (A narrow
    * late-bound non-identical alias read earlier via update-after-bind remains
    * outside CB-head recovery; see range_can_elide_barrier().) */
   prep_e.reset_only =
      uw->reset_only &&
      __atomic_load_n(&uw->image->g17p_storage_has_va_alias,
                      __ATOMIC_ACQUIRE) == 0;
   prep_e.covered_by_intra_cb = false;
   if (prep_out) {
      if (!prep_e.reset_only) {
         dynarray_subtract_range(prep_out, &prep_e, false, NULL,
                                 true /* only_reset_only */);
      }
      dynarray_add_entry(prep_out, &prep_e);
   }
   uint32_t miss_mask = 0u;
   for (uint32_t i = 0; i < uw->mip_count; ++i) {
      const uint32_t lvl = uw->base_mip + i;
      if (lvl < 32 &&
          !image_range_meta_uncomp_safe(uw->image, lvl, 1, uw->base_layer,
                                        uw->layer_count))
         miss_mask |= BITFIELD_BIT(lvl);
   }
   image_note_skip_miss_mask(uw->image, miss_mask, prep_e.reset_only);
   image_set_uncomp_mips_and_siblings_locked(
      uw->image, uw->base_mip, uw->mip_count, uw->base_layer, uw->layer_count);
}

static bool
entry_overlaps_or_va_alias_any(const struct hk_g17p_storage_dirty_entry *e,
                               const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_storage_overlaps(e, r))
         return true;
      if (!entries_same_storage(e, r) && entry_va_overlaps(e, r))
         return true;
   }
   return false;
}

static bool
intra_cb_covers_entry(const struct hk_g17p_storage_dirty_entry *d,
                      const struct util_dynarray *prep_out,
                      size_t prep_intra_start,
                      const struct util_dynarray *intra_cb_out)
{
   if (prep_out) {
      const struct hk_g17p_storage_dirty_entry *items = prep_out->data;
      const size_t count = util_dynarray_num_elements(
         prep_out, struct hk_g17p_storage_dirty_entry);
      for (size_t i = prep_intra_start; i < count; ++i) {
         if (entry_covers(&items[i], d) &&
             (!items[i].reset_only || d->reset_only))
            return true;
      }
   }
   if (intra_cb_out) {
      util_dynarray_foreach(intra_cb_out,
                            struct hk_g17p_storage_intra_cb_entry, ic) {
         if (entry_covers(&ic->entry, d) &&
             (!ic->entry.reset_only || d->reset_only))
            return true;
      }
   }
   return false;
}

static void
apply_discard_before_storage_entry(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   const struct hk_queue *queue,
   const struct hk_g17p_storage_dirty_entry *disc,
   const struct util_dynarray *exclude_a,
   const struct util_dynarray *exclude_b)
{
   const bool ov_a =
      exclude_a && exclude_a->size != 0 &&
      entry_overlaps_any_in(disc, exclude_a);
   const bool ov_b =
      exclude_b && exclude_b->size != 0 &&
      entry_overlaps_any_in(disc, exclude_b);
   if (!ov_a && !ov_b) {
      dynarray_mark_discarded_superseded(dev, &dev_st->dirty, queue, disc);
      dynarray_mark_discarded_superseded(dev, &dev_st->dormant, queue, disc);
      return;
   }

   struct util_dynarray rem = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry, *disc);
   if (ov_a) {
      util_dynarray_foreach(exclude_a, struct hk_g17p_storage_dirty_entry, ex) {
         if (entry_overlaps(ex, disc))
            dynarray_subtract_range(&rem, ex, false, NULL, false);
      }
   }
   if (ov_b && rem.size != 0) {
      util_dynarray_foreach(exclude_b, struct hk_g17p_storage_dirty_entry, ex) {
         if (entry_overlaps(ex, disc))
            dynarray_subtract_range(&rem, ex, false, NULL, false);
      }
   }
   util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, piece) {
      dynarray_mark_discarded_superseded(dev, &dev_st->dirty, queue, piece);
      dynarray_mark_discarded_superseded(dev, &dev_st->dormant, queue, piece);
   }
   util_dynarray_fini(&rem);
}

void
hk_g17p_storage_dev_apply_cmd_state_full(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   struct hk_queue *queue, uint64_t submit_id,
   const struct vk_queue_submit *submit,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out, struct util_dynarray *intra_cb_out)
{
   /* 0. Absorb this submit's semaphore waits into `queue`'s observed vector
    * clock so earlier cross-queue waits and transitive chains (Q0->Q1->Q2)
    * remain visible across subsequent submits on `queue`. */
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);

   /* 1. Apply VA evictions occurring before this CB's first storage shader or
    * uncompressed write so invalidated aliases are not decompressed by prep. */
   if (cmd_evict_vas_before_active(dev_st, cmd_st)) {
      util_dynarray_foreach(&cmd_st->evict_vas_before_storage,
                            struct hk_g17p_storage_va_range, vr) {
         const uint32_t ev = dev_evict_alias_va_ex(dev_st, vr);
         if (ev)
            p_atomic_add(&dev_st->stats.alias_evicts, ev);
      }
   }

   /* 2. Apply explicit cleans/resets occurring before the first storage shader
    * or uncompressed write (e.g. ImageMemoryBarrier2 UNDEFINED or
    * COLOR_ATTACHMENT->GENERAL at the start of this CB). Cover identical
    * compressed siblings with exact mip/layer subtraction so a clean/reset on
    * sibling S clears S and I on that subresource without dropping other mips. */
   util_dynarray_foreach(&cmd_st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, cl) {
      const bool had_dev_dirty =
         entry_storage_overlaps_any_in(cl, &dev_st->dirty) ||
         entry_storage_overlaps_any_in(cl, &dev_st->dormant);
      struct util_dynarray removed_dirty = UTIL_DYNARRAY_INIT;
      struct util_dynarray removed_dormant = UTIL_DYNARRAY_INIT;
      dynarray_subtract_storage_range(&dev_st->dirty, cl, &removed_dirty);
      dynarray_subtract_storage_range(&dev_st->dormant, cl, &removed_dormant);
      if (cl->image) {
         if (!had_dev_dirty &&
             !cmd_dirty_overlaps(cmd_st, cl->image, cl->base_mip, cl->mip_count,
                                 cl->base_layer, cl->layer_count))
            image_clear_skip_miss(cl->image, cl->base_mip, cl->mip_count);
         image_set_uncomp_mips_and_siblings_locked(
            cl->image, cl->base_mip, cl->mip_count, cl->base_layer,
            cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
      util_dynarray_foreach(&removed_dirty, struct hk_image *, img_p) {
         if (!dev_dirty_contains_image(dev_st, *img_p))
            p_atomic_set(&(*img_p)->g17p_storage_dev_dirty, 0);
      }
      util_dynarray_foreach(&removed_dormant, struct hk_image *, img_p) {
         if (!dev_dormant_contains_image(dev_st, *img_p))
            __atomic_store_n(&(*img_p)->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
      util_dynarray_fini(&removed_dirty);
      util_dynarray_fini(&removed_dormant);
   }

   /* 2a. What its barriers exposed to its own storage shaders. Runs BEFORE
    * Step 2b so an untrimmed deferred UNDEFINED discard in this CB keeps the
    * converted prior-frame device entry hidden (preventing a CB-head
    * reset_only prep that would run before earlier reads of prior-frame
    * contents in this CB, while the CB's own st->dirty handles the
    * post-discard flush in place). */
   util_dynarray_foreach(&cmd_st->exposed, struct hk_g17p_storage_dirty_entry,
                         ex) {
      dynarray_set_layout_hidden(&dev_st->dirty, ex, false);
   }

   /* 2b. Apply deferred UNDEFINED discards occurring before this CB's first
    * storage shader or overlapping skipped-barrier guard: convert overlapping
    * superseded device-dirty and dormant entries to reset_only + layout_hidden
    * (splitting partial overlaps exactly, leaving live foreign-queue and
    * aliased entries untouched, and never marking uncomp_mips because no
    * metadata reset has executed).
    * Invariant: a converted entry must never trigger a CB-head reset_only prep
    * for this same CB. Exclude cmd_st->uncomp_writes from untrimmed discards,
    * and exclude both cmd_st->exposed and cmd_st->uncomp_writes from trimmed
    * discards (which have no in-CB st->dirty entry to flush in place) so those
    * ranges remain unconverted and receive a safe full decompress prep. */
   util_dynarray_foreach(&cmd_st->discard_before_storage,
                         struct hk_g17p_storage_dirty_entry, disc) {
      apply_discard_before_storage_entry(dev, dev_st, queue, disc,
                                         &cmd_st->uncomp_writes, NULL);
   }
   util_dynarray_foreach(&cmd_st->discard_trimmed_before_storage,
                         struct hk_g17p_storage_dirty_entry, disc) {
      apply_discard_before_storage_entry(dev, dev_st, queue, disc,
                                         &cmd_st->exposed,
                                         &cmd_st->uncomp_writes);
   }

   /* 3. Flush eligible device-dirty entries before this CB executes:
    * - If this CB runs a storage shader, flush all eligible dirty entries that
    *   are not hidden from it by their layout.
    * - If this CB writes buffer memory, flush eligible buffer-aliased dirty
    *   AND dormant entries so a stale dormant render can never later be
    *   promoted and decompressed over live buffer writes.
    * - If this CB writes uncompressed to a demoted image (without having
    *   cleaned it earlier in the same CB), flush any overlapping dirty or
    *   dormant compressed entries, and emit a reset_only prep if metadata is
    *   not proven tile_uncompressed at submit time.
    *
    * Cross-queue safety:
    * - Same-queue entries are ordered in submission order on `queue`.
    * - Foreign-queue entries are head-prepped ONLY when either:
    *   (a) the producing queue already retired `producer_point`, OR
    *   (b) `queue`'s observed vector clock (from direct waits, earlier submits
    *       on `queue`, or transitive chains) covers `producer_point`.
    * Unrelated wait semaphores never authorize touching another queue's
    * in-flight compressed render. */
   const bool has_uncomp_writes = cmd_st->uncomp_writes.size != 0;
   const bool has_force_flush =
      p_atomic_read(&dev_st->force_flush_count) != 0;
   if (dev_st->dirty.size != 0 &&
       (cmd_st->uses_storage_shader || cmd_st->writes_buffer_mem ||
        has_uncomp_writes || has_force_flush)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      struct util_dynarray flushed_imgs = UTIL_DYNARRAY_INIT;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         uint32_t reset_miss_mask = 0u;
         uint32_t decomp_miss_mask = 0u;
         const bool need_for_uncomp =
            has_uncomp_writes &&
            uncomp_writes_overlap_kinds(&e, &cmd_st->uncomp_writes,
                                        &reset_miss_mask, &decomp_miss_mask);
         const bool need_flush =
            e.force_flush ||
            (cmd_st->uses_storage_shader && !entry_is_hidden(&e)) ||
            (cmd_st->writes_buffer_mem && entry_has_buf_alias(&e)) ||
            need_for_uncomp;
         const bool can_prep =
            need_flush &&
            (e.producer_queue == queue || entry_producer_retired(dev, &e) ||
             queue_observed_covers_producer(queue, &e));
         const bool flush_entry =
            can_prep &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (flush_entry) {
            prep_add_storage_entry(prep_out, &e);
            if (e.image) {
               util_dynarray_append_typed(&flushed_imgs, struct hk_image *,
                                          e.image);
               if (reset_miss_mask)
                  image_note_skip_miss_mask(e.image, reset_miss_mask, true);
               if (decomp_miss_mask && !e.reset_only)
                  image_note_skip_miss_mask(e.image, decomp_miss_mask, false);
               image_set_uncomp_mips_and_siblings_locked(
                  e.image, e.base_mip, e.mip_count, e.base_layer,
                  e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      util_dynarray_foreach(&flushed_imgs, struct hk_image *, img_p) {
         if (!dev_dirty_contains_image(dev_st, *img_p))
            p_atomic_set(&(*img_p)->g17p_storage_dev_dirty, 0);
      }
      util_dynarray_fini(&flushed_imgs);
   }

   if (dev_st->dormant.size != 0 &&
       (has_uncomp_writes || cmd_st->writes_buffer_mem)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      struct util_dynarray flushed_imgs = UTIL_DYNARRAY_INIT;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool need_for_buf =
            cmd_st->writes_buffer_mem && entry_has_buf_alias(&e);
         uint32_t reset_miss_mask = 0u;
         uint32_t decomp_miss_mask = 0u;
         const bool need_for_uncomp =
            has_uncomp_writes &&
            uncomp_writes_overlap_kinds(&e, &cmd_st->uncomp_writes,
                                        &reset_miss_mask, &decomp_miss_mask);
         const bool can_prep =
            (need_for_buf || need_for_uncomp) &&
            (e.producer_queue == queue || entry_producer_retired(dev, &e) ||
             queue_observed_covers_producer(queue, &e));
         if (can_prep &&
             !entry_blocked_by_foreign(dev, items, out, i, count, &dev_st->dirty,
                                       queue, &e)) {
            prep_add_storage_entry(prep_out, &e);
            if (e.image) {
               util_dynarray_append_typed(&flushed_imgs, struct hk_image *,
                                          e.image);
               if (reset_miss_mask)
                  image_note_skip_miss_mask(e.image, reset_miss_mask, true);
               if (decomp_miss_mask && !e.reset_only)
                  image_note_skip_miss_mask(e.image, decomp_miss_mask, false);
               image_set_uncomp_mips_and_siblings_locked(
                  e.image, e.base_mip, e.mip_count, e.base_layer,
                  e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      util_dynarray_foreach(&flushed_imgs, struct hk_image *, img_p) {
         if (!dev_dormant_contains_image(dev_st, *img_p))
            __atomic_store_n(&(*img_p)->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
      util_dynarray_fini(&flushed_imgs);
   }

   /* 3a. Submit-time verification for uncompressed writes / skipped clean
    * barriers: if any mip/layer is not proven tile_uncompressed at submit time
    * (e.g. invalidated by an alias/buffer bind, compressed render, or aborted
    * prior CB) and wasn't already covered by a sufficient prep in prep_out,
    * emit a prep before this CB executes, preserving uw->reset_only (true for
    * skipped UNDEFINED / uncompressed overwrites, false for skipped GENERAL
    * decompresses so live compressed pixels are decompressed rather than
    * discarded) and live foreign-queue isolation. */
   if (has_uncomp_writes) {
      const struct hk_g17p_storage_dirty_entry *dirty_items = dev_st->dirty.data;
      const size_t dirty_count = util_dynarray_num_elements(
         &dev_st->dirty, struct hk_g17p_storage_dirty_entry);
      const struct hk_g17p_storage_dirty_entry *dorm_items =
         dev_st->dormant.data;
      const size_t dorm_count = util_dynarray_num_elements(
         &dev_st->dormant, struct hk_g17p_storage_dirty_entry);
      util_dynarray_foreach(&cmd_st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (!uw->image ||
             image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                          uw->mip_count, uw->base_layer,
                                          uw->layer_count) ||
             prep_covers_entry(prep_out, uw))
            continue;
         if (entry_has_live_foreign_overlap_slice(dev, dirty_items, 0,
                                                  dirty_count, queue, uw) ||
             entry_has_live_foreign_overlap_slice(dev, dorm_items, 0,
                                                  dorm_count, queue, uw)) {
            struct util_dynarray rem = UTIL_DYNARRAY_INIT;
            util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry,
                                       *uw);
            subtract_live_foreign_slice(dev, dirty_items, dirty_count, queue,
                                        uw, &rem);
            subtract_live_foreign_slice(dev, dorm_items, dorm_count, queue, uw,
                                        &rem);
            util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry,
                                  piece) {
               emit_uncomp_write_prep(prep_out, piece);
            }
            util_dynarray_fini(&rem);
            continue;
         }
         emit_uncomp_write_prep(prep_out, uw);
      }
   }

   /* 3b. Update-after-bind / VK_EXT_descriptor_buffer intra-CB dormant check:
    * if this CB rendered (or UNDEFINED-reset) an image while dormant and later
    * in the same CB executed a storage shader, and an application STORAGE_BIT
    * VkImageView was created between recording and vkQueueSubmit, emit an
    * intra-CB decompress strictly before the storage shader stream (or pre-CB
    * when after_cs == NULL). Zero overhead while storage_view_created == 0. */
   const size_t prep_intra_start =
      prep_out ? util_dynarray_num_elements(prep_out,
                                            struct hk_g17p_storage_dirty_entry)
               : 0;
   util_dynarray_foreach(&cmd_st->dormant_intra_cb,
                         struct hk_g17p_storage_intra_cb_entry, ic) {
      if (!ic->entry.image)
         continue;
      if (__atomic_load_n(&ic->entry.image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) == 0)
         continue;
      if (ic->entry.reset_only &&
          image_range_meta_uncomp_safe(ic->entry.image, ic->entry.base_mip,
                                       ic->entry.mip_count,
                                       ic->entry.base_layer,
                                       ic->entry.layer_count))
         continue;
      if (ic->after_cs == NULL) {
         if (prep_out)
            dynarray_add_entry(prep_out, &ic->entry);
         image_set_uncomp_mips_and_siblings_locked(
            ic->entry.image, ic->entry.base_mip, ic->entry.mip_count,
            ic->entry.base_layer, ic->entry.layer_count);
      } else if (intra_cb_out) {
         util_dynarray_append_typed(intra_cb_out,
                                    struct hk_g17p_storage_intra_cb_entry, *ic);
         image_set_uncomp_mips_and_siblings_locked(
            ic->entry.image, ic->entry.base_mip, ic->entry.mip_count,
            ic->entry.base_layer, ic->entry.layer_count);
      }
   }

   /* 4. Apply post-storage VA evictions, cleans, and in-CB decompress counts
    * (deferred from record time so aborted/unsubmitted CBs never mutate image
    * uncomp_mips or demotion state). */
   if (cmd_evict_vas_after_active(dev_st, cmd_st)) {
      util_dynarray_foreach(&cmd_st->evict_vas_after,
                            struct hk_g17p_storage_va_range, vr) {
         const uint32_t ev = dev_evict_alias_va_ex(dev_st, vr);
         if (ev)
            p_atomic_add(&dev_st->stats.alias_evicts, ev);
      }
   }

   util_dynarray_foreach(&cmd_st->clean_after,
                         struct hk_g17p_storage_dirty_entry, cl) {
      const bool had_dev_dirty =
         entry_storage_overlaps_any_in(cl, &dev_st->dirty) ||
         entry_storage_overlaps_any_in(cl, &dev_st->dormant);
      struct util_dynarray removed_dirty = UTIL_DYNARRAY_INIT;
      struct util_dynarray removed_dormant = UTIL_DYNARRAY_INIT;
      dynarray_subtract_storage_range(&dev_st->dirty, cl, &removed_dirty);
      dynarray_subtract_storage_range(&dev_st->dormant, cl, &removed_dormant);
      if (cl->image) {
         if (!had_dev_dirty &&
             !entry_storage_overlaps_any_in(cl, &cmd_st->clean_before_storage) &&
             !entry_storage_overlaps_any_in(cl, &cmd_st->uncomp_writes) &&
             !cmd_dirty_overlaps(cmd_st, cl->image, cl->base_mip, cl->mip_count,
                                 cl->base_layer, cl->layer_count))
            image_clear_skip_miss(cl->image, cl->base_mip, cl->mip_count);
         image_set_uncomp_mips_and_siblings_locked(
            cl->image, cl->base_mip, cl->mip_count, cl->base_layer,
            cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
      util_dynarray_foreach(&removed_dirty, struct hk_image *, img_p) {
         if (!dev_dirty_contains_image(dev_st, *img_p))
            p_atomic_set(&(*img_p)->g17p_storage_dev_dirty, 0);
      }
      util_dynarray_foreach(&removed_dormant, struct hk_image *, img_p) {
         if (!dev_dormant_contains_image(dev_st, *img_p))
            __atomic_store_n(&(*img_p)->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
      util_dynarray_fini(&removed_dirty);
      util_dynarray_fini(&removed_dormant);
   }

   /* All decompress append sites also populate clean_after (which is evicted
    * if a later alias write in the same CB overwrites metadata), so only
    * update decompress counts here without restoring evicted uncomp_mips. */
   util_dynarray_foreach(&cmd_st->decompresses,
                         struct hk_g17p_storage_dirty_entry, dec) {
      if (dec->image)
         note_decompress_count(dev_st, dec->image);
   }

   /* 4a. What its barriers exposed to later CBs. */
   util_dynarray_foreach(&cmd_st->exposing, struct hk_g17p_storage_dirty_entry,
                         ex) {
      dynarray_set_layout_hidden(&dev_st->dirty, ex, false);
   }

   /* 4b. Count the decompresses that demoted images avoided. An image that is
    * still exposed at the end may be used by a later CB, and an external
    * signal drains even hidden images. */
   if (cmd_st->uses.size != 0) {
      const bool external = hk_g17p_storage_submit_has_external_signal(submit);
      util_dynarray_foreach(&cmd_st->uses, struct hk_g17p_storage_use, u) {
         const bool pending = u->exposed || (external && u->rendered);
         update_demotion(dev_st, u->image, u->exposures + (pending ? 1 : 0),
                         u->sweeps);
      }
   }

   /* 5. Merge active entries left dirty at the end of this CB into device
    * state, tagged with the producing queue and submit token. Clear
    * uncomp_mips here as well so re-submitting a pre-demotion or
    * SIMULTANEOUS_USE CB accurately reflects compressed metadata. */
   const uint64_t pending_point = queue ? UINT64_MAX : 0;
   util_dynarray_foreach(&cmd_st->dirty, struct hk_g17p_storage_dirty_entry, d) {
      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;
      const bool skip_reset =
         tagged.reset_only && !tagged.dirty_in_cb && d->image &&
         image_range_meta_uncomp_safe(d->image, d->base_mip, d->mip_count,
                                      d->base_layer, d->layer_count) &&
         !entry_storage_overlaps_any_in(&tagged, &dev_st->dirty) &&
         !entry_storage_overlaps_any_in(&tagged, &dev_st->dormant);
      if (skip_reset)
         continue;
      tagged.dirty_in_cb = false;
      if (tagged.reset_only) {
         /* A same-queue UNDEFINED discard makes earlier same-queue compressed
          * renders over this subresource dead, so subtract them before adding
          * the reset_only entry (allowing reset_only_mips to be set and
          * avoiding a wasted full decompress on a later CB). Live foreign-queue
          * entries remain untouched. */
         dynarray_subtract_superseded(dev, &dev_st->dirty, queue, &tagged,
                                      true);
      }
      dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
      dynarray_set_layout_hidden(&dev_st->dirty, &tagged, tagged.layout_hidden);
      dynarray_add_entry(&dev_st->dirty, &tagged);
      if (d->image) {
         image_clear_uncomp_mips_and_siblings_locked(
            d->image, d->base_mip, d->mip_count, d->base_layer, d->layer_count);
         if (tagged.reset_only && d->base_layer == 0 &&
             d->layer_count >= d->image->vk.array_layers) {
            const uint32_t ro_mask =
               mip_range_bitmask(d->base_mip, d->mip_count);
            if (ro_mask) {
               bool has_full = false;
               util_dynarray_foreach(&dev_st->dirty,
                                     struct hk_g17p_storage_dirty_entry, e) {
                  if (!e->reset_only && entry_storage_overlaps(e, &tagged)) {
                     has_full = true;
                     break;
                  }
               }
               if (!has_full) {
                  util_dynarray_foreach(&dev_st->dormant,
                                        struct hk_g17p_storage_dirty_entry, e) {
                     if (!e->reset_only && entry_storage_overlaps(e, &tagged)) {
                        has_full = true;
                        break;
                     }
                  }
               }
               if (!has_full)
                  __atomic_fetch_or(&d->image->g17p_storage_reset_only_mips,
                                    ro_mask, __ATOMIC_RELEASE);
            }
         }
         p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
      }
   }

   /* 5a. Re-verify trimmed deferred UNDEFINED ranges that survived to CB end
    * (neither rendered nor cleaned nor exposed to an in-CB storage shader):
    * in the steady state image_range_meta_uncomp_safe() is still true (zero
    * cost). If metadata was invalidated between record and submit (e.g.
    * vkCopyMemoryToImageEXT or a late-bound alias) and not already covered by
    * prep_out or dev_st->dirty/dormant, materialize a reset_only entry in
    * dev_st->dirty so subsequent CBs reset metadata before storage access. */
   util_dynarray_foreach(&cmd_st->deferred_undef_trimmed,
                         struct hk_g17p_storage_dirty_entry, tr) {
      if (!tr->image ||
          image_range_meta_uncomp_safe(tr->image, tr->base_mip, tr->mip_count,
                                       tr->base_layer, tr->layer_count) ||
          prep_covers_entry(prep_out, tr))
         continue;

      struct hk_g17p_storage_dirty_entry tagged = *tr;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.reset_only = true;
      tagged.dirty_in_cb = false;
      tagged.covered_by_intra_cb = false;

      if (entry_storage_overlaps_any_in(&tagged, &dev_st->dirty) ||
          entry_storage_overlaps_any_in(&tagged, &dev_st->dormant) ||
          (prep_out && entry_storage_overlaps_any_in(&tagged, prep_out))) {
         struct util_dynarray rem = UTIL_DYNARRAY_INIT;
         util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry,
                                    tagged);
         util_dynarray_foreach(&dev_st->dirty,
                               struct hk_g17p_storage_dirty_entry, e) {
            if (entry_storage_overlaps(e, &tagged))
               dynarray_subtract_storage_range(&rem, e, NULL);
         }
         util_dynarray_foreach(&dev_st->dormant,
                               struct hk_g17p_storage_dirty_entry, e) {
            if (entry_storage_overlaps(e, &tagged))
               dynarray_subtract_storage_range(&rem, e, NULL);
         }
         if (prep_out) {
            util_dynarray_foreach(prep_out,
                                  struct hk_g17p_storage_dirty_entry, e) {
               if (entry_storage_overlaps(e, &tagged))
                  dynarray_subtract_storage_range(&rem, e, NULL);
            }
         }
         util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r) {
            dynarray_add_entry(&dev_st->dirty, r);
            if (r->base_layer == 0 &&
                r->layer_count >= tr->image->vk.array_layers) {
               const uint32_t ro_mask =
                  mip_range_bitmask(r->base_mip, r->mip_count);
               if (ro_mask) {
                  bool has_full = false;
                  util_dynarray_foreach(&dev_st->dirty,
                                        struct hk_g17p_storage_dirty_entry, e) {
                     if (!e->reset_only && entry_storage_overlaps(e, r)) {
                        has_full = true;
                        break;
                     }
                  }
                  if (!has_full) {
                     util_dynarray_foreach(&dev_st->dormant,
                                           struct hk_g17p_storage_dirty_entry,
                                           e) {
                        if (!e->reset_only && entry_storage_overlaps(e, r)) {
                           has_full = true;
                           break;
                        }
                     }
                  }
                  if (!has_full)
                     __atomic_fetch_or(&tr->image->g17p_storage_reset_only_mips,
                                       ro_mask, __ATOMIC_RELEASE);
               }
            }
            p_atomic_set(&tr->image->g17p_storage_dev_dirty, 1);
         }
         util_dynarray_fini(&rem);
      } else {
         dynarray_add_entry(&dev_st->dirty, &tagged);
         if (tagged.base_layer == 0 &&
             tagged.layer_count >= tr->image->vk.array_layers) {
            const uint32_t ro_mask =
               mip_range_bitmask(tagged.base_mip, tagged.mip_count);
            if (ro_mask)
               __atomic_fetch_or(&tr->image->g17p_storage_reset_only_mips,
                                 ro_mask, __ATOMIC_RELEASE);
         }
         p_atomic_set(&tr->image->g17p_storage_dev_dirty, 1);
      }
   }

   /* 6. Process dormant compressed writes recorded before a STORAGE_BIT view
    * existed using a SEQ_CST Dekker store-load pair with
    * hk_g17p_storage_note_storage_view():
    *   A1: store ever_compressed = 1 (SEQ_CST)
    *   A2: load storage_view_created (SEQ_CST)
    * If a STORAGE_BIT view now exists, promote directly into dev_st->dirty
    * (unless already decompressed in-place by Step 3b and not re-dirtied);
    * otherwise keep in dev_st->dormant with zero decompress/drain overhead. */
   util_dynarray_foreach(&cmd_st->dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, d) {
      if (!d->image)
         continue;
      if (d->covered_by_intra_cb &&
          __atomic_load_n(&d->image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) != 0 &&
          intra_cb_covers_entry(d, prep_out, prep_intra_start, intra_cb_out))
         continue;

      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;

      __atomic_store_n(&d->image->g17p_storage_ever_compressed, 1u,
                       __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&d->image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) != 0) {
         const bool skip_reset =
            tagged.reset_only &&
            image_range_meta_uncomp_safe(d->image, d->base_mip, d->mip_count,
                                         d->base_layer, d->layer_count);
         if (!skip_reset) {
            image_clear_uncomp_mips_and_siblings_locked(
               d->image, d->base_mip, d->mip_count, d->base_layer,
               d->layer_count);
            dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
            dynarray_add_entry(&dev_st->dirty, &tagged);
            p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
         }
      } else {
         image_clear_uncomp_mips_and_siblings_locked(
            d->image, d->base_mip, d->mip_count, d->base_layer, d->layer_count);
         dev_supersede_overlapping(dev, dev_st, queue, &tagged, false);
         dynarray_add_entry(&dev_st->dormant, &tagged);
      }
   }

   dev_sync_dirty_count(dev_st);
   dev_sync_dormant_count(dev_st);
}

void
hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_full(NULL, dev_st, queue, 0, NULL,
                                            cmd_st, prep_out, NULL);
}

static void
dev_drain_queue_dirty_dev(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          struct hk_queue *queue, bool buf_alias_only,
                          bool keep_hidden, struct util_dynarray *post_prep_out)
{
   if (dev_st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool match =
            e.producer_queue == queue &&
            (!buf_alias_only || entry_has_buf_alias(&e)) &&
            !(keep_hidden && entry_is_hidden(&e)) &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (match) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips_and_siblings_locked(
                  e.image, e.base_mip, e.mip_count, e.base_layer,
                  e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (post_prep_out) {
         util_dynarray_foreach(post_prep_out, struct hk_g17p_storage_dirty_entry,
                               e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
      dev_sync_dirty_count(dev_st);
   }

   /* Always drain buffer-aliased dormant entries produced by `queue` so stale
    * dormant renders can never outlive the submit and later decompress over
    * live aliased buffer writes (non-buffer-aliased dormant entries stay
    * zero-overhead). */
   if (dev_st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      bool drained_dormant = false;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         if (e.producer_queue == queue && entry_has_buf_alias(&e) &&
             !entry_blocked_by_foreign(dev, items, out, i, count,
                                       &dev_st->dirty, queue, &e)) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips_and_siblings_locked(
                  e.image, e.base_mip, e.mip_count, e.base_layer,
                  e.layer_count);
            }
            drained_dormant = true;
         } else {
            items[out++] = e;
         }
      }
      if (drained_dormant) {
         dev_st->dormant.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
         if (post_prep_out) {
            util_dynarray_foreach(post_prep_out,
                                  struct hk_g17p_storage_dirty_entry, e) {
               if (e->image && !dev_dormant_contains_image(dev_st, e->image)) {
                  __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                   __ATOMIC_RELEASE);
               }
            }
         }
         dev_sync_dormant_count(dev_st);
      }
   }
}

void
hk_g17p_storage_dev_drain_queue_dirty_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   bool buf_alias_only, struct util_dynarray *post_prep_out)
{
   dev_drain_queue_dirty_dev(NULL, dev_st, queue, buf_alias_only, false,
                             post_prep_out);
}

void
hk_g17p_storage_dev_drain_queue_dirty(struct hk_g17p_storage_dev_state *dev_st,
                                      struct hk_queue *queue,
                                      struct util_dynarray *post_prep_out)
{
   hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, queue, false,
                                            post_prep_out);
}

void
hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, NULL, cmd_st, prep_out);
}

void
hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                           bool kick)
{
   memset(&queue->g17p_storage, 0, sizeof(queue->g17p_storage));
   queue->g17p_storage.pool = VK_NULL_HANDLE;
   queue->g17p_storage.slots = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.observed = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.is_kick = kick;
   if (dev && dev->g17p_storage_decomp.initialized) {
      queue->g17p_storage.queue_id = __atomic_add_fetch(
         &dev->g17p_storage_decomp.next_queue_id, 1u, __ATOMIC_RELAXED);
      if (!kick) {
         queue->g17p_storage.counted = true;
         p_atomic_inc(&dev->g17p_storage_decomp.created_queue_count);
      }
   }
}

void
hk_g17p_storage_queue_mark_internal(struct hk_device *dev,
                                    struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized && queue &&
       queue->g17p_storage.counted) {
      queue->g17p_storage.counted = false;
      p_atomic_dec(&dev->g17p_storage_decomp.created_queue_count);
   }
}

void
hk_g17p_storage_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized) {
      struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
      if (queue->g17p_storage.counted) {
         queue->g17p_storage.counted = false;
         p_atomic_dec(&st->created_queue_count);
      }
      /* vk_queue_finish() already drained all work on this queue: detach
       * producer_queue pointers and drop clocks for this queue from
       * sync_signals so remaining queues see it as retired. */
      simple_mtx_lock(&st->lock);
      if (st->sync_signals.size != 0) {
         struct hk_g17p_storage_sync_signal *sigs = st->sync_signals.data;
         const size_t scount = util_dynarray_num_elements(
            &st->sync_signals, struct hk_g17p_storage_sync_signal);
         size_t sout = 0;
         for (size_t i = 0; i < scount; ++i) {
            if (sigs[i].owner_queue == queue)
               sigs[i].owner_queue = NULL;
            struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
            const size_t ccount = util_dynarray_num_elements(
               &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
            size_t cout = 0;
            for (size_t k = 0; k < ccount; ++k) {
               if (clks[k].queue != queue)
                  clks[cout++] = clks[k];
            }
            sigs[i].clocks.size =
               cout * sizeof(struct hk_g17p_storage_queue_clock);
            if (cout == 0) {
               util_dynarray_fini(&sigs[i].clocks);
               continue;
            }
            sigs[sout++] = sigs[i];
         }
         st->sync_signals.size =
            sout * sizeof(struct hk_g17p_storage_sync_signal);
      }
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry,
                            e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      simple_mtx_unlock(&st->lock);
   }
   if (queue->g17p_storage.pool != VK_NULL_HANDLE) {
      dev->vk.dispatch_table.DestroyCommandPool(
         hk_device_to_handle(dev), queue->g17p_storage.pool, NULL);
      queue->g17p_storage.pool = VK_NULL_HANDLE;
   }
   util_dynarray_fini(&queue->g17p_storage.slots);
   util_dynarray_fini(&queue->g17p_storage.observed);
}

struct hk_g17p_storage_prep_item {
   VkImageType image_type;
   struct ail_layout layout;
   uint64_t base_addr;
   struct agx_bo *bo;
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
   bool reset_only;
};

struct hk_g17p_storage_splice {
   uint32_t before_cb_idx;
   uint32_t first_item;
   uint32_t item_count;
};

struct hk_g17p_storage_intra_splice {
   uint32_t cb_idx;
   struct hk_cs *after_cs;
   uint32_t first_item;
   uint32_t item_count;
};

static VkResult
acquire_prep_slot(struct hk_device *dev, struct hk_queue *queue,
                  uint32_t *slot_idx_out, VkCommandBuffer *vk_cb_out)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkDevice vk_dev = hk_device_to_handle(dev);

   if (queue->g17p_storage.pool == VK_NULL_HANDLE) {
      const VkCommandPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                  VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = queue->vk.queue_family_index,
      };
      VkResult res = disp->CreateCommandPool(vk_dev, &pool_info, NULL,
                                             &queue->g17p_storage.pool);
      if (res != VK_SUCCESS)
         return res;
   }

   uint64_t done = p_atomic_read(&queue->drm.signalled_value);
   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);

   for (size_t pass = 0; pass < 2; ++pass) {
      for (size_t i = 0; i < n_slots; ++i) {
         if (slots[i].done_point <= done) {
            slots[i].done_point = UINT64_MAX;
            /* The GPU is done with it, and the runtime never queues it: it
             * only goes into the submission that is being built here. A reset
             * through the API would wait until no queue of the application
             * flushes its parked submissions, and this can be called from
             * such a flush (vk_queue_flush_deferred()). */
            hk_reset_cmd_buffer_quiesced(
               hk_cmd_buffer_from_handle(slots[i].vk_cb), 0, false);
            *slot_idx_out = (uint32_t)i;
            *vk_cb_out = slots[i].vk_cb;
            return VK_SUCCESS;
         }
      }
      if (pass == 0 && queue->drm.syncobj) {
         uint64_t queried = 0;
         if (!drmSyncobjQuery2(dev->dev.fd, &queue->drm.syncobj, &queried, 1,
                               0) &&
             queried > done) {
            hk_queue_note_signalled(queue, queried);
            done = queried;
            continue;
         }
      }
      break;
   }

   const VkCommandBufferAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = queue->g17p_storage.pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer vk_cb = VK_NULL_HANDLE;
   VkResult res = disp->AllocateCommandBuffers(vk_dev, &alloc_info, &vk_cb);
   if (res != VK_SUCCESS)
      return res;

   const uint32_t idx = (uint32_t)util_dynarray_num_elements(
      &queue->g17p_storage.slots, struct hk_g17p_storage_prep_slot);
   util_dynarray_append_typed(&queue->g17p_storage.slots,
                        struct hk_g17p_storage_prep_slot,
                        ((struct hk_g17p_storage_prep_slot){
                           .vk_cb = vk_cb,
                           .done_point = UINT64_MAX,
                        }));
   *slot_idx_out = idx;
   *vk_cb_out = vk_cb;
   return VK_SUCCESS;
}

static VkResult
record_prep_cb(struct hk_device *dev, VkCommandBuffer vk_cb,
               const struct hk_g17p_storage_prep_item *items, uint32_t count)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VkResult res = disp->BeginCommandBuffer(vk_cb, &begin_info);
   if (res != VK_SUCCESS)
      return res;

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cb);
   /* Begun inside hk_queue_submit(), after its loss check. */
   cmd->recorded_while_lost = false;
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   /* Always execute full decompresses (!reset_only) before metadata-only
    * resets (reset_only) so a broader reset can never overwrite live
    * compressed metadata before a narrower decompress decodes it. */
   struct hk_storage_batch batch = {0};
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_prep_item *it = &items[i];
         if (it->reset_only != want_reset_only)
            continue;
         if (it->bo)
            hk_cmd_buffer_retain_bo(cmd, it->bo);
         if (!it->base_addr ||
             !emit_layout_entry(cmd, &batch, it->image_type, &it->layout,
                                it->base_addr, it->base_mip, it->mip_count,
                                it->base_layer, it->layer_count,
                                it->reset_only, 0, NULL)) {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            VkResult end_res = disp->EndCommandBuffer(vk_cb);
            return end_res != VK_SUCCESS ? end_res : VK_ERROR_UNKNOWN;
         }
      }
   }

   if (cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
   }
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_ALL);

   return disp->EndCommandBuffer(vk_cb);
}

static bool
cmd_has_g17p_storage_state(const struct hk_g17p_storage_dev_state *dev_st,
                           const struct hk_g17p_storage_cmd_state *st,
                           bool has_dev_entries)
{
   if (st->dirty.size != 0 || st->dormant_dirty.size != 0 ||
       st->dormant_intra_cb.size != 0 || st->decompresses.size != 0 ||
       st->uses.size != 0 ||
       (has_dev_entries &&
        (st->exposing.size != 0 || st->exposed.size != 0 ||
         st->discard_before_storage.size != 0 ||
         st->discard_trimmed_before_storage.size != 0)) ||
       st->clean_before_storage.size != 0 || st->clean_after.size != 0 ||
       cmd_evict_vas_before_active(dev_st, st) ||
       cmd_evict_vas_after_active(dev_st, st) || st->uses_storage_shader ||
       st->writes_buffer_mem)
      return true;
   if (st->uncomp_writes.size != 0) {
      if (has_dev_entries)
         return true;
      util_dynarray_foreach(&st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (uw->image &&
             !image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                           uw->mip_count, uw->base_layer,
                                           uw->layer_count))
            return true;
      }
   }
   if (st->deferred_undef_trimmed.size != 0) {
      util_dynarray_foreach(&st->deferred_undef_trimmed,
                            struct hk_g17p_storage_dirty_entry, tr) {
         if (tr->image &&
             !image_range_meta_uncomp_safe(tr->image, tr->base_mip,
                                           tr->mip_count, tr->base_layer,
                                           tr->layer_count))
            return true;
      }
   }
   return false;
}

bool
hk_g17p_storage_submit_has_external_signal(const struct vk_queue_submit *submit)
{
   if (!submit)
      return false;
   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      if (!sync->type || !vk_sync_type_is_drm_syncobj(sync->type))
         return true;
      const enum vk_sync_flags flags = vk_sync_get_flags(sync);
      if (flags & (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED))
         return true;
   }
   return false;
}

static uint32_t
append_prep_items(struct hk_device *dev,
                  struct hk_g17p_storage_dev_state *dev_st,
                  struct hk_queue *queue,
                  struct hk_g17p_storage_submit_ctx *ctx,
                  struct util_dynarray *all_items,
                  const struct util_dynarray *entries, bool restore_on_fail,
                  uint32_t *first_item_out)
{
   const uint32_t first_item = (uint32_t)util_dynarray_num_elements(
      all_items, struct hk_g17p_storage_prep_item);
   uint32_t added = 0;

   util_dynarray_foreach(entries, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->image)
         continue;
      const uint64_t base = hk_image_base_address(e->image, 0);
      if (!base)
         continue;
      struct hk_device_memory *mem = e->image->planes[0].mem;
      struct agx_bo *bo = mem ? mem->bo : NULL;
      if (bo)
         agx_bo_reference(bo);

      /* g17p_storage_uncomp_mips was already updated in chronological order by
       * dev_apply_cmd_state_full() (Steps 3/3a/3b) or
       * dev_drain_queue_dirty_dev() before any trailing compressed writes in
       * Steps 5/6 cleared it; do not clobber it here, and defer adaptive
       * demotion counting until submit succeeds in submit_retire(). */

      util_dynarray_append_typed(all_items, struct hk_g17p_storage_prep_item,
                                 ((struct hk_g17p_storage_prep_item){
                                    .image_type = e->image->vk.image_type,
                                    .layout = e->image->planes[0].layout,
                                    .base_addr = base,
                                    .bo = bo,
                                    .base_mip = e->base_mip,
                                    .mip_count = e->mip_count,
                                    .base_layer = e->base_layer,
                                    .layer_count = e->layer_count,
                                    .reset_only = e->reset_only,
                                 }));
      const struct hk_g17p_storage_inflight inf = {
         .id = ++dev_st->next_inflight_id,
         .image = e->image,
         .mem = mem,
         .queue = queue,
         .point = UINT64_MAX,
         .forgotten = false,
      };
      util_dynarray_append_typed(&dev_st->inflight,
                                 struct hk_g17p_storage_inflight, inf);
      util_dynarray_append_typed(&ctx->inflight_slots,
                                 struct hk_g17p_storage_inflight, inf);
      struct hk_g17p_storage_dirty_entry restore = *e;
      restore.skip_restore = !restore_on_fail;
      util_dynarray_append_typed(&ctx->prepped_dirty,
                                 struct hk_g17p_storage_dirty_entry, restore);
      added++;
   }

   if (first_item_out)
      *first_item_out = first_item;
   return added;
}

static void
append_prep_splice(struct hk_device *dev,
                   struct hk_g17p_storage_dev_state *dev_st,
                   struct hk_queue *queue,
                   struct hk_g17p_storage_submit_ctx *ctx,
                   struct util_dynarray *all_items,
                   struct util_dynarray *splices,
                   const struct util_dynarray *cb_prep, uint32_t before_cb_idx)
{
   if (cb_prep->size == 0)
      return;

   uint32_t first_item = 0;
   const uint32_t added = append_prep_items(
      dev, dev_st, queue, ctx, all_items, cb_prep, true, &first_item);
   if (added) {
      util_dynarray_append_typed(splices, struct hk_g17p_storage_splice,
                                 ((struct hk_g17p_storage_splice){
                                    .before_cb_idx = before_cb_idx,
                                    .first_item = first_item,
                                    .item_count = added,
                                 }));
   }
}

static VkResult
emit_prep_items(struct hk_device *dev, struct hk_queue *queue,
                struct hk_g17p_storage_dev_state *dev_st,
                struct hk_g17p_storage_submit_ctx *ctx,
                const struct hk_g17p_storage_prep_item *it_arr,
                uint32_t first_item, uint32_t item_count,
                struct vk_command_buffer **out_cbs, uint32_t *out_idx)
{
   uint32_t slot_idx = 0;
   VkCommandBuffer prep_vk_cb = VK_NULL_HANDLE;
   VkResult res = acquire_prep_slot(dev, queue, &slot_idx, &prep_vk_cb);
   if (res != VK_SUCCESS)
      return res;
   util_dynarray_append_typed(&ctx->used_slots, uint32_t, slot_idx);
   res = record_prep_cb(dev, prep_vk_cb, &it_arr[first_item], item_count);
   if (res != VK_SUCCESS)
      return res;
   VK_FROM_HANDLE(hk_cmd_buffer, prep_cmd, prep_vk_cb);
   out_cbs[(*out_idx)++] = &prep_cmd->vk;
   p_atomic_inc(&dev_st->stats.submit_prepends);
   return VK_SUCCESS;
}

static bool
build_intra_cb_slice(struct hk_cmd_buffer *slice, struct hk_cs *cs_buf,
                     const struct hk_cmd_buffer *source,
                     const struct hk_cs *first_cs, const struct hk_cs *last_cs,
                     bool is_first, bool is_last, unsigned *count_out)
{
   unsigned n_cs = 0;
   if (!hk_render_pack_build_slice(slice, cs_buf, source, first_cs, last_cs,
                                   is_last, !is_last, NULL, NULL, &n_cs))
      return false;

   for (unsigned j = 0; j < n_cs; ++j) {
      cs_buf[j].zclear.depth.start_from_value = false;
      cs_buf[j].zclear.stencil.start_from_value = false;
      cs_buf[j].cclear = NULL;
   }

   slice->uses_heap = source->uses_heap;
   slice->sync.heap_pass = source->sync.heap_pass;
   if (is_first) {
      slice->sync.has_unordered_start_ts = source->sync.has_unordered_start_ts;
      slice->sync.has_gpu_query_reset = source->sync.has_gpu_query_reset;
      slice->sync.host_flush_kinds = source->sync.host_flush_kinds;
      slice->state.uses_events = source->state.uses_events;
      slice->state.unpublished_cdm = source->state.unpublished_cdm;
      slice->state.unpublished_cdm_seq = source->state.unpublished_cdm_seq;
      /* Borrow read-only views of source->oq_ends and event_cmds for
       * submission tracking; hk_g17p_storage_submit_retire clears them
       * without freeing. */
      slice->oq_ends = source->oq_ends;
      slice->event_cmds = source->event_cmds;
   }
   if (is_last) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            const struct hk_sync_dep *req = &source->sync.req[k][sq];
            if (req->cut && !slice->sync.req[k][sq].cut) {
               hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                       req->cut->sync.kind, UINT64_MAX);
            }
         }
      }
   }

   if (count_out)
      *count_out = n_cs;
   return true;
}

VkResult
hk_g17p_storage_submit_prepare(struct hk_device *dev, struct hk_queue *queue,
                               struct vk_queue_submit *submit,
                               struct hk_g17p_storage_submit_ctx *ctx,
                               struct vk_queue_submit **effective_out)
{
   ctx->active = false;
   ctx->stamp_submit_id = 0;
   ctx->has_saved_observed = false;
   ctx->effective = submit;
   *effective_out = submit;

   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
   if (!dev_st->initialized || !dev_st->enabled || !submit)
      return VK_SUCCESS;

   const bool has_dirty = p_atomic_read(&dev_st->dirty_count) != 0;
   const bool has_dormant = p_atomic_read(&dev_st->dormant_count) != 0;
   const bool has_dev_entries = has_dirty || has_dormant;
   const bool multi_queue_hint = p_atomic_read(&dev_st->created_queue_count) > 1;
   const bool track_sync =
      (submit->signal_count > 0 &&
       (has_dirty || (has_dormant && multi_queue_hint))) ||
      (submit->wait_count > 0 && has_dev_entries && multi_queue_hint);

   if (submit->command_buffer_count == 0 && !track_sync)
      return VK_SUCCESS;

   bool any_activity = has_dirty || track_sync;
   if (!any_activity) {
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd_has_g17p_storage_state(dev_st, &cmd->g17p_storage,
                                        has_dev_entries)) {
            any_activity = true;
            break;
         }
      }
   }
   if (!any_activity)
      return VK_SUCCESS;

   memset(ctx, 0, sizeof(*ctx));
   ctx->effective = submit;

   const uint64_t sub_n = p_atomic_inc_return(&dev_st->stats.submits);
   if (unlikely(dev_st->stats_enabled && (sub_n & 255u) == 0))
      hk_g17p_storage_stats_log(dev, "submit");

   struct util_dynarray all_items = UTIL_DYNARRAY_INIT;
   struct util_dynarray splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra_splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_intra = UTIL_DYNARRAY_INIT;
   struct util_dynarray cut_entries = UTIL_DYNARRAY_INIT;
   ctx->used_slots = UTIL_DYNARRAY_INIT;
   ctx->inflight_slots = UTIL_DYNARRAY_INIT;
   ctx->prepped_dirty = UTIL_DYNARRAY_INIT;

   const bool has_external_signal =
      hk_g17p_storage_submit_has_external_signal(submit);

   simple_mtx_lock(&dev_st->lock);
   const uint64_t submit_id = ++dev_st->next_submit_id;
   const bool multi_queue = p_atomic_read(&dev_st->created_queue_count) > 1;
   if (submit->wait_count > 0 && dev_st->sync_signals.size != 0) {
      ctx->saved_observed = UTIL_DYNARRAY_INIT;
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, clk) {
         util_dynarray_append_typed(&ctx->saved_observed,
                                    struct hk_g17p_storage_queue_clock, *clk);
      }
      ctx->has_saved_observed = true;
   }
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);
   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      util_dynarray_clear(&cb_prep);
      util_dynarray_clear(&cb_intra);

      hk_g17p_storage_dev_apply_cmd_state_full(
         dev, dev_st, queue, submit_id, submit, &cmd->g17p_storage, &cb_prep,
         &cb_intra);

      if (unlikely(cb_intra.size != 0)) {
         struct hk_g17p_storage_intra_cb_entry *ic_arr = cb_intra.data;
         const size_t ic_count = util_dynarray_num_elements(
            &cb_intra, struct hk_g17p_storage_intra_cb_entry);
         const bool list_valid =
            cmd->control_streams.next != NULL &&
            !list_is_empty(&cmd->control_streams);

         if (list_valid) {
            list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
               util_dynarray_clear(&cut_entries);
               for (size_t k = 0; k < ic_count; ++k) {
                  if (ic_arr[k].after_cs == cs) {
                     util_dynarray_append_typed(
                        &cut_entries, struct hk_g17p_storage_dirty_entry,
                        ic_arr[k].entry);
                     ic_arr[k].after_cs = NULL; /* mark matched */
                  }
               }
               if (cut_entries.size != 0) {
                  uint32_t first_item = 0;
                  const uint32_t added = append_prep_items(
                     dev, dev_st, queue, ctx, &all_items, &cut_entries, false,
                     &first_item);
                  if (added) {
                     util_dynarray_append_typed(
                        &intra_splices, struct hk_g17p_storage_intra_splice,
                        ((struct hk_g17p_storage_intra_splice){
                           .cb_idx = i,
                           .after_cs = cs,
                           .first_item = first_item,
                           .item_count = added,
                        }));
                  }
               }
            }
         }
         /* Any entry whose after_cs was not in control_streams must NOT be
          * turned into a pre-CB prep (its write happens inside the CB).
          * Promote it into dev_st->dirty so subsequent CBs / drains see it. */
         bool promoted_unmatched = false;
         for (size_t k = 0; k < ic_count; ++k) {
            if (ic_arr[k].after_cs != NULL && ic_arr[k].entry.image) {
               struct hk_g17p_storage_dirty_entry tagged = ic_arr[k].entry;
               tagged.producer_queue = queue;
               tagged.producer_point = queue ? UINT64_MAX : 0;
               tagged.producer_submit_id = submit_id;
               tagged.covered_by_intra_cb = false;
               image_clear_uncomp_mips_and_siblings_locked(
                  tagged.image, tagged.base_mip, tagged.mip_count,
                  tagged.base_layer, tagged.layer_count);
               dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
               dynarray_add_entry(&dev_st->dirty, &tagged);
               p_atomic_set(&tagged.image->g17p_storage_dev_dirty, 1);
               promoted_unmatched = true;
            }
         }
         if (promoted_unmatched) {
            dev_sync_dirty_count(dev_st);
            dev_sync_dormant_count(dev_st);
         }
      }

      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, i);
   }

   /* Trailing post-prep drain policy:
    * - External/exported syncobj signals or multi-queue signalling submits
    *   (created_queue_count > 1) drain all non-dormant dirty entries produced
    *   by this queue before signals fire. Dormant images and demoted images
    *   have no dev_st->dirty entries, so they incur zero drains. Another
    *   queue of this device cannot use a hidden image as storage before a
    *   barrier exposes it, so only an external signal drains those.
    * - Single-queue internal timeline/binary semaphore signals skip trailing
    *   drains for non-buffer-aliased images, draining only buffer-aliased
    *   dirty entries. */
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      const bool drain_all_queue =
         has_external_signal || (multi_queue && submit->signal_count > 0);
      util_dynarray_clear(&cb_prep);
      dev_drain_queue_dirty_dev(
         dev, dev_st, queue, !drain_all_queue /* buf_alias_only */,
         !has_external_signal /* keep_hidden */, &cb_prep);
      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, submit->command_buffer_count);
   }
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      ctx->stamp_submit_id = submit_id;
      hk_g17p_storage_dev_note_signals(dev_st, queue, submit_id, submit);
   } else if (ctx->prepped_dirty.size != 0) {
      ctx->stamp_submit_id = submit_id;
   }
   dev_sync_inflight_count(dev_st);
   simple_mtx_unlock(&dev_st->lock);
   util_dynarray_fini(&cb_prep);
   util_dynarray_fini(&cb_intra);
   util_dynarray_fini(&cut_entries);

   const uint32_t splice_count = (uint32_t)util_dynarray_num_elements(
      &splices, struct hk_g17p_storage_splice);
   const uint32_t intra_count = (uint32_t)util_dynarray_num_elements(
      &intra_splices, struct hk_g17p_storage_intra_splice);
   if (splice_count == 0 && intra_count == 0) {
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      util_dynarray_fini(&ctx->used_slots);
      util_dynarray_fini(&ctx->inflight_slots);
      util_dynarray_fini(&ctx->prepped_dirty);
      return VK_SUCCESS;
   }

   const struct hk_g17p_storage_splice *sp_arr = splices.data;
   const struct hk_g17p_storage_intra_splice *isp_arr = intra_splices.data;
   const struct hk_g17p_storage_prep_item *it_arr = all_items.data;

   uint32_t total_slices = 0;
   uint32_t total_slice_cs = 0;
   uint32_t total_cbs = submit->command_buffer_count + splice_count;
   if (unlikely(intra_count != 0)) {
      uint32_t isp_scan = 0;
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         uint32_t first_k = isp_scan;
         while (isp_scan < intra_count && isp_arr[isp_scan].cb_idx == i)
            isp_scan++;
         const uint32_t k = isp_scan - first_k;
         if (!k)
            continue;

         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            /* Cut at very end of CB: emit original CB + 1 prep CB, 0 slices. */
            total_cbs += 1;
         } else {
            const bool has_tail = isp_arr[isp_scan - 1].after_cs != last_cs;
            const uint32_t n_slices = k + (has_tail ? 1 : 0);
            uint32_t n_cs = 0;
            list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams,
                                node) {
               (void)cs;
               n_cs++;
            }
            total_slices += n_slices;
            total_slice_cs += n_cs;
            /* Replace 1 original CB with n_slices + k prep CBs. */
            total_cbs += (n_slices - 1) + k;
         }
      }
   }

   struct vk_command_buffer **out_cbs;
   bool alloc_ok = true;
   if (total_slices > 0) {
      ctx->slices = calloc(total_slices, sizeof(*ctx->slices));
      ctx->slice_cs = malloc(total_slice_cs * sizeof(*ctx->slice_cs));
      if (!ctx->slices || !ctx->slice_cs)
         alloc_ok = false;
   }
   if (total_cbs <= HK_G17P_STORAGE_SUBMIT_INLINE_CBS) {
      out_cbs = ctx->inline_cbs;
   } else {
      ctx->heap_cbs = malloc(total_cbs * sizeof(*out_cbs));
      if (!ctx->heap_cbs)
         alloc_ok = false;
      out_cbs = ctx->heap_cbs;
   }
   if (!alloc_ok) {
      util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
         agx_bo_unreference(&dev->dev, it->bo);
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx,
                                    VK_ERROR_OUT_OF_HOST_MEMORY, 0);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t sp_idx = 0;
   uint32_t isp_idx = 0;
   uint32_t slice_cs_off = 0;
   uint32_t out_idx = 0;
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      if (sp_idx < splice_count && sp_arr[sp_idx].before_cb_idx == i) {
         res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                               sp_arr[sp_idx].first_item,
                               sp_arr[sp_idx].item_count, out_cbs, &out_idx);
         if (res != VK_SUCCESS)
            break;
         sp_idx++;
      }

      if (unlikely(isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)) {
         uint32_t first_k = isp_idx;
         while (isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)
            isp_idx++;
         const uint32_t k = isp_idx - first_k;
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *first_cs =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);

         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            out_cbs[out_idx++] = submit->command_buffers[i];
            res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                  isp_arr[first_k].first_item,
                                  isp_arr[first_k].item_count, out_cbs,
                                  &out_idx);
            if (res != VK_SUCCESS)
               break;
         } else {
            const struct hk_cs *seg_first = first_cs;
            bool is_first = true;
            for (uint32_t m = first_k; m < isp_idx; ++m) {
               const struct hk_cs *cut_cs = isp_arr[m].after_cs;
               const bool is_last =
                  (m + 1 == isp_idx) && (cut_cs == last_cs);
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, cut_cs, is_first, is_last,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               is_first = false;
               out_cbs[out_idx++] = &sl->vk;

               res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                     isp_arr[m].first_item,
                                     isp_arr[m].item_count, out_cbs, &out_idx);
               if (res != VK_SUCCESS)
                  break;

               seg_first = (cut_cs->node.next != &cmd->control_streams)
                              ? list_entry(cut_cs->node.next,
                                           const struct hk_cs, node)
                              : NULL;
            }
            if (res != VK_SUCCESS)
               break;
            if (seg_first != NULL) {
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, last_cs, is_first, true,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               out_cbs[out_idx++] = &sl->vk;
            }
         }
      } else {
         out_cbs[out_idx++] = submit->command_buffers[i];
      }
   }
   if (res == VK_SUCCESS && sp_idx < splice_count &&
       sp_arr[sp_idx].before_cb_idx == submit->command_buffer_count) {
      res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                            sp_arr[sp_idx].first_item,
                            sp_arr[sp_idx].item_count, out_cbs, &out_idx);
   }

   util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
      agx_bo_unreference(&dev->dev, it->bo);
   util_dynarray_fini(&all_items);
   util_dynarray_fini(&splices);
   util_dynarray_fini(&intra_splices);

   if (res != VK_SUCCESS) {
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx, res, 0);
      return res;
   }

   ctx->effective_storage = *submit;
   ctx->effective_storage.command_buffers = out_cbs;
   ctx->effective_storage.command_buffer_count = out_idx;
   ctx->effective = &ctx->effective_storage;
   ctx->active = true;
   *effective_out = ctx->effective;
   return VK_SUCCESS;
}

static void
dev_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                        struct hk_queue *queue, uint64_t submit_id,
                        uint64_t assigned_point, bool failed)
{
   if (!submit_id || !dev_st)
      return;

   util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   util_dynarray_foreach(&dev_st->dormant,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   if (queue && dev_st->sync_signals.size != 0) {
      struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
      const size_t scount = util_dynarray_num_elements(
         &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
      size_t sout = 0;
      for (size_t i = 0; i < scount; ++i) {
         if (failed && sigs[i].owner_queue == queue &&
             sigs[i].owner_submit_id == submit_id) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
         const size_t ccount = util_dynarray_num_elements(
            &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
         size_t cout = 0;
         for (size_t k = 0; k < ccount; ++k) {
            if (clks[k].queue == queue && clks[k].submit_id == submit_id &&
                clks[k].point == UINT64_MAX) {
               if (failed || assigned_point == 0)
                  continue;
               clks[k].point = assigned_point;
            }
            clks[cout++] = clks[k];
         }
         sigs[i].clocks.size =
            cout * sizeof(struct hk_g17p_storage_queue_clock);
         if (cout == 0) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         sigs[sout++] = sigs[i];
      }
      dev_st->sync_signals.size =
         sout * sizeof(struct hk_g17p_storage_sync_signal);
   }
   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0)
      dev_clear_sync_signals(dev_st);
}

void
hk_g17p_storage_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                                    struct hk_queue *queue, uint64_t submit_id,
                                    uint64_t assigned_point)
{
   dev_stamp_submit_points(dev_st, queue, submit_id, assigned_point,
                           assigned_point == 0);
}

static void
restore_saved_observed(struct hk_queue *queue,
                       const struct hk_g17p_storage_submit_ctx *ctx)
{
   util_dynarray_clear(&queue->g17p_storage.observed);
   util_dynarray_foreach(&ctx->saved_observed,
                         struct hk_g17p_storage_queue_clock, clk) {
      util_dynarray_append_typed(&queue->g17p_storage.observed,
                                 struct hk_g17p_storage_queue_clock, *clk);
   }
}

void
hk_g17p_storage_submit_retire(struct hk_device *dev, struct hk_queue *queue,
                              struct hk_g17p_storage_submit_ctx *ctx,
                              VkResult submit_result, uint64_t final_timeline)
{
   const bool failed = submit_result != VK_SUCCESS;
   const uint64_t assigned_point = failed ? 0 : final_timeline;
   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;

   if (!ctx->active) {
      if (dev_st->initialized &&
          (ctx->stamp_submit_id != 0 || (failed && ctx->has_saved_observed))) {
         simple_mtx_lock(&dev_st->lock);
         if (ctx->stamp_submit_id != 0) {
            dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                    assigned_point, failed);
            ctx->stamp_submit_id = 0;
         }
         if (failed && ctx->has_saved_observed)
            restore_saved_observed(queue, ctx);
         simple_mtx_unlock(&dev_st->lock);
      }
      if (ctx->has_saved_observed) {
         util_dynarray_fini(&ctx->saved_observed);
         ctx->has_saved_observed = false;
      }
      return;
   }

   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);
   util_dynarray_foreach(&ctx->used_slots, uint32_t, idx) {
      if (*idx < n_slots)
         slots[*idx].done_point = assigned_point;
   }

   if (dev_st->initialized &&
       (ctx->inflight_slots.size != 0 || ctx->stamp_submit_id != 0 ||
        (failed && ctx->has_saved_observed))) {
      simple_mtx_lock(&dev_st->lock);
      if (ctx->inflight_slots.size != 0) {
         struct hk_g17p_storage_inflight *items = dev_st->inflight.data;
         const size_t count =
            util_dynarray_num_elements(&dev_st->inflight,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_inflight *ours = ctx->inflight_slots.data;
         const size_t n_ours =
            util_dynarray_num_elements(&ctx->inflight_slots,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_dirty_entry *prepped =
            ctx->prepped_dirty.data;
         const size_t n_prepped =
            util_dynarray_num_elements(&ctx->prepped_dirty,
                                       struct hk_g17p_storage_dirty_entry);
         bool restored_dirty = false;

         /* Assign final timeline points to the entries added by this submit.
          * On a successful submit, count real prep decompresses toward
          * adaptive demotion. On a failed submit, clear uncomp_mips for all
          * inflight slots (including cb_intra) and restore popped dirty
          * entries unless the image or its backing memory was already
          * forgotten while the submit was pending. */
         for (size_t k = 0; k < n_ours; ++k) {
            for (size_t i = 0; i < count; ++i) {
               if (items[i].id == ours[k].id && items[i].point == UINT64_MAX) {
                  items[i].point = assigned_point;
                  if (!items[i].forgotten && k < n_prepped &&
                      prepped[k].image) {
                     if (!failed) {
                        if (!prepped[k].reset_only)
                           note_decompress_count(dev_st, prepped[k].image);
                     } else {
                        image_clear_uncomp_mips_and_siblings_locked(
                           prepped[k].image, prepped[k].base_mip,
                           prepped[k].mip_count, prepped[k].base_layer,
                           prepped[k].layer_count);
                        if (!prepped[k].skip_restore) {
                           struct hk_g17p_storage_dirty_entry restored =
                              prepped[k];
                           restored.skip_restore = false;
                           if (restored.producer_point == UINT64_MAX &&
                               (restored.producer_submit_id ==
                                   ctx->stamp_submit_id ||
                                ctx->stamp_submit_id == 0)) {
                              restored.producer_point = 0;
                              restored.producer_submit_id = 0;
                           }
                           dynarray_add_entry(&dev_st->dirty, &restored);
                           p_atomic_set(
                              &restored.image->g17p_storage_dev_dirty, 1);
                           restored_dirty = true;
                        }
                     }
                  }
                  break;
               }
            }
         }
         if (restored_dirty)
            dev_sync_dirty_count(dev_st);

         /* Reap any completed or cancelled inflight entries. */
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            const struct hk_g17p_storage_inflight e = items[i];
            if (e.point == 0)
               continue;
            if (e.point != UINT64_MAX && e.queue &&
                p_atomic_read(&e.queue->drm.signalled_value) >= e.point)
               continue;
            items[out++] = e;
         }
         dev_st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
         dev_sync_inflight_count(dev_st);
      }
      if (ctx->stamp_submit_id != 0) {
         dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                 assigned_point, failed);
         ctx->stamp_submit_id = 0;
      }
      if (failed && ctx->has_saved_observed)
         restore_saved_observed(queue, ctx);
      simple_mtx_unlock(&dev_st->lock);
   }

   for (uint32_t i = 0; i < ctx->slice_count; ++i) {
      ctx->slices[i].oq_ends = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      ctx->slices[i].event_cmds = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      util_dynarray_fini(&ctx->slices[i].sync_pass_records);
   }
   free(ctx->slices);
   ctx->slices = NULL;
   ctx->slice_count = 0;
   free(ctx->slice_cs);
   ctx->slice_cs = NULL;

   free(ctx->heap_cbs);
   ctx->heap_cbs = NULL;
   util_dynarray_fini(&ctx->used_slots);
   util_dynarray_fini(&ctx->inflight_slots);
   util_dynarray_fini(&ctx->prepped_dirty);
   if (ctx->has_saved_observed) {
      util_dynarray_fini(&ctx->saved_observed);
      ctx->has_saved_observed = false;
   }
   ctx->active = false;
}
