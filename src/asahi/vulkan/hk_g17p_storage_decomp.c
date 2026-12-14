/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_g17p_storage_decomp.h"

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
#include "hk_sync.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "vk_command_buffer.h"
#include "vk_image.h"
#include "vk_queue.h"

static util_once_flag g17p_storage_opt_once = UTIL_ONCE_FLAG_INIT;
static bool g17p_storage_rt_compress_flag = true;
static bool g17p_storage_stats_flag = false;

bool
hk_g17p_storage_rt_compress_parse_opt(const char *val)
{
   if (!val || !val[0])
      return true;
   if (!strcmp(val, "0") || !strcasecmp(val, "false") ||
       !strcasecmp(val, "no") || !strcasecmp(val, "off"))
      return false;
   return true;
}

static void
hk_g17p_storage_opt_init(void)
{
   g17p_storage_rt_compress_flag =
      hk_g17p_storage_rt_compress_parse_opt(
         getenv("HK_G17P_STORAGE_RT_COMPRESS"));

   const char *stats_env = getenv("HK_G17P_STORAGE_COMPRESS_STATS");
   g17p_storage_stats_flag =
      stats_env && stats_env[0] && strcmp(stats_env, "0") != 0 &&
      strcasecmp(stats_env, "false") != 0 && strcasecmp(stats_env, "off") != 0;
}

bool
hk_g17p_storage_rt_compress_enabled(void)
{
   util_call_once(&g17p_storage_opt_once, hk_g17p_storage_opt_init);
   return g17p_storage_rt_compress_flag;
}

bool
hk_g17p_storage_compress_stats_enabled(void)
{
   util_call_once(&g17p_storage_opt_once, hk_g17p_storage_opt_init);
   return g17p_storage_stats_flag;
}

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

static void
dynarray_add_entry(struct util_dynarray *arr,
                   const struct hk_g17p_storage_dirty_entry *entry)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);

   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue != entry->producer_queue)
         continue;

      if (entry_covers(&items[i], entry))
         return;

      if (items[i].image != entry->image)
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
            return;
         }
      }
   }

   util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *entry);
}

static void
dynarray_remove_range(struct util_dynarray *arr,
                      const struct hk_g17p_storage_dirty_entry *range,
                      bool remove_any_overlap)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image || !entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      if (remove_any_overlap || entry_covers(range, &e))
         continue;

      /* Trim a single-sided overlap when the orthogonal axis is fully covered
       * (e.g., cleaning mip 0 of a [0..3] dirty entry). Any interior split is
       * kept conservatively so no dirty subresource is ever lost. */
      if (range_covers(range->base_layer, range->layer_count,
                       e.base_layer, e.layer_count)) {
         const uint32_t e0 = e.base_mip, e1 = e0 + e.mip_count;
         const uint32_t r0 = range->base_mip, r1 = r0 + range->mip_count;
         if (r0 <= e0 && r1 < e1) {
            e.base_mip = (uint16_t)r1;
            e.mip_count = (uint16_t)(e1 - r1);
         } else if (r0 > e0 && r1 >= e1) {
            e.mip_count = (uint16_t)(r0 - e0);
         }
      } else if (range_covers(range->base_mip, range->mip_count,
                              e.base_mip, e.mip_count)) {
         const uint32_t e0 = e.base_layer, e1 = e0 + e.layer_count;
         const uint32_t r0 = range->base_layer, r1 = r0 + range->layer_count;
         if (r0 <= e0 && r1 < e1) {
            e.base_layer = (uint16_t)r1;
            e.layer_count = (uint16_t)(e1 - r1);
         } else if (r0 > e0 && r1 >= e1) {
            e.layer_count = (uint16_t)(r0 - e0);
         }
      }
      items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
}

static void
dynarray_add_va_range(struct util_dynarray *arr, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image)
{
   if (va_lo >= va_hi)
      return;

   struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].va_lo <= va_lo && items[i].va_hi >= va_hi &&
          (items[i].keep_image == NULL || items[i].keep_image == keep_image))
         return;
   }
   util_dynarray_append_typed(arr, struct hk_g17p_storage_va_range,
                        ((struct hk_g17p_storage_va_range){
                           .va_lo = va_lo,
                           .va_hi = va_hi,
                           .keep_image = keep_image,
                        }));
}

static uint32_t
dynarray_evict_alias_va(struct util_dynarray *arr, uint64_t va_lo,
                        uint64_t va_hi, const struct hk_image *keep_image)
{
   if (va_lo >= va_hi || arr->size == 0)
      return 0;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   uint32_t evicted = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry *e = &items[i];
      if (e->image != keep_image && e->va_lo < e->va_hi &&
          e->va_lo < va_hi && va_lo < e->va_hi) {
         evicted++;
         continue;
      }
      items[out++] = *e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   return evicted;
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
   return entry->image && entry->image->planes[0].mem &&
          p_atomic_read(&entry->image->planes[0].mem->has_buffer_binding) != 0;
}

static void
dev_sync_dirty_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dirty, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dirty_count, n);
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

static uint32_t
dev_evict_alias_va(struct hk_g17p_storage_dev_state *dev_st, uint64_t va_lo,
                   uint64_t va_hi, const struct hk_image *keep_image)
{
   if (va_lo >= va_hi || dev_st->dirty.size == 0)
      return 0;

   struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
   const size_t count =
      util_dynarray_num_elements(&dev_st->dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != keep_image && e.va_lo < e.va_hi &&
          e.va_lo < va_hi && va_lo < e.va_hi)
         continue;
      if (out != i) {
         items[i] = items[out];
         items[out] = e;
      }
      out++;
   }

   dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   for (size_t i = out; i < count; ++i) {
      if (items[i].image && !dev_dirty_contains_image(dev_st, items[i].image))
         p_atomic_set(&items[i].image->g17p_storage_dev_dirty, 0);
   }
   return (uint32_t)(count - out);
}

void
hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason)
{
   if (!dev || !dev->g17p_storage_decomp.stats_enabled)
      return;

   const struct hk_g17p_storage_stats *s = &dev->g17p_storage_decomp.stats;
   mesa_logi(
      "hk: g17p_storage_rt_compress [%s]: admitted=%" PRIu64
      " decompresses=%" PRIu64 " resets=%" PRIu64 " skipped_srv=%" PRIu64
      " submit_prepends=%" PRIu64 " alias_evicts=%" PRIu64
      " submits=%" PRIu64,
      reason ? reason : "stats",
      p_atomic_read_relaxed(&s->admitted),
      p_atomic_read_relaxed(&s->decompresses),
      p_atomic_read_relaxed(&s->resets),
      p_atomic_read_relaxed(&s->skipped_srv),
      p_atomic_read_relaxed(&s->submit_prepends),
      p_atomic_read_relaxed(&s->alias_evicts),
      p_atomic_read_relaxed(&s->submits));
}

void
hk_g17p_storage_decomp_device_init(struct hk_device *dev, enum agx_chip chip)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   memset(st, 0, sizeof(*st));
   simple_mtx_init(&st->lock, mtx_plain);
   st->dirty = UTIL_DYNARRAY_INIT;
   st->inflight = UTIL_DYNARRAY_INIT;
   st->stats_enabled = hk_g17p_storage_compress_stats_enabled();
   st->enabled = agx_chip_native_agx3(chip) &&
                 hk_g17p_storage_rt_compress_enabled();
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
   util_dynarray_fini(&st->inflight);
   p_atomic_set(&st->dirty_count, 0);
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
            if (!wait_queue) {
               wait_queue = e.queue;
               wait_point = e.point;
               continue;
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
         if (!ret)
            hk_queue_note_signalled(wait_queue, wait_point);
         continue;
      }

      if (pending_submit) {
         sched_yield();
         continue;
      }
      break;
   }
}

void
hk_g17p_storage_dev_forget_image(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image || !image->g17p_storage_decomp)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0 &&
       !p_atomic_read(&image->g17p_storage_dev_dirty))
      return;

   simple_mtx_lock(&st->lock);
   struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].image != image)
         items[out++] = items[i];
   }
   st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   dev_sync_dirty_count(st);
   p_atomic_set(&image->g17p_storage_dev_dirty, 0);
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->image == image)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, image, NULL);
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

   if (p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0)
      return;

   simple_mtx_lock(&st->lock);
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
      items[out++] = items[i];
   }
   st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   dev_sync_dirty_count(st);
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
   st->clean = UTIL_DYNARRAY_INIT;
   st->clean_before_storage = UTIL_DYNARRAY_INIT;
   st->clean_after = UTIL_DYNARRAY_INIT;
   st->evict_vas_before_storage = UTIL_DYNARRAY_INIT;
   st->evict_vas_after = UTIL_DYNARRAY_INIT;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
}

void
hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_clear(&st->dirty);
   util_dynarray_clear(&st->clean);
   util_dynarray_clear(&st->clean_before_storage);
   util_dynarray_clear(&st->clean_after);
   util_dynarray_clear(&st->evict_vas_before_storage);
   util_dynarray_clear(&st->evict_vas_after);
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
}

void
hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->clean);
   util_dynarray_fini(&st->clean_before_storage);
   util_dynarray_fini(&st->clean_after);
   util_dynarray_fini(&st->evict_vas_before_storage);
   util_dynarray_fini(&st->evict_vas_after);
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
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
      .va_lo = va_lo,
      .va_hi = va_hi,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   return true;
}

void
hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_remove_range(&st->clean, &entry, true);
   dynarray_remove_range(&st->clean_after, &entry, true);
   dynarray_add_entry(&st->dirty, &entry);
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
           suspending_pass) &&
          !render->tilebuffer.spilled[i]) {
         struct hk_image *img =
            container_of(att->iview->vk.image, struct hk_image, vk);
         if (img->g17p_storage_decomp) {
            const uint32_t layers =
               MIN2(pass_layers, att->iview->vk.layer_count);
            hk_g17p_storage_cmd_mark_dirty(cmd, img,
                                           att->iview->vk.base_mip_level, 1,
                                           att->iview->vk.base_array_layer,
                                           layers);
         }
      }
      if (!mid_pass_split && att->resolve_mode != VK_RESOLVE_MODE_NONE &&
          att->resolve_iview && att->resolve_iview->vk.image &&
          (render->g17p_direct_color_resolve ||
           (render->agx2_resolve_mask & BITFIELD_BIT(i)))) {
         struct hk_image *res_img =
            container_of(att->resolve_iview->vk.image, struct hk_image, vk);
         if (res_img->g17p_storage_decomp) {
            const uint32_t layers =
               MIN2(pass_layers, att->resolve_iview->vk.layer_count);
            hk_g17p_storage_cmd_mark_dirty(
               cmd, res_img, att->resolve_iview->vk.base_mip_level, 1,
               att->resolve_iview->vk.base_array_layer, layers);
         }
      }
   }
}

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
   dynarray_remove_range(&st->dirty, &entry, false);
   dynarray_add_entry(&st->clean, &entry);
   dynarray_add_entry(&st->clean_after, &entry);
   if (!st->uses_storage_shader)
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
      if (entry_overlaps(e, &query))
         return false;
   }

   util_dynarray_foreach(&st->clean, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_covers(e, &query))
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
      dynarray_evict_alias_va(&st->dirty, va_lo, va_hi, keep_image);
   dynarray_evict_alias_va(&st->clean, va_lo, va_hi, keep_image);
   dynarray_evict_alias_va(&st->clean_after, va_lo, va_hi, keep_image);

   if (evicted && cmd->vk.base.device) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      p_atomic_add(&dev->g17p_storage_decomp.stats.alias_evicts, evicted);
   }

   dynarray_add_va_range(&st->evict_vas_after, va_lo, va_hi, keep_image);
   if (!st->uses_storage_shader)
      dynarray_add_va_range(&st->evict_vas_before_storage, va_lo, va_hi,
                            keep_image);
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier(const struct hk_g17p_storage_cmd_state *st,
                                 const struct hk_image *image,
                                 const VkImageMemoryBarrier2 *bar,
                                 uint32_t queue_family_index,
                                 bool *acquire_out)
{
   if (acquire_out)
      *acquire_out = false;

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

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      return bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED
                ? HK_G17P_STORAGE_BAR_RESET
                : HK_G17P_STORAGE_BAR_NONE;
   }

   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
      return (bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
                ? HK_G17P_STORAGE_BAR_RESET
                : HK_G17P_STORAGE_BAR_NONE;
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

   const VkAccessFlags2 storage_access =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT;

   if (bar->dstAccessMask & storage_access)
      return HK_G17P_STORAGE_BAR_DECOMPRESS;

   /* Explicit transition into GENERAL from a non-GENERAL layout (e.g.
    * COLOR_ATTACHMENT_OPTIMAL -> GENERAL) unless explicitly sampled-only. */
   if (bar->oldLayout != VK_IMAGE_LAYOUT_GENERAL &&
       bar->dstAccessMask != VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)
      return HK_G17P_STORAGE_BAR_DECOMPRESS;

   /* Under VK_KHR_unified_image_layouts (GENERAL -> GENERAL) with only
    * SHADER_SAMPLED_READ_BIT / SHADER_READ_BIT / COLOR_ATTACHMENT_* / etc.,
    * stay compressed with zero decompresses; any subsequent shader that
    * actually accesses a storage image flushes the dirty set lazily. */
   return HK_G17P_STORAGE_BAR_NONE;
}

static bool
memory_barrier_flushes_buf_alias(const VkMemoryBarrier2 *mb)
{
   const VkAccessFlags2 buf_alias_access =
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
   return (mb->dstAccessMask & buf_alias_access) != 0;
}

bool
hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info)
{
   if (!cmd || !info || cmd->g17p_storage.dirty.size == 0)
      return false;

   bool has_buf_alias = false;
   util_dynarray_foreach(&cmd->g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_has_buf_alias(e)) {
         has_buf_alias = true;
         break;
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
   }

   return false;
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
      if ((bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
           bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED) ||
          (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
           bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
           bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)) {
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(image, &va_lo, &va_hi);
         if (va_lo < va_hi)
            hk_g17p_storage_cmd_evict_alias_va(cmd, va_lo, va_hi, image);
      }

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

static bool
emit_layout_entry(struct hk_cmd_buffer *cmd, VkImageType image_type,
                  const struct ail_layout *layout, uint64_t base,
                  uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  bool reset_only, unsigned barrier, bool *emitted_out)
{
   if (emitted_out)
      *emitted_out = false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool any = false;

   for (uint32_t l = 0; l < mip_count; ++l) {
      const uint32_t level = base_mip + l;
      if (!ail_is_level_logically_compressed(layout, level))
         continue;
      if (!hk_agx3_decompress_layout_level(cmd, image_type, layout, base,
                                           level, base_layer, layer_count,
                                           reset_only, barrier) ||
          vk_command_buffer_has_error(&cmd->vk)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return false;
      }
      any = true;
   }

   if (any) {
      struct hk_cs *cs =
         (barrier & AGX_PREGFX) ? cmd->current_cs.pre_gfx
         : (barrier & AGX_POSTGFX) ? cmd->current_cs.post_gfx
                                   : cmd->current_cs.cs;
      if (cs && agx_chip_native_or_g18g(dev->dev.chip))
         hk_drm_attachment_set_add(&cs->compute_attachments, base,
                                   layout->size_B);
      if (reset_only)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.resets);
      else
         p_atomic_inc(&dev->g17p_storage_decomp.stats.decompresses);
   }

   if (emitted_out)
      *emitted_out = any;
   return true;
}

bool
hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                 struct hk_image *image,
                                 const VkImageSubresourceRange *range,
                                 bool reset_only, unsigned barrier)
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
   if (!emit_layout_entry(cmd, image->vk.image_type, &image->planes[0].layout,
                          base, base_mip, mip_count, base_layer, layer_count,
                          reset_only, barrier, &emitted))
      return false;

   hk_g17p_storage_cmd_mark_clean(cmd, image, base_mip, mip_count,
                                  base_layer, layer_count);
   return emitted;
}

void
hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *info)
{
   if (!cmd || cmd->g17p_storage.dirty.size == 0)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   bool flush_all_buf_alias = false;
   for (uint32_t i = 0; info && i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i])) {
         flush_all_buf_alias = true;
         break;
      }
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   struct hk_g17p_storage_dirty_entry *items = cmd->g17p_storage.dirty.data;
   const size_t count =
      util_dynarray_num_elements(&cmd->g17p_storage.dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_dirty_entry e = items[i];
      bool match = false;
      if (entry_has_buf_alias(&e)) {
         if (flush_all_buf_alias) {
            match = true;
         } else if (info && e.va_lo < e.va_hi) {
            for (uint32_t b = 0; b < info->bufferMemoryBarrierCount; ++b) {
               const VkBufferMemoryBarrier2 *bb =
                  &info->pBufferMemoryBarriers[b];
               VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
               if (!buf || !buf->vk.device_address)
                  continue;
               const uint64_t b_lo = buf->vk.device_address + bb->offset;
               const uint64_t b_sz = bb->size == VK_WHOLE_SIZE
                                        ? (buf->vk.size - bb->offset)
                                        : bb->size;
               const uint64_t b_hi = b_lo + b_sz;
               if (e.va_lo < b_hi && b_lo < e.va_hi) {
                  match = true;
                  break;
               }
            }
         }
      }
      if (match)
         util_dynarray_append_typed(&to_flush, struct hk_g17p_storage_dirty_entry, e);
      else
         items[out++] = e;
   }
   cmd->g17p_storage.dirty.size =
      out * sizeof(struct hk_g17p_storage_dirty_entry);

   util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
      const uint64_t base = hk_image_base_address(e->image, 0);
      if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                    &e->image->planes[0].layout, base,
                                    e->base_mip, e->mip_count,
                                    e->base_layer, e->layer_count,
                                    false /* reset_only */, AGX_BARRIER_ALL,
                                    NULL)) {
         hk_g17p_storage_cmd_mark_clean(cmd, e->image, e->base_mip,
                                        e->mip_count, e->base_layer,
                                        e->layer_count);
      } else {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         dynarray_add_entry(&cmd->g17p_storage.dirty, e);
      }
   }
   util_dynarray_fini(&to_flush);
}

static bool
cmd_has_g17p_storage_deferred_clear(const struct hk_cmd_buffer *cmd)
{
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].image &&
          cmd->state.deferred_clear[i].image->g17p_storage_decomp)
         return true;
   }
   return false;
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

   cmd->g17p_storage.uses_storage_shader = true;

   if (cmd->g17p_storage.dirty.size == 0 &&
       !cmd_has_g17p_storage_deferred_clear(cmd))
      return;

   if (cmd->state.deferred_clear_count)
      hk_flush_deferred_clears(cmd);

   if (cmd->g17p_storage.dirty.size == 0)
      return;

   struct util_dynarray to_flush = cmd->g17p_storage.dirty;
   cmd->g17p_storage.dirty = UTIL_DYNARRAY_INIT;

   hk_cmd_buffer_end_compute(cmd);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   bool emitted = false;
   util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
      const uint64_t base = hk_image_base_address(e->image, 0);
      bool entry_emitted = false;
      if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                    &e->image->planes[0].layout, base,
                                    e->base_mip, e->mip_count,
                                    e->base_layer, e->layer_count,
                                    false /* reset_only */, AGX_BARRIER_ALL,
                                    &entry_emitted)) {
         emitted |= entry_emitted;
         dynarray_add_entry(&cmd->g17p_storage.clean, e);
         dynarray_add_entry(&cmd->g17p_storage.clean_after, e);
      } else {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         dynarray_add_entry(&cmd->g17p_storage.dirty, e);
      }
   }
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

   cmd->g17p_storage.uses_storage_shader = true;

   if (cmd->g17p_storage.dirty.size == 0)
      return;

   struct util_dynarray to_flush = cmd->g17p_storage.dirty;
   cmd->g17p_storage.dirty = UTIL_DYNARRAY_INIT;

   cmd->state.g17p_storage_decomp_recording = true;
   if (cmd->current_cs.pre_gfx)
      hk_sync_pre_gfx_wait_all(cmd, cmd->current_cs.pre_gfx);

   bool emitted = false;
   util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
      const uint64_t base = hk_image_base_address(e->image, 0);
      bool entry_emitted = false;
      if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                    &e->image->planes[0].layout, base,
                                    e->base_mip, e->mip_count,
                                    e->base_layer, e->layer_count,
                                    false /* reset_only */,
                                    AGX_BARRIER_ALL | AGX_PREGFX,
                                    &entry_emitted)) {
         emitted |= entry_emitted;
         dynarray_add_entry(&cmd->g17p_storage.clean, e);
         dynarray_add_entry(&cmd->g17p_storage.clean_after, e);
      } else {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         dynarray_add_entry(&cmd->g17p_storage.dirty, e);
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
}

void
hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   /* 1. Apply VA evictions occurring before this CB's first storage shader so
    * invalidated aliases are not decompressed by a prep CB. */
   util_dynarray_foreach(&cmd_st->evict_vas_before_storage,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, vr->va_lo, vr->va_hi, vr->keep_image);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   /* 2. Apply explicit cleans/resets occurring before the first storage
    * shader (e.g. ImageMemoryBarrier2 UNDEFINED or COLOR_ATTACHMENT->GENERAL
    * at the start of this CB). */
   util_dynarray_foreach(&cmd_st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, cl) {
      dynarray_remove_range(&dev_st->dirty, cl, false);
      if (cl->image && !dev_dirty_contains_image(dev_st, cl->image))
         p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
   }

   /* 3. If this CB runs a storage shader, flush dirty entries produced on the
    * same queue before it runs. Otherwise, if it writes buffer memory, flush
    * same-queue dirty entries whose VkDeviceMemory also has a buffer binding.
    * Foreign-queue entries are never head-prepped across queues; producing
    * submissions append a post-prep CB whenever signalling or multi-queue. */
   if (dev_st->dirty.size != 0 &&
       (cmd_st->uses_storage_shader || cmd_st->writes_buffer_mem)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool same_queue = e.producer_queue == queue;
         const bool flush_entry =
            same_queue &&
            (cmd_st->uses_storage_shader || entry_has_buf_alias(&e));
         if (flush_entry) {
            if (prep_out)
               util_dynarray_append_typed(prep_out,
                                          struct hk_g17p_storage_dirty_entry, e);
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (prep_out) {
         util_dynarray_foreach(prep_out, struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
   }

   /* 4. Apply post-storage VA evictions and cleans. */
   util_dynarray_foreach(&cmd_st->evict_vas_after,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, vr->va_lo, vr->va_hi, vr->keep_image);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   util_dynarray_foreach(&cmd_st->clean_after,
                         struct hk_g17p_storage_dirty_entry, cl) {
      dynarray_remove_range(&dev_st->dirty, cl, false);
      if (cl->image && !dev_dirty_contains_image(dev_st, cl->image))
         p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
   }

   /* 5. Merge entries left dirty at the end of this CB into device state,
    * tagged with the producing queue. */
   util_dynarray_foreach(&cmd_st->dirty, struct hk_g17p_storage_dirty_entry, d) {
      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      dynarray_add_entry(&dev_st->dirty, &tagged);
      if (d->image)
         p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
   }

   dev_sync_dirty_count(dev_st);
}

void
hk_g17p_storage_dev_drain_queue_dirty(struct hk_g17p_storage_dev_state *dev_st,
                                      struct hk_queue *queue,
                                      struct util_dynarray *post_prep_out)
{
   if (dev_st->dirty.size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
   const size_t count =
      util_dynarray_num_elements(&dev_st->dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.producer_queue == queue) {
         if (post_prep_out)
            util_dynarray_append_typed(post_prep_out,
                                       struct hk_g17p_storage_dirty_entry, e);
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
   queue->g17p_storage.pool = VK_NULL_HANDLE;
   queue->g17p_storage.slots = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.counted = !kick;
   if (!kick && dev && dev->g17p_storage_decomp.initialized)
      p_atomic_inc(&dev->g17p_storage_decomp.active_queue_count);
}

void
hk_g17p_storage_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   if (queue->g17p_storage.counted) {
      queue->g17p_storage.counted = false;
      if (dev && dev->g17p_storage_decomp.initialized)
         p_atomic_dec(&dev->g17p_storage_decomp.active_queue_count);
   }
   if (queue->g17p_storage.pool != VK_NULL_HANDLE) {
      dev->vk.dispatch_table.DestroyCommandPool(
         hk_device_to_handle(dev), queue->g17p_storage.pool, NULL);
      queue->g17p_storage.pool = VK_NULL_HANDLE;
   }
   util_dynarray_fini(&queue->g17p_storage.slots);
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
};

struct hk_g17p_storage_splice {
   uint32_t before_cb_idx;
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
            VkResult res = disp->ResetCommandBuffer(slots[i].vk_cb, 0);
            if (res != VK_SUCCESS) {
               slots[i].done_point = 0;
               return res;
            }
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
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   for (uint32_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_prep_item *it = &items[i];
      if (it->bo)
         hk_cmd_buffer_retain_bo(cmd, it->bo);
      if (!it->base_addr ||
          !emit_layout_entry(cmd, it->image_type, &it->layout, it->base_addr,
                             it->base_mip, it->mip_count, it->base_layer,
                             it->layer_count, false /* reset_only */,
                             AGX_BARRIER_ALL, NULL)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         VkResult end_res = disp->EndCommandBuffer(vk_cb);
         return end_res != VK_SUCCESS ? end_res : VK_ERROR_UNKNOWN;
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
cmd_has_g17p_storage_state(const struct hk_g17p_storage_cmd_state *st)
{
   return st->dirty.size != 0 || st->clean_before_storage.size != 0 ||
          st->clean_after.size != 0 || st->evict_vas_before_storage.size != 0 ||
          st->evict_vas_after.size != 0 || st->uses_storage_shader ||
          st->writes_buffer_mem;
}

static void
append_prep_splice(struct hk_g17p_storage_dev_state *dev_st,
                   struct hk_queue *queue,
                   struct hk_g17p_storage_submit_ctx *ctx,
                   struct util_dynarray *all_items,
                   struct util_dynarray *splices,
                   const struct util_dynarray *cb_prep,
                   uint32_t before_cb_idx)
{
   if (cb_prep->size == 0)
      return;

   const uint32_t first_item = (uint32_t)util_dynarray_num_elements(
      all_items, struct hk_g17p_storage_prep_item);
   uint32_t added = 0;

   util_dynarray_foreach(cb_prep, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->image)
         continue;
      const uint64_t base = hk_image_base_address(e->image, 0);
      if (!base)
         continue;
      struct hk_device_memory *mem = e->image->planes[0].mem;
      struct agx_bo *bo = mem ? mem->bo : NULL;
      if (bo)
         agx_bo_reference(bo);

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
      util_dynarray_append_typed(&ctx->prepped_dirty,
                                 struct hk_g17p_storage_dirty_entry, *e);
      added++;
   }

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
emit_prep_splice(struct hk_device *dev, struct hk_queue *queue,
                 struct hk_g17p_storage_dev_state *dev_st,
                 struct hk_g17p_storage_submit_ctx *ctx,
                 const struct hk_g17p_storage_prep_item *it_arr,
                 const struct hk_g17p_storage_splice *sp,
                 struct vk_command_buffer **out_cbs, uint32_t *out_idx)
{
   uint32_t slot_idx = 0;
   VkCommandBuffer prep_vk_cb = VK_NULL_HANDLE;
   VkResult res = acquire_prep_slot(dev, queue, &slot_idx, &prep_vk_cb);
   if (res != VK_SUCCESS)
      return res;
   util_dynarray_append_typed(&ctx->used_slots, uint32_t, slot_idx);
   res = record_prep_cb(dev, prep_vk_cb, &it_arr[sp->first_item],
                        sp->item_count);
   if (res != VK_SUCCESS)
      return res;
   VK_FROM_HANDLE(hk_cmd_buffer, prep_cmd, prep_vk_cb);
   out_cbs[(*out_idx)++] = &prep_cmd->vk;
   p_atomic_inc(&dev_st->stats.submit_prepends);
   return VK_SUCCESS;
}

VkResult
hk_g17p_storage_submit_prepare(struct hk_device *dev, struct hk_queue *queue,
                               struct vk_queue_submit *submit,
                               struct hk_g17p_storage_submit_ctx *ctx,
                               struct vk_queue_submit **effective_out)
{
   memset(ctx, 0, sizeof(*ctx));
   ctx->effective = submit;
   *effective_out = submit;

   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
   if (!dev_st->initialized || !dev_st->enabled || !submit)
      return VK_SUCCESS;

   const bool has_dirty = p_atomic_read(&dev_st->dirty_count) != 0;
   if (submit->command_buffer_count == 0 &&
       (submit->signal_count == 0 || !has_dirty))
      return VK_SUCCESS;

   bool any_activity = has_dirty;
   if (!any_activity) {
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd_has_g17p_storage_state(&cmd->g17p_storage)) {
            any_activity = true;
            break;
         }
      }
   }
   if (!any_activity)
      return VK_SUCCESS;

   const uint64_t sub_n = p_atomic_inc_return(&dev_st->stats.submits);
   if (unlikely(dev_st->stats_enabled && (sub_n & 255u) == 0))
      hk_g17p_storage_stats_log(dev, "submit");

   struct util_dynarray all_items = UTIL_DYNARRAY_INIT;
   struct util_dynarray splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_prep = UTIL_DYNARRAY_INIT;
   ctx->used_slots = UTIL_DYNARRAY_INIT;
   ctx->inflight_slots = UTIL_DYNARRAY_INIT;
   ctx->prepped_dirty = UTIL_DYNARRAY_INIT;

   simple_mtx_lock(&dev_st->lock);
   const bool multi_queue = p_atomic_read(&dev_st->active_queue_count) > 1;
   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      util_dynarray_clear(&cb_prep);

      hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, queue, &cmd->g17p_storage,
                                             &cb_prep);
      append_prep_splice(dev_st, queue, ctx, &all_items, &splices, &cb_prep, i);
   }

   /* Whenever this submission signals a semaphore/fence or the device has
    * multiple active queues, drain this queue's remaining dirty entries into a
    * trailing post-prep CB before signals fire so no foreign queue ever races
    * to decompress in-flight compressed renders. */
   if (submit->signal_count > 0 || multi_queue) {
      util_dynarray_clear(&cb_prep);
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, queue, &cb_prep);
      append_prep_splice(dev_st, queue, ctx, &all_items, &splices, &cb_prep,
                         submit->command_buffer_count);
   }
   dev_sync_inflight_count(dev_st);
   simple_mtx_unlock(&dev_st->lock);
   util_dynarray_fini(&cb_prep);

   const uint32_t splice_count = (uint32_t)util_dynarray_num_elements(
      &splices, struct hk_g17p_storage_splice);
   if (splice_count == 0) {
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&ctx->used_slots);
      util_dynarray_fini(&ctx->inflight_slots);
      util_dynarray_fini(&ctx->prepped_dirty);
      return VK_SUCCESS;
   }

   const uint32_t total_cbs = submit->command_buffer_count + splice_count;
   struct vk_command_buffer **out_cbs;
   if (total_cbs <= HK_G17P_STORAGE_SUBMIT_INLINE_CBS) {
      out_cbs = ctx->inline_cbs;
   } else {
      ctx->heap_cbs = malloc(total_cbs * sizeof(*out_cbs));
      if (!ctx->heap_cbs) {
         util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
            agx_bo_unreference(&dev->dev, it->bo);
         util_dynarray_fini(&all_items);
         util_dynarray_fini(&splices);
         ctx->active = true;
         hk_g17p_storage_submit_retire(dev, queue, ctx,
                                       VK_ERROR_OUT_OF_HOST_MEMORY, 0);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      out_cbs = ctx->heap_cbs;
   }

   const struct hk_g17p_storage_splice *sp_arr = splices.data;
   const struct hk_g17p_storage_prep_item *it_arr = all_items.data;
   uint32_t sp_idx = 0;
   uint32_t out_idx = 0;
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      if (sp_idx < splice_count && sp_arr[sp_idx].before_cb_idx == i) {
         res = emit_prep_splice(dev, queue, dev_st, ctx, it_arr,
                                &sp_arr[sp_idx], out_cbs, &out_idx);
         if (res != VK_SUCCESS)
            break;
         sp_idx++;
      }
      out_cbs[out_idx++] = submit->command_buffers[i];
   }
   if (res == VK_SUCCESS && sp_idx < splice_count &&
       sp_arr[sp_idx].before_cb_idx == submit->command_buffer_count) {
      res = emit_prep_splice(dev, queue, dev_st, ctx, it_arr, &sp_arr[sp_idx],
                             out_cbs, &out_idx);
   }

   util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
      agx_bo_unreference(&dev->dev, it->bo);
   util_dynarray_fini(&all_items);
   util_dynarray_fini(&splices);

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

void
hk_g17p_storage_submit_retire(struct hk_device *dev, struct hk_queue *queue,
                              struct hk_g17p_storage_submit_ctx *ctx,
                              VkResult submit_result, uint64_t final_timeline)
{
   if (!ctx->active)
      return;

   const uint64_t assigned_point =
      submit_result == VK_SUCCESS ? final_timeline : 0;

   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);
   util_dynarray_foreach(&ctx->used_slots, uint32_t, idx) {
      if (*idx < n_slots)
         slots[*idx].done_point = assigned_point;
   }

   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
   if (ctx->inflight_slots.size != 0 && dev_st->initialized) {
      simple_mtx_lock(&dev_st->lock);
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
       * On a failed submit, restore popped dirty entries unless the image or
       * its backing memory was already forgotten while the submit was pending. */
      for (size_t k = 0; k < n_ours; ++k) {
         for (size_t i = 0; i < count; ++i) {
            if (items[i].id == ours[k].id && items[i].point == UINT64_MAX) {
               items[i].point = assigned_point;
               if (submit_result != VK_SUCCESS && !items[i].forgotten &&
                   k < n_prepped) {
                  dynarray_add_entry(&dev_st->dirty, &prepped[k]);
                  if (prepped[k].image)
                     p_atomic_set(&prepped[k].image->g17p_storage_dev_dirty, 1);
                  restored_dirty = true;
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
      simple_mtx_unlock(&dev_st->lock);
   }

   free(ctx->heap_cbs);
   ctx->heap_cbs = NULL;
   util_dynarray_fini(&ctx->used_slots);
   util_dynarray_fini(&ctx->inflight_slots);
   util_dynarray_fini(&ctx->prepped_dirty);
   ctx->active = false;
}
