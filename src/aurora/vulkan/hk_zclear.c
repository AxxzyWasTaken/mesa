/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "aurora/lib/agx_chip.h"
#include "util/format/u_format.h"
#include "util/os_misc.h"
#include "util/set.h"
#include "util/u_atomic.h"

#include "hk_attachment_footprint.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

static once_flag hk_zclear_env_once = ONCE_FLAG_INIT;
static const char *hk_zclear_stats_path;
static uint32_t hk_zclear_stats_every;

/* HK_ZCLEAR_STATS=<file>: append the counters to the file every
 * HK_ZCLEAR_STATS_EVERY submissions (1024 unless given). */
static void
hk_zclear_env_init(void)
{
   const char *every = os_get_option("HK_ZCLEAR_STATS_EVERY");
   hk_zclear_stats_every = every ? MAX2(atoi(every), 1) : 1024;
   hk_zclear_stats_path = os_get_option("HK_ZCLEAR_STATS");
   hk_zclear_stats_enabled = hk_zclear_stats_path != NULL;
}

static void
hk_zclear_init_stats_once(void)
{
   call_once(&hk_zclear_env_once, hk_zclear_env_init);
}

/* Depth layers that hold one value (struct hk_zclear_state). Only for chips
 * whose draws run the invalidation hook in hk_m5_note_render_resources(). */
bool
hk_zclear_device_enabled(const struct hk_device *dev)
{
   hk_zclear_init_stats_once();
   return agx_chip_zclear_depth_load(dev->dev.chip);
}

static inline bool
hk_zclear_overlaps(const struct hk_zclear_range *r, uint64_t lo, uint64_t hi)
{
   return r->lo < hi && lo < r->hi;
}

static bool
hk_zclear_deferred_overlaps(const struct hk_deferred_clear *e, uint64_t lo,
                            uint64_t hi)
{
   const struct hk_image *image = e->image;
   if (!image || !image->plane_count)
      return true;

   if (image->plane_count > 1 && hk_split_depth_stencil(image->vk.format)) {
      if (e->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         const struct hk_image_plane *p = &image->planes[0];
         if (!p->addr || !p->layout.size_B)
            return true;
         if (p->addr < hi && lo < p->addr + p->layout.size_B)
            return true;
      }
      if (e->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
         const struct hk_image_plane *p = &image->planes[1];
         if (!p->addr || !p->layout.size_B)
            return true;
         if (p->addr < hi && lo < p->addr + p->layout.size_B)
            return true;
      }
      return false;
   }

   uint64_t ilo, ihi;
   hk_image_va_range(image, &ilo, &ihi);
   if (ilo >= ihi)
      return true;
   return ilo < hi && lo < ihi;
}

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled || lo >= hi)
      return;

   unsigned kept = 0;
   for (unsigned i = 0; i < z->layer_count; ++i) {
      if (hk_zclear_overlaps(&z->layers[i].data, lo, hi) ||
          hk_zclear_overlaps(&z->layers[i].meta, lo, hi))
         continue;
      if (kept != i)
         z->layers[kept] = z->layers[i];
      kept++;
   }
   z->layer_count = kept;

   hk_cclear_write(cmd, lo, hi);

   if (unlikely(cmd->state.deferred_clear_count)) {
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
         struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
         if (!e->zclear_tainted && hk_zclear_deferred_overlaps(e, lo, hi))
            e->zclear_tainted = true;
      }
   }

   if (z->wrote_unknown)
      return;
   for (unsigned i = 0; i < z->range_count; ++i) {
      if (z->ranges[i].lo <= lo && hi <= z->ranges[i].hi)
         return;
   }
   if (z->range_count == HK_ZCLEAR_RANGES) {
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_ALL_RANGES);
      z->wrote_unknown = true;
      z->wrote_unknown_gen++;
      return;
   }
   z->ranges[z->range_count++] = (struct hk_zclear_range){lo, hi};
}

void
hk_zclear_write_image(struct hk_cmd_buffer *cmd, const struct hk_image *image)
{
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_zclear_write(cmd, lo, hi);
}

/* The texel and metadata ranges of `count` layers of a plane. */
static void
hk_zclear_layer_ranges(const struct hk_image *image, unsigned plane,
                       unsigned first, unsigned count,
                       struct hk_zclear_range *data,
                       struct hk_zclear_range *meta)
{
   const struct ail_layout *layout = &image->planes[plane].layout;
   const uint64_t base = hk_image_base_address(image, plane);

   *meta = (struct hk_zclear_range){0, 0};
   /* A single layer has no layer stride: the whole plane, texels and
    * metadata, as one range. */
   if (layout->depth_px == 1) {
      data->lo = base;
      data->hi = base + layout->size_B;
      return;
   }

   data->lo = base + (uint64_t)first * layout->layer_stride_B;
   data->hi = data->lo + (uint64_t)count * layout->layer_stride_B;
   if (layout->compressed) {
      meta->lo = base + layout->metadata_offset_B +
                 (uint64_t)first * layout->compression_layer_stride_B;
      meta->hi =
         meta->lo + (uint64_t)count * layout->compression_layer_stride_B;
   }
}

void
hk_zclear_write_layers(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                       unsigned plane, unsigned first, unsigned count)
{
   if (!cmd->zclear.enabled || plane >= image->plane_count)
      return;

   const struct hk_image_plane *p = &image->planes[plane];
   if (!p->addr)
      return;

   /* Only a plain two-dimensional array is laid out layer by layer the way
    * hk_zclear_layer_ranges() assumes; anything else is written whole. */
   if (image->vk.image_type != VK_IMAGE_TYPE_2D ||
       p->layout.depth_px != image->vk.array_layers ||
       (p->layout.depth_px > 1 && !p->layout.layer_stride_B) ||
       p->layout.sparse_residency || !count ||
       first > image->vk.array_layers ||
       count > image->vk.array_layers - first) {
      hk_zclear_write(cmd, p->addr, p->addr + p->layout.size_B);
      return;
   }

   struct hk_zclear_range data, meta;
   hk_zclear_layer_ranges(image, plane, first, count, &data, &meta);
   hk_zclear_write(cmd, data.lo, data.hi);
   hk_zclear_write(cmd, meta.lo, meta.hi);
}

static void
hk_zclear_write_view_aspect(struct hk_cmd_buffer *cmd, VkImageView _view,
                            VkImageAspectFlags aspect)
{
   VK_FROM_HANDLE(hk_image_view, view, _view);
   if (!view)
      return;

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   if (image->plane_count > 1 && hk_split_depth_stencil(image->vk.format)) {
      if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) {
         hk_zclear_write_layers(cmd, image, 0, view->vk.base_array_layer,
                                view->vk.layer_count);
      }
      if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) {
         hk_zclear_write_layers(cmd, image, 1, view->vk.base_array_layer,
                                view->vk.layer_count);
      }
      return;
   }

   for (unsigned p = 0; p < image->plane_count; ++p) {
      hk_zclear_write_layers(cmd, image, p, view->vk.base_array_layer,
                             view->vk.layer_count);
   }
}

/* Whether a plane of the image can be tracked: a single-sample depth or
 * stencil plane (standalone or split D/S), bound to a memory object and not
 * sparse. */
static bool
hk_zclear_plane_ok(const struct hk_image *image, unsigned plane)
{
   if (image->vk.image_type != VK_IMAGE_TYPE_2D ||
       plane >= image->plane_count ||
       (image->plane_count != 1 &&
        !(image->plane_count == 2 &&
          hk_split_depth_stencil(image->vk.format))) ||
       image->vk.mip_levels < 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return false;

   const struct hk_image_plane *p = &image->planes[plane];
   const struct ail_layout *layout = &p->layout;
   return p->addr && p->mem && !p->va && layout->size_B &&
          layout->depth_px == image->vk.array_layers &&
          !layout->sparse_residency && !layout->mipmapped_z &&
          layout->sample_count_sa == 1 &&
          (layout->format == PIPE_FORMAT_Z16_UNORM ||
           layout->format == PIPE_FORMAT_Z32_FLOAT ||
           layout->format == PIPE_FORMAT_S8_UINT);
}

bool
hk_zclear_describe_layer(const struct hk_image *image, unsigned plane,
                         unsigned layer, struct hk_zclear_layer *out)
{
   if (!hk_zclear_plane_ok(image, plane) || layer >= image->vk.array_layers)
      return false;

   const struct ail_layout *layout = &image->planes[plane].layout;
   const uint64_t base = hk_image_base_address(image, plane);
   struct hk_zclear_range data = {0, 0}, meta = {0, 0};

   if (image->vk.mip_levels == 1) {
      if (layout->depth_px > 1) {
         const uint64_t data_limit =
            layout->compressed ? layout->metadata_offset_B : layout->size_B;
         if (!layout->layer_stride_B || data_limit > layout->size_B ||
             layout->layer_stride_B > data_limit / layout->depth_px)
            return false;
         if (layout->compressed &&
             (!layout->metadata_offset_B ||
              layout->metadata_offset_B > layout->size_B ||
              !layout->compression_layer_stride_B ||
              layout->compression_layer_stride_B >
                 (layout->size_B - layout->metadata_offset_B) /
                    layout->depth_px))
            return false;
      }
      hk_zclear_layer_ranges(image, plane, layer, 1, &data, &meta);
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
         data.lo = spans.list[0].pointer;
         data.hi = data.lo + spans.list[0].size;
      } else {
         const uint64_t expected_meta_lo =
            base + layout->metadata_offset_B +
            (uint64_t)layer * layout->compression_layer_stride_B +
            layout->level_offsets_compressed_B[0];
         if (spans.count != 2 || spans.list[0].pointer != expected_data_lo ||
             !spans.list[0].size || spans.list[1].pointer != expected_meta_lo ||
             !spans.list[1].size)
            return false;
         data.lo = spans.list[0].pointer;
         data.hi = data.lo + spans.list[0].size;
         meta.lo = spans.list[1].pointer;
         meta.hi = meta.lo + spans.list[1].size;
      }
   }

   *out = (struct hk_zclear_layer){
      .data = data,
      .meta = meta,
      .width_px = layout->width_px,
      .height_px = layout->height_px,
      .layer = layer,
      .format = layout->format,
      .mem = image->planes[plane].mem,
      .compressed = layout->compressed,
   };
   return true;
}

static bool
hk_zclear_alias_gen_matches(const struct hk_device *dev, uint64_t alias_gen,
                            bool alias_gen_valid)
{
   if (!dev || !alias_gen_valid)
      return false;
   return __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) ==
          alias_gen;
}

/* Whether the layer's value can be relied on when its work is submitted:
 * every GPU write its bytes can get was one a recording noted
 * (hk_device_memory_writes_are_recorded()). */
static bool
hk_zclear_layer_intact(const struct hk_zclear_layer *layer, bool exposed)
{
   const uint64_t base = hk_device_memory_addr(layer->mem);
   if (layer->data.lo < base)
      return false;

   bool intact = hk_device_memory_writes_are_recorded(
      layer->mem, layer->data.lo - base, layer->data.hi - base, exposed);
   if (intact && layer->meta.lo < layer->meta.hi) {
      intact = layer->meta.lo >= base &&
               hk_device_memory_writes_are_recorded(
                  layer->mem, layer->meta.lo - base, layer->meta.hi - base,
                  exposed);
   }
   if (!intact)
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_SUBMIT_REACHED);
   return intact;
}

static bool
hk_zclear_same_layer(const struct hk_zclear_layer *a,
                     const struct hk_zclear_layer *b)
{
   return a->data.lo == b->data.lo && a->data.hi == b->data.hi &&
          a->meta.lo == b->meta.lo && a->meta.hi == b->meta.hi &&
          a->layer == b->layer && a->width_px == b->width_px &&
          a->height_px == b->height_px && a->format == b->format &&
          a->compressed == b->compressed;
}

static void
hk_zclear_add(struct hk_zclear_layer *layers, uint8_t *count,
              const struct hk_zclear_layer *layer)
{
   for (unsigned i = 0; i < *count; ++i) {
      if (hk_zclear_same_layer(&layers[i], layer)) {
         layers[i] = *layer;
         return;
      }
   }
   if (*count == HK_ZCLEAR_LAYERS) {
      memmove(&layers[0], &layers[1],
              (HK_ZCLEAR_LAYERS - 1) * sizeof(layers[0]));
      (*count)--;
   }
   layers[(*count)++] = *layer;
}

static bool
hk_zclear_has_queued_imm_writes(const struct hk_cmd_buffer *cmd)
{
   const struct hk_cs *open[] = {cmd->current_cs.cs, cmd->current_cs.pre_gfx,
                                 cmd->current_cs.post_gfx};
   for (unsigned i = 0; i < ARRAY_SIZE(open); ++i) {
      if (open[i] && open[i]->imm_writes.size)
         return true;
   }
   return false;
}

static void
hk_zclear_add_layers(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                     unsigned plane, unsigned first, unsigned count,
                     uint32_t value, bool exposed, bool layout_hidden,
                     uint8_t sync_reach, bool hidden_shader, uint64_t alias_gen,
                     bool alias_gen_valid)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!hk_zclear_plane_ok(image, plane) || !count ||
       count > HK_ZCLEAR_LAYERS || first > image->vk.array_layers ||
       count > image->vk.array_layers - first)
      return;

   bool eff_exposed = exposed;
   bool eff_hidden = false;
   bool eff_sync_hidden = false;
   uint8_t eff_sync_reach = 0;
   bool eff_hidden_shader = false;
   bool eff_gen_valid = false;
   uint64_t eff_gen = 0;

   if (hidden_shader) {
      if (alias_gen_valid) {
         eff_hidden_shader = true;
         eff_gen = alias_gen;
         eff_gen_valid = true;
         if (layout_hidden && hk_cclear_image_is_non_aliased(image)) {
            eff_hidden = true;
         } else if (!layout_hidden && !exposed && sync_reach != 0 &&
                    hk_cclear_image_is_non_aliased(image)) {
            eff_sync_hidden = true;
            eff_sync_reach = sync_reach;
         }
      } else {
         eff_exposed = true;
      }
   } else if (layout_hidden || (!exposed && sync_reach != 0)) {
      struct hk_device *dev =
         cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
      if (dev) {
         const uint64_t gen =
            __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
         if (hk_cclear_image_is_non_aliased(image)) {
            if (layout_hidden) {
               eff_hidden = true;
            } else {
               eff_sync_hidden = true;
               eff_sync_reach = sync_reach;
            }
            eff_gen = gen;
            eff_gen_valid = true;
         }
      }
   }

   bool added = false;
   for (unsigned i = 0; i < count; ++i) {
      struct hk_zclear_layer layer;
      if (!hk_zclear_describe_layer(image, plane, first + i, &layer))
         continue;
      layer.value = value;
      layer.exposed = eff_exposed;
      layer.layout_hidden = eff_hidden;
      layer.sync_hidden = eff_sync_hidden;
      layer.sync_reach = eff_sync_reach;
      layer.hidden_shader = eff_hidden_shader;
      layer.alias_gen = eff_gen;
      layer.alias_gen_valid = eff_gen_valid;
      hk_zclear_add(z->layers, &z->layer_count, &layer);
      added = true;
   }
   if (added)
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_SET);
}

void
hk_zclear_set_ex(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                 unsigned plane, unsigned first, unsigned count, uint32_t value,
                 bool layout_hidden)
{
   struct hk_zclear_state *z = &cmd->zclear;

   /* Only a clear recorded on its own (or flushed at vkEndCommandBuffer(),
    * where no later command in this buffer can overwrite it): one that runs
    * inside other work (a deferred clear flushed by work that follows it, a
    * clear a meta operation makes on the way, or a layout-transition metadata
    * init) may be followed by writes that were noted before it. */
   if (!z->enabled || z->internal_depth != 1 || cmd->sync.xfer_depth > 1 ||
       (cmd->state.deferred_clear_flushing &&
        !cmd->state.deferred_clear_flushing_at_end) ||
       cmd->in_meta || cmd->sync.brl_transition_active)
      return;
   /* Nor a clear recorded while a pass is open (the load-op clears of a
    * stream that ended empty in the middle of its pass, hk_optimize_empty_vdm()):
    * the draws that follow in the pass write the layer, and the pass was
    * noted when it began. A pass that ends empty has no such draws. */
   if (z->pass_depth)
      return;
   /* Nor one recorded under conditional rendering, whatever the kind of
    * clear: the state must not depend on which work the condition skips. */
   if (cmd->state.conditional.active)
      return;
   /* Nor while a write queued earlier is still to be emitted
    * (hk_dispatch_imm_writes()): it may land after the fill. */
   if (hk_zclear_has_queued_imm_writes(cmd))
      return;

   hk_zclear_add_layers(cmd, image, plane, first, count, value, false,
                        layout_hidden, 0, false, 0, false);
}

void
hk_zclear_set(struct hk_cmd_buffer *cmd, const struct hk_image *image,
              unsigned plane, unsigned first, unsigned count, uint32_t value)
{
   hk_zclear_set_ex(cmd, image, plane, first, count, value, false);
}

void
hk_zclear_note_clear_sync(struct hk_cmd_buffer *cmd,
                          const struct hk_image *image, unsigned plane,
                          unsigned first, unsigned count, uint32_t value,
                          bool exposed, bool layout_hidden, uint8_t sync_reach,
                          bool hidden_shader, uint64_t alias_gen,
                          bool alias_gen_valid)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled || z->pass_depth || cmd->state.conditional.active ||
       (cmd->in_meta && !cmd->state.deferred_clear_flushing) ||
       cmd->sync.brl_transition_active || hk_zclear_has_queued_imm_writes(cmd))
      return;

   hk_zclear_add_layers(cmd, image, plane, first, count, value, exposed,
                        layout_hidden, sync_reach, hidden_shader, alias_gen,
                        alias_gen_valid);
}

void
hk_zclear_note_clear_ex(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                        unsigned plane, unsigned first, unsigned count,
                        uint32_t value, bool exposed, bool layout_hidden,
                        bool hidden_shader, uint64_t alias_gen,
                        bool alias_gen_valid)
{
   hk_zclear_note_clear_sync(cmd, image, plane, first, count, value, exposed,
                             layout_hidden, 0, hidden_shader, alias_gen,
                             alias_gen_valid);
}

void
hk_zclear_note_clear(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                     unsigned plane, unsigned first, unsigned count,
                     uint32_t value, bool exposed)
{
   hk_zclear_note_clear_ex(cmd, image, plane, first, count, value, exposed,
                           false, false, 0, false);
}

void
hk_zclear_note_clear_aspect_sync(struct hk_cmd_buffer *cmd,
                                 const struct hk_image *image,
                                 VkImageAspectFlags aspect, unsigned first,
                                 unsigned count,
                                 const VkClearDepthStencilValue *value,
                                 bool exposed, bool layout_hidden,
                                 uint8_t sync_reach, bool hidden_shader,
                                 uint64_t alias_gen, bool alias_gen_valid)
{
   if (!cmd->zclear.enabled || !image || !value)
      return;

   if ((aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && image->plane_count > 0) {
      const enum pipe_format fmt = image->planes[0].layout.format;
      if (fmt == PIPE_FORMAT_Z16_UNORM) {
         hk_zclear_note_clear_sync(cmd, image, 0, first, count,
                                   hk_pack_z16_unorm(value->depth), exposed,
                                   layout_hidden, sync_reach, hidden_shader,
                                   alias_gen, alias_gen_valid);
      } else if (fmt == PIPE_FORMAT_Z32_FLOAT) {
         hk_zclear_note_clear_sync(cmd, image, 0, first, count, fui(value->depth),
                                   exposed, layout_hidden, sync_reach,
                                   hidden_shader, alias_gen, alias_gen_valid);
      }
   }
   if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) {
      const unsigned plane =
         (image->plane_count > 1 && hk_split_depth_stencil(image->vk.format))
            ? 1
            : 0;
      if (plane < image->plane_count &&
          image->planes[plane].layout.format == PIPE_FORMAT_S8_UINT) {
         hk_zclear_note_clear_sync(cmd, image, plane, first, count,
                                   value->stencil & 0xffu, exposed,
                                   layout_hidden, sync_reach, hidden_shader,
                                   alias_gen, alias_gen_valid);
      }
   }
}

void
hk_zclear_note_clear_aspect_ex(struct hk_cmd_buffer *cmd,
                               const struct hk_image *image,
                               VkImageAspectFlags aspect, unsigned first,
                               unsigned count,
                               const VkClearDepthStencilValue *value,
                               bool exposed, bool layout_hidden,
                               bool hidden_shader, uint64_t alias_gen,
                               bool alias_gen_valid)
{
   hk_zclear_note_clear_aspect_sync(cmd, image, aspect, first, count, value,
                                    exposed, layout_hidden, 0, hidden_shader,
                                    alias_gen, alias_gen_valid);
}

void
hk_zclear_note_clear_aspect(struct hk_cmd_buffer *cmd,
                            const struct hk_image *image,
                            VkImageAspectFlags aspect, unsigned first,
                            unsigned count,
                            const VkClearDepthStencilValue *value, bool exposed)
{
   hk_zclear_note_clear_aspect_ex(cmd, image, aspect, first, count, value,
                                  exposed, false, false, 0, false);
}

static void
hk_zclear_try_aspect(const struct hk_cmd_buffer *cmd,
                     const VkRenderingInfo *info,
                     const VkRenderingAttachmentInfo *att, bool is_stencil,
                     struct hk_zclear_aspect *out)
{
   const struct hk_zclear_state *z = &cmd->zclear;
   const struct hk_cclear_state *c = &cmd->cclear;

   if (!att || att->imageView == VK_NULL_HANDLE ||
       att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
       (att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
        att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE &&
        att->storeOp != VK_ATTACHMENT_STORE_OP_NONE) ||
       att->resolveMode != VK_RESOLVE_MODE_NONE)
      return;

   VK_FROM_HANDLE(hk_image_view, view, att->imageView);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const unsigned plane =
      (is_stencil && image->plane_count > 1 &&
       hk_split_depth_stencil(image->vk.format))
         ? 1
         : 0;

   if (!hk_zclear_plane_ok(image, plane))
      return;

   const enum pipe_format fmt = image->planes[plane].layout.format;
   if (is_stencil ? fmt != PIPE_FORMAT_S8_UINT
                  : (fmt != PIPE_FORMAT_Z16_UNORM &&
                     fmt != PIPE_FORMAT_Z32_FLOAT))
      return;

   if (view->vk.layer_count != 1 || view->vk.base_mip_level != 0 ||
       view->vk.base_array_layer >= image->vk.array_layers ||
       view->vk.format != image->vk.format || info->renderArea.offset.x != 0 ||
       info->renderArea.offset.y != 0 ||
       info->renderArea.extent.width != image->vk.extent.width ||
       info->renderArea.extent.height != image->vk.extent.height)
      return;

   struct hk_zclear_layer want;
   if (!hk_zclear_describe_layer(image, plane, view->vk.base_array_layer,
                                 &want))
      return;

   const bool att_layout_hides = hk_cclear_image_layout_hides_storage(
      image, image->vk.usage, att->imageLayout);
   const bool att_general = att->imageLayout == VK_IMAGE_LAYOUT_GENERAL;

   for (unsigned i = 0; i < z->layer_count; ++i) {
      if (hk_zclear_same_layer(&z->layers[i], &want)) {
         out->use = HK_ZCLEAR_USE_LOCAL;
         out->layer = z->layers[i];
         out->layer.layout_hidden &= att_layout_hides;
         out->layer.sync_hidden &=
            att_general && (out->layer.sync_reach & HK_CSYNC_SHADERS) == 0;
         break;
      }
   }

   if (!out->use && !z->wrote_unknown) {
      bool written = false;
      for (unsigned i = 0; i < z->range_count && !written; ++i) {
         written =
            hk_zclear_overlaps(&want.data, z->ranges[i].lo, z->ranges[i].hi) ||
            hk_zclear_overlaps(&want.meta, z->ranges[i].lo, z->ranges[i].hi);
      }
      if (!written) {
         const bool not_exposed_by_range =
            !c->expose_all &&
            !hk_cclear_ranges_overlap(hk_cclear_expose_ranges_ro(c),
                                      c->expose_range_count, want.data.lo,
                                      want.data.hi, want.meta.lo, want.meta.hi);
         out->use = HK_ZCLEAR_USE_ENTRY;
         out->layer = want;
         out->layer.exposed = z->wrote_shader;
         out->layer.layout_hidden = att_layout_hides && not_exposed_by_range;
         out->layer.sync_hidden =
            !att_layout_hides && att_general && not_exposed_by_range;
         out->layer.sync_shader_hit = c->shader_hit_from;
         out->layer.sync_reaches_shader = hk_csync_stages_reaching_shaders(c);
      }
   }

   hk_zclear_stat_inc(out->use == HK_ZCLEAR_USE_LOCAL   ? HK_ZCLEAR_STAT_PASS_LOCAL
                      : out->use == HK_ZCLEAR_USE_ENTRY ? HK_ZCLEAR_STAT_PASS_ENTRY
                                                        : HK_ZCLEAR_STAT_PASS_NONE);
}

/* A pass begins: decide whether its depth/stencil tiles may start from a value
 * their layers hold, then note what its attachments write. */
void
hk_zclear_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled)
      return;
   z->pending = (struct hk_zclear_pass){0};
   if (z->pass_depth != UINT8_MAX)
      z->pass_depth++;

   const VkRenderingAttachmentInfo *depth = info->pDepthAttachment;
   const VkRenderingAttachmentInfo *stencil = info->pStencilAttachment;

   if (!cmd->in_meta && !cmd->sync.xfer_depth && !z->internal_depth &&
       !(info->flags & VK_RENDERING_RESUMING_BIT) && !info->viewMask &&
       info->layerCount == 1) {
      hk_zclear_try_aspect(cmd, info, depth, false, &z->pending.depth);
      hk_zclear_try_aspect(cmd, info, stencil, true, &z->pending.stencil);
   }

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      hk_zclear_write_view_aspect(cmd, info->pColorAttachments[i].imageView,
                                  VK_IMAGE_ASPECT_COLOR_BIT);
      if (info->pColorAttachments[i].resolveMode != VK_RESOLVE_MODE_NONE) {
         hk_zclear_write_view_aspect(
            cmd, info->pColorAttachments[i].resolveImageView,
            VK_IMAGE_ASPECT_COLOR_BIT);
      }
   }
   if (depth) {
      hk_zclear_write_view_aspect(cmd, depth->imageView,
                                  VK_IMAGE_ASPECT_DEPTH_BIT);
      if (depth->resolveMode != VK_RESOLVE_MODE_NONE) {
         hk_zclear_write_view_aspect(cmd, depth->resolveImageView,
                                     VK_IMAGE_ASPECT_DEPTH_BIT);
      }
   }
   if (stencil) {
      hk_zclear_write_view_aspect(cmd, stencil->imageView,
                                  VK_IMAGE_ASPECT_STENCIL_BIT);
      if (stencil->resolveMode != VK_RESOLVE_MODE_NONE) {
         hk_zclear_write_view_aspect(cmd, stencil->resolveImageView,
                                     VK_IMAGE_ASPECT_STENCIL_BIT);
      }
   }
}

static void
hk_zclear_resolve_aspect(const struct hk_device *dev,
                         struct hk_zclear_aspect *a,
                         const struct hk_zclear_layer *live,
                         uint8_t live_count, bool once)
{
   a->start_from_value = false;
   a->hidden_intact = false;
   if (!a->use || !once)
      return;

   bool filled = false, exposed = a->layer.exposed, hidden = false;
   if (a->use == HK_ZCLEAR_USE_LOCAL) {
      const bool gen_ok = hk_zclear_alias_gen_matches(
         dev, a->layer.alias_gen, a->layer.alias_gen_valid);
      filled = true;
      exposed = a->layer.exposed || (a->layer.hidden_shader && !gen_ok);
      hidden = (a->layer.layout_hidden || a->layer.sync_hidden) &&
               !a->layer.exposed && gen_ok;
      a->value = a->layer.value;
   } else {
      for (unsigned i = 0; i < live_count; ++i) {
         if (hk_zclear_same_layer(&live[i], &a->layer)) {
            const bool gen_ok = hk_zclear_alias_gen_matches(
               dev, live[i].alias_gen, live[i].alias_gen_valid);
            const bool still_layout_hidden =
               live[i].layout_hidden && a->layer.layout_hidden && gen_ok;
            const bool still_sync_hidden =
               live[i].sync_hidden && a->layer.sync_hidden && gen_ok &&
               (live[i].sync_reach & a->layer.sync_reaches_shader) == 0;
            const bool sync_shader_safe =
               live[i].sync_hidden && a->layer.sync_hidden && gen_ok &&
               (live[i].sync_reach & a->layer.sync_shader_hit) == 0;
            const bool have_exposed =
               live[i].exposed || (live[i].hidden_shader && !gen_ok);
            filled = true;
            exposed =
               have_exposed ||
               (a->layer.exposed && !still_layout_hidden && !sync_shader_safe);
            hidden =
               (still_layout_hidden || still_sync_hidden) && !have_exposed;
            a->value = live[i].value;
            break;
         }
      }
   }
   a->start_from_value = filled && hk_zclear_layer_intact(&a->layer, exposed);
   a->hidden_intact = a->start_from_value && hidden;
   hk_zclear_stat_inc(a->start_from_value ? HK_ZCLEAR_STAT_SUBMIT_VALUE
                                          : HK_ZCLEAR_STAT_SUBMIT_LOAD);
}

/* Decides, for one submission, which passes start their depth/stencil tiles
 * from a value: the layers a command buffer leaves filled reach the passes of
 * the command buffers after it that nothing wrote in between. Every noted
 * stream gets a decision each time, so one from an earlier submission of the
 * same command buffer is never reused. */
void
hk_zclear_resolve_mode(struct hk_device *dev,
                       struct vk_command_buffer *const *cmds, unsigned count,
                       bool enabled)
{
   if (!agx_chip_zclear_depth_load(dev->dev.chip))
      return;

   /* hk_zclear_layer_intact() rejects memory used for sparse bindings. */
   struct hk_zclear_layer live[HK_ZCLEAR_LAYERS];
   uint8_t live_count = 0;

   /* For large submissions, detect duplicate command buffers in O(n) via
    * pointer sets instead of an O(n^2) scan; typical batches (<= 16) stay
    * allocation-free on the stack. */
   struct set *seen = NULL;
   struct set *dups = NULL;
   if (unlikely(enabled && count > 16)) {
      seen = _mesa_pointer_set_create(NULL);
      dups = _mesa_pointer_set_create(NULL);
      if (seen && dups) {
         for (unsigned c = 0; c < count; ++c) {
            if (_mesa_set_search(seen, cmds[c]))
               _mesa_set_add(dups, cmds[c]);
            else
               _mesa_set_add(seen, cmds[c]);
         }
      }
   }

   for (unsigned c = 0; c < count; ++c) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[c];
      struct hk_zclear_state *z = &cmd->zclear;
      const struct hk_cclear_state *cc = &cmd->cclear;

      /* Events can synchronize with the host inside a submission. */
      if (cmd->state.uses_events)
         live_count = 0;

      if (z->has_passes) {
         /* One decision per stream: a command buffer submitted twice at
          * once gets none. */
         bool once = enabled && z->enabled && !cmd->state.uses_events;
         if (once && count > 1) {
            if (unlikely(count > 16)) {
               once = (seen && dups) ? !_mesa_set_search(dups, cmds[c]) : false;
            } else {
               for (unsigned o = 0; o < count && once; ++o)
                  once = o == c || cmds[o] != cmds[c];
            }
         }

         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type != HK_CS_VDM || !hk_zclear_pass_has_use(&cs->zclear))
               continue;

            hk_zclear_resolve_aspect(dev, &cs->zclear.depth, live, live_count,
                                     once);
            hk_zclear_resolve_aspect(dev, &cs->zclear.stencil, live, live_count,
                                     once);
         }
      }

      if (!z->enabled || z->wrote_unknown || cmd->state.uses_events) {
         live_count = 0;
      } else {
         unsigned kept = 0;
         for (unsigned i = 0; i < live_count; ++i) {
            bool written = false;
            for (unsigned r = 0; r < z->range_count && !written; ++r) {
               written = hk_zclear_overlaps(&live[i].data, z->ranges[r].lo,
                                            z->ranges[r].hi) ||
                         hk_zclear_overlaps(&live[i].meta, z->ranges[r].lo,
                                            z->ranges[r].hi);
            }
            if (written)
               continue;
            if (kept != i)
               live[kept] = live[i];
            if ((live[kept].layout_hidden || live[kept].sync_hidden) &&
                (cc->expose_all ||
                 hk_cclear_ranges_overlap(
                    hk_cclear_expose_ranges_ro(cc), cc->expose_range_count,
                    live[kept].data.lo, live[kept].data.hi, live[kept].meta.lo,
                    live[kept].meta.hi))) {
               live[kept].layout_hidden = false;
               live[kept].sync_hidden = false;
            }
            const bool gen_ok = hk_zclear_alias_gen_matches(
               dev, live[kept].alias_gen, live[kept].alias_gen_valid);
            /* Wherever in the command buffer its dispatches are. */
            if (z->wrote_shader) {
               if (live[kept].layout_hidden && gen_ok) {
                  live[kept].hidden_shader = true;
               } else if (live[kept].sync_hidden && gen_ok &&
                          (live[kept].sync_reach & cc->shader_hit_from) == 0) {
                  live[kept].hidden_shader = true;
               } else {
                  live[kept].exposed = true;
                  live[kept].sync_hidden = false;
               }
            }
            if (live[kept].sync_hidden) {
               live[kept].sync_reach =
                  hk_csync_apply(cc, live[kept].sync_reach);
            }
            kept++;
         }
         live_count = kept;
      }

      if (z->enabled && !cmd->state.uses_events) {
         for (unsigned i = 0; i < z->layer_count; ++i) {
            struct hk_zclear_layer out = z->layers[i];
            const bool gen_ok = hk_zclear_alias_gen_matches(
               dev, out.alias_gen, out.alias_gen_valid);
            if (out.hidden_shader && !gen_ok) {
               out.exposed = true;
               out.layout_hidden = false;
               out.sync_hidden = false;
            } else if ((out.layout_hidden || out.sync_hidden) && !gen_ok) {
               out.layout_hidden = false;
               out.sync_hidden = false;
            }
            hk_zclear_add(live, &live_count, &out);
         }
      }
   }

   if (seen)
      _mesa_set_destroy(seen, NULL);
   if (dups)
      _mesa_set_destroy(dups, NULL);

   call_once(&hk_zclear_env_once, hk_zclear_env_init);
   if (unlikely(hk_zclear_stats_path)) {
      static uint32_t calls;
      if ((p_atomic_inc_return(&calls) % hk_zclear_stats_every) == 0) {
         FILE *f = fopen(hk_zclear_stats_path, "a");
         if (f) {
            static const char *const names[HK_ZCLEAR_STAT_COUNT] = {
               "set", "pass_local", "pass_entry", "pass_none", "submit_value",
               "submit_load", "all_compute", "all_pre_gfx", "all_post_gfx",
               "all_shader", "all_secondary", "all_ranges", "shader",
               "submit_reached",
            };
            for (unsigned i = 0; i < HK_ZCLEAR_STAT_COUNT; ++i) {
               fprintf(f, "%s=%u%c", names[i],
                       p_atomic_read(&hk_zclear_stats[i]),
                       i + 1 == HK_ZCLEAR_STAT_COUNT ? '\n' : ' ');
            }
            fclose(f);
         }
      }
   }
}

void
hk_zclear_resolve(struct hk_device *dev, struct vk_command_buffer *const *cmds,
                  unsigned count, bool bindings_ready)
{
   hk_zclear_init_stats_once();
   hk_zclear_resolve_mode(dev, cmds, count, bindings_ready);
}
