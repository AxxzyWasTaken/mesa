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

#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

bool
hk_cclear_texel_value(enum pipe_format format, const VkClearColorValue *clear,
                      VkClearColorValue *texel)
{
   const struct util_format_description *desc = util_format_description(format);
   const int first = util_format_get_first_non_void_channel(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN || !desc->is_array ||
       first < 0 || desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return false;

   /* The tile takes integers as they are. It converts normalized values, and
    * may round another way than the fill does. */
   const bool integer = util_format_is_pure_integer(format);
   const struct util_format_channel_description *chan = &desc->channel[first];
   if (chan->size > 32 ||
       (!integer && (chan->type != UTIL_FORMAT_TYPE_FLOAT || chan->size < 16)))
      return false;

   uint32_t packed[4] = {0};
   util_format_pack_rgba(format, packed, clear, 1);
   util_format_unpack_rgba(format, texel, packed, 1);

   if (!integer) {
      /* Shaders may flush denormals, of the format or of a 32-bit float, and
       * change the bits of a NaN. */
      const float smallest = chan->size == 16 ? 0x1p-14f : FLT_MIN;
      for (unsigned i = 0; i < 4; ++i) {
         const float v = texel->float32[i];
         if (!isfinite(v) || (v != 0.0f && fabsf(v) < smallest))
            return false;
      }
   }
   return true;
}

/* A plain two-dimensional image of one uncompressed level and layer. */
static bool
hk_cclear_describe(const struct hk_image *image, struct hk_cclear_layer *out)
{
   const struct hk_image_plane *plane = &image->planes[0];
   const struct ail_layout *layout = &plane->layout;

   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->plane_count != 1 ||
       image->vk.mip_levels != 1 || image->vk.array_layers != 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       !plane->addr || !plane->mem || plane->va || layout->compressed ||
       layout->sparse_residency || !layout->size_B)
      return false;

   *out = (struct hk_cclear_layer){
      .lo = plane->addr,
      .hi = plane->addr + layout->size_B,
      .format = layout->format,
      .width = image->vk.extent.width,
      .height = image->vk.extent.height,
      .mem = plane->mem,
   };
   return true;
}

static inline bool
hk_cclear_overlaps(const struct hk_cclear_layer *layer, uint64_t lo,
                   uint64_t hi)
{
   return layer->lo < hi && lo < layer->hi;
}

static bool
hk_cclear_same(const struct hk_cclear_layer *a, const struct hk_cclear_layer *b)
{
   return a->lo == b->lo && a->hi == b->hi && a->format == b->format &&
          a->width == b->width && a->height == b->height;
}

static void
hk_cclear_drop_range(struct hk_cclear_layer *layers, uint8_t *count,
                     uint64_t lo, uint64_t hi)
{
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

static const struct hk_cs *
hk_cclear_tail(const struct hk_cmd_buffer *cmd)
{
   return list_is_empty(&cmd->control_streams)
             ? NULL
             : list_last_entry(&cmd->control_streams, struct hk_cs, node);
}

/* Whether the noted fills still are the last recorded work. */
static bool
hk_cclear_fills_last(const struct hk_cmd_buffer *cmd)
{
   const struct hk_cclear_state *c = &cmd->cclear;
   return !cmd->current_cs.gfx && cmd->sync.next_seq == c->seq &&
          hk_cclear_tail(cmd) == c->tail && c->tail &&
          c->tail->stats.cmds == c->tail_cmds &&
          (!c->open || c->open->stats.cmds == c->open_cmds);
}

void
hk_cclear_fills_begin(struct hk_cmd_buffer *cmd)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (c->layer_count && !hk_cclear_fills_last(cmd))
      c->layer_count = 0;
}

void
hk_cclear_note_fill(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    enum pipe_format format, const VkClearColorValue *value)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!cmd->zclear.enabled)
      return;

   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   if (c->layer_count)
      hk_cclear_drop_range(c->layers, &c->layer_count, lo, hi);

   struct hk_cclear_layer layer;
   if (!value || cmd->state.conditional.active ||
       c->layer_count == HK_CCLEAR_LAYERS ||
       !hk_cclear_describe(image, &layer) ||
       (format != PIPE_FORMAT_NONE && format != layer.format) ||
       !hk_cclear_texel_value(layer.format, value, &layer.value))
      return;
   c->layers[c->layer_count++] = layer;

   /* For the passes recorded from now on. A pass that reads a mix of two
    * values builds a program no submission uses. */
   for (unsigned i = 0; i < ARRAY_SIZE(image->cclear_value); ++i)
      p_atomic_set(&image->cclear_value[i], layer.value.uint32[i]);
   p_atomic_set(&image->cclear_passes, HK_CCLEAR_PASSES);
}

void
hk_cclear_fills_end(struct hk_cmd_buffer *cmd)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!c->layer_count)
      return;

   c->tail = hk_cclear_tail(cmd);
   c->tail_cmds = c->tail ? c->tail->stats.cmds : 0;
   c->open = cmd->current_cs.cs;
   c->open_cmds = c->open ? c->open->stats.cmds : 0;
   c->seq = cmd->sync.next_seq;
}

/* A pass begins: note the attachments that may start from the value their
 * image was last filled with. Call it before hk_zclear_begin_rendering()
 * notes that the pass writes them. */
void
hk_cclear_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct hk_cclear_state *c = &cmd->cclear;
   const struct hk_zclear_state *z = &cmd->zclear;

   c->layer_count = 0;
   c->pending_count = 0;
   if (!z->enabled || z->wrote_unknown || z->internal_depth || cmd->in_meta ||
       cmd->sync.xfer_depth ||
       (info->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) ||
       info->viewMask || info->layerCount != 1)
      return;

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      if (!view)
         continue;
      struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);
      const uint32_t passes = p_atomic_read(&image->cclear_passes);
      if (likely(!passes))
         continue;

      struct hk_cclear_layer layer;
      if (c->pending_count == HK_CCLEAR_ATTACHMENTS ||
          att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
          (att->storeOp != VK_ATTACHMENT_STORE_OP_STORE &&
           att->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE) ||
          att->resolveMode != VK_RESOLVE_MODE_NONE ||
          !hk_cclear_describe(image, &layer) ||
          (view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
           view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
          view->vk.base_mip_level || view->vk.base_array_layer ||
          view->vk.layer_count != 1 ||
          hk_format_to_pipe_format(view->vk.format) != layer.format ||
          info->renderArea.offset.x || info->renderArea.offset.y ||
          info->renderArea.extent.width != layer.width ||
          info->renderArea.extent.height != layer.height)
         continue;

      bool written = false;
      for (unsigned r = 0; r < z->range_count && !written; ++r)
         written = hk_cclear_overlaps(&layer, z->ranges[r].lo, z->ranges[r].hi);
      if (written)
         continue;

      for (unsigned v = 0; v < ARRAY_SIZE(image->cclear_value); ++v)
         layer.value.uint32[v] = p_atomic_read(&image->cclear_value[v]);
      layer.exposed = z->wrote_shader;
      /* If another thread changed it meanwhile, that is as good. */
      p_atomic_cmpxchg(&image->cclear_passes, passes, passes - 1);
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
   if (c->layer_count &&
       (!hk_cclear_fills_last(cmd) || vk_command_buffer_has_error(&cmd->vk)))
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
   cmd->cclear.passes = NULL;
   cmd->cclear.layer_count = 0;
   cmd->cclear.pending_count = 0;
}

static void
hk_cclear_decide(struct hk_cclear_pass *pass,
                 const struct hk_cclear_layer *live, unsigned live_count)
{
   unsigned filled = 0, first = 0;
   for (unsigned i = 0; i < pass->count; ++i) {
      const struct hk_cclear_layer *want = &pass->layers[i];
      const struct hk_cclear_layer *have = NULL;
      for (unsigned l = 0; l < live_count && !have; ++l) {
         if (hk_cclear_same(&live[l], want))
            have = &live[l];
      }

      const uint64_t base = hk_device_memory_addr(want->mem);
      if (!have) {
         pass->miss = "not filled";
      } else if (memcmp(&have->value, &want->value, sizeof(want->value))) {
         pass->miss = "other value";
      } else if (want->lo < base ||
                 !hk_device_memory_writes_are_recorded(
                    want->mem, want->lo - base, want->hi - base,
                    want->exposed || have->exposed)) {
         pass->miss = "reachable";
      } else {
         if (!filled++)
            first = i;
      }
   }

   if (!filled)
      return;
   if (filled == pass->count) {
      pass->chosen = &pass->programs[filled > 1 ? filled : 0];
      for (unsigned i = 0; i < pass->count; ++i)
         pass->chosen_rts |= BITFIELD_BIT(pass->rt[i]);
   } else {
      pass->chosen = &pass->programs[first];
      pass->chosen_rts = BITFIELD_BIT(pass->rt[first]);
   }
}

/* Decide, for one submission, which passes start attachments from a value.
 * Every pass gets a decision each time, so none is left from an earlier
 * submission of its command buffer. */
void
hk_cclear_resolve(struct hk_device *dev, struct vk_command_buffer *const *cmds,
                  unsigned count)
{
   /* A sparse binding can map the same memory at another address. */
   const bool allowed = p_atomic_read(&dev->sparse_used) == 0;
   struct hk_cclear_layer live[HK_CCLEAR_LAYERS];
   uint8_t live_count = 0;

   for (unsigned i = 0; i < count; ++i)
      ((struct hk_cmd_buffer *)cmds[i])->cclear.resolved = false;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[i];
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
         pass->miss = NULL;
         if (allowed && !again)
            hk_cclear_decide(pass, live, live_count);
      }

      if (z->wrote_unknown)
         live_count = 0;
      for (unsigned r = 0; r < z->range_count && live_count; ++r) {
         hk_cclear_drop_range(live, &live_count, z->ranges[r].lo,
                              z->ranges[r].hi);
      }
      /* Wherever in the command buffer its dispatches are. */
      for (unsigned l = 0; l < live_count; ++l)
         live[l].exposed |= z->wrote_shader;

      if (!z->enabled || cmd->state.uses_events)
         continue;
      for (unsigned l = 0; l < c->layer_count; ++l) {
         hk_cclear_drop_range(live, &live_count, c->layers[l].lo,
                              c->layers[l].hi);
         if (live_count == HK_CCLEAR_LAYERS) {
            memmove(&live[0], &live[1],
                    (HK_CCLEAR_LAYERS - 1) * sizeof(live[0]));
            live_count--;
         }
         live[live_count++] = c->layers[l];
      }
   }
}

const struct hk_bg_eot *
hk_cclear_background(const struct hk_cs *cs)
{
   const struct hk_cclear_pass *pass = cs->cclear;

   /* The programs of the pass may have changed since: a load of an attachment
    * that the pass covers or never touches was dropped. */
   if (pass && pass->chosen && pass->base_usc == cs->cr.bg.main.usc)
      return pass->chosen;
   return &cs->cr.bg.main;
}
