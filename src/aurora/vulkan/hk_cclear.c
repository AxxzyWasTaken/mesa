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
#include "hk_buffer.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

static_assert(HK_CCLEAR_ATTACHMENTS <= HK_MAX_RTS,
              "HK_CCLEAR_ATTACHMENTS must fit in HK_MAX_RTS");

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

/* A plain two-dimensional image of one level and layer (compressed or not). */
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
       !plane->addr || !plane->mem || plane->va ||
       layout->sparse_residency || !layout->size_B)
      return false;

   *out = (struct hk_cclear_layer){
      .lo = plane->addr,
      .hi = plane->addr + layout->size_B,
      .format = layout->format,
      .width = image->vk.extent.width,
      .height = image->vk.extent.height,
      .mem = plane->mem,
      .compressed = layout->compressed,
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
          a->width == b->width && a->height == b->height &&
          a->compressed == b->compressed;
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

static bool
hk_cclear_image_is_non_aliased(const struct hk_image *image)
{
   if (!image || !image->va_bind_tracked || image->disjoint ||
       image->swapchain_memory || image->ax03 ||
       image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types != 0 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       image->plane_count != 1)
      return false;

   const struct hk_image_plane *plane = &image->planes[0];
   const struct hk_device_memory *mem = plane->mem;
   if (!plane->addr || plane->va || !plane->layout.size_B || !mem ||
       mem->alias_import || mem->alias_fd || mem->host_alias_tracked ||
       mem->vk.export_handle_types != 0 ||
       mem->vk.import_handle_type != 0 || mem->vk.host_ptr != NULL ||
       (mem->bo && (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                      AGX_BO_HOST_PTR))))
      return false;

   return __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) == 0;
}

void
hk_cclear_note_clear_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                        enum pipe_format format, const VkClearColorValue *value,
                        bool exposed, bool layout_hidden, bool hidden_shader,
                        uint64_t alias_gen, bool alias_gen_valid)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!cmd->zclear.enabled)
      return;

   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   if (c->layer_count)
      hk_cclear_drop_range(c->layers, &c->layer_count, lo, hi);

   /* A user deferred clear recorded outside meta already checked cmd->in_meta
    * into e->zclear_tainted and may flush when a later disjoint meta transfer
    * requests a control stream after noting its own destination write. */
   if (!value || cmd->state.conditional.active || cmd->zclear.pass_depth ||
       (cmd->in_meta && !cmd->state.deferred_clear_flushing) ||
       cmd->sync.brl_transition_active)
      return;

   const struct hk_cs *open[] = {cmd->current_cs.cs, cmd->current_cs.pre_gfx,
                                 cmd->current_cs.post_gfx};
   for (unsigned i = 0; i < ARRAY_SIZE(open); ++i) {
      if (open[i] && open[i]->imm_writes.size)
         return;
   }

   struct hk_cclear_layer layer;
   if (!hk_cclear_describe(image, &layer) ||
       (format != PIPE_FORMAT_NONE && format != layer.format) ||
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

void
hk_cclear_note_image_exposed(struct hk_cmd_buffer *cmd,
                             const struct hk_image *image)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!c->layer_count || !image)
      return;

   uint64_t lo = 0, hi = 0;
   hk_image_va_range(image, &lo, &hi);
   for (unsigned k = 0; k < c->layer_count; ++k) {
      if (lo >= hi || hk_cclear_overlaps(&c->layers[k], lo, hi))
         c->layers[k].layout_hidden = false;
   }
}

void
hk_cclear_note_barrier(struct hk_cmd_buffer *cmd,
                       const VkDependencyInfo *info)
{
   struct hk_cclear_state *c = &cmd->cclear;
   if (!c->layer_count || !info)
      return;

   bool any_hidden = false;
   for (unsigned k = 0; k < c->layer_count; ++k) {
      if (c->layers[k].layout_hidden) {
         any_hidden = true;
         break;
      }
   }
   if (!any_hidden)
      return;

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (b->buffer == VK_NULL_HANDLE) {
         for (unsigned k = 0; k < c->layer_count; ++k)
            c->layers[k].layout_hidden = false;
         return;
      }
      VK_FROM_HANDLE(hk_buffer, buf, b->buffer);
      if ((buf->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
          buf->va != NULL || buf->raw_addr_wrapper ||
          !buf->vk.device_address || b->offset > buf->vk.size) {
         for (unsigned k = 0; k < c->layer_count; ++k)
            c->layers[k].layout_hidden = false;
         return;
      }
      const uint64_t size =
         b->size == VK_WHOLE_SIZE ? (buf->vk.size - b->offset) : b->size;
      if (!size)
         continue;
      if (size > buf->vk.size - b->offset ||
          buf->vk.device_address > UINT64_MAX - b->offset ||
          buf->vk.device_address + b->offset > UINT64_MAX - size) {
         for (unsigned k = 0; k < c->layer_count; ++k)
            c->layers[k].layout_hidden = false;
         return;
      }
      const uint64_t blo = buf->vk.device_address + b->offset;
      const uint64_t bhi = blo + size;
      for (unsigned k = 0; k < c->layer_count; ++k) {
         if (hk_cclear_overlaps(&c->layers[k], blo, bhi))
            c->layers[k].layout_hidden = false;
      }
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->image == VK_NULL_HANDLE) {
         for (unsigned k = 0; k < c->layer_count; ++k)
            c->layers[k].layout_hidden = false;
         return;
      }
      VK_FROM_HANDLE(hk_image, b_img, b->image);
      uint64_t blo = 0, bhi = 0;
      hk_image_va_range(b_img, &blo, &bhi);
      const bool unknown_va =
         blo >= bhi || b_img->disjoint || b_img->ax03 ||
         (b_img->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                    VK_IMAGE_CREATE_SPARSE_ALIASED_BIT));
      if (unknown_va) {
         for (unsigned k = 0; k < c->layer_count; ++k)
            c->layers[k].layout_hidden = false;
         return;
      }
      const bool exposes =
         b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
         b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
         !hk_g17p_storage_layout_hides_storage(b->newLayout);
      const VkImageAspectFlags b_aspects = b->subresourceRange.aspectMask;
      const uint32_t b_mips =
         vk_image_subresource_level_count(&b_img->vk, &b->subresourceRange);
      const uint32_t b_layers =
         vk_image_subresource_layer_count(&b_img->vk, &b->subresourceRange);
      const bool hits_subres =
         (b_aspects == 0 || (b_aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0) &&
         (b_mips == 0 || b->subresourceRange.baseMipLevel == 0) &&
         (b_layers == 0 || b->subresourceRange.baseArrayLayer == 0);
      for (unsigned k = 0; k < c->layer_count; ++k) {
         if (!c->layers[k].layout_hidden ||
             !hk_cclear_overlaps(&c->layers[k], blo, bhi))
            continue;
         const bool exact_same =
            c->layers[k].lo == blo && c->layers[k].hi == bhi;
         if (!exact_same || (exposes && hits_subres))
            c->layers[k].layout_hidden = false;
      }
   }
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

      bool found_local = false;
      for (unsigned k = 0; k < c->layer_count; ++k) {
         if (hk_cclear_same(&c->layers[k], &layer)) {
            layer = c->layers[k];
            layer.local = true;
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
   cmd->cclear.passes = NULL;
   cmd->cclear.layer_count = 0;
   cmd->cclear.pending_count = 0;
}

static bool
hk_cclear_hidden_shader_exposed(const struct hk_device *dev,
                                const struct hk_cclear_layer *layer)
{
   if (!layer->hidden_shader)
      return false;
   if (!dev || !layer->alias_gen_valid)
      return true;
   return __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST) !=
          layer->alias_gen;
}

static void
hk_cclear_decide(const struct hk_device *dev, struct hk_cclear_pass *pass,
                 const struct hk_cclear_layer *live, unsigned live_count)
{
   unsigned filled = 0, first = 0;
   for (unsigned i = 0; i < pass->count; ++i) {
      const struct hk_cclear_layer *want = &pass->layers[i];
      const uint64_t base = hk_device_memory_addr(want->mem);

      if (want->local) {
         const bool exposed =
            want->exposed || hk_cclear_hidden_shader_exposed(dev, want);
         if (want->lo < base ||
             !hk_device_memory_writes_are_recorded(want->mem, want->lo - base,
                                                   want->hi - base, exposed)) {
            pass->miss = "reachable";
         } else {
            if (!filled++)
               first = i;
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
         struct hk_cclear_layer out = c->layers[l];
         out.exposed |= hk_cclear_hidden_shader_exposed(dev, &out);
         out.layout_hidden = false;
         out.hidden_shader = false;
         out.alias_gen_valid = false;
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
    * memory. */
   if (pass && pass->chosen && !cs->m5_shader_writes_memory &&
       pass->base_usc == cs->cr.bg.main.usc)
      return pass->chosen;
   return &cs->cr.bg.main;
}
