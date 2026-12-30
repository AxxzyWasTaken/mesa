/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_undef_contents.h"

#include "hk_barrier.h"
#include "hk_cmd_buffer.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_render_pack.h"
#include "vk_format.h"
#include "vk_render_pass.h"

static_assert(ARRAY_SIZE(((struct hk_undef_rendering *)0)->color) == HK_MAX_RTS,
              "one entry per colour attachment");

static void
drop_image(struct hk_undef_contents *u, const struct hk_image *image)
{
   uint32_t kept = 0;
   for (uint32_t i = 0; i < u->count; ++i) {
      if (!hk_images_va_overlap_exact(u->ranges[i].image, image))
         u->ranges[kept++] = u->ranges[i];
   }
   u->count = kept;
}

/* Images whose memory only this device's recorded work writes. A barrier may
 * discard single slices of a 3D image, and the driver splits the planes of a
 * YCbCr one. Presentable images are left alone: what is on the screen after an
 * application presents an image it never drew should not change. With
 * vk_zero_vram a load after the transition has to read zero. */
static bool
image_ok(const struct hk_image *image)
{
   return (image->vk.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
          image->vk.image_type == VK_IMAGE_TYPE_2D &&
          image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
          !image->vk.external_handle_types && !image->swapchain_memory &&
          !image->zero_vram && !vk_format_get_ycbcr_info(image->vk.format) &&
          !hk_image_va_unknown_or_external(image);
}

void
hk_undef_contents_note_barrier(struct hk_cmd_buffer *cmd,
                               const VkDependencyInfo *dep)
{
   struct hk_undef_contents *u = &cmd->undef_contents;
   if (cmd->in_meta)
      return;

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, b->image);
      if (!image)
         continue;

      if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex) {
         drop_image(u, image);
         continue;
      }
      if (b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
          b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED || !image_ok(image))
         continue;

      const VkImageSubresourceRange *r = &b->subresourceRange;
      hk_undef_contents_add(
         u,
         &(struct hk_undef_range){
            .image = image,
            .aspects = vk_image_expand_aspect_mask(&image->vk, r->aspectMask),
            .first_level = r->baseMipLevel,
            .end_level = r->baseMipLevel +
                         vk_image_subresource_level_count(&image->vk, r),
            .first_layer = r->baseArrayLayer,
            .end_layer = r->baseArrayLayer +
                         vk_image_subresource_layer_count(&image->vk, r),
         });
   }
}

void
hk_undef_contents_note_write(struct hk_cmd_buffer *cmd,
                             const struct hk_image *image)
{
   if (unlikely(cmd->undef_contents.count))
      drop_image(&cmd->undef_contents, image);
}

static bool
loads_undefined(const struct hk_undef_contents *u, const VkRenderingInfo *info,
                const VkRenderingAttachmentInfo *att, VkImageAspectFlags aspect)
{
   if (!att || att->imageView == VK_NULL_HANDLE ||
       att->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
       vk_get_rendering_attachment_flags(att))
      return false;

   /* A barrier inside the pass tells attachments the pass only reads by their
    * load op (hk_barrier_attachment_may_write()). */
   if (!hk_barrier_attachment_may_write(att->imageLayout, aspect, att->loadOp,
                                        att->resolveMode))
      return false;

   VK_FROM_HANDLE(hk_image_view, view, att->imageView);
   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   const uint32_t level = view->vk.base_mip_level;

   /* Outside of the render area a tile keeps what memory holds, so a partial
    * area loads its tiles whatever the load op. */
   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   if (info->renderArea.offset.x || info->renderArea.offset.y ||
       info->renderArea.extent.width < extent.width ||
       info->renderArea.extent.height < extent.height)
      return false;

   /* Aspects that share a plane are loaded together. */
   if (aspect != VK_IMAGE_ASPECT_COLOR_BIT &&
       !hk_split_depth_stencil(image->vk.format))
      aspect = vk_format_aspects(image->vk.format);

   const uint32_t layers =
      info->viewMask ? util_last_bit(info->viewMask) : info->layerCount;
   return hk_undef_contents_covers(
      u, &(struct hk_undef_range){
            .image = image,
            .aspects = aspect,
            .first_level = level,
            .end_level = level + 1,
            .first_layer = view->vk.base_array_layer,
            .end_layer = view->vk.base_array_layer + layers,
         });
}

const VkRenderingInfo *
hk_undef_contents_begin_rendering(const struct hk_cmd_buffer *cmd,
                                  const VkRenderingInfo *info,
                                  struct hk_undef_rendering *out)
{
   const struct hk_undef_contents *u = &cmd->undef_contents;
   out->color_mask = 0;
   out->zs_aspects = 0;

   /* A suspended pass goes on in a command buffer that sees neither the
    * transition nor the load op used here. */
   if (!u->count || cmd->in_meta ||
       (info->flags &
        (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      return info;

   assert(info->colorAttachmentCount <= HK_MAX_RTS);
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (loads_undefined(u, info, &info->pColorAttachments[i],
                          VK_IMAGE_ASPECT_COLOR_BIT))
         out->color_mask |= BITFIELD_BIT(i);
   }
   if (loads_undefined(u, info, info->pDepthAttachment,
                       VK_IMAGE_ASPECT_DEPTH_BIT))
      out->zs_aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
   if (loads_undefined(u, info, info->pStencilAttachment,
                       VK_IMAGE_ASPECT_STENCIL_BIT))
      out->zs_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;

   if (!out->color_mask && !out->zs_aspects)
      return info;

   out->info = *info;
   if (out->color_mask) {
      memcpy(out->color, info->pColorAttachments,
             info->colorAttachmentCount * sizeof(out->color[0]));
      u_foreach_bit(i, out->color_mask)
         out->color[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      out->info.pColorAttachments = out->color;
   }
   if (out->zs_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
      out->depth = *info->pDepthAttachment;
      out->depth.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      out->info.pDepthAttachment = &out->depth;
   }
   if (out->zs_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
      out->stencil = *info->pStencilAttachment;
      out->stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      out->info.pStencilAttachment = &out->stencil;
   }
   return &out->info;
}
