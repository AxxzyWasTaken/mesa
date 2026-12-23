/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only test: conditional rendering covers vkCmdClearAttachments(), but not
 * the clears that begin a render pass, which the driver records with the same
 * function. */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "vk_meta.h"

void __wrap_vk_meta_clear_attachments(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const struct vk_meta_rendering_info *render, uint32_t attachment_count,
   const VkClearAttachment *attachments, uint32_t rect_count,
   const VkClearRect *rects);

static unsigned clears;
static bool conditional;

/* Where the clear's draw would be recorded: does it depend on the condition? */
void
__wrap_vk_meta_clear_attachments(struct vk_command_buffer *vk_cmd,
                                 struct vk_meta_device *meta,
                                 const struct vk_meta_rendering_info *render,
                                 uint32_t attachment_count,
                                 const VkClearAttachment *attachments,
                                 uint32_t rect_count, const VkClearRect *rects)
{
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   assert(attachment_count == 1 && rect_count == 1);
   clears++;
   conditional = hk_conditional_render_is_active(
      &cmd->state.conditional, cmd->in_meta, cmd->conditional_meta);
}

static bool
clear_is_conditional(bool begins_pass, bool condition)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(dev && pool && cmd);
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->dev.chip = AGX_CHIP_G15S;
   pool->vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   pool->vk.base.device = &dev->vk;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.pool = &pool->vk;
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;
   list_inithead(&cmd->control_streams);

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->color_att_count = 1;
   render->active_color_mask = BITFIELD_BIT(0);
   render->color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
   cmd->state.conditional.active = condition;
   cmd->in_begin_rendering_clear = begins_pass;

   const VkClearAttachment attachment = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   };
   const VkClearRect rect = {.rect.extent = {16, 16}, .layerCount = 1};
   clears = 0;
   hk_CmdClearAttachments(hk_cmd_buffer_to_handle(cmd), 1, &attachment, 1,
                          &rect);
   assert(clears == 1);
   assert(!cmd->conditional_meta && !cmd->in_meta);

   free(cmd);
   free(pool);
   free(dev);
   return conditional;
}

int
main(void)
{
   assert(!clear_is_conditional(false, false));
   assert(clear_is_conditional(false, true));
   assert(!clear_is_conditional(true, false));
   assert(!clear_is_conditional(true, true));
   puts("hk_pass_clear_conditional: 4 clears checked");
   return 0;
}
