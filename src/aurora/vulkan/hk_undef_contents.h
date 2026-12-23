/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_UNDEF_CONTENTS_H
#define HK_UNDEF_CONTENTS_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

/*
 * Image contents that a layout transition discarded.
 *
 * A transition whose old layout is VK_IMAGE_LAYOUT_UNDEFINED leaves the
 * contents of its subresources undefined (Vulkan 1.4, "Image Layout
 * Transitions"). A render pass that loads such an attachment before anything
 * wrote it reads a whole attachment from memory that holds nothing the
 * application may rely on: VK_ATTACHMENT_LOAD_OP_LOAD then allows what
 * VK_ATTACHMENT_LOAD_OP_DONT_CARE allows. Direct3D 12 translation begins every
 * pass with a load unless the application discarded the target through the
 * calls that map to a load op, and an enhanced barrier from
 * D3D12_BARRIER_LAYOUT_UNDEFINED is not one of them.
 *
 * The command buffer lists the subresources that transitions discarded since
 * the last recorded work. An entry stands until something may write memory:
 *
 *  - acquiring any control stream drops the list
 *    (hk_cmd_buffer_get_cs_general()), so do event waits;
 *  - what is recorded without a stream, a deferred clear and a resolve folded
 *    into the render before it, drops the images it may write;
 *  - a queue family ownership transfer drops its image;
 *  - each render pass instance drops the list once it began.
 *
 * Losing an entry only costs the load, so a full list ignores new ones.
 */
#define HK_UNDEF_CONTENTS_RANGES 16

struct hk_image;
struct hk_cmd_buffer;

struct hk_undef_range {
   const struct hk_image *image;
   VkImageAspectFlags aspects;
   /* [first, end) */
   uint32_t first_level, end_level;
   uint32_t first_layer, end_layer;
};

struct hk_undef_contents {
   uint32_t count;
   struct hk_undef_range ranges[HK_UNDEF_CONTENTS_RANGES];
};

static inline bool
hk_undef_range_contains(const struct hk_undef_range *a,
                        const struct hk_undef_range *b)
{
   return a->image == b->image && !(b->aspects & ~a->aspects) &&
          a->first_level <= b->first_level && a->end_level >= b->end_level &&
          a->first_layer <= b->first_layer && a->end_layer >= b->end_layer;
}

/* Whether one transition discarded all of `want`. Ranges are not joined. */
static inline bool
hk_undef_contents_covers(const struct hk_undef_contents *u,
                         const struct hk_undef_range *want)
{
   if (!want->image || !want->aspects || want->first_level >= want->end_level ||
       want->first_layer >= want->end_layer)
      return false;

   for (uint32_t i = 0; i < u->count; ++i) {
      if (hk_undef_range_contains(&u->ranges[i], want))
         return true;
   }
   return false;
}

static inline void
hk_undef_contents_add(struct hk_undef_contents *u,
                      const struct hk_undef_range *range)
{
   if (u->count < HK_UNDEF_CONTENTS_RANGES &&
       !hk_undef_contents_covers(u, range))
      u->ranges[u->count++] = *range;
}

/* The render pass instance hk_undef_contents_begin_rendering() returns, if it
 * is not the application's. */
struct hk_undef_rendering {
   VkRenderingInfo info;
   VkRenderingAttachmentInfo color[8];
   VkRenderingAttachmentInfo depth, stencil;
   /* The attachments whose load it dropped. */
   uint8_t color_mask;
   VkImageAspectFlags zs_aspects;
};

/* Lists what the image barriers of a recorded dependency discarded. */
void hk_undef_contents_note_barrier(struct hk_cmd_buffer *cmd,
                                    const VkDependencyInfo *dep);

/* A command that acquires no stream writes `image`. */
void hk_undef_contents_note_write(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image);

/* `info` with VK_ATTACHMENT_LOAD_OP_DONT_CARE for each attachment that loads
 * only discarded contents, or `info` itself if there is none. Dependencies are
 * to be recorded for `info`: what the pass waits for does not change. */
const VkRenderingInfo *
hk_undef_contents_begin_rendering(const struct hk_cmd_buffer *cmd,
                                  const VkRenderingInfo *info,
                                  struct hk_undef_rendering *out);

#endif
