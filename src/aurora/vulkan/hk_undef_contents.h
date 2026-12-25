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
 * Adjacent or overlapping transitions on the same image are coalesced so
 * per-mip, per-layer, and separate depth/stencil barriers do not exhaust the
 * list or prevent multi-layer and combined depth-stencil load elision. Losing
 * an entry only costs the load, so a full list ignores new ones that cannot
 * coalesce with or subsume an existing entry.
 */
#define HK_UNDEF_CONTENTS_RANGES 64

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
hk_undef_range_valid(const struct hk_undef_range *r)
{
   return r->image && r->aspects && r->first_level < r->end_level &&
          r->first_layer < r->end_layer;
}

static inline bool
hk_undef_range_contains(const struct hk_undef_range *a,
                        const struct hk_undef_range *b)
{
   return a->image == b->image && !(b->aspects & ~a->aspects) &&
          a->first_level <= b->first_level && a->end_level >= b->end_level &&
          a->first_layer <= b->first_layer && a->end_layer >= b->end_layer;
}

/* Merge `b` into `a` when their union is an exact single subresource box. */
static inline bool
hk_undef_range_try_merge(struct hk_undef_range *a,
                         const struct hk_undef_range *b)
{
   if (a->image != b->image)
      return false;

   if (a->aspects == b->aspects && a->first_layer == b->first_layer &&
       a->end_layer == b->end_layer && a->first_level <= b->end_level &&
       b->first_level <= a->end_level) {
      if (b->first_level < a->first_level)
         a->first_level = b->first_level;
      if (b->end_level > a->end_level)
         a->end_level = b->end_level;
      return true;
   }

   if (a->aspects == b->aspects && a->first_level == b->first_level &&
       a->end_level == b->end_level && a->first_layer <= b->end_layer &&
       b->first_layer <= a->end_layer) {
      if (b->first_layer < a->first_layer)
         a->first_layer = b->first_layer;
      if (b->end_layer > a->end_layer)
         a->end_layer = b->end_layer;
      return true;
   }

   if (a->first_level == b->first_level && a->end_level == b->end_level &&
       a->first_layer == b->first_layer && a->end_layer == b->end_layer) {
      a->aspects |= b->aspects;
      return true;
   }

   return false;
}

/* Whether transitions discarded every subresource in `want` (either in a
 * single range or across multiple split aspect/level/layer ranges). */
static inline bool
hk_undef_contents_covers(const struct hk_undef_contents *u,
                         const struct hk_undef_range *want)
{
   if (!hk_undef_range_valid(want))
      return false;

   uint32_t hits[HK_UNDEF_CONTENTS_RANGES];
   uint32_t nhits = 0;
   VkImageAspectFlags seen_aspects = 0;

   for (uint32_t i = 0; i < u->count; ++i) {
      const struct hk_undef_range *e = &u->ranges[i];
      if (e->image != want->image)
         continue;
      if (hk_undef_range_contains(e, want))
         return true;

      const VkImageAspectFlags ov = e->aspects & want->aspects;
      if (!ov || e->end_level <= want->first_level ||
          e->first_level >= want->end_level ||
          e->end_layer <= want->first_layer ||
          e->first_layer >= want->end_layer)
         continue;

      hits[nhits++] = i;
      seen_aspects |= ov;
   }

   if (nhits < 2 || (seen_aspects & want->aspects) != want->aspects)
      return false;

   VkImageAspectFlags rem_aspects = want->aspects;
   while (rem_aspects) {
      const VkImageAspectFlags bit = rem_aspects & (~rem_aspects + 1u);
      rem_aspects ^= bit;

      uint32_t lv[2 * HK_UNDEF_CONTENTS_RANGES + 2];
      uint32_t nlv = 0;
      lv[nlv++] = want->first_level;
      lv[nlv++] = want->end_level;

      if (want->end_level - want->first_level > 1) {
         for (uint32_t h = 0; h < nhits; ++h) {
            const struct hk_undef_range *e = &u->ranges[hits[h]];
            if (!(e->aspects & bit))
               continue;
            if (e->first_level > want->first_level &&
                e->first_level < want->end_level)
               lv[nlv++] = e->first_level;
            if (e->end_level > want->first_level &&
                e->end_level < want->end_level)
               lv[nlv++] = e->end_level;
         }

         for (uint32_t i = 1; i < nlv; ++i) {
            uint32_t v = lv[i], j = i;
            while (j > 0 && lv[j - 1] > v) {
               lv[j] = lv[j - 1];
               --j;
            }
            lv[j] = v;
         }

         uint32_t uniq = 1;
         for (uint32_t i = 1; i < nlv; ++i) {
            if (lv[i] != lv[uniq - 1])
               lv[uniq++] = lv[i];
         }
         nlv = uniq;
      }

      for (uint32_t s = 0; s + 1 < nlv; ++s) {
         const uint32_t l0 = lv[s], l1 = lv[s + 1];
         uint32_t covered = want->first_layer;

         while (covered < want->end_layer) {
            uint32_t best = covered;
            for (uint32_t h = 0; h < nhits; ++h) {
               const struct hk_undef_range *e = &u->ranges[hits[h]];
               if (!(e->aspects & bit))
                  continue;
               if (e->first_level <= l0 && e->end_level >= l1 &&
                   e->first_layer <= covered && e->end_layer > best)
                  best = e->end_layer;
            }
            if (best == covered)
               return false;
            covered = best;
         }
      }
   }

   return true;
}

static inline void
hk_undef_contents_add(struct hk_undef_contents *u,
                      const struct hk_undef_range *range)
{
   if (!hk_undef_range_valid(range) || hk_undef_contents_covers(u, range))
      return;

   struct hk_undef_range r = *range;
   bool merged;
   do {
      merged = false;
      for (uint32_t i = 0; i < u->count;) {
         const struct hk_undef_range *e = &u->ranges[i];
         if (e->image != r.image) {
            ++i;
            continue;
         }
         if (hk_undef_range_contains(&r, e)) {
            u->ranges[i] = u->ranges[--u->count];
            continue;
         }
         if (hk_undef_range_try_merge(&r, e)) {
            u->ranges[i] = u->ranges[--u->count];
            merged = true;
            continue;
         }
         ++i;
      }
   } while (merged);

   if (u->count < HK_UNDEF_CONTENTS_RANGES &&
       !hk_undef_contents_covers(u, &r))
      u->ranges[u->count++] = r;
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
