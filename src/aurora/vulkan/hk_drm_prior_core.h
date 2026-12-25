/* SPDX-License-Identifier: MIT */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "drm-uapi/asahi_drm.h"
#include "util/macros.h"

/* Prefixes belong to an occurrence in the ioctl payload, not the recorded
 * command buffer: simultaneous-use command buffers can appear more than once.
 * On exact-prior kernels the initial queue ordinals replace legacy header0.
 * Validate before mutating either output. */
static inline bool
hk_drm_serialize_prefix(struct drm_asahi_cmd_header *h, uint64_t prior[2],
                         uint32_t vdm_before, uint32_t cdm_before,
                         const uint64_t initial[2], bool exact)
{
   if (exact && (vdm_before >= DRM_ASAHI_BARRIER_NONE ||
                 cdm_before >= DRM_ASAHI_BARRIER_NONE))
      return false;

   /* Without exact priors, a submit too long for 16-bit indices is split
    * into ioctls, and queue_submit_looped() recomputes each serialized
    * barrier from its position in its ioctl. */
   const uint32_t before[2] = {vdm_before, cdm_before};
   uint16_t barriers[2];
   for (unsigned sq = 0; sq < 2; ++sq) {
      bool historical = exact && before[sq] == 0;
      barriers[sq] = historical ? DRM_ASAHI_BARRIER_NONE
                                : MIN2(before[sq], DRM_ASAHI_BARRIER_NONE - 1);
      prior[sq] = historical ? initial[sq] : 0;
   }
   h->vdm_barrier = barriers[0];
   h->cdm_barrier = barriers[1];
   return true;
}

/* Rebase a single (barrier, prior) pair for one subqueue across an ioctl slice
 * boundary. Relative barriers pointing into an earlier slice are promoted to
 * exact priors (or legacy header0), while an exact prior that overflowed the
 * submit-wide 16-bit barrier field is folded back into this slice's local
 * barrier field if it references an earlier command in the same slice. */
static inline bool
hk_drm_rebase_one_prefix(uint16_t *barrier, uint64_t *prior, uint32_t before,
                         uint64_t initial, bool exact)
{
   const uint16_t value = *barrier;
   if (value != DRM_ASAHI_BARRIER_NONE && value != 0) {
      if (value > before) {
         *barrier = value - before;
      } else if (exact) {
         if (initial > UINT64_MAX - value)
            return false;
         const uint64_t absolute = initial + value;
         if (absolute > *prior)
            *prior = absolute;
         *barrier = DRM_ASAHI_BARRIER_NONE;
      } else {
         *barrier = 0;
      }
   }

   if (exact) {
      if (initial > UINT64_MAX - before)
         return false;
      const uint64_t slice_base = initial + before;
      if (*prior > slice_base) {
         const uint64_t local = *prior - slice_base;
         if (local >= DRM_ASAHI_BARRIER_NONE)
            return false;
         *barrier = *barrier == DRM_ASAHI_BARRIER_NONE
                       ? local
                       : MAX2(*barrier, local);
         *prior = slice_base;
      }
   }

   return true;
}

/* Rebase one command when an API submission is split into ioctl slices.
 * Preserve an intentional header0 (all earlier ioctls), but an exact source
 * N in an earlier slice becomes initial_ordinal+N, not the broader header0.
 * Validate and compute all fields before mutating the header or payload.
 * The caller validates packet framing before passing its payload here. */
static inline bool
hk_drm_rebase_prior(struct drm_asahi_cmd_header *h, void *payload,
                    uint32_t vdm_before, uint32_t cdm_before,
                    const uint64_t initial[2], bool exact)
{
   uint16_t barriers[2] = {h->vdm_barrier, h->cdm_barrier};
   const uint32_t before[2] = {vdm_before, cdm_before};
   uint64_t prior[2] = {0, 0};
   struct drm_asahi_cmd_render_with_prior *r = payload;
   struct drm_asahi_cmd_compute_with_prior *c = payload;
   if (exact) {
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         if (h->size < sizeof(*r))
            return false;
         prior[0] = r->prior_vdm;
         prior[1] = r->prior_cdm;
      } else if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         if (h->size < sizeof(*c))
            return false;
         prior[0] = c->prior_vdm;
         prior[1] = c->prior_cdm;
      } else {
         return false;
      }
   }
   for (unsigned sq = 0; sq < 2; ++sq) {
      if (!hk_drm_rebase_one_prefix(&barriers[sq], &prior[sq], before[sq],
                                    initial[sq], exact))
         return false;
   }

   uint8_t *stage_prefixes_dst = NULL;
   struct drm_asahi_render_stage_prefixes stage_prefixes = {0};
   struct drm_asahi_cmd_render_with_stage_prior *stage_prior = NULL;
   uint16_t ta_barriers[2] = {0, 0};
   uint64_t ta_priors[2] = {0, 0};

   if (exact && h->cmd_type == DRM_ASAHI_CMD_RENDER &&
       (r->legacy.flags & DRM_ASAHI_RENDER_STAGE_PREFIXES)) {
      /* Both tiling prefixes are rebased like the header's. The prefix block
       * ends the payload: M5's form puts it after the priors, G17P's staged
       * render (drm_asahi_cmd_render_staged) after the ray-query stages. */
      if (h->size != sizeof(struct drm_asahi_cmd_render_with_stage_prefixes) &&
          h->size != sizeof(struct drm_asahi_cmd_render_staged))
         return false;
      stage_prefixes_dst =
         (uint8_t *)payload + h->size - sizeof(stage_prefixes);
      memcpy(&stage_prefixes, stage_prefixes_dst, sizeof(stage_prefixes));
      ta_barriers[0] = stage_prefixes.ta_vdm_barrier;
      ta_barriers[1] = stage_prefixes.ta_cdm_barrier;
      ta_priors[0] = stage_prefixes.ta_prior_vdm;
      ta_priors[1] = stage_prefixes.ta_prior_cdm;
      for (unsigned sq = 0; sq < 2; ++sq) {
         if (!hk_drm_rebase_one_prefix(&ta_barriers[sq], &ta_priors[sq],
                                       before[sq], initial[sq], true))
            return false;
      }
   } else if (exact && h->cmd_type == DRM_ASAHI_CMD_RENDER &&
              (r->legacy.flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS)) {
      /* The tiling half's compute prefix is rebased like the header's. */
      stage_prior = payload;
      if (h->size != sizeof(*stage_prior))
         return false;
      ta_barriers[1] = stage_prior->ta_cdm_barrier;
      ta_priors[1] = stage_prior->ta_prior_cdm;
      if (!hk_drm_rebase_one_prefix(&ta_barriers[1], &ta_priors[1], before[1],
                                    initial[1], true))
         return false;
   }

   h->vdm_barrier = barriers[0];
   h->cdm_barrier = barriers[1];
   if (stage_prefixes_dst) {
      stage_prefixes.ta_vdm_barrier = ta_barriers[0];
      stage_prefixes.ta_cdm_barrier = ta_barriers[1];
      stage_prefixes.ta_prior_vdm = ta_priors[0];
      stage_prefixes.ta_prior_cdm = ta_priors[1];
      memcpy(stage_prefixes_dst, &stage_prefixes, sizeof(stage_prefixes));
   } else if (stage_prior) {
      stage_prior->ta_cdm_barrier = ta_barriers[1];
      stage_prior->ta_prior_cdm = ta_priors[1];
   }
   if (exact && h->cmd_type == DRM_ASAHI_CMD_RENDER) {
      r->prior_vdm = prior[0];
      r->prior_cdm = prior[1];
   } else if (exact) {
      c->prior_vdm = prior[0];
      c->prior_cdm = prior[1];
   }
   return true;
}

/* The render prefix one subqueue's fields name, as a queue ordinal (0 for
 * none): the header barrier counts from base, the queue's render ordinal
 * before the submission, and merges with the exact prior. */
static inline uint64_t
hk_drm_render_prefix(uint64_t base, uint16_t barrier, uint64_t prior)
{
   return barrier == DRM_ASAHI_BARRIER_NONE ? prior
                                            : MAX2(prior, base + barrier);
}

/* G17P has no render prefix of its own for a render's tiling (vertex) half:
 * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS moves the whole render prefix to the
 * fragment half. The kernel starts a render's tiling kick only after the
 * tiling kicks of the renders in its whole prefix (in order on its own
 * physical queue, through tiling dependencies on the others once that flag
 * is set), and a render without the flag starts tiling only once its whole
 * prefix has finished. So when a render's whole prefix holds the latest
 * earlier render (the render ordinal base + vdm_before), every render up to
 * cover -- the largest whole prefix of an earlier render submitted without
 * the flag -- has finished before its tiling starts, and a vertex half that
 * needs no later render may leave the whole prefix to the fragment half.
 * hk_drm_g17p_tiling_covered() is that condition. */
static inline bool
hk_drm_g17p_tiling_covered(uint64_t base, uint32_t vdm_before, uint64_t whole,
                           uint64_t vertex, uint64_t cover)
{
   return whole != 0 && whole == base + vdm_before && vertex <= cover;
}

/* Returns whether the render takes DRM_ASAHI_RENDER_FRAGMENT_BARRIERS
 * (flagged: it already does); a render without it raises *cover to its whole
 * prefix. */
static inline bool
hk_drm_g17p_tiling_ordered(uint64_t base, uint32_t vdm_before, uint64_t whole,
                           uint64_t vertex, bool flagged, uint64_t *cover)
{
   if (flagged ||
       hk_drm_g17p_tiling_covered(base, vdm_before, whole, vertex, *cover))
      return true;
   *cover = MAX2(*cover, whole);
   return false;
}

/* A staged render (DRM_ASAHI_RENDER_STAGE_PREFIXES) orders its tiling kick
 * after every render through `vertex` (its tiling render prefix). Any later
 * render whose whole prefix covers this render runs its tiling kick after this
 * render's tiling kick, so every render up to `vertex` has finished before
 * that later tiling kick starts. */
static inline void
hk_drm_g17p_tiling_cover_staged(uint64_t vertex, uint64_t *cover)
{
   *cover = MAX2(*cover, vertex);
}

/* A render that is staged for its narrower tiling compute prefix cannot take
 * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS, but its tiling half may name no render
 * under the same condition: the kernel keeps the order of tiling kicks over
 * the whole prefix of a staged render too, whatever its tiling prefix names.
 * Naming a covered render is not free. A kernel that cannot hold a partial
 * render's fragment work back on its own makes tiling that names any render
 * wait for the later of the two halves' renders, which is the whole prefix.
 *
 * Drops a covered tiling render prefix (*barrier and *prior, in the terms of
 * struct drm_asahi_render_stage_prefixes) and returns whether it did; one that
 * stays raises *cover. */
static inline bool
hk_drm_g17p_tiling_drop_covered(uint64_t base, uint32_t vdm_before,
                                uint64_t whole, uint64_t vertex,
                                uint16_t *barrier, uint64_t *prior,
                                uint64_t *cover)
{
   if (vertex != 0 &&
       hk_drm_g17p_tiling_covered(base, vdm_before, whole, vertex, *cover)) {
      *barrier = DRM_ASAHI_BARRIER_NONE;
      *prior = 0;
      return true;
   }

   hk_drm_g17p_tiling_cover_staged(vertex, cover);
   return false;
}

/* Where tiling that names any render waits for the previous one
 * (hk_sync_queue::ta_waits_previous), it waits for more than *cover records,
 * which stops at what the render named. `waited` is the ordinal of the latest
 * render whose tiling waited like that (0: none): every render before it had
 * finished when its tiling kick started. A render whose whole prefix holds
 * that render tiles after it, so its tiling need not name any of them again.
 *
 * Unlike a prefix under the cover, this one may only be left out of a render
 * that cannot overflow the tiler heap. A partial render does not wait for the
 * render its fragment half names, and named tiling is what holds it back. */
static inline bool
hk_drm_g17p_tiling_waited(uint64_t whole, uint64_t vertex, uint64_t waited)
{
   return vertex < waited && whole >= waited;
}

/* Whether a render goes as a staged render for its tiling render prefix alone
 * (vertex, narrower than whole), with the compute prefix the same for both
 * halves. DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS says that only the vertex
 * stage of a render under DRM_ASAHI_RENDER_FRAGMENT_BARRIERS may overlap an
 * earlier render. There a staged render that names any render tiles no earlier
 * than one that names its whole prefix, but raises the cover through vertex
 * only. Sent with its whole prefix, it raises the cover through that, and a
 * following render that needs no later one can take the flag. */
static inline bool
hk_drm_g17p_stage_render_prefix(uint64_t features, bool ta_split,
                                uint64_t whole, uint64_t vertex)
{
   return (features & DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) &&
          !(features & DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS) && ta_split &&
          vertex < whole;
}

/* A stream's prior in the ordinals of the kernel queue it is sent to: a
 * command of this submission keeps its offset from the submission's first
 * ordinal; an earlier submission's command becomes every earlier command of
 * that kernel queue, and the submission also waits for the siblings' work
 * (*earlier). */
static inline uint64_t
hk_drm_sibling_prior(uint64_t prior, uint64_t base, uint64_t kq_base,
                     bool *earlier)
{
   if (prior == 0)
      return 0;
   if (prior > base)
      return kq_base + (prior - base);
   *earlier = true;
   return kq_base;
}

/* One prefix of a command (the whole command's, or the tiling half's of a
 * render that splits it) in the ordinals of the kernel queue it is sent to.
 * A zero barrier names that kernel queue's earlier ioctls, so the submission
 * also waits for the siblings' work. */
static inline void
hk_drm_sibling_prefix(uint64_t prior[2], const uint16_t barrier[2],
                      const uint64_t base[2], const uint64_t kq_base[2],
                      bool *earlier)
{
   for (unsigned sq = 0; sq < 2; ++sq) {
      prior[sq] = hk_drm_sibling_prior(prior[sq], base[sq], kq_base[sq],
                                       earlier);
      if (barrier[sq] == 0)
         *earlier = true;
   }
}

/* Serialized AGX2 (G13/G14) queues keep whole-engine prefixes in the command
 * header, and may set DRM_ASAHI_RENDER_FRAGMENT_BARRIERS when the recorded
 * command-buffer dependencies leave the render's vertex half free of earlier
 * render dependencies. However, same-queue semaphore waits arrive as kernel
 * input syncs that drm_sched drops on the same entity in favor of the queue's
 * render barrier: when any kept input wait can reach vertex or transfer
 * stages, the submission's first render (vdm_before == 0) must keep its
 * render barrier on the vertex half so it waits for the preceding
 * submission's fragment work. */
static inline bool
hk_drm_stage_overlap_fragment_barriers(bool stage_overlap, bool wait_blocks_vtx,
                                       uint32_t vdm_before, bool ta_split,
                                       uint16_t vdm_barrier, uint64_t vdm_prior,
                                       uint16_t ta_vdm_barrier,
                                       uint64_t ta_vdm_prior)
{
   if (!stage_overlap || (wait_blocks_vtx && vdm_before == 0))
      return false;
   return ta_split
             ? ta_vdm_barrier == DRM_ASAHI_BARRIER_NONE && ta_vdm_prior == 0
             : vdm_barrier == DRM_ASAHI_BARRIER_NONE && vdm_prior == 0;
}
