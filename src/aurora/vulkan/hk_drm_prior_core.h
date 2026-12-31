/* SPDX-License-Identifier: MIT */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../lib/agx_drm_g18_staged.h"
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
       * render (drm_asahi_cmd_render_staged) after the ray-query stages, and
       * G18's staged scratch render (agx_drm_cmd_render_g18_staged) after the
       * G18 render resources suffix. */
      const bool g18_staged =
         (r->legacy.flags & DRM_ASAHI_RENDER_G18_RESOURCES) != 0;
      if (g18_staged) {
         if (h->size != sizeof(struct agx_drm_cmd_render_g18_staged))
            return false;
      } else if (h->size != sizeof(struct drm_asahi_cmd_render_with_stage_prefixes) &&
                 h->size != sizeof(struct drm_asahi_cmd_render_staged)) {
         return false;
      }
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

/* Raise (*cover, *cover_at) only when `new_cover` strictly increases `*cover`,
 * keeping the earliest render ordinal (`cover_at`) whose tiling kick is known
 * to start after `*cover` has finished. */
static inline void
hk_drm_g17p_tiling_cover_raise(uint64_t new_cover, uint64_t cur_ord,
                               uint64_t *cover, uint64_t *cover_at)
{
   if (new_cover > *cover) {
      *cover = new_cover;
      *cover_at = cur_ord;
   }
}

/* G17P has no render prefix of its own for a render's tiling (vertex) half:
 * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS moves the whole render prefix to the
 * fragment half. The kernel starts a render's tiling kick only after the
 * tiling kicks of the renders in its whole prefix (in order on its own
 * physical queue, through tiling dependencies on the others once that flag
 * is set), and a render without the flag starts tiling only once its whole
 * prefix has finished.
 *
 * `cover` is the largest render ordinal known to have finished before the
 * tiling kick of render `cover_at` starts. Any later render whose effective
 * whole prefix includes `cover_at` (either `whole >= cover_at`, or any
 * `whole != 0` when `ta_waits_previous` maps every non-zero whole prefix to
 * the latest earlier render on the single render pair) tiles after `cover_at`,
 * so every render through `cover` has finished before its tiling starts, and a
 * vertex half that needs no later render may leave the whole prefix to the
 * fragment half. hk_drm_g17p_tiling_covered() is that condition. */
static inline bool
hk_drm_g17p_tiling_covered(uint64_t whole, uint64_t vertex, uint64_t cover,
                           uint64_t cover_at, bool ta_waits_previous)
{
   if (whole == 0 || vertex > cover)
      return false;
   if (vertex == 0)
      return true;
   return cover_at != 0 && (ta_waits_previous || whole >= cover_at);
}

/* Returns whether the render takes DRM_ASAHI_RENDER_FRAGMENT_BARRIERS
 * (flagged: it already does); a render without it raises *cover to its whole
 * prefix at ordinal `cur_ord`. */
static inline bool
hk_drm_g17p_tiling_ordered(uint64_t cur_ord, uint64_t whole, uint64_t vertex,
                           bool ta_waits_previous, bool flagged,
                           uint64_t *cover, uint64_t *cover_at)
{
   if (flagged || hk_drm_g17p_tiling_covered(whole, vertex, *cover, *cover_at,
                                             ta_waits_previous))
      return true;
   hk_drm_g17p_tiling_cover_raise(whole, cur_ord, cover, cover_at);
   return false;
}

/* A staged render (DRM_ASAHI_RENDER_STAGE_PREFIXES) orders its tiling kick
 * after every render through `vertex` (its tiling render prefix). Any later
 * render whose whole prefix covers `cur_ord` runs its tiling kick after this
 * render's tiling kick, so every render up to `vertex` has finished before
 * that later tiling kick starts. */
static inline void
hk_drm_g17p_tiling_cover_staged(uint64_t cur_ord, uint64_t vertex,
                                uint64_t *cover, uint64_t *cover_at)
{
   hk_drm_g17p_tiling_cover_raise(vertex, cur_ord, cover, cover_at);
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
 * stays raises *cover at `cur_ord`. */
static inline bool
hk_drm_g17p_tiling_drop_covered(uint64_t cur_ord, uint64_t whole,
                                uint64_t vertex, bool ta_waits_previous,
                                uint16_t *barrier, uint64_t *prior,
                                uint64_t *cover, uint64_t *cover_at)
{
   if (vertex != 0 && hk_drm_g17p_tiling_covered(whole, vertex, *cover,
                                                 *cover_at,
                                                 ta_waits_previous)) {
      *barrier = DRM_ASAHI_BARRIER_NONE;
      *prior = 0;
      return true;
   }

   hk_drm_g17p_tiling_cover_staged(cur_ord, vertex, cover, cover_at);
   return false;
}

/* Where tiling that names any render waits for the previous one
 * (hk_sync_queue::ta_waits_previous), it waits for more than *cover records,
 * which stops at what the render named. `waited` is the ordinal of the latest
 * render whose tiling waited like that (0: none): every render before it had
 * finished when its tiling kick started. A render whose effective whole prefix
 * holds `waited` (any non-zero whole prefix under `ta_waits_previous`, or
 * `whole >= waited` otherwise) tiles after it, so its tiling need not name any
 * render before `waited` again.
 *
 * Without DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS, this may only be left out
 * of a render that cannot overflow the tiler heap, because a partial render
 * runs without waiting for `frag_prior_render`. */
static inline bool
hk_drm_g17p_tiling_waited(uint64_t whole, uint64_t vertex, uint64_t waited,
                          bool ta_waits_previous)
{
   return whole != 0 && vertex < waited &&
          (ta_waits_previous || whole >= waited);
}

/* A compute command emitted on the primary kernel queue at queue ordinal
 * `cdm_ord` whose render prefix names `cdm_vdm` starts only once every render
 * through `cdm_vdm` has finished. Recording the earliest `cdm_ord` that raises
 * `*cdm_cover` lets any later render whose tiling compute prefix covers
 * `*cdm_cover_at` (across all compute channels on that queue) know that every
 * render through `*cdm_cover` has already finished before its tiling starts. */
static inline void
hk_drm_g17p_cdm_cover_note(uint64_t cdm_ord, uint64_t cdm_vdm,
                           uint64_t *cdm_cover, uint64_t *cdm_cover_at)
{
   if (cdm_vdm > *cdm_cover) {
      *cdm_cover = cdm_vdm;
      *cdm_cover_at = cdm_ord;
   }
}

/* Whether a render whose tiling compute prefix is `ta_cdm` already waits
 * transitively (via a primary-queue compute command at `cdm_cover_at`) for
 * every render through `vertex`. */
static inline bool
hk_drm_g17p_tiling_cdm_covered(uint64_t whole, uint64_t vertex, uint64_t ta_cdm,
                               uint64_t cdm_cover, uint64_t cdm_cover_at)
{
   return whole != 0 && vertex != 0 && cdm_cover_at != 0 &&
          vertex <= cdm_cover && ta_cdm >= cdm_cover_at;
}

/* Whether a render goes as a staged render for its tiling render prefix alone
 * (vertex, narrower than whole), with the compute prefix the same for both
 * halves. Both DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS (without
 * DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS) and
 * hk_sync_queue::ta_waits_previous mean that tiling naming any render still
 * waits for the previous render on the queue. Classic 27.2 kernels that
 * advertise DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS alongside
 * !ta_waits_previous (DRM_AURORA_FEAT_EXACT_RENDER_PRIOR) carry fragment
 * render priors on the FS ring and can honor a narrower tiling render prefix
 * directly, even though RETIRED_RENDER_STAMPS stays set for host-published
 * stage timestamps. Where tiling naming any render still waits for the
 * previous render, a staged render that names a render tiles no earlier than
 * one sent unstaged with its whole prefix, loses direct publication, and only
 * raises the cover through `vertex`; sent unstaged with its whole prefix, it
 * raises the cover through `whole` so following renders can take
 * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS. */
static inline bool
hk_drm_g17p_stage_render_prefix(uint64_t features, bool ta_waits_previous,
                                bool ta_split, uint64_t whole, uint64_t vertex)
{
   return (features & DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) &&
          (!(features & DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS) ||
           (features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS)) &&
          !ta_waits_previous && ta_split && vertex < whole;
}

struct hk_drm_tiling_prefix_state {
   uint32_t render_flags;
   uint16_t ta_vdm_barrier;
   uint64_t ta_vdm_prior;
   bool g17p_staged;
   bool m5_staged_v2;
   bool stage_prefixes;
};

/* Resolve AGX3 (native Classic/HAL200 and HAL300/HAL400) tiling render prefix
 * elision via *ta_cover / *ta_cover_at, *ta_waited, and compute-mediated cover
 * (ta_cdm_cover / ta_cdm_cover_at), updating cover and waited state in place.
 *
 * When keep_ta_render_prefix is true (e.g. a vertex stage using thread-private
 * storage that must not overlap earlier renders' fragment work), no tiling
 * render prefix is dropped, while kept prefixes still advance cover/waited.
 *
 * Cross-render *ta_cover elision relies on a single FIFO tiling ring across
 * renders, which holds for native AGX3 and single-pair HAL300/HAL400 kernels
 * (ta_waits_prev, i.e. !DRM_AURORA_FEAT_EXACT_RENDER_PRIOR). HAL300/HAL400
 * kernels advertising DRM_AURORA_FEAT_EXACT_RENDER_PRIOR (!ta_waits_prev) may
 * dispatch renders across two independent render pairs (where a wait on pair 1
 * does not order pair 0's tiling ring) and already resolve exact tiling render
 * priors in the kernel, so they only apply per-render compute-mediated cover
 * (ta_cdm_cover, where this render's own tiling compute prefix waits on every
 * render pair through ta_cdm_cover).
 *
 * Under ta_waits_prev, a HAL300/HAL400 render whose compute prefix is unsplit
 * gains no tiling overlap from staging a non-zero render prefix (which the
 * kernel collapses to the immediately previous render), so drop staging and
 * either take DRM_ASAHI_RENDER_FRAGMENT_BARRIERS when covered or stay unstaged
 * to keep the smaller direct payload and raise *ta_cover through whole.
 *
 * Under exact render priors (!ta_waits_prev), a HAL300/HAL400 staged render
 * that drops its tiling render prefix to none via compute-mediated cover with
 * an unsplit compute prefix promotes directly to
 * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS. Returns true when a staged render
 * dropped a covered tiling render prefix via hk_drm_g17p_tiling_drop_covered().
 */
static inline bool
hk_drm_agx3_resolve_tiling_prefix(
   uint64_t features, bool native_agx3, bool ta_split, bool cdm_stage_split,
   bool partial_ordered, bool load_hazard_frag, bool ta_waits_prev,
   bool keep_ta_render_prefix, uint64_t cur_ord, uint64_t whole,
   uint64_t vertex, uint64_t ta_cdm, uint64_t ta_cdm_cover,
   uint64_t ta_cdm_cover_at, struct hk_drm_tiling_prefix_state *st,
   uint64_t *ta_cover, uint64_t *ta_cover_at, uint64_t *ta_waited)
{
   if ((st->m5_staged_v2 || st->stage_prefixes) && !cdm_stage_split &&
       ta_waits_prev) {
      st->m5_staged_v2 = false;
      st->stage_prefixes = false;
   }

   const bool ta_cover_valid = native_agx3 || ta_waits_prev;
   const bool hal300_staged = st->m5_staged_v2 || st->stage_prefixes;
   const bool staged = st->g17p_staged || hal300_staged;
   const bool waited =
      !keep_ta_render_prefix && partial_ordered &&
      hk_drm_g17p_tiling_waited(whole, vertex, *ta_waited, ta_waits_prev);
   const bool cdm_covered =
      !keep_ta_render_prefix && !waited && partial_ordered &&
      hk_drm_g17p_tiling_cdm_covered(whole, vertex, ta_cdm, ta_cdm_cover,
                                     ta_cdm_cover_at);
   bool dropped_staged = false;

   if (waited || cdm_covered) {
      if (staged) {
         st->ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE;
         st->ta_vdm_prior = 0;
         if (hal300_staged && !cdm_stage_split) {
            st->m5_staged_v2 = false;
            st->stage_prefixes = false;
            st->render_flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
         }
      } else {
         st->render_flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
      }
      /* Those renders have finished all the same, so on a single FIFO tiling
       * ring the renders after this one keep the cover it gave them by
       * waiting. */
      if (ta_cover_valid) {
         hk_drm_g17p_tiling_cover_staged(waited ? *ta_waited : cur_ord, vertex,
                                         ta_cover, ta_cover_at);
      }
   } else if (staged) {
      if (ta_cover_valid && !keep_ta_render_prefix && partial_ordered &&
          hk_drm_g17p_tiling_drop_covered(cur_ord, whole, vertex,
                                          ta_waits_prev, &st->ta_vdm_barrier,
                                          &st->ta_vdm_prior, ta_cover,
                                          ta_cover_at)) {
         if (hal300_staged && !cdm_stage_split) {
            st->m5_staged_v2 = false;
            st->stage_prefixes = false;
            st->render_flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
         }
         dropped_staged = true;
      } else if (ta_cover_valid &&
                 (keep_ta_render_prefix || !partial_ordered)) {
         hk_drm_g17p_tiling_cover_staged(cur_ord, vertex, ta_cover,
                                         ta_cover_at);
      }
   } else if (ta_cover_valid) {
      uint64_t next_cover = *ta_cover;
      uint64_t next_cover_at = *ta_cover_at;
      if (!keep_ta_render_prefix &&
          hk_drm_g17p_tiling_ordered(
             cur_ord, whole, vertex, ta_waits_prev,
             st->render_flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS,
             &next_cover, &next_cover_at)) {
         st->render_flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
         *ta_cover = next_cover;
         *ta_cover_at = next_cover_at;
      } else if (keep_ta_render_prefix) {
         if (!(st->render_flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS))
            hk_drm_g17p_tiling_cover_raise(whole, cur_ord, ta_cover,
                                           ta_cover_at);
      } else if (native_agx3 &&
                 hk_drm_g17p_stage_render_prefix(features, ta_waits_prev,
                                                 ta_split, whole, vertex)) {
         st->g17p_staged = true;
         hk_drm_g17p_tiling_cover_staged(cur_ord, vertex, ta_cover,
                                         ta_cover_at);
      } else {
         *ta_cover = next_cover;
         *ta_cover_at = next_cover_at;
      }
   }

   if (ta_cover_valid && load_hazard_frag && ta_cdm_cover_at != 0 &&
       ta_cdm >= ta_cdm_cover_at) {
      hk_drm_g17p_tiling_cover_staged(cur_ord, ta_cdm_cover, ta_cover,
                                      ta_cover_at);
   }

   const bool still_staged =
      st->g17p_staged || st->m5_staged_v2 || st->stage_prefixes;
   const bool names_render =
      still_staged
         ? st->ta_vdm_barrier != DRM_ASAHI_BARRIER_NONE ||
              st->ta_vdm_prior != 0
         : whole != 0 &&
              !(st->render_flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS);
   if (ta_waits_prev && names_render)
      *ta_waited = cur_ord;

   return dropped_staged;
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
