/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "hk_gpu_waits.h"

#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "util/hash_table.h"
#include "util/macros.h"
#include "vk_drm_syncobj.h"

#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_queue.h"

static VkResult gw_signal(struct vk_device *vk, struct vk_sync *sync,
                          uint64_t value);

static inline struct hk_device *
gw_dev(struct vk_device *vk)
{
   return container_of(vk, struct hk_device, vk);
}

static inline const struct vk_sync_type *
gw_base(struct vk_device *vk)
{
   return &hk_device_physical(gw_dev(vk))->syncobj_base_type;
}

/* Lock held. */
static struct hk_gpu_wait_tag *
gw_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i) {
      if (gw->tags[i].sync == sync)
         return &gw->tags[i];
   }
   return NULL;
}

/* Lock held. */
static struct hk_sync_done_tag *
gw_done_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].sync == sync)
         return &gw->done_tags[i];
   }
   return NULL;
}

/* Linear probing in the existing fixed-size table. Binary signals also
 * look here to invalidate any old timeline at the same address. Stop at
 * the first empty slot so these misses don't scan the whole table under
 * the device lock. Only compare sync addresses, never read the payload.
 */
static unsigned
gw_timeline_home(const struct vk_sync *sync)
{
   return _mesa_hash_pointer(sync) % HK_GPU_WAIT_TIMELINES;
}

/* Lock held. */
static struct hk_gpu_wait_timeline *
gw_timeline_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   const unsigned home = gw_timeline_home(sync);
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      struct hk_gpu_wait_timeline *tl =
         &gw->timelines[(home + i) % HK_GPU_WAIT_TIMELINES];
      if (!tl->sync)
         break;
      if (tl->sync == sync)
         return tl;
   }
   return NULL;
}

/* Lock held. Move an entry into the hole only if its probe sequence
 * crosses it, keeping every surviving timeline reachable. No entry pointer
 * escapes the lock. A full table has no empty sentinel, so visit at most
 * the other N - 1 slots. The caller fills or clears the final hole.
 */
static struct hk_gpu_wait_timeline *
gw_timeline_remove_locked(struct hk_gpu_waits *gw,
                          struct hk_gpu_wait_timeline *slot)
{
   const unsigned start = (unsigned)(slot - gw->timelines);
   unsigned hole = start;
   for (unsigned i = 1; i < HK_GPU_WAIT_TIMELINES; ++i) {
      const unsigned pos = (start + i) % HK_GPU_WAIT_TIMELINES;
      const struct hk_gpu_wait_timeline *tl = &gw->timelines[pos];
      if (!tl->sync)
         break;

      const unsigned home = gw_timeline_home(tl->sync);
      if ((hole + HK_GPU_WAIT_TIMELINES - home) % HK_GPU_WAIT_TIMELINES <
          (pos + HK_GPU_WAIT_TIMELINES - home) % HK_GPU_WAIT_TIMELINES) {
         gw->timelines[hole] = *tl;
         hole = pos;
      }
   }
   return &gw->timelines[hole];
}

/* Lock held. A timeline sync's payload starts at initial_value with no
 * signal yet: track it from here. A full table gives up the entry used
 * least recently; that timeline has no entry from then on, so it is never
 * lowered again. */
static void
gw_timeline_create_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                          uint64_t initial_value, bool shared)
{
   const unsigned home = gw_timeline_home(sync);
   struct hk_gpu_wait_timeline *slot = NULL;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      struct hk_gpu_wait_timeline *tl =
         &gw->timelines[(home + i) % HK_GPU_WAIT_TIMELINES];
      if (!tl->sync) {
         slot = tl;
         break;
      }
      if (!slot || tl->lru < slot->lru)
         slot = tl;
   }
   /* On eviction the final hole is the only free slot in the table. Drop
    * any completion tag for the evicted timeline too: without a timeline
    * entry to retain its monotonic watermark and provenance, later signals
    * on it will not be tracked in done_tags[]. */
   if (slot->sync) {
      struct hk_sync_done_tag *dtag = gw_done_find(gw, slot->sync);
      if (dtag && dtag->is_timeline)
         dtag->sync = NULL;
      slot = gw_timeline_remove_locked(gw, slot);
   }

   *slot = (struct hk_gpu_wait_timeline){
      .sync = sync,
      .last_value = initial_value,
      .done_last_value = initial_value,
      .done_foreign = shared,
      .lru = ++gw->timeline_clock,
      .gpu_only_perm_tainted = shared,
      .gpu_only_value = shared ? 0 : initial_value,
      .gpu_only_ext_value = 0,
      .gpu_max_value = 0,
   };
}

/* Lock held. Disqualify single-queue ordinal lowering only (e.g. a second
 * queue of this device signalling the same timeline, or sibling queues). */
static void
gw_timeline_disqualify_single_queue_locked(struct hk_gpu_wait_timeline *tl)
{
   tl->foreign = true;
   tl->queue = NULL;
   tl->count = 0;
}

/* Lock held. Disqualify completion-tracking provenance only (host signal,
 * second queue, queue teardown, non-monotonic value, decreasing queue point,
 * or payload invalidation). */
static void
gw_timeline_disqualify_done_locked(struct hk_gpu_wait_timeline *tl)
{
   tl->done_foreign = true;
   tl->done_queue = NULL;
   tl->done_hist_count = 0;
   tl->done_hist_next = 0;
}

/* Lock held. Clear tracked wait-only syncobj provenance for gpu_only_ext_value
 * (falls back to waiting for the timeline itself to reach gpu_only_ext_value). */
static void
gw_timeline_clear_ext_wait_locked(struct hk_gpu_wait_timeline *tl)
{
   tl->gpu_only_ext_queue = NULL;
   tl->gpu_only_ext_wait_point = 0;
   tl->gpu_only_ext_is_empty = false;
}

/* Lock held. Read the wait-only syncobj handle backing an ext-wait source
 * while gw->lock prevents concurrent queue destruction. */
static inline uint32_t
gw_ext_source_handle_locked(const struct hk_queue *queue, bool is_empty)
{
   if (!queue)
      return 0;
   return is_empty ? queue->drm.empty_wait_syncobj : queue->drm.ext_wait_syncobj;
}

/* Lock held. Record an external-wait taint on tl. Returns true iff the taint
 * (and any prior pending taint on tl) is wholly covered by ext's wait-only
 * syncobj, so gpu_only_value may advance while gpu_only_ext_value stays armed
 * until ext's wait-only syncobj reaches ext.point. */
static bool
gw_timeline_note_ext_taint_locked(struct hk_gpu_wait_timeline *tl,
                                  uint64_t value,
                                  struct hk_gpu_wait_ext_source ext)
{
   const bool ext_valid =
      ext.queue && ext.point &&
      gw_ext_source_handle_locked(ext.queue, ext.is_empty) != 0;
   const bool compatible =
      ext_valid &&
      (tl->gpu_only_ext_value == 0 ||
       (tl->gpu_only_ext_queue == ext.queue &&
        tl->gpu_only_ext_is_empty == ext.is_empty));
   if (compatible) {
      tl->gpu_only_ext_queue = ext.queue;
      tl->gpu_only_ext_is_empty = ext.is_empty;
      if (ext.point > tl->gpu_only_ext_wait_point)
         tl->gpu_only_ext_wait_point = ext.point;
   } else {
      gw_timeline_clear_ext_wait_locked(tl);
   }
   if (value > tl->gpu_only_ext_value)
      tl->gpu_only_ext_value = value;
   return compatible;
}

/* Lock held. The payload changed, or may change, in a way neither ordinal
 * records nor completion/device-internal GPU provenance can follow: disqualify
 * all three until destroyed (or initialized anew). */
static void
gw_timeline_disqualify_locked(struct hk_gpu_waits *gw,
                              const struct vk_sync *sync)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (!tl)
      return;
   gw_timeline_disqualify_single_queue_locked(tl);
   gw_timeline_disqualify_done_locked(tl);
   tl->gpu_only_perm_tainted = true;
   tl->gpu_only_value = 0;
   tl->gpu_only_ext_value = 0;
   gw_timeline_clear_ext_wait_locked(tl);
   tl->gpu_max_value = 0;
}

/* Lock held. The sync is destroyed, or initialized anew at this address. */
static void
gw_timeline_drop_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (tl)
      *gw_timeline_remove_locked(gw, tl) = (struct hk_gpu_wait_timeline){0};
}

/* A timeline sync whose payload only the wrapped operations change. */
static bool
gw_timeline_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & VK_SYNC_IS_SHARED);
}

static bool
gw_timeline_eligible_sync(const struct vk_sync *sync)
{
   return gw_timeline_eligible(sync->type->signal == gw_signal,
                               vk_sync_get_flags(sync));
}

/* Lock held. A submission of queue signals value: append its record, or
 * disqualify the timeline when the records could no longer describe every
 * signal (see hk_gpu_waits.h). r is a current reservation; r->sync is not
 * dereferenced. */
static void
gw_timeline_note_signal_locked(struct hk_gpu_waits *gw,
                               struct hk_gpu_wait_timeline *tl,
                               const struct hk_queue *queue, bool ordered,
                               const struct hk_gpu_wait_reservation *r,
                               uint64_t value, uint64_t queue_point)
{
   if (tl->foreign)
      return;

   tl->lru = ++gw->timeline_clock;
   if (!ordered || !gw_timeline_eligible(r->wrapped, r->flags) ||
       (tl->queue && tl->queue != queue) || value <= tl->last_value) {
      gw_timeline_disqualify_single_queue_locked(tl);
      return;
   }

   tl->queue = queue;
   tl->last_value = value;
   if (tl->count == HK_GPU_WAIT_TIMELINE_RECORDS) {
      memmove(&tl->records[0], &tl->records[1],
              (HK_GPU_WAIT_TIMELINE_RECORDS - 1) * sizeof(tl->records[0]));
      tl->count--;
   }
   struct hk_gpu_wait_record *rec = &tl->records[tl->count++];
   rec->value = value;
   rec->generation = queue->gpu_wait_generation;
   rec->point = queue_point;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      rec->submitted[sq] = queue->sync.submitted[sq];
}

/* Lock held. Update device-internal GPU provenance for a timeline signal. */
static void
gw_timeline_note_gpu_only_locked(struct hk_gpu_waits *gw,
                                 struct hk_gpu_wait_timeline *tl,
                                 const struct hk_gpu_wait_reservation *r,
                                 uint64_t value, bool pure_gpu_internal,
                                 struct hk_gpu_wait_ext_source ext)
{
   if (tl->gpu_only_perm_tainted)
      return;

   if (!gw_timeline_eligible(r->wrapped, r->flags)) {
      tl->gpu_only_perm_tainted = true;
      tl->gpu_only_value = 0;
      tl->gpu_only_ext_value = 0;
      gw_timeline_clear_ext_wait_locked(tl);
      return;
   }

   tl->lru = ++gw->timeline_clock;
   if (!pure_gpu_internal) {
      if (gw_timeline_note_ext_taint_locked(tl, value, ext) &&
          value > tl->gpu_only_value)
         tl->gpu_only_value = value;
      return;
   }

   if (value > tl->gpu_only_value)
      tl->gpu_only_value = value;
}

/* Lock held. A wait of a submission to queue for value: raise floor to the
 * smallest record >= value of queue's current generation. Records are in
 * increasing value order. A later record than the smallest one >= value is
 * still sound (it orders after a payload at least as large), so records of
 * an older generation are just skipped. */
static bool
gw_timeline_take_locked(const struct hk_device *dev, struct hk_gpu_waits *gw,
                        const struct hk_queue *queue,
                        const struct vk_sync *sync, uint64_t value,
                        uint64_t floor[HK_SYNC_NUM_SQ], uint64_t *point_out)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (!tl || tl->foreign || !queue || tl->queue != queue ||
       !gw_timeline_eligible_sync(sync))
      return false;

   tl->lru = ++gw->timeline_clock;
   for (unsigned i = 0; i < tl->count; ++i) {
      const struct hk_gpu_wait_record *rec = &tl->records[i];
      if (rec->value < value || rec->generation != queue->gpu_wait_generation)
         continue;
      if (!dev->dev.is_virtio && gw->done_enabled &&
          !gw->done_timeline_disabled && rec->point &&
          p_atomic_read(&queue->drm.signalled_value) >= rec->point)
         return true;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         floor[sq] = MAX2(floor[sq], rec->submitted[sq]);
      if (point_out && rec->point)
         *point_out = MAX2(*point_out, rec->point);
      return true;
   }
   return false;
}

/* Lock held. The payload changed or left: a submission between begin and
 * end must not publish its records over it. Returns whether any active
 * reservation for sync was removed. */
static bool
gw_unreserve_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   bool removed = false;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (gw->reserved[i].sync == sync) {
         gw->reserved[i].sync = NULL;
         removed = true;
      }
   }
   return removed;
}

/* Lock held. Opaque FD operations can fail without replacing the payload.
 * Keep the timeline disqualified so later signals cannot restart its
 * producer history. Every invalidation also makes a tracked timeline
 * foreign (hk_gpu_waits.h). */
static void
gw_invalidate_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                     bool disqualify_timeline)
{
   gw_timeline_disqualify_locked(gw, sync);
   gw_unreserve_locked(gw, sync);
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (tag)
      tag->sync = NULL;
   struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
   if (!dtag)
      return;

   if (disqualify_timeline && dtag->is_timeline) {
      *dtag = (struct hk_sync_done_tag){
         .sync = sync,
         .is_timeline = true,
         .multi_queue = true,
      };
   } else {
      dtag->sync = NULL;
   }
}

static inline unsigned
gw_qcopy_queues(const struct hk_device *dev)
{
   return MIN2(p_atomic_read(&dev->qcopy_clock_queues), HK_QCOPY_CLOCK_QUEUES);
}

/* Whether any copy in clock is still in flight. */
static bool
gw_qcopy_clock_live(const struct hk_device *dev,
                    const struct hk_qcopy_clock *clock)
{
   const unsigned queues = gw_qcopy_queues(dev);
   for (unsigned i = 0; i < queues; ++i) {
      if (clock->seq[i] > p_atomic_read_u64(&dev->qcopy_done_seq[i]))
         return true;
   }
   return false;
}

static void
gw_qcopy_clock_join(const struct hk_device *dev, struct hk_qcopy_clock *dst,
                    const struct hk_qcopy_clock *src)
{
   const unsigned queues = gw_qcopy_queues(dev);
   for (unsigned i = 0; i < queues; ++i)
      dst->seq[i] = MAX2(dst->seq[i], src->seq[i]);
}

static bool
gw_qcopy_clock_contains(const struct hk_device *dev,
                        const struct hk_qcopy_clock *clock,
                        const struct hk_qcopy_clock *other)
{
   const unsigned queues = gw_qcopy_queues(dev);
   for (unsigned i = 0; i < queues; ++i) {
      if (clock->seq[i] < other->seq[i])
         return false;
   }
   return true;
}

static inline void
gw_qcopy_publish_active_locked(struct hk_gpu_waits *gw)
{
   p_atomic_set(&gw->qcopy.active,
                gw->qcopy.count + (gw->qcopy.has_lost ? 1u : 0u));
}

/* Lock held. The payload is replaced or gone. Unlike the records above, the
 * copy dependencies of a payload that merely becomes visible elsewhere (an
 * export) still hold, so gw_forget_locked() does not drop them. */
static void
gw_qcopy_drop_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   if (likely(!gw->qcopy.count))
      return;
   const uint32_t old = gw->qcopy.count;
   for (uint32_t i = 0; i < gw->qcopy.count;) {
      if (gw->qcopy.entries[i].sync == sync)
         gw->qcopy.entries[i] = gw->qcopy.entries[--gw->qcopy.count];
      else
         ++i;
   }
   if (gw->qcopy.count != old)
      gw_qcopy_publish_active_locked(gw);
}

/* Lock held. The payload moves from src to dst. */
static void
gw_qcopy_move_locked(struct hk_gpu_waits *gw, const struct vk_sync *dst,
                     const struct vk_sync *src)
{
   if (likely(!gw->qcopy.count))
      return;
   gw_qcopy_drop_locked(gw, dst);
   for (uint32_t i = 0; i < gw->qcopy.count; ++i) {
      if (gw->qcopy.entries[i].sync == src)
         gw->qcopy.entries[i].sync = dst;
   }
}

/* Lock held. The host signalled value: waits up to it no longer need a
 * pending GPU signal of a higher value. */
static void
gw_qcopy_host_signal_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                            uint64_t value)
{
   if (likely(!gw->qcopy.count))
      return;

   if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)) {
      gw_qcopy_drop_locked(gw, sync);
      return;
   }
   for (uint32_t i = 0; i < gw->qcopy.count; ++i) {
      struct hk_qcopy_sync_clock *e = &gw->qcopy.entries[i];
      if (e->sync == sync && e->value > value)
         e->after = MAX2(e->after, value);
   }
}

/* Lock held. Prunes finished entries inline and returns true if any live
 * dependency was joined into clock. */
static bool
gw_qcopy_collect_locked(const struct hk_device *dev, struct hk_gpu_waits *gw,
                        uint32_t wait_count, const struct vk_sync_wait *waits,
                        struct hk_qcopy_clock *clock)
{
   bool joined = false;
   bool pruned = false;
   for (uint32_t e = 0; e < gw->qcopy.count;) {
      struct hk_qcopy_sync_clock *entry = &gw->qcopy.entries[e];
      if (!gw_qcopy_clock_live(dev, &entry->clock)) {
         gw->qcopy.entries[e] = gw->qcopy.entries[--gw->qcopy.count];
         pruned = true;
         continue;
      }
      for (uint32_t i = 0; i < wait_count; ++i) {
         if (waits[i].sync != entry->sync)
            continue;
         if (!(vk_sync_get_flags(entry->sync) & VK_SYNC_IS_TIMELINE) ||
             waits[i].wait_value > entry->after) {
            gw_qcopy_clock_join(dev, clock, &entry->clock);
            joined = true;
         }
      }
      ++e;
   }
   if (unlikely(gw->qcopy.has_lost)) {
      if (!gw_qcopy_clock_live(dev, &gw->qcopy.lost)) {
         gw->qcopy.has_lost = false;
         pruned = true;
      } else {
         gw_qcopy_clock_join(dev, clock, &gw->qcopy.lost);
         joined = true;
      }
   }
   if (pruned)
      gw_qcopy_publish_active_locked(gw);
   return joined;
}

/* Lock held. Returns NULL when out of memory. */
static struct hk_qcopy_sync_clock *
gw_qcopy_append_locked(const struct hk_device *dev, struct hk_gpu_waits *gw)
{
   if (gw->qcopy.count == gw->qcopy.capacity) {
      const uint32_t old = gw->qcopy.count;
      const bool old_lost = gw->qcopy.has_lost;
      for (uint32_t i = 0; i < gw->qcopy.count;) {
         if (!gw_qcopy_clock_live(dev, &gw->qcopy.entries[i].clock))
            gw->qcopy.entries[i] = gw->qcopy.entries[--gw->qcopy.count];
         else
            ++i;
      }
      if (gw->qcopy.has_lost && !gw_qcopy_clock_live(dev, &gw->qcopy.lost))
         gw->qcopy.has_lost = false;
      if (gw->qcopy.count != old || gw->qcopy.has_lost != old_lost)
         gw_qcopy_publish_active_locked(gw);
   }
   if (gw->qcopy.count == gw->qcopy.capacity) {
      const uint32_t capacity = MAX2(gw->qcopy.capacity * 2, 16);
      struct hk_qcopy_sync_clock *entries =
         realloc(gw->qcopy.entries, capacity * sizeof(*entries));
      if (!entries)
         return NULL;
      gw->qcopy.entries = entries;
      gw->qcopy.capacity = capacity;
   }
   return &gw->qcopy.entries[gw->qcopy.count++];
}

/* Lock held. sync is about to be signalled (to value) by work that depends on
 * the copies in clock (or none when !live); live is clock &&
 * gw_qcopy_clock_live(clock). */
static void
gw_qcopy_stamp_locked(const struct hk_device *dev, struct hk_gpu_waits *gw,
                      const struct vk_sync *sync, uint64_t value,
                      const struct hk_qcopy_clock *clock, bool live)
{
   uint64_t after = 0;
   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      /* A signal submitted out of value order may be the first to satisfy any
       * lower wait: then assume that it is. Conversely, a lower signal
       * (whether or not it carries copies) satisfies waits up to value without
       * needing a previously submitted higher signal, and any lower live entry
       * already recorded here establishes a floor even before
       * vk_sync_pending_end() updates pending_value (or for shareable syncs). */
      const uint64_t pending = p_atomic_read_u64(&sync->pending_value);
      if (pending < value)
         after = pending;
      for (uint32_t i = 0; i < gw->qcopy.count; ++i) {
         struct hk_qcopy_sync_clock *e = &gw->qcopy.entries[i];
         if (e->sync != sync)
            continue;
         if (e->value > value)
            e->after = MAX2(e->after, value);
         else if (e->value < value)
            after = MAX2(after, e->value);
      }
      if (!live)
         return;
      /* Successive signals that depend on the same copies need one entry. */
      for (uint32_t i = 0; i < gw->qcopy.count; ++i) {
         const struct hk_qcopy_sync_clock *e = &gw->qcopy.entries[i];
         if (e->sync == sync && e->after <= after &&
             gw_qcopy_clock_contains(dev, &e->clock, clock))
            return;
      }
   } else {
      gw_qcopy_drop_locked(gw, sync);
      if (!live)
         return;
   }

   struct hk_qcopy_sync_clock *entry = gw_qcopy_append_locked(dev, gw);
   if (unlikely(!entry)) {
      if (!gw->qcopy.has_lost)
         gw->qcopy.lost = (struct hk_qcopy_clock){0};
      gw->qcopy.has_lost = true;
      gw_qcopy_clock_join(dev, &gw->qcopy.lost, clock);
      gw_qcopy_publish_active_locked(gw);
      return;
   }
   *entry = (struct hk_qcopy_sync_clock){
      .sync = sync,
      .value = value,
      .after = after,
      .clock = *clock,
   };
   gw_qcopy_publish_active_locked(gw);
}

bool
hk_gpu_waits_collect_qcopies(struct hk_device *dev, uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             struct hk_qcopy_clock *clock)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (likely(!p_atomic_read(&gw->qcopy.active)))
      return false;
   simple_mtx_lock(&gw->lock);
   const bool joined =
      gw_qcopy_collect_locked(dev, gw, wait_count, waits, clock);
   simple_mtx_unlock(&gw->lock);
   return joined;
}

void
hk_gpu_waits_stamp_qcopies(struct hk_device *dev, uint32_t signal_count,
                           const struct vk_sync_signal *signals,
                           const struct hk_qcopy_clock *clock)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   const bool live = clock != NULL && gw_qcopy_clock_live(dev, clock);
   if (!live && likely(!p_atomic_read(&gw->qcopy.active)))
      return;
   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i) {
      gw_qcopy_stamp_locked(dev, gw, signals[i].sync, signals[i].signal_value,
                            clock, live);
   }
   simple_mtx_unlock(&gw->lock);
}

static void
gw_forget_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   gw_invalidate_locked(gw, sync, false);
}

/* Lock held. The sync is destroyed: forget its records and drop its timeline
 * entry in a single table lookup. */
static void
gw_drop_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   gw_timeline_drop_locked(gw, sync);
   gw_qcopy_drop_locked(gw, sync);
   gw_unreserve_locked(gw, sync);
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (tag)
      tag->sync = NULL;
   struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
   if (dtag)
      dtag->sync = NULL;
}

/* The sync is destroyed: forget its records and drop its timeline entry. */
static void
gw_drop(struct vk_device *vk, const struct vk_sync *sync)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   simple_mtx_lock(&gw->lock);
   gw_drop_locked(gw, sync);
   simple_mtx_unlock(&gw->lock);
}

/* Re-initializing a vk_sync (including at an allocator-reused address) clears
 * any stale record before creating the underlying syncobj. A new timeline
 * payload is tracked from its initial value (hk_gpu_waits.h). */
static VkResult
gw_init(struct vk_device *vk, struct vk_sync *sync, uint64_t initial_value)
{
   gw_drop(vk, sync);
   VkResult result = gw_base(vk)->init(vk, sync, initial_value);

   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (result == VK_SUCCESS && (gw->enabled || gw->done_enabled) &&
       (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)) {
      const bool shared = (vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED) != 0;
      simple_mtx_lock(&gw->lock);
      gw_timeline_create_locked(gw, sync, initial_value, shared);
      simple_mtx_unlock(&gw->lock);
   }
   return result;
}

/* The base payload operations call the DRM sync provider directly without
 * waiting for fences or calling back into the wrapper. Keep invalidation and
 * the operation under one lock so a submit cannot insert a tag between them. */
/* Lock held. Prepare for host vkSignalSemaphore: disqualifies single-queue
 * ordinal lowering and clears prior GPU-only watermark without permanently
 * tainting future GPU-submitted signals on this non-shared timeline. If an
 * in-flight submission's reservation is dropped here, preserve its potential
 * external-wait taint via gpu_only_ext_value so end_submit's skipped record
 * cannot leave a pending external fence untracked. */
static void
gw_host_signal_prepare_locked(struct hk_gpu_waits *gw,
                              const struct vk_sync *sync)
{
   const bool had_inflight = gw_unreserve_locked(gw, sync);
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (tl) {
      gw_timeline_disqualify_single_queue_locked(tl);
      gw_timeline_disqualify_done_locked(tl);
      tl->gpu_only_value = 0;
      if (had_inflight && !tl->gpu_only_perm_tainted) {
         gw_timeline_clear_ext_wait_locked(tl);
         if (tl->gpu_max_value > tl->gpu_only_ext_value)
            tl->gpu_only_ext_value = tl->gpu_max_value;
         else if (!tl->gpu_max_value)
            tl->gpu_only_perm_tainted = true;
      }
   }
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (tag)
      tag->sync = NULL;
   struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
   if (dtag)
      dtag->sync = NULL;
}

/* Lock held. Called only after gw_base(vk)->signal()/signal_many() succeeds:
 * any prior external-wait watermark <= value is now completed on the host. */
static void
gw_host_signal_commit_locked(struct hk_gpu_waits *gw,
                             const struct vk_sync *sync, uint64_t value)
{
   gw_qcopy_host_signal_locked(gw, sync, value);
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (tl && !tl->gpu_only_perm_tainted && value >= tl->gpu_only_ext_value) {
      tl->gpu_only_ext_value = 0;
      gw_timeline_clear_ext_wait_locked(tl);
   }
}

static VkResult
gw_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->signal(vk, sync, value);

   simple_mtx_lock(&gw->lock);
   gw_host_signal_prepare_locked(gw, sync);
   VkResult result = gw_base(vk)->signal(vk, sync, value);
   if (result == VK_SUCCESS)
      gw_host_signal_commit_locked(gw, sync, value);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_signal_many(struct vk_device *vk, uint32_t count,
               const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->signal_many(vk, count, signals);

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < count; ++i)
      gw_host_signal_prepare_locked(gw, signals[i].sync);
   VkResult result = gw_base(vk)->signal_many(vk, count, signals);
   if (result == VK_SUCCESS) {
      for (uint32_t i = 0; i < count; ++i)
         gw_host_signal_commit_locked(gw, signals[i].sync,
                                      signals[i].signal_value);
   }
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_reset(struct vk_device *vk, struct vk_sync *sync)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->reset(vk, sync);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   gw_qcopy_drop_locked(gw, sync);
   VkResult result = gw_base(vk)->reset(vk, sync);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_reset_many(struct vk_device *vk, uint32_t count,
              struct vk_sync *const *syncs)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->reset_many(vk, count, syncs);

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < count; ++i) {
      gw_forget_locked(gw, syncs[i]);
      gw_qcopy_drop_locked(gw, syncs[i]);
   }
   VkResult result = gw_base(vk)->reset_many(vk, count, syncs);
   simple_mtx_unlock(&gw->lock);
   return result;
}

/* The payload moves from src to dst, and its record with it unless shared. */
static VkResult
gw_move(struct vk_device *vk, struct vk_sync *dst, struct vk_sync *src)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->move(vk, dst, src);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, dst);
   /* Timeline records never carry: the source's payload leaves it. */
   gw_timeline_disqualify_locked(gw, src);
   VkResult result = gw_base(vk)->move(vk, dst, src);
   if (result == VK_SUCCESS)
      gw_qcopy_move_locked(gw, dst, src);
   /* A shared payload can change elsewhere: its record never carries. */
   const bool carry =
      result == VK_SUCCESS &&
      !((vk_sync_get_flags(src) | vk_sync_get_flags(dst)) & VK_SYNC_IS_SHARED);
   struct hk_gpu_wait_tag *s = gw_find(gw, src);
   if (s)
      s->sync = carry ? dst : NULL;
   struct hk_sync_done_tag *ds = gw_done_find(gw, src);
   if (ds)
      ds->sync = (carry && !ds->is_timeline) ? dst : NULL;
   /* A wait can move the payload before its signalling submission ends
    * (threaded submit): that end publishes to the destination. */
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (gw->reserved[i].sync == src) {
         const bool carry_res =
            carry && !(gw->reserved[i].flags & VK_SYNC_IS_TIMELINE);
         gw->reserved[i].sync = carry_res ? dst : NULL;
      }
   }
   simple_mtx_unlock(&gw->lock);
   return result;
}

static bool
gw_done_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & VK_SYNC_IS_SHARED);
}

static bool
gw_done_eligible_sync(const struct vk_sync *sync, enum vk_sync_flags flags)
{
   return gw_done_eligible(sync->type->signal == gw_signal, flags);
}

/* Lock held. The queue history of an evicted timeline payload is unknown. */
static void
gw_disable_timeline_locked(struct hk_gpu_waits *gw)
{
   gw->done_timeline_disabled = true;
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].is_timeline)
         gw->done_tags[i] = (struct hk_sync_done_tag){0};
   }
}

/* Lock held. Caller verified sync has completed up to `value` (ignored for
 * binary syncs). */
static void
gw_done_observe_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                       uint64_t value, uint64_t pre_seq)
{
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   const bool is_timeline = flags & VK_SYNC_IS_TIMELINE;
   if (is_timeline && gw->done_timeline_disabled)
      return;

   struct hk_sync_done_tag *tag = gw_done_find(gw, sync);
   if (!tag || !tag->queue || tag->multi_queue)
      return;
   if (!gw_done_eligible_sync(sync, flags)) {
      tag->sync = NULL;
      return;
   }
   if (is_timeline) {
      if (!tag->is_timeline) {
         tag->sync = NULL;
         return;
      }
      uint64_t best_point = 0;
      for (uint8_t i = 0; i < tag->hist_count; ++i) {
         const struct hk_sync_done_entry *run = &tag->hist[i];
         if (value >= run->first_value) {
            uint64_t reached = MIN2(value, run->last_value);
            uint64_t point = run->last_point - (run->last_value - reached);
            best_point = MAX2(best_point, point);
         }
      }
      if (best_point)
         hk_queue_note_signalled(tag->queue, best_point);
   } else {
      if (tag->is_timeline) {
         tag->sync = NULL;
         return;
      }
      /* The wait may have completed on the previous binary payload. */
      if (tag->binary_point && tag->seq <= pre_seq)
         hk_queue_note_signalled(tag->queue, tag->binary_point);
   }
}

static VkResult
gw_wait(struct vk_device *vk, struct vk_sync *sync, uint64_t wait_value,
        enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   struct hk_device *dev = gw_dev(vk);
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   const uint64_t pre_seq = p_atomic_read(&gw->done_seq);
   VkResult result =
      gw_base(vk)->wait(vk, sync, wait_value, wait_flags, abs_timeout_ns);
   if (result == VK_SUCCESS && !(wait_flags & VK_SYNC_WAIT_PENDING)) {
      if (gw->done_enabled) {
         simple_mtx_lock(&gw->lock);
         gw_done_observe_locked(gw, sync, wait_value, pre_seq);
         simple_mtx_unlock(&gw->lock);
      }
      if (unlikely(p_atomic_read(&dev->host_qcopy_op_inflight) > 0) &&
          dev->host_qcopy_flush_ready)
         dev->host_qcopy_flush_ready(dev);
   }
   return result;
}

static VkResult
gw_wait_many(struct vk_device *vk, uint32_t wait_count,
             const struct vk_sync_wait *waits,
             enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   struct hk_device *dev = gw_dev(vk);
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   const uint64_t pre_seq = p_atomic_read(&gw->done_seq);
   VkResult result = gw_base(vk)->wait_many(vk, wait_count, waits, wait_flags,
                                          abs_timeout_ns);
   if (result == VK_SUCCESS && wait_count > 0 &&
       !(wait_flags & VK_SYNC_WAIT_PENDING)) {
      if (gw->done_enabled &&
          (wait_count == 1 || !(wait_flags & VK_SYNC_WAIT_ANY))) {
         simple_mtx_lock(&gw->lock);
         for (uint32_t i = 0; i < wait_count; ++i)
            gw_done_observe_locked(gw, waits[i].sync, waits[i].wait_value,
                                   pre_seq);
         simple_mtx_unlock(&gw->lock);
      }
      if (unlikely(p_atomic_read(&dev->host_qcopy_op_inflight) > 0) &&
          dev->host_qcopy_flush_ready)
         dev->host_qcopy_flush_ready(dev);
   }
   return result;
}

static VkResult
gw_get_value(struct vk_device *vk, struct vk_sync *sync, uint64_t *value)
{
   VkResult result = gw_base(vk)->get_value(vk, sync, value);
   struct hk_device *dev = gw_dev(vk);
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (result == VK_SUCCESS) {
      if (gw->done_enabled) {
         simple_mtx_lock(&gw->lock);
         /* Only timeline syncs have a counter value. */
         gw_done_observe_locked(gw, sync, *value, 0);
         simple_mtx_unlock(&gw->lock);
      }
      if (unlikely(p_atomic_read(&dev->host_qcopy_op_inflight) > 0) &&
          dev->host_qcopy_flush_ready)
         dev->host_qcopy_flush_ready(dev);
   }
   return result;
}

static VkResult
gw_import_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->import_opaque_fd(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_invalidate_locked(gw, sync, true);
   VkResult result = gw_base(vk)->import_opaque_fd(vk, sync, fd);
   if (result == VK_SUCCESS) {
      gw_qcopy_drop_locked(gw, sync);
      vk_sync_add_flags(sync, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED);
   }
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_export_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->export_opaque_fd(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_invalidate_locked(gw, sync, true);
   VkResult result = gw_base(vk)->export_opaque_fd(vk, sync, fd);
   /* Publish sharing before a completion tag can be added again. */
   if (result == VK_SUCCESS)
      vk_sync_add_flags(sync, VK_SYNC_IS_SHARED);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_import_sync_file(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->import_sync_file(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->import_sync_file(vk, sync, fd);
   if (result == VK_SUCCESS)
      gw_qcopy_drop_locked(gw, sync);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_export_sync_file(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->export_sync_file(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->export_sync_file(vk, sync, fd);
   simple_mtx_unlock(&gw->lock);
   return result;
}

void
hk_gpu_waits_wrap_type(struct vk_sync_type *type,
                       const struct vk_sync_type *base)
{
   /* vk_sync_type_is_drm_syncobj() identifies the type by its finish
    * operation, so finish stays the original: destruction is covered by
    * hk_gpu_waits_forget_destroyed(), waits consuming the record, and
    * gw_init() clearing any reused address. */
   assert(type->finish == base->finish);
   if (base->init)
      type->init = gw_init;
   if (base->signal)
      type->signal = gw_signal;
   if (base->signal_many)
      type->signal_many = gw_signal_many;
   if (base->reset)
      type->reset = gw_reset;
   if (base->reset_many)
      type->reset_many = gw_reset_many;
   if (base->move)
      type->move = gw_move;
   if (base->get_value)
      type->get_value = gw_get_value;
   if (base->wait)
      type->wait = gw_wait;
   if (base->wait_many)
      type->wait_many = gw_wait_many;
   if (base->import_opaque_fd)
      type->import_opaque_fd = gw_import_opaque_fd;
   if (base->export_opaque_fd)
      type->export_opaque_fd = gw_export_opaque_fd;
   if (base->import_sync_file)
      type->import_sync_file = gw_import_sync_file;
   if (base->export_sync_file)
      type->export_sync_file = gw_export_sync_file;
}

bool
hk_gpu_waits_type_is_wrapped(const struct vk_sync_type *type)
{
   return type && (type->wait_many == gw_wait_many || type->wait == gw_wait);
}

void
hk_gpu_waits_init(struct hk_device *dev)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   simple_mtx_init(&gw->lock, mtx_plain);
   gw->next = 0;
   gw->done_next = 0;
   p_atomic_set(&gw->done_seq, 0);
   gw->done_timeline_queue = NULL;
   gw->done_timeline_multi_queue_seen = false;
   gw->done_timeline_evicted = false;
   gw->done_timeline_disabled = false;
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i)
      gw->tags[i].sync = NULL;
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i)
      gw->done_tags[i].sync = NULL;
   gw->timeline_clock = 0;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i)
      gw->timelines[i] = (struct hk_gpu_wait_timeline){0};
   memset(&gw->qcopy, 0, sizeof(gw->qcopy));
   gw->reserve_next = 0;
   gw->reserve_token = 0;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i)
      gw->reserved[i].sync = NULL;

   const bool wrapped =
      hk_device_physical(dev)->syncobj_sync_type.signal == gw_signal;

   /* Needs the wrapped sync type and exact prior ordinals, which each queue
    * checks again at submission (serialized G13/G14 queues keep exact_prior
    * off). */
   gw->enabled = !dev->dev.is_virtio &&
                 (dev->dev.params.features &
                  DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) &&
                 wrapped;
   gw->done_enabled = wrapped;
}

void
hk_gpu_waits_finish(struct hk_device *dev)
{
   free(dev->gpu_waits.qcopy.entries);
   simple_mtx_destroy(&dev->gpu_waits.lock);
}

/* Lock held. Binary waits consume their payloads; timeline waits consume
 * nothing. */
static void
gw_forget_waits_locked(struct hk_gpu_waits *gw, uint32_t wait_count,
                       const struct vk_sync_wait *waits)
{
   for (uint32_t i = 0; i < wait_count; ++i) {
      const struct vk_sync *sync = waits[i].sync;
      if (sync->type->signal != gw_signal ||
          (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
         continue;

      gw_unreserve_locked(gw, sync);
      struct hk_sync_done_tag *done = gw_done_find(gw, sync);
      if (done)
         done->sync = NULL;
      if (gw->enabled) {
         struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
         if (tag)
            tag->sync = NULL;
      }
   }
}

VkResult
hk_gpu_waits_copy_sync_payloads(struct vk_device *vk, uint32_t wait_count,
                                const struct vk_sync_wait *waits,
                                uint32_t signal_count,
                                const struct vk_sync_signal *signals)
{
   struct hk_device *dev = gw_dev(vk);
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return vk_drm_syncobj_copy_payloads(vk, wait_count, waits, signal_count,
                                          signals);

   /* The DRM copy attaches fences via transfer or sync-file ioctls without
    * calling the wrapped operations or waiting on the fences. */
   simple_mtx_lock(&gw->lock);
   if (unlikely(p_atomic_read(&dev->host_qcopy_op_inflight) > 0) &&
       p_atomic_read(&gw->qcopy.active) > 0) {
      struct hk_qcopy_clock clock = {0};
      gw_qcopy_collect_locked(dev, gw, wait_count, waits, &clock);
      bool live = gw_qcopy_clock_live(dev, &clock);
      bool any_shareable = false;
      if (live && dev->host_qcopy_wait_clock) {
         for (uint32_t i = 0; i < signal_count; ++i) {
            if (vk_sync_get_flags(signals[i].sync) &
                (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED)) {
               any_shareable = true;
               break;
            }
         }
      }
      if (any_shareable) {
         simple_mtx_unlock(&gw->lock);
         dev->host_qcopy_wait_clock(dev, &clock);
         simple_mtx_lock(&gw->lock);
         live = false;
      }
      for (uint32_t i = 0; i < signal_count; ++i) {
         gw_qcopy_stamp_locked(dev, gw, signals[i].sync,
                               signals[i].signal_value, &clock, live);
      }
   }
   gw_forget_waits_locked(gw, wait_count, waits);
   for (uint32_t i = 0; i < signal_count; ++i)
      gw_forget_locked(gw, signals[i].sync);
   VkResult result = vk_drm_syncobj_copy_payloads(vk, wait_count, waits,
                                                  signal_count, signals);
   simple_mtx_unlock(&gw->lock);
   return result;
}

/* Only a sync of the wrapped type: any other type's operations would change
 * its payload unseen. */
static bool
gw_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & (VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHARED));
}

static bool
gw_eligible_sync(const struct vk_sync *sync)
{
   return gw_eligible(sync->type->signal == gw_signal, vk_sync_get_flags(sync));
}

void
hk_gpu_waits_forget_signals(struct hk_device *dev, uint32_t signal_count,
                            const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i)
      gw_forget_locked(gw, signals[i].sync);
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_forget_waits(struct hk_device *dev, uint32_t wait_count,
                          const struct vk_sync_wait *waits)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!wait_count || (!gw->enabled && !gw->done_enabled))
      return;

   /* Timeline waits consume nothing; skip the lock when every wait is a
    * timeline or unwrapped sync. */
   uint32_t first = 0;
   while (first < wait_count &&
          (waits[first].sync->type->signal != gw_signal ||
           (vk_sync_get_flags(waits[first].sync) & VK_SYNC_IS_TIMELINE)))
      ++first;
   if (first == wait_count)
      return;

   simple_mtx_lock(&gw->lock);
   gw_forget_waits_locked(gw, wait_count - first, waits + first);
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_forget_destroyed(struct hk_device *dev, struct vk_sync *permanent,
                              struct vk_sync *temporary)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if ((!permanent && !temporary) || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   if (permanent)
      gw_drop_locked(gw, permanent);
   if (temporary)
      gw_drop_locked(gw, temporary);
   simple_mtx_unlock(&gw->lock);
}

/* Lock held. r is a current reservation; r->sync is not dereferenced. */
static void
gw_note_signal_locked(struct hk_device *dev, const struct hk_queue *queue,
                      unsigned ordered,
                      const struct hk_gpu_wait_reservation *r, uint64_t value,
                      uint64_t queue_point, struct hk_gpu_wait_ext_source ext)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (r->flags & VK_SYNC_IS_TIMELINE) {
      /* The ordinal record and GPU provenance share one lookup. */
      struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, r->sync);
      if (!tl)
         return;
      if (gw->enabled)
         gw_timeline_note_signal_locked(
            gw, tl, queue, ordered & HK_GPU_WAITS_ORDERED_TIMELINE, r, value,
            queue_point);
      if (!dev->dev.is_virtio)
         gw_timeline_note_gpu_only_locked(
            gw, tl, r, value, ordered & HK_GPU_WAITS_PURE_GPU_INTERNAL, ext);
      return;
   }

   if (!gw->enabled)
      return;

   const bool eligible = ordered & HK_GPU_WAITS_ORDERED_BINARY;
   const struct vk_sync *sync = r->sync;
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (!eligible || !gw_eligible(r->wrapped, r->flags)) {
      if (tag)
         tag->sync = NULL;
      return;
   }

   if (!tag) {
      tag = &gw->tags[gw->next];
      gw->next = (gw->next + 1) % HK_GPU_WAIT_TAGS;
   }
   *tag = (struct hk_gpu_wait_tag){
      .sync = sync,
      .queue = queue,
      .generation = queue->gpu_wait_generation,
      .point = queue_point,
   };
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      tag->submitted[sq] = queue->sync.submitted[sq];
}

/* Lock held. Caller verified sync is an eligible private timeline semaphore on
 * a non-virtio device. Returns true when observed completion on the timeline's
 * sole producer queue proves the counter has already reached >= wait_value. */
static bool
gw_done_timeline_completed_locked(struct hk_gpu_waits *gw,
                                  const struct vk_sync *sync,
                                  uint64_t wait_value)
{
   if (gw->done_timeline_disabled)
      return false;

   /* Timeline counters are unsigned and monotonic, so 0 is always reached. */
   if (wait_value == 0)
      return true;

   struct hk_sync_done_tag *done = gw_done_find(gw, sync);
   if (!done || !done->is_timeline || done->multi_queue || !done->queue ||
       !done->hist_count)
      return false;

   const uint64_t done_point =
      p_atomic_read(&done->queue->drm.signalled_value);
   for (uint8_t i = 0; i < done->hist_count; ++i) {
      const struct hk_sync_done_entry *run = &done->hist[i];
      if (wait_value > run->last_value)
         continue;
      const uint64_t target = MAX2(wait_value, run->first_value);
      const uint64_t point = run->last_point - (run->last_value - target);
      if (point && done_point >= point)
         return true;
   }
   return false;
}

static bool
gw_take_one_locked(struct hk_device *dev, struct hk_gpu_waits *gw,
                   const struct hk_queue *queue, const struct vk_sync *sync,
                   uint64_t wait_value, uint64_t floor[HK_SYNC_NUM_SQ],
                   uint64_t *point_out)
{
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   bool taken = false;
   if (flags & VK_SYNC_IS_TIMELINE) {
      const bool can_done = !dev->dev.is_virtio && gw->done_enabled &&
                            gw_done_eligible_sync(sync, flags);
      const bool can_order = gw->enabled && queue && floor;
      if (can_done)
         taken = gw_done_timeline_completed_locked(gw, sync, wait_value);
      if (!taken && can_order)
         taken = gw_timeline_take_locked(dev, gw, queue, sync, wait_value,
                                         floor, point_out);
      return taken;
   }

   /* The wait consumes the payload before its signalling submission ends:
    * that end publishes nothing. */
   gw_unreserve_locked(gw, sync);
   const bool private = gw_eligible_sync(sync);
   struct hk_sync_done_tag *done = gw_done_find(gw, sync);
   if (done) {
      /* This payload was installed from the same cumulative queue prefix
       * that signalled_value describes. Only use observed completion:
       * a producer on another queue may still be running. */
      taken = !dev->dev.is_virtio && private && !done->is_timeline &&
              done->queue && done->binary_point &&
              p_atomic_read(&done->queue->drm.signalled_value) >=
                 done->binary_point;
      done->sync = NULL;
   }

   struct hk_gpu_wait_tag *tag = gw->enabled ? gw_find(gw, sync) : NULL;
   if (tag) {
      if (!taken && private && queue && floor && tag->queue == queue &&
          tag->generation == queue->gpu_wait_generation) {
         if (!dev->dev.is_virtio && gw->done_enabled && tag->point &&
             p_atomic_read(&queue->drm.signalled_value) >= tag->point) {
            taken = true;
         } else {
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
               floor[sq] = MAX2(floor[sq], tag->submitted[sq]);
            if (point_out && tag->point)
               *point_out = MAX2(*point_out, tag->point);
            taken = true;
         }
      }
      /* A binary wait consumes the payload, on whichever queue it is: the
       * record never outlives it, also for a temporary payload the runtime
       * destroys after the submission. */
      tag->sync = NULL;
   }
   return taken;
}

static inline bool
gw_take_needs_lock(const struct hk_device *dev, const struct hk_gpu_waits *gw,
                   const struct hk_queue *queue, const struct vk_sync *sync,
                   const uint64_t *floor)
{
   if (!sync || sync->type->signal != gw_signal)
      return false;
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (!(flags & VK_SYNC_IS_TIMELINE))
      return true;
   const bool can_done = !dev->dev.is_virtio && gw->done_enabled &&
                         gw_done_eligible_sync(sync, flags);
   const bool can_order = gw->enabled && queue && floor;
   return can_done || can_order;
}

bool
hk_gpu_waits_take(struct hk_device *dev, const struct hk_queue *queue,
                  const struct vk_sync *sync, uint64_t wait_value,
                  uint64_t floor[HK_SYNC_NUM_SQ])
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if ((!gw->enabled && !gw->done_enabled) ||
       !gw_take_needs_lock(dev, gw, queue, sync, floor))
      return false;

   simple_mtx_lock(&gw->lock);
   const bool taken =
      gw_take_one_locked(dev, gw, queue, sync, wait_value, floor, NULL);
   simple_mtx_unlock(&gw->lock);
   return taken;
}

void
hk_gpu_waits_take_batch(struct hk_device *dev, const struct hk_queue *queue,
                        uint32_t wait_count, const struct vk_sync_wait *waits,
                        const bool *skip, uint64_t floor[HK_SYNC_NUM_SQ],
                        bool *taken_out)
{
   if (!wait_count)
      return;
   memset(taken_out, 0, wait_count * sizeof(*taken_out));

   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   uint32_t first = 0;
   while (first < wait_count &&
          ((skip && skip[first]) ||
           !gw_take_needs_lock(dev, gw, queue, waits[first].sync, floor)))
      ++first;
   if (first == wait_count)
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = first; i < wait_count; ++i) {
      if (skip && skip[i])
         continue;
      if (!gw_take_needs_lock(dev, gw, queue, waits[i].sync, floor))
         continue;
      taken_out[i] = gw_take_one_locked(dev, gw, queue, waits[i].sync,
                                        waits[i].wait_value, floor, NULL);
   }
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_take_batch_detailed(struct hk_device *dev,
                                 const struct hk_queue *queue,
                                 uint32_t wait_count,
                                 const struct vk_sync_wait *waits,
                                 const bool *skip,
                                 struct hk_gpu_wait_lowered *out)
{
   if (!wait_count)
      return;
   memset(out, 0, wait_count * sizeof(*out));

   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   uint32_t first = 0;
   while (first < wait_count &&
          ((skip && skip[first]) ||
           !gw_take_needs_lock(dev, gw, queue, waits[first].sync,
                               queue ? out[first].floor : NULL)))
      ++first;
   if (first == wait_count)
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = first; i < wait_count; ++i) {
      if (skip && skip[i])
         continue;
      uint64_t *floor = queue ? out[i].floor : NULL;
      if (!gw_take_needs_lock(dev, gw, queue, waits[i].sync, floor))
         continue;
      out[i].taken = gw_take_one_locked(dev, gw, queue, waits[i].sync,
                                        waits[i].wait_value, floor,
                                        &out[i].point);
   }
   simple_mtx_unlock(&gw->lock);
}

/* Lock held. Permanently disqualify a timeline completion tag so later
 * signals cannot restart its producer history and eviction disables timeline
 * completion tracking. */
static void
gw_done_disqualify_timeline_locked(struct hk_sync_done_tag *tag)
{
   tag->multi_queue = true;
   tag->hist_count = 0;
   tag->hist_next = 0;
}

/* Lock held. r is a current reservation; r->sync is not dereferenced. */
static void
gw_note_completion_locked(struct hk_gpu_waits *gw, struct hk_queue *queue,
                          uint64_t queue_point,
                          const struct hk_gpu_wait_reservation *r,
                          uint64_t value, bool pure_gpu_internal,
                          struct hk_gpu_wait_ext_source ext)
{
   if (!gw->done_enabled)
      return;

   const struct vk_sync *sync = r->sync;
   struct hk_sync_done_tag *tag = gw_done_find(gw, sync);
   const bool is_timeline = r->flags & VK_SYNC_IS_TIMELINE;
   if (!gw_done_eligible(r->wrapped, r->flags) ||
       (!is_timeline && !queue_point)) {
      if (is_timeline) {
         struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
         if (tl)
            gw_timeline_disqualify_done_locked(tl);
      }
      if (tag)
         tag->sync = NULL;
      return;
   }

   if (is_timeline) {
      struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
      if (!tl) {
         /* Without a timeline entry (uninitialized or evicted from
          * gw->timelines[]) we cannot verify initial_value, prior signal
          * watermarks, or host/invalidation provenance. Never start or
          * extend a trusted completion run for an untracked timeline. */
         if (tag) {
            if (tag->is_timeline)
               gw_done_disqualify_timeline_locked(tag);
            else
               tag->sync = NULL;
         }
         return;
      }

      if (!gw->done_timeline_disabled) {
         if (!gw->done_timeline_queue)
            gw->done_timeline_queue = queue;
         else if (gw->done_timeline_queue != queue) {
            gw->done_timeline_multi_queue_seen = true;
            if (gw->done_timeline_evicted)
               gw_disable_timeline_locked(gw);
         }
      }

      if (tag && tag->is_timeline && (tag->queue != queue || tag->multi_queue)) {
         /* A second queue signalling the same timeline semaphore may
          * complete out of order relative to the first queue's points. */
         gw_done_disqualify_timeline_locked(tag);
         gw_timeline_disqualify_done_locked(tl);
         return;
      }

      /* A timeline semaphore starts at initial_value >= 0, so a zero signal or
       * any value at or below the prior watermark is already satisfied before
       * this GPU submission executes. */
      if (tl->done_foreign || (tl->done_queue && tl->done_queue != queue) ||
          !value || value <= tl->done_last_value) {
         gw_timeline_disqualify_done_locked(tl);
         if (tag && tag->is_timeline)
            gw_done_disqualify_timeline_locked(tag);
         return;
      }

      /* Track the producer even when the fence does not cover a full
       * queue prefix. Such a signal can supersede earlier tracked ones,
       * while tl->done_last_value retains the monotonic watermark. */
      if (!queue_point) {
         tl->done_queue = queue;
         tl->done_last_value = value;
         tl->done_hist_count = 0;
         tl->done_hist_next = 0;
         tl->lru = ++gw->timeline_clock;
         if (tag) {
            if (tag->is_timeline) {
               tag->hist_count = 0;
               tag->hist_next = 0;
            } else {
               tag->sync = NULL;
            }
         }
         return;
      }

      if (tl->done_hist_count) {
         unsigned prev = (tl->done_hist_next + HK_GPU_WAIT_TIMELINE_RECORDS - 1) %
                         HK_GPU_WAIT_TIMELINE_RECORDS;
         const struct hk_sync_done_entry *run = &tl->done_hist[prev];
         if (value <= run->last_value || queue_point < run->last_point) {
            gw_timeline_disqualify_done_locked(tl);
            if (tag && tag->is_timeline)
               gw_done_disqualify_timeline_locked(tag);
            return;
         }
      }
      if (tag && tag->is_timeline && tag->hist_count) {
         unsigned prev = (tag->hist_next + HK_SYNC_DONE_HIST - 1) %
                         HK_SYNC_DONE_HIST;
         struct hk_sync_done_entry *run = &tag->hist[prev];
         if (value <= run->last_value || queue_point < run->last_point) {
            gw_done_disqualify_timeline_locked(tag);
            gw_timeline_disqualify_done_locked(tl);
            return;
         }
      }

      tl->done_queue = queue;
      tl->done_last_value = value;
      tl->lru = ++gw->timeline_clock;

      /* Record monotonic (value -> cumulative queue_point) history directly on
       * tl so active single-producer timelines retain cross-queue ordering
       * proofs even if binary semaphore churn evicts done_tags[]. */
      bool tl_coalesced = false;
      if (tl->done_hist_count) {
         unsigned prev = (tl->done_hist_next + HK_GPU_WAIT_TIMELINE_RECORDS - 1) %
                         HK_GPU_WAIT_TIMELINE_RECORDS;
         struct hk_sync_done_entry *run = &tl->done_hist[prev];
         if (value - 1 == run->last_value &&
             queue_point > run->last_point &&
             queue_point - 1 == run->last_point) {
            run->last_value = value;
            run->last_point = queue_point;
            tl_coalesced = true;
         }
      }
      if (!tl_coalesced) {
         tl->done_hist[tl->done_hist_next] = (struct hk_sync_done_entry){
            .first_value = value,
            .last_value = value,
            .last_point = queue_point,
         };
         tl->done_hist_next =
            (tl->done_hist_next + 1) % HK_GPU_WAIT_TIMELINE_RECORDS;
         if (tl->done_hist_count < HK_GPU_WAIT_TIMELINE_RECORDS)
            tl->done_hist_count++;
      }

      if (gw->done_timeline_disabled)
         return;
      if (!gw->done_timeline_queue)
         gw->done_timeline_queue = queue;
      else if (gw->done_timeline_queue != queue) {
         gw->done_timeline_multi_queue_seen = true;
         if (gw->done_timeline_evicted) {
            gw_disable_timeline_locked(gw);
            return;
         }
      }

      if (!tag) {
         tag = &gw->done_tags[gw->done_next];
         if (tag->sync && tag->is_timeline) {
            gw->done_timeline_evicted = true;
            if (tag->multi_queue || gw->done_timeline_multi_queue_seen) {
               gw_disable_timeline_locked(gw);
               return;
            }
         }
         gw->done_next = (gw->done_next + 1) % HK_SYNC_DONE_TAGS;
         *tag = (struct hk_sync_done_tag){
            .sync = sync,
            .queue = queue,
            .is_timeline = true,
         };
      } else if (!tag->is_timeline) {
         *tag = (struct hk_sync_done_tag){
            .sync = sync,
            .queue = queue,
            .is_timeline = true,
         };
      }

      if (tag->hist_count) {
         unsigned prev = (tag->hist_next + HK_SYNC_DONE_HIST - 1) %
                         HK_SYNC_DONE_HIST;
         struct hk_sync_done_entry *run = &tag->hist[prev];
         if (value - 1 == run->last_value &&
             queue_point > run->last_point &&
             queue_point - 1 == run->last_point) {
            run->last_value = value;
            run->last_point = queue_point;
            return;
         }
      }
      tag->hist[tag->hist_next] = (struct hk_sync_done_entry){
         .first_value = value,
         .last_value = value,
         .last_point = queue_point,
      };
      tag->hist_next = (tag->hist_next + 1) % HK_SYNC_DONE_HIST;
      if (tag->hist_count < HK_SYNC_DONE_HIST)
         tag->hist_count++;
      return;
   }

   if (!tag) {
      tag = &gw->done_tags[gw->done_next];
      if (tag->sync && tag->is_timeline) {
         gw->done_timeline_evicted = true;
         if (tag->multi_queue || gw->done_timeline_multi_queue_seen)
            gw_disable_timeline_locked(gw);
      }
      gw->done_next = (gw->done_next + 1) % HK_SYNC_DONE_TAGS;
      *tag = (struct hk_sync_done_tag){
         .sync = sync,
         .queue = queue,
         .is_timeline = false,
      };
   } else if (tag->is_timeline) {
      *tag = (struct hk_sync_done_tag){
         .sync = sync,
         .queue = queue,
         .is_timeline = false,
      };
   }

   tag->queue = queue;
   tag->multi_queue = false;
   tag->binary_gpu_only = pure_gpu_internal;
   if (!pure_gpu_internal && ext.queue && ext.point &&
       gw_ext_source_handle_locked(ext.queue, ext.is_empty) != 0) {
      tag->binary_ext_queue = ext.queue;
      tag->binary_ext_wait_point = ext.point;
      tag->binary_ext_is_empty = ext.is_empty;
   } else {
      tag->binary_ext_queue = NULL;
      tag->binary_ext_wait_point = 0;
      tag->binary_ext_is_empty = false;
   }
   tag->binary_point = queue_point;
   tag->seq = p_atomic_inc_return(&gw->done_seq);
}

/* Lock held. */
static void
gw_reserve_locked(struct hk_gpu_waits *gw, uint64_t token,
                  const struct vk_sync *sync)
{
   struct hk_gpu_wait_reservation *r = NULL;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (!gw->reserved[i].sync) {
         r = &gw->reserved[i];
         break;
      }
   }
   if (!r) {
      r = &gw->reserved[gw->reserve_next];
      gw->reserve_next = (gw->reserve_next + 1) % HK_GPU_WAIT_RESERVATIONS;
      /* The evicted signal's end publishes nothing. For a timeline that
       * could hide a second queue signalling it. */
      if (r->flags & VK_SYNC_IS_TIMELINE) {
         gw_timeline_disqualify_locked(gw, r->sync);
         if (!gw->done_timeline_disabled)
            gw_disable_timeline_locked(gw);
      }
   }
   *r = (struct hk_gpu_wait_reservation){
      .sync = sync,
      .signal = sync,
      .token = token,
      .wrapped = sync->type->signal == gw_signal,
      .flags = vk_sync_get_flags(sync),
   };
}

/* Lock held. The current reservation of a signal of the submission. */
static struct hk_gpu_wait_reservation *
gw_reservation_find(struct hk_gpu_waits *gw, uint64_t token,
                    const struct vk_sync *signal)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      struct hk_gpu_wait_reservation *r = &gw->reserved[i];
      if (r->sync && r->token == token && r->signal == signal)
         return r;
   }
   return NULL;
}

uint64_t
hk_gpu_waits_begin_submit(struct hk_device *dev, uint32_t signal_count,
                          const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return 0;

   simple_mtx_lock(&gw->lock);
   const uint64_t token = ++gw->reserve_token;
   for (uint32_t i = 0; i < signal_count; ++i) {
      const struct vk_sync *sync = signals[i].sync;
      /* A binary signal also drops the reservation of an earlier signal of
       * the payload it replaces. */
      if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)) {
         gw_forget_locked(gw, sync);
      } else {
         struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
         if (tl && !tl->gpu_only_perm_tainted &&
             signals[i].signal_value > tl->gpu_max_value)
            tl->gpu_max_value = signals[i].signal_value;
      }
      gw_reserve_locked(gw, token, sync);
   }
   simple_mtx_unlock(&gw->lock);
   return token;
}

static void
gw_forget_submit_signals_locked(struct hk_gpu_waits *gw, uint32_t signal_count,
                                const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; ++i) {
      const struct vk_sync *sync = signals[i].sync;
      gw_forget_locked(gw, sync);
      /* A failed transfer can have installed some of the output fences. */
      if (!gw->done_timeline_disabled &&
          (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
         gw_disable_timeline_locked(gw);
   }
}

void
hk_gpu_waits_forget_submit_signals(struct hk_device *dev, uint32_t signal_count,
                                  const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   gw_forget_submit_signals_locked(gw, signal_count, signals);
   simple_mtx_unlock(&gw->lock);
}

/* The signals' payloads are installed (or failed) and the application may
 * already have destroyed their vk_syncs: only the reservations are read. */
void
hk_gpu_waits_end_submit_ext(struct hk_device *dev, struct hk_queue *queue,
                            uint64_t token, uint32_t signal_count,
                            const struct vk_sync_signal *signals,
                            VkResult result, unsigned ordered,
                            uint64_t queue_point,
                            struct hk_gpu_wait_ext_source ext)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i) {
      struct hk_gpu_wait_reservation *r =
         token ? gw_reservation_find(gw, token, signals[i].sync) : NULL;
      if (result == VK_SUCCESS) {
         if (!r)
            continue;
         const bool pure_gpu_internal =
            (ordered & HK_GPU_WAITS_PURE_GPU_INTERNAL) != 0;
         gw_note_completion_locked(gw, queue, queue_point, r,
                                   signals[i].signal_value, pure_gpu_internal,
                                   ext);
         gw_note_signal_locked(dev, queue, ordered, r, signals[i].signal_value,
                               queue_point, ext);
         r->sync = NULL;
         continue;
      }

      /* A failed transfer can have installed some of the output fences.
       * Without a reservation the signal may have been a timeline; with
       * token 0 the caller forgot the signals before installing them. */
      const bool timeline = r ? (r->flags & VK_SYNC_IS_TIMELINE) : token != 0;
      gw_forget_locked(gw, r ? r->sync : signals[i].sync);
      if (timeline && !gw->done_timeline_disabled)
         gw_disable_timeline_locked(gw);
   }
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_end_submit(struct hk_device *dev, struct hk_queue *queue,
                        uint64_t token, uint32_t signal_count,
                        const struct vk_sync_signal *signals, VkResult result,
                        unsigned ordered, uint64_t queue_point)
{
   hk_gpu_waits_end_submit_ext(dev, queue, token, signal_count, signals, result,
                               ordered, queue_point,
                               (struct hk_gpu_wait_ext_source){0});
}

void
hk_gpu_waits_clear_queue(struct hk_device *dev, const struct hk_queue *queue)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   simple_mtx_lock(&gw->lock);
   if (gw->done_timeline_queue == queue) {
      gw->done_timeline_queue = NULL;
      gw->done_timeline_multi_queue_seen = true;
      if (gw->done_timeline_evicted)
         gw_disable_timeline_locked(gw);
   }
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i) {
      if (gw->tags[i].queue == queue) {
         gw->tags[i].sync = NULL;
         gw->tags[i].queue = NULL;
      }
   }
   /* A queue created later at this address restarts its generations and
    * completion points. */
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      struct hk_gpu_wait_timeline *tl = &gw->timelines[i];
      if (!tl->sync)
         continue;
      if (tl->queue == queue)
         gw_timeline_disqualify_single_queue_locked(tl);
      if (tl->done_queue == queue)
         gw_timeline_disqualify_done_locked(tl);
      if (tl->gpu_only_ext_queue == queue)
         gw_timeline_clear_ext_wait_locked(tl);
   }
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      struct hk_sync_done_tag *tag = &gw->done_tags[i];
      if (tag->binary_ext_queue == queue) {
         tag->binary_ext_queue = NULL;
         tag->binary_ext_wait_point = 0;
         tag->binary_ext_is_empty = false;
      }
      if (tag->queue == queue) {
         /* Keep multi-queue provenance until the payload changes or the
          * ring evicts this record and disables timeline tracking. */
         if (!tag->multi_queue)
            tag->sync = NULL;
         tag->queue = NULL;
      }
   }
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_taint_signals_ext(struct hk_device *dev, uint32_t signal_count,
                               const struct vk_sync_signal *signals,
                               struct hk_gpu_wait_ext_source ext)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i) {
      const struct vk_sync *sync = signals[i].sync;
      if (!sync)
         continue;
      struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
      if (tl) {
         if (signals[i].signal_value == 0) {
            tl->gpu_only_perm_tainted = true;
            tl->gpu_only_value = 0;
            tl->gpu_only_ext_value = 0;
            gw_timeline_clear_ext_wait_locked(tl);
         } else {
            gw_timeline_note_ext_taint_locked(tl, signals[i].signal_value, ext);
         }
      }
      struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
      if (dtag && !dtag->is_timeline) {
         dtag->binary_gpu_only = false;
         dtag->binary_ext_queue = NULL;
         dtag->binary_ext_wait_point = 0;
         dtag->binary_ext_is_empty = false;
      }
   }
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_taint_signals(struct hk_device *dev, uint32_t signal_count,
                           const struct vk_sync_signal *signals)
{
   hk_gpu_waits_taint_signals_ext(dev, signal_count, signals,
                                  (struct hk_gpu_wait_ext_source){0});
}

bool
hk_gpu_waits_is_gpu_submitted(struct hk_device *dev,
                              const struct vk_sync *sync,
                              uint64_t wait_value)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (dev->dev.is_virtio || (!gw->enabled && !gw->done_enabled) ||
       !sync || sync->type->signal != gw_signal)
      return false;

   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (flags & VK_SYNC_IS_SHARED)
      return false;

   if (flags & VK_SYNC_IS_TIMELINE) {
      uint64_t ext_val = 0;
      uint32_t ext_handle = 0;
      const struct hk_queue *ext_queue = NULL;
      bool ext_is_empty = false;
      bool candidate = false;
      simple_mtx_lock(&gw->lock);
      struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
      if (tl && !tl->gpu_only_perm_tainted &&
          tl->gpu_only_value >= wait_value) {
         tl->lru = ++gw->timeline_clock;
         ext_val = tl->gpu_only_ext_value;
         if (ext_val && tl->gpu_only_ext_queue && tl->gpu_only_ext_wait_point) {
            ext_handle = gw_ext_source_handle_locked(tl->gpu_only_ext_queue,
                                                     tl->gpu_only_ext_is_empty);
            if (ext_handle) {
               ext_queue = tl->gpu_only_ext_queue;
               ext_is_empty = tl->gpu_only_ext_is_empty;
               ext_val = tl->gpu_only_ext_wait_point;
            }
         }
         candidate = true;
      }
      simple_mtx_unlock(&gw->lock);

      if (!candidate)
         return false;
      if (!ext_val)
         return true;

      uint32_t handle = ext_handle;
      if (!handle) {
         if (!vk_sync_type_is_drm_syncobj(sync->type))
            return false;
         handle =
            container_of(sync, const struct vk_drm_syncobj, base)->syncobj;
      }
      uint64_t done = 0;
      if (drmSyncobjQuery(dev->dev.fd, &handle, &done, 1) != 0 ||
          done < ext_val)
         return false;

      bool ok = false;
      simple_mtx_lock(&gw->lock);
      tl = gw_timeline_find(gw, sync);
      if (tl && !tl->gpu_only_perm_tainted) {
         const bool cleared =
            ext_handle
               ? (tl->gpu_only_ext_value == 0 ||
                  (tl->gpu_only_ext_queue == ext_queue &&
                   tl->gpu_only_ext_is_empty == ext_is_empty &&
                   tl->gpu_only_ext_wait_point <= done))
               : (tl->gpu_only_ext_value <= done);
         if (cleared) {
            tl->gpu_only_ext_value = 0;
            gw_timeline_clear_ext_wait_locked(tl);
            ok = tl->gpu_only_value >= wait_value;
         }
      }
      simple_mtx_unlock(&gw->lock);
      return ok;
   }

   bool ok = false;
   uint32_t bin_handle = 0;
   uint64_t bin_pt = 0;
   const struct hk_queue *bin_queue = NULL;
   bool bin_is_empty = false;
   simple_mtx_lock(&gw->lock);
   struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
   if (dtag && !dtag->is_timeline) {
      if (dtag->binary_gpu_only) {
         ok = true;
      } else if (dtag->binary_ext_queue && dtag->binary_ext_wait_point) {
         bin_handle = gw_ext_source_handle_locked(dtag->binary_ext_queue,
                                                  dtag->binary_ext_is_empty);
         if (bin_handle) {
            bin_queue = dtag->binary_ext_queue;
            bin_is_empty = dtag->binary_ext_is_empty;
            bin_pt = dtag->binary_ext_wait_point;
         }
      }
   }
   simple_mtx_unlock(&gw->lock);
   if (ok || !bin_handle)
      return ok;

   uint64_t done = 0;
   if (drmSyncobjQuery(dev->dev.fd, &bin_handle, &done, 1) != 0 ||
       done < bin_pt)
      return false;

   simple_mtx_lock(&gw->lock);
   dtag = gw_done_find(gw, sync);
   if (dtag && !dtag->is_timeline) {
      if (dtag->binary_gpu_only) {
         ok = true;
      } else if (dtag->binary_ext_queue == bin_queue &&
                 dtag->binary_ext_is_empty == bin_is_empty &&
                 dtag->binary_ext_wait_point <= done) {
         dtag->binary_gpu_only = true;
         dtag->binary_ext_queue = NULL;
         dtag->binary_ext_wait_point = 0;
         dtag->binary_ext_is_empty = false;
         ok = true;
      }
   }
   simple_mtx_unlock(&gw->lock);
   return ok;
}

bool
hk_gpu_waits_get_ext_wait_source(struct hk_device *dev,
                                 const struct vk_sync *sync,
                                 uint64_t wait_value,
                                 uint32_t *syncobj_out,
                                 uint64_t *point_out)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (dev->dev.is_virtio || (!gw->enabled && !gw->done_enabled) ||
       !sync || sync->type->signal != gw_signal)
      return false;

   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (flags & VK_SYNC_IS_SHARED)
      return false;

   bool found = false;
   simple_mtx_lock(&gw->lock);
   if (flags & VK_SYNC_IS_TIMELINE) {
      struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
      if (tl && !tl->gpu_only_perm_tainted &&
          tl->gpu_only_value >= wait_value &&
          tl->gpu_only_ext_value > 0 && tl->gpu_only_ext_queue &&
          tl->gpu_only_ext_wait_point > 0) {
         const uint32_t h = gw_ext_source_handle_locked(
            tl->gpu_only_ext_queue, tl->gpu_only_ext_is_empty);
         if (h) {
            *syncobj_out = h;
            *point_out = tl->gpu_only_ext_wait_point;
            found = true;
         }
      }
   } else {
      struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
      if (dtag && !dtag->is_timeline && !dtag->binary_gpu_only &&
          dtag->binary_ext_queue && dtag->binary_ext_wait_point > 0) {
         const uint32_t h = gw_ext_source_handle_locked(
            dtag->binary_ext_queue, dtag->binary_ext_is_empty);
         if (h) {
            *syncobj_out = h;
            *point_out = dtag->binary_ext_wait_point;
            found = true;
         }
      }
   }
   simple_mtx_unlock(&gw->lock);
   return found;
}

static inline bool
gw_stage_mask_orders_draw_inputs(VkPipelineStageFlags2 mask)
{
   if (!mask)
      return false;
   const VkPipelineStageFlags2 any_all =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
   if (mask & any_all)
      return true;
   const VkPipelineStageFlags2 split =
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
   return (mask & split) == split;
}

static inline bool
gw_stage_mask_orders_copy(VkPipelineStageFlags2 mask)
{
   if (!mask)
      return false;
   return (mask & (VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                   VK_PIPELINE_STAGE_2_COPY_BIT)) != 0;
}

static inline void
gw_cover_wait_points_add(struct hk_cover_wait_points *out,
                         const struct hk_queue *queue, uint64_t point,
                         bool for_draw, bool for_copy)
{
   if (!queue || !point || (!for_draw && !for_copy))
      return;
   for (uint8_t i = 0; i < out->count; ++i) {
      if (out->entries[i].queue == queue) {
         if (for_draw && point > out->entries[i].draw_point)
            out->entries[i].draw_point = point;
         if (for_copy && point > out->entries[i].copy_point)
            out->entries[i].copy_point = point;
         return;
      }
   }
   if (out->count < HK_COVER_MAX_WAIT_QUEUES) {
      out->entries[out->count++] = (struct hk_cover_wait_point){
         .queue = queue,
         .draw_point = for_draw ? point : 0,
         .copy_point = for_copy ? point : 0,
      };
   }
}

void
hk_gpu_waits_collect_ordered_points(struct hk_device *dev, uint32_t wait_count,
                                    const struct vk_sync_wait *waits,
                                    struct hk_cover_wait_points *out)
{
   out->count = 0;
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!wait_count || !gw->done_enabled)
      return;

   uint32_t first = 0;
   while (first < wait_count) {
      const struct vk_sync *sync = waits[first].sync;
      if (sync && sync->type->signal == gw_signal &&
          !(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED))
         break;
      ++first;
   }
   if (first == wait_count)
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = first; i < wait_count; ++i) {
      const struct vk_sync *sync = waits[i].sync;
      if (!sync || sync->type->signal != gw_signal)
         continue;
      const enum vk_sync_flags flags = vk_sync_get_flags(sync);
      if (flags & VK_SYNC_IS_SHARED)
         continue;

      const bool for_draw = gw_stage_mask_orders_draw_inputs(waits[i].stage_mask);
      const bool for_copy = gw_stage_mask_orders_copy(waits[i].stage_mask);
      if (!for_draw && !for_copy)
         continue;

      if (flags & VK_SYNC_IS_TIMELINE) {
         const uint64_t val = waits[i].wait_value;
         if (!val)
            continue;
         struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
         if (!tl || tl->done_foreign || !tl->done_queue || !tl->done_hist_count)
            continue;
         tl->lru = ++gw->timeline_clock;
         uint64_t best_point = 0;
         for (uint8_t h = 0; h < tl->done_hist_count; ++h) {
            const struct hk_sync_done_entry *run = &tl->done_hist[h];
            if (val >= run->first_value) {
               const uint64_t reached = MIN2(val, run->last_value);
               const uint64_t pt = run->last_point - (run->last_value - reached);
               best_point = MAX2(best_point, pt);
            }
         }
         gw_cover_wait_points_add(out, tl->done_queue, best_point, for_draw,
                                  for_copy);
      } else {
         struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
         if (dtag && !dtag->is_timeline && !dtag->multi_queue &&
             dtag->queue && dtag->binary_point) {
            gw_cover_wait_points_add(out, dtag->queue, dtag->binary_point,
                                     for_draw, for_copy);
         }
      }
   }
   simple_mtx_unlock(&gw->lock);
}

bool
hk_gpu_waits_timeline_gpu_max(struct hk_device *dev,
                              const struct vk_sync *sync,
                              uint64_t *gpu_max_out)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (dev->dev.is_virtio || (!gw->enabled && !gw->done_enabled) ||
       !sync || sync->type->signal != gw_signal)
      return false;

   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (!(flags & VK_SYNC_IS_TIMELINE) ||
       (flags & (VK_SYNC_IS_SHARED | VK_SYNC_IS_SHAREABLE)))
      return false;

   bool ok = false;
   simple_mtx_lock(&gw->lock);
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (tl && !tl->gpu_only_perm_tainted) {
      tl->lru = ++gw->timeline_clock;
      *gpu_max_out = tl->gpu_max_value;
      ok = true;
   }
   simple_mtx_unlock(&gw->lock);
   return ok;
}

void
hk_gpu_waits_classify_waits(struct hk_device *dev, uint32_t wait_count,
                            const struct vk_sync_wait *waits,
                            struct hk_gpu_wait_class *out)
{
   if (!wait_count)
      return;
   memset(out, 0, wait_count * sizeof(*out));

   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (dev->dev.is_virtio || (!gw->enabled && !gw->done_enabled))
      return;

   uint32_t first = 0;
   while (first < wait_count) {
      const struct vk_sync *sync = waits[first].sync;
      if (sync && sync->type->signal == gw_signal &&
          !(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED))
         break;
      ++first;
   }
   if (first == wait_count)
      return;

   struct gw_ext_probe {
      uint32_t wait_idx;
      const struct hk_queue *queue;
      bool is_binary;
      bool is_ext_source;
      bool is_empty;
   };
   struct gw_ext_probe ext_probe_stack[64];
   uint32_t ext_handles_stack[64];
   uint64_t ext_vals_stack[64];
   uint64_t ext_done_stack[64];
   struct gw_ext_probe *ext_probe = ext_probe_stack;
   uint32_t *ext_handles = ext_handles_stack;
   uint64_t *ext_vals = ext_vals_stack;
   uint64_t *ext_done = ext_done_stack;
   uint32_t ext_cap = ARRAY_SIZE(ext_probe_stack);
   void *ext_heap = NULL;
   if (unlikely(wait_count > ext_cap)) {
      const size_t sz = (size_t)wait_count *
                        (sizeof(*ext_probe) + sizeof(*ext_handles) +
                         sizeof(*ext_vals) + sizeof(*ext_done));
      ext_heap = malloc(sz);
      if (ext_heap) {
         ext_vals = (uint64_t *)ext_heap;
         ext_done = ext_vals + wait_count;
         ext_probe = (struct gw_ext_probe *)(ext_done + wait_count);
         ext_handles = (uint32_t *)(ext_probe + wait_count);
         ext_cap = wait_count;
      }
   }
   uint32_t ext_cnt = 0;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = first; i < wait_count; ++i) {
      const struct vk_sync *sync = waits[i].sync;
      if (!sync || sync->type->signal != gw_signal)
         continue;
      const enum vk_sync_flags flags = vk_sync_get_flags(sync);
      if (flags & VK_SYNC_IS_SHARED)
         continue;

      if (flags & VK_SYNC_IS_TIMELINE) {
         struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
         if (!tl || tl->gpu_only_perm_tainted)
            continue;
         tl->lru = ++gw->timeline_clock;
         if (tl->gpu_only_value >= waits[i].wait_value) {
            if (!tl->gpu_only_ext_value) {
               out[i].flags |= HK_GPU_WAIT_CLASS_GPU_SUBMITTED;
            } else if (ext_cnt < ext_cap) {
               const uint32_t ext_h =
                  (tl->gpu_only_ext_queue && tl->gpu_only_ext_wait_point)
                     ? gw_ext_source_handle_locked(tl->gpu_only_ext_queue,
                                                   tl->gpu_only_ext_is_empty)
                     : 0;
               if (ext_h) {
                  ext_probe[ext_cnt] = (struct gw_ext_probe){
                     .wait_idx = i,
                     .queue = tl->gpu_only_ext_queue,
                     .is_binary = false,
                     .is_ext_source = true,
                     .is_empty = tl->gpu_only_ext_is_empty,
                  };
                  ext_handles[ext_cnt] = ext_h;
                  ext_vals[ext_cnt] = tl->gpu_only_ext_wait_point;
                  ext_cnt++;
               } else if (vk_sync_type_is_drm_syncobj(sync->type)) {
                  ext_probe[ext_cnt] = (struct gw_ext_probe){
                     .wait_idx = i,
                     .is_binary = false,
                     .is_ext_source = false,
                  };
                  ext_handles[ext_cnt] =
                     container_of(sync, const struct vk_drm_syncobj, base)->syncobj;
                  ext_vals[ext_cnt] = tl->gpu_only_ext_value;
                  ext_cnt++;
               }
            }
         }
         if (!(flags & VK_SYNC_IS_SHAREABLE)) {
            out[i].flags |= HK_GPU_WAIT_CLASS_HAS_GPU_MAX;
            out[i].gpu_max = tl->gpu_max_value;
         }
      } else {
         struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
         if (dtag && !dtag->is_timeline) {
            if (dtag->binary_gpu_only) {
               out[i].flags |= HK_GPU_WAIT_CLASS_GPU_SUBMITTED;
            } else if (dtag->binary_ext_queue && dtag->binary_ext_wait_point &&
                       ext_cnt < ext_cap) {
               const uint32_t ext_h = gw_ext_source_handle_locked(
                  dtag->binary_ext_queue, dtag->binary_ext_is_empty);
               if (ext_h) {
                  ext_probe[ext_cnt] = (struct gw_ext_probe){
                     .wait_idx = i,
                     .queue = dtag->binary_ext_queue,
                     .is_binary = true,
                     .is_ext_source = true,
                     .is_empty = dtag->binary_ext_is_empty,
                  };
                  ext_handles[ext_cnt] = ext_h;
                  ext_vals[ext_cnt] = dtag->binary_ext_wait_point;
                  ext_cnt++;
               }
            }
         }
      }
   }
   simple_mtx_unlock(&gw->lock);

   if (unlikely(ext_cnt > 0)) {
      bool queried_any = false;
      bool ext_ok_stack[64];
      bool *ext_ok = ext_ok_stack;
      bool *ext_ok_heap = NULL;
      if (unlikely(ext_cnt > ARRAY_SIZE(ext_ok_stack))) {
         ext_ok_heap = calloc(ext_cnt, sizeof(*ext_ok_heap));
         ext_ok = ext_ok_heap;
      }
      if (ext_ok) {
         if (drmSyncobjQuery(dev->dev.fd, ext_handles, ext_done, ext_cnt) == 0) {
            for (uint32_t k = 0; k < ext_cnt; ++k) {
               ext_ok[k] = ext_done[k] >= ext_vals[k];
               queried_any |= ext_ok[k];
            }
         } else if (ext_cnt > 1) {
            for (uint32_t k = 0; k < ext_cnt; ++k) {
               ext_done[k] = 0;
               ext_ok[k] =
                  drmSyncobjQuery(dev->dev.fd, &ext_handles[k], &ext_done[k],
                                  1) == 0 &&
                  ext_done[k] >= ext_vals[k];
               queried_any |= ext_ok[k];
            }
         }
      }
      if (queried_any) {
         simple_mtx_lock(&gw->lock);
         for (uint32_t k = 0; k < ext_cnt; ++k) {
            if (!ext_ok[k])
               continue;
            const struct gw_ext_probe p = ext_probe[k];
            const uint32_t wi = p.wait_idx;
            if (p.is_binary) {
               struct hk_sync_done_tag *dtag = gw_done_find(gw, waits[wi].sync);
               if (dtag && !dtag->is_timeline) {
                  if (dtag->binary_gpu_only) {
                     out[wi].flags |= HK_GPU_WAIT_CLASS_GPU_SUBMITTED;
                  } else if (dtag->binary_ext_queue == p.queue &&
                             dtag->binary_ext_is_empty == p.is_empty &&
                             dtag->binary_ext_wait_point <= ext_done[k]) {
                     dtag->binary_gpu_only = true;
                     dtag->binary_ext_queue = NULL;
                     dtag->binary_ext_wait_point = 0;
                     dtag->binary_ext_is_empty = false;
                     out[wi].flags |= HK_GPU_WAIT_CLASS_GPU_SUBMITTED;
                  }
               }
               continue;
            }
            struct hk_gpu_wait_timeline *tl =
               gw_timeline_find(gw, waits[wi].sync);
            if (tl && !tl->gpu_only_perm_tainted) {
               const bool cleared =
                  p.is_ext_source
                     ? (tl->gpu_only_ext_value == 0 ||
                        (tl->gpu_only_ext_queue == p.queue &&
                         tl->gpu_only_ext_is_empty == p.is_empty &&
                         tl->gpu_only_ext_wait_point <= ext_done[k]))
                     : (tl->gpu_only_ext_value <= ext_done[k]);
               if (cleared) {
                  tl->gpu_only_ext_value = 0;
                  gw_timeline_clear_ext_wait_locked(tl);
                  if (tl->gpu_only_value >= waits[wi].wait_value)
                     out[wi].flags |= HK_GPU_WAIT_CLASS_GPU_SUBMITTED;
               }
            }
         }
         simple_mtx_unlock(&gw->lock);
      }
      free(ext_ok_heap);
   }

   free(ext_heap);
}
