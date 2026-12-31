/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/simple_mtx.h"
#include "vk_sync.h"

#include "hk_sync.h"

struct hk_device;
struct hk_queue;

/* Binary semaphore waits on work of the same queue, ordered on the GPU.
 *
 * A binary semaphore wait is an input sync of the kernel submission, which
 * the kernel holds on the host until the fence signals: the GPU finishes the
 * producer, the interrupt signals the fence, a scheduler worker wakes and
 * only then passes the consumer to the firmware. Layers and workloads that
 * chain submissions on one queue through binary semaphores (for instance an
 * overlay drawing after the frame and waiting on the frame's semaphore) pay
 * that host round trip on every wait.
 *
 * When the semaphore was last signalled by a submission of this same queue,
 * the wait means "after all commands this queue had submitted then". With
 * exact prior ordinals (DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) that is a
 * prefix the kernel orders on the GPU (in firmware, for producers already
 * published). Such a wait is left out of the kernel's input syncs and becomes
 * a prior floor of every command of the waiting submission
 * (hk_sync_queue::wait_floor).
 *
 * The device remembers, per binary vk_sync, the queue and ordinals of the
 * submission that signalled it last. Every other way a payload can change or
 * leave the device forgets it: the sync type's init, signal, reset, move
 * (which carries it to the destination for non-shared payloads), imports, and
 * exports; the device's copy_sync_payloads; and empty submissions, whose
 * signals also cover their waits. Every binary wait, on any queue, consumes
 * it. Destroying a semaphore or fence forgets its payloads
 * (hk_DestroySemaphore, hk_DestroyFence); the sync type's finish stays the
 * original one, because vk_sync_type_is_drm_syncobj() compares it. Shared
 * payloads (opaque FD export or import: VK_SYNC_IS_SHARED) can change
 * elsewhere and never take this path.
 *
 * Timeline semaphore waits on work of the same queue take the same path.
 * vkd3d-proton backs every D3D12 fence with a timeline semaphore, so a
 * queue waiting on a fence it signalled itself pays the host round trip of
 * a kernel input sync on every such wait. A timeline wait for value v is
 * satisfied once the payload reaches v, and a valid payload only grows: a
 * signal operation must set a value above the current one. So once a
 * submission S that signals a value w >= v completes, the payload is at
 * least w >= v, and a wait ordered after all of S's commands is ordered
 * after the payload reaching v (or later, never earlier). When S was
 * submitted to this same queue, earlier than the waiting submission, that
 * order costs no deadlock: the kernel runs the queue's jobs in submission
 * order anyway, so S never waits for the waiter.
 *
 * The device keeps an entry per timeline vk_sync from its init, holding the
 * last HK_GPU_WAIT_TIMELINE_RECORDS signals of HK submissions with their
 * queue generation and ordinals. A wait for v takes the record with the
 * smallest value >= v in the queue's current generation. Being strict, a
 * timeline is lowered only while every signal since its init came from
 * submissions of one queue whose ordinals cover them, in increasing value
 * order. Anything else marks it foreign until it is destroyed: a host
 * signal, a signal from another queue or from a submission whose ordinals do
 * not cover it, a value at or below an earlier one, a failed submission, a
 * reset, a move, a payload copy, an import, an export, the destruction of
 * its queue, and a signal whose reservation (hk_gpu_waits_begin_submit())
 * was evicted before its submission ended. A timeline whose entry the table
 * evicted, or that was initialized while the tracker was off, has no entry
 * and is never lowered.
 * Waits never consume a timeline record. CPU waits are unchanged.
 */

/* Host query copies a semaphore payload depends on.
 *
 * The kernel signals private semaphores when the GPU work of a submission
 * completes, which can be before a queue's host worker has run the query
 * copies stripped from it (hk_host_qcopy_worker). Work ordered after such a
 * semaphore must still observe those copies. Which copies these are is a
 * vector clock: per queue with a host worker, the last of its copy jobs
 * (hk_host_qcopy_worker::op_seq) that happens-before. A queue adds the clocks
 * of the payloads it waits on to its own, and stamps its clock, with its own
 * last job added, on every payload it signals.
 *
 * A single device-wide sequence number cannot express this. Jobs of different
 * queues are unordered, so "every job up to N" also names jobs that the
 * waiting queue has no dependency on, and those may in turn depend on what
 * the waiting queue is about to submit.
 */
#define HK_QCOPY_CLOCK_QUEUES 32

struct hk_qcopy_clock {
   uint64_t seq[HK_QCOPY_CLOCK_QUEUES];
};

/* The copies one signal of sync depends on. The signal satisfies the waits
 * for values above after, the highest value signalled before it. The payload
 * of a timeline reaches a value only after every lower point, so a wait takes
 * the clocks of all the signals whose after it exceeds. A binary payload has
 * at most one, and value and after are unused. */
struct hk_qcopy_sync_clock {
   const struct vk_sync *sync;
   uint64_t value;
   uint64_t after;
   struct hk_qcopy_clock clock;
};

#define HK_GPU_WAIT_TAGS 32
#define HK_SYNC_DONE_TAGS 32
#define HK_SYNC_DONE_HIST 8
#define HK_GPU_WAIT_TIMELINES 128
#define HK_GPU_WAIT_TIMELINE_RECORDS 4
#define HK_COVER_MAX_WAIT_QUEUES 8

/* Which signals of a submission its ordinals cover, for
 * hk_gpu_waits_end_submit(). A submission without control streams covers
 * its timeline signals while exact prior tracking is active on the primary
 * queue; any waits it transferred remain enforced by empty_wait_point until
 * observed complete. */
#define HK_GPU_WAITS_ORDERED_BINARY   (1u << 0)
#define HK_GPU_WAITS_ORDERED_TIMELINE (1u << 1)
#define HK_GPU_WAITS_ORDERED_ALL \
   (HK_GPU_WAITS_ORDERED_BINARY | HK_GPU_WAITS_ORDERED_TIMELINE)
/* Signals of a submission whose causal wait cone contains no unsignalled host
 * or external waits and no event waits (vkCmdWaitEvents). Valid across
 * multiple queues of this device; used by host timestamp-reset elision to
 * distinguish device-internal GPU waits from host-signalled/external waits. */
#define HK_GPU_WAITS_PURE_GPU_INTERNAL (1u << 2)

struct hk_gpu_wait_tag {
   const struct vk_sync *sync;
   const struct hk_queue *queue;
   uint64_t generation;
   uint64_t point;
   uint64_t submitted[HK_SYNC_NUM_SQ];
};

/* One signal of a timeline by a submission of hk_gpu_wait_timeline::queue:
 * the payload is at least value once every command up to these ordinals of
 * that queue's generation has completed. */
struct hk_gpu_wait_record {
   uint64_t value;
   uint64_t generation;
   uint64_t point;
   uint64_t submitted[HK_SYNC_NUM_SQ];
};

struct hk_sync_done_entry {
   /* Every value in this interval was signalled at consecutive queue points. */
   uint64_t first_value;
   uint64_t last_value;
   uint64_t last_point;
};

/* Wait-only syncobj provenance for a submission whose causal wait cone
 * contains only device-internal GPU waits plus materialized external wait(s)
 * already transferred onto queue's wait-only syncobj (empty_wait_syncobj if
 * is_empty, else ext_wait_syncobj) at point. Once that syncobj reaches point,
 * every external write ordered before the submission has happened, without
 * waiting for in-flight GPU work on the signalled timeline to retire. */
struct hk_gpu_wait_ext_source {
   const struct hk_queue *queue;
   uint64_t point;
   bool is_empty;
};

/* Cross-queue completion points proven to happen-before a submission via its
 * semaphore waits (per producer queue, separated by stage-mask scope). */
struct hk_cover_wait_point {
   const struct hk_queue *queue;
   uint64_t draw_point;
   uint64_t copy_point;
};

struct hk_cover_wait_points {
   uint8_t count;
   struct hk_cover_wait_point entries[HK_COVER_MAX_WAIT_QUEUES];
};

struct hk_gpu_wait_timeline {
   const struct vk_sync *sync;
   /* The only queue that has signalled the payload, NULL before the first
    * signal and once foreign. */
   const struct hk_queue *queue;
   /* The initial value, then the highest value signalled. */
   uint64_t last_value;
   /* Table replacement: the tracker clock at the last use. */
   uint64_t lru;
   /* Never lowered again until destroyed (or initialized anew). */
   bool foreign;
   /* Completion-tracking provenance (independent of ordinal lowering, which
    * can disqualify a single-queue timeline when a submission's ordinals do
    * not cover it). done_queue is the only queue that has signalled the
    * payload while completion provenance remained intact; done_last_value
    * starts at initial_value and advances on every valid monotonic GPU
    * signal. done_foreign is set on real completion-provenance loss (host
    * signal, invalidation/forget, second queue, queue teardown, non-monotonic
    * value, or decreasing queue point). */
   const struct hk_queue *done_queue;
   uint64_t done_last_value;
   bool done_foreign;
   /* Per-timeline monotonic (value -> cumulative queue point) history kept in
    * the LRU timeline table so binary semaphore churn in done_tags[] cannot
    * disable cross-queue ordering proofs for active single-producer timelines. */
   uint8_t done_hist_next;
   uint8_t done_hist_count;
   struct hk_sync_done_entry done_hist[HK_GPU_WAIT_TIMELINE_RECORDS];
   /* Device-internal GPU signal provenance (valid across multiple queues of
    * this device). gpu_only_perm_tainted is set permanently on shared/imported/
    * exported/moved/copied/reset/failed/evicted payloads. Transient external
    * waits on a GPU submission record gpu_only_ext_value, which clears once
    * either the timeline reaches that point on the host or (when
    * gpu_only_ext_queue != NULL) its wait-only syncobj reaches
    * gpu_only_ext_wait_point. Host vkSignalSemaphore resets gpu_only_value
    * without permanently tainting future GPU signals. */
   bool gpu_only_perm_tainted;
   uint64_t gpu_only_value;
   uint64_t gpu_only_ext_value;
   const struct hk_queue *gpu_only_ext_queue;
   uint64_t gpu_only_ext_wait_point;
   bool gpu_only_ext_is_empty;
   /* Highest GPU-submitted signal value ever begun on this timeline while
    * untainted (valid across queues of this device). */
   uint64_t gpu_max_value;
   /* Records in increasing value order, oldest first. */
   uint8_t count;
   struct hk_gpu_wait_record records[HK_GPU_WAIT_TIMELINE_RECORDS];
};

struct hk_sync_done_tag {
   const struct vk_sync *sync;
   struct hk_queue *queue;
   bool is_timeline;
   bool multi_queue;
   bool binary_gpu_only;
   const struct hk_queue *binary_ext_queue;
   uint64_t binary_ext_wait_point;
   bool binary_ext_is_empty;
   uint64_t binary_point;
   uint64_t seq;
   uint8_t hist_next;
   uint8_t hist_count;
   struct hk_sync_done_entry hist[HK_SYNC_DONE_HIST];
};

/* A signal of a submission between hk_gpu_waits_begin_submit() and
 * hk_gpu_waits_end_submit(). Records and observers ignore it. */
struct hk_gpu_wait_reservation {
   /* Holds the payload now: the signal, or the temporary it moved to. NULL
    * when the slot is free. Only ever compared, never dereferenced. */
   const struct vk_sync *sync;
   /* The submission's signal, which end looks the reservation up by. */
   const struct vk_sync *signal;
   uint64_t token;
   /* The signal's type and flags at begin, while the submission still
    * holds it: end must not read the vk_sync, which the application can
    * destroy once the payload is installed. */
   bool wrapped;
   enum vk_sync_flags flags;
};

#define HK_GPU_WAIT_RESERVATIONS 64

struct hk_gpu_waits {
   bool enabled;
   bool done_enabled;
   simple_mtx_t lock;
   unsigned next;
   unsigned done_next;
   unsigned reserve_next;
   uint64_t reserve_token;
   uint64_t done_seq;
   const struct hk_queue *done_timeline_queue;
   bool done_timeline_multi_queue_seen;
   bool done_timeline_evicted;
   bool done_timeline_disabled;
   struct hk_gpu_wait_tag tags[HK_GPU_WAIT_TAGS];
   struct hk_sync_done_tag done_tags[HK_SYNC_DONE_TAGS];
   uint64_t timeline_clock;
   struct hk_gpu_wait_timeline timelines[HK_GPU_WAIT_TIMELINES];
   struct hk_gpu_wait_reservation reserved[HK_GPU_WAIT_RESERVATIONS];
   /* Payloads that depend on host query copies still in flight. An entry whose
    * copies have finished changes nothing, so stale ones are harmless and are
    * only removed to make room. */
   struct {
      struct hk_qcopy_sync_clock *entries;
      uint32_t count;
      uint32_t capacity;
      /* Atomic mirror of (count + has_lost) so hot submit paths skip gw->lock
       * when no stamped payloads are tracked. */
      uint32_t active;
      /* Clocks no entry could be allocated for: every wait takes them. */
      bool has_lost;
      struct hk_qcopy_clock lost;
   } qcopy;
};

/* Wrap a drm_syncobj sync type's payload-changing operations. The finish
 * operation stays vk_drm_syncobj_finish, so vk_sync_type_is_drm_syncobj()
 * still holds. base keeps the original operations. */
void hk_gpu_waits_wrap_type(struct vk_sync_type *type,
                            const struct vk_sync_type *base);
bool hk_gpu_waits_type_is_wrapped(const struct vk_sync_type *type);

void hk_gpu_waits_init(struct hk_device *dev);
void hk_gpu_waits_finish(struct hk_device *dev);

/* The device's copy_sync_payloads: forgets the signals, consumes waits, then
 * copies. */
VkResult hk_gpu_waits_copy_sync_payloads(struct vk_device *vk,
                                         uint32_t wait_count,
                                         const struct vk_sync_wait *waits,
                                         uint32_t signal_count,
                                         const struct vk_sync_signal *signals);

void hk_gpu_waits_forget_signals(struct hk_device *dev, uint32_t signal_count,
                                 const struct vk_sync_signal *signals);

/* Binary waits consume their records, whatever queue signalled them. */
void hk_gpu_waits_forget_waits(struct hk_device *dev, uint32_t wait_count,
                               const struct vk_sync_wait *waits);

/* A semaphore or fence is destroyed: forget its payloads, and drop the
 * entries of its timelines. */
void hk_gpu_waits_forget_destroyed(struct hk_device *dev,
                                   struct vk_sync *permanent,
                                   struct vk_sync *temporary);

/* A wait of a submission to queue. Binary: consume the records; no input
 * sync is needed when the producer's completion has been observed, or when
 * the waiting queue can express the dependency by raising floor to its own
 * ordinals. Timeline: if a record of queue's current generation has a value
 * >= wait_value, raise floor to the ordinals of the smallest such and return
 * true; nothing is consumed. Pass NULL for queue and floor when only the
 * completion proof is usable. */
bool hk_gpu_waits_take(struct hk_device *dev, const struct hk_queue *queue,
                       const struct vk_sync *sync, uint64_t wait_value,
                       uint64_t floor[HK_SYNC_NUM_SQ]);

/* Batched form of hk_gpu_waits_take() across a submission's wait array under
 * a single tracker lock acquisition. Non-NULL skip[i] == true entries are
 * skipped (taken_out[i] stays false). */
void hk_gpu_waits_take_batch(struct hk_device *dev,
                             const struct hk_queue *queue,
                             uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             const bool *skip,
                             uint64_t floor[HK_SYNC_NUM_SQ],
                             bool *taken_out);

/* Per-wait result for hk_gpu_waits_take_batch_detailed(): when taken is true
 * and floor[] is non-zero, the wait was lowered on queue to the producer's
 * ordinals (and optional queue timeline point, 0 if unknown); when taken is
 * true and floor[] is all zero, the wait was already observed complete. */
struct hk_gpu_wait_lowered {
   uint64_t floor[HK_SYNC_NUM_SQ];
   uint64_t point;
   bool taken;
};

void hk_gpu_waits_take_batch_detailed(struct hk_device *dev,
                                      const struct hk_queue *queue,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      const bool *skip,
                                      struct hk_gpu_wait_lowered *out);

/* Around a submission that installs signal payloads: begin drops the
 * records of its binary signals before the payloads can change and reserves
 * each signal; end publishes the new records once they are installed (or
 * forgets them on failure). Each takes the tracker lock briefly; the lock is
 * not held across the installation, so submissions to other queues and host
 * waits do not wait for the kernel. Until end, a wait that completes on a
 * new binary payload finds no record and credits nothing. Timeline records
 * are kept: a timeline reaches a value only after every earlier point, so a
 * wait credits only points it has passed. A zero queue_point records
 * timeline provenance only.
 *
 * Without the lock across the installation, ends can run out of payload
 * order (threaded submit: a later submission on another queue waits on the
 * new payload, signals the semaphore again and ends first), and the
 * application can destroy a signalled fence before end. So end publishes a
 * signal's records only while its reservation is current, and then reads
 * only what begin saved. Every other change of the payload drops the
 * reservation, like the records: init, signal, reset, imports, exports,
 * copies, destruction, a wait taking it, and a later begin of a binary
 * signal. A move carries it to the destination with the records. begin
 * returns the submission's token for end; 0 when nothing is tracked.
 *
 * The timeline entries (above) keep their value order: one queue's
 * submissions begin and end in submission order, and a signal from a second
 * queue makes the timeline foreign whichever submission ends first. */
uint64_t hk_gpu_waits_begin_submit(struct hk_device *dev,
                                   uint32_t signal_count,
                                   const struct vk_sync_signal *signals);
void hk_gpu_waits_forget_submit_signals(struct hk_device *dev,
                                       uint32_t signal_count,
                                       const struct vk_sync_signal *signals);
/* ordered: HK_GPU_WAITS_ORDERED_* for the signals queue's ordinals cover. */
void hk_gpu_waits_end_submit(struct hk_device *dev, struct hk_queue *queue,
                             uint64_t token, uint32_t signal_count,
                             const struct vk_sync_signal *signals,
                             VkResult result, unsigned ordered,
                             uint64_t queue_point);
void hk_gpu_waits_end_submit_ext(struct hk_device *dev, struct hk_queue *queue,
                                 uint64_t token, uint32_t signal_count,
                                 const struct vk_sync_signal *signals,
                                 VkResult result, unsigned ordered,
                                 uint64_t queue_point,
                                 struct hk_gpu_wait_ext_source ext);

/* Mark signals whose submission carried an unsignalled external/host wait or
 * event wait as tainted for device-internal GPU provenance before the kernel
 * installs their payloads. */
void hk_gpu_waits_taint_signals(struct hk_device *dev, uint32_t signal_count,
                                const struct vk_sync_signal *signals);
void hk_gpu_waits_taint_signals_ext(struct hk_device *dev,
                                    uint32_t signal_count,
                                    const struct vk_sync_signal *signals,
                                    struct hk_gpu_wait_ext_source ext);

/* Read-only lookup: if wait (sync, wait_value) is an ext-wait-backed GPU
 * signal whose only unresolved external wait(s) live on a queue wait-only
 * syncobj, return that syncobj handle and point so transitive ext-wait
 * tracking observes the external wait directly rather than GPU retirement. */
bool hk_gpu_waits_get_ext_wait_source(struct hk_device *dev,
                                      const struct vk_sync *sync,
                                      uint64_t wait_value,
                                      uint32_t *syncobj_out,
                                      uint64_t *point_out);

/* Read-only lookup (consumes nothing): extract per-producer-queue completion
 * points proven to happen-before this submission via private single-producer
 * timeline or binary semaphore waits, respecting each wait's stage_mask. */
void hk_gpu_waits_collect_ordered_points(struct hk_device *dev,
                                         uint32_t wait_count,
                                         const struct vk_sync_wait *waits,
                                         struct hk_cover_wait_points *out);

/* Read-only check (consumes nothing): returns true iff this wait is guaranteed
 * to be satisfied by an already-submitted device-internal GPU signal on this
 * device whose causal wait cone contained no unsignalled host/external/event
 * waits. Never returns true for host-signalled, shared, imported, exported, or
 * tainted sync objects. */
bool hk_gpu_waits_is_gpu_submitted(struct hk_device *dev,
                                   const struct vk_sync *sync,
                                   uint64_t wait_value);

/* Read-only check: if sync is an untainted private timeline tracked since init,
 * writes the highest GPU-submitted signal value ever begun on it to
 * *gpu_max_out and returns true. */
bool hk_gpu_waits_timeline_gpu_max(struct hk_device *dev,
                                   const struct vk_sync *sync,
                                   uint64_t *gpu_max_out);

enum hk_gpu_wait_classify_flag {
   HK_GPU_WAIT_CLASS_GPU_SUBMITTED = BITFIELD_BIT(0),
   HK_GPU_WAIT_CLASS_HAS_GPU_MAX   = BITFIELD_BIT(1),
};

struct hk_gpu_wait_class {
   uint8_t flags;
   uint64_t gpu_max;
};

/* Batched read-only classification equivalent to calling
 * hk_gpu_waits_is_gpu_submitted() and hk_gpu_waits_timeline_gpu_max() for
 * each wait under a single tracker lock hold (plus at most one batched
 * drmSyncobjQuery when a timeline carries an unsignalled external watermark). */
void hk_gpu_waits_classify_waits(struct hk_device *dev, uint32_t wait_count,
                                 const struct vk_sync_wait *waits,
                                 struct hk_gpu_wait_class *out);

/* Add the host query copies that the payloads of waits depend on to clock.
 * Consumes nothing. Returns true if any live dependency was added. Only needed
 * while VkBuffer copies are in flight: a signal is stamped after its copies are
 * counted and before its payload is installed. */
bool hk_gpu_waits_collect_qcopies(struct hk_device *dev, uint32_t wait_count,
                                  const struct vk_sync_wait *waits,
                                  struct hk_qcopy_clock *clock);

/* The payloads that signals are about to install depend on the host query
 * copies in clock (or none when clock is NULL, e.g. host-deferred signals).
 * Call before the kernel can install them. */
void hk_gpu_waits_stamp_qcopies(struct hk_device *dev, uint32_t signal_count,
                                const struct vk_sync_signal *signals,
                                const struct hk_qcopy_clock *clock);

/* A queue is being destroyed: drop every record referencing it. */
void hk_gpu_waits_clear_queue(struct hk_device *dev,
                              const struct hk_queue *queue);
