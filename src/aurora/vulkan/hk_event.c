/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_event.h"
#include "vulkan/vulkan_core.h"

#include "agx_bo.h"
#include "agx_device.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_frame_anatomy.h"
#include "hk_query_oq.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "util/bitscan.h"
#include "util/u_atomic.h"
#include "vk_common_entrypoints.h"

#include "libagx_shaders.h"

#include <xf86drm.h>

/* The status of an event, and the count of its resets. */
#define HK_EVENT_STATUS_SIZE sizeof(uint64_t)
#define HK_EVENT_SLOT_SIZE   (2 * HK_EVENT_STATUS_SIZE)

#define HK_EVENT_SLAB_SIZE  (16u * 1024u)
#define HK_EVENT_SLAB_SLOTS (HK_EVENT_SLAB_SIZE / HK_EVENT_SLOT_SIZE)
#define HK_EVENT_SLAB_WORDS (HK_EVENT_SLAB_SLOTS / 64u)

/* A vkCmdSetEvent2 or vkCmdResetEvent2 of a command buffer. */
struct hk_event_cmd {
   struct hk_event *event;
   /* What it writes: 0 for a reset, HK_EVENT_STAMP for a timestamp. */
   uint32_t value;
   /* What the first scope of a set holds: a render of the command buffer
    * itself, or one submitted earlier. If neither, it is compute work, which
    * can still have been made to wait for a render by an earlier command
    * buffer. */
   bool render, earlier;
   /* A render writes the status when it retires, after its maintenance. */
   bool retired;
   /* The waits for the host ahead of it in the command buffer. */
   uint32_t host_waits;
};

/* The same in a submission. */
struct hk_event_op {
   struct hk_queue *queue;
   /* The points of the queue timeline that complete the submission, and the
    * renders ahead of a set, 0 if there are none or the host cannot wait for
    * them (hk_event_note_submit()). */
   uint64_t point, render;
   /* The waits for the host ahead of it on the queue. */
   struct hk_host_waits host_waits;
   uint32_t value;
   bool retired;
   /* Another queue could wait for the host at the submission. So what is ahead
    * of the operation there may run behind it. */
   bool ahead;
   /* vkResetEvent may have come after the operation before this one ran. */
   bool cut;
   /* The submission had completed before the host last read the status. */
   bool done;
   /* A reset that has run, or a set that a later reset of the queue undid. */
   bool over;
   /* A reset of another queue has run, maybe behind the operation. */
   bool raced;
};

struct hk_event_slab {
   struct list_head link;
   struct agx_bo *bo;
   uint64_t *map;
   uint32_t ts_handle;
   uint32_t used_count;
   uint64_t used[HK_EVENT_SLAB_WORDS];
};

void
hk_events_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->events.lock, mtx_plain);
   list_inithead(&dev->events.slabs);
   dev->events.ready = true;
}

void
hk_events_finish(struct hk_device *dev)
{
   if (!dev->events.ready)
      return;

   list_for_each_entry_safe(struct hk_event_slab, slab, &dev->events.slabs,
                            link) {
      list_del(&slab->link);
      if (slab->ts_handle) {
         hk_query_stamps_unbind(dev, slab->ts_handle);
         hk_frame_anatomy_unbind_pool(dev, slab->ts_handle);
         dev->dev.ops.bo_unbind_object(&dev->dev, slab->ts_handle);
      }
      agx_bo_unreference(&dev->dev, slab->bo);
      free(slab);
   }

   simple_mtx_destroy(&dev->events.lock);
   dev->events.ready = false;
}

static struct hk_event_slab *
hk_event_slab_create(struct hk_device *dev)
{
   struct hk_event_slab *slab = calloc(1, sizeof(*slab));
   if (!slab)
      return NULL;

   /* Status words ride on retirement timestamps only where the kernel lets a
    * compute command skip host timestamp publication (hk_sync_stamp_event());
    * elsewhere a timestamp binding would only add HK_SYNC_STAMP ordering and
    * query access to every event write. */
   const bool want_stamp =
      hk_oq_render_stamps_supported(&dev->dev) &&
      (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS);
   enum agx_bo_flags flags = AGX_BO_WRITEBACK;
   if (want_stamp)
      flags |= AGX_BO_SHARED;

   slab->bo =
      agx_bo_create(&dev->dev, HK_EVENT_SLAB_SIZE, 0, flags, "Event slab");
   slab->map = slab->bo ? agx_bo_map(slab->bo) : NULL;
   if (!slab->map) {
      agx_bo_unreference(&dev->dev, slab->bo);
      free(slab);
      return NULL;
   }

   memset(slab->map, 0, HK_EVENT_SLAB_SIZE);

   if (want_stamp) {
      if (agx_bind_timestamps(&dev->dev, slab->bo, &slab->ts_handle) == 0) {
         hk_frame_anatomy_bind_pool(dev, slab->ts_handle, slab->map,
                                    slab->bo->size);
      } else {
         slab->ts_handle = 0;
      }
   }

   list_addtail(&slab->link, &dev->events.slabs);
   return slab;
}

static bool
hk_event_alloc_slot(struct hk_device *dev, struct hk_event_slab **slab_out,
                    uint32_t *slot_out)
{
   simple_mtx_lock(&dev->events.lock);
   struct hk_event_slab *chosen = NULL;
   list_for_each_entry(struct hk_event_slab, slab, &dev->events.slabs, link) {
      if (slab->used_count < HK_EVENT_SLAB_SLOTS) {
         chosen = slab;
         break;
      }
   }
   if (!chosen) {
      chosen = hk_event_slab_create(dev);
      if (!chosen) {
         simple_mtx_unlock(&dev->events.lock);
         return false;
      }
   }

   for (unsigned w = 0; w < HK_EVENT_SLAB_WORDS; ++w) {
      const uint64_t avail = ~chosen->used[w];
      if (!avail)
         continue;
      const unsigned bit = ffsll(avail) - 1;
      chosen->used[w] |= BITFIELD64_BIT(bit);
      chosen->used_count++;
      *slab_out = chosen;
      *slot_out = w * 64u + bit;
      simple_mtx_unlock(&dev->events.lock);
      return true;
   }

   UNREACHABLE("slab reported free slot but bitmap was full");
}

static void
hk_event_free_slot(struct hk_device *dev, struct hk_event_slab *slab,
                   uint32_t slot)
{
   simple_mtx_lock(&dev->events.lock);
   const unsigned w = slot / 64u;
   const unsigned bit = slot % 64u;
   assert(slab->used[w] & BITFIELD64_BIT(bit));
   slab->used[w] &= ~BITFIELD64_BIT(bit);
   slab->used_count--;
   simple_mtx_unlock(&dev->events.lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateEvent(VkDevice device, const VkEventCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_event *event;

   event = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*event),
                            VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (!hk_event_alloc_slot(dev, &event->slab, &event->slot)) {
      vk_object_free(&dev->vk, pAllocator, event);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   event->bo = event->slab->bo;
   event->ts_handle = event->slab->ts_handle;
   event->ts_offset_B = event->slot * HK_EVENT_SLOT_SIZE;
   event->addr = event->bo->va->addr + event->ts_offset_B;
   event->status = &event->slab->map[event->ts_offset_B / sizeof(uint64_t)];

   p_atomic_set(&event->status[0], 0);
   p_atomic_set(&event->status[1], 0);

   event->last_value = HK_EVENT_SET;
   simple_mtx_init(&event->lock, mtx_plain);
   util_dynarray_init(&event->ops, NULL);

   *pEvent = hk_event_to_handle(event);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyEvent(VkDevice device, VkEvent _event,
                const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_event, event, _event);

   if (!event)
      return;

   if (event->slab)
      hk_event_free_slot(dev, event->slab, event->slot);
   util_dynarray_fini(&event->ops);
   simple_mtx_destroy(&event->lock);
   vk_object_free(&dev->vk, pAllocator, event);
}

static bool
hk_cmd_has_render(const struct hk_cmd_buffer *cmd)
{
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         return true;
   }
   return false;
}

static bool
hk_event_reached(const struct hk_queue *queue, uint64_t point)
{
   return point <= p_atomic_read(&queue->drm.signalled_value);
}

/* The status, and how many resets the GPU has run to get there. A reset counts
 * itself after it cleared the status and before the queue sets the event again
 * (hk_event_count_reset()). So with the same count before and after, a status
 * that says the event is set is from after the last reset that counts, and from
 * before the next one. If the status is clear, that one may have run, too. */
static uint64_t
hk_event_read(const struct hk_event *event, uint32_t *resets)
{
   const uint32_t *const count = (const uint32_t *)&event->status[1];
   uint32_t after = p_atomic_read(count);
   uint64_t word;
   do {
      *resets = after;
      word = p_atomic_read(event->status);
      after = p_atomic_read(count);
   } while (after != *resets);
   return word;
}

/*
 * Whether the host may take the event as set once `set` wrote the status.
 *
 * What the shaders of a render write reaches memory with its end-of-render
 * cache maintenance. The firmware starts a compute command that waits for the
 * render once its fragment work is done, which can be before that
 * maintenance, and the flush in front of the status store does not write back
 * the caches of the fragment stage: on the M5 Max, the CPU saw such an event
 * set and then read old data in every round, for about 0.27 ms (#3631). The
 * kernel signals a submission only after the maintenance of all its renders.
 * Waits on the GPU go by the status alone.
 *
 * A set of an event that is set has no effect. So of the sets back to the
 * latest reset that ran the first counts, and the others say that it ran: a
 * queue runs them in order, a store after the timestamps of earlier renders
 * (hk_event_write()). A set of another queue can come earlier here and still
 * not have run. Where a reset may have come between two sets, by vkResetEvent
 * (cut) or by another queue, either can be the one that counts. If none did,
 * the event also stays set if one of them has completed.
 */
static bool
hk_event_set_is_final(const struct hk_event *event,
                      const struct hk_event_op *set)
{
   const struct hk_event_op *first = event->ops.data;
   bool final = false, cut = false;
   for (const struct hk_event_op *op = set;; --op) {
      bool reset = op->cut || op->raced;
      if (op->value && !op->over) {
         if (!cut && hk_event_reached(op->queue, op->point))
            return true;
         if (op->queue == set->queue)
            final = op->retired || hk_event_reached(op->queue, op->render);
      } else if (!op->value) {
         if (op->over || (event->unknown && op->queue == set->queue))
            return final;
         reset |= event->unknown;
      }
      if (reset && !final)
         return false;
      cut |= reset;
      if (op == first)
         return final;
   }
}

/* Look how far a queue has come. The points are noted just before the submit
 * ioctl, so the kernel may not have the latest yet. */
static bool
hk_event_query_queue(struct hk_device *dev, struct hk_queue *queue)
{
   uint64_t point = 0;
   const int ret = drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &point, 1);
   if (ret) {
      vk_device_set_lost(&dev->vk, "event submission query: %d", ret);
      return false;
   }
   hk_queue_note_signalled(queue, point);
   return true;
}

/* The same for those with operations of the event in flight, with its lock
 * held. */
static void
hk_event_query_queues(struct hk_device *dev, const struct hk_event *event)
{
   const struct hk_queue *asked = NULL;
   util_dynarray_foreach(&event->ops, const struct hk_event_op, op) {
      struct hk_queue *queue = op->queue;
      if (queue == asked || hk_event_reached(queue, op->point))
         continue;
      asked = queue;
      if (!hk_event_query_queue(dev, queue))
         return;
   }
}

/* Ask again if a wait for the host may be over by now: once it is, the set
 * behind it is not held back any more. */
static void
hk_event_query_host_waits(struct hk_device *dev, const struct hk_event *event)
{
   util_dynarray_foreach(&event->ops, const struct hk_event_op, op) {
      if (!hk_event_reached(op->queue, op->host_waits.point)) {
         hk_event_query_queues(dev, event);
         return;
      }
   }
}

/* Whether the GPU may still wait for the host ahead of `op` once `set`, which
 * was submitted earlier, has run. What is ahead of both on a queue is over. */
static bool
hk_event_may_wait_for_host(const struct hk_event_op *op,
                           const struct hk_event_op *set)
{
   if (op->queue == set->queue && op->host_waits.count == set->host_waits.count)
      return false;
   return !hk_event_reached(op->queue, op->host_waits.point);
}

/* The latest set to complete, NULL if there is none or if a reset may have come
 * after it, also one of another queue (raced). With one, the event is set,
 * whichever queue wrote the status. */
static const struct hk_event_op *
hk_event_find_completed_set(const struct hk_event *event)
{
   const struct hk_event_op *set = NULL;
   util_dynarray_foreach(&event->ops, const struct hk_event_op, op) {
      if (!op->value && !op->over && event->unknown)
         return NULL;
      if (op->cut || (!op->value && op->over))
         set = NULL;
      if (op->value && !op->over && !op->raced && op->done)
         set = op;
   }
   return event->cut ? NULL : set;
}

/* Whether the set can have run: not if it is behind a reset of its queue that
 * has not. */
static bool
hk_event_can_have_run(const struct hk_event *event,
                      const struct hk_event_op *set)
{
   const struct hk_event_op *const first = event->ops.data;
   unsigned resets = 0;
   for (const struct hk_event_op *op = set; op != first && !op->over; --op)
      resets += op[-1].queue == set->queue && !op[-1].value && !op[-1].over;
   return !set->over && resets <= event->unknown;
}

/*
 * Whether the event is set for the host once the GPU has written `value`, and
 * the set that is known to have run, if any. No set in flight has to write it
 * (found): then the one that did is over.
 *
 * Several can write it: a command buffer can be in flight more than once, and
 * timestamps do not tell their sets apart. The count of the resets leaves the
 * sets up to the next reset. On one queue the first of them has run, and any of
 * the others may have. So the event must be final after each of them. One that
 * may still wait for the host does not count: the host may answer only once it
 * has seen the first (hk_event_note_submit()).
 *
 * On several queues any of the sets can have run alone, so the first says
 * nothing about the others unless it completed. The set that did run is even
 * gone from the list if the host has seen it (same), and only then a reset of
 * another queue counted itself. So if all that hold the event back may still
 * wait for the host, the status alone has to do: the host may answer only once
 * it has seen that set.
 */
static bool
hk_event_is_set_by(const struct hk_event *event, uint32_t value, bool same,
                   bool *found, const struct hk_event_op **by)
{
   const struct hk_event_op *first = NULL;
   bool final = true, waits = true, queues = same;
   util_dynarray_foreach(&event->ops, const struct hk_event_op, op) {
      if (op->value != value || !hk_event_can_have_run(event, op))
         continue;
      if (!hk_event_set_is_final(event, op)) {
         final &= first && hk_event_may_wait_for_host(op, first);
         waits &= !hk_event_reached(op->queue, op->host_waits.point);
      }
      if (!first)
         first = op;
      queues |= op->queue != first->queue;
   }

   *found = first;
   if (!first)
      return true;
   if (final && (!queues || hk_event_reached(first->queue, first->point)))
      *by = first;
   return final || (queues && waits);
}

/* The reset has run, and so has all that its queue ran before. */
static void
hk_event_note_reset_ran(struct hk_event *event, struct hk_event_op *reset)
{
   util_dynarray_foreach(&event->ops, struct hk_event_op, op) {
      if (op->queue != reset->queue)
         op->raced |= op < reset || op->ahead;
      else if (op <= reset)
         op->over = true;
   }
}

/* Find the resets in flight that have run, of which the host knows the number:
 * the first ones if a single queue has any, or all of them. */
static void
hk_event_find_resets(struct hk_event *event)
{
   const struct hk_queue *queue = NULL;
   unsigned count = 0;
   bool queues = false;
   util_dynarray_foreach(&event->ops, const struct hk_event_op, op) {
      if (op->value || op->over)
         continue;
      queues |= queue && op->queue != queue;
      queue = op->queue;
      count++;
   }

   event->unknown = MIN2(event->unknown, count);
   if (queues && event->unknown < count)
      return;
   util_dynarray_foreach(&event->ops, struct hk_event_op, op) {
      if (!event->unknown)
         return;
      if (!op->value && !op->over) {
         hk_event_note_reset_ran(event, op);
         event->unknown--;
      }
   }
}

/* Bring what the host knows of the event up to its status, with the lock held.
 * Returns whether the event is set for the host. */
static bool
hk_event_update(struct hk_device *dev, struct hk_event *event)
{
   struct hk_event_op *ops = event->ops.data;
   const unsigned count =
      util_dynarray_num_elements(&event->ops, struct hk_event_op);

   /* What completed before the status is read shows in it. */
   unsigned past = 0, completed_resets = 0;
   for (unsigned i = 0; i < count; ++i) {
      ops[i].done = hk_event_reached(ops[i].queue, ops[i].point);
      if (ops[i].done && past == i)
         past++;
      if (ops[i].done && !ops[i].value && !ops[i].over) {
         hk_event_note_reset_ran(event, &ops[i]);
         completed_resets++;
      }
   }

   uint32_t resets;
   const uint64_t word = hk_event_read(event, &resets);
   const uint32_t more = resets - event->resets;
   const bool same = event->set && word == event->word;
   if (more) {
      /* If the host knew of the one reset, it may have set the event since. */
      event->set &= event->cleared && more == 1;
      event->cleared = false;
      event->resets = resets;
      event->unknown += more;
   }
   event->unknown -= MIN2(event->unknown, completed_resets);
   hk_event_find_resets(event);

   /* If the event was set since the last reset that counts, the next one has
    * cleared it and is about to count itself. Only the count tells which one
    * that is. */
   if (!word)
      event->cleared |= event->set || hk_event_find_completed_set(event);

   /* The latest operation known to have run. */
   const struct hk_event_op *by = NULL;
   bool set = word != 0;

   /* An event that was set stays set until the next reset. */
   if (word > HK_EVENT_SET && !event->set)
      by = hk_event_find_completed_set(event);
   if (word > HK_EVENT_SET && !event->set && !by) {
      hk_event_query_host_waits(dev, event);

      /* A store writes its value to the low half of the status, on G17P and M5
       * to both (hk_event_write()). Anything else is a timestamp, and no two of
       * them are the same: if the host has seen the event set by this one, it
       * still is, and the reset that counted itself since had cleared the event
       * before. */
      const uint32_t lo = word, hi = word >> 32;
      uint32_t value = lo;
      bool found = false;
      if (!hi || hi == lo)
         set = hk_event_is_set_by(event, value, same, &found, &by);
      if (!found && !same) {
         value = HK_EVENT_STAMP;
         set = hk_event_is_set_by(event, value, same, &found, &by);
      }

      /* If a set that is past may have written what a later one writes, too, it
       * stays: without it, the later one would be the first and count as run. */
      if (!by && past && ops[past - 1].value == value && !ops[past - 1].over)
         past--;
   }

   /* Keep what may still come: not what is past, not what the queue ran up to
    * the set that was found, and not what a reset undid. A reset that ran stays
    * while it says something about the sets ahead of it. An event that is set
    * was set after any reset that ran, and one that is reset was reset after
    * the sets that completed. */
   const struct hk_queue *ran = by ? by->queue : NULL;
   const unsigned end = by ? by - ops + 1 : 0;
   unsigned kept = 0;
   bool cut = false;
   for (unsigned i = past; i < count; ++i) {
      const struct hk_event_op op = ops[i];
      const bool has_run = i < end && op.queue == ran;
      cut |= op.cut;
      if (has_run && !op.value && !op.over && event->unknown)
         event->unknown--;
      if (has_run || (op.value ? op.over || (!word && op.done)
                               : op.over && (set || !kept)))
         continue;
      ops[kept] = op;
      ops[kept].cut = cut && !set;
      ops[kept++].raced = op.raced && !set;
      cut = false;
   }
   event->ops.size = kept * sizeof(*ops);
   event->set = set;
   event->word = word;
   event->cut = (event->cut || cut) && !set;
   return set;
}

/* The same, asking the kernel how far the queues are if that can matter. */
static bool
hk_event_look(struct hk_device *dev, struct hk_event *event)
{
   if (hk_event_update(dev, event))
      return true;
   if (!p_atomic_read(event->status))
      return false;
   hk_event_query_queues(dev, event);
   return hk_event_update(dev, event);
}

static bool
hk_event_wait_polls(const struct hk_device *dev)
{
   return hk_chip_event_wait_polls(dev->dev.chip);
}

/* Whether a submission to another queue that waits for the host is in flight.
 * Semaphores can make this queue wait for it. */
static bool
hk_event_other_queue_waits(struct hk_device *dev, const struct hk_queue *queue)
{
   vk_foreach_queue(iter, &dev->vk) {
      struct hk_queue *other = container_of(iter, struct hk_queue, vk);
      if (vk_queue_is_emulated(iter) || other == queue)
         continue;
      const uint64_t point = p_atomic_read(&other->host_waits.point);
      if (!hk_event_reached(other, point) && hk_event_query_queue(dev, other) &&
          !hk_event_reached(other, point))
         return true;
   }
   return false;
}

void
hk_event_note_submit(struct hk_device *dev, struct hk_queue *queue,
                     struct vk_command_buffer *const *cmds, unsigned count,
                     uint64_t point)
{
   /* The latest point with a render ahead of the command buffer, and the
    * latest with one that compute work waits for. A queue without exact priors
    * does not keep what earlier submissions made it wait for, so there it may
    * be any. */
   const unsigned compute = util_logbase2(HK_SYNC_COMPUTE);
   uint64_t earlier = queue->drm.last_sq_point[HK_SYNC_VDM];
   uint64_t waited = queue->drm.wait_floor_render_point;
   bool chained = !queue->sync.exact_prior ||
                  queue->sync.tail[compute][HK_SYNC_VDM];

   /* The waits for the host ahead of the command buffer, and the count after
    * the last. */
   struct hk_host_waits waits = queue->host_waits;
   const bool ahead =
      hk_event_wait_polls(dev) && hk_event_other_queue_waits(dev, queue);
   if (ahead)
      waits = (struct hk_host_waits){waits.count + 1, point};
   uint64_t last_wait = waits.count;
   for (unsigned i = 0; i < count; ++i)
      last_wait += container_of(cmds[i], struct hk_cmd_buffer, vk)->host_waits;

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_cmd_buffer *cmd =
         container_of(cmds[i], struct hk_cmd_buffer, vk);
      util_dynarray_foreach(&cmd->event_cmds, const struct hk_event_cmd, ec) {
         struct hk_event *event = ec->event;
         struct hk_event_op op = {
            .queue = queue,
            .point = point,
            .host_waits = waits,
            .value = ec->value,
            .retired = ec->retired,
            .ahead = ahead,
         };
         if (ec->host_waits) {
            op.host_waits.count += ec->host_waits;
            op.host_waits.point = point;
         }
         if (ec->value) {
            op.render = ec->render                ? point
                        : ec->earlier || chained ? earlier
                                                 : waited;
            /* The submission may only complete once the host has seen this
             * event and set another. So the status alone has to do. */
            if (op.render == point && op.host_waits.count < last_wait)
               op.render = 0;
         }

         /* A set of this command buffer that completed writes what it is about
          * to write again: see to its status before that. */
         simple_mtx_lock(&event->lock);
         hk_event_look(dev, event);
         op.cut = event->cut;
         event->cut = false;
         util_dynarray_append(&event->ops, op);
         simple_mtx_unlock(&event->lock);
      }
      const struct hk_sync_dep *req = &cmd->sync.req[compute][HK_SYNC_VDM];
      chained |= req->cut || req->prior;
      if (earlier != point && hk_cmd_has_render(cmd))
         earlier = point;
      if (cmd->host_waits) {
         waits.count += cmd->host_waits;
         waits.point = point;
      }
   }
   hk_queue_set_host_waits(queue, waits);
}

void
hk_event_forget_submit(struct hk_queue *queue,
                       struct vk_command_buffer *const *cmds, unsigned count,
                       uint64_t point)
{
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_cmd_buffer *cmd =
         container_of(cmds[i], struct hk_cmd_buffer, vk);
      util_dynarray_foreach(&cmd->event_cmds, const struct hk_event_cmd, ec) {
         struct hk_event *event = ec->event;
         simple_mtx_lock(&event->lock);
         struct hk_event_op *ops = event->ops.data;
         const unsigned nr_ops =
            util_dynarray_num_elements(&event->ops, struct hk_event_op);
         unsigned kept = 0;
         bool cut = false;
         for (unsigned j = 0; j < nr_ops; ++j) {
            cut |= ops[j].cut;
            if (ops[j].queue == queue && ops[j].point == point)
               continue;
            ops[kept] = ops[j];
            ops[kept++].cut = cut;
            cut = false;
         }
         event->ops.size = kept * sizeof(*ops);
         event->cut |= cut;
         simple_mtx_unlock(&event->lock);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetEventStatus(VkDevice device, VkEvent _event)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_event, event, _event);

   simple_mtx_lock(&event->lock);
   const bool set = hk_event_look(dev, event);
   simple_mtx_unlock(&event->lock);

   /* A submission failed by GPU recovery never writes the event; without
    * this, a host polling for VK_EVENT_SET spins forever. */
   VkResult status = vk_device_check_status(&dev->vk);
   if (status != VK_SUCCESS)
      return status;
   return set ? VK_EVENT_SET : VK_EVENT_RESET;
}

/* The host sets or resets the event. After a reset, what is in flight may
 * have written the status already, so none of it says anything about the
 * rest. Resets that are past must not count against a set by the host. */
static void
hk_event_host_write(struct hk_device *dev, struct hk_event *event, bool set)
{
   simple_mtx_lock(&event->lock);
   hk_event_query_queues(dev, event);
   hk_event_update(dev, event);
   p_atomic_set(event->status, set ? HK_EVENT_SET : 0);
   util_dynarray_foreach(&event->ops, struct hk_event_op, op)
      op->cut = !set;
   event->set = set;
   event->cut = !set;
   simple_mtx_unlock(&event->lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_SetEvent(VkDevice device, VkEvent _event)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_event, event, _event);
   hk_event_host_write(dev, event, true);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_ResetEvent(VkDevice device, VkEvent _event)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_event, event, _event);
   hk_event_host_write(dev, event, false);
   return VK_SUCCESS;
}

/*
 * Write an event's status from a compute stream ordered after every earlier
 * stream of the given source kinds (Vulkan 1.3, 7.5 "Events": the first
 * synchronization scope of vkCmdSetEvent2 and vkCmdResetEvent2 includes all
 * commands earlier in submission order, restricted to the stage mask). The
 * stream is the driver's own, so every later source scope covers it.
 *
 * The host can read the status (vkGetEventStatus) before the submission
 * completes, so the host availability deferred to the end of the submission
 * (hk_sync_defer_host_flush()) is made here instead: the stream also follows
 * those dependencies' first scopes and flushes with memory scope before the
 * write.
 */
static void
hk_event_note_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     uint16_t src_kinds, const struct hk_event *event)
{
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;
   cs->query_access = true;
   if (src_kinds) {
      /* A host observer polling vkGetEventStatus() may read query results
       * once this event is set; withhold NO_QUERY_ACCESS so pending
       * host-published stamps in the first scope land before the write. */
      cs->query_access_untracked = true;
   }
   if (event->ts_handle) {
      hk_cmd_note_query_range(cmd, cs, event->ts_handle, event->ts_offset_B,
                              HK_EVENT_STATUS_SIZE);
   }
}

/* Whether the host has to know what sets an event. The AGX2 firmware starts a
 * compute command after the maintenance of the renders it waits for: see
 * hk_oq_submission_done() for what the CPU reads there. */
static bool
hk_event_tracked(struct hk_cmd_buffer *cmd)
{
   return agx_chip_agx3_path(hk_cmd_buffer_device(cmd)->dev.chip);
}

/* Note a set of the event after the work of the given kinds and what that work
 * was itself made to wait for. Returns the value to store. */
static uint32_t
hk_event_note_set(struct hk_cmd_buffer *cmd, struct hk_event *event,
                  uint16_t kinds)
{
   if (!hk_event_tracked(cmd))
      return HK_EVENT_SET;

   struct hk_event_cmd set = {
      .event = event,
      .earlier = kinds & ~HK_SYNC_COMPUTE,
      .host_waits = cmd->host_waits,
   };
   u_foreach_bit(k, hk_sync_full_kinds(kinds)) {
      const struct hk_sync_dep *req = &cmd->sync.req[k][HK_SYNC_VDM];
      set.render |= cmd->sync.last[k][HK_SYNC_VDM] || req->cut;
      set.earlier |= req->prior != 0;
   }
   do {
      set.value = p_atomic_inc_return(&event->last_value);
   } while (set.value <= HK_EVENT_SET || set.value == HK_EVENT_STAMP);
   util_dynarray_append(&cmd->event_cmds, set);
   return set.value;
}

/* Note that the kernel sets the event instead, when a render or a compute
 * command retires. */
static void
hk_event_note_stamp(struct hk_cmd_buffer *cmd, struct hk_event *event,
                    uint16_t kinds, bool render)
{
   if (!hk_event_tracked(cmd))
      return;

   hk_event_note_set(cmd, event, kinds);
   struct hk_event_cmd *set =
      util_dynarray_top_ptr(&cmd->event_cmds, struct hk_event_cmd);
   set->value = HK_EVENT_STAMP;
   set->retired = render;
}

static void
hk_event_note_reset(struct hk_cmd_buffer *cmd, struct hk_event *event)
{
   if (!hk_event_tracked(cmd))
      return;

   const struct hk_event_cmd reset = {
      .event = event,
      .host_waits = cmd->host_waits,
   };
   util_dynarray_append(&cmd->event_cmds, reset);
}

/*
 * The general compute stream, for what has to run behind the last launch in
 * `prev`. That launch may have sealed its stream (HK_G18_BATCH_LAUNCHES), and
 * nothing orders the next one after it: that one waits on the sealed stream,
 * as in hk_cmd_buffer_m5_window_cs().
 */
static struct hk_cs *
hk_event_cs_behind(struct hk_cmd_buffer *cmd, struct hk_cs *prev)
{
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.cs, true);
   if (cs && cs != prev) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
      dep[hk_sync_sq(prev)].cut = prev;
      hk_sync_apply_dep(cmd, cs, dep);
   }
   return cs;
}

static struct hk_cs *
hk_event_flush_behind(struct hk_cmd_buffer *cmd, struct hk_cs *prev)
{
   struct hk_cs *cs = hk_event_cs_behind(cmd, prev);
   if (cs) {
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_publish_flush(hk_cmd_buffer_device(cmd), cs);
   }
   return cs;
}

/*
 * Count a reset for the host (hk_event_read()), behind the store in `cs` that
 * clears the status. The first flush makes that visible first: the host never
 * sees a reset counted and the status from before it. Counted ahead of the
 * store, a status that says the event is set could be from either side of the
 * reset. The add is atomic, as two queues can reset an event at the same time.
 *
 * The second flush makes the count visible before the kernel sets the event
 * again or completes the submission. The host would take a count that it sees
 * only later for that of the next reset, which may not have run yet.
 */
static void
hk_event_count_reset(struct hk_cmd_buffer *cmd, const struct hk_event *event,
                     struct hk_cs *cs)
{
   cs = hk_event_flush_behind(cmd, cs);
   if (!cs)
      return;
   libagx_count_event_reset(cmd, agx_1d(1), AGX_BARRIER_ALL,
                            event->addr + HK_EVENT_STATUS_SIZE);
   hk_event_flush_behind(cmd, cs);
}

static void
hk_event_write(struct hk_cmd_buffer *cmd, struct hk_event *event,
               uint16_t src_kinds, bool set)
{
   /* An earlier timestamp write is in a non-empty first scope: the host may
    * read its query once it sees the event. */
   if (src_kinds)
      hk_sync_flush_stamp_copies(cmd);
   const uint16_t host_kinds = hk_sync_take_host_flush(cmd);
   uint16_t scope = hk_sync_stamp_scope(src_kinds) | host_kinds;
   /* A stamped event may have been set by a retirement timestamp on an
    * earlier stream; include HK_SYNC_STAMP even for an empty source scope so
    * a subsequent reset orders after that retirement publication. */
   if (event->ts_handle)
      scope |= HK_SYNC_STAMP;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, scope, cmd->current_cs.cs, dep);

   cmd->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *cs = hk_sync_get_cs_after(cmd, dep);
   if (cs && unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   if (cs && cs->imm_writes.size && (src_kinds & HK_SYNC_XFER)) {
      hk_dispatch_imm_writes(cmd, cs);
      cs = cmd->current_cs.cs;
      if (!cs && !vk_command_buffer_has_error(&cmd->vk))
         cs = hk_sync_get_cs_after(cmd, dep);
   }
   if (cs && !vk_command_buffer_has_error(&cmd->vk)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      uint32_t value = 0;
      if (set)
         value = hk_event_note_set(cmd, event, src_kinds | host_kinds);
      else
         hk_event_note_reset(cmd, event);
      if (host_kinds) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, true);
      }
      struct hk_cs *dst;
      if (event->ts_handle) {
         if (agx_chip_native_agx3(dev->dev.chip)) {
            /* Clear/write all 64 bits in a single dispatch so a reset wipes any
             * upper bits left by an earlier 64-bit retirement timestamp. */
            hk_cdm_publish_flush(dev, cs);
            hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs, event->addr,
                                   HK_EVENT_STATUS_SIZE, value);
            dst = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
            hk_event_note_stream(cmd, dst, src_kinds, event);
         } else {
            /* Write the upper 32-bit half first on reset so a host poll never
             * observes a cleared lower word while upper timestamp bits remain. */
            struct hk_cs *noted = NULL;
            if (!set) {
               hk_queue_write(cmd, event->addr + sizeof(uint32_t), 0, false);
               noted = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
               hk_event_note_stream(cmd, noted, src_kinds, event);
               hk_event_cs_behind(cmd, noted);
            }
            hk_queue_write(cmd, event->addr, value, false);
            dst = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
            if (dst != noted)
               hk_event_note_stream(cmd, dst, src_kinds, event);
         }
      } else {
         hk_queue_write(cmd, event->addr, value, false);
         dst = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
         hk_event_note_stream(cmd, dst, src_kinds, event);
      }
      if (!set && hk_event_tracked(cmd)) {
         hk_event_count_reset(cmd, event, dst);
         if (cmd->current_cs.cs && cmd->current_cs.cs != dst)
            hk_event_note_stream(cmd, cmd->current_cs.cs, src_kinds, event);
      }
   } else {
      cmd->sync.host_flush_kinds |= host_kinds;
   }
   cmd->sync.kind_override = 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);

   if (unlikely(pDependencyInfo->pNext)) {
      VkDependencyInfo lowered;
      VkBufferMemoryBarrier2 *b =
         hk_lower_range_barriers(pDependencyInfo, &lowered);
      if (b) {
         hk_CmdSetEvent2(commandBuffer, _event, &lowered);
         free(b);
         return;
      }
   }

   hk_flush_deferred_clears(cmd);
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_invalidate_usc_anchor(cmd);
   VK_FROM_HANDLE(hk_event, event, _event);

   cmd->state.uses_events = true;
   perf_debug(cmd, "Set event");
   hk_cdm_flush_deferred_att(cmd, cmd->current_cs.cs);

   assert(pDependencyInfo->sType == VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
   hk_cmd_note_alias_fd_dep(cmd, pDependencyInfo);
   uint16_t src_kinds, dst_kinds;
   hk_sync_dependency_kinds(pDependencyInfo, hk_sync_image_class(cmd),
                            &src_kinds, &dst_kinds);

   /* The wait orders later work behind this stream's source work, but on
    * G17P and M5 a read through another address of the same memory also
    * needs the source writes flushed with memory scope
    * (hk_cdm_alias_scope()). Where only a resource created later could
    * map it there, the stream's last record is a patch site instead. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs && unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   if (cs && cs->imm_writes.size && (src_kinds & HK_SYNC_XFER)) {
      hk_dispatch_imm_writes(cmd, cs);
      cs = cmd->current_cs.cs;
   }
   if (cs && (src_kinds & (HK_SYNC_COMPUTE | HK_SYNC_XFER))) {
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      if (!hk_cmd_alias_scope(cmd)) {
         hk_cdm_note_alias_site(cmd, cs);
      } else if (hk_cdm_visibility_flush_needed(dev, cs, true)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, true);
      }
   }

   /* A host access in this dependency is made available before the status
    * the host polls is written (hk_event_write()). */
   if (hk_cdm_host_flush_needed(dev))
      hk_sync_defer_host_flush(cmd, pDependencyInfo);

   if (event->ts_handle) {
      const struct agx_timestamp_req req = {
         .handle = event->ts_handle,
         .offset_B = event->ts_offset_B,
         .event = true,
      };
      if (hk_sync_stamp_event(cmd, req, src_kinds)) {
         /* A render retires after its maintenance, but a compute command that
          * waited for one can retire before it. */
         const struct hk_cs *cdm =
            cmd->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM];
         const bool compute = cdm &&
                              cdm->timestamp.end.handle == req.handle &&
                              cdm->timestamp.end.offset_B == req.offset_B;
         hk_event_note_stamp(cmd, event, src_kinds, !compute);
         return;
      }
   }

   hk_event_write(cmd, event, src_kinds, true);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                  VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   hk_flush_deferred_clears(cmd);
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_invalidate_usc_anchor(cmd);
   VK_FROM_HANDLE(hk_event, event, _event);

   cmd->state.uses_events = true;
   perf_debug(cmd, "Reset event");
   hk_event_write(cmd, event, hk_sync_kinds_src(stageMask), false);
}

/* Whether a wait may be on an event set by vkSetEvent. Its barriers must then
 * hold only host operations in their first synchronization scope
 * (VUID-vkCmdWaitEvents2-pEvents-03839,
 * VUID-vkCmdWaitEvents-srcStageMask-01158): no barriers at all, or barriers
 * whose srcStageMask is HOST or NONE. Only a source stage on the device, with
 * no HOST beside it, rules the host out. */
static bool
hk_dependency_waits_for_host(const VkDependencyInfo *info)
{
   const VkPipelineStageFlags2 host = VK_PIPELINE_STAGE_2_HOST_BIT;
   VkPipelineStageFlags2 src = 0;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].srcStageMask & host)
         return true;
      src |= info->pMemoryBarriers[i].srcStageMask;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      if (info->pBufferMemoryBarriers[i].srcStageMask & host)
         return true;
      src |= info->pBufferMemoryBarriers[i].srcStageMask;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (info->pImageMemoryBarriers[i].srcStageMask & host)
         return true;
      src |= info->pImageMemoryBarriers[i].srcStageMask;
   }
   return src == VK_PIPELINE_STAGE_2_NONE;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                  const VkEvent *pEvents,
                  const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_invalidate_usc_anchor(cmd);
   hk_cdm_flush_deferred_att(cmd, cmd->current_cs.cs);
   if (cmd->current_cs.gfx)
      hk_sync_restore_usc_inval(cmd, cmd->current_cs.gfx);

   /* Range barriers are folded per event; every other dependency is used as
    * given. */
   for (uint32_t i = 0; i < eventCount; ++i) {
      if (likely(!pDependencyInfos[i].pNext))
         continue;

      VkDependencyInfo *deps = malloc(eventCount * sizeof(*deps));
      VkBufferMemoryBarrier2 **bs = calloc(eventCount, sizeof(*bs));
      bool any = false;
      if (deps && bs) {
         for (uint32_t j = 0; j < eventCount; ++j) {
            bs[j] = hk_lower_range_barriers(&pDependencyInfos[j], &deps[j]);
            if (bs[j])
               any = true;
            else
               deps[j] = pDependencyInfos[j];
         }
         if (any)
            hk_CmdWaitEvents2(commandBuffer, eventCount, pEvents, deps);
         for (uint32_t j = 0; j < eventCount; ++j)
            free(bs[j]);
      }
      free(deps);
      free(bs);
      if (any)
         return;
      break;
   }

   hk_flush_deferred_clears(cmd);
   /* Close any open physical render stream before emitting a CDM event poll
    * or recording wait dependencies via hk_sync_pipeline_barrier_info().
    * This is intentionally unconditional across polling and non-polling chips:
    * on polling chips (G17P), post-wait draws must open a resumed VDM stream
    * ordered after the CDM poll P1 rather than continuing V1 ahead of P1; on
    * non-polling chips, hk_sync_pipeline_barrier_info() updates cmd->sync.req
    * for future streams rather than retrofitting cmd->current_cs.gfx->sync.dep,
    * so leaving V1 open would drop dependencies (e.g., on pre-pass compute
    * work) for post-wait draws. */
   if (eventCount && cmd->sync.in_pass &&
       (cmd->current_cs.gfx || cmd->current_cs.pre_gfx ||
        cmd->current_cs.post_gfx)) {
      if (unlikely(cmd->used_gfx && cmd->state.gfx.render.deferred_color_mask))
         hk_m5_materialize_deferred_colors(cmd, NULL);
      hk_cmd_buffer_end_graphics(cmd);
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   cmd->state.uses_events = true;
   hk_zclear_write_all(cmd, HK_ZCLEAR_STAT_ALL_COMPUTE);
   cmd->undef_contents.count = 0;
   perf_debug(cmd, "Wait events");

   /* An event the host sets (hk_cmd_alias_scope()). */
   for (uint32_t i = 0; i < eventCount; ++i) {
      hk_cmd_note_alias_fd_dep(cmd, &pDependencyInfos[i]);
      if (hk_dependency_waits_for_host(&pDependencyInfos[i])) {
         cmd->state.alias_host_wait = true;
         cmd->host_waits += hk_event_wait_polls(dev);
      }
   }
   for (uint32_t i = 0; i < eventCount; ++i)
      hk_render_stores_barrier(cmd, &pDependencyInfos[i]);

   /* The set asks for the host flush of a dependency that the wait repeats
    * (hk_CmdSetEvent2()). An asymmetric set carries only the source stages, so
    * its wait asks. */
   if (hk_cdm_host_flush_needed(dev)) {
      for (uint32_t i = 0; i < eventCount; ++i) {
         if (pDependencyInfos[i].dependencyFlags &
             VK_DEPENDENCY_ASYMMETRIC_EVENT_BIT_KHR)
            hk_sync_defer_host_flush(cmd, &pDependencyInfos[i]);
      }
   }

   for (uint32_t i = 0; i < eventCount; ++i) {
      VK_FROM_HANDLE(hk_event, event, pEvents[i]);
      assert(pDependencyInfos[i].sType == VK_STRUCTURE_TYPE_DEPENDENCY_INFO);

      uint16_t src_kinds, dst_kinds;
      hk_sync_dependency_kinds(&pDependencyInfos[i], hk_sync_image_class(cmd),
                               &src_kinds, &dst_kinds);

      /* Vulkan 1.3, 7.5: the first synchronization scope of vkCmdWaitEvents2
       * is the union of the set operations' scopes, which are earlier in
       * submission order; the second scope is every later command in the
       * destination stages. The wait itself is a compute stream that polls
       * the status word on G17P, so a host-side vkSetEvent is honoured;
       * ordering behind the set's source scope then carries through it. */
      uint16_t wait_scope = src_kinds;
      if (event->ts_handle)
         wait_scope |= HK_SYNC_STAMP;
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, wait_scope, cmd->current_cs.cs, dep);

      if (hk_event_wait_polls(dev)) {
         cmd->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *cs = hk_sync_get_cs_after(cmd, dep);
         if (cs)
            hk_g17p_meta_wait_addr(cmd, event->addr, 1);
         cmd->sync.kind_override = 0;
         if (vk_command_buffer_has_error(&cmd->vk))
            return;

         /* Later work of the destination kinds runs after the poll. The
          * poll stream is ended so it cannot absorb that work. */
         cs = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
         if (cs) {
            /* A polling wait can spin for an external vkSetEvent(), so
             * deferred occlusion availability must never fold into or stamp
             * past it even when the event carries no timestamp binding. */
            cs->query_access = true;
            if (event->ts_handle) {
               hk_cmd_note_query_range(cmd, cs, event->ts_handle,
                                       event->ts_offset_B,
                                       HK_EVENT_STATUS_SIZE);
            }
         }
         hk_sync_after_stream(cmd, cs, dst_kinds);
         hk_cmd_buffer_end_compute(cmd);
         brl_sync_event_poll(cmd, cs);
      }

      /* A layout transition of this wait (brl_discard_init_prepare()) follows
       * the polls recorded so far, so the legacy route below, whose image
       * barriers come in a pipeline barrier after the last wait, stays
       * ordered after every event it waits for. Without a poll it follows
       * the wait's first scope as the stage history has it now; an AX03
       * acquire, whose own source stages the ownership transfer drops, gets
       * that scope passed in so its decode waits for the set's work. A host
       * operation there needs no GPU wait: the host sets the event before it
       * submits the wait (VUID-vkSetEvent-event-09543). */
      hk_g17p_storage_cmd_note_barrier(cmd, &pDependencyInfos[i]);
      uint16_t init_dst;
      const bool init = brl_discard_init_prepare(
         cmd, &pDependencyInfos[i],
         hk_event_wait_polls(dev) ? 0 : src_kinds, &init_dst);

      if (cmd->current_cs.cs) {
         cmd->current_cs.cs->app_dispatch_end = NULL;
         cmd->current_cs.cs->overlap_precomp_end = NULL;
      }
      /* AGX2 has no polling wait; this boundary is an ordering dependency
       * like a pipeline barrier. Carry it to the next CDM launch (or to the
       * trailing edge of the open compute stream when it closes). */
      if (agx_chip_command_stream_generation(dev->dev.chip) ==
              AGX_CS_GENERATION_AGX2 &&
          !HK_PERF(dev, FULLCDMBARRIER)) {
         cmd->state.cs.cdm_barrier_pending = true;
         cmd->state.cs.cdm_barrier_full_needed = true;
         cmd->state.cs.cdm_barrier_war_only = false;
      }
      hk_sync_pipeline_barrier_info(cmd, &pDependencyInfos[i],
                                    hk_sync_image_class(cmd));
      if (init)
         brl_discard_init_record(cmd, &pDependencyInfos[i], init_dst);
   }

   if (!cmd->state.brl_legacy_event_wait)
      brl_sync_event_done(cmd);
}

/* The common lowering of vkCmdWaitEvents waits on the events with an
 * execution-only dependency and passes the barriers in a following
 * vkCmdPipelineBarrier, which knows nothing of the events. Keep the polls
 * recorded (brl_sync_event_poll()) until that barrier has been recorded, so a
 * layout transition it performs is still ordered after the events. The
 * barrier's first scope is the wait's source stages, so a wait on host and
 * device events keeps the device stages. */
VKAPI_ATTR void VKAPI_CALL
hk_CmdWaitEvents(VkCommandBuffer commandBuffer, uint32_t eventCount,
                 const VkEvent *pEvents, VkPipelineStageFlags srcStageMask,
                 VkPipelineStageFlags dstStageMask, uint32_t memoryBarrierCount,
                 const VkMemoryBarrier *pMemoryBarriers,
                 uint32_t bufferMemoryBarrierCount,
                 const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                 uint32_t imageMemoryBarrierCount,
                 const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);

   /* vkCmdSetEvent carries only the source stages, and in a render pass the
    * pipeline barrier of the common code asks for no host flush
    * (hk_CmdPipelineBarrier2()). All barriers share the stage masks, so one
    * with every destination access stands for them. */
   if (cmd->sync.in_pass &&
       hk_cdm_host_flush_needed(hk_cmd_buffer_device(cmd))) {
      VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = srcStageMask,
         .dstStageMask = dstStageMask,
      };
      for (uint32_t i = 0; i < memoryBarrierCount; ++i)
         barrier.dstAccessMask |= pMemoryBarriers[i].dstAccessMask;
      for (uint32_t i = 0; i < bufferMemoryBarrierCount; ++i)
         barrier.dstAccessMask |= pBufferMemoryBarriers[i].dstAccessMask;
      for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i)
         barrier.dstAccessMask |= pImageMemoryBarriers[i].dstAccessMask;

      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      hk_sync_defer_host_flush(cmd, &info);
   }

   hk_copy_pending_drain(cmd);

   cmd->state.brl_legacy_event_wait = true;
   vk_common_CmdWaitEvents(commandBuffer, eventCount, pEvents, srcStageMask,
                           dstStageMask, memoryBarrierCount, pMemoryBarriers,
                           bufferMemoryBarrierCount, pBufferMemoryBarriers,
                           imageMemoryBarrierCount, pImageMemoryBarriers);
   if (cmd->sync.brl_event_poll) {
      const uint16_t dst_kinds = hk_sync_kinds_dst(dstStageMask);
      if (dst_kinds)
         hk_sync_after_stream(cmd, cmd->sync.brl_event_poll, dst_kinds);
   }
   cmd->state.brl_legacy_event_wait = false;
   brl_sync_event_done(cmd);
}
