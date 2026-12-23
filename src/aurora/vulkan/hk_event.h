/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_object.h"

struct hk_cmd_buffer;
struct hk_device;
struct hk_event_slab;
struct hk_queue;
struct vk_command_buffer;

/* The status of an event: 0 is VK_EVENT_RESET, anything else VK_EVENT_SET.
 *
 * vkSetEvent writes HK_EVENT_SET, and so does vkCmdSetEvent2 on AGX2. On AGX3
 * each recorded vkCmdSetEvent2 stores a value of its own above it, which tells
 * the host what set the event (hk_event_update()). Instead of a store, the
 * kernel can write a retirement timestamp (hk_sync_stamp_event()), which
 * HK_EVENT_STAMP stands for. */
#define HK_EVENT_SET   1u
#define HK_EVENT_STAMP UINT32_MAX

struct hk_event {
   struct vk_object_base base;
   struct agx_bo *bo;
   struct hk_event_slab *slab;
   uint32_t slot;
   uint32_t ts_handle;
   uint32_t ts_offset_B;

   /* The status, and in the word after it how many resets the GPU has run on
    * AGX3 (hk_event_count_reset()). */
   uint64_t addr;
   uint64_t *status;

   /* The value the latest recorded set stores. */
   uint32_t last_value;

   /* What the host knows of the event on AGX3 (hk_event_update()), guarded by
    * lock: the sets and resets in flight, in submission order (struct
    * hk_event_op), whether the event was set when the host last looked, and
    * whether vkResetEvent came after the last of them. */
   simple_mtx_t lock;
   struct util_dynarray ops;
   bool set, cut;

   /* The status when the host last looked. */
   uint64_t word;

   /* The resets that had run by then, and how many of them are in flight
    * without the host knowing which, as two queues have some. */
   uint32_t resets, unknown;

   /* The host has seen the event cleared by a reset that had yet to count
    * itself. */
   bool cleared;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

/* The waits of a queue for events that the host may set after the submission
 * (hk_cmd_buffer::host_waits): how many there were, and the point of the queue
 * timeline that completes the submission with the last, 0 without any. */
struct hk_host_waits {
   uint64_t count, point;
};

void hk_events_init(struct hk_device *dev);
void hk_events_finish(struct hk_device *dev);

/* The command buffers are about to be submitted to queue at point. */
void hk_event_note_submit(struct hk_device *dev, struct hk_queue *queue,
                          struct vk_command_buffer *const *cmds,
                          unsigned count, uint64_t point);

/* The kernel refused that submission. */
void hk_event_forget_submit(struct hk_queue *queue,
                            struct vk_command_buffer *const *cmds,
                            unsigned count, uint64_t point);
