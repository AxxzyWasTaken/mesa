/*
 * Copyright © 2021 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */
#ifndef VK_DRM_SYNCOBJ_H
#define VK_DRM_SYNCOBJ_H

#include "vk_sync.h"

#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VK_DRM_SYNCOBJ_HOST_SEQ_HIST 32

struct vk_drm_syncobj_host_seq_entry {
   const void *src;
   uint64_t value;
   uint32_t seq;
};

struct vk_drm_syncobj {
   struct vk_sync base;
   uint32_t syncobj;

   /* Host-visible submit sequences recorded for this syncobj (see
    * vk_device::host_seq_passed / vk_device::host_seq_status):
    * - For timeline syncobjs: \c host_seq_src / \c host_seq_value /
    *   \c host_seq hold the newest record, while \c host_seq_hist retains the
    *   last VK_DRM_SYNCOBJ_HOST_SEQ_HIST ascending points so pipelined waits
    *   on earlier in-flight points check and spin on their own sequence rather
    *   than draining newer submissions.  \c host_seq_seen is the highest
    *   point a fast wait or value query has already reported.
    * - For binary syncobjs: \c host_seq_src / \c host_seq hold the active
    *   submission sequence (\c host_seq_value == 0), and \c host_seq_gen
    *   increments on every prepare, reset, consume, CPU signal, import,
    *   export, copy, or move so a racing submit thread cannot publish a stale
    *   record after a concurrent reset.
    * NULL \c host_seq_src means no record.  Protected by vk_device::host_seq_mtx.
    */
   const void *host_seq_src;
   uint64_t host_seq_value;
   uint64_t host_seq_seen;
   uint64_t host_seq_gen;
   uint32_t host_seq;
   uint8_t host_seq_hist_head;
   uint8_t host_seq_hist_count;
   struct vk_drm_syncobj_host_seq_entry host_seq_hist[VK_DRM_SYNCOBJ_HOST_SEQ_HIST];
};

void vk_drm_syncobj_finish(struct vk_device *device,
                           struct vk_sync *sync);

static inline bool
vk_sync_type_is_drm_syncobj(const struct vk_sync_type *type)
{
   return type->finish == vk_drm_syncobj_finish;
}

static inline struct vk_drm_syncobj *
vk_sync_as_drm_syncobj(struct vk_sync *sync)
{
   if (!vk_sync_type_is_drm_syncobj(sync->type))
      return NULL;

   return container_of(sync, struct vk_drm_syncobj, base);
}

/** Signal the signal syncobjs with the union/merge of the wait syncobjs
 *
 * This is an implementation of vk_device::copy_sync_payloads for drivers
 * which use DRM syncobjs as their only core synchronization primitive.
 * Internally, it either uses DRM_SYNCOBJ_TRANSFER if the driver supports
 * timelines or sync file import/export if the driver only supports binary
 * sync objects.
 */
VkResult vk_drm_syncobj_copy_payloads(struct vk_device *device,
                                      uint32_t wait_count,
                                      const struct vk_sync_wait *waits,
                                      uint32_t signal_count,
                                      const struct vk_sync_signal *signals);

struct util_sync_provider;
struct vk_sync_type vk_drm_syncobj_get_type_from_provider(struct util_sync_provider *sync);
void vk_drm_syncobj_set_host_seq(struct vk_device *device,
                                 struct vk_sync *sync,
                                 const void *src, uint32_t seq,
                                 uint64_t value);
uint64_t vk_drm_syncobj_prepare_binary_host_seq(struct vk_device *device,
                                                struct vk_sync *sync);
void vk_drm_syncobj_set_binary_host_seq(struct vk_device *device,
                                        struct vk_sync *sync,
                                        const void *src, uint32_t seq,
                                        uint64_t expected_gen);
void vk_drm_syncobj_clear_binary_host_seq(struct vk_device *device,
                                          struct vk_sync *sync);
enum vk_host_seq_status
vk_drm_syncobj_host_seq_query_sync(struct vk_device *device,
                                   struct vk_sync *sync,
                                   uint64_t value);
bool vk_drm_syncobj_host_seq_is_signaled(struct vk_device *device,
                                         struct vk_sync *sync,
                                         uint64_t value);

struct vk_sync_type vk_drm_syncobj_get_type(int drm_fd);

#ifdef __cplusplus
}
#endif

#endif /* VK_DRM_SYNCOBJ_H */
