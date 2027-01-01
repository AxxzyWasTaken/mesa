/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Mesa v2.0 UAPI backend for drivers/gpu/drm/aurora (aurora_drm.h).
 */

#pragma once

#ifndef __cplusplus
#include <stdalign.h>
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "drm-uapi/aurora_drm.h"
#include "agx_device.h"
#include "agx_drm_g18_staged.h"

#define AGX_AURORA_V2_MAX_QUEUES 128

/* Direct-mapped O(1) hint table mapping (queue_id & mask) -> (slot + 1).
 * 0 means empty; collisions and test-initialized slots fall back to scan. */
#define AGX_AURORA_V2_SLOT_HINT_SIZE 256u
#define AGX_AURORA_V2_SLOT_HINT_MASK (AGX_AURORA_V2_SLOT_HINT_SIZE - 1u)

/* Bit 31 of agx_aurora_v2_queue::progress_refs marks a slot that is being
 * initialized or torn down so lock-free readers do not acquire a pin while
 * q->progress is changing or being unmapped. Bits 0..30 hold active reader
 * count. */
#define AGX_AURORA_V2_PROGRESS_CLOSING (1u << 31)
#define AGX_AURORA_V2_PROGRESS_REF_MAX (AGX_AURORA_V2_PROGRESS_CLOSING - 1u)

/* Remember a bounded suffix of recent whole-attachment render footprints
 * across submissions on each queue so exact render prior narrowing works
 * both within a submission and across submission boundaries. */
#define AGX_AURORA_RENDER_LOOKBACK 32

struct agx_aurora_render_span {
   uint64_t start;
   uint64_t end;
};

struct agx_aurora_render_footprint {
   uint8_t count;
   struct agx_aurora_render_span ranges[DRM_AURORA_MAX_ATTACHMENTS];
};

/* DRM_ASAHI_BIND_CACHED of the kernel UAPI. Bind ops of both kernel drivers
 * carry it: agx_aurora_v2_bo_bind() translates it for drm/aurora. */
#define AGX_BIND_CACHED (1u << 5)

struct agx_aurora_v2_queue {
   /* Lock-free progress reader fields kept on a dedicated 128B-aligned cache
    * line separate from submit-time mutable state (ring/prod_bytes/lock) to
    * prevent false sharing on both 64B (x86) and 128B (Apple Silicon) lines. */
   alignas(128) uint32_t progress_refs;
   uint32_t queue_id;
   const struct drm_aurora_queue_progress *progress;
   bool active;

   alignas(128) bool ordinals_desynced;
   uint32_t ring_bytes;
   uint32_t prod_bytes;
   uint64_t submitted_renders;
   uint64_t submitted_computes;
   struct agx_aurora_render_footprint *recent_renders;
   uint32_t recent_render_valid;
   uint8_t *ring; /* ring_bytes of command packets */
   simple_mtx_t lock;
};

struct agx_aurora_v2_state {
   struct drm_aurora_device_info info;
   const struct drm_aurora_vm_status_page *vm_status;
   size_t vm_status_size;
   uint32_t vm_status_vm_id;
   simple_mtx_t queues_lock;
   uint8_t queue_slot_hint[AGX_AURORA_V2_SLOT_HINT_SIZE];
   struct agx_aurora_v2_queue queues[AGX_AURORA_V2_MAX_QUEUES];
   /* Optional ioctl override for host unit tests (NULL uses drmIoctl). */
   int (*ioctl_fn)(int fd, unsigned long req, void *arg, void *user);
   void *ioctl_user;
};

static_assert(offsetof(struct agx_aurora_v2_queue, ordinals_desynced) % 128 == 0,
              "agx_aurora_v2_queue writer state must start on a separate 128B cache line");
static_assert(sizeof(struct agx_aurora_v2_queue) % 128 == 0,
              "agx_aurora_v2_queue stride must be a multiple of 128B");
static_assert(offsetof(struct agx_aurora_v2_state, queues) % 128 == 0,
              "agx_aurora_v2_state.queues must be 128B-aligned");

/* GPU-private allocations (pure DEVICE_LOCAL Vulkan memory tagged with
 * AGX_BO_GPU_CACHED, and private USC shader code heaps) are mapped with
 * DRM_AURORA_VM_PROT_CACHED for full GPU L2 + SLC write-back caching. Shared,
 * shareable, and host-pointer BOs always stay uncached. A cached mapping needs
 * a downgrade and TLB invalidation on replacement, so initial and later
 * bindings of a BO use the same attribute. */
static inline bool
agx_aurora_cache_mapping(enum agx_bo_flags flags)
{
   if (flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR))
      return false;

   const unsigned code = AGX_BO_SHADER_HEAP | AGX_BO_EXEC | AGX_BO_LOW_VA;
   return (flags & AGX_BO_GPU_CACHED) || (flags & code) == code;
}

static inline uint32_t
agx_aurora_bind_cache_flags(const struct agx_device *dev,
                            const struct agx_bo *bo)
{
   if (!agx_has_gpu_cached_binds(dev) || !bo)
      return 0;

   /* The CPU writes shader code heaps while they are bound, which drm/asahi's
    * UAPI does not allow for a cached mapping. */
   if (!dev->aurora_v2 && !(bo->flags & AGX_BO_GPU_CACHED))
      return 0;

   return agx_aurora_cache_mapping(bo->flags) ? AGX_BIND_CACHED : 0;
}

/* Aurora uses the fragment spans to order overlapping renders on M5.
 * Compute attachments remain a separate firmware facility. */
static inline bool
agx_uses_fragment_attachments(const struct agx_device *dev)
{
   return agx_chip_uses_attachment_hints(dev->chip) ||
          (dev->aurora_v2 &&
           (dev->aurora_v2->info.feat_compat & DRM_AURORA_FEAT_RENDER_ATTACHMENTS));
}

/* Whether a render can skip a later one it does not depend on: where the kernel
 * takes exact prefixes (two render pairs, and Classic, whose tiling can then
 * overlap the fragment work it skips) and reports attachment lists. */
static inline bool
agx_aurora_v2_narrows_render_prior(uint64_t feat_compat)
{
   const uint64_t required = DRM_AURORA_FEAT_EXACT_RENDER_PRIOR |
                             DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   return (feat_compat & required) == required;
}

/* Whether the kernel drives the GPU with HAL300 firmware's command set (stock's
 * m5_commands): M5 and later, and the A18 Pro on 27.2, which keeps its HAL200
 * silicon and hal_generation. */
static inline bool
agx_aurora_v2_m5_commands(const struct drm_aurora_device_info *info)
{
   return info->hal_generation >= 300 ||
          info->sched_tier >= DRM_AURORA_TIER_SKSM_HAL300;
}

/* Whether tiling that names any earlier render starts after every earlier
 * render of its queue. Classic and HAL200 kernels hold such tiling for the
 * later of the renders its two stages name, because a partial render runs
 * fragment work while the render tiles, and agx_aurora_v2_submit() names the
 * previous render for the fragment stage unless it narrows render prefixes.
 * HAL300/HAL400 kernels (m5_commands) without DRM_AURORA_FEAT_EXACT_RENDER_PRIOR
 * accept only a binary ta_prior_render, so agx_aurora_v2_submit() collapses
 * any non-zero tiling render prefix to the immediately previous render. */
static inline bool
agx_aurora_v2_tiling_waits_previous(const struct drm_aurora_device_info *info)
{
   if (agx_aurora_v2_m5_commands(info))
      return !(info->feat_compat & DRM_AURORA_FEAT_EXACT_RENDER_PRIOR);
   return !agx_aurora_v2_narrows_render_prior(info->feat_compat);
}

static inline bool
agx_aurora_render_prior(const struct agx_device *dev)
{
   return dev->aurora_v2 &&
          agx_aurora_v2_narrows_render_prior(dev->aurora_v2->info.feat_compat);
}

extern const agx_device_ops_t agx_aurora_v2_ops;

bool agx_aurora_v2_open_device(struct agx_device *dev);
void agx_aurora_v2_close_device(struct agx_device *dev);
bool agx_aurora_v2_vm_failed(struct agx_device *dev, int32_t *error);
const int32_t *agx_aurora_v2_vm_status_word(struct agx_device *dev);
bool agx_aurora_v2_compute_ray_query(const struct agx_device *dev);
bool agx_aurora_v2_g18_compute_ray_query(const struct agx_device *dev);
bool agx_aurora_v2_has_progress_timeline(const struct agx_device *dev);
bool agx_aurora_v2_queue_completed_timeline(struct agx_device *dev,
                                            uint32_t queue_id,
                                            uint64_t *done_out);
int agx_aurora_v2_bo_userptr(struct agx_device *dev, void *ptr, size_t size,
                             bool read_only, uint32_t *handle);
int agx_aurora_v2_bo_set_resident(struct agx_device *dev, uint32_t handle,
                                  bool keep);
