/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "util/macros.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "util/cache_ops.h"
#include "util/u_dynarray.h"

#include "vk_command_pool.h"

#define HK_CMD_BO_SIZE     1024 * 128
#define HK_CMD_POOL_BO_MAX 32
#define HK_G17P_CMD_POOL_MAIN_BO_MAX 256
#define HK_CMD_POOL_PUSH_SET_CACHE_MAX 8u
#define HK_CMD_POOL_SCALE_THRESHOLD 4u
#define HK_CMD_DEVICE_MAIN_BO_MAX 256u
#define HK_CMD_DEVICE_ROOT_BO_MAX 64u
#define HK_CMD_DEVICE_USC_BO_MAX 32u

/* Warm watermarks retained per command pool across hk_ResetCommandPool(..., 0)
 * so steady-state recording hits lock-free local memory without pinning peak-
 * frame spikes indefinitely. Tight caps (4 BOs = 512 KiB/type, <= 1.5 MiB
 * total per pool) apply on <= 16 GiB unified-memory systems and virtio; > 16 GiB
 * native systems retain larger working sets (16 BOs / 64 small / 16 stream) to
 * avoid per-frame BO/slab churn. */
#define HK_CMD_POOL_RESET_WARM_BO_MAX                   4u
#define HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX          16u
#define HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX          4u
#define HK_CMD_POOL_RESET_WARM_BO_MAX_HIGH_RAM         16u
#define HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX_HIGH_RAM 64u
#define HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX_HIGH_RAM 16u

/* Free lists of pool-owned allocations larger than HK_CMD_BO_SIZE, one per
 * power of two from 2^17 (HK_CMD_BO_SIZE) to 2^32. */
#define HK_CMD_LARGE_BUCKET_MIN 17
#define HK_CMD_LARGE_BUCKETS (32 - HK_CMD_LARGE_BUCKET_MIN + 1)

/* A recording with no recycled BO starts each uploader on a span of a shared
 * slab: one tile upload writes under 8 KiB in total, and a whole BO per
 * uploader costs it five VM binds, five mmaps and 640 KiB of first touches.
 * A span is 16 KiB so it keeps the alignment a BO base gives its uploader. */
#define HK_CMD_SPAN_SIZE (16 * 1024)
/* Two G17P render stream roots, or one compute root. */
#define HK_CMD_STREAM_SPAN_SIZE (64 * 1024)
#define HK_CMD_SLAB_MAX_SIZE (4 * 1024 * 1024)

enum hk_cmd_span_bucket {
   HK_CMD_SPAN_BUCKET_SMALL,
   HK_CMD_SPAN_BUCKET_STREAM,
   HK_CMD_SPAN_BUCKET_COUNT,
};

static inline enum hk_cmd_span_bucket
hk_cmd_span_bucket_for_size(uint32_t size)
{
   return size == HK_CMD_STREAM_SPAN_SIZE ? HK_CMD_SPAN_BUCKET_STREAM
                                          : HK_CMD_SPAN_BUCKET_SMALL;
}

/*
 * How many free spans a pool keeps. MAIN and USC spans sub-allocate from
 * shared slabs on every chip (write-combined slabs on AGX2, write-back slabs
 * where hk_g17p_cached_cmd_memory() holds); this does not change the whole-BO
 * recycle cap (max_free in hk_cmd_pool.c).
 * Every native span is 16 KiB (or 64 KiB for stream spans), so keeping up to
 * HK_G17P_CMD_POOL_MAIN_BO_MAX USC spans costs at most 4 MiB of low VA (one
 * HK_CMD_SLAB_MAX_SIZE slab, matching hk_cmd_pool_ioto_span_cache_max()) while
 * avoiding per-reset dev->vdm.lock churn on multi-buffer command pools.
 */
/*
 * How many free whole BOs a pool keeps. Under virtio every BO is an external
 * object, which the host kernel locks on every submit: keep virtio pools
 * bounded while letting native pools retain both MAIN and ROOT BOs up to
 * HK_G17P_CMD_POOL_MAIN_BO_MAX without bouncing through agx_bo_cache.
 */
/* Scale idle command-BO cache caps conservatively on <= 16 GiB systems so
 * pinned command memory stays proportional to unified system RAM. */
static inline unsigned
hk_cmd_ram_scale_cap(const struct agx_device *dev, unsigned cap)
{
   if (dev->total_ram_B > 0) {
      if (dev->total_ram_B <= 8ull * 1024 * 1024 * 1024)
         return MAX2(cap / 4u, 1u);
      if (dev->total_ram_B <= 16ull * 1024 * 1024 * 1024)
         return MAX2(cap / 2u, 1u);
   }
   return cap;
}

static inline bool
hk_cmd_pool_use_tight_reset_warm_caps(const struct agx_device *dev)
{
   return dev->is_virtio ||
          (dev->total_ram_B > 0 &&
           dev->total_ram_B <= 16ull * 1024 * 1024 * 1024);
}

static inline unsigned
hk_cmd_pool_reset_warm_bo_max(const struct agx_device *dev)
{
   return hk_cmd_pool_use_tight_reset_warm_caps(dev)
             ? HK_CMD_POOL_RESET_WARM_BO_MAX
             : HK_CMD_POOL_RESET_WARM_BO_MAX_HIGH_RAM;
}

static inline unsigned
hk_cmd_pool_reset_warm_small_span_max(const struct agx_device *dev)
{
   return hk_cmd_pool_use_tight_reset_warm_caps(dev)
             ? HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX
             : HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX_HIGH_RAM;
}

static inline unsigned
hk_cmd_pool_reset_warm_stream_span_max(const struct agx_device *dev)
{
   return hk_cmd_pool_use_tight_reset_warm_caps(dev)
             ? HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX
             : HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX_HIGH_RAM;
}

static inline unsigned
hk_cmd_pool_bo_cache_max(const struct agx_device *dev,
                         enum hk_cmd_bo_type type)
{
   const unsigned base =
      !dev->is_virtio &&
         (type == HK_CMD_BO_MAIN || type == HK_CMD_BO_ROOT)
         ? HK_G17P_CMD_POOL_MAIN_BO_MAX
         : HK_CMD_POOL_BO_MAX;
   return hk_cmd_ram_scale_cap(dev, base);
}

static inline unsigned
hk_cmd_pool_span_cache_max(const struct agx_device *dev,
                           UNUSED enum hk_cmd_bo_type type)
{
   const unsigned base = !dev->is_virtio
                            ? HK_G17P_CMD_POOL_MAIN_BO_MAX
                            : HK_CMD_POOL_BO_MAX;
   return hk_cmd_ram_scale_cap(dev, base);
}

static inline unsigned
hk_cmd_pool_ioto_span_cache_max(const struct agx_device *dev)
{
   const unsigned base = !dev->is_virtio
                            ? HK_G17P_CMD_POOL_MAIN_BO_MAX
                            : HK_CMD_POOL_BO_MAX;
   return hk_cmd_ram_scale_cap(dev, base);
}

static inline unsigned
hk_cmd_pool_vdm_span_cache_max(const struct agx_device *dev)
{
   return hk_cmd_pool_ioto_span_cache_max(dev);
}

/*
 * Scale per-pool cache limits down once a device has more than a handful of
 * command pools alive, keeping aggregate idle memory bounded across hundreds
 * or thousands of pools (e.g. D3D12 command allocators). Few-pool workloads
 * (<= HK_CMD_POOL_SCALE_THRESHOLD) retain their full lock-free per-pool caps.
 */
static inline unsigned
hk_cmd_pool_scaled_max(unsigned base_max, uint32_t num_pools)
{
   if (num_pools <= HK_CMD_POOL_SCALE_THRESHOLD)
      return base_max;

   /* Divide the capacity of four full pools among all live pools.
    * Virtio scales its smaller local cache too, but discards overflow.
    */
   return (base_max * HK_CMD_POOL_SCALE_THRESHOLD) / num_pools;
}

#define HK_CMD_POOL_SPAN_SCALE_FLOOR 8u

/*
 * Sub-allocated command spans come from shared device slabs, so keeping a
 * small per-pool floor avoids thrashing global slab locks on every reset when
 * workloads (e.g. D3D12 command allocators) keep hundreds of pools alive.
 */
static inline unsigned
hk_cmd_pool_scaled_span_max(unsigned base_max, uint32_t num_pools)
{
   const unsigned scaled = hk_cmd_pool_scaled_max(base_max, num_pools);
   return MAX2(scaled, MIN2(base_max, HK_CMD_POOL_SPAN_SCALE_FLOOR));
}

static inline unsigned
hk_cmd_device_bo_cache_max(const struct agx_device *dev,
                           enum hk_cmd_bo_type type)
{
   if (dev->is_virtio)
      return 0;

   unsigned base = 0;
   switch (type) {
   case HK_CMD_BO_MAIN:
      base = HK_CMD_DEVICE_MAIN_BO_MAX;
      break;
   case HK_CMD_BO_ROOT:
      base = HK_CMD_DEVICE_ROOT_BO_MAX;
      break;
   case HK_CMD_BO_USC:
      base = HK_CMD_DEVICE_USC_BO_MAX;
      break;
   default:
      return 0;
   }
   return hk_cmd_ram_scale_cap(dev, base);
}

/* Recyclable command buffer BO, used for both push buffers and upload */
struct hk_cmd_bo {
   struct agx_bo *bo;

   void *map;

   /* What this object owns: all of bo, or span of a device slab. */
   uint64_t addr;
   uint32_t size;
   /* High-water written byte extent in this recording (<= size). Recorded when
    * an uploader switches away from or burns this BO so cache publication does
    * not clean unwritten tail bytes of retired BOs. */
   uint32_t used_size;
   struct hk_vdm_allocation *span;

   /* Full VA of the G17P VDM alias in the architectural user window. */
   uint64_t g17p_vdm_alias;

   /* This recording allocated the BO only through uploader.streams. */
   bool stream_only;

   /* At least one control stream referencing this BO was linked (chained or
    * indirect jump), so hk_cmd_bo_clean_unlinked_streams() cannot derive its
    * live written range solely from unlinked control_streams entries. */
   bool stream_linked;

   /** Link in a matching command-pool or command-buffer BO list. */
   struct list_head link;
};

struct hk_vdm_slab;

struct hk_vdm_allocation {
   struct list_head link;
   struct hk_vdm_slab *slab;
   uint64_t addr;
   uint64_t alias;
   uint64_t size;
   /* High-water written byte extent in this recording (<= size). */
   uint32_t used_size;
};

/* A recording's memory in the slabs that only the GPU writes: the VDM streams,
 * vertex programs and tables of the multi-draws that pre-graphics compute
 * builds. Every such draw needs several pieces, so each slab class hands them
 * out in order from a chunk. A chunk is a power of two from HK_CMD_SPAN_SIZE to
 * HK_CMD_GPU_CHUNK_MAX and doubles as the recording grows. A piece larger than
 * HK_CMD_GPU_PIECE_MAX that the chunk has no room for gets a span of its own,
 * and the chunk stays in use. All spans live until the recording is reset. */
#define HK_CMD_GPU_CHUNK_MAX (256 * 1024)
#define HK_CMD_GPU_PIECE_MAX (HK_CMD_GPU_CHUNK_MAX / 4)

struct hk_cmd_gpu_chunk {
   struct hk_vdm_allocation *span;
   uint32_t cursor;
};

/* The pieces of one multi-draw. The spans leased for them join the recording
 * with hk_cmd_gpu_commit(); hk_cmd_gpu_abort() returns the spans and the space
 * in the chunks, for a draw that takes another path after all. A command buffer
 * has one build at a time. */
struct hk_cmd_gpu_build {
   struct hk_cmd_gpu_chunk saved[HK_CMD_SLAB_GPU_COUNT];
   struct list_head spans;
};

struct hk_cmd_gpu_piece {
   uint64_t addr;
   /* Address in the VDM alias window, or 0 without one. */
   uint64_t alias;
};

struct agx_device;
struct agx_ptr;
struct hk_device;

/* Command-buffer memory (main/USC/root pools, VDM slabs, Ioto arenas) is
 * CPU-cached on all AGX3 path chips; recording cleans what it wrote before
 * submission (hk_cmd_buffer_publish_cached_uploads()). */
static inline bool
hk_g17p_cached_cmd_memory(const struct agx_device *dev)
{
   return agx_chip_agx3_path(dev->chip) && util_has_cache_ops();
}

/* MAIN and USC slabs match the whole-BO caching/VA flags on every chip
 * (write-combined on AGX2, write-back when hk_g17p_cached_cmd_memory() holds).
 * ROOT always requires AGX_BO_WRITEBACK and shares HK_CMD_SLAB_MAIN, so it can
 * sub-allocate from a slab only when slabs are write-back. */
static inline bool
hk_cmd_bo_can_suballoc_span(const struct agx_device *dev,
                            enum hk_cmd_bo_type type)
{
   return type != HK_CMD_BO_ROOT || hk_g17p_cached_cmd_memory(dev);
}

struct hk_cmd_buffer;
struct hk_cmd_pool;
struct hk_push_descriptor_set;

void hk_cmd_pool_clean_vdm_range(const struct hk_vdm_allocation *allocation,
                                 size_t size);
void hk_cmd_pool_clean_vdm(const struct hk_vdm_allocation *allocation);

/* A VDM record's pointer is 40 bits and hardware reads bit 39 as the UAT
 * root select, adding 0x1000000000 when it is clear.  G17P's main heap sits
 * at 0x8000000000, so every main-heap pointer a VDM record carried would have
 * bit 39 set and be fetched from the upper root instead: the dVDM_SSD
 * unmapped read at (1<<42)|0x7ffee0400 hardware reported for the first PPP
 * state record after the root chunk (0x87ffee0400).  Native keeps these
 * payloads inside the architectural 0x1000000000 window, and so does G17P
 * recording. */
static inline bool
hk_g17p_vdm_low_window_enabled(const struct agx_device *dev)
{
   return agx_chip_native_agx3(dev->chip);
}

#define HK_LAZY_TWIN_POOL_FREE_MAX 4u

struct hk_cmd_pool {
   struct vk_command_pool vk;

   /** Intrusive list of non-pristine command buffers (linked on Begin,
    * unlinked on reset or destroy) so ResetCommandPool(..., 0) is O(dirty). */
   struct list_head dirty_cmds;
   struct list_head completed;
   uint32_t num_completed;

   /** Recyclable hk_cmd_bo lists, kept separate by mapping and VA policy. */
   struct list_head free_bos[HK_CMD_BO_TYPE_COUNT];
   uint32_t num_free_bos[HK_CMD_BO_TYPE_COUNT];
   /** Spans likewise, split by size bucket for O(1) reuse without locking. */
   struct list_head free_spans[HK_CMD_BO_TYPE_COUNT][HK_CMD_SPAN_BUCKET_COUNT];
   uint32_t num_free_spans[HK_CMD_BO_TYPE_COUNT][HK_CMD_SPAN_BUCKET_COUNT];
   /** Recyclable Ioto arena spans (HK_CMD_SLAB_IOTO), bucketed by size for
    * O(1) reuse (16 KiB small, 64 KiB stream, 128 KiB chunk). */
   struct list_head free_ioto_spans;
   uint32_t num_free_ioto_spans;
   struct list_head free_ioto_stream_spans;
   uint32_t num_free_ioto_stream_spans;
   struct list_head free_ioto_chunk_spans;
   uint32_t num_free_ioto_chunk_spans;
   /** Recyclable VDM spans (HK_CMD_SLAB_VDM, HK_G17P_VDM_UPLOAD_CHUNK_SIZE). */
   struct list_head free_vdm_spans;
   uint32_t num_free_vdm_spans;
   /** Recyclable control-stream descriptors with warm dynarray storage. */
   struct list_head free_cs;
   uint32_t num_free_cs;
   /** Recyclable push-descriptor staging buffers (16 KiB each). */
   struct hk_push_descriptor_set *free_push_sets[HK_CMD_POOL_PUSH_SET_CACHE_MAX];
   uint32_t num_free_push_sets;
   /** Recyclable 64-entry hk_lazy_twin_site chunks (~43 KiB each, capped per
    * pool so idle command buffers retain 0 bytes of lazy_twin_sites). */
   void *free_lazy_twin_chunks[HK_LAZY_TWIN_POOL_FREE_MAX];
   uint32_t num_free_lazy_twin_chunks;
   /* Two CPU-only uniform schedules, one each for mesh and object/task.
    * Externally synchronized with command recording on this pool. */
   struct agx3_g17g_mesh_body_cache *mesh_bodies;

   /* Set only while the pool is externally synchronized inside
    * hk_DestroyCommandPool() or hk_ResetCommandPool() immediately after
    * hk_device_quiesce_cmd_pool_submissions() has covered every command buffer
    * in this pool, so hk_destroy_cmd_buffer() does not repeat per-buffer
    * queue scans. */
   bool submissions_quiesced;

   /** Idle large allocations (hk_cmd_pool_alloc_large_bo()), linked by
    * agx_bo::bucket_link under hk_device::cmd_bos.lock, by floor(log2(size)).
    */
   struct list_head free_large_bos[HK_CMD_LARGE_BUCKETS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_cmd_pool, vk.base, VkCommandPool,
                               VK_OBJECT_TYPE_COMMAND_POOL)

static inline struct hk_device *
hk_cmd_pool_device(struct hk_cmd_pool *pool)
{
   return (struct hk_device *)pool->vk.base.device;
}

VkResult hk_cmd_pool_alloc_bo(struct hk_cmd_pool *pool,
                              enum hk_cmd_bo_type type,
                              struct hk_cmd_bo **bo_out);

void hk_cmd_pool_free_bo_list(struct hk_cmd_pool *pool,
                              enum hk_cmd_bo_type type,
                              struct list_head *bos);
struct agx_bo *hk_cmd_pool_take_large_bo(struct hk_cmd_pool *pool,
                                         size_t size, uint32_t flags);
struct agx_bo *hk_cmd_pool_alloc_large_bo(struct hk_cmd_pool *pool,
                                          size_t size, uint32_t flags);
void hk_cmd_pool_free_large_bos(struct hk_cmd_pool *pool,
                                struct util_dynarray *bos);
bool hk_device_evict_cmd_large_bos(struct hk_device *dev);
VkResult hk_cmd_pool_alloc_bo_span(struct hk_cmd_pool *pool,
                                   enum hk_cmd_bo_type type, uint32_t size,
                                   struct hk_cmd_bo **bo_out);
VkResult hk_cmd_bo_ensure_vdm_alias(struct hk_cmd_pool *pool,
                                    struct hk_cmd_bo *bo);

VkResult hk_cmd_pool_alloc_span(struct hk_cmd_pool *pool,
                                enum hk_cmd_slab_class class, uint64_t size,
                                uint64_t alignment, struct agx_ptr *ptr,
                                struct hk_vdm_allocation **allocation);
VkResult hk_cmd_pool_alloc_ioto_span(struct hk_cmd_pool *pool,
                                     struct agx_ptr *ptr,
                                     struct hk_vdm_allocation **allocation);
VkResult hk_cmd_pool_alloc_ioto_span_size(struct hk_cmd_pool *pool,
                                          uint32_t size, struct agx_ptr *ptr,
                                          struct hk_vdm_allocation **allocation);
void hk_cmd_pool_free_ioto_span(struct hk_cmd_pool *pool,
                                struct hk_vdm_allocation *allocation);
void hk_cmd_pool_free_ioto_span_list(struct hk_cmd_pool *pool,
                                     struct list_head *spans);
VkResult hk_cmd_pool_alloc_vdm_span(struct hk_cmd_pool *pool, uint64_t size,
                                    uint64_t alignment, struct agx_ptr *ptr,
                                    struct hk_vdm_allocation **allocation);
void hk_cmd_pool_free_vdm_span(struct hk_cmd_pool *pool,
                               struct hk_vdm_allocation *allocation);
void hk_cmd_pool_free_vdm_span_list(struct hk_cmd_pool *pool,
                                    struct list_head *spans);
void hk_cmd_gpu_begin(const struct hk_cmd_buffer *cmd,
                      struct hk_cmd_gpu_build *build);
VkResult hk_cmd_gpu_alloc(struct hk_cmd_buffer *cmd,
                          struct hk_cmd_gpu_build *build,
                          enum hk_cmd_slab_class class, uint64_t size,
                          uint32_t alignment, struct hk_cmd_gpu_piece *piece);
void hk_cmd_gpu_commit(struct hk_cmd_buffer *cmd,
                       struct hk_cmd_gpu_build *build);
void hk_cmd_gpu_abort(struct hk_cmd_buffer *cmd,
                      struct hk_cmd_gpu_build *build);
void hk_device_free_span(struct hk_device *dev,
                         struct hk_vdm_allocation *allocation);
void hk_device_free_span_list(struct hk_device *dev, struct list_head *spans);
void hk_device_finish_vdm_slabs(struct hk_device *dev);
void hk_device_init_cmd_bos(struct hk_device *dev);
void hk_device_finish_cmd_bos(struct hk_device *dev);

/* Command-memory retirement, independent of API semaphores:
 * - Driver-owned packed compute stream buffers (extra_bo) have no application
 *   handle to keep them alive, so submissions pin them until their completion
 *   syncobj retires.
 * - A completed one-time primary becomes invalid. Return its storage on
 *   the next begin in the same pool, after both submit and GPU completion.
 * - Other application recordings follow Vulkan lifetime rules while the
 *   device is healthy; when a device is lost (or its VM reports a kernel
 *   error), hk_cmd_pending_retain_lost() keeps their BOs and spans out of
 *   reuse lists and BO caches until device destruction, unless recording
 *   began after the loss. */
struct agx_bo;
struct hk_cmd_buffer;
struct hk_cmd_pending;
struct hk_queue;
struct vk_queue_submit;
bool hk_prepare_one_time(struct list_head *recordings,
                         const struct vk_queue_submit *submit);
void hk_finish_one_time(struct hk_device *dev, struct hk_queue *queue,
                        struct list_head *recordings, uint64_t point);
void hk_cmd_pending_allow_retire(struct hk_cmd_pending *p, bool target_async);
void hk_recycle_completed(struct hk_cmd_pool *pool);
void hk_cmd_pending_init(struct hk_device *dev);
VkResult hk_cmd_pending_begin(struct hk_device *dev, unsigned chunks,
                              struct agx_bo *const *extra_bos,
                              unsigned extra_bo_count,
                              struct hk_queue *reap_queue,
                              bool *reap_done_valid, uint64_t *reap_done,
                              bool already_reaped,
                              struct hk_cmd_pending **out);
uint32_t hk_cmd_pending_signal(struct hk_cmd_pending *pending);
void hk_cmd_pending_untried(struct hk_cmd_pending *pending);
void hk_cmd_pending_end(struct hk_device *dev, struct hk_cmd_pending *pending,
                        struct hk_queue *queue, VkResult result);
void hk_cmd_pending_retain_lost(struct hk_device *dev,
                                struct hk_cmd_buffer *cmd);
void hk_cmd_pending_reap_cached(struct hk_device *dev,
                                const struct hk_queue *cached_queue,
                                bool *cached_valid, uint64_t *cached_done);
void hk_cmd_pending_reap(struct hk_device *dev);
void hk_cmd_pending_finish_queue(struct hk_device *dev, struct hk_queue *queue);
void hk_cmd_pending_finish(struct hk_device *dev);
