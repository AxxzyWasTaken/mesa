/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include "util/list.h"
#include "util/u_atomic.h"

struct agx_device;

enum agx_bo_flags {
   /* BO is shared across processes (imported or exported) and therefore cannot
    * be cached locally
    */
   AGX_BO_SHARED = 1 << 0,

   /* BO must be allocated in the low 32-bits of VA space */
   AGX_BO_LOW_VA = 1 << 1,

   /* BO is executable */
   AGX_BO_EXEC = 1 << 2,

   /* BO should be mapped write-back on the CPU (else, write combine) */
   AGX_BO_WRITEBACK = 1 << 3,

   /* BO could potentially be shared (imported or exported) and therefore cannot
    * be allocated as private
    */
   AGX_BO_SHAREABLE = 1 << 4,

   /* BO is read-only from the GPU side
    */
   AGX_BO_READONLY = 1 << 5,

   /* Fresh kernel allocations are already zeroed. If a BO is recycled from
    * the userspace cache, clear it before returning it to the caller. */
   AGX_BO_ZERO_ON_REUSE = 1 << 6,

   /* Short-lived backing whose release must immediately close the GEM handle,
    * including objects which fail before their first successful export. */
   AGX_BO_NO_CACHE = 1 << 7,

   /* BO over memory the application owns (DRM_IOCTL_ASAHI_GEM_USERPTR): _map
    * is the application's pointer, which is never unmapped or moved, and the
    * BO is never cached. Implies AGX_BO_NO_CACHE. */
   AGX_BO_HOST_PTR = 1 << 8,

   /* Caller accounts this BO externally (e.g., VkDeviceMemory); exclude it
    * from dev->live_bo_size_counter. Stripped before BO-cache lookup and
    * allocation so cache reuse between counted and uncounted BOs stays intact. */
   AGX_BO_UNCOUNTED = 1 << 9,

   /* Private USC shader heap. Keep recycled code chunks separate from
    * transient command allocations that also carry EXEC. */
   AGX_BO_SHADER_HEAP = 1 << 10,

   /* GPU-private (non-HOST_VISIBLE) allocation eligible for GPU L2 + SLC
    * write-back caching (DRM_AURORA_VM_PROT_CACHED) on drm/aurora,
    * and on drm/asahi where the kernel takes DRM_ASAHI_BIND_CACHED. Must never
    * be CPU-mapped while bound. */
   AGX_BO_GPU_CACHED = 1 << 11,
};

/* ARM64 16 KiB PTE_CONT contiguous block size (128 x 16 KiB pages = 2 MiB).
 * Aligning >= 2 MiB GPU VAs to 2 MiB lets drm/aurora coalesce contiguous UAT
 * mappings into 2 MiB TLB entries. */
#define AGX_VA_HUGE_ALIGN (UINT64_C(2) << 20)

enum agx_va_flags {
   /* VA must be inside the USC region, otherwise unrestricted. */
   AGX_VA_USC = (1 << 0),

   /* VA must be fixed, otherwise allocated by the driver. */
   AGX_VA_FIXED = (1 << 1),

   /* Ordinary allocations never occupy the capture/replay address region. */
   AGX_VA_CAPTURE_REPLAY = (1 << 2),

   /* Take the lowest free address instead of the heap's default end. */
   AGX_VA_LOW = (1 << 3),

   /* Allocation requires a sparse read-only shadow at +sparse_ro_offset; must
    * stay in the sparse-capable lower window (main_heap or replay_heap). */
   AGX_VA_SPARSE_ALIAS = (1 << 4),

   /* Internal: allocation came from dev->extra_heap (outside main_heap and
    * its sparse read-only alias window). */
   AGX_VA_EXTRA = (1 << 5),
};

struct agx_va {
   enum agx_va_flags flags;
   uint64_t addr;
   uint64_t size_B;

   /* True once the trailing dev->guard_size bytes have dev->zero_bo mapped
    * read-only so branchless bounded vector loads on !soft_fault targets can
    * safely overread up to 16 bytes past the end of a BO/buffer without
    * faulting. Closing a BO's GEM handle does not unbind dev->zero_bo, so
    * agx_va_free() must unbind these ranges before returning the VA to the
    * VMA heap. */
   bool guard_bound;
   bool ro_guard_bound;
};

/* Effective GPU VA alignment achieved for a BO: when agx_va_alloc() promoted a
 * >= 2 MiB user-heap VA to AGX_VA_HUGE_ALIGN, record that alignment on the BO
 * so BO-cache lookups for 2 MiB-aligned requests can reuse it without a miss.
 */
static inline size_t
agx_bo_va_align(size_t size, size_t req_align, const struct agx_va *va)
{
   if (va && size >= AGX_VA_HUGE_ALIGN && req_align < AGX_VA_HUGE_ALIGN &&
       !(va->flags & (AGX_VA_USC | AGX_VA_CAPTURE_REPLAY)) &&
       (va->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0)
      return AGX_VA_HUGE_ALIGN;
   return req_align;
}

struct agx_ptr {
   /* If CPU mapped, CPU address. NULL if not mapped */
   void *cpu;

   /* Mapped GPU address */
   uint64_t gpu;
};

struct agx_bo {
   /* Must be first for casting */
   struct list_head bucket_link;

   /* BO-cache LRU link while unreferenced. Borealis reuses it to quarantine
    * a BO after device loss while holding a reference. */
   struct list_head lru_link;

   /* Convenience */
   struct agx_device *dev;

   /* The time this BO was used last, so we can evict stale BOs. */
   time_t last_used;

   /* When the BO entered the cache, and whether the kernel was since told
    * it is not needed (GEM_MADVISE). */
   int64_t cached_ns;
   bool purgeable;

   /* True once mmap_offset holds the kernel's immutable GEM mmap offset. */
   bool has_mmap_offset;

   /* True while this BO's size is accounted in dev->live_bo_size_counter. */
   bool live_counted;

   /* Creation attributes */
   enum agx_bo_flags flags;
   size_t size;
   size_t align;

   /* Mapping */
   struct agx_va *va;

   /* Cached DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET result for this GEM handle. */
   uint64_t mmap_offset;

   /* Gallium's compact G17P command address. Protected by vma_lock and
    * retained through BO-cache reuse; released with the final GEM handle. */
   uint64_t g17p_vdm_alias;

   /* Suffixed to force agx_bo_map access */
   void *_map;

   /* Bytes actually mapped at `_map`, which is NOT always `size`.  A placed
    * map (VK_EXT_map_memory_placed) covers only the VkDeviceMemory's
    * allocationSize, while the BO behind it comes from the cache and is
    * routinely larger; unmapping `size` would reach into address space the
    * application owns.  Zero means "the whole BO", the ordinary non-placed
    * case. */
   size_t _map_size;

   /* Process-local index */
   uint32_t handle;

   /* Handle to refer to this BO in uAPI calls. This is either the GEM handle
    * on native Linux, or the virtio resource ID with virtgpu.
    */
   uint32_t uapi_handle;

   /* DMA-BUF fd clone for adding fences to imports/exports */
   int prime_fd;

   /* Current writer, if any (queue in upper 32 bits, syncobj in lower 32 bits) */
   uint64_t writer;

   /* The Gallium context whose batches used this BO since it was allocated: 0
    * for none, AGX_BO_SEVERAL_USERS if more than one did. */
   uint64_t user;

   /* Update atomically */
   int32_t refcnt;

   /* For debugging */
   const char *label;
};

static inline uint32_t
agx_bo_writer_syncobj(uint64_t writer)
{
   return writer;
}

static inline uint32_t
agx_bo_writer_queue(uint64_t writer)
{
   return writer >> 32;
}

static inline uint64_t
agx_bo_writer(uint32_t queue, uint32_t syncobj)
{
   return (((uint64_t)queue) << 32) | syncobj;
}

#define AGX_BO_SEVERAL_USERS UINT64_MAX

/* Release/acquire pair with agx_bo_make_shared()'s p_atomic_set(&bo->flags, ...).
 * Lockless readers checking AGX_BO_SHARED before accessing bo->prime_fd must
 * acquire bo->flags so ARM64 cannot reorder the bo->prime_fd load ahead of the
 * shared flag. */
static inline bool
agx_bo_is_shared(const struct agx_bo *bo)
{
   return (p_atomic_read(&bo->flags) & AGX_BO_SHARED) != 0;
}

/* Several contexts may do this at the same time. */
static inline void
agx_bo_add_user(struct agx_bo *bo, uint64_t user)
{
   const uint64_t known = p_atomic_read_relaxed(&bo->user);
   if (known == user || known == AGX_BO_SEVERAL_USERS)
      return;

   const uint64_t prev = p_atomic_cmpxchg(&bo->user, 0, user);
   if (prev && prev != user)
      p_atomic_set(&bo->user, AGX_BO_SEVERAL_USERS);
}

static inline bool
agx_bo_has_other_user(struct agx_bo *bo, uint64_t user)
{
   const uint64_t known = p_atomic_read(&bo->user);
   return known && known != user;
}

typedef bool (*agx_bo_alloc_check_fn)(size_t size, void *data);

struct agx_bo *agx_bo_create_checked(struct agx_device *dev, size_t size,
                                     unsigned align, enum agx_bo_flags flags,
                                     const char *label,
                                     agx_bo_alloc_check_fn can_alloc,
                                     void *can_alloc_data);

struct agx_bo *agx_bo_create(struct agx_device *dev, size_t size,
                             unsigned align, enum agx_bo_flags flags,
                             const char *label);
struct agx_bo *agx_bo_create_at(struct agx_device *dev, size_t size,
                                enum agx_bo_flags flags, struct agx_va *va,
                                const char *label);

void agx_bo_reference(struct agx_bo *bo);
void agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *agx_bo_import(struct agx_device *dev, int fd);
/* Which application memory agx_bo_import_host_ptr() takes. */
enum agx_host_ptr_access {
   /* Memory the kernel can pin for writing, bound read-write. */
   AGX_HOST_PTR_WRITABLE,
   /* That, or else memory it can pin for reading, bound read-only. */
   AGX_HOST_PTR_ANY,
   /* Only memory the kernel cannot pin for writing, bound read-only. */
   AGX_HOST_PTR_READ_ONLY,
};

struct agx_bo *agx_bo_import_host_ptr(struct agx_device *dev, void *ptr,
                                      size_t size, unsigned align,
                                      enum agx_host_ptr_access access);
int agx_bo_set_resident(struct agx_device *dev, struct agx_bo *bo, bool keep);
int agx_bo_export(struct agx_device *dev, struct agx_bo *bo);
bool agx_bo_make_shared(struct agx_device *dev, struct agx_bo *bo);

void agx_bo_free(struct agx_device *dev, struct agx_bo *bo);
/* Drain detached cache entries linked via bucket_link, with neither the
 * cache lock nor bo_map_lock held by the caller. */
void agx_bo_cache_free_list(struct agx_device *dev, struct list_head *list);
uint64_t agx_bo_get_g17p_vdm_alias(struct agx_device *dev, struct agx_bo *bo);
struct agx_bo *agx_bo_cache_fetch(struct agx_device *dev, size_t size,
                                  size_t align, uint32_t flags,
                                  const bool dontwait);
bool agx_bo_cache_has(struct agx_device *dev, size_t size, size_t align,
                      uint32_t flags);
void agx_bo_cache_evict_all(struct agx_device *dev);
void agx_bo_cache_start_idle_trim(struct agx_device *dev);
void agx_bo_cache_stop_idle_trim(struct agx_device *dev);
