/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_device.h"
#include "hk_private.h"

#include "aurora/lib/agx_bo.h"
#include "vk_device_memory.h"

#include "util/list.h"
#include "util/rb_tree.h"
#include "util/simple_mtx.h"

struct hk_buffer;
struct hk_device;
struct hk_image;
struct hk_image_plane;
struct hk_queue;

/* What a shader can write in a memory object through a binding it is given:
 * the BO byte ranges of the buffers and storage images bound there. A range
 * is never taken out again, and ranges that touch are kept as one. Guarded
 * by this memory object's lock (hk_device_memory_note_binding()). */
#define HK_MEMORY_SHADER_RANGES 16

struct hk_memory_shader_reach {
   simple_mtx_t lock;
   /* More ranges than are kept: the whole memory. */
   bool all;
   /* A binding maps the memory at a GPU address that is not the memory's
    * own. */
   bool other_address;
   uint8_t count;
   struct {
      uint64_t lo, hi;
   } ranges[HK_MEMORY_SHADER_RANGES];
};

enum hk_cover_phys_cause {
   HK_COVER_PHYS_SHADER     = 1u << 0,
   HK_COVER_PHYS_TRACE_RAYS = 1u << 1,
   HK_COVER_PHYS_AS         = 1u << 2,
   HK_COVER_PHYS_DESC       = 1u << 3,
   HK_COVER_PHYS_XFB        = 1u << 4,
   HK_COVER_PHYS_COPY_MEM   = 1u << 5,
};

enum hk_cover_write_cause {
   HK_COVER_WRITE_USAGE = 1,
   HK_COVER_WRITE_BIND,
   HK_COVER_WRITE_SPARSE,
   HK_COVER_WRITE_COPY,
   HK_COVER_WRITE_FILL,
   HK_COVER_WRITE_UPDATE,
   HK_COVER_WRITE_MARKER,
   HK_COVER_WRITE_QUERY,
   HK_COVER_WRITE_STORAGE,
   HK_COVER_WRITE_XFB,
   HK_COVER_WRITE_BDA,
   HK_COVER_WRITE_OOM,
   HK_COVER_WRITE_IMAGE,
};

/* Immutable upload snapshots and write-only markers owned by the allocation.
 * A submit, command buffer copy list, or active reader holds a temporary
 * reference because the allocation may reclaim or free shadows at any time. */
#define HK_COVER_COPY_MAX            (256 * 1024)
#define HK_COVER_SMALL_COPY_MAX      256
#define HK_COVER_DEVICE_BUDGET       (8 * 1024 * 1024)
#define HK_COVER_SHADOW_BUDGET       (256 * 1024)
#define HK_COVER_SMALL_SHADOW_BUDGET (128 * 1024)
#define HK_COVER_LARGE_SHADOW_MAX    64
#define HK_COVER_SMALL_SHADOW_MAX    1024
struct hk_cover_shadow {
   struct hk_cover_shadow *next, *submit_next, *claim_next;
   struct hk_device *dev;
   struct hk_queue *writer; /* Under shader_reach.lock. */
   uint64_t offset;
   uint64_t writer_point; /* Released before finished; 0 if unknown/untracked. */
   uint32_t size, refs;
   bool claimed, ready, transient;
   bool finished; /* Atomic. True once the claiming submit returned VK_SUCCESS. */
   bool abandoned; /* Atomic. True once the recording CB released its ref. */
   bool used_by_cover; /* Atomic. Hint to prefer evicting unused uploads first. */
   bool marker; /* Ordered transfer with no known bytes. */
   bool rewritten; /* Only the writing queue may consume until retired. */
   bool invalid; /* Sticky under shader_reach.lock, even before publication. */
   uint32_t cmd_index, copy_index; /* Only read on the preparing queue. */
   uint8_t data[];
};

static inline void
hk_cover_shadow_unref(struct hk_cover_shadow *shadow)
{
   if (p_atomic_dec_zero(&shadow->refs)) {
      p_atomic_add(&shadow->dev->cover_shadow_bytes,
                   -(int)(sizeof(*shadow) + (shadow->marker ? 0 : shadow->size)));
      free(shadow);
   }
}

/* The byte range [lo, hi) as a key of the bind interval trees, in 16 byte
 * units. This only selects candidates: a unit can be shared by neighbours and
 * ranges past 32 GiB saturate, so compare the exact bytes afterwards. */
static inline struct uinterval
hk_va_bind_units(uint64_t lo, uint64_t hi)
{
   return (struct uinterval){
      .start = MIN2(lo >> 4, INT32_MAX),
      .end = MIN2((hi - 1) >> 4, INT32_MAX),
   };
}

/* GPU addresses whose bytes can have another GPU address in this device: a
 * buffer with an address of its own (hk_buffer::va: sparse, or capture/replay),
 * or memory that is imported or can be exported. Comparing addresses finds
 * every overlap only between memory outside these ranges, as
 * hk_copy_buffer_has_one_address() says of a buffer. For commands that name
 * memory by address alone. What a sparse buffer is bound to does not matter,
 * so a bind after recording changes nothing. */
struct hk_alias_range {
   struct rb_node node;
   uint64_t start;
   uint64_t end; /* 0 while not in hk_device::alias_ranges */
};

struct hk_device_memory {
   struct vk_device_memory vk;

   struct agx_bo *bo;

   void *map;

   /* map is this object's own mapping of map_size bytes rather than the
    * BO's shared one: the BO may be aliased by other memory objects or placed
    * at an application-reserved virtual address. */
   size_t map_size;
   bool map_owned;
   /* Fallback for backends without bo_mmap_independent: map lives in bo->_map
    * at an application-reserved placed address and must be unmapped before the
    * BO returns to the BO cache on vkFreeMemory. */
   bool map_placed;

   /* The mapping host image copies go through (hk_device_memory_copy_map()),
    * NULL until the first copy. It covers the whole BO and lives until
    * vkFreeMemory. */
   void *copy_map;

   /* Residency preference the kernel accepted (memory priority 1.0). */
   bool keep_resident;

   /* An untracked import the GPU may write that another import can map at a
    * second address too (fd/dma-buf, or a writable host import under the
    * static M5 rule): counted in hk_device::va_alias_resources while it lives. */
   bool alias_import;

   /* A host import tracked in hk_device::host_alias.imports; counts in
    * hk_device::va_alias_resources (and hk_device::alias_live with
    * host_alias.dynamic) only while it may alias. */
   bool host_alias_tracked;
   /* True if this tracked host import's backing could alias an fd/dma-buf
    * import (counted in hk_device::host_alias.fd_aliasable_host_imports). */
   bool host_fd_aliasable;
   /* An fd or dma-buf import. Under host_alias.scoped_fd, non-BDA imports
    * stay scoped (alias_fd_scoped, counted in host_alias.scoped_fd_live) and
    * promote atomically to alias_fd_global (holding one ref in alias_live) if
    * bound to BDA/descriptor-buffer/sparse/AS or written into a UAB set. */
   bool alias_fd;
   bool alias_fd_scoped;
   uint32_t alias_fd_global;

   /* Protected by dev->sparse_alias.lock: true once this memory's non-sparse
    * binding has been counted in its BO's whole_bo_direct_binds (conservative
    * whole-BO fallback when per-page direct range tracking is unavailable). */
   bool sparse_direct_bind_counted;
   /* Protected by dev->sparse_alias.lock: epoch of the hk_sparse_bo_entry
    * where this memory object is currently counted in mem_owner_count
    * (0 when not registered on any live entry). */
   uint64_t sparse_bo_owner_epoch;
   /* Protected by dev->sparse_alias.lock: live exact page-range direct binds
    * (hk_sparse_direct_bind::link) on this allocation. sparse_direct_bind_live
    * is an atomic count gating fast bypass in hk_FreeMemory();
    * sparse_direct_ever_tracked is set atomically before has_buffer_binding /
    * has_direct_image_binding so sparse binds fall back fail-closed only when
    * an allocation received an untracked direct bind. */
   struct list_head sparse_direct_binds;
   uint32_t sparse_direct_bind_live;
   bool sparse_direct_ever_tracked;

   /* Dedicated buffer handle from VkMemoryDedicatedAllocateInfo, if any.
    * Per VUID-vkBindBufferMemory-memory-01508, no other buffer or image may
    * be bound to this memory object. */
   VkBuffer dedicated_buffer;

   struct rb_node cover_node;
   uint64_t cover_size;
   /* Sticky across all buffer lifetimes on this allocation. */
   uint8_t cover_gpu_written; /* enum hk_cover_write_cause, or 0 */
   bool cover_notes;
   /* Sorted, disjoint byte intervals under shader_reach.lock. */
   struct util_dynarray cover_writes;
   /* Coalesced sorted byte intervals of hardware-retired shadows reclaimed
    * from cover_shadows (same lock). Prevents host-visible allocations from
    * falling through to a stale CPU mapping and preserves rewritten tracking
    * for reclaimed ranges. */
   struct util_dynarray cover_retired_ranges;
   struct hk_cover_shadow *cover_shadows; /* Same lock. */
   bool cover_transient; /* Atomic. Host-visible copy destinations in this BO. */
   bool cover_private; /* Only a shadow can supply bytes, never a CPU map. */
   const char *cover_reject; /* Immutable after insertion in cover_inputs. */
   bool cover_bda;
   bool cover_image_ranges; /* Atomic. Direct image planes recorded by range. */
   bool cover_mapped; /* Atomic. The application mapping itself can move. */

   /* Atomic flags tracking whether an image or buffer has ever been bound to
    * this memory object. has_image_binding covers both direct images and
    * sparse image binds (for qcopy/sync aliasing); has_direct_image_binding
    * covers only direct non-sparse image bindings (via hk_BindImageMemory2 /
    * AX03) so canonical 1:1 sparse binds on a shared sparse tile heap do not
    * look like direct+sparse mixing. has_buffer_binding covers all direct
    * buffer bindings (including TRANSFER_DST-only clear buffers) for sparse
    * VA-alias tracking; has_non_clear_buffer_binding excludes pure
    * VK_BUFFER_USAGE_TRANSFER_DST_BIT buffers, which cannot be read by shaders
    * or transfer sources. */
   bool has_image_binding;
   bool has_direct_image_binding;
   bool has_buffer_binding;
   bool has_non_clear_buffer_binding;

   /* Set atomically before any sparse buffer, image tile or opaque bind
    * maps this allocation at another GPU address. Never cleared on unbind.
    */
   bool has_sparse_binding;

   /* Atomic flags tracking whether any GPU-readable buffer (usage outside
    * VK_BUFFER_USAGE_TRANSFER_DST_BIT) or any query-copy destination buffer
    * has been bound/used on this memory object. Only updated when
    * hk_device::host_qcopy_enabled is true.
    *
    * Multi-usage host-coherent readback slabs (e.g. TRANSFER_DST |
    * TRANSFER_SRC | SHADER_DEVICE_ADDRESS) stay eligible for host_qcopy until
    * an image, sparse alias, disallowed usage, non-transfer GPU binding
    * (descriptor/VB/IB/indirect/conditional/XFB), or a real GPU read/write
    * conflict permanently demotes the memory (qcopy_gpu_conflict_demoted). */
   bool has_gpu_readable_binding;
   bool has_qcopy_dst_binding;
   bool has_qcopy_disallowed_usage;
   bool qcopy_bda_queried;
   uint64_t qcopy_bda_query_seq;
   bool qcopy_unflushed_gpu_write;
   bool qcopy_gpu_conflict_demoted;
   uint64_t qcopy_dst_bind_gen;
   uint32_t qcopy_clean_offloads;
   uint32_t qcopy_bda_conflict_streak;
   uint32_t qcopy_bda_conflicts;
   bool qcopy_dst_watched;

   /* Live non-disjoint optimal images and non-sparse buffers bound to this
    * memory object, as interval trees of hk_image::va_bind_node and
    * hk_buffer::va_bind_node (see hk_va_bind_units()), guarded by
    * hk_device::image_va_binds_lock.
    * has_image_va_binds / has_buffer_va_binds are set atomically on first
    * tracked bind so untracked memory objects skip the lock in hk_FreeMemory(). */
   struct rb_tree image_va_binds;
   struct rb_tree buffer_va_binds;
   bool has_image_va_binds;
   bool has_buffer_va_binds;
   bool image_va_binds_all_aliased;
   bool buf_va_binds_all_aliased;
   /* Bitmask of enum hk_img_dim_bits ever bound to this memory object
    * (HK_IMG_DIM_2D is also set when image_va_binds_all_aliased becomes true),
    * guarded by hk_device::image_va_binds_lock. */
   uint8_t bound_image_dims;
   /* True when allocated from a VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT type
    * (immutable after hk_AllocateMemory). */
   bool host_visible;

   /* Atomic counters, live binding lists, and 128B-quantized byte-range interval
    * trees for linear-shader-image / buffer memory-alias tracking, guarded by
    * hk_device::linear_alias_lock.
    * linear_image_buffer_aliased is true while this memory contributes +1 to
    * hk_device::live_linear_image_buffer_aliases (at least one bound buffer
    * overlaps at least one bound linear shader image, or either side is
    * unbounded/sparse). */
   uint32_t bound_buffers;
   uint32_t bound_linear_shader_images;
   uint32_t linear_alias_unbounded_buffers;
   uint32_t linear_alias_unbounded_images;
   bool linear_image_buffer_aliased;
   bool sparse_buffer_bound;
   struct list_head linear_alias_buffers;
   struct list_head linear_alias_images;
   struct rb_tree linear_alias_buf_tree;
   struct rb_tree linear_alias_img_tree;

   struct hk_memory_shader_reach shader_reach;

   struct hk_alias_range alias_range;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

/* Promotes an individual fd/dma-buf memory allocation from scoped tracking to
 * device-wide alias_live (idempotent, thread-safe). */
static inline void
hk_device_memory_promote_alias_fd(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem || !mem->alias_fd || !dev->host_alias.dynamic)
      return;
   if (__atomic_load_n(&mem->alias_fd_global, __ATOMIC_ACQUIRE))
      return;
   bool first = false;
   simple_mtx_lock(&dev->host_alias.lock);
   if (!__atomic_load_n(&mem->alias_fd_global, __ATOMIC_RELAXED)) {
      first = hk_device_alias_add(dev, 1);
      __atomic_store_n(&mem->alias_fd_global, 1, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->host_alias.lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
}

void hk_alias_range_add(struct hk_device *dev, struct hk_alias_range *range,
                        uint64_t start, uint64_t size);
void hk_alias_range_remove(struct hk_device *dev, struct hk_alias_range *range);
/* Whether [start, end) reaches such a range. Call with
 * hk_device::alias_ranges.lock held. */
bool hk_alias_ranges_overlap_locked(struct hk_device *dev, uint64_t start,
                                    uint64_t end);

/* The device address of the start of the memory object */
static inline uint64_t
hk_device_memory_addr(const struct hk_device_memory *mem)
{
   return mem->bo->va->addr;
}

/* Only the WC and CPU-writeback memory types are coherent. GPU_CACHED
 * denotes the private, non-host-visible PTE mode (hk_MapMemory2KHR). */
static inline const char *
hk_cover_memory_reject(const struct hk_device_memory *mem,
                       VkMemoryPropertyFlags flags)
{
   const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   const bool private_bo = flags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT &&
                           (mem->bo->flags & AGX_BO_GPU_CACHED);
   if (!private_bo && (flags & coherent) != coherent)
      return "not_host_coherent";
   if (mem->vk.alloc_flags & ~(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                               VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT))
      return "alloc_flags";
   if (mem->vk.import_handle_type || mem->vk.export_handle_types ||
       mem->vk.host_ptr || mem->alias_fd || mem->alias_import ||
       mem->host_alias_tracked)
      return "external";
   if (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR |
                         AGX_BO_READONLY))
      return "bo_flags";
   if (!private_bo && (mem->bo->flags & AGX_BO_GPU_CACHED))
      return "bo_flags";
   return NULL;
}

struct hk_cover_copy_note {
   uint64_t size, src_copy_size;
   uintptr_t owner; /* Diagnostic identity only, never dereferenced. */
   const char *reason, *src_reason;
};
struct hk_cover_copy_note hk_cover_copy_detail(struct hk_device_memory *mem,
                                                uint64_t offset, uint64_t size);
void hk_cover_note_range_ex(struct hk_device_memory *mem, uint64_t offset,
                            uint64_t size, enum hk_cover_write_cause cause,
                            struct hk_cover_copy_note copy);
void hk_cover_note_range(struct hk_device_memory *mem, uint64_t offset,
                         uint64_t size, enum hk_cover_write_cause cause);
const char *hk_cover_range_miss(struct hk_device_memory *mem, uint64_t offset,
                                uint64_t size);
bool hk_cover_range_fully_written_locked(const struct hk_device_memory *mem,
                                         uint64_t offset, uint64_t size);
bool hk_cover_retired_range_note_locked(struct hk_device_memory *mem,
                                        uint64_t offset, uint64_t size);
bool hk_cover_retired_range_overlaps_locked(const struct hk_device_memory *mem,
                                            uint64_t offset, uint64_t size);
void hk_cover_address_write_ex(struct hk_device *dev, uint64_t addr,
                               uint64_t size, bool tail,
                               bool require_mmap_independent,
                               enum hk_cover_phys_cause cause);
void hk_cover_address_write(struct hk_device *dev, uint64_t addr, uint64_t size);

static inline void
hk_cover_note_physical_write(struct hk_device *dev,
                             enum hk_cover_phys_cause cause)
{
   if (!dev)
      return;
   __atomic_fetch_or(&dev->cover_physical_writes_causes, (uint32_t)cause,
                     __ATOMIC_RELAXED);
   p_atomic_set(&dev->cover_physical_writes, true);
}

static inline void
hk_cover_address_write_tail(struct hk_device *dev, uint64_t addr,
                            enum hk_cover_phys_cause cause)
{
   hk_cover_address_write_ex(dev, addr, 0, true, false, cause);
}

static inline void
hk_cover_note_write(struct hk_device_memory *mem, enum hk_cover_write_cause cause)
{
   if (mem && !p_atomic_read(&mem->cover_gpu_written))
      p_atomic_cmpxchg(&mem->cover_gpu_written, 0, cause);
}

static inline int
hk_cover_input_compare(const struct rb_node *node, const void *key)
{
   const struct hk_device_memory *mem =
      rb_node_data(struct hk_device_memory, node, cover_node);
   const uint64_t addr = *(const uint64_t *)key;
   const uint64_t base = hk_device_memory_addr(mem);
   return addr < base ? -1 : (addr - base >= mem->cover_size);
}

static inline int
hk_cover_input_order(const struct rb_node *a, const struct rb_node *b)
{
   const uint64_t addr = hk_device_memory_addr(
      rb_node_data(struct hk_device_memory, b, cover_node));
   return hk_cover_input_compare(a, &addr);
}

void *hk_device_memory_copy_map(struct hk_device_memory *mem);
uint64_t hk_device_memory_note_qcopy_dst_use(struct hk_device *dev,
                                             struct hk_device_memory *mem);
void hk_device_memory_unwatch_qcopy_dst(struct hk_device *dev,
                                        struct hk_device_memory *mem);
void hk_device_memory_note_qcopy_gpu_bound(struct hk_device *dev,
                                           struct hk_device_memory *mem);
void hk_device_memory_note_qcopy_gpu_bound_addr(struct hk_device *dev,
                                                uint64_t addr);
void hk_device_memory_note_qcopy_bda_queried(struct hk_device *dev,
                                             struct hk_device_memory *mem);

void hk_device_memory_init_linear_alias(struct hk_device_memory *mem);
void hk_device_memory_note_buffer_bind_range(struct hk_device *dev,
                                             struct hk_device_memory *mem,
                                             struct hk_buffer *buffer,
                                             uint64_t offset, uint64_t size);
void hk_device_memory_note_buffer_bind(struct hk_device *dev,
                                       struct hk_device_memory *mem,
                                       struct hk_buffer *buffer);
void hk_device_memory_note_buffer_destroy(struct hk_device *dev,
                                          struct hk_buffer *buffer);
void hk_device_memory_note_sparse_buffer_bind(struct hk_device *dev,
                                              struct hk_device_memory *mem);
void hk_device_memory_note_linear_image_create(struct hk_device *dev,
                                               struct hk_image *image,
                                               bool conservative_untracked);
void hk_device_memory_note_linear_image_bind(struct hk_device *dev,
                                             struct hk_device_memory *mem,
                                             struct hk_image *image,
                                             uint8_t slot);
void hk_device_memory_note_linear_image_destroy(struct hk_device *dev,
                                                struct hk_image *image);
void hk_device_memory_note_free_linear_alias(struct hk_device *dev,
                                             struct hk_device_memory *mem);

void hk_device_memory_note_binding(struct hk_device_memory *mem, uint64_t lo,
                                   uint64_t hi, bool other_address);
bool hk_device_memory_writes_are_recorded(struct hk_device_memory *mem,
                                          uint64_t lo, uint64_t hi,
                                          bool shaders);
bool hk_zclear_device_enabled(const struct hk_device *dev);

/* The free system memory vkAllocateMemory keeps, max(1 GiB, 2% of RAM). */
uint64_t hk_memory_reserve(void);

extern const VkExternalMemoryProperties hk_opaque_fd_mem_props;
extern const VkExternalMemoryProperties hk_dma_buf_mem_props;
extern const VkExternalMemoryProperties hk_host_ptr_mem_props;
