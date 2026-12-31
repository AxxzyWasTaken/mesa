/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

struct hk_buffer;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_sparse_bo_entry;
struct hk_sparse_va_chunk;

/* Lazy 2-level 4 MiB chunked VA-to-BO page binding table for a tracked
 * single-VA sparse resource (buffer or image plane). Unbound regions allocate
 * zero chunks. */
struct hk_sparse_va_table {
   struct hk_sparse_va_chunk **chunks;
   uint32_t num_chunks;
};

struct hk_sparse_alias_bind_op {
   uint64_t resource_offset;
   uint64_t size;
   struct hk_device_memory *mem;
   uint64_t memory_offset;
};

/* Intrusive per-resource page-range record for a direct non-sparse binding
 * (buffer or image plane) on a VkDeviceMemory, protected by
 * dev->sparse_alias.lock. Embedded directly in hk_buffer and hk_image_plane so
 * ordinary non-sparse allocations perform zero heap allocations. */
struct hk_sparse_direct_bind {
   struct list_head link;
   struct hk_device_memory *mem;
   uint64_t bo_epoch;
   uint32_t first_page;
   uint32_t page_count;
   bool counted_in_bo;
};

/* Device-wide exact tracker for single-VA sparse buffer and sparse image page
 * bindings.
 *
 * Lock order: buffer->ro_shadow_lock (if any) -> sparse_alias.lock.
 * sparse_alias.lock is never held across hk_device_alias_began(),
 * hk_device_opt_img_alias_began(), or dev->dev.ops.bo_bind().
 */
struct hk_sparse_alias {
   bool initialized;
   /* Atomic count of live tracked sparse resources (buffers + image planes);
    * gates zero-overhead fast bypass on ordinary non-sparse direct bind paths. */
   uint32_t active_objects;
   /* Atomic mirror of bo_count; gates zero-overhead fast bypass in
    * hk_FreeMemory() even after all tracked sparse resources are destroyed. */
   uint32_t bo_entries_live;
   /* Atomic mirror of sparse_overflow so buffer creation and bind paths can
    * avoid deferring RO shadows once overflow has occurred. */
   uint32_t overflowed;

   simple_mtx_t lock;
   struct hk_sparse_bo_entry **bo_table;
   uint32_t bo_capacity;
   uint32_t bo_count;
   uint32_t bo_used;
   uint64_t next_bo_epoch;

   /* Sum of writable doubly-mapped BO pages involving at least one non-optimal
    * sparse binding (total >= 2 && rw >= 1 && non_opt >= 1), exact
    * direct-vs-sparse overlapping pages (total >= 1 && direct >= 1), plus
    * conservative whole-BO direct fallbacks mixing sparse and direct binds. */
   uint64_t alias_events;
   /* Sum of writable doubly-mapped BO pages whose sparse bindings are all
    * VK_IMAGE_TILING_OPTIMAL single-VA sparse images (total >= 2 && rw >= 1 &&
    * non_opt == 0). Raises dev->opt_img_alias_live rather than dev->alias_live
    * so pure-SSBO / buffer compute streams and non-sparse image barriers stay
    * free of device-wide FLUSH_MEMORY. */
   uint64_t opt_img_alias_events;
   /* Sum of strictly read-only doubly-mapped BO pages (total >= 2 && rw == 0)
    * created by read-only sampled sparse images (e.g. shared fallback/clear
    * tiles). Raises dev->sparse_ro_img_alias_live rather than dev->alias_live
    * or dev->ro_shadow_writable_live; transfer writes to read-only sparse
    * images self-flush explicitly via sparse_ro_xfer_write. */
   uint64_t ro_alias_events;
   /* Number of in-flight vkQueueBindSparse transactions that unbound or
    * replaced sparse VA slots and have not yet finished kernel VM_BIND. */
   uint32_t pending_unbind_txns;
   bool sparse_alias_raised;
   bool sparse_opt_img_alias_raised;
   bool sparse_ro_alias_raised;
   bool sparse_overflow;
};

void hk_sparse_alias_init(struct hk_sparse_alias *sa);
void hk_sparse_alias_fini(struct hk_sparse_alias *sa);

void hk_sparse_va_table_fini(struct hk_device *dev,
                             struct hk_sparse_va_table *tbl);

/* Returns true if buffer->sparse_va_table was updated, or false if tracker
 * overflow left sparse_va_table unmodified (so a lazy-RO-shadow residency
 * buffer can materialize its RO shadow from the still-exact table first). */
bool hk_sparse_alias_bind_buffer(struct hk_device *dev,
                                 struct hk_buffer *buffer,
                                 const VkSparseBufferMemoryBindInfo *bind,
                                 bool *deferred_drop);
/* Two-phase sparse buffer bind for hk_sparse_buffer_bind_memory():
 * prepare validates/pre-allocates and raises alias_live for any new alias
 * before bo_bind() without mutating buffer->sparse_va_table; commit applies
 * the bind to sparse_va_table only after bo_bind() succeeds; abort releases
 * tentative refs and marks overflow while leaving sparse_va_table intact. */
bool hk_sparse_alias_prepare_buffer(struct hk_device *dev,
                                    struct hk_buffer *buffer,
                                    const VkSparseBufferMemoryBindInfo *bind);
void hk_sparse_alias_commit_buffer(struct hk_device *dev,
                                   struct hk_buffer *buffer,
                                   const VkSparseBufferMemoryBindInfo *bind);
void hk_sparse_alias_abort_buffer(struct hk_device *dev,
                                  struct hk_buffer *buffer,
                                  const VkSparseBufferMemoryBindInfo *bind);
void hk_sparse_alias_bind_ops(struct hk_device *dev,
                              struct hk_sparse_va_table *tbl,
                              uint64_t va_size_B,
                              const struct hk_sparse_alias_bind_op *ops,
                              uint32_t op_count,
                              const struct hk_image *image,
                              bool *deferred_drop);
/* Promote a lazy-storage sparse image from sparse_ro_only == 1 to writable
 * (0) under sparse_alias.lock on first application STORAGE_IMAGE descriptor
 * write, upgrading any already-bound shared tiles to opt_img_alias_live or
 * alias_live and patching live command buffers before returning. */
void hk_sparse_alias_promote_image_rw(struct hk_device *dev,
                                      struct hk_image *image);
void hk_sparse_alias_commit_drop(struct hk_device *dev);
void hk_sparse_alias_mark_overflow(struct hk_device *dev, bool had_pending_txn);

/* Collect coalesced read-only shadow VM_BIND ops for every currently bound
 * page of a tracked single-VA sparse residency buffer, taking a reference on
 * each referenced BO (appended to refs for the caller to unreference after
 * bo_bind()). Returns false on host allocation failure. */
bool hk_sparse_alias_collect_ro_binds(struct hk_device *dev,
                                      const struct hk_buffer *buffer,
                                      uint64_t ro_addr, uint64_t vma_size_B,
                                      struct util_dynarray *ops,
                                      struct util_dynarray *refs);

void hk_sparse_alias_bind_direct(struct hk_device *dev,
                                 struct hk_sparse_direct_bind *bind,
                                 struct hk_device_memory *mem,
                                 uint64_t offset_B, uint64_t size_B);
void hk_sparse_alias_unbind_direct(struct hk_device *dev,
                                   struct hk_sparse_direct_bind *bind);
void hk_sparse_alias_note_direct_bind(struct hk_device *dev,
                                      struct hk_device_memory *mem);
void hk_sparse_alias_memory_free(struct hk_device *dev,
                                 struct hk_device_memory *mem);
