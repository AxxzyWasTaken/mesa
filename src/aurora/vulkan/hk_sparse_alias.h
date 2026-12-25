/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

struct hk_buffer;
struct hk_device;
struct hk_device_memory;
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

/* Device-wide exact tracker for single-VA sparse buffer and sparse image page
 * bindings.
 *
 * Lock order: buffer->ro_shadow_lock (if any) -> sparse_alias.lock.
 * sparse_alias.lock is never held across hk_device_alias_began() or
 * dev->dev.ops.bo_bind().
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

   /* Sum of doubly-mapped BO pages (refs >= 2) plus BOs mixing sparse and
    * non-sparse direct bindings. */
   uint64_t alias_events;
   /* Number of in-flight vkQueueBindSparse transactions that unbound or
    * replaced sparse VA slots and have not yet finished kernel VM_BIND. */
   uint32_t pending_unbind_txns;
   bool sparse_alias_raised;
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
void hk_sparse_alias_bind_ops(struct hk_device *dev,
                              struct hk_sparse_va_table *tbl,
                              uint64_t va_size_B,
                              const struct hk_sparse_alias_bind_op *ops,
                              uint32_t op_count,
                              bool *deferred_drop);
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

void hk_sparse_alias_note_direct_bind(struct hk_device *dev,
                                      struct hk_device_memory *mem);
void hk_sparse_alias_memory_free(struct hk_device *dev,
                                 struct hk_device_memory *mem);
