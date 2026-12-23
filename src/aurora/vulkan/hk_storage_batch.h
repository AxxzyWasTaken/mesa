/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "aurora/layout/layout.h"

/* Which in-place decompressions and metadata resets may run side by side.
 *
 * A launch of either kernel reads and writes the body and the compression
 * metadata of the layers of one mip level, and nothing else that another such
 * launch writes. Levels and layers of one layout occupy separate bytes, so
 * launches on different ones need neither an ordering record nor a cache flush
 * between them, as the layers of one layered launch have none. A single flush
 * behind the last launch publishes all of them.
 *
 * Launches that share a level and layer do depend on each other: a reset
 * behind a decompression would discard the metadata it decodes, and a second
 * decompression would decode a body the first has already rewritten. So do
 * launches on two images whose memory overlaps. */
#define HK_STORAGE_BATCH_MAX_OPS 32

struct hk_storage_batch_op {
   const struct ail_layout *layout;
   uint64_t base;
   uint32_t level, layer, layer_count;
};

/* The launches since the last flush. Zero-initialize. The layouts must outlive
 * the batch. */
struct hk_storage_batch {
   struct hk_storage_batch_op ops[HK_STORAGE_BATCH_MAX_OPS];
   uint32_t count;
};

static inline bool
hk_storage_batch_ops_disjoint(const struct hk_storage_batch_op *a,
                              const struct hk_storage_batch_op *b)
{
   /* Bytes of padding may differ between copies of one layout, which only
    * falls back to comparing the whole allocations. */
   if (a->base != b->base ||
       (a->layout != b->layout &&
        memcmp(a->layout, b->layout, sizeof(*a->layout)) != 0)) {
      return a->base + a->layout->size_B <= b->base ||
             b->base + b->layout->size_B <= a->base;
   }

   return a->level != b->level ||
          (uint64_t)a->layer + a->layer_count <= b->layer ||
          (uint64_t)b->layer + b->layer_count <= a->layer;
}

/* Adds a launch. Returns whether it may run beside every launch of the batch;
 * if not, the caller flushes before it, and the batch starts over with it. */
static inline bool
hk_storage_batch_add(struct hk_storage_batch *batch,
                     const struct hk_storage_batch_op *op)
{
   bool disjoint = batch->count < HK_STORAGE_BATCH_MAX_OPS;

   for (uint32_t i = 0; disjoint && i < batch->count; ++i)
      disjoint = hk_storage_batch_ops_disjoint(&batch->ops[i], op);

   if (!disjoint)
      batch->count = 0;

   batch->ops[batch->count++] = *op;
   return disjoint;
}
