/*
 * Copyright 2023 Asahi Lina
 * SPDX-License-Identifier: MIT
 */

#include "agx_scratch.h"
#include "libagx/helper.h"
#include "agx_bo.h"
#include "libagx_shaders.h"

#define AGX_ADDR_SHIFT        8
#define AGX_THREADS_PER_GROUP 32
#define AGX_SPILL_UNIT_DWORDS 8u

// FIXME: What is the actual value here? Seems to be 96 + 8 or so?
#define AGX_MAX_SUBGROUPS_PER_CORE 128

// Unknown if this goes higher.
#define AGX_MAX_SCRATCH_BLOCK_LOG4 6
#define AGX_MAX_SCRATCH_DWORDS                                                 \
   ((AGX_SPILL_UNIT_DWORDS << (2 * AGX_MAX_SCRATCH_BLOCK_LOG4)) * 4u)

struct spill_size {
   uint32_t log4_bsize;
   uint32_t count;
};

static struct spill_size
agx_scratch_get_spill_size(unsigned dwords)
{
   if (!dwords) {
      return (struct spill_size){0, 0};
   }
   assert(dwords <= AGX_MAX_SCRATCH_DWORDS && "Scratch size too large");
   if (dwords > AGX_MAX_SCRATCH_DWORDS)
      dwords = AGX_MAX_SCRATCH_DWORDS;

   unsigned log4 =
      util_logbase2(DIV_ROUND_UP(dwords, AGX_SPILL_UNIT_DWORDS)) / 2;
   if (log4 > AGX_MAX_SCRATCH_BLOCK_LOG4) {
      // Max size case (4 blocks)
      assert(log4 == (AGX_MAX_SCRATCH_BLOCK_LOG4 + 1));
      return (struct spill_size){AGX_MAX_SCRATCH_BLOCK_LOG4, 4};
   }

   unsigned blocks = DIV_ROUND_UP(dwords, AGX_SPILL_UNIT_DWORDS << (2 * log4));
   if (blocks == 4 && log4 < AGX_MAX_SCRATCH_BLOCK_LOG4) {
      // Non max size 4 block case, shift to next log4 unit for consistency.
      log4++;
      blocks = 1;
   }

   return (struct spill_size){log4, blocks};
}

unsigned
agx_scratch_get_bucket(uint32_t dwords)
{
   /* For debugging/analysis purposes, scratch allocation sizes are
    * divided into buckets. Since we only allocate a single global
    * worst-case scratch buffer, these buckets do not have any meaning
    * for the actual allocation mechanism. They are only used to log
    * allocation sizes. We just use a simple log2 of the size here.
    */

   if (!dwords)
      return 0;
   if (dwords > AGX_MAX_SCRATCH_DWORDS)
      return AGX_SPILL_SIZE_BUCKETS - 1;

   return MIN2(
      AGX_SPILL_SIZE_BUCKETS - 1,
      1 + util_logbase2_ceil(DIV_ROUND_UP(dwords, AGX_SPILL_UNIT_DWORDS)));
}

#ifndef SCRATCH_DEBUG_CORES
static bool
agx_scratch_core_present(const struct agx_device *dev, unsigned core_id,
                         bool *done)
{
   const unsigned raw_cores = dev->params.num_cores_per_cluster;
   if (!raw_cores) {
      *done = true;
      return false;
   }

   const unsigned max_clusters =
      MIN2(dev->params.num_clusters_total,
           (unsigned)ARRAY_SIZE(dev->params.core_masks));
   const unsigned cores_per_cluster =
      raw_cores > (1u << 30) ? (1u << 30) : util_next_power_of_two(raw_cores);
   const unsigned cluster = core_id / cores_per_cluster;
   const unsigned core = core_id % cores_per_cluster;

   if (cluster >= max_clusters) {
      *done = true;
      return false;
   }

   return core < raw_cores && core < 64 &&
          (dev->params.core_masks[cluster] & BITFIELD64_BIT(core)) != 0;
}

static unsigned
agx_scratch_count_cores(const struct agx_device *dev)
{
   if (!dev)
      return 0;

   unsigned num_cores = 0;
   for (unsigned core_id = 0; core_id < AGX_MAX_CORE_ID; core_id++) {
      bool done = false;
      if (agx_scratch_core_present(dev, core_id, &done))
         num_cores++;
      if (done)
         break;
   }
   return num_cores;
}
#endif

static bool
agx_scratch_realloc(struct agx_scratch *scratch)
{
   if (!scratch || !scratch->dev || !scratch->size_dwords ||
       scratch->size_dwords > AGX_MAX_SCRATCH_DWORDS || !scratch->subgroups)
      return false;

#ifdef SCRATCH_DEBUG_CORES
   const unsigned expected_cores = SCRATCH_DEBUG_CORES;
#else
   const unsigned expected_cores = agx_scratch_count_cores(scratch->dev);
#endif
   if (!expected_cores || expected_cores > AGX_MAX_CORE_ID)
      return false;

   struct spill_size size = agx_scratch_get_spill_size(scratch->size_dwords);

   if (scratch->dev->debug & AGX_DBG_SCRATCH)
      fprintf(stderr, "Scratch realloc: %d (%d:%d) x %d\n",
              scratch->size_dwords, size.log4_bsize, size.count,
              scratch->subgroups);

   unsigned block_dwords = AGX_SPILL_UNIT_DWORDS << (2 * size.log4_bsize);
   size_t block_size_bytes =
      (size_t)(AGX_THREADS_PER_GROUP * 4) * block_dwords;

   if (scratch->dev->debug & AGX_DBG_SCRATCH)
      fprintf(stderr, "Block size: 0x%zx bytes (%d)\n", block_size_bytes,
              size.log4_bsize);

   unsigned block_count = size.count;

   if (scratch->dev->debug & AGX_DBG_SCRATCH)
      fprintf(stderr, "Block count: %d\n", block_count);

   size_t core_alloc = block_size_bytes * block_count * scratch->subgroups;

   size_t header_size = sizeof(struct agx_helper_header);

   size_t blocklist_off = header_size;
   size_t blocklist_core_size =
      scratch->subgroups * sizeof(struct agx_helper_block);
   size_t blocklist_size = blocklist_core_size * expected_cores;
   size_t meta_alloc = header_size + blocklist_size;

   size_t all_cores_alloc = 0;
   if (__builtin_mul_overflow(core_alloc, (size_t)expected_cores,
                              &all_cores_alloc))
      return false;

#ifdef SCRATCH_DEBUG
   const bool split_blocks = false;
#else
   const bool split_blocks = agx_has_gpu_cached_binds(scratch->dev);
#endif

   /* Scratch BOs are large and require high block-size alignment (up to 4 MiB),
    * so caching them on growth or idle trim keeps tens to hundreds of MiB
    * pinned in the BO cache without realistic reuse. Bypass the cache so
    * unreferencing returns pages immediately once no GPU work can read them.
    * When GPU-cached binds are available, split the GPU-only spill blocks into
    * a separate AGX_BO_GPU_CACHED BO so USC register spills stay in GPU L2 +
    * SLC while the small CPU-written header/blocklist remains uncached. */
   unsigned flags = AGX_BO_NO_CACHE;
#ifdef SCRATCH_DEBUG
   flags |= AGX_BO_WRITEBACK;
#endif
   struct agx_bo *buf = NULL;
   struct agx_bo *blocks_bo = NULL;
   void *map = NULL;
   uint64_t blocks_gpu = 0;
   size_t clear_bytes = 0;
#ifdef SCRATCH_DEBUG
   size_t blocks_off = 0;
#endif

   if (split_blocks) {
      buf = agx_bo_create(scratch->dev, meta_alloc, 0, flags, "Scratch");
      if (!buf)
         return false;

      map = agx_bo_map(buf);
      if (!map || !buf->va || buf->va->addr > UINT64_MAX - meta_alloc) {
         agx_bo_unreference(scratch->dev, buf);
         return false;
      }

      blocks_bo = agx_bo_create(scratch->dev, all_cores_alloc, block_size_bytes,
                                flags | AGX_BO_GPU_CACHED, "Scratch blocks");
      if (!blocks_bo || !blocks_bo->va ||
          blocks_bo->va->addr > UINT64_MAX - all_cores_alloc) {
         if (blocks_bo)
            agx_bo_unreference(scratch->dev, blocks_bo);
         agx_bo_unreference(scratch->dev, buf);
         return false;
      }

      blocks_gpu = blocks_bo->va->addr;
      clear_bytes = meta_alloc;
   } else {
      const size_t inline_blocks_off = align(meta_alloc, block_size_bytes);
      size_t total_alloc = 0;
      if (__builtin_add_overflow(inline_blocks_off, all_cores_alloc,
                                 &total_alloc))
         return false;

      buf = agx_bo_create(scratch->dev, total_alloc, block_size_bytes, flags,
                          "Scratch");
      if (!buf)
         return false;

      map = agx_bo_map(buf);
      if (!map || !buf->va || buf->va->addr > UINT64_MAX - total_alloc) {
         agx_bo_unreference(scratch->dev, buf);
         return false;
      }

      blocks_gpu = buf->va->addr + inline_blocks_off;
      clear_bytes = inline_blocks_off;
#ifdef SCRATCH_DEBUG
      blocks_off = inline_blocks_off;
#endif
   }

   const uint64_t blocks_end_gpu = blocks_gpu + all_cores_alloc - 1;
   if ((blocks_gpu & (block_size_bytes - 1)) != 0 ||
       (blocks_end_gpu >> AGX_ADDR_SHIFT) > UINT32_MAX) {
      if (blocks_bo)
         agx_bo_unreference(scratch->dev, blocks_bo);
      agx_bo_unreference(scratch->dev, buf);
      return false;
   }

   memset(map, 0, clear_bytes);

   struct agx_helper_header *hdr = map;

   uint64_t blocklist_gpu = buf->va->addr + blocklist_off;
   struct agx_helper_block *blocklist_base =
      (struct agx_helper_block *)((uint8_t *)map + blocklist_off);
   struct agx_helper_block *blocklist_cpu = blocklist_base;
#ifdef SCRATCH_DEBUG
   bool core_present[AGX_MAX_CORE_ID] = {0};
#endif

   hdr->subgroups = scratch->subgroups;

   unsigned num_cores = 0;
   unsigned core_id;
   for (core_id = 0; core_id < AGX_MAX_CORE_ID; core_id++) {
#ifndef SCRATCH_DEBUG_CORES
      bool done = false;
      if (!agx_scratch_core_present(scratch->dev, core_id, &done)) {
         if (done)
            break;
         continue;
      }
#endif
      assert(num_cores < expected_cores);
      num_cores++;
#ifdef SCRATCH_DEBUG
      core_present[core_id] = true;
#endif

      hdr->cores[core_id].blocklist = blocklist_gpu;

      for (unsigned sg = 0; sg < scratch->subgroups; sg++) {
         uint32_t mask = BITFIELD_MASK(size.log4_bsize + 1);
         assert(!(blocks_gpu & (block_size_bytes - 1)));

         uint32_t base = (uint32_t)(blocks_gpu >> AGX_ADDR_SHIFT);
         uint32_t stride = (uint32_t)(block_size_bytes >> AGX_ADDR_SHIFT);
         blocklist_cpu[sg].blocks[0] = mask | base;
         for (unsigned block = 1; block <= 3; block++) {
            if (block_count >= (block + 1))
               blocklist_cpu[sg].blocks[block] = 1 | (base + block * stride);
            else
               blocklist_cpu[sg].blocks[block] = 0;
         }

         blocks_gpu += block_size_bytes * block_count;
      }

      blocklist_gpu += sizeof(struct agx_helper_block) * scratch->subgroups;
      blocklist_cpu += scratch->subgroups;
   }
   if (scratch->buf || scratch->blocks_bo) {
      if (scratch->defer_free) {
         const size_t retire_count =
            (scratch->buf ? 1u : 0u) + (scratch->blocks_bo ? 1u : 0u);
         struct agx_bo **slots = util_dynarray_grow_bytes(
            &scratch->retired_bos, retire_count, sizeof(struct agx_bo *));
         if (!slots) {
            if (blocks_bo)
               agx_bo_unreference(scratch->dev, blocks_bo);
            agx_bo_unreference(scratch->dev, buf);
            return false;
         }
         if (scratch->buf)
            *slots++ = scratch->buf;
         if (scratch->blocks_bo)
            *slots++ = scratch->blocks_bo;
      } else {
         if (scratch->buf)
            agx_bo_unreference(scratch->dev, scratch->buf);
         if (scratch->blocks_bo)
            agx_bo_unreference(scratch->dev, scratch->blocks_bo);
      }
   }
#ifdef SCRATCH_DEBUG
   scratch->blocklist = blocklist_base;
   scratch->data = (uint8_t *)map + blocks_off;
   scratch->core_size = block_size_bytes * block_count * scratch->subgroups;
   memcpy(scratch->core_present, core_present, sizeof(core_present));
#endif
   scratch->size_dwords = block_dwords * block_count;
   scratch->num_cores = expected_cores;
   scratch->buf = buf;
   scratch->blocks_bo = blocks_bo;
   scratch->header = hdr;
   scratch->max_core_id = core_id;
   assert(num_cores == expected_cores);
   (void)num_cores;

   if (scratch->dev->debug & AGX_DBG_SCRATCH)
      fprintf(stderr, "New Scratch @ 0x%" PRIx64 " (size: 0x%zx)\n",
              scratch->buf->va->addr, agx_scratch_size(scratch));
   return true;
}

uint32_t
agx_scratch_max_subgroups(const struct agx_device *dev)
{
   (void)dev;
   /* AGX2 (G13/G14) cores can execute up to 96 general SIMD groups (3072
    * threads) plus additional in-flight/preamble allocations concurrently, and
    * libagx_helper NACKs when alloc_cur >= hdr->subgroups. Keep the proven
    * 128-subgroup hardware ceiling so we never under-allocate. */
   return AGX_MAX_SUBGROUPS_PER_CORE;
}

/* False when the larger buffer could not be allocated: the old one stays, too
 * small for the caller's shader. */
bool
agx_scratch_alloc(struct agx_scratch *scratch, unsigned dwords,
                  size_t subgroups)
{
   if (!scratch || !scratch->dev)
      return false;

   if (!dwords)
      return true;

   if (dwords > AGX_MAX_SCRATCH_DWORDS)
      return false;

   const uint32_t max_subgroups = agx_scratch_max_subgroups(scratch->dev);
   if (!subgroups)
      subgroups = max_subgroups;

   subgroups = MIN2(max_subgroups, subgroups);

   /* If the backing BO was trimmed while idle, honor the previously observed
    * peak capacity so older recorded command buffers remain covered if
    * submitted after a smaller shader triggers re-materialization. */
   if (!scratch->buf && scratch->saved_size_dwords) {
      dwords = MAX2(dwords, scratch->saved_size_dwords);
      subgroups = MAX2(subgroups, (size_t)scratch->saved_subgroups);
   }

   bool realloc = !scratch->buf;
   const uint32_t old_dwords = scratch->size_dwords;
   const uint32_t old_subgroups = scratch->subgroups;

   if (dwords > scratch->size_dwords) {
      scratch->size_dwords = dwords;
      realloc = true;
   }

   if (subgroups > scratch->subgroups) {
      scratch->subgroups = subgroups;
      realloc = true;
   }

   if (realloc && !agx_scratch_realloc(scratch)) {
      scratch->size_dwords = old_dwords;
      scratch->subgroups = old_subgroups;
      return false;
   }

   scratch->saved_size_dwords =
      MAX2(scratch->saved_size_dwords, scratch->size_dwords);
   scratch->saved_subgroups =
      MAX2(scratch->saved_subgroups, scratch->subgroups);
   scratch->last_used_ns = os_time_get_nano();
   return true;
}

bool
agx_scratch_ensure(struct agx_scratch *scratch, int64_t now_ns)
{
   if (!scratch || !scratch->dev)
      return false;

   if (likely(scratch->buf != NULL)) {
      scratch->last_used_ns = now_ns;
      return true;
   }

   if (!scratch->saved_size_dwords)
      return false;

   if (!agx_scratch_alloc(scratch, scratch->saved_size_dwords,
                          scratch->saved_subgroups))
      return false;

   scratch->last_used_ns = now_ns;
   return true;
}

size_t
agx_scratch_reap_retired(struct agx_scratch *scratch)
{
   if (!scratch || !scratch->dev)
      return 0;

   size_t freed = 0;
   util_dynarray_foreach(&scratch->retired_bos, struct agx_bo *, bo) {
      if (*bo) {
         freed += (*bo)->size;
         agx_bo_unreference(scratch->dev, *bo);
      }
   }
   util_dynarray_clear(&scratch->retired_bos);
   return freed;
}

size_t
agx_scratch_trim(struct agx_scratch *scratch)
{
   if (!scratch || !scratch->dev)
      return 0;

   size_t freed = agx_scratch_reap_retired(scratch);

   if (scratch->buf || scratch->blocks_bo) {
      scratch->saved_size_dwords =
         MAX2(scratch->saved_size_dwords, scratch->size_dwords);
      scratch->saved_subgroups =
         MAX2(scratch->saved_subgroups, scratch->subgroups);
      if (scratch->buf) {
         freed += scratch->buf->size;
         agx_bo_unreference(scratch->dev, scratch->buf);
         scratch->buf = NULL;
      }
      if (scratch->blocks_bo) {
         freed += scratch->blocks_bo->size;
         agx_bo_unreference(scratch->dev, scratch->blocks_bo);
         scratch->blocks_bo = NULL;
      }
      scratch->header = NULL;
      scratch->max_core_id = 0;
      scratch->size_dwords = 0;
      scratch->subgroups = 0;
   }

   return freed;
}

size_t
agx_scratch_trim_if_idle(struct agx_scratch *scratch, int64_t now_ns,
                         int64_t idle_ns)
{
   if (!scratch || !scratch->dev)
      return 0;

   /* Retired BOs from earlier growths are unreachable once the GPU is idle,
    * so reap them even if the active scratch BO was used recently. */
   size_t freed = agx_scratch_reap_retired(scratch);

   if (scratch->buf &&
       (idle_ns <= 0 ||
        (now_ns >= scratch->last_used_ns &&
         now_ns - scratch->last_used_ns >= idle_ns))) {
      freed += agx_scratch_trim(scratch);
   }

   return freed;
}

void
agx_scratch_debug_pre(struct agx_scratch *scratch)
{
   if (!scratch || !scratch->buf)
      return;

   for (unsigned core = 0; core < scratch->max_core_id; core++) {
      assert(!scratch->header->cores[core].alloc_cur);
      scratch->header->cores[core].alloc_max = 0;
      scratch->header->cores[core].alloc_failed = 0;
      memset(scratch->header->cores[core].alloc_count, 0,
             sizeof(scratch->header->cores[core].alloc_count));
   }
}

void
agx_scratch_debug_post(struct agx_scratch *scratch)
{
   if (!scratch || !scratch->buf)
      return;

   fprintf(stderr, "Scratch @ 0x%" PRIx64 "\n", scratch->buf->va->addr);

   for (unsigned core = 0; core < scratch->max_core_id; core++) {
      fprintf(stderr, "Core %3u: max %d, failed %d, counts:", core,
              scratch->header->cores[core].alloc_max,
              scratch->header->cores[core].alloc_failed);

      for (unsigned bucket = 0; bucket < AGX_SPILL_SIZE_BUCKETS; bucket++) {
         fprintf(stderr, " %d:%-3d",
                 bucket ? (AGX_SPILL_UNIT_DWORDS << (bucket - 1)) : 0,
                 scratch->header->cores[core].alloc_count[bucket]);
      }
      fprintf(stderr, "\n");
      assert(!scratch->header->cores[core].alloc_cur);
      assert(!scratch->header->cores[core].alloc_failed);
   }

#ifdef SCRATCH_DEBUG
   unsigned core_index = 0;
   for (int core = 0; core < scratch->max_core_id; core++) {
      if (!scratch->core_present[core])
         continue;
      void *p = scratch->data + scratch->core_size * core_index++;
      fprintf(stderr, "\nCORE %d (0x%lx)\n", core, scratch->core_size);
      u_hexdump(stderr, p, scratch->core_size, true);
   }
#endif
}

void
agx_scratch_init(struct agx_device *dev, struct agx_scratch *scratch)
{
   if (!scratch)
      return;

   memset(scratch, 0, sizeof(*scratch));

   scratch->dev = dev;
#ifdef SCRATCH_DEBUG_CORES
   scratch->num_cores = SCRATCH_DEBUG_CORES;
#else
   scratch->num_cores = agx_scratch_count_cores(dev);
#endif
}

void
agx_scratch_fini(struct agx_scratch *scratch)
{
   if (!scratch)
      return;

   agx_scratch_reap_retired(scratch);
   util_dynarray_fini(&scratch->retired_bos);

   if (scratch->buf && scratch->dev)
      agx_bo_unreference(scratch->dev, scratch->buf);
   if (scratch->blocks_bo && scratch->dev)
      agx_bo_unreference(scratch->dev, scratch->blocks_bo);
   scratch->buf = NULL;
   scratch->blocks_bo = NULL;
   scratch->header = NULL;
   scratch->max_core_id = 0;
   scratch->size_dwords = 0;
   scratch->subgroups = 0;
}
