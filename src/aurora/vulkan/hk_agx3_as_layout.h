/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef HK_AGX3_AS_LAYOUT_H
#define HK_AGX3_AS_LAYOUT_H
#include <stdbool.h>
#include <stdint.h>
#include "hk_agx3_as_format.h"
#include "libagx/agx3c_as_metadata.h"

/* Encoding scratch aliases the common builder's finished sort workspace.
 * All offsets are relative to the first byte after vk_ir_header. */
struct hk_agx3_as_layout {
   uint32_t nodes, jobs, envelope, state, node_status, envelope_status;
   /* An update's indirect launch geometries (see HK_AGX3_REFIT_GRID_COUNT). */
   uint32_t refit_grids;
   uint32_t encode_bytes, node_bound, slot_bound;
   uint64_t as_bytes;
};

static inline bool
hk_agx3_as_layout_init_format_ex(enum hk_agx3_as_format format, uint32_t leaves,
                                 bool no_qtb, struct hk_agx3_as_layout *out)
{
   if (!out)
      return false;
   const uint32_t alignment = hk_agx3_as_image_align(format);
   const uint32_t metadata = format == HK_AGX3_AS_FORMAT_M5
                              ? LIBAGX_M5_AS_METADATA_BYTES : 0;
   if (!leaves) {
      *out = (struct hk_agx3_as_layout){.slot_bound = 3,
         .as_bytes = LIBAGX_M5_AS_EMPTY_IMAGE_BYTES + metadata +
                     (alignment == HK_AGX3_GEN1_IMAGE_ALIGN ? 0 : alignment - 1)};
      return true;
   }
   const uint64_t nodes = (uint64_t)leaves + (leaves > 1 ? leaves : 2) - 1;
   /* A tree has jobs-1 child-root slots. With QTB headers (or 2-slot instance
    * records), each leaf cluster contributes at most 2*count slots, giving
    * end_slot <= 4*leaves+1 (including slots 0..2). G15 (records_first)
    * non-instance leaves omit QTB headers and contribute only `count` slots,
    * tightening end_slot <= max(3*leaves+1, 5). */
   const uint64_t slots =
      no_qtb ? ((uint64_t)leaves * 3 + 1 < 5 ? 5 : (uint64_t)leaves * 3 + 1)
             : (uint64_t)leaves * 4 + 1;
   const uint64_t jobs = nodes * 16;
   const uint64_t envelope = jobs + nodes * 64;
   const uint64_t state = envelope + 48;
   /* GEN1 keeps the indirect encode arguments after the plan state. */
   const uint64_t status = state + hk_agx3_as_plan_tail(format);
   const uint64_t refit_grids = (status + nodes * 4 + 4 + 7) & ~UINT64_C(7);
   /* GEN1's refit launches its encode, propagate and level passes from
    * 24-byte geometries that prepare writes here. The M5 backend keeps its
    * independent IR-topology refit and needs no such tail. */
   const uint64_t end = refit_grids +
      (format == HK_AGX3_AS_FORMAT_GEN1 ? 18 * 24 : 0);
   if (nodes > UINT32_MAX / 8 || slots > UINT32_MAX || end > UINT32_MAX)
      return false;
   *out = (struct hk_agx3_as_layout){
      .nodes = 0, .jobs = jobs, .envelope = envelope, .state = state,
      .node_status = status, .envelope_status = status + nodes * 4,
      .refit_grids = refit_grids,
      .encode_bytes = end, .node_bound = nodes, .slot_bound = slots,
      .as_bytes = slots * HK_AGX3_AS_SLOT_B + 184 + metadata +
                  (alignment == HK_AGX3_GEN1_IMAGE_ALIGN ? 0 : alignment - 1),
   };
   return true;
}
static inline bool
hk_agx3_as_layout_init_format(enum hk_agx3_as_format format, uint32_t leaves,
                              struct hk_agx3_as_layout *out)
{
   return hk_agx3_as_layout_init_format_ex(format, leaves, false, out);
}

/* The nonempty envelope publishes readiness at native AS byte0xa0. Empty
 * metadata clears that word and publishes NaN bounds so parent builders
 * discard references to empty BLAS. This is not a hardware empty-node ABI.
 * So does an envelope for bounds too wide for the nodes to encode, but with
 * the size and offsets of the nonempty image. */
static inline bool
hk_agx3_as_layout_init(uint32_t leaves, struct hk_agx3_as_layout *out)
{
   return hk_agx3_as_layout_init_format(HK_AGX3_AS_FORMAT_M5, leaves, out);
}

static inline bool
hk_gen1_as_layout_init_no_qtb(uint32_t leaves, bool no_qtb,
                              struct hk_agx3_as_layout *out)
{
   return hk_agx3_as_layout_init_format_ex(HK_AGX3_AS_FORMAT_GEN1, leaves,
                                           no_qtb, out);
}

static inline bool
hk_gen1_as_layout_init(uint32_t leaves, struct hk_agx3_as_layout *out)
{
   return hk_gen1_as_layout_init_no_qtb(leaves, false, out);
}

/* The empty image's header and the zeroed driver metadata that follows it. */
#define HK_M5_AS_EMPTY_HEADER_WORDS \
   ((LIBAGX_M5_AS_EMPTY_IMAGE_BYTES - HK_AGX3_AS_SLOT_B + \
     LIBAGX_M5_AS_METADATA_BYTES) / 4)

static inline void
hk_agx3_as_empty_header(uint32_t header[HK_M5_AS_EMPTY_HEADER_WORDS])
{
   for (unsigned i = 0; i < HK_M5_AS_EMPTY_HEADER_WORDS; ++i)
      header[i] = i >= 4 && i < 10 ? 0x7fc00000u : 0;
}

/* GEN1 refit scheduling policy.
 *
 * Updates at or below HK_AGX3_REFIT_FUSED_MAX_LEAVES run every inner level
 * plus envelope finalization in one direct-dispatch workgroup
 * (hk_agx3_refit_top), avoiding per-level indirect dispatches and barriers.
 * Larger updates still run wide lower levels multi-workgroup, then finish the
 * top HK_AGX3_REFIT_TOP_LEVELS levels (at most 1 + 8 + 64 = 73 inner jobs)
 * and envelope in one hk_agx3_refit_top workgroup.
 */
#define HK_AGX3_REFIT_FUSED_MAX_LEAVES    8192u
#define HK_AGX3_REFIT_TOP_LEVELS          3u
#define HK_AGX3_REFIT_TOP_LANES           256u
#define HK_AGX3_REFIT_PREPARE_GROUP_SIZE  64u
#define HK_AGX3_REFIT_PREPARE_MAX_THREADS 4096u
#define HK_AGX3_REFIT_COPY_MAX_THREADS    65536u

static inline bool
hk_agx3_refit_fused_all(uint32_t leaf_node_count)
{
   return leaf_node_count <= HK_AGX3_REFIT_FUSED_MAX_LEAVES;
}

static inline uint32_t
hk_agx3_refit_top_levels(uint32_t leaf_node_count)
{
   return hk_agx3_refit_fused_all(leaf_node_count) ? 16u : HK_AGX3_REFIT_TOP_LEVELS;
}

static inline uint32_t
hk_agx3_refit_prepare_threads(uint32_t leaf_bound, uint32_t node_bound,
                              uint64_t retained_bytes, bool copy, bool instances)
{
   const uint64_t group = HK_AGX3_REFIT_PREPARE_GROUP_SIZE;
   uint64_t threads;
   if (copy) {
      threads = node_bound > leaf_bound ? node_bound : leaf_bound;
      const uint64_t words = retained_bytes / 4;
      if (words > threads)
         threads = words;
      if (threads > HK_AGX3_REFIT_COPY_MAX_THREADS)
         threads = HK_AGX3_REFIT_COPY_MAX_THREADS;
   } else if (instances) {
      threads = leaf_bound;
      if (threads > HK_AGX3_REFIT_COPY_MAX_THREADS)
         threads = HK_AGX3_REFIT_COPY_MAX_THREADS;
   } else if (hk_agx3_refit_fused_all(leaf_bound)) {
      threads = group;
   } else {
      threads = node_bound;
      if (threads > HK_AGX3_REFIT_PREPARE_MAX_THREADS)
         threads = HK_AGX3_REFIT_PREPARE_MAX_THREADS;
   }
   if (threads < group)
      threads = group;
   return (uint32_t)((threads + group - 1) & ~(group - 1));
}

/* Whether an update that generated IR leaves must order them before prepare.
 *
 * The leaf pass writes the IR leaves, the header's active leaf count and the
 * leaf ids, which share the start of the encode scratch with prepare's arrival
 * counters. A fused update has no counters, launch geometries or envelope job
 * for prepare to write, and its refit state lies past the ids, so prepare
 * neither reads nor overwrites anything of the leaf pass. The barrier behind
 * prepare orders the leaves before the encoder that reads them. */
static inline bool
hk_agx3_refit_orders_leaves_before_prepare(uint32_t leaf_node_count)
{
   return !hk_agx3_refit_fused_all(leaf_node_count);
}

static inline uint32_t
hk_agx3_refit_direct_leaf_invocations(uint32_t leaf_node_count)
{
   const uint32_t jobs_per_group = HK_AGX3_GEN1_NODE_GROUP_LANES / 8u;
   const uint32_t groups =
      leaf_node_count ? (leaf_node_count + jobs_per_group - 1u) / jobs_per_group : 1u;
   return groups * HK_AGX3_GEN1_NODE_GROUP_LANES;
}

/* Single-geometry, in-place triangle updates load vertices directly inside the
 * leaf-job encoder, skipping triangle placement's scratch writes and reads and
 * the barrier between them. The encoder reads the retained jobs through the
 * structure's metadata, so nothing it needs comes from prepare either: a fused
 * update skips prepare, a larger one runs it beside the encoder. */
static inline bool
hk_agx3_refit_uses_direct_triangles(bool skips_leaves, bool in_place,
                                    uint32_t geometry_count,
                                    uint32_t primitive_count,
                                    uint32_t leaf_node_count)
{
   return skips_leaves && in_place && geometry_count == 1u &&
          leaf_node_count > 0u && primitive_count == leaf_node_count;
}

/* Multi-geometry in-place triangle updates can do the same when encoded via the
 * batched direct triangle pass using a geometry descriptor table. */
static inline bool
hk_agx3_refit_uses_direct_multi_triangles(bool skips_leaves, bool in_place,
                                          uint32_t non_empty_geometries,
                                          uint32_t total_primitives,
                                          uint32_t leaf_node_count)
{
   return skips_leaves && in_place && non_empty_geometries >= 1u &&
          leaf_node_count > 0u && total_primitives == leaf_node_count;
}

/* Direct in-place triangle updates (agx3_direct_refit.comp) encode leaves,
 * climb all inner levels via retained self-resetting arrival counters, and
 * write the envelope in one dispatch, so they never need prepare, propagate,
 * inner, or refit_top. Non-direct updates still run prepare. */
static inline bool
hk_agx3_refit_needs_prepare(bool direct_leaf, uint32_t leaf_node_count)
{
   (void)leaf_node_count;
   return !direct_leaf;
}

/* Size every multi-BLAS or multi-workgroup direct-refit batch exactly on the
 * GPU from retained leaf_jobs, avoiding up to 8x over-dispatch from worst-case
 * leaf_node_count bounds. A single tiny BLAS (<= 4 triangles, 1 workgroup)
 * dispatches directly with zero grid pass and zero barrier. */
static inline bool
hk_agx3_refit_uses_direct_grid(uint32_t direct_count, uint64_t total_groups)
{
   return direct_count > 1u || (direct_count == 1u && total_groups > 1u);
}

/* Fused small-build planning dispatches node encoding directly with a host
 * grid size, so DRAW_INDIRECT visibility is only needed after the final
 * planning phase when at least one unfused build in the batch dispatches
 * indirectly. */
static inline bool
hk_agx3_plan_barrier_needs_indirect(bool last_phase, bool any_unfused)
{
   return last_phase && any_unfused;
}
#endif
