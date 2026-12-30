/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_sync.h"

/* Internal interface between the recorder, the submit walk and packet emission.
 * Positions are absolute in the resolver. Zero is the empty prefix on every
 * engine. A legacy queue maps all previous submissions to ordinal 1. */
typedef uint64_t hk_sync_frontier[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];

struct hk_sync_dag {
   const struct hk_sync_queue *q;
   struct hk_sync_resolved *resolved;
   uint64_t base[HK_SYNC_NUM_SQ];
   uint32_t count[HK_SYNC_NUM_SQ];

   /* At a command buffer boundary, last names producers and tail names
    * prerequisites of future consumers. Neither is a queue ordering rule. */
   hk_sync_frontier last, tail;
   uint64_t indirect[HK_SYNC_NUM_SQ], linear[HK_SYNC_NUM_SQ];
   uint64_t compute_ta, cdm_images;
   uint64_t heap[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];
   uint8_t heap_mask[HK_SYNC_NUM_SQ];

   /* Stale or absent evidence never proves a resource disjoint. */
   bool stale_memory, stale_images, linear_alias, type_alias, compat_3d;
   uint64_t cur_alias_gen;
   uint64_t cdm_start;
   struct hk_sync_cdm_rec local_cdm[HK_SYNC_RECENT_CDM];
};

struct hk_cmd_submit_summary;
void hk_sync_dag_summarize(const struct hk_cmd_buffer *cmd,
                           struct hk_cmd_submit_summary *summary);
void hk_sync_dag_init(struct hk_sync_dag *dag, const struct hk_sync_queue *q,
                      bool flush);
void hk_sync_dag_node(struct hk_sync_dag *dag, struct hk_cmd_buffer *cmd,
                      struct hk_cs *cs, uint16_t kind,
                      struct hk_sync_resolved *result);
void hk_sync_dag_boundary(struct hk_sync_dag *dag,
                          const struct hk_cmd_buffer *cmd);
void hk_sync_dag_commit(const struct hk_sync_dag *dag, struct hk_sync_queue *q);

struct hk_sync_dep hk_sync_carried_requirement(const struct hk_cmd_buffer *cmd,
                                               unsigned k, unsigned sq);
struct hk_sync_dep hk_sync_carried_indirect(const struct hk_cmd_buffer *cmd,
                                            unsigned sq);
uint64_t hk_sync_carried_cdm_img_bloom(const struct hk_cmd_buffer *cmd);
struct hk_cs *hk_sync_latest_before(struct hk_cmd_buffer *cmd, unsigned sq,
                                    const struct hk_cs *cs);
bool hk_sync_pure_image_compute(const struct hk_cs *cs, uint16_t kind);

void hk_sync_dag_reduce(struct hk_sync_queue *q,
                        const uint64_t base[HK_SYNC_NUM_SQ],
                        const struct hk_cs *cs, uint32_t index,
                        struct hk_sync_resolved *r);
