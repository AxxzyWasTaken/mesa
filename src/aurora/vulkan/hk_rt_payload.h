/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "compiler/shader_enums.h"
#include "util/bitset.h"
struct nir_function_impl;
struct nir_shader;

/* Payload words that are tracked; those beyond count as read. */
#define HK_RT_PAYLOAD_WORDS 512

/* Words of a stage's own frame that are tracked. */
#define HK_RT_FRAME_WORDS 4096

/*
 * Which words of a payload some shader of a kernel reads or writes.  The
 * shader binding table picks the shaders at run time, so this is one answer
 * for all traces.
 */
struct hk_rt_payload_use {
   /* The shaders that traces and callable calls run. */
   BITSET_DECLARE(callee_reads, HK_RT_PAYLOAD_WORDS);
   BITSET_DECLARE(callable_reads, HK_RT_PAYLOAD_WORDS);
   /* Words of the incoming payload that some trace callee may write. */
   BITSET_DECLARE(callee_writes, HK_RT_PAYLOAD_WORDS);
   /* Words written via dynamic payload offsets (never removed by DCE). */
   BITSET_DECLARE(callee_dyn_writes, HK_RT_PAYLOAD_WORDS);
   /* Some trace callee may read or write at or beyond HK_RT_PAYLOAD_WORDS. */
   bool callee_read_beyond;
   bool callee_write_beyond;
   /* The shaders that trace, of the payloads they pass. */
   BITSET_DECLARE(caller_reads, HK_RT_PAYLOAD_WORDS);
   /* It is not known where some payload is. */
   bool unknown;
};

/*
 * Per-raygen liveness summary for shared-site payload window sizing and
 * live-word copy narrowing.
 */
struct hk_rt_shared_site_liveness {
   /* True when payload layout is known and liveness narrowing is sound. */
   bool valid;
   /* Words of raygen's frame read by raygen or any of its trace sites. */
   BITSET_DECLARE(raygen_reads, HK_RT_FRAME_WORDS);
   /* Maximum payload size in dwords that any callee can access after
    * dead-store removal, bounded by HK_RT_PAYLOAD_WORDS. */
   uint32_t window_words;
};

/* Add what one stage reads and writes.  Its locals and payloads must be
 * lowered to scratch, and its traces and callable calls must not be lowered
 * yet.  Call this for every reachable stage of the kernel. */
void hk_rt_payload_gather(struct nir_shader *stage,
                          struct hk_rt_payload_use *use);

/* Compute shared-site copy liveness for `raygen` against `use`. */
void hk_rt_payload_shared_site_liveness(
   struct nir_shader *raygen, const struct hk_rt_payload_use *use,
   struct hk_rt_shared_site_liveness *out);

/* Remove the stage's stores to words of its frame and of the payload it was
 * given that nobody reads.  `use` must cover the whole kernel: never call this
 * on a shader that another pipeline may link, only on a copy. */
bool hk_rt_payload_remove_dead_stores(struct nir_shader *stage,
                                      const struct hk_rt_payload_use *use);

/* Same as hk_rt_payload_remove_dead_stores(), operating directly on a cloned
 * function implementation before it is inlined into the megakernel. */
bool hk_rt_payload_remove_dead_stores_impl(
   struct nir_function_impl *impl, mesa_shader_stage stage,
   const struct hk_rt_payload_use *use);

/* Return true if every scratch access in `stage` that may touch
 * [0, hit_attribs_size) is a constant, 4-byte-aligned 32-bit load_scratch
 * within [0, 8) (triangle barycentrics). */
bool hk_rt_stage_barycentrics_only(struct nir_shader *stage,
                                   uint32_t hit_attribs_size);
