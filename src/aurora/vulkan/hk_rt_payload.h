/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <stdbool.h>
#include "util/bitset.h"
struct nir_shader;

/* Payload words that are tracked; those beyond count as read. */
#define HK_RT_PAYLOAD_WORDS 512

/*
 * Which words of a payload some shader of a kernel reads.  The shader binding
 * table picks the shaders at run time, so this is one answer for all traces.
 */
struct hk_rt_payload_use {
   /* The shaders that traces and callable calls run. */
   BITSET_DECLARE(callee_reads, HK_RT_PAYLOAD_WORDS);
   BITSET_DECLARE(callable_reads, HK_RT_PAYLOAD_WORDS);
   /* The shaders that trace, of the payloads they pass. */
   BITSET_DECLARE(caller_reads, HK_RT_PAYLOAD_WORDS);
   /* It is not known where some payload is. */
   bool unknown;
};

/* Add what one stage reads.  Its locals and payloads must be lowered to scratch,
 * and its traces and callable calls must not be lowered yet.  Call this for
 * every stage of the kernel. */
void hk_rt_payload_gather(struct nir_shader *stage,
                          struct hk_rt_payload_use *use);

/* Remove the stage's stores to words of its frame and of the payload it was
 * given that nobody reads.  `use` must cover the whole kernel: never call this
 * on a shader that another pipeline may link, only on a copy. */
bool hk_rt_payload_remove_dead_stores(struct nir_shader *stage,
                                      const struct hk_rt_payload_use *use);
