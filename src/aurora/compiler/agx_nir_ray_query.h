/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * NIR builders shared by the Gen1 ray-query lowering.
 */

#pragma once

#include "compiler/nir/nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize only the Gen1 RayCore segment. The caller must supply finite
 * valid ray/bounds inputs and a winding-adjusted cull_mode in [0,2]. Other
 * query segments and continuation state remain the caller's responsibility. */
struct nir_builder;
void agx_nir_gen1_ray_core_words(struct nir_builder *b, nir_def *origin,
                               nir_def *direction, nir_def *t_max,
                               nir_def *bounds_min, nir_def *bounds_max,
                               nir_def *cull_mode, nir_def *flag16, nir_def *words[2]);

#define AGX_GEN1_CANDIDATE_REFILL_BOUND (1u << 16)

nir_def *agx_nir_gen1_trace_opaque_with_status(struct nir_builder *b, nir_def *bvh,
                              nir_def *request, nir_def *query_base,
                              nir_def *lane, nir_def *launch,
                              unsigned context_uniform, unsigned status_uniform);

#ifdef __cplusplus
}
#endif

nir_def *agx_nir_gen1_wait_traversal(struct nir_builder *b, nir_def *query_base,
                                nir_def *lane, unsigned status_uniform);
