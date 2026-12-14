/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold 1:1 passthrough layer/viewport-routing geometry shaders into their
 * linked vertex shader (VARYING_SLOT_LAYER / VARYING_SLOT_VIEWPORT).
 */

#pragma once

#include <stdbool.h>

typedef struct nir_shader nir_shader;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Analyze a linked vertex + geometry shader pair whose I/O has already been
 * lowered to intrinsics (load_per_vertex_input / store_output).
 *
 * When the geometry shader is provably a side-effect-free 1:1 primitive
 * passthrough (POINTS->POINTS or TRIANGLES->TRIANGLE_STRIP/TRIANGLES; single
 * invocation, single stream, vertices_in == vertices_out, single basic block,
 * no XFB, no PrimitiveID, no memory/descriptor/texture ops) that forwards
 * every emitted vertex v in [0, N) from input vertex v and optionally computes
 * VARYING_SLOT_LAYER and/or VARYING_SLOT_VIEWPORT from pure ALU over constants
 * and vertex inputs under valid provoking-vertex / instance-uniformity
 * semantics, fold the geometry shader's output interface (including any
 * layer/viewport expression) into `vs` and return true.
 *
 * On failure, `vs` is left completely unmodified and false is returned.
 */
bool hk_nir_try_fold_passthrough_layer_gs(nir_shader *vs, nir_shader *gs,
                                          bool static_first_provoking_tri_list);

#ifdef __cplusplus
}
#endif
