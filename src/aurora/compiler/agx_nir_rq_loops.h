/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Shapes of the loop around rayQueryProceedEXT() that tell a ray query lowering
 * which candidates the shader can observe. Shared by the Gen1 (AGX3B) and the
 * AGX3C lowering.
 */
#pragma once
#include "compiler/nir/nir.h"

/* Whether an instruction has no side effect and its result does not depend on
 * where it runs. Any operation of the ray query @var is excluded. */
bool agx_nir_rq_instr_is_pure(nir_instr *instr, nir_variable *var);

/* Whether @proceed drives a loop that does nothing for any candidate, so its
 * result cannot be observed. False for a proceed outside of a loop, used or not:
 * the shader may read the committed hit after a single step. */
bool agx_nir_rq_proceed_loop_is_empty(nir_intrinsic_instr *proceed);

/* Whether @proceed drives a loop that does nothing for an AABB candidate. */
bool agx_nir_rq_proceed_loop_is_triangle_only(nir_intrinsic_instr *proceed);
