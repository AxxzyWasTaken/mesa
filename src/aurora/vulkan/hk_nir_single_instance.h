/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "nir.h"

/* The masks below hold four component bits for each of the first generic
 * varyings. Others are never folded. */
#define HK_SINGLE_INSTANCE_SLOTS 16

/* The varying components that a vertex shader stores as zero bits in every vertex
 * of the first instance, whatever its other inputs are. */
uint64_t hk_nir_single_instance_zero_outputs(nir_shader *vs);

/* The varying components that a fragment shader reads as flat inputs, after
 * agx_nir_lower_interpolation(). */
uint64_t hk_nir_flat_inputs(nir_shader *fs);

/* Replace the flat inputs in the mask with zero. */
bool hk_nir_fold_zero_flat_inputs(nir_shader *fs, uint64_t zero);
