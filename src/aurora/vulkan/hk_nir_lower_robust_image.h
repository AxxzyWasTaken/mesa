/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct nir_shader;

/* Predicate the image accesses the hardware does not bound to the view. Image
 * atomics always need it. gen9_bounds: image robustness is enabled on a Gen9
 * chip, which also needs it for multisampled loads. Runs on derefs, before
 * hk_nir_lower_descriptors. */
bool hk_nir_lower_robust_image_access(struct nir_shader *nir, bool gen9_bounds);
