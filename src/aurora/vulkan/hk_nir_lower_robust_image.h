/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct nir_shader;

/* Predicate the image accesses the hardware does not bound to the view: image
 * atomics always, multisampled loads and stores where asked. Runs on derefs,
 * before hk_nir_lower_descriptors. */
bool hk_nir_lower_robust_image_access(struct nir_shader *nir,
                                      bool lower_ms_loads, bool lower_stores);
