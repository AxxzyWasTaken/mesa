/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <stdint.h>
struct nir_shader;

/*
 * Set canonical[i] to the first of the `count` stages that does exactly what
 * stage i does, or to i.  `optimize` cleans up a clone of a stage before the
 * comparison, so that constants nobody reads do not tell two stages apart.
 * The stages themselves are not modified; NULL entries match nothing.
 */
void hk_rt_find_identical_stages(struct nir_shader *const *stages,
                                 uint32_t count,
                                 void (*optimize)(struct nir_shader *),
                                 uint32_t *canonical);
