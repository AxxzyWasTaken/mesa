/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

/* ASAHI_SHIM_AURORA=1: serve drm/aurora's UAPI instead of drm/asahi's
 * (aurora_noop.c). Returns whether it took over the device. */
bool aurora_shim_init(void);
