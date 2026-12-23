/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AGX_IOTO_G17S_MINIMAL_PROFILE_LOADER_SIZE 52

/* Exact minimal-profile loader emitted by G17S after the state tail.  A
 * zero-payload SETPROFILECTL, which belongs between the loads and the state
 * tail, is not an equivalent encoding. */
bool agx_ioto_g17s_minimal_profile_loader_pack(
   void *output, size_t capacity);

#ifdef __cplusplus
}
#endif
