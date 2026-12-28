/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The constant part of a depth bias, as the DEPTH_BIAS record wants it.
 *
 * The hardware has two formulas for it, and DRM_ASAHI_RENDER_DBIAS_IS_INT picks
 * one of them for a whole render:
 *
 * - Without the flag, 1.0 is the smallest step of a 32-bit float at the depth
 *   of the primitive.
 * - With the flag, the hardware adds the number to the depth as it is. 1.0 is
 *   then the whole range of the depth buffer, and not one step of it.
 *
 * So the number in the record has to match the flag of the render.
 */

#pragma once

#include <stdbool.h>

#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Whether a render with this depth buffer needs the flag: if it holds whole
 * numbers, whose steps have the same size at every depth. That is only D16. A
 * D24 buffer is D32F in memory. */
static inline bool
agx_depth_bias_is_int(enum pipe_format depth_format)
{
   return depth_format == PIPE_FORMAT_Z16_UNORM;
}

/* With the flag, a bias in steps of a depth buffer has to be divided by this.
 * An exact step is 1 / 2^bits. Otherwise it is twice as large, so that one step
 * makes a difference at every depth, however the hardware rounds. */
static inline float
agx_depth_bias_int_factor(unsigned bits, bool exact)
{
   return (float)(1u << (exact ? bits : bits - 1));
}

/* The number for the units of glPolygonOffset(). One unit has to make a
 * difference at every depth, so it is two steps with both formulas. */
static inline float
agx_depth_bias_from_units(float units, enum pipe_format depth_format)
{
   if (agx_depth_bias_is_int(depth_format))
      return units / agx_depth_bias_int_factor(16, false);

   return units * 2.0f;
}

#ifdef __cplusplus
} /* extern "C" */
#endif
