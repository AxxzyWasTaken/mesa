/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef __AGX_TEST_SPILL_H
#define __AGX_TEST_SPILL_H

#include "agx_compiler.h"

/* Spill until the values live at once fit the given number of halves. The
 * registers RA reserves come on top, and differ between ISAs.
 */
static inline void
agx_test_spill(agx_context *ctx, unsigned halves)
{
   unsigned reserved = agx_reserved_registers(ctx);
   if (agx_has_spill_pcopy_prefix(ctx))
      reserved = MAX2(reserved, AGX2_SPILL_PCOPY_PREFIX);

   agx_spill(ctx, halves + reserved, false);
}

#endif
