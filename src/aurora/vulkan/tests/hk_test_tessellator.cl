/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The shared tessellator as library functions, for test-hk-tess-winding.c. The
 * drivers' kernels (libagx_tess_tri(), libagx_tess_quad()) are the same calls.
 */
#include "poly/cl/tessellator.h"

void
hk_test_tess_tri(constant struct poly_tess_params *p, uint patch, uint mode)
{
   poly_tess_tri_process(p, patch, (enum poly_tess_mode)mode);
}

void
hk_test_tess_quad(constant struct poly_tess_params *p, uint patch, uint mode)
{
   poly_tess_quad_process(p, patch, (enum poly_tess_mode)mode);
}
