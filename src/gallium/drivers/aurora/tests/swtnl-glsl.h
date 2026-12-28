/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include "compiler/shader_enums.h"
#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Compile one GLSL shader and lower it the way the state tracker does before
 * it hands the shader to the driver, software doubles included. `es` selects
 * OpenGL ES 3.2 with 16-bit mediump arithmetic instead of OpenGL 4.6. */
nir_shader *swtnl_test_glsl_to_nir(mesa_shader_stage stage, bool es,
                                   const char *source,
                                   const nir_shader_compiler_options *options);

#ifdef __cplusplus
}
#endif
