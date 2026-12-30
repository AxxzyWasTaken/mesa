/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_preprocess_nir_internal() lowers read-only constant arrays
 * via nir_opt_large_constants on AGX_CHIP_G18G and AGX_CHIP_G17P (compute
 * > 32 B, vertex, mesh and fragment > AGX_SCRATCH_ARRAY_THRESHOLD_B) instead
 * of falling through to scratch or massive select ladders, while leaving
 * arrays at or below those thresholds untouched.
 */
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned
count_load_constants(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            if (nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_constant)
               n++;
         }
      }
   }
   return n;
}

static nir_shader *
build_const_lut_shader(mesa_shader_stage stage, unsigned count)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "const_lut");
   const struct glsl_type *arr_type =
      glsl_array_type(glsl_uint_type(), count, 4);
   nir_variable *lut =
      nir_local_variable_create(b.impl, arr_type, "lut");
   nir_deref_instr *arr_deref = nir_build_deref_var(&b, lut);

   for (unsigned i = 0; i < count; i++) {
      uint32_t val = 0x10000000u + i * 0x010101u;
      nir_deref_instr *elem =
         nir_build_deref_array_imm(&b, arr_deref, i);
      nir_store_deref(&b, elem, nir_imm_int(&b, val), 0x1);
   }

   nir_def *idx;
   if (stage == MESA_SHADER_COMPUTE) {
      idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   } else if (stage == MESA_SHADER_MESH) {
      idx = nir_load_local_invocation_index(&b);
   } else if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      idx = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
   }
   idx = nir_iand_imm(&b, idx, count - 1);

   nir_def *loaded =
      nir_load_deref(&b, nir_build_deref_array(&b, arr_deref, idx));

   if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_MESH) {
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x2000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   } else {
      unsigned loc =
         stage == MESA_SHADER_VERTEX ? VARYING_SLOT_VAR0 : FRAG_RESULT_DATA0;
      nir_store_output(&b, loaded, nir_imm_int(&b, 0), .write_mask = 0x1,
                       .io_semantics = {.location = loc, .num_slots = 1},
                       .src_type = nir_type_uint32);
      b.shader->info.io_lowered = true;
   }

   nir_validate_shader(b.shader, "build_const_lut_shader");
   return b.shader;
}

static void
check_case(struct hk_physical_device *pdev, mesa_shader_stage stage,
           unsigned count, bool expect_lowered)
{
   nir_shader *nir = build_const_lut_shader(stage, count);
   hk_preprocess_nir_internal(&pdev->vk, nir);
   nir_validate_shader(nir, "after hk_preprocess_nir_internal");

   if (expect_lowered) {
      CHECK(nir->constant_data != NULL);
      CHECK(nir->constant_data_size == count * sizeof(uint32_t));
      CHECK(count_load_constants(nir) >= 1);
      CHECK(nir->scratch_size == 0);
      const uint32_t *words = (const uint32_t *)nir->constant_data;
      for (unsigned i = 0; i < count; i++) {
         uint32_t expected = 0x10000000u + i * 0x010101u;
         CHECK(words[i] == expected);
      }
   } else {
      CHECK(nir->constant_data_size == 0);
      CHECK(count_load_constants(nir) == 0);
      CHECK(nir->scratch_size == 0);
   }

   ralloc_free(nir);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   struct hk_physical_device pdev = {
      .dev.chip = AGX_CHIP_G18G,
   };

   /* Compute lowers read-only constant arrays above 32 B and leaves arrays at
    * or below 32 B as scalar selects. */
   check_case(&pdev, MESA_SHADER_COMPUTE, 4, false);
   check_case(&pdev, MESA_SHADER_COMPUTE, 8, false);
   check_case(&pdev, MESA_SHADER_COMPUTE, 16, true);
   check_case(&pdev, MESA_SHADER_COMPUTE, 128, true);

   /* Vertex, mesh and fragment lower read-only constant arrays above 256 B
    * (AGX_SCRATCH_ARRAY_THRESHOLD_B) and keep arrays at or below 256 B on
    * select ladders. */
   check_case(&pdev, MESA_SHADER_VERTEX, 16, false);
   check_case(&pdev, MESA_SHADER_VERTEX, 64, false);
   check_case(&pdev, MESA_SHADER_VERTEX, 128, true);
   check_case(&pdev, MESA_SHADER_MESH, 16, false);
   check_case(&pdev, MESA_SHADER_MESH, 64, false);
   check_case(&pdev, MESA_SHADER_MESH, 128, true);
   check_case(&pdev, MESA_SHADER_MESH, 2048, true);
   check_case(&pdev, MESA_SHADER_FRAGMENT, 16, false);
   check_case(&pdev, MESA_SHADER_FRAGMENT, 64, false);
   check_case(&pdev, MESA_SHADER_FRAGMENT, 128, true);

   struct hk_physical_device g17p = {
      .dev.chip = AGX_CHIP_G17P,
   };
   check_case(&g17p, MESA_SHADER_MESH, 64, false);
   check_case(&g17p, MESA_SHADER_MESH, 2048, true);

   glsl_type_singleton_decref();
   printf("PASS\n");
   return 0;
}
