/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A shader that reads the clock without the unsupported VK_KHR_shader_clock
 * compiles: the clock reads zero, and elapsed time folds away before the
 * backend, which refuses the intrinsic.
 */
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

static void
check_clock(enum agx_chip chip, mesa_shader_stage stage, mesa_scope scope)
{
   struct hk_physical_device pdev = {.dev.chip = chip};
   nir_builder b =
      nir_builder_init_simple_shader(stage, &agx_nir_options, "shader_clock");
   nir_def *addr = nir_imm_int64(&b, 0x2000000000ull);
   nir_def *start = nir_pack_64_2x32(&b, nir_shader_clock(&b, scope));
   nir_store_global(&b, nir_imm_int(&b, 42), addr);
   nir_def *end = nir_pack_64_2x32(&b, nir_shader_clock(&b, scope));
   nir_store_global(&b, nir_u2u32(&b, nir_isub(&b, end, start)),
                    nir_iadd_imm(&b, addr, 4));
   b.shader->info.io_lowered = true;

   hk_preprocess_nir_internal(&pdev.vk, b.shader);
   nir_validate_shader(b.shader, "after hk_preprocess_nir_internal");

   unsigned stores = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(intr->intrinsic != nir_intrinsic_shader_clock);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_as_uint(intr->src[0]) == (stores ? 0 : 42));
            stores++;
         }
      }
   }
   CHECK(stores == 2);
   CHECK(!hk_nir_lower_shader_clock(b.shader));
   ralloc_free(b.shader);
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G,
   };
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE,
   };

   glsl_type_singleton_init_or_ref();
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned s = 0; s < ARRAY_SIZE(stages); ++s) {
         check_clock(chips[c], stages[s], SCOPE_SUBGROUP);
         check_clock(chips[c], stages[s], SCOPE_DEVICE);
      }
   }
   glsl_type_singleton_decref();

   printf("hk_shader_clock: OK\n");
   return 0;
}
