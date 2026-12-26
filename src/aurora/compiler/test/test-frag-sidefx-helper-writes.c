/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that agx_nir_lower_frag_sidefx() marks writes wrapped by
 * nir_lower_helper_writes() with ACCESS_INCLUDE_HELPERS so repeated passes
 * (hk_preprocess_nir + hk_lower_nir) do not emit duplicate
 * is_helper_invocation guards while still guarding newly synthesized writes.
 */

#include "aurora/compiler/agx_compiler.h"
#include "compiler/nir/nir_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static bool
lower_bindless_atomic_to_global_preserving_access(nir_builder *b,
                                                  nir_intrinsic_instr *intr,
                                                  void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_atomic)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *addr = nir_imm_int64(b, UINT64_C(0x400000000));
   nir_def *res = nir_global_atomic(b, 32, addr, intr->src[3].ssa,
                                    .atomic_op = nir_intrinsic_atomic_op(intr),
                                    .access = nir_intrinsic_access(intr));
   nir_def_replace(&intr->def, res);
   return true;
}

static void
test_repeated_sidefx_idempotent(bool g17p)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_repeat_%u", g17p);

   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
   nir_def *handle = nir_load_preamble(&b, 2, 32, .base = 16);
   nir_def *val = nir_imm_int(&b, 42);
   nir_bindless_image_atomic(
      &b, 32, handle, coord, nir_imm_int(&b, 0), val,
      .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
      .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_umin,
      .access = ACCESS_COHERENT);
   b.shader->info.writes_memory = true;
   b.shader->info.io_lowered = true;

   /* First pass (hk_preprocess_nir). */
   CHECK(agx_nir_lower_frag_sidefx(b.shader, g17p));
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 1);

   /* Verify the wrapped intrinsic now carries ACCESS_INCLUDE_HELPERS. */
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_bindless_image_atomic) {
            CHECK(nir_intrinsic_access(nir_instr_as_intrinsic(instr)) &
                  ACCESS_INCLUDE_HELPERS);
            found = true;
         }
      }
   }
   CHECK(found);

   /* Lower bindless_image_atomic -> global_atomic preserving access, mirroring
    * lower_agx3_bindless_image_atomic(), then run a second pass (hk_lower_nir).
    */
   CHECK(nir_shader_intrinsics_pass(
      b.shader, lower_bindless_atomic_to_global_preserving_access,
      nir_metadata_control_flow, NULL));
   agx_nir_lower_frag_sidefx(b.shader, g17p);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 1);

   /* A newly synthesized write without ACCESS_INCLUDE_HELPERS before a later
    * pass must still be guarded. */
   b.cursor = nir_before_impl(b.impl);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, UINT64_C(0x500000000)),
                     nir_imm_int(&b, 7), .atomic_op = nir_atomic_op_iadd,
                     .access = ACCESS_COHERENT);
   agx_nir_lower_frag_sidefx(b.shader, g17p);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 2);

   ralloc_free(b.shader);
}

static void
test_plain_store_sample_shading_upgrade(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_plain_store_upgrade");

   nir_store_global(&b, nir_imm_int(&b, 99),
                    nir_imm_int64(&b, UINT64_C(0x600000000)),
                    .align_mul = 4, .write_mask = 1,
                    .access = ACCESS_COHERENT);
   b.shader->info.writes_memory = true;
   b.shader->info.io_lowered = true;

   /* Legacy pass without sample shading leaves plain stores unguarded and must
    * not set ACCESS_INCLUDE_HELPERS on them. */
   b.shader->info.fs.uses_sample_shading = false;
   CHECK(agx_nir_lower_frag_sidefx(b.shader, false));
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 0);

   /* Enabling sample shading later must still guard the plain store once. */
   b.shader->info.fs.uses_sample_shading = true;
   agx_nir_lower_frag_sidefx(b.shader, false);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 1);

   /* Re-running once guarded must not double-wrap. */
   agx_nir_lower_frag_sidefx(b.shader, false);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_is_helper_invocation) == 1);

   ralloc_free(b.shader);
}

int
main(void)
{
   test_repeated_sidefx_idempotent(true);
   test_repeated_sidefx_idempotent(false);
   test_plain_store_sample_shading_upgrade();
   return 0;
}
