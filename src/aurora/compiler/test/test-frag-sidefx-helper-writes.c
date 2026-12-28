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

static void
test_depth_never_emulation_coverage(bool g17p)
{
   /* 1. Side-effecting FS writing depth or stencil must still emit
    *    VK_COMPARE_OP_NEVER emulation and stay idempotent across reruns. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_zs_%u_%u", g17p, mode);
      nir_store_global(&b, nir_imm_int(&b, 1),
                       nir_imm_int64(&b, UINT64_C(0x700000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT);
      if (mode == 0) {
         nir_store_output(&b, nir_imm_float(&b, 0.5f), nir_imm_int(&b, 0),
                          .io_semantics.location = FRAG_RESULT_DEPTH,
                          .src_type = nir_type_float32);
         b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      } else {
         nir_store_output(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 0),
                          .io_semantics.location = FRAG_RESULT_STENCIL,
                          .src_type = nir_type_uint32);
         b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_STENCIL);
      }
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0,
                       .src_type = nir_type_float32);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.writes_memory = true;
      b.shader->info.io_lowered = true;

      CHECK(agx_nir_lower_frag_sidefx(b.shader, g17p));
      nir_validate_shader(b.shader, "after sidefx writes_zs");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_demote_if) == 1);
      CHECK(b.shader->info.fs.uses_discard);

      /* Second run must stay idempotent. */
      CHECK(!agx_nir_lower_frag_sidefx(b.shader, g17p));
      nir_validate_shader(b.shader, "after sidefx writes_zs rerun");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_demote_if) == 1);
      ralloc_free(b.shader);
   }

   /* 2. Side-effecting FS with pre-existing sample_mask_agx (g17p) must not
    *    double-test or add FragDepth, yet must still emit depth-NEVER. */
   if (g17p) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_preexisting_smask");
      nir_store_global(&b, nir_imm_int(&b, 2),
                       nir_imm_int64(&b, UINT64_C(0x710000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT);
      nir_def *mask = nir_imm_intN_t(&b, 0xFF, 16);
      nir_sample_mask_agx(&b, mask, mask);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0,
                       .src_type = nir_type_float32);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.writes_memory = true;
      b.shader->info.io_lowered = true;

      CHECK(agx_nir_lower_frag_sidefx(b.shader, true));
      nir_validate_shader(b.shader, "after sidefx pre-existing sample_mask");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_sample_mask_agx) == 1);
      CHECK(!(b.shader->info.outputs_written &
              BITFIELD64_BIT(FRAG_RESULT_DEPTH)));
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_demote_if) == 1);

      CHECK(!agx_nir_lower_frag_sidefx(b.shader, true));
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      ralloc_free(b.shader);
   }

   /* 3. early_fragment_tests must NOT emit depth-NEVER emulation (the driver
    *    leaves hardware depth compare intact when early_fragment_tests is set). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_early_%u", g17p);
      nir_store_global(&b, nir_imm_int(&b, 3),
                       nir_imm_int64(&b, UINT64_C(0x720000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT);
      b.shader->info.writes_memory = true;
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.io_lowered = true;

      agx_nir_lower_frag_sidefx(b.shader, g17p);
      nir_validate_shader(b.shader, "after sidefx early_fragment_tests");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_demote_if) == 0);
      CHECK(!b.shader->info.fs.uses_discard);
      ralloc_free(b.shader);
   }

   /* 4. Legacy non-ZS side-effecting FS keeps NaN depth bias without setting
    *    uses_discard even across repeated calls. */
   if (!g17p) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_legacy_repeat");
      nir_store_global(&b, nir_imm_int(&b, 4),
                       nir_imm_int64(&b, UINT64_C(0x730000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT);
      b.shader->info.writes_memory = true;
      b.shader->info.io_lowered = true;

      CHECK(agx_nir_lower_frag_sidefx(b.shader, false));
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(!b.shader->info.fs.uses_discard);
      CHECK(!agx_nir_lower_frag_sidefx(b.shader, false));
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(!b.shader->info.fs.uses_discard);
      ralloc_free(b.shader);
   }

   /* 5. Post-lowering shaders that already contain lowered Z/S or epilog
    *    export intrinsics must not receive newly synthesized pre-lowering
    *    store_output or load_depth_never_agx / demote_if intrinsics. */
   for (unsigned lowered_kind = 0; lowered_kind < 2; ++lowered_kind) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_lowered_%u_%u", g17p,
         lowered_kind);
      nir_store_global(&b, nir_imm_int(&b, 5),
                       nir_imm_int64(&b, UINT64_C(0x740000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT | ACCESS_INCLUDE_HELPERS);
      if (lowered_kind == 0) {
         nir_store_zs_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                          nir_imm_float(&b, 0.5f), nir_undef(&b, 1, 16),
                          .base = 1);
         b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      } else {
         nir_export_agx(&b, nir_imm_float(&b, 0.5f), .base = 0);
         b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      }
      b.shader->info.writes_memory = true;
      b.shader->info.io_lowered = true;

      CHECK(!agx_nir_lower_frag_sidefx(b.shader, g17p));
      nir_validate_shader(b.shader, "after sidefx lowered outputs");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_demote_if) == 0);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_output) == 0);
      CHECK(!b.shader->info.fs.uses_discard);
      ralloc_free(b.shader);
   }

   /* 6. A shader carrying store_local_pixel_agx without lowered Z/S or epilog
    *    exports still runs Z/S lowering downstream and must still receive late
    *    depth feedback and depth-NEVER emulation. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sidefx_tile_store_%u", g17p);
      nir_store_global(&b, nir_imm_int(&b, 6),
                       nir_imm_int64(&b, UINT64_C(0x750000000)),
                       .align_mul = 4, .write_mask = 1,
                       .access = ACCESS_COHERENT | ACCESS_INCLUDE_HELPERS);
      nir_store_local_pixel_agx(&b, nir_imm_vec4(&b, 1, 0, 0, 1),
                                nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R32_UINT, .target = 0);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.writes_memory = true;
      b.shader->info.io_lowered = true;

      CHECK(agx_nir_lower_frag_sidefx(b.shader, g17p));
      nir_validate_shader(b.shader, "after sidefx tile store");
      CHECK(count_intrinsics(b.shader, nir_intrinsic_store_output) == 1);
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_depth_never_agx) == 1);
      CHECK(b.shader->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH));
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_repeated_sidefx_idempotent(true);
   test_repeated_sidefx_idempotent(false);
   test_plain_store_sample_shading_upgrade();
   test_depth_never_emulation_coverage(true);
   test_depth_never_emulation_coverage(false);
   return 0;
}
