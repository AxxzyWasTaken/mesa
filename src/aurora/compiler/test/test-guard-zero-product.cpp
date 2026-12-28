/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

class GuardZeroAccumulation : public ::testing::Test {
 protected:
   GuardZeroAccumulation()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~GuardZeroAccumulation()
   {
      glsl_type_singleton_decref();
   }
};

enum class Variant {
   Texture,
   Arithmetic,
   ReadOnly,
   ConstantLoad,
   Volatile,
   SideEffect,
   Derivative,
   NonUnitFallback,
   Unclamped,
   Exact,
   OtherUse,
   OtherPhi,
   StrictProduct,
   StrictScale,
   Small,
   LateFactor,
};

static void
check_weight(Variant variant, bool expect_guard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guard_zero_product");
   nir_builder pre =
      nir_builder_at(nir_after_impl(nir_shader_get_preamble(b.shader)));
   agx_test_store_preamble(&pre, nir_imm_float(&pre, 1.0f), 0);

   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *cond = nir_flt_imm(&b, x, 100.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *scale = agx_test_load_preamble(&b, 1, 32, 0);

   /* Visibility may be one when the light has no shadow. */
   nir_if *has_shadow = nir_push_if(&b, nir_flt_imm(&b, x, 10.0f));
   nir_def *shadow = variant == Variant::Unclamped ? x : nir_fsat(&b, x);
   nir_pop_if(&b, has_shadow);
   nir_def *visibility = nir_if_phi(&b, shadow, one);

   nir_def *fallback =
      variant == Variant::NonUnitFallback ? nir_imm_float(&b, 0.0f) : one;
   nir_if *branch = nir_push_if(&b, cond);
   nir_def *v = x;
   unsigned ops = variant == Variant::Small ? 12 : 160;
   for (unsigned i = 0; i < ops; ++i)
      v = nir_ffma(&b, v, scale, x);

   if (variant == Variant::Texture) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, v, x));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      v = nir_channel(&b, &tex->def, 0);
   } else if (variant == Variant::ConstantLoad) {
      nir_def *load = nir_load_constant_agx(
         &b, 1, 32, nir_imm_int64(&b, 0x1000), nir_imm_int(&b, 0),
         .access = ACCESS_CAN_SPECULATE, .format = PIPE_FORMAT_R32_UINT);
      v = nir_fmul(&b, v, load);
   } else if (variant == Variant::ReadOnly || variant == Variant::Volatile) {
      unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
      if (variant == Variant::Volatile)
         access = ACCESS_NON_WRITEABLE | ACCESS_VOLATILE;
      nir_def *load =
         nir_load_agx(&b, 1, 32, nir_imm_int64(&b, 0x1000), nir_imm_int(&b, 0),
                      .access = static_cast<gl_access_qualifier>(access),
                      .format = PIPE_FORMAT_R32_UINT);
      v = nir_fmul(&b, v, load);
   } else if (variant == Variant::Derivative) {
      v = nir_ddx(&b, v);
   } else if (variant == Variant::SideEffect) {
      nir_store_ssbo(&b, v, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 1, .align_mul = 4);
   }

   nir_pop_if(&b, branch);
   nir_def *weight = nir_if_phi(&b, v, fallback);
   nir_def *other = variant == Variant::OtherPhi ? nir_if_phi(&b, x, one) : x;
   if (variant == Variant::LateFactor)
      visibility = nir_fsat(&b, x);

   nir_def *factor = nir_fmul(&b, visibility, scale);
   nir_def *product = nir_fmul(&b, weight, factor);
   if (variant == Variant::Exact)
      nir_def_as_alu(product)->fp_math_ctrl = nir_fp_exact;
   if (variant == Variant::StrictProduct)
      nir_def_as_alu(product)->fp_math_ctrl = nir_fp_preserve_nan;
   if (variant == Variant::StrictScale)
      nir_def_as_alu(factor)->fp_math_ctrl = nir_fp_preserve_signed_zero;
   if (variant == Variant::OtherUse)
      other = weight;
   nir_store_output(
      &b, nir_fadd(&b, product, other), nir_imm_int(&b, 0), .write_mask = 1,
      .src_type = nir_type_float32,
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});

   nir_validate_shader(b.shader, "before zero product guard");
   nir_metadata_set_validation_flag(b.shader);
   EXPECT_EQ(agx_nir_opt_guard_zero_product(b.shader), expect_guard);
   nir_metadata_check_validation_flag(b.shader);
   nir_validate_shader(b.shader, "after zero product guard");

   if (expect_guard) {
      nir_alu_instr *both = nir_def_as_alu(branch->condition.ssa);
      ASSERT_EQ(both->op, nir_op_iand);
      EXPECT_EQ(both->src[0].src.ssa, cond);
      nir_def *active = both->src[1].src.ssa;
      if (variant == Variant::Texture) {
         nir_alu_instr *any = nir_def_as_alu(active);
         ASSERT_EQ(any->op, nir_op_ine);
         nir_intrinsic_instr *vote = nir_def_as_intrinsic(any->src[0].src.ssa);
         ASSERT_EQ(vote->intrinsic, nir_intrinsic_quad_ballot_agx);
         EXPECT_EQ(vote->instr.block, both->instr.block);
         active = vote->src[0].ssa;
      }
      nir_alu_instr *nonzero = nir_def_as_alu(active);
      ASSERT_EQ(nonzero->op, nir_op_ine);
      nir_alu_instr *mag = nir_def_as_alu(nonzero->src[0].src.ssa);
      ASSERT_EQ(mag->op, nir_op_iand);
      EXPECT_EQ(mag->src[0].src.ssa, visibility);
      EXPECT_EQ(nir_src_as_uint(mag->src[1].src), 0x7fffffffu);
   } else {
      EXPECT_EQ(branch->condition.ssa, cond);
   }

   ralloc_free(b.shader);
}

TEST_F(GuardZeroAccumulation, PreservesImplicitGradients)
{
   check_weight(Variant::Texture, true);
   check_weight(Variant::Arithmetic, true);
   check_weight(Variant::ReadOnly, true);
   check_weight(Variant::ConstantLoad, true);
}

TEST_F(GuardZeroAccumulation, KeepsObservableOrStrictWork)
{
   for (Variant v :
        {Variant::SideEffect, Variant::Volatile, Variant::OtherUse,
         Variant::OtherPhi, Variant::Derivative, Variant::NonUnitFallback,
         Variant::Unclamped, Variant::Exact, Variant::StrictProduct,
         Variant::StrictScale, Variant::Small, Variant::LateFactor}) {
      SCOPED_TRACE(static_cast<int>(v));
      check_weight(v, false);
   }
}

} /* namespace */
