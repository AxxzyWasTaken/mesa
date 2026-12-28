/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

constexpr unsigned NR_INPUTS = 8;

uint32_t
bits(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

/* A vertex shader with scalar inputs, an Invariant position and a varying */
class ContractInvariant : public ::testing::Test {
 protected:
   ContractInvariant()
   {
      glsl_type_singleton_init_or_ref();
   }

   ~ContractInvariant() override
   {
      for (nir_shader *s : shaders)
         ralloc_free(s);
      glsl_type_singleton_decref();
   }

   void begin(bool invariant = true)
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options,
                                         "contract-invariant");
      shaders.push_back(b.shader);

      for (unsigned i = 0; i < NR_INPUTS; ++i) {
         nir_variable *var = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_float_type(), NULL);
         var->data.location = VERT_ATTRIB_GENERIC0 + i;
         in[i] = nir_load_var(&b, var);
      }

      pos = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(),
                                "pos");
      pos->data.location = VARYING_SLOT_POS;
      pos->data.invariant = invariant;

      vary = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(),
                                 "vary");
      vary->data.location = VARYING_SLOT_VAR0;
   }

   void store(nir_variable *var, nir_def *def)
   {
      nir_store_var(&b, var, nir_pad_vector(&b, def, 4),
                    BITFIELD_MASK(def->num_components));
   }

   bool run()
   {
      const bool progress = agx_nir_contract_invariant(b.shader);
      nir_validate_shader(b.shader, "after agx_nir_contract_invariant");
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      return progress;
   }

   unsigned count(nir_op op)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == op)
                  n += nir_instr_as_alu(instr)->def.num_components;
            }
         }
      }
      return n;
   }

   /* First component of an output for the given inputs */
   static float eval(const nir_shader *shader, gl_varying_slot slot,
                     const float (&values)[NR_INPUTS])
   {
      nir_shader *s = nir_shader_clone(NULL, shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder cb = nir_builder_create(impl);
      float result = NAN;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_variable *var = nir_intrinsic_get_var(intr, 0);
            if (var->data.mode != nir_var_shader_in)
               continue;
            cb.cursor = nir_before_instr(instr);
            nir_def_replace(
               &intr->def,
               nir_imm_float(
                  &cb, values[var->data.location - VERT_ATTRIB_GENERIC0]));
         }
      }

      nir_opt_copy_prop(s);
      nir_opt_constant_folding(s);

      bool found = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref ||
                nir_intrinsic_get_var(intr, 0)->data.location != (int)slot)
               continue;
            nir_scalar x = nir_scalar_resolved(intr->src[1].ssa, 0);
            EXPECT_TRUE(nir_scalar_is_const(x));
            if (nir_scalar_is_const(x)) {
               const uint32_t u = nir_scalar_as_uint(x);
               memcpy(&result, &u, sizeof(u));
               found = true;
            }
         }
      }
      EXPECT_TRUE(found);
      ralloc_free(s);
      return result;
   }

   nir_builder b;
   nir_def *in[NR_INPUTS];
   nir_variable *pos, *vary;
   std::vector<nir_shader *> shaders;
};

TEST_F(ContractInvariant, FusesOneProduct)
{
   begin();
   store(pos, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), in[2]));
   EXPECT_TRUE(run());

   EXPECT_EQ(count(nir_op_fmul), 0u);
   EXPECT_EQ(count(nir_op_fadd), 0u);
   EXPECT_EQ(count(nir_op_ffma_weak), 1u);

   /* The result must not be split or fused any further, and the backend always
    * fuses what is exact. */
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ffma_weak) {
            EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl & nir_fp_exact,
                      (unsigned)nir_fp_exact);
         }
      }
   }
   agx_nir_lower_ffma_weak(b.shader);
   EXPECT_EQ(count(nir_op_ffma), 1u);
   EXPECT_EQ(count(nir_op_ffma_weak), 0u);
}

TEST_F(ContractInvariant, MatrixRow)
{
   /* D3D dp4: 7 instructions become 5. The first sum has two products. */
   begin();
   nir_def *sum = nir_fmul(&b, in[0], in[4]);
   for (unsigned i = 1; i < 4; ++i)
      sum = nir_fadd(&b, sum, nir_fmul(&b, in[i], in[4 + i]));
   store(pos, sum);
   EXPECT_TRUE(run());

   EXPECT_EQ(count(nir_op_fmul), 2u);
   EXPECT_EQ(count(nir_op_fadd), 1u);
   EXPECT_EQ(count(nir_op_ffma_weak), 2u);
}

TEST_F(ContractInvariant, LeavesTwoProducts)
{
   /* ffma(a, b, c * d) and ffma(c, d, a * b) round differently, and shaders may
    * disagree about the order of the operands. */
   for (bool negate : {false, true}) {
      begin();
      nir_def *x = nir_fmul(&b, in[0], in[1]);
      nir_def *y = nir_fmul(&b, in[2], in[3]);
      store(pos, nir_fadd(&b, x, negate ? nir_fneg(&b, y) : y));
      run();

      EXPECT_EQ(count(nir_op_fmul), 2u);
      EXPECT_EQ(count(nir_op_fadd), 1u);
      EXPECT_EQ(count(nir_op_ffma_weak), 0u);
   }
}

TEST_F(ContractInvariant, HonoursNoContraction)
{
   /* spirv_to_nir() makes NoContraction instructions exact */
   for (unsigned which = 0; which < 3; ++which) {
      begin();
      b.fp_math_ctrl = which == 0 ? nir_fp_exact : nir_fp_fast_math;
      nir_def *mul = nir_fmul(&b, in[0], in[1]);
      b.fp_math_ctrl = which == 1 ? nir_fp_exact : nir_fp_fast_math;
      nir_def *add = nir_fadd(&b, mul, in[2]);
      b.fp_math_ctrl = nir_fp_fast_math;
      store(pos, add);
      run();

      const bool fuse = which == 2;
      EXPECT_EQ(count(nir_op_ffma_weak), fuse ? 1u : 0u) << which;
      EXPECT_EQ(count(nir_op_fmul), fuse ? 0u : 1u) << which;
      EXPECT_EQ(count(nir_op_fadd), fuse ? 0u : 1u) << which;
   }
}

TEST_F(ContractInvariant, LeavesOtherOutputs)
{
   /* Only Invariant outputs. Others stay inexact for nir_opt_algebraic. */
   begin();
   store(pos, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), in[2]));
   store(vary, nir_fadd(&b, nir_fmul(&b, in[3], in[4]), in[5]));
   EXPECT_TRUE(run());

   EXPECT_EQ(count(nir_op_ffma_weak), 1u);
   EXPECT_EQ(count(nir_op_fmul), 1u);
   EXPECT_EQ(count(nir_op_fadd), 1u);
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_fadd) {
            EXPECT_FALSE(nir_alu_instr_is_exact(nir_instr_as_alu(instr)));
         }
      }
   }

   begin(false);
   store(pos, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), in[2]));
   EXPECT_FALSE(run());
   EXPECT_EQ(count(nir_op_ffma_weak), 0u);
}

TEST_F(ContractInvariant, LeavesHalfFloats)
{
   begin();
   nir_def *h[3];
   for (unsigned i = 0; i < 3; ++i)
      h[i] = nir_f2f16(&b, in[i]);
   store(pos, nir_f2f32(&b, nir_fadd(&b, nir_fmul(&b, h[0], h[1]), h[2])));
   run();

   EXPECT_EQ(count(nir_op_ffma_weak), 0u);
}

TEST_F(ContractInvariant, FusesVectorsByComponent)
{
   /* x and z have one product, y has two and w has none */
   begin();
   nir_def *mul = nir_fmul(&b, nir_vec4(&b, in[0], in[1], in[2], in[3]),
                           nir_vec4(&b, in[4], in[5], in[6], in[7]));
   nir_def *lhs = nir_vec4(&b, nir_channel(&b, mul, 2), nir_channel(&b, mul, 1),
                           in[0], in[1]);
   nir_def *rhs = nir_vec4(&b, in[3], nir_channel(&b, mul, 0),
                           nir_channel(&b, mul, 3), in[2]);
   store(pos, nir_fadd(&b, lhs, rhs));
   EXPECT_TRUE(run());
   EXPECT_EQ(count(nir_op_ffma_weak), 2u);

   const float v[NR_INPUTS] = {1.1f, 2.3f, 3.7f, 4.9f, 5.3f, 6.1f, 7.7f, 8.9f};
   EXPECT_EQ(bits(eval(b.shader, VARYING_SLOT_POS, v)),
             bits(fmaf(v[2], v[6], v[3])));
}

TEST_F(ContractInvariant, KeepsSigns)
{
   /* With these inputs nothing rounds, so fusing must not change a bit. That
    * includes the sign of zero. */
   const float special[] = {0.0f, -0.0f, 1.0f, -2.0f, INFINITY, -INFINITY};

   for (unsigned form = 0; form < 7; ++form) {
      begin();
      nir_def *x = nir_fmul(&b, in[0], in[1]);
      nir_def *c = in[2], *r = NULL;
      switch (form) {
      case 0:
         r = nir_fadd(&b, x, c);
         break;
      case 1:
         r = nir_fadd(&b, c, x);
         break;
      case 2:
         r = nir_fsub(&b, x, c);
         break;
      case 3:
         r = nir_fsub(&b, c, x);
         break;
      case 4:
         r = nir_fadd(&b, c, nir_fneg(&b, x));
         break;
      case 5:
         r = nir_fsub(&b, c, nir_fneg(&b, x));
         break;
      case 6:
         r = nir_fsub(&b, nir_fneg(&b, x), c);
         break;
      }
      store(pos, r);

      nir_shader *before = nir_shader_clone(NULL, b.shader);
      shaders.push_back(before);
      EXPECT_TRUE(run());
      EXPECT_EQ(count(nir_op_ffma_weak), 1u) << form;

      for (float v0 : special) {
         for (float v1 : special) {
            for (float v2 : special) {
               const float v[NR_INPUTS] = {v0, v1, v2};
               const float want = eval(before, VARYING_SLOT_POS, v);
               const float got = eval(b.shader, VARYING_SLOT_POS, v);
               if (std::isnan(want))
                  EXPECT_TRUE(std::isnan(got));
               else
                  EXPECT_EQ(bits(got), bits(want))
                     << form << ": " << v0 << ", " << v1 << ", " << v2;
            }
         }
      }
   }
}

TEST_F(ContractInvariant, SameExpressionSameBits)
{
   /* A depth pass, and a color pass whose compiler ordered, grouped and reused
    * the same position arithmetic differently. A difference in any bit of the
    * position is Z-fighting in the application. */
   begin();
   {
      nir_def *sum =
         nir_fadd(&b, nir_fmul(&b, in[0], in[4]), nir_fmul(&b, in[1], in[5]));
      sum = nir_fadd(&b, sum, nir_fmul(&b, in[2], in[6]));
      sum = nir_fadd(&b, sum, in[7]);
      sum = nir_fadd(&b, sum, nir_fmul(&b, sum, in[3]));
      store(pos, sum);
   }
   nir_shader *depth = b.shader;
   nir_shader *unfused = nir_shader_clone(NULL, depth);
   shaders.push_back(unfused);
   EXPECT_TRUE(run());

   begin();
   {
      nir_variable *temp =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "r0");
      nir_def *mul = nir_fmul(&b, nir_vec4(&b, in[5], in[6], in[4], in[3]),
                              nir_vec4(&b, in[1], in[2], in[0], in[3]));
      nir_store_var(&b, temp, mul, 0xf);
      nir_def *r0 = nir_load_var(&b, temp);

      nir_def *sum =
         nir_fadd(&b, nir_channel(&b, r0, 0), nir_channel(&b, r0, 2));
      sum = nir_fadd(&b, nir_channel(&b, r0, 1), sum);
      sum = nir_fadd(&b, in[7], sum);
      nir_def *scaled = nir_fmul(&b, in[3], sum);
      nir_def *result = nir_fadd(&b, scaled, sum);
      store(pos, result);

      /* Every product and sum has another user */
      store(vary,
            nir_vec4(&b, nir_fadd(&b, scaled, in[0]), nir_channel(&b, r0, 1),
                     sum, nir_channel(&b, r0, 0)));
   }
   nir_shader *color = b.shader;
   EXPECT_TRUE(run());

   std::mt19937 rng(1);
   std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
   unsigned changed = 0;
   for (unsigned n = 0; n < 500; ++n) {
      float v[NR_INPUTS];
      for (float &f : v)
         f = dist(rng);

      const uint32_t d = bits(eval(depth, VARYING_SLOT_POS, v));
      ASSERT_EQ(d, bits(eval(color, VARYING_SLOT_POS, v))) << n;
      changed += d != bits(eval(unfused, VARYING_SLOT_POS, v));
   }

   /* The inputs do tell fused and unfused arithmetic apart */
   EXPECT_GT(changed, 100u);
}

static bool
mark_progress_for_test(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return true;
}

static bool
nested_progress_then_contract(nir_shader *nir)
{
   bool progress = false;
   NIR_PASS(progress, nir, mark_progress_for_test);
   NIR_PASS(progress, nir, agx_nir_contract_invariant);
   return progress;
}

TEST_F(ContractInvariant, NoInvariantPreservesMetadataValidationFlag)
{
   begin(false);
   store(vary, nir_fadd(&b, nir_fmul(&b, in[0], in[1]), in[2]));

   /* Mirror hk_nir_pre_invariant(): an earlier pass makes progress, then
    * agx_nir_contract_invariant() exits early without progress. The outer
    * NIR_PASS checks nir_metadata_not_properly_reset on return true.
    */
   bool progress = false;
   NIR_PASS(progress, b.shader, nested_progress_then_contract);
   EXPECT_TRUE(progress);
}

} // namespace
