/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <cmath>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class FiniteChecks : public testing::Test {
 protected:
   FiniteChecks()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "finite-checks");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      for (unsigned i = 0; i < 2; ++i) {
         x[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                .base = (int)(4 * i), .align_mul = 4);
      }
   }
   ~FiniteChecks() { ralloc_free(b.shader); }

   nir_def *is_nan(nir_def *v) { return nir_fneu(&b, v, v); }
   nir_def *is_inf(nir_def *v)
   {
      return nir_feq_imm(&b, nir_fabs(&b, v), INFINITY);
   }

   static unsigned nr_compares(nir_shader *s)
   {
      unsigned n = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu)
               n += nir_op_infos[nir_instr_as_alu(instr)->op].output_type ==
                       nir_type_bool1 &&
                    nir_op_infos[nir_instr_as_alu(instr)->op].input_types[0] ==
                       nir_type_float;
         }
      }
      return n;
   }

   static bool eval(const nir_shader *shader, const float *values)
   {
      nir_shader *s = nir_shader_clone(NULL, shader);
      bool result = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shared)
               continue;
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            nir_def_rewrite_uses(
               &intr->def,
               nir_imm_float(&c, values[nir_intrinsic_base(intr) / 4]));
         }
      }
      nir_opt_constant_folding(s);
      nir_opt_copy_prop(s);
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_shared)
               continue;
            EXPECT_TRUE(nir_src_is_const(intr->src[0]));
            result = nir_src_as_uint(intr->src[0]) != 0;
         }
      }
      ralloc_free(s);
      return result;
   }

   void check(nir_def *condition, bool expected, unsigned compares)
   {
      nir_store_shared(&b, nir_b2i32(&b, condition), nir_imm_int(&b, 64),
                       .write_mask = 1, .align_mul = 4);
      nir_shader *before = nir_shader_clone(NULL, b.shader);
      EXPECT_EQ(agx_nir_opt_finite_checks(b.shader), expected);
      nir_validate_shader(b.shader, "finite-checks");
      nir_opt_algebraic(b.shader);
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      EXPECT_EQ(nr_compares(b.shader), compares);

      const float v[] = {0.0f,  -0.0f,    1.0f,      -1.0f, 3e38f,
                         -3e38f, INFINITY, -INFINITY, NAN,   -NAN};
      for (float p : v) {
         for (float q : v) {
            const float values[] = {p, q};
            EXPECT_EQ(eval(b.shader, values), eval(before, values))
               << p << " " << q;
         }
      }
      ralloc_free(before);
   }

   nir_builder b;
   nir_def *x[2];
};

TEST_F(FiniteChecks, AnyNanOrAnyInf)
{
   nir_def *nan = nir_ior(&b, is_nan(x[0]), is_nan(x[1]));
   nir_def *inf = nir_ior(&b, is_inf(x[0]), is_inf(x[1]));
   check(nir_ior(&b, nan, inf), true, 2);
}

TEST_F(FiniteChecks, NegatedTests)
{
   nir_def *nan = nir_inot(&b, nir_ior(&b, is_nan(x[0]), is_nan(x[1])));
   nir_def *inf = nir_inot(&b, nir_ior(&b, is_inf(x[1]), is_inf(x[0])));
   check(nir_iand(&b, nir_iand(&b, inf, nir_flt_imm(&b, x[0], 2.0)), nan), true,
         3);
}

TEST_F(FiniteChecks, OrderedComparison)
{
   nir_def *finite = nir_iand(&b, nir_feq(&b, x[0], x[0]),
                              nir_fneu(&b, nir_fabs(&b, x[0]),
                                       nir_imm_float(&b, INFINITY)));
   check(nir_iand(&b, finite, nir_flt(&b, nir_imm_float(&b, 0.0), x[0])), true,
         2);
}

/* A negated comparison holds for NaN, and != does. */
TEST_F(FiniteChecks, UnorderedComparison)
{
   nir_def *less = nir_inot(&b, nir_flt(&b, x[0], x[1]));
   nir_def *equal = nir_fneu(&b, x[1], nir_imm_float(&b, 1.0));
   nir_def *other = nir_iand(&b, less, equal);
   nir_def *either = nir_ior(&b, is_nan(x[0]), nir_feq(&b, x[1], x[1]));
   check(nir_iand(&b, other, either), false, 4);
}

/* Different values, and the two tests under different operators. */
TEST_F(FiniteChecks, UnrelatedTests)
{
   nir_def *pair = nir_iand(&b, nir_feq(&b, x[0], x[0]),
                            nir_inot(&b, is_inf(x[1])));
   nir_def *any = nir_ior(&b, pair, is_inf(x[0]));
   check(nir_ior(&b, any, nir_feq_imm(&b, x[1], 2.0)), false, 4);
}

/* SPIR-V without float controls: only isnan() keeps NaN. A comparison that takes
 * over the test has to keep it, too.
 */
TEST_F(FiniteChecks, PlainComparison)
{
   nir_def *number = nir_inot(&b, is_nan(x[0]));
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *near = nir_flt(&b, nir_fabs(&b, x[0]), x[1]);
   check(nir_inot(&b, nir_iand(&b, number, near)), true, 1);
}

} // namespace
