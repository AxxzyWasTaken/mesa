/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <array>
#include <cfloat>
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

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            ++n;
      }
   }
   return n;
}

static bool
eval_n(const nir_shader *shader, const float *values, unsigned count)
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
         unsigned idx = nir_intrinsic_base(intr) / 4;
         EXPECT_LT(idx, count);
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def_rewrite_uses(&intr->def, nir_imm_float(&c, values[idx]));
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

static const float special_f32[] = {
   0.0f,         -0.0f,    FLT_TRUE_MIN, -FLT_TRUE_MIN,
   1.0f,         -1.0f,    FLT_MAX,      -FLT_MAX,
   INFINITY,     -INFINITY, NAN,         -NAN,
};

TEST(FiniteChecksReduce, Vec4ConjunctionAndDisjunctionBothTargets)
{
   for (bool is_disj : {false, true}) {
      for (bool has_fcmpsel_abs : {true, false}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "reduce-vec4");
         b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

         nir_def *v[4];
         for (unsigned i = 0; i < 4; ++i) {
            v[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = (int)(4 * i), .align_mul = 4);
         }

         nir_def *cond = NULL;
         if (is_disj) {
            nir_def *nan = nir_ior(&b,
                                   nir_ior(&b, nir_fneu(&b, v[0], v[0]),
                                           nir_fneu(&b, v[1], v[1])),
                                   nir_ior(&b, nir_fneu(&b, v[2], v[2]),
                                           nir_fneu(&b, v[3], v[3])));
            nir_def *inf = nir_ior(
               &b,
               nir_ior(&b, nir_feq_imm(&b, nir_fabs(&b, v[0]), INFINITY),
                       nir_feq_imm(&b, nir_fabs(&b, v[1]), INFINITY)),
               nir_ior(&b, nir_feq_imm(&b, nir_fabs(&b, v[2]), INFINITY),
                       nir_feq_imm(&b, nir_fabs(&b, v[3]), INFINITY)));
            cond = nir_ior(&b, nan, inf);
         } else {
            for (unsigned i = 0; i < 4; ++i) {
               nir_def *fin = nir_flt(&b, nir_fabs(&b, v[i]),
                                      nir_imm_float(&b, INFINITY));
               cond = cond ? nir_iand(&b, cond, fin) : fin;
            }
         }

         nir_store_shared(&b, nir_b2i32(&b, cond), nir_imm_int(&b, 64),
                          .write_mask = 1, .align_mul = 4);
         nir_shader *before = nir_shader_clone(NULL, b.shader);

         if (is_disj) {
            EXPECT_TRUE(agx_nir_opt_finite_checks(b.shader));
         }
         nir_opt_algebraic(b.shader);
         nir_opt_constant_folding(b.shader);
         nir_opt_copy_prop(b.shader);
         nir_opt_dce(b.shader);

         EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, has_fcmpsel_abs));
         nir_validate_shader(b.shader, "reduce-vec4");
         /* Algebraic / constant-folding passes must not fold away the exact
          * zero-product chain (no_fast_math). */
         nir_opt_algebraic(b.shader);
         nir_opt_constant_folding(b.shader);
         nir_opt_copy_prop(b.shader);
         nir_opt_dce(b.shader);

         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 3u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_iand), 0u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ior), 0u);
         if (has_fcmpsel_abs) {
            EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 0u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 1u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
         } else {
            EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 1u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 0u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_fabs), 0u);
         }

         /* Check every single-channel special value in every lane + paired
          * special values (e.g. +inf with -inf, subnormals with FLT_MAX). */
         for (unsigned lane = 0; lane < 4; ++lane) {
            for (float s : special_f32) {
               float vals[4] = {1.0f, -FLT_MAX, FLT_TRUE_MIN, -0.0f};
               vals[lane] = s;
               EXPECT_EQ(eval_n(b.shader, vals, 4), eval_n(before, vals, 4))
                  << "disj=" << is_disj << " abs=" << has_fcmpsel_abs
                  << " lane=" << lane << " val=" << s;
            }
         }
         for (float a : special_f32) {
            for (float c : special_f32) {
               float vals[4] = {a, c, 0.5f, -0.5f};
               EXPECT_EQ(eval_n(b.shader, vals, 4), eval_n(before, vals, 4));
            }
         }

         ralloc_free(before);
         ralloc_free(b.shader);
      }
   }
}

TEST(FiniteChecksReduce, StandaloneK1AndBcselForms)
{
   /* Standalone K=1: lowered only when !has_fcmpsel_abs. */
   for (bool has_fcmpsel_abs : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "reduce-k1");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .align_mul = 4);
      nir_def *fin = nir_flt(&b, nir_fabs(&b, x), nir_imm_float(&b, INFINITY));
      nir_store_shared(&b, nir_b2i32(&b, fin), nir_imm_int(&b, 64),
                       .write_mask = 1, .align_mul = 4);
      nir_shader *before = nir_shader_clone(NULL, b.shader);

      EXPECT_EQ(agx_nir_reduce_finite_checks(b.shader, has_fcmpsel_abs),
                !has_fcmpsel_abs);
      nir_validate_shader(b.shader, "reduce-k1");
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);

      if (!has_fcmpsel_abs) {
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 0u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_fabs), 0u);
      }
      for (float s : special_f32)
         EXPECT_EQ(eval_n(b.shader, &s, 1), eval_n(before, &s, 1));

      ralloc_free(before);
      ralloc_free(b.shader);
   }

   /* All four boolean bcsel encodings of AND / OR trees must reduce cleanly
    * without requiring nir_opt_algebraic. */
   for (unsigned form = 0; form < 4; ++form) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "reduce-bcsel");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 4, .align_mul = 4);
      nir_def *f0 = nir_flt(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, x1), nir_imm_float(&b, INFINITY));

      nir_def *tree = NULL;
      switch (form) {
      case 0: /* bcsel(f0, f1, false) == f0 && f1 */
         tree = nir_bcsel(&b, f0, f1, nir_imm_false(&b));
         break;
      case 1: /* bcsel(f0, !f1, true) == !f0 || !f1 */
         tree = nir_bcsel(&b, f0, nir_inot(&b, f1), nir_imm_true(&b));
         break;
      case 2: /* bcsel(!f0, true, !f1) == !f0 || !f1 */
         tree = nir_bcsel(&b, nir_inot(&b, f0), nir_imm_true(&b),
                          nir_inot(&b, f1));
         break;
      case 3: /* bcsel(!f0, false, f1) == f0 && f1 */
         tree = nir_bcsel(&b, nir_inot(&b, f0), nir_imm_false(&b), f1);
         break;
      }

      nir_store_shared(&b, nir_b2i32(&b, tree), nir_imm_int(&b, 64),
                       .write_mask = 1, .align_mul = 4);
      nir_shader *before = nir_shader_clone(NULL, b.shader);

      EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, false));
      nir_validate_shader(b.shader, "reduce-bcsel");
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);

      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 0u) << "form=" << form;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 1u) << "form=" << form;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u) << "form=" << form;

      for (float p : special_f32) {
         for (float q : special_f32) {
            float vals[2] = {p, q};
            EXPECT_EQ(eval_n(b.shader, vals, 2), eval_n(before, vals, 2))
               << "form=" << form << " p=" << p << " q=" << q;
         }
      }

      ralloc_free(before);
      ralloc_free(b.shader);
   }
}

TEST(FiniteChecksReduce, CanonicalizeOrderedNotInfAndDedupChannels)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "canon-dedup");
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

   nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                 .base = 0, .align_mul = 4);
   nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                 .base = 4, .align_mul = 4);

   /* !(abs(x0) >= +inf) paired with ordered (x0 > 0) canonicalizes to exact
    * finite(x0), then combines with finite(x1) while deduplicating repeated
    * finite(x0). */
   nir_def *not_inf0 =
      nir_inot(&b, nir_fge(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY)));
   nir_def *pos0 = nir_flt(&b, nir_imm_float(&b, 0.0f), x0);
   nir_def *fin0_dup =
      nir_flt(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY));
   nir_def *fin1 = nir_flt(&b, nir_fabs(&b, x1), nir_imm_float(&b, INFINITY));
   nir_def *all =
      nir_iand(&b, nir_iand(&b, not_inf0, pos0), nir_iand(&b, fin0_dup, fin1));

   nir_store_shared(&b, nir_b2i32(&b, all), nir_imm_int(&b, 64),
                    .write_mask = 1, .align_mul = 4);
   nir_shader *before = nir_shader_clone(NULL, b.shader);

   EXPECT_TRUE(agx_nir_opt_finite_checks(b.shader));
   nir_opt_algebraic(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);

   EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, false));
   nir_validate_shader(b.shader, "canon-dedup");
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);

   /* Deduplicated {x0, x1} produces 1 fmul + 1 ffma + 1 feq (plus pos0 flt). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fge), 0u);

   for (float p : special_f32) {
      for (float q : special_f32) {
         float vals[2] = {p, q};
         EXPECT_EQ(eval_n(b.shader, vals, 2), eval_n(before, vals, 2));
      }
   }

   ralloc_free(before);
   ralloc_free(b.shader);
}

/* Scalar inot consuming a non-zero component of a multi-component vector inot
 * kept as an opaque leaf must chase inner.comp (and any source swizzle on the
 * vector inot) rather than extracting channel 0. */
TEST(FiniteChecksReduce, VectorInotNonZeroChannelPreserved)
{
   for (bool swizzle_inner : {false, true}) {
      for (unsigned comp = 0; comp < 4; ++comp) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "vector-inot-channel");
         b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

         nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 0, .align_mul = 4);
         nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 4, .align_mul = 4);
         nir_def *lanes[4];
         for (unsigned i = 0; i < 4; ++i) {
            lanes[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = (int)(8 + 4 * i), .align_mul = 4);
         }

         nir_def *vec_cmp =
            nir_flt_imm(&b, nir_vec(&b, lanes, 4), 0.0f);
         nir_alu_instr *vec_inot_alu =
            nir_alu_instr_create(b.shader, nir_op_inot);
         nir_def_init(&vec_inot_alu->instr, &vec_inot_alu->def, 4, 1);
         vec_inot_alu->src[0].src = nir_src_for_ssa(vec_cmp);
         for (unsigned i = 0; i < 4; ++i)
            vec_inot_alu->src[0].swizzle[i] = swizzle_inner ? (3 - i) : i;
         nir_builder_instr_insert(&b, &vec_inot_alu->instr);

         /* Scalar inot directly reading component `comp` of vec_inot. */
         nir_alu_instr *outer_inot =
            nir_alu_instr_create(b.shader, nir_op_inot);
         nir_def_init(&outer_inot->instr, &outer_inot->def, 1, 1);
         outer_inot->src[0].src = nir_src_for_ssa(&vec_inot_alu->def);
         outer_inot->src[0].swizzle[0] = comp;
         nir_builder_instr_insert(&b, &outer_inot->instr);

         nir_def *f0 = nir_flt(&b, nir_fabs(&b, x0),
                               nir_imm_float(&b, INFINITY));
         nir_def *f1 = nir_flt(&b, nir_fabs(&b, x1),
                               nir_imm_float(&b, INFINITY));
         nir_def *cond =
            nir_iand(&b, nir_iand(&b, f0, f1), &outer_inot->def);

         nir_store_shared(&b, nir_b2i32(&b, cond), nir_imm_int(&b, 64),
                          .write_mask = 1, .align_mul = 4);
         nir_shader *before = nir_shader_clone(NULL, b.shader);

         EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, false));
         nir_validate_shader(b.shader, "vector-inot-channel");
         nir_opt_constant_folding(b.shader);
         nir_opt_copy_prop(b.shader);
         nir_opt_dce(b.shader);

         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_inot), 0u);

         /* Test all 16 combinations of the 4 lane signs with finite and
          * non-finite x0/x1. */
         for (unsigned mask = 0; mask < 16; ++mask) {
            float vals[6] = {
               1.0f,
               -2.0f,
               (mask & 1) ? -1.0f : 1.0f,
               (mask & 2) ? -1.0f : 1.0f,
               (mask & 4) ? -1.0f : 1.0f,
               (mask & 8) ? -1.0f : 1.0f,
            };
            EXPECT_EQ(eval_n(b.shader, vals, 6), eval_n(before, vals, 6))
               << "swizzle_inner=" << swizzle_inner << " comp=" << comp
               << " mask=" << mask;

            vals[0] = NAN;
            EXPECT_EQ(eval_n(b.shader, vals, 6), eval_n(before, vals, 6))
               << "swizzle_inner=" << swizzle_inner << " comp=" << comp
               << " mask=" << mask << " nan";
         }

         ralloc_free(before);
         ralloc_free(b.shader);
      }
   }
}

/* Adversarial contrasting test: dead values separated by > MAX_FINITE_SPAN
 * instructions must stay in separate clusters so their live ranges are not
 * extended across high-pressure regions; live-after values merge into one. */
TEST(FiniteChecksReduce, AdversarialSpanGuard)
{
   for (bool keep_live_after : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-span");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

      nir_def *x[4];
      for (unsigned i = 0; i < 4; ++i) {
         x[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                .base = (int)(4 * i), .align_mul = 4);
      }
      nir_def *f0 = nir_flt(&b, nir_fabs(&b, x[0]), nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, x[1]), nir_imm_float(&b, INFINITY));

      /* Insert 32 independent ALU ops (> MAX_FINITE_SPAN) between clusters. */
      nir_def *acc = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 16, .align_mul = 4);
      for (unsigned i = 0; i < 32; ++i)
         acc = nir_fadd_imm(&b, acc, 1.0f);

      nir_def *f2 = nir_flt(&b, nir_fabs(&b, x[2]), nir_imm_float(&b, INFINITY));
      nir_def *f3 = nir_flt(&b, nir_fabs(&b, x[3]), nir_imm_float(&b, INFINITY));
      nir_def *ok = nir_iand(&b, nir_iand(&b, f0, f1), nir_iand(&b, f2, f3));

      if (keep_live_after)
         acc = nir_fadd(&b, acc, nir_fadd(&b, x[0], x[1]));

      nir_store_shared(&b, nir_bcsel(&b, ok, acc, nir_imm_float(&b, 0.0f)),
                       nir_imm_int(&b, 64), .write_mask = 1, .align_mul = 4);

      EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, false));
      nir_validate_shader(b.shader, "adv-span");
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);

      if (keep_live_after) {
         /* Already live across gap: single 4-wide chain (1 feq, 3 ffma). */
         EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 3u);
      } else {
         /* Dead across gap: split into two 2-wide chains (2 feq, 2 ffma). */
         EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 2u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
      }

      ralloc_free(b.shader);
   }

   /* Uses in an earlier dominating block must not make x appear live after a
    * later check in a successor block (would defeat MAX_FINITE_SPAN). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-span-earlier-block");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

      nir_def *x[4];
      for (unsigned i = 0; i < 4; ++i) {
         x[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                .base = (int)(4 * i), .align_mul = 4);
      }
      nir_def *cond = nir_flt_imm(&b, x[0], 10.0f);
      /* Earlier use of x[0] and x[1] in block A before the branch. */
      nir_store_shared(&b, nir_fadd(&b, x[0], x[1]), nir_imm_int(&b, 68),
                       .write_mask = 1, .align_mul = 4);

      nir_push_if(&b, cond);
      {
         nir_def *f0 =
            nir_flt(&b, nir_fabs(&b, x[0]), nir_imm_float(&b, INFINITY));
         nir_def *f1 =
            nir_flt(&b, nir_fabs(&b, x[1]), nir_imm_float(&b, INFINITY));
         nir_def *acc = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                        .base = 16, .align_mul = 4);
         for (unsigned i = 0; i < 32; ++i)
            acc = nir_fadd_imm(&b, acc, 1.0f);
         nir_def *f2 =
            nir_flt(&b, nir_fabs(&b, x[2]), nir_imm_float(&b, INFINITY));
         nir_def *f3 =
            nir_flt(&b, nir_fabs(&b, x[3]), nir_imm_float(&b, INFINITY));
         nir_def *ok = nir_iand(&b, nir_iand(&b, f0, f1), nir_iand(&b, f2, f3));
         nir_store_shared(&b, nir_bcsel(&b, ok, acc, nir_imm_float(&b, 0.0f)),
                          nir_imm_int(&b, 64), .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_reduce_finite_checks(b.shader, false));
      nir_validate_shader(b.shader, "adv-span-earlier-block");
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);

      /* x[0] and x[1] are dead in the if-block after f0/f1, so the >24-op gap
       * must keep the two pairs in separate clusters (2 feq, 2 ffma). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 2u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
      ralloc_free(b.shader);
   }
}

/* Adversarial contrasting test: shared multi-use finite checks must not be
 * duplicated, FP16 must be left alone (no HFMA minifloat multiplicand), and
 * preamble functions must be skipped. */
TEST(FiniteChecksReduce, AdversarialGuardsMultiUseFp16AndPreamble)
{
   /* 1. Multi-use leaf is skipped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-multiuse");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 4, .align_mul = 4);
      nir_def *shared_f0 =
         nir_flt(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, x1), nir_imm_float(&b, INFINITY));
      nir_def *both = nir_iand(&b, shared_f0, f1);
      nir_store_shared(&b, nir_b2i32(&b, shared_f0), nir_imm_int(&b, 64),
                       .write_mask = 1, .align_mul = 4);
      nir_store_shared(&b, nir_b2i32(&b, both), nir_imm_int(&b, 68),
                       .write_mask = 1, .align_mul = 4);

      /* Only 1 single-use leaf (f1), so has_fcmpsel_abs=true makes no change. */
      EXPECT_FALSE(agx_nir_reduce_finite_checks(b.shader, true));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      ralloc_free(b.shader);
   }

   /* 2. FP16 finite checks are skipped on both target classes. */
   for (bool has_fcmpsel_abs : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-fp16");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *h0 = nir_load_shared(&b, 1, 16, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 2);
      nir_def *h1 = nir_load_shared(&b, 1, 16, nir_imm_int(&b, 0),
                                    .base = 2, .align_mul = 2);
      nir_def *f0 = nir_flt(&b, nir_fabs(&b, h0), nir_imm_float16(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, h1), nir_imm_float16(&b, INFINITY));
      nir_store_shared(&b, nir_b2i32(&b, nir_iand(&b, f0, f1)),
                       nir_imm_int(&b, 64), .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_reduce_finite_checks(b.shader, has_fcmpsel_abs));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 2u);
      ralloc_free(b.shader);
   }

   /* 3. Preamble functions are skipped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-preamble");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      b.impl->function->is_preamble = true;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 4, .align_mul = 4);
      nir_def *f0 = nir_flt(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, x1), nir_imm_float(&b, INFINITY));
      nir_store_shared(&b, nir_b2i32(&b, nir_iand(&b, f0, f1)),
                       nir_imm_int(&b, 64), .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_reduce_finite_checks(b.shader, false));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      ralloc_free(b.shader);
   }

   /* 4. Standalone K=1 with a shared fabs(x) must not be expanded into 2 ops
    * on targets without compare-select abs modifiers when fabs(x) stays live. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-k1-shared-fabs");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *ax = nir_fabs(&b, x0);
      nir_def *fin = nir_flt(&b, ax, nir_imm_float(&b, INFINITY));
      nir_store_shared(&b, ax, nir_imm_int(&b, 64), .write_mask = 1,
                       .align_mul = 4);
      nir_store_shared(&b, nir_b2i32(&b, fin), nir_imm_int(&b, 68),
                       .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_reduce_finite_checks(b.shader, false));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 1u);
      ralloc_free(b.shader);
   }

   /* 5. Multi-channel K=2 with all fabs(x) shared must not be expanded from
    * 2 compares into 3 ALU ops (fmul + ffma + feq) on !has_fcmpsel_abs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-k2-shared-fabs");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 4, .align_mul = 4);
      nir_def *ax0 = nir_fabs(&b, x0);
      nir_def *ax1 = nir_fabs(&b, x1);
      nir_def *f0 = nir_flt(&b, ax0, nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, ax1, nir_imm_float(&b, INFINITY));
      nir_store_shared(&b, nir_fadd(&b, ax0, ax1), nir_imm_int(&b, 64),
                       .write_mask = 1, .align_mul = 4);
      nir_store_shared(&b, nir_b2i32(&b, nir_iand(&b, f0, f1)),
                       nir_imm_int(&b, 68), .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_reduce_finite_checks(b.shader, false));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 2u);
      ralloc_free(b.shader);
   }

   /* 6. Shaders containing both a preamble and main function must properly
    * reset NIR metadata on the skipped preamble under NIR_PASS validation. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-preamble-metadata");
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x0 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *x1 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 4, .align_mul = 4);
      nir_def *f0 = nir_flt(&b, nir_fabs(&b, x0), nir_imm_float(&b, INFINITY));
      nir_def *f1 = nir_flt(&b, nir_fabs(&b, x1), nir_imm_float(&b, INFINITY));
      nir_store_shared(&b, nir_b2i32(&b, nir_iand(&b, f0, f1)),
                       nir_imm_int(&b, 64), .write_mask = 1, .align_mul = 4);

      nir_function *pre = nir_function_create(b.shader, "preamble");
      pre->is_preamble = true;
      nir_function_impl_create(pre);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_reduce_finite_checks, false);
      EXPECT_TRUE(progress);
      ralloc_free(b.shader);
   }
}

/* End-to-end compile and binary pack across all AGX generations and FP32
 * float-control modes (default, DenormFlushToZero, RoundingModeRTZ). */
TEST(FiniteChecksReduce, EndToEndCompileAcrossGenerationsAndFloatControls)
{
   const std::array<enum agx_chip, 5> chips = {
      AGX_CHIP_G13G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   const std::array<uint32_t, 4> modes = {
      FLOAT_CONTROLS_DEFAULT_FLOAT_CONTROL_MODE,
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32,
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32,
   };

   for (enum agx_chip chip : chips) {
      for (uint32_t mode : modes) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "e2e-finite-reduce");
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.float_controls_execution_mode = mode;
         b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

         nir_def *tid = nir_channel(&b, nir_load_local_invocation_index(&b), 0);
         nir_def *base = nir_imul_imm(&b, tid, 16);
         nir_def *v[4];
         for (unsigned i = 0; i < 4; ++i) {
            v[i] = nir_load_shared(&b, 1, 32, base, .base = (int)(4 * i),
                                   .align_mul = 4);
         }

         nir_def *nan = nir_ior(
            &b, nir_ior(&b, nir_fneu(&b, v[0], v[0]), nir_fneu(&b, v[1], v[1])),
            nir_ior(&b, nir_fneu(&b, v[2], v[2]), nir_fneu(&b, v[3], v[3])));
         nir_def *inf = nir_ior(
            &b,
            nir_ior(&b, nir_feq_imm(&b, nir_fabs(&b, v[0]), INFINITY),
                    nir_feq_imm(&b, nir_fabs(&b, v[1]), INFINITY)),
            nir_ior(&b, nir_feq_imm(&b, nir_fabs(&b, v[2]), INFINITY),
                    nir_feq_imm(&b, nir_fabs(&b, v[3]), INFINITY)));
         nir_def *bad = nir_ior(&b, nan, inf);
         nir_def *sum = nir_fadd(&b, nir_fadd(&b, v[0], v[1]),
                                 nir_fadd(&b, v[2], v[3]));
         nir_def *res = nir_bcsel(&b, bad, nir_imm_float(&b, 0.0f), sum);
         nir_store_shared(&b, res, base, .write_mask = 1, .align_mul = 4);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         if (agx_chip_native_agx3(chip))
            agx_preprocess_nir_native(b.shader, chip);
         else
            agx_preprocess_nir(b.shader);
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << "chip=" << chip << " mode=" << mode;
         EXPECT_GT(part.info.binary_size, 0u);
         EXPECT_EQ(part.info.stats.spills, 0u);
         EXPECT_EQ(part.info.stats.fills, 0u);

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

} // namespace
