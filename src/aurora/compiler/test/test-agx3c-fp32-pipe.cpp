/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_debug.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static bool
fuse_sum_addend_m5(nir_shader *s)
{
   return agx_nir_fuse_sum_addend(s, false);
}

static bool
fuse_sum_addend_agx3b(nir_shader *s)
{
   return agx_nir_fuse_sum_addend(s, true);
}

class Fp32Pipe : public testing::Test {
 protected:
   Fp32Pipe()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "fp32-pipe");
      id = nir_load_local_invocation_index(&b);
   }
   ~Fp32Pipe() { ralloc_free(b.shader); }

   /* A value the compiler knows nothing about */
   nir_def *input()
   {
      return nir_load_shared(&b, 1, 32, id, .base = (int)(4 * nr_inputs++),
                             .align_mul = 4);
   }

   nir_def *half_input()
   {
      return nir_f2f32(&b, nir_load_shared(&b, 1, 16, id,
                                           .base = (int)(4 * nr_inputs++),
                                           .align_mul = 4));
   }

   nir_def *mode()
   {
      return nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   }

   void output(nir_def *def)
   {
      nir_store_shared(&b, def, id, .base = 128, .write_mask = 1,
                       .align_mul = 4);
   }

   static unsigned count(nir_shader *s, nir_op op)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, s)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               n += instr->type == nir_instr_type_alu &&
                    nir_instr_as_alu(instr)->op == op;
      return n;
   }

   static unsigned fp32(nir_shader *s)
   {
      return count(s, nir_op_fadd) + count(s, nir_op_fmul) +
             count(s, nir_op_ffma);
   }

   /* The stored values for given inputs, in program order. */
   static std::vector<float> eval(const nir_shader *shader, float seed,
                                  uint32_t mode)
   {
      nir_shader *s = nir_shader_clone(NULL, shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            if (intr->intrinsic == nir_intrinsic_load_shared) {
               float x = sinf(seed + 1.7f * nir_intrinsic_base(intr));
               nir_def_rewrite_uses(
                  &intr->def, nir_imm_floatN_t(&c, x, intr->def.bit_size));
            } else if (intr->intrinsic == nir_intrinsic_load_preamble) {
               nir_def_rewrite_uses(&intr->def, nir_imm_int(&c, mode));
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_local_invocation_index) {
               nir_def_rewrite_uses(&intr->def, nir_imm_int(&c, 5));
            }
         }
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, s, nir_opt_constant_folding);
         NIR_PASS(progress, s, nir_opt_dead_cf);
         NIR_PASS(progress, s, nir_opt_copy_prop);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);

      std::vector<float> values;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_shared)
               continue;
            EXPECT_TRUE(nir_src_is_const(intr->src[0]));
            if (nir_src_is_const(intr->src[0]))
               values.push_back(nir_src_as_float(intr->src[0]));
         }
      }
      ralloc_free(s);
      return values;
   }

   void check(bool (*pass)(nir_shader *), bool expected, float tolerance)
   {
      nir_shader *before = nir_shader_clone(NULL, b.shader);
      nir_validate_shader(b.shader, "before");
      EXPECT_EQ(pass(b.shader), expected);
      nir_validate_shader(b.shader, "after");
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      for (uint32_t m : {0u, 1u}) {
         for (float seed : {0.1f, 2.3f, 9.9f}) {
            std::vector<float> x = eval(before, seed, m);
            std::vector<float> y = eval(b.shader, seed, m);
            ASSERT_EQ(x.size(), y.size());
            EXPECT_FALSE(x.empty());
            for (unsigned i = 0; i < x.size(); ++i)
               EXPECT_NEAR(x[i], y[i], tolerance);
         }
      }
      ralloc_free(before);
   }

   /* AGX3B and M5 fuse sums of 32-bit products alike. */
   void check_fuse(bool expected, float tolerance)
   {
      nir_shader *agx3b = nir_shader_clone(NULL, b.shader);
      EXPECT_EQ(fuse_sum_addend_agx3b(agx3b), expected);
      nir_validate_shader(agx3b, "AGX3B");
      nir_opt_dce(agx3b);
      check(fuse_sum_addend_m5, expected, tolerance);
      EXPECT_EQ(fp32(agx3b), fp32(b.shader));
      ralloc_free(agx3b);
   }

   nir_def *dot3(nir_def **x, nir_def **y)
   {
      return nir_ffma(&b, x[0], y[0],
                      nir_ffma(&b, x[1], y[1], nir_fmul(&b, x[2], y[2])));
   }

   nir_builder b;
   nir_def *id;
   unsigned nr_inputs = 0;
};

TEST_F(Fp32Pipe, OneMinusDot)
{
   nir_def *v[6];
   for (auto &x : v)
      x = input();
   output(nir_fsat(&b, nir_fadd_imm(&b, nir_fneg(&b, dot3(v, v + 3)), 1.0)));
   check_fuse(true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_ffma), 3u);
   EXPECT_EQ(fp32(b.shader), 3u);
   EXPECT_FALSE(fuse_sum_addend_m5(b.shader));
   EXPECT_FALSE(fuse_sum_addend_agx3b(b.shader));
}

TEST_F(Fp32Pipe, SumOfDots)
{
   nir_def *v[12];
   for (auto &x : v)
      x = input();
   output(nir_fadd(&b, dot3(v, v + 3), nir_fneg(&b, dot3(v + 6, v + 9))));
   check_fuse(true, 1e-6);
   EXPECT_EQ(fp32(b.shader), 6u);
}

TEST_F(Fp32Pipe, LateAddend)
{
   nir_def *v[6];
   for (auto &x : v)
      x = input();
   nir_def *dot = dot3(v, v + 3);
   output(nir_fadd(&b, dot, nir_fsqrt(&b, nir_fabs(&b, input()))));
   check_fuse(true, 1e-6);
   EXPECT_EQ(fp32(b.shader), 3u);
}

TEST_F(Fp32Pipe, KeepSharedAndPreciseDots)
{
   for (unsigned trial = 0; trial < 3; ++trial) {
      nir_def *v[6];
      for (auto &x : v)
         x = input();
      if (trial == 1)
         b.fp_math_ctrl = nir_fp_exact;
      nir_def *dot = dot3(v, v + 3);
      b.fp_math_ctrl = trial == 2 ? nir_fp_no_reassoc | nir_fp_no_transform
                                  : nir_fp_fast_math;
      output(nir_fadd_imm(&b, dot, 1.0));
      b.fp_math_ctrl = nir_fp_fast_math;
      if (trial == 0)
         output(dot);
   }
   check_fuse(false, 0);
}

/* AGX3B multiplies by a 16-bit register only if it is not negated and no
 * constant is added. The conversion would cost what the sum saves.
 */
TEST_F(Fp32Pipe, HalfProduct)
{
   nir_def *v[6];
   for (auto &x : v)
      x = input();
   v[1] = half_input();
   output(nir_fadd_imm(&b, nir_fneg(&b, dot3(v, v + 3)), 1.0));
   check(fuse_sum_addend_agx3b, false, 0);
   check(fuse_sum_addend_m5, true, 1e-6);
   EXPECT_EQ(fp32(b.shader), 3u);
}

TEST_F(Fp32Pipe, HalfProductBesideFullProduct)
{
   nir_def *v[12];
   for (auto &x : v)
      x = input();
   v[2] = half_input();
   nir_def *half = dot3(v, v + 3);
   output(nir_fadd(&b, half, dot3(v + 6, v + 9)));
   check(fuse_sum_addend_agx3b, true, 1e-6);
   EXPECT_EQ(fp32(b.shader), 6u);

   /* The sum with the 16-bit factor became the addend of the other one. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu ||
             nir_instr_as_alu(instr)->op != nir_op_fmul)
            continue;
         nir_alu_instr *factor =
            nir_src_as_alu(nir_instr_as_alu(instr)->src[0].src);
         ASSERT_NE(factor, nullptr);
         EXPECT_EQ(factor->op, nir_op_f2f32);
      }
   }
   EXPECT_EQ(count(b.shader, nir_op_fmul), 1u);
}

/* dot(n, v * s), as normalizing v leaves it */
TEST_F(Fp32Pipe, FactorScaledDot)
{
   for (unsigned signs : {0u, 7u, 2u}) {
      nir_def *s = input(), *sum = NULL;
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *x = nir_fmul(&b, input(), s);
         x = i == 1 ? nir_fmul(&b, x, input()) : nir_fmul(&b, input(), x);
         if (signs & (1u << i))
            x = nir_fneg(&b, x);
         sum = sum ? nir_fadd(&b, x, sum) : x;
      }
      output(sum);
   }
   check(agx_nir_opt_factor_sums, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_fmul), 3u * 4);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 3u * 2);
   EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
}

/* s * (t * (a * b + c * d) + e * f) + g */
TEST_F(Fp32Pipe, FactorNestedSums)
{
   nir_def *s = input(), *t = input();
   nir_def *st = nir_fmul(&b, s, t);
   nir_def *x = nir_fmul(&b, nir_fmul(&b, input(), input()), st);
   nir_def *y = nir_fmul(&b, input(), nir_fmul(&b, s, t));
   y = nir_fmul(&b, y, input());
   nir_def *z = nir_fmul(&b, nir_fmul(&b, s, input()), input());
   output(nir_fadd(&b, nir_fadd(&b, x, input()), nir_fadd(&b, y, z)));
   check(agx_nir_opt_factor_sums, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_fmul), 5u);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 3u);
}

/* Factoring these saves nothing once the additions fuse and the products of
 * uniforms move to the preamble.
 */
TEST_F(Fp32Pipe, FactorKeepsCheapSums)
{
   nir_def *s = input(), *u[3];
   for (unsigned i = 0; i < 3; ++i)
      u[i] = nir_load_preamble(&b, 1, 32, .base = static_cast<int>(2 * i));

   output(nir_fadd(&b, nir_fmul(&b, s, input()), nir_fmul(&b, s, input())));
   output(nir_fadd(&b, nir_fmul(&b, s, input()), s));
   output(nir_fadd(&b, nir_fmul(&b, nir_fmul(&b, u[0], u[1]), input()),
                   nir_fmul(&b, nir_fmul(&b, u[0], u[2]), input())));
   check(agx_nir_opt_factor_sums, false, 0);
}

TEST_F(Fp32Pipe, FactorKeepsSharedAndPreciseProducts)
{
   for (unsigned trial = 0; trial < 3; ++trial) {
      nir_def *s = input(), *x[2];
      if (trial == 1)
         b.fp_math_ctrl = nir_fp_exact;
      for (auto &p : x)
         p = nir_fmul(&b, input(), s);
      nir_def *y[2];
      for (unsigned i = 0; i < 2; ++i)
         y[i] = nir_fmul(&b, x[i], input());
      if (trial == 2)
         b.fp_math_ctrl = nir_fp_no_reassoc | nir_fp_no_transform;
      output(nir_fadd(&b, y[0], y[1]));
      b.fp_math_ctrl = nir_fp_fast_math;
      if (trial == 0) {
         output(x[0]);
         output(x[1]);
      }
   }
   check(agx_nir_opt_factor_sums, false, 0);
}

/* if (valid) { m1 += x; m2 += x * x; m3 += -0.5 * x; } for some texels */
TEST_F(Fp32Pipe, ConditionalMoments)
{
   nir_def *m[3] = {input(), input(), input()};
   for (unsigned t = 0; t < 3; ++t) {
      nir_def *x = input();
      nir_def *valid = nir_flt(&b, nir_imm_float(&b, 0.0), input());
      nir_def *invalid = nir_inot(&b, valid);
      nir_def *add[3] = {x, nir_fmul(&b, x, x),
                         nir_fmul_imm(&b, nir_fneg(&b, x), 0.5)};
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *sum = nir_fadd(&b, m[i], add[i]);
         m[i] = t == 1 ? nir_bcsel(&b, invalid, m[i], sum)
                       : nir_bcsel(&b, valid, sum, m[i]);
      }
   }
   for (nir_def *x : m)
      output(x);
   check(agx_nir_opt_conditional_sums, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 3u);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 9u);
   EXPECT_FALSE(agx_nir_opt_conditional_sums(b.shader));
}

/* One sum has nothing to share. The weight may be infinite if the texel is not
 * valid. Different conditions do not combine.
 */
TEST_F(Fp32Pipe, KeepConditionalSums)
{
   for (unsigned trial = 0; trial < 3; ++trial) {
      nir_def *x = input(), *weight = input();
      nir_def *valid = nir_flt(&b, nir_imm_float(&b, 0.0), input());
      nir_def *other = nir_flt(&b, nir_imm_float(&b, 0.0), input());
      nir_def *m1 = input(), *m2 = input();
      output(nir_bcsel(&b, valid, nir_fadd(&b, m1, x), m1));
      if (trial == 1) {
         nir_def *y = nir_fmul(&b, x, weight);
         output(nir_bcsel(&b, valid, nir_fadd(&b, m2, y), m2));
      } else if (trial == 2) {
         nir_def *y = nir_fmul(&b, x, x);
         output(nir_bcsel(&b, other, nir_fadd(&b, m2, y), m2));
      }
   }
   check(agx_nir_opt_conditional_sums, false, 0);
}

/* rgb += w * c; lum += w * dot(c, k) */
class LinearSums : public Fp32Pipe {
 protected:
   void filter(unsigned taps, unsigned odd_tap, bool precise)
   {
      const float k[3] = {0.0722f, 0.7152f, 0.2126f};
      nir_def *sum[4] = {};
      for (unsigned t = 0; t < taps; ++t) {
         nir_def *w = input(), *c[3];
         for (auto &x : c)
            x = input();
         nir_def *lum = nir_fmul_imm(&b, c[0], k[0]);
         lum = nir_ffma(&b, c[1], nir_imm_float(&b, k[1]), lum);
         lum = nir_ffma(&b, c[2], nir_imm_float(&b, t == odd_tap ? 0.5f : k[2]), lum);
         if (precise)
            b.fp_math_ctrl = nir_fp_exact;
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *x = i < 3 ? c[i] : lum;
            sum[i] = t ? nir_ffma(&b, w, x, sum[i]) : nir_fmul(&b, w, x);
         }
         b.fp_math_ctrl = nir_fp_fast_math;
      }
      for (nir_def *s : sum)
         output(s);
   }
};

TEST_F(LinearSums, Luminance)
{
   filter(5, ~0u, false);
   check(agx_nir_share_linear_sums, true, 2e-6);
   EXPECT_EQ(fp32(b.shader), 5u * 3 + 3);
   EXPECT_FALSE(agx_nir_share_linear_sums(b.shader));
}

TEST_F(LinearSums, DifferentFunctions)
{
   filter(2, 1, false);
   check(agx_nir_share_linear_sums, false, 0);
}

TEST_F(LinearSums, DifferentLastFunction)
{
   /* The sum of the first two taps still follows from their colours. */
   filter(3, 2, false);
   check(agx_nir_share_linear_sums, true, 2e-6);
   EXPECT_EQ(fp32(b.shader), 3u * 3 + 3 + 4);
}

TEST_F(LinearSums, Precise)
{
   filter(5, ~0u, true);
   check(agx_nir_share_linear_sums, false, 0);
}

TEST_F(LinearSums, Fp16Luminance)
{
   const float k[3] = {0.0722f, 0.7152f, 0.2126f};
   nir_def *sum[4] = {};
   for (unsigned t = 0; t < 5; ++t) {
      nir_def *w = nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                                   .align_mul = 4);
      nir_def *c[3];
      for (auto &x : c)
         x = nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                             .align_mul = 4);
      nir_def *lum = nir_fmul(&b, c[0], nir_imm_floatN_t(&b, k[0], 16));
      lum = nir_ffma(&b, c[1], nir_imm_floatN_t(&b, k[1], 16), lum);
      lum = nir_ffma(&b, c[2], nir_imm_floatN_t(&b, k[2], 16), lum);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *x = i < 3 ? c[i] : lum;
         sum[i] = t ? nir_ffma(&b, w, x, sum[i]) : nir_fmul(&b, w, x);
      }
   }
   for (nir_def *s : sum)
      output(nir_f2f32(&b, s));
   check(agx_nir_share_linear_sums, true, 2e-2);
   EXPECT_EQ(fp32(b.shader), 5u * 3 + 3);
   EXPECT_FALSE(agx_nir_share_linear_sums(b.shader));
}

TEST_F(LinearSums, UnweightedChain)
{
   const float k[3] = {0.0722f, 0.7152f, 0.2126f};
   nir_def *sum[4] = {};
   for (unsigned t = 0; t < 4; ++t) {
      nir_def *c[3];
      for (auto &x : c)
         x = input();
      nir_def *lum = nir_fmul_imm(&b, c[0], k[0]);
      lum = nir_ffma(&b, c[1], nir_imm_float(&b, k[1]), lum);
      lum = nir_ffma(&b, c[2], nir_imm_float(&b, k[2]), lum);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *x = i < 3 ? c[i] : lum;
         sum[i] = t ? nir_fadd(&b, sum[i], x) : x;
      }
   }
   for (nir_def *s : sum)
      output(s);
   check(agx_nir_share_linear_sums, true, 2e-6);
   EXPECT_EQ(fp32(b.shader), 3u * 3 + 3);
   EXPECT_FALSE(agx_nir_share_linear_sums(b.shader));
}

TEST_F(LinearSums, UnweightedBinaryTree)
{
   const float k[3] = {0.0722f, 0.7152f, 0.2126f};
   nir_def *tap[4][4];
   for (unsigned t = 0; t < 4; ++t) {
      for (unsigned i = 0; i < 3; ++i)
         tap[t][i] = input();
      nir_def *lum = nir_fmul_imm(&b, tap[t][0], k[0]);
      lum = nir_ffma(&b, tap[t][1], nir_imm_float(&b, k[1]), lum);
      lum = nir_ffma(&b, tap[t][2], nir_imm_float(&b, k[2]), lum);
      tap[t][3] = lum;
   }
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *lo = nir_fadd(&b, tap[0][i], tap[1][i]);
      nir_def *hi = nir_fadd(&b, tap[2][i], tap[3][i]);
      output(nir_fadd(&b, lo, hi));
   }
   check(agx_nir_share_linear_sums, true, 2e-6);
   EXPECT_EQ(fp32(b.shader), 3u * 3 + 3);
   EXPECT_FALSE(agx_nir_share_linear_sums(b.shader));
}

TEST_F(LinearSums, UnweightedPreciseAndMismatchNegative)
{
   const float k[3] = {0.0722f, 0.7152f, 0.2126f};
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_def *sum[4] = {};
      for (unsigned t = 0; t < 2; ++t) {
         nir_def *c[3];
         for (auto &x : c)
            x = input();
         nir_def *lum = nir_fmul_imm(&b, c[0], k[0]);
         lum = nir_ffma(&b, c[1], nir_imm_float(&b, k[1]), lum);
         lum = nir_ffma(&b, c[2],
                        nir_imm_float(&b, mode == 1 && t == 1 ? 0.5f : k[2]),
                        lum);
         if (mode == 0)
            b.fp_math_ctrl = nir_fp_exact;
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *x = i < 3 ? c[i] : lum;
            sum[i] = t ? nir_fadd(&b, sum[i], x) : x;
         }
         b.fp_math_ctrl = nir_fp_fast_math;
      }
      for (nir_def *s : sum)
         output(s);
   }
   check(agx_nir_share_linear_sums, false, 0);
}

TEST_F(LinearSums, PushConstantAndUboCoefficients)
{
   for (bool divergent_offset : {false, true}) {
      SCOPED_TRACE(divergent_offset);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "linear-uniform-coefs");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *k[3];
      k[0] = nir_load_push_constant(
         &nb, 1, 32, divergent_offset ? lid : nir_imm_int(&nb, 0), .range = 16);
      k[1] = nir_load_push_constant(
         &nb, 1, 32, divergent_offset ? lid : nir_imm_int(&nb, 4), .range = 16);
      k[2] = nir_load_ubo(&nb, 1, 32, nir_imm_int(&nb, 0),
                          divergent_offset ? lid : nir_imm_int(&nb, 8),
                          .align_mul = 4, .range = 16);

      nir_def *sum[4] = {};
      unsigned slot = 0;
      for (unsigned t = 0; t < 4; ++t) {
         nir_def *w = nir_load_shared(&nb, 1, 32, lid, .base = (int)(4 * slot++),
                                      .align_mul = 4);
         nir_def *c[3];
         for (auto &x : c)
            x = nir_load_shared(&nb, 1, 32, lid, .base = (int)(4 * slot++),
                                .align_mul = 4);
         nir_def *lum = nir_fmul(&nb, c[0], k[0]);
         lum = nir_ffma(&nb, c[1], k[1], lum);
         lum = nir_ffma(&nb, c[2], k[2], lum);
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *x = i < 3 ? c[i] : lum;
            sum[i] = t ? nir_ffma(&nb, w, x, sum[i]) : nir_fmul(&nb, w, x);
         }
      }
      for (nir_def *s : sum)
         nir_store_shared(&nb, s, lid, .base = 128, .write_mask = 1,
                          .align_mul = 4);

      nir_validate_shader(nb.shader, "before uniform coefs");
      EXPECT_EQ(agx_nir_share_linear_sums(nb.shader), !divergent_offset);
      nir_validate_shader(nb.shader, "after uniform coefs");
      nir_opt_copy_prop(nb.shader);
      nir_opt_dce(nb.shader);
      if (!divergent_offset)
         EXPECT_EQ(fp32(nb.shader), 4u * 3 + 3);
      ralloc_free(nb.shader);
   }
}

/* position = mode ? row * z + (a + b) : (row + a + b) * z */
class UniformMode : public Fp32Pipe {
 protected:
   nir_def *position(nir_def *cond)
   {
      nir_def *z = input(), *x = input(), *y = input(), *r = input();
      nir_def *a = nir_ffma(&b, r, z, nir_ffma(&b, x, y, r));
      nir_def *p = nir_fmul(&b, nir_ffma(&b, y, z, x), z);
      return nir_bcsel(&b, cond, a, p);
   }

   unsigned arms()
   {
      unsigned n = 0;
      nir_foreach_block(block, b.impl)
         n += nir_block_get_following_if(block) != NULL;
      return n;
   }
};

TEST_F(UniformMode, Selects)
{
   nir_def *cond = mode();
   nir_def *sum = position(cond);
   for (unsigned i = 0; i < 15; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   output(sum);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(arms(), 1u);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
   EXPECT_EQ(fp32(b.shader), 16u * 4);
}

TEST_F(UniformMode, SelectsInsideBranch)
{
   nir_def *other = nir_imm_float(&b, 2.0);
   nir_push_if(&b, nir_flt(&b, input(), nir_imm_float(&b, 0.5f)));
   nir_def *cond = mode();
   nir_def *sum = position(cond);
   for (unsigned i = 0; i < 15; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   nir_pop_if(&b, NULL);
   output(nir_if_phi(&b, sum, other));
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
}

TEST_F(UniformMode, Branches)
{
   nir_def *cond = mode();
   nir_def *sum = input();
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = input();
      nir_push_if(&b, cond);
      nir_def *p = nir_fmul(&b, x, sum);
      nir_push_else(&b, NULL);
      nir_def *q = nir_fadd(&b, x, sum);
      nir_pop_if(&b, NULL);
      sum = nir_if_phi(&b, p, q);
   }
   output(sum);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(arms(), 1u);
}

TEST_F(UniformMode, NotWorthACopy)
{
   nir_def *cond = mode();
   output(nir_fmax(&b, position(cond), position(cond)));
   check(agx_nir_unswitch_uniform_mode, false, 0);
}

TEST_F(UniformMode, Divergent)
{
   nir_def *cond = nir_flt(&b, input(), nir_imm_float(&b, 0.5f));
   nir_def *sum = position(cond);
   for (unsigned i = 0; i < 15; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   output(sum);
   check(agx_nir_unswitch_uniform_mode, false, 0);
}

TEST_F(UniformMode, InsideLoop)
{
   nir_def *cond = mode();
   nir_loop *loop = nir_push_loop(&b);
   nir_def *sum = position(cond);
   for (unsigned i = 0; i < 15; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   output(sum);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(agx_nir_unswitch_uniform_mode(b.shader));
   nir_validate_shader(b.shader, "after");

   /* The choice is made in front of the loop. */
   nir_foreach_block(block, b.impl) {
      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         EXPECT_EQ(nif->cf_node.parent->type, nir_cf_node_function);
   }
}

/* Both copies trace the rays of the original shader once and in order. All
 * invocations take the same side, so the SIMD-group still traces together.
 */
TEST_F(UniformMode, RayTraversal)
{
   nir_def *cond = mode();
   nir_def *sum = position(cond);
   for (unsigned i = 0; i < 7; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   output(sum);
   nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 0x100),
                              nir_imm_int64(&b, 0x200), id, nir_imm_int(&b, 0),
                              .base = 4);
   nir_loop *loop = nir_push_loop(&b);
   nir_continue_ray_gen1_agx(&b, id, .base = 1);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);
   for (unsigned i = 0; i < 8; ++i)
      sum = nir_fmax(&b, sum, position(cond));
   output(sum);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);

   auto effects = [](struct exec_list *list) {
      std::vector<nir_intrinsic_op> ops;
      foreach_list_typed(nir_cf_node, node, node, list) {
         nir_foreach_block_in_cf_node(block, node) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (!nir_intrinsic_infos[op].has_dest)
                  ops.push_back(op);
            }
         }
      }
      return ops;
   };
   const std::vector<nir_intrinsic_op> expected = {
      nir_intrinsic_store_shared,
      nir_intrinsic_intersect_ray_gen1_agx,
      nir_intrinsic_continue_ray_gen1_agx,
      nir_intrinsic_store_shared,
   };
   ASSERT_EQ(arms(), 1u);
   EXPECT_EQ(effects(&b.impl->body).size(), 2 * expected.size());
   nir_foreach_block(block, b.impl) {
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         EXPECT_EQ(effects(&nif->then_list), expected);
         EXPECT_EQ(effects(&nif->else_list), expected);
      }
   }
}

/* Straight-line and structured programs from a fixed sequence of numbers */
class RandomPrograms : public Fp32Pipe {
 protected:
   static unsigned nr_programs(unsigned def)
   {
      return debug_get_num_option("AGX_TEST_PROGRAMS", def);
   }

   void start(uint32_t seed)
   {
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "random");
      id = nir_load_local_invocation_index(&b);
      nr_inputs = 0;
      state = seed * 2654435761u + 12345;
   }

   unsigned random(unsigned n)
   {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return (state >> 4) % n;
   }

   nir_def *uniform(int i)
   {
      return nir_load_preamble(&b, 1, 32, .base = i * 2);
   }

   /* 0.25 to 1.75, or the negative of that */
   static float value(const nir_intrinsic_instr *intr, unsigned set)
   {
      uint32_t h = (nir_intrinsic_base(intr) * 2654435761u) ^
                   (set * 40503u + intr->intrinsic * 977u) * 2246822519u;
      h ^= h >> 15;
      h *= 2654435761u;
      h ^= h >> 13;
      float x = 0.25f + (h & 0xffff) / 65536.0f * 1.5f;
      if (intr->def.bit_size == 16)
         x = _mesa_half_to_float(_mesa_float_to_half(x));
      return (h & 0x10000) ? -x : x;
   }

   /* The bits of all stored values */
   static std::vector<uint32_t> bits(const nir_shader *shader, unsigned set)
   {
      nir_shader *s = nir_shader_clone(NULL, shader);
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            if (intr->intrinsic == nir_intrinsic_load_shared ||
                intr->intrinsic == nir_intrinsic_load_preamble)
               nir_def_rewrite_uses(&intr->def,
                                    nir_imm_floatN_t(&c, value(intr, set),
                                                     intr->def.bit_size));
         }
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, s, nir_opt_constant_folding);
         NIR_PASS(progress, s, nir_opt_dead_cf);
         NIR_PASS(progress, s, nir_opt_copy_prop);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);

      std::vector<uint32_t> out;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_shared)
               continue;
            EXPECT_TRUE(nir_src_is_const(intr->src[0]));
            if (nir_src_is_const(intr->src[0]))
               out.push_back(nir_src_as_uint(intr->src[0]));
         }
      }
      ralloc_free(s);
      return out;
   }

   struct real {
      double x;
      double error; /* bound for what rounding a constant can change */
   };

   /* All stored values of a program without branches, without rounding any
    * operation. Only the constants are FP32.
    */
   static std::vector<real> reals(nir_shader *shader, unsigned set)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_index_ssa_defs(impl);
      std::vector<real> v(impl->ssa_alloc), out;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               double x = lc->def.bit_size == 32 ? lc->value[0].f32
                                                 : lc->value[0].b;
               v[lc->def.index] = {x, fabs(x) * 0x1p-23};
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_shared)
                  out.push_back(v[intr->src[0].ssa->index]);
               else if (intr->intrinsic == nir_intrinsic_load_shared ||
                        intr->intrinsic == nir_intrinsic_load_preamble)
                  v[intr->def.index] = {value(intr, set), 0.0};
            } else {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               real s[3] = {}, r = {};
               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
                  s[i] = v[alu->src[i].src.ssa->index];
               const real product = {
                  s[0].x * s[1].x,
                  fabs(s[0].x) * s[1].error + fabs(s[1].x) * s[0].error +
                     s[0].error * s[1].error,
               };
               switch (alu->op) {
               case nir_op_mov:
               case nir_op_f2f32:
                  r = s[0];
                  break;
               case nir_op_fneg:
                  r = {-s[0].x, s[0].error};
                  break;
               case nir_op_fadd:
                  r = {s[0].x + s[1].x, s[0].error + s[1].error};
                  break;
               case nir_op_fmul:
                  r = product;
                  break;
               case nir_op_ffma:
                  r = {product.x + s[2].x, product.error + s[2].error};
                  break;
               case nir_op_flt:
                  r.x = s[0].x < s[1].x;
                  break;
               case nir_op_fge:
                  r.x = s[0].x >= s[1].x;
                  break;
               case nir_op_fneu:
                  r.x = s[0].x != s[1].x;
                  break;
               case nir_op_inot:
                  r.x = !s[0].x;
                  break;
               case nir_op_bcsel:
                  r = s[0].x ? s[1] : s[2];
                  break;
               default:
                  ADD_FAILURE() << nir_op_infos[alu->op].name;
               }
               r.error += fabs(r.x) * 0x1p-50;
               v[alu->def.index] = r;
            }
         }
      }
      return out;
   }

   static bool same_reals(nir_shader *x, nir_shader *y)
   {
      for (unsigned set = 1; set < 6; ++set) {
         std::vector<real> p = reals(x, set), q = reals(y, set);
         if (p.size() != q.size())
            return false;
         for (unsigned i = 0; i < p.size(); ++i) {
            if (std::isfinite(p[i].x) &&
                !(fabs(p[i].x - q[i].x) <= 2 * (p[i].error + q[i].error)))
               return false;
         }
      }
      return true;
   }

   /* 16-bit factors that an AGX3B multiplication cannot read directly */
   static unsigned converted_factors(nir_shader *shader)
   {
      unsigned n = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fmul && alu->op != nir_op_ffma)
               continue;
            for (unsigned i = 0; i < 2; ++i) {
               nir_alu_instr *src = nir_src_as_alu(alu->src[i].src);
               bool neg = false;
               for (; src && src->op == nir_op_fneg; neg = !neg)
                  src = nir_src_as_alu(src->src[0].src);
               n += src && src->op == nir_op_f2f32 &&
                    (neg || (alu->op == nir_op_ffma &&
                             nir_src_is_const(alu->src[2].src)));
            }
         }
      }
      return n;
   }

   /* Dot products, filters, smoothsteps and the like, mixed at random. Every
    * other input is a 16-bit value if `halves`.
    */
   void arithmetic(bool halves)
   {
      const float constants[] = {3.0f, -2.0f, 0.5f, 1.0f, 0.077f, 0.7152f};
      std::vector<nir_def *> v;
      for (unsigned i = 0; i < 5; ++i)
         v.push_back(halves && i % 2 ? half_input() : input());
      for (unsigned i = 0; i < 3; ++i)
         v.push_back(uniform(i));

      nir_def *matrix[3][3], *normal[3], *centre[3];
      for (unsigned i = 0; i < 3; ++i) {
         for (unsigned j = 0; j < 3; ++j)
            matrix[i][j] = uniform(3 + 3 * i + j);
         normal[i] = v[random(5)];
         centre[i] = v[random(5)];
      }

      auto pick = [&]() {
         unsigned last = random(2) ? v.size() : MIN2(v.size(), 6);
         nir_def *def = v[v.size() - 1 - random(last)];
         return random(5) == 0 ? nir_fneg(&b, def) : def;
      };
      auto constant = [&]() {
         return nir_imm_float(&b, constants[random(ARRAY_SIZE(constants))]);
      };
      auto linear = [&](nir_def *x) {
         return nir_ffma(&b, x, nir_imm_float(&b, -2.0f),
                         nir_imm_float(&b, 3.0f));
      };

      const bool simple = random(4) == 0;
      nir_def *sum[3] = {v[0], v[1], v[2]}, *colour[4] = {};
      const unsigned n = 6 + random(24);
      for (unsigned i = 0; i < n; ++i) {
         nir_def *x = pick(), *y = pick(), *z = pick(), *d = NULL;
         switch (random(simple ? 7 : 13)) {
         case 0:
         case 1:
            d = nir_fmul(&b, x, y);
            break;
         case 2:
            d = nir_fadd(&b, x, y);
            break;
         case 3:
         case 4:
            d = nir_ffma(&b, x, y, z);
            break;
         case 5: {
            nir_def *scale = constant();
            d = nir_ffma(&b, x, scale, constant());
            break;
         }
         case 6: /* tap of a filter */
            d = nir_bcsel(&b, nir_flt(&b, x, y), nir_fadd(&b, z, sum[0]),
                          sum[0]);
            break;
         case 7: /* gated weight */
            d = nir_bcsel(&b, nir_flt(&b, x, y), nir_imm_float(&b, 0.077f),
                          nir_imm_float(&b, 0.0f));
            d = nir_fmul(&b, d, nir_fmul(&b, z, linear(x)));
            break;
         case 8: /* weight with a common factor */
            d = nir_fmul(&b, sum[1], linear(x));
            if (random(2))
               d = nir_fneg(&b, d);
            d = nir_fmul(&b, d, random(2) ? linear(y) : y);
            break;
         case 9: /* product that several sums hold */
            d = nir_ffma(&b, sum[2], uniform(1), nir_fmul(&b, x, y));
            break;
         case 10: /* 1 - dot */
            d = nir_fneg(&b, nir_ffma(&b, y, z, nir_fmul(&b, x, z)));
            d = nir_fadd(&b, random(2) ? x : nir_imm_float(&b, 1.0f), d);
            break;
         case 11: { /* distance to a plane */
            const bool subtract = random(2);
            for (unsigned c = 3; c-- > 0;) {
               nir_def *ray = nir_ffma(&b, matrix[c][1], y, matrix[c][2]);
               ray = nir_ffma(&b, matrix[c][0], x, ray);
               nir_def *q = subtract
                               ? nir_ffma(&b, ray, z, nir_fneg(&b, centre[c]))
                               : nir_fmul(&b, ray, z);
               d = d ? nir_ffma(&b, q, normal[c], d)
                     : nir_fmul(&b, q, normal[c]);
            }
            break;
         }
         default: { /* sums of a colour and its luminance */
            nir_def *luminance = nir_fmul(&b, uniform(0), x);
            luminance = nir_ffma(&b, uniform(1), y, luminance);
            luminance = nir_ffma(&b, uniform(2), z, luminance);
            nir_def *tap[4] = {x, y, z, luminance}, *weight = pick();
            for (unsigned c = 0; c < 4; ++c) {
               colour[c] = colour[c] ? nir_ffma(&b, weight, tap[c], colour[c])
                                     : nir_fmul(&b, weight, tap[c]);
            }
            d = colour[3];
            break;
         }
         }
         v.push_back(d);
         if (random(3) == 0)
            sum[random(3)] = d;
      }
      for (nir_def *def : colour) {
         if (def)
            output(def);
      }
      for (unsigned i = 0; i < 4; ++i)
         output(v[v.size() - 1 - random(MIN2(v.size(), 8))]);
   }

   uint32_t state;
};

/* The passes in the order of the compiler, each alone and all together */
TEST_F(RandomPrograms, Arithmetic)
{
   for (bool agx3b : {false, true}) {
      SCOPED_TRACE(agx3b ? "AGX3B" : "M5");
      const struct {
         const char *name;
         bool (*run)(nir_shader *);
      } passes[] = {
         {"fuse_sum_addend",
          agx3b ? fuse_sum_addend_agx3b : fuse_sum_addend_m5},
         {"share_linear_sums", agx_nir_share_linear_sums},
      };
      const unsigned all = ARRAY_SIZE(passes);
      unsigned hits[ARRAY_SIZE(passes) + 1] = {}, half_hits = 0;

      for (unsigned t = 0; t < nr_programs(2000); ++t) {
         const bool halves = agx3b && t % 2;
         start(t);
         arithmetic(halves);
         for (bool late : {false, true}) {
            nir_shader *before = nir_shader_clone(NULL, b.shader);
            nir_opt_cse(before);
            if (late)
               nir_opt_algebraic_late(before);
            nir_opt_dce(before);

            for (unsigned p = 0; p <= all; ++p) {
               nir_shader *after = nir_shader_clone(NULL, before);
               bool progress = false;
               for (unsigned i = 0; i < all; ++i) {
                  if (p == all || p == i)
                     progress |= passes[i].run(after);
               }
               nir_validate_shader(after, "after");
               hits[p] += progress;
               EXPECT_TRUE(!progress || same_reals(before, after))
                  << (p == all ? "all" : passes[p].name) << ", program " << t
                  << (late ? ", late" : "");
               if (halves && p == 0) {
                  half_hits += progress;
                  EXPECT_LE(converted_factors(after), converted_factors(before))
                     << "program " << t << (late ? ", late" : "");
               }
               ralloc_free(after);
            }
            ralloc_free(before);
         }
      }
      for (unsigned p = 0; p < all; ++p)
         EXPECT_GT(hits[p], 0u) << passes[p].name;
      EXPECT_EQ(half_hits > 0, agx3b);
   }
}

/* Nested branches around two modes, with stores. Not a bit may change. */
TEST_F(RandomPrograms, UniformMode)
{
   unsigned hits = 0;
   for (unsigned t = 0; t < nr_programs(300); ++t) {
      start(t);
      const bool late_modes = random(2);
      nir_def *modes[2];
      for (unsigned i = 0; i < 2; ++i)
         modes[i] = nir_flt_imm(&b, uniform(i), 0.1);
      auto pick_mode = [&](unsigned i) {
         if (late_modes && random(4) == 0)
            return nir_flt_imm(&b, uniform(i), 0.1);
         return random(4) ? modes[i] : nir_inot(&b, modes[i]);
      };

      std::vector<nir_def *> v;
      for (unsigned i = 0; i < 4; ++i)
         v.push_back(input());

      std::function<void(unsigned)> generate = [&](unsigned depth) {
         const unsigned n = 4 + random(10);
         for (unsigned i = 0; i < n; ++i) {
            nir_def *x[3];
            for (nir_def *&d : x)
               d = v[v.size() - 1 - random(MIN2(v.size(), 9))];

            const unsigned kind = random(9);
            if (kind < 5) {
               nir_def *p = nir_ffma(&b, x[0], x[1], nir_fmul(&b, x[2], x[0]));
               nir_def *q = nir_fadd(&b, nir_fmul(&b, x[1], x[2]),
                                     nir_fadd(&b, x[0], x[2]));
               nir_def *mode = pick_mode(random(5) == 0);
               v.push_back(nir_fsat(&b, nir_bcsel(&b, mode, p, q)));
            } else if (kind == 5) {
               output(x[0]);
            } else if (kind == 6) {
               v.push_back(input());
            } else if (depth < 3) {
               nir_def *cond = kind == 7 ? pick_mode(random(3) == 0)
                                         : nir_flt(&b, x[0], x[1]);
               const size_t outside = v.size();
               nir_push_if(&b, cond);
               generate(depth + 1);
               nir_def *p = v.back();
               v.resize(outside);
               nir_push_else(&b, NULL);
               if (random(2))
                  generate(depth + 1);
               nir_def *q = v.back();
               v.resize(outside);
               nir_pop_if(&b, NULL);
               v.push_back(nir_if_phi(&b, p, q));
            }
         }
      };
      generate(0);
      generate(0);
      output(v.back());
      output(v[v.size() - 2]);
      nir_opt_dce(b.shader);

      nir_shader *before = nir_shader_clone(NULL, b.shader);
      if (agx_nir_unswitch_uniform_mode(b.shader)) {
         hits++;
         nir_validate_shader(b.shader, "after");
         for (unsigned set = 1; set < 9; ++set)
            EXPECT_EQ(bits(before, set), bits(b.shader, set))
               << "program " << t;
      }
      ralloc_free(before);
   }
   EXPECT_GT(hits, 0u);
}

/* A vertex shader in front of a geometry shader is a compute kernel. Its
 * position must not depend on what only compute shaders do.
 */
TEST_F(Fp32Pipe, GraphicsKernel)
{
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C}) {
      for (bool graphics_kernel : {false, true}) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(graphics_kernel);
         nir_builder c = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "graphics-kernel");
         c.shader->info.internal = false;
         c.shader->info.workgroup_size[0] = 32;
         nir_def *address = nir_iadd(
            &c, nir_load_preamble(&c, 1, 64, .base = 0),
            nir_u2u64(&c, nir_imul_imm(
                             &c, nir_load_local_invocation_index(&c), 32)));
         nir_def *x = nir_load_global(&c, 3, 32, address, .align_mul = 16);
         nir_def *y = nir_load_global(&c, 3, 32, nir_iadd_imm(&c, address, 16),
                                      .align_mul = 16);
         nir_store_global(&c, nir_fsub_imm(&c, 1.0, nir_fdot(&c, x, y)),
                          address, .align_mul = 16);
         if (chip == AGX_CHIP_G17C)
            agx_preprocess_nir_m5_defer_idiv_chip(c.shader, chip);
         else
            agx_preprocess_nir_native_defer_idiv(c.shader, chip);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 4;
         key.graphics_kernel = graphics_kernel;

         struct agx_shader_part part = {};
         nir_shader *optimized = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(c.shader, &key, &part,
                                                       NULL, &optimized));
         ASSERT_NE(optimized, nullptr);
         EXPECT_EQ(fp32(optimized), graphics_kernel ? 4u : 3u);
         free(part.binary);
         ralloc_free(optimized);
         ralloc_free(c.shader);
      }
   }
}

/* (x + 0.5) * scale - 1 is infinite for x = 0 and an infinite scale. */
TEST_F(Fp32Pipe, PixelCenterInfinity)
{
   b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
   nir_def *x = nir_fadd_imm(&b, nir_u2f32(&b, id), 0.5);
   output(nir_fadd_imm(&b, nir_fmul(&b, x, input()), -1.0));
   EXPECT_FALSE(agx_nir_fold_pixel_center(b.shader));
}

TEST_F(Fp32Pipe, PixelCenter)
{
   nir_def *x = nir_u2f32(&b, id);
   nir_def *scale = input();
   output(nir_fadd_imm(&b, nir_fmul(&b, nir_fadd_imm(&b, x, 0.5), scale), -1.0));
   check(agx_nir_fold_pixel_center, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 2u);
   EXPECT_FALSE(agx_nir_fold_pixel_center(b.shader));
}

/* fma(K, a2*b2, fma(K, a1*b1, fma(K, a0*b0, c))) -> fma(K, dot, c) */
TEST_F(Fp32Pipe, FactorCommonFmaOuterMultiplier)
{
   nir_def *k = input();
   nir_def *c = input();
   nir_def *acc = c;
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *prod = nir_fmul(&b, input(), input());
      if (i == 1)
         prod = nir_fneg(&b, prod);
      acc = nir_ffma(&b, k, prod, acc);
   }
   output(acc);
   check_fuse(true, 1e-5);
   EXPECT_EQ(fp32(b.shader), 4u);
   EXPECT_FALSE(fuse_sum_addend_m5(b.shader));
   EXPECT_FALSE(fuse_sum_addend_agx3b(b.shader));
}

/* fma(K*a2, b2, fma(K*a1, b1, fma(K*a0, b0, c))) -> fma(K, dot, c) */
TEST_F(Fp32Pipe, FactorCommonFmaInnerMultiplierAndLeafMul)
{
   nir_def *k = input();
   nir_def *acc = nir_fmul(&b, nir_fmul(&b, k, input()), input());
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *ka = nir_fmul(&b, input(), k);
      if (i == 0)
         ka = nir_fneg(&b, ka);
      acc = nir_ffma(&b, ka, input(), acc);
   }
   output(acc);
   check_fuse(true, 1e-5);
   EXPECT_EQ(fp32(b.shader), 4u);
   EXPECT_FALSE(fuse_sum_addend_m5(b.shader));
}

/* Unrelated outer FMA using the chain as its addend must not hide the chain. */
TEST_F(Fp32Pipe, FactorCommonFmaUnderUnrelatedOuterFma)
{
   nir_def *k = input();
   nir_def *c = input();
   nir_def *acc = nir_ffma(&b, k, nir_fmul(&b, input(), input()), c);
   acc = nir_ffma(&b, k, nir_fmul(&b, input(), input()), acc);
   acc = nir_ffma(&b, input(), input(), acc);
   output(acc);
   check_fuse(true, 1e-5);
   EXPECT_EQ(fp32(b.shader), 4u);
}

TEST_F(Fp32Pipe, FactorCommonFmaKeepsSharedAndPrecise)
{
   for (unsigned trial = 0; trial < 3; ++trial) {
      nir_def *k = input();
      nir_def *c = input();
      if (trial == 1)
         b.fp_math_ctrl = nir_fp_exact;
      nir_def *p0 = nir_fmul(&b, input(), input());
      nir_def *p1 = nir_fmul(&b, input(), input());
      if (trial == 2)
         b.fp_math_ctrl = nir_fp_no_reassoc | nir_fp_no_transform;
      nir_def *acc = nir_ffma(&b, k, p0, c);
      acc = nir_ffma(&b, k, p1, acc);
      output(acc);
      b.fp_math_ctrl = nir_fp_fast_math;
      if (trial == 0)
         output(p0);
   }
   check_fuse(false, 0);
}

} // namespace
