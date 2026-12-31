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
               nir_def *val =
                  intr->def.bit_size == 1
                     ? nir_imm_bool(&c, mode != 0)
                  : intr->def.bit_size == 16
                     ? nir_imm_float16(&c, mode ? 1.0f : 0.0f)
                     : nir_imm_int(&c, mode);
               nir_def_rewrite_uses(&intr->def, val);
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

/* One-sided FP16 SFU toggle (e.g. SDR/HDR gamma transfer in an upscaler):
 * mode == true evaluates 27x pow(abs(x * c1), c2) (54 SFU ops); mode == false
 * passes x through. A leading workgroup barrier must remain outside the split.
 */
TEST_F(UniformMode, AsymmetricFp16SfuToggle)
{
   /* Match real upscaler structure: conditional shared-memory fill followed by
    * a join block beginning with a workgroup barrier.
    */
   nir_def *init_in = input();
   nir_if *init_if = nir_push_if(&b, nir_ult_imm(&b, id, 64));
   nir_store_shared(&b, init_in, id, .base = 256, .write_mask = 1,
                    .align_mul = 4);
   nir_pop_if(&b, init_if);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *flag = nir_load_preamble(&b, 1, 16, .base = 20);
   nir_def *cond = nir_fneu(&b, flag, nir_imm_float16(&b, 0.0f));
   nir_def *scale = nir_imm_float16(&b, 0.133301f);
   nir_def *gamma = nir_imm_float16(&b, 0.454590f);
   nir_def *acc = nir_imm_float16(&b, 0.0f);
   for (unsigned tap = 0; tap < 9; ++tap) {
      nir_def *r = nir_f2f16(&b, input());
      nir_def *g = nir_f2f16(&b, input());
      nir_def *bl = nir_f2f16(&b, input());
      auto gamma_sel = [&](nir_def *v) {
         nir_def *scaled = nir_fabs(&b, nir_fmul(&b, v, scale));
         nir_def *enc =
            nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, scaled), gamma));
         return nir_bcsel(&b, cond, enc, v);
      };
      nir_def *luma = nir_ffma(
         &b, nir_imm_float16(&b, 0.299f), gamma_sel(r),
         nir_ffma(&b, nir_imm_float16(&b, 0.587f), gamma_sel(g),
                  nir_fmul(&b, nir_imm_float16(&b, 0.114f), gamma_sel(bl))));
      acc = nir_ffma(&b, luma, nir_imm_float16(&b, 0.25f), acc);
   }
   output(nir_f2f32(&b, acc));
   check(agx_nir_unswitch_uniform_mode, true, 0);

   /* init_if + the unswitched mode if */
   EXPECT_EQ(arms(), 2u);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);

   unsigned barriers_total = 0;
   nir_if *split_if = NULL;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
            barriers_total++;
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         split_if = nif;
   }
   ASSERT_NE(split_if, nullptr);
   /* Leading barrier must stay outside the duplicated arms. */
   EXPECT_EQ(barriers_total, 1u);

   auto count_list_sfu = [](struct exec_list *list) {
      unsigned n = 0;
      foreach_list_typed(nir_cf_node, node, node, list) {
         nir_foreach_block_in_cf_node(block, node) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               n += op == nir_op_flog2 || op == nir_op_fexp2;
            }
         }
      }
      return n;
   };
   /* SDR (else) eliminates all 54 SFU ops; HDR (then) keeps them with 0 bcsel. */
   EXPECT_EQ(count_list_sfu(&split_if->then_list), 54u);
   EXPECT_EQ(count_list_sfu(&split_if->else_list), 0u);
}

/* M5/M6 path: mode arrives directly as a 1-bit load_preamble without
 * agx_nir_export_select_flags_as_halves().
 */
TEST_F(UniformMode, DirectBoolPreambleMode)
{
   nir_def *cond = nir_load_preamble(&b, 1, 1, .base = 20);
   nir_def *scale = nir_imm_float16(&b, 0.133301f);
   nir_def *gamma = nir_imm_float16(&b, 0.454590f);
   nir_def *acc = nir_imm_float16(&b, 0.0f);
   for (unsigned i = 0; i < 6; ++i) {
      nir_def *x = nir_f2f16(&b, input());
      nir_def *enc = nir_fexp2(
         &b, nir_fmul(&b, nir_flog2(&b, nir_fabs(&b, nir_fmul(&b, x, scale))),
                      gamma));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, cond, enc, x));
   }
   output(nir_f2f32(&b, acc));
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(arms(), 1u);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
}

/* One-sided looped FP32+frsq culling toggle (ortho vs perspective camera):
 * unswitch outside the loop so the constant-1.0 arm skips frsq every iter and
 * the perspective arm drops all mode selects.
 */
TEST_F(UniformMode, AsymmetricLoopedRsqToggle)
{
   nir_def *cond =
      nir_fneu(&b, nir_load_preamble(&b, 1, 16, .base = 40),
               nir_imm_float16(&b, 0.0f));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   nir_loop *loop = nir_push_loop(&b);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *x = input(), *y = input(), *z = input(), *r = input();
      nir_def *xy2 = nir_ffma(&b, x, x, nir_fmul(&b, y, y));
      nir_def *d2 = nir_ffma(&b, z, z, nir_fmul(&b, xy2, xy2));
      nir_def *d2_pos = nir_fmax(&b, d2, nir_imm_float(&b, 1e-4f));
      nir_def *rsq = nir_frsq(&b, d2_pos);
      nir_def *a = nir_fmul(&b, xy2, rsq);
      nir_def *c = nir_ffma(&b, a, r, z);
      nir_def *sel = nir_bcsel(&b, cond, nir_imm_float(&b, 1.0f), c);
      acc = nir_fadd(&b, acc, sel);
   }
   output(acc);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(agx_nir_unswitch_uniform_mode(b.shader));
   nir_validate_shader(b.shader, "after");
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);

   nir_if *split_if = NULL;
   nir_foreach_block(block, b.impl) {
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         EXPECT_EQ(nif->cf_node.parent->type, nir_cf_node_function);
         split_if = nif;
      }
   }
   ASSERT_NE(split_if, nullptr);
   unsigned then_rsq = 0, else_rsq = 0;
   foreach_list_typed(nir_cf_node, node, node, &split_if->then_list)
      nir_foreach_block_in_cf_node(block, node)
         nir_foreach_instr(instr, block)
            then_rsq += instr->type == nir_instr_type_alu &&
                        nir_instr_as_alu(instr)->op == nir_op_frsq;
   foreach_list_typed(nir_cf_node, node, node, &split_if->else_list)
      nir_foreach_block_in_cf_node(block, node)
         nir_foreach_instr(instr, block)
            else_rsq += instr->type == nir_instr_type_alu &&
                        nir_instr_as_alu(instr)->op == nir_op_frsq;
   EXPECT_EQ(then_rsq, 0u);
   EXPECT_EQ(else_rsq, 4u);
}

/* inot(mode) defined before the split region must specialize inside both arms. */
TEST_F(UniformMode, OutsideInotMode)
{
   nir_def *m = mode();
   nir_def *nm = nir_inot(&b, m);
   /* Force a prior divergent branch so the split region begins after it. */
   nir_push_if(&b, nir_flt(&b, input(), nir_imm_float(&b, 0.5f)));
   output(input());
   nir_pop_if(&b, NULL);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 6; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy =
         nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, x),
                                nir_imm_float(&b, 0.45f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, nm, heavy, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
}

/* Adversarial: asymmetric toggle with 0 SFU ops (even with substantial FP32
 * ALU) must not duplicate the shader tail.
 */
TEST_F(UniformMode, AsymmetricBelowSfuThresholdRejected)
{
   nir_def *cond = mode();
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 6; ++i) {
      nir_def *x = input(), *y = input();
      nir_def *heavy =
         nir_ffma(&b, x, y,
                  nir_ffma(&b, x, x, nir_ffma(&b, y, y, nir_fmul(&b, x, y))));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, cond, heavy, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, false, 0);
}

/* Adversarial: asymmetric toggle with >= 2 SFU ops but weighted math below
 * MIN_ASYM_MATH_SAVED must not duplicate.
 */
TEST_F(UniformMode, AsymmetricBelowMathThresholdRejected)
{
   nir_def *cond = mode();
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *val = i < 2 ? nir_frsq(&b, x) : nir_fmul(&b, x, x);
      acc = nir_fadd(&b, acc, nir_bcsel(&b, cond, val, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, false, 0);
}

/* Adversarial: fewer than 4 selects must not split asymmetrically, so the
 * unfavorable arm never pays a branch without eliminating >= 4 selects.
 */
TEST_F(UniformMode, AsymmetricTooFewSelectsRejected)
{
   nir_def *cond = mode();
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *chain = x;
      for (unsigned j = 0; j < 4; ++j)
         chain = nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, nir_fabs(&b, chain)),
                                        nir_imm_float(&b, 0.5f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, cond, chain, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, false, 0);
}

/* Adversarial: oversized shader (> MAX_ASYM_INSTRS) must not split
 * asymmetrically, preventing compile-time and binary bloat.
 */
TEST_F(UniformMode, AsymmetricOversizedShaderRejected)
{
   nir_def *cond = mode();
   nir_def *acc = input();
   for (unsigned i = 0; i < 3100; ++i)
      acc = nir_fadd(&b, acc, nir_imm_float(&b, 0.001f));
   for (unsigned i = 0; i < 6; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy =
         nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, x),
                                nir_imm_float(&b, 0.45f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, cond, heavy, x));
   }
   output(acc);
   EXPECT_FALSE(agx_nir_unswitch_uniform_mode(b.shader));
}

/* Adversarial: stacking two one-sided feature toggles would cause 4x code
 * blowup for zero math savings on the (true, true) contrasting workload.
 * Allow at most one asymmetric split and pick the higher-scoring mode.
 */
TEST_F(UniformMode, AsymmetricAtMostOneSplit)
{
   nir_def *m_hi =
      nir_fneu(&b, nir_load_preamble(&b, 1, 16, .base = 20),
               nir_imm_float16(&b, 0.0f));
   nir_def *m_lo =
      nir_fneu(&b, nir_load_preamble(&b, 1, 16, .base = 24),
               nir_imm_float16(&b, 0.0f));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy_hi = nir_fexp2(
         &b, nir_fmul(&b, nir_flog2(&b, x), nir_imm_float(&b, 0.45f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, m_hi, heavy_hi, x));
   }
   for (unsigned i = 0; i < 6; ++i) {
      nir_def *y = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy_lo = nir_fexp2(
         &b, nir_fmul(&b, nir_flog2(&b, y), nir_imm_float(&b, 0.5f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, m_lo, heavy_lo, y));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   /* Only the higher-scoring mode (m_hi, 8 selects) splits; m_lo's 6 selects
    * remain in both arms (12 total), avoiding a 4-way blowup.
    */
   EXPECT_EQ(arms(), 1u);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 12u);
}

/* Adversarial: a high-scoring one-sided toggle must never steal a split from a
 * two-sided symmetric mode, or the heavy arm loses the symmetric savings.
 */
TEST_F(UniformMode, SymmetricBeatsAsymmetric)
{
   nir_def *sym =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *asym =
      nir_fneu(&b, nir_load_preamble(&b, 1, 16, .base = 20),
               nir_imm_float16(&b, 0.0f));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *x = input(), *y = input(), *z = input();
      nir_def *a = nir_fadd(&b, nir_fmul(&b, x, y), nir_fmul(&b, y, z));
      a = nir_fadd(&b, a, nir_fmul(&b, x, z));
      nir_def *c = nir_fadd(&b, nir_fmul(&b, x, x), nir_fmul(&b, y, y));
      c = nir_fadd(&b, c, nir_fmul(&b, z, z));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, sym, a, c));
   }
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy = nir_fexp2(
         &b, nir_fmul(&b, nir_flog2(&b, x), nir_imm_float(&b, 0.45f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, asym, heavy, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);

   /* The outer split must be on sym so BOTH sym arms are fully specialized. */
   nir_if *outer = NULL;
   nir_foreach_block(block, b.impl) {
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && nif->cf_node.parent == &b.impl->cf_node) {
         outer = nif;
         break;
      }
   }
   ASSERT_NE(outer, nullptr);
   /* No select on sym may remain in either top-level arm. */
   auto count_list_bcsel = [](struct exec_list *list) {
      unsigned n = 0;
      foreach_list_typed(nir_cf_node, node, node, list) {
         nir_foreach_block_in_cf_node(block, node) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_bcsel)
                  n++;
            }
         }
      }
      return n;
   };
   /* Outer split is sym (8 selects folded in both arms). The 2nd split can
    * only handle asym in one arm (0 selects left) while the other keeps asym's
    * 8 selects; if asym had stolen the outer split, one arm would keep sym's
    * 8 selects AND heavy FP32.
    */
   EXPECT_EQ(count_list_bcsel(&outer->then_list) +
                count_list_bcsel(&outer->else_list),
             8u);
   /* Confirm the outer condition uses base=0 (sym), not base=20 (asym). */
   nir_alu_instr *outer_cmp = nir_def_as_alu_or_null(outer->condition.ssa);
   ASSERT_NE(outer_cmp, nullptr);
   nir_intrinsic_instr *outer_pre =
      nir_def_as_intrinsic_or_null(outer_cmp->src[0].src.ssa);
   ASSERT_NE(outer_pre, nullptr);
   EXPECT_EQ(nir_intrinsic_base(outer_pre), 0u);
}

/* Adversarial: two symmetric modes plus a high-scoring one-sided toggle must
 * award both MAX_SPLITS=2 splits to the symmetric modes so the heavy path
 * keeps all baseline symmetric savings.
 */
TEST_F(UniformMode, TwoSymmetricBeatAsymmetric)
{
   nir_def *sym0 =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *sym1 =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *asym =
      nir_fneu(&b, nir_load_preamble(&b, 1, 16, .base = 20),
               nir_imm_float16(&b, 0.0f));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned s = 0; s < 2; ++s) {
      nir_def *m = s == 0 ? sym0 : sym1;
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *x = input(), *y = input(), *z = input();
         nir_def *a = nir_fadd(&b, nir_fmul(&b, x, y), nir_fmul(&b, y, z));
         a = nir_fadd(&b, a, nir_fmul(&b, x, z));
         nir_def *c = nir_fadd(&b, nir_fmul(&b, x, x), nir_fmul(&b, y, y));
         c = nir_fadd(&b, c, nir_fmul(&b, z, z));
         acc = nir_fadd(&b, acc, nir_bcsel(&b, m, a, c));
      }
   }
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *x = nir_fmax(&b, nir_fabs(&b, input()),
                            nir_imm_float(&b, 0.25f));
      nir_def *heavy = nir_fexp2(
         &b, nir_fmul(&b, nir_flog2(&b, x), nir_imm_float(&b, 0.45f)));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, asym, heavy, x));
   }
   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   /* Both symmetric modes took the 2 splits: neither split may use asym
    * (base=20), sym0 (base=0) is eliminated from both arms, and sym1 (base=4)
    * is eliminated from one arm (leaving only its 8 selects in the other).
    */
   EXPECT_EQ(arms(), 2u);
   nir_foreach_block(block, b.impl) {
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         nir_alu_instr *cmp = nir_def_as_alu_or_null(nif->condition.ssa);
         ASSERT_NE(cmp, nullptr);
         nir_intrinsic_instr *pre =
            nir_def_as_intrinsic_or_null(cmp->src[0].src.ssa);
         ASSERT_NE(pre, nullptr);
         EXPECT_NE(nir_intrinsic_base(pre), 20u);
      }
   }
   unsigned rem_sym0 = 0, rem_sym1 = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_bcsel)
            continue;
         nir_alu_instr *cmp = nir_def_as_alu_or_null(alu->src[0].src.ssa);
         ASSERT_NE(cmp, nullptr);
         nir_intrinsic_instr *pre =
            nir_def_as_intrinsic_or_null(cmp->src[0].src.ssa);
         ASSERT_NE(pre, nullptr);
         unsigned base = nir_intrinsic_base(pre);
         rem_sym0 += base == 0u;
         rem_sym1 += base == 4u;
      }
   }
   EXPECT_EQ(rem_sym0, 0u);
   EXPECT_EQ(rem_sym1, 8u);
}

/* Adversarial: non-select uses (like iand(mode, cond)) still count toward the
 * 4-use threshold for symmetric splits so existing symmetric splits are kept.
 */
TEST_F(UniformMode, NonSelectUseCountsForSymmetricSplit)
{
   nir_def *m = mode();
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *x = input(), *y = input(), *z = input();
      nir_def *a = nir_fadd(&b, nir_fmul(&b, x, y), nir_fmul(&b, y, z));
      a = nir_fadd(&b, a, nir_fmul(&b, x, z));
      a = nir_fadd(&b, a, nir_fmul(&b, a, x));
      a = nir_fadd(&b, a, nir_fmul(&b, a, y));
      a = nir_fadd(&b, a, nir_fmul(&b, a, z));
      nir_def *c = nir_fadd(&b, nir_fmul(&b, x, x), nir_fmul(&b, y, y));
      c = nir_fadd(&b, c, nir_fmul(&b, z, z));
      c = nir_fadd(&b, c, nir_fmul(&b, c, x));
      c = nir_fadd(&b, c, nir_fmul(&b, c, y));
      c = nir_fadd(&b, c, nir_fmul(&b, c, z));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, m, a, c));
   }
   /* 4th use is a non-select ALU op, not a bcsel condition. */
   nir_def *flag = nir_iand(&b, m, nir_flt(&b, input(), nir_imm_float(&b, 0.5f)));
   acc = nir_fadd(&b, acc, nir_b2f32(&b, flag));
   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(arms(), 1u);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
}

/* Adversarial: 3 selects + if (inot(mode)) has 4 direct non-if uses of mode
 * (3 bcsel + 1 inot) and must keep splitting symmetrically as in baseline.
 */
TEST_F(UniformMode, InotBranchCountsForSymmetricSplit)
{
   nir_def *m = mode();
   nir_def *nm = nir_inot(&b, m);
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *x = input(), *y = input(), *z = input();
      nir_def *a = nir_fadd(&b, nir_fmul(&b, x, y), nir_fmul(&b, y, z));
      a = nir_fadd(&b, a, nir_fmul(&b, x, z));
      a = nir_fadd(&b, a, nir_fmul(&b, a, x));
      a = nir_fadd(&b, a, nir_fmul(&b, a, y));
      a = nir_fadd(&b, a, nir_fmul(&b, a, z));
      nir_def *c = nir_fadd(&b, nir_fmul(&b, x, x), nir_fmul(&b, y, y));
      c = nir_fadd(&b, c, nir_fmul(&b, z, z));
      c = nir_fadd(&b, c, nir_fmul(&b, c, x));
      c = nir_fadd(&b, c, nir_fmul(&b, c, y));
      c = nir_fadd(&b, c, nir_fmul(&b, c, z));
      acc = nir_fadd(&b, acc, nir_bcsel(&b, m, a, c));
   }
   nir_if *nif = nir_push_if(&b, nm);
   nir_def *t = nir_fadd(&b, acc, input());
   nir_push_else(&b, nif);
   nir_def *e = nir_fsub(&b, acc, input());
   nir_pop_if(&b, nif);
   output(nir_if_phi(&b, t, e));
   check(agx_nir_unswitch_uniform_mode, true, 0);
   EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
}

/* End-to-end AGX3 compile check across M4 (G16G), M4 Max / A18 Pro (G17P),
 * M5 (G17C), and M6 (G18G): verify both M4-style half-flag and M5-style 1-bit
 * preamble modes unswitch cleanly with zero spills and full occupancy.
 */
TEST_F(UniformMode, FullCompileNoOccupancyOrSpillRegression)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      for (bool direct_bool : {false, true}) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(direct_bool);
         nir_builder c = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "asym-sfu-e2e");
         c.shader->info.internal = false;
         c.shader->info.workgroup_size[0] = 16;
         c.shader->info.workgroup_size[1] = 16;
         c.shader->info.workgroup_size[2] = 1;
         c.shader->info.shared_size = 4096;

         nir_def *lid = nir_load_local_invocation_index(&c);
         nir_def *base_ptr = nir_load_preamble(&c, 1, 64, .base = 0);
         nir_def *cond =
            direct_bool
               ? nir_load_preamble(&c, 1, 1, .base = 8)
               : nir_ine_imm(&c, nir_load_preamble(&c, 1, 32, .base = 8), 0);

         nir_def *in0 = nir_load_global(
            &c, 1, 32,
            nir_iadd(&c, base_ptr, nir_u2u64(&c, nir_ishl_imm(&c, lid, 2))),
            .align_mul = 4);
         nir_if *init_if = nir_push_if(&c, nir_ult_imm(&c, lid, 64));
         nir_store_shared(&c, in0, nir_ishl_imm(&c, lid, 2), .base = 0,
                          .write_mask = 1, .align_mul = 4);
         nir_pop_if(&c, init_if);
         nir_barrier(&c, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

         nir_def *scale = nir_imm_float16(&c, 0.133301f);
         nir_def *gamma = nir_imm_float16(&c, 0.454590f);
         nir_def *acc = nir_imm_float16(&c, 0.0f);
         for (unsigned tap = 0; tap < 9; ++tap) {
            nir_def *px = nir_load_shared(
               &c, 3, 32, nir_ishl_imm(&c, lid, 2), .base = (int)(tap * 12),
               .align_mul = 4);
            auto gamma_sel = [&](nir_def *v) {
               nir_def *h = nir_f2f16(&c, v);
               nir_def *enc = nir_fexp2(
                  &c, nir_fmul(&c,
                               nir_flog2(&c, nir_fabs(&c, nir_fmul(&c, h, scale))),
                               gamma));
               return nir_bcsel(&c, cond, enc, h);
            };
            nir_def *luma = nir_ffma(
               &c, nir_imm_float16(&c, 0.299f), gamma_sel(nir_channel(&c, px, 0)),
               nir_ffma(&c, nir_imm_float16(&c, 0.587f),
                        gamma_sel(nir_channel(&c, px, 1)),
                        nir_fmul(&c, nir_imm_float16(&c, 0.114f),
                                 gamma_sel(nir_channel(&c, px, 2)))));
            acc = nir_ffma(&c, luma, nir_imm_float16(&c, 0.25f), acc);
         }
         nir_store_global(
            &c, nir_f2f32(&c, acc),
            nir_iadd(&c, base_ptr, nir_u2u64(&c, nir_ishl_imm(&c, lid, 2))),
            .align_mul = 4);

         if (chip == AGX_CHIP_G17C || chip == AGX_CHIP_G18G)
            agx_preprocess_nir_m5_defer_idiv_chip(c.shader, chip);
         else
            agx_preprocess_nir_native_defer_idiv(c.shader, chip);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 12;

         struct agx_shader_part part = {};
         nir_shader *optimized = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(c.shader, &key, &part,
                                                       NULL, &optimized));
         ASSERT_NE(optimized, nullptr);
         EXPECT_EQ(count(optimized, nir_op_bcsel), 0u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_LE(part.info.nr_gprs, 104u);
         EXPECT_GT(part.info.binary_size, 0u);
         free(part.binary);
         ralloc_free(optimized);
         ralloc_free(c.shader);
      }
   }
}

/* Verify that specializing an unswitched uniform mode folds duplicate
 * equivalent load_preamble and preamble-comparison SSA defs (including
 * commuted operands and outside inot(dup)) inside both arms, while leaving
 * distinct preamble slots or distinct constants untouched. */
TEST_F(UniformMode, SpecializesDuplicateEquivalentPreambleModes)
{
   nir_def *p0 = nir_load_preamble(&b, 1, 32, .base = 104);
   nir_def *m_primary = nir_ieq_imm(&b, p0, 3);
   nir_def *p_dup_pre = nir_load_preamble(&b, 1, 32, .base = 104);
   nir_def *m_dup_pre = nir_ieq(&b, nir_imm_int(&b, 3), p_dup_pre);
   nir_def *not_dup_pre = nir_inot(&b, m_dup_pre);
   nir_def *p_other = nir_load_preamble(&b, 1, 32, .base = 108);
   nir_def *m_other_slot = nir_ieq_imm(&b, p_other, 3);
   nir_def *m_other_val = nir_ieq_imm(&b, p0, 4);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   /* 4 branches on m_primary trigger branch-based unswitching. */
   for (unsigned i = 0; i < 4; ++i) {
      nir_if *nif = nir_push_if(&b, m_primary);
      nir_def *t = nir_fadd(&b, acc, input());
      nir_push_else(&b, nif);
      nir_def *e = nir_fmul(&b, acc, input());
      nir_pop_if(&b, nif);
      acc = nir_if_phi(&b, t, e);
   }
   /* Duplicate load_preamble + comparison inside the split region. */
   nir_def *p_dup_in = nir_load_preamble(&b, 1, 32, .base = 104);
   nir_def *m_dup_in = nir_ieq_imm(&b, p_dup_in, 3);
   nir_if *dup_if = nir_push_if(&b, m_dup_in);
   nir_def *dt = nir_fadd(&b, acc, nir_imm_float(&b, 1.0f));
   nir_push_else(&b, dup_if);
   nir_def *de = nir_fadd(&b, acc, nir_imm_float(&b, 2.0f));
   nir_pop_if(&b, dup_if);
   acc = nir_if_phi(&b, dt, de);

   /* Outside inot(commuted duplicate) must also fold inside both arms. */
   nir_if *inv_if = nir_push_if(&b, not_dup_pre);
   nir_def *it = nir_fadd(&b, acc, nir_imm_float(&b, 3.0f));
   nir_push_else(&b, inv_if);
   nir_def *ie = nir_fadd(&b, acc, nir_imm_float(&b, 4.0f));
   nir_pop_if(&b, inv_if);
   acc = nir_if_phi(&b, it, ie);

   /* Distinct preamble slot and distinct constant must NOT fold. */
   nir_if *other_slot_if = nir_push_if(&b, m_other_slot);
   nir_def *ost = nir_fadd(&b, acc, nir_imm_float(&b, 5.0f));
   nir_push_else(&b, other_slot_if);
   nir_def *ose = nir_fadd(&b, acc, nir_imm_float(&b, 6.0f));
   nir_pop_if(&b, other_slot_if);
   acc = nir_if_phi(&b, ost, ose);

   nir_if *other_val_if = nir_push_if(&b, m_other_val);
   nir_def *ovt = nir_fadd(&b, acc, nir_imm_float(&b, 7.0f));
   nir_push_else(&b, other_val_if);
   nir_def *ove = nir_fadd(&b, acc, nir_imm_float(&b, 8.0f));
   nir_pop_if(&b, other_val_if);
   acc = nir_if_phi(&b, ovt, ove);

   output(acc);
   check(agx_nir_unswitch_uniform_mode, true, 0);

   /* Exactly 1 outer unswitched if + 2 surviving distinct-condition ifs in each
    * arm = 5 total ifs (all 6 branches on base=104 == 3 folded completely). */
   unsigned total_ifs = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      if (nir_block_get_following_if(block))
         ++total_ifs;
   }
   EXPECT_EQ(total_ifs, 5u);
}

/* Adversarial: duplicate equivalent preamble defs in a sibling if arm outside
 * find_region() must not inflate the candidate's split score with unrealised
 * savings. */
TEST_F(UniformMode, SiblingDuplicateDoesNotInflateSplitScore)
{
   nir_def *gate = nir_flt(&b, input(), nir_imm_float(&b, 0.5f));
   nir_def *p_primary = nir_load_preamble(&b, 1, 32, .base = 104);
   nir_def *m_primary = nir_ieq_imm(&b, p_primary, 3);
   nir_def *acc0 = nir_imm_float(&b, 0.0f);

   /* First sibling arm uses a duplicate load_preamble(base=104) == 3 with
    * heavy math, but only 2 selects on that def (below threshold alone). */
   nir_if *g1 = nir_push_if(&b, gate);
   nir_def *p_sib = nir_load_preamble(&b, 1, 32, .base = 104);
   nir_def *m_sib = nir_ieq_imm(&b, p_sib, 3);
   nir_def *s1 = acc0;
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *x = input(), *y = input();
      nir_def *a = x, *c = y;
      for (unsigned k = 0; k < 15; ++k) {
         a = nir_fadd(&b, nir_fmul(&b, a, x), y);
         c = nir_fadd(&b, nir_fmul(&b, c, y), x);
      }
      s1 = nir_fadd(&b, s1, nir_bcsel(&b, m_sib, a, c));
   }
   nir_push_else(&b, g1);
   /* Second sibling arm uses m_primary with 4 selects, but only 4 FP32 ops
    * saved per side (well below MIN_FP32_SAVED = 24). */
   nir_def *s2 = acc0;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = input(), *y = input();
      nir_def *a = nir_fadd(&b, x, y);
      nir_def *c = nir_fmul(&b, x, y);
      s2 = nir_fadd(&b, s2, nir_bcsel(&b, m_primary, a, c));
   }
   nir_pop_if(&b, g1);

   output(nir_if_phi(&b, s1, s2));
   /* m_primary only saves 4 FP32 ops in its own region; it must not credit the
    * duplicate m_sib in the sibling arm to cross MIN_FP32_SAVED. */
   check(agx_nir_unswitch_uniform_mode, false, 0);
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
                                    intr->def.bit_size == 1
                                       ? nir_imm_bool(&c, value(intr, set) > 0.0f)
                                       : nir_imm_floatN_t(&c, value(intr, set),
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

/* Nested branches around two modes, with stores, 1-bit preamble modes, outer
 * inot, SFU ops, and workgroup barriers. Not a bit may change.
 */
TEST_F(RandomPrograms, UniformMode)
{
   unsigned hits = 0;
   for (unsigned t = 0; t < nr_programs(300); ++t) {
      start(t);
      const bool late_modes = random(2);
      const bool direct_bool = random(3) == 0;
      const bool asym_sfu = random(3) == 0;
      const bool outer_inot = random(3) == 0;
      nir_def *modes[2];
      for (unsigned i = 0; i < 2; ++i)
         modes[i] = (direct_bool && i == 0)
                       ? nir_load_preamble(&b, 1, 1, .base = (int)(i * 2))
                       : nir_flt_imm(&b, uniform(i), 0.1);
      nir_def *outer_not = outer_inot ? nir_inot(&b, modes[0]) : NULL;
      if (random(3) == 0) {
         nir_if *init_if = nir_push_if(&b, nir_flt(&b, input(),
                                                   nir_imm_float(&b, 0.5f)));
         output(input());
         nir_pop_if(&b, init_if);
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }
      auto pick_mode = [&](unsigned i) {
         if (late_modes && random(4) == 0)
            return (direct_bool && i == 0)
                      ? nir_load_preamble(&b, 1, 1, .base = (int)(i * 2))
                      : nir_flt_imm(&b, uniform(i), 0.1);
         if (outer_not && i == 0 && random(2) == 0)
            return outer_not;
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
               nir_def *mode = pick_mode(random(5) == 0);
               if (asym_sfu && random(2) == 0) {
                  nir_def *pos = nir_fmax(&b, nir_fabs(&b, x[0]),
                                          nir_imm_float(&b, 0.25f));
                  nir_def *heavy =
                     nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, pos),
                                            nir_imm_float(&b, 0.45f)));
                  v.push_back(nir_fsat(&b, nir_bcsel(&b, mode, heavy, x[0])));
               } else {
                  nir_def *p =
                     nir_ffma(&b, x[0], x[1], nir_fmul(&b, x[2], x[0]));
                  nir_def *q = nir_fadd(&b, nir_fmul(&b, x[1], x[2]),
                                        nir_fadd(&b, x[0], x[2]));
                  v.push_back(nir_fsat(&b, nir_bcsel(&b, mode, p, q)));
               }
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

TEST_F(Fp32Pipe, Fp16MultiDotAndSeededChainInPlace)
{
   auto h_in = [&]() {
      return nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                             .align_mul = 4);
   };
   auto dot4_h = [&](nir_def *seed) {
      nir_def *acc =
         seed ? nir_ffma(&b, h_in(), nir_imm_float16(&b, 0.25f), seed)
              : nir_fmul(&b, h_in(), nir_imm_float16(&b, 0.25f));
      acc = nir_ffma(&b, h_in(), nir_imm_float16(&b, -0.375f), acc);
      acc = nir_ffma(&b, h_in(), nir_imm_float16(&b, 0.5f), acc);
      acc = nir_ffma(&b, h_in(), nir_imm_float16(&b, -0.125f), acc);
      return acc;
   };

   nir_def *d0 = dot4_h(NULL);
   nir_def *d1 = dot4_h(NULL);
   nir_def *d2 = dot4_h(NULL);
   nir_def *d3 = dot4_h(nir_imm_float16(&b, 0.4375f));
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, nir_fadd(&b, d3, d0), d1), d2);
   output(nir_f2f32(&b, sum));

   check_fuse(true, 2e-2f);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 0u);
   EXPECT_EQ(count(b.shader, nir_op_fmul), 0u);
   EXPECT_EQ(count(b.shader, nir_op_ffma), 16u);
   EXPECT_FALSE(fuse_sum_addend_m5(b.shader));
   EXPECT_FALSE(fuse_sum_addend_agx3b(b.shader));
}

TEST_F(Fp32Pipe, Fp16CreluAntiSymCseAndBiasFusion)
{
   auto h_in = [&]() {
      return nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                             .align_mul = 4);
   };
   nir_def *d0 = nir_ffma(&b, h_in(), nir_imm_float16(&b, 0.375f),
                          nir_fmul(&b, h_in(), nir_imm_float16(&b, -0.25f)));
   nir_def *d1 = nir_ffma(&b, h_in(), nir_imm_float16(&b, -0.5f),
                          nir_fmul(&b, h_in(), nir_imm_float16(&b, 0.125f)));
   nir_def *h = nir_fadd(&b, d0, d1);

   nir_def *pos_in = nir_fadd(&b, h, nir_imm_float16(&b, -0.125f));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *pos = nir_fmax(&b, pos_in, nir_imm_float16(&b, 0.0f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *neg_in = nir_fadd(&b, nir_imm_float16(&b, 0.125f), nir_fneg(&b, h));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *neg = nir_fmax(&b, neg_in, nir_imm_float16(&b, 0.0f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *out =
      nir_ffma(&b, neg, nir_imm_float16(&b, 0.625f),
               nir_fmul(&b, pos, nir_imm_float16(&b, -0.75f)));
   output(nir_f2f32(&b, out));

   check_fuse(true, 2e-2f);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 0u);
   EXPECT_EQ(count(b.shader, nir_op_fneg), 0u);
   EXPECT_EQ(count(b.shader, nir_op_fmax), 1u);
   EXPECT_EQ(count(b.shader, nir_op_fmin), 1u);
   EXPECT_FALSE(fuse_sum_addend_m5(b.shader));
   EXPECT_FALSE(fuse_sum_addend_agx3b(b.shader));
}

TEST_F(Fp32Pipe, ComputeOnlyStageGuard)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      nir_builder nb =
         nir_builder_init_simple_shader(stage, &agx_nir_options, "stage-check");
      nir_def *idx = nir_imm_int(&nb, 0);
      auto in = [&](int base) {
         return nir_load_shared(&nb, 1, 32, idx, .base = base, .align_mul = 4);
      };
      nir_def *a = in(0), *c = in(4), *k = in(8), *m = in(12);
      nir_def *diff_ab = nir_fadd(&nb, a, nir_fneg(&nb, c));
      nir_def *diff_ba = nir_fadd(&nb, nir_fneg(&nb, a), c);
      nir_def *use_ab = nir_fmul(&nb, diff_ab, k);
      nir_def *use_ba = nir_ffma(&nb, m, k, diff_ba);
      nir_def *one_minus =
         nir_fadd_imm(&nb, nir_fneg(&nb, nir_ffma(&nb, use_ab, m,
                                                  nir_fmul(&nb, a, m))),
                      1.0f);
      nir_store_shared(&nb, nir_fadd(&nb, use_ba, one_minus), idx, .base = 64,
                       .write_mask = 1, .align_mul = 4);

      nir_validate_shader(nb.shader, "before");
      const bool changed = agx_nir_fuse_sum_addend(nb.shader, true);
      nir_validate_shader(nb.shader, "after");
      EXPECT_EQ(changed, stage == MESA_SHADER_COMPUTE);
      if (stage == MESA_SHADER_COMPUTE) {
         nir_opt_constant_folding(nb.shader);
         nir_opt_dce(nb.shader);
         /* 4 original fadds (diff_ab, diff_ba, 1-dot, final sum) drop to 2:
          * diff_ba is eliminated via -diff_ab and 1-dot fuses into the chain. */
         EXPECT_EQ(count(nb.shader, nir_op_fadd), 2u);
      }
      ralloc_free(nb.shader);
   }
}

TEST_F(Fp32Pipe, AntiSymSafetyGuards)
{
   /* 1. preserve_signed_zero on fmax(q, +0.0) must not flip to fmin(p, +0.0). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guard-sz");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *x = nir_load_shared(&nb, 1, 16, lid, .base = 0, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, x, nir_imm_float16(&nb, -0.5f));
      nir_def *q = nir_fadd(&nb, nir_imm_float16(&nb, 0.5f), nir_fneg(&nb, x));
      nb.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *mp = nir_fmax(&nb, p, nir_imm_float16(&nb, 0.0f));
      nir_def *mq = nir_fmax(&nb, q, nir_imm_float16(&nb, 0.0f));
      nb.fp_math_ctrl = nir_fp_fast_math;
      nir_store_shared(&nb, nir_fmul(&nb, mp, nir_imm_float16(&nb, 0.5f)), lid,
                       .base = 32, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&nb, nir_fmul(&nb, mq, nir_imm_float16(&nb, 0.25f)), lid,
                       .base = 36, .write_mask = 1, .align_mul = 4);
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
      ralloc_free(nb.shader);
   }

   /* 2. FTZ(16) active on shader must not rewrite fmax(q, 0.0). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guard-ftz16");
      nb.shader->info.float_controls_execution_mode |=
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *x = nir_load_shared(&nb, 1, 16, lid, .base = 0, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, x, nir_imm_float16(&nb, -0.5f));
      nir_def *q = nir_fadd(&nb, nir_imm_float16(&nb, 0.5f), nir_fneg(&nb, x));
      nir_def *mp = nir_fmax(&nb, p, nir_imm_float16(&nb, 0.0f));
      nir_def *mq = nir_fmax(&nb, q, nir_imm_float16(&nb, 0.0f));
      nir_store_shared(&nb, nir_fmul(&nb, mp, nir_imm_float16(&nb, 0.5f)), lid,
                       .base = 32, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&nb, nir_fmul(&nb, mq, nir_imm_float16(&nb, 0.25f)), lid,
                       .base = 36, .write_mask = 1, .align_mul = 4);
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
      ralloc_free(nb.shader);
   }

   /* 3. Non-foldable sink (store) and 16-bit reg-reg hmul must not emit fneg. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guard-nonfold");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *x = nir_load_shared(&nb, 1, 16, lid, .base = 0, .align_mul = 4);
      nir_def *y = nir_load_shared(&nb, 1, 16, lid, .base = 4, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, x, nir_imm_float16(&nb, 0.25f));
      nir_def *q = nir_fadd(&nb, nir_imm_float16(&nb, -0.25f), nir_fneg(&nb, x));
      nir_store_shared(&nb, p, lid, .base = 32, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&nb, nir_fmul(&nb, q, y), lid, .base = 36,
                       .write_mask = 1, .align_mul = 4);
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, false));
      ralloc_free(nb.shader);
   }

   /* 4. M5 FP32 FADD(-R, U) cannot fold register .neg next to a constant. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guard-m5-fadd-u");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *a = nir_load_shared(&nb, 1, 32, lid, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&nb, 1, 32, lid, .base = 4, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, a, nir_fneg(&nb, c));
      nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), c);
      nir_store_shared(&nb, p, lid, .base = 32, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&nb, nir_fadd_imm(&nb, q, 2.5f), lid, .base = 36,
                       .write_mask = 1, .align_mul = 4);
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, false));
      EXPECT_TRUE(agx_nir_fuse_sum_addend(nb.shader, true));
      ralloc_free(nb.shader);
   }
}

/* M5/G18G FP32 uniform-ALU forms reject negated registers in R+U, R-U,
 * fsat(R*U), R*R+U, (-R)*U-R, (-R)*U-(-R)=q*U+q, and R*(-U)-R where U comes
 * from load_preamble (for N >= 2 uses of q, CSE would add N uniform-to-GPR
 * copies to save 1 fadd). AGX3B supports these natively; M5 still accepts
 * U*R+U, R*U-R, and (-R)*U+R (canonicalized to R*(-U)+R). */
TEST_F(Fp32Pipe, AntiSymM5PreambleUniformGuards)
{
   for (unsigned form = 0; form < 7; ++form) {
      for (unsigned n : {2u, 6u}) {
         SCOPED_TRACE(form);
         SCOPED_TRACE(n);
         nir_builder nb = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "m5-preamble-guard");
         nir_def *idx = nir_imm_int(&nb, 0);
         nir_def *a = nir_load_shared(&nb, 1, 32, idx, .base = 0, .align_mul = 4);
         nir_def *c = nir_load_shared(&nb, 1, 32, idx, .base = 4, .align_mul = 4);
         nir_def *r = nir_load_shared(&nb, 1, 32, idx, .base = 8, .align_mul = 4);
         nir_def *p = nir_fadd(&nb, a, nir_fneg(&nb, c));
         nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), c);
         nir_store_shared(&nb, p, idx, .base = 32, .write_mask = 1, .align_mul = 4);
         for (unsigned i = 0; i < n; ++i) {
            nir_def *u = nir_load_preamble(&nb, 1, 32, .base = (int)(2 * i));
            nir_def *res = NULL;
            switch (form) {
            case 0:
               res = nir_fadd(&nb, q, u);
               break;
            case 1:
               res = nir_fadd(&nb, q, nir_fneg(&nb, u));
               break;
            case 2:
               res = nir_fsat(&nb, nir_fmul(&nb, q, u));
               break;
            case 3:
               res = nir_ffma(&nb, q, r, u);
               break;
            case 4:
               res = nir_ffma(&nb, q, u, nir_fneg(&nb, r));
               break;
            case 5:
               res = nir_ffma(&nb, q, u, q);
               break;
            case 6:
               res = nir_ffma(&nb, r, nir_fneg(&nb, u), q);
               break;
            }
            nir_store_shared(&nb, res, idx, .base = (int)(40 + 4 * i),
                             .write_mask = 1, .align_mul = 4);
         }
         EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, false));
         EXPECT_TRUE(agx_nir_fuse_sum_addend(nb.shader, true));
         nir_validate_shader(nb.shader, "m5-preamble-guard");
         ralloc_free(nb.shader);
      }
   }

   /* M5 U*R+U, R*U-R, and (-R)*U+R -> R*(-U)+R remain natively supported. */
   for (unsigned ok_form = 0; ok_form < 3; ++ok_form) {
      SCOPED_TRACE(ok_form);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "m5-preamble-ok");
      nir_def *idx = nir_imm_int(&nb, 0);
      nir_def *a = nir_load_shared(&nb, 1, 32, idx, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&nb, 1, 32, idx, .base = 4, .align_mul = 4);
      nir_def *r = nir_load_shared(&nb, 1, 32, idx, .base = 8, .align_mul = 4);
      nir_def *u0 = nir_load_preamble(&nb, 1, 32, .base = 0);
      nir_def *u1 = nir_load_preamble(&nb, 1, 32, .base = 2);
      nir_def *p = nir_fadd(&nb, a, nir_fneg(&nb, c));
      nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), c);
      nir_store_shared(&nb, p, idx, .base = 32, .write_mask = 1, .align_mul = 4);
      nir_def *res = NULL;
      if (ok_form == 0)
         res = nir_ffma(&nb, q, u0, u1);
      else if (ok_form == 1)
         res = nir_ffma(&nb, r, u0, q);
      else
         res = nir_ffma(&nb, q, u0, r);
      nir_store_shared(&nb, res, idx, .base = 36, .write_mask = 1, .align_mul = 4);
      EXPECT_TRUE(agx_nir_fuse_sum_addend(nb.shader, false));
      nir_validate_shader(nb.shader, "m5-preamble-ok");
      ralloc_free(nb.shader);
   }
}

/* AGX3B rejects .neg on HADD (which would legalize to HFMA + mov_imm 1.0h) and
 * on saturated HFMA; M5 still accepts unsaturated HADD with .neg. */
TEST_F(Fp32Pipe, AntiSymAgx3bHaddAndSatHfmaGuards)
{
   for (unsigned n : {1u, 2u, 6u}) {
      SCOPED_TRACE(n);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-hadd-guard");
      nir_def *idx = nir_imm_int(&nb, 0);
      nir_def *a = nir_load_shared(&nb, 1, 16, idx, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&nb, 1, 16, idx, .base = 4, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, a, nir_fneg(&nb, c));
      nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), c);
      nir_store_shared(&nb, p, idx, .base = 32, .write_mask = 1, .align_mul = 4);
      for (unsigned i = 0; i < n; ++i) {
         nir_def *y = nir_load_shared(&nb, 1, 16, idx, .base = (int)(8 + 4 * i),
                                      .align_mul = 4);
         nir_store_shared(&nb, nir_fadd(&nb, q, y), idx,
                          .base = (int)(40 + 4 * i), .write_mask = 1,
                          .align_mul = 4);
      }
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
      EXPECT_TRUE(agx_nir_fuse_sum_addend(nb.shader, false));
      nir_validate_shader(nb.shader, "agx3b-hadd-guard");
      ralloc_free(nb.shader);
   }

   /* Saturated 16-bit HFMA rejects .neg on AGX3B. */
   for (bool as_addend : {false, true}) {
      SCOPED_TRACE(as_addend);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-sat-hfma-guard");
      nir_def *idx = nir_imm_int(&nb, 0);
      nir_def *a = nir_load_shared(&nb, 1, 16, idx, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&nb, 1, 16, idx, .base = 4, .align_mul = 4);
      nir_def *y = nir_load_shared(&nb, 1, 16, idx, .base = 8, .align_mul = 4);
      nir_def *z = nir_load_shared(&nb, 1, 16, idx, .base = 12, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, a, nir_fneg(&nb, c));
      nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), c);
      nir_store_shared(&nb, p, idx, .base = 32, .write_mask = 1, .align_mul = 4);
      nir_def *fma = as_addend ? nir_ffma(&nb, y, z, q) : nir_ffma(&nb, q, y, z);
      nir_store_shared(&nb, nir_fsat(&nb, fma), idx, .base = 36,
                       .write_mask = 1, .align_mul = 4);
      EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
      EXPECT_TRUE(agx_nir_fuse_sum_addend(nb.shader, false));
      nir_validate_shader(nb.shader, "agx3b-sat-hfma-guard");
      ralloc_free(nb.shader);
   }
}

/* Negated FP16 chains with a constant addend and non-constant multiplicands
 * would materialize the constant in HFMA legalization; skip them, while still
 * fusing constant-weighted negated FP16 chains (sign flips in NIR). */
TEST_F(Fp32Pipe, Fp16NegatedChainWithConstSeedGuard)
{
   for (bool const_weight : {false, true}) {
      SCOPED_TRACE(const_weight);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp16-neg-imm-guard");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      auto h_in = [&](int slot) {
         return nir_load_shared(&nb, 1, 16, lid, .base = 4 * slot, .align_mul = 4);
      };
      nir_def *acc = NULL;
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *w = const_weight ? nir_imm_float16(&nb, 0.25f + 0.125f * i)
                                   : h_in(10 + i);
         acc = acc ? nir_ffma(&nb, h_in(i), w, acc) : nir_fmul(&nb, h_in(i), w);
      }
      nir_def *res = nir_fadd(&nb, nir_imm_float16(&nb, 1.0f), nir_fneg(&nb, acc));
      nir_store_shared(&nb, nir_f2f32(&nb, res), lid, .base = 128,
                       .write_mask = 1, .align_mul = 4);
      EXPECT_EQ(agx_nir_fuse_sum_addend(nb.shader, true), const_weight);
      nir_validate_shader(nb.shader, "fp16-neg-imm-guard");
      ralloc_free(nb.shader);
   }
}

/* Single-block loop: a back-edge phi reading a/c has phi->index < p->index,
 * so a/c are still live past q and must NOT be treated as killed at p. */
TEST_F(Fp32Pipe, SingleBlockLoopBackEdgePhiNotKilled)
{
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "loop-backedge-phi");
   nir_def *lid = nir_load_local_invocation_index(&nb);
   nir_variable *va = nir_local_variable_create(nb.impl, glsl_float_type(), "a");
   nir_variable *vc = nir_local_variable_create(nb.impl, glsl_float_type(), "c");
   nir_variable *vi = nir_local_variable_create(nb.impl, glsl_uint_type(), "i");
   nir_store_var(&nb, va,
                 nir_load_shared(&nb, 1, 32, lid, .base = 0, .align_mul = 4), 1);
   nir_store_var(&nb, vc,
                 nir_load_shared(&nb, 1, 32, lid, .base = 4, .align_mul = 4), 1);
   nir_store_var(&nb, vi, nir_imm_int(&nb, 0), 1);
   nir_def *init_t = nir_load_shared(&nb, 1, 32, lid, .base = 8, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&nb);
   nir_def *a = nir_load_var(&nb, va);
   nir_def *c = nir_load_var(&nb, vc);
   nir_def *i_val = nir_load_var(&nb, vi);
   nir_def *p = nir_fadd(&nb, a, c);
   nir_store_shared(&nb, p, lid, .base = 64, .write_mask = 1, .align_mul = 4);
   nir_def *t = init_t;
   for (unsigned k = 0; k < 24; ++k)
      t = nir_frsq(&nb, nir_fabs(&nb, t));
   nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), nir_fneg(&nb, c));
   nir_store_shared(&nb, nir_fmul(&nb, q, nir_imm_float(&nb, 0.5f)), lid,
                    .base = 68, .write_mask = 1, .align_mul = 4);
   nir_store_shared(&nb, t, lid, .base = 72, .write_mask = 1, .align_mul = 4);
   /* Swap a and c across the loop back-edge so both feed header phis. */
   nir_store_var(&nb, va, c, 1);
   nir_store_var(&nb, vc, a, 1);
   nir_def *next_i = nir_iadd_imm(&nb, i_val, 1);
   nir_store_var(&nb, vi, next_i, 1);
   nir_push_if(&nb, nir_uge_imm(&nb, next_i, 4));
   nir_jump(&nb, nir_jump_break);
   nir_pop_if(&nb, NULL);
   nir_pop_loop(&nb, loop);

   nir_lower_vars_to_ssa(nb.shader);
   nir_opt_copy_prop(nb.shader);
   nir_opt_dce(nb.shader);
   nir_validate_shader(nb.shader, "before loop-backedge");
   EXPECT_FALSE(agx_nir_fuse_sum_addend(nb.shader, true));
   nir_validate_shader(nb.shader, "after loop-backedge");
   ralloc_free(nb.shader);
}

/* Contrasting workload #1: distant anti-symmetric fadd whose base operands
 * remain live afterward must NOT extend p's live range across a high-pressure
 * region; when q kills a base operand, swapping it for p is zero-growth. */
TEST_F(Fp32Pipe, AdversarialLiveRangeGuard)
{
   for (bool kill_operand : {false, true}) {
      SCOPED_TRACE(kill_operand);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv-live-range");
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *a = nir_load_shared(&nb, 1, 32, lid, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&nb, 1, 32, lid, .base = 4, .align_mul = 4);
      nir_def *p = nir_fadd(&nb, a, c);
      nir_store_shared(&nb, p, lid, .base = 64, .write_mask = 1, .align_mul = 4);

      /* 24 unrelated instructions separating p's last use from q. */
      nir_def *t = nir_load_shared(&nb, 1, 32, lid, .base = 8, .align_mul = 4);
      for (unsigned i = 0; i < 24; ++i)
         t = nir_frsq(&nb, nir_fabs(&nb, t));

      nir_def *q = nir_fadd(&nb, nir_fneg(&nb, a), nir_fneg(&nb, c));
      nir_def *res = nir_fmul(&nb, q, nir_imm_float(&nb, 0.5f));
      nir_store_shared(&nb, res, lid, .base = 68, .write_mask = 1, .align_mul = 4);
      nir_store_shared(&nb, t, lid, .base = 72, .write_mask = 1, .align_mul = 4);
      if (!kill_operand) {
         nir_store_shared(&nb, a, lid, .base = 76, .write_mask = 1, .align_mul = 4);
         nir_store_shared(&nb, c, lid, .base = 80, .write_mask = 1, .align_mul = 4);
      }

      const bool changed = agx_nir_fuse_sum_addend(nb.shader, true);
      EXPECT_EQ(changed, kill_operand);
      nir_validate_shader(nb.shader, "adv-live-range");
      nir_opt_dce(nb.shader);
      EXPECT_EQ(count(nb.shader, nir_op_fadd), kill_operand ? 1u : 2u);
      ralloc_free(nb.shader);
   }
}

/* Contrasting workload #2: two interleaved 6-product chains (> MAX_MOVE_PRODUCTS)
 * where neither dominates the other's leaf must NOT move instructions. */
TEST_F(Fp32Pipe, AdversarialInterleavedLongChainsNoMove)
{
   auto h_in = [&]() {
      return nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                             .align_mul = 4);
   };
   nir_def *c0 = nir_fmul(&b, h_in(), h_in());
   nir_def *c1 = nir_fmul(&b, h_in(), h_in());
   for (unsigned i = 0; i < 5; ++i) {
      c0 = nir_ffma(&b, h_in(), h_in(), c0);
      c1 = nir_ffma(&b, h_in(), h_in(), c1);
   }
   output(nir_f2f32(&b, nir_fadd(&b, c0, c1)));
   check_fuse(false, 0);
}

/* Contrasting workload #3: 1 open chain + 2 seeded chains with variable seeds
 * must peel only 1 seeded chain so the second seed stays in place rather than
 * dangling in an outer fadd at root. */
TEST_F(Fp32Pipe, AdversarialUnconsumedSeedNotPeeled)
{
   nir_def *s1 = input();
   nir_def *s2 = input();
   nir_def *c0 = nir_ffma(&b, input(), input(), nir_fmul(&b, input(), input()));
   nir_def *c1 = nir_ffma(&b, input(), input(),
                          nir_ffma(&b, input(), input(), s1));
   nir_def *c2 = nir_ffma(&b, input(), input(),
                          nir_ffma(&b, input(), input(), s2));
   nir_def *root = nir_fadd(&b, nir_fadd(&b, c0, c1), c2);
   output(root);

   check_fuse(true, 1e-5f);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 1u);
   EXPECT_EQ(count(b.shader, nir_op_fmul), 0u);
   EXPECT_EQ(count(b.shader, nir_op_ffma), 6u);
   /* s2 must still be consumed by its ffma, not by the remaining root fadd. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fadd) {
            EXPECT_NE(alu->src[0].src.ssa, s2);
            EXPECT_NE(alu->src[1].src.ssa, s2);
         }
      }
   }
}

/* Contrasting workload #4: a long negated chain (> MAX_MOVE_PRODUCTS) over
 * non-constant operands (e.g. uniform-ALU dot16) must not negate all products
 * and widen encodings; a short negated dot4 or long constant-weighted chain
 * still fuses cleanly. */
TEST_F(Fp32Pipe, AdversarialLongNegatedUniformChainSkipped)
{
   nir_def *acc = NULL;
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)(2 * i));
      acc = acc ? nir_ffma(&b, input(), u, acc) : nir_fmul(&b, input(), u);
   }
   output(nir_fadd_imm(&b, nir_fneg(&b, acc), 1.0f));
   check_fuse(false, 0);
}

/* Contrasting workload #5: a long loop accumulation acc = acc + dot16(...)
 * must NOT seed the loop-carried phi into the 16-product chain (which would
 * turn a 1-fadd loop-carried dependency into 16 serial FMAs), whereas a short
 * dot4 loop accumulation still fuses. */
TEST_F(Fp32Pipe, AdversarialLoopLongAccumulationPhiNotSeeded)
{
   for (unsigned dot_len : {4u, 16u}) {
      SCOPED_TRACE(dot_len);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop-long-accum");
      nb.shader->info.internal = false;
      nb.shader->info.workgroup_size[0] = 16;
      nb.shader->info.workgroup_size[1] = 16;
      nb.shader->info.workgroup_size[2] = 1;
      nir_def *lid = nir_load_local_invocation_index(&nb);
      nir_def *base = nir_load_preamble(&nb, 1, 64, .base = 0);
      nir_variable *vacc =
         nir_local_variable_create(nb.impl, glsl_float_type(), "acc");
      nir_variable *vi =
         nir_local_variable_create(nb.impl, glsl_uint_type(), "i");
      nir_store_var(&nb, vacc, nir_imm_float(&nb, 0.0f), 1);
      nir_store_var(&nb, vi, nir_imm_int(&nb, 0), 1);

      nir_loop *loop = nir_push_loop(&nb);
      nir_def *acc = nir_load_var(&nb, vacc);
      nir_def *iv = nir_load_var(&nb, vi);
      nir_def *row_off = nir_u2u64(&nb, nir_ishl_imm(&nb, nir_iadd(&nb, lid, iv), 6));
      nir_def *addr = nir_iadd(&nb, base, row_off);
      nir_def *dot = NULL;
      for (unsigned k = 0; k < dot_len; ++k) {
         nir_def *x = nir_load_global(&nb, 1, 32, nir_iadd_imm(&nb, addr, 4 * k),
                                      .align_mul = 4);
         nir_def *w = nir_load_preamble(&nb, 1, 32, .base = (int)(4 + 2 * k));
         dot = dot ? nir_ffma(&nb, x, w, dot) : nir_fmul(&nb, x, w);
      }
      nir_store_var(&nb, vacc, nir_fadd(&nb, acc, dot), 1);
      nir_def *next_i = nir_iadd_imm(&nb, iv, 1);
      nir_store_var(&nb, vi, next_i, 1);
      nir_push_if(&nb, nir_uge_imm(&nb, next_i, 8));
      nir_jump(&nb, nir_jump_break);
      nir_pop_if(&nb, NULL);
      nir_pop_loop(&nb, loop);

      nir_store_global(&nb, nir_load_var(&nb, vacc), base, .write_mask = 1,
                       .align_mul = 4);
      nir_lower_vars_to_ssa(nb.shader);
      nir_opt_copy_prop(nb.shader);
      nir_opt_dce(nb.shader);

      nir_shader *copy = nir_shader_clone(NULL, nb.shader);
      EXPECT_EQ(agx_nir_fuse_sum_addend(copy, true), dot_len <= 4u);
      nir_validate_shader(copy, "loop-long-accum-agx3b");
      ralloc_free(copy);

      copy = nir_shader_clone(NULL, nb.shader);
      EXPECT_EQ(agx_nir_fuse_sum_addend(copy, false), dot_len <= 4u);
      nir_validate_shader(copy, "loop-long-accum-m5");
      ralloc_free(copy);

      /* Also verify full post-RA compilation across all 4 AGX3 chips. */
      for (enum agx_chip chip :
           {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
         SCOPED_TRACE(chip);
         nir_shader *s = nir_shader_clone(NULL, nb.shader);
         if (chip == AGX_CHIP_G17C || chip == AGX_CHIP_G18G)
            agx_preprocess_nir_m5_defer_idiv_chip(s, chip);
         else
            agx_preprocess_nir_native_defer_idiv(s, chip);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 40;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_LE(part.info.nr_gprs, 104u);
         free(part.binary);
         ralloc_free(s);
      }
      ralloc_free(nb.shader);
   }
}

/* End-to-end AGX3 post-RA compile checks across G16G, G17P (M4 Max), G17C (M5),
 * and G18G (M6): verify targeted FP16 CReLU conv and adversarial high-pressure
 * shader pack cleanly with zero spills and full 1024-thread occupancy. */
TEST_F(Fp32Pipe, EndToEndPostRaAndContrastingAllAgx3)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);

      /* A. Targeted FP16 4-tap CReLU multi-dot compute kernel. */
      {
         nir_builder c = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "e2e-fp16-crelu");
         c.shader->info.internal = false;
         c.shader->info.workgroup_size[0] = 16;
         c.shader->info.workgroup_size[1] = 16;
         c.shader->info.workgroup_size[2] = 1;
         nir_def *lid = nir_load_local_invocation_index(&c);
         nir_def *base = nir_load_preamble(&c, 1, 64, .base = 0);
         nir_def *off = nir_u2u64(&c, nir_ishl_imm(&c, lid, 4));
         nir_def *pos[8], *neg[8];
         for (unsigned t = 0; t < 2; ++t) {
            nir_def *v = nir_load_global(
               &c, 4, 16, nir_iadd_imm(&c, nir_iadd(&c, base, off), t * 8),
               .align_mul = 8);
            for (unsigned ch = 0; ch < 4; ++ch) {
               nir_def *x = nir_channel(&c, v, ch);
               nir_def *p = nir_fadd(&c, x, nir_imm_float16(&c, -0.5f));
               c.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
               pos[t * 4 + ch] = nir_fmax(&c, p, nir_imm_float16(&c, 0.0f));
               c.fp_math_ctrl = nir_fp_fast_math;
               nir_def *n = nir_fadd(&c, nir_imm_float16(&c, 0.5f),
                                     nir_fneg(&c, x));
               c.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
               neg[t * 4 + ch] = nir_fmax(&c, n, nir_imm_float16(&c, 0.0f));
               c.fp_math_ctrl = nir_fp_fast_math;
            }
         }
         nir_def *outs[4];
         for (unsigned o = 0; o < 4; ++o) {
            nir_def *sum = NULL;
            for (unsigned g = 0; g < 4; ++g) {
               nir_def **arr = g < 2 ? &pos[(g & 1) * 4] : &neg[(g & 1) * 4];
               nir_def *d = nir_fmul(
                  &c, arr[0], nir_imm_float16(&c, 0.125f + 0.03f * (o + g)));
               for (unsigned k = 1; k < 4; ++k) {
                  d = nir_ffma(
                     &c, arr[k],
                     nir_imm_float16(&c, -0.25f + 0.07f * (o * 4 + g + k)), d);
               }
               sum = sum ? nir_fadd(&c, sum, d) : d;
            }
            outs[o] = nir_f2f32(
               &c, nir_fadd(&c, sum, nir_imm_float16(&c, 0.1875f + 0.05f * o)));
         }
         nir_store_global(&c, nir_vec(&c, outs, 4), nir_iadd(&c, base, off),
                          .write_mask = 0xf, .align_mul = 16);

         if (chip == AGX_CHIP_G17C || chip == AGX_CHIP_G18G)
            agx_preprocess_nir_m5_defer_idiv_chip(c.shader, chip);
         else
            agx_preprocess_nir_native_defer_idiv(c.shader, chip);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 8;

         struct agx_shader_part part = {};
         nir_shader *opt = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(c.shader, &key, &part,
                                                       NULL, &opt));
         ASSERT_NE(opt, nullptr);
         /* Only the 8 unavoidable input (x - 0.5) fadds survive; all 8 CReLU
          * duplicates + 12 multi-dot sums + 4 biases are eliminated. */
         EXPECT_LE(count(opt, nir_op_fadd), 8u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_LE(part.info.nr_gprs, 104u);
         EXPECT_GT(part.info.binary_size, 0u);
         free(part.binary);
         ralloc_free(opt);
         ralloc_free(c.shader);
      }

      /* B. Adversarial high-pressure contrasting compute shader. */
      {
         nir_builder c = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "e2e-adv-high-pressure");
         c.shader->info.internal = false;
         c.shader->info.workgroup_size[0] = 16;
         c.shader->info.workgroup_size[1] = 16;
         c.shader->info.workgroup_size[2] = 1;
         nir_def *lid = nir_load_local_invocation_index(&c);
         nir_def *base = nir_load_preamble(&c, 1, 64, .base = 0);
         nir_def *off = nir_u2u64(&c, nir_ishl_imm(&c, lid, 4));
         nir_def *va = nir_load_global(&c, 4, 32, nir_iadd(&c, base, off),
                                       .align_mul = 16);
         nir_def *vb = nir_load_global(
            &c, 4, 32, nir_iadd_imm(&c, nir_iadd(&c, base, off), 16),
            .align_mul = 16);
         nir_def *a = nir_channel(&c, va, 0);
         nir_def *b0 = nir_channel(&c, vb, 0);
         nir_def *p = nir_fadd(&c, a, b0);
         nir_def *keep = nir_fmul(&c, p, nir_imm_float(&c, 0.25f));
         nir_def *acc = keep;
         for (unsigned i = 0; i < 24; ++i) {
            nir_def *lv = nir_load_global(
               &c, 1, 32, nir_iadd_imm(&c, nir_iadd(&c, base, off), 32 + i * 4),
               .align_mul = 4);
            acc = nir_ffma(&c, lv, nir_imm_float(&c, 0.5f + 0.01f * i), acc);
         }
         nir_def *q = nir_fadd(&c, nir_fneg(&c, a), nir_fneg(&c, b0));
         nir_def *res = nir_fadd(&c, nir_fadd(&c, acc, q), nir_fadd(&c, a, b0));
         nir_store_global(&c, res, nir_iadd(&c, base, off), .write_mask = 1,
                          .align_mul = 4);

         if (chip == AGX_CHIP_G17C || chip == AGX_CHIP_G18G)
            agx_preprocess_nir_m5_defer_idiv_chip(c.shader, chip);
         else
            agx_preprocess_nir_native_defer_idiv(c.shader, chip);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 8;

         struct agx_shader_part part = {};
         nir_shader *opt = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(c.shader, &key, &part,
                                                       NULL, &opt));
         ASSERT_NE(opt, nullptr);
         /* Distant anti-sym pair with live base operands must stay unfused. */
         EXPECT_GE(count(opt, nir_op_fadd), 2u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_LE(part.info.nr_gprs, 104u);
         EXPECT_GT(part.info.binary_size, 0u);
         free(part.binary);
         ralloc_free(opt);
         ralloc_free(c.shader);
      }
   }
}

/* Randomized FP16 multi-dot sum trees and CReLU pairs: verify NIR validity,
 * numerical equivalence, and idempotence across AGX3B and M5. */
TEST_F(RandomPrograms, Fp16SumTreesAndCrelu)
{
   const float weights[] = {-0.75f, -0.375f, -0.125f, 0.125f, 0.25f, 0.625f};
   for (bool agx3b : {false, true}) {
      SCOPED_TRACE(agx3b ? "AGX3B" : "M5");
      unsigned hits = 0;
      for (unsigned t = 0; t < nr_programs(600); ++t) {
         start(t + 7777);
         auto h_in = [&]() {
            return nir_load_shared(&b, 1, 16, id, .base = (int)(4 * nr_inputs++),
                                   .align_mul = 4);
         };
         std::vector<nir_def *> vals;
         for (unsigned i = 0; i < 6; ++i)
            vals.push_back(h_in());

         const unsigned n_chains = 2 + random(5);
         nir_def *sum = NULL;
         for (unsigned c = 0; c < n_chains; ++c) {
            const unsigned len = 1 + random(4);
            nir_def *acc = NULL;
            const bool seeded = random(4) == 0;
            if (seeded) {
               acc = random(2)
                        ? nir_imm_float16(&b, weights[random(ARRAY_SIZE(weights))])
                        : vals[random(vals.size())];
            }
            for (unsigned k = 0; k < len; ++k) {
               nir_def *x = vals[random(vals.size())];
               nir_def *w =
                  random(2)
                     ? nir_imm_float16(&b, weights[random(ARRAY_SIZE(weights))])
                     : vals[random(vals.size())];
               if (random(5) == 0)
                  x = nir_fneg(&b, x);
               acc = acc ? nir_ffma(&b, x, w, acc) : nir_fmul(&b, x, w);
            }
            if (random(4) == 0)
               acc = nir_fneg(&b, acc);
            sum = sum ? nir_fadd(&b, sum, acc) : acc;
         }

         if (random(2)) {
            float bias = weights[random(ARRAY_SIZE(weights))];
            nir_def *p = nir_fadd(&b, sum, nir_imm_float16(&b, bias));
            nir_def *q =
               nir_fadd(&b, nir_imm_float16(&b, -bias), nir_fneg(&b, sum));
            b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
            nir_def *mp = nir_fmax(&b, p, nir_imm_float16(&b, 0.0f));
            nir_def *mq = nir_fmax(&b, q, nir_imm_float16(&b, 0.0f));
            b.fp_math_ctrl = nir_fp_fast_math;
            output(nir_f2f32(
               &b, nir_ffma(&b, mq, nir_imm_float16(&b, 0.375f),
                            nir_fmul(&b, mp, nir_imm_float16(&b, -0.5f)))));
         } else {
            if (random(2))
               sum = nir_fadd(&b, sum, nir_imm_float16(&b, 0.25f));
            output(nir_f2f32(&b, sum));
         }

         nir_shader *before = nir_shader_clone(NULL, b.shader);
         nir_validate_shader(b.shader, "before");
         const bool changed = agx_nir_fuse_sum_addend(b.shader, agx3b);
         nir_validate_shader(b.shader, "after");
         if (changed) {
            hits++;
            nir_opt_constant_folding(b.shader);
            nir_opt_copy_prop(b.shader);
            nir_opt_dce(b.shader);
            for (float seed : {0.2f, 1.9f}) {
               std::vector<float> x = eval(before, seed, 0);
               std::vector<float> y = eval(b.shader, seed, 0);
               ASSERT_EQ(x.size(), y.size());
               for (unsigned i = 0; i < x.size(); ++i)
                  EXPECT_NEAR(x[i], y[i], 3e-2f) << "program " << t;
            }
            EXPECT_FALSE(agx_nir_fuse_sum_addend(b.shader, agx3b))
               << "not idempotent on program " << t;
         }
         ralloc_free(before);
      }
      EXPECT_GT(hits, 0u);
   }
}

} // namespace
