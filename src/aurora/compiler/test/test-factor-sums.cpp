/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <unordered_map>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
build_interleaved_smin_ffma(nir_builder *b, nir_def *by[4][4], nir_def *sc[4],
                            bool exact_math)
{
   b->fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
   nir_def *acc = nir_fmul(b, by[3][3], sc[3]);
   for (int lane = 3; lane >= 0; --lane) {
      for (int grp = 3; grp >= 0; --grp) {
         if (lane == 3 && grp == 3)
            continue;
         acc = nir_ffma(b, by[grp][lane], sc[grp], acc);
      }
   }
   return acc;
}

TEST(FactorSums, StrictFfmaCommonFactorReducesOpsInAluHeavyLoop)
{
   /* Positive: inside an ALU-heavy loop (>= 256 fast-math f32 fp ops), strict
    * common-factor extraction across ffma chains reduces multiply count. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ffma_strict_heavy");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *s = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_loop *loop = nir_push_loop(&b);
      {
         /* 32 independent 5-term chains = 32 * 10 = 320 fp ops (>= 256 gate). */
         for (unsigned g = 0; g < 32; ++g) {
            nir_def *a[5], *c[5];
            for (unsigned i = 0; i < 5; ++i) {
               a[i] = nir_load_global(
                  &b, 1, 32, nir_iadd_imm(&b, base, (g * 10 + i) * 4));
               c[i] = nir_load_global(
                  &b, 1, 32, nir_iadd_imm(&b, base, (g * 10 + 5 + i) * 4));
            }
            nir_def *acc = nir_fmul(&b, nir_fmul(&b, a[0], s), c[0]);
            for (unsigned i = 1; i < 5; ++i)
               acc = nir_ffma(&b, nir_fmul(&b, a[i], s), c[i], acc);
            nir_store_global(&b, acc, nir_iadd_imm(&b, base, 4096 + g * 4));
         }
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before strict ffma factor");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after strict ffma factor");
      nir_opt_dce(b.shader);

      /* Each of 32 chains had 6 fmuls + 4 ffmas; factoring pulls out `s`
       * leaving 6 fmuls (5 inner + 1 outer) and 0 ffmas per chain. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 32u * 6u);

      ralloc_free(b.shader);
   }

   /* Negative: a small loop (< 256 fp ops, e.g. memory-bound n=1 GEMV) leaves
    * existing ffma chains intact to preserve load-hoisting register headroom. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ffma_strict_small_skipped");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *s = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *a[4], *c[4];
         for (unsigned i = 0; i < 4; ++i) {
            a[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4));
            c[i] = nir_load_global(&b, 1, 32,
                                   nir_iadd_imm(&b, base, (4 + i) * 4));
         }
         nir_def *acc = nir_fmul(&b, nir_fmul(&b, a[0], s), c[0]);
         for (unsigned i = 1; i < 4; ++i)
            acc = nir_ffma(&b, nir_fmul(&b, a[i], s), c[i], acc);
         nir_store_global(&b, acc, base);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(FactorSums, CrossSumSharedFfmaInLoopFiresAboveThreshold)
{
   /* Q4_K n=8 / ALU-heavy shape: inside a loop (>= 256 fp ops), 8 columns x 2
    * rows = 16 interleaved 16-term ffma sums sharing 32 canonical 4-element
    * groups -> 96 CSE'd fadds (>= 36). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "q4k_n8_cross_sum");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *sc[2][4];
      for (unsigned row = 0; row < 2; ++row) {
         for (unsigned g = 0; g < 4; ++g) {
            sc[row][g] = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, base, (row * 4 + g) * 4));
         }
      }

      nir_def *dm_y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 512));
      nir_def *total = nir_imm_float(&b, 0.0f);
      for (unsigned col = 0; col < 8; ++col) {
         nir_def *by[4][4];
         for (unsigned g = 0; g < 4; ++g) {
            nir_def *v = nir_load_global(
               &b, 4, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + g) * 16));
            for (unsigned l = 0; l < 4; ++l)
               by[g][l] = nir_channel(&b, v, l);
         }
         for (unsigned row = 0; row < 2; ++row) {
            nir_def *smin = build_interleaved_smin_ffma(&b, by, sc[row], false);
            total = nir_ffma(&b, dm_y, smin, total);
         }
      }
      nir_store_global(&b, total, base);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before cross-sum factor");
   EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
   nir_validate_shader(b.shader, "after cross-sum factor");

   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after cse");

   /* 16 sums x 16 terms = 256 terms. After factoring + CSE:
    * 32 shared groups x 3 fadds (96) + 16 sums x 3 outer fadds (48) = 144 fadds,
    * 16 sums x 4 fmuls = 64 fmuls, and the 16 outer dm_y * smin + total ffmas
    * stay intact (vs 256 ffma + 16 fmul before -> 96 fewer ops). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 64u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), 144u);

   ralloc_free(b.shader);
}

TEST(FactorSums, CrossSumBelowThresholdOrOutsideLoopOrExactSkipped)
{
   /* Negative 1 (Q4_K n=2 shape): 2 columns x 2 rows = 24 saved fadds (< 36)
    * inside a loop must be left untouched to avoid stealing load-hoist regs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q4k_n2_below_threshold");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *sc[2][4];
         for (unsigned row = 0; row < 2; ++row)
            for (unsigned g = 0; g < 4; ++g)
               sc[row][g] = nir_load_global(
                  &b, 1, 32, nir_iadd_imm(&b, base, (row * 4 + g) * 4));

         nir_def *dm_y =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 512));
         nir_def *total = nir_imm_float(&b, 0.0f);
         for (unsigned col = 0; col < 2; ++col) {
            nir_def *by[4][4];
            for (unsigned g = 0; g < 4; ++g) {
               nir_def *v = nir_load_global(
                  &b, 4, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + g) * 16));
               for (unsigned l = 0; l < 4; ++l)
                  by[g][l] = nir_channel(&b, v, l);
            }
            for (unsigned row = 0; row < 2; ++row)
               total = nir_ffma(
                  &b, dm_y,
                  build_interleaved_smin_ffma(&b, by, sc[row], false), total);
         }
         nir_store_global(&b, total, base);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 2: same 48-saved-op pattern outside a loop must be untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "outside_loop_skipped");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_def *sc[2][4];
      for (unsigned row = 0; row < 2; ++row)
         for (unsigned g = 0; g < 4; ++g)
            sc[row][g] = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, base, (row * 4 + g) * 4));

      nir_def *dm_y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 512));
      nir_def *total = nir_imm_float(&b, 0.0f);
      for (unsigned col = 0; col < 4; ++col) {
         nir_def *by[4][4];
         for (unsigned g = 0; g < 4; ++g) {
            nir_def *v = nir_load_global(
               &b, 4, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + g) * 16));
            for (unsigned l = 0; l < 4; ++l)
               by[g][l] = nir_channel(&b, v, l);
         }
         for (unsigned row = 0; row < 2; ++row)
            total = nir_ffma(
               &b, dm_y, build_interleaved_smin_ffma(&b, by, sc[row], false),
               total);
      }
      nir_store_global(&b, total, base);

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 3: exact ffma chains must never be reassociated or factored. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "exact_ffma_skipped");
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *sc[2][4];
         for (unsigned row = 0; row < 2; ++row)
            for (unsigned g = 0; g < 4; ++g)
               sc[row][g] = nir_load_global(
                  &b, 1, 32, nir_iadd_imm(&b, base, (row * 4 + g) * 4));

         nir_def *dm_y =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 512));
         nir_def *total = nir_imm_float(&b, 0.0f);
         for (unsigned col = 0; col < 4; ++col) {
            nir_def *by[4][4];
            for (unsigned g = 0; g < 4; ++g) {
               nir_def *v = nir_load_global(
                  &b, 4, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + g) * 16));
               for (unsigned l = 0; l < 4; ++l)
                  by[g][l] = nir_channel(&b, v, l);
            }
            for (unsigned row = 0; row < 2; ++row) {
               b.fp_math_ctrl = nir_fp_fast_math;
               total = nir_ffma(
                  &b, dm_y,
                  build_interleaved_smin_ffma(&b, by, sc[row], true), total);
            }
         }
         nir_store_global(&b, total, base);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(FactorSums, SharedConstScaleMultiUseDotProducts)
{
   /* Positive 1 (MXFP4 n=8 shape): 8 shared weights w_i = v_i * 0.5f used
    * across 8 column ffma dot products, each scaled by a shared outer scale d
    * via ffma(dot, d, acc). Factoring replaces 8 w_i * 0.5 fmuls with a single
    * shared d * 0.5 fmul while preserving all 8 ffma chains in place. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mxfp4_const_scale_pos");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_def *d = nir_load_global(&b, 1, 32, base);
      nir_def *w[8];
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *v =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, (i + 1) * 4));
         w[i] = nir_fmul_imm(&b, v, 0.5f);
      }

      for (unsigned col = 0; col < 8; ++col) {
         nir_def *x0 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, base, 64 + col * 32));
         nir_def *x1 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, base, 80 + col * 32));
         nir_def *acc_in = nir_load_global(
            &b, 1, 32, nir_iadd_imm(&b, base, 512 + col * 4));

         nir_def *dot = nir_fmul(&b, nir_channel(&b, x0, 0), w[0]);
         for (unsigned i = 1; i < 4; ++i)
            dot = nir_ffma(&b, nir_channel(&b, x0, i), w[i], dot);
         for (unsigned i = 0; i < 4; ++i)
            dot = nir_ffma(&b, nir_channel(&b, x1, i), w[4 + i], dot);

         nir_def *acc = nir_ffma(&b, dot, d, acc_in);
         nir_store_global(&b, acc, nir_iadd_imm(&b, base, 1024 + col * 4));
      }

      /* Before: 8 weight fmuls + 8 col first-term fmuls = 16 fmuls;
       * 8 * 7 dot ffmas + 8 outer ffmas = 64 ffmas. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 16u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 64u);

      nir_validate_shader(b.shader, "before shared const scale");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after shared const scale");
      nir_opt_dce(b.shader);

      /* After: 1 shared d * 0.5 fmul + 8 col first-term fmuls = 9 fmuls
       * (-7 fmuls), all 64 ffmas preserved intact. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 9u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 64u);
      ralloc_free(b.shader);
   }

   /* Positive 2: vector-swizzled unscaled source (v.y, v.z) and vector-swizzled
    * outer scale (dvec.w) with pre-FMA fadd(fmul, fmul) sums. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_swizzle_pos");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      nir_def *dvec = nir_load_global(&b, 4, 32, base);
      nir_def *vvec = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, base, 16));
      nir_def *xvec = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, base, 32));

      nir_def *w0 = nir_fmul_imm(&b, nir_channel(&b, vvec, 1), 0.25f);
      nir_def *w1 = nir_fmul_imm(&b, nir_channel(&b, vvec, 2), 0.25f);
      nir_def *w2 = nir_fmul_imm(&b, nir_channel(&b, vvec, 3), 0.25f);

      nir_def *sum = nir_fadd(
         &b, nir_fadd(&b, nir_fmul(&b, nir_channel(&b, xvec, 0), w0),
                      nir_fmul(&b, nir_channel(&b, xvec, 1), w1)),
         nir_fmul(&b, nir_channel(&b, xvec, 2), w2));
      nir_def *out = nir_fmul(&b, sum, nir_channel(&b, dvec, 3));
      nir_store_global(&b, out, nir_iadd_imm(&b, base, 64));

      nir_validate_shader(b.shader, "before swizzle const scale");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after swizzle const scale");
      nir_opt_dce(b.shader);

      /* 3 weight fmuls -> 1 scale fmul (-2 fmuls): 3 inner + 1 outer + 1 scale. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 5u);
      ralloc_free(b.shader);
   }
}

TEST(FactorSums, SharedConstScaleNegativeGuards)
{
   /* Negative 1: exact math on weight multiply or outer multiply must skip. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_exact_neg");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *d = nir_load_global(&b, 1, 32, base);
      nir_def *v0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *v1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));

      b.fp_math_ctrl = mode == 0 ? nir_fp_exact : nir_fp_fast_math;
      nir_def *w0 = nir_fmul_imm(&b, v0, 0.5f);
      nir_def *w1 = nir_fmul_imm(&b, v1, 0.5f);

      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *dot = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));

      b.fp_math_ctrl = mode == 1 ? nir_fp_exact : nir_fp_fast_math;
      nir_def *out = nir_ffma(&b, dot, d, nir_imm_float(&b, 1.0f));
      nir_store_global(&b, out, nir_iadd_imm(&b, base, 32));

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 2: killed_muls <= added_muls (2 weights across 2 distinct scales)
    * must not rewrite because net fmul count does not decrease. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_no_savings_neg");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *d0 = nir_load_global(&b, 1, 32, base);
      nir_def *d1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *w0 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8)), 0.5f);
      nir_def *w1 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12)), 0.5f);
      nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
      nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
      nir_def *y0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
      nir_def *y1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));

      nir_def *dot0 = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
      nir_def *dot1 = nir_ffma(&b, y1, w1, nir_fmul(&b, y0, w0));
      nir_store_global(&b, nir_fmul(&b, dot0, d0), nir_iadd_imm(&b, base, 32));
      nir_store_global(&b, nir_fmul(&b, dot1, d1), nir_iadd_imm(&b, base, 36));

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 3: external use of w0 keeps w0 alive (only 1 killed <= 1 added). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_ext_use_neg");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *d = nir_load_global(&b, 1, 32, base);
      nir_def *w0 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 0.5f);
      nir_def *w1 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8)), 0.5f);
      nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));

      nir_def *dot = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
      nir_store_global(&b, nir_fmul(&b, dot, d), nir_iadd_imm(&b, base, 32));
      nir_store_global(&b, w0, nir_iadd_imm(&b, base, 36));

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 4: fp16 dot products must be left untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_fp16_neg");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *d = nir_load_global(&b, 1, 16, base);
      nir_def *w0 = nir_fmul_imm(
         &b, nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 2)), 0.5);
      nir_def *w1 = nir_fmul_imm(
         &b, nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 4)), 0.5);
      nir_def *x0 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 6));
      nir_def *x1 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 8));

      nir_def *dot = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
      nir_store_global(&b, nir_fmul(&b, dot, d), nir_iadd_imm(&b, base, 16));

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 5: mixed constants (0.5f vs 0.25f) in the same sum must skip. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_mixed_neg");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *d = nir_load_global(&b, 1, 32, base);
      nir_def *w0 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 0.5f);
      nir_def *w1 =
         nir_fmul_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8)), 0.25f);
      nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));

      nir_def *dot = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
      nir_store_global(&b, nir_fmul(&b, dot, d), nir_iadd_imm(&b, base, 32));

      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 6: nested outer multiply whose scale is itself a different
    * constant-scaled weight used inside an outer dot product (cross-cbits
    * outer/prod overlap) must never overwrite the first group's rewritten
    * scale. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_nested_cbits_guard");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *v0 = nir_load_global(&b, 1, 32, base);
      nir_def *v1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *v2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *v3 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
      nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
      nir_def *x2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
      nir_def *d2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));

      nir_def *w0 = nir_fmul_imm(&b, v0, 0.5f);
      nir_def *w1 = nir_fmul_imm(&b, v1, 0.5f);
      nir_def *q0 = nir_fmul_imm(&b, v2, 0.25f);
      nir_def *q1 = nir_fmul_imm(&b, v3, 0.25f);

      nir_def *dot1 = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
      /* outer1 uses q0 as its scale and is also a term of dot2. */
      nir_def *outer1 = nir_fmul(&b, dot1, q0);
      nir_def *dot2 = nir_ffma(&b, x2, q1, outer1);
      nir_def *outer2 = nir_fmul(&b, dot2, d2);
      nir_store_global(&b, outer2, nir_iadd_imm(&b, base, 32));

      nir_validate_shader(b.shader, "before nested cbits");
      agx_nir_opt_factor_sums(b.shader);
      nir_validate_shader(b.shader, "after nested cbits");
      nir_opt_dce(b.shader);

      /* Group 0.5 rewrites outer1's scale to q0 * 0.5; Group 0.25 must see the
       * rewritten source and skip, preserving the 0.5 factor on outer1. */
      bool found_half = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op != nir_op_fmul)
                  continue;
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_src_is_const(alu->src[s].src) &&
                      nir_src_as_float(alu->src[s].src) == 0.5)
                     found_half = true;
               }
            }
         }
      }
      EXPECT_TRUE(found_half);
      ralloc_free(b.shader);
   }
}

/* Simple SSA float evaluator for straight-line / single-branch NIR test
 * shaders whose float inputs are `load_global(base + byte_offset)` and whose
 * float outputs are `store_global(val, base + byte_offset)`. */
static std::unordered_map<uint64_t, float>
eval_f32_stores(nir_shader *shader,
                const std::unordered_map<uint64_t, float> &inputs)
{
   std::unordered_map<const nir_def *, std::array<float, 4>> fvals;
   std::unordered_map<const nir_def *, uint64_t> uvals;
   std::unordered_map<uint64_t, float> stores;

   auto get_f = [&](const nir_alu_src &src, unsigned comp) -> float {
      auto it = fvals.find(src.src.ssa);
      EXPECT_NE(it, fvals.end());
      return it != fvals.end() ? it->second[src.swizzle[comp]] : 0.0f;
   };

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               std::array<float, 4> fv = {};
               for (unsigned c = 0; c < lc->def.num_components && c < 4; ++c) {
                  if (lc->def.bit_size == 32)
                     fv[c] = lc->value[c].f32;
               }
               fvals[&lc->def] = fv;
               if (lc->def.num_components == 1) {
                  uvals[&lc->def] = lc->def.bit_size == 64 ? lc->value[0].u64
                                                           : lc->value[0].u32;
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
               if (intrin->intrinsic == nir_intrinsic_load_local_invocation_id) {
                  uvals[&intrin->def] = 0;
               } else if (intrin->intrinsic == nir_intrinsic_load_global) {
                  uint64_t addr = uvals[intrin->src[0].ssa];
                  std::array<float, 4> fv = {};
                  for (unsigned c = 0; c < intrin->def.num_components && c < 4;
                       ++c) {
                     auto it = inputs.find(addr + c * 4);
                     EXPECT_NE(it, inputs.end());
                     fv[c] = it != inputs.end() ? it->second : 0.0f;
                  }
                  fvals[&intrin->def] = fv;
               } else if (intrin->intrinsic == nir_intrinsic_store_global) {
                  uint64_t addr = uvals[intrin->src[1].ssa];
                  auto it = fvals.find(intrin->src[0].ssa);
                  EXPECT_NE(it, fvals.end());
                  stores[addr] = it != fvals.end() ? it->second[0] : 0.0f;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_u2u64) {
                  uvals[&alu->def] = uvals[alu->src[0].src.ssa];
               } else if (alu->op == nir_op_iadd) {
                  uvals[&alu->def] = uvals[alu->src[0].src.ssa] +
                                     uvals[alu->src[1].src.ssa];
               } else if (alu->op == nir_op_ieq) {
                  uvals[&alu->def] = uvals[alu->src[0].src.ssa] ==
                                     uvals[alu->src[1].src.ssa];
               } else if (alu->op == nir_op_mov) {
                  auto uit = uvals.find(alu->src[0].src.ssa);
                  if (uit != uvals.end())
                     uvals[&alu->def] = uit->second;
                  auto fit = fvals.find(alu->src[0].src.ssa);
                  if (fit != fvals.end()) {
                     std::array<float, 4> fv = {};
                     for (unsigned c = 0; c < alu->def.num_components && c < 4;
                          ++c)
                        fv[c] = fit->second[alu->src[0].swizzle[c]];
                     fvals[&alu->def] = fv;
                  }
               } else if (alu->op == nir_op_fadd) {
                  fvals[&alu->def] = {get_f(alu->src[0], 0) +
                                      get_f(alu->src[1], 0)};
               } else if (alu->op == nir_op_fmul) {
                  fvals[&alu->def] = {get_f(alu->src[0], 0) *
                                      get_f(alu->src[1], 0)};
               } else if (alu->op == nir_op_ffma) {
                  fvals[&alu->def] = {get_f(alu->src[0], 0) *
                                         get_f(alu->src[1], 0) +
                                      get_f(alu->src[2], 0)};
               } else if (alu->op == nir_op_fneg) {
                  fvals[&alu->def] = {-get_f(alu->src[0], 0)};
               } else {
                  ADD_FAILURE() << "Unexpected ALU op in evaluator: "
                                << nir_op_infos[alu->op].name;
               }
            }
         }
      }
   }

   return stores;
}

TEST(FactorSums, SharedConstScaleOutOfOrderOuterDominance)
{
   /* Regression test for SSA dominance when two roots in the same cbits group
    * appear in block order `root1 < root2 < outer2 < outer1` and share a
    * constant scale or a scale defined in a dominating block. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_outer_dominance");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);

      /* mode 0: constant scale; mode 1: scalar scale from dominating block;
       * mode 2: vector-swizzled scale (dvec.w) from dominating block. */
      nir_def *dom_scale = NULL;
      if (mode == 1)
         dom_scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 0));
      else if (mode == 2)
         dom_scale = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, base, 0));

      nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      {
         nir_def *v0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
         nir_def *v1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
         nir_def *x0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
         nir_def *x1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));
         nir_def *y0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 32));
         nir_def *y1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 36));
         nir_def *acc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 40));
         nir_def *acc2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 44));

         nir_def *w0 = nir_fmul_imm(&b, v0, 0.5f);
         nir_def *w1 = nir_fmul_imm(&b, v1, 0.5f);

         /* root1 < root2 < outer2 < outer1 */
         nir_def *root1 = nir_ffma(&b, x1, w1, nir_fmul(&b, x0, w0));
         nir_def *root2 = nir_ffma(&b, y1, w1, nir_fmul(&b, y0, w0));

         nir_def *scale2 = mode == 0   ? nir_imm_float(&b, 3.0f)
                           : mode == 1 ? dom_scale
                                       : nir_channel(&b, dom_scale, 3);
         nir_def *scale1 = mode == 0   ? nir_imm_float(&b, 3.0f)
                           : mode == 1 ? dom_scale
                                       : nir_channel(&b, dom_scale, 3);

         nir_def *outer2 = nir_ffma(&b, root2, scale2, acc2);
         nir_def *outer1 = nir_ffma(&b, root1, scale1, acc1);

         nir_store_global(&b, outer2, nir_iadd_imm(&b, base, 64));
         nir_store_global(&b, outer1, nir_iadd_imm(&b, base, 68));
      }
      nir_pop_if(&b, nif);

      const std::unordered_map<uint64_t, float> inputs = {
         {0, 3.0f},  {4, 5.0f},  {8, 7.0f},  {12, 3.0f}, {16, 2.0f},
         {20, 4.0f}, {24, 6.0f}, {28, 8.0f}, {32, 10.0f}, {36, 12.0f},
         {40, 1.0f}, {44, 2.0f},
      };
      auto before = eval_f32_stores(b.shader, inputs);

      nir_validate_shader(b.shader, "before outer dominance");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after outer dominance");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after outer dominance dce");

      auto after = eval_f32_stores(b.shader, inputs);
      EXPECT_FLOAT_EQ(after[64], before[64]);
      EXPECT_FLOAT_EQ(after[68], before[68]);

      /* mode 0 folds scale*0.5 to constant (2 inner fmuls left); modes 1 & 2
       * emit 1 shared scale*0.5 fmul at nir_after_phis(block) (3 fmuls left). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), mode == 0 ? 2u : 3u);
      ralloc_free(b.shader);
   }
}

TEST(FactorSums, SharedConstScaleNestedDifferentCbits)
{
   /* Regression test for stale cached w_mul factor across cbits groups:
    * u=1, v=2, a=3, b=4, other=5, x=6, y=7, s=8:
    *   A  = (u*2)*a + (v*2)*b          = 22
    *   w0 = A * 3                      = 66
    *   w1 = other * 3                  = 15
    *   B  = (w0*x + w1*y) * s          = (396 + 105) * 8 = 4008
    * Mutating A rewrites w0 to A_unscaled * 6; B must not apply a stale cached
    * factor=3 group that drops w0 and produces 2424. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_nested_stale_wmul");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *u = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 0));
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *a = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *bv = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *other = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
      nir_def *s = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));

      nir_def *u2 = nir_fmul_imm(&b, u, 2.0f);
      nir_def *v2 = nir_fmul_imm(&b, v, 2.0f);
      nir_def *A = nir_fadd(&b, nir_fmul(&b, u2, a), nir_fmul(&b, v2, bv));
      nir_def *w0 = nir_fmul_imm(&b, A, 3.0f);
      nir_def *w1 = nir_fmul_imm(&b, other, 3.0f);
      nir_def *B =
         nir_fmul(&b, nir_fadd(&b, nir_fmul(&b, w0, x), nir_fmul(&b, w1, y)),
                  s);
      nir_store_global(&b, B, nir_iadd_imm(&b, base, 32));

      const std::unordered_map<uint64_t, float> inputs = {
         {0, 1.0f},  {4, 2.0f},  {8, 3.0f},  {12, 4.0f},
         {16, 5.0f}, {20, 6.0f}, {24, 7.0f}, {28, 8.0f},
      };
      auto before = eval_f32_stores(b.shader, inputs);
      ASSERT_FLOAT_EQ(before[32], 4008.0f);

      nir_validate_shader(b.shader, "before nested diff cbits");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after nested diff cbits");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after nested diff cbits dce");

      auto after = eval_f32_stores(b.shader, inputs);
      EXPECT_FLOAT_EQ(after[32], 4008.0f);
      ralloc_free(b.shader);
   }

   /* Companion: when w1 already uses 6.0f, recomputing after mutating A
    * (w0 = A_unscaled * 6.0f) cleanly factors both A (*2) and B (*6). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_nested_chain_6");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *u = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 0));
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *a = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *bv = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *other = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
      nir_def *s = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));

      nir_def *u2 = nir_fmul_imm(&b, u, 2.0f);
      nir_def *v2 = nir_fmul_imm(&b, v, 2.0f);
      nir_def *A = nir_fadd(&b, nir_fmul(&b, u2, a), nir_fmul(&b, v2, bv));
      nir_def *w0 = nir_fmul_imm(&b, A, 3.0f);
      nir_def *w1 = nir_fmul_imm(&b, other, 6.0f);
      nir_def *B =
         nir_fmul(&b, nir_fadd(&b, nir_fmul(&b, w0, x), nir_fmul(&b, w1, y)),
                  s);
      nir_store_global(&b, B, nir_iadd_imm(&b, base, 32));

      const std::unordered_map<uint64_t, float> inputs = {
         {0, 1.0f},  {4, 2.0f},  {8, 3.0f},  {12, 4.0f},
         {16, 5.0f}, {20, 6.0f}, {24, 7.0f}, {28, 8.0f},
      };
      auto before = eval_f32_stores(b.shader, inputs);
      ASSERT_FLOAT_EQ(before[32], 4848.0f);

      nir_validate_shader(b.shader, "before nested chain 6");
      EXPECT_TRUE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after nested chain 6");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after nested chain 6 dce");

      auto after = eval_f32_stores(b.shader, inputs);
      EXPECT_FLOAT_EQ(after[32], 4848.0f);
      /* 4 weight fmuls (u2, v2, w0, w1) eliminated -> 1 outer scale*6 fmul
       * added: 2 (A) + 2 (B dot) + 1 (s*6) + 1 (B outer) = 6 fmuls total. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 6u);
      ralloc_free(b.shader);
   }

   /* Same-cbits nested conflict (A uses 2, w0 = A * 2, w1 = other * 2) must
    * preserve exact numerical value without corrupting w0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cscale_nested_same_cbits");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *u = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 0));
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *a = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *bv = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 12));
      nir_def *other = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 20));
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 24));
      nir_def *s = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 28));

      nir_def *u2 = nir_fmul_imm(&b, u, 2.0f);
      nir_def *v2 = nir_fmul_imm(&b, v, 2.0f);
      nir_def *A = nir_fadd(&b, nir_fmul(&b, u2, a), nir_fmul(&b, v2, bv));
      nir_def *w0 = nir_fmul_imm(&b, A, 2.0f);
      nir_def *w1 = nir_fmul_imm(&b, other, 2.0f);
      nir_def *B =
         nir_fmul(&b, nir_fadd(&b, nir_fmul(&b, w0, x), nir_fmul(&b, w1, y)),
                  s);
      nir_store_global(&b, B, nir_iadd_imm(&b, base, 32));

      const std::unordered_map<uint64_t, float> inputs = {
         {0, 1.0f},  {4, 2.0f},  {8, 3.0f},  {12, 4.0f},
         {16, 5.0f}, {20, 6.0f}, {24, 7.0f}, {28, 8.0f},
      };
      auto before = eval_f32_stores(b.shader, inputs);
      ASSERT_FLOAT_EQ(before[32], 2672.0f);

      nir_validate_shader(b.shader, "before nested same cbits");
      EXPECT_FALSE(agx_nir_opt_factor_sums(b.shader));
      nir_validate_shader(b.shader, "after nested same cbits");

      auto after = eval_f32_stores(b.shader, inputs);
      EXPECT_FLOAT_EQ(after[32], 2672.0f);
      ralloc_free(b.shader);
   }
}

} // namespace
