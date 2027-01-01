/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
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

} // namespace
