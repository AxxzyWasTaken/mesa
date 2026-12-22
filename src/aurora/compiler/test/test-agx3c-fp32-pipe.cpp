/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <cmath>
#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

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
               nir_def_rewrite_uses(&intr->def, nir_imm_float(&c, x));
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
   check(agx_nir_fuse_sum_addend, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_ffma), 3u);
   EXPECT_EQ(fp32(b.shader), 3u);
   EXPECT_FALSE(agx_nir_fuse_sum_addend(b.shader));
}

TEST_F(Fp32Pipe, SumOfDots)
{
   nir_def *v[12];
   for (auto &x : v)
      x = input();
   output(nir_fadd(&b, dot3(v, v + 3), nir_fneg(&b, dot3(v + 6, v + 9))));
   check(agx_nir_fuse_sum_addend, true, 1e-6);
   EXPECT_EQ(fp32(b.shader), 6u);
}

TEST_F(Fp32Pipe, LateAddend)
{
   nir_def *v[6];
   for (auto &x : v)
      x = input();
   nir_def *dot = dot3(v, v + 3);
   output(nir_fadd(&b, dot, nir_fsqrt(&b, nir_fabs(&b, input()))));
   check(agx_nir_fuse_sum_addend, true, 1e-6);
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
   check(agx_nir_fuse_sum_addend, false, 0);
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

TEST_F(Fp32Pipe, PixelCenter)
{
   nir_def *x = nir_u2f32(&b, id);
   nir_def *scale = input();
   output(nir_fadd_imm(&b, nir_fmul(&b, nir_fadd_imm(&b, x, 0.5), scale), -1.0));
   check(agx_nir_fold_pixel_center, true, 1e-6);
   EXPECT_EQ(count(b.shader, nir_op_fadd), 2u);
   EXPECT_FALSE(agx_nir_fold_pixel_center(b.shader));
}

} // namespace
