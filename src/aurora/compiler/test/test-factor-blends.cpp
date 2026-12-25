/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <gtest/gtest.h>
#include <unordered_map>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static unsigned
count_f32_math_ops(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_fadd || op == nir_op_fsub || op == nir_op_fmul ||
                op == nir_op_ffma)
               n++;
         }
      }
   }
   return n;
}

/* Simple scalar f32 evaluator for straight-line / taken-branch NIR graphs
 * rooted at load_push_constant inputs (keyed by constant byte offset). */
static std::unordered_map<unsigned, float>
eval_nir_stores(nir_shader *shader,
                const std::unordered_map<unsigned, float> &inputs)
{
   std::unordered_map<const nir_def *, float> vals;
   std::unordered_map<unsigned, float> outputs;

   auto get_src = [&](const nir_src &src, unsigned swiz) -> float {
      (void)swiz;
      return vals.at(src.ssa);
   };

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               vals[&lc->def] = lc->value[0].f32;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_push_constant) {
                  unsigned off = nir_src_as_uint(intr->src[0]);
                  vals[&intr->def] = inputs.at(off);
               } else if (intr->intrinsic == nir_intrinsic_store_global) {
                  unsigned off = (unsigned)nir_src_as_uint(intr->src[1]);
                  outputs[off] = vals.at(intr->src[0].ssa);
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               float r = 0.0f;
               switch (alu->op) {
               case nir_op_fneg:
                  r = -get_src(alu->src[0].src, alu->src[0].swizzle[0]);
                  break;
               case nir_op_fadd:
                  r = get_src(alu->src[0].src, alu->src[0].swizzle[0]) +
                      get_src(alu->src[1].src, alu->src[1].swizzle[0]);
                  break;
               case nir_op_fsub:
                  r = get_src(alu->src[0].src, alu->src[0].swizzle[0]) -
                      get_src(alu->src[1].src, alu->src[1].swizzle[0]);
                  break;
               case nir_op_fmul:
                  r = get_src(alu->src[0].src, alu->src[0].swizzle[0]) *
                      get_src(alu->src[1].src, alu->src[1].swizzle[0]);
                  break;
               case nir_op_ffma:
                  r = std::fma(
                     get_src(alu->src[0].src, alu->src[0].swizzle[0]),
                     get_src(alu->src[1].src, alu->src[1].swizzle[0]),
                     get_src(alu->src[2].src, alu->src[2].swizzle[0]));
                  break;
               default:
                  ADD_FAILURE() << "Unexpected op in evaluator: "
                                << nir_op_infos[alu->op].name;
                  break;
               }
               vals[&alu->def] = r;
            }
         }
      }
   }

   return outputs;
}

static nir_def *
load_f32_arg(nir_builder *b, unsigned idx)
{
   return nir_load_push_constant(b, 1, 32, nir_imm_int(b, idx * 4), .range = 4);
}

/* Build terrain-style nested layer blend in VK (reassociated FMA) form:
 *   v0 = fma(1 - a0, w0, t0 * fma(-(1 - a0), w0, w0))
 *   v1_diff = fma(1 - a1, w1, -w1)
 *   mid = fma(t1, v1_diff, w1 - v0)
 *   out = fma(t2, mid, v0)
 */
static nir_def *
emit_vk_terrain_pair(nir_builder *b, nir_def *b0, nir_def *b1,
                     nir_def *one_minus_a0, nir_def *neg_one_minus_a0,
                     nir_def *t0, nir_def *one_minus_a1, nir_def *t1,
                     nir_def *t2, nir_def *inv255)
{
   nir_def *w0 = nir_fmul(b, b0, inv255);
   nir_def *d0 = nir_ffma(b, neg_one_minus_a0, w0, w0);
   nir_def *v0 = nir_ffma(b, one_minus_a0, w0, nir_fmul(b, t0, d0));

   nir_def *w1 = nir_fmul(b, b1, inv255);
   nir_def *d1 = nir_ffma(b, one_minus_a1, w1, nir_fneg(b, w1));
   nir_def *mid = nir_ffma(b, t1, d1, nir_fadd(b, w1, nir_fneg(b, v0)));
   return nir_ffma(b, t2, mid, v0);
}

/* Build terrain-style nested layer blend in D3D12 form:
 *   p0 = w0 * (1 - a0)
 *   v0 = fma(w0 - p0, t0, p0)
 *   d1 = fma(w1, 1 - a1, -w1)
 *   mid = fma(d1, t1, w1 - v0)
 *   out = fma(mid, t2, v0)
 */
static nir_def *
emit_d3d12_terrain_pair(nir_builder *b, nir_def *b0, nir_def *b1,
                        nir_def *one_minus_a0, nir_def *t0,
                        nir_def *one_minus_a1, nir_def *t1, nir_def *t2,
                        nir_def *inv255)
{
   nir_def *w0 = nir_fmul(b, b0, inv255);
   nir_def *p0 = nir_fmul(b, w0, one_minus_a0);
   nir_def *v0 = nir_ffma(b, nir_fadd(b, w0, nir_fneg(b, p0)), t0, p0);

   nir_def *w1 = nir_fmul(b, b1, inv255);
   nir_def *d1 = nir_ffma(b, w1, one_minus_a1, nir_fneg(b, w1));
   nir_def *mid = nir_ffma(b, d1, t1, nir_fadd(b, w1, nir_fneg(b, v0)));
   return nir_ffma(b, mid, t2, v0);
}

TEST(FactorBlends, SelfLinearOneMinusCancel)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "self-linear-cancel");

   nir_def *w = load_f32_arg(&b, 0);
   nir_def *a = load_f32_arg(&b, 1);
   nir_def *one_minus_a = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a));
   nir_def *res = nir_ffma(&b, w, one_minus_a, nir_fneg(&b, w));
   nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 4);

   const std::unordered_map<unsigned, float> in = {{0, 0.75f}, {4, 0.35f}};
   auto ref = eval_nir_stores(b.shader, in);

   EXPECT_EQ(count_f32_math_ops(b.shader), 2u);
   EXPECT_TRUE(agx_nir_opt_factor_blends(b.shader));
   nir_opt_dce(b.shader);

   /* w * (1 - a) - w -> w * (-a), killing 1 - a as well. */
   EXPECT_EQ(count_f32_math_ops(b.shader), 1u);

   auto got = eval_nir_stores(b.shader, in);
   EXPECT_NEAR(got[0], ref[0], 1e-6f);

   nir_validate_shader(b.shader, "self-linear-cancel");
   ralloc_free(b.shader);
}

TEST(FactorBlends, TerrainMultiChannelVKAndD3D12)
{
   for (unsigned variant = 0; variant < 2; ++variant) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         variant == 0 ? "terrain-vk" : "terrain-d3d12");

      nir_def *a0 = load_f32_arg(&b, 0);
      nir_def *a1 = load_f32_arg(&b, 1);
      nir_def *t0 = load_f32_arg(&b, 2);
      nir_def *t1 = load_f32_arg(&b, 3);
      nir_def *t2 = load_f32_arg(&b, 4);
      nir_def *inv255 = nir_imm_float(&b, 1.0f / 255.0f);

      nir_def *one_minus_a0 =
         nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a0));
      nir_def *neg_one_minus_a0 = nir_fneg(&b, one_minus_a0);
      nir_def *one_minus_a1 =
         nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a1));

      /* 5 channels sharing the same layer blend parameters. */
      for (unsigned ch = 0; ch < 5; ++ch) {
         nir_def *b0 = load_f32_arg(&b, 5 + ch * 2);
         nir_def *b1 = load_f32_arg(&b, 6 + ch * 2);
         nir_def *out =
            variant == 0
               ? emit_vk_terrain_pair(&b, b0, b1, one_minus_a0,
                                      neg_one_minus_a0, t0, one_minus_a1, t1,
                                      t2, inv255)
               : emit_d3d12_terrain_pair(&b, b0, b1, one_minus_a0, t0,
                                         one_minus_a1, t1, t2, inv255);
         nir_store_global(&b, out, nir_imm_int64(&b, ch * 4), .align_mul = 4);
      }

      const std::unordered_map<unsigned, float> in = {
         {0 * 4, 0.37f},  {1 * 4, 0.62f},  {2 * 4, 0.25f},  {3 * 4, 0.80f},
         {4 * 4, 0.45f},  {5 * 4, 10.0f},  {6 * 4, 240.0f}, {7 * 4, 128.0f},
         {8 * 4, 64.0f},  {9 * 4, 255.0f}, {10 * 4, 0.0f},  {11 * 4, 17.0f},
         {12 * 4, 211.0f},{13 * 4, 99.0f}, {14 * 4, 144.0f},
      };
      auto ref = eval_nir_stores(b.shader, in);
      const unsigned ops_before = count_f32_math_ops(b.shader);

      EXPECT_TRUE(agx_nir_opt_factor_blends(b.shader));
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);

      const unsigned ops_after = count_f32_math_ops(b.shader);
      /* 5 channels x 9..10 ops + 2 setup (~47..52 ops) -> ~9 setup + 5*3
       * pre-FMA (~24 ops, fusing to ~18 instructions). */
      EXPECT_LT(ops_after * 2u, ops_before)
         << "before=" << ops_before << " after=" << ops_after;

      auto got = eval_nir_stores(b.shader, in);
      for (unsigned ch = 0; ch < 5; ++ch)
         EXPECT_NEAR(got[ch * 4], ref[ch * 4], 1e-5f) << "ch=" << ch;

      nir_validate_shader(b.shader, "terrain-multi-channel");
      ralloc_free(b.shader);
   }
}

TEST(FactorBlends, CrossBlockDominatedChannels)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "cross-block-terrain");

   nir_def *a0 = load_f32_arg(&b, 0);
   nir_def *a1 = load_f32_arg(&b, 1);
   nir_def *t0 = load_f32_arg(&b, 2);
   nir_def *t1 = load_f32_arg(&b, 3);
   nir_def *t2 = load_f32_arg(&b, 4);
   nir_def *cond = nir_ine_imm(&b, nir_f2u32(&b, load_f32_arg(&b, 5)), 0);
   nir_def *inv255 = nir_imm_float(&b, 1.0f / 255.0f);

   nir_def *one_minus_a0 =
      nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a0));
   nir_def *neg_one_minus_a0 = nir_fneg(&b, one_minus_a0);
   nir_def *one_minus_a1 =
      nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a1));

   /* Channel 0 in dominating block (b0), channels 1..2 inside if (b1),
    * channels 3..4 after if (b2) -- exact BeamNG b11/b12/b23 layout. */
   nir_def *out0 = emit_vk_terrain_pair(&b, load_f32_arg(&b, 6),
                                        load_f32_arg(&b, 7), one_minus_a0,
                                        neg_one_minus_a0, t0, one_minus_a1, t1,
                                        t2, inv255);
   nir_store_global(&b, out0, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_push_if(&b, cond);
   {
      nir_def *out1 = emit_vk_terrain_pair(&b, load_f32_arg(&b, 8),
                                           load_f32_arg(&b, 9), one_minus_a0,
                                           neg_one_minus_a0, t0, one_minus_a1,
                                           t1, t2, inv255);
      nir_store_global(&b, out1, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *out2 = emit_vk_terrain_pair(&b, load_f32_arg(&b, 10),
                                           load_f32_arg(&b, 11), one_minus_a0,
                                           neg_one_minus_a0, t0, one_minus_a1,
                                           t1, t2, inv255);
      nir_store_global(&b, out2, nir_imm_int64(&b, 8), .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_def *out3 = emit_vk_terrain_pair(&b, load_f32_arg(&b, 12),
                                        load_f32_arg(&b, 13), one_minus_a0,
                                        neg_one_minus_a0, t0, one_minus_a1, t1,
                                        t2, inv255);
   nir_store_global(&b, out3, nir_imm_int64(&b, 12), .align_mul = 4);
   nir_def *out4 = emit_vk_terrain_pair(&b, load_f32_arg(&b, 14),
                                        load_f32_arg(&b, 15), one_minus_a0,
                                        neg_one_minus_a0, t0, one_minus_a1, t1,
                                        t2, inv255);
   nir_store_global(&b, out4, nir_imm_int64(&b, 16), .align_mul = 4);

   const unsigned ops_before = count_f32_math_ops(b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_blends(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   const unsigned ops_after = count_f32_math_ops(b.shader);

   EXPECT_LT(ops_after * 2u, ops_before)
      << "before=" << ops_before << " after=" << ops_after;
   nir_validate_shader(b.shader, "cross-block-terrain");
   ralloc_free(b.shader);
}

TEST(FactorBlends, CommonScaleSingleMix)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "common-scale-mix");

   nir_def *a = load_f32_arg(&b, 0);
   nir_def *c = load_f32_arg(&b, 1);
   nir_def *t = load_f32_arg(&b, 2);
   nir_def *s = nir_imm_float(&b, 1.0f / 16777216.0f);

   nir_def *as = nir_fmul(&b, a, s);
   nir_def *diff = nir_ffma(&b, c, s, nir_fneg(&b, as));
   nir_def *res = nir_ffma(&b, a, s, nir_fmul(&b, t, diff));
   nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 4);

   const std::unordered_map<unsigned, float> in = {
      {0, 123456.0f}, {4, 987654.0f}, {8, 0.375f}};
   auto ref = eval_nir_stores(b.shader, in);
   const unsigned ops_before = count_f32_math_ops(b.shader);

   EXPECT_TRUE(agx_nir_opt_factor_blends(b.shader));
   nir_opt_dce(b.shader);

   /* Pulls 2^-24 out of the mix. */
   EXPECT_LT(count_f32_math_ops(b.shader), ops_before);
   auto got = eval_nir_stores(b.shader, in);
   EXPECT_NEAR(got[0], ref[0], 1e-6f);

   nir_validate_shader(b.shader, "common-scale-mix");
   ralloc_free(b.shader);
}

TEST(FactorBlends, ArbitraryFactorMultiChannel)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "arbitrary-factor-mix");

   nir_def *f0 = load_f32_arg(&b, 0);
   nir_def *t0 = load_f32_arg(&b, 1);
   nir_def *f1 = load_f32_arg(&b, 2);
   nir_def *t1 = load_f32_arg(&b, 3);
   nir_def *t2 = load_f32_arg(&b, 4);

   for (unsigned ch = 0; ch < 3; ++ch) {
      nir_def *w0 = load_f32_arg(&b, 5 + ch * 2);
      nir_def *w1 = load_f32_arg(&b, 6 + ch * 2);
      nir_def *p0 = nir_fmul(&b, w0, f0);
      nir_def *v0 = nir_fadd(&b, p0, nir_fmul(&b, t0, nir_fadd(&b, w0, nir_fneg(&b, p0))));
      nir_def *p1 = nir_fmul(&b, w1, f1);
      nir_def *v1 = nir_fadd(&b, w1, nir_fmul(&b, t1, nir_fadd(&b, p1, nir_fneg(&b, w1))));
      nir_def *out = nir_fadd(&b, v0, nir_fmul(&b, t2, nir_fadd(&b, v1, nir_fneg(&b, v0))));
      nir_store_global(&b, out, nir_imm_int64(&b, ch * 4), .align_mul = 4);
   }

   const std::unordered_map<unsigned, float> in = {
      {0 * 4, 0.3f},  {1 * 4, 0.7f},  {2 * 4, 0.4f},  {3 * 4, 0.6f},
      {4 * 4, 0.25f}, {5 * 4, 0.2f},  {6 * 4, 0.8f},  {7 * 4, 0.5f},
      {8 * 4, 0.1f},  {9 * 4, 0.9f},  {10 * 4, 0.35f},
   };
   auto ref = eval_nir_stores(b.shader, in);
   const unsigned ops_before = count_f32_math_ops(b.shader);

   EXPECT_TRUE(agx_nir_opt_factor_blends(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   EXPECT_LT(count_f32_math_ops(b.shader), ops_before);
   auto got = eval_nir_stores(b.shader, in);
   for (unsigned ch = 0; ch < 3; ++ch)
      EXPECT_NEAR(got[ch * 4], ref[ch * 4], 1e-5f);

   nir_validate_shader(b.shader, "arbitrary-factor-mix");
   ralloc_free(b.shader);
}

/* Multiply f[0..n) as a left-associative chain or as a balanced tree. */
static nir_def *
emit_product(nir_builder *b, nir_def *const *f, unsigned n, bool balanced)
{
   if (n == 1)
      return f[0];
   const unsigned left = balanced ? (n + 1) / 2 : n - 1;
   nir_def *l = emit_product(b, f, left, balanced);
   nir_def *r = emit_product(b, f + left, n - left, balanced);
   return nir_fmul(b, l, r);
}

/* An arm with more factors than the pass can list must keep all of them. */
TEST(FactorBlends, LongProductKeepsEveryFactor)
{
   for (unsigned n = 6; n <= 9; ++n) {
      for (unsigned shape = 0; shape < 4; ++shape) {
         const bool balanced = shape & 1;
         const bool second_arm = shape & 2;
         SCOPED_TRACE(testing::Message()
                      << n << " factors, " << (balanced ? "tree" : "chain")
                      << ", arm " << second_arm);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "long-product-mix");

         /* The data of a channel times n - 1 weights that all channels share. */
         std::unordered_map<unsigned, float> in = {{0, 0.375f}};
         nir_def *t = load_f32_arg(&b, 0);
         nir_def *f[9];
         for (unsigned i = 1; i < n; ++i) {
            f[i] = load_f32_arg(&b, i);
            in[i * 4] = i & 1 ? 0.5f + 0.0625f * i : 1.5f + 0.0625f * i;
         }

         for (unsigned ch = 0; ch < 3; ++ch) {
            f[0] = load_f32_arg(&b, 16 + ch * 2);
            nir_def *other = load_f32_arg(&b, 17 + ch * 2);
            in[(16 + ch * 2) * 4] = 0.75f + ch;
            in[(17 + ch * 2) * 4] = 0.25f + ch;

            nir_def *product = emit_product(&b, f, n, balanced);
            nir_def *v0 = second_arm ? other : product;
            nir_def *v1 = second_arm ? product : other;
            nir_def *out =
               nir_ffma(&b, t, nir_fadd(&b, v1, nir_fneg(&b, v0)), v0);
            nir_store_global(&b, out, nir_imm_int64(&b, ch * 4), .align_mul = 4);
         }

         auto ref = eval_nir_stores(b.shader, in);
         const bool progress = agx_nir_opt_factor_blends(b.shader);
         if (n == 6) {
            EXPECT_TRUE(progress);
         }

         auto got = eval_nir_stores(b.shader, in);
         for (unsigned ch = 0; ch < 3; ++ch)
            EXPECT_NEAR(got[ch * 4], ref[ch * 4], 1e-5f) << "ch=" << ch;

         nir_validate_shader(b.shader, "long-product-mix");
         ralloc_free(b.shader);
      }
   }
}

TEST(FactorBlends, RespectsExactAndPrecisionFlags)
{
   const unsigned ctrls[] = {
      nir_fp_exact,
      nir_fp_no_transform | nir_fp_no_reassoc,
      nir_fp_preserve_nan,
      nir_fp_preserve_signed_zero,
   };

   for (unsigned ctrl : ctrls) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "respects-fp-ctrl");
      b.fp_math_ctrl = ctrl;

      nir_def *w = load_f32_arg(&b, 0);
      nir_def *a = load_f32_arg(&b, 1);
      nir_def *one_minus_a =
         nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a));
      nir_def *res = nir_ffma(&b, w, one_minus_a, nir_fneg(&b, w));
      nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_blends(b.shader)) << "ctrl=" << ctrl;
      nir_validate_shader(b.shader, "respects-fp-ctrl");
      ralloc_free(b.shader);
   }
}

TEST(FactorBlends, IgnoresFloat16)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "ignore-f16");

   nir_def *w = nir_f2f16(&b, load_f32_arg(&b, 0));
   nir_def *a = nir_f2f16(&b, load_f32_arg(&b, 1));
   nir_def *one_minus_a =
      nir_fadd(&b, nir_imm_float16(&b, 1.0f), nir_fneg(&b, a));
   nir_def *res = nir_ffma(&b, w, one_minus_a, nir_fneg(&b, w));
   nir_store_global(&b, nir_f2f32(&b, res), nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_factor_blends(b.shader));
   nir_validate_shader(b.shader, "ignore-f16");
   ralloc_free(b.shader);
}

TEST(FactorBlends, LeavesPlainUnscaledMixAlone)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "plain-mix");

   nir_def *t = load_f32_arg(&b, 0);
   for (unsigned ch = 0; ch < 4; ++ch) {
      nir_def *a = load_f32_arg(&b, 1 + ch * 2);
      nir_def *c = load_f32_arg(&b, 2 + ch * 2);
      nir_def *out =
         nir_fadd(&b, a, nir_fmul(&b, t, nir_fadd(&b, c, nir_fneg(&b, a))));
      nir_store_global(&b, out, nir_imm_int64(&b, ch * 4), .align_mul = 4);
   }

   EXPECT_FALSE(agx_nir_opt_factor_blends(b.shader));
   nir_validate_shader(b.shader, "plain-mix");
   ralloc_free(b.shader);
}

TEST(FactorBlends, NoSpeculationAcrossDisjointBranches)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "no-speculation");

   nir_def *t = load_f32_arg(&b, 0);
   nir_def *c0 = load_f32_arg(&b, 1);
   nir_def *c1 = load_f32_arg(&b, 2);
   nir_def *cond = nir_ine_imm(&b, nir_f2u32(&b, load_f32_arg(&b, 3)), 0);

   nir_push_if(&b, cond);
   {
      nir_def *v0 = nir_fmul(&b, load_f32_arg(&b, 4), c0);
      nir_def *v1 = nir_fmul(&b, load_f32_arg(&b, 5), c1);
      nir_def *out =
         nir_fadd(&b, v0, nir_fmul(&b, t, nir_fadd(&b, v1, nir_fneg(&b, v0))));
      nir_store_global(&b, out, nir_imm_int64(&b, 0), .align_mul = 4);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v0 = nir_fmul(&b, load_f32_arg(&b, 6), c0);
      nir_def *v1 = nir_fmul(&b, load_f32_arg(&b, 7), c1);
      nir_def *out =
         nir_fadd(&b, v0, nir_fmul(&b, t, nir_fadd(&b, v1, nir_fneg(&b, v0))));
      nir_store_global(&b, out, nir_imm_int64(&b, 4), .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   /* Neither branch has >= 2 channels and ncd has no mix of its own, so
    * Phase 2 must not hoist K0/K1 speculatively into ncd. */
   EXPECT_FALSE(agx_nir_opt_factor_blends(b.shader));
   nir_validate_shader(b.shader, "no-speculation");
   ralloc_free(b.shader);
}

/* End-to-end AGX3B (G16G) compile test verifying that a BeamNG-style terrain
 * shader with packed RGBA8 byte blends across dominating/if/post-if blocks
 * compiles cleanly through agx_compile_shader_nir with significantly fewer
 * instructions than an equivalent pre-factored baseline disabled via exact
 * flags. */
TEST(FactorBlends, EndToEndAGX3BTerrainBytes)
{
   auto build_and_compile = [](bool preserve_exact) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         preserve_exact ? "terrain-e2e-exact" : "terrain-e2e-fast");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *off = nir_u2u64(&b, nir_imul_imm(&b, id, 64));
      nir_def *ptr = nir_iadd(&b, base_addr, off);

      auto load_u32 = [&](unsigned byte_off) {
         nir_def *ld = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, byte_off));
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
         nir_intrinsic_set_access(nir_def_as_intrinsic(ld), ACCESS_NON_WRITEABLE);
         return ld;
      };

      /* Distance/fade blend weights per invocation (mimics BeamNG terrain). */
      nir_def *a0 = load_u32(0);
      nir_def *a1 = load_u32(4);
      nir_def *t0 = nir_fsat(&b, load_u32(8));
      nir_def *t1 = nir_fsat(&b, load_u32(12));
      nir_def *t2 = nir_fsat(&b, load_u32(16));
      nir_def *a2 = load_u32(20);
      nir_def *a3 = load_u32(24);
      nir_def *t3 = nir_fsat(&b, load_u32(28));
      nir_def *t4 = nir_fsat(&b, load_u32(32));
      nir_def *t5 = nir_fsat(&b, load_u32(36));
      nir_def *cond = nir_ine_imm(&b, load_u32(40), 0);
      nir_def *inv255 = nir_imm_float(&b, 1.0f / 255.0f);

      if (preserve_exact)
         b.fp_math_ctrl = nir_fp_no_transform | nir_fp_no_reassoc;

      nir_def *om_a0 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a0));
      nir_def *nom_a0 = nir_fneg(&b, om_a0);
      nir_def *om_a1 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a1));
      nir_def *om_a2 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a2));
      nir_def *nom_a2 = nir_fneg(&b, om_a2);
      nir_def *om_a3 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a3));

      auto unpack_pair = [&](nir_def *word, nir_def **out_lo, nir_def **out_hi) {
         unsigned saved_ctrl = b.fp_math_ctrl;
         b.fp_math_ctrl = nir_fp_fast_math;
         nir_def *b0 = nir_u2f32(&b, nir_iand_imm(&b, word, 0xff));
         nir_def *b1 = nir_u2f32(&b, nir_ubfe_imm(&b, word, 8, 8));
         nir_def *b2 = nir_u2f32(&b, nir_ubfe_imm(&b, word, 16, 8));
         nir_def *b3 = nir_u2f32(&b, nir_ushr_imm(&b, word, 24));
         b.fp_math_ctrl = saved_ctrl;
         *out_lo = emit_vk_terrain_pair(&b, b0, b1, om_a0, nom_a0, t0, om_a1,
                                        t1, t2, inv255);
         *out_hi = emit_vk_terrain_pair(&b, b2, b3, om_a2, nom_a2, t3, om_a3,
                                        t4, t5, inv255);
      };

      /* 5 packed words (10 terrain blend pairs) across b0 -> if(b1) -> b2. */
      nir_def *r0, *r1, *acc0, *acc1;
      unpack_pair(load_u32(44), &r0, &r1);
      acc0 = r0;
      acc1 = r1;

      nir_def *dst = nir_iadd_imm(&b, ptr, 4096);
      nir_push_if(&b, cond);
      {
         nir_def *c0, *c1, *c2, *c3;
         unpack_pair(load_u32(48), &c0, &c1);
         unpack_pair(load_u32(52), &c2, &c3);
         nir_def *v = nir_vec4(&b, c0, c1, c2, c3);
         nir_intrinsic_instr *st = nir_store_global(&b, v, dst);
         nir_intrinsic_set_align(st, 16, 0);
      }
      nir_pop_if(&b, NULL);

      nir_def *d0, *d1, *d2, *d3;
      unpack_pair(load_u32(56), &d0, &d1);
      unpack_pair(load_u32(60), &d2, &d3);
      nir_def *fin = nir_vec4(&b, nir_fadd(&b, acc0, d0), nir_fadd(&b, acc1, d1),
                              d2, d3);
      nir_intrinsic_instr *st2 =
         nir_store_global(&b, fin, nir_iadd_imm(&b, dst, 16));
      nir_intrinsic_set_align(st2, 16, 0);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      struct e2e_stats {
         unsigned instrs;
         unsigned nr_gprs;
         unsigned bytes;
      };
      const e2e_stats stats = {
         part.info.stats.instrs,
         part.info.nr_gprs,
         part.info.main_size,
      };
      free(part.binary);
      ralloc_free(b.shader);
      return stats;
   };

   const auto base = build_and_compile(true);
   const auto opt = build_and_compile(false);

   /* 10 terrain blend pairs should drop by >50 AGX3B instructions and shrink
    * register pressure cleanly. */
   EXPECT_LT(opt.instrs + 50u, base.instrs)
      << "base_instrs=" << base.instrs << " opt_instrs=" << opt.instrs
      << " base_gprs=" << base.nr_gprs << " opt_gprs=" << opt.nr_gprs
      << " base_bytes=" << base.bytes << " opt_bytes=" << opt.bytes;
   EXPECT_LE(opt.nr_gprs, base.nr_gprs);
}

/* Measure D3D12-style unrolled 10-pair terrain blend (with independent
 * load-ordered blends mirroring BeamNG D3D12 R33/R24 shaders). */
TEST(FactorBlends, EndToEndAGX3BD3D12TerrainBytes)
{
   auto build_and_compile = [](bool preserve_exact) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         preserve_exact ? "terrain-d3d12-exact" : "terrain-d3d12-fast");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *off = nir_u2u64(&b, nir_imul_imm(&b, id, 64));
      nir_def *ptr = nir_iadd(&b, base_addr, off);

      auto load_u32 = [&](unsigned byte_off) {
         nir_def *ld = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, byte_off));
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
         nir_intrinsic_set_access(nir_def_as_intrinsic(ld), ACCESS_NON_WRITEABLE);
         return ld;
      };

      nir_def *a0 = load_u32(0);
      nir_def *a1 = load_u32(4);
      nir_def *t0 = nir_fsat(&b, load_u32(8));
      nir_def *t1 = nir_fsat(&b, load_u32(12));
      nir_def *t2 = nir_fsat(&b, load_u32(16));
      nir_def *a2 = load_u32(20);
      nir_def *a3 = load_u32(24);
      nir_def *t3 = nir_fsat(&b, load_u32(28));
      nir_def *t4 = nir_fsat(&b, load_u32(32));
      nir_def *t5 = nir_fsat(&b, load_u32(36));
      nir_def *cond = nir_ine_imm(&b, load_u32(40), 0);
      nir_def *inv255 = nir_imm_float(&b, 1.0f / 255.0f);

      if (preserve_exact)
         b.fp_math_ctrl = nir_fp_no_transform | nir_fp_no_reassoc;

      nir_def *om_a0 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a0));
      nir_def *om_a1 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a1));
      nir_def *om_a2 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a2));
      nir_def *om_a3 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, a3));

      auto unpack_pair = [&](nir_def *word, nir_def **out_lo, nir_def **out_hi) {
         unsigned saved_ctrl = b.fp_math_ctrl;
         b.fp_math_ctrl = nir_fp_fast_math;
         nir_def *b0 = nir_u2f32(&b, nir_iand_imm(&b, word, 0xff));
         nir_def *b1 = nir_u2f32(&b, nir_ubfe_imm(&b, word, 8, 8));
         nir_def *b2 = nir_u2f32(&b, nir_ubfe_imm(&b, word, 16, 8));
         nir_def *b3 = nir_u2f32(&b, nir_ushr_imm(&b, word, 24));
         b.fp_math_ctrl = saved_ctrl;
         *out_lo = emit_d3d12_terrain_pair(&b, b0, b1, om_a0, t0, om_a1, t1,
                                           t2, inv255);
         *out_hi = emit_d3d12_terrain_pair(&b, b2, b3, om_a2, t3, om_a3, t4,
                                           t5, inv255);
      };

      nir_def *r0, *r1, *acc0, *acc1;
      unpack_pair(load_u32(44), &r0, &r1);
      acc0 = r0;
      acc1 = r1;

      nir_def *dst = nir_iadd_imm(&b, ptr, 4096);
      nir_push_if(&b, cond);
      {
         nir_def *c0, *c1, *c2, *c3;
         unpack_pair(load_u32(48), &c0, &c1);
         unpack_pair(load_u32(52), &c2, &c3);
         nir_intrinsic_instr *st =
            nir_store_global(&b, nir_vec4(&b, c0, c1, c2, c3), dst);
         nir_intrinsic_set_align(st, 16, 0);
      }
      nir_pop_if(&b, NULL);

      nir_def *d0, *d1, *d2, *d3;
      unpack_pair(load_u32(56), &d0, &d1);
      unpack_pair(load_u32(60), &d2, &d3);
      nir_def *fin = nir_vec4(&b, nir_fadd(&b, acc0, d0), nir_fadd(&b, acc1, d1),
                              d2, d3);
      nir_intrinsic_instr *st2 =
         nir_store_global(&b, fin, nir_iadd_imm(&b, dst, 16));
      nir_intrinsic_set_align(st2, 16, 0);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      struct e2e_stats {
         unsigned instrs;
         unsigned nr_gprs;
         unsigned bytes;
      };
      const e2e_stats stats = {
         part.info.stats.instrs,
         part.info.nr_gprs,
         part.info.main_size,
      };
      free(part.binary);
      ralloc_free(b.shader);
      return stats;
   };

   const auto base = build_and_compile(true);
   const auto opt = build_and_compile(false);

   EXPECT_LT(opt.instrs + 50u, base.instrs)
      << "base_instrs=" << base.instrs << " opt_instrs=" << opt.instrs
      << " base_gprs=" << base.nr_gprs << " opt_gprs=" << opt.nr_gprs
      << " base_bytes=" << base.bytes << " opt_bytes=" << opt.bytes;
   EXPECT_LE(opt.nr_gprs, base.nr_gprs);
}
