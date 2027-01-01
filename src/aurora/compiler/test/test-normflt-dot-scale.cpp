/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <map>
#include "agx_test.h"

extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
}

namespace {

static void
emit_u8_pair(agx_builder *b, agx_index half_in, agx_index lanes[2])
{
   agx_index pair = agx_temp(b->shader, AGX_SIZE_32);
   pair.channels_m1 = 1;
   agx_instr *nf = agx_normflt_agx3_to(b, pair, half_in, AGX_FORMAT_U8NORM);
   nf->mask = 0;

   agx_instr *sp = agx_split(b, 2, pair);
   sp->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_32);
   sp->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_32);
}

static void
emit_u8_pair_f16(agx_builder *b, agx_index half_in, agx_index lanes[2])
{
   agx_index pair = agx_temp(b->shader, AGX_SIZE_16);
   pair.channels_m1 = 1;
   agx_instr *nf = agx_normflt_agx3_to(b, pair, half_in, AGX_FORMAT_U8NORM);
   nf->mask = 0;

   agx_instr *sp = agx_split(b, 2, pair);
   sp->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_16);
   sp->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_16);
}

static bool
is_imm_float(agx_context *ctx, agx_index idx, float expected)
{
   if (idx.type != AGX_INDEX_NORMAL)
      return false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL &&
          I->dest[0].value == idx.value) {
         float f = idx.size == AGX_SIZE_16
                      ? _mesa_half_to_float((uint16_t)I->imm)
                      : uif((uint32_t)I->imm);
         return f == expected;
      }
   }
   return false;
}

static unsigned
count_fmul_const(agx_context *ctx, float expected, agx_instr **last_out = nullptr)
{
   unsigned count = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_FMUL && I->nr_srcs == 2 &&
          (is_imm_float(ctx, I->src[0], expected) ||
           is_imm_float(ctx, I->src[1], expected))) {
         count++;
         if (last_out)
            *last_out = I;
      }
   }
   return count;
}

/* Evaluate the float ALU of a single-block shader. `vals` starts with the
 * values of the preloads and normflt lanes, by SSA index. */
static double
eval_float(agx_context *ctx, std::map<unsigned, double> vals, agx_index result)
{
   auto src = [&](agx_index idx) -> double {
      double f = 0.0;
      if (idx.type == AGX_INDEX_IMMEDIATE) {
         f = agx_minifloat_decode((uint8_t)idx.value);
      } else {
         EXPECT_EQ(idx.type, AGX_INDEX_NORMAL);
         EXPECT_EQ(vals.count(idx.value), 1u) << "undefined %" << idx.value;
         f = vals[idx.value];
      }
      f = idx.abs ? fabs(f) : f;
      return idx.neg ? -f : f;
   };

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM) {
         vals[I->dest[0].value] = I->dest[0].size == AGX_SIZE_16
                                     ? _mesa_half_to_float((uint16_t)I->imm)
                                     : uif((uint32_t)I->imm);
      } else if (I->op == AGX_OPCODE_FMUL || I->op == AGX_OPCODE_HMUL) {
         vals[I->dest[0].value] = src(I->src[0]) * src(I->src[1]);
      } else if (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_HADD) {
         vals[I->dest[0].value] = src(I->src[0]) + src(I->src[1]);
      } else if (I->op == AGX_OPCODE_FFMA) {
         vals[I->dest[0].value] =
            src(I->src[0]) * src(I->src[1]) + src(I->src[2]);
      }
   }

   return src(result);
}

static unsigned
count_hmul_const(agx_context *ctx, float expected)
{
   unsigned count = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_HMUL && I->nr_srcs == 2 &&
          (is_imm_float(ctx, I->src[0], expected) ||
           is_imm_float(ctx, I->src[1], expected))) {
         count++;
      }
   }
   return count;
}

TEST(NormfltDotScale, FactorExp1DotProductPreservesModifiers)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   agx_index w[4];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_fmul(b, lanes[i], k255);

   agx_index p0 = agx_fmul(b, agx_neg(w[0]), x[0]);
   agx_index p1 = agx_ffma(b, agx_abs(w[1]), x[1], p0);
   agx_index p2 = agx_ffma(b, w[2], x[2], p1);
   agx_index sum = agx_ffma(b, w[3], x[3], p2);
   agx_index res = agx_fadd(b, sum, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before factor exp1");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after factor exp1");

   agx_instr *rescale = nullptr;
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &rescale), 1u);
   ASSERT_NE(rescale, nullptr);
   EXPECT_EQ(rescale->dest[0].size, AGX_SIZE_32);
   EXPECT_EQ(rescale->src[0].value, sum.value);

   bool saw_neg_lane0 = false;
   bool saw_abs_lane1 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FMUL && I->src[0].value == lanes[0].value &&
          I->src[0].neg && !I->src[0].abs)
         saw_neg_lane0 = true;
      if (I->op == AGX_OPCODE_FFMA && I->src[0].value == lanes[1].value &&
          I->src[0].abs && !I->src[0].neg)
         saw_abs_lane1 = true;
   }
   EXPECT_TRUE(saw_neg_lane0);
   EXPECT_TRUE(saw_abs_lane1);

   ralloc_free(mem);
}

TEST(NormfltDotScale, FactorExp2TwoLevelFoldsF16ScaleInF32)
{
   /* Test both GPR and uniform f16 block scale `d`, with and without neg/abs,
    * ensuring the folded `d * 65025.0f` always uses an F32 destination so
    * large f16 scales (|d| > 1.0) never overflow f16. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index hw0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index hw1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index hsc = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index d_f16 = (mode == 2)
                           ? agx_uniform(4, AGX_SIZE_16)
                           : agx_preload(b, agx_register(3, AGX_SIZE_16));
      agx_index x[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

      agx_index w_lanes[4], sc_lanes[2];
      emit_u8_pair(b, hw0, &w_lanes[0]);
      emit_u8_pair(b, hw1, &w_lanes[2]);
      emit_u8_pair(b, hsc, sc_lanes);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index w[4], sc[2];
      for (unsigned i = 0; i < 4; ++i)
         w[i] = agx_fmul(b, w_lanes[i], k255);
      for (unsigned i = 0; i < 2; ++i)
         sc[i] = agx_fmul(b, sc_lanes[i], k255);

      /* Sub-block 0 and 1 dot products (exp = 1), scaled by sc[0..1] (exp = 2). */
      agx_index dot0 = agx_ffma(b, w[1], x[1], agx_fmul(b, w[0], x[0]));
      agx_index dot1 = agx_ffma(b, w[3], x[3], agx_fmul(b, w[2], x[2]));
      agx_index block_sum = agx_ffma(b, sc[1], dot1, agx_fmul(b, sc[0], dot0));

      agx_index d_use = d_f16;
      if (mode == 1)
         d_use = agx_neg(agx_abs(d_use));

      agx_index res = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *exit_fma = agx_ffma_to(b, res, block_sum, d_use, acc);
      agx_unit_test(b, res);

      agx_validate(b->shader, "before factor exp2 f16 fold");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after factor exp2 f16 fold");

      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 0u);
      agx_instr *dK_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 65025.0f, &dK_mul), 1u);
      ASSERT_NE(dK_mul, nullptr);
      EXPECT_EQ(dK_mul->dest[0].size, AGX_SIZE_32);
      EXPECT_EQ(dK_mul->src[0].type, d_f16.type);
      EXPECT_EQ(dK_mul->src[0].value, d_f16.value);
      EXPECT_FALSE(dK_mul->src[0].neg);
      EXPECT_FALSE(dK_mul->src[0].abs);

      EXPECT_EQ(exit_fma->src[0].value, block_sum.value);
      EXPECT_EQ(exit_fma->src[1].value, dK_mul->dest[0].value);
      EXPECT_EQ(exit_fma->src[1].size, AGX_SIZE_32);
      EXPECT_EQ(exit_fma->src[1].neg, mode == 1);
      EXPECT_EQ(exit_fma->src[1].abs, mode == 1);

      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, FactorExp2UnboundedF32PartnerUsesExitRescale)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index hw0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index hw1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index hsc = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index d_f32 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index x[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(6 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(14, AGX_SIZE_32));

   agx_index w_lanes[4], sc_lanes[2];
   emit_u8_pair(b, hw0, &w_lanes[0]);
   emit_u8_pair(b, hw1, &w_lanes[2]);
   emit_u8_pair(b, hsc, sc_lanes);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   agx_index w[4], sc[2];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_fmul(b, w_lanes[i], k255);
   for (unsigned i = 0; i < 2; ++i)
      sc[i] = agx_fmul(b, sc_lanes[i], k255);

   agx_index dot0 = agx_ffma(b, w[1], x[1], agx_fmul(b, w[0], x[0]));
   agx_index dot1 = agx_ffma(b, w[3], x[3], agx_fmul(b, w[2], x[2]));
   agx_index block_sum = agx_ffma(b, sc[1], dot1, agx_fmul(b, sc[0], dot0));

   agx_index res = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *exit_fma = agx_ffma_to(b, res, block_sum, d_f32, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before factor exp2 f32");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after factor exp2 f32");

   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 0u);
   agx_instr *rescale = nullptr;
   EXPECT_EQ(count_fmul_const(b->shader, 65025.0f, &rescale), 1u);
   ASSERT_NE(rescale, nullptr);
   /* Must rescale `block_sum`, NOT `d_f32` (which is unbounded F32). */
   EXPECT_EQ(rescale->src[0].value, block_sum.value);
   EXPECT_EQ(exit_fma->src[0].value, rescale->dest[0].value);
   EXPECT_EQ(exit_fma->src[1].value, d_f32.value);

   ralloc_free(mem);
}

TEST(NormfltDotScale, MixedInternalAndExternalLeafUseKeptAlive)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   agx_index w[4];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_fmul(b, lanes[i], k255);

   /* w[0] also has an external use; w[1..3] are internal-only (3 >= 1 + 2). */
   agx_unit_test(b, w[0]);

   agx_index p0 = agx_fmul(b, w[0], x[0]);
   agx_index p1 = agx_ffma(b, w[1], x[1], p0);
   agx_index p2 = agx_ffma(b, w[2], x[2], p1);
   agx_index sum = agx_ffma(b, w[3], x[3], p2);
   agx_index res = agx_fadd(b, sum, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before mixed leaf use");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after mixed leaf use");

   /* w[0] stays for its external use + 1 exit rescale = 2 fmul(*255) total. */
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 2u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, SafetyGatesAndNegativeCases)
{
   enum gate_case {
      GATE_NON_AGX3C_M4,
      GATE_PREAMBLE,
      GATE_NO_REASSOC_LEAF,
      GATE_NO_CONTRACTION_INNER,
      GATE_SATURATE_INNER,
      GATE_TOO_FEW_LEAVES,
      GATE_DYNAMIC_BIAS,
      GATE_MISMATCHED_BIAS,
      GATE_MULTIUSE_AFFINE_LEAF,
      GATE_AFFINE_DOMINANCE,
      GATE_AFFINE_BIAS_OUT_OF_RANGE,
      GATE_AFFINE_BIAS_SUBNORMAL_RISK,
      GATE_AFFINE_NO_REASSOC_ADD,
      GATE_EXP3_NOT_PROPAGATED,
   };

   for (gate_case tc :
        {GATE_NON_AGX3C_M4, GATE_PREAMBLE, GATE_NO_REASSOC_LEAF,
         GATE_NO_CONTRACTION_INNER, GATE_SATURATE_INNER, GATE_TOO_FEW_LEAVES,
         GATE_DYNAMIC_BIAS, GATE_MISMATCHED_BIAS, GATE_MULTIUSE_AFFINE_LEAF,
         GATE_AFFINE_DOMINANCE, GATE_AFFINE_BIAS_OUT_OF_RANGE,
         GATE_AFFINE_BIAS_SUBNORMAL_RISK, GATE_AFFINE_NO_REASSOC_ADD,
         GATE_EXP3_NOT_PROPAGATED}) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(
         &key.dev, tc == GATE_NON_AGX3C_M4 ? AGX_CHIP_G17P : AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->is_preamble = (tc == GATE_PREAMBLE);
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index x[4], lanes[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));
      agx_index dyn_bias = agx_preload(b, agx_register(12, AGX_SIZE_32));
      agx_index bias32 = agx_mov_imm(b, 32, fui(-32.0f));
      agx_index bias16 = agx_mov_imm(b, 32, fui(-16.0f));
      agx_index bias_big = agx_mov_imm(b, 32, fui(512.0f));
      agx_index bias_tiny = agx_mov_imm(b, 32, fui(1e-38f));

      emit_u8_pair(b, h0, &lanes[0]);
      emit_u8_pair(b, h1, &lanes[2]);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index w[4];
      for (unsigned i = 0; i < 4; ++i) {
         w[i] = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *m = agx_fmul_to(b, w[i], lanes[i], k255);
         if (tc == GATE_NO_REASSOC_LEAF)
            m->no_reassoc = true;
      }

      unsigned expected_255 = 4;
      if (tc == GATE_TOO_FEW_LEAVES) {
         /* Only 2 leaves feeding 1 exit (2 < 1 + 2): must stay untouched. */
         agx_index sum = agx_ffma(b, w[1], x[1], agx_fmul(b, w[0], x[0]));
         agx_unit_test(b, agx_fadd(b, sum, acc));
         expected_255 = 4;
      } else if (tc == GATE_DYNAMIC_BIAS || tc == GATE_MISMATCHED_BIAS ||
                 tc == GATE_MULTIUSE_AFFINE_LEAF ||
                 tc == GATE_AFFINE_DOMINANCE ||
                 tc == GATE_AFFINE_BIAS_OUT_OF_RANGE ||
                 tc == GATE_AFFINE_BIAS_SUBNORMAL_RISK ||
                 tc == GATE_AFFINE_NO_REASSOC_ADD) {
         agx_index b_leaf[4];
         for (unsigned i = 0; i < 4; ++i) {
            agx_index c = bias32;
            if (tc == GATE_DYNAMIC_BIAS)
               c = dyn_bias;
            else if (tc == GATE_MISMATCHED_BIAS && i >= 2)
               c = bias16;
            else if (tc == GATE_AFFINE_BIAS_OUT_OF_RANGE)
               c = bias_big;
            else if (tc == GATE_AFFINE_BIAS_SUBNORMAL_RISK)
               c = bias_tiny;

            b_leaf[i] = agx_temp(b->shader, AGX_SIZE_32);
            agx_instr *add = agx_fadd_to(b, b_leaf[i], w[i], c);
            if (tc == GATE_AFFINE_NO_REASSOC_ADD)
               add->no_reassoc = true;
         }
         if (tc == GATE_MULTIUSE_AFFINE_LEAF) {
            /* Leaf reused across multiple columns (like n >= 2 GEMV). */
            for (unsigned i = 0; i < 4; ++i)
               agx_unit_test(b, b_leaf[i]);
         }
         agx_index p0 = agx_fmul(b, b_leaf[0], x[0]);
         agx_index x3_use =
            (tc == GATE_AFFINE_DOMINANCE) ? agx_fadd(b, x[3], acc) : x[3];
         agx_index p1 = agx_ffma(b, b_leaf[1], x[1], p0);
         agx_index p2 = agx_ffma(b, b_leaf[2], x[2], p1);
         agx_index sum = agx_ffma(b, b_leaf[3], x3_use, p2);
         agx_unit_test(b, agx_fadd(b, sum, acc));
      } else if (tc == GATE_EXP3_NOT_PROPAGATED) {
         /* w[0]*w[1] (exp=2) multiplied by w[2] (exp=1) -> exp=3 blocked. */
         agx_index p2 = agx_fmul(b, w[0], w[1]);
         agx_index p3 = agx_fmul(b, p2, w[2]);
         agx_unit_test(b, p3);
      } else {
         agx_index p0 = agx_fmul(b, w[0], x[0]);
         agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *f1 = agx_ffma_to(b, p1, w[1], x[1], p0);
         agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *f2 = agx_ffma_to(b, p2, w[2], x[2], p1);
         agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *f3 = agx_ffma_to(b, sum, w[3], x[3], p2);
         if (tc == GATE_NO_CONTRACTION_INNER) {
            f1->no_contraction = true;
            f2->no_contraction = true;
            f3->no_contraction = true;
         } else if (tc == GATE_SATURATE_INNER) {
            f1->saturate = true;
            f2->saturate = true;
            f3->saturate = true;
         }
         agx_unit_test(b, agx_fadd(b, sum, acc));
      }

      agx_validate(b->shader, "before safety gate");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after safety gate");

      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), expected_255);
      EXPECT_EQ(count_fmul_const(b->shader, 65025.0f), 0u);

      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, EndToEndG18GCompileAndPack)
{
   void *mem = ralloc_context(NULL);
   auto compile_dot = [&](bool exact_math) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "normflt_dot_scale_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr_w = nir_u2u64(&b, nir_ishl_imm(&b, gid, 3));
      nir_def *addr_x =
         nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 5)), 4096);

      /* Load 8 packed u8 weights (2x u32) and 8 f32 activations. */
      nir_def *w_words = nir_load_global(&b, 2, 32, addr_w, .align_mul = 8);
      nir_def *x0 = nir_load_global(&b, 4, 32, addr_x, .align_mul = 16);
      nir_def *x1 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr_x, 16),
                                    .align_mul = 16);
      nir_def *acc_in = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr_x, 32),
                                        .align_mul = 4);

      nir_def *dot = nullptr;
      for (unsigned w = 0; w < 2; ++w) {
         nir_def *word = nir_channel(&b, w_words, w);
         nir_def *xv = w == 0 ? x0 : x1;
         for (unsigned lane = 0; lane < 4; ++lane) {
            nir_def *byte =
               lane == 0 ? nir_iand_imm(&b, word, 0xff)
               : lane == 3 ? nir_ushr_imm(&b, word, 24)
                           : nir_ubitfield_extract_imm(&b, word, lane * 8, 8);
            nir_def *wf = nir_u2f32(&b, byte);
            nir_def *xf = nir_channel(&b, xv, lane);
            b.fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
            dot = dot ? nir_ffma(&b, wf, xf, dot) : nir_fmul(&b, wf, xf);
            b.fp_math_ctrl = nir_fp_fast_math;
         }
      }

      nir_def *out = nir_fadd(&b, dot, acc_in);
      nir_store_global(&b, out, nir_iadd_imm(&b, addr_x, 64), .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 64u);

      uint32_t main_size = part.info.main_size;
      free(part.binary);
      ralloc_free(b.shader);
      return main_size;
   };

   uint32_t fast_size = compile_dot(false);
   uint32_t exact_size = compile_dot(true);
   /* Factoring 8 per-lane `* 255.0f` multiplies into 1 exit rescale must
    * shrink the packed G18G binary compared to exact (non-reassociable) math. */
   EXPECT_LT(fast_size, exact_size);
   ralloc_free(mem);
}

TEST(NormfltDotScale, AffineQ6KChainFactorsHalfLeavesAndPreservesModifiers)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index d_f16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-32.0f));
   agx_index leaf[4];
   for (unsigned i = 0; i < 4; ++i) {
      agx_index m = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmul_to(b, m, lanes[i], k255h);
      leaf[i] = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, leaf[i], m, kbias);
   }

   /* Negated affine leaf on lane 0 flips x[0].neg; abs on x[1] preserved. */
   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmul_to(b, p0, agx_neg(leaf[0]), x[0]);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p1, leaf[1], agx_abs(x[1]), p0);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p2, leaf[2], x[2], p1);
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, sum, leaf[3], x[3], p2);
   agx_index res = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *exit_fma = agx_ffma_to(b, res, sum, d_f16, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before affine q6k");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after affine q6k");

   unsigned hadds = 0, fadds = 0, ffmas = 0;
   bool saw_first_ffma_neg_x0 = false;
   bool saw_second_ffma_abs_x1 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_HADD)
         hadds++;
      if (I->op == AGX_OPCODE_FADD)
         fadds++;
      if (I->op == AGX_OPCODE_FFMA) {
         ffmas++;
         if (I->dest[0].value == p0.value && I->src[0].value == x[0].value &&
             I->src[0].neg && !I->src[0].abs &&
             I->src[1].value == lanes[0].value)
            saw_first_ffma_neg_x0 = true;
         if (I->dest[0].value == p1.value && I->src[0].value == x[1].value &&
             I->src[0].abs && !I->src[0].neg &&
             I->src[1].value == lanes[1].value)
            saw_second_ffma_abs_x1 = true;
      }
   }

   EXPECT_EQ(hadds, 0u);
   EXPECT_EQ(fadds, 3u);
   EXPECT_EQ(ffmas, 5u); /* 4 chain ffmas + 1 exit ffma */
   EXPECT_TRUE(saw_first_ffma_neg_x0);
   EXPECT_TRUE(saw_second_ffma_abs_x1);

   agx_instr *dK_mul = nullptr;
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &dK_mul), 1u);
   ASSERT_NE(dK_mul, nullptr);
   EXPECT_EQ(dK_mul->dest[0].size, AGX_SIZE_32);
   EXPECT_EQ(dK_mul->src[0].value, d_f16.value);
   EXPECT_EQ(exit_fma->src[1].value, dK_mul->dest[0].value);
   EXPECT_EQ(count_fmul_const(b->shader, -32.0f / 255.0f), 1u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, AffineF32ChainWithMinifloatBias)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   /* AGX minifloat immediate for 8.0f with .neg modifier -> -8.0f. */
   agx_index neg8 = agx_neg(agx_immediate(agx_minifloat_encode(8.0f)));
   agx_index leaf[4];
   for (unsigned i = 0; i < 4; ++i) {
      agx_index m = agx_fmul(b, lanes[i], k255);
      leaf[i] = agx_fadd(b, m, neg8);
   }

   agx_index p0 = agx_fmul(b, leaf[0], x[0]);
   agx_index p1 = agx_ffma(b, leaf[1], x[1], p0);
   agx_index p2 = agx_ffma(b, leaf[2], x[2], p1);
   agx_index sum = agx_ffma(b, leaf[3], x[3], p2);
   agx_unit_test(b, agx_fadd(b, sum, acc));

   agx_validate(b->shader, "before affine f32 minifloat");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after affine f32 minifloat");

   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);
   EXPECT_EQ(count_fmul_const(b->shader, -8.0f / 255.0f), 1u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, AffineBiasSharedWithinRegionAndResetAtBarrier)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index x[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index row_h[3][2];
   for (unsigned r = 0; r < 3; ++r) {
      row_h[r][0] = agx_preload(b, agx_register(10 + 2 * r, AGX_SIZE_16));
      row_h[r][1] = agx_preload(b, agx_register(11 + 2 * r, AGX_SIZE_16));
   }

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-32.0f));

   auto emit_row = [&](unsigned row, const unsigned perm[4]) -> agx_index {
      agx_index lanes[4], leaf[4];
      emit_u8_pair(b, row_h[row][0], &lanes[0]);
      emit_u8_pair(b, row_h[row][1], &lanes[2]);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index m = agx_temp(b->shader, AGX_SIZE_16);
         agx_fmul_to(b, m, lanes[i], k255h);
         leaf[i] = agx_temp(b->shader, AGX_SIZE_16);
         agx_hadd_to(b, leaf[i], m, kbias);
      }
      agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, p0, leaf[0], x[perm[0]]);
      agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_ffma_to(b, p1, leaf[1], x[perm[1]], p0);
      agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
      agx_ffma_to(b, p2, leaf[2], x[perm[2]], p1);
      agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
      agx_ffma_to(b, sum, leaf[3], x[perm[3]], p2);
      return sum;
   };

   const unsigned id_perm[4] = {0, 1, 2, 3};
   const unsigned rev_perm[4] = {3, 2, 1, 0};

   /* Row 0 and Row 1 share x[0..3] (permuted) in the same barrier-free region. */
   agx_index r0 = emit_row(0, id_perm);
   agx_index r1 = emit_row(1, rev_perm);

   /* Barrier resets bias cache so Row 2 recomputes instead of holding live
    * bias registers across the workgroup sync. */
   agx_scoped_barrier_agx3(b, 0x8);
   agx_index r2 = emit_row(2, id_perm);

   agx_unit_test(b, agx_fadd(b, r0, acc));
   agx_unit_test(b, agx_fadd(b, r1, acc));
   agx_unit_test(b, agx_fadd(b, r2, acc));

   agx_validate(b->shader, "before affine barrier reset");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after affine barrier reset");

   /* 3 independent exits -> 3 *255 rescales. */
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 3u);
   /* Row 0 + Row 1 share 1 bias multiply; Row 2 after barrier emits a 2nd. */
   EXPECT_EQ(count_fmul_const(b->shader, -32.0f / 255.0f), 2u);

   /* Verify one bias multiply precedes the barrier and one follows it. */
   bool seen_barrier = false;
   unsigned before_bar = 0, after_bar = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3)
         seen_barrier = true;
      if (I->op == AGX_OPCODE_FMUL && I->nr_srcs == 2 &&
          (is_imm_float(b->shader, I->src[0], -32.0f / 255.0f) ||
           is_imm_float(b->shader, I->src[1], -32.0f / 255.0f))) {
         if (seen_barrier)
            after_bar++;
         else
            before_bar++;
      }
   }
   EXPECT_EQ(before_bar, 1u);
   EXPECT_EQ(after_bar, 1u);

   ralloc_free(mem);
}

/* sum_i x_i * (y_i + bias), where the x_i are made of scaled bytes themselves */
static void
test_affine_scaled_partners(enum agx_chip chip, bool all_scaled,
                            unsigned leaf_bits)
{
   SCOPED_TRACE(testing::Message()
                << "chip " << chip << ", all_scaled " << all_scaled
                << ", leaf_bits " << leaf_bits);
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   /* With 16-bit leaves, M5 gets normflt.f16 + hmul for all bytes. G18G gets
    * normflt.f32 + fmul, with a 16-bit fmul for the biased bytes. */
   const bool f16_normflt = leaf_bits == 16 && !key.dev.emit_agx3d;

   agx_index h[4], s[4], u[4], y[4];
   for (unsigned i = 0; i < 4; ++i)
      h[i] = agx_preload(b, agx_register(i, AGX_SIZE_16));
   for (unsigned i = 0; i < 4; ++i)
      s[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
   auto emit_pair = f16_normflt ? emit_u8_pair_f16 : emit_u8_pair;
   emit_pair(b, h[0], &u[0]);
   emit_pair(b, h[1], &u[2]);
   emit_pair(b, h[2], &y[0]);
   emit_pair(b, h[3], &y[2]);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   auto mul255 = [&](agx_index lane, enum agx_size size) {
      agx_index m = agx_temp(b->shader, size);
      if (f16_normflt)
         agx_hmul_to(b, m, lane, k255h);
      else
         agx_fmul_to(b, m, lane, size == AGX_SIZE_16 ? k255h : k255);
      return m;
   };

   /* all_scaled: x_i = u_i * s_i for all i.
    * Otherwise:  x_0 = u_0 * s_0 + u_1 * s_1 + u_2 * s_2, only read by the
    *             opening fmul. The other x_i are plain values. */
   const enum agx_size u_size = f16_normflt ? AGX_SIZE_16 : AGX_SIZE_32;
   agx_index x[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = s[i];
   for (unsigned i = 0; i < (all_scaled ? 4 : 3); ++i) {
      agx_index w = mul255(u[i], u_size);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      if (all_scaled || i == 0)
         agx_fmul_to(b, d, w, s[i]);
      else
         agx_ffma_to(b, d, w, s[i], x[0]);
      x[all_scaled ? i : 0] = d;
   }

   const enum agx_size leaf_size = leaf_bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
   agx_index bias = leaf_bits == 16
                       ? agx_mov_imm(b, 16, _mesa_float_to_half(-32.0f))
                       : agx_mov_imm(b, 32, fui(-32.0f));
   agx_index leaf[4];
   for (unsigned i = 0; i < 4; ++i) {
      agx_index m = mul255(y[i], leaf_size);
      leaf[i] = agx_temp(b->shader, leaf_size);
      if (leaf_bits == 16)
         agx_hadd_to(b, leaf[i], m, bias);
      else
         agx_fadd_to(b, leaf[i], m, bias);
   }
   agx_index sum = agx_null();
   for (unsigned i = 0; i < 4; ++i) {
      agx_index acc = sum;
      sum = agx_temp(b->shader, AGX_SIZE_32);
      if (i)
         agx_ffma_to(b, sum, leaf[i], x[i], acc);
      else
         agx_fmul_to(b, sum, leaf[i], x[i]);
   }
   agx_instr *use = agx_unit_test(b, sum);

   /* First all y_i equal -bias, so the sum is 0. Then the y_i differ. Last, the
    * s_i differ too, also in sign. */
   const float mixed_s[4] = {1.5f, -2.0f, 0.25f, -3.0f};
   std::map<unsigned, double> vals[3];
   double expected[3];
   for (unsigned v = 0; v < 3; ++v) {
      for (unsigned i = 0; i < 4; ++i) {
         vals[v][u[i].value] = 1.0 / 255.0;
         vals[v][y[i].value] = (32.0 + (v ? i + 1 : 0)) / 255.0;
         vals[v][s[i].value] = v == 2 ? mixed_s[i] : 1.0;
      }
   }

   agx_validate(b->shader, "before affine scaled partners");
   for (unsigned v = 0; v < 3; ++v)
      expected[v] = eval_float(b->shader, vals[v], use->src[0]);
   EXPECT_NEAR(expected[0], 0.0, 1e-3);

   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after affine scaled partners");
   for (unsigned v = 0; v < 3; ++v) {
      EXPECT_NEAR(eval_float(b->shader, vals[v], use->src[0]), expected[v],
                  1e-3);
   }

   /* The affine chain is still factored. */
   EXPECT_EQ(count_fmul_const(b->shader, -32.0f / 255.0f), 1u);

   /* The pairs of the chain are widened. The x_i = u_i * s_i save too little to
    * be factored on their own, so their two pairs stay as they are. */
   unsigned f16_pairs = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_NORMFLT_AGX3 && I->dest[0].size == AGX_SIZE_16)
         f16_pairs++;
   }
   EXPECT_EQ(f16_pairs, f16_normflt && all_scaled ? 2u : 0u);
   EXPECT_EQ(count_hmul_const(b->shader, 255.0f),
             f16_normflt && all_scaled ? 4u : 0u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, AffineChainWithScaledPartners)
{
   for (enum agx_chip chip : {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (bool all_scaled : {true, false}) {
         for (unsigned leaf_bits : {16, 32})
            test_affine_scaled_partners(chip, all_scaled, leaf_bits);
      }
   }
}

TEST(NormfltDotScale, AffineEndToEndG18GCompileAndPack)
{
   void *mem = ralloc_context(NULL);
   auto compile_q6k_dot = [&](bool exact_math) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "normflt_affine_dot_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr_w = nir_u2u64(&b, nir_ishl_imm(&b, gid, 4));
      nir_def *addr_x =
         nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 5)), 4096);

      /* Two rows of 8 packed 6-bit-in-u8 weights sharing 8 f32 activations. */
      nir_def *w_row0 = nir_load_global(&b, 2, 32, addr_w, .align_mul = 8);
      nir_def *w_row1 = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, addr_w, 8),
                                        .align_mul = 8);
      nir_def *x0 = nir_load_global(&b, 4, 32, addr_x, .align_mul = 16);
      nir_def *x1 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr_x, 16),
                                    .align_mul = 16);
      nir_def *acc0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr_x, 32),
                                      .align_mul = 4);
      nir_def *acc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr_x, 36),
                                      .align_mul = 4);

      auto build_row = [&](nir_def *words) -> nir_def * {
         nir_def *dot = nullptr;
         for (unsigned w = 0; w < 2; ++w) {
            nir_def *word = nir_channel(&b, words, w);
            nir_def *xv = w == 0 ? x0 : x1;
            for (unsigned lane = 0; lane < 4; ++lane) {
               nir_def *byte =
                  lane == 0 ? nir_iand_imm(&b, word, 0xff)
                  : lane == 3 ? nir_ushr_imm(&b, word, 24)
                              : nir_ubitfield_extract_imm(&b, word, lane * 8, 8);
               nir_def *wu = nir_u2f32(&b, byte);
               b.fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
               nir_def *wf = nir_fadd_imm(&b, wu, -32.0);
               nir_def *xf = nir_channel(&b, xv, lane);
               dot = dot ? nir_ffma(&b, wf, xf, dot) : nir_fmul(&b, wf, xf);
               b.fp_math_ctrl = nir_fp_fast_math;
            }
         }
         return dot;
      };

      nir_def *out0 = nir_fadd(&b, build_row(w_row0), acc0);
      nir_def *out1 = nir_fadd(&b, build_row(w_row1), acc1);
      nir_store_global(&b, out0, nir_iadd_imm(&b, addr_x, 64), .align_mul = 4);
      nir_store_global(&b, out1, nir_iadd_imm(&b, addr_x, 68), .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);

      uint32_t main_size = part.info.main_size;
      free(part.binary);
      ralloc_free(b.shader);
      return main_size;
   };

   uint32_t fast_size = compile_q6k_dot(false);
   uint32_t exact_size = compile_q6k_dot(true);
   EXPECT_LT(fast_size, exact_size);
   ralloc_free(mem);
}

TEST(NormfltDotScale, G17GF16NormfltLinearDotWidensAndFactors)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index d_f16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

   emit_u8_pair_f16(b, h0, &lanes[0]);
   emit_u8_pair_f16(b, h1, &lanes[2]);

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index w[4];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_hmul(b, lanes[i], k255h);

   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmul_to(b, p0, agx_neg(w[0]), x[0]);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p1, agx_abs(w[1]), x[1], p0);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p2, w[2], x[2], p1);
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, sum, w[3], x[3], p2);
   agx_index res = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *exit_fma = agx_ffma_to(b, res, sum, d_f16, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before g17g f16 linear");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after g17g f16 linear");

   EXPECT_EQ(count_hmul_const(b->shader, 255.0f), 0u);
   agx_instr *dK_mul = nullptr;
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &dK_mul), 1u);
   ASSERT_NE(dK_mul, nullptr);
   EXPECT_EQ(dK_mul->dest[0].size, AGX_SIZE_32);
   EXPECT_EQ(dK_mul->src[0].value, d_f16.value);
   EXPECT_EQ(exit_fma->src[1].value, dK_mul->dest[0].value);

   unsigned wide_normflts = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_NORMFLT_AGX3) {
         EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
         wide_normflts++;
      }
   }
   EXPECT_EQ(wide_normflts, 2u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, G17GF16NormfltMixedLeafConvertsSurvivingSibling)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

   emit_u8_pair_f16(b, h0, &lanes[0]);
   emit_u8_pair_f16(b, h1, &lanes[2]);

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index w[4];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_hmul(b, lanes[i], k255h);

   /* w[0] survives for an external use while its sibling w[1] is removed. */
   agx_unit_test(b, w[0]);

   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmul_to(b, p0, w[0], x[0]);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p1, w[1], x[1], p0);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p2, w[2], x[2], p1);
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, sum, w[3], x[3], p2);
   agx_unit_test(b, agx_fadd(b, sum, acc));

   agx_validate(b->shader, "before g17g mixed f16 leaf");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after g17g mixed f16 leaf");

   /* w[0] was widened to narrowing fmul.f16; w[1..3] removed; 1 exit rescale. */
   EXPECT_EQ(count_hmul_const(b->shader, 255.0f), 0u);
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 2u);

   bool saw_narrow_w0 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FMUL && I->dest[0].value == w[0].value) {
         EXPECT_EQ(I->dest[0].size, AGX_SIZE_16);
         EXPECT_EQ(I->src[0].size, AGX_SIZE_32);
         saw_narrow_w0 = true;
      }
   }
   EXPECT_TRUE(saw_narrow_w0);

   ralloc_free(mem);
}

TEST(NormfltDotScale, G17GF16NormfltSkipsPairWithNonMul255Sibling)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index x[3], lanes[4];
   for (unsigned i = 0; i < 3; ++i)
      x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(8, AGX_SIZE_32));

   emit_u8_pair_f16(b, h0, &lanes[0]);
   emit_u8_pair_f16(b, h1, &lanes[2]);

   /* lanes[1] is consumed directly rather than by hmul(*255.0h), so h0's
    * normflt.f16 pair must not be widened; only h1's 2 leaves remain (2 < 3). */
   agx_unit_test(b, lanes[1]);

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index w0 = agx_hmul(b, lanes[0], k255h);
   agx_index w2 = agx_hmul(b, lanes[2], k255h);
   agx_index w3 = agx_hmul(b, lanes[3], k255h);

   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmul_to(b, p0, w0, x[0]);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p1, w2, x[1], p0);
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, sum, w3, x[2], p1);
   agx_unit_test(b, agx_fadd(b, sum, acc));

   agx_validate(b->shader, "before g17g non-mul255 sibling");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after g17g non-mul255 sibling");

   EXPECT_EQ(count_hmul_const(b->shader, 255.0f), 3u);
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 0u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, G17GF16NormfltAffineQ6KWidensAndFactors)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index d_f16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

   emit_u8_pair_f16(b, h0, &lanes[0]);
   emit_u8_pair_f16(b, h1, &lanes[2]);

   agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
   agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-32.0f));
   agx_index leaf[4];
   for (unsigned i = 0; i < 4; ++i) {
      agx_index m = agx_hmul(b, lanes[i], k255h);
      leaf[i] = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, leaf[i], m, kbias);
   }

   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmul_to(b, p0, leaf[0], x[0]);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p1, leaf[1], x[1], p0);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, p2, leaf[2], x[2], p1);
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, sum, leaf[3], x[3], p2);
   agx_index res = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, res, sum, d_f16, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before g17g affine q6k");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after g17g affine q6k");

   unsigned hadds = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_HADD)
         hadds++;
      if (I->op == AGX_OPCODE_NORMFLT_AGX3) {
         EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
      }
   }
   EXPECT_EQ(hadds, 0u);
   EXPECT_EQ(count_hmul_const(b->shader, 255.0f), 0u);
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);
   EXPECT_EQ(count_fmul_const(b->shader, -32.0f / 255.0f), 1u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, EndToEndG17GCompileAndPack)
{
   void *mem = ralloc_context(NULL);
   auto compile_dot = [&](bool exact_math, bool affine) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "normflt_dot_scale_g17g_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr_w = nir_u2u64(&b, nir_ishl_imm(&b, gid, 4));
      nir_def *addr_x =
         nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 5)), 4096);

      nir_def *w_row0 = nir_load_global(&b, 2, 32, addr_w, .align_mul = 8);
      nir_def *w_row1 = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, addr_w, 8),
                                        .align_mul = 8);
      nir_def *x0 = nir_load_global(&b, 4, 32, addr_x, .align_mul = 16);
      nir_def *x1 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr_x, 16),
                                    .align_mul = 16);
      nir_def *acc0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr_x, 32),
                                      .align_mul = 4);
      nir_def *acc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr_x, 36),
                                      .align_mul = 4);

      auto build_row = [&](nir_def *words) -> nir_def * {
         nir_def *dot = nullptr;
         for (unsigned w = 0; w < 2; ++w) {
            nir_def *word = nir_channel(&b, words, w);
            nir_def *xv = w == 0 ? x0 : x1;
            for (unsigned lane = 0; lane < 4; ++lane) {
               nir_def *byte =
                  lane == 0 ? nir_iand_imm(&b, word, 0xff)
                  : lane == 3 ? nir_ushr_imm(&b, word, 24)
                              : nir_ubitfield_extract_imm(&b, word, lane * 8, 8);
               nir_def *wf = nir_u2f32(&b, byte);
               b.fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
               if (affine)
                  wf = nir_fadd_imm(&b, wf, -32.0);
               nir_def *xf = nir_channel(&b, xv, lane);
               dot = dot ? nir_ffma(&b, wf, xf, dot) : nir_fmul(&b, wf, xf);
               b.fp_math_ctrl = nir_fp_fast_math;
            }
         }
         return dot;
      };

      nir_def *out0 = nir_fadd(&b, build_row(w_row0), acc0);
      nir_def *out1 = nir_fadd(&b, build_row(w_row1), acc1);
      nir_store_global(&b, out0, nir_iadd_imm(&b, addr_x, 64), .align_mul = 4);
      nir_store_global(&b, out1, nir_iadd_imm(&b, addr_x, 68), .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);

      uint32_t main_size = part.info.main_size;
      free(part.binary);
      ralloc_free(b.shader);
      return main_size;
   };

   EXPECT_LT(compile_dot(false, false), compile_dot(true, false));
   EXPECT_LT(compile_dot(false, true), compile_dot(true, true));
   ralloc_free(mem);
}

TEST(NormfltDotScale, SignFlipAndCmpSelPropagation)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index cond = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
   agx_index ksign = agx_mov_imm(b, 32, 0x80000000u);
   agx_index w[4];
   for (unsigned i = 0; i < 4; ++i)
      w[i] = agx_fmul(b, lanes[i], k255);

   /* Bitwise sign flip via iadd 0x80000000 + homogeneous icmpsel. */
   agx_index w0_neg = agx_iadd(b, w[0], ksign, 0);
   agx_index w0_sel =
      agx_icmpsel(b, cond, agx_zero(), w[0], w0_neg, AGX_ICOND_UEQ);

   /* Bitwise sign flip via xor with icmpsel({0, 0x80000000}). */
   agx_index mask_sel =
      agx_icmpsel(b, cond, agx_zero(), agx_zero(), ksign, AGX_ICOND_UEQ);
   agx_index w1_sel = agx_xor(b, w[1], mask_sel);

   /* Bitwise sign flip via xor with bfi(#0, cond, #31). */
   agx_index mask_bfi = agx_temp(b->shader, AGX_SIZE_32);
   agx_bfi_to(b, mask_bfi, agx_zero(), cond, agx_immediate(31), 0);
   agx_index w2_sel = agx_xor(b, w[2], mask_bfi);

   /* Homogeneous fcmpsel with unscaled comparands and pure fneg (`fadd(-w, -0.0)`). */
   agx_index w3_neg = agx_fadd(b, agx_neg(w[3]), agx_negzero());
   agx_index w3_sel =
      agx_fcmpsel(b, x[0], x[1], w[3], w3_neg, AGX_FCOND_LT);

   agx_index p0 = agx_fmul(b, w0_sel, x[0]);
   agx_index p1 = agx_ffma(b, w1_sel, x[1], p0);
   agx_index p2 = agx_ffma(b, w2_sel, x[2], p1);
   agx_index sum = agx_ffma(b, w3_sel, x[3], p2);
   agx_unit_test(b, agx_fadd(b, sum, acc));

   agx_validate(b->shader, "before sign-flip propagation");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after sign-flip propagation");

   /* All 4 leaf * 255.0f multiplies are removed; 1 exit rescale remains. */
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, SignFlipAndFmovSafetyGates)
{
   /* 1. Non-sign-bit mask (0x40000000) and fmov fadd(x, -0.0) must NOT
    *    propagate scale_exp (preserving SAD trees for fold_sad_255). */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index x[4], lanes[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(12, AGX_SIZE_32));

      emit_u8_pair(b, h0, &lanes[0]);
      emit_u8_pair(b, h1, &lanes[2]);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index kbad = agx_mov_imm(b, 32, 0x40000000u);
      agx_index w[4];
      for (unsigned i = 0; i < 4; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);

      agx_index bad0 = agx_xor(b, w[0], kbad);
      agx_index abs1 = agx_fadd(b, agx_abs(w[1]), agx_negzero());
      agx_index scaled_cmp =
         agx_icmpsel(b, w[2], agx_zero(), w[2], w[3], AGX_ICOND_UEQ);

      agx_index s0 = agx_fadd(b, bad0, abs1);
      agx_index s1 = agx_fadd(b, s0, scaled_cmp);
      agx_unit_test(b, agx_fadd(b, s1, acc));

      agx_validate(b->shader, "before safety gates");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after safety gates");

      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 4u);
      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, SharedF16ConvertPartnerFoldAndSafety)
{
   /* Positive: two sub-block exits share P0 = fmul(fmov(d_f16), convert(u8))
    * and P1 = fmul(fmov(d_f16), convert(u8)), folding * 255.0f once into
    * cached dK = fmul(d_f16, 255.0f). */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index sb0 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index sb1 = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index h0 = agx_preload(b, agx_register(3, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index h2 = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index h3 = agx_preload(b, agx_register(6, AGX_SIZE_16));
      agx_index x[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(16, AGX_SIZE_32));

      agx_index d32 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fadd_to(b, d32, d_f16, agx_negzero());
      agx_index sf0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sf0, agx_immediate(AGX_CONVERT_U8_TO_F), sb0,
                     AGX_ROUND_RTE);
      agx_index sf1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sf1, agx_immediate(AGX_CONVERT_U8_TO_F), sb1,
                     AGX_ROUND_RTE);
      agx_index P0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, P0, d32, sf0);
      agx_index P1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, P1, d32, sf1);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      auto build_dot = [&](agx_index ha, agx_index hb) -> agx_index {
         agx_index lanes[4];
         emit_u8_pair(b, ha, &lanes[0]);
         emit_u8_pair(b, hb, &lanes[2]);
         agx_index w[4];
         for (unsigned i = 0; i < 4; ++i)
            w[i] = agx_fmul(b, lanes[i], k255);
         agx_index s = agx_fmul(b, w[0], x[0]);
         for (unsigned i = 1; i < 4; ++i)
            s = agx_ffma(b, w[i], x[i], s);
         return s;
      };

      agx_index dot0 = build_dot(h0, h1);
      agx_index dot1 = build_dot(h2, h3);
      agx_index r0 = agx_ffma(b, dot0, P0, acc);
      agx_index r1 = agx_ffma(b, dot1, P1, r0);
      agx_unit_test(b, r1);

      agx_validate(b->shader, "before shared partner fold");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after shared partner fold");

      /* 8 leaf multiplies removed, 1 shared d_f16 * 255.0f emitted for both P0 and P1. */
      agx_instr *last_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &last_mul), 1u);
      ASSERT_NE(last_mul, nullptr);
      EXPECT_EQ(last_mul->src[0].size, AGX_SIZE_16);
      EXPECT_EQ(last_mul->src[0].value, d_f16.value);

      ralloc_free(mem);
   }

   /* Negative: if P = fmul(d_f16, arbitrary_f32) is NOT overflow-safe, do not
    * fold * 255.0f into P (keep a separate exit rescale instead). */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index big_f32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h0 = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index x[4], lanes[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(6 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(14, AGX_SIZE_32));

      agx_index P = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, P, d_f16, big_f32);
      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      emit_u8_pair(b, h0, &lanes[0]);
      emit_u8_pair(b, h1, &lanes[2]);
      agx_index w[4];
      for (unsigned i = 0; i < 4; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);
      agx_index dot = agx_fmul(b, w[0], x[0]);
      for (unsigned i = 1; i < 4; ++i)
         dot = agx_ffma(b, w[i], x[i], dot);
      agx_unit_test(b, agx_ffma(b, dot, P, acc));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after unsafe partner gate");

      /* Exit rescale runs on dot (32-bit), NOT on d_f16. */
      agx_instr *last_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &last_mul), 1u);
      ASSERT_NE(last_mul, nullptr);
      EXPECT_EQ(last_mul->src[0].size, AGX_SIZE_32);

      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, SharedSubblockPartnerMultiColumnExitAccounting)
{
   /* Positive 1 (IQ2_S / IQ2_XS shape): 8 normflt*255 leaves feed 8 column dot
    * products that all exit into ffma(db, sum_j, acc_j) with the same shared
    * partner db = fmul(d_f16, ffma(convert_u32_to_f(scale), 0.25f, 0.125f)).
    * Counting unique shared partners gives 8 leaves vs 1 exit (net +7),
    * eliminating all 8 leaf *255 multiplies and emitting 1 d_f16*255.0f. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index scale_u32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U32_TO_F), scale_u32,
                     AGX_ROUND_RTE);
      agx_index k025 = agx_mov_imm(b, 32, fui(0.25f));
      agx_index k0125 = agx_mov_imm(b, 32, fui(0.125f));
      agx_index sc_aff = agx_ffma(b, sc_f, k025, k0125);
      agx_index db = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, db, d_f16, sc_aff);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);

      for (unsigned col = 0; col < 8; ++col) {
         agx_index s = agx_fmul(b, w[0], x0);
         for (unsigned i = 1; i < 8; ++i)
            s = agx_ffma(b, w[i], x0, s);
         agx_unit_test(b, agx_ffma(b, db, s, acc));
      }

      agx_validate(b->shader, "before iq2_s multi-col partner");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after iq2_s multi-col partner");

      agx_instr *last_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &last_mul), 1u);
      ASSERT_NE(last_mul, nullptr);
      EXPECT_EQ(last_mul->src[0].size, AGX_SIZE_16);
      EXPECT_EQ(last_mul->src[0].value, d_f16.value);

      ralloc_free(mem);
   }

   /* Positive 2 (IQ2_XXS / IQ3_XXS shape): single-use scaled f16 partner
    * `fmul(fadd(d_f16, -0.0), 0.25f) * fadd(convert_u32_to_f(scale), 0.5f)`
    * folds 255.0f into the 0.25f constant (-> 63.75f) with zero extra fmuls. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index scale_u32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U32_TO_F), scale_u32,
                     AGX_ROUND_RTE);
      agx_index sc_plus = agx_fadd(b, sc_f, agx_mov_imm(b, 32, fui(0.5f)));
      agx_index d32 = agx_temp(b->shader, AGX_SIZE_32);
      agx_fadd_to(b, d32, d_f16, agx_negzero());
      agx_index d_qtr = agx_fmul(b, d32, agx_mov_imm(b, 32, fui(0.25f)));
      agx_index db = agx_fmul(b, sc_plus, d_qtr);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);

      for (unsigned col = 0; col < 8; ++col) {
         agx_index s = agx_fmul(b, w[0], x0);
         for (unsigned i = 1; i < 8; ++i)
            s = agx_ffma(b, w[i], x0, s);
         agx_unit_test(b, agx_ffma(b, db, s, acc));
      }

      agx_validate(b->shader, "before iq2_xxs scaled f16 partner");
      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after iq2_xxs scaled f16 partner");

      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 0u);
      EXPECT_EQ(count_fmul_const(b->shader, 63.75f), 1u);

      ralloc_free(mem);
   }

   /* Negative / boundary 1: affine constant > 256.0f fails overflow-safe gate,
    * so the 8 exits are not deduplicated and the 8-leaf component is left alone. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index scale_u32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U32_TO_F), scale_u32,
                     AGX_ROUND_RTE);
      agx_index sc_big = agx_fadd(b, sc_f, agx_mov_imm(b, 32, fui(512.0f)));
      agx_index db = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, db, d_f16, sc_big);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);

      for (unsigned col = 0; col < 8; ++col) {
         agx_index s = agx_fmul(b, w[0], x0);
         for (unsigned i = 1; i < 8; ++i)
            s = agx_ffma(b, w[i], x0, s);
         agx_unit_test(b, agx_ffma(b, db, s, acc));
      }

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after unsafe affine constant gate");

      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 8u);

      ralloc_free(mem);
   }

   /* Negative / boundary 2: when a foldable partner db also has an unrelated
    * external user, db is NOT mutated in-place; a single rescaled pK = db*255
    * serves the 8 winning exits while the unrelated user still reads raw db. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index scale_u32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U32_TO_F), scale_u32,
                     AGX_ROUND_RTE);
      agx_index db = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, db, d_f16, sc_f);
      /* Unrelated user of db that must continue observing unscaled db. */
      agx_instr *ext_user = agx_unit_test(b, db);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fmul(b, lanes[i], k255);

      for (unsigned col = 0; col < 8; ++col) {
         agx_index s = agx_fmul(b, w[0], x0);
         for (unsigned i = 1; i < 8; ++i)
            s = agx_ffma(b, w[i], x0, s);
         agx_unit_test(b, agx_ffma(b, db, s, acc));
      }

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after partial-use shared partner");

      agx_instr *last_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &last_mul), 1u);
      ASSERT_NE(last_mul, nullptr);
      EXPECT_EQ(last_mul->src[0].value, db.value);
      EXPECT_EQ(ext_user->src[0].value, db.value);

      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, RescalesConstArmIcmpselBias)
{
   /* Positive: 8 normflt*255 leaves added to a shared constant-arm icmpsel
    * bias (-2.125 / -1.875) and multiplied at exit by dl = fmul(d_f16,
    * u2f(1 + (sc << 1))). All 8 *255 fmuls disappear, icmpsel arms rescale
    * in-place to (-2.125/255, -1.875/255), and a single *255 fmul folds into
    * d_f16. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index qh = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x[8];
      for (unsigned i = 0; i < 8; ++i)
         x[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(24, AGX_SIZE_32));

      agx_index sc_raw = agx_temp(b->shader, AGX_SIZE_32);
      agx_bfeil_to(b, sc_raw, agx_zero(), qh, agx_immediate(12), 3);
      agx_index sc_odd = agx_temp(b->shader, AGX_SIZE_32);
      agx_iadd_to(b, sc_odd, agx_immediate(1), sc_raw, 1);
      agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U32_TO_F), sc_odd,
                     AGX_ROUND_RTE);
      agx_index dl = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, dl, d_f16, sc_f);

      agx_index c_lo = agx_mov_imm(b, 32, fui(-2.125f));
      agx_index c_hi = agx_mov_imm(b, 32, fui(-1.875f));
      agx_index delta = agx_icmpsel(b, qh, agx_zero(), c_lo, c_hi,
                                    AGX_ICOND_UEQ);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i) {
         agx_index scaled = agx_fmul(b, lanes[i], k255);
         w[i] = agx_fadd(b, scaled, delta);
      }

      agx_index dot = agx_fmul(b, x[0], w[0]);
      for (unsigned i = 1; i < 8; ++i)
         dot = agx_ffma(b, x[i], w[i], dot);
      agx_unit_test(b, agx_ffma(b, dl, dot, acc));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after icmpsel bias");

      agx_instr *dK_mul = nullptr;
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f, &dK_mul), 1u);
      ASSERT_NE(dK_mul, nullptr);
      EXPECT_EQ(dK_mul->src[0].value, d_f16.value);

      unsigned icmpsel_count = 0;
      agx_instr *sel_instr = nullptr;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_ICMPSEL) {
            icmpsel_count++;
            sel_instr = I;
         }
      }
      EXPECT_EQ(icmpsel_count, 1u);
      ASSERT_NE(sel_instr, nullptr);
      EXPECT_TRUE(is_imm_float(b->shader, sel_instr->src[2], -2.125f / 255.0f));
      EXPECT_TRUE(is_imm_float(b->shader, sel_instr->src[3], -1.875f / 255.0f));

      ralloc_free(mem);
   }

   /* Negative: out-of-range icmpsel arm (|c| > 256) must NOT propagate
    * scale_exp, leaving all 8 *255 fmuls untouched. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index qh = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index c_lo = agx_mov_imm(b, 32, fui(-512.0f));
      agx_index c_hi = agx_mov_imm(b, 32, fui(1.0f));
      agx_index delta = agx_icmpsel(b, qh, agx_zero(), c_lo, c_hi,
                                    AGX_ICOND_UEQ);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fadd(b, agx_fmul(b, lanes[i], k255), delta);

      agx_index dot = agx_fmul(b, x0, w[0]);
      for (unsigned i = 1; i < 8; ++i)
         dot = agx_ffma(b, x0, w[i], dot);
      agx_unit_test(b, agx_ffma(b, d_f16, dot, acc));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after out-of-range icmpsel bias");
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 8u);

      ralloc_free(mem);
   }

   /* Negative / fallback: when icmpsel has an unrelated external use outside
    * the winning component, it is NOT mutated in-place; a single rescaled
    * clone is emitted for the winning component while the external user still
    * observes the unscaled arms. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index qh = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index c_lo = agx_mov_imm(b, 32, fui(-2.125f));
      agx_index c_hi = agx_mov_imm(b, 32, fui(-1.875f));
      agx_index delta = agx_icmpsel(b, qh, agx_zero(), c_lo, c_hi,
                                    AGX_ICOND_UEQ);
      agx_instr *ext_user = agx_unit_test(b, delta);

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fadd(b, agx_fmul(b, lanes[i], k255), delta);

      agx_index dot = agx_fmul(b, x0, w[0]);
      for (unsigned i = 1; i < 8; ++i)
         dot = agx_ffma(b, x0, w[i], dot);
      agx_unit_test(b, agx_ffma(b, d_f16, dot, acc));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after shared-external icmpsel bias");

      unsigned icmpsel_count = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_ICMPSEL)
            icmpsel_count++;
      }
      EXPECT_EQ(icmpsel_count, 2u);
      EXPECT_EQ(ext_user->src[0].value, delta.value);
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);

      ralloc_free(mem);
   }

   /* Negative: invert_cond or non-zero integer immediate arm on icmpsel must
    * not be matched as a constant float select bias. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index d_f16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index qh = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index h[4];
      for (unsigned i = 0; i < 4; ++i)
         h[i] = agx_preload(b, agx_register(4 + i, AGX_SIZE_16));
      agx_index x0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));

      agx_index c_lo = agx_mov_imm(b, 32, fui(-2.125f));
      agx_index c_hi =
         (mode == 1) ? agx_immediate(1) : agx_mov_imm(b, 32, fui(-1.875f));
      agx_index delta = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel =
         agx_icmpsel_to(b, delta, qh, agx_zero(), c_lo, c_hi, AGX_ICOND_UEQ);
      if (mode == 0)
         sel->invert_cond = true;

      agx_index k255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index lanes[8], w[8];
      for (unsigned p = 0; p < 4; ++p)
         emit_u8_pair(b, h[p], &lanes[2 * p]);
      for (unsigned i = 0; i < 8; ++i)
         w[i] = agx_fadd(b, agx_fmul(b, lanes[i], k255), delta);

      agx_index dot = agx_fmul(b, x0, w[0]);
      for (unsigned i = 1; i < 8; ++i)
         dot = agx_ffma(b, x0, w[i], dot);
      agx_unit_test(b, agx_ffma(b, d_f16, dot, acc));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after guarded icmpsel bias");
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 8u);

      ralloc_free(mem);
   }
}

TEST(NormfltDotScale, SingleTermAffineProductsShareBiasAndFoldSplitImm16Scale255)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index d_f16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index sc0 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index sc1 = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index x[4], lanes[4];
   for (unsigned i = 0; i < 4; ++i)
      x[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(16, AGX_SIZE_32));

   emit_u8_pair(b, h0, &lanes[0]);
   emit_u8_pair(b, h1, &lanes[2]);

   /* Match exact post-normflt_byte_pairs G18G IR: 255.0h extracted from a
    * 32-bit mov_imm via split, narrowing fmul.f16, hadd -4.0h, then
    * single-term `fmul(scale, leaf)` reused in the dot-product FMA chain. */
   agx_index k255_32 = agx_mov_imm(b, 32, _mesa_float_to_half(255.0f));
   agx_index k255h = agx_temp(b->shader, AGX_SIZE_16);
   agx_instr *k255_sp = agx_split(b, 2, k255_32);
   k255_sp->dest[0] = k255h;
   k255_sp->dest[1] = agx_null();
   agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-4.0f));

   agx_index sw[4];
   for (unsigned i = 0; i < 4; ++i) {
      agx_index m = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmul_to(b, m, lanes[i], k255h);
      agx_index leaf = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, leaf, m, kbias);
      sw[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_fmul_to(b, sw[i], i < 2 ? sc0 : sc1, leaf);
   }

   agx_index dot = agx_fmul(b, x[0], sw[0]);
   for (unsigned i = 1; i < 4; ++i)
      dot = agx_ffma(b, x[i], sw[i], dot);
   agx_index res = agx_ffma(b, d_f16, dot, acc);
   agx_unit_test(b, res);

   agx_validate(b->shader, "before single-term affine q3k");
   agx_opt_agx3_normflt_dot_scale(b->shader);
   agx_validate(b->shader, "after single-term affine q3k");

   /* All 4 `* 255.0h` and `hadd -4.0h` eliminated; only 2 shared
    * `fmul(scale, -4.0f/255.0f)` + 1 exit `fmul(d_f16, 255.0f)` emitted. */
   unsigned hadds = 0, bias_muls = 0, scale_ffmas = 0;
   const uint32_t bias_bits = fui(-4.0f / 255.0f);
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_HADD)
         hadds++;
      if (I->op == AGX_OPCODE_FMUL) {
         for (unsigned s = 0; s < 2; ++s) {
            if (I->src[s].type == AGX_INDEX_NORMAL) {
               agx_foreach_instr_global(b->shader, D) {
                  if (D->op == AGX_OPCODE_MOV_IMM &&
                      D->dest[0].value == I->src[s].value &&
                      (uint32_t)D->imm == bias_bits)
                     bias_muls++;
               }
            }
         }
      }
      if (I->op == AGX_OPCODE_FFMA) {
         for (unsigned i = 0; i < 4; ++i) {
            if (I->dest[0].value == sw[i].value)
               scale_ffmas++;
         }
      }
   }
   EXPECT_EQ(hadds, 0u);
   EXPECT_EQ(bias_muls, 2u);
   EXPECT_EQ(scale_ffmas, 4u);
   EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);

   ralloc_free(mem);
}

TEST(NormfltDotScale, SingleTermAffineNegativeControls)
{
   /* 1. Single isolated term fails the net >= 2 instruction savings gate. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index d_f16 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index sc0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index lanes[2];
      emit_u8_pair(b, h0, lanes);

      agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
      agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-4.0f));
      agx_index m = agx_temp(b->shader, AGX_SIZE_16);
      agx_fmul_to(b, m, lanes[0], k255h);
      agx_index leaf = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, leaf, m, kbias);
      agx_index sw = agx_fmul(b, sc0, leaf);
      agx_unit_test(b, agx_fmul(b, d_f16, sw));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after single-term cost gate");
      EXPECT_EQ(count_fmul_const(b->shader, 255.0f), 1u);
      unsigned hadds = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_HADD)
            hadds++;
      }
      EXPECT_EQ(hadds, 1u);
      ralloc_free(mem);
   }

   /* 2. Exact / no_reassoc single-term fmul must not be rewritten. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index d_f16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index sc0 = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index lanes[4];
      emit_u8_pair(b, h0, &lanes[0]);
      emit_u8_pair(b, h1, &lanes[2]);

      agx_index k255h = agx_mov_imm(b, 16, _mesa_float_to_half(255.0f));
      agx_index kbias = agx_mov_imm(b, 16, _mesa_float_to_half(-4.0f));

      agx_index dot = agx_null();
      for (unsigned i = 0; i < 4; ++i) {
         agx_index m = agx_temp(b->shader, AGX_SIZE_16);
         agx_fmul_to(b, m, lanes[i], k255h);
         agx_index leaf = agx_temp(b->shader, AGX_SIZE_16);
         agx_hadd_to(b, leaf, m, kbias);
         agx_index prod = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *fm = agx_fmul_to(b, prod, sc0, leaf);
         fm->no_reassoc = true;
         dot = agx_is_null(dot) ? prod : agx_fadd(b, dot, prod);
      }
      agx_unit_test(b, agx_fmul(b, d_f16, dot));

      agx_opt_agx3_normflt_dot_scale(b->shader);
      agx_validate(b->shader, "after no_reassoc single-term negative control");
      unsigned hadds = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_HADD)
            hadds++;
      }
      EXPECT_EQ(hadds, 4u);
      ralloc_free(mem);
   }
}

} // namespace
