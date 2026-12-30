/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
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
      GATE_NON_G18G_M5,
      GATE_PREAMBLE,
      GATE_NO_REASSOC_LEAF,
      GATE_NO_CONTRACTION_INNER,
      GATE_SATURATE_INNER,
      GATE_TOO_FEW_LEAVES,
      GATE_NON_HOMOGENEOUS_BIAS,
      GATE_EXP3_NOT_PROPAGATED,
   };

   for (gate_case tc : {GATE_NON_G18G_M5, GATE_PREAMBLE, GATE_NO_REASSOC_LEAF,
                        GATE_NO_CONTRACTION_INNER, GATE_SATURATE_INNER,
                        GATE_TOO_FEW_LEAVES, GATE_NON_HOMOGENEOUS_BIAS,
                        GATE_EXP3_NOT_PROPAGATED}) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(
         &key.dev, tc == GATE_NON_G18G_M5 ? AGX_CHIP_G17G : AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->is_preamble = (tc == GATE_PREAMBLE);
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index x[4], lanes[4];
      for (unsigned i = 0; i < 4; ++i)
         x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(10, AGX_SIZE_32));
      agx_index bias = agx_mov_imm(b, 32, fui(-32.0f));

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
      } else if (tc == GATE_NON_HOMOGENEOUS_BIAS) {
         /* Every lane has an unscaled bias added (`w[i] - 32.0f`). */
         agx_index b0 = agx_fadd(b, w[0], bias);
         agx_index b1 = agx_fadd(b, w[1], bias);
         agx_index b2 = agx_fadd(b, w[2], bias);
         agx_index b3 = agx_fadd(b, w[3], bias);
         agx_index sum = agx_ffma(
            b, b3, x[3],
            agx_ffma(b, b2, x[2], agx_ffma(b, b1, x[1], agx_fmul(b, b0, x[0]))));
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

} // namespace
