/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static unsigned
count_alu(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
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

static uint32_t
eval_f16dot2_fadd_bits(uint16_t a0, uint16_t a1, uint16_t b0, uint16_t b1,
                       uint32_t c_bits, unsigned fp_math_ctrl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f16dot2-eval");
   b.fp_math_ctrl = fp_math_ctrl;

   nir_def *va = nir_vec2(&b, nir_imm_intN_t(&b, a0, 16),
                          nir_imm_intN_t(&b, a1, 16));
   nir_def *vb = nir_vec2(&b, nir_imm_intN_t(&b, b0, 16),
                          nir_imm_intN_t(&b, b1, 16));
   nir_def *vc = nir_imm_int(&b, c_bits);
   nir_def *res = nir_f16dot2_fadd(&b, va, vb, vc);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x100000000ull), .align_mul = 4);

   EXPECT_TRUE(agx_nir_lower_f16dot2_fadd(b.shader));
   nir_opt_constant_folding(b.shader);

   uint32_t out_bits = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_global) {
            nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
            EXPECT_TRUE(nir_src_is_const(st->src[0]));
            out_bits = nir_src_as_uint(st->src[0]);
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return out_bits;
}

static void
expect_mixed_fdot_compiles(enum agx_chip chip, enum agx_isa_encoding encoding,
                           bool emit_agx3d, uint32_t float_controls)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "mixed-fdot-compile");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.float_controls_execution_mode = float_controls;

   nir_def *idx = nir_u2u64(&b, nir_load_local_invocation_index(&b));
   nir_def *ptr_a = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                             nir_imul_imm(&b, idx, 4));
   nir_def *ptr_b = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 4),
                             nir_imul_imm(&b, idx, 4));
   nir_def *ptr_c = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 8),
                             nir_imul_imm(&b, idx, 4));
   nir_def *ptr_d = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 12),
                             nir_imul_imm(&b, idx, 4));

   nir_def *a = nir_load_global(&b, 2, 16, ptr_a, .align_mul = 4);
   nir_def *bvec = nir_load_global(&b, 2, 16, ptr_b, .align_mul = 4);
   nir_def *c = nir_load_global(&b, 1, 32, ptr_c, .align_mul = 4);
   nir_def *dot = nir_f16dot2_fadd(&b, a, bvec, c);
   nir_store_global(&b, dot, ptr_d, .align_mul = 4);

   if (encoding == AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir(b.shader);
   else if (encoding == AGX_ISA_ENCODING_AGX3C && !emit_agx3d)
      agx_preprocess_nir_m5(b.shader);
   else
      agx_preprocess_nir_native(b.shader, chip);

   EXPECT_EQ(count_alu(b.shader, nir_op_f16dot2_fadd), 0u);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.reserved_preamble = 32;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.binary_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(MixedFloatDot, LowerNirAndPreserveFpMathCtrl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "mixed-fdot-lower");
   b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;

   nir_def *a = nir_load_push_constant(&b, 2, 16, nir_imm_int(&b, 0), .range = 4);
   nir_def *bv = nir_load_push_constant(&b, 2, 16, nir_imm_int(&b, 4), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *dot = nir_f16dot2_fadd(&b, a, bv, c);
   nir_store_global(&b, dot, nir_imm_int64(&b, 0x100000000ull), .align_mul = 4);

   ASSERT_TRUE(agx_nir_lower_f16dot2_fadd(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_f16dot2_fadd");
   EXPECT_EQ(count_alu(b.shader, nir_op_f16dot2_fadd), 0u);
   EXPECT_EQ(count_alu(b.shader, nir_op_f2f32), 4u);
   EXPECT_EQ(count_alu(b.shader, nir_op_fmul), 1u);
   EXPECT_EQ(count_alu(b.shader, nir_op_ffma), 1u);
   EXPECT_EQ(count_alu(b.shader, nir_op_fadd), 1u);

   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul || alu->op == nir_op_ffma) {
               EXPECT_EQ(alu->fp_math_ctrl, nir_fp_preserve_sz_inf_nan);
            } else if (alu->op == nir_op_fadd) {
               EXPECT_EQ(alu->fp_math_ctrl,
                         nir_fp_preserve_sz_inf_nan | nir_fp_exact);
            }
         }
      }
   }
   ralloc_free(b.shader);
}

TEST(MixedFloatDot, EdgeCasesNaNSignedZeroSubnormal)
{
   const uint16_t h_p0 = 0x0000;
   const uint16_t h_n0 = 0x8000;
   const uint16_t h_1 = _mesa_float_to_half(1.0f);
   const uint16_t h_sub = 0x0001; /* 2^-24, smallest positive fp16 subnormal */
   const uint16_t h_inf = 0x7c00;
   const uint16_t h_nan = 0x7e00;
   const uint32_t f_p0 = 0x00000000u;
   const uint32_t f_n0 = 0x80000000u;
   const uint32_t f_1 = 0x3f800000u;

   /* (-0 * +1) + (-0 * +1) + (-0.0) == -0.0 when preserving signed zero. */
   EXPECT_EQ(eval_f16dot2_fadd_bits(h_n0, h_n0, h_1, h_1, f_n0,
                                    nir_fp_preserve_sz_inf_nan),
             f_n0);

   /* (+0 * +1) + (+0 * +1) + (-0.0) == +0.0 in IEEE 754 RN. */
   EXPECT_EQ(eval_f16dot2_fadd_bits(h_p0, h_p0, h_1, h_1, f_n0,
                                    nir_fp_preserve_sz_inf_nan),
             f_p0);

   /* FP16 subnormal 2^-24 * 1.0 + 2^-24 * 1.0 + 0.0 == 2^-23 (exact in f32). */
   uint32_t sub_res =
      eval_f16dot2_fadd_bits(h_sub, h_sub, h_1, h_1, f_p0, nir_fp_fast_math);
   float sub_f = 0.0f;
   memcpy(&sub_f, &sub_res, sizeof(sub_f));
   EXPECT_EQ(sub_f, ldexpf(1.0f, -23));

   /* NaN input propagates NaN. */
   uint32_t nan_res = eval_f16dot2_fadd_bits(
      h_nan, h_1, h_1, h_1, f_1, nir_fp_preserve_sz_inf_nan);
   float nan_f = 0.0f;
   memcpy(&nan_f, &nan_res, sizeof(nan_f));
   EXPECT_TRUE(std::isnan(nan_f));

   /* 0 * Inf + 1.0 produces NaN. */
   uint32_t inf_res = eval_f16dot2_fadd_bits(
      h_p0, h_1, h_inf, h_1, f_1, nir_fp_preserve_sz_inf_nan);
   float inf_f = 0.0f;
   memcpy(&inf_f, &inf_res, sizeof(inf_f));
   EXPECT_TRUE(std::isnan(inf_f));

   /* Dot product must complete before adding c: (1*1 + 1*1) + 2^24 == 2^24 + 2.
    * Accumulating each product into c separately rounds 2^24 + 1 -> 2^24 twice. */
   EXPECT_EQ(eval_f16dot2_fadd_bits(h_1, h_1, h_1, h_1, 0x4b800000u,
                                    nir_fp_preserve_sz_inf_nan),
             0x4b800001u);
}

TEST(MixedFloatDot, Agx3bEmitsTwoNativeMixedFfmas)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;

   agx_index a0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index a1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index b0 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index b1 = agx_preload(b, agx_register(3, AGX_SIZE_16));
   agx_index c = agx_preload(b, agx_register(4, AGX_SIZE_32));

   /* Mirror NIR lowering: ffma(f2f32(a1), f2f32(b1), ffma(f2f32(a0), f2f32(b0), c)) */
   agx_index wa0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index wb0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index wa1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index wb1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fmov_to(b, wa0, a0);
   agx_fmov_to(b, wb0, b0);
   agx_fmov_to(b, wa1, a1);
   agx_fmov_to(b, wb1, b1);

   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, acc, wa0, wb0, c);
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   agx_ffma_to(b, out, wa1, wb1, acc);
   agx_unit_test(b, out);

   agx_optimizer_backward(b->shader);
   agx_optimizer_forward(b->shader);
   agx_dce(b->shader, true);

   unsigned ffmas = 0, widen_fmovs = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FADD && agx_is_equiv(I->src[1], agx_negzero()))
         widen_fmovs++;
      if (I->op == AGX_OPCODE_FFMA) {
         ffmas++;
         EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
         EXPECT_EQ(I->src[0].size, AGX_SIZE_16);
         EXPECT_EQ(I->src[1].size, AGX_SIZE_16);
         EXPECT_EQ(I->src[2].size, AGX_SIZE_32);
      }
   }
   EXPECT_EQ(ffmas, 2u);
   EXPECT_EQ(widen_fmovs, 0u);
   ralloc_free(mem_ctx);
}

TEST(MixedFloatDot, CompileAllGenerationsAndFloatControls)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      bool agx3d;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };

   const uint32_t fc_modes[] = {
      0,
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16,
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16,
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32,
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32,
   };

   for (const auto &t : targets) {
      for (uint32_t fc : fc_modes) {
         expect_mixed_fdot_compiles(t.chip, t.enc, t.agx3d, fc);
      }
   }
}
