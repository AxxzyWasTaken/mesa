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
emit_signed_2bit_lane(nir_builder *b, nir_def *w32, unsigned offset)
{
   nir_def *shl = nir_ishl_imm(b, w32, 30 - offset);
   nir_def *shr = nir_ishr_imm(b, shl, 30);
   return nir_i2f32(b, shr);
}

TEST(PackedSbfe, Rewrites8x2BitSignedWithBcselDelta)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_8x2_bcsel");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *grid16 = nir_load_global(&b, 1, 16, base);
   nir_def *grid32 = nir_u2u32(&b, grid16);
   nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *delta =
      nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f), nir_imm_float(&b, 0.125f));

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 8; ++k) {
      nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
      nir_def *w = nir_fadd(&b, lane, delta);
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
      acc = nir_ffma(&b, x, w, acc);
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

   nir_validate_shader(b.shader, "before packed_sbfe");
   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_validate_shader(b.shader, "after packed_sbfe");
   nir_opt_dce(b.shader);

   /* 1 ixor(0xAAAA), 4 byte-pairs (3 ushr + 4 iand + 4 ushr(_, 8)), 8 u2f32,
    * 1 biased bcsel(-2.125, -1.875), and 0 ishl/ishr/i2f32 remaining. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishr), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 8u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u8), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);

   /* Verify biased bcsel constants are exact (-2.125f and -1.875f). */
   bool checked_bcsel = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_bcsel) {
            nir_scalar s = nir_get_scalar(&alu->def, 0);
            EXPECT_FLOAT_EQ(
               (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
               -2.125f);
            EXPECT_FLOAT_EQ(
               (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
               -1.875f);
            checked_bcsel = true;
         }
      }
   }
   EXPECT_TRUE(checked_bcsel);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, BcselDeltaPreservesVectorConditionSwizzle)
{
   /* Case 1: constant vec2 boolean [false, true] where bcsel selects .y with
    * arms (+0.125, -0.125) and bias 2.0 must stay 1-component scalar and fold
    * to -1.875 (not widen or pick lane .x = -2.125). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_vec2_const_cond");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));

      nir_const_value cv[2] = {
         nir_const_value_for_bool(false, 1),
         nir_const_value_for_bool(true, 1),
      };
      nir_def *cond_vec = nir_build_imm(&b, 2, 1, cv);

      nir_alu_instr *sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
      nir_def_init(&sel->instr, &sel->def, 1, 32);
      sel->src[0].src = nir_src_for_ssa(cond_vec);
      sel->src[0].swizzle[0] = 1; /* .y */
      sel->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 0.125f));
      sel->src[2].src = nir_src_for_ssa(nir_imm_float(&b, -0.125f));
      nir_builder_instr_insert(&b, &sel->instr);
      nir_def *delta = &sel->def;

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
         nir_def *w = nir_fadd(&b, lane, delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

      nir_validate_shader(b.shader, "before vec2 const cond");
      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after vec2 const cond");
      nir_opt_dce(b.shader);

      bool checked_bcsel = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel) {
               EXPECT_EQ(alu->def.num_components, 1u);
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar cond_s =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               EXPECT_EQ(cond_s.def, cond_vec);
               EXPECT_EQ(cond_s.comp, 1u);
               EXPECT_TRUE(nir_scalar_as_bool(cond_s));
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
                  -1.875f);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
                  -2.125f);
               checked_bcsel = true;
            }
         }
      }
      EXPECT_TRUE(checked_bcsel);

      /* Constant folding must resolve cond_vec.y == true -> -1.875f (not
       * -2.125f from lane .x). */
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after vec2 const cond fold");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 0u);

      unsigned folded_adds = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd) {
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar rhs =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
               EXPECT_TRUE(nir_scalar_is_const(rhs));
               EXPECT_FLOAT_EQ((float)nir_scalar_as_float(rhs), -1.875f);
               folded_adds++;
            }
         }
      }
      EXPECT_EQ(folded_adds, 8u);
      ralloc_free(b.shader);
   }

   /* Case 2: dynamic vec2 boolean condition where lane 0 and lane 1 are
    * opposite (`cond.x == !cond.y`) and bcsel selects .y. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_vec2_dyn_cond");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *v2 =
         nir_load_global(&b, 2, 32, nir_iadd_imm(&b, base, 16));
      nir_def *cond_vec = nir_ine(&b, v2, nir_imm_ivec2(&b, 0, 0));

      nir_alu_instr *sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
      nir_def_init(&sel->instr, &sel->def, 1, 32);
      sel->src[0].src = nir_src_for_ssa(cond_vec);
      sel->src[0].swizzle[0] = 1; /* .y */
      sel->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 0.125f));
      sel->src[2].src = nir_src_for_ssa(nir_imm_float(&b, -0.125f));
      nir_builder_instr_insert(&b, &sel->instr);
      nir_def *delta = &sel->def;

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
         nir_def *w = nir_fadd(&b, lane, delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

      nir_validate_shader(b.shader, "before vec2 dyn cond");
      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after vec2 dyn cond");
      nir_opt_dce(b.shader);

      bool checked_bcsel = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel) {
               EXPECT_EQ(alu->def.num_components, 1u);
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar cond_s =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               EXPECT_EQ(cond_s.def, cond_vec);
               EXPECT_EQ(cond_s.comp, 1u);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
                  -1.875f);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
                  -2.125f);
               checked_bcsel = true;
            }
         }
      }
      EXPECT_TRUE(checked_bcsel);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, Rewrites4BitIbfeAtMaxFanout4Boundary)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_4x4_fanout4");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *word16 = nir_load_global(&b, 1, 16, base);
   nir_def *word32 = nir_u2u32(&b, word16);

   nir_def *w[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *ext = nir_ibitfield_extract(&b, word32, nir_imm_int(&b, 4 * k),
                                           nir_imm_int(&b, 4));
      w[k] = nir_i2f32(&b, ext);
   }

   /* Fanout == 4 (boundary: still allowed). */
   for (unsigned col = 0; col < 4; ++col) {
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *x = nir_load_global(
            &b, 1, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + k) * 4));
         acc = nir_ffma(&b, x, w[k], acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 256 + col * 4));
   }

   nir_validate_shader(b.shader, "before 4bit fanout4");
   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_validate_shader(b.shader, "after 4bit fanout4");
   nir_opt_dce(b.shader);

   EXPECT_EQ(count_alu_op(b.shader, nir_op_ibitfield_extract), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u8), 2u);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, SkipsHighFanoutMultiColumnLoopAndColdTail)
{
   /* Negative boundary: if any block in the function has fanout == 5 (> 4, e.g.
    * an 8-column FMA main loop), skip the entire function including low-fanout
    * cold remainder blocks so they do not add extra uniforms to the hot loop. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_fanout5_and_tail");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 2), 0);
   nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *delta =
      nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f), nir_imm_float(&b, 0.125f));

   nir_push_if(&b, cond);
   {
      nir_def *grid16 = nir_load_global(&b, 1, 16, base);
      nir_def *grid32 = nir_u2u32(&b, grid16);
      nir_def *w[8];
      for (unsigned k = 0; k < 8; ++k)
         w[k] = nir_fadd(&b, emit_signed_2bit_lane(&b, grid32, 2 * k), delta);

      for (unsigned col = 0; col < 5; ++col) {
         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (unsigned k = 0; k < 8; ++k) {
            nir_def *x = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, base, 64 + (col * 8 + k) * 4));
            acc = nir_ffma(&b, x, w[k], acc);
         }
         nir_store_global(&b, acc, nir_iadd_imm(&b, base, 512 + col * 4));
      }
   }
   nir_push_else(&b, NULL);
   {
      /* Low-fanout (fanout == 1) cold tail block in the same function. */
      nir_def *grid16 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 16));
      nir_def *grid32 = nir_u2u32(&b, grid16);
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *w =
            nir_fadd(&b, emit_signed_2bit_lane(&b, grid32, 2 * k), delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 768 + k * 4));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 1024));
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before fanout5");
   EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishr), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 0u);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, SkipsSinglePairAndPreservesExactAdd)
{
   /* Negative 1: fewer than 2 disjoint pairs (only lanes 0 and 8) must not
    * rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_1pair");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));

      nir_def *l0 = emit_signed_2bit_lane(&b, grid32, 0);
      nir_def *l4 = emit_signed_2bit_lane(&b, grid32, 8);
      nir_store_global(&b, nir_fadd(&b, l0, l4), nir_iadd_imm(&b, base, 64));

      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 0u);
      ralloc_free(b.shader);
   }

   /* Negative 2: exact fadd consumer must NOT fold -bias into delta; instead
    * the exact -2.0f subtraction stays separate before the exact fadd. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_exact_fadd");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *delta = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));

      nir_def *sum = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         unsigned off = (k < 2) ? (2 * k) : (8 + 2 * (k - 2));
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, off);
         b.fp_math_ctrl = nir_fp_exact;
         nir_def *exact_add = nir_fadd(&b, lane, delta);
         b.fp_math_ctrl = nir_fp_fast_math;
         sum = nir_fadd(&b, sum, exact_add);
      }
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after exact fadd");
      nir_opt_dce(b.shader);

      /* All 4 exact adds remain intact plus 4 exact -2.0f subtractions plus 3
       * accumulation adds = 11 fadds (delta was not folded with -2.0f). */
      unsigned exact_adds = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_fadd &&
                   (alu->fp_math_ctrl & nir_fp_exact))
                  exact_adds++;
            }
         }
      }
      EXPECT_EQ(exact_adds, 4u);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, EndToEndG18GCompileAndPackShrinksDotKernel)
{
   auto compile_iq1_dot = [&](bool exact_math) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_iq1_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_u2u64(&b, nir_ishl_imm(&b, gid, 6));
      nir_def *d_f16 =
         nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4), .align_mul = 2);
      nir_def *d = nir_f2f32(&b, d_f16);
      nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
      nir_def *delta = nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f),
                                 nir_imm_float(&b, 0.125f));
      nir_def *acc = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8),
                                     .align_mul = 4);

      nir_def *dot = nullptr;
      for (unsigned g = 0; g < 2; ++g) {
         nir_def *grid16 = nir_load_global(
            &b, 1, 16, nir_iadd_imm(&b, addr, 2 * g), .align_mul = 2);
         nir_def *grid32 = nir_u2u32(&b, grid16);
         nir_def *x0 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, addr, 16 + 32 * g), .align_mul = 16);
         nir_def *x1 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, addr, 32 + 32 * g), .align_mul = 16);
         for (unsigned k = 0; k < 8; ++k) {
            nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
            b.fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
            nir_def *w = nir_fadd(&b, lane, delta);
            nir_def *xf = nir_channel(&b, k < 4 ? x0 : x1, k & 3);
            dot = dot ? nir_ffma(&b, xf, w, dot) : nir_fmul(&b, xf, w);
            b.fp_math_ctrl = nir_fp_fast_math;
         }
      }
      nir_def *res = nir_ffma(&b, d, dot, acc);
      nir_store_global(&b, res, nir_iadd_imm(&b, addr, 96), .align_mul = 4);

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

   EXPECT_LT(compile_iq1_dot(false), compile_iq1_dot(true));
}

} // namespace
