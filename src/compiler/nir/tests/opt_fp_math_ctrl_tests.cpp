/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"
#include "nir_range_analysis.h"

class nir_opt_fp_math_ctrl_test : public nir_test {
protected:
   nir_opt_fp_math_ctrl_test()
      : nir_test::nir_test("nir_opt_fp_math_ctrl_test", MESA_SHADER_COMPUTE)
   {
   }
};

TEST_F(nir_opt_fp_math_ctrl_test, loop_phi_unused_sz)
{
   nir_def *addr = nir_undef(b, 1, 64);
   nir_def *init = nir_load_global(b, 1, 32, addr);
   nir_def *n = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4));
   nir_def *zero = nir_imm_int(b, 0);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr *acc_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr *i_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);

   nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr_add_src(acc_phi, preheader, init);
   nir_phi_instr_add_src(i_phi, preheader, zero);

   nir_def *sample = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 8));
   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *next_acc = nir_fmin(b, &acc_phi->def, sample);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_def *next_i = nir_iadd_imm(b, &i_phi->def, 1);
   nir_break_if(b, nir_ige(b, next_i, n));

   nir_block *last = nir_loop_last_block(loop);
   nir_phi_instr_add_src(acc_phi, last, next_acc);
   nir_phi_instr_add_src(i_phi, last, next_i);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &acc_phi->instr);
   nir_builder_instr_insert(b, &i_phi->instr);
   nir_pop_loop(b, loop);

   /* Consumer after the loop (fabs) does not observe the sign of zero. */
   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *out = nir_fabs(b, next_acc);
   b->fp_math_ctrl = nir_fp_fast_math;
   nir_store_global(b, out, addr);

   ASSERT_TRUE(nir_opt_fp_math_ctrl(b->shader));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(next_acc)));
   nir_validate_shader(b->shader, NULL);
}

TEST_F(nir_opt_fp_math_ctrl_test, loop_phi_observed_sz)
{
   nir_def *addr = nir_undef(b, 1, 64);
   nir_def *init = nir_load_global(b, 1, 32, addr);
   nir_def *n = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4));
   nir_def *zero = nir_imm_int(b, 0);

   nir_loop *loop = nir_push_loop(b);
   nir_phi_instr *acc_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr *i_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);

   nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr_add_src(acc_phi, preheader, init);
   nir_phi_instr_add_src(i_phi, preheader, zero);

   nir_def *sample = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 8));
   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *next_acc = nir_fmin(b, &acc_phi->def, sample);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_def *next_i = nir_iadd_imm(b, &i_phi->def, 1);
   nir_break_if(b, nir_ige(b, next_i, n));

   nir_block *last = nir_loop_last_block(loop);
   nir_phi_instr_add_src(acc_phi, last, next_acc);
   nir_phi_instr_add_src(i_phi, last, next_i);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &acc_phi->instr);
   nir_builder_instr_insert(b, &i_phi->instr);
   nir_pop_loop(b, loop);

   /* Raw global store observes the sign bit of zero through the phi back-edge. */
   nir_store_global(b, &acc_phi->def, addr);

   EXPECT_FALSE(nir_opt_fp_math_ctrl(b->shader));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(next_acc)));
   nir_validate_shader(b->shader, NULL);
}

TEST_F(nir_opt_fp_math_ctrl_test, quad_swap_and_image_store_formats)
{
   nir_def *addr = nir_undef(b, 1, 64);
   nir_def *x = nir_load_global(b, 1, 32, addr);
   nir_def *y = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4));

   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *s_unorm = nir_fadd(b, x, y);
   nir_def *s_r11 = nir_fadd(b, x, y);
   nir_def *s_f16 = nir_fadd(b, x, y);
   nir_def *s_none = nir_fadd(b, x, y);
   nir_def *s_quad_nsz = nir_fadd(b, x, y);
   nir_def *s_quad_sz = nir_fadd(b, x, y);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_def *coord = nir_imm_ivec4(b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(b, 0);
   auto emit_img_store = [&](nir_def *data, enum pipe_format fmt) {
      nir_intrinsic_instr *st = nir_image_store(b, zero, coord, zero, data, zero);
      nir_intrinsic_set_image_dim(st, GLSL_SAMPLER_DIM_2D);
      nir_intrinsic_set_format(st, fmt);
      nir_intrinsic_set_src_type(st, nir_type_float32);
   };
   emit_img_store(s_unorm, PIPE_FORMAT_R8G8B8A8_UNORM);
   emit_img_store(s_r11, PIPE_FORMAT_R11G11B10_FLOAT);
   emit_img_store(s_f16, PIPE_FORMAT_R16G16B16A16_FLOAT);
   emit_img_store(s_none, PIPE_FORMAT_NONE);

   nir_def *q_nsz = nir_quad_swap_horizontal(b, s_quad_nsz);
   nir_store_global(b, nir_fabs(b, q_nsz), nir_iadd_imm(b, addr, 16));

   nir_def *q_sz = nir_quad_swap_horizontal(b, s_quad_sz);
   nir_store_global(b, q_sz, nir_iadd_imm(b, addr, 20));

   ASSERT_TRUE(nir_opt_fp_math_ctrl(b->shader));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_unorm)));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_r11)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_f16)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_none)));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_quad_nsz)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s_quad_sz)));
   nir_validate_shader(b->shader, NULL);
}

TEST_F(nir_opt_fp_math_ctrl_test, fdiv_divisor_and_fmin_fmax_agx_fp_class)
{
   nir_def *addr = nir_undef(b, 1, 64);
   nir_def *a = nir_load_global(b, 1, 32, addr);
   nir_def *d = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4));

   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *num1 = nir_fadd(b, a, a);
   nir_def *den_nz = nir_fmax_agx(b, d, nir_imm_float(b, 1.0f));
   nir_def *q1 = nir_fdiv(b, num1, den_nz);

   nir_def *num2 = nir_fadd(b, a, a);
   nir_def *den_z = nir_fadd(b, d, d);
   nir_def *q2 = nir_fdiv(b, num2, den_z);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_store_global(b, nir_fabs(b, q1), nir_iadd_imm(b, addr, 8));
   nir_store_global(b, nir_fabs(b, q2), nir_iadd_imm(b, addr, 12));

   nir_fp_analysis_state fp_state = nir_create_fp_analysis_state(b->impl);
   fp_class_mask cls = nir_analyze_fp_class(&fp_state, den_nz);
   EXPECT_EQ(cls & (FP_CLASS_ANY_ZERO | FP_CLASS_ANY_NEG | FP_CLASS_NAN), 0u);
   nir_free_fp_analysis_state(&fp_state);

   ASSERT_TRUE(nir_opt_fp_math_ctrl(b->shader));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(q1)));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(num1)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(q2)));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(num2)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(den_z)));
   nir_validate_shader(b->shader, NULL);
}

TEST_F(nir_opt_fp_math_ctrl_test, nsz_fdiv_and_fneg_preserve_producer_sz)
{
   nir_def *addr = nir_undef(b, 1, 64);
   nir_def *a = nir_load_global(b, 1, 32, addr);
   nir_def *c = nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, 4));

   b->fp_math_ctrl = nir_fp_preserve_signed_zero;
   nir_def *m_div = nir_fmax(b, a, c);
   nir_def *m_neg = nir_fmax(b, a, c);
   nir_def *m_neg_unused = nir_fmax(b, a, c);
   b->fp_math_ctrl = nir_fp_fast_math;

   /* nsz fdiv still turns +-0.0 divisor into +-inf. */
   nir_def *inv = nir_fdiv(b, nir_imm_float(b, 1.0f), m_div);
   nir_store_global(b, inv, nir_iadd_imm(b, addr, 8));

   /* nsz fneg feeding a bitwise sign check observes the sign of zero. */
   nir_def *neg_obs = nir_fneg(b, m_neg);
   nir_store_global(b, nir_iand_imm(b, neg_obs, 0x80000000u),
                    nir_iadd_imm(b, addr, 12));

   /* nsz fneg feeding fabs does NOT observe the sign of zero. */
   nir_def *neg_abs = nir_fabs(b, nir_fneg(b, m_neg_unused));
   nir_store_global(b, neg_abs, nir_iadd_imm(b, addr, 16));

   ASSERT_TRUE(nir_opt_fp_math_ctrl(b->shader));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(m_div)));
   EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(m_neg)));
   EXPECT_FALSE(nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(m_neg_unused)));
   nir_validate_shader(b->shader, NULL);
}
