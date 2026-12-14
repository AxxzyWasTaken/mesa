/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

static void
clean_nir(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "affine_iv_sr test");
}

static nir_loop *
find_first_loop_in_list(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_loop *found = find_first_loop_in_list(&nif->then_list);
         if (found)
            return found;
         found = find_first_loop_in_list(&nif->else_list);
         if (found)
            return found;
      }
   }
   return NULL;
}

static nir_loop *
find_first_loop(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   return find_first_loop_in_list(&impl->body);
}

static nir_if *
find_first_if(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static unsigned
count_loop_phis(nir_loop *loop)
{
   unsigned n = 0;
   nir_block *header = nir_loop_first_block(loop);
   nir_foreach_phi(phi, header)
      n++;
   return n;
}

static unsigned
count_loop_alu(nir_loop *loop, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_loop_alu_total(nir_loop *loop)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu)
            n++;
      }
   }
   return n;
}

/* Full IV replacement with positive constant scale, bounds test, and post-loop
 * exit use: zero extra phis, in-loop scale/bias eliminated, bounds test
 * transformed, and post-loop iv recovered outside the loop. */
TEST(AffineIvSr, FullReplacementPositiveConstScaleWithBoundsAndExitUse)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "const_sr");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 4);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, init);
   nir_def *iv = &iv_phi->def;

   nir_def *t0 = iv;
   nir_def *t1 = nir_fadd(&b, iv, dx);
   nir_def *t2 = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
   nir_def *t3 = nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), iv);

   nir_def *u0 = nir_ffma(&b, t0, nir_imm_float(&b, 2.0f), bias);
   nir_def *u1 = nir_ffma(&b, t1, nir_imm_float(&b, 2.0f), bias);
   nir_def *u2 = nir_ffma(&b, t2, nir_imm_float(&b, 2.0f), bias);
   nir_def *u3 = nir_ffma(&b, t3, nir_imm_float(&b, 2.0f), bias);

   nir_store_global(&b, nir_vec4(&b, u0, u1, u2, u3), ptr, .align_mul = 16);

   nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), iv);
   nir_def *diff = nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f));
   nir_def *adiff = nir_fabs(&b, diff);
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, in_bounds));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit use of original iv. */
   nir_def *exit_val = nir_ffma(&b, nir_imm_float(&b, 0.25f), dx, iv);
   nir_store_global(&b, exit_val, ptr, .align_mul = 4);

   clean_nir(b.shader);
   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   /* Zero extra loop phis: original iv phi was fully replaced. */
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   /* Bounds test |u - u_mid| < u_half rewritten to u_lo < u && u < u_hi (no fabs). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);
   /* All 4 tap ffmas (a * t_k + b) are gone inside the loop. */
   EXPECT_LT(count_loop_alu_total(post_loop), alu_before - 3u);
   /* 3 ffmas remain in loop: t2, t3, latch (down from 7). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_ffma), 3u);

   ralloc_free(b.shader);
}

/* Z-bias folding: bias - (z + k*dz) -> z_b + k*(-dz) with zero extra phis and
 * bias no longer referenced inside the loop. */
TEST(AffineIvSr, ZBiasFoldingStandaloneFourTaps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "zbias");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *z_init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dz = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z_init);
   nir_def *z = &z_phi->def;

   nir_def *z1 = nir_fadd(&b, z, dz);
   nir_def *z2 = nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z);
   nir_def *z3 = nir_ffma(&b, dz, nir_imm_float(&b, 3.0f), z);

   nir_def *d0 = nir_fadd(&b, bias, nir_fneg(&b, z));
   nir_def *d1 = nir_fadd(&b, bias, nir_fneg(&b, z1));
   nir_def *d2 = nir_fadd(&b, bias, nir_fneg(&b, z2));
   nir_def *d3 = nir_fadd(&b, bias, nir_fneg(&b, z3));

   nir_store_global(&b, nir_vec4(&b, d0, d1, d2, d3), ptr, .align_mul = 16);

   nir_def *z_next = nir_ffma(&b, dz, nir_imm_float(&b, 4.0f), z);
   nir_push_if(&b, nir_flt(&b, d3, nir_imm_float(&b, 0.0f)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop use of z recovers via bias - z_b. */
   nir_store_global(&b, z, ptr, .align_mul = 4);

   clean_nir(b.shader);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   /* No fneg inside loop anymore (all 4 bias - z_k folded into z_b IV). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fneg), 0u);
   /* Only 1 fadd in loop (z_b + dz_b; down from 5). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fadd), 1u);

   ralloc_free(b.shader);
}

/* HeavyMarch 4-tap pattern: uniform affine bcsel + runtime uniform scale on x,
 * runtime uniform scale on y, Z-bias on z, bounds tests on x/y, post-loop hit
 * computation on x/y. */
TEST(AffineIvSr, HeavyMarchFourTapPattern)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "march");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x_init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y_init = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z_init = nir_u2f32(&b, nir_channel(&b, lid, 2));
   nir_def *dx = nir_fmul_imm(&b, x_init, 0.01f);
   nir_def *dy = nir_fmul_imm(&b, y_init, 0.01f);
   nir_def *dz = nir_fmul_imm(&b, z_init, 0.01f);
   nir_def *z_bias = nir_fneg(&b, nir_fmax(&b, nir_fabs(&b, dz), nir_imm_float(&b, 1e-4f)));

   nir_def *u_flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x_init);

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y_init);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z_init);

   nir_def *x = &x_phi->def;
   nir_def *y = &y_phi->def;
   nir_def *z = &z_phi->def;

   /* Uniform preamble loads inside loop header, matching HeavyMarch. */
   nir_def *u_xoff = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *u_uv_scale = nir_load_preamble(&b, 4, 32, .base = 8);
   nir_def *sx = nir_channel(&b, u_uv_scale, 2);
   nir_def *sy = nir_channel(&b, u_uv_scale, 3);

   nir_def *xs[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x),
      nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x),
   };
   nir_def *ys[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_ffma(&b, dy, nir_imm_float(&b, 2.0f), y),
      nir_ffma(&b, dy, nir_imm_float(&b, 3.0f), y),
   };
   nir_def *zs[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z),
      nir_ffma(&b, dz, nir_imm_float(&b, 3.0f), z),
   };

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xh = nir_fmul_imm(&b, nir_fadd(&b, xs[k], u_xoff), 0.5f);
      nir_def *xsel = nir_bcsel(&b, u_flag, xs[k], xh);
      nir_def *u = nir_fmul(&b, sx, xsel);
      nir_def *v = nir_fmul(&b, sy, ys[k]);
      nir_def *zb = nir_fadd(&b, z_bias, nir_fneg(&b, zs[k]));
      acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, u, v), zb));
   }
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
   nir_def *y_next = nir_ffma(&b, dy, nir_imm_float(&b, 4.0f), y);
   nir_def *z_next = nir_ffma(&b, dz, nir_imm_float(&b, 4.0f), z);

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, x_ok, y_ok)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit uses of x and y (hit coordinate). */
   nir_def *hx = nir_ffma(&b, nir_imm_float(&b, 1.0f), dx, x);
   nir_def *hy = nir_ffma(&b, nir_imm_float(&b, 1.0f), dy, y);
   nir_store_global(&b, nir_vec2(&b, hx, hy), ptr, .align_mul = 8);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean_nir(b.shader);

   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));
   unsigned fmul_before = count_loop_alu(find_first_loop(b.shader), nir_op_fmul);
   EXPECT_GE(fmul_before, 12u);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *guard = find_first_if(b.shader);
   ASSERT_NE(guard, nullptr);
   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(guard->condition.ssa->divergent);

   nir_loop *post_loop = find_first_loop_in_list(&guard->then_list);
   ASSERT_NE(post_loop, nullptr);
   nir_loop *fallback_loop = find_first_loop_in_list(&guard->else_list);
   ASSERT_NE(fallback_loop, nullptr);
   /* Zero extra loop phis in BOTH fast loop and cold fallback! */
   EXPECT_EQ(count_loop_phis(post_loop), 3u);
   EXPECT_EQ(count_loop_phis(fallback_loop), 3u);
   /* Bounds rewritten to u_lo < u && u < u_hi: zero fabs inside fast loop. */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);
   /* All 12 in-loop fmuls (4*k_mul + 4*sx + 4*sy) are completely eliminated! */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fmul), 0u);
   /* Net loop ALU drops substantially (at least 14 ops/iter). */
   EXPECT_LE(count_loop_alu_total(post_loop), alu_before - 14u);

   ralloc_free(b.shader);
}

/* Exact / no_contract / preserve_signed_zero FP ops must never be transformed. */
TEST(AffineIvSr, RejectsExactAndStrictFpOps)
{
   const uint32_t strict_ctrls[] = {
      nir_fp_exact,
      nir_fp_no_contract,
      nir_fp_preserve_signed_zero,
      nir_fp_preserve_inf,
      nir_fp_preserve_nan,
   };

   for (uint32_t ctrl : strict_ctrls) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "exact");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      b.fp_math_ctrl = ctrl;
      nir_def *u0 = nir_fmul_imm(&b, iv, 2.0f);
      nir_def *u1 = nir_fmul_imm(&b, nir_fadd(&b, iv, dx), 2.0f);
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);
      nir_def *iv_next = nir_fadd(&b, iv, dx);
      nir_push_if(&b, nir_flt(&b, iv_next, nir_imm_float(&b, 10.0f)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      ralloc_free(b.shader);
   }
}

/* Real HeavyMarch pre-FMA-fusion 4-tap inner loop (cs-9b305065):
 * At the point agx_nir_opt_affine_iv_sr runs (right after
 * agx_nir_opt_uniform_affine_bcsel, before agx_nir_fuse_algebraic_late),
 * latch updates are unfused `fadd(iv, fmul(dz, 4.0))` in a non-header latch
 * block after an early-break `if`, and taps 2/3 are unfused
 * `fadd(iv, fmul(dz, 2.0/3.0))`. All 3 IVs (x, y, z) must still transform! */
TEST(AffineIvSr, HeavyMarchPreFmaUnfusedFourTapLoop)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "hm_unfused");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y0 = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z0 = nir_u2f32(&b, nir_channel(&b, lid, 2));
   nir_def *dx = nir_fmul_imm(&b, x0, 0.01f);
   nir_def *dy = nir_fmul_imm(&b, y0, 0.01f);
   nir_def *dz = nir_fmul_imm(&b, z0, 0.01f);
   nir_def *bias = nir_fneg(&b, nir_fmax(&b, nir_fmul_imm(&b, nir_fabs(&b, dz), 2.0f),
                                         nir_imm_float(&b, 1e-8f)));
   nir_def *flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *off_x = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *scales = nir_load_preamble(&b, 4, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 12);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x0);
   nir_def *x = &x_phi->def;

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y0);
   nir_def *y = &y_phi->def;

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z0);
   nir_def *z = &z_phi->def;

   /* Unfused taps: iv, iv + d, iv + (d * 2.0), iv + (d * 3.0). */
   nir_def *tx[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 2.0f)),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 3.0f)),
   };
   nir_def *ty[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 2.0f)),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 3.0f)),
   };
   nir_def *tz[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 2.0f)),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 3.0f)),
   };

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xb = nir_bcsel(&b, flag, tx[k],
                              nir_fmul_imm(&b, nir_fadd(&b, tx[k], off_x), 0.5f));
      nir_def *u = nir_fmul(&b, nir_channel(&b, scales, 2), xb);
      nir_def *v = nir_fmul(&b, nir_channel(&b, scales, 3), ty[k]);
      nir_def *zb = nir_fadd(&b, bias, nir_fneg(&b, tz[k]));
      acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, u, v), zb));
   }
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   /* Early break splits latch updates into a non-header block (like b18). */
   nir_push_if(&b, nir_flt(&b, nir_fabs(&b, acc), nir_imm_float(&b, 0.01f)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Unfused latch updates `iv + fmul(d, 4.0)` in the non-header latch block! */
   nir_def *x_next = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 4.0f));
   nir_def *y_next = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 4.0f));
   nir_def *z_next = nir_fadd(&b, z, nir_fmul_imm(&b, dz, 4.0f));

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, x_ok, y_ok)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit uses of x and y (hit coordinate, distinct from tap 1 so
    * nir_opt_cse doesn't alias the exit expression with tx[1]). */
   nir_def *hx = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 0.5f));
   nir_def *hy = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 0.5f));
   nir_store_global(&b, nir_vec2(&b, hx, hy), ptr, .align_mul = 8);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean_nir(b.shader);

   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *guard = find_first_if(b.shader);
   ASSERT_NE(guard, nullptr);
   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(guard->condition.ssa->divergent);

   nir_loop *post_loop = find_first_loop_in_list(&guard->then_list);
   ASSERT_NE(post_loop, nullptr);
   /* Zero extra loop phis (u_phi, v_phi, zb_phi only). */
   EXPECT_EQ(count_loop_phis(post_loop), 3u);
   /* Only the early-break fabs(acc) remains; both bounds fabs are eliminated. */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 1u);
   /* No in-loop fneg remains (Z-bias folded onto -dz) and loop ALU drops sharply! */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fneg), 0u);
   EXPECT_LE(count_loop_alu_total(post_loop), alu_before - 12u);

   ralloc_free(b.shader);
}

/* Negative, zero, Inf, and NaN constant scales must be rejected. */
TEST(AffineIvSr, RejectsNegativeAndZeroScale)
{
   const float bad_scales[] = {0.0f, -0.0f, -2.0f, INFINITY, NAN};

   for (float scale : bad_scales) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "bad");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *t1 = nir_fadd(&b, iv, dx);
      nir_def *u0 = nir_fmul_imm(&b, iv, scale);
      nir_def *u1 = nir_fmul_imm(&b, t1, scale);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_fadd(&b, iv, dx);
      nir_def *in_bounds = nir_flt(
         &b, nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f))),
         nir_imm_float(&b, 0.5f));
      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      ralloc_free(b.shader);
   }
}

/* Countdown loop counter optimization: i = 0; i += 4; i < u_max_steps becomes
 * rem = u_max_steps; rem -= 4; 4 < rem, eliminating the uniform bound from
 * inside the loop. Non-power-of-two steps, non-zero inits, and inline bounds
 * <= 255 are left untouched. */
TEST(AffineIvSr, CountdownLoopCounterEliminatesUniformBound)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "countdown");
   nir_def *u_max =
      nir_umin(&b, nir_load_preamble(&b, 1, 32, .base = 0), nir_imm_int(&b, 1024));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);

   nir_store_global(&b, nir_imm_int(&b, 1), ptr, .align_mul = 4);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
   nir_def *keep_going = nir_ult(&b, i_next, u_max);
   nir_push_if(&b, nir_inot(&b, keep_going));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   clean_nir(b.shader);
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_isub), 1u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_ult), 1u);

   /* Verify u_max is no longer referenced inside the loop body. */
   nir_foreach_block_in_cf_node(blk, &post_loop->cf_node) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_phi)
            continue;
         nir_foreach_src(instr, [](nir_src *src, void *data) {
            EXPECT_NE(src->ssa, data);
            return true;
         }, u_max);
      }
   }

   /* Verify exact iteration count equivalence for N in {0, 1, 4, 5, 8, 9, 64}. */
   for (uint32_t n : {0u, 1u, 4u, 5u, 8u, 9u, 64u}) {
      uint32_t orig_iters = 0, i = 0;
      do {
         orig_iters++;
         i += 4;
      } while (i < n);

      uint32_t cd_iters = 0, rem = n;
      bool cont;
      do {
         cd_iters++;
         cont = 4u < rem;
         rem -= 4u;
      } while (cont);
      EXPECT_EQ(cd_iters, orig_iters) << "N=" << n;
   }
   ralloc_free(b.shader);

   /* Negative cases: non-power-of-two step (3), non-zero init (4), inline bound (64). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cd_reject");
      nir_def *n_max = mode == 2 ? nir_imm_int(&nb, 64)
                                 : nir_load_preamble(&nb, 1, 32, .base = 0);
      nir_def *nptr = nir_load_preamble(&nb, 1, 64, .base = 2);

      nir_def *ninit = nir_imm_int(&nb, mode == 1 ? 4 : 0);
      nir_block *npre = nir_cursor_current_block(nb.cursor);
      nir_loop *nloop = nir_push_loop(&nb);
      nir_block *nhdr = nir_loop_first_block(nloop);

      nir_phi_instr *p = nir_phi_instr_create(nb.shader);
      nir_def_init(&p->instr, &p->def, 1, 32);
      nir_phi_instr_add_src(p, npre, ninit);

      nir_store_global(&nb, nir_imm_int(&nb, 1), nptr, .align_mul = 4);
      nir_def *inext = nir_iadd_imm(&nb, &p->def, mode == 0 ? 3 : 4);
      nir_push_if(&nb, nir_inot(&nb, nir_ult(&nb, inext, n_max)));
      nir_jump(&nb, nir_jump_break);
      nir_pop_if(&nb, NULL);

      nir_phi_instr_add_src(p, nir_cursor_current_block(nb.cursor), inext);
      nir_instr_insert(nir_before_block(nhdr), &p->instr);
      nir_pop_loop(&nb, nloop);

      clean_nir(nb.shader);
      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(nb.shader)) << "mode=" << mode;
      ralloc_free(nb.shader);
   }
}

/* Pressure gate on do_derived: a divergent runtime scale (unversionable)
 * succeeds when loop pressure has headroom, but is strictly rejected near an
 * occupancy cliff so derived IVs never cross an occupancy boundary. */
TEST(AffineIvSr, DerivedIvPressureGateBlocksOccupancyCliff)
{
   for (bool high_pressure : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         high_pressure ? "derived_cliff" : "derived_ok");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fmul_imm(&b, x0, 0.01f);
      /* Divergent runtime scale -> cannot uniform-version, must test do_derived. */
      nir_def *div_scale = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      /* Create live-through divergent values across the loop: 56 scalars = 112
       * halves (+ 6 halves loop state + 8 reserve = 126 -> 128-half t832 cliff). */
      const unsigned n_live = high_pressure ? 56u : 4u;
      nir_def *live[64];
      nir_def *cur = x0;
      for (unsigned i = 0; i < n_live; ++i) {
         cur = nir_fadd_imm(&b, nir_fmul(&b, cur, div_scale), (float)(i + 1));
         live[i] = cur;
      }

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
      nir_phi_instr_add_src(x_phi, pre, x0);
      nir_def *x = &x_phi->def;

      nir_def *u0 = nir_fmul(&b, div_scale, x);
      nir_def *u1 = nir_fmul(&b, div_scale, nir_fadd(&b, x, dx));
      nir_def *u2 = nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x));
      nir_def *u3 = nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x));
      nir_store_global(&b, nir_vec4(&b, u0, u1, u2, u3), ptr, .align_mul = 16);

      nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
      nir_def *x_ok = nir_flt(
         &b, nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f))),
         nir_imm_float(&b, 0.5f));
      nir_push_if(&b, nir_inot(&b, x_ok));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(x_phi, nir_cursor_current_block(b.cursor), x_next);
      nir_instr_insert(nir_before_block(header), &x_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *sum = x;
      for (unsigned i = 0; i < n_live; ++i)
         sum = nir_fadd(&b, sum, live[i]);
      nir_store_global(&b, sum, ptr, .align_mul = 4);

      clean_nir(b.shader);
      bool changed = agx_nir_opt_affine_iv_sr(b.shader);
      clean_nir(b.shader);

      if (high_pressure) {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 1u);
      } else {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 2u);
      }
      ralloc_free(b.shader);
   }
}

/* End-to-end AGX3B compile of a HeavyMarch-shaped shader under high
 * ambient register pressure (~92 live-through halves + 4-tap march loop with
 * runtime uniform scales, Z-bias, bounds tests, countdown counter, exit phi,
 * and post-loop hit reconstruction using dx/dy): uniform-guarded full IV
 * replacement + dz recovery must keep nr_gprs <= 128 (t832, 0 spills). */
TEST(AffineIvSr, HeavyMarchHighPressureStaysWithin128HalvesAgx3bCompile)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "hm_agx3b_occ");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *u_flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *u_xoff = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *u_scales = nir_load_preamble(&b, 4, 32, .base = 20);
   nir_def *u_max = nir_load_preamble(&b, 1, 32, .base = 28);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 30);

   nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y0 = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z0 = nir_u2f32(&b, nir_channel(&b, lid, 2));
   /* Independent scalar per-lane ray direction (like HeavyMarch's %452/%453/%454),
    * not a constant multiple of (x0, y0, z0) and not tied to a live vec4. */
   nir_def *lane_off = nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 4));
   nir_def *ray = nir_load_global(&b, 4, 32, nir_iadd(&b, ptr, lane_off),
                                  .align_mul = 16);
   nir_def *inv_len = nir_frsq(&b, nir_fadd_imm(&b, nir_channel(&b, ray, 3), 1.0f));
   nir_def *dx = nir_fmul(&b, nir_channel(&b, ray, 0), inv_len);
   nir_def *dy = nir_fmul(&b, nir_channel(&b, ray, 1), inv_len);
   nir_def *dz = nir_fmul(&b, nir_channel(&b, ray, 2), inv_len);
   nir_def *bias = nir_fneg(
      &b, nir_fmax(&b, nir_fmul_imm(&b, nir_fabs(&b, dz), 2.0f),
                   nir_imm_float(&b, 1e-8f)));

   /* Hold 43 non-rematerializable divergent scalars (86 halves) live across the
    * inner loop so baseline sits right at the 128-half t832 cliff (~124-127h),
    * matching HeavyMarch's g=127 baseline where do_derived blew up to g=159. */
   const unsigned n_live = 43u;
   nir_def *live[48];
   nir_def *acc_live = nir_fadd(&b, inv_len, x0);
   for (unsigned i = 0; i < n_live; ++i) {
      acc_live = nir_ffma(&b, acc_live, y0,
                          nir_load_preamble(&b, 1, 32, .base = (int)(34 + 2 * i)));
      live[i] = acc_live;
   }

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *c_false = nir_imm_false(&b);
   nir_def *c_true = nir_imm_true(&b);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x0);

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y0);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z0);

   nir_def *x = &x_phi->def;
   nir_def *y = &y_phi->def;
   nir_def *z = &z_phi->def;

   nir_def *tx[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 2.0f)),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 3.0f)),
   };
   nir_def *ty[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 2.0f)),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 3.0f)),
   };
   nir_def *tz[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 2.0f)),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 3.0f)),
   };

   nir_def *d_min = nir_imm_float(&b, 1e10f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xb = nir_bcsel(&b, u_flag, tx[k],
                              nir_fmul_imm(&b, nir_fadd(&b, tx[k], u_xoff), 0.5f));
      nir_def *u = nir_fmul(&b, nir_channel(&b, u_scales, 2), xb);
      nir_def *v = nir_fmul(&b, nir_channel(&b, u_scales, 3), ty[k]);
      nir_def *zb = nir_fadd(&b, bias, nir_fneg(&b, tz[k]));
      nir_def *d = nir_fabs(&b, nir_ffma(&b, u, v, zb));
      d_min = nir_fmin(&b, d_min, d);
   }

   nir_if *hit_if = nir_push_if(&b, nir_flt(&b, d_min, nir_imm_float(&b, 0.01f)));
   nir_block *hit_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, hit_if);

   nir_def *x_next = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 4.0f));
   nir_def *y_next = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 4.0f));
   nir_def *z_next = nir_fadd(&b, z, nir_fmul_imm(&b, dz, 4.0f));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
   nir_def *i_ok = nir_ult(&b, i_next, u_max);

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_if *oob_if = nir_push_if(
      &b, nir_inot(&b, nir_iand(&b, y_ok, nir_iand(&b, i_ok, x_ok))));
   nir_block *oob_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, oob_if);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Exit phi like HeavyMarch's %554 (hit vs miss) + post-loop dx/dy hit coord. */
   nir_block *after = nir_cursor_current_block(b.cursor);
   nir_phi_instr *miss_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&miss_phi->instr, &miss_phi->def, 1, 1);
   nir_phi_instr_add_src(miss_phi, hit_brk, c_false);
   nir_phi_instr_add_src(miss_phi, oob_brk, c_true);
   nir_instr_insert(nir_before_block(after), &miss_phi->instr);
   b.cursor = nir_after_phis(after);

   nir_def *k_hit = nir_bcsel(&b, nir_flt(&b, d_min, nir_imm_float(&b, 0.005f)),
                              nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.5f));
   nir_def *hx = nir_bcsel(&b, &miss_phi->def, x0, nir_ffma(&b, k_hit, dx, x));
   nir_def *hy = nir_bcsel(&b, &miss_phi->def, y0, nir_ffma(&b, k_hit, dy, y));
   nir_def *out = nir_fadd(&b, hx, hy);
   for (unsigned i = 0; i < n_live; ++i)
      out = nir_fadd(&b, out, live[i]);
   nir_store_global(&b, out, ptr, .align_mul = 4);

   agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3B);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16G;
   key.has_scratch = true;
   key.optional_spills = true;
   key.max_scratch_B = 4096;
   key.reserved_preamble = 140;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   EXPECT_LE(part.info.nr_gprs, 128u);
   EXPECT_GE(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             832u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

/* Multi-exit hit/miss loop: when an IV's post-loop use is masked away by
 * `bcsel(miss, fallback, expr(iv))` on the miss exit (which sits after the IV
 * update), route the IV's post-loop use through an exit phi taking `iv_next`
 * on the miss edge so `iv` dies at its update and needs no latch phi copy.
 * When `iv` IS observed on the miss edge, leave its post-loop uses alone. */
TEST(AffineIvSr, PrunesDeadOnMissHeaderIvExit)
{
   for (bool observe_on_miss : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dead-on-miss-iv");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x0 = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *dx = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *c_false = nir_imm_false(&b);
      nir_def *c_true = nir_imm_true(&b);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_cursor_current_block(b.cursor);

      nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
      nir_phi_instr_add_src(x_phi, pre, x0);
      nir_def *x = &x_phi->def;

      nir_def *val = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);
      nir_if *hit_if = nir_push_if(&b, nir_flt(&b, nir_fadd(&b, x, val),
                                               nir_imm_float(&b, 0.1f)));
      nir_block *hit_brk = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, hit_if);

      nir_def *x_next = nir_fadd(&b, x, dx);
      nir_if *miss_if =
         nir_push_if(&b, nir_fge(&b, x_next, nir_imm_float(&b, 10.0f)));
      nir_block *miss_brk = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, miss_if);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(x_phi, latch, x_next);
      nir_instr_insert(nir_before_block(header), &x_phi->instr);
      nir_pop_loop(&b, loop);

      nir_block *after = nir_cursor_current_block(b.cursor);
      nir_phi_instr *miss_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&miss_phi->instr, &miss_phi->def, 1, 1);
      nir_phi_instr_add_src(miss_phi, hit_brk, c_false);
      nir_phi_instr_add_src(miss_phi, miss_brk, c_true);
      nir_instr_insert(nir_before_block(after), &miss_phi->instr);
      b.cursor = nir_after_phis(after);

      nir_def *hit_expr = nir_fmul_imm(&b, x, 2.0f);
      nir_def *miss_expr = observe_on_miss ? nir_fadd_imm(&b, x, 1.0f) : x0;
      nir_def *out = nir_bcsel(&b, &miss_phi->def, miss_expr, hit_expr);
      nir_store_global(&b, out, ptr, .align_mul = 4);

      bool progress = agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "after dead-on-miss-iv");
      EXPECT_EQ(progress, !observe_on_miss);

      unsigned exit_iv_phis = 0;
      nir_foreach_phi(phi, after) {
         if (phi == miss_phi)
            continue;
         bool saw_hit_x = false, saw_miss_next = false;
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->pred == hit_brk && psrc->src.ssa == x)
               saw_hit_x = true;
            if (psrc->pred == miss_brk && psrc->src.ssa == x_next)
               saw_miss_next = true;
         }
         if (saw_hit_x && saw_miss_next)
            exit_iv_phis++;
      }
      EXPECT_EQ(exit_iv_phis, observe_on_miss ? 0u : 1u);
      ralloc_free(b.shader);
   }
}

/* Uses of iv and step inside a hit-exit break block execute at most once when
 * leaving the loop and must be classified as exit uses rather than blocking
 * Step 4 uniform-guarded full IV replacement. */
TEST(AffineIvSr, BreakBlockExitUseAllowsUniformGuardedFullReplacement)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "break_exit_full_sr");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x_init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y_init = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *dx = nir_fadd(&b, x_init, nir_imm_float(&b, 0.125f));
   nir_def *dy = nir_fadd(&b, y_init, nir_imm_float(&b, 0.25f));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x_pre = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *x_s0 = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *x_s1 = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *y_s0 = nir_load_preamble(&b, 1, 32, .base = 10);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   /* Put y first (4 ops/iter) and x second (12 ops/iter). */
   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y_init);
   nir_def *y = &y_phi->def;

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x_init);
   nir_def *x = &x_phi->def;

   nir_def *xt0 = x;
   nir_def *xt1 = nir_fadd(&b, x, dx);
   nir_def *xt2 = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x);
   nir_def *xt3 = nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x);

   nir_def *ux0 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt0, x_pre), x_s0));
   nir_def *ux1 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt1, x_pre), x_s0));
   nir_def *ux2 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt2, x_pre), x_s0));
   nir_def *ux3 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt3, x_pre), x_s0));

   nir_def *yt0 = y;
   nir_def *yt1 = nir_fadd(&b, y, dy);
   nir_def *yt2 = nir_ffma(&b, dy, nir_imm_float(&b, 2.0f), y);
   nir_def *yt3 = nir_ffma(&b, dy, nir_imm_float(&b, 3.0f), y);

   nir_def *uy0 = nir_fmul(&b, yt0, y_s0);
   nir_def *uy1 = nir_fmul(&b, yt1, y_s0);
   nir_def *uy2 = nir_fmul(&b, yt2, y_s0);
   nir_def *uy3 = nir_fmul(&b, yt3, y_s0);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, ux0, ux1), nir_fadd(&b, ux2, ux3));
   sum = nir_fadd(&b, sum, nir_fadd(&b, nir_fadd(&b, uy0, uy1), nir_fadd(&b, uy2, uy3)));

   nir_def *hit = nir_flt(&b, sum, nir_imm_float(&b, 0.5f));
   nir_push_if(&b, hit);
   nir_def *hit_x = nir_ffma(&b, sum, dx, x);
   nir_def *hit_y = nir_ffma(&b, sum, dy, y);
   nir_block *hit_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
   nir_def *y_next = nir_ffma(&b, dy, nir_imm_float(&b, 4.0f), y);
   nir_def *xdiff = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *ydiff = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *bx = nir_flt(&b, xdiff, nir_imm_float(&b, 0.5f));
   nir_def *by = nir_flt(&b, ydiff, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, bx, by)));
   nir_block *miss_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_pop_loop(&b, loop);

   nir_block *after = nir_cursor_current_block(b.cursor);
   nir_phi_instr *out_x = nir_phi_instr_create(b.shader);
   nir_def_init(&out_x->instr, &out_x->def, 1, 32);
   nir_phi_instr_add_src(out_x, hit_brk, hit_x);
   nir_phi_instr_add_src(out_x, miss_brk, x_init);
   nir_instr_insert(nir_before_block(after), &out_x->instr);

   nir_phi_instr *out_y = nir_phi_instr_create(b.shader);
   nir_def_init(&out_y->instr, &out_y->def, 1, 32);
   nir_phi_instr_add_src(out_y, hit_brk, hit_y);
   nir_phi_instr_add_src(out_y, miss_brk, y_init);
   nir_instr_insert(nir_before_block(after), &out_y->instr);

   b.cursor = nir_after_block(after);
   nir_store_global(&b, nir_vec2(&b, &out_x->def, &out_y->def), ptr, .align_mul = 8);
   nir_validate_shader(b.shader, "before break-exit full sr");

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *ver_if = find_first_if(b.shader);
   ASSERT_NE(ver_if, nullptr);
   nir_loop *fast_loop = find_first_loop_in_list(&ver_if->then_list);
   ASSERT_NE(fast_loop, nullptr);

   /* Both x and y must be full-replaced with zero extra loop phis. */
   EXPECT_EQ(count_loop_phis(fast_loop), 2u);
   /* Bounds fabs must be eliminated inside the fast loop. */
   EXPECT_EQ(count_loop_alu(fast_loop, nir_op_fabs), 0u);
   /* No tap fmuls remain in the fast loop header (recovery fmuls live only in
    * the hit-exit break block). */
   nir_block *fast_hdr = nir_loop_first_block(fast_loop);
   unsigned hdr_fmuls = 0;
   nir_foreach_instr(instr, fast_hdr) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_fmul)
         hdr_fmuls++;
   }
   EXPECT_EQ(hdr_fmuls, 0u);

   /* Original dx/dy must have zero uses in the hot loop header (taps use
    * du/dv), while break-exit uses of dx/dy MUST be kept intact rather than
    * rewritten via lossy du * frcp(scale) for non-unit scales. */
   struct step_use_ctx {
      nir_def *dx;
      nir_def *dy;
      unsigned hdr_dx_uses;
      unsigned hdr_dy_uses;
      unsigned total_dx_uses;
      unsigned total_dy_uses;
   } sctx = {dx, dy, 0, 0, 0, 0};
   auto count_step_src_hdr = [](nir_src *s, void *state) -> bool {
      auto *c = static_cast<step_use_ctx *>(state);
      if (s->ssa == c->dx) c->hdr_dx_uses++;
      if (s->ssa == c->dy) c->hdr_dy_uses++;
      return true;
   };
   auto count_step_src_all = [](nir_src *s, void *state) -> bool {
      auto *c = static_cast<step_use_ctx *>(state);
      if (s->ssa == c->dx) c->total_dx_uses++;
      if (s->ssa == c->dy) c->total_dy_uses++;
      return true;
   };
   nir_foreach_instr(instr, fast_hdr) {
      nir_foreach_src(instr, count_step_src_hdr, &sctx);
   }
   nir_foreach_block_in_cf_node(blk, &fast_loop->cf_node) {
      nir_foreach_instr(instr, blk) {
         nir_foreach_src(instr, count_step_src_all, &sctx);
      }
   }
   EXPECT_EQ(sctx.hdr_dx_uses, 0u);
   EXPECT_EQ(sctx.hdr_dy_uses, 0u);
   EXPECT_EQ(sctx.total_dx_uses, 1u);
   EXPECT_EQ(sctx.total_dy_uses, 1u);

   ralloc_free(b.shader);
}

/* A break inside a nested loop exits only the inner loop, NOT the outer loop.
 * Uses of the outer IV inside an inner-loop break block must remain unhandled
 * in-loop uses and must NOT trigger full replacement of the outer IV. */
TEST(AffineIvSr, NestedLoopBreakDoesNotCountAsOuterExit)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "nested_break_neg");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dx = nir_fadd(&b, init, nir_imm_float(&b, 0.25f));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *outer = nir_push_loop(&b);
   nir_block *outer_hdr = nir_loop_first_block(outer);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, init);
   nir_def *x = &x_phi->def;

   /* One tap so full replace would want to fire if nested break were misclassified. */
   nir_def *u0 = nir_fmul(&b, x, nir_imm_float(&b, 2.0f));
   nir_def *u1 = nir_fmul(&b, nir_fadd(&b, x, dx), nir_imm_float(&b, 2.0f));

   nir_loop *inner = nir_push_loop(&b);
   nir_push_if(&b, nir_flt(&b, u0, u1));
   nir_store_global(&b, x, ptr, .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, inner);

   nir_def *x_next = nir_fadd(&b, x, dx);
   nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 10.0f), x_next));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_instr_insert(nir_before_block(outer_hdr), &x_phi->instr);
   nir_pop_loop(&b, outer);

   nir_validate_shader(b.shader, "before nested break neg");
   agx_nir_opt_affine_iv_sr(b.shader);
   clean_nir(b.shader);

   /* Outer IV x must NOT be full-replaced (the inner-loop store still needs x). */
   nir_loop *outer_after = find_first_loop(b.shader);
   ASSERT_NE(outer_after, nullptr);
   bool found_store_using_phi = false;
   nir_block *hdr_after = nir_loop_first_block(outer_after);
   nir_foreach_block_in_cf_node(blk, &outer_after->cf_node) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global) {
            nir_instr *src_i = nir_def_instr(nir_instr_as_intrinsic(instr)->src[0].ssa);
            if (src_i->type == nir_instr_type_phi && src_i->block == hdr_after)
               found_store_using_phi = true;
         }
      }
   }
   EXPECT_TRUE(found_store_using_phi);
   ralloc_free(b.shader);
}

/* When Step 5 derived-IV fallback is pressure-limited to a single slot, it
 * must sort candidates by descending total_tap_ops so a high-value IV (12 FP
 * ops/iter) wins over an earlier low-value IV (4 ops/iter). */
TEST(AffineIvSr, Step5DerivedIvPrioritizesHigherTapOps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "step5_sort_profit");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *base = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *dy = nir_fadd(&b, dx, nir_imm_float(&b, 0.5f));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   /* Divergent runtime scales force Step 5 derived-IV fallback (Step 4 uniform
    * versioning cannot apply). */
   nir_def *x_pre = nir_fadd(&b, base, nir_imm_float(&b, 1.0f));
   nir_def *x_s0 = nir_fadd(&b, base, nir_imm_float(&b, 2.0f));
   nir_def *x_s1 = nir_fadd(&b, base, nir_imm_float(&b, 3.0f));
   nir_def *y_s0 = nir_fadd(&b, base, nir_imm_float(&b, 4.0f));

   /* Add live-across-loop divergent values so loop_peak sits near the top of
    * the 128h tier (~112h): 1st derived IV (+6h -> +8 reserve = 126h <= 128h)
    * fits, while a 2nd (+12h -> 132h > 128h) would cross the occupancy cliff. */
   nir_def *keep[39];
   for (unsigned i = 0; i < 39; ++i)
      keep[i] = nir_fadd(&b, base, nir_imm_float(&b, (float)(i + 10)));

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   /* Put low-value y (4 ops/iter) FIRST in header phis, high-value x (12 ops/iter) SECOND. */
   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, base);
   nir_def *y = &y_phi->def;

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, base);
   nir_def *x = &x_phi->def;

   nir_def *yt0 = y;
   nir_def *yt1 = nir_fadd(&b, y, dy);
   nir_def *yt2 = nir_ffma(&b, dy, nir_imm_float(&b, 2.0f), y);
   nir_def *yt3 = nir_ffma(&b, dy, nir_imm_float(&b, 3.0f), y);
   nir_def *uy0 = nir_fmul(&b, yt0, y_s0);
   nir_def *uy1 = nir_fmul(&b, yt1, y_s0);
   nir_def *uy2 = nir_fmul(&b, yt2, y_s0);
   nir_def *uy3 = nir_fmul(&b, yt3, y_s0);

   nir_def *xt0 = x;
   nir_def *xt1 = nir_fadd(&b, x, dx);
   nir_def *xt2 = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x);
   nir_def *xt3 = nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x);
   nir_def *ux0 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt0, x_pre), x_s0));
   nir_def *ux1 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt1, x_pre), x_s0));
   nir_def *ux2 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt2, x_pre), x_s0));
   nir_def *ux3 = nir_fmul(&b, x_s1, nir_fmul(&b, nir_fadd(&b, xt3, x_pre), x_s0));

   nir_def *acc = nir_fadd(&b, nir_fadd(&b, ux0, ux1), nir_fadd(&b, ux2, ux3));
   acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, uy0, uy1), nir_fadd(&b, uy2, uy3)));
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
   nir_def *y_next = nir_ffma(&b, dy, nir_imm_float(&b, 4.0f), y);

   /* Keep unhandled in-loop use so neither can full-replace unconditionally. */
   nir_push_if(&b, nir_flt(&b, nir_fadd(&b, x, y), nir_imm_float(&b, 0.0f)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_pop_loop(&b, loop);

   /* Consume all 39 live-across values after the loop so they stay live in loop. */
   nir_def *kacc = keep[0];
   for (unsigned i = 1; i < 39; ++i)
      kacc = nir_fadd(&b, kacc, keep[i]);
   nir_store_global(&b, nir_fadd(&b, kacc, nir_fadd(&b, x, y)), ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "before step5 sort");
   unsigned fmuls_before = count_loop_alu(loop, nir_op_fmul);
   EXPECT_EQ(fmuls_before, 12u);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *loop_after = find_first_loop(b.shader);
   ASSERT_NE(loop_after, nullptr);
   /* Exactly 1 derived IV slot fits (2 orig phis + 1 derived = 3). */
   EXPECT_EQ(count_loop_phis(loop_after), 3u);
   /* High-value x (8 fmuls removed) must win over y (only 4 fmuls removed). */
   EXPECT_EQ(count_loop_alu(loop_after, nir_op_fmul), 4u);

   ralloc_free(b.shader);
}

/* Inside a loop versioned for uniform-guardable IV A, a second IV C whose
 * runtime scale is NOT guarded (here a Z-bias IV full-replaced in Step 3 whose
 * resulting IV u_z is then re-analyzed with divergent scale_c and full-replaced
 * in Step 4 via candidate_can_full_replace_uncond) must NOT trigger frcp-based
 * step recovery for u_z's divergent step. */
TEST(AffineIvSr, StepRecoverySkipsUnguardedIvInVersionedLoop)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "unguarded_step_rec");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init_a = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *init_c = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *da = nir_fadd(&b, init_a, nir_imm_float(&b, 0.25f));
   nir_def *dc = nir_fadd(&b, init_c, nir_imm_float(&b, 0.5f));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *scale_a = nir_load_preamble(&b, 1, 32, .base = 4);
   /* Divergent runtime scale for C's second stage: not Z-bias, not proven pos,
    * not uniform. */
   nir_def *scale_c = nir_u2f32(&b, nir_channel(&b, lid, 2));

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *a_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&a_phi->instr, &a_phi->def, 1, 32);
   nir_phi_instr_add_src(a_phi, pre, init_a);
   nir_def *a = &a_phi->def;

   nir_phi_instr *c_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&c_phi->instr, &c_phi->def, 1, 32);
   nir_phi_instr_add_src(c_phi, pre, init_c);
   nir_def *c = &c_phi->def;

   /* 4 taps on A (uniform guardable scale -> creates version_if in Step 4). */
   nir_def *ua0 = nir_fmul(&b, a, scale_a);
   nir_def *ua1 = nir_fmul(&b, nir_fadd(&b, a, da), scale_a);
   nir_def *ua2 = nir_fmul(&b, nir_ffma(&b, da, nir_imm_float(&b, 2.0f), a), scale_a);
   nir_def *ua3 = nir_fmul(&b, nir_ffma(&b, da, nir_imm_float(&b, 3.0f), a), scale_a);

   /* Z-bias taps on C (full-replaced in Step 3 into u_z with step du_z = -dc),
    * then scaled by divergent unguarded scale_c (re-analyzed for Step 4). */
   nir_def *zb0 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, c));
   nir_def *zb1 = nir_fadd(&b, nir_imm_float(&b, 1.0f),
                           nir_fneg(&b, nir_fadd(&b, c, dc)));
   nir_def *zb2 = nir_fadd(&b, nir_imm_float(&b, 1.0f),
                           nir_fneg(&b, nir_ffma(&b, dc, nir_imm_float(&b, 2.0f), c)));
   nir_def *zb3 = nir_fadd(&b, nir_imm_float(&b, 1.0f),
                           nir_fneg(&b, nir_ffma(&b, dc, nir_imm_float(&b, 3.0f), c)));
   nir_def *uc0 = nir_fmul(&b, zb0, scale_c);
   nir_def *uc1 = nir_fmul(&b, zb1, scale_c);
   nir_def *uc2 = nir_fmul(&b, zb2, scale_c);
   nir_def *uc3 = nir_fmul(&b, zb3, scale_c);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, ua0, ua1), nir_fadd(&b, ua2, ua3));
   sum = nir_fadd(&b, sum, nir_fadd(&b, nir_fadd(&b, uc0, uc1), nir_fadd(&b, uc2, uc3)));
   nir_store_global(&b, sum, ptr, .align_mul = 4);

   nir_def *a_next = nir_ffma(&b, da, nir_imm_float(&b, 4.0f), a);
   nir_def *c_next = nir_ffma(&b, dc, nir_imm_float(&b, 4.0f), c);

   nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 16.0f), sum));
   nir_store_global(&b, a, ptr, .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(a_phi, latch, a_next);
   nir_phi_instr_add_src(c_phi, latch, c_next);
   nir_instr_insert(nir_before_block(header), &a_phi->instr);
   nir_instr_insert(nir_before_block(header), &c_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop use of dc: Step 3 rewrites this to fneg(du_z), giving u_z's
    * divergent step du_z a post-loop use when Step 4 transforms u_z. */
   nir_store_global(&b, dc, ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "before unguarded step recovery");
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *ver = find_first_if(b.shader);
   ASSERT_NE(ver, nullptr);

   nir_loop *fast_loop = find_first_loop_in_list(&ver->then_list);
   ASSERT_NE(fast_loop, nullptr);
   /* Both A and re-analyzed u_z are full-replaced inside the versioned loop
    * (only 1 fmul remains inside fast_loop: break-block recovery of A). */
   EXPECT_EQ(count_loop_alu(fast_loop, nir_op_fmul), 1u);

   /* frcp must only be emitted for guarded scale_a, never for unguarded scale_c. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   unsigned frcp_on_scale_c = 0;
   unsigned frcp_total = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frcp) {
            frcp_total++;
            if (nir_instr_as_alu(instr)->src[0].src.ssa == scale_c)
               frcp_on_scale_c++;
         }
      }
   }
   EXPECT_EQ(frcp_on_scale_c, 0u);
   EXPECT_EQ(frcp_total, 1u);

   ralloc_free(b.shader);
}

/* Verify that AGX3B enforces its 192-half register file cap (184-half aligned
 * demand) in derived_iv_fits_occupancy() so a derived IV never pushes an AGX3B
 * loop into spilling, even at pressure levels where AGX3C's 256-half file
 * still has headroom. */
TEST(AffineIvSr, Agx3bDerivedIvRespects192HalfRegisterFileLimit)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         enc == AGX_ISA_ENCODING_AGX3B ? "derived_agx3b_cap"
                                       : "derived_agx3c_ok");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fmul_imm(&b, x0, 0.01f);
      nir_def *div_scale = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      /* 86 live-through scalars = 172 halves (+ 6 loop state + 8 reserve = 186
       * -> exceeds AGX3B's 184-half cap, fits AGX3C's 192..248-half file). */
      const unsigned n_live = 86u;
      nir_def *live[96];
      nir_def *cur = x0;
      for (unsigned i = 0; i < n_live; ++i) {
         cur = nir_fadd_imm(&b, nir_fmul(&b, cur, div_scale), (float)(i + 1));
         live[i] = cur;
      }

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
      nir_phi_instr_add_src(x_phi, pre, x0);
      nir_def *x = &x_phi->def;

      nir_def *u0 = nir_fmul(&b, div_scale, x);
      nir_def *u1 = nir_fmul(&b, div_scale, nir_fadd(&b, x, dx));
      nir_def *u2 =
         nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x));
      nir_def *u3 =
         nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x));
      nir_store_global(&b, nir_vec4(&b, u0, u1, u2, u3), ptr, .align_mul = 16);

      nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
      nir_def *x_ok = nir_flt(
         &b, nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f))),
         nir_imm_float(&b, 0.5f));
      nir_push_if(&b, nir_inot(&b, x_ok));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(x_phi, nir_cursor_current_block(b.cursor), x_next);
      nir_instr_insert(nir_before_block(header), &x_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *sum = x;
      for (unsigned i = 0; i < n_live; ++i)
         sum = nir_fadd(&b, sum, live[i]);
      nir_store_global(&b, sum, ptr, .align_mul = 4);

      clean_nir(b.shader);
      bool changed = agx_nir_opt_affine_iv_sr_for_encoding(b.shader, enc);
      nir_validate_shader(b.shader, "after agx3b/agx3c derived iv cap");
      clean_nir(b.shader);

      if (enc == AGX_ISA_ENCODING_AGX3B) {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 1u);
      } else {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 2u);
      }
      ralloc_free(b.shader);
   }
}

/* Negative wrap-safety test: a non-power-of-two ascending step (e.g. step = 3)
 * does not divide 2^32 evenly and must never be rewritten to a countdown loop. */
TEST(AffineIvSr, CountdownRejectsNonPowerOfTwoStepWrap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "countdown_nonpow2");
   nir_def *bound = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);

   nir_store_global(&b, nir_imm_int(&b, 1), ptr, .align_mul = 4);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 3);
   nir_def *cont = nir_ult(&b, i_next, bound);
   nir_push_if(&b, nir_inot(&b, cont));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_phi_instr_add_src(i_phi, nir_cursor_current_block(b.cursor), i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before non-pow2 countdown");
   EXPECT_FALSE(agx_nir_opt_affine_iv_sr_for_encoding(
      b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after non-pow2 countdown");
   ralloc_free(b.shader);
}

/* Negative soundness test: when ult(i_next, N) controls an inner conditional
 * `if (i_next < N) acc += x;` rather than a loop-exit `break` dominating the
 * latch, the loop can continue executing past `i_next >= N` and wrap a
 * countdown counter `rem = N - t*K`. try_countdown_loop_counter() MUST reject
 * this loop. */
TEST(AffineIvSr, CountdownRejectsNonExitInnerIfUse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "countdown_inner_if");
   nir_def *u_n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *u_limit = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *u_x = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 6);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);
   nir_phi_instr_add_src(j_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
   nir_def *in_range = nir_ult(&b, i_next, u_n);

   /* Inner conditional (NOT a loop exit): if (i_next < u_n) acc += u_x; */
   nir_push_if(&b, in_range);
   nir_def *acc_added = nir_fadd(&b, &acc_phi->def, u_x);
   nir_pop_if(&b, NULL);
   nir_def *acc_next = nir_if_phi(&b, acc_added, &acc_phi->def);

   /* Separate loop exit controlled by j_next (non-pow2 step 3 so j_phi is not
    * itself a countdown candidate). */
   nir_def *j_next = nir_iadd_imm(&b, &j_phi->def, 3);
   nir_push_if(&b, nir_uge(&b, j_next, u_limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(j_phi, latch, j_next);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &j_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc_next, ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "before inner-if countdown negative test");
   EXPECT_FALSE(agx_nir_opt_affine_iv_sr_for_encoding(
      b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after inner-if countdown negative test");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_isub), 0u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_ult), 1u);
   ralloc_free(b.shader);
}

/* Regression test (Blocker 1): bounds linearization must extract the exact
 * swizzled channel when `other` in `iand(flt, other)` or `bcsel(flt, other,
 * false)` is a multi-component boolean vector (e.g. bvec4 with swizzle[0]=2),
 * passing nir_validate_shader and reading channel 2 rather than broadcasting
 * or reading channel 0. */
TEST(AffineIvSr, BoundsLinearizationExtractsVectorChannel)
{
   for (bool use_bcsel : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         use_bcsel ? "bounds_bvec4_bcsel" : "bounds_bvec4_iand");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *v4 = nir_load_global(&b, 4, 32, ptr, .align_mul = 16);
      nir_def *bvec4 = nir_flt(&b, v4, nir_imm_vec4(&b, 1.0f, 2.0f, 3.0f, 4.0f));

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *u0 = nir_fmul_imm(&b, iv, 2.0f);
      nir_def *u1 = nir_fmul_imm(&b, nir_fadd(&b, iv, dx), 2.0f);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_fadd(&b, iv, dx);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;

      /* Build 1-component iand/bcsel reading channel 2 of bvec4 directly via
       * swizzle[0] = 2 without an intermediate mov. */
      nir_alu_instr *comb =
         nir_alu_instr_create(b.shader, use_bcsel ? nir_op_bcsel : nir_op_iand);
      nir_def_init(&comb->instr, &comb->def, 1, 1);
      comb->src[0].src = nir_src_for_ssa(in_bounds);
      comb->src[0].swizzle[0] = 0;
      comb->src[1].src = nir_src_for_ssa(bvec4);
      comb->src[1].swizzle[0] = 2;
      if (use_bcsel) {
         comb->src[2].src = nir_src_for_ssa(nir_imm_false(&b));
         comb->src[2].swizzle[0] = 0;
      }
      nir_builder_instr_insert(&b, &comb->instr);

      nir_push_if(&b, nir_inot(&b, &comb->def));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before bvec4 bounds linearization");
      EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
      nir_validate_shader(b.shader, "after bvec4 bounds linearization");

      nir_loop *post_loop = find_first_loop(b.shader);
      ASSERT_NE(post_loop, nullptr);
      EXPECT_EQ(count_loop_phis(post_loop), 1u);
      EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);

      /* Verify an iand in the loop reads channel 2 of bvec4 (never channel 0). */
      bool found_bvec4_ch2 = false;
      bool found_bvec4_wrong_ch = false;
      nir_foreach_block_in_cf_node(blk, &post_loop->cf_node) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iand)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               nir_scalar sc = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[s].src.ssa, alu->src[s].swizzle[0]));
               if (sc.def == bvec4) {
                  if (sc.comp == 2)
                     found_bvec4_ch2 = true;
                  else
                     found_bvec4_wrong_ch = true;
               }
            }
         }
      }
      EXPECT_TRUE(found_bvec4_ch2) << "use_bcsel=" << use_bcsel;
      EXPECT_FALSE(found_bvec4_wrong_ch) << "use_bcsel=" << use_bcsel;

      clean_nir(b.shader);
      ralloc_free(b.shader);
   }
}

/* Regression test (Blocker 2): non-constant pre_add/post_add with bounds or
 * post-loop use must NEVER unconditionally full-replace: divergent runtime
 * post_add must decline full replacement (both scaled and Z-bias), while
 * uniform runtime post_add must route through uniform versioning with a
 * fabs(post_add) <= 1e18f guard. */
TEST(AffineIvSr, RuntimePostAddRequiresConstOrUniformGuard)
{
   /* Case 1: scale=2.0f + divergent post_add + bounds + post-loop use. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div_post_add_scaled");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane_ptr =
         nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 2)));
      nir_def *div_post = nir_load_global(&b, 1, 32, lane_ptr, .align_mul = 4);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *u0 = nir_ffma(&b, iv, nir_imm_float(&b, 2.0f), div_post);
      nir_def *u1 =
         nir_ffma(&b, nir_fadd(&b, iv, dx), nir_imm_float(&b, 2.0f), div_post);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, iv, ptr, .align_mul = 4);

      clean_nir(b.shader);
      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      nir_validate_shader(b.shader, "after div post_add scaled");
      EXPECT_EQ(find_first_if(b.shader), nullptr);
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_fabs), 1u);
      ralloc_free(b.shader);
   }

   /* Case 2: Z-bias (div_post - iv) + post-loop use of iv. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div_post_add_zbias");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dz = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane_ptr =
         nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 2)));
      nir_def *div_bias = nir_load_global(&b, 1, 32, lane_ptr, .align_mul = 4);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
      nir_phi_instr_add_src(z_phi, pre, init);
      nir_def *z = &z_phi->def;

      nir_def *d0 = nir_fadd(&b, div_bias, nir_fneg(&b, z));
      nir_store_global(&b, d0, ptr, .align_mul = 4);

      nir_def *z_next = nir_fadd(&b, z, dz);
      nir_push_if(&b, nir_flt(&b, d0, nir_imm_float(&b, 0.0f)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(z_phi, nir_cursor_current_block(b.cursor), z_next);
      nir_instr_insert(nir_before_block(header), &z_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, z, ptr, .align_mul = 4);

      clean_nir(b.shader);
      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      nir_validate_shader(b.shader, "after div post_add zbias");
      EXPECT_EQ(find_first_if(b.shader), nullptr);
      EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 1u);
      ralloc_free(b.shader);
   }

   /* Case 3: scale=2.0f + uniform runtime post_add + bounds + post-loop use
    * must route through uniform versioning rather than unconditional replace. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unif_post_add_guarded");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u_post = nir_load_preamble(&b, 1, 32, .base = 4);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *u0 = nir_ffma(&b, iv, nir_imm_float(&b, 2.0f), u_post);
      nir_def *u1 =
         nir_ffma(&b, nir_fadd(&b, iv, dx), nir_imm_float(&b, 2.0f), u_post);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, iv, ptr, .align_mul = 4);

      clean_nir(b.shader);
      EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
      clean_nir(b.shader);

      nir_if *ver_if = find_first_if(b.shader);
      ASSERT_NE(ver_if, nullptr);
      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(ver_if->condition.ssa->divergent);
      nir_loop *fast_loop = find_first_loop_in_list(&ver_if->then_list);
      ASSERT_NE(fast_loop, nullptr);
      EXPECT_EQ(count_loop_phis(fast_loop), 1u);
      EXPECT_EQ(count_loop_alu(fast_loop, nir_op_fabs), 0u);
      ralloc_free(b.shader);
   }
}

/* Regression test (Blocker 3): in version_loop_for_uniform_ivs(), a second phi
 * excluded in Step 1 (here by a dead pure-ALU use later swept by
 * loop_local_dce during fast_phi1) must NEVER be full-replaced in Step 5 with
 * its unguarded runtime scale. */
TEST(AffineIvSr, UniformVersioningStep5SkipsUnguardedSecondPhi)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "step5_unguarded_phi2");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init1 = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *init2 = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *d1 = nir_fadd_imm(&b, init1, 0.01f);
   nir_def *d2 = nir_fadd_imm(&b, init2, 0.02f);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *s1 = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *s2 = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *p1 = nir_phi_instr_create(b.shader);
   nir_def_init(&p1->instr, &p1->def, 1, 32);
   nir_phi_instr_add_src(p1, pre, init1);
   nir_def *v1 = &p1->def;

   nir_phi_instr *p2 = nir_phi_instr_create(b.shader);
   nir_def_init(&p2->instr, &p2->def, 1, 32);
   nir_phi_instr_add_src(p2, pre, init2);
   nir_def *v2 = &p2->def;

   /* Dead pure-ALU use of v2 inside the loop excludes p2 from Step 1's guard,
    * then gets swept by loop_local_dce() during fast_p1's transform! */
   (void)nir_fsin(&b, v2);

   nir_def *u10 = nir_fmul(&b, v1, s1);
   nir_def *u11 = nir_fmul(&b, nir_fadd(&b, v1, d1), s1);
   nir_def *u20 = nir_fmul(&b, v2, s2);
   nir_def *u21 = nir_fmul(&b, nir_fadd(&b, v2, d2), s2);
   nir_store_global(&b, nir_vec4(&b, u10, u11, u20, u21), ptr, .align_mul = 16);

   nir_def *v1_next = nir_fadd(&b, v1, d1);
   nir_def *v2_next = nir_fadd(&b, v2, d2);
   nir_def *a1 = nir_fabs(&b, nir_fadd(&b, v1_next, nir_imm_float(&b, -0.5f)));
   nir_def *a2 = nir_fabs(&b, nir_fadd(&b, v2_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *ok1 = nir_flt(&b, a1, nir_imm_float(&b, 0.5f));
   nir_def *ok2 = nir_flt(&b, a2, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, ok1, ok2)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(p1, latch, v1_next);
   nir_phi_instr_add_src(p2, latch, v2_next);
   nir_instr_insert(nir_before_block(header), &p1->instr);
   nir_instr_insert(nir_before_block(header), &p2->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop use of v2 (would emit unguarded frcp(s2) if p2 were replaced). */
   nir_store_global(&b, v2, ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "before step5 unguarded phi2");
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   nir_validate_shader(b.shader, "after step5 unguarded phi2");
   clean_nir(b.shader);

   nir_if *ver_if = find_first_if(b.shader);
   ASSERT_NE(ver_if, nullptr);
   nir_loop *fast_loop = find_first_loop_in_list(&ver_if->then_list);
   ASSERT_NE(fast_loop, nullptr);
   /* p1's bounds fabs was eliminated, but unguarded p2's bounds fabs MUST stay. */
   EXPECT_EQ(count_loop_alu(fast_loop, nir_op_fabs), 1u);
   /* No frcp(s2) anywhere in the shader! */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   unsigned frcp_on_s2 = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frcp &&
             nir_instr_as_alu(instr)->src[0].src.ssa == s2)
            frcp_on_s2++;
      }
   }
   EXPECT_EQ(frcp_on_s2, 0u);
   ralloc_free(b.shader);
}

/* Regression test (Blocker 4): post-loop and break-exit uses of pre-loop step
 * `dz` must NOT be rewritten to `du * frcp(scale)` for non-unit scales (e.g.
 * 2.0f, 1e-18f, 1e18f), preventing rounding/underflow/overflow corruption. */
TEST(AffineIvSr, PostLoopStepNotRecoveredForNonUnitScale)
{
   for (float scale : {2.0f, 1e-18f, 1e18f}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "no_nonunit_dz_rec");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane_ptr =
         nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 2)));
      nir_def *dx = nir_load_global(&b, 1, 32, lane_ptr, .align_mul = 4);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *u0 = nir_fmul_imm(&b, iv, scale);
      nir_def *u1 = nir_fmul_imm(&b, nir_fadd(&b, iv, dx), scale);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_store_global(&b, dx, ptr, .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      /* Post-loop bitwise/exact use of original dx. */
      nir_store_global(&b, dx, ptr, .align_mul = 4);

      clean_nir(b.shader);
      EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
      clean_nir(b.shader);

      nir_loop *post_loop = find_first_loop(b.shader);
      ASSERT_NE(post_loop, nullptr);
      EXPECT_EQ(count_loop_phis(post_loop), 1u);
      EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);

      /* Both the break-block store and post-loop store must still use raw dx,
       * and zero frcp instructions may be emitted. */
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      unsigned frcp_count = 0;
      unsigned dx_stores = 0;
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_frcp)
               frcp_count++;
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global &&
                nir_instr_as_intrinsic(instr)->src[0].ssa == dx)
               dx_stores++;
         }
      }
      EXPECT_EQ(frcp_count, 0u) << "scale=" << scale;
      EXPECT_EQ(dx_stores, 2u) << "scale=" << scale;
      ralloc_free(b.shader);
   }
}

/* Regression test (Blocker 5): 3-factor products of bcsel(1e-18f, 2e-18f) or
 * bcsel(1e18f, 0.5e18f) (both nested fmul and separate scales[]) underflow to
 * 0.0f or overflow to +Inf in FP32 and must NOT set scale_proven_pos /
 * unconditionally full-replace. */
TEST(AffineIvSr, ScaleProductBoundsRejectsUnderflowAndOverflow)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      const bool overflow = (mode & 1) != 0;
      const bool nested_fmul = (mode & 2) != 0;
      const float lo = overflow ? 0.5e18f : 1e-18f;
      const float hi = overflow ? 1e18f : 2e-18f;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scale_prod_bounds");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      /* Divergent bcsel conditions prevent constant folding and uniform guard. */
      nir_def *c0 = nir_ine_imm(&b, nir_channel(&b, lid, 0), 0);
      nir_def *c1 = nir_ine_imm(&b, nir_channel(&b, lid, 1), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_channel(&b, lid, 2), 0);
      nir_def *s0 = nir_bcsel(&b, c0, nir_imm_float(&b, lo), nir_imm_float(&b, hi));
      nir_def *s1 = nir_bcsel(&b, c1, nir_imm_float(&b, lo), nir_imm_float(&b, hi));
      nir_def *s2 = nir_bcsel(&b, c2, nir_imm_float(&b, lo), nir_imm_float(&b, hi));
      nir_def *prod = nested_fmul ? nir_fmul(&b, nir_fmul(&b, s0, s1), s2) : NULL;

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      if (nested_fmul) {
         nir_def *u0 = nir_fmul(&b, iv, prod);
         nir_def *u1 = nir_fmul(&b, nir_fadd(&b, iv, dx), prod);
         nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);
      } else {
         nir_def *u0 = nir_fmul(&b, nir_fmul(&b, nir_fmul(&b, iv, s0), s1), s2);
         nir_store_global(&b, u0, ptr, .align_mul = 4);
      }

      nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, iv, ptr, .align_mul = 4);

      clean_nir(b.shader);
      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after scale product bounds");
      EXPECT_EQ(find_first_if(b.shader), nullptr) << "mode=" << mode;
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_fabs), 1u)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

/* Follow-up caveat (6a): try_countdown_loop_counter() must guard against uint32
 * wrap-around for stride K >= 2 when N is not proven <= UINT32_MAX - (K - 1),
 * while still allowing K == 1 and statically bounded N (e.g. N & ~3u). */
TEST(AffineIvSr, CountdownWrapGuardForStrideGe2)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      /* mode 0: unbounded u_max, K=4 -> reject
       * mode 1: const UINT32_MAX, K=4 -> reject
       * mode 2: unbounded u_max, K=1 -> accept
       * mode 3: u_max & ~3u, K=4 -> accept */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "countdown_wrap_guard");
      nir_def *raw_max = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *bound = mode == 1 ? nir_imm_int(&b, UINT32_MAX)
                     : mode == 3 ? nir_iand_imm(&b, raw_max, 0xfffffffcu)
                                 : raw_max;
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr_add_src(i_phi, pre, zero);

      nir_store_global(&b, nir_imm_int(&b, 1), ptr, .align_mul = 4);

      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, mode == 2 ? 1 : 4);
      nir_push_if(&b, nir_inot(&b, nir_ult(&b, i_next, bound)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(i_phi, nir_cursor_current_block(b.cursor), i_next);
      nir_instr_insert(nir_before_block(header), &i_phi->instr);
      nir_pop_loop(&b, loop);

      clean_nir(b.shader);
      bool changed = agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "after countdown wrap guard");
      EXPECT_EQ(changed, mode >= 2) << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

/* Follow-up caveat (6b): def_is_loop_inv_hoistable() must not hoist a
 * dynamic-offset load_push_constant or load_uniform from a conditional block
 * inside the loop unless ACCESS_CAN_SPECULATE is set. */
TEST(AffineIvSr, DynamicOffsetPushConstNotSpeculatedFromConditionalBlock)
{
   for (bool can_speculate : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         can_speculate ? "dyn_pc_spec_ok" : "dyn_pc_no_spec");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, lid, 1)), 0.01f);
      nir_def *dyn_off = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_push_if(&b, cond);
      nir_def *scale = nir_load_push_constant(
         &b, 1, 32, dyn_off, .base = 0,
         .access = can_speculate ? ACCESS_CAN_SPECULATE : (gl_access_qualifier)0,
         .range = 64);
      nir_def *u0 = nir_fmul(&b, iv, scale);
      nir_def *u1 = nir_fmul(&b, nir_fadd(&b, iv, dx), scale);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);
      nir_pop_if(&b, NULL);

      nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
      nir_def *adiff =
         nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f)));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      clean_nir(b.shader);
      bool changed = agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "after dyn push constant test");
      EXPECT_EQ(changed, can_speculate) << "can_speculate=" << can_speculate;
      ralloc_free(b.shader);
   }
}
