/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_nir.h"
#include "aurora/lib/agx_chip.h"
}

namespace {

static nir_shader *
make_frag_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", name);
   b.shader->info.io_lowered = true;
   return b.shader;
}

static nir_def *
emit_load_varying(nir_builder *b, nir_def *bary, unsigned slot, unsigned base,
                  unsigned num_comps, unsigned comp = 0)
{
   nir_intrinsic_instr *intr = nir_intrinsic_instr_create(
      b->shader, nir_intrinsic_load_interpolated_input);
   intr->num_components = num_comps;
   intr->src[0] = nir_src_for_ssa(bary);
   intr->src[1] = nir_src_for_ssa(nir_imm_int(b, 0));
   nir_intrinsic_set_base(intr, base);
   nir_intrinsic_set_component(intr, comp);
   nir_intrinsic_set_dest_type(intr, nir_type_float32);
   nir_io_semantics sem = {};
   sem.location = slot;
   sem.num_slots = 1;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_def_init(&intr->instr, &intr->def, num_comps, 32);
   nir_builder_instr_insert(b, &intr->instr);
   return &intr->def;
}

static nir_def *
emit_barycentric(nir_builder *b, enum glsl_interp_mode mode)
{
   return nir_load_barycentric_pixel(b, 32, .interp_mode = mode);
}

static nir_def *
emit_export(nir_builder *b, nir_def *val, unsigned base)
{
   nir_intrinsic_instr *exp =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_export_agx);
   exp->num_components = val->num_components;
   exp->src[0] = nir_src_for_ssa(val);
   nir_intrinsic_set_base(exp, base);
   nir_builder_instr_insert(b, &exp->instr);
   return NULL;
}

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_alu_op_in_block(nir_block *block, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

static unsigned
count_varyings_in_block(nir_block *block)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_interpolated_input)
         n++;
   }
   return n;
}

static unsigned
count_ifs_recursive(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         n += count_ifs_recursive(&nif->then_list);
         n += count_ifs_recursive(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_recursive(&loop->body);
         n += count_ifs_recursive(&loop->continue_list);
      }
   }
   return n;
}

/* =========================================================================
 * Pass 1: agx_nir_opt_log_sqrt
 * ========================================================================= */

TEST(AgxOptLogSqrt, MinMaxMulFoldFastMathWithPreserveInf)
{
   nir_shader *s = make_frag_shader("min_max_mul");
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
   nir_def *va = nir_channel(&b, v, 0);
   nir_def *vb = nir_channel(&b, v, 1);

   b.fp_math_ctrl = nir_fp_preserve_inf;
   nir_def *mn = nir_fmin_agx(&b, va, vb);
   nir_def *mx = nir_fmax_agx(&b, vb, va); /* swapped order */
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *prod = nir_fmul(&b, mn, mx);
   emit_export(&b, prod, 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_log_sqrt(s));
   nir_validate_shader(s, "after agx_nir_opt_log_sqrt");
   nir_opt_dce(s);

   EXPECT_EQ(count_alu_op(s, nir_op_fmin_agx), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_fmax_agx), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_fmul), 1u);
   EXPECT_FALSE(agx_nir_opt_log_sqrt(s));

   ralloc_free(s);
}

TEST(AgxOptLogSqrt, MinMaxMulRejectsExactAndPreserveNan)
{
   for (unsigned flag : {nir_fp_exact, nir_fp_preserve_nan}) {
      nir_shader *s = make_frag_shader("min_max_mul_reject");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *va = nir_channel(&b, v, 0);
      nir_def *vb = nir_channel(&b, v, 1);

      nir_def *mn = nir_fmin_agx(&b, va, vb);
      nir_def *mx = nir_fmax_agx(&b, va, vb);
      b.fp_math_ctrl = flag;
      nir_def *prod = nir_fmul(&b, mn, mx);
      emit_export(&b, prod, 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      EXPECT_EQ(count_alu_op(s, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count_alu_op(s, nir_op_fmax_agx), 1u);
      ralloc_free(s);
   }
}

TEST(AgxOptLogSqrt, RgssLogSqrtCollapsesSerialSfus)
{
   nir_shader *s = make_frag_shader("rgss_log_sqrt");
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 4);
   nir_def *dx_u = nir_channel(&b, v, 0);
   nir_def *dx_v = nir_channel(&b, v, 1);
   nir_def *dy_u = nir_channel(&b, v, 2);
   nir_def *dy_v = nir_channel(&b, v, 3);
   nir_def *tex_w = nir_load_preamble(&b, 1, 32, .base = 20);

   nir_def *dx2 = nir_ffma(&b, dx_u, dx_u, nir_fmul(&b, dx_v, dx_v));
   nir_def *dy2 = nir_ffma(&b, dy_u, dy_u, nir_fmul(&b, dy_v, dy_v));
   nir_def *lx = nir_fsqrt(&b, dx2);
   nir_def *ly = nir_fsqrt(&b, dy2);

   b.fp_math_ctrl = nir_fp_preserve_inf;
   nir_def *mn = nir_fmin_agx(&b, lx, ly);
   nir_def *mx = nir_fmax_agx(&b, lx, ly);
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *gm = nir_fsqrt(&b, nir_fmul(&b, mn, mx));
   nir_def *lod = nir_flog2(&b, nir_fmul(&b, gm, tex_w));
   emit_export(&b, lod, 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_log_sqrt(s));
   nir_validate_shader(s, "after rgss log_sqrt");
   nir_opt_dce(s);
   nir_divergence_analysis(s);

   EXPECT_EQ(count_alu_op(s, nir_op_fsqrt), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_fmin_agx), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_fmax_agx), 0u);

   unsigned div_log2 = 0, uni_log2 = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_flog2) {
            if (nir_instr_as_alu(instr)->def.divergent)
               div_log2++;
            else
               uni_log2++;
         }
      }
   }
   EXPECT_EQ(div_log2, 2u);
   EXPECT_EQ(uni_log2, 1u);
   EXPECT_FALSE(agx_nir_opt_log_sqrt(s));

   ralloc_free(s);
}

TEST(AgxOptLogSqrt, RejectsPotentiallyNegativeProductAndMultiUseSqrt)
{
   /* Both operands potentially negative: must NOT split flog2(a * b). */
   {
      nir_shader *s = make_frag_shader("neg_prod");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *va = nir_channel(&b, v, 0);
      nir_def *vb = nir_channel(&b, v, 1);
      nir_def *l = nir_flog2(&b, nir_fmul(&b, va, vb));
      emit_export(&b, l, 8);
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      ralloc_free(s);
   }

   /* Multi-use fsqrt cannot be eliminated, so must NOT split flog2(fsqrt(x)). */
   {
      nir_shader *s = make_frag_shader("multi_use_sqrt");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *sq = nir_fsqrt(&b, nir_fabs(&b, v));
      nir_def *l = nir_flog2(&b, sq);
      emit_export(&b, nir_fadd(&b, sq, l), 8);
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      EXPECT_EQ(count_alu_op(s, nir_op_fsqrt), 1u);
      ralloc_free(s);
   }

   /* Reject exact / preserve_nan / preserve_inf on flog2. */
   for (unsigned flag : {nir_fp_exact, nir_fp_preserve_nan, nir_fp_preserve_inf}) {
      nir_shader *s = make_frag_shader("strict_log");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *sq = nir_fsqrt(&b, nir_fabs(&b, v));
      b.fp_math_ctrl = flag;
      nir_def *l = nir_flog2(&b, sq);
      emit_export(&b, l, 8);
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      ralloc_free(s);
   }
}

TEST(AgxOptLogSqrt, Exp2CancelAndRsqRcpReduction)
{
   nir_shader *s = make_frag_shader("exp2_rsq_rcp");
   nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 3);
   nir_def *v0 = nir_channel(&b, v, 0);
   nir_def *v1 = nir_fabs(&b, nir_channel(&b, v, 1));
   nir_def *v2 = nir_fabs(&b, nir_channel(&b, v, 2));

   nir_def *r0 = nir_flog2(&b, nir_fexp2(&b, v0));
   nir_def *r1 = nir_flog2(&b, nir_frsq(&b, v1));
   nir_def *r2 = nir_flog2(&b, nir_frcp(&b, v2));
   emit_export(&b, nir_fadd(&b, nir_fadd(&b, r0, r1), r2), 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_log_sqrt(s));
   nir_validate_shader(s, "after exp2_rsq_rcp");
   nir_opt_dce(s);

   EXPECT_EQ(count_alu_op(s, nir_op_fexp2), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_frsq), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_frcp), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_flog2), 2u);
   ralloc_free(s);
}

TEST(AgxOptLogSqrt, RcpFromRsqReplacesAfterAndBeforeRsq)
{
   /* Case 1: frsq(d2) precedes frcp(d2) in the same block. */
   {
      nir_shader *s = make_frag_shader("rcp_after_rsq");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);

      nir_def *d2 = nir_fadd(&b, nir_ffma(&b, vx, vx, nir_fmul(&b, vy, vy)),
                             nir_imm_float(&b, 0.0625f));
      nir_def *rsq = nir_frsq(&b, d2);
      nir_def *rcp = nir_frcp(&b, d2);
      emit_export(&b, nir_fadd(&b, rsq, rcp), 8);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_log_sqrt(s));
      nir_validate_shader(s, "after rcp_after_rsq");
      nir_opt_dce(s);

      EXPECT_EQ(count_alu_op(s, nir_op_frsq), 1u);
      EXPECT_EQ(count_alu_op(s, nir_op_frcp), 0u);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      ralloc_free(s);
   }

   /* Case 2: frcp(d2) precedes frsq(d2) in the same block, with an
    * intermediate mov feeding frsq after frcp. */
   {
      nir_shader *s = make_frag_shader("rcp_before_rsq");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *d2 = nir_fabs(&b, nir_channel(&b, v, 0));

      nir_def *rcp = nir_frcp(&b, d2);
      nir_def *d2_copy = nir_mov(&b, d2);
      nir_def *rsq = nir_frsq(&b, d2_copy);
      emit_export(&b, nir_fadd(&b, rcp, rsq), 8);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_log_sqrt(s));
      nir_validate_shader(s, "after rcp_before_rsq");
      nir_opt_dce(s);

      EXPECT_EQ(count_alu_op(s, nir_op_frsq), 1u);
      EXPECT_EQ(count_alu_op(s, nir_op_frcp), 0u);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      ralloc_free(s);
   }
}

TEST(AgxOptLogSqrt, RcpFromRsqRejectsUnknownSignStrictMathAndCrossBlock)
{
   /* Unknown sign: must NOT rewrite frcp(v) using frsq(v). */
   {
      nir_shader *s = make_frag_shader("rcp_unknown_sign");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *vx = nir_channel(&b, v, 0);

      nir_def *rsq = nir_frsq(&b, vx);
      nir_def *rcp = nir_frcp(&b, vx);
      emit_export(&b, nir_fadd(&b, rsq, rcp), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      EXPECT_EQ(count_alu_op(s, nir_op_frcp), 1u);
      ralloc_free(s);
   }

   /* Strict FP math flags on either frcp or frsq must block rewrite. */
   for (unsigned flag : {nir_fp_exact, nir_fp_preserve_nan,
                         nir_fp_preserve_inf, nir_fp_preserve_signed_zero}) {
      for (bool strict_rsq : {false, true}) {
         nir_shader *s = make_frag_shader("rcp_strict_fp");
         nir_builder b =
            nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
         nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
         nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
         nir_def *d2 = nir_fabs(&b, nir_channel(&b, v, 0));

         b.fp_math_ctrl = strict_rsq ? flag : nir_fp_fast_math;
         nir_def *rsq = nir_frsq(&b, d2);
         b.fp_math_ctrl = strict_rsq ? nir_fp_fast_math : flag;
         nir_def *rcp = nir_frcp(&b, d2);
         b.fp_math_ctrl = nir_fp_fast_math;
         emit_export(&b, nir_fadd(&b, rsq, rcp), 8);

         nir_divergence_analysis(s);
         EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
         EXPECT_EQ(count_alu_op(s, nir_op_frcp), 1u);
         ralloc_free(s);
      }
   }

   /* Cross-block frsq/frcp must NOT be rewritten. */
   {
      nir_shader *s = make_frag_shader("rcp_cross_block");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *d2 = nir_fabs(&b, nir_channel(&b, v, 0));
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);

      nir_def *rsq = nir_frsq(&b, d2);
      nir_push_if(&b, cond);
      nir_def *rcp = nir_frcp(&b, d2);
      emit_export(&b, nir_fadd(&b, rsq, rcp), 8);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_log_sqrt(s));
      EXPECT_EQ(count_alu_op(s, nir_op_frcp), 1u);
      ralloc_free(s);
   }
}

/* =========================================================================
 * Pass 2: agx_nir_opt_sink_varyings
 * ========================================================================= */

TEST(AgxOptSinkVaryings, ScalarizeAndSinkNonDerivChannelsAndPostSampleMask)
{
   nir_shader *s = make_frag_shader("sink_varyings_sm");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);
   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *var1 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 4);
   nir_def *var0 = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 4);

   nir_def *uv_u = nir_channel(&b, var1, 0);
   nir_def *uv_v = nir_channel(&b, var1, 1);

   nir_if *nif = nir_push_if(&b, ucond);
   nir_def *d0 = nir_fadd(&b, nir_ddx(&b, uv_u), nir_ddy(&b, uv_v));
   nir_push_else(&b, nif);
   nir_def *d1 = nir_fadd(&b, nir_ddx(&b, uv_v), nir_ddy(&b, uv_u));
   nir_pop_if(&b, nif);
   nir_def *tex = nir_if_phi(&b, d0, d1);

   /* Color multiply sits before sample_mask_agx, but only alpha feeds discard. */
   nir_def *cr = nir_fmul(&b, tex, nir_channel(&b, var0, 0));
   nir_def *cg = nir_fmul(&b, tex, nir_channel(&b, var0, 1));
   nir_def *cb = nir_fmul(&b, tex, nir_channel(&b, var0, 2));
   nir_def *ca = nir_fmul(&b, tex, nir_channel(&b, var0, 3));

   nir_def *kill = nir_flt(&b, ca, nir_imm_float(&b, 0.5f));
   nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                             nir_imm_intN_t(&b, 1, 16));
   nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

   nir_def *fog = nir_fadd(&b, nir_channel(&b, var1, 2), nir_channel(&b, var1, 3));
   emit_export(&b, nir_fadd(&b, cr, fog), 8);
   emit_export(&b, cg, 10);
   emit_export(&b, cb, 12);
   emit_export(&b, ca, 14);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
   nir_validate_shader(s, "after sink_varyings");
   nir_opt_dce(s);

   /* Entry block keeps only the 2 derivative channels (VAR1.xy). */
   nir_block *start = nir_start_block(impl);
   EXPECT_EQ(count_varyings_in_block(start), 2u);

   /* In the post-if block, only VAR0.w sits before sample_mask_agx;
    * VAR0.xyz + VAR1.zw (5 varyings) sit strictly AFTER sample_mask_agx! */
   nir_block *tail = nir_impl_last_block(impl);
   unsigned before_sm = 0, after_sm = 0;
   bool seen_sm = false;
   nir_foreach_instr(instr, tail) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
         seen_sm = true;
      } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
         if (seen_sm)
            after_sm++;
         else
            before_sm++;
      }
   }
   EXPECT_TRUE(seen_sm);
   EXPECT_EQ(before_sm, 1u);
   EXPECT_EQ(after_sm, 5u);

   ralloc_free(s);
}

TEST(AgxOptSinkVaryings, GuardNestedUniformBcselVaryings)
{
   nir_shader *s = make_frag_shader("uniform_bcsel_varyings");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *m0 = nir_fneu_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0.0f);
   nir_def *m1 = nir_fneu_imm(&b, nir_load_preamble(&b, 1, 32, .base = 22), 0.0f);
   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v1 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 4);
   nir_def *v2 = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 4);

   /* Keep one varying unconditionally in start_block. */
   nir_def *base = nir_channel(&b, v1, 0);

   nir_def *cyl = nir_fmax_agx(&b, nir_channel(&b, v2, 2), nir_channel(&b, v2, 3));
   nir_def *inner0 = nir_bcsel(&b, m1, nir_channel(&b, v2, 1), nir_channel(&b, v1, 2));
   nir_def *inner1 = nir_bcsel(&b, m1, nir_channel(&b, v2, 1), nir_channel(&b, v1, 3));
   nir_def *outer0 = nir_bcsel(&b, m0, cyl, inner0);
   nir_def *outer1 = nir_bcsel(&b, m0, cyl, inner1);

   emit_export(&b, nir_fadd(&b, base, nir_fadd(&b, outer0, outer1)), 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
   nir_validate_shader(s, "after uniform bcsel guard");
   nir_opt_dce(s);

   /* Both m0 and m1 levels should become uniform ifs! */
   EXPECT_EQ(count_ifs_recursive(&impl->body), 2u);
   /* Start block should only retain `base` (VAR1.x). */
   EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 1u);

   ralloc_free(s);
}

TEST(AgxOptSinkVaryings, PreservesAgx3EntryInputProtocolAndLoopInvariance)
{
   /* Only a single noperspective varying: on AGX3, must NOT move the last
    * varying out of start_block into a branch. */
   {
      nir_shader *s = make_frag_shader("agx3_nopersp_only");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_NOPERSPECTIVE);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);

      nir_if *nif = nir_push_if(&b, ucond);
      nir_def *r1 = nir_fmul_imm(&b, v, 2.0f);
      nir_push_else(&b, nif);
      nir_def *r2 = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, nif);
      emit_export(&b, nir_if_phi(&b, r1, r2), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 1u);
      ralloc_free(s);
   }

   /* Varying used inside a loop must NOT sink into the loop body. */
   {
      nir_shader *s = make_frag_shader("no_sink_into_loop");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v0 = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v1 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 20);

      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *acc = nir_phi_instr_create(s);
      nir_def_init(&acc->instr, &acc->def, 1, 32);
      nir_phi_instr *iv = nir_phi_instr_create(s);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_builder_instr_insert(&b, &acc->instr);
      nir_builder_instr_insert(&b, &iv->instr);
      nir_def *next_acc = nir_fadd(&b, &acc->def, v1);
      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_if *br = nir_push_if(&b, nir_ige(&b, next_iv, lim));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, br);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_pop_loop(&b, loop);

      nir_phi_instr_add_src(acc, nir_start_block(impl), v0);
      nir_phi_instr_add_src(acc, latch, next_acc);
      nir_phi_instr_add_src(iv, nir_start_block(impl), nir_imm_int(&b, 0));
      nir_phi_instr_add_src(iv, latch, next_iv);
      emit_export(&b, next_acc, 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 2u);
      ralloc_free(s);
   }
}

TEST(AgxOptSinkVaryings, CrossLaneThroughLoadUboBlocksSink)
{
   nir_shader *s = make_frag_shader("sink_cross_lane_load_ubo");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v_keep = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
   nir_def *v_sink = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
   nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);

   /* ALU chain before sample_mask_agx feeding load_ubo -> ddx inside divergent
    * CF: reverse cross-lane propagation must traverse load_ubo so neither the
    * varying nor its feeding ALU sink past sample_mask_agx or into the if. */
   nir_def *u_idx = nir_f2u32(&b, v_keep);
   nir_def *byte_off = nir_ishl_imm(&b, u_idx, 2);

   nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
   nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                             nir_imm_intN_t(&b, 1, 16));
   nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

   nir_if *nif = nir_push_if(&b, nir_flt(&b, v_alpha, nir_imm_float(&b, 0.75f)));
   nir_def *ubo_val = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), byte_off);
   nir_intrinsic_set_range(nir_def_as_intrinsic(ubo_val), 256);
   nir_intrinsic_set_align(nir_def_as_intrinsic(ubo_val), 4, 0);
   nir_def *d = nir_ddx(&b, ubo_val);
   nir_def *r1 = nir_fadd(&b, d, v_sink);
   nir_push_else(&b, nif);
   nir_def *r2 = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, nif);
   emit_export(&b, nir_if_phi(&b, r1, r2), 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
   nir_validate_shader(s, "after sink_varyings load_ubo cross-lane");
   nir_opt_dce(s);

   /* v_keep (base 0) and its f2u32/ishl ALU must stay in start_block strictly
    * before sample_mask_agx, while unrelated v_sink (base 1) sinks into nif. */
   nir_block *start = nir_start_block(impl);
   bool seen_sm = false;
   bool v_keep_before_sm = false;
   bool f2u_before_sm = false;
   bool ishl_before_sm = false;
   unsigned vars_after_sm = 0;
   nir_foreach_instr(instr, start) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            seen_sm = true;
         } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
            if (seen_sm)
               vars_after_sm++;
            else if (nir_intrinsic_base(intr) == 0)
               v_keep_before_sm = true;
         }
      } else if (instr->type == nir_instr_type_alu && !seen_sm) {
         nir_op op = nir_instr_as_alu(instr)->op;
         if (op == nir_op_f2u32)
            f2u_before_sm = true;
         else if (op == nir_op_ishl)
            ishl_before_sm = true;
      }
   }
   EXPECT_TRUE(seen_sm);
   EXPECT_TRUE(v_keep_before_sm);
   EXPECT_TRUE(f2u_before_sm);
   EXPECT_TRUE(ishl_before_sm);
   EXPECT_EQ(vars_after_sm, 0u);
   EXPECT_EQ(count_varyings_in_block(start), 2u);

   nir_block *then_b = nir_if_first_then_block(nif);
   EXPECT_EQ(count_varyings_in_block(then_b), 1u);
   bool found_v_sink = false;
   nir_foreach_instr(instr, then_b) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
             nir_intrinsic_base(intr) == 1)
            found_v_sink = true;
      }
   }
   EXPECT_TRUE(found_v_sink);

   ralloc_free(s);
}

TEST(AgxOptSinkVaryings, CrossLaneThroughConvertAluTypesAndImplicitLodTex)
{
   nir_shader *s = make_frag_shader("sink_cross_lane_convert_tex");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v_pair = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 2);
   nir_def *v_cond = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);

   /* Component 0 feeds scalar ALU before sample_mask_agx -> convert_alu_types
    * -> implicit-LOD nir_texop_tex in divergent CF (must NOT sink).
    * Component 1 is non-cross-lane (must still scalarize and sink). */
   nir_def *scaled = nir_fmul_imm(&b, nir_channel(&b, v_pair, 0), 2.0f);

   nir_def *kill = nir_flt(&b, v_cond, nir_imm_float(&b, 0.5f));
   nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                             nir_imm_intN_t(&b, 1, 16));
   nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

   nir_if *nif = nir_push_if(&b, nir_flt(&b, v_cond, nir_imm_float(&b, 0.75f)));
   nir_intrinsic_instr *conv = nir_intrinsic_instr_create(
      s, nir_intrinsic_convert_alu_types);
   conv->num_components = 1;
   conv->src[0] = nir_src_for_ssa(scaled);
   nir_intrinsic_set_src_type(conv, nir_type_float32);
   nir_intrinsic_set_dest_type(conv, nir_type_float32);
   nir_intrinsic_set_rounding_mode(conv, nir_rounding_mode_undef);
   nir_intrinsic_set_saturate(conv, false);
   nir_def_init(&conv->instr, &conv->def, 1, 32);
   nir_builder_instr_insert(&b, &conv->instr);

   nir_def *coord = nir_vec2(&b, &conv->def, nir_imm_float(&b, 0.5f));
   nir_tex_instr *tex = nir_tex_instr_create(s, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *r1 = nir_fadd(&b, nir_channel(&b, &tex->def, 0),
                          nir_channel(&b, v_pair, 1));
   nir_push_else(&b, nif);
   nir_def *r2 = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, nif);
   emit_export(&b, nir_if_phi(&b, r1, r2), 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
   nir_validate_shader(s, "after sink_varyings convert_alu_types + tex");
   nir_opt_dce(s);

   nir_block *start = nir_start_block(impl);
   bool seen_sm = false;
   bool comp0_before_sm = false;
   bool fmul_before_sm = false;
   unsigned vars_after_sm = 0;
   nir_foreach_instr(instr, start) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            seen_sm = true;
         } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
            if (seen_sm) {
               vars_after_sm++;
            } else if (nir_intrinsic_base(intr) == 1 &&
                       nir_intrinsic_component(intr) == 0u) {
               comp0_before_sm = true;
            }
         }
      } else if (instr->type == nir_instr_type_alu && !seen_sm &&
                 nir_instr_as_alu(instr)->op == nir_op_fmul) {
         fmul_before_sm = true;
      }
   }
   EXPECT_TRUE(seen_sm);
   EXPECT_TRUE(comp0_before_sm);
   EXPECT_TRUE(fmul_before_sm);
   EXPECT_EQ(vars_after_sm, 0u);
   EXPECT_EQ(count_varyings_in_block(start), 2u);

   /* Only component 1 (non-cross-lane) sinks into nif's then block. */
   nir_block *then_b = nir_if_first_then_block(nif);
   EXPECT_EQ(count_varyings_in_block(then_b), 1u);
   bool found_comp1 = false;
   nir_foreach_instr(instr, then_b) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
             nir_intrinsic_base(intr) == 1 &&
             nir_intrinsic_component(intr) == 1u)
            found_comp1 = true;
      }
   }
   EXPECT_TRUE(found_comp1);

   ralloc_free(s);
}

TEST(AgxOptSinkVaryings, PerLaneGatherBoundedImageDepthAndMultiStepPostSampleMask)
{
   /* Explicit-LOD tg4, load_global_bounded, bindless_image_store,
    * store_zs_agx, load_barycentric_sample, and non-zero constant user-varying
    * array offsets are all per-lane safe and must sink into divergent CF. */
   {
      nir_shader *s = make_frag_shader("sink_per_lane_and_nonzero_offset");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *bary_sample =
         nir_load_barycentric_sample(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *v_cond = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_tg4 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
      nir_def *v_bnd = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);
      nir_def *v_img = emit_load_varying(&b, bary, VARYING_SLOT_VAR3, 3, 1);
      nir_def *v_zs =
         emit_load_varying(&b, bary_sample, VARYING_SLOT_VAR4, 4, 1);

      nir_intrinsic_instr *arr = nir_intrinsic_instr_create(
         s, nir_intrinsic_load_interpolated_input);
      arr->num_components = 1;
      arr->src[0] = nir_src_for_ssa(bary);
      arr->src[1] = nir_src_for_ssa(nir_imm_int(&b, 1));
      nir_intrinsic_set_base(arr, 5);
      nir_intrinsic_set_component(arr, 0);
      nir_intrinsic_set_dest_type(arr, nir_type_float32);
      nir_io_semantics sem = {};
      sem.location = VARYING_SLOT_VAR5;
      sem.num_slots = 2;
      nir_intrinsic_set_io_semantics(arr, sem);
      nir_def_init(&arr->instr, &arr->def, 1, 32);
      nir_builder_instr_insert(&b, &arr->instr);
      nir_def *v_arr = &arr->def;

      nir_if *nif =
         nir_push_if(&b, nir_flt(&b, v_cond, nir_imm_float(&b, 0.5f)));

      nir_tex_instr *tg4 = nir_tex_instr_create(s, 1);
      tg4->op = nir_texop_tg4;
      tg4->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tg4->dest_type = nir_type_float32;
      tg4->coord_components = 2;
      tg4->is_gather_implicit_lod = false;
      tg4->component = 0;
      tg4->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_vec2(&b, v_tg4, nir_imm_float(&b, 0.5f)));
      nir_def_init(&tg4->instr, &tg4->def, 4, 32);
      nir_builder_instr_insert(&b, &tg4->instr);

      nir_def *gval = nir_load_global_bounded(
         &b, 1, 32, nir_imm_int64(&b, 0x1000), nir_f2u32(&b, v_bnd),
         nir_imm_int(&b, 256), .align_mul = 4);

      nir_intrinsic_instr *ist = nir_bindless_image_store(
         &b, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_vec4(&b, v_img, v_img, v_img, v_img),
         nir_imm_int(&b, 0));
      nir_intrinsic_set_image_dim(ist, GLSL_SAMPLER_DIM_2D);
      nir_intrinsic_set_format(ist, PIPE_FORMAT_R32G32B32A32_FLOAT);
      nir_intrinsic_set_src_type(ist, nir_type_float32);

      nir_store_zs_agx(&b, nir_imm_intN_t(&b, 0xff, 16), v_zs,
                       nir_undef(&b, 1, 16), .base = 1);

      nir_def *r1 = nir_fadd(
         &b, nir_fadd(&b, nir_channel(&b, &tg4->def, 0), nir_u2f32(&b, gval)),
         v_arr);
      nir_push_else(&b, nif);
      nir_def *r2 = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, nif);
      emit_export(&b, nir_if_phi(&b, r1, r2), 8);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after sink_varyings per-lane + nonzero offset");

      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 1u);
      EXPECT_EQ(count_varyings_in_block(nir_if_first_then_block(nif)), 5u);
      ralloc_free(s);
   }

   /* Negative control: implicit-LOD tg4 and load_global_bounded -> ddx must
    * stay cross-lane and remain pinned in start_block. */
   {
      nir_shader *s = make_frag_shader("no_sink_implicit_tg4_and_bounded_ddx");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_cond = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_imp = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
      nir_def *v_ddx = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);

      nir_if *nif =
         nir_push_if(&b, nir_flt(&b, v_cond, nir_imm_float(&b, 0.5f)));

      nir_tex_instr *tg4 = nir_tex_instr_create(s, 1);
      tg4->op = nir_texop_tg4;
      tg4->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tg4->dest_type = nir_type_float32;
      tg4->coord_components = 2;
      tg4->is_gather_implicit_lod = true;
      tg4->component = 0;
      tg4->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_vec2(&b, v_imp, nir_imm_float(&b, 0.5f)));
      nir_def_init(&tg4->instr, &tg4->def, 4, 32);
      nir_builder_instr_insert(&b, &tg4->instr);

      nir_def *gval = nir_load_global_bounded(
         &b, 1, 32, nir_imm_int64(&b, 0x1000), nir_f2u32(&b, v_ddx),
         nir_imm_int(&b, 256), .align_mul = 4);
      nir_def *d = nir_ddx(&b, nir_u2f32(&b, gval));

      nir_def *r1 = nir_fadd(&b, nir_channel(&b, &tg4->def, 0), d);
      nir_push_else(&b, nif);
      nir_def *r2 = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, nif);
      emit_export(&b, nir_if_phi(&b, r1, r2), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 3u);
      EXPECT_EQ(count_varyings_in_block(nir_if_first_then_block(nif)), 0u);
      ralloc_free(s);
   }

   /* Multi-step scalar ALU chain before sample_mask_agx sinks in reverse order
    * (exposing the varying for post-kill sinking), while a 2-divergent-input
    * chain stays before sample_mask_agx to avoid widening live pressure. */
   {
      nir_shader *s = make_frag_shader("sink_multistep_alu_past_sample_mask");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *other_div = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_chain = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
      nir_def *v_other = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);

      nir_def *t1 = nir_fmul(&b, v_chain, u0);
      nir_def *t2 = nir_fadd(&b, t1, u1);

      nir_def *bad1 = nir_fmul(&b, v_other, u0);
      nir_def *bad2 = nir_fadd(&b, bad1, other_div);

      nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      emit_export(&b, nir_fadd(&b, t2, bad2), 8);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after multistep alu past sample_mask");

      nir_block *start = nir_start_block(impl);
      bool seen_sm = false;
      bool v_chain_after_sm = false;
      bool v_other_before_sm = false;
      bool t1_after_sm = false;
      bool t2_after_sm = false;
      bool bad1_before_sm = false;
      bool bad2_before_sm = false;
      nir_foreach_instr(instr, start) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
               seen_sm = true;
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_interpolated_input) {
               if (nir_intrinsic_base(intr) == 1 && seen_sm)
                  v_chain_after_sm = true;
               if (nir_intrinsic_base(intr) == 2 && !seen_sm)
                  v_other_before_sm = true;
            }
         } else if (instr == nir_def_instr(t1) && seen_sm) {
            t1_after_sm = true;
         } else if (instr == nir_def_instr(t2) && seen_sm) {
            t2_after_sm = true;
         } else if (instr == nir_def_instr(bad1) && !seen_sm) {
            bad1_before_sm = true;
         } else if (instr == nir_def_instr(bad2) && !seen_sm) {
            bad2_before_sm = true;
         }
      }
      EXPECT_TRUE(seen_sm);
      EXPECT_TRUE(v_chain_after_sm);
      EXPECT_TRUE(t1_after_sm);
      EXPECT_TRUE(t2_after_sm);
      EXPECT_TRUE(v_other_before_sm);
      EXPECT_TRUE(bad1_before_sm);
      EXPECT_TRUE(bad2_before_sm);
      ralloc_free(s);
   }
}

TEST(AgxOptLogSqrtSinkVaryings, SinkVaryingsInlineBlendInterlockBarriers)
{
   /* 1. Inline-blend + discard (sample_mask_agx) FS with uses_fbfetch_output:
    *    non-alpha varyings and scalar ALU sink past sample_mask_agx while
    *    remaining strictly before load_local_pixel_agx. */
   {
      nir_shader *s = make_frag_shader("sink_inline_blend_before_lpl");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_rgb = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 3);

      nir_def *scaled_r = nir_fmul(&b, nir_channel(&b, v_rgb, 0), u0);

      nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      nir_def *src_r = nir_fadd(&b, scaled_r, nir_channel(&b, v_rgb, 1));
      nir_def *src_g = nir_fmul(&b, nir_channel(&b, v_rgb, 2), v_alpha);
      nir_def *src = nir_vec4(&b, src_r, src_g, nir_imm_float(&b, 0.0f), v_alpha);

      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_def *blended = nir_fadd(&b, src, dst);
      nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after inline blend varying sink");

      nir_block *start = nir_start_block(impl);
      bool seen_sm = false;
      bool seen_lpl = false;
      unsigned rgb_between_sm_and_lpl = 0;
      unsigned varyings_after_lpl = 0;
      bool alpha_before_sm = false;
      bool scaled_r_between_sm_and_lpl = false;
      nir_foreach_instr(instr, start) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
               seen_sm = true;
            } else if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx) {
               seen_lpl = true;
            } else if (intr->intrinsic ==
                       nir_intrinsic_load_interpolated_input) {
               if (seen_lpl) {
                  varyings_after_lpl++;
               } else if (nir_intrinsic_base(intr) == 0 && !seen_sm) {
                  alpha_before_sm = true;
               } else if (nir_intrinsic_base(intr) == 1 && seen_sm) {
                  rgb_between_sm_and_lpl++;
               }
            }
         } else if (instr == nir_def_instr(scaled_r) && seen_sm && !seen_lpl) {
            scaled_r_between_sm_and_lpl = true;
         }
      }
      EXPECT_TRUE(seen_sm);
      EXPECT_TRUE(seen_lpl);
      EXPECT_TRUE(alpha_before_sm);
      EXPECT_EQ(rgb_between_sm_and_lpl, 3u);
      EXPECT_EQ(varyings_after_lpl, 0u);
      EXPECT_TRUE(scaled_r_between_sm_and_lpl);
      ralloc_free(s);
   }

   /* 2. Contrasting test: inline-blend FS where a varying is read ONLY after
    *    load_local_pixel_agx must NOT sink past load_local_pixel_agx (zero
    *    interlock widening), both without and with an earlier sample_mask. */
   {
      nir_shader *s = make_frag_shader("sink_inline_blend_no_interlock_widen");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_late = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);

      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_def *blended =
         nir_fadd(&b, dst, nir_vec4(&b, v_late, v_late, v_late, v_late));
      nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after contrasting no-interlock-widen");

      bool seen_lpl = false;
      bool v_late_before_lpl = false;
      nir_foreach_instr(instr, nir_start_block(impl)) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx)
            seen_lpl = true;
         else if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
                  !seen_lpl)
            v_late_before_lpl = true;
      }
      EXPECT_TRUE(seen_lpl);
      EXPECT_TRUE(v_late_before_lpl);
      ralloc_free(s);
   }

   /* 2b. With sample_mask_agx before load_local_pixel_agx, a varying read only
    *     after load_local_pixel_agx may sink past sample_mask_agx but MUST stop
    *     strictly before load_local_pixel_agx. */
   {
      nir_shader *s =
         make_frag_shader("sink_inline_blend_clamped_before_lpl_with_sm");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_late = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);

      nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_def *blended =
         nir_fadd(&b, dst, nir_vec4(&b, v_late, v_late, v_late, v_alpha));
      nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after clamped sink before lpl");

      bool seen_sm = false;
      bool seen_lpl = false;
      bool v_late_between_sm_and_lpl = false;
      bool v_late_after_lpl = false;
      nir_foreach_instr(instr, nir_start_block(impl)) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            seen_sm = true;
         } else if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx) {
            seen_lpl = true;
         } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
                    nir_intrinsic_base(intr) == 1) {
            if (seen_lpl)
               v_late_after_lpl = true;
            else if (seen_sm)
               v_late_between_sm_and_lpl = true;
         }
      }
      EXPECT_TRUE(v_late_between_sm_and_lpl);
      EXPECT_FALSE(v_late_after_lpl);
      ralloc_free(s);
   }

   /* 3. Inline-blend FS where load_local_pixel_agx is in an earlier dominating
    *    block must NOT sink varyings into post-interlock blocks, and must NOT
    *    wrap load_local_pixel_agx in a newly created uniform-guard if. */
   {
      nir_shader *s = make_frag_shader("sink_inline_blend_post_interlock_cfg");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_cond = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_branch = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);
      nir_def *v_a = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 1);
      nir_def *v_b = emit_load_varying(&b, bary, VARYING_SLOT_VAR3, 3, 1);

      nir_def *dst = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      /* Uniform bcsel placed after load_local_pixel_agx must not wrap lpl. */
      nir_def *sel = nir_bcsel(&b, ucond, v_a, v_b);

      nir_if *nif =
         nir_push_if(&b, nir_flt(&b, v_cond, nir_imm_float(&b, 0.5f)));
      nir_def *then_val = nir_fadd(&b, v_branch, sel);
      nir_push_else(&b, nif);
      nir_def *else_val = sel;
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, then_val, else_val);
      nir_def *blended =
         nir_fadd(&b, dst, nir_vec4(&b, phi, phi, phi, phi));
      nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after post-interlock cfg check");

      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 4u);
      EXPECT_EQ(count_varyings_in_block(nir_if_first_then_block(nif)), 0u);
      EXPECT_EQ(count_ifs_recursive(&impl->body), 1u);
      ralloc_free(s);
   }

   /* 4. Contrasting two-break loop test: a varying defined before a loop whose
    *    body conditionally executes load_local_pixel_agx before breaking, and
    *    used after the loop, must NOT sink into the loop header when walking
    *    up out of the post-interlock after-loop block. */
   {
      nir_shader *s = make_frag_shader("sink_inline_blend_two_break_loop");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *u_d =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *u_e =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 18), 0);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_after = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);
      nir_if *if_d = nir_push_if(&b, u_d);
      nir_def *dst_d = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_store_local_pixel_agx(&b, dst_d, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, if_d);
      nir_if *if_e = nir_push_if(&b, u_e);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, if_e);
      nir_pop_if(&b, if_d);
      nir_pop_loop(&b, loop);

      emit_export(&b, v_after, 8);

      nir_divergence_analysis(s);
      nir_metadata_require(impl, nir_metadata_instr_index);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after two-break loop check");

      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 1u);
      EXPECT_EQ(count_varyings_in_block(hdr), 0u);
      ralloc_free(s);
   }

   /* 5. Store-first MRT (opaque RT0 store_local_pixel_agx before blended RT1
    *    load_local_pixel_agx): RT0 store already acquires the colour pixel
    *    lock (0xC), so a varying read between RT0 store and RT1 load must NOT
    *    sink past RT0's store_local_pixel_agx. */
   {
      nir_shader *s = make_frag_shader("sink_inline_blend_store_first_mrt");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_rt1 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);

      nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      /* Opaque RT0 store acquires the pixel lock before RT1 blend math. */
      nir_store_local_pixel_agx(
         &b, nir_vec4(&b, v_alpha, v_alpha, v_alpha, v_alpha),
         nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16), .base = 0,
         .write_mask = 0xf, .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_def *rt1_src = nir_fmul(&b, v_rt1, u0);
      nir_def *rt1_dst = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 1,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM);
      nir_def *blended =
         nir_fadd(&b, rt1_dst, nir_vec4(&b, rt1_src, rt1_src, rt1_src, rt1_src));
      nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 1,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8G8B8A8_UNORM);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after store-first MRT sink");

      bool seen_sm = false;
      bool seen_store0 = false;
      bool v_rt1_between_sm_and_store0 = false;
      bool v_rt1_after_store0 = false;
      nir_foreach_instr(instr, nir_start_block(impl)) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            seen_sm = true;
         } else if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx &&
                    nir_intrinsic_base(intr) == 0) {
            seen_store0 = true;
         } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
                    nir_intrinsic_base(intr) == 1) {
            if (seen_store0)
               v_rt1_after_store0 = true;
            else if (seen_sm)
               v_rt1_between_sm_and_store0 = true;
         }
      }
      EXPECT_TRUE(v_rt1_between_sm_and_store0);
      EXPECT_FALSE(v_rt1_after_store0);
      ralloc_free(s);
   }

   /* 6. load_sample_groups_agx acts as a pixel-interlock barrier (also
    *    exercising the AGX2 is_agx3=false path). */
   {
      nir_shader *s = make_frag_shader("sink_sample_groups_barrier");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_alpha = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
      nir_def *v_late = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 1);

      nir_def *kill = nir_flt(&b, v_alpha, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      nir_def *sg =
         nir_load_sample_groups_agx(&b, nir_imm_intN_t(&b, 0xff, 16));
      nir_def *sum = nir_fadd(&b, v_late, nir_u2f32(&b, sg));
      emit_export(&b, sum, 8);

      nir_divergence_analysis(s);
      EXPECT_TRUE(agx_nir_opt_sink_varyings(s, false));
      nir_validate_shader(s, "after load_sample_groups barrier");

      bool seen_sm = false;
      bool seen_sg = false;
      bool v_late_between_sm_and_sg = false;
      bool v_late_after_sg = false;
      nir_foreach_instr(instr, nir_start_block(impl)) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            seen_sm = true;
         } else if (intr->intrinsic == nir_intrinsic_load_sample_groups_agx) {
            seen_sg = true;
         } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
                    nir_intrinsic_base(intr) == 1) {
            if (seen_sg)
               v_late_after_sg = true;
            else if (seen_sm)
               v_late_between_sm_and_sg = true;
         }
      }
      EXPECT_TRUE(v_late_between_sm_and_sg);
      EXPECT_FALSE(v_late_after_sg);
      ralloc_free(s);
   }

   /* 7. begin_invocation_interlock blocks sinking into post-interlock CFG
    *    blocks (and preserves valid metadata when returning false). */
   {
      nir_shader *s = make_frag_shader("sink_begin_invocation_interlock");
      s->info.fs.uses_fbfetch_output = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v_late = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);

      nir_begin_invocation_interlock(&b);
      nir_if *nif = nir_push_if(&b, ucond);
      emit_export(&b, v_late, 8);
      nir_pop_if(&b, nif);

      nir_divergence_analysis(s);
      nir_metadata_require(impl, nir_metadata_instr_index);
      EXPECT_FALSE(agx_nir_opt_sink_varyings(s, true));
      nir_validate_shader(s, "after begin_invocation_interlock barrier");

      EXPECT_EQ(count_varyings_in_block(nir_start_block(impl)), 1u);
      EXPECT_EQ(count_varyings_in_block(nir_if_first_then_block(nif)), 0u);
      ralloc_free(s);
   }
}

/* =========================================================================
 * Pass 3: agx_nir_opt_sqrt_threshold_guards
 * ========================================================================= */

static nir_shader *
build_paired_sqrt_guard_shader(bool use_preamble, bool mark_exact,
                               bool provably_nonneg, bool use_flt = false,
                               bool reversed_preamble_ramp = false)
{
   nir_shader *s = make_frag_shader("paired_sqrt_guard");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *b_off = NULL, *scale = NULL;
   if (use_preamble) {
      nir_function *pre_fn = nir_function_create(s, "@preamble");
      pre_fn->is_preamble = true;
      nir_function_impl *pre = nir_function_impl_create(pre_fn);
      impl->preamble = pre_fn;

      nir_builder pb = nir_builder_at(nir_after_impl(pre));
      if (reversed_preamble_ramp) {
         /* Reversed ramp: t = fsat((m - 2.0) * (-0.5)), so scale < 0 -> !valid. */
         nir_store_preamble(&pb, nir_imm_float(&pb, -2.0f), .base = 24,
                            .preamble_class = nir_preamble_class_general);
         nir_store_preamble(&pb, nir_imm_float(&pb, -0.5f), .base = 26,
                            .preamble_class = nir_preamble_class_general);
      } else {
         nir_def *r0 = nir_load_preamble(&pb, 1, 32, .base = 16);
         nir_def *r1 = nir_load_preamble(&pb, 1, 32, .base = 18);
         nir_store_preamble(&pb, nir_fneg(&pb, r0), .base = 24,
                            .preamble_class = nir_preamble_class_general);
         nir_store_preamble(&pb, nir_frcp(&pb, r1), .base = 26,
                            .preamble_class = nir_preamble_class_general);
      }

      b_off = nir_load_preamble(&b, 1, 32, .base = 24);
      scale = nir_load_preamble(&b, 1, 32, .base = 26);
   } else {
      b_off = nir_imm_float(&b, -1.0f);
      scale = nir_imm_float(&b, 1.0f);
   }

   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 4);
   nir_def *du_x = nir_channel(&b, v, 0);
   nir_def *du_y = nir_channel(&b, v, 1);
   nir_def *dv_x = nir_channel(&b, v, 2);
   nir_def *dv_y = nir_channel(&b, v, 3);

   nir_def *du2 = provably_nonneg
                     ? nir_ffma(&b, du_x, du_x, nir_fmul(&b, du_y, du_y))
                     : du_x;
   nir_def *dv2 = provably_nonneg
                     ? nir_ffma(&b, dv_x, dv_x, nir_fmul(&b, dv_y, dv_y))
                     : dv_x;

   /* dedup_sqrt_rsq form: bcsel(feq(x, 0), 0, x * frsq(x)) */
   nir_def *rsq_u = nir_frsq(&b, du2);
   nir_def *len_u =
      nir_bcsel(&b, nir_feq(&b, du2, nir_imm_float(&b, 0.0f)),
                nir_imm_float(&b, 0.0f), nir_fmul(&b, du2, rsq_u));
   nir_def *rsq_v = nir_frsq(&b, dv2);
   nir_def *len_v =
      nir_bcsel(&b, nir_feq(&b, dv2, nir_imm_float(&b, 0.0f)),
                nir_imm_float(&b, 0.0f), nir_fmul(&b, dv2, rsq_v));

   b.fp_math_ctrl = nir_fp_preserve_inf;
   nir_def *m = nir_fmax_agx(&b, len_u, len_v);
   b.fp_math_ctrl = mark_exact ? nir_fp_exact : nir_fp_fast_math;
   nir_def *sat = nir_fsat(&b, nir_fmul(&b, nir_fadd(&b, m, b_off), scale));
   nir_def *t = nir_fmul(&b,
                         nir_ffma(&b, nir_imm_float(&b, -2.0f), sat,
                                  nir_imm_float(&b, 3.0f)),
                         nir_fmul(&b, sat, sat));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *zero_a = nir_imm_float(&b, 0.0f);
   nir_def *cond_a = use_flt ? nir_flt(&b, t, nir_imm_float(&b, 1.0f))
                             : nir_fneu_imm(&b, t, 1.0f);
   nir_if *if_a = nir_push_if(&b, cond_a);
   /* Arm A reuses rsq_u and rsq_v! */
   nir_def *a_val = nir_ffma(&b, rsq_u, du_x, nir_fmul(&b, rsq_v, dv_x));
   nir_pop_if(&b, if_a);
   nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

   nir_def *cond_b = use_flt ? nir_flt(&b, nir_imm_float(&b, 0.0f), t)
                             : nir_fneu_imm(&b, t, 0.0f);
   nir_if *if_b = nir_push_if(&b, cond_b);
   nir_def *b_sum = nir_fadd(&b, du_y, dv_y);
   nir_def *diff = nir_ffma(&b, b_sum, nir_imm_float(&b, 0.25f), nir_fneg(&b, a_phi));
   nir_def *blended = nir_ffma(&b, t, diff, a_phi);
   nir_pop_if(&b, if_b);
   nir_def *res = nir_if_phi(&b, blended, a_phi);

   emit_export(&b, res, 8);
   return s;
}

TEST(AgxOptSqrtThresholdGuards, PairedConstThresholdsSinkRsqAndSpecializeElse)
{
   nir_shader *s = build_paired_sqrt_guard_shader(false, false, true);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_divergence_analysis(s);

   EXPECT_TRUE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
   nir_validate_shader(s, "after sqrt threshold guards (const)");
   nir_opt_constant_folding(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);

   /* Start block must have ZERO frsq and ZERO fsqrt (only fmax_agx + fge)! */
   nir_block *start = nir_start_block(impl);
   EXPECT_EQ(count_alu_op_in_block(start, nir_op_frsq), 0u);
   EXPECT_EQ(count_alu_op_in_block(start, nir_op_fsqrt), 0u);

   /* Outer if_a's then block gets both sunk frsq ops; if_b gets nested if! */
   nir_if *if_a = nullptr, *if_b = nullptr;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         if (!if_a)
            if_a = nir_cf_node_as_if(node);
         else if (!if_b)
            if_b = nir_cf_node_as_if(node);
      }
   }
   ASSERT_NE(if_a, nullptr);
   ASSERT_NE(if_b, nullptr);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_then_block(if_a), nir_op_frsq), 2u);

   /* Inside if_b's then list, there is a nested if (need_a): then has 1 fsqrt,
    * else has 0 fsqrt and 0 ffma (specialized to b_sum * 0.25). */
   nir_if *if_blend = nullptr;
   foreach_list_typed(nir_cf_node, node, node, &if_b->then_list) {
      if (node->type == nir_cf_node_if)
         if_blend = nir_cf_node_as_if(node);
   }
   ASSERT_NE(if_blend, nullptr);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_then_block(if_blend), nir_op_fsqrt), 1u);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_else_block(if_blend), nir_op_fsqrt), 0u);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_else_block(if_blend), nir_op_ffma), 0u);

   /* a_phi's b3 incoming value must be undef (not 0.0). */
   nir_block *b_mid = nir_cf_node_as_block(nir_cf_node_next(&if_a->cf_node));
   nir_block *b3 = nir_if_first_else_block(if_a);
   bool checked_phi = false;
   nir_foreach_phi(phi, b_mid) {
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == b3) {
            EXPECT_EQ(nir_def_instr(ps->src.ssa)->type, nir_instr_type_undef);
            checked_phi = true;
         }
      }
   }
   EXPECT_TRUE(checked_phi);

   ralloc_free(s);
}

TEST(AgxOptSqrtThresholdGuards, PairedPreambleThresholdsAndBudgetCap)
{
   /* Tight preamble budget: must refuse cleanly. */
   {
      nir_shader *s = build_paired_sqrt_guard_shader(true, false, true);
      nir_divergence_analysis(s);
      uint16_t push = 30;
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, true, 32, &push));
      EXPECT_EQ(push, 30u);
      ralloc_free(s);
   }

   /* Sufficient preamble budget: appends e0_sq, e1_sq and updates push_count. */
   {
      nir_shader *s = build_paired_sqrt_guard_shader(true, false, true);
      nir_divergence_analysis(s);
      uint16_t push = 28;
      EXPECT_TRUE(agx_nir_opt_sqrt_threshold_guards(s, true, 192, &push));
      nir_validate_shader(s, "after sqrt threshold guards (preamble)");
      EXPECT_EQ(push, 32u);
      ralloc_free(s);
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsExactAndNonNonnegSources)
{
   {
      nir_shader *s = build_paired_sqrt_guard_shader(false, true, true);
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
      ralloc_free(s);
   }
   {
      nir_shader *s = build_paired_sqrt_guard_shader(false, false, false);
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
      ralloc_free(s);
   }
}

static bool
find_preamble_store_const_f32(nir_function_impl *pre, int base,
                              float *val_out)
{
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_base(intr) == base &&
             nir_src_is_const(intr->src[0])) {
            *val_out = (float)nir_src_as_float(intr->src[0]);
            return true;
         }
      }
   }
   return false;
}

TEST(AgxOptSqrtThresholdGuards, PreambleFltEndpointsCase2ReversedRampSafe)
{
   /* Case 2 with nir_op_flt endpoint guards (flt(t, 1.0) / flt(0.0, t)) and a
    * dynamic preamble reversed ramp (scale = -0.5 < 0 -> !valid). */
   for (bool reversed : {false, true}) {
      nir_shader *s =
         build_paired_sqrt_guard_shader(true, false, true, true, reversed);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_divergence_analysis(s);

      uint16_t push = 28;
      EXPECT_TRUE(agx_nir_opt_sqrt_threshold_guards(s, true, 192, &push));
      nir_validate_shader(s, "after sqrt threshold guards (flt case 2)");
      EXPECT_EQ(push, 32u);

      nir_opt_constant_folding(s);
      nir_opt_copy_prop(s);
      nir_opt_dce(s);

      nir_if *if_a = nullptr, *if_b = nullptr;
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if) {
            if (!if_a)
               if_a = nir_cf_node_as_if(node);
            else if (!if_b)
               if_b = nir_cf_node_as_if(node);
         }
      }
      ASSERT_NE(if_a, nullptr);
      ASSERT_NE(if_b, nullptr);

      /* if_a must use !fge(m2, e1_sq) (preserving NaN/Inf) so e1_sq == NaN
       * evaluates to conservative-true for all m2. */
      const uint32_t want_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      ASSERT_TRUE(nir_def_is_alu(if_a->condition.ssa));
      nir_alu_instr *not_a = nir_def_as_alu(if_a->condition.ssa);
      EXPECT_EQ(not_a->op, nir_op_inot);
      ASSERT_TRUE(nir_def_is_alu(not_a->src[0].src.ssa));
      nir_alu_instr *fge_a = nir_def_as_alu(not_a->src[0].src.ssa);
      EXPECT_EQ(fge_a->op, nir_op_fge);
      EXPECT_EQ((uint32_t)fge_a->fp_math_ctrl & want_ctrl, want_ctrl);

      /* if_b must use flt(e0_sq, m2) (preserving NaN/Inf). */
      ASSERT_TRUE(nir_def_is_alu(if_b->condition.ssa));
      nir_alu_instr *flt_b = nir_def_as_alu(if_b->condition.ssa);
      EXPECT_EQ(flt_b->op, nir_op_flt);
      EXPECT_EQ((uint32_t)flt_b->fp_math_ctrl & want_ctrl, want_ctrl);

      if (reversed) {
         float e0_sq = 0.0f, e1_sq = 0.0f;
         ASSERT_TRUE(find_preamble_store_const_f32(impl->preamble->impl, 28, &e0_sq));
         ASSERT_TRUE(find_preamble_store_const_f32(impl->preamble->impl, 30, &e1_sq));
         EXPECT_TRUE(std::isinf(e0_sq) && e0_sq < 0.0f);
         EXPECT_TRUE(std::isnan(e1_sq));

         /* Verify emitted guard semantics across edge cases, including x = 1.0
          * (where reversed ramp gives t = 0.5), 0, +Inf, -Inf, and NaN:
          *   - need_a && need_b are both true for all finite m2 >= 0 and +Inf
          *   - need_a == true && need_b == false for m2 == NaN / -Inf
          *   - !need_a && !need_b is NEVER true (a_phi's b3 undef is safe). */
         const float samples[] = {
            0.0f,
            -0.0f,
            1.0f,
            4.0f,
            -1.0f,
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
         };
         for (float m2 : samples) {
            const bool need_a = !(m2 >= e1_sq);
            const bool need_b = (e0_sq < m2);
            EXPECT_TRUE(need_a);
            EXPECT_FALSE(!need_a && !need_b);
            if (std::isnan(m2) || (std::isinf(m2) && m2 < 0.0f))
               EXPECT_FALSE(need_b);
            else
               EXPECT_TRUE(need_b);
         }
      }

      ralloc_free(s);
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsStandaloneCase1SingleGuards)
{
   /* Standalone single guards without a paired if_b blend recomputing t_sunk
    * cannot safely widen their condition with a margin or !valid fallback and
    * must be rejected across both const/preamble and flt/fneu forms. */
   for (bool use_preamble : {false, true}) {
      for (bool check_high_endpoint : {true, false}) {
         for (bool use_flt : {false, true}) {
            nir_shader *s = make_frag_shader("case1_single_guard_reject");
            nir_function_impl *impl = nir_shader_get_entrypoint(s);
            nir_builder b = nir_builder_at(nir_after_impl(impl));

            nir_def *b_off = nullptr, *scale = nullptr;
            if (use_preamble) {
               nir_function *pre_fn = nir_function_create(s, "@preamble");
               pre_fn->is_preamble = true;
               nir_function_impl *pre = nir_function_impl_create(pre_fn);
               impl->preamble = pre_fn;

               nir_builder pb = nir_builder_at(nir_after_impl(pre));
               nir_store_preamble(&pb, nir_imm_float(&pb, -2.0f), .base = 24,
                                  .preamble_class = nir_preamble_class_general);
               nir_store_preamble(&pb, nir_imm_float(&pb, -0.5f), .base = 26,
                                  .preamble_class = nir_preamble_class_general);

               b_off = nir_load_preamble(&b, 1, 32, .base = 24);
               scale = nir_load_preamble(&b, 1, 32, .base = 26);
            } else {
               b_off = nir_imm_float(&b, -1.0f);
               scale = nir_imm_float(&b, 1.0f);
            }

            nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
            nir_def *vx = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 1);
            nir_def *x = nir_fmul(&b, vx, vx); /* provably >= 0 */
            nir_def *t =
               nir_fsat(&b, nir_fmul(&b, nir_fadd(&b, nir_fsqrt(&b, x), b_off),
                                     scale));

            nir_def *cond = nullptr;
            if (check_high_endpoint) {
               cond = use_flt ? nir_flt(&b, t, nir_imm_float(&b, 1.0f))
                              : nir_fneu_imm(&b, t, 1.0f);
            } else {
               cond = use_flt ? nir_flt(&b, nir_imm_float(&b, 0.0f), t)
                              : nir_fneu_imm(&b, t, 0.0f);
            }
            nir_if *nif = nir_push_if(&b, cond);
            nir_def *r1 = nir_fadd_imm(&b, vx, 1.0f);
            nir_push_else(&b, nif);
            nir_def *r2 = nir_imm_float(&b, 0.0f);
            nir_pop_if(&b, nif);
            emit_export(&b, nir_if_phi(&b, r1, r2), 8);

            nir_divergence_analysis(s);
            uint16_t push = 28;
            EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(
               s, use_preamble, use_preamble ? 192 : 0,
               use_preamble ? &push : nullptr));
            EXPECT_EQ(push, 28u);
            EXPECT_EQ(count_alu_op(s, nir_op_fsqrt), 1u);

            ralloc_free(s);
         }
      }
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsUnderflowingE1Sq)
{
   /* When e0 < 0 (raw_e0 = -1.0) and tiny positive e1 underflows e1^2 to 0.0f,
    * raw_e1 == 0.0f must be rejected (const) / marked !valid (preamble) so
    * m2 == 0.0f cannot falsely satisfy fge(0.0f, 0.0f). */
   for (bool use_preamble : {false, true}) {
      nir_shader *s = make_frag_shader(use_preamble ? "preamble_underflow_e1"
                                                    : "const_underflow_e1");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_function_impl *pre = nullptr;
      nir_def *b_off = nullptr, *scale = nullptr;
      if (use_preamble) {
         nir_function *pre_fn = nir_function_create(s, "@preamble");
         pre_fn->is_preamble = true;
         pre = nir_function_impl_create(pre_fn);
         impl->preamble = pre_fn;

         nir_builder pb = nir_builder_at(nir_after_impl(pre));
         nir_store_preamble(&pb, nir_imm_float(&pb, 1e-25f), .base = 24,
                            .preamble_class = nir_preamble_class_general);
         nir_store_preamble(&pb, nir_imm_float(&pb, 0.5e25f), .base = 26,
                            .preamble_class = nir_preamble_class_general);

         b_off = nir_load_preamble(&b, 1, 32, .base = 24);
         scale = nir_load_preamble(&b, 1, 32, .base = 26);
      } else {
         b_off = nir_imm_float(&b, 1e-25f);
         scale = nir_imm_float(&b, 0.5e25f);
      }

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *x = nir_fmul(&b, vx, vx);
      nir_def *t =
         nir_fsat(&b, nir_fmul(&b, nir_fadd(&b, nir_fsqrt(&b, x), b_off),
                               scale));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_flt(&b, t, nir_imm_float(&b, 1.0f)));
      nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), t));
      nir_def *diff = nir_fadd(&b, vy, nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      emit_export(&b, nir_if_phi(&b, blended, a_phi), 8);

      nir_divergence_analysis(s);
      if (!use_preamble) {
         EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
      } else {
         uint16_t push = 28;
         EXPECT_TRUE(agx_nir_opt_sqrt_threshold_guards(s, true, 192, &push));
         nir_validate_shader(s, "after sqrt threshold guards (underflow e1)");
         nir_opt_constant_folding(s);

         float e0_sq = 0.0f, e1_sq = 0.0f;
         ASSERT_TRUE(find_preamble_store_const_f32(pre, 28, &e0_sq));
         ASSERT_TRUE(find_preamble_store_const_f32(pre, 30, &e1_sq));
         EXPECT_TRUE(std::isinf(e0_sq) && e0_sq < 0.0f);
         EXPECT_TRUE(std::isnan(e1_sq));
      }
      ralloc_free(s);
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsSideEffectsInIfA)
{
   /* Case 2 widens if_a in the margin band and on !valid, so any side effect
    * in if_a->then_list (including inside nested CF) must be rejected. */
   for (int kind = 0; kind < 4; ++kind) {
      nir_shader *s = make_frag_shader("case2_side_effect_if_a");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *x = nir_fmul(&b, vx, vx);
      nir_def *t =
         nir_fsat(&b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
      nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
      if (kind == 0) {
         nir_store_global(&b, a_val, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      } else if (kind == 1) {
         nir_demote(&b);
      } else if (kind == 2) {
         nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                             nir_imm_intN_t(&b, 0, 16));
      } else {
         nir_if *nested =
            nir_push_if(&b, nir_flt(&b, vy, nir_imm_float(&b, 0.5f)));
         nir_store_global(&b, a_val, nir_imm_int64(&b, 0x1000), .align_mul = 4);
         nir_pop_if(&b, nested);
      }
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
      nir_def *diff = nir_fadd(&b, vy, nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      emit_export(&b, nir_if_phi(&b, blended, a_phi), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr))
         << "side-effect kind " << kind << " in if_a should be rejected";
      ralloc_free(s);
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsSideEffectsAndNonSpeculatableLoadsInIfB)
{
   /* Case 2 widens if_b in the margin band and on !valid, so any side effect,
    * non-speculatable load, or implicit-derivative tex in b5 must be rejected. */
   for (int kind = 0; kind < 6; ++kind) {
      nir_shader *s = make_frag_shader("case2_side_effect_if_b");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *x = nir_fmul(&b, vx, vx);
      nir_def *t =
         nir_fsat(&b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
      nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
      nir_def *b_val = vy;
      if (kind == 0) {
         nir_store_global(&b, b_val, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      } else if (kind == 1) {
         nir_demote(&b);
      } else if (kind == 2) {
         nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                             nir_imm_intN_t(&b, 0, 16));
      } else if (kind == 3) {
         nir_def *ssbo = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                       nir_imm_int(&b, 0));
         b_val = nir_fadd(&b, b_val, ssbo);
      } else if (kind == 4) {
         nir_def *g = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x2000),
                                      .align_mul = 4);
         b_val = nir_fadd(&b, b_val, g);
      } else {
         nir_tex_instr *tex = nir_tex_instr_create(s, 1);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->texture_index = 0;
         tex->sampler_index = 0;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, vx, vy));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         b_val = nir_fadd(&b, b_val, nir_channel(&b, &tex->def, 0));
      }
      nir_def *diff = nir_fadd(&b, b_val, nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      emit_export(&b, nir_if_phi(&b, blended, a_phi), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr))
         << "bad instr kind " << kind << " in b5 should be rejected";
      ralloc_free(s);
   }
}

TEST(AgxOptSqrtThresholdGuards, RejectsNonSpeculatableUniformTexInGuards)
{
   /* Uniform bindless explicit-LOD texture ops with can_speculate == false must
    * NOT be speculated in either if_a or if_b, whereas can_speculate == true
    * (e.g. Borealis soft-fault shaders) continues to optimize. */
   for (bool in_if_a : {true, false}) {
      for (bool can_speculate : {false, true}) {
         SCOPED_TRACE(in_if_a ? "in_if_a" : "in_if_b");
         SCOPED_TRACE(can_speculate ? "can_speculate" : "no_speculate");

         nir_shader *s = make_frag_shader("case2_uniform_bindless_txl");
         nir_function_impl *impl = nir_shader_get_entrypoint(s);
         nir_builder b = nir_builder_at(nir_after_impl(impl));

         nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
         nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
         nir_def *vx = nir_channel(&b, v, 0);
         nir_def *vy = nir_channel(&b, v, 1);
         nir_def *x = nir_fmul(&b, vx, vx);
         nir_def *t = nir_fsat(
            &b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));
         nir_def *tex_h = nir_load_preamble(&b, 1, 32, .base = 0);
         nir_def *samp_h = nir_load_preamble(&b, 1, 32, .base = 2);

         auto emit_bindless_txl = [&]() -> nir_def * {
            nir_tex_instr *tex = nir_tex_instr_create(s, 4);
            tex->op = nir_texop_txl;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->texture_non_uniform = false;
            tex->sampler_non_uniform = false;
            tex->can_speculate = can_speculate;
            tex->src[0] =
               nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, vx, vy));
            tex->src[1] =
               nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            tex->src[2] =
               nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
            tex->src[3] =
               nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            return nir_channel(&b, &tex->def, 0);
         };

         nir_def *zero_a = nir_imm_float(&b, 0.0f);
         nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
         nir_def *a_val =
            in_if_a ? emit_bindless_txl() : nir_fadd_imm(&b, vx, 1.0f);
         nir_pop_if(&b, if_a);
         nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

         nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
         nir_def *b_val = in_if_a ? vy : emit_bindless_txl();
         nir_def *diff = nir_fadd(&b, b_val, nir_fneg(&b, a_phi));
         nir_def *blended = nir_ffma(&b, t, diff, a_phi);
         nir_pop_if(&b, if_b);
         emit_export(&b, nir_if_phi(&b, blended, a_phi), 8);

         nir_divergence_analysis(s);
         EXPECT_EQ(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr),
                   can_speculate);
         nir_validate_shader(s, "after uniform bindless txl guard");
         ralloc_free(s);
      }
   }
}

TEST(AgxOptSqrtThresholdGuards, NonIdentityBlendTailGuardedAtEndpoints)
{
   /* Pure blend_tail `res = b_val + t * a_phi` does NOT reduce to a_phi at
    * t == 0.0 and does NOT cancel a_phi at t == 1.0. Verify Case 2 guards
    * a_phi -> 0.0 at t_sunk == 1.0 and output -> a_phi at t_sunk == 0.0 inside
    * blend_then, while collapsing blend_else at t == 1.0, a_phi == 0.0. */
   nir_shader *s = make_frag_shader("case2_non_identity_blend_tail");
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
   nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
   nir_def *vx = nir_channel(&b, v, 0);
   nir_def *vy = nir_channel(&b, v, 1);
   nir_def *x = nir_fmul(&b, vx, vx);
   nir_def *t =
      nir_fsat(&b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));

   nir_def *zero_a = nir_imm_float(&b, 0.0f);
   nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
   nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
   nir_pop_if(&b, if_a);
   nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

   nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
   nir_def *b_val = nir_fadd_imm(&b, vy, 2.0f);
   nir_def *blended = nir_ffma(&b, t, a_phi, b_val);
   nir_pop_if(&b, if_b);
   emit_export(&b, nir_if_phi(&b, blended, a_phi), 8);

   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
   nir_validate_shader(s, "after non-identity blend_tail guard");

   nir_if *if_blend = nullptr;
   foreach_list_typed(nir_cf_node, node, node, &if_b->then_list) {
      if (node->type == nir_cf_node_if)
         if_blend = nir_cf_node_as_if(node);
   }
   ASSERT_NE(if_blend, nullptr);

   nir_block *blend_then = nir_if_first_then_block(if_blend);
   nir_block *blend_else = nir_if_first_else_block(if_blend);
   nir_block *b_after_blend = nir_if_last_then_block(if_b);

   /* blend_else collapses ffma(1.0, 0.0, b_val) -> b_val (no ffma). */
   EXPECT_EQ(count_alu_op_in_block(blend_else, nir_op_ffma), 0u);

   /* Find if_blend's phi in b_after_blend and verify its blend_then incoming
    * value is bcsel(flt(0.0, t_sunk), ffma(t_sunk, masked_a_phi, b_val), a_phi)
    * where masked_a_phi == bcsel(fneu(t_sunk, 1.0), a_phi, 0.0). */
   const uint32_t want_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *then_out = nullptr;
   nir_foreach_phi(phi, b_after_blend) {
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == blend_then)
            then_out = ps->src.ssa;
      }
   }
   ASSERT_NE(then_out, nullptr);
   ASSERT_TRUE(nir_def_is_alu(then_out));
   nir_alu_instr *out_sel = nir_def_as_alu(then_out);
   EXPECT_EQ(out_sel->op, nir_op_bcsel);
   EXPECT_EQ(out_sel->src[2].src.ssa, a_phi);

   ASSERT_TRUE(nir_def_is_alu(out_sel->src[0].src.ssa));
   nir_alu_instr *t_gt_zero = nir_def_as_alu(out_sel->src[0].src.ssa);
   EXPECT_EQ(t_gt_zero->op, nir_op_flt);
   EXPECT_EQ((uint32_t)t_gt_zero->fp_math_ctrl & want_ctrl, want_ctrl);
   ASSERT_TRUE(nir_def_is_const(t_gt_zero->src[0].src.ssa));
   EXPECT_EQ(nir_src_as_float(t_gt_zero->src[0].src), 0.0);
   nir_def *t_sunk = t_gt_zero->src[1].src.ssa;

   ASSERT_TRUE(nir_def_is_alu(out_sel->src[1].src.ssa));
   nir_alu_instr *tail_fma = nir_def_as_alu(out_sel->src[1].src.ssa);
   EXPECT_EQ(tail_fma->op, nir_op_ffma);
   EXPECT_EQ(tail_fma->src[0].src.ssa, t_sunk);

   ASSERT_TRUE(nir_def_is_alu(tail_fma->src[1].src.ssa));
   nir_alu_instr *a_sel = nir_def_as_alu(tail_fma->src[1].src.ssa);
   EXPECT_EQ(a_sel->op, nir_op_bcsel);
   EXPECT_EQ(a_sel->src[1].src.ssa, a_phi);
   ASSERT_TRUE(nir_def_is_const(a_sel->src[2].src.ssa));
   EXPECT_EQ(nir_src_as_float(a_sel->src[2].src), 0.0);

   ASSERT_TRUE(nir_def_is_alu(a_sel->src[0].src.ssa));
   nir_alu_instr *t_ne_one = nir_def_as_alu(a_sel->src[0].src.ssa);
   EXPECT_EQ(t_ne_one->op, nir_op_fneu);
   EXPECT_EQ((uint32_t)t_ne_one->fp_math_ctrl & want_ctrl, want_ctrl);
   EXPECT_EQ(t_ne_one->src[0].src.ssa, t_sunk);
   ASSERT_TRUE(nir_def_is_const(t_ne_one->src[1].src.ssa));
   EXPECT_EQ(nir_src_as_float(t_ne_one->src[1].src), 1.0);

   ralloc_free(s);
}

TEST(AgxOptSqrtThresholdGuards, RejectsExternalAPhiUseAndNonTailEndPhi)
{
   /* External use of a_phi outside blend_tail and b_end's b6 edge would
    * observe A_j instead of 0.0 when if_a is over-entered at t == 1.0. */
   {
      nir_shader *s = make_frag_shader("case2_external_a_phi_use");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *x = nir_fmul(&b, vx, vx);
      nir_def *t =
         nir_fsat(&b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
      nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
      nir_def *diff = nir_fadd(&b, vy, nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      nir_def *res = nir_if_phi(&b, blended, a_phi);
      emit_export(&b, nir_fadd(&b, res, a_phi), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
      ralloc_free(s);
   }

   /* Non-tail live-out phi in b_end would observe b5's value instead of b6's
    * value when if_b is over-entered at t == 0.0. */
   {
      nir_shader *s = make_frag_shader("case2_non_tail_end_phi");
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_after_impl(impl));

      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *v = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 2);
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *x = nir_fmul(&b, vx, vx);
      nir_def *t =
         nir_fsat(&b, nir_fadd(&b, nir_fsqrt(&b, x), nir_imm_float(&b, -1.0f)));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
      nir_def *a_val = nir_fadd_imm(&b, vx, 1.0f);
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
      nir_def *b_val = nir_fadd_imm(&b, vy, 2.0f);
      nir_def *diff = nir_fadd(&b, b_val, nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      nir_def *res = nir_if_phi(&b, blended, a_phi);
      nir_def *extra = nir_if_phi(&b, b_val, zero_a);
      emit_export(&b, nir_fadd(&b, res, extra), 8);

      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_sqrt_threshold_guards(s, false, 0, nullptr));
      ralloc_free(s);
   }
}

/* =========================================================================
 * End-to-end compile across all AGX chips (G13G..G18G)
 * ========================================================================= */

TEST(AgxOptLogSqrtSinkVaryings, EndToEndCompileAllChips)
{
   const std::array<enum agx_chip, 7> chips = {
      AGX_CHIP_G13G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      nir_shader *s = make_frag_shader("e2e_rgss_all_chips");
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));

      nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *u2 = nir_load_preamble(&b, 1, 32, .base = 20);
      nir_def *bary = emit_barycentric(&b, INTERP_MODE_SMOOTH);
      nir_def *var0 = emit_load_varying(&b, bary, VARYING_SLOT_VAR0, 0, 4);
      nir_def *var1 = emit_load_varying(&b, bary, VARYING_SLOT_VAR1, 1, 4);
      nir_def *var2 = emit_load_varying(&b, bary, VARYING_SLOT_VAR2, 2, 4);

      nir_def *u = nir_channel(&b, var1, 0);
      nir_def *v = nir_channel(&b, var1, 1);

      nir_if *if_mode = nir_push_if(&b, nir_ine_imm(&b, u0, 0));
      nir_def *dx_u = nir_ddx(&b, u);
      nir_def *dx_v = nir_ddx(&b, v);
      nir_def *dy_u = nir_ddy(&b, u);
      nir_def *dy_v = nir_ddy(&b, v);
      nir_def *dx2 = nir_ffma(&b, dx_u, dx_u, nir_fmul(&b, dx_v, dx_v));
      nir_def *dy2 = nir_ffma(&b, dy_u, dy_u, nir_fmul(&b, dy_v, dy_v));
      nir_def *lx = nir_fsqrt(&b, dx2);
      nir_def *ly = nir_fsqrt(&b, dy2);
      nir_def *gm = nir_fsqrt(&b, nir_fmul(&b, nir_fmin(&b, lx, ly),
                                           nir_fmax(&b, lx, ly)));
      nir_def *lod = nir_flog2(&b, nir_fmul(&b, gm, nir_u2f32(&b, u1)));

      nir_def *du2 = nir_ffma(&b, dx_u, dx_u, nir_fmul(&b, dy_u, dy_u));
      nir_def *dv2 = nir_ffma(&b, dx_v, dx_v, nir_fmul(&b, dy_v, dy_v));
      nir_def *sat = nir_fsat(&b, nir_fadd(&b, nir_fmax(&b, nir_fsqrt(&b, du2),
                                                        nir_fsqrt(&b, dv2)),
                                           nir_imm_float(&b, -1.0f)));
      nir_def *t = nir_fmul(&b,
                            nir_ffma(&b, nir_imm_float(&b, -2.0f), sat,
                                     nir_imm_float(&b, 3.0f)),
                            nir_fmul(&b, sat, sat));

      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
      nir_def *a_val = nir_fadd(&b, u, v);
      nir_pop_if(&b, if_a);
      nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

      nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
      nir_def *diff = nir_ffma(&b, lod, nir_imm_float(&b, 0.25f), nir_fneg(&b, a_phi));
      nir_def *blended = nir_ffma(&b, t, diff, a_phi);
      nir_pop_if(&b, if_b);
      nir_def *r_rgss = nir_if_phi(&b, blended, a_phi);

      nir_push_else(&b, if_mode);
      nir_def *r_alt = nir_fadd(&b, nir_ddx(&b, u), nir_ddy(&b, v));
      nir_pop_if(&b, if_mode);
      nir_def *r = nir_if_phi(&b, r_rgss, r_alt);

      nir_def *cr = nir_fmul(&b, r, nir_channel(&b, var0, 0));
      nir_def *ca = nir_fmul(&b, r, nir_channel(&b, var0, 3));
      nir_def *kill = nir_flt(&b, ca, nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      nir_def *fog_sel = nir_bcsel(
         &b, nir_ine_imm(&b, u2, 0),
         nir_fmax(&b, nir_channel(&b, var2, 2), nir_channel(&b, var2, 3)),
         nir_channel(&b, var1, 2));
      emit_export(&b, nir_fadd(&b, cr, fog_sel), 8);
      emit_export(&b, ca, 10);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 24;
      key.g17p_native_uniforms = true;
      key.fs.nr_samples = 1;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
         << "compile failed for chip " << chip;
      EXPECT_EQ(part.info.stats.spills, 0u) << "unexpected spill on chip " << chip;
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(s);
   }
}

} /* namespace */
