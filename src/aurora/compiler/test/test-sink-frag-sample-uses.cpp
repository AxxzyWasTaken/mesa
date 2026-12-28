/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
}

namespace {

static nir_def *
emit_tex2d(nir_builder *b, nir_def *coord, unsigned bit_size, unsigned tex_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = bit_size == 16 ? nir_type_float16 : nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(b, 0.0));
   nir_def_init(&tex->instr, &tex->def, 4, bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_f2f16_in_block(nir_block *blk)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_op op = nir_instr_as_alu(instr)->op;
      if (op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz)
         n++;
   }
   return n;
}

static nir_alu_instr *
emit_f2f16_with_ctrl(nir_builder *b, nir_def *src32, unsigned fp_math_ctrl)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_f2f16);
   alu->fp_math_ctrl = fp_math_ctrl;
   alu->src[0].src = nir_src_for_ssa(src32);
   nir_def_init(&alu->instr, &alu->def, 1, 16);
   nir_builder_instr_insert(b, &alu->instr);
   return alu;
}

static void
emit_frag_out(nir_builder *b, nir_def *out)
{
   nir_store_local_pixel_agx(b, out, nir_imm_intN_t(b, 0xff, 16),
                             nir_undef(b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
}

} /* namespace */

/* Consecutive guarded FP16 textures with intervening blend ALU: the blend ALU
 * sinks to the merge block after the last texture `if` in producer-before-
 * consumer order, textures never move, sample-independent ALU stays put, and
 * the pass is idempotent. */
TEST(SinkFragSampleUses, ConsecutiveGuardedFP16TexturesSinkBlendAlu)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guarded_fp16_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *w = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *t[3], *p[3], *blend[3], *indep = nullptr;
   nir_def *acc = nir_imm_float16(&b, 0.25);

   for (unsigned i = 0; i < 3; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      t[i] = emit_tex2d(&b, uv, 16, i);
      nir_def *ch = nir_channel(&b, t[i], 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      p[i] = nir_if_phi(&b, ch, one);
      blend[i] = nir_ffma(&b, p[i], w, acc);
      acc = blend[i];
      if (i == 0)
         indep = nir_iadd_imm(&b, flags, 7);
   }

   nir_def *out = nir_vec4(&b, acc, acc, acc, nir_u2f16(&b, indep));
   emit_frag_out(&b, out);
   nir_validate_shader(b.shader, "before");

   nir_block *b_t0 = nir_def_block(t[0]);
   nir_block *b_t1 = nir_def_block(t[1]);
   nir_block *b_t2 = nir_def_block(t[2]);
   nir_block *b_indep = nir_def_block(indep);
   nir_block *b_final = nir_def_block(blend[2]);
   ASSERT_NE(nir_def_block(blend[0]), b_final);
   ASSERT_NE(nir_def_block(blend[1]), b_final);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* Textures and sample-independent ALU never move. */
   EXPECT_EQ(nir_def_block(t[0]), b_t0);
   EXPECT_EQ(nir_def_block(t[1]), b_t1);
   EXPECT_EQ(nir_def_block(t[2]), b_t2);
   EXPECT_EQ(nir_def_block(indep), b_indep);

   /* Blend consumers sink to the final merge block in order. */
   EXPECT_EQ(nir_def_block(blend[0]), b_final);
   EXPECT_EQ(nir_def_block(blend[1]), b_final);
   EXPECT_EQ(nir_def_block(blend[2]), b_final);

   int pos0 = -1, pos1 = -1, pos2 = -1, idx = 0;
   nir_foreach_instr(instr, b_final) {
      if (instr == nir_def_instr(blend[0]))
         pos0 = idx;
      if (instr == nir_def_instr(blend[1]))
         pos1 = idx;
      if (instr == nir_def_instr(blend[2]))
         pos2 = idx;
      idx++;
   }
   EXPECT_GE(pos0, 0);
   EXPECT_LT(pos0, pos1);
   EXPECT_LT(pos1, pos2);

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Nested-if recursion: a guarded texture chain inside an outer `if` arm also
 * sinks its intervening blend ALU. */
TEST(SinkFragSampleUses, NestedIfChainSinksInsideThenArm)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nested_guarded_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *zero = nir_imm_float16(&b, 0.0);
   nir_def *half = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *blend0 = nullptr;
   nir_def *blend1 = nullptr;

   nir_push_if(&b, nir_ine_imm(&b, flags, 0));
   {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
      nir_def *c0 = nir_channel(&b, t0, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, c0, half);
      blend0 = nir_fmul_imm(&b, p0, 2.0);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
      nir_def *c1 = nir_channel(&b, t1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, c1, one);
      blend1 = nir_fadd(&b, blend0, p1);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, blend1, zero);

   emit_frag_out(&b, nir_vec4(&b, res, res, res, res));
   nir_validate_shader(b.shader, "before");

   nir_block *b_blend1 = nir_def_block(blend1);
   ASSERT_NE(nir_def_block(blend0), b_blend1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");
   EXPECT_EQ(nir_def_block(blend0), b_blend1);

   ralloc_free(b.shader);
}

/* Under DenormPreserve 16, guarded 32-bit texture samples end with `f2f16`
 * feeding a merge phi whose fallback is a lossless FP16 constant (+0.0, -0.0,
 * or normal finite) or undef. The pass pulls `f2f16` out of the `then` arm
 * (preserving fp_math_ctrl) and sinks both `f2f16` and downstream blend ALU
 * past subsequent guarded texture `if`s. */
TEST(SinkFragSampleUses, DenormPreserveF2f16PhiSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "f2f16_phi_sink");
   b.shader->info.io_lowered = true;
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);

   const unsigned ctrl = nir_fp_exact | nir_fp_preserve_inf;
   const uint16_t fallbacks[3] = {
      _mesa_float_to_half(1.0f),
      0x8000u, /* -0.0h: exact roundtrip */
      _mesa_float_to_half(0.5f),
   };

   nir_block *then_blks[3];
   nir_def *blends[3];
   nir_def *acc = nir_imm_float16(&b, 0.0);

   for (unsigned i = 0; i < 3; ++i) {
      nir_def *fb =
         (i == 2) ? nir_undef(&b, 1, 16) : nir_imm_intN_t(&b, fallbacks[i], 16);
      nir_if *nif =
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      then_blks[i] = nir_if_first_then_block(nif);
      nir_def *t = emit_tex2d(&b, uv, 32, i);
      nir_alu_instr *conv =
         emit_f2f16_with_ctrl(&b, nir_channel(&b, t, 0), ctrl);
      nir_push_else(&b, nif);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, &conv->def, fb);
      blends[i] = nir_fadd(&b, acc, p);
      acc = blends[i];
   }

   emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
   nir_validate_shader(b.shader, "before");

   nir_block *final_merge = nir_def_block(blends[2]);
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 1u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 1u);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* First two `then` arms no longer stall on f2f16 before exiting. */
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 0u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 0u);

   /* Both pulled f2f16s and intervening blend ALU sunk to final_merge, with
    * fp_math_ctrl preserved on every pulled f2f16. */
   EXPECT_EQ(nir_def_block(blends[0]), final_merge);
   EXPECT_EQ(nir_def_block(blends[1]), final_merge);
   unsigned preserved_f2f16 = 0;
   nir_foreach_instr(instr, final_merge) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_f2f16) {
         EXPECT_EQ(alu->fp_math_ctrl, ctrl);
         preserved_f2f16++;
      }
   }
   EXPECT_EQ(preserved_f2f16, 2u);

   ralloc_free(b.shader);
}

/* Negative controls for f2f16 phi sinking: subnormal, Inf, and NaN FP16
 * fallback constants must NOT be widened/roundtripped, and textures that
 * already have another intra-`then` consumer must keep their `f2f16` in place. */
TEST(SinkFragSampleUses, RejectsNonRoundtripF16FallbackAndIntraThenConsumers)
{
   const uint16_t unsafe_consts[] = {
      0x0001u, /* FP16 subnormal */
      0x7c00u, /* +Inf */
      0x7e00u, /* qNaN */
   };

   for (uint16_t bad_h : unsafe_consts) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unsafe_f16_fb");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *bad_imm = nir_imm_intN_t(&b, bad_h, 16);
      nir_def *one = nir_imm_float16(&b, 1.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, bad_imm);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, p0, p1);
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after unsafe_h");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u) << "bad_h=0x" << std::hex << bad_h;

      ralloc_free(b.shader);
   }

   /* Extra intra-then consumer of the texture prevents f2f16 hoisting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "extra_then_use");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *zero32 = nir_imm_float(&b, 0.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_def *extra = nir_fadd_imm(&b, nir_channel(&b, t0, 1), 1.0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, one);
      nir_def *p0_e = nir_if_phi(&b, extra, zero32);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, nir_fadd(&b, p0, p1), nir_f2f16(&b, p0_e));
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after extra_then_use");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u);

      ralloc_free(b.shader);
   }
}

/* A `demote_if` BEFORE the first texture `if` does NOT stop the window from
 * overlapping subsequent texture `if`s, while a `demote_if` BETWEEN two
 * texture `if`s splits the window so consumers do not cross it. */
TEST(SinkFragSampleUses, SideEffectDemoteSplitsWindow)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "demote_window_split");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Preceding demote_if in block 0 (before first tex if). */
   nir_demote_if(&b, nir_ieq_imm(&b, flags, 0));

   /* Window A: two guarded textures that SHOULD overlap. */
   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *alu0 = nir_fmul_imm(&b, p0, 2.0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *c1 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *alu1 = nir_fadd(&b, alu0, p1);

   /* Mid-window demote_if splits the window here. */
   nir_demote_if(&b, nir_flt_imm(&b, alu1, 0.0));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
   nir_def *t2 = emit_tex2d(&b, uv, 16, 2);
   nir_def *c2 = nir_channel(&b, t2, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   nir_def *alu2 = nir_fadd(&b, alu1, p2);

   emit_frag_out(&b, nir_vec4(&b, alu2, alu2, alu2, alu2));
   nir_validate_shader(b.shader, "before");

   nir_block *b_alu1 = nir_def_block(alu1);
   nir_block *b_alu2 = nir_def_block(alu2);
   ASSERT_NE(nir_def_block(alu0), b_alu1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* alu0 sinks across if1 into b_alu1 (before the mid-window demote_if),
    * while alu1 stays in b_alu1 and does NOT cross demote_if into b_alu2. */
   EXPECT_EQ(nir_def_block(alu0), b_alu1);
   EXPECT_EQ(nir_def_block(alu1), b_alu1);
   EXPECT_NE(nir_def_block(alu1), b_alu2);

   ralloc_free(b.shader);
}

/* Pressure ceiling negative control: when live register pressure across the
 * window already exceeds the 120-half ceiling, sinking refuses to increase
 * pressure further. */
TEST(SinkFragSampleUses, PressureCeilingBoundsSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "high_pressure_no_sink");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Keep 64 independent 32-bit GPR values (128 halves > 120 ceiling) live
    * across the entire texture window. */
   nir_def *live[64];
   for (unsigned i = 0; i < 64; ++i)
      live[i] = nir_fadd_imm(&b, nir_channel(&b, uv, 0), (double)(i + 1));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_def *c1 = nir_channel(&b, t0, 1);
   nir_def *c2 = nir_channel(&b, t0, 2);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   /* Compresses 3 half sources into 1 half output: sinking would add +2 net
    * halves across if1 while block_live is already > 120. */
   nir_def *sum0 = nir_fadd(&b, nir_fadd(&b, p0, p1), p2);
   nir_block *orig_sum0_blk = nir_def_block(sum0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *d0 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *q0 = nir_if_phi(&b, d0, one);

   nir_def *live_sum = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 64; ++i)
      live_sum = nir_fadd(&b, live_sum, live[i]);

   nir_def *out_val = nir_fadd(&b, nir_fadd(&b, sum0, q0), nir_f2f16(&b, live_sum));
   emit_frag_out(&b, nir_vec4(&b, out_val, out_val, out_val, out_val));
   nir_validate_shader(b.shader, "before");

   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   EXPECT_EQ(nir_def_block(sum0), orig_sum0_blk);

   ralloc_free(b.shader);
}

static void
assert_all_phis_scalar(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_phi(phi, blk) {
            EXPECT_EQ(phi->def.num_components, 1u);
         }
      }
   }
}

/* Phase A: In a compute shader, an independent unconditional texture fetch
 * (with its pure coordinate slice) hoists across an intervening side-effect-
 * free `if` into the earlier block alongside earlier textures, even when the
 * merge block ends with a trailing global store. */
TEST(SinkFragSampleUses, ComputeCrossIfUnconditionalTexHoist)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_cross_if_hoist");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
   nir_block *b0 = nir_def_block(t0);

   /* Intervening side-effect-free `if` with >= 8 ALU ops. */
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   nir_def *acc = nir_channel(&b, lid, 0);
   for (unsigned i = 0; i < 10; ++i)
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 0.9f),
                     nir_imm_float(&b, 0.1f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p = nir_if_phi(&b, acc, zero);

   /* Merge block: pure coordinate slice + unconditional texture fetch,
    * followed by a trailing global store (must not block hoisting `t1`). */
   nir_def *u2 = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 0.25);
   nir_def *v2 = nir_fadd_imm(&b, nir_channel(&b, lid, 1), 0.5);
   nir_def *coord2 = nir_vec2(&b, u2, v2);
   nir_def *t1 = emit_tex2d(&b, coord2, 32, 1);
   ASSERT_NE(nir_def_block(t1), b0);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                        nir_channel(&b, t1, 0)), p);
   nir_store_global(&b, sum, out_addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before cs cross-if hoist");

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after cs cross-if hoist");

   EXPECT_EQ(nir_def_block(t1), b0);
   EXPECT_EQ(nir_def_block(coord2), b0);
   EXPECT_EQ(nir_def_block(u2), b0);
   EXPECT_EQ(nir_def_block(v2), b0);

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Phase B (flat shape): Adjacent independent guarded texture `if`s with heavy
 * consumer ALU split into fetch-only `if`s followed by consumer `if`s under
 * identical lane masks, emit strictly scalar phis, shrink the carried cut by
 * pulling `x - floor(x)` into fetch, and are idempotent. */
TEST(SinkFragSampleUses, SplitFlatGuardedTexPair)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_flat_pair");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
   nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

   /* First guarded texture `if`: computes `sx` + `fl = floor(sx)` for fetch
    * coords, then `frac = sx - fl` (2-op cut-shrinkable!) + >= 8 consumer ALU
    * ops consuming `t0`. */
   nir_push_if(&b, c1);
   nir_def *sx = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.75);
   nir_def *fl = nir_ffloor(&b, sx);
   nir_def *coord1 = nir_vec2(&b, fl, nir_channel(&b, lid, 1));
   nir_def *t0 = emit_tex2d(&b, coord1, 32, 0);
   nir_def *neg_fl = nir_fneg(&b, fl);
   nir_def *frac_x = nir_fadd(&b, sx, neg_fl);
   nir_def *u1 = nir_fadd(&b, nir_channel(&b, t0, 0), frac_x);
   for (unsigned i = 0; i < 8; ++i)
      u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3),
                    nir_imm_float(&b, 0.125f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, u1, zero);

   /* Independent pure ALU in `mid_blk` feeding second guarded texture `if`. */
   nir_def *m_u = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.5);
   nir_def *m_v = nir_fadd_imm(&b, nir_channel(&b, lid, 1), 2.5);
   nir_def *coord2 = nir_vec2(&b, m_u, m_v);

   nir_push_if(&b, c2);
   nir_def *t1 = emit_tex2d(&b, coord2, 32, 1);
   nir_def *u2 = nir_channel(&b, t1, 0);
   for (unsigned i = 0; i < 8; ++i)
      u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3),
                    nir_imm_float(&b, 0.25f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, u2, zero);

   nir_store_global(&b, nir_fadd(&b, p1, p2), out_addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before split flat pair");

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after split flat pair");
   nir_validate_ssa_dominance(b.shader, "after split flat pair");
   assert_all_phis_scalar(b.shader);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_block_index);

   /* Both texture fetches execute strictly before consumer `u1`. */
   EXPECT_LT(nir_def_block(t0)->index, nir_def_block(u1)->index);
   EXPECT_LT(nir_def_block(t1)->index, nir_def_block(u1)->index);
   EXPECT_NE(nir_def_block(t0), nir_def_block(u1));
   EXPECT_NE(nir_def_block(t1), nir_def_block(u2));

   /* Greedy 2-op cut-shrinking pulled `frac_x = sx + (-floor(sx))` into fetch1. */
   EXPECT_EQ(nir_def_block(frac_x), nir_def_block(t0));

   /* Mirror agx_compile.c post-pass cleanup (eliminates merge-block vecs) and
    * verify idempotence on a second run. */
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Phase B (nested shape): Adjacent guarded texture `if` followed by a 1-level
 * nested guarded texture `if` (`if (c2) { pre; if (c3) { 3 tex + ALU }; post }`),
 * matching GTAO_Main. Verifies scalarized phis, fetch-before-use overlap,
 * idempotence, and clean end-to-end AGX3B compilation with zero spills. */
TEST(SinkFragSampleUses, SplitNestedGuardedTexPairAndCompileAgx3b)
{
   auto build_nested = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_nested_pair");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

      nir_push_if(&b, c1);
      nir_def *ta0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *ta1 = emit_tex2d(&b, lid, 32, 1);
      nir_def *ta2 = emit_tex2d(&b, lid, 32, 2);
      nir_def *u1 = nir_fadd(&b, nir_channel(&b, ta0, 0),
                             nir_fadd(&b, nir_channel(&b, ta1, 1),
                                      nir_channel(&b, ta2, 2)));
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, ta0, i & 3),
                       nir_channel(&b, ta1, (i + 1) & 3));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, c2);
      /* pre_blk: defines inner condition `c3` and carried GPR `scale`. */
      nir_def *scale = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.5);
      nir_def *c3 = nir_flt_imm(&b, scale, 3.5);
      nir_push_if(&b, c3);
      nir_def *tb0 = emit_tex2d(&b, lid, 32, 3);
      nir_def *tb1 = emit_tex2d(&b, lid, 32, 4);
      nir_def *tb2 = emit_tex2d(&b, lid, 32, 5);
      nir_def *u2 = nir_fmul(&b, scale,
                             nir_fadd(&b, nir_channel(&b, tb0, 0),
                                      nir_fadd(&b, nir_channel(&b, tb1, 1),
                                               nir_channel(&b, tb2, 2))));
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, tb0, i & 3),
                       nir_channel(&b, tb2, (i + 1) & 3));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p_in = nir_if_phi(&b, u2, zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, p_in, zero);

      nir_store_global(&b, nir_fadd(&b, p1, p2), out_addr, .align_mul = 4);
      return b;
   };

   /* NIR-level check. */
   {
      nir_builder b = build_nested();
      nir_validate_shader(b.shader, "before split nested");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after split nested");
      nir_validate_ssa_dominance(b.shader, "after split nested");
      assert_all_phis_scalar(b.shader);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index);

      unsigned max_tex_blk = 0;
      unsigned min_ffma_blk = UINT32_MAX;
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex)
               max_tex_blk = MAX2(max_tex_blk, blk->index);
            else if (instr->type == nir_instr_type_alu &&
                     nir_instr_as_alu(instr)->op == nir_op_ffma)
               min_ffma_blk = MIN2(min_ffma_blk, blk->index);
         }
      }
      EXPECT_LT(max_tex_blk, min_ffma_blk);

      /* Idempotent on second run. */
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* End-to-end AGX3B (G16G) compile verification. */
   {
      nir_builder e2e = build_nested();
      NIR_PASS(_, e2e.shader, agx_nir_lower_texture);
      agx_preprocess_nir_native(e2e.shader, AGX_CHIP_G16G);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
      key.reserved_preamble = 16;
      key.has_scratch = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

/* Negative safety controls for Phase A (cross-if unconditional hoist) and
 * Phase B (guarded tex-if split): intervening side effects, preceding stores
 * in merge blocks, phi dependencies, and high live pressure must all reject. */
TEST(SinkFragSampleUses, CrossIfHoistAndSplitRejectUnsafePatterns)
{
   /* 1. Side effect inside intervening `if` blocks cross-if tex hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_if_side_effect");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_store_global(&b, nir_channel(&b, lid, 0), out_addr, .align_mul = 4);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);

      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 1");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 2. Store BEFORE `t1` in the merge block prevents hoisting `t1` past it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_merge_store_before_tex");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_def *x = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, x, zero);

      nir_store_global(&b, p, out_addr, .align_mul = 4);
      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 2");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 3. Unconditional `t1` depending on intervening `if` phi cannot hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_tex_dep_on_phi");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_def *x = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, x, zero);

      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, p, nir_channel(&b, lid, 1)), 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 3");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 4. Second guarded tex `if` depending on `mid_blk` phi refuses split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_split_dep_on_mid_phi");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_imm_float(&b, 0.5f),
                       nir_imm_float(&b, 0.25f));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, nir_flt_imm(&b, p1, 1.0));
      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, p1, nir_channel(&b, lid, 1)), 32, 1);
      nir_def *u2 = nir_channel(&b, t1, 0);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_imm_float(&b, 0.5f),
                       nir_imm_float(&b, 0.25f));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, zero);

      nir_store_global(&b, p2, out_addr, .align_mul = 4);
      nir_validate_shader(b.shader, "before neg 4");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. High live pressure (> 120 halves) rejects Phase B split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_split_high_pressure");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *live[64];
      for (unsigned i = 0; i < 64; ++i)
         live[i] = nir_fadd_imm(&b, nir_channel(&b, lid, 0), (double)(i + 1));

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3), zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_def *u2 = nir_channel(&b, t1, 0);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3), zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, zero);

      nir_def *live_sum = nir_fadd(&b, p1, p2);
      for (unsigned i = 0; i < 64; ++i)
         live_sum = nir_fadd(&b, live_sum, live[i]);
      nir_store_global(&b, live_sum, out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 5");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }
}

/* Regression test for cut-shrinking SSA dominance: when `then2` contains a
 * 1-op or 2-op cut-shrinking candidate whose sources include a phi of
 * `mid_blk` (which only exists after `use1`), `partition_tex_block` must keep
 * that ALU in `use2` rather than hoisting it into `fetch2` ahead of the phi. */
TEST(SinkFragSampleUses, SplitCutShrinkingRefusesMidBlockPhiSources)
{
   for (unsigned two_op = 0; two_op < 2; ++two_op) {
      SCOPED_TRACE(two_op ? "two_op_cut_shrink" : "one_op_cut_shrink");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_mid_phi_cut");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

      nir_push_if(&b, c1);
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3),
                       nir_imm_float(&b, 0.125f * (float)(i + 1)));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *acc = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, c2);
      nir_def *cx = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.75);
      nir_def *cy = nir_fmul_imm(&b, nir_channel(&b, lid, 1), 0.5);
      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, cx, cy), 32, 1);

      /* Both `cx` and `cy` are killed if `w` (or `neg_cy` + `w`) is pulled into
       * `fetch2` (`out_h = 2 < killed_h = 4`), so cut-shrinking would hoist it
       * ahead of `acc` unless `src_not_mid_phi` refuses `acc`. */
      nir_def *mid_op = two_op ? nir_fneg(&b, cy) : cy;
      nir_def *w = nir_ffma(&b, cx, mid_op, acc);
      nir_def *u2 = nir_fadd(&b, nir_channel(&b, t1, 0), w);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3),
                       nir_imm_float(&b, 0.25f * (float)(i + 1)));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, acc);

      nir_store_global(&b, p2, out_addr, .align_mul = 4);
      nir_validate_shader(b.shader, "before mid_blk phi cut test");
      nir_validate_ssa_dominance(b.shader, "before mid_blk phi cut test");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after mid_blk phi cut test");
      nir_validate_ssa_dominance(b.shader, "after mid_blk phi cut test");
      assert_all_phis_scalar(b.shader);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);

      /* Fetch2 overlaps with fetch1 before u1, while `w` (and `mid_op` in the
       * 2-op case) stay in `use2`, strictly dominated by `acc`. */
      EXPECT_LT(nir_def_block(t1)->index, nir_def_block(u1)->index);
      EXPECT_NE(nir_def_block(w), nir_def_block(t1));
      if (two_op) {
         EXPECT_NE(nir_def_block(mid_op), nir_def_block(t1));
      }
      EXPECT_TRUE(nir_block_dominates(nir_def_block(acc), nir_def_block(w)));
      EXPECT_LT(nir_def_block(acc)->index, nir_def_block(w)->index);

      ralloc_free(b.shader);
   }
}
