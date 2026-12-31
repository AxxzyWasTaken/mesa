/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <vector>

#include "nir_builder.h"
#include "nir_constant_expressions.h"

extern "C" {
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include "agx_test.h"

static unsigned
count_alu_op(nir_shader *s, nir_op op)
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

static unsigned
count_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      foreach_list_typed(nir_cf_node, cf, node, &impl->body) {
         if (cf->type == nir_cf_node_if)
            n++;
      }
   }
   return n;
}

/* Simple SSA evaluator for straight-line / structured-if test shaders.
 * Also asserts every fsinc_agx3 argument lies in [-1, 1]. */
static void
eval_cf_list(const struct exec_list *cf_list,
             std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> &vals,
             const std::vector<float> &inputs, std::vector<float> &outputs,
             nir_block *&prev_block)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               nir_foreach_phi_src(src, phi) {
                  if (src->pred == prev_block) {
                     vals[phi->def.index] = vals[src->src.ssa->index];
                     break;
                  }
               }
            } else if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               for (unsigned c = 0; c < lc->def.num_components; c++)
                  vals[lc->def.index][c] = lc->value[c];
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global) {
                  uint64_t off = vals[intr->src[0].ssa->index][0].u64;
                  unsigned idx = (unsigned)(off / 4);
                  for (unsigned c = 0; c < intr->def.num_components; c++)
                     vals[intr->def.index][c].f32 =
                        (idx + c < inputs.size()) ? inputs[idx + c] : 0.0f;
               } else if (intr->intrinsic == nir_intrinsic_store_global) {
                  uint64_t off = vals[intr->src[1].ssa->index][0].u64;
                  unsigned idx = (unsigned)(off / 4);
                  unsigned comps = intr->src[0].ssa->num_components;
                  if (outputs.size() < idx + comps)
                     outputs.resize(idx + comps, 0.0f);
                  for (unsigned c = 0; c < comps; c++)
                     outputs[idx + c] = vals[intr->src[0].ssa->index][c].f32;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               const nir_op_info *info = &nir_op_infos[alu->op];
               nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
               nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
               unsigned bit_size =
                  nir_alu_type_get_type_size(info->output_type) ? 0
                                                                : alu->def.bit_size;
               for (unsigned i = 0; i < info->num_inputs; i++) {
                  nir_def *def = alu->src[i].src.ssa;
                  for (unsigned c = 0;
                       c < nir_ssa_alu_instr_src_components(alu, i); c++)
                     src[i][c] = vals[def->index][alu->src[i].swizzle[c]];
                  srcs[i] = src[i];
                  if (!bit_size &&
                      !nir_alu_type_get_type_size(info->input_types[i]))
                     bit_size = def->bit_size;
               }
               if (alu->op == nir_op_fsinc_agx3 && !std::isnan(src[0][0].f32)) {
                  EXPECT_LE(fabsf(src[0][0].f32), 1.0f);
               }
               uint16_t poison = 0;
               nir_eval_const_opcode(alu->op, vals[alu->def.index].data(),
                                     &poison, alu->def.num_components,
                                     bit_size ? bit_size : 32, srcs, 0);
            }
         }
         prev_block = block;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool cond = vals[nif->condition.ssa->index][0].b;
         if (cond)
            eval_cf_list(&nif->then_list, vals, inputs, outputs, prev_block);
         else
            eval_cf_list(&nif->else_list, vals, inputs, outputs, prev_block);
      }
   }
}

static std::vector<float>
eval_shader(nir_shader *s, const std::vector<float> &inputs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> vals(
      impl->ssa_alloc);
   std::vector<float> outputs;
   nir_block *prev = NULL;
   eval_cf_list(&impl->body, vals, inputs, outputs, prev);
   return outputs;
}

static nir_def *
load_in(nir_builder *b, unsigned idx)
{
   return nir_load_global(b, 1, 32, nir_imm_int64(b, idx * 4), .align_mul = 4);
}

static void
store_out(nir_builder *b, unsigned idx, nir_def *val)
{
   nir_store_global(b, val, nir_imm_int64(b, idx * 4), .align_mul = 4);
}

static nir_builder
make_compute_shader(const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.fp_math_ctrl = nir_fp_fast_math;
   return b;
}

static nir_def *
build_lanczos2_tap(nir_builder *b, nir_def *d, bool reassociated = false)
{
   nir_def *eps = nir_imm_float(b, uif(0x387fda40u)); /* 2^-14 */
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *cond = nir_fge(b, d, eps);
   nir_def *res_then = NULL;
   nir_push_if(b, cond);
   {
      nir_def *u2 = nir_fmul_imm(b, d, (float)M_PI);
      nir_def *s2 = nir_fmul(b, nir_fsin(b, u2), nir_frcp(b, u2));
      nir_def *u1 = nir_fmul_imm(b, d, (float)(M_PI * 0.5));
      if (reassociated) {
         nir_def *t = nir_fmul(b, s2, nir_fsin(b, u1));
         res_then = nir_fmul(b, nir_frcp(b, u1), t);
      } else {
         nir_def *s1 = nir_fmul(b, nir_fsin(b, u1), nir_frcp(b, u1));
         res_then = nir_fmul(b, s2, s1);
      }
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, res_then, one);
}

TEST(OptTrigIdentities, IntervalGuardFoldingAndNaNSafety)
{
   nir_builder b = make_compute_shader("interval_guards");
   nir_def *x = load_in(&b, 0);

   /* Even with preserve_nan on the fractional computation, minNum(NaN, 2) = 2
    * stays inside [1, 2], so d0 >= 2^-14 and d3 >= 2^-14 unconditionally hold. */
   b.fp_math_ctrl = nir_fp_preserve_nan;
   nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
   nir_def *fh = nir_f2f16(&b, f);
   nir_def *neg_fh = nir_fneg(&b, fh);
   nir_def *d0 = nir_f2f32(
      &b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, -1.0f)),
                   nir_imm_float16(&b, 2.0f)));
   nir_def *d3 = nir_f2f32(
      &b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, 2.0f)),
                   nir_imm_float16(&b, 2.0f)));

   /* Unknown input fabs(x) >= 0 must NOT fold because x may be NaN. */
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *nan_guard = nir_fge(&b, nir_fabs(&b, x), nir_imm_float(&b, 0.0f));

   nir_def *g0 = nir_fge(&b, d0, nir_imm_float(&b, uif(0x387fda40u)));
   nir_def *g3 = nir_fge(&b, d3, nir_imm_float(&b, uif(0x387fda40u)));
   nir_def *dummy = nir_frcp(&b, d0); /* ensure pass runs */
   store_out(&b, 0, nir_bcsel(&b, g0, dummy, nir_imm_float(&b, 0.0f)));
   store_out(&b, 1, nir_bcsel(&b, g3, d3, nir_imm_float(&b, 0.0f)));
   store_out(&b, 2, nir_bcsel(&b, nan_guard, nir_imm_float(&b, 1.0f),
                              nir_imm_float(&b, 0.0f)));

   EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, true));
   nir_opt_dce(b.shader);

   /* g0 and g3 folded; nan_guard must remain. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fge), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);

   auto out_nan = eval_shader(b.shader, {NAN});
   EXPECT_EQ(out_nan[2], 0.0f);
   ralloc_free(b.shader);
}

TEST(OptTrigIdentities, HalfOverflowReachesInfinity)
{
   for (float sign : {1.0f, -1.0f}) {
      nir_builder b = make_compute_shader("half_overflow");
      nir_def *x = load_in(&b, 0);
      nir_def *inf = nir_imm_float16(&b, sign * INFINITY);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      auto to_half = [&](float limit) {
         nir_def *lim = nir_imm_float(&b, sign * limit);
         return nir_f2f16(&b, sign > 0.0f
                                 ? nir_fmin(&b, nir_fmax(&b, x, zero), lim)
                                 : nir_fmax(&b, nir_fmin(&b, x, zero), lim));
      };

      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *may_overflow = nir_feq(&b, to_half(100000.0f), inf);
      nir_def *finite = nir_feq(&b, to_half(65504.0f), inf);
      nir_def *h = to_half(300.0f);
      nir_def *product = nir_feq(&b, nir_fmul(&b, h, nir_fabs(&b, h)), inf);
      b.fp_math_ctrl = nir_fp_fast_math;

      store_out(&b, 0, nir_b2f32(&b, may_overflow));
      store_out(&b, 1, nir_b2f32(&b, finite));
      store_out(&b, 2, nir_b2f32(&b, product));
      store_out(&b, 3, nir_frcp(&b, x)); /* ensure pass runs */

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, true));
      nir_opt_dce(b.shader);

      /* Only the comparison that can never be true is folded. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 2u);

      auto out = eval_shader(b.shader, {sign * 100000.0f});
      EXPECT_EQ(out[0], 1.0f) << "sign=" << sign;
      EXPECT_EQ(out[1], 0.0f) << "sign=" << sign;
      EXPECT_EQ(out[2], 1.0f) << "sign=" << sign;
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, SaturatedNaNIsZero)
{
   nir_builder b = make_compute_shader("saturated_nan");
   nir_def *x = load_in(&b, 0);

   /* fract(x) * 0.5 + 0.5 is in [0.5, 1] or NaN, and fsat(NaN) is 0. */
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *f =
      nir_fadd_imm(&b, nir_fmul_imm(&b, nir_ffract(&b, x), 0.5f), 0.5f);
   nir_def *m = nir_fmin(&b, nir_fsat(&b, f), nir_imm_float(&b, 0.9f));
   nir_def *small = nir_fge(&b, nir_imm_float(&b, 0.25f), m);
   b.fp_math_ctrl = nir_fp_fast_math;

   store_out(&b, 0, nir_b2f32(&b, small));
   store_out(&b, 1, nir_frcp(&b, x)); /* ensure pass runs */

   agx_nir_opt_trig_identities(b.shader, true);
   nir_opt_dce(b.shader);

   EXPECT_EQ(eval_shader(b.shader, {NAN})[0], 1.0f);
   EXPECT_EQ(eval_shader(b.shader, {0.3f})[0], 0.0f);
   ralloc_free(b.shader);
}

TEST(OptTrigIdentities, Lanczos4TapNativeAndNonNative)
{
   static void (*const native_passes[])(nir_shader *) = {
      agx_preprocess_nir_g17p,
      agx_preprocess_nir_m5,
      agx_preprocess_nir_g18g,
   };

   for (auto preprocess : native_passes) {
      nir_builder b = make_compute_shader("lanczos_native");
      nir_def *x = load_in(&b, 0);
      nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
      nir_def *fh = nir_f2f16(&b, f);
      nir_def *neg_fh = nir_fneg(&b, fh);
      nir_def *two = nir_imm_float16(&b, 2.0f);

      nir_def *d0 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, -1.0f)), two));
      nir_def *d1 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, fh), two));
      nir_def *d2 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, 1.0f)), two));
      nir_def *d3 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, 2.0f)), two));

      store_out(&b, 0, build_lanczos2_tap(&b, d0, true));
      store_out(&b, 1, build_lanczos2_tap(&b, d1, true));
      store_out(&b, 2, build_lanczos2_tap(&b, d2, true));
      store_out(&b, 3, build_lanczos2_tap(&b, d3, true));

      preprocess(b.shader);
      nir_opt_dce(b.shader);

      /* Outer taps (d0, d3) fold their guards away, and inner taps (d1, d2)
       * shrink to direct fsinc_agx3 without frcp so peephole_select flattens
       * all 4 taps completely branchless. */
      EXPECT_EQ(count_ifs(b.shader), 0u);
      /* 8 frcps collapse to 1 (d1 and d2 use direct Q1 fsinc_agx3; d0 and d3
       * share 1 frcp via pow2 scaling + bounded reciprocal pairing), and exact
       * fp16 d0 + d3 == 3.0 phase-shift symmetry drops fsinc_agx3 from 8 to 6. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsinc_agx3), 6u);
      /* Zero 4-quadrant bittest selects remain. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bittest_select_agx3), 0u);

      /* Numerical accuracy check across fractional offsets. */
      const float samples[] = {0.0f, 0.0001f, 0.01f, 0.125f, 0.25f, 0.5f,
                               0.75f, 0.875f, 0.99f, 0.9995f, -0.37f, 12.63f};
      auto f16_round = [](float v) {
         return _mesa_half_to_float(_mesa_float_to_half(v));
      };
      for (float sx : samples) {
         auto out = eval_shader(b.shader, {sx});
         double frac = (double)sx - floor((double)sx);
         /* Match fp16 rounding of frac and fp16 additions in the shader. */
         float fh_val = f16_round((float)frac);
         float ds[4] = {
            fminf(fabsf(f16_round(-1.0f - fh_val)), 2.0f),
            fminf(fabsf(fh_val), 2.0f),
            fminf(fabsf(f16_round(1.0f - fh_val)), 2.0f),
            fminf(fabsf(f16_round(2.0f - fh_val)), 2.0f),
         };
         for (int k = 0; k < 4; k++) {
            double d = ds[k];
            double want =
               d < uif(0x387fda40u)
                  ? 1.0
                  : (sin(M_PI * d) / (M_PI * d)) *
                       (sin(0.5 * M_PI * d) / (0.5 * M_PI * d));
            EXPECT_NEAR(out[k], want, 1.5e-6) << "x=" << sx << " tap=" << k;
         }
      }
      ralloc_free(b.shader);
   }

   /* Pure FP32 Lanczos taps (tests boundary values like 1.0001, 1.9995 without
    * fp16 quantization). */
   {
      nir_builder b = make_compute_shader("lanczos_fp32");
      nir_def *x = load_in(&b, 0);
      nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
      nir_def *neg_f = nir_fneg(&b, f);
      nir_def *two = nir_imm_float(&b, 2.0f);

      nir_def *d0 = nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_f, -1.0f)), two);
      nir_def *d1 = nir_fmin(&b, nir_fabs(&b, f), two);
      nir_def *d2 = nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_f, 1.0f)), two);
      nir_def *d3 = nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_f, 2.0f)), two);

      store_out(&b, 0, build_lanczos2_tap(&b, d0, false));
      store_out(&b, 1, build_lanczos2_tap(&b, d1, false));
      store_out(&b, 2, build_lanczos2_tap(&b, d2, false));
      store_out(&b, 3, build_lanczos2_tap(&b, d3, false));

      agx_preprocess_nir_m5(b.shader);
      nir_opt_dce(b.shader);

      EXPECT_EQ(count_ifs(b.shader), 0u);
      /* Pure FP32 4-tap Lanczos2 collapses all 4 taps onto 2 fsinc_agx3 ops
       * (fsinc_agx3(f) and fsinc_agx3(1-f)) and 1 paired outer frcp. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsinc_agx3), 2u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bittest_select_agx3), 0u);

      const float samples[] = {0.0f, 1e-6f, 0.0001f, 0.01f, 0.25f, 0.5f,
                               0.99f, 0.9995f, 0.999999f};
      for (float sx : samples) {
         auto out = eval_shader(b.shader, {sx});
         float fval = sx - floorf(sx);
         float ds[4] = {
            fminf(fabsf(-1.0f - fval), 2.0f),
            fminf(fabsf(fval), 2.0f),
            fminf(fabsf(1.0f - fval), 2.0f),
            fminf(fabsf(2.0f - fval), 2.0f),
         };
         for (int k = 0; k < 4; k++) {
            double d = ds[k];
            double want =
               d < uif(0x387fda40u)
                  ? 1.0
                  : (sin(M_PI * d) / (M_PI * d)) *
                       (sin(0.5 * M_PI * d) / (0.5 * M_PI * d));
            EXPECT_NEAR(out[k], want, 1.5e-6) << "fp32 x=" << sx << " tap=" << k;
         }
      }
      ralloc_free(b.shader);
   }

   /* Non-native (AGX1/AGX2): guards fold and 8 frcps drop to 4. */
   {
      nir_builder b = make_compute_shader("lanczos_agx2");
      nir_def *x = load_in(&b, 0);
      nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
      nir_def *fh = nir_f2f16(&b, f);
      nir_def *neg_fh = nir_fneg(&b, fh);
      nir_def *two = nir_imm_float16(&b, 2.0f);

      nir_def *d0 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, -1.0f)), two));
      nir_def *d1 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, fh), two));
      nir_def *d2 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, 1.0f)), two));
      nir_def *d3 = nir_f2f32(&b, nir_fmin(&b, nir_fabs(&b, nir_fadd_imm(&b, neg_fh, 2.0f)), two));

      store_out(&b, 0, build_lanczos2_tap(&b, d0, true));
      store_out(&b, 1, build_lanczos2_tap(&b, d1, true));
      store_out(&b, 2, build_lanczos2_tap(&b, d2, true));
      store_out(&b, 3, build_lanczos2_tap(&b, d3, true));

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      /* d0 and d3 pair their bounded outer reciprocals (4 -> 3 frcps), and
       * d3 reuses sin(pi*d0) via d0 + d3 == 3.0 phase-shift symmetry. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 3u);
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, QuarterTurnPhaseShiftAllQuadrantsAndGuards)
{
   /* Verify all 8 quarter-turn shift/reflection signs (s2 == s1 and s2 == -s1,
    * mod 4) reuse dominating sin/cos without accuracy loss. */
   {
      nir_builder b = make_compute_shader("phase_shift_all");
      nir_def *x = load_in(&b, 0);
      nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
      nir_def *hpi = nir_imm_float(&b, uif(0x3fc90fdbu));

      nir_def *base_arg = nir_fmul(&b, f, hpi);
      nir_def *s0 = nir_fsin(&b, base_arg);
      nir_def *c0 = nir_fcos(&b, base_arg);
      store_out(&b, 0, s0);
      store_out(&b, 1, c0);

      unsigned slot = 2;
      for (int sgn : {1, -1}) {
         for (int k = 1; k <= 3; k++) {
            nir_def *d = sgn > 0 ? nir_fadd_imm(&b, f, (float)k)
                                 : nir_fsub(&b, nir_imm_float(&b, (float)k), f);
            nir_def *arg = nir_fmul(&b, d, hpi);
            store_out(&b, slot++, nir_fsin(&b, arg));
            store_out(&b, slot++, nir_fcos(&b, arg));
         }
      }

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsin), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fcos), 1u);

      for (float sx : {0.0f, 0.13f, 0.5f, 0.87f, 1.0f - 1e-4f}) {
         auto out = eval_shader(b.shader, {sx});
         double fv = (double)sx - floor((double)sx);
         EXPECT_NEAR(out[0], sin(fv * M_PI * 0.5), 1e-6);
         EXPECT_NEAR(out[1], cos(fv * M_PI * 0.5), 1e-6);
         unsigned s = 2;
         for (int sgn : {1, -1}) {
            for (int k = 1; k <= 3; k++) {
               double dv = (double)k + (double)sgn * fv;
               EXPECT_NEAR(out[s++], sin(dv * M_PI * 0.5), 1.5e-6)
                  << "x=" << sx << " sgn=" << sgn << " k=" << k;
               EXPECT_NEAR(out[s++], cos(dv * M_PI * 0.5), 1.5e-6)
                  << "x=" << sx << " sgn=" << sgn << " k=" << k;
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* Negative guards: exact trig and fp16 [0, 1] sub-unit complements (where
    * f16(1 - fh) rounds differently from 1 - fh) must NOT be rewritten. */
   {
      nir_builder b = make_compute_shader("phase_shift_guards");
      nir_def *x = load_in(&b, 0);
      nir_def *f = nir_fsub(&b, x, nir_ffloor(&b, x));
      nir_def *fh = nir_f2f16(&b, f);
      nir_def *hpi = nir_imm_float(&b, uif(0x3fc90fdbu));

      nir_def *d1 = nir_f2f32(&b, fh);
      nir_def *d2 = nir_f2f32(&b, nir_fsub(&b, nir_imm_float16(&b, 1.0f), fh));
      nir_def *s1 = nir_fsin(&b, nir_fmul(&b, d1, hpi));
      nir_def *c1 = nir_fcos(&b, nir_fmul(&b, d1, hpi));
      nir_def *s2 = nir_fsin(&b, nir_fmul(&b, d2, hpi));
      nir_def *c2 = nir_fcos(&b, nir_fmul(&b, d2, hpi));

      /* Exact shifted sin(pi/2*(1+f)) must stay untouched. */
      b.fp_math_ctrl = nir_fp_exact;
      nir_def *exact_s = nir_fsin(&b, nir_fmul(&b, nir_fadd_imm(&b, f, 1.0f), hpi));
      b.fp_math_ctrl = nir_fp_fast_math;

      store_out(&b, 0, s1);
      store_out(&b, 1, c1);
      store_out(&b, 2, s2);
      store_out(&b, 3, c2);
      store_out(&b, 4, exact_s);

      EXPECT_FALSE(agx_nir_opt_trig_identities(b.shader, false));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsin), 3u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fcos), 2u);
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, PairedBoundedReciprocalPositiveAndNegativeGuards)
{
   /* Two independent bounded positive frcps in [1, 2] pair into one frcp. */
   {
      nir_builder b = make_compute_shader("paired_rcp_pos");
      nir_def *x = load_in(&b, 0);
      nir_def *y = load_in(&b, 1);
      nir_def *cx =
         nir_fmin(&b, nir_fmax(&b, x, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
      nir_def *cy =
         nir_fmin(&b, nir_fmax(&b, y, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
      nir_def *a = nir_fadd_imm(&b, cx, 1.0f);
      nir_def *bv = nir_fadd_imm(&b, cy, 1.0f);
      store_out(&b, 0, nir_frcp(&b, a));
      store_out(&b, 1, nir_frcp(&b, bv));

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 1u);

      for (float sx : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
         for (float sy : {0.0f, 0.33f, 0.8f, 1.0f}) {
            auto out = eval_shader(b.shader, {sx, sy});
            EXPECT_NEAR(out[0], 1.0 / (1.0 + sx), 1e-6);
            EXPECT_NEAR(out[1], 1.0 / (1.0 + sy), 1e-6);
         }
      }
      ralloc_free(b.shader);
   }

   /* Negative guards: unbounded [1, +inf), potentially-NaN, exact/preserve_inf,
    * and dependent b = f(frcp(a)) must NOT be paired. */
   {
      nir_builder b = make_compute_shader("paired_rcp_neg");
      nir_def *x = load_in(&b, 0);
      nir_def *y = load_in(&b, 1);

      /* Unbounded HDR [1, +inf): a*b could overflow to +inf -> NaN. */
      nir_def *hdr_a = nir_fadd_imm(&b, nir_fmax(&b, x, nir_imm_float(&b, 0.0f)), 1.0f);
      nir_def *hdr_b = nir_fadd_imm(&b, nir_fmax(&b, y, nir_imm_float(&b, 0.0f)), 1.0f);
      store_out(&b, 0, nir_frcp(&b, hdr_a));
      store_out(&b, 1, nir_frcp(&b, hdr_b));

      /* Bounded [1, 2] but dependent: b uses frcp(a). */
      nir_def *cx =
         nir_fmin(&b, nir_fmax(&b, x, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
      nir_def *ba = nir_fadd_imm(&b, cx, 1.0f);
      nir_def *ra = nir_frcp(&b, ba);
      nir_def *cra =
         nir_fmin(&b, nir_fmax(&b, ra, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
      nir_def *bb = nir_fadd_imm(&b, cra, 1.0f);
      nir_def *rb = nir_frcp(&b, bb);
      store_out(&b, 2, ra);
      store_out(&b, 3, rb);

      /* Exact frcp must not be paired. */
      nir_def *cy =
         nir_fmin(&b, nir_fmax(&b, y, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
      nir_def *c = nir_fadd_imm(&b, cy, 2.0f);
      b.fp_math_ctrl = nir_fp_exact;
      nir_def *rc = nir_frcp(&b, c);
      b.fp_math_ctrl = nir_fp_fast_math;
      store_out(&b, 4, rc);

      /* Potentially-NaN fsat(unknown) + 1 must not be paired. */
      nir_def *ns_a = nir_fadd_imm(&b, nir_fsat(&b, x), 1.0f);
      nir_def *ns_b = nir_fadd_imm(&b, nir_fsat(&b, y), 1.0f);
      store_out(&b, 5, nir_frcp(&b, ns_a));
      store_out(&b, 6, nir_frcp(&b, ns_b));

      EXPECT_FALSE(agx_nir_opt_trig_identities(b.shader, false));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 7u);
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, DoubleAngleCosAndExactGuard)
{
   nir_builder b = make_compute_shader("double_angle_cos");
   nir_def *u = load_in(&b, 0);
   nir_def *u2 = nir_fmul_imm(&b, u, 2.0f);
   nir_def *su = nir_fsin(&b, u);
   nir_def *c2u = nir_fcos(&b, u2);

   /* Exact sin(2*u) must not be rewritten. */
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *exact_s2u = nir_fsin(&b, u2);
   b.fp_math_ctrl = nir_fp_fast_math;

   store_out(&b, 0, nir_fadd(&b, su, c2u));
   store_out(&b, 1, exact_s2u);

   EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fcos), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fsin), 2u);

   auto out = eval_shader(b.shader, {0.7f});
   EXPECT_NEAR(out[0], sin(0.7) + cos(1.4), 1e-6);
   EXPECT_NEAR(out[1], sin(1.4), 1e-6);
   ralloc_free(b.shader);
}

TEST(OptTrigIdentities, DoubleAngleMixedArgumentSigns)
{
   /* sin(+-u), cos(+-u) and sin(+-2*u) with independent signs, and with the
    * sin and the cos in either order. */
   for (unsigned mask = 0; mask < 32; mask++) {
      const bool has_native_sinc = mask & 16;
      const float s_sign = (mask & 1) ? -1.0f : 1.0f;
      const float c_sign = (mask & 2) ? -1.0f : 1.0f;
      const float s2_sign = (mask & 4) ? -1.0f : 1.0f;

      nir_builder b = make_compute_shader("double_angle_signs");
      nir_def *x = load_in(&b, 0);
      nir_def *s, *c;
      if (mask & 8) {
         c = nir_fcos(&b, nir_fmul_imm(&b, x, c_sign));
         s = nir_fsin(&b, nir_fmul_imm(&b, x, s_sign));
      } else {
         s = nir_fsin(&b, nir_fmul_imm(&b, x, s_sign));
         c = nir_fcos(&b, nir_fmul_imm(&b, x, c_sign));
      }
      store_out(&b, 0, s);
      store_out(&b, 1, c);
      store_out(&b, 2, nir_fsin(&b, nir_fmul_imm(&b, x, 2.0f * s2_sign)));

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, has_native_sinc));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsin), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fcos), 1u);

      auto out = eval_shader(b.shader, {0.2f});
      EXPECT_NEAR(out[0], s_sign * sin(0.2), 1e-6) << "mask=" << mask;
      EXPECT_NEAR(out[1], cos(0.2), 1e-6) << "mask=" << mask;
      EXPECT_NEAR(out[2], s2_sign * sin(0.4), 1e-6) << "mask=" << mask;
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, DoubleAngleOctavesDoNotChain)
{
   /* cos(u), cos(2*u) ... cos(512*u), highest or lowest octave first. */
   const unsigned octaves = 10;
   for (bool highest_first : {false, true}) {
      nir_builder b = make_compute_shader("double_angle_octaves");
      nir_def *x = load_in(&b, 0);
      for (unsigned i = 0; i < octaves; i++) {
         unsigned o = highest_first ? octaves - 1 - i : i;
         store_out(&b, o,
                   nir_fcos(&b, nir_fmul_imm(&b, x, (float)(1u << o))));
      }

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
      nir_opt_dce(b.shader);

      /* Every second octave is still built from the one below it. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fcos), octaves / 2);

      double worst = 0.0;
      for (int k = -100; k <= 100; k++) {
         float u = k * (float)M_PI / (100 << (octaves - 1));
         auto out = eval_shader(b.shader, {u});
         for (unsigned o = 0; o < octaves; o++)
            worst = fmax(worst, fabs(out[o] - cos((double)u * (1u << o))));
      }
      EXPECT_LT(worst, 1e-6) << "highest_first=" << highest_first;
      ralloc_free(b.shader);
   }
}

TEST(OptAffineFP, LinearCancellationAndRcpProduct)
{
   nir_builder b = make_compute_shader("ycocg_cancel");
   nir_def *Y = load_in(&b, 0);
   nir_def *Co = load_in(&b, 1);
   nir_def *Cg = load_in(&b, 2);
   nir_def *histY = load_in(&b, 3);
   nir_def *histCg = load_in(&b, 4);
   nir_def *denom_a = load_in(&b, 5);
   nir_def *denom_b = load_in(&b, 6);

   /* Direct YCoCg -> RGB -> YCoCg roundtrip */
   nir_def *ymc = nir_fsub(&b, Y, Cg);
   nir_def *r = nir_fadd(&b, ymc, Co);
   nir_def *g = nir_fadd(&b, Y, Cg);
   nir_def *bl = nir_fsub(&b, ymc, Co);

   nir_def *half_g = nir_fmul_imm(&b, g, 0.5f);
   nir_def *y_rt = nir_ffma(&b, nir_fadd(&b, bl, r), nir_imm_float(&b, 0.25f), half_g);
   nir_def *cg_rt = nir_ffma(&b, r, nir_imm_float(&b, -0.25f),
                             nir_ffma(&b, bl, nir_imm_float(&b, -0.25f), half_g));

   /* Distributed scale with frcp(a*b) reuse */
   nir_def *ra = nir_frcp(&b, denom_a);
   nir_def *rb = nir_frcp(&b, denom_b);
   nir_def *rab = nir_frcp(&b, nir_fmul(&b, denom_a, denom_b));
   nir_def *y_dist = nir_ffma(&b, rab, nir_fmul_imm(&b, nir_fadd(&b, bl, r), 0.25f),
                              nir_fmul(&b, ra, nir_fmul_imm(&b, nir_fmul(&b, g, rb), 0.5f)));

   /* Distributed scale + subtract hist */
   nir_def *y_sub =
      nir_ffma(&b, nir_fadd(&b, bl, r), nir_fmul_imm(&b, ra, 0.25f),
               nir_ffma(&b, ra, half_g, nir_fneg(&b, histY)));

   /* Exact copy must NOT cancel. */
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *y_exact = nir_ffma(&b, nir_fadd(&b, bl, r), nir_imm_float(&b, 0.25f), half_g);
   b.fp_math_ctrl = nir_fp_fast_math;

   store_out(&b, 0, y_rt);
   store_out(&b, 1, cg_rt);
   store_out(&b, 2, y_dist);
   store_out(&b, 3, y_sub);
   store_out(&b, 4, y_exact);
   store_out(&b, 5, histCg);

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* frcp(a*b) replaced with frcp(a)*frcp(b) -> only 2 frcps remain. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 2u);
   /* Only y_sub (1 ffma) and y_exact (1 ffma) should remain. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);

   auto out = eval_shader(b.shader, {0.8f, 0.2f, -0.15f, 0.3f, 0.1f, 2.0f, 4.0f});
   EXPECT_NEAR(out[0], 0.8, 1e-6);
   EXPECT_NEAR(out[1], -0.15, 1e-6);
   EXPECT_NEAR(out[2], 0.8 / 8.0, 1e-6);
   EXPECT_NEAR(out[3], 0.8 / 2.0 - 0.3, 1e-6);
   EXPECT_NEAR(out[4], 0.8, 1e-6);
   ralloc_free(b.shader);
}

TEST(OptAffineFP, SharedSumFmaFactoring)
{
   nir_builder b = make_compute_shader("shared_sum_fma");
   nir_def *r = load_in(&b, 0);
   nir_def *g = load_in(&b, 1);
   nir_def *bl = load_in(&b, 2);

   nir_def *half_g = nir_fmul_imm(&b, g, 0.5f);
   nir_def *rpb = nir_fadd(&b, bl, r);
   nir_def *y = nir_ffma(&b, nir_imm_float(&b, 0.25f), rpb, half_g);

   nir_def *qr = nir_fneg(&b, nir_fmul_imm(&b, r, 0.25f));
   nir_def *t = nir_ffma(&b, nir_imm_float(&b, 0.5f), g, qr);
   nir_def *cg = nir_ffma(&b, nir_imm_float(&b, -0.25f), bl, t);

   store_out(&b, 0, y);
   store_out(&b, 1, cg);

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* 3 ffmas + 2 fmuls collapse to 2 ffmas + 1 fmul. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 1u);

   auto out = eval_shader(b.shader, {0.7f, 0.4f, 0.9f});
   EXPECT_NEAR(out[0], 0.25 * 0.7 + 0.5 * 0.4 + 0.25 * 0.9, 1e-6);
   EXPECT_NEAR(out[1], -0.25 * 0.7 + 0.5 * 0.4 - 0.25 * 0.9, 1e-6);
   ralloc_free(b.shader);
}

TEST(OptAffineFP, ConjugateMinMaxFoldingAndGuards)
{
   nir_builder b = make_compute_shader("conjugate_minmax");
   nir_def *a = load_in(&b, 0);
   nir_def *d = load_in(&b, 1);
   nir_def *c = load_in(&b, 2);
   nir_def *s = load_in(&b, 3);

   /* Direct conjugate inside fmax_agx with preserve:inf,nan (safe because
    * inner fadd/fsub are nir_fp_fast_math). */
   nir_def *p = nir_fadd(&b, a, d);
   nir_def *m = nir_fsub(&b, a, d);
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *mx1 = nir_fmax_agx(&b, c, m);
   nir_def *mx2 = nir_fmax_agx(&b, nir_imm_float(&b, 0.0f), p);
   nir_def *mx = nir_fmax_agx(&b, mx2, mx1);

   /* Scaled conjugate: max(s*(a+d), s*(a-d), c) -> max(ffma(s,a,|s*d|), c). */
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *sp = nir_fmul(&b, s, nir_fadd(&b, a, d));
   nir_def *sm = nir_fmul(&b, s, nir_fsub(&b, a, d));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *smx = nir_fmax_agx(&b, sm, nir_fmax_agx(&b, sp, c));

   /* Negative test: preserve_inf on inner fadd MUST NOT fold. */
   b.fp_math_ctrl = nir_fp_preserve_inf;
   nir_def *pi = nir_fadd(&b, a, d);
   nir_def *mi = nir_fsub(&b, a, d);
   nir_def *no_fold = nir_fmax_agx(&b, pi, mi);

   store_out(&b, 0, mx);
   store_out(&b, 1, smx);
   store_out(&b, 2, no_fold);

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* mx: 3 -> 2 fmax_agx; smx: 2 -> 1 fmax_agx; no_fold: 1 fmax_agx -> total 4. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fmax_agx), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fabs), 2u);

   for (float sv : {2.5f, -2.5f}) {
      for (float dv : {0.4f, -0.4f}) {
         auto out = eval_shader(b.shader, {1.0f, dv, 0.5f, sv});
         double want_mx = fmax(fmax(0.0, 1.0 + dv), fmax(0.5, 1.0 - dv));
         double want_smx = fmax(fmax(sv * (1.0 + dv), sv * (1.0 - dv)), 0.5);
         EXPECT_NEAR(out[0], want_mx, 1e-6);
         EXPECT_NEAR(out[1], want_smx, 1e-6);
         EXPECT_NEAR(out[2], fmax(1.0 + dv, 1.0 - dv), 1e-6);
      }
   }
   ralloc_free(b.shader);
}

TEST(OptAffineFP, HornerQuadraticAndCancellationGuard)
{
   nir_builder b = make_compute_shader("horner_quad");
   nir_def *x = load_in(&b, 0);

   /* Lanczos2Approx quadratic: (0.625*x - 1.5625) * (0.4*x - 1.0) - 0.5625
    * == x * (0.25*x - 1.25) + 1.0. */
   nir_def *p = nir_ffma(&b, x, nir_imm_float(&b, 0.625f), nir_imm_float(&b, -1.5625f));
   nir_def *q = nir_ffma(&b, x, nir_imm_float(&b, 0.4f), nir_imm_float(&b, -1.0f));
   nir_def *res = nir_ffma(&b, p, q, nir_imm_float(&b, -0.5625f));

   /* Near-cancelling linear term: (x + 1.0) * (x - 0.999) + 0.999 MUST NOT fold. */
   nir_def *p2 = nir_ffma(&b, x, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 1.0f));
   nir_def *q2 = nir_ffma(&b, x, nir_imm_float(&b, 1.0f), nir_imm_float(&b, -0.999f));
   nir_def *guarded = nir_ffma(&b, p2, q2, nir_imm_float(&b, 0.999f));

   store_out(&b, 0, res);
   store_out(&b, 1, guarded);

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* First folds 3 -> 2 ffmas; second keeps all 3 ffmas -> total 5. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 5u);

   for (float xv : {0.0f, 0.5f, 1.0f, 2.5f, 4.0f}) {
      auto out = eval_shader(b.shader, {xv});
      double want = (0.625 * xv - 1.5625) * (0.4 * xv - 1.0) - 0.5625;
      EXPECT_NEAR(out[0], want, 1e-6) << "x=" << xv;
   }
   ralloc_free(b.shader);
}

TEST(OptAffineFP, SeparableExp2AndGuards)
{
   nir_builder b = make_compute_shader("separable_exp2");
   nir_def *dx[3] = {load_in(&b, 0), load_in(&b, 1), load_in(&b, 2)};
   nir_def *dy[3] = {load_in(&b, 3), load_in(&b, 4), load_in(&b, 5)};

   /* 3x3 Gaussian kernel with negative scale: 9 fexp2 -> 6 fexp2. */
   nir_def *c_neg = nir_imm_float(&b, -3.318198f);
   unsigned out_idx = 0;
   for (int j = 0; j < 3; j++) {
      nir_def *dy2 = nir_fmul(&b, dy[j], dy[j]);
      for (int i = 0; i < 3; i++) {
         nir_def *d2 = nir_ffma(&b, dx[i], dx[i], dy2);
         store_out(&b, out_idx++, nir_fexp2(&b, nir_fmul(&b, d2, c_neg)));
      }
   }

   /* Negative test: positive scale MUST NOT factor (overflow risk). */
   nir_def *c_pos = nir_imm_float(&b, 2.0f);
   for (int j = 0; j < 2; j++) {
      nir_def *dy2 = nir_fmul(&b, dy[j], dy[j]);
      for (int i = 0; i < 2; i++) {
         nir_def *d2 = nir_ffma(&b, dx[i], dx[i], dy2);
         store_out(&b, out_idx++, nir_fexp2(&b, nir_fmul(&b, d2, c_pos)));
      }
   }

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* 9 negative -> 6, 4 positive -> 4, total = 10. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fexp2), 10u);

   std::vector<float> in = {-0.8f, 0.2f, 1.1f, -0.6f, 0.1f, 0.9f};
   auto out = eval_shader(b.shader, in);
   for (int j = 0; j < 3; j++) {
      for (int i = 0; i < 3; i++) {
         double d2 = (double)in[i] * in[i] + (double)in[3 + j] * in[3 + j];
         double want = exp2(-3.318198 * d2);
         EXPECT_NEAR(out[j * 3 + i], want, 1e-6);
      }
   }
   ralloc_free(b.shader);
}

TEST(OptAffineFP, LocalBlockRoundTripStopsAtPriorBlock)
{
   nir_builder b = make_compute_shader("local_block_roundtrip");
   nir_def *r = load_in(&b, 0);
   nir_def *g = load_in(&b, 1);
   nir_def *bl = load_in(&b, 2);
   nir_def *exp_s = load_in(&b, 3);
   nir_def *flag = load_in(&b, 4);

   /* Predecessor block computes exposure-scaled YCoCg using ffma/fmul. */
   nir_def *h_exp = nir_fmul_imm(&b, exp_s, 0.5f);
   nir_def *q_exp = nir_fmul_imm(&b, exp_s, 0.25f);
   nir_def *nq_exp = nir_fneg(&b, q_exp);
   nir_def *sum_rb = nir_fadd(&b, bl, r);
   nir_def *hg = nir_fmul(&b, h_exp, g);
   nir_def *Y = nir_ffma(&b, q_exp, sum_rb, hg);
   nir_def *Co = nir_fmul(&b, h_exp, nir_fsub(&b, r, bl));
   nir_def *Cg = nir_ffma(&b, nq_exp, bl,
                          nir_ffma(&b, h_exp, g, nir_fneg(&b, nir_fmul(&b, q_exp, r))));

   /* Inner conditional block converts YCoCg -> RGB -> max(0,R,G,B) -> YCoCg. */
   nir_def *cond = nir_feq(&b, flag, nir_imm_float(&b, 0.0f));
   nir_def *y_out = nullptr, *cg_out = nullptr;
   nir_push_if(&b, cond);
   {
      nir_def *t = nir_fadd(&b, nir_fneg(&b, Cg), Y);
      nir_def *R2 = nir_fadd(&b, Co, t);
      nir_def *G2 = nir_fadd(&b, Y, Cg);
      nir_def *B2 = nir_fadd(&b, nir_fneg(&b, Co), t);
      nir_def *m0 = nir_fmax_agx(&b, G2, B2);
      nir_def *m1 = nir_fmax_agx(&b, nir_imm_float(&b, 0.0f), R2);
      nir_def *mx = nir_fmax_agx(&b, m1, m0);
      nir_def *inv = nir_frcp(&b, nir_fadd(&b, mx, nir_imm_float(&b, 1.0f)));
      nir_def *hg2 = nir_fmul_imm(&b, G2, 0.5f);
      nir_def *Y2 = nir_ffma(&b, nir_fadd(&b, B2, R2), nir_imm_float(&b, 0.25f), hg2);
      nir_def *Cg2 = nir_ffma(&b, R2, nir_imm_float(&b, -0.25f),
                              nir_ffma(&b, B2, nir_imm_float(&b, -0.25f), hg2));
      y_out = nir_fmul(&b, inv, Y2);
      cg_out = nir_fmul(&b, inv, Cg2);
   }
   nir_pop_if(&b, NULL);
   nir_def *y_phi = nir_if_phi(&b, y_out, Y);
   nir_def *cg_phi = nir_if_phi(&b, cg_out, Cg);
   store_out(&b, 0, y_phi);
   store_out(&b, 1, cg_phi);

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_opt_dce(b.shader);

   /* Predecessor Cg should share sum_rb + hg (2 ffmas total: Y and Cg),
    * inner block's Y2/Cg2 ffmas vanish, and R2/B2 fold into fabs(Co). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fabs), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fmax_agx), 2u);

   ralloc_free(b.shader);
}

TEST(OptTrigIdentities, HalfToFloatSincAGX3Compiles)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   } targets[] = {
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C},
   };

   for (const auto &t : targets) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f16_sinc_agx3");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *in_ptr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *out_ptr = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *raw16 = nir_load_global(
         &b, 1, 16,
         nir_iadd(&b, in_ptr, nir_u2u64(&b, nir_imul_imm(&b, lane, 2))));
      /* Feed f2f32(f16) directly into fsinc_agx3 via bounded sin(pi*d)/d:
       * agx_optimizer_fmov must not fold f2f32 into AGX_OPCODE_SINC_AGX3. */
      nir_def *d = nir_f2f32(&b, nir_fsat(&b, raw16));
      nir_def *u = nir_fmul_imm(&b, d, 3.14159265358979323846f);
      nir_def *u2 = nir_fmul_imm(&b, d, 1.57079632679489661923f);
      nir_def *one = nir_imm_float(&b, 1.0f);
      nir_def *cond = nir_fge_imm(&b, d, 6.103515625e-5f);
      nir_def *w = nullptr;
      nir_push_if(&b, cond);
      {
         nir_def *w1 = nir_fmul(&b, nir_fsin(&b, u), nir_frcp(&b, u));
         nir_def *w2 = nir_fmul(&b, nir_fsin(&b, u2), nir_frcp(&b, u2));
         w = nir_fmul(&b, w1, w2);
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, w, one);
      nir_intrinsic_instr *st = nir_store_global(
         &b, res,
         nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_imul_imm(&b, lane, 4))));
      nir_intrinsic_set_align(st, 4, 0);

      if (t.enc == AGX_ISA_ENCODING_AGX3C)
         agx_preprocess_nir_m5(b.shader);
      else
         agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.enc;
      key.no_preamble = true;
      key.reserved_preamble = 8;

      agx_shader_part part = {};
      const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      EXPECT_TRUE(ok) << "chip=" << t.chip << " err="
                      << (agx_last_compile_refusal() ? agx_last_compile_refusal()
                                                     : "(none)");
      if (ok) {
         EXPECT_NE(part.binary, nullptr);
      }

      free(part.binary);
      ralloc_free(b.shader);
   }
}

static void
compile_for_all_chips(const char *name,
                      void (*build_body)(nir_builder *b, nir_def *in_ptr,
                                         nir_def *out_ptr, nir_def *lane))
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *in_ptr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *out_ptr = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *lane = nir_load_local_invocation_index(&b);

      build_body(&b, in_ptr, out_ptr, lane);
      nir_validate_shader(b.shader, "initial shader");

      switch (chip) {
      case AGX_CHIP_G13G:
         agx_preprocess_nir(b.shader);
         break;
      case AGX_CHIP_G17P:
         agx_preprocess_nir_g17p(b.shader);
         break;
      case AGX_CHIP_G17S:
         agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17S);
         break;
      case AGX_CHIP_G18G:
         agx_preprocess_nir_g18g(b.shader);
         break;
      default:
         UNREACHABLE("unexpected chip");
      }
      nir_validate_shader(b.shader, "after preprocess");

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 8;

      agx_shader_part part = {};
      const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      EXPECT_TRUE(ok) << "chip=" << chip << " err="
                      << (agx_last_compile_refusal() ? agx_last_compile_refusal()
                                                     : "(none)");
      if (ok) {
         EXPECT_NE(part.binary, nullptr);
      }

      free(part.binary);
      ralloc_free(b.shader);
   }
}

static nir_def *
load_f32_at(nir_builder *b, nir_def *base_ptr, nir_def *lane, unsigned slot)
{
   nir_def *off =
      nir_u2u64(b, nir_imul_imm(b, nir_iadd_imm(b, nir_imul_imm(b, lane, 8), slot), 4));
   return nir_load_global(b, 1, 32, nir_iadd(b, base_ptr, off), .align_mul = 4);
}

static void
store_f32_at(nir_builder *b, nir_def *base_ptr, nir_def *lane, unsigned slot,
             nir_def *val)
{
   nir_def *off =
      nir_u2u64(b, nir_imul_imm(b, nir_iadd_imm(b, nir_imul_imm(b, lane, 8), slot), 4));
   nir_intrinsic_instr *st =
      nir_store_global(b, val, nir_iadd(b, base_ptr, off));
   nir_intrinsic_set_align(st, 4, 0);
}

TEST(OptAffineFP, RcpProductChainedReplacement)
{
   /* Exact reproducer #1: 1/a + 1/b, 1/c, 1/(a*b), 1/((a*b)*c) plus chained
    * consumers of the replaced 1/(a*b) result. */
   {
      nir_builder b = make_compute_shader("rcp_product_chain");
      nir_def *a = nir_fadd_imm(&b, load_in(&b, 0), 1.0f);
      nir_def *b_v = nir_fadd_imm(&b, load_in(&b, 1), 2.0f);
      nir_def *c = nir_fadd_imm(&b, load_in(&b, 2), 3.0f);

      nir_def *ra = nir_frcp(&b, a);
      nir_def *rb = nir_frcp(&b, b_v);
      nir_def *rc = nir_frcp(&b, c);
      nir_def *ab = nir_fmul(&b, a, b_v);
      nir_def *rab = nir_frcp(&b, ab);
      nir_def *rabc = nir_frcp(&b, nir_fmul(&b, ab, c));
      /* Also feed the replaced rab into subsequent frcp and frcp(rab * c). */
      nir_def *rrab = nir_frcp(&b, rab);
      nir_def *rrabc = nir_frcp(&b, nir_fmul(&b, rab, c));

      store_out(&b, 0, nir_fadd(&b, ra, rb));
      store_out(&b, 1, rc);
      store_out(&b, 2, rab);
      store_out(&b, 3, rabc);
      store_out(&b, 4, rrab);
      store_out(&b, 5, rrabc);

      EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
      nir_validate_shader(b.shader, "after opt_rcp_product chain");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after opt_rcp_product chain dce");

      /* 1/(a*b), 1/((a*b)*c), and 1/(rab*c) all fold -> 4 frcps remain
       * (a, b, c, rab). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 4u);

      auto out = eval_shader(b.shader, {1.0f, 1.0f, 1.0f});
      double av = 2.0, bv = 3.0, cv = 4.0;
      EXPECT_NEAR(out[0], 1.0 / av + 1.0 / bv, 1e-6);
      EXPECT_NEAR(out[1], 1.0 / cv, 1e-6);
      EXPECT_NEAR(out[2], 1.0 / (av * bv), 1e-6);
      EXPECT_NEAR(out[3], 1.0 / (av * bv * cv), 1e-6);
      EXPECT_NEAR(out[4], av * bv, 1e-5);
      EXPECT_NEAR(out[5], (av * bv) / cv, 1e-5);
      ralloc_free(b.shader);
   }

   compile_for_all_chips(
      "rcp_product_chain_compile",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 0), 1.0f);
         nir_def *bv = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 1), 2.0f);
         nir_def *c = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 2), 3.0f);
         nir_def *sum = nir_fadd(b, nir_fdiv(b, nir_imm_float(b, 1.0f), a),
                                 nir_fdiv(b, nir_imm_float(b, 1.0f), bv));
         nir_def *rc = nir_fdiv(b, nir_imm_float(b, 1.0f), c);
         nir_def *ab = nir_fmul(b, a, bv);
         nir_def *rab = nir_fdiv(b, nir_imm_float(b, 1.0f), ab);
         nir_def *rabc = nir_fdiv(b, nir_imm_float(b, 1.0f), nir_fmul(b, ab, c));
         store_f32_at(b, out_ptr, lane, 0, sum);
         store_f32_at(b, out_ptr, lane, 1, rc);
         store_f32_at(b, out_ptr, lane, 2, rab);
         store_f32_at(b, out_ptr, lane, 3, rabc);
      });
}

TEST(OptTrigIdentities, DoubleAngleChainedReplacement)
{
   /* Exact reproducer #2: x = cos(2*a), then cos(a), sin(x), sin(2*x),
    * plus chained y = sin(2*a), cos(a), sin(y), sin(2*y). */
   for (bool has_native_sinc : {false, true}) {
      nir_builder b = make_compute_shader("double_angle_chain");
      nir_def *a = nir_fadd_imm(&b, load_in(&b, 0), 0.25f);

      nir_def *x = nir_fcos(&b, nir_fmul_imm(&b, a, 2.0f));
      nir_def *ca = nir_fcos(&b, a);
      nir_def *sx = nir_fsin(&b, x);
      nir_def *s2x = nir_fsin(&b, nir_fmul_imm(&b, x, 2.0f));

      nir_def *y = nir_fsin(&b, nir_fmul_imm(&b, a, 2.0f));
      nir_def *s2y = nir_fsin(&b, nir_fmul_imm(&b, y, 2.0f));
      nir_def *sy = nir_fsin(&b, y);

      store_out(&b, 0, x);
      store_out(&b, 1, ca);
      store_out(&b, 2, sx);
      store_out(&b, 3, s2x);
      store_out(&b, 4, y);
      store_out(&b, 5, sy);
      store_out(&b, 6, s2y);

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, has_native_sinc));
      nir_validate_shader(b.shader, "after opt_double_angle_trig chain");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after opt_double_angle_trig chain dce");

      auto out = eval_shader(b.shader, {0.4f});
      double av = 0.65;
      double xv = cos(2.0 * av);
      double yv = sin(2.0 * av);
      EXPECT_NEAR(out[0], xv, 1e-6);
      EXPECT_NEAR(out[1], cos(av), 1e-6);
      EXPECT_NEAR(out[2], sin(xv), 1e-6);
      EXPECT_NEAR(out[3], sin(2.0 * xv), 1e-6);
      EXPECT_NEAR(out[4], yv, 1e-6);
      EXPECT_NEAR(out[5], sin(yv), 1e-6);
      EXPECT_NEAR(out[6], sin(2.0 * yv), 1e-6);
      ralloc_free(b.shader);
   }

   compile_for_all_chips(
      "double_angle_chain_compile",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 0), 0.25f);
         nir_def *x = nir_fcos(b, nir_fmul_imm(b, a, 2.0f));
         nir_def *ca = nir_fcos(b, a);
         nir_def *sx = nir_fsin(b, x);
         nir_def *s2x = nir_fsin(b, nir_fmul_imm(b, x, 2.0f));
         store_f32_at(b, out_ptr, lane, 0, x);
         store_f32_at(b, out_ptr, lane, 1, ca);
         store_f32_at(b, out_ptr, lane, 2, sx);
         store_f32_at(b, out_ptr, lane, 3, s2x);
      });
}

TEST(OptTrigIdentities, Pow2ScaledRcpChainedReplacement)
{
   /* Exact reproducer #3: w = b/(4*a), then c/a, c/w, d/(2*w), plus chained
    * frcp(4*a) -> frcp(a) -> c/w2 -> d/(2*w2). */
   for (bool has_native_sinc : {false, true}) {
      nir_builder b = make_compute_shader("pow2_rcp_chain");
      nir_def *a = nir_fadd_imm(&b, load_in(&b, 0), 1.5f);
      nir_def *bv = nir_fadd_imm(&b, load_in(&b, 1), 2.5f);
      nir_def *c = nir_fadd_imm(&b, load_in(&b, 2), 3.5f);
      nir_def *d = nir_fadd_imm(&b, load_in(&b, 3), 4.5f);

      nir_def *w = nir_fdiv(&b, bv, nir_fmul_imm(&b, a, 4.0f));
      nir_def *ca = nir_fdiv(&b, c, a);
      nir_def *cw = nir_fdiv(&b, c, w);
      nir_def *d2w = nir_fdiv(&b, d, nir_fmul_imm(&b, w, 2.0f));

      nir_def *w2 = nir_frcp(&b, nir_fmul_imm(&b, a, 4.0f));
      nir_def *r2 = nir_frcp(&b, a);
      nir_def *cw2 = nir_fdiv(&b, c, w2);
      nir_def *d2w2 = nir_fdiv(&b, d, nir_fmul_imm(&b, w2, 2.0f));

      store_out(&b, 0, w);
      store_out(&b, 1, ca);
      store_out(&b, 2, cw);
      store_out(&b, 3, d2w);
      store_out(&b, 4, r2);
      store_out(&b, 5, cw2);
      store_out(&b, 6, d2w2);

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, has_native_sinc));
      nir_validate_shader(b.shader, "after opt_pow2_scaled_rcp chain");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after opt_pow2_scaled_rcp chain dce");

      auto out = eval_shader(b.shader, {0.5f, 1.5f, 0.5f, 1.5f});
      double av = 2.0, bval = 4.0, cv = 4.0, dv = 6.0;
      double wv = bval / (4.0 * av);
      double w2v = 1.0 / (4.0 * av);
      EXPECT_NEAR(out[0], wv, 1e-6);
      EXPECT_NEAR(out[1], cv / av, 1e-6);
      EXPECT_NEAR(out[2], cv / wv, 1e-5);
      EXPECT_NEAR(out[3], dv / (2.0 * wv), 1e-5);
      EXPECT_NEAR(out[4], 1.0 / av, 1e-6);
      EXPECT_NEAR(out[5], cv / w2v, 1e-5);
      EXPECT_NEAR(out[6], dv / (2.0 * w2v), 1e-5);
      ralloc_free(b.shader);
   }

   compile_for_all_chips(
      "pow2_rcp_chain_compile",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 0), 1.5f);
         nir_def *bv = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 1), 2.5f);
         nir_def *c = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 2), 3.5f);
         nir_def *d = nir_fadd_imm(b, load_f32_at(b, in_ptr, lane, 3), 4.5f);
         nir_def *w = nir_fdiv(b, bv, nir_fmul_imm(b, a, 4.0f));
         nir_def *ca = nir_fdiv(b, c, a);
         nir_def *cw = nir_fdiv(b, c, w);
         nir_def *d2w = nir_fdiv(b, d, nir_fmul_imm(b, w, 2.0f));
         store_f32_at(b, out_ptr, lane, 0, w);
         store_f32_at(b, out_ptr, lane, 1, ca);
         store_f32_at(b, out_ptr, lane, 2, cw);
         store_f32_at(b, out_ptr, lane, 3, d2w);
      });
}

TEST(OptAffineFP, SeparableExp2ChainedGroups)
{
   /* Group 1 (3x3, scale -2.0) replaces e1[0..8]; Group 2 (3x3, scale -3.0)
    * squares e1[0..2] as 1D terms and must see their live replacements. */
   nir_builder b = make_compute_shader("separable_exp2_chain");
   nir_def *dx[3] = {load_in(&b, 0), load_in(&b, 1), load_in(&b, 2)};
   nir_def *dy[3] = {load_in(&b, 3), load_in(&b, 4), load_in(&b, 5)};
   nir_def *dz[3] = {load_in(&b, 6), load_in(&b, 7), load_in(&b, 8)};

   nir_def *c1 = nir_imm_float(&b, -2.0f);
   nir_def *e1[9];
   unsigned idx = 0;
   for (int j = 0; j < 3; j++) {
      nir_def *dy2 = nir_fmul(&b, dy[j], dy[j]);
      for (int i = 0; i < 3; i++) {
         nir_def *d2 = nir_ffma(&b, dx[i], dx[i], dy2);
         e1[idx] = nir_fexp2(&b, nir_fmul(&b, d2, c1));
         store_out(&b, idx, e1[idx]);
         idx++;
      }
   }

   nir_def *c2 = nir_imm_float(&b, -3.0f);
   for (int j = 0; j < 3; j++) {
      nir_def *dz2 = nir_fmul(&b, dz[j], dz[j]);
      for (int i = 0; i < 3; i++) {
         nir_def *d2 = nir_ffma(&b, e1[i], e1[i], dz2);
         store_out(&b, idx++, nir_fexp2(&b, nir_fmul(&b, d2, c2)));
      }
   }

   EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
   nir_validate_shader(b.shader, "after separable_exp2_chain");
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after separable_exp2_chain dce");

   /* 9 + 9 = 18 fexp2s collapse to 6 + 6 = 12 fexp2s. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fexp2), 12u);

   std::vector<float> in = {0.3f, 0.7f, 1.1f, 0.2f, 0.5f, 0.9f, 0.1f, 0.4f, 0.8f};
   auto out = eval_shader(b.shader, in);
   double e1v[9];
   for (int j = 0; j < 3; j++) {
      for (int i = 0; i < 3; i++) {
         double d2 = (double)in[i] * in[i] + (double)in[3 + j] * in[3 + j];
         e1v[j * 3 + i] = exp2(-2.0 * d2);
         EXPECT_NEAR(out[j * 3 + i], e1v[j * 3 + i], 1e-6);
      }
   }
   for (int j = 0; j < 3; j++) {
      for (int i = 0; i < 3; i++) {
         double d2 = e1v[i] * e1v[i] + (double)in[6 + j] * in[6 + j];
         EXPECT_NEAR(out[9 + j * 3 + i], exp2(-3.0 * d2), 1e-6);
      }
   }
   ralloc_free(b.shader);
}

TEST(OptAffineFP, ConjugateMinMaxWideTreeDoesNotDropLeaves)
{
   nir_builder b = make_compute_shader("conjugate_wide_tree");
   nir_def *a = load_in(&b, 0);
   nir_def *d = load_in(&b, 1);

   nir_def *p = nir_fadd(&b, a, d);
   nir_def *m = nir_fsub(&b, a, d);
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *acc = nir_fmax_agx(&b, p, m);
   /* Add 16 more distinct leaves so total = 18 > 16 leaf buffer cap. */
   for (unsigned i = 0; i < 16; i++) {
      acc = nir_fmax_agx(&b, acc, load_in(&b, 2 + i));
   }
   store_out(&b, 0, acc);

   agx_nir_opt_affine_fp(b.shader);
   nir_validate_shader(b.shader, "after conjugate_wide_tree");
   nir_opt_dce(b.shader);

   /* Put the maximum value in the very last leaf (leaf 17). */
   std::vector<float> in(18, 0.0f);
   in[0] = 1.0f;
   in[1] = 0.5f;
   in[17] = 42.0f;
   auto out = eval_shader(b.shader, in);
   EXPECT_NEAR(out[0], 42.0, 1e-6);
   ralloc_free(b.shader);
}

TEST(OptAffineFP, ConjugateMinMaxMinAndFullCompileAllChips)
{
   /* Direct & scaled fmin conjugate folding must emit lowered fadd + fneg,
    * never unlowered nir_op_fsub (agx_nir_opt_affine_fp runs after lower_fsub). */
   {
      nir_builder b = make_compute_shader("conjugate_min_no_fsub");
      nir_def *a = load_in(&b, 0);
      nir_def *d = load_in(&b, 1);
      nir_def *s = load_in(&b, 2);

      nir_def *p = nir_fadd(&b, a, d);
      nir_def *m = nir_fadd(&b, a, nir_fneg(&b, d));
      nir_def *mn_direct = nir_fmin(&b, p, m);

      nir_def *p2 = nir_fadd(&b, a, d);
      nir_def *m2 = nir_fadd(&b, a, nir_fneg(&b, d));
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *mn_agx = nir_fmin_agx(&b, p2, m2);

      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *sp = nir_fmul(&b, s, nir_fadd(&b, a, d));
      nir_def *sm = nir_fmul(&b, s, nir_fadd(&b, a, nir_fneg(&b, d)));
      nir_def *mn_scaled = nir_fmin(&b, sp, sm);

      store_out(&b, 0, mn_direct);
      store_out(&b, 1, mn_agx);
      store_out(&b, 2, mn_scaled);

      EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
      nir_validate_shader(b.shader, "after conjugate_min_no_fsub");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after conjugate_min_no_fsub dce");

      EXPECT_EQ(count_alu_op(b.shader, nir_op_fsub), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmin), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmin_agx), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fabs), 3u);

      for (float av : {-1.5f, 2.25f}) {
         for (float dv : {-0.75f, 0.75f}) {
            for (float sv : {-2.0f, 3.0f}) {
               auto out = eval_shader(b.shader, {av, dv, sv});
               double want_dir = fmin((double)av + dv, (double)av - dv);
               double want_scl =
                  fmin((double)sv * ((double)av + dv),
                       (double)sv * ((double)av - dv));
               EXPECT_NEAR(out[0], want_dir, 1e-6);
               EXPECT_NEAR(out[1], want_dir, 1e-6);
               EXPECT_NEAR(out[2], want_scl, 1e-6);
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* Exact end-to-end reproducer: `o.d[g] = min(a + b, a - b)` compiled
    * standalone (so a+b and a-b stay single-use across preprocess CSE) through
    * preprocess + backend on all chips. */
   compile_for_all_chips(
      "conjugate_min_direct_e2e",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a = load_f32_at(b, in_ptr, lane, 0);
         nir_def *d = load_f32_at(b, in_ptr, lane, 1);

         nir_def *mn_dir = nir_fmin(b, nir_fadd(b, a, d), nir_fsub(b, a, d));
         store_f32_at(b, out_ptr, lane, 0, mn_dir);
      });

   /* Standalone max and scaled min/max conjugate variants on all chips. */
   compile_for_all_chips(
      "conjugate_max_and_scaled_e2e",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a0 = load_f32_at(b, in_ptr, lane, 0);
         nir_def *d0 = load_f32_at(b, in_ptr, lane, 1);
         nir_def *a1 = load_f32_at(b, in_ptr, lane, 2);
         nir_def *d1 = load_f32_at(b, in_ptr, lane, 3);
         nir_def *s1 = load_f32_at(b, in_ptr, lane, 4);
         nir_def *a2 = load_f32_at(b, in_ptr, lane, 5);
         nir_def *d2 = load_f32_at(b, in_ptr, lane, 6);
         nir_def *s2 = load_f32_at(b, in_ptr, lane, 7);

         nir_def *mx_dir = nir_fmax(b, nir_fadd(b, a0, d0), nir_fsub(b, a0, d0));
         nir_def *mn_scl = nir_fmin(b, nir_fmul(b, s1, nir_fadd(b, a1, d1)),
                                    nir_fmul(b, s1, nir_fsub(b, a1, d1)));
         nir_def *mx_scl = nir_fmax(b, nir_fmul(b, s2, nir_fadd(b, a2, d2)),
                                    nir_fmul(b, s2, nir_fsub(b, a2, d2)));

         store_f32_at(b, out_ptr, lane, 0, mx_dir);
         store_f32_at(b, out_ptr, lane, 1, mn_scl);
         store_f32_at(b, out_ptr, lane, 2, mx_scl);
      });
}

TEST(OptAffineFP, FullCompileAllAffineAndTrigPatternsAllChips)
{
   /* Linear cancellation (0, 1, 2 surviving terms), shared-sum FMA factoring,
    * and Horner quadratic folding compiled end-to-end on all chips. */
   compile_for_all_chips(
      "affine_linear_fma_horner_e2e",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *a = load_f32_at(b, in_ptr, lane, 0);
         nir_def *d = load_f32_at(b, in_ptr, lane, 1);
         nir_def *c = load_f32_at(b, in_ptr, lane, 2);
         nir_def *s = load_f32_at(b, in_ptr, lane, 3);
         nir_def *x = load_f32_at(b, in_ptr, lane, 4);

         /* Linear cancellation with surviving negated term: (a - d) - a -> -d */
         nir_def *lin1 = nir_fsub(b, nir_fsub(b, a, d), a);
         /* Linear cancellation with 2 surviving terms:
          * (2*a + 3*d) + (c - 2*a) -> 3*d + c */
         nir_def *lin2 =
            nir_fadd(b, nir_fadd(b, nir_fmul_imm(b, a, 2.0f), nir_fmul_imm(b, d, 3.0f)),
                     nir_fsub(b, c, nir_fmul_imm(b, a, 2.0f)));

         /* Shared-sum FMA factoring: s*d + (s*a + c) with (a + d) live */
         nir_def *ad = nir_fadd(b, a, d);
         nir_def *fma_shared =
            nir_ffma(b, s, d, nir_ffma(b, s, a, c));

         /* Horner quadratic folding: (0.625*x - 1.5625)*(0.4*x - 1.0) - 0.5625 */
         nir_def *hp = nir_ffma(b, x, nir_imm_float(b, 0.625f),
                                nir_imm_float(b, -1.5625f));
         nir_def *hq = nir_ffma(b, x, nir_imm_float(b, 0.4f),
                                nir_imm_float(b, -1.0f));
         nir_def *horner = nir_ffma(b, hp, hq, nir_imm_float(b, -0.5625f));

         store_f32_at(b, out_ptr, lane, 0, lin1);
         store_f32_at(b, out_ptr, lane, 1, lin2);
         store_f32_at(b, out_ptr, lane, 2, ad);
         store_f32_at(b, out_ptr, lane, 3, fma_shared);
         store_f32_at(b, out_ptr, lane, 4, horner);
      });

   /* Separable 2D outer-sum fexp2 compiled end-to-end on all chips. */
   compile_for_all_chips(
      "affine_separable_exp2_e2e",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         nir_def *dx[3] = {
            load_f32_at(b, in_ptr, lane, 0),
            load_f32_at(b, in_ptr, lane, 1),
            load_f32_at(b, in_ptr, lane, 2),
         };
         nir_def *dy[3] = {
            load_f32_at(b, in_ptr, lane, 3),
            load_f32_at(b, in_ptr, lane, 4),
            load_f32_at(b, in_ptr, lane, 5),
         };
         nir_def *c_neg = nir_imm_float(b, -2.5f);
         nir_def *acc = nir_imm_float(b, 0.0f);
         for (int j = 0; j < 3; j++) {
            nir_def *dy2 = nir_fmul(b, dy[j], dy[j]);
            for (int i = 0; i < 3; i++) {
               nir_def *d2 = nir_ffma(b, dx[i], dx[i], dy2);
               acc = nir_fadd(b, acc, nir_fexp2(b, nir_fmul(b, d2, c_neg)));
            }
         }
         store_f32_at(b, out_ptr, lane, 0, acc);
      });

   /* Trig identities + bounded native sinc (Q1/Q2/Q4, sinc(u)=sin(u)/u,
    * f32/FTZ fcanonicalize, and f16 paths) compiled end-to-end on all chips. */
   compile_for_all_chips(
      "trig_identities_bounded_sinc_e2e",
      [](nir_builder *b, nir_def *in_ptr, nir_def *out_ptr, nir_def *lane) {
         b->shader->info.float_controls_execution_mode |=
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         nir_def *raw = load_f32_at(b, in_ptr, lane, 0);
         nir_def *u = nir_fsat(b, raw); /* [0, 1] <= pi/2 */
         nir_def *q2 = nir_fadd_imm(b, u, 1.6f); /* [1.6, 2.6] in [pi/2, pi] */
         nir_def *centered =
            nir_ffma(b, u, nir_imm_float(b, 2.0f), nir_imm_float(b, -1.0f));

         nir_def *sinc_q1 = nir_fdiv(b, nir_fsin(b, u), u);
         nir_def *sin_q1 = nir_fsin(b, centered);
         nir_def *sin_q2 = nir_fsin(b, q2);
         nir_def *cos_pi = nir_fcos(b, centered);

         /* Also exercise f16 bounded sin/cos narrowing/widening path. */
         nir_def *u16 = nir_f2f16(b, u);
         nir_def *sin16 = nir_f2f32(b, nir_fsin(b, u16));
         nir_def *cos16 = nir_f2f32(b, nir_fcos(b, u16));

         store_f32_at(b, out_ptr, lane, 0, sinc_q1);
         store_f32_at(b, out_ptr, lane, 1, sin_q1);
         store_f32_at(b, out_ptr, lane, 2, sin_q2);
         store_f32_at(b, out_ptr, lane, 3, cos_pi);
         store_f32_at(b, out_ptr, lane, 4, nir_fadd(b, sin16, cos16));
      });
}

TEST(OptTrigIdentities, VecWrappedIntervalAndLanczos)
{
   /* Vulkan SPIR-V shaders enter agx_nir_opt_trig_identities with vec2 wrappers
    * around scalar ALU sources (e.g. fsub(1.0, vec2(ffract(x), y).x)). Verify
    * interval tracking sees through vecN wrappers and folds Q1 sinc + Q2 sin. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "trig_vec2_wrapped");
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
   nir_def *f = nir_ffract(&b, x);
   nir_def *v = nir_vec2(&b, f, y);
   nir_def *d1 = nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_channel(&b, v, 0));
   nir_def *u = nir_fmul(&b, d1, nir_imm_float(&b, uif(0x3fc90fdbu)));
   nir_def *sinc = nir_fmul(&b, nir_fsin(&b, u), nir_frcp(&b, u));
   nir_store_global(&b, sinc, addr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, true));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "trig_vec2_wrapped");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fsin), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fsinc_agx3), 1u);
   ralloc_free(b.shader);
}

TEST(OptAffineFP, NonAdditiveMulCancelPairFmaAndSquaredHorner)
{
   /* 1. InverseTonemap YCoCg round-trip with non-additive fmul(Y, s) leaves
    * and fmul(const, additive_tree) root: 12 ops -> 3 fmul ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "affine_ycbcr_inv_tonemap");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *y0 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *co0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *cg0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *s = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *invd = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

      nir_def *y = nir_fmul(&b, y0, s);
      nir_def *co = nir_fmul(&b, co0, s);
      nir_def *cg = nir_fmul(&b, cg0, s);
      nir_def *r = nir_ffma(&b, s, nir_fadd(&b, y0, co0), nir_fneg(&b, cg));
      nir_def *g = nir_fmul(&b, s, nir_fadd(&b, y0, cg0));
      nir_def *bl = nir_fadd(&b, nir_fneg(&b, co), nir_fadd(&b, y, nir_fneg(&b, cg)));
      nir_def *ri = nir_fmul(&b, r, invd);
      nir_def *bi = nir_fmul(&b, bl, invd);
      nir_def *gi = nir_fmul(&b, invd, nir_fmul_imm(&b, g, 0.5f));

      nir_def *out_y = nir_ffma(&b, nir_imm_float(&b, 0.25f), bi,
                                nir_ffma(&b, nir_imm_float(&b, 0.25f), ri, gi));
      nir_def *out_co = nir_fmul_imm(&b, nir_fsub(&b, ri, bi), 0.5f);
      nir_def *out_cg = nir_ffma(&b, nir_imm_float(&b, -0.25f), bi,
                                 nir_ffma(&b, nir_imm_float(&b, -0.25f), ri, gi));

      nir_store_global(&b, out_y, addr, .align_mul = 4);
      nir_store_global(&b, out_co, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_store_global(&b, out_cg, nir_iadd_imm(&b, addr, 8), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "affine_ycbcr_inv_tonemap");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Symmetric-pair FMA materialization: 3 chains sharing {A, B} with
    * distinct factors s0, s1, s2 turn 6 FMAs into 1 FADD + 3 FMAs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "affine_pair_fma_mat");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *bv = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *s0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *s1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *s2 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 16), .align_mul = 4);
      nir_def *t0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 20), .align_mul = 4);

      nir_def *o0 = nir_ffma(&b, s0, bv, nir_ffma(&b, s0, a, t0));
      nir_def *o1 = nir_ffma(&b, s1, bv, nir_ffma(&b, s1, a, t0));
      nir_def *o2 = nir_ffma(&b, s2, bv, nir_ffma(&b, s2, a, t0));
      nir_store_global(&b, o0, addr, .align_mul = 4);
      nir_store_global(&b, o1, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_store_global(&b, o2, nir_iadd_imm(&b, addr, 8), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "affine_pair_fma_mat");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 3u);
      ralloc_free(b.shader);
   }

   /* 3. Scaled squared affine Horner folding:
    * 1.5625 * (0.4*x - 1)^2 - 0.5625 -> x * (0.25*x - 1.25) + 1.0 (3 -> 2 ops). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "affine_horner_sq");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *p = nir_ffma(&b, x, nir_imm_float(&b, 0.4f),
                            nir_imm_float(&b, -1.0f));
      nir_def *q = nir_fmul_imm(&b, p, 1.5625f);
      nir_def *res = nir_ffma(&b, q, p, nir_imm_float(&b, -0.5625f));
      nir_store_global(&b, res, addr, .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_affine_fp(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "affine_horner_sq");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fmul), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
      ralloc_free(b.shader);
   }
}

TEST(OptTrigIdentities, PairedRcpPostHoistOrderAndFpMathCtrl)
{
   /* 1. Post-hoist ordering: pairing cands[0] (r0) with cands[2] (r2) hoists
    * an unvisited intermediate frcp candidate cands[1] (r1) because cands[2]
    * depends on r1. Later pairing must not emit a use-before-def. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "paired_rcp_post_hoist");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x0 = nir_fclamp(&b, nir_load_global(&b, 1, 32, addr, .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      nir_def *x1 = nir_fclamp(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      nir_def *x2 = nir_fclamp(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));

      /* r0 = frcp(x0) */
      nir_def *r0 = nir_frcp(&b, x0);
      /* Barrier op (load) keeps r1 from being paired with r0 directly. */
      nir_def *ld = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *k_in = nir_fclamp(&b, ld, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      /* cands[1] = rk = frcp(k_in), cannot hoist above ld */
      nir_def *rk = nir_frcp(&b, k_in);
      /* cands[2] = rm = frcp(x1), pure */
      nir_def *rm = nir_frcp(&b, x1);
      /* cands[3] = rj = frcp(fadd(rm, 1.0)): pairing r0 with rj hoists rm above rk */
      nir_def *j_in = nir_fadd_imm(&b, rm, 1.0f);
      nir_def *rj = nir_frcp(&b, j_in);
      /* Extra pure rcp so rk tries to pair with rm */
      nir_def *extra = nir_frcp(&b, x2);

      nir_def *sum = nir_fadd(&b, nir_fadd(&b, r0, rk),
                              nir_fadd(&b, nir_fadd(&b, rm, rj), extra));
      nir_store_global(&b, sum, addr, .align_mul = 4);

      agx_nir_opt_trig_identities(b.shader, false);
      nir_validate_shader(b.shader, "paired_rcp_post_hoist");
      ralloc_free(b.shader);
   }

   /* 2. fp_math_ctrl union: nir_fp_preserve_signed_zero on one frcp must be
    * preserved on the paired replacement ops via bitwise OR. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "paired_rcp_fp_math_ctrl");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x0 = nir_fclamp(&b, nir_load_global(&b, 1, 32, addr, .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      nir_def *x1 = nir_fclamp(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      b.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *r0 = nir_frcp(&b, x0);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *r1 = nir_frcp(&b, x1);
      nir_store_global(&b, nir_fadd(&b, r0, r1), addr, .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_trig_identities(b.shader, false));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "paired_rcp_fp_math_ctrl");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 1u);
      bool found_rcp_with_sz = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_frcp) {
                  found_rcp_with_sz =
                     (nir_instr_as_alu(instr)->fp_math_ctrl &
                      nir_fp_preserve_signed_zero) != 0;
               }
            }
         }
      }
      EXPECT_TRUE(found_rcp_with_sz);
      ralloc_free(b.shader);
   }

   /* 3. nir_fp_no_reassoc prevents pairing. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "paired_rcp_no_reassoc");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x0 = nir_fclamp(&b, nir_load_global(&b, 1, 32, addr, .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      nir_def *x1 = nir_fclamp(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4),
                               nir_imm_float(&b, 1.0f), nir_imm_float(&b, 4.0f));
      b.fp_math_ctrl = nir_fp_no_transform | nir_fp_no_reassoc;
      nir_def *r0 = nir_frcp(&b, x0);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *r1 = nir_frcp(&b, x1);
      nir_store_global(&b, nir_fadd(&b, r0, r1), addr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_trig_identities(b.shader, false));
      nir_validate_shader(b.shader, "paired_rcp_no_reassoc");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_frcp), 2u);
      ralloc_free(b.shader);
   }
}
