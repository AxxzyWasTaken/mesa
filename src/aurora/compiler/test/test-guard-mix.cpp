/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

nir_def *
emit_tex_explicit(nir_builder *b, nir_texop op, nir_def *coord, nir_def *extra,
                  nir_def *extra2, unsigned tex_idx)
{
   unsigned num_srcs = 1;
   if (op == nir_texop_txl)
      num_srcs = 2;
   else if (op == nir_texop_txd)
      num_srcs = 3;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (op == nir_texop_txl) {
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, extra);
   } else if (op == nir_texop_txd) {
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, extra);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, extra2);
   }

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

nir_def *
emit_tex_implicit(nir_builder *b, nir_texop op, nir_def *coord, nir_def *bias,
                  unsigned tex_idx)
{
   unsigned num_srcs = op == nir_texop_txb ? 2 : 1;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (op == nir_texop_txb)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

unsigned
count_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         n++;
   }
   return n;
}

unsigned
count_top_level_tex(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

unsigned
count_tex_in_if(nir_if *nif, nir_texop op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &nif->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             nir_instr_as_tex(instr)->op == op)
            n++;
      }
   }
   return n;
}

/* Simple scalar/vector NIR interpreter for numerical equivalence tests. */
struct EvalResult {
   float out[4] = {};
   unsigned txd_execs = 0;
   unsigned txl_execs = 0;
};

struct Evaluator {
   float t_input;
   float u_input;
   float v_input;
   std::map<const nir_def *, std::vector<uint32_t>> vals;
   const nir_block *prev_block = nullptr;
   EvalResult res;

   uint32_t get(const nir_src &src, unsigned comp = 0) const
   {
      return vals.at(src.ssa)[comp];
   }

   void eval_list(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_block) {
            eval_block(nir_cf_node_as_block(node));
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool cond = get(nif->condition) != 0;
            eval_list(cond ? &nif->then_list : &nif->else_list);
         } else {
            ADD_FAILURE() << "unexpected CF node";
         }
      }
   }

   void eval_block(nir_block *block)
   {
      /* Evaluate phis first using prev_block. */
      std::vector<std::pair<const nir_def *, std::vector<uint32_t>>> phi_vals;
      nir_foreach_phi(phi, block) {
         nir_phi_src *ps = nir_phi_get_src_from_block(phi, (nir_block *)prev_block);
         ASSERT_NE(ps, nullptr);
         std::vector<uint32_t> v(phi->def.num_components);
         for (unsigned c = 0; c < phi->def.num_components; ++c)
            v[c] = get(ps->src, c);
         phi_vals.push_back({&phi->def, std::move(v)});
      }
      for (auto &kv : phi_vals)
         vals[kv.first] = std::move(kv.second);

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            std::vector<uint32_t> v(lc->def.num_components);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               v[c] = (uint32_t)nir_const_value_as_uint(lc->value[c],
                                                        lc->def.bit_size);
            vals[&lc->def] = std::move(v);
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info &info = nir_op_infos[alu->op];
            unsigned bits = nir_alu_type_get_type_size(info.output_type)
                               ? 0
                               : alu->def.bit_size;
            for (unsigned i = 0; i < info.num_inputs; ++i) {
               if (!bits && !nir_alu_type_get_type_size(info.input_types[i]))
                  bits = nir_src_bit_size(alu->src[i].src);
            }
            nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            nir_const_value dst[NIR_MAX_VEC_COMPONENTS] = {};
            for (unsigned i = 0; i < info.num_inputs; ++i) {
               for (unsigned c = 0;
                    c < nir_ssa_alu_instr_src_components(alu, i); ++c) {
                  src[i][c] = nir_const_value_for_raw_uint(
                     get(alu->src[i].src, alu->src[i].swizzle[c]),
                     nir_src_bit_size(alu->src[i].src));
               }
               srcs[i] = src[i];
            }
            nir_eval_const_opcode(alu->op, dst, NULL, alu->def.num_components,
                                  bits ? bits : 32, srcs, 0);
            std::vector<uint32_t> v(alu->def.num_components);
            for (unsigned c = 0; c < alu->def.num_components; ++c)
               v[c] = (uint32_t)nir_const_value_as_uint(dst[c],
                                                        alu->def.bit_size);
            vals[&alu->def] = std::move(v);
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_txd)
               res.txd_execs++;
            else if (tex->op == nir_texop_txl)
               res.txl_execs++;

            int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
            float cu = uif(get(tex->src[cidx].src, 0));
            float cv = uif(get(tex->src[cidx].src, 1));
            float base = (tex->op == nir_texop_txd ? 0.125f : 0.5f) +
                         0.0625f * (float)tex->texture_index;
            std::vector<uint32_t> v(4);
            for (unsigned c = 0; c < 4; ++c)
               v[c] = fui(base + cu * (0.25f * (c + 1)) +
                          cv * (0.125f * (c + 2)));
            vals[&tex->def] = std::move(v);
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input) {
               unsigned base = nir_intrinsic_base(intr);
               std::vector<uint32_t> v(intr->def.num_components, 0);
               if (base == 0) {
                  v[0] = fui(u_input);
                  if (v.size() > 1)
                     v[1] = fui(v_input);
                  if (v.size() > 2)
                     v[2] = fui(t_input);
               }
               vals[&intr->def] = std::move(v);
            } else if (intr->intrinsic == nir_intrinsic_load_preamble) {
               std::vector<uint32_t> v(intr->def.num_components);
               for (unsigned c = 0; c < v.size(); ++c)
                  v[c] = fui(0.1f * (float)(nir_intrinsic_base(intr) + c + 1));
               vals[&intr->def] = std::move(v);
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               for (unsigned c = 0; c < nir_src_num_components(intr->src[0]);
                    ++c)
                  res.out[c] = uif(get(intr->src[0], c));
            } else {
               ADD_FAILURE() << "unexpected intrinsic in evaluator";
            }
            break;
         }
         default:
            ADD_FAILURE() << "unexpected instr in evaluator";
         }
      }
      prev_block = block;
   }
};

EvalResult
evaluate_shader(nir_shader *s, float u, float v, float t_raw)
{
   Evaluator ev;
   ev.u_input = u;
   ev.v_input = v;
   ev.t_input = t_raw;
   ev.eval_list(&nir_shader_get_entrypoint(s)->body);
   return ev.res;
}

/* Build a 4-tap RGSS detail-blend fragment shader:
 *   t = smoothstep(0, 1, t_raw) = (3 - 2*u) * u^2 where u = fsat(t_raw)
 *   Slice A: pixel-snap ALU + 1 txd
 *   Slice B: 3 fsqrt + flog2 + 4 txl averaged by 0.25
 *   res.xyzw = ffma(t, ffma(sum4, 0.25, -txd), txd) */
nir_shader *
build_rgss_shader(bool use_smoothstep, bool use_uniform_t)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "rgss");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *u = nir_channel(&b, in0, 0);
   nir_def *v = nir_channel(&b, in0, 1);
   nir_def *t_raw =
      use_uniform_t ? nir_load_preamble(&b, 1, 32, .base = 0)
                    : nir_channel(&b, in0, 2);

   nir_def *t = t_raw;
   if (!use_uniform_t) {
      nir_def *sat = nir_fsat(&b, t_raw);
      if (use_smoothstep) {
         nir_def *poly =
            nir_ffma(&b, nir_imm_float(&b, -2.0f), sat, nir_imm_float(&b, 3.0f));
         t = nir_fmul(&b, poly, nir_fmul(&b, sat, sat));
      } else {
         t = sat;
      }
   }

   /* Slice B: SFU LOD + 4 explicit-LOD txl taps */
   nir_def *g0 = nir_fsqrt(&b, nir_fadd(&b, nir_fmul(&b, u, u),
                                        nir_imm_float(&b, 0.25f)));
   nir_def *g1 = nir_fsqrt(&b, nir_fadd(&b, nir_fmul(&b, v, v),
                                        nir_imm_float(&b, 0.25f)));
   nir_def *lod =
      nir_flog2(&b, nir_fadd(&b, nir_fsqrt(&b, nir_fmul(&b, g0, g1)),
                             nir_imm_float(&b, 1.0f)));
   nir_def *sum[4] = {};
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *du = nir_fadd(&b, u, nir_imm_float(&b, 0.01f * (tap + 1)));
      nir_def *dv = nir_fadd(&b, v, nir_imm_float(&b, -0.01f * (tap + 1)));
      nir_def *tex = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, du, dv),
                                       lod, NULL, tap);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *ch = nir_channel(&b, tex, c);
         sum[c] = tap == 0 ? ch : nir_fadd(&b, sum[c], ch);
      }
   }

   /* Slice A: pixel-snap ALU (>= 8 ALU) + 1 txd */
   nir_def *su = nir_fmul(&b, u, nir_imm_float(&b, 16.0f));
   nir_def *sv = nir_fmul(&b, v, nir_imm_float(&b, 16.0f));
   nir_def *ru = nir_fadd(&b, nir_fround_even(&b, su), nir_imm_float(&b, -0.5f));
   nir_def *rv = nir_fadd(&b, nir_fround_even(&b, sv), nir_imm_float(&b, -0.5f));
   nir_def *fu = nir_fsat(&b, nir_fadd(&b, su, nir_fneg(&b, ru)));
   nir_def *fv = nir_fsat(&b, nir_fadd(&b, sv, nir_fneg(&b, rv)));
   nir_def *nu = nir_fmul(&b, nir_fadd(&b, ru, fu), nir_imm_float(&b, 0.0625f));
   nir_def *nv = nir_fmul(&b, nir_fadd(&b, rv, fv), nir_imm_float(&b, 0.0625f));
   nir_def *ddx = nir_vec2(&b, nir_imm_float(&b, 0.01f), nir_imm_float(&b, 0.0f));
   nir_def *ddy = nir_vec2(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.01f));
   nir_def *txd =
      emit_tex_explicit(&b, nir_texop_txd, nir_vec2(&b, nu, nv), ddx, ddy, 10);

   nir_def *res[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *a = nir_channel(&b, txd, c);
      nir_def *diff =
         nir_ffma(&b, sum[c], nir_imm_float(&b, 0.25f), nir_fneg(&b, a));
      res[c] = nir_ffma(&b, t, diff, a);
   }

   nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf);
   return b.shader;
}

} /* namespace */

TEST(GuardMix, RgssSmoothstepGuardsBothArmsAndIsIdempotent)
{
   nir_shader *s = build_rgss_shader(true, false);
   nir_divergence_analysis(s);

   EXPECT_TRUE(agx_nir_opt_guard_mix(s));
   nir_validate_shader(s, "after guard_mix");

   EXPECT_EQ(count_ifs(s), 2u);
   EXPECT_EQ(count_top_level_tex(s), 0u);

   /* First if guards txd (t != 1.0); second if guards 4 x txl (t != 0.0). */
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   std::vector<nir_if *> ifs;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         ifs.push_back(nir_cf_node_as_if(node));
   }
   ASSERT_EQ(ifs.size(), 2u);
   EXPECT_EQ(count_tex_in_if(ifs[0], nir_texop_txd), 1u);
   EXPECT_EQ(count_tex_in_if(ifs[0], nir_texop_txl), 0u);
   EXPECT_EQ(count_tex_in_if(ifs[1], nir_texop_txl), 4u);
   EXPECT_EQ(count_tex_in_if(ifs[1], nir_texop_txd), 0u);

   /* Second pass must be idempotent (enclosing guard suppression). */
   nir_opt_dce(s);
   nir_divergence_analysis(s);
   EXPECT_FALSE(agx_nir_opt_guard_mix(s));

   ralloc_free(s);
}

TEST(GuardMix, TrilinearNestedFmaRgssGuardsAllEightTxlAndTxd)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "trilinear");
   nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *u = nir_channel(&b, in0, 0);
   nir_def *v = nir_channel(&b, in0, 1);
   nir_def *sat = nir_fsat(&b, nir_channel(&b, in0, 2));
   nir_def *t = nir_fmul(
      &b, nir_ffma(&b, nir_imm_float(&b, -2.0f), sat, nir_imm_float(&b, 3.0f)),
      nir_fmul(&b, sat, sat));

   nir_def *lod = nir_flog2(&b, nir_fadd(&b, nir_fsqrt(&b, nir_fadd(&b, u, nir_imm_float(&b, 2.0f))),
                                         nir_imm_float(&b, 1.0f)));
   nir_def *lod_lo = nir_ffloor(&b, lod);
   nir_def *lod_hi = nir_fadd(&b, lod_lo, nir_imm_float(&b, 1.0f));
   nir_def *frac = nir_fadd(&b, lod, nir_fneg(&b, lod_lo));

   nir_def *lo_sum[4] = {}, *hi_sum[4] = {};
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *coord =
         nir_vec2(&b, nir_fadd(&b, u, nir_imm_float(&b, 0.02f * tap)), v);
      nir_def *tlo = emit_tex_explicit(&b, nir_texop_txl, coord, lod_lo, NULL, tap);
      nir_def *thi = emit_tex_explicit(&b, nir_texop_txl, coord, lod_hi, NULL, tap + 4);
      for (unsigned c = 0; c < 4; ++c) {
         lo_sum[c] = tap == 0 ? nir_channel(&b, tlo, c)
                              : nir_fadd(&b, lo_sum[c], nir_channel(&b, tlo, c));
         hi_sum[c] = tap == 0 ? nir_channel(&b, thi, c)
                              : nir_fadd(&b, hi_sum[c], nir_channel(&b, thi, c));
      }
   }

   nir_def *ddx = nir_vec2(&b, nir_imm_float(&b, 0.01f), nir_imm_float(&b, 0.0f));
   nir_def *ddy = nir_vec2(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.01f));
   nir_def *txd =
      emit_tex_explicit(&b, nir_texop_txd, nir_vec2(&b, u, v), ddx, ddy, 10);

   nir_def *res[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *a = nir_channel(&b, txd, c);
      nir_def *lo_avg = nir_fmul(&b, lo_sum[c], nir_imm_float(&b, 0.25f));
      nir_def *hi_minus_lo =
         nir_ffma(&b, hi_sum[c], nir_imm_float(&b, 0.25f), nir_fneg(&b, lo_avg));
      nir_def *lo_minus_a =
         nir_ffma(&b, lo_sum[c], nir_imm_float(&b, 0.25f), nir_fneg(&b, a));
      nir_def *mip_minus_a = nir_ffma(&b, frac, hi_minus_lo, lo_minus_a);
      res[c] = nir_ffma(&b, t, mip_minus_a, a);
   }
   nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_guard_mix(b.shader));
   nir_validate_shader(b.shader, "trilinear nested fma");

   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_EQ(count_top_level_tex(b.shader), 0u);

   const float test_ts[] = {-0.5f, -0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f};
   for (float tr : test_ts) {
      EvalResult e0 = evaluate_shader(orig, 0.37f, 0.61f, tr);
      EvalResult e1 = evaluate_shader(b.shader, 0.37f, 0.61f, tr);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_NEAR(e0.out[c], e1.out[c], 1e-5f) << "t_raw=" << tr << " c=" << c;
      if (tr <= 0.0f) {
         EXPECT_EQ(e1.txl_execs, 0u);
         EXPECT_EQ(e1.txd_execs, 1u);
      } else if (tr >= 1.0f) {
         EXPECT_EQ(e1.txd_execs, 0u);
         EXPECT_EQ(e1.txl_execs, 8u);
      }
   }

   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(GuardMix, NumericalEquivalenceAllModesAndNan)
{
   /* Mode 1: both arms guarded (4-tap RGSS smoothstep). */
   {
      nir_shader *s = build_rgss_shader(true, false);
      nir_shader *orig = nir_shader_clone(NULL, s);
      nir_divergence_analysis(s);
      ASSERT_TRUE(agx_nir_opt_guard_mix(s));
      nir_validate_shader(s, "mode1");

      const float test_ts[] = {
         -0.5f, -0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f,
      };
      for (float tr : test_ts) {
         EvalResult e0 = evaluate_shader(orig, 0.43f, 0.71f, tr);
         EvalResult e1 = evaluate_shader(s, 0.43f, 0.71f, tr);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_NEAR(e0.out[c], e1.out[c], 1e-6f) << "tr=" << tr << " c=" << c;
         if (tr <= 0.0f) {
            EXPECT_EQ(e1.txl_execs, 0u);
            EXPECT_EQ(e1.txd_execs, 1u);
         } else if (tr >= 1.0f) {
            EXPECT_EQ(e1.txd_execs, 0u);
            EXPECT_EQ(e1.txl_execs, 4u);
         } else {
            EXPECT_EQ(e1.txd_execs, 1u);
            EXPECT_EQ(e1.txl_execs, 4u);
         }
      }
      ralloc_free(orig);
      ralloc_free(s);
   }

   /* Mode 2 (B only) & Mode 3 (A only) + NaN preservation via uniform t. */
   for (int mode = 0; mode < 2; ++mode) {
      bool guard_b_only = (mode == 0);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "one_side");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 2));

      nir_def *cheap = nir_fadd(&b, u, v);
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(
         &b, nir_texop_txl, nir_vec2(&b, nir_fadd(&b, u, nir_imm_float(&b, 0.1f)), v),
         nir_imm_float(&b, 1.0f), NULL, 1);
      nir_def *heavy[4];
      for (unsigned c = 0; c < 4; ++c)
         heavy[c] = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));

      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *a = guard_b_only ? cheap : heavy[c];
         nir_def *bv = guard_b_only ? heavy[c] : cheap;
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, a)), a);
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_guard_mix(b.shader));
      nir_validate_shader(b.shader, "one_sided");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      EXPECT_EQ(count_top_level_tex(b.shader), 0u);

      /* Must be idempotent. */
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_mix(b.shader));

      const float test_ts[] = {-0.25f, 0.0f, 0.35f, 1.0f, 1.25f};
      for (float tr : test_ts) {
         EvalResult e0 = evaluate_shader(orig, 0.25f, 0.75f, tr);
         EvalResult e1 = evaluate_shader(b.shader, 0.25f, 0.75f, tr);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_NEAR(e0.out[c], e1.out[c], 1e-6f);
         if (guard_b_only && tr <= 0.0f) {
            EXPECT_EQ(e1.txl_execs, 0u);
         }
         if (!guard_b_only && tr >= 1.0f) {
            EXPECT_EQ(e1.txl_execs, 0u);
         }
      }

      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* NaN blend factor (unclamped uniform t = NaN): must stay NaN. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "nan_t");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_channel(&b, in0, 2); /* raw input, may be NaN */
      /* Force clamped-at-0/1 via bcsel with a uniform-like condition or test
       * uniform t directly: use bcsel(flt(t, 0), 0, bcsel(flt(1, t), 1, t))
       * which passes NaN through untouched! */
      nir_def *t_clamped = nir_bcsel(
         &b, nir_flt(&b, t, nir_imm_float(&b, 0.0f)), nir_imm_float(&b, 0.0f),
         nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 1.0f), t),
                   nir_imm_float(&b, 1.0f), t));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, u),
                                      nir_imm_float(&b, 1.0f), NULL, 1);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *a = u;
         nir_def *bv = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         res[c] = nir_ffma(&b, t_clamped, nir_fadd(&b, bv, nir_fneg(&b, a)), a);
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_guard_mix(b.shader));
      nir_validate_shader(b.shader, "nan_t");

      EvalResult enan = evaluate_shader(b.shader, 0.25f, 0.5f, NAN);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_TRUE(std::isnan(enan.out[c]));
      EXPECT_EQ(enan.txl_execs, 2u);

      ralloc_free(b.shader);
   }
}

TEST(GuardMix, WeightedSumAndFlrpForms)
{
   for (int form = 0; form < 4; ++form) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "forms");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *omt = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, t));

      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, u),
                                      nir_imm_float(&b, 1.0f), NULL, 1);

      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *a = u;
         nir_def *bv = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         if (form == 0) {
            /* ffma(B, t, A * (1 - t)) */
            res[c] = nir_ffma(&b, bv, t, nir_fmul(&b, a, omt));
         } else if (form == 1) {
            /* ffma(B, t, ffma(-A, t, A)) */
            res[c] = nir_ffma(&b, bv, t, nir_ffma(&b, nir_fneg(&b, a), t, a));
         } else if (form == 2) {
            /* ffma(A, 1 - t, B * t) */
            res[c] = nir_ffma(&b, a, omt, nir_fmul(&b, bv, t));
         } else {
            /* flrp(A, B, t) */
            res[c] = nir_flrp(&b, a, bv, t);
         }
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      nir_divergence_analysis(b.shader);
      EXPECT_TRUE(agx_nir_opt_guard_mix(b.shader)) << "form=" << form;
      nir_validate_shader(b.shader, "forms");
      EXPECT_EQ(count_top_level_tex(b.shader), 0u) << "form=" << form;

      for (float tr : {0.0f, 0.4f, 1.0f}) {
         EvalResult e0 = evaluate_shader(orig, 0.2f, 0.8f, tr);
         EvalResult e1 = evaluate_shader(b.shader, 0.2f, 0.8f, tr);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_NEAR(e0.out[c], e1.out[c], 1e-6f) << "form=" << form;
      }

      ralloc_free(orig);
      ralloc_free(b.shader);
   }
}

TEST(GuardMix, UniformUnclampedGuardsSingleTex)
{
   nir_shader *s = build_rgss_shader(false, true);
   nir_divergence_analysis(s);
   EXPECT_TRUE(agx_nir_opt_guard_mix(s));
   nir_validate_shader(s, "uniform_t");
   EXPECT_EQ(count_ifs(s), 2u);
   EXPECT_EQ(count_top_level_tex(s), 0u);
   ralloc_free(s);
}

TEST(GuardMix, RejectsImplicitDerivativeTex)
{
   for (nir_texop op : {nir_texop_tex, nir_texop_txb}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "imp");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 2));

      nir_def *t0 = emit_tex_implicit(&b, op, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.5f), 0);
      nir_def *t1 = emit_tex_implicit(&b, op, nir_vec2(&b, v, u),
                                      nir_imm_float(&b, 0.5f), 1);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *bv = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, u)), u);
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_mix(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(GuardMix, RejectsExactAndPreserveFpMathCtrl)
{
   const unsigned ctrls[] = {
      nir_fp_exact,
      nir_fp_preserve_nan,
      nir_fp_preserve_inf,
      nir_fp_preserve_signed_zero,
   };

   for (unsigned ctrl : ctrls) {
      nir_shader *s = build_rgss_shader(true, false);
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_ffma)
                  alu->fp_math_ctrl = ctrl;
            }
         }
      }
      nir_divergence_analysis(s);
      EXPECT_FALSE(agx_nir_opt_guard_mix(s)) << "ctrl=" << ctrl;
      ralloc_free(s);
   }
}

TEST(GuardMix, RejectsUnclampedDivergentOrSharedOrCheap)
{
   /* Unclamped divergent t: must not guard. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "unclamped");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_channel(&b, in0, 2); /* divergent, unclamped */

      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, u),
                                      nir_imm_float(&b, 1.0f), NULL, 1);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *bv = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, u)), u);
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_mix(b.shader));
      ralloc_free(b.shader);
   }

   /* Escaping/shared texture use outside blend: must not guard. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "shared");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 2));

      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, u, v),
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, v, u),
                                      nir_imm_float(&b, 1.0f), NULL, 1);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *bv = nir_fadd(&b, nir_channel(&b, t0, c), nir_channel(&b, t1, c));
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, u)), u);
      }
      /* External use of both t0 and t1 prevents moving them. */
      nir_def *leak = nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0));
      res[0] = nir_fadd(&b, res[0], leak);
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_mix(b.shader));
      ralloc_free(b.shader);
   }

   /* Cheap 1-txl vs 1-txl divergent mix (no SFU/extra ALU): must not split. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "cheap_1v1");
      nir_def *in0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      nir_def *uv = nir_channels(&b, in0, 0x3);
      nir_def *t = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t0 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 0.0f), NULL, 0);
      nir_def *t1 = emit_tex_explicit(&b, nir_texop_txl, uv,
                                      nir_imm_float(&b, 1.0f), NULL, 1);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *a = nir_channel(&b, t0, c);
         nir_def *bv = nir_channel(&b, t1, c);
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, a)), a);
      }
      nir_store_output(&b, nir_vec(&b, res, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_mix(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(GuardMix, EndToEndCompileAllChips)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "rgss_fs");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in0 = nir_load_interpolated_input(
         &b, 4, 32, bary, nir_imm_int(&b, 0),
         .base = 0, .component = 0, .dest_type = nir_type_float32,
         .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });
      nir_def *u = nir_channel(&b, in0, 0);
      nir_def *v = nir_channel(&b, in0, 1);
      nir_def *sat = nir_fsat(&b, nir_channel(&b, in0, 2));
      nir_def *t = nir_fmul(
         &b, nir_ffma(&b, nir_imm_float(&b, -2.0f), sat, nir_imm_float(&b, 3.0f)),
         nir_fmul(&b, sat, sat));

      /* Slice B: SFU LOD + 4 explicit-LOD txl taps */
      nir_def *g0 = nir_fsqrt(&b, nir_fadd(&b, nir_fmul(&b, u, u),
                                           nir_imm_float(&b, 0.25f)));
      nir_def *g1 = nir_fsqrt(&b, nir_fadd(&b, nir_fmul(&b, v, v),
                                           nir_imm_float(&b, 0.25f)));
      nir_def *lod =
         nir_flog2(&b, nir_fadd(&b, nir_fsqrt(&b, nir_fmul(&b, g0, g1)),
                                nir_imm_float(&b, 1.0f)));
      nir_def *sum[4] = {};
      for (unsigned tap = 0; tap < 4; ++tap) {
         nir_def *du = nir_fadd(&b, u, nir_imm_float(&b, 0.01f * (tap + 1)));
         nir_def *dv = nir_fadd(&b, v, nir_imm_float(&b, -0.01f * (tap + 1)));
         nir_def *tex = emit_tex_explicit(&b, nir_texop_txl, nir_vec2(&b, du, dv),
                                          lod, NULL, 0);
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *ch = nir_channel(&b, tex, c);
            sum[c] = tap == 0 ? ch : nir_fadd(&b, sum[c], ch);
         }
      }

      /* Slice A: pixel-snap ALU + 1 txd */
      nir_def *su = nir_fmul(&b, u, nir_imm_float(&b, 16.0f));
      nir_def *sv = nir_fmul(&b, v, nir_imm_float(&b, 16.0f));
      nir_def *ru = nir_fadd(&b, nir_fround_even(&b, su), nir_imm_float(&b, -0.5f));
      nir_def *rv = nir_fadd(&b, nir_fround_even(&b, sv), nir_imm_float(&b, -0.5f));
      nir_def *fu = nir_fsat(&b, nir_fadd(&b, su, nir_fneg(&b, ru)));
      nir_def *fv = nir_fsat(&b, nir_fadd(&b, sv, nir_fneg(&b, rv)));
      nir_def *nu = nir_fmul(&b, nir_fadd(&b, ru, fu), nir_imm_float(&b, 0.0625f));
      nir_def *nv = nir_fmul(&b, nir_fadd(&b, rv, fv), nir_imm_float(&b, 0.0625f));
      nir_def *ddx = nir_vec2(&b, nir_imm_float(&b, 0.01f), nir_imm_float(&b, 0.0f));
      nir_def *ddy = nir_vec2(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.01f));
      nir_def *txd =
         emit_tex_explicit(&b, nir_texop_txd, nir_vec2(&b, nu, nv), ddx, ddy, 0);

      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *a = nir_channel(&b, txd, c);
         nir_def *diff =
            nir_ffma(&b, sum[c], nir_imm_float(&b, 0.25f), nir_fneg(&b, a));
         res[c] = nir_ffma(&b, t, diff, a);
      }

      agx_test_store_local_pixel_agx(&b, nir_vec(&b, res, 4),
                                     nir_imm_intN_t(&b, 0xff, 16),
                                     nir_undef(&b, 2, 16), 0, 4,
                                     PIPE_FORMAT_R32_UINT);

      agx_preprocess_nir(b.shader);
      agx_nir_lower_texture(b.shader);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.fs.nr_samples = 1;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << "chip=" << chip;
      ASSERT_NE(part.binary, nullptr) << "chip=" << chip;
      EXPECT_GT(part.info.binary_size, 0u) << "chip=" << chip;
      EXPECT_EQ(part.info.scratch_size, 0u) << "chip=" << chip;

      /* Verify the pass ran during compilation and guarded the textures. */
      EXPECT_GE(count_ifs(b.shader), 2u) << "chip=" << chip;
      EXPECT_EQ(count_top_level_tex(b.shader), 0u) << "chip=" << chip;

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(GuardMix, RespectsAliasStoreAndBarrierHazardsWhilePreservingSafeGuards)
{
   /* Test matrix with a uniform unclamped t so a single load_agx or txl arm is
    * profitable to guard when no hazard blocks sinking it to the blend:
    *  0: aliased RO load_agx (no RESTRICT) + intervening store_agx -> blocked
    *  1: restrict RO load_agx + intervening barrier -> blocked
    *  2: txl + intervening store_agx -> blocked
    *  3: txl + intervening bindless_image_store -> blocked
    *  4: restrict RO load_agx + intervening store_agx -> allowed (perf control)
    *  5: aliased RO load_agx (no RESTRICT) + intervening store_shared -> allowed
    *  6: aliased RO load_agx (no RESTRICT), no store -> allowed (perf control)
    *  7: txl + intervening store_shared -> allowed (perf control) */
   for (unsigned mode = 0; mode < 8; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guard_mix_hazards");
      b.shader->info.shared_size = 64;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *t = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *arm_b = NULL;
      if (mode == 2 || mode == 3 || mode == 7) {
         nir_def *uv = nir_vec2(&b, nir_u2f32(&b, tid), nir_imm_float(&b, 0.5f));
         arm_b = emit_tex_explicit(&b, nir_texop_txl, uv,
                                   nir_imm_float(&b, 0.0f), NULL, 0);
      } else {
         gl_access_qualifier acc =
            (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         if (mode == 1 || mode == 4)
            acc = (gl_access_qualifier)(acc | ACCESS_RESTRICT);
         nir_def *l0 = nir_load_agx(&b, 4, 32, base, tid, .access = acc,
                                    .format = PIPE_FORMAT_R32_UINT);
         nir_def *l1 =
            nir_load_agx(&b, 4, 32, base, nir_iadd_imm(&b, tid, 64),
                         .access = acc, .format = PIPE_FORMAT_R32_UINT);
         arm_b = nir_fadd(&b, l0, l1);
      }

      if (mode == 0 || mode == 2 || mode == 4) {
         nir_store_agx(&b, nir_imm_int(&b, 1), out_base, tid,
                       .format = PIPE_FORMAT_R32_UINT);
      } else if (mode == 1) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);
      } else if (mode == 3) {
         nir_bindless_image_store(
            &b, nir_imm_int(&b, 0),
            nir_vec4(&b, tid, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0)),
            nir_imm_int(&b, 0), nir_imm_vec4(&b, 0, 0, 0, 0),
            nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
            .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
            .src_type = nir_type_float32);
      } else if (mode == 5 || mode == 7) {
         nir_store_shared(&b, tid, nir_ishl_imm(&b, tid, 2), .align_mul = 4);
      }

      nir_def *a = nir_u2f32(&b, tid);
      nir_def *res[4];
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *bv = nir_channel(&b, arm_b, c);
         res[c] = nir_ffma(&b, t, nir_fadd(&b, bv, nir_fneg(&b, a)), a);
      }
      nir_store_agx(&b, nir_vec(&b, res, 4), out_base,
                    nir_iadd_imm(&b, tid, 16), .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      const bool expected = mode >= 4;
      EXPECT_EQ(agx_nir_opt_guard_mix(b.shader), expected);
      nir_validate_shader(b.shader, "after guard_mix_hazards");
      EXPECT_EQ(count_ifs(b.shader), expected ? 1u : 0u);
      ralloc_free(b.shader);
   }
}
