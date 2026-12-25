/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

static uint32_t
f2u(float f)
{
   uint32_t u;
   std::memcpy(&u, &f, sizeof(u));
   return u;
}

static float
u2f(uint32_t u)
{
   float f;
   std::memcpy(&f, &u, sizeof(f));
   return f;
}

static unsigned
count_top_level_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         n++;
   }
   return n;
}

static unsigned
count_all_ifs(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_all_ifs(&nif->then_list) + count_all_ifs(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_all_ifs(&loop->body) + count_all_ifs(&loop->continue_list);
      }
   }
   return n;
}

struct EvalInputs {
   float a0, x0;
   float a1, x1;
   uint32_t extra_flag;
   float base[3];
   float color[3];
};

struct EvalResult {
   float out[3] = {};
   unsigned alu_executed = 0;
};

struct Evaluator {
   EvalInputs in;
   std::map<const nir_def *, std::vector<uint32_t>> vals;
   const nir_block *prev_block = nullptr;
   EvalResult res;

   uint32_t get(const nir_src &src, unsigned comp = 0) const
   {
      return vals.at(src.ssa)[comp];
   }

   float get_f(const nir_alu_src &src, unsigned comp = 0) const
   {
      return u2f(vals.at(src.src.ssa)[src.swizzle[comp]]);
   }

   uint32_t get_u(const nir_alu_src &src, unsigned comp = 0) const
   {
      return vals.at(src.src.ssa)[src.swizzle[comp]];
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
      std::vector<std::pair<const nir_def *, std::vector<uint32_t>>> phi_vals;
      nir_foreach_phi(phi, block) {
         nir_phi_src *ps =
            nir_phi_get_src_from_block(phi, const_cast<nir_block *>(prev_block));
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
            for (unsigned c = 0; c < lc->def.num_components; ++c) {
               if (lc->def.bit_size == 1)
                  v[c] = lc->value[c].b ? 1u : 0u;
               else
                  v[c] = lc->value[c].u32;
            }
            vals[&lc->def] = std::move(v);
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               unsigned base = nir_intrinsic_base(intr);
               uint32_t val = 0;
               switch (base) {
               case 0: val = f2u(in.a0); break;
               case 2: val = f2u(in.x0); break;
               case 4: val = f2u(in.a1); break;
               case 6: val = f2u(in.x1); break;
               case 8: val = in.extra_flag; break;
               case 10: val = f2u(in.base[0]); break;
               case 12: val = f2u(in.base[1]); break;
               case 14: val = f2u(in.base[2]); break;
               case 16: val = f2u(in.color[0]); break;
               case 18: val = f2u(in.color[1]); break;
               case 20: val = f2u(in.color[2]); break;
               default: ADD_FAILURE() << "unexpected base " << base; break;
               }
               vals[&intr->def] = {val};
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               for (unsigned c = 0; c < 3; ++c)
                  res.out[c] = u2f(get(intr->src[0], c));
            } else {
               ADD_FAILURE() << "unexpected intrinsic "
                             << nir_intrinsic_infos[intr->intrinsic].name;
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            res.alu_executed++;
            unsigned nc = alu->def.num_components;
            std::vector<uint32_t> out(nc, 0);
            for (unsigned c = 0; c < nc; ++c) {
               switch (alu->op) {
               case nir_op_mov:
                  out[c] = get_u(alu->src[0], c);
                  break;
               case nir_op_vec4:
                  out[c] = get_u(alu->src[c], 0);
                  break;
               case nir_op_fadd:
                  out[c] = f2u(get_f(alu->src[0], c) + get_f(alu->src[1], c));
                  break;
               case nir_op_fsub:
                  out[c] = f2u(get_f(alu->src[0], c) - get_f(alu->src[1], c));
                  break;
               case nir_op_fmul:
                  out[c] = f2u(get_f(alu->src[0], c) * get_f(alu->src[1], c));
                  break;
               case nir_op_ffma:
                  out[c] = f2u(std::fmaf(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c),
                                         get_f(alu->src[2], c)));
                  break;
               case nir_op_fneg:
                  out[c] = f2u(-get_f(alu->src[0], c));
                  break;
               case nir_op_fsat: {
                  float x = get_f(alu->src[0], c);
                  out[c] = f2u(x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x));
                  break;
               }
               case nir_op_fmax:
                  out[c] = f2u(std::fmax(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c)));
                  break;
               case nir_op_fmin:
                  out[c] = f2u(std::fmin(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c)));
                  break;
               case nir_op_fge:
                  out[c] = (get_f(alu->src[0], c) >= get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_flt:
                  out[c] = (get_f(alu->src[0], c) < get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_ine:
                  out[c] = (get_u(alu->src[0], c) != get_u(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_ior:
                  out[c] = (get_u(alu->src[0], c) | get_u(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_inot:
                  out[c] = get_u(alu->src[0], c) ? 0u : 1u;
                  break;
               case nir_op_bcsel:
                  out[c] = get_u(alu->src[0], c) ? get_u(alu->src[1], c)
                                                 : get_u(alu->src[2], c);
                  break;
               default:
                  ADD_FAILURE() << "unexpected alu op "
                                << nir_op_infos[alu->op].name;
                  break;
               }
            }
            vals[&alu->def] = std::move(out);
            break;
         }
         default:
            ADD_FAILURE() << "unexpected instr type";
            break;
         }
      }
      prev_block = block;
   }
};

static EvalResult
eval_shader(nir_shader *s, const EvalInputs &in)
{
   Evaluator ev;
   ev.in = in;
   ev.eval_list(&nir_shader_get_entrypoint(s)->body);
   return ev.res;
}

static nir_shader *
build_threshold_blend_shader(unsigned blend_fp_ctrl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guard_zero_blend");

   nir_def *a0 = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x0 = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *a1 = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *x1 = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *extra_u = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *extra = nir_ine_imm(&b, extra_u, 0);

   nir_def *base[3] = {
      agx_test_load_preamble(&b, 1, 32, 10),
      agx_test_load_preamble(&b, 1, 32, 12),
      agx_test_load_preamble(&b, 1, 32, 14),
   };
   nir_def *color[3] = {
      agx_test_load_preamble(&b, 1, 32, 16),
      agx_test_load_preamble(&b, 1, 32, 18),
      agx_test_load_preamble(&b, 1, 32, 20),
   };

   /* Threshold factors: 0.0 when a0 >= x0 and a1 >= x1. */
   nir_def *t0 = nir_bcsel(&b, nir_fge(&b, a0, x0), nir_imm_float(&b, 0.0f),
                           nir_fsat(&b, nir_fmul_imm(&b, nir_fsub(&b, x0, a0), 0.25f)));
   nir_def *t1 = nir_bcsel(&b, nir_fge(&b, a1, x1), nir_imm_float(&b, 0.0f),
                           nir_fsat(&b, nir_fmul_imm(&b, nir_fsub(&b, x1, a1), 0.5f)));

   nir_def *t = nir_fmax(&b, t0, t1);
   /* Smoothstep + weighted distance factor chain so slice exceeds min_alu. */
   nir_def *u = nir_fsat(&b, nir_ffma(&b, t0, nir_imm_float(&b, 1.5f),
                                      nir_imm_float(&b, -0.25f)));
   nir_def *u2 = nir_fmul(&b, u, u);
   nir_def *sm = nir_fmul(&b, u2, nir_ffma(&b, u, nir_imm_float(&b, -2.0f),
                                           nir_imm_float(&b, 3.0f)));
   nir_def *w = nir_fsat(&b, nir_ffma(&b, t1, nir_imm_float(&b, 1.25f),
                                      nir_imm_float(&b, -0.1f)));
   nir_def *w2 = nir_fmul(&b, w, w);
   nir_def *sm2 = nir_fmul(&b, w2, nir_ffma(&b, w, nir_imm_float(&b, -2.0f),
                                            nir_imm_float(&b, 3.0f)));
   nir_def *s = nir_fmax(&b, sm, sm2);

   nir_def *cond = nir_ior(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), s), extra);

   nir_def *then_out[3];
   nir_def *else_out[3];
   nir_push_if(&b, cond);
   for (unsigned c = 0; c < 3; ++c) {
      then_out[c] =
         nir_ffma(&b, s, nir_fsub(&b, color[c], base[c]),
                  nir_fadd_imm(&b, base[c], 0.125f));
   }
   nir_push_else(&b, NULL);
   b.fp_math_ctrl = blend_fp_ctrl;
   for (unsigned c = 0; c < 3; ++c) {
      else_out[c] =
         nir_ffma(&b, t, nir_fadd(&b, color[c], nir_fneg(&b, base[c])), base[c]);
   }
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_pop_if(&b, NULL);

   nir_def *res[3];
   for (unsigned c = 0; c < 3; ++c)
      res[c] = nir_if_phi(&b, then_out[c], else_out[c]);

   agx_test_store_output(&b, nir_vec4(&b, res[0], res[1], res[2], nir_imm_float(&b, 1.0f)),
                         nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   nir_validate_shader(b.shader, "initial guard_zero_blend");
   return b.shader;
}

class GuardZeroBlend : public testing::Test {
 protected:
   GuardZeroBlend() { glsl_type_singleton_init_or_ref(); }
   ~GuardZeroBlend() { glsl_type_singleton_decref(); }
};

TEST_F(GuardZeroBlend, GuardsMultiStageClampedBlendTailAndMatchesBitwise)
{
   nir_shader *ref = build_threshold_blend_shader(nir_fp_fast_math);
   nir_shader *opt = nir_shader_clone(NULL, ref);

   ASSERT_EQ(count_all_ifs(&nir_shader_get_entrypoint(opt)->body), 1u);
   ASSERT_TRUE(agx_nir_opt_guard_zero_blend(opt));
   nir_validate_shader(opt, "after guard_zero_blend");
   EXPECT_EQ(count_top_level_ifs(opt), 1u);
   EXPECT_EQ(count_all_ifs(&nir_shader_get_entrypoint(opt)->body), 2u);

   const float kNaN = std::nanf("");
   const EvalInputs cases[] = {
      /* Zero-effect region: a0 >= x0 && a1 >= x1 && !extra -> bypasses slice */
      {10.0f, 5.0f, 8.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      /* Exact threshold boundary: a0 == x0 && a1 == x1 */
      {5.0f, 5.0f, 4.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      /* Active blend tail (t > 0, s == 0 -> inner else arm) */
      {4.5f, 5.0f, 4.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      /* Active effect arm (s > 0 -> inner then arm) */
      {1.0f, 5.0f, 1.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      /* Extra condition forces inner then arm even inside zero region */
      {10.0f, 5.0f, 8.0f, 4.0f, 1u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      /* NaN inputs: fge(NaN, x) is false, so outer guard runs original code */
      {kNaN, 5.0f, 8.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      {10.0f, kNaN, 8.0f, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
      {10.0f, 5.0f, kNaN, 4.0f, 0u, {0.2f, 0.4f, 0.6f}, {0.9f, 0.8f, 0.7f}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      SCOPED_TRACE(i);
      EvalResult r_ref = eval_shader(ref, cases[i]);
      EvalResult r_opt = eval_shader(opt, cases[i]);
      for (unsigned c = 0; c < 3; ++c) {
         if (std::isnan(r_ref.out[c]))
            EXPECT_TRUE(std::isnan(r_opt.out[c])) << "chan " << c;
         else
            EXPECT_EQ(f2u(r_opt.out[c]), f2u(r_ref.out[c])) << "chan " << c;
      }
      /* Zero-effect cases must skip the factor/smoothstep/blend ALU work. */
      if (i <= 1) {
         EXPECT_LT(r_opt.alu_executed + 10u, r_ref.alu_executed);
      }
   }

   ralloc_free(opt);
   ralloc_free(ref);
}

TEST_F(GuardZeroBlend, ExactOrPreserveMathBlocksGuard)
{
   for (unsigned ctrl :
        {(unsigned)nir_fp_exact, (unsigned)nir_fp_preserve_sz_inf_nan}) {
      SCOPED_TRACE(ctrl);
      nir_shader *s = build_threshold_blend_shader(ctrl);
      EXPECT_FALSE(agx_nir_opt_guard_zero_blend(s));
      EXPECT_EQ(count_all_ifs(&nir_shader_get_entrypoint(s)->body), 1u);
      ralloc_free(s);
   }
}

TEST_F(GuardZeroBlend, NonProfitableTinySliceSkipped)
{
   /* 1 threshold atom + 1 scalar flrp has total_cost.alu < 4*1 + 8 = 12. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "tiny_slice");
   nir_def *a0 = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x0 = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *base = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *color = agx_test_load_preamble(&b, 1, 32, 6);

   nir_def *t = nir_bcsel(&b, nir_fge(&b, a0, x0), nir_imm_float(&b, 0.0f), a0);
   nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0f), t);

   nir_push_if(&b, cond);
   nir_def *then_v = nir_fadd_imm(&b, color, 0.125f);
   nir_push_else(&b, NULL);
   nir_def *else_v = nir_flrp(&b, base, color, t);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, then_v, else_v);
   agx_test_store_output(&b, nir_vec4(&b, res, res, res, res),
                         nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);
   nir_validate_shader(b.shader, "tiny_slice");

   EXPECT_FALSE(agx_nir_opt_guard_zero_blend(b.shader));
   EXPECT_EQ(count_all_ifs(&nir_shader_get_entrypoint(b.shader)->body), 1u);
   ralloc_free(b.shader);
}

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

/* Verify Pillar 3a algebraic fold `(a + c) - (b + c) -> a - b` (finite #c,
 * fast-math, at least one add single-use). */
TEST_F(GuardZeroBlend, AlgebraicFoldsSharedFiniteOffset)
{
   for (bool reuse_left : {false, true}) {
      SCOPED_TRACE(reuse_left ? "right_single_use" : "left_single_use");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ffma_offset_cancel");
      nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *c = nir_imm_float(&b, 0.5f);

      nir_def *lhs = nir_fadd(&b, a, c);
      nir_def *rhs = nir_fadd(&b, x, c);
      nir_def *diff = nir_fadd(&b, lhs, nir_fneg(&b, rhs));
      nir_def *extra = reuse_left ? lhs : rhs;
      agx_test_store_output(&b, nir_vec4(&b, diff, extra, diff, diff),
                            nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);

      nir_validate_shader(b.shader, "before offset cancel");
      EXPECT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
      nir_validate_shader(b.shader, "after offset cancel");
      NIR_PASS(_, b.shader, nir_opt_dce);
      /* One add remains for `extra`, plus the folded `a + (-x)` add. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), 2u);
      ralloc_free(b.shader);
   }
}

TEST_F(GuardZeroBlend, AlgebraicOffsetCancelRespectsSafetyGuards)
{
   struct Case {
      const char *name;
      float c_val;
      unsigned fp_ctrl;
      bool both_multi_use;
   };
   const Case cases[] = {
      {"exact", 0.5f, nir_fp_exact, false},
      {"preserve_sz_inf_nan", 0.5f, nir_fp_preserve_sz_inf_nan, false},
      {"pos_inf", INFINITY, nir_fp_fast_math, false},
      {"nan", std::nanf(""), nir_fp_fast_math, false},
      {"both_multi_use", 0.5f, nir_fp_fast_math, true},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", tc.name);
      nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *c = nir_imm_float(&b, tc.c_val);

      b.fp_math_ctrl = tc.fp_ctrl;
      nir_def *lhs = nir_fadd(&b, a, c);
      nir_def *rhs = nir_fadd(&b, x, c);
      nir_def *diff = nir_fadd(&b, lhs, nir_fneg(&b, rhs));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *out = tc.both_multi_use
                        ? nir_vec4(&b, diff, lhs, rhs, diff)
                        : nir_vec4(&b, diff, diff, diff, diff);
      agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);

      EXPECT_FALSE(agx_nir_fuse_algebraic_late(b.shader));
      ralloc_free(b.shader);
   }
}

enum class MemBarrierKind {
   None,
   ImageStore,
   StoreSsbo,
   StoreGlobal,
   SsboAtomicPinned,
   Barrier,
   InvocationInterlock,
   DemoteIf,
   Call,
   StoreOutput,
};

static nir_tex_instr *
emit_explicit_txf(nir_builder *b, nir_def *coord)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static nir_tex_instr *
emit_explicit_txl(nir_builder *b, nir_def *uv, nir_def *lod)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static nir_instr *
emit_mem_barrier(nir_builder *b, MemBarrierKind kind, nir_def *cond,
                 nir_def **pinned_out)
{
   switch (kind) {
   case MemBarrierKind::None:
      return nullptr;
   case MemBarrierKind::ImageStore: {
      nir_intrinsic_instr *st = nir_image_store(
         b, nir_imm_int(b, 0), nir_imm_ivec4(b, 0, 0, 0, 0),
         nir_imm_int(b, 0), nir_imm_vec4(b, 1.0f, 0.0f, 0.0f, 1.0f),
         nir_imm_int(b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      return &st->instr;
   }
   case MemBarrierKind::StoreSsbo: {
      nir_intrinsic_instr *st =
         nir_store_ssbo(b, nir_imm_float(b, 1.0f), nir_imm_int(b, 0),
                        nir_imm_int(b, 0), .write_mask = 0x1, .align_mul = 4);
      return &st->instr;
   }
   case MemBarrierKind::StoreGlobal: {
      nir_intrinsic_instr *st = nir_store_global(
         b, nir_imm_float(b, 1.0f), nir_imm_int64(b, 0x1000), .align_mul = 4);
      return &st->instr;
   }
   case MemBarrierKind::SsboAtomicPinned: {
      nir_def *atom =
         nir_ssbo_atomic(b, 32, nir_imm_int(b, 0), nir_imm_int(b, 0),
                         nir_imm_int(b, 1), .atomic_op = nir_atomic_op_iadd);
      if (pinned_out)
         *pinned_out = atom;
      return nir_def_instr(atom);
   }
   case MemBarrierKind::Barrier: {
      nir_intrinsic_instr *bar =
         nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo | nir_var_image);
      return &bar->instr;
   }
   case MemBarrierKind::InvocationInterlock:
      return &nir_begin_invocation_interlock(b)->instr;
   case MemBarrierKind::DemoteIf:
      return &nir_demote_if(b, cond)->instr;
   case MemBarrierKind::Call: {
      nir_function *callee = nir_function_create(b->shader, "mem_helper");
      nir_call_instr *call = nir_call_instr_create(b->shader, callee);
      nir_builder_instr_insert(b, &call->instr);
      return &call->instr;
   }
   case MemBarrierKind::StoreOutput: {
      nir_intrinsic_instr *st =
         nir_store_output(b, nir_imm_vec4(b, 0.0f, 0.0f, 0.0f, 1.0f),
                          nir_imm_int(b, 0), .base = 1, .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA1});
      return &st->instr;
   }
   }
   return nullptr;
}

static bool
instr_in_cf_list(const nir_instr *needle, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr == needle)
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (instr_in_cf_list(needle, &nif->then_list) ||
             instr_in_cf_list(needle, &nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (instr_in_cf_list(needle, &loop->body) ||
             instr_in_cf_list(needle, &loop->continue_list))
            return true;
      }
   }
   return false;
}

static nir_if *
first_top_level_if(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return nullptr;
}

struct TexBarrierShader {
   nir_shader *shader = nullptr;
   nir_instr *txf = nullptr;
   nir_instr *txl = nullptr;
   nir_instr *ubo = nullptr;
   nir_instr *barrier = nullptr;
};

static TexBarrierShader
build_tex_load_barrier_shader(MemBarrierKind kind, bool barrier_after_reads,
                              bool profitable_alu)
{
   mesa_shader_stage stage = (kind == MemBarrierKind::Barrier)
                                ? MESA_SHADER_COMPUTE
                                : MESA_SHADER_FRAGMENT;
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "guard_zero_blend_war");

   nir_def *a0 = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *x0 = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *a1 = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *x1 = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *extra_u = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *extra = nir_ine_imm(&b, extra_u, 0);
   nir_def *base[3] = {
      agx_test_load_preamble(&b, 1, 32, 10),
      agx_test_load_preamble(&b, 1, 32, 12),
      agx_test_load_preamble(&b, 1, 32, 14),
   };

   TexBarrierShader res;
   nir_def *pinned_atom = nullptr;

   if (!barrier_after_reads)
      res.barrier = emit_mem_barrier(&b, kind, extra, &pinned_atom);

   nir_tex_instr *txf =
      emit_explicit_txf(&b, nir_imm_ivec2(&b, 1, 2));
   nir_tex_instr *txl =
      emit_explicit_txl(&b, nir_imm_vec2(&b, 0.25f, 0.75f),
                        nir_imm_float(&b, 0.0f));
   nir_def *ubo = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, 16), .align_mul = 4,
                               .range = ~0u);
   res.txf = &txf->instr;
   res.txl = &txl->instr;
   res.ubo = nir_def_instr(ubo);

   if (barrier_after_reads)
      res.barrier = emit_mem_barrier(&b, kind, extra, &pinned_atom);

   if (pinned_atom)
      base[0] = pinned_atom;

   nir_def *color[3] = {
      nir_channel(&b, &txf->def, 0),
      nir_channel(&b, &txl->def, 0),
      ubo,
   };

   nir_def *t = nullptr;
   nir_def *s = nullptr;
   if (profitable_alu) {
      nir_def *t0 = nir_bcsel(&b, nir_fge(&b, a0, x0), nir_imm_float(&b, 0.0f),
                              nir_fsat(&b, nir_fmul_imm(&b, nir_fsub(&b, x0, a0), 0.25f)));
      nir_def *t1 = nir_bcsel(&b, nir_fge(&b, a1, x1), nir_imm_float(&b, 0.0f),
                              nir_fsat(&b, nir_fmul_imm(&b, nir_fsub(&b, x1, a1), 0.5f)));
      t = nir_fmax(&b, t0, t1);
      nir_def *u = nir_fsat(&b, nir_ffma(&b, t0, nir_imm_float(&b, 1.5f),
                                         nir_imm_float(&b, -0.25f)));
      nir_def *u2 = nir_fmul(&b, u, u);
      nir_def *sm = nir_fmul(&b, u2, nir_ffma(&b, u, nir_imm_float(&b, -2.0f),
                                              nir_imm_float(&b, 3.0f)));
      nir_def *w = nir_fsat(&b, nir_ffma(&b, t1, nir_imm_float(&b, 1.25f),
                                         nir_imm_float(&b, -0.1f)));
      nir_def *w2 = nir_fmul(&b, w, w);
      nir_def *sm2 = nir_fmul(&b, w2, nir_ffma(&b, w, nir_imm_float(&b, -2.0f),
                                               nir_imm_float(&b, 3.0f)));
      s = nir_fmax(&b, sm, sm2);
   } else {
      t = nir_bcsel(&b, nir_fge(&b, a0, x0), nir_imm_float(&b, 0.0f), a0);
      s = t;
   }

   nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0f), s);
   unsigned chans = profitable_alu ? 3 : 1;
   nir_def *then_out[3] = {};
   nir_def *else_out[3] = {};

   nir_push_if(&b, cond);
   for (unsigned c = 0; c < chans; ++c) {
      then_out[c] =
         nir_ffma(&b, s, nir_fsub(&b, color[c], base[c]),
                  nir_fadd_imm(&b, base[c], 0.125f));
   }
   nir_push_else(&b, NULL);
   for (unsigned c = 0; c < chans; ++c) {
      else_out[c] =
         nir_ffma(&b, t, nir_fadd(&b, color[c], nir_fneg(&b, base[c])), base[c]);
   }
   nir_pop_if(&b, NULL);

   nir_def *out[4] = {};
   for (unsigned c = 0; c < chans; ++c)
      out[c] = nir_if_phi(&b, then_out[c], else_out[c]);
   for (unsigned c = chans; c < 3; ++c)
      out[c] = nir_imm_float(&b, 0.0f);
   out[3] = nir_imm_float(&b, 1.0f);

   if (stage == MESA_SHADER_COMPUTE) {
      nir_store_global(&b, nir_vec4(&b, out[0], out[1], out[2], out[3]),
                       nir_imm_int64(&b, 0x2000), .align_mul = 16);
   } else {
      agx_test_store_output(&b, nir_vec4(&b, out[0], out[1], out[2], out[3]),
                            nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
   }

   nir_validate_shader(b.shader, "initial tex/load barrier test");
   res.shader = b.shader;
   return res;
}

TEST_F(GuardZeroBlend, DoesNotSinkTexOrLoadAcrossMemBarrier)
{
   const struct {
      const char *name;
      MemBarrierKind kind;
   } cases[] = {
      {"image_store", MemBarrierKind::ImageStore},
      {"store_ssbo", MemBarrierKind::StoreSsbo},
      {"store_global", MemBarrierKind::StoreGlobal},
      {"ssbo_atomic_pinned", MemBarrierKind::SsboAtomicPinned},
      {"barrier", MemBarrierKind::Barrier},
      {"invocation_interlock", MemBarrierKind::InvocationInterlock},
      {"demote_if", MemBarrierKind::DemoteIf},
      {"call", MemBarrierKind::Call},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      TexBarrierShader s =
         build_tex_load_barrier_shader(tc.kind, true /* barrier_after_reads */,
                                       true /* profitable_alu */);

      /* Pure ALU slice still exceeds min_alu so the guard wraps the blend tail,
       * while texture fetches and memory loads stay strictly before the barrier. */
      ASSERT_TRUE(agx_nir_opt_guard_zero_blend(s.shader));
      nir_validate_shader(s.shader, "after guard_zero_blend with mem barrier");

      nir_function_impl *impl = nir_shader_get_entrypoint(s.shader);
      ASSERT_EQ(count_all_ifs(&impl->body), 2u);
      nir_if *outer_if = first_top_level_if(s.shader);
      ASSERT_NE(outer_if, nullptr);

      nir_block *entry_block = nir_start_block(impl);
      EXPECT_EQ(s.txf->block, entry_block);
      EXPECT_EQ(s.txl->block, entry_block);
      EXPECT_EQ(s.ubo->block, entry_block);
      EXPECT_EQ(s.barrier->block, entry_block);

      EXPECT_FALSE(instr_in_cf_list(s.txf, &outer_if->then_list));
      EXPECT_FALSE(instr_in_cf_list(s.txl, &outer_if->then_list));
      EXPECT_FALSE(instr_in_cf_list(s.ubo, &outer_if->then_list));

      nir_index_instrs(impl);
      EXPECT_LT(s.txf->index, s.barrier->index);
      EXPECT_LT(s.txl->index, s.barrier->index);
      EXPECT_LT(s.ubo->index, s.barrier->index);

      ralloc_free(s.shader);
   }
}

TEST_F(GuardZeroBlend, MemBarrierBlocksUnprofitableTexOnlyGuard)
{
   /* Without an intervening barrier, sinking the txf pays for the guard even
    * with a tiny ALU slice. */
   {
      TexBarrierShader s =
         build_tex_load_barrier_shader(MemBarrierKind::None, true,
                                       false /* profitable_alu */);
      ASSERT_TRUE(agx_nir_opt_guard_zero_blend(s.shader));
      nir_validate_shader(s.shader, "after guard_zero_blend tex-only no barrier");
      nir_if *outer_if = first_top_level_if(s.shader);
      ASSERT_NE(outer_if, nullptr);
      EXPECT_EQ(count_all_ifs(&nir_shader_get_entrypoint(s.shader)->body), 2u);
      EXPECT_TRUE(instr_in_cf_list(s.txf, &outer_if->then_list));
      ralloc_free(s.shader);
   }

   /* With an intervening store or barrier, txf cannot sink so the guard is
    * unprofitable and must not be emitted. */
   for (MemBarrierKind kind : {MemBarrierKind::ImageStore,
                               MemBarrierKind::StoreSsbo,
                               MemBarrierKind::Barrier}) {
      SCOPED_TRACE(static_cast<int>(kind));
      TexBarrierShader s =
         build_tex_load_barrier_shader(kind, true /* barrier_after_reads */,
                                       false /* profitable_alu */);
      EXPECT_FALSE(agx_nir_opt_guard_zero_blend(s.shader));
      EXPECT_EQ(count_all_ifs(&nir_shader_get_entrypoint(s.shader)->body), 1u);
      nir_function_impl *impl = nir_shader_get_entrypoint(s.shader);
      nir_index_instrs(impl);
      EXPECT_EQ(s.txf->block, nir_start_block(impl));
      EXPECT_LT(s.txf->index, s.barrier->index);
      ralloc_free(s.shader);
   }
}

TEST_F(GuardZeroBlend, SinksTexAndLoadWhenNoBarrierIntervenes)
{
   const struct {
      const char *name;
      MemBarrierKind kind;
      bool barrier_after_reads;
   } cases[] = {
      {"no_barrier", MemBarrierKind::None, true},
      {"store_ssbo_before_reads", MemBarrierKind::StoreSsbo, false},
      {"non_aliasing_store_output_after_reads", MemBarrierKind::StoreOutput, true},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      TexBarrierShader s =
         build_tex_load_barrier_shader(tc.kind, tc.barrier_after_reads,
                                       true /* profitable_alu */);

      ASSERT_TRUE(agx_nir_opt_guard_zero_blend(s.shader));
      nir_validate_shader(s.shader, "after guard_zero_blend without intervening barrier");

      nir_function_impl *impl = nir_shader_get_entrypoint(s.shader);
      ASSERT_EQ(count_all_ifs(&impl->body), 2u);
      nir_if *outer_if = first_top_level_if(s.shader);
      ASSERT_NE(outer_if, nullptr);

      EXPECT_TRUE(instr_in_cf_list(s.txf, &outer_if->then_list));
      EXPECT_TRUE(instr_in_cf_list(s.txl, &outer_if->then_list));
      EXPECT_TRUE(instr_in_cf_list(s.ubo, &outer_if->then_list));
      if (s.barrier) {
         EXPECT_EQ(s.barrier->block, nir_start_block(impl));
      }

      ralloc_free(s.shader);
   }
}

} /* namespace */
