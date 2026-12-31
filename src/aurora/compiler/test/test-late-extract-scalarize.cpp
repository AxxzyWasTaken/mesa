/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for late post-scalarization NIR passes and vector
 * extraction in agx_extract_nir_src() / agx_emit_extract() /
 * agx_emit_load_const() across AGX3B (G16G), AGX3C (G17S/G17G),
 * AGX3D (G18G), and AGX2 (G14G).
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/lib/agx_chip.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
}

namespace {

struct target {
   enum agx_chip chip;
   const char *name;
};

static const target all_targets[] = {
   {AGX_CHIP_G17S, "G17S"},
   {AGX_CHIP_G17G, "G17G"},
   {AGX_CHIP_G16G, "G16G"},
   {AGX_CHIP_G18G, "G18G"},
   {AGX_CHIP_G14G, "G14G"},
};

static const target agx3_targets[] = {
   {AGX_CHIP_G17S, "G17S"},
   {AGX_CHIP_G17G, "G17G"},
   {AGX_CHIP_G16G, "G16G"},
   {AGX_CHIP_G18G, "G18G"},
};

class AgxLateExtractScalarize : public testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static bool
compile_shader(nir_shader *nir, enum agx_chip chip, bool postopt = false,
               bool no_preamble = true)
{
   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = no_preamble;
   key.reserved_preamble = 32;

   nir->info.io_lowered = true;

   struct agx_shader_part part = {};
   bool ok = postopt ? agx_compile_shader_nir_postopt(nir, &key, &part)
                     : agx_compile_shader_nir(nir, &key, &part);
   bool valid = ok && part.binary != NULL && part.info.main_size > 0;
   free(part.binary);
   return valid;
}

static unsigned
count_vector_load_consts(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const &&
                nir_instr_as_load_const(instr)->def.num_components > 1)
               n++;
         }
      }
   }
   return n;
}

/* Emit an all-constant u8vec4 store_agx plus a constant u32vec4 scratch store
 * so live constant vectors survive early optimization. When a late pass runs
 * nir_opt_constant_folding without nir_lower_load_const_to_scalar, those vec4s
 * fold back into vector nir_load_const_instr defs whose channels are later
 * extracted via agx_extract_nir_src() -> agx_emit_extract(). */
static void
emit_const_vec4_consumers(nir_builder *b, nir_def *out_base, nir_def *idx)
{
   nir_def *c8[4] = {
      nir_imm_intN_t(b, 0x11, 8),
      nir_imm_intN_t(b, 0x22, 8),
      nir_imm_intN_t(b, 0x33, 8),
      nir_imm_intN_t(b, 0x44, 8),
   };
   nir_def *v8 = nir_vec(b, c8, 4);
   nir_store_agx(b, v8, out_base, idx, .access = (gl_access_qualifier)0,
                 .base = 0, .format = PIPE_FORMAT_R8_UINT, .sign_extend = 0);

   nir_def *c32[4] = {
      nir_imm_int(b, 0x10203040u),
      nir_imm_int(b, 0x50607080u),
      nir_imm_int(b, 0x90a0b0c0u),
      nir_imm_int(b, 0xd0e0f001u),
   };
   nir_def *v32 = nir_vec(b, c32, 4);
   nir_store_agx(b, v32, out_base, nir_iadd_imm(b, idx, 32),
                 .access = (gl_access_qualifier)0, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
}

/* Builds a compute shader with a vec4 phi in a simple diamond alongside a
 * nested diamond that triggers agx_nir_opt_sink_phi_bcsel() ->
 * nir_opt_peephole_select(). When compiled via agx_compile_shader_nir_postopt(),
 * nir_opt_peephole_select() collapses the vec4 phi into a vec4 nir_op_bcsel
 * whose channels are extracted (including through the byte-unpack
 * nir_scalar_chase_* path in agx_emit_alu()). */
static nir_shader *
build_late_sink_phi_peephole_select_vec_bcsel_compute(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late_peephole_vec_bcsel_cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *buf_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *a = nir_load_agx(&b, 4, 32, buf_base, tid,
                             .access = (gl_access_qualifier)0, .base = 2,
                             .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *bvec = nir_load_agx(&b, 4, 32, buf_base, nir_iadd_imm(&b, tid, 4),
                                .access = (gl_access_qualifier)0, .base = 2,
                                .format = PIPE_FORMAT_R32_UINT,
                                .sign_extend = 0);

   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_push_if(&b, cond);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   /* Vector phi that late nir_opt_peephole_select() collapses into vec4 bcsel. */
   nir_def *sel_vec = nir_if_phi(&b, a, bvec);

   nir_def *x = nir_channel(&b, sel_vec, 0);
   nir_def *y = nir_channel(&b, sel_vec, 1);
   nir_def *z = nir_channel(&b, sel_vec, 2);
   nir_def *w = nir_channel(&b, sel_vec, 3);
   nir_def *byte_f = nir_u2f32(&b, nir_iand_imm(&b, x, 0xff));
   nir_def *byte_hi =
      nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, y, 8), 0xff));
   nir_def *acc = nir_fadd(&b, byte_f, byte_hi);
   nir_def *isum = nir_iadd(&b, nir_iadd(&b, x, y), nir_iadd(&b, z, w));

   /* Nested diamond matching agx_nir_opt_sink_phi_bcsel() so that
    * agx_compile_backend_once() invokes nir_opt_peephole_select(). */
   nir_def *xf = nir_u2f32(&b, tid);
   nir_def *yf = nir_fadd(&b, acc, nir_imm_float(&b, 1.0f));
   nir_def *center = nir_fadd(&b, xf, yf);
   nir_def *in0 = nir_fadd(&b, xf, nir_imm_float(&b, 2.0f));
   nir_def *in1 = nir_fadd(&b, yf, nir_imm_float(&b, 3.0f));
   nir_def *in2 = nir_fmul(&b, xf, nir_imm_float(&b, 4.0f));
   nir_def *outer_c = nir_flt(&b, nir_imm_float(&b, 0.5f), xf);
   nir_def *inner_c = nir_flt(&b, nir_imm_float(&b, 0.5f), yf);

   nir_def *o0, *o1, *o2;
   nir_push_if(&b, outer_c);
   {
      nir_def *t0, *t1, *t2, *e0, *e1, *e2;
      nir_push_if(&b, inner_c);
      {
         nir_def *c1 = nir_flt(&b, xf, yf);
         t0 = nir_bcsel(&b, c1, center, in0);
         t1 = nir_bcsel(&b, c1, center, in1);
         t2 = nir_bcsel(&b, c1, center, in2);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *c2 = nir_fge(&b, xf, nir_imm_float(&b, 2.0f));
         e0 = nir_bcsel(&b, c2, in0, center);
         e1 = nir_bcsel(&b, c2, in1, center);
         e2 = nir_bcsel(&b, c2, in2, center);
      }
      nir_pop_if(&b, NULL);
      o0 = nir_if_phi(&b, t0, e0);
      o1 = nir_if_phi(&b, t1, e1);
      o2 = nir_if_phi(&b, t2, e2);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_def *m0 = nir_if_phi(&b, o0, in0);
   nir_def *m1 = nir_if_phi(&b, o1, in1);
   nir_def *m2 = nir_if_phi(&b, o2, in2);
   acc = nir_fadd(&b, acc, nir_fadd(&b, m0, nir_fadd(&b, m1, m2)));

   nir_def *res = nir_iadd(&b, isum, nir_f2u32(&b, acc));
   nir_store_agx(&b, res, out_base, tid, .access = (gl_access_qualifier)0,
                 .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   return b.shader;
}

/* Builds a compute shader with a direct vector mov (permitted by nir_op_is_vec_or_mov)
 * and a vector bcsel plus vector load_const fed into agx_compile_shader_nir_postopt()
 * so late scalarization and backend vector emitters are directly exercised. */
static nir_shader *
build_late_vec_mov_bcsel_const_compute(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late_vec_mov_bcsel_const_cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *buf_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *a = nir_load_agx(&b, 4, 32, buf_base, tid,
                             .access = (gl_access_qualifier)0, .base = 2,
                             .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_const_value cv[4] = {
      nir_const_value_for_uint(0x11223344u, 32),
      nir_const_value_for_uint(0x55667788u, 32),
      nir_const_value_for_uint(0x99aabbccu, 32),
      nir_const_value_for_uint(0xddeeff00u, 32),
   };
   nir_def *cvec = nir_build_imm(&b, 4, 32, cv);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *sel = nir_bcsel(&b, cond, a, cvec);
   unsigned swz[4] = {3, 2, 1, 0};
   nir_def *rev = nir_swizzle(&b, sel, swz, 4);

   nir_def *sum = nir_iadd(
      &b, nir_iadd(&b, nir_channel(&b, rev, 0), nir_channel(&b, rev, 1)),
      nir_iadd(&b, nir_channel(&b, rev, 2), nir_channel(&b, rev, 3)));
   nir_store_agx(&b, sum, out_base, tid, .access = (gl_access_qualifier)0,
                 .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   return b.shader;
}

/* Builds a compute or fragment shader with a loop that triggers late
 * agx_nir_reassociate_loop_invariant_fma() -> nir_opt_constant_folding()
 * alongside live all-constant vec4 consumers. */
static nir_shader *
build_late_loop_reassoc_fma_const_vec(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options,
      stage == MESA_SHADER_COMPUTE ? "late_reassoc_fma_cs"
                                   : "late_reassoc_fma_fs");
   b.shader->info.internal = false;
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *invA = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *invB = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *invC = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *bound = agx_test_load_preamble(&b, 1, 32, 10);
   nir_def *tid = stage == MESA_SHADER_COMPUTE
                     ? nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0)
                     : nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   /* Keep all-constant vec4 consumers live alongside the loop. */
   emit_const_vec4_consumers(&b, out_base, tid);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_def *xf = nir_u2f32(&b, nir_iadd(&b, &i_phi->def, tid));
   nir_def *fma = nir_ffma(&b, invB, xf, invC);
   nir_def *sum = nir_fadd(&b, invA, fma);
   nir_store_agx(&b, sum, out_base, nir_iadd_imm(&b, &i_phi->def, 128),
                 .access = (gl_access_qualifier)0, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, i_next, bound));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   return b.shader;
}

/* Builds a compute or fragment shader triggering
 * agx_nir_opt_sqrt_threshold_guards() -> nir_opt_constant_folding()
 * alongside live all-constant vec4 consumers. */
static nir_shader *
build_late_sqrt_guard_const_vec(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options,
      stage == MESA_SHADER_COMPUTE ? "late_sqrt_guard_cs"
                                   : "late_sqrt_guard_fs");
   b.shader->info.internal = false;
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *in_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *tid = stage == MESA_SHADER_COMPUTE
                     ? nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0)
                     : nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   emit_const_vec4_consumers(&b, out_base, tid);

   nir_def *v = nir_load_agx(
      &b, 4, 32, in_base, tid,
      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *du_x = nir_channel(&b, v, 0);
   nir_def *du_y = nir_channel(&b, v, 1);
   nir_def *dv_x = nir_channel(&b, v, 2);
   nir_def *dv_y = nir_channel(&b, v, 3);

   nir_def *du2 = nir_ffma(&b, du_x, du_x, nir_fmul(&b, du_y, du_y));
   nir_def *dv2 = nir_ffma(&b, dv_x, dv_x, nir_fmul(&b, dv_y, dv_y));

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
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *sat =
      nir_fsat(&b, nir_fmul(&b, nir_fadd(&b, m, nir_imm_float(&b, -1.0f)),
                            nir_imm_float(&b, 1.0f)));
   nir_def *t = nir_fmul(&b,
                         nir_ffma(&b, nir_imm_float(&b, -2.0f), sat,
                                  nir_imm_float(&b, 3.0f)),
                         nir_fmul(&b, sat, sat));

   nir_def *zero_a = nir_imm_float(&b, 0.0f);
   nir_if *if_a = nir_push_if(&b, nir_fneu_imm(&b, t, 1.0f));
   if_a->control = nir_selection_control_dont_flatten;
   nir_def *a_val = nir_ffma(&b, rsq_u, du_x, nir_fmul(&b, rsq_v, dv_x));
   nir_pop_if(&b, if_a);
   nir_def *a_phi = nir_if_phi(&b, a_val, zero_a);

   nir_if *if_b = nir_push_if(&b, nir_fneu_imm(&b, t, 0.0f));
   if_b->control = nir_selection_control_dont_flatten;
   nir_def *b_sum = nir_fadd(&b, du_y, dv_y);
   nir_def *diff =
      nir_ffma(&b, b_sum, nir_imm_float(&b, 0.25f), nir_fneg(&b, a_phi));
   nir_def *blended = nir_ffma(&b, t, diff, a_phi);
   nir_pop_if(&b, if_b);
   nir_def *res = nir_if_phi(&b, blended, a_phi);

   nir_store_agx(&b, res, out_base, nir_iadd_imm(&b, tid, 128),
                 .access = (gl_access_qualifier)0, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   return b.shader;
}

/* Builds a compute shader with 64-bit imul + all-constant vec4 consumers. */
static nir_shader *
build_late_imul64_const_vec_compute(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late_imul64_const_vec_cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   emit_const_vec4_consumers(&b, out_base, tid);

   nir_def *a32 = nir_load_agx(&b, 2, 32, in_base, tid,
                               .access = ACCESS_NON_WRITEABLE, .base = 2,
                               .format = PIPE_FORMAT_R32_UINT,
                               .sign_extend = 0);
   nir_def *b32 = nir_load_agx(&b, 2, 32, in_base, nir_iadd_imm(&b, tid, 2),
                               .access = ACCESS_NON_WRITEABLE, .base = 2,
                               .format = PIPE_FORMAT_R32_UINT,
                               .sign_extend = 0);
   nir_def *a64 = nir_pack_64_2x32_split(&b, nir_channel(&b, a32, 0),
                                         nir_channel(&b, a32, 1));
   nir_def *b64 = nir_pack_64_2x32_split(&b, nir_channel(&b, b32, 0),
                                         nir_channel(&b, b32, 1));
   nir_def *prod = nir_imul(&b, a64, b64);
   nir_def *out_vec = nir_vec2(&b, nir_unpack_64_2x32_split_x(&b, prod),
                               nir_unpack_64_2x32_split_y(&b, prod));
   nir_store_agx(&b, out_vec, out_base, nir_iadd_imm(&b, tid, 128),
                 .access = (gl_access_qualifier)0, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   return b.shader;
}

} /* namespace */

TEST_F(AgxLateExtractScalarize, SinkPhiBcselPeepholeSelectVectorBcselCompute)
{
   for (const target &t : all_targets) {
      nir_shader *s = build_late_sink_phi_peephole_select_vec_bcsel_compute();
      EXPECT_TRUE(compile_shader(s, t.chip, true))
         << t.name << " sink_phi_bcsel + peephole_select vector bcsel compute";
      ralloc_free(s);
   }
}

TEST_F(AgxLateExtractScalarize, LateVectorMovBcselLoadConstCompute)
{
   for (const target &t : all_targets) {
      nir_shader *s = build_late_vec_mov_bcsel_const_compute();
      EXPECT_TRUE(compile_shader(s, t.chip, true))
         << t.name << " late vector mov/bcsel/load_const compute";
      ralloc_free(s);
   }
}

TEST_F(AgxLateExtractScalarize, LoopReassocFmaLateConstFoldVectorConst)
{
   for (bool postopt : {false, true}) {
      for (mesa_shader_stage stage : {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT}) {
         for (const target &t : all_targets) {
            nir_shader *s = build_late_loop_reassoc_fma_const_vec(stage);
            EXPECT_TRUE(compile_shader(s, t.chip, postopt))
               << t.name << " stage=" << stage << " postopt=" << postopt
               << " loop reassoc fma late constant-folded vec4";
            ralloc_free(s);
         }
      }
   }
}

TEST_F(AgxLateExtractScalarize, SqrtThresholdGuardLateConstFoldVectorConst)
{
   for (mesa_shader_stage stage : {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT}) {
      for (const target &t : all_targets) {
         nir_shader *s = build_late_sqrt_guard_const_vec(stage);
         EXPECT_TRUE(compile_shader(s, t.chip, false))
            << t.name << " stage=" << stage
            << " sqrt threshold guard late constant-folded vec4";
         ralloc_free(s);
      }
   }
}

TEST_F(AgxLateExtractScalarize, Imul64LateConstFoldVectorConst)
{
   for (bool postopt : {false, true}) {
      for (const target &t : agx3_targets) {
         nir_shader *s = build_late_imul64_const_vec_compute();
         EXPECT_TRUE(compile_shader(s, t.chip, postopt))
            << t.name << " postopt=" << postopt
            << " imul64 late constant-folded vec4";
         ralloc_free(s);
      }
   }
}

TEST_F(AgxLateExtractScalarize, PreoptimizedEpilogVectorConst)
{
   for (const target &t : agx3_targets) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "preopt_epilog_vec_const");
      b.shader->info.internal = true;
      b.shader->info.io_lowered = true;

      nir_def *rgba = nir_vec4(&b, nir_imm_float(&b, 0.25f),
                               nir_imm_float(&b, 0.5f),
                               nir_imm_float(&b, 0.75f),
                               nir_imm_float(&b, 1.0f));
      nir_store_local_pixel_agx(&b, rgba, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R32_UINT, .target = 0);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);
      key.secondary = true;
      key.no_preamble = true;
      key.fs.nr_samples = 1;

      agx_prepare_preoptimized_epilog_nir(b.shader, &key);
      EXPECT_EQ(count_vector_load_consts(b.shader), 0u)
         << t.name << " preoptimized epilog leaked vector load_const";

      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << t.name << " preoptimized epilog compile";
      EXPECT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}
