/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"

namespace {

constexpr uint32_t POS_INF = 0x7f800000u;
constexpr uint32_t NEG_INF = 0xff800000u;
constexpr uint32_t QNAN = 0x7fc00000u;

nir_intrinsic_instr *
store_pos(nir_builder *b, nir_def *v, unsigned component = 0,
          unsigned mask = 0xf)
{
   return nir_store_output(
      b, v, nir_imm_int(b, 0), .write_mask = mask, .component = component,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
}

nir_intrinsic_instr *
store_var0(nir_builder *b, nir_def *v, unsigned mask = 0x1)
{
   return nir_store_output(
      b, v, nir_imm_int(b, 0), .write_mask = mask, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
}

nir_builder
vs_shader()
{
   return nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options,
                                         "position inf");
}

bool
is_u32_const(nir_scalar s, uint32_t expected)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == expected;
}

} // namespace

TEST(PositionInf, DirectConstNegInfW)
{
   nir_builder b = vs_shader();
   nir_def *pos = nir_imm_ivec4(&b, 0, 0x80000000u, 0, NEG_INF);
   nir_intrinsic_instr *st = store_pos(&b, pos);

   ASSERT_TRUE(agx_nir_lower_position_inf(b.shader));
   nir_validate_shader(b.shader, "position inf direct");

   EXPECT_TRUE(is_u32_const(nir_get_scalar(st->src[0].ssa, 0), 0));
   EXPECT_TRUE(is_u32_const(nir_get_scalar(st->src[0].ssa, 1), 0x80000000u));
   EXPECT_TRUE(is_u32_const(nir_get_scalar(st->src[0].ssa, 2), 0));
   EXPECT_TRUE(is_u32_const(nir_get_scalar(st->src[0].ssa, 3), QNAN));
   ralloc_free(b.shader);
}

TEST(PositionInf, PhiSharedWithVaryingPreservesVarying)
{
   nir_builder b = vs_shader();
   nir_def *cond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 0);
   nir_def *valid_pos = agx_test_load_preamble(&b, 4, 32, 4);

   nir_def *valid_w = NULL;
   nir_def *neginf = NULL;
   nir_push_if(&b, cond);
   {
      valid_w = nir_channel(&b, valid_pos, 3);
   }
   nir_push_else(&b, NULL);
   {
      neginf = nir_imm_int(&b, NEG_INF);
   }
   nir_pop_if(&b, NULL);

   nir_def *phi_w = nir_if_phi(&b, valid_w, neginf);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, valid_pos, 0),
                           nir_channel(&b, valid_pos, 1),
                           nir_channel(&b, valid_pos, 2), phi_w);
   nir_intrinsic_instr *st_pos = store_pos(&b, pos);
   nir_intrinsic_instr *st_var = store_var0(&b, phi_w);

   ASSERT_TRUE(agx_nir_lower_position_inf(b.shader));
   nir_validate_shader(b.shader, "position inf shared phi");

   /* Position w gets a cloned phi with QNAN on the invalid branch. */
   nir_scalar pos_w = nir_scalar_chase_movs(nir_get_scalar(st_pos->src[0].ssa, 3));
   ASSERT_EQ(nir_def_instr(pos_w.def)->type, nir_instr_type_phi);
   ASSERT_NE(pos_w.def, phi_w);

   bool saw_valid = false, saw_qnan = false;
   nir_foreach_phi_src(src, nir_instr_as_phi(nir_def_instr(pos_w.def))) {
      if (is_u32_const(nir_get_scalar(src->src.ssa, 0), QNAN))
         saw_qnan = true;
      else if (src->src.ssa == valid_w)
         saw_valid = true;
   }
   EXPECT_TRUE(saw_valid);
   EXPECT_TRUE(saw_qnan);

   /* Non-position varying consumer still sees the original -inf phi. */
   EXPECT_EQ(st_var->src[0].ssa, phi_w);
   bool var_saw_neginf = false;
   nir_foreach_phi_src(src, nir_instr_as_phi(nir_def_instr(phi_w))) {
      if (is_u32_const(nir_get_scalar(src->src.ssa, 0), NEG_INF))
         var_saw_neginf = true;
   }
   EXPECT_TRUE(var_saw_neginf);
   ralloc_free(b.shader);
}

TEST(PositionInf, BcselAndFnegPosInf)
{
   nir_builder b = vs_shader();
   nir_def *cond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 0);
   nir_def *finite = agx_test_load_preamble(&b, 4, 32, 4);
   nir_def *y = nir_bcsel(&b, cond, nir_channel(&b, finite, 1),
                          nir_imm_int(&b, POS_INF));
   nir_def *w = nir_bcsel(&b, cond, nir_channel(&b, finite, 3),
                          nir_fneg(&b, nir_imm_int(&b, POS_INF)));
   nir_def *pos = nir_vec4(&b, nir_channel(&b, finite, 0), y,
                           nir_channel(&b, finite, 2), w);
   nir_intrinsic_instr *st = store_pos(&b, pos);

   ASSERT_TRUE(agx_nir_lower_position_inf(b.shader));
   nir_validate_shader(b.shader, "position inf bcsel");

   for (unsigned comp : {1u, 3u}) {
      nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(st->src[0].ssa, comp));
      ASSERT_TRUE(nir_scalar_is_alu(s));
      ASSERT_EQ(nir_scalar_alu_op(s), nir_op_bcsel);
      EXPECT_TRUE(is_u32_const(nir_scalar_chase_alu_src(s, 2), QNAN));
   }
   ralloc_free(b.shader);
}

TEST(PositionInf, MeshScalarPerVertexStore)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "mesh position inf");
   nir_intrinsic_instr *st = nir_store_per_vertex_output(
      &b, nir_imm_int(&b, NEG_INF), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x1, .component = 3, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});

   ASSERT_TRUE(agx_nir_lower_position_inf(b.shader));
   nir_validate_shader(b.shader, "mesh position inf");
   EXPECT_TRUE(is_u32_const(nir_get_scalar(st->src[0].ssa, 0), QNAN));
   ralloc_free(b.shader);
}

TEST(PositionInf, LoopPhiCycleValid)
{
   nir_builder b = vs_shader();
   nir_def *cond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 0);
   nir_def *stop = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 8), 0);
   nir_def *init = nir_imm_int(&b, NEG_INF);
   nir_def *finite = agx_test_load_preamble(&b, 1, 32, 4);

   nir_variable *var = nir_local_variable_create(b.impl, glsl_float_type(), "w");
   nir_store_var(&b, var, init, 1);
   nir_push_loop(&b);
   {
      nir_push_if(&b, stop);
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);
      nir_def *cur = nir_load_var(&b, var);
      nir_store_var(&b, var, nir_bcsel(&b, cond, finite, cur), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *w = nir_load_var(&b, var);
   nir_intrinsic_instr *st = store_pos(
      &b, nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                   nir_imm_float(&b, 0.5f), w));
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);

   ASSERT_TRUE(agx_nir_lower_position_inf(b.shader));
   nir_validate_shader(b.shader, "position inf loop phi");
   nir_scalar pos_w = nir_scalar_chase_movs(nir_get_scalar(st->src[0].ssa, 3));
   ASSERT_EQ(nir_def_instr(pos_w.def)->type, nir_instr_type_phi);
   bool saw_qnan = false;
   nir_foreach_phi_src(src, nir_instr_as_phi(nir_def_instr(pos_w.def))) {
      if (is_u32_const(nir_get_scalar(src->src.ssa, 0), QNAN))
         saw_qnan = true;
   }
   EXPECT_TRUE(saw_qnan);
   ralloc_free(b.shader);
}

TEST(PositionInf, LeavesFiniteAndNonPosAlone)
{
   nir_builder b = vs_shader();
   nir_def *pos = nir_imm_vec4(&b, 0.0f, -0.0f, 0.5f, -FLT_MAX);
   store_pos(&b, pos);
   store_var0(&b, nir_imm_int(&b, NEG_INF));

   EXPECT_FALSE(agx_nir_lower_position_inf(b.shader));
   ralloc_free(b.shader);
}
