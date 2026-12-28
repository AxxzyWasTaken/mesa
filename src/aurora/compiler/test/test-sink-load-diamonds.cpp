/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

class SinkLoadDiamonds : public testing::Test {
 protected:
   SinkLoadDiamonds() { glsl_type_singleton_init_or_ref(); }
   ~SinkLoadDiamonds() { glsl_type_singleton_decref(); }
};

static unsigned
count_phis_in_block(nir_block *blk)
{
   unsigned n = 0;
   nir_foreach_phi(phi, blk) {
      (void)phi;
      n++;
   }
   return n;
}

static unsigned
count_agx_loads(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_agx ||
             op == nir_intrinsic_load_constant_agx)
            n++;
      }
   }
   return n;
}

static unsigned
count_if_nodes(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(blk, impl) {
      nir_cf_node *next = nir_cf_node_next(&blk->cf_node);
      if (next && next->type == nir_cf_node_if)
         n++;
   }
   return n;
}

static nir_def *
mk_load(nir_builder *b, unsigned comps, nir_def *base, nir_def *off,
        uint32_t mem_base, bool is_const, bool sext,
        enum gl_access_qualifier access)
{
   if (is_const) {
      return nir_load_constant_agx(b, comps, 32, base, off, .access = access,
                                   .base = (int)mem_base,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .sign_extend = sext);
   }
   return nir_load_agx(b, comps, 32, base, off, .access = access,
                       .base = (int)mem_base, .format = PIPE_FORMAT_R32_UINT,
                       .sign_extend = sext);
}

TEST_F(SinkLoadDiamonds, ParallelTwoArmMergeAndSinkToLCA)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "part_a_merge");
   nir_def *cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 0));
   nir_def *use_cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 2));
   nir_def *baseA = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *offA = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *baseB = nir_load_preamble(&b, 1, 64, .base = 12);
   nir_def *offB = nir_load_preamble(&b, 1, 32, .base = 16);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_IN_BOUNDS);

   /* Arm A: load_constant_agx with shift=2 (scale=16B), byte_off=80..108
    * Arm B: load_agx with AGX_NIR_MEMORY_INDEX_BYTES (scale=1B), byte_off=0..28
    * Every field differs by exactly +80 bytes, with 2 f2f16 conversions. */
   nir_def *a_vals[8], *b_vals[8];
   nir_if *nif = nir_push_if(&b, cond);
   {
      nir_def *a0 = mk_load(&b, 4, baseA, offA,
                            2u | (80u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                            true, false, ro);
      nir_def *a1 = mk_load(&b, 4, baseA, offA,
                            2u | (96u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                            true, false, ro);
      for (unsigned i = 0; i < 4; i++)
         a_vals[i] = nir_channel(&b, a0, i);
      a_vals[4] = nir_f2f16(&b, nir_channel(&b, a1, 0));
      a_vals[5] = nir_f2f16(&b, nir_channel(&b, a1, 1));
      a_vals[6] = nir_channel(&b, a1, 2);
      a_vals[7] = nir_channel(&b, a1, 3);
   }
   nir_push_else(&b, nif);
   {
      nir_def *b0 = mk_load(&b, 4, baseB, offB,
                            AGX_NIR_MEMORY_INDEX_BYTES |
                               (0u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                            false, false, ro);
      nir_def *b1 = mk_load(&b, 4, baseB, offB,
                            AGX_NIR_MEMORY_INDEX_BYTES |
                               (16u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                            false, false, ro);
      for (unsigned i = 0; i < 4; i++)
         b_vals[i] = nir_channel(&b, b0, i);
      b_vals[4] = nir_f2f16(&b, nir_channel(&b, b1, 0));
      b_vals[5] = nir_f2f16(&b, nir_channel(&b, b1, 1));
      b_vals[6] = nir_channel(&b, b1, 2);
      b_vals[7] = nir_channel(&b, b1, 3);
   }
   nir_pop_if(&b, nif);

   nir_def *phis[8];
   for (unsigned i = 0; i < 8; i++)
      phis[i] = nir_if_phi(&b, a_vals[i], b_vals[i]);

   /* First 4 used in merge block; last 4 used ONLY inside downstream branch. */
   nir_def *sum_early = nir_fadd(&b, nir_fadd(&b, phis[0], phis[1]),
                                 nir_fadd(&b, phis[2], phis[3]));
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *sum_late = zero;
   nir_if *down = nir_push_if(&b, use_cond);
   {
      nir_def *h = nir_f2f32(&b, nir_fadd(&b, phis[4], phis[5]));
      sum_late = nir_fadd(&b, h, nir_fadd(&b, phis[6], phis[7]));
   }
   nir_pop_if(&b, down);
   nir_def *res = nir_fadd(&b, sum_early, nir_if_phi(&b, sum_late, zero));
   nir_store_output(&b, res, nir_imm_int(&b, 0));

   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   ASSERT_EQ(count_phis_in_block(merge), 8u);
   ASSERT_EQ(count_agx_loads(b.shader), 4u);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "part_a_merge");

   /* 8 field PHIs collapsed to 1 64-bit pointer PHI; 4 duplicated loads cut to 2! */
   EXPECT_EQ(count_phis_in_block(merge), 1u);
   EXPECT_EQ(count_agx_loads(b.shader), 2u);

   /* Verify the late 4 fields were sunk into `down`'s then-block! */
   nir_block *down_then = nir_if_first_then_block(down);
   unsigned loads_in_down_then = 0;
   nir_foreach_instr(instr, down_then) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
         loads_in_down_then++;
   }
   EXPECT_EQ(loads_in_down_then, 1u);

   ralloc_free(b.shader);
}

TEST_F(SinkLoadDiamonds, ParallelTwoArmWithBoundsAgxMergesPtrAndRem)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "part_a_bounds");
   nir_def *cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 0));
   nir_def *baseA = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *remA = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *baseB = nir_load_preamble(&b, 1, 64, .base = 12);
   nir_def *offB = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *remB = nir_load_preamble(&b, 1, 32, .base = 20);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_CAN_SPECULATE);

   /* Arm A: constant-offset loads at bytes 80..108, bounds_end = 84..112.
    * Arm B: dynamic-offset loads at bytes 0..28, bounds_end = 4..32. */
   nir_def *a_vals[8], *b_vals[8];
   nir_if *nif = nir_push_if(&b, cond);
   {
      nir_def *a0 = mk_load(&b, 4, baseA, nir_imm_int(&b, 20), 0u, true, true, ro);
      nir_def *a1 = mk_load(&b, 4, baseA, nir_imm_int(&b, 24), 0u, true, true, ro);
      for (unsigned i = 0; i < 4; i++) {
         a_vals[i] = nir_bounds_agx(&b, nir_channel(&b, a0, i),
                                    nir_imm_int(&b, 80 + 4 * (i + 1)), remA);
         a_vals[4 + i] = nir_bounds_agx(&b, nir_channel(&b, a1, i),
                                        nir_imm_int(&b, 96 + 4 * (i + 1)), remA);
      }
   }
   nir_push_else(&b, nif);
   {
      nir_def *b0 = mk_load(&b, 4, baseB, offB,
                            AGX_NIR_MEMORY_INDEX_BYTES, false, false, ro);
      nir_def *b1 = mk_load(&b, 4, baseB, offB,
                            AGX_NIR_MEMORY_INDEX_BYTES |
                               (16u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                            false, false, ro);
      for (unsigned i = 0; i < 4; i++) {
         b_vals[i] = nir_bounds_agx(&b, nir_channel(&b, b0, i),
                                    nir_imm_int(&b, 4 * (i + 1)), remB);
         b_vals[4 + i] = nir_bounds_agx(&b, nir_channel(&b, b1, i),
                                        nir_imm_int(&b, 16 + 4 * (i + 1)), remB);
      }
   }
   nir_pop_if(&b, nif);

   nir_def *phis[8];
   for (unsigned i = 0; i < 8; i++)
      phis[i] = nir_if_phi(&b, a_vals[i], b_vals[i]);

   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 8; i++)
      sum = nir_fadd(&b, sum, phis[i]);
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   ASSERT_EQ(count_phis_in_block(merge), 8u);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "part_a_bounds");

   /* Collapsed to 2 PHIs: ptr_phi (64b) + rem_phi (32b). */
   EXPECT_EQ(count_phis_in_block(merge), 2u);
   EXPECT_EQ(count_agx_loads(b.shader), 2u);
   ralloc_free(b.shader);
}

TEST_F(SinkLoadDiamonds, ParallelTwoArmRejectsMismatchedDeltas)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "part_a_mismatch");
   nir_def *cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 0));
   nir_def *baseA = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *baseB = nir_load_preamble(&b, 1, 64, .base = 12);
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_IN_BOUNDS);

   nir_def *a_vals[8], *b_vals[8];
   nir_if *nif = nir_push_if(&b, cond);
   {
      for (unsigned i = 0; i < 8; i++)
         a_vals[i] = mk_load(&b, 1, baseA, nir_imm_int(&b, i * 2), 0u, true, true, ro);
   }
   nir_push_else(&b, nif);
   {
      for (unsigned i = 0; i < 8; i++)
         b_vals[i] = mk_load(&b, 1, baseB, nir_imm_int(&b, i * 3), 0u, false, true, ro);
   }
   nir_pop_if(&b, nif);

   nir_def *phis[8];
   for (unsigned i = 0; i < 8; i++)
      phis[i] = nir_if_phi(&b, a_vals[i], b_vals[i]);

   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 8; i++)
      sum = nir_fadd(&b, sum, phis[i]);
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(agx_nir_opt_sink_load_diamonds(b.shader));
   nir_validate_shader(b.shader, "part_a_mismatch");
   ralloc_free(b.shader);
}

static nir_shader *
build_part_b_shader(bool outer_guard, bool interfering_store)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      outer_guard ? "part_b_outer" : "part_b_direct");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *idx[4];
   for (unsigned k = 0; k < 4; k++)
      idx[k] = nir_load_input(&b, 1, 32, nir_imm_int(&b, k));

   nir_def *outer_cond = nir_ine_imm(&b, nir_ior(&b, nir_ior(&b, idx[0], idx[1]),
                                                 nir_ior(&b, idx[2], idx[3])),
                                     0);
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_IN_BOUNDS);

   nir_def *early_phi[4][8];
   nir_def *late_phi[4][4];
   nir_if *outer = NULL;
   if (outer_guard)
      outer = nir_push_if(&b, outer_cond);

   for (unsigned k = 0; k < 4; k++) {
      nir_def *cond_k = nir_ine_imm(&b, idx[k], 0);
      nir_if *dk = nir_push_if(&b, cond_k);
      nir_def *off = nir_ishl_imm(&b, idx[k], 6);
      nir_def *e_ld0 = mk_load(&b, 4, base, off, AGX_NIR_MEMORY_INDEX_BYTES,
                               false, false, ro);
      nir_def *e_ld1 = mk_load(&b, 4, base, off,
                               AGX_NIR_MEMORY_INDEX_BYTES |
                                  (16u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                               false, false, ro);
      nir_def *l_ld = mk_load(&b, 4, base, off,
                              AGX_NIR_MEMORY_INDEX_BYTES |
                                 (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                              false, false, ro);
      nir_def *rem = nir_usub_sat(&b, size, off);
      nir_def *ev[8], *lv[4];
      for (unsigned c = 0; c < 4; c++) {
         ev[c] = nir_bounds_agx(&b, nir_channel(&b, e_ld0, c),
                                nir_imm_int(&b, (c + 1) * 4), rem);
         ev[4 + c] = nir_bounds_agx(&b, nir_channel(&b, e_ld1, c),
                                    nir_imm_int(&b, 16 + (c + 1) * 4), rem);
         lv[c] = nir_bounds_agx(&b, nir_channel(&b, l_ld, c),
                                nir_imm_int(&b, 32 + (c + 1) * 4), rem);
      }
      nir_pop_if(&b, dk);
      for (unsigned c = 0; c < 8; c++)
         early_phi[k][c] = nir_if_phi(&b, ev[c], zero);
      for (unsigned c = 0; c < 4; c++)
         late_phi[k][c] = nir_if_phi(&b, lv[c], zero);
   }

   if (outer_guard) {
      nir_pop_if(&b, outer);
      for (unsigned k = 0; k < 4; k++) {
         for (unsigned c = 0; c < 8; c++)
            early_phi[k][c] = nir_if_phi(&b, early_phi[k][c], zero);
         for (unsigned c = 0; c < 4; c++)
            late_phi[k][c] = nir_if_phi(&b, late_phi[k][c], zero);
      }
   }

   /* Consume all 32 early PHIs immediately, then do 80 ALU ops (with optional
    * interfering global store), then consume all 16 late PHIs. */
   nir_def *acc = nir_imm_float(&b, 1.0f);
   for (unsigned k = 0; k < 4; k++)
      for (unsigned c = 0; c < 8; c++)
         acc = nir_fadd(&b, acc, early_phi[k][c]);

   for (unsigned step = 0; step < 80; step++)
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 0.99f), nir_imm_float(&b, 0.01f));

   if (interfering_store) {
      nir_store_agx(&b, acc, base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
   }

   for (unsigned k = 0; k < 4; k++)
      for (unsigned c = 0; c < 4; c++)
         acc = nir_fadd(&b, acc, late_phi[k][c]);

   nir_store_output(&b, acc, nir_imm_int(&b, 0));
   return b.shader;
}

TEST_F(SinkLoadDiamonds, OneArmDirectChainDefersLateLoadsWithoutDuplication)
{
   nir_shader *s = build_part_b_shader(false, false);
   ASSERT_EQ(count_agx_loads(s), 12u);
   ASSERT_EQ(count_if_nodes(s), 4u);

   nir_divergence_analysis(s);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(s));
   nir_opt_copy_prop(s);
   nir_opt_dce(s);
   nir_opt_dead_cf(s);
   nir_validate_shader(s, "part_b_direct");

   /* Still exactly 12 loads (zero load duplication!), split into 4 early + 4 late ifs. */
   EXPECT_EQ(count_agx_loads(s), 12u);
   EXPECT_EQ(count_if_nodes(s), 8u);
   ralloc_free(s);
}

TEST_F(SinkLoadDiamonds, OneArmOuterGuardedChainDefersLateLoads)
{
   nir_shader *s = build_part_b_shader(true, false);
   ASSERT_EQ(count_agx_loads(s), 12u);
   ASSERT_EQ(count_if_nodes(s), 5u); /* 1 outer + 4 inner */

   nir_divergence_analysis(s);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(s));
   nir_opt_copy_prop(s);
   nir_opt_dce(s);
   nir_opt_dead_cf(s);
   nir_validate_shader(s, "part_b_outer");

   /* Zero load duplication (still 12 loads), deferred inside matching outer+inner guards. */
   EXPECT_EQ(count_agx_loads(s), 12u);
   EXPECT_EQ(count_if_nodes(s), 10u); /* 2 outer + 8 inner */
   ralloc_free(s);
}

TEST_F(SinkLoadDiamonds, ParallelTwoArmClampsLoneLateTailScalar)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "part_a_tail_clamp");
   nir_def *cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 0));
   nir_def *mid_cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 2));
   nir_def *late_cond = nir_i2b(&b, nir_load_preamble(&b, 1, 32, .base = 4));
   nir_def *baseA = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *baseB = nir_load_preamble(&b, 1, 64, .base = 12);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_IN_BOUNDS);

   nir_def *a_vals[8], *b_vals[8];
   nir_if *nif = nir_push_if(&b, cond);
   {
      nir_def *a0 = mk_load(&b, 4, baseA, nir_imm_int(&b, 0), 0u, true, true, ro);
      nir_def *a1 = mk_load(&b, 4, baseA, nir_imm_int(&b, 4), 0u, true, true, ro);
      for (unsigned i = 0; i < 4; i++) {
         a_vals[i] = nir_channel(&b, a0, i);
         a_vals[4 + i] = nir_channel(&b, a1, i);
      }
   }
   nir_push_else(&b, nif);
   {
      nir_def *b0 = mk_load(&b, 4, baseB, nir_imm_int(&b, 0), 0u, false, true, ro);
      nir_def *b1 = mk_load(&b, 4, baseB, nir_imm_int(&b, 4), 0u, false, true, ro);
      for (unsigned i = 0; i < 4; i++) {
         b_vals[i] = nir_channel(&b, b0, i);
         b_vals[4 + i] = nir_channel(&b, b1, i);
      }
   }
   nir_pop_if(&b, nif);

   nir_def *phis[8];
   for (unsigned i = 0; i < 8; i++)
      phis[i] = nir_if_phi(&b, a_vals[i], b_vals[i]);

   /* 7 fields consumed right in merge; 1 lone scalar (2 halves < 4-half ptr)
    * consumed far downstream past an intervening if. */
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 7; i++)
      acc = nir_fadd(&b, acc, phis[i]);

   nir_if *mid = nir_push_if(&b, mid_cond);
   nir_def *m_then = nir_fmul(&b, acc, nir_imm_float(&b, 2.0f));
   nir_push_else(&b, mid);
   nir_def *m_else = nir_fadd(&b, acc, nir_imm_float(&b, 1.0f));
   nir_pop_if(&b, mid);
   nir_def *m_phi = nir_if_phi(&b, m_then, m_else);

   nir_if *late = nir_push_if(&b, late_cond);
   nir_def *l_then = nir_fadd(&b, m_phi, phis[7]);
   nir_push_else(&b, late);
   nir_def *l_else = m_phi;
   nir_pop_if(&b, late);
   nir_def *l_phi = nir_if_phi(&b, l_then, l_else);
   nir_store_output(&b, l_phi, nir_imm_int(&b, 0));

   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "part_a_tail_clamp");

   /* Merged to 1 64-bit pointer PHI, and the lone late scalar is clamped back
    * into merge so the 64-bit pointer PHI dies before the intervening if. */
   EXPECT_EQ(count_phis_in_block(merge), 1u);
   nir_phi_instr *ptr_phi = nir_instr_as_phi(nir_block_first_instr(merge));
   nir_foreach_use_including_if(use, &ptr_phi->def) {
      EXPECT_EQ(nir_src_get_block(use), merge);
   }
   nir_block *late_then = nir_if_first_then_block(late);
   unsigned loads_in_late_then = 0;
   nir_foreach_instr(instr, late_then) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
         loads_in_late_then++;
   }
   EXPECT_EQ(loads_in_late_then, 0u);
   ralloc_free(b.shader);
}

TEST_F(SinkLoadDiamonds, OneArmChainRejectsInterferingStoreBeforeSplit)
{
   nir_shader *s = build_part_b_shader(false, true);
   nir_divergence_analysis(s);
   EXPECT_FALSE(agx_nir_opt_sink_load_diamonds(s));
   nir_validate_shader(s, "part_b_interfering_store");
   ralloc_free(s);
}

TEST_F(SinkLoadDiamonds, OneArmChainRejectsMidBlockLiveTempPeak)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "part_b_peak_guard");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx[4];
   for (unsigned k = 0; k < 4; k++)
      idx[k] = nir_load_input(&b, 1, 32, nir_imm_int(&b, k));

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE |
                                 ACCESS_IN_BOUNDS);

   /* 4 diamonds each loading 3 distinct vec4s: early (32h), mid (32h), late (32h). */
   nir_def *early_phi[4][4], *mid_phi[4][4], *late_phi[4][4];
   for (unsigned k = 0; k < 4; k++) {
      nir_def *cond_k = nir_ine_imm(&b, idx[k], 0);
      nir_if *dk = nir_push_if(&b, cond_k);
      nir_def *off = nir_ishl_imm(&b, idx[k], 6);
      nir_def *e_ld = mk_load(&b, 4, base, off, AGX_NIR_MEMORY_INDEX_BYTES,
                              false, false, ro);
      nir_def *m_ld = mk_load(&b, 4, base, off,
                              AGX_NIR_MEMORY_INDEX_BYTES |
                                 (16u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                              false, false, ro);
      nir_def *l_ld = mk_load(&b, 4, base, off,
                              AGX_NIR_MEMORY_INDEX_BYTES |
                                 (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                              false, false, ro);
      nir_def *ev[4], *mv[4], *lv[4];
      for (unsigned c = 0; c < 4; c++) {
         ev[c] = nir_channel(&b, e_ld, c);
         mv[c] = nir_channel(&b, m_ld, c);
         lv[c] = nir_channel(&b, l_ld, c);
      }
      nir_pop_if(&b, dk);
      for (unsigned c = 0; c < 4; c++) {
         early_phi[k][c] = nir_if_phi(&b, ev[c], zero);
         mid_phi[k][c] = nir_if_phi(&b, mv[c], zero);
         late_phi[k][c] = nir_if_phi(&b, lv[c], zero);
      }
   }

   /* Consume early_phi while creating 28 live internal float temps (56 halves)
    * that stay live across mid_phi's first use (T1 = mountain peak, NOT a
    * valley!). Pad > PART_B_MIN_SPLIT_IDX before T1. */
   nir_def *temps[28];
   for (unsigned t = 0; t < 28; t++) {
      nir_def *v = early_phi[t & 3][(t >> 2) & 3];
      v = nir_ffma(&b, v, nir_imm_float(&b, 1.0f + 0.01f * t),
                   nir_imm_float(&b, 0.5f));
      v = nir_fadd(&b, v, nir_imm_float(&b, 0.25f));
      temps[t] = nir_fmul(&b, v, nir_imm_float(&b, 0.75f));
   }

   /* T1: consume mid_phi AND all 28 temps so pressure collapses into a true
    * valley before T2. */
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; k++)
      for (unsigned c = 0; c < 4; c++)
         acc = nir_fadd(&b, acc, mid_phi[k][c]);
   for (unsigned t = 0; t < 28; t++)
      acc = nir_fadd(&b, acc, temps[t]);

   /* T2: valley — only acc (2h) + late_phi (32h) live! */
   for (unsigned k = 0; k < 4; k++)
      for (unsigned c = 0; c < 4; c++)
         acc = nir_fadd(&b, acc, late_phi[k][c]);

   nir_store_output(&b, acc, nir_imm_int(&b, 0));

   ASSERT_EQ(count_agx_loads(b.shader), 12u);
   ASSERT_EQ(count_if_nodes(b.shader), 4u);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_sink_load_diamonds(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_opt_dead_cf(b.shader);
   nir_validate_shader(b.shader, "part_b_peak_guard");

   /* Must defer ONLY late_phi at T2 (4 + 4 = 8 ifs), NOT mid_phi at T1 (12 ifs)! */
   EXPECT_EQ(count_agx_loads(b.shader), 12u);
   EXPECT_EQ(count_if_nodes(b.shader), 8u);
   ralloc_free(b.shader);
}
