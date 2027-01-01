/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class AgxCoalesceUniformIfs : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static struct agx_shader_key
agx3b_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
agx2_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
agx3c_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17C;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.reserved_preamble = 16;
   return key;
}

static unsigned
count_ifs_in_list(struct exec_list *cf_list, unsigned *dont_flatten_out = NULL)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         if (dont_flatten_out &&
             nif->control == nir_selection_control_dont_flatten)
            (*dont_flatten_out)++;
         n += count_ifs_in_list(&nif->then_list, dont_flatten_out);
         n += count_ifs_in_list(&nif->else_list, dont_flatten_out);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_list(&loop->body, dont_flatten_out);
         n += count_ifs_in_list(&loop->continue_list, dont_flatten_out);
      }
   }
   return n;
}

static unsigned
count_ifs(nir_shader *nir, unsigned *dont_flatten_out = NULL)
{
   if (dont_flatten_out)
      *dont_flatten_out = 0;
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      n += count_ifs_in_list(&impl->body, dont_flatten_out);
   }
   return n;
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
emit_sparse_load_diamond(nir_builder *b, nir_def *has_map, nir_def *buf_base,
                         nir_def *elem_idx, int bitmap_base_slot)
{
   nir_def *raw = nir_load_constant_agx(
      b, 1, 32, buf_base, elem_idx,
      .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);

   nir_if *nif = nir_push_if(b, has_map);
   nif->control = nir_selection_control_dont_flatten;
   nir_def *masked = NULL;
   {
      nir_def *bmap_ptr =
         nir_load_preamble(b, 1, 64, .base = bitmap_base_slot);
      nir_def *shift =
         nir_load_preamble(b, 1, 32, .base = bitmap_base_slot + 4);
      nir_def *word_idx = nir_ushr(b, elem_idx, shift);
      nir_def *bmap_word = nir_load_constant_agx(
         b, 1, 32, bmap_ptr, word_idx,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *bit =
         nir_ishl(b, nir_imm_int(b, 1), nir_iand_imm(b, elem_idx, 31));
      nir_def *res = nir_ine_imm(b, nir_iand(b, bmap_word, bit), 0);
      masked = nir_bcsel(b, res, raw, nir_imm_int(b, 0));
   }
   nir_pop_if(b, nif);

   return nir_if_phi(b, masked, raw);
}

TEST_F(AgxCoalesceUniformIfs, CaseA_SparseResidencyBatchAndCse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "case_a_sparse_8");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *sparse_word = nir_load_preamble(&b, 1, 32, .base = 24);
   nir_def *has_map = nir_uge_imm(&b, sparse_word, 16);
   nir_def *tid = nir_load_local_invocation_index(&b);

   /* Precompute element indices ahead of the 8-load group (matching real
    * unrolled buffer fetches where only the loaded values stay live-out). */
   nir_def *idxs[8];
   for (unsigned i = 0; i < 8; i++)
      idxs[i] = nir_iadd_imm(&b, tid, i);

   nir_def *vals[8];
   for (unsigned i = 0; i < 8; i++)
      vals[i] = emit_sparse_load_diamond(&b, has_map, buf, idxs[i], 32);

   nir_def *acc = vals[0];
   for (unsigned i = 1; i < 8; i++)
      acc = nir_iadd(&b, acc, vals[i]);
   nir_store_agx(&b, acc, out, tid, .format = PIPE_FORMAT_R32_UINT);

   nir_divergence_analysis(b.shader);
   unsigned df_before = 0;
   EXPECT_EQ(count_ifs(b.shader, &df_before), 8u);
   EXPECT_EQ(df_before, 8u);

   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   nir_validate_shader(b.shader, "after case A sparse coalesce");
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after case A cse/dce");

   unsigned df_after = 0;
   EXPECT_EQ(count_ifs(b.shader, &df_after), 1u);
   EXPECT_EQ(df_after, 1u);
   /* 3 outer preamble loads + 2 CSE'd inside fused sparse block = 5 total. */
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_preamble), 5u);

   ralloc_free(b.shader);
}

/* Exact cutoff test on both sides of MAX_CASE_A_LIVE_OUT_HALVES (16 halves =
 * 8x 32-bit values): 8 loads fuse into 1 if; 9 loads split into 2 ifs. */
TEST_F(AgxCoalesceUniformIfs, CaseA_LiveOutHalfBudgetCutoff)
{
   auto run_n = [](unsigned n_loads) -> unsigned {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "case_a_cutoff");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *has_map =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *idxs[10];
      for (unsigned i = 0; i < n_loads; i++)
         idxs[i] = nir_iadd_imm(&b, tid, i);

      nir_def *vals[10];
      for (unsigned i = 0; i < n_loads; i++)
         vals[i] = emit_sparse_load_diamond(&b, has_map, buf, idxs[i], 32);

      nir_def *acc = vals[0];
      for (unsigned i = 1; i < n_loads; i++)
         acc = nir_iadd(&b, acc, vals[i]);
      nir_store_agx(&b, acc, out, tid, .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), n_loads);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after case A cutoff");
      unsigned after = count_ifs(b.shader);
      ralloc_free(b.shader);
      return after;
   };

   EXPECT_EQ(run_n(8), 1u);
   EXPECT_EQ(run_n(9), 2u);
}

TEST_F(AgxCoalesceUniformIfs, CaseA_EmptyThenAndTrivialMovElse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "case_a_polarities");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 0);
   nir_def *tid = nir_load_local_invocation_index(&b);

   /* Polarity 1: empty then, non-empty else. */
   nir_def *r[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *raw = nir_load_constant_agx(
         &b, 1, 32, buf, nir_iadd_imm(&b, tid, i),
         .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
         .format = PIPE_FORMAT_R32_UINT);
      nir_if *nif = nir_push_if(&b, flag);
      nif->control = nir_selection_control_dont_flatten;
      nir_push_else(&b, nif);
      nir_def *masked = nir_iand(&b, raw, nir_load_preamble(&b, 1, 32, .base = 30));
      nir_pop_if(&b, nif);
      r[i] = nir_if_phi(&b, raw, masked);
   }

   /* Polarity 2: non-empty then, 1-instr component-extract mov in else
    * (matches txf vec4->scalar sparse-residency pattern). */
   nir_def *flag2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 26), 0);
   nir_def *t[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *v = nir_load_constant_agx(
         &b, 4, 32, buf, nir_iadd_imm(&b, tid, 10 + i),
         .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
         .format = PIPE_FORMAT_R32G32B32A32_UINT);
      nir_if *nif = nir_push_if(&b, flag2);
      nif->control = nir_selection_control_dont_flatten;
      nir_def *m = nir_iand(&b, nir_channel(&b, v, 0),
                            nir_load_preamble(&b, 1, 32, .base = 32));
      nir_push_else(&b, nif);
      nir_def *fast = nir_mov(&b, nir_channel(&b, v, 0));
      nir_pop_if(&b, nif);
      t[i] = nir_if_phi(&b, m, fast);
   }

   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 4; i++)
      acc = nir_iadd(&b, acc, nir_iadd(&b, r[i], t[i]));
   nir_store_agx(&b, acc, out, tid, .format = PIPE_FORMAT_R32_UINT);

   nir_divergence_analysis(b.shader);
   EXPECT_EQ(count_ifs(b.shader), 8u);

   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   nir_validate_shader(b.shader, "after polarities coalesce");
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   unsigned df_after = 0;
   EXPECT_EQ(count_ifs(b.shader, &df_after), 2u);
   EXPECT_EQ(df_after, 2u);

   ralloc_free(b.shader);
}

TEST_F(AgxCoalesceUniformIfs, CaseB_RepeatedIsFastRawStoreDispatches)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "case_b_is_fast_raw_stores");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *is_fast_raw =
      nir_ult_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 3);
   nir_def *size = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *tid = nir_load_local_invocation_index(&b);

   for (unsigned i = 0; i < 16; i++) {
      nir_def *coord = nir_iadd_imm(&b, tid, i);
      nir_def *val = nir_iadd_imm(&b, tid, 100 + i);
      nir_def *v4 = nir_vec4(&b, val, val, val, val);

      nir_push_if(&b, is_fast_raw);
      {
         nir_def *in_bounds = nir_ult(&b, coord, size);
         nir_push_if(&b, in_bounds);
         {
            nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 24);
            nir_def *is_1ch =
               nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 28), 0);
            nir_push_if(&b, is_1ch);
            {
               nir_store_agx(&b, val, ptr, coord, .format = PIPE_FORMAT_R32_UINT);
            }
            nir_push_else(&b, NULL);
            {
               nir_store_agx(&b, v4, ptr, coord,
                             .format = PIPE_FORMAT_R32G32B32A32_UINT);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_fence_mem_to_tex_agx(&b);
         nir_def *alt_ptr = nir_load_preamble(&b, 1, 64, .base = 32);
         nir_store_agx(&b, v4, alt_ptr, coord,
                       .format = PIPE_FORMAT_R32G32B32A32_UINT);
      }
      nir_pop_if(&b, NULL);
   }

   nir_divergence_analysis(b.shader);
   /* 16 outer is_fast_raw + 16 in_bounds + 16 is_1ch = 48 ifs */
   EXPECT_EQ(count_ifs(b.shader), 48u);

   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   nir_validate_shader(b.shader, "after case B is_fast_raw stores");
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after case B cse/dce");

   /* 16 outer is_fast_raw capped to 2 batches of 8 + 16 in_bounds + 16 is_1ch = 34 ifs. */
   EXPECT_EQ(count_ifs(b.shader), 34u);

   ralloc_free(b.shader);
}

TEST_F(AgxCoalesceUniformIfs, CaseB_PhiDependentMidEscapingAndNestedCseFusion)
{
   /* Part 1: Phi-dependent mid_0 + escaping mid_0 def across two-sided if(u). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "case_b_phi_dep_escaping");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *bufA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *bufB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      auto emit_step = [&](nir_def *coord) -> nir_def * {
         nir_push_if(&b, u);
         nir_def *t_val = nir_load_agx(&b, 1, 32, bufA, coord,
                                       .format = PIPE_FORMAT_R32_UINT);
         nir_push_else(&b, NULL);
         nir_fence_mem_to_tex_agx(&b);
         nir_def *e_val = nir_load_agx(&b, 1, 32, bufB, coord,
                                       .format = PIPE_FORMAT_R32_UINT);
         nir_pop_if(&b, NULL);
         return nir_if_phi(&b, t_val, e_val);
      };

      nir_def *v0 = emit_step(tid);
      /* mid_0 depends on v0 (previous merge phi!) AND escapes past if_1. */
      nir_def *coord1 = nir_iadd_imm(&b, v0, 7);
      nir_def *v1 = emit_step(coord1);

      nir_store_agx(&b, nir_iadd(&b, coord1, v1), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after phi-dep escaping coalesce");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      ralloc_free(b.shader);
   }

   /* Part 2: Round 1 fuses outer if(u); CSE merges inner uniform condition;
    * Round 2 fuses the newly-adjacent inner uniform ifs! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "case_b_nested_cse_round2");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *bufA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *bufB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      auto emit_nested = [&](nir_def *coord) -> nir_def * {
         nir_push_if(&b, u);
         nir_def *t_raw = nir_load_constant_agx(
            &b, 1, 32, bufA, coord,
            .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *u_inner =
            nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 36), 0);
         nir_if *inner = nir_push_if(&b, u_inner);
         inner->control = nir_selection_control_dont_flatten;
         nir_def *t_masked = nir_iand_imm(&b, t_raw, 0xffff);
         nir_pop_if(&b, inner);
         nir_def *t_val = nir_if_phi(&b, t_masked, t_raw);
         nir_push_else(&b, NULL);
         nir_def *e_val = nir_load_agx(&b, 1, 32, bufB, coord,
                                       .format = PIPE_FORMAT_R32_UINT);
         nir_pop_if(&b, NULL);
         return nir_if_phi(&b, t_val, e_val);
      };

      nir_def *v0 = emit_nested(tid);
      nir_def *coord1 = nir_iadd_imm(&b, tid, 1);
      nir_def *v1 = emit_nested(coord1);
      nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 4u); /* 2 outer + 2 inner */

      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after round 1 nested");
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);

      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after round 2 nested");
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);

      unsigned df_after = 0;
      EXPECT_EQ(count_ifs(b.shader, &df_after), 2u); /* 1 outer + 1 inner */
      EXPECT_EQ(df_after, 1u);
      ralloc_free(b.shader);
   }
}

/* Adversarial Test #1: 64 loads all live afterward — verify live-out GPR cap
 * and local live-pressure guard split into bounded batches across multiple
 * optimization rounds and do NOT cause spills or occupancy drops through full
 * AGX3B post-RA compilation. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_HighPressure64LoadsBoundedAndNoSpill)
{
   auto build_shader = []() -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_64_live_loads");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);

      /* Workgroup-uniform descriptor flag: subgroup-uniform (!divergent)
       * without being dispatch-constant preamble, so whole-shader
       * agx_nir_unswitch_uniform_mode cannot unswitch it and the A/B toggle
       * isolates agx_nir_opt_coalesce_uniform_ifs on identical NIR. */
      nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *desc_flags = nir_load_constant_agx(
         &b, 1, 32, buf, wg_idx,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *shared_has_map = nir_uge_imm(&b, desc_flags, 16);

      nir_def *vals[64];
      for (unsigned i = 0; i < 64; i++) {
         nir_def *idx = nir_iadd_imm(&b, tid, i);
         vals[i] = emit_sparse_load_diamond(&b, shared_has_map, buf, idx, 32);
      }

      /* Keep all 64 results live until the end via a reduction tree. */
      nir_def *sum = vals[0];
      for (unsigned i = 1; i < 64; i++)
         sum = nir_iadd(&b, sum, nir_ixor(&b, vals[i], nir_imm_int(&b, i * 17)));
      nir_store_agx(&b, sum, out, tid, .format = PIPE_FORMAT_R32_UINT);
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   /* Multi-round check: run the same 3-round loop as agx_compile_backend_once
    * and confirm batching remains bounded (never collapses into 1 giant if). */
   nir_shader *s_tmpl = build_shader();
   nir_shader *s_rounds = nir_shader_clone(NULL, s_tmpl);
   nir_divergence_analysis(s_rounds);
   EXPECT_EQ(count_ifs(s_rounds), 64u);

   bool any_prog = false;
   for (unsigned round = 0; round < 3; round++) {
      if (!agx_nir_opt_coalesce_uniform_ifs(s_rounds))
         break;
      any_prog = true;
      nir_validate_shader(s_rounds, "after 64-load multi-round coalesce");
      nir_opt_copy_prop(s_rounds);
      nir_opt_cse(s_rounds);
      nir_opt_remove_phis(s_rounds);
      nir_opt_dce(s_rounds);
      nir_opt_dead_cf(s_rounds);
      nir_divergence_analysis(s_rounds);
   }
   EXPECT_TRUE(any_prog);
   unsigned final_ifs = count_ifs(s_rounds);
   EXPECT_LT(final_ifs, 48u);
   EXPECT_GE(final_ifs, 16u);
   ralloc_free(s_rounds);

   /* True identical-NIR AGX3B post-RA A/B comparison (pass OFF vs ON). */
   nir_shader *s_base = nir_shader_clone(NULL, s_tmpl);
   nir_shader *s_cand = nir_shader_clone(NULL, s_tmpl);
   ralloc_free(s_tmpl);
   struct agx_shader_key key_base = agx3b_key();
   key_base.no_coalesce_uniform_ifs = true;
   struct agx_shader_key key_cand = agx3b_key();
   struct agx_shader_part part_base = {};
   struct agx_shader_part part_cand = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
   ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

   unsigned base_occ =
      agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
   unsigned cand_occ =
      agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;
   EXPECT_LT(part_cand.info.stats.instrs, part_base.info.stats.instrs);
   EXPECT_GE(cand_occ, base_occ);
   EXPECT_LE(part_cand.info.stats.spills, part_base.info.stats.spills);
   EXPECT_LE(part_cand.info.stats.fills, part_base.info.stats.fills);
   EXPECT_LE(part_cand.info.scratch_size, part_base.info.scratch_size);
   EXPECT_EQ(part_cand.info.stats.spills, 0u);
   EXPECT_EQ(part_cand.info.stats.fills, 0u);

   free(part_base.binary);
   free(part_cand.binary);
   ralloc_free(s_base);
   ralloc_free(s_cand);
}

/* Adversarial Test #1b: True A/B occupancy-cliff test tuned right below the
 * 104-GPR (1024-thread) AGX3B tier boundary with simultaneously-live values
 * spanning a 16-load sparse chain. Coalescing MUST NOT drop occupancy below
 * baseline or introduce spills/scratch. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_OccupancyCliffABNoRegression)
{
   auto build_cliff = [](unsigned n_live) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_occupancy_cliff");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *desc_flags = nir_load_constant_agx(
         &b, 1, 32, buf, wg_idx,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *shared_u = nir_uge_imm(&b, desc_flags, 16);

      /* Pre-load n_live values that all stay live until stored after the
       * sparse chain (each stored to a distinct offset so RA cannot collapse
       * them into a single running accumulator). */
      nir_def *live[64];
      for (unsigned i = 0; i < n_live; i++) {
         live[i] = nir_load_agx(&b, 1, 32, buf,
                                nir_iadd_imm(&b, tid, 200 + i),
                                .format = PIPE_FORMAT_R32_UINT);
      }

      /* 16 sparse-residency loads whose values are all kept live until the end. */
      nir_def *svals[16];
      for (unsigned i = 0; i < 16; i++) {
         svals[i] = emit_sparse_load_diamond(&b, shared_u, buf,
                                             nir_iadd_imm(&b, tid, i), 32);
      }

      /* Combine sparse results and mix into every pre-loaded live value before
       * storing each one out so all n_live values overlap the sparse chain. */
      nir_def *mix = svals[0];
      for (unsigned i = 1; i < 16; i++)
         mix = nir_ixor(&b, mix, nir_iadd_imm(&b, svals[i], i * 31));

      for (unsigned i = 0; i < n_live; i++) {
         nir_store_agx(&b, nir_ixor(&b, live[i], mix), out,
                       nir_iadd_imm(&b, tid, i),
                       .format = PIPE_FORMAT_R32_UINT);
      }
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   /* Test identical NIR (pass OFF vs ON) across live-register counts spanning
    * below the cliff (24, 28), the 96-half DC boundary, and 104-GPR
    * (1024->896) / 112-GPR (896->832) AGX3B occupancy cliffs. Explicitly track
    * fired vs guarded points so the pass is proven both active below the cliff
    * and protective on it. */
   bool hit_cliff_zone = false;
   unsigned fired_points = 0;
   unsigned guarded_points = 0;
   const unsigned live_counts[] = {24, 28, 32, 36, 38, 40, 44, 48};
   for (unsigned n_live : live_counts) {
      nir_shader *s_tmpl = build_cliff(n_live);
      nir_shader *s_base = nir_shader_clone(NULL, s_tmpl);
      nir_shader *s_cand = nir_shader_clone(NULL, s_tmpl);
      ralloc_free(s_tmpl);
      struct agx_shader_key key_base = agx3b_key();
      key_base.no_coalesce_uniform_ifs = true;
      struct agx_shader_key key_cand = agx3b_key();
      struct agx_shader_part part_base = {};
      struct agx_shader_part part_cand = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
      ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

      unsigned base_occ =
         agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
      unsigned cand_occ =
         agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;

      if (part_base.info.nr_gprs >= 84u && part_base.info.nr_gprs <= 104u &&
          base_occ == 1024u)
         hit_cliff_zone = true;

      const bool fired = part_cand.info.stats.instrs < part_base.info.stats.instrs;
      if (fired) {
         fired_points++;
      } else {
         EXPECT_EQ(part_cand.info.stats.instrs, part_base.info.stats.instrs)
            << "n_live=" << n_live;
         guarded_points++;
      }
      if (n_live <= 28u) {
         EXPECT_TRUE(fired) << "n_live=" << n_live;
      }

      EXPECT_GE(cand_occ, base_occ)
         << "n_live=" << n_live << " base_gprs=" << part_base.info.nr_gprs
         << " cand_gprs=" << part_cand.info.nr_gprs;
      EXPECT_LE(part_cand.info.stats.spills, part_base.info.stats.spills)
         << "n_live=" << n_live;
      EXPECT_LE(part_cand.info.stats.fills, part_base.info.stats.fills)
         << "n_live=" << n_live;
      EXPECT_LE(part_cand.info.scratch_size, part_base.info.scratch_size)
         << "n_live=" << n_live;

      free(part_base.binary);
      free(part_cand.binary);
      ralloc_free(s_base);
      ralloc_free(s_cand);
   }
   EXPECT_TRUE(hit_cliff_zone);
   EXPECT_GE(fired_points, 2u);
   EXPECT_GE(guarded_points, 4u);
}

/* Adversarial Test #1c-mid: Hoisting a Case A `mid` block with a large internal
 * temporary peak (5 vec4 loads = 40 temp halves reduced across distinct loads
 * to 1 scalar live-out = 2 halves) onto `prev_block`'s live-out set (values
 * consumed only inside `if0`'s arm and dead in `mid`) must be refused when the
 * combined `prev_block` peak would cross an occupancy tier or the 96-half DC
 * granule, even though live-out-only cost (`2 * 2 + 2 = 6`) fits headroom. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_CaseAMidInternalPeakDoesNotCrossCliff)
{
   auto build_shader = [](unsigned n_pre_if0) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_case_a_mid_internal_peak");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *vptr[5];
      for (unsigned j = 0; j < 5; j++)
         vptr[j] = nir_load_preamble(&b, 1, 64, .base = (int)(32 + j * 4));

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *desc_flags = nir_load_constant_agx(
         &b, 1, 32, buf, wg_idx,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *has_map = nir_uge_imm(&b, desc_flags, 16);
      nir_def *zero = nir_imm_int(&b, 0);

      /* Values live out of prev_block into if0->then and dead in mid. A side-
       * effecting store prevents pre-pass sinking from moving them into if0. */
      nir_def *pre[64] = {};
      for (unsigned i = 0; i < n_pre_if0; i++) {
         pre[i] = nir_load_agx(&b, 1, 32, buf, nir_iadd_imm(&b, tid, 200 + i),
                               .format = PIPE_FORMAT_R32_UINT);
      }
      nir_store_agx(&b, pre[0], out, nir_iadd_imm(&b, tid, 500),
                    .format = PIPE_FORMAT_R32_UINT);

      /* if0: read-only dont_flatten diamond consuming all pre[0..n_pre_if0-1]
       * in its slow arm, empty fast arm. */
      nir_if *if0 = nir_push_if(&b, has_map);
      if0->control = nir_selection_control_dont_flatten;
      nir_def *sum = pre[0];
      for (unsigned i = 1; i < n_pre_if0; i++)
         sum = nir_ixor(&b, sum, nir_iadd_imm(&b, pre[i], i * 17));
      nir_pop_if(&b, if0);
      nir_def *if0_res = nir_if_phi(&b, sum, zero);

      /* mid: 15 pure read-only instructions (<= MAX_CASE_A_MID_INSTRS = 16).
       * Five vec4 loads (40 temp halves) cross-reduced by 10 scalar ffmas
       * (using direct source swizzles to avoid nir_channel mov bloat) into
       * a single 32-bit scalar live-out (2 halves). */
      nir_def *v[5];
      for (unsigned j = 0; j < 5; j++) {
         v[j] = nir_load_constant_agx(
            &b, 4, 32, vptr[j], tid,
            .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 0, .format = PIPE_FORMAT_R32_UINT,
            .sign_extend = false);
      }
      auto emit_ffma = [&](nir_def *a, uint8_t ca, nir_def *c, uint8_t cc,
                           nir_def *d, uint8_t cd) -> nir_def * {
         nir_alu_instr *alu = nir_alu_instr_create(b.shader, nir_op_ffma);
         alu->src[0].src = nir_src_for_ssa(a);
         alu->src[0].swizzle[0] = ca;
         alu->src[1].src = nir_src_for_ssa(c);
         alu->src[1].swizzle[0] = cc;
         alu->src[2].src = nir_src_for_ssa(d);
         alu->src[2].swizzle[0] = cd;
         nir_def_init(&alu->instr, &alu->def, 1, 32);
         nir_builder_instr_insert(&b, &alu->instr);
         return &alu->def;
      };
      nir_def *a0 = emit_ffma(v[0], 0, v[1], 0, v[2], 0);
      nir_def *a1 = emit_ffma(v[3], 0, v[4], 0, a0, 0);
      nir_def *a2 = emit_ffma(v[0], 1, v[2], 1, v[4], 1);
      nir_def *a3 = emit_ffma(v[1], 1, v[3], 1, a2, 0);
      nir_def *a4 = emit_ffma(v[0], 2, v[3], 2, v[1], 2);
      nir_def *a5 = emit_ffma(v[2], 2, v[4], 2, a4, 0);
      nir_def *a6 = emit_ffma(v[0], 3, v[4], 3, v[3], 3);
      nir_def *a7 = emit_ffma(v[1], 3, v[2], 3, a6, 0);
      nir_def *a8 = emit_ffma(a1, 0, a3, 0, a5, 0);
      nir_def *red = emit_ffma(a7, 0, a8, 0, a0, 0);

      /* if1: read-only dont_flatten sparse-mask diamond consuming `red`. */
      nir_if *if1 = nir_push_if(&b, has_map);
      if1->control = nir_selection_control_dont_flatten;
      nir_def *bmap_ptr = nir_load_preamble(&b, 1, 64, .base = 56);
      nir_def *bmap_word = nir_load_constant_agx(
         &b, 1, 32, bmap_ptr, nir_ushr_imm(&b, tid, 5),
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *bit =
         nir_ishl(&b, nir_imm_int(&b, 1), nir_iand_imm(&b, tid, 31));
      nir_def *res = nir_ine_imm(&b, nir_iand(&b, bmap_word, bit), 0);
      nir_def *masked = nir_bcsel(&b, res, red, nir_imm_int(&b, 0));
      nir_pop_if(&b, if1);
      nir_def *if1_res = nir_if_phi(&b, masked, red);

      nir_store_agx(&b, nir_ixor(&b, if0_res, if1_res), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   /* Low-pressure control: the 15-instr mid is Case-A-eligible and fuses. */
   {
      nir_shader *s_nir = build_shader(4);
      nir_shader *s_base = nir_shader_clone(NULL, s_nir);
      nir_shader *s_cand = nir_shader_clone(NULL, s_nir);

      ASSERT_EQ(count_ifs(s_nir), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_nir));
      nir_validate_shader(s_nir, "case_a_mid_internal_control");
      EXPECT_EQ(count_ifs(s_nir), 1u);

      struct agx_shader_key key_base = agx3b_key();
      key_base.no_coalesce_uniform_ifs = true;
      struct agx_shader_key key_cand = agx3b_key();
      struct agx_shader_part part_base = {};
      struct agx_shader_part part_cand = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
      ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

      unsigned base_occ =
         agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
      unsigned cand_occ =
         agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;
      EXPECT_LT(part_cand.info.stats.instrs, part_base.info.stats.instrs);
      EXPECT_GE(cand_occ, base_occ);
      EXPECT_EQ(part_cand.info.stats.spills, 0u);
      EXPECT_EQ(part_cand.info.scratch_size, 0u);

      free(part_base.binary);
      free(part_cand.binary);
      ralloc_free(s_nir);
      ralloc_free(s_base);
      ralloc_free(s_cand);
   }

   /* High-pressure cliff sweep: at n_pre_if0 = 34, raw NIR arm_peak is ~71
    * halves so live-out-only cost (6) still fits local_pressure_headroom(71)
    * (= 7 below the 96-half DC granule minus reserve/margin), yet hoisting
    * `mid`'s internal temporary peak onto `prev_block`'s live-out set pushes
    * cand_prev_peak past the 96-half DC granule and 104/112-GPR occupancy
    * cliffs, so the dual-peak guard refuses coalescing. Higher sweep points
    * (36, 40, 44, 52) verify refusal and occupancy/spill parity across the
    * 96-half DC granule and 104/112/128-GPR bands both in raw NIR and under
    * full end-to-end AGX3B compilation. */
   for (unsigned n_pre : {34u, 36u, 40u, 44u, 52u}) {
      nir_shader *s_nir = build_shader(n_pre);
      nir_shader *s_base = nir_shader_clone(NULL, s_nir);
      nir_shader *s_cand = nir_shader_clone(NULL, s_nir);

      ASSERT_EQ(count_ifs(s_nir), 2u);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(s_nir))
         << "n_pre=" << n_pre;
      nir_validate_shader(s_nir, "case_a_mid_internal_cliff");
      EXPECT_EQ(count_ifs(s_nir), 2u) << "n_pre=" << n_pre;

      struct agx_shader_key key_base = agx3b_key();
      key_base.no_coalesce_uniform_ifs = true;
      struct agx_shader_key key_cand = agx3b_key();
      struct agx_shader_part part_base = {};
      struct agx_shader_part part_cand = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
      ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

      unsigned base_occ =
         agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
      unsigned cand_occ =
         agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;
      EXPECT_EQ(part_cand.info.stats.instrs, part_base.info.stats.instrs)
         << "n_pre=" << n_pre;
      EXPECT_GE(cand_occ, base_occ)
         << "n_pre=" << n_pre << " base_gprs=" << part_base.info.nr_gprs
         << " cand_gprs=" << part_cand.info.nr_gprs;
      EXPECT_LE(part_cand.info.stats.spills, part_base.info.stats.spills)
         << "n_pre=" << n_pre;
      EXPECT_LE(part_cand.info.stats.fills, part_base.info.stats.fills)
         << "n_pre=" << n_pre;
      EXPECT_LE(part_cand.info.scratch_size, part_base.info.scratch_size)
         << "n_pre=" << n_pre;

      free(part_base.binary);
      free(part_cand.binary);
      ralloc_free(s_nir);
      ralloc_free(s_base);
      ralloc_free(s_cand);
   }
}

/* Adversarial Test #1d: A distant sinkable NIR peak (>= 180 halves before
 * backend scheduling/sinking, landing well below 192 GPRs after RA) MUST NOT
 * bypass the local occupancy-cliff guard on an unrelated sparse chain. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_DistantSinkablePeakDoesNotBypassLocalCliff)
{
   auto build_shader = [](unsigned n_live_local, bool add_distant_peak) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_distant_sinkable_peak");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *desc_flags = nir_load_constant_agx(
         &b, 1, 32, buf, wg_idx,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *shared_u = nir_uge_imm(&b, desc_flags, 16);

      /* Distant sinkable region: 96 independent reorderable loads emitted
       * ahead of their sequential reduction -> NIR live peak >= 192 halves,
       * while backend pressure scheduling reschedules them near their uses so
       * final post-RA nr_gprs stays well below 192. */
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *distant_acc = zero;
      if (add_distant_peak) {
         nir_def *distant_u = nir_ine_imm(
            &b, nir_load_preamble(&b, 1, 32, .base = 28), 0);
         nir_push_if(&b, distant_u);
         nir_def *dvals[96];
         for (unsigned i = 0; i < 96; i++) {
            dvals[i] = nir_load_constant_agx(
               &b, 1, 32, buf, nir_iadd_imm(&b, tid, 400 + i),
               .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                    ACCESS_CAN_SPECULATE),
               .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
         }
         nir_def *dsum = dvals[0];
         for (unsigned i = 1; i < 96; i++)
            dsum = nir_iadd(&b, dsum, dvals[i]);
         nir_pop_if(&b, NULL);
         distant_acc = nir_if_phi(&b, dsum, zero);
      }

      /* Local region near the 96/104-GPR cliff with a 16-load sparse chain. */
      nir_def *live[48];
      for (unsigned i = 0; i < n_live_local; i++) {
         live[i] = nir_load_agx(&b, 1, 32, buf,
                                nir_iadd_imm(&b, tid, 200 + i),
                                .format = PIPE_FORMAT_R32_UINT);
      }

      nir_def *svals[16];
      for (unsigned i = 0; i < 16; i++) {
         svals[i] = emit_sparse_load_diamond(&b, shared_u, buf,
                                             nir_iadd_imm(&b, tid, i), 32);
      }

      nir_def *mix = distant_acc;
      for (unsigned i = 0; i < 16; i++)
         mix = nir_ixor(&b, mix, nir_iadd_imm(&b, svals[i], i * 31));

      for (unsigned i = 0; i < n_live_local; i++) {
         nir_store_agx(&b, nir_ixor(&b, live[i], mix), out,
                       nir_iadd_imm(&b, tid, i),
                       .format = PIPE_FORMAT_R32_UINT);
      }
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   /* Non-vacuous control: with low local pressure (n_live=16), the exact same
    * distant sinkable peak STILL allows the local low-pressure sparse chain to
    * coalesce! */
   {
      nir_shader *s_low = build_shader(16u, true);
      nir_divergence_analysis(s_low);
      EXPECT_EQ(count_ifs(s_low), 17u); /* 1 distant + 16 sparse */
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_low));
      nir_validate_shader(s_low, "after distant-peak low-local coalesce");
      EXPECT_LT(count_ifs(s_low), 17u);
      ralloc_free(s_low);
   }

   /* Cliff-guarded case: n_live=38 puts local_peak right at the 96/104 cliff
    * while the distant block has >= 192 live NIR halves. The local cliff guard
    * MUST remain active (not bypassed) and post-RA occupancy must not drop. */
   nir_shader *s_tmpl = build_shader(38u, true);
   {
      nir_shader *s_nir = nir_shader_clone(NULL, s_tmpl);
      nir_divergence_analysis(s_nir);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(s_nir));
      EXPECT_EQ(count_ifs(s_nir), 17u);
      ralloc_free(s_nir);
   }

   nir_shader *s_base = nir_shader_clone(NULL, s_tmpl);
   nir_shader *s_cand = nir_shader_clone(NULL, s_tmpl);
   ralloc_free(s_tmpl);
   struct agx_shader_key key_base = agx3b_key();
   key_base.no_coalesce_uniform_ifs = true;
   struct agx_shader_key key_cand = agx3b_key();
   struct agx_shader_part part_base = {};
   struct agx_shader_part part_cand = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
   ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

   /* Confirm the distant NIR peak actually sank well below 192 GPRs after RA,
    * proving this shader is NOT at the 192-GPR floor (and would have lost
    * occupancy if the distant NIR peak had bypassed the local cliff guard). */
   EXPECT_LE(part_base.info.nr_gprs, 144u);
   unsigned base_occ =
      agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
   unsigned cand_occ =
      agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;
   EXPECT_GE(cand_occ, base_occ);
   EXPECT_LE(part_cand.info.stats.spills, part_base.info.stats.spills);
   EXPECT_LE(part_cand.info.stats.fills, part_base.info.stats.fills);
   EXPECT_LE(part_cand.info.scratch_size, part_base.info.scratch_size);

   free(part_base.binary);
   free(part_cand.binary);
   ralloc_free(s_base);
   ralloc_free(s_cand);
}

/* Adversarial Test #1e: Pressure folded from an already-fused `if1` (via
 * phis-only, nested bottom-up fusion, or Case B) MUST be preserved when Case A
 * considers hoisting a subsequent load across the fused `if0`. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_FusedHighPressureIfPreventsCaseAHoist)
{
   /* Helper to emit a read-only `if1` arm whose internal peak is ~2*n_arm_live
    * half-registers, returning one 32-bit reduction scalar. */
   auto emit_arm_work = [](nir_builder *b, nir_def *buf, nir_def *tid,
                           unsigned n_arm_live, unsigned off_base) -> nir_def * {
      nir_def *t[48];
      for (unsigned i = 0; i < n_arm_live; i++) {
         t[i] = nir_load_constant_agx(
            b, 1, 32, buf, nir_iadd_imm(b, tid, off_base + i),
            .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      }
      nir_def *acc = t[0];
      for (unsigned i = 1; i < n_arm_live; i++)
         acc = nir_ixor(b, acc, t[i]);
      return acc;
   };

   /* Subcase 1 (Commit 1): if0(low); phis-only; if1(arm_live); load; if2(low).
    * Low arm_live (2): fuses 3 -> 1 (phis-only + Case A hoist).
    * High arm_live (44, ~88 halves): phis-only fuses if0+if1 (3 -> 2), then
    * Case A MUST see if1's folded ~88-half peak and refuse to hoist `load`
    * (stays at 2 ifs). */
   auto build_sibling_phis_only = [&](unsigned arm_live) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_fused_phis_peak");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *u = nir_uge_imm(
         &b,
         nir_load_constant_agx(
            &b, 1, 32, buf, wg_idx,
            .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false),
         16);

      /* if0: low pressure */
      nir_if *if0 = nir_push_if(&b, u);
      if0->control = nir_selection_control_dont_flatten;
      nir_def *t0 = nir_iadd_imm(&b, tid, 1);
      nir_pop_if(&b, if0);
      nir_def *v0 = nir_if_phi(&b, t0, tid);

      /* phis-only mid -> if1: arm_live simultaneous 32-bit loads (~2*arm_live h) */
      nir_if *if1 = nir_push_if(&b, u);
      if1->control = nir_selection_control_dont_flatten;
      nir_def *t1 = emit_arm_work(&b, buf, tid, arm_live, 100);
      nir_pop_if(&b, if1);
      nir_def *v1 = nir_if_phi(&b, t1, tid);

      /* load in mid1 + if2(low): Case A candidate */
      nir_def *v2 = emit_sparse_load_diamond(&b, u, buf, tid, 32);

      nir_store_agx(&b, nir_iadd(&b, nir_iadd(&b, v0, v1), v2), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   {
      nir_shader *s_low = build_sibling_phis_only(2u);
      nir_divergence_analysis(s_low);
      EXPECT_EQ(count_ifs(s_low), 3u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_low));
      nir_validate_shader(s_low, "after sibling phis-only low control");
      EXPECT_EQ(count_ifs(s_low), 1u);
      ralloc_free(s_low);

      nir_shader *s_hi = build_sibling_phis_only(44u);
      nir_shader *s_base = nir_shader_clone(NULL, s_hi);
      nir_shader *s_cand = nir_shader_clone(NULL, s_hi);
      nir_divergence_analysis(s_hi);
      EXPECT_EQ(count_ifs(s_hi), 3u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_hi));
      nir_validate_shader(s_hi, "after sibling phis-only high guard");
      /* if0+if1 fuse via phis-only (3->2), but Case A MUST refuse if2! */
      EXPECT_EQ(count_ifs(s_hi), 2u);
      ralloc_free(s_hi);

      struct agx_shader_key kb = agx3b_key();
      kb.no_coalesce_uniform_ifs = true;
      struct agx_shader_key kc = agx3b_key();
      struct agx_shader_part pb = {}, pc = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_base, &kb, &pb));
      ASSERT_TRUE(agx_compile_shader_nir(s_cand, &kc, &pc));
      unsigned bo = agx_occupancy_for_register_count(pb.info.nr_gprs).max_threads;
      unsigned co = agx_occupancy_for_register_count(pc.info.nr_gprs).max_threads;
      EXPECT_GE(co, bo);
      EXPECT_EQ(pc.info.stats.spills, 0u);
      free(pb.binary);
      free(pc.binary);
      ralloc_free(s_base);
      ralloc_free(s_cand);
   }

   /* Subcase 2 (Commit 1): Nested bottom-up fusion inside outer_if0:
    * outer_if0 { inner_if0(low); phis-only; inner_if1(arm_live); };
    * load; outer_if1(low).
    * Low arm_live (2): inner fuses 2->1 and outer Case A fuses 2->1 (4 -> 2).
    * High arm_live (44): inner fuses 2->1 folding ~88-half peak into surviving
    * inner block, so outer Case A sees it and refuses (4 -> 3). */
   auto build_nested_bottom_up = [&](unsigned arm_live) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_nested_fused_peak");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *u_outer =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 0);
      nir_def *u_inner =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 26), 0);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_if *o0 = nir_push_if(&b, u_outer);
      o0->control = nir_selection_control_dont_flatten;
      {
         nir_if *i0 = nir_push_if(&b, u_inner);
         nir_def *it0 = nir_iadd_imm(&b, tid, 1);
         nir_pop_if(&b, i0);
         nir_def *iv0 = nir_if_phi(&b, it0, tid);

         nir_if *i1 = nir_push_if(&b, u_inner);
         nir_def *it1 = emit_arm_work(&b, buf, tid, arm_live, 100);
         nir_pop_if(&b, i1);
         nir_def *iv1 = nir_if_phi(&b, it1, tid);

         nir_def *sum_in = nir_iadd(&b, iv0, iv1);
         nir_pop_if(&b, o0);
         nir_def *ov0 = nir_if_phi(&b, sum_in, tid);

         nir_def *ov1 = emit_sparse_load_diamond(&b, u_outer, buf, tid, 32);
         nir_store_agx(&b, nir_iadd(&b, ov0, ov1), out, tid,
                       .format = PIPE_FORMAT_R32_UINT);
      }
      return b.shader;
   };

   {
      nir_shader *s_low = build_nested_bottom_up(2u);
      nir_divergence_analysis(s_low);
      EXPECT_EQ(count_ifs(s_low), 4u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_low));
      nir_validate_shader(s_low, "after nested bottom-up low control");
      EXPECT_EQ(count_ifs(s_low), 2u);
      ralloc_free(s_low);

      nir_shader *s_hi = build_nested_bottom_up(44u);
      nir_divergence_analysis(s_hi);
      EXPECT_EQ(count_ifs(s_hi), 4u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_hi));
      nir_validate_shader(s_hi, "after nested bottom-up high guard");
      /* Inner ifs fuse (4->3), outer Case A MUST see folded inner peak and
       * refuse hoisting across outer_if0 (stays at 3 ifs). */
      EXPECT_EQ(count_ifs(s_hi), 3u);
      ralloc_free(s_hi);
   }

   /* Subcase 3 (Commit 2): Sibling Case B small-ALU -> Case A:
    * if0(low); small pure ALU mid (0 escaping); if1(arm_live); load; if2(low).
    * Low arm_live (2): Case B fuses if0+if1 and Case A hoists load (3 -> 1).
    * Boundary arm_live (34, ~75 halves -> headroom ~3): Case B with 0 escaping
    * halves fuses if0+if1 (3 -> 2), then Case A MUST see the folded ~75-half
    * peak (cand_pressure_add=6 > headroom=3) and refuse if2 (stays at 2 ifs). */
   auto build_sibling_case_b = [&](unsigned arm_live) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_fused_case_b_peak");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 0);
      nir_def *tid = nir_load_local_invocation_index(&b);

      /* Two-sided non-trivial if0 so Case A won't take if0+if1 directly. */
      nir_push_if(&b, u);
      nir_def *t0 = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 3), 1);
      nir_push_else(&b, NULL);
      nir_def *e0 = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 5), 2);
      nir_pop_if(&b, NULL);
      nir_def *v0 = nir_if_phi(&b, t0, e0);

      /* Small pure ALU mid depending on v0 (forces Case B, not Case A) with
       * zero escaping halves (only consumed inside if1). */
      nir_def *mid_arg = nir_iadd_imm(&b, v0, 7);

      /* Read-only if1 with arm_live simultaneous loads inside then arm. */
      nir_push_if(&b, u);
      nir_def *t1 = nir_iadd(&b, mid_arg, emit_arm_work(&b, buf, tid, arm_live, 100));
      nir_push_else(&b, NULL);
      nir_def *e1 = nir_iadd_imm(&b, mid_arg, 13);
      nir_pop_if(&b, NULL);
      nir_def *v1 = nir_if_phi(&b, t1, e1);

      /* load in mid1 + read-only if2(low): Case A candidate after if0+if1 fuse. */
      nir_def *v2 = emit_sparse_load_diamond(&b, u, buf, tid, 32);

      nir_store_agx(&b, nir_iadd(&b, v1, v2), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);
      return b.shader;
   };

   {
      nir_shader *s_low = build_sibling_case_b(2u);
      nir_divergence_analysis(s_low);
      EXPECT_EQ(count_ifs(s_low), 3u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_low));
      nir_validate_shader(s_low, "after sibling Case B low control");
      EXPECT_EQ(count_ifs(s_low), 1u);
      ralloc_free(s_low);

      nir_shader *s_hi = build_sibling_case_b(34u);
      nir_divergence_analysis(s_hi);
      EXPECT_EQ(count_ifs(s_hi), 3u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_hi));
      nir_validate_shader(s_hi, "after sibling Case B high guard");
      /* Case B fuses if0+if1 (3->2), then Case A MUST refuse if2! */
      EXPECT_EQ(count_ifs(s_hi), 2u);
      ralloc_free(s_hi);
   }
}

/* Verify selection control reconciliation: dont_flatten always wins, matching
 * controls stay preserved, and a `flatten` hint never spreads to a `none`
 * partner when merged. */
TEST_F(AgxCoalesceUniformIfs, SelectionControlReconciliation)
{
   auto merge_controls = [](nir_selection_control c0,
                            nir_selection_control c1) -> nir_selection_control {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sel_ctrl_reconcile");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 0);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_if *if0 = nir_push_if(&b, u);
      if0->control = c0;
      nir_def *t0 = nir_iadd_imm(&b, tid, 1);
      nir_pop_if(&b, if0);
      nir_def *v0 = nir_if_phi(&b, t0, tid);

      nir_if *if1 = nir_push_if(&b, u);
      if1->control = c1;
      nir_def *t1 = nir_load_constant_agx(
         &b, 1, 32, buf, tid,
         .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
         .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, if1);
      nir_def *v1 = nir_if_phi(&b, t1, tid);

      nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sel ctrl reconcile");
      EXPECT_EQ(count_ifs(b.shader), 1u);

      nir_selection_control res = nir_selection_control_none;
      foreach_list_typed(nir_cf_node, n, node, &b.impl->body) {
         if (n->type == nir_cf_node_if) {
            res = nir_cf_node_as_if(n)->control;
            break;
         }
      }
      ralloc_free(b.shader);
      return res;
   };

   EXPECT_EQ(merge_controls(nir_selection_control_flatten,
                            nir_selection_control_none),
             nir_selection_control_none);
   EXPECT_EQ(merge_controls(nir_selection_control_none,
                            nir_selection_control_flatten),
             nir_selection_control_none);
   EXPECT_EQ(merge_controls(nir_selection_control_flatten,
                            nir_selection_control_flatten),
             nir_selection_control_flatten);
   EXPECT_EQ(merge_controls(nir_selection_control_flatten,
                            nir_selection_control_dont_flatten),
             nir_selection_control_dont_flatten);
   EXPECT_EQ(merge_controls(nir_selection_control_dont_flatten,
                            nir_selection_control_flatten),
             nir_selection_control_dont_flatten);
}

/* Adversarial Test #1c: Pressure-gated Case B MUST refuse to fuse two-sided
 * store dispatches when shader live pressure is already near the spill guard
 * (>= 174 half-registers, 168-half NIR live cutoff), while still fusing the
 * exact same pattern under low live register pressure. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_CaseBRefusedUnderHighSpillPressure)
{
   auto build_case_b_pressure = [](unsigned n_live) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_case_b_pressure");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *live[96];
      for (unsigned i = 0; i < n_live; i++) {
         live[i] = nir_load_agx(&b, 1, 32, buf,
                                nir_iadd_imm(&b, tid, 100 + i),
                                .format = PIPE_FORMAT_R32_UINT);
      }

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_def *coord1 = nir_iadd_imm(&b, tid, 1);

      nir_push_if(&b, u);
      nir_store_agx(&b, coord1, outA, coord1, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, coord1, outB, coord1, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      for (unsigned i = 0; i < n_live; i++) {
         nir_store_agx(&b, live[i], outA, nir_iadd_imm(&b, tid, 10 + i),
                       .format = PIPE_FORMAT_R32_UINT);
      }
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   /* Verify three regimes cleanly:
    * 1) Low pressure (n_live = 0): fuses (2 -> 1).
    * 2) Occupancy-cliff guard just below 160 GPRs (n_live = 72): refuses.
    * 3) Exact single-value transition across the top ceiling
    *    (MIN2(184 - 12, 174) - 6 = 166 NIR live halves): consecutive n_live
    *    values cross cleanly from fuse (2 -> 1) to refuse (2 -> 2). */
   {
      nir_shader *s_low = build_case_b_pressure(0u);
      nir_divergence_analysis(s_low);
      EXPECT_EQ(count_ifs(s_low), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_low));
      nir_validate_shader(s_low, "after low-pressure Case B fuse");
      EXPECT_EQ(count_ifs(s_low), 1u);
      ralloc_free(s_low);

      nir_shader *s_occ = build_case_b_pressure(72u);
      nir_divergence_analysis(s_occ);
      EXPECT_EQ(count_ifs(s_occ), 2u);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(s_occ));
      EXPECT_EQ(count_ifs(s_occ), 2u);
      ralloc_free(s_occ);
   }

   unsigned last_fused = 0;
   unsigned first_refused = 0;
   for (unsigned n_live : {77u, 78u, 79u, 80u, 81u, 82u, 90u}) {
      nir_shader *s = build_case_b_pressure(n_live);
      nir_divergence_analysis(s);
      EXPECT_EQ(count_ifs(s), 2u);
      bool prog = agx_nir_opt_coalesce_uniform_ifs(s);
      nir_validate_shader(s, "after Case B spill-guard pressure check");
      if (prog) {
         EXPECT_EQ(count_ifs(s), 1u) << "n_live=" << n_live;
         EXPECT_EQ(first_refused, 0u) << "non-monotonic cutoff at n_live=" << n_live;
         last_fused = n_live;
      } else {
         EXPECT_EQ(count_ifs(s), 2u) << "n_live=" << n_live;
         if (first_refused == 0)
            first_refused = n_live;
      }
      ralloc_free(s);
   }
   /* Must fuse right below the ceiling and refuse immediately at/above it. */
   EXPECT_GE(last_fused, 77u);
   EXPECT_LE(first_refused, 82u);
   EXPECT_EQ(first_refused, last_fused + 1u);
}

/* Adversarial Test #2: Aliasing store-load interleaving and barriers MUST NOT
 * be reordered across uniform ifs. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_AliasingStoreLoadAndBarrierRefused)
{
   /* 2a: if_0 contains a store_agx; mid_0 contains a potentially aliasing
    * load_agx -> MUST NOT hoist load_agx across if_0! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_store_in_if_load_in_mid");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, buf, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* Potentially aliases buf[tid]! */
      nir_def *loaded =
         nir_load_agx(&b, 1, 32, buf, nir_iadd_imm(&b, tid, 0),
                      .format = PIPE_FORMAT_R32_UINT);

      nir_push_if(&b, u);
      nir_store_agx(&b, loaded, out, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }

   /* 2b: mid_0 contains a store_agx between two read-only sparse ifs -> MUST
    * NOT coalesce across store_agx! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_store_in_mid");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *v0 = emit_sparse_load_diamond(&b, u, buf, tid, 32);
      nir_store_agx(&b, v0, buf, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_def *v1 = emit_sparse_load_diamond(&b, u, buf, tid, 32);
      nir_store_agx(&b, v1, buf, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }

   /* 2c: mid_0 contains a workgroup barrier -> MUST NOT coalesce across it! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_barrier_in_mid");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *v0 = emit_sparse_load_diamond(&b, u, buf, tid, 32);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *v1 = emit_sparse_load_diamond(&b, u, buf, tid, 32);
      nir_store_agx(&b, nir_iadd(&b, v0, v1), buf, tid,
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }
}

/* Adversarial Test #3: Exact cutoff on both sides of MAX_CASE_B_MID_INSTRS (8):
 * 8 pure cloneable ALU instrs in mid fuse (2->1); 9 pure ALU instrs refuse (2->2). */
TEST_F(AgxCoalesceUniformIfs, Adversarial_LargeMidRefusesCaseBDuplication)
{
   auto run_mid_n = [](unsigned n_alu) -> bool {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_mid_cutoff_case_b");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *tid = nir_load_local_invocation_index(&b);

      /* >= 4 instructions across arms so medium-mid heuristic permits 5..8. */
      nir_push_if(&b, u);
      nir_def *a0 = nir_iadd_imm(&b, tid, 11);
      nir_store_agx(&b, a0, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_def *b0 = nir_iadd_imm(&b, tid, 22);
      nir_store_agx(&b, b0, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* Exactly n_alu pure ALU ops in mid (load_consts hoist free). */
      nir_def *x = tid;
      for (unsigned i = 0; i < n_alu; i++)
         x = nir_iadd_imm(&b, x, i + 1);

      nir_push_if(&b, u);
      nir_store_agx(&b, x, outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, x, outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      bool prog = agx_nir_opt_coalesce_uniform_ifs(b.shader);
      nir_validate_shader(b.shader, "after Case B mid-instr cutoff");
      EXPECT_EQ(count_ifs(b.shader), prog ? 1u : 2u);
      ralloc_free(b.shader);
      return prog;
   };

   EXPECT_TRUE(run_mid_n(8));
   EXPECT_FALSE(run_mid_n(9));
   EXPECT_FALSE(run_mid_n(12));
}

/* Adversarial Test #4: Divergent conditions MUST NEVER be coalesced. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_DivergentConditionNeverCoalesced)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "adv_divergent_cond");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *div_cond = nir_ult_imm(&b, tid, 16);

   /* Both one-sided sparse and two-sided store shapes with divergent condition. */
   nir_def *v0 = emit_sparse_load_diamond(&b, div_cond, buf, tid, 32);
   nir_def *v1 = emit_sparse_load_diamond(&b, div_cond, buf,
                                          nir_iadd_imm(&b, tid, 1), 32);

   nir_push_if(&b, div_cond);
   nir_store_agx(&b, v0, out, tid, .format = PIPE_FORMAT_R32_UINT);
   nir_push_else(&b, NULL);
   nir_store_agx(&b, v1, out, tid, .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, div_cond);
   nir_store_agx(&b, v1, out, nir_iadd_imm(&b, tid, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_push_else(&b, NULL);
   nir_store_agx(&b, v0, out, nir_iadd_imm(&b, tid, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(div_cond->divergent);
   EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   EXPECT_EQ(count_ifs(b.shader), 4u);

   ralloc_free(b.shader);
}

/* Adversarial Test #5: Concrete semantic equivalence for BOTH sparse active
 * (u == true) AND non-sparse fast path (u == false), plus dont_flatten
 * preservation. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_SparseTrueAndFalseSemanticEquivalence)
{
   /* Build a shader whose 4 sparse checks have deterministic inputs:
    * - raw values = [0x11, 0x22, 0x33, 0x44]
    * - residency bitmap = 0b0101 (elements 0 and 2 resident; 1 and 3 unbound -> 0)
    * - output = (v0 << 0) ^ (v1 << 8) ^ (v2 << 16) ^ (v3 << 24)
    * Expected when u == true  (sparse): 0x00330011
    * Expected when u == false (dense):  0x44332211 */
   auto eval_with_u = [](bool run_pass, bool u_const) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sparse_equiv");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *u_src = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);
      nir_def *bmap_word = nir_imm_int(&b, 0x5u); /* bits 0 and 2 set */
      const uint32_t raws[4] = {0x11u, 0x22u, 0x33u, 0x44u};
      nir_def *vals[4];

      for (unsigned i = 0; i < 4; i++) {
         nir_def *raw = nir_iadd_imm(&b, nir_imm_int(&b, raws[i]), 0);
         nir_if *nif = nir_push_if(&b, u_src);
         nif->control = nir_selection_control_dont_flatten;
         nir_def *bit = nir_imm_int(&b, 1u << i);
         nir_def *res = nir_ine_imm(&b, nir_iand(&b, bmap_word, bit), 0);
         nir_def *masked = nir_bcsel(&b, res, raw, nir_imm_int(&b, 0));
         nir_pop_if(&b, nif);
         vals[i] = nir_if_phi(&b, masked, raw);
      }

      nir_def *packed = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; i++)
         packed = nir_ior(&b, packed, nir_ishl_imm(&b, vals[i], i * 8));
      nir_store_agx(&b, packed, out, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      if (run_pass) {
         EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
         nir_validate_shader(b.shader, "after equiv coalesce");
         unsigned df = 0;
         EXPECT_EQ(count_ifs(b.shader, &df), 1u);
         EXPECT_EQ(df, 1u);
      }

      /* Specialize u_src to concrete boolean u_const and fold completely. */
      nir_builder b2 = nir_builder_at(nir_before_impl(b.impl));
      nir_def *c = nir_imm_bool(&b2, u_const);
      nir_def_rewrite_uses(u_src, c);
      for (unsigned iter = 0; iter < 4; iter++) {
         nir_opt_constant_folding(b.shader);
         nir_opt_dead_cf(b.shader);
         nir_opt_copy_prop(b.shader);
         nir_opt_remove_phis(b.shader);
         nir_opt_algebraic(b.shader);
         nir_opt_dce(b.shader);
      }
      nir_validate_shader(b.shader, "after concrete fold");

      /* Extract the constant value written to store_agx. */
      uint32_t result = 0xdeadbeefu;
      bool found = false;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_agx) {
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               EXPECT_TRUE(nir_src_is_const(st->src[0]));
               result = nir_src_as_uint(st->src[0]);
               found = true;
            }
         }
      }
      EXPECT_TRUE(found);
      ralloc_free(b.shader);
      return result;
   };

   EXPECT_EQ(eval_with_u(false, true), 0x00330011u);
   EXPECT_EQ(eval_with_u(true, true), 0x00330011u);
   EXPECT_EQ(eval_with_u(false, false), 0x44332211u);
   EXPECT_EQ(eval_with_u(true, false), 0x44332211u);
}

/* Adversarial Test #6: Case B must hoist escaping load_const / load_preamble /
 * pre-if0 bindless_image_agx before if0 (never wrapping them in merge phis,
 * which would break constant-only ALU operands like ubfe.src[2] and chased
 * bindless handles) and must refuse Case B if an if0-dependent bindless handle
 * would escape as a phi. */
TEST_F(AgxCoalesceUniformIfs, Adversarial_CaseBHoistsConstsAndBindlessHandles)
{
   /* Subcase 1: Escaping load_const feeding ubfe.src[2] + load_preamble +
    * pre-if0 bindless_image_agx across Case B fusion compiles cleanly to AGX3B. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_case_b_const_ubfe");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* mid_0 contains escaping load_const (for ubfe.src[2]), load_preamble,
       * and a pre-if0 bindless_image_agx alongside a small pure ALU op. */
      nir_def *bits = nir_imm_int(&b, 14);
      nir_def *p = nir_load_preamble(&b, 1, 32, .base = 30);
      nir_def *handle = nir_bindless_image_agx(&b, p);
      nir_def *coord1 = nir_iadd(&b, tid, p);

      nir_push_if(&b, u);
      nir_store_agx(&b, nir_ubfe(&b, coord1, nir_imm_int(&b, 0), bits), outA,
                    coord1, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, nir_ubfe(&b, coord1, nir_imm_int(&b, 2), bits), outB,
                    coord1, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* Use escaping `bits` in ubfe.src[2], `p`, and `handle` after the fused
       * if. Verify all three are hoisted before if0 (not turned into phis). */
      nir_def *ext = nir_ubfe(&b, nir_iadd(&b, tid, p), nir_imm_int(&b, 1), bits);
      nir_def *h_copy = nir_mov(&b, handle);
      nir_store_agx(&b, nir_iadd(&b, ext, h_copy), outA,
                    nir_iadd_imm(&b, tid, 2), .format = PIPE_FORMAT_R32_UINT);
      b.shader->info.io_lowered = true;

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after case B const/handle hoist");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      EXPECT_EQ(nir_def_instr(bits)->block, nir_start_block(b.impl));
      EXPECT_EQ(nir_def_instr(p)->block, nir_start_block(b.impl));
      EXPECT_EQ(nir_def_instr(handle)->block, nir_start_block(b.impl));

      /* Remove unused handle use before backend compile (bindless_image_agx is
       * only valid as an image_op source in AGX backend, not as an ALU input),
       * while keeping the escaping ubfe(bits) and load_preamble(p) live! */
      b.cursor = nir_before_instr(nir_def_instr(h_copy));
      nir_def_rewrite_uses(h_copy, nir_imm_int(&b, 0));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "before AGX3B compile");

      struct agx_shader_key key = agx3b_key();
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Subcase 2: bindless_image_agx depending on if0's merge phi AND escaping
    * past if1 MUST refuse Case B fusion so no merge phi wraps a chased handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_case_b_dep_handle_refuse");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_def *idx_t = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_def *idx_e = nir_load_preamble(&b, 1, 32, .base = 30);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      nir_def *idx = nir_if_phi(&b, idx_t, idx_e);

      nir_def *dep_handle = nir_bindless_image_agx(&b, idx);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_store_agx(&b, dep_handle, outA,
                    nir_iadd_imm(&b, tid, 2), .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }
}

/* Adversarial Test #7: Two-source bindless_sampler_agx(offset, index) must
 * check BOTH src[0] AND src[1] before hoisting into `pre`! */
TEST_F(AgxCoalesceUniformIfs, Adversarial_BindlessSamplerTwoSourceDominance)
{
   /* Subcase A: src[0] pre-if0, src[1] defined by mid ALU, non-escaping.
    * Must clone BOTH idx and bindless_sampler_agx into both arms (NEVER hoist
    * bindless_sampler_agx to pre before idx). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sampler_src1_mid_clone");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *pre_off = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_def *idx16 = nir_u2u16(&b, tid);
      nir_def *smp = nir_bindless_sampler_agx(&b, pre_off, idx16, .desc_set = 0);

      nir_push_if(&b, u);
      nir_store_agx(&b, nir_u2u32(&b, smp), outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, nir_u2u32(&b, smp), outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sampler src1 mid clone");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      /* Cloned into both arms, zero instances hoisted into start block. */
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_bindless_sampler_agx),
                2u);
      nir_foreach_instr(instr, nir_start_block(b.impl)) {
         if (instr->type == nir_instr_type_intrinsic) {
            EXPECT_NE(nir_instr_as_intrinsic(instr)->intrinsic,
                      nir_intrinsic_bindless_sampler_agx);
         }
      }
      ralloc_free(b.shader);
   }

   /* Subcase B: src[1] defined by mid ALU AND bindless_sampler_agx escapes
    * past if1 -> MUST refuse Case B (no illegal hoist, no merge phi). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sampler_src1_mid_escape");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *pre_off = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_def *idx16 = nir_u2u16(&b, tid);
      nir_def *smp = nir_bindless_sampler_agx(&b, pre_off, idx16, .desc_set = 0);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_store_agx(&b, nir_u2u32(&b, smp), outA, nir_iadd_imm(&b, tid, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sampler src1 mid escape refuse");
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }

   /* Subcase C: src[1] is an if0 merge phi AND bindless_sampler_agx escapes
    * past if1 -> MUST refuse Case B. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sampler_src1_phi_escape");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *pre_off = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_def *idx_t = nir_imm_intN_t(&b, 3, 16);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_def *idx_e = nir_imm_intN_t(&b, 7, 16);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      nir_def *idx16 = nir_if_phi(&b, idx_t, idx_e);

      nir_def *smp = nir_bindless_sampler_agx(&b, pre_off, idx16, .desc_set = 0);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_store_agx(&b, nir_u2u32(&b, smp), outA, nir_iadd_imm(&b, tid, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sampler src1 phi escape refuse");
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }

   /* Subcase D: Pre-if0 bindless_sampler_agx in Case A mid hoists cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sampler_case_a_hoist");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *has_map =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *pre_off = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *pre_idx = nir_imm_intN_t(&b, 5, 16);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *v0 = emit_sparse_load_diamond(&b, has_map, buf, tid, 32);
      nir_def *smp =
         nir_bindless_sampler_agx(&b, pre_off, pre_idx, .desc_set = 0);
      nir_def *v1 = emit_sparse_load_diamond(&b, has_map, buf,
                                             nir_iadd_imm(&b, tid, 1), 32);
      nir_store_agx(&b, nir_iadd(&b, nir_iadd(&b, v0, v1), nir_u2u32(&b, smp)),
                    out, tid, .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sampler case A hoist");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      EXPECT_EQ(nir_def_instr(smp)->block, nir_start_block(b.impl));
      ralloc_free(b.shader);
   }

   /* Subcase E: Case B hoists bindless_sampler_agx(pre_off, pre_idx) cleanly
    * before if0 when BOTH sources predate if0, even when it escapes past if1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv_sampler_case_b_hoist");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
      nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *pre_off = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *pre_idx = nir_imm_intN_t(&b, 5, 16);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_if(&b, u);
      nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      nir_def *smp =
         nir_bindless_sampler_agx(&b, pre_off, pre_idx, .desc_set = 0);

      nir_push_if(&b, u);
      nir_store_agx(&b, nir_u2u32(&b, smp), outA, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_store_agx(&b, nir_u2u32(&b, smp), outB, nir_iadd_imm(&b, tid, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* Escaping use after if1 proves smp was hoisted to pre (not phi'd). */
      nir_store_agx(&b, nir_u2u32(&b, smp), outA, nir_iadd_imm(&b, tid, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after sampler case B hoist");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_bindless_sampler_agx),
                1u);
      EXPECT_EQ(nir_def_instr(smp)->block, nir_start_block(b.impl));
      ralloc_free(b.shader);
   }
}

/* Adversarial Test #8: Fragment shader sparse buffer coalescing + full AGX3B
 * backend A/B compile check (non-compute stage coverage). */
TEST_F(AgxCoalesceUniformIfs, FragmentShader_SparseBufferCoalesceAndCompile)
{
   auto build_fs = []() -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_sparse_4");
      b.shader->info.internal = false;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *shared_u =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *coord = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));

      nir_def *vals[4];
      for (unsigned i = 0; i < 4; i++) {
         vals[i] = emit_sparse_load_diamond(&b, shared_u, buf,
                                            nir_iadd_imm(&b, coord, i), 32);
      }

      nir_def *rgba = nir_u2f32(&b, nir_vec4(&b, vals[0], vals[1], vals[2], vals[3]));
      nir_store_local_pixel_agx(&b, rgba, nir_imm_intN_t(&b, 0xFF, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.io_lowered = true;
      return b.shader;
   };

   nir_shader *s_tmpl = build_fs();
   nir_shader *s_nir = nir_shader_clone(NULL, s_tmpl);
   nir_divergence_analysis(s_nir);
   EXPECT_EQ(count_ifs(s_nir), 4u);
   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(s_nir));
   nir_validate_shader(s_nir, "after fs sparse coalesce");
   unsigned df = 0;
   EXPECT_EQ(count_ifs(s_nir, &df), 1u);
   EXPECT_EQ(df, 1u);
   ralloc_free(s_nir);

   /* True identical-NIR AGX3B post-RA A/B comparison (pass OFF vs ON). */
   nir_shader *s_base = nir_shader_clone(NULL, s_tmpl);
   nir_shader *s_cand = nir_shader_clone(NULL, s_tmpl);
   ralloc_free(s_tmpl);
   struct agx_shader_key key_base = agx3b_key();
   key_base.no_coalesce_uniform_ifs = true;
   struct agx_shader_key key_cand = agx3b_key();
   struct agx_shader_part part_base = {};
   struct agx_shader_part part_cand = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
   ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

   unsigned base_occ =
      agx_occupancy_for_register_count(part_base.info.nr_gprs).max_threads;
   unsigned cand_occ =
      agx_occupancy_for_register_count(part_cand.info.nr_gprs).max_threads;
   EXPECT_LT(part_cand.info.stats.instrs, part_base.info.stats.instrs);
   EXPECT_GE(cand_occ, base_occ);
   EXPECT_EQ(part_cand.info.stats.spills, 0u);
   EXPECT_EQ(part_cand.info.scratch_size, 0u);

   free(part_base.binary);
   free(part_cand.binary);
   ralloc_free(s_base);
   ralloc_free(s_cand);
}

/* Adversarial Test #9: 128-if long-chain stress test verifying O(N) runtime
 * (no quadratic arm rescanning) and bounded batching. */
TEST_F(AgxCoalesceUniformIfs, Stress_LongChain128UniformIfsLinearTime)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "stress_128_chain");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *bufA = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *bufB = nir_load_preamble(&b, 1, 64, .base = 24);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 28);
   nir_def *tid = nir_load_local_invocation_index(&b);

   /* 128 read-only two-sided uniform ifs with small pure mid ALU — exercises
    * the exact worst case that would be quadratic if try_case_a_batch rescanned
    * the growing if0 arms on every Case B fusion. */
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 128; i++) {
      nir_def *coord = nir_iadd_imm(&b, tid, i);
      nir_push_if(&b, u);
      nir_def *t = nir_load_constant_agx(
         &b, 1, 32, bufA, coord,
         .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
         .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(&b, NULL);
      nir_def *e = nir_load_constant_agx(
         &b, 1, 32, bufB, coord,
         .access = (enum gl_access_qualifier)ACCESS_CAN_SPECULATE,
         .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      acc = nir_iadd(&b, acc, nir_if_phi(&b, t, e));
   }
   nir_store_agx(&b, acc, out, tid, .format = PIPE_FORMAT_R32_UINT);

   nir_divergence_analysis(b.shader);
   EXPECT_EQ(count_ifs(b.shader), 128u);

   /* Round 1: per-round MAX_CASE_B_BATCH_IFS=8 cap reduces 128 -> 16. */
   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   nir_validate_shader(b.shader, "after 128-if round 1");
   EXPECT_EQ(count_ifs(b.shader), 16u);

   /* Rounds 2..3 (matching agx_compile_backend_once): low-pressure scalar
    * accumulator collapses 16 -> 2 -> 1 cleanly with valid SSA dominance. */
   const unsigned expected_after_round[2] = {2u, 1u};
   for (unsigned r = 0; r < 2; r++) {
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_remove_phis(b.shader);
      nir_opt_dce(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_divergence_analysis(b.shader);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after 128-if multi-round coalesce");
      EXPECT_EQ(count_ifs(b.shader), expected_after_round[r]);
   }
   /* No quadratic duplication: 256 original loads remain 256 loads. */
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_constant_agx), 256u);

   ralloc_free(b.shader);
}

/* Verify non-AGX3B targets (AGX2 M1/M2 and AGX3C M5) skip the AGX3B-tuned
 * coalescing pass so their output is bit-identical with or without the pass
 * enabled, while the exact same shader coalesces on AGX3B. */
TEST_F(AgxCoalesceUniformIfs, NonAgx3bTargetsSkipPass)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "non_agx3b_skip_check");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;

   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *wg_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *desc_flags = nir_load_constant_agx(
      &b, 1, 32, buf, wg_idx,
      .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
   nir_def *has_map = nir_uge_imm(&b, desc_flags, 16);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 4; i++) {
      nir_def *v =
         emit_sparse_load_diamond(&b, has_map, buf, nir_iadd_imm(&b, tid, i), 32);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_agx(&b, acc, out, tid, .format = PIPE_FORMAT_R32_UINT);
   b.shader->info.io_lowered = true;

   /* Non-vacuous check: the exact same shader triggers coalescing on AGX3B. */
   nir_shader *s_a3_base = nir_shader_clone(NULL, b.shader);
   nir_shader *s_a3_cand = nir_shader_clone(NULL, b.shader);
   struct agx_shader_key k_a3_base = agx3b_key();
   k_a3_base.no_coalesce_uniform_ifs = true;
   struct agx_shader_key k_a3_cand = agx3b_key();
   struct agx_shader_part p_a3_base = {};
   struct agx_shader_part p_a3_cand = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_a3_base, &k_a3_base, &p_a3_base));
   ASSERT_TRUE(agx_compile_shader_nir(s_a3_cand, &k_a3_cand, &p_a3_cand));
   EXPECT_LT(p_a3_cand.info.stats.instrs, p_a3_base.info.stats.instrs);
   free(p_a3_base.binary);
   free(p_a3_cand.binary);
   ralloc_free(s_a3_base);
   ralloc_free(s_a3_cand);

   /* On AGX2 (M1/M2) and AGX3C (M5), the pass is skipped -> bit-identical. */
   for (struct agx_shader_key key_cand : {agx2_key(), agx3c_key()}) {
      nir_shader *s_base = nir_shader_clone(NULL, b.shader);
      nir_shader *s_cand = nir_shader_clone(NULL, b.shader);
      struct agx_shader_key key_base = key_cand;
      key_base.no_coalesce_uniform_ifs = true;
      struct agx_shader_part part_base = {};
      struct agx_shader_part part_cand = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_base, &key_base, &part_base));
      ASSERT_TRUE(agx_compile_shader_nir(s_cand, &key_cand, &part_cand));

      EXPECT_EQ(part_cand.info.stats.instrs, part_base.info.stats.instrs)
         << "encoding=" << key_cand.dev.encoding;
      EXPECT_EQ(part_cand.info.nr_gprs, part_base.info.nr_gprs)
         << "encoding=" << key_cand.dev.encoding;
      EXPECT_EQ(part_cand.info.binary_size, part_base.info.binary_size)
         << "encoding=" << key_cand.dev.encoding;
      if (part_base.info.binary_size > 0) {
         EXPECT_EQ(memcmp(part_base.binary, part_cand.binary,
                          part_base.info.binary_size), 0)
            << "encoding=" << key_cand.dev.encoding;
      }

      free(part_base.binary);
      free(part_cand.binary);
      ralloc_free(s_base);
      ralloc_free(s_cand);
   }

   ralloc_free(b.shader);
}

struct alloc_fail_state {
   unsigned target;
   unsigned calls;
};

static bool
fail_on_nth_alloc(void *data)
{
   struct alloc_fail_state *st = static_cast<struct alloc_fail_state *>(data);
   st->calls++;
   return st->target > 0 && st->calls == st->target;
}

/* Verify every allocation in the live-pressure path (mem_ctx, out_halves,
 * peak_halves, defs, walk.live) bails out cleanly with no crash, no leak, and
 * untouched valid NIR on OOM, and succeeds once all 5 sites allocate. */
TEST_F(AgxCoalesceUniformIfs, OomBailout_AllFiveLivePressureAllocSites)
{
   auto build_pair = []() -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "oom_pair");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *has_map =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_def *v0 = emit_sparse_load_diamond(&b, has_map, buf, tid, 32);
      nir_def *v1 = emit_sparse_load_diamond(&b, has_map, buf,
                                             nir_iadd_imm(&b, tid, 1), 32);
      nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);
      nir_divergence_analysis(b.shader);
      return b.shader;
   };

   for (unsigned site = 1; site <= 5; site++) {
      nir_shader *s = build_pair();
      struct alloc_fail_state st = {.target = site, .calls = 0};
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs_with_alloc_hook(
         s, fail_on_nth_alloc, &st))
         << "expected clean OOM bailout at site " << site;
      EXPECT_EQ(st.calls, site) << "failed to stop at site " << site;
      nir_validate_shader(s, "after OOM bailout");
      EXPECT_EQ(count_ifs(s), 2u);
      ralloc_free(s);
   }

   /* Control: with no forced OOM, all 5 sites run and the pair coalesces. */
   nir_shader *s_ok = build_pair();
   struct alloc_fail_state st_ok = {.target = 0, .calls = 0};
   EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs_with_alloc_hook(
      s_ok, fail_on_nth_alloc, &st_ok));
   EXPECT_EQ(st_ok.calls, 5u);
   nir_validate_shader(s_ok, "after OOM control run");
   EXPECT_EQ(count_ifs(s_ok), 1u);
   ralloc_free(s_ok);
}

/* Verify shaders with only divergent adjacent same-condition ifs bail out in
 * the pre-scan without allocating or running estimate_live_pressure(), while
 * uniform adjacent ifs nested inside a divergent outer if still coalesce. */
TEST_F(AgxCoalesceUniformIfs, ColdBailout_DivergentOnlySkipsLivePressure)
{
   /* Subcase 1 & 2: divergent-only with valid and invalid divergence metadata. */
   for (bool precompute_div : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "divergent_only_bailout");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);

      nir_def *v0 = emit_sparse_load_diamond(&b, div_cond, buf, tid, 32);
      nir_def *v1 = emit_sparse_load_diamond(&b, div_cond, buf,
                                             nir_iadd_imm(&b, tid, 1), 32);
      nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                    .format = PIPE_FORMAT_R32_UINT);

      if (precompute_div)
         nir_divergence_analysis(b.shader);

      struct alloc_fail_state st = {.target = 1, .calls = 0};
      EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs_with_alloc_hook(
         b.shader, fail_on_nth_alloc, &st))
         << "precompute_div=" << precompute_div;
      EXPECT_EQ(st.calls, 0u)
         << "divergent-only shader should skip live-pressure estimation";
      EXPECT_EQ(count_ifs(b.shader), 2u);
      nir_validate_shader(b.shader, "after divergent-only bailout");
      ralloc_free(b.shader);
   }

   /* Subcase 3: adjacent uniform ifs nested inside a divergent outer if must
    * still be discovered by the pre-scan and coalesced. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "uniform_inside_divergent");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *has_map =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);

      nir_push_if(&b, div_cond);
      {
         nir_def *v0 = emit_sparse_load_diamond(&b, has_map, buf, tid, 32);
         nir_def *v1 = emit_sparse_load_diamond(&b, has_map, buf,
                                                nir_iadd_imm(&b, tid, 1), 32);
         nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                       .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 3u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after uniform inside divergent");
      EXPECT_EQ(count_ifs(b.shader), 2u);
      ralloc_free(b.shader);
   }

   /* Subcase 4: adjacent uniform ifs nested inside a loop must still be
    * discovered by the pre-scan and coalesced. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "uniform_inside_loop");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *has_map =
         nir_uge_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 16);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_push_loop(&b);
      {
         nir_def *v0 = emit_sparse_load_diamond(&b, has_map, buf, tid, 32);
         nir_def *v1 = emit_sparse_load_diamond(&b, has_map, buf,
                                                nir_iadd_imm(&b, tid, 1), 32);
         nir_store_agx(&b, nir_iadd(&b, v0, v1), out, tid,
                       .format = PIPE_FORMAT_R32_UINT);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, NULL);

      nir_divergence_analysis(b.shader);
      EXPECT_EQ(count_ifs(b.shader), 2u);
      EXPECT_TRUE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
      nir_validate_shader(b.shader, "after uniform inside loop");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      ralloc_free(b.shader);
   }
}

/* Verify can_fuse_case_b() is self-contained for standalone callers: if `after`
 * still holds an uncleaned trivial phi(h, h) of a mid-cloned bindless handle
 * (not yet stripped by nir_opt_remove_phis), Case B refuses fusion rather than
 * materializing phi(t_h, e_h). */
TEST_F(AgxCoalesceUniformIfs,
       Adversarial_CaseBRefusesUncleanedTrivialPhiOfBindlessHandle)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "case_b_uncleaned_bindless_phi");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *u = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *outA = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *outB = nir_load_preamble(&b, 1, 64, .base = 24);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_push_if(&b, u);
   nir_store_agx(&b, tid, outA, tid, .format = PIPE_FORMAT_R32_UINT);
   nir_def *idx_t = nir_imm_intN_t(&b, 1, 16);
   nir_push_else(&b, NULL);
   nir_store_agx(&b, tid, outB, tid, .format = PIPE_FORMAT_R32_UINT);
   nir_def *idx_e = nir_imm_intN_t(&b, 2, 16);
   nir_pop_if(&b, NULL);

   /* Handle depends on if0's merge phi -> cannot hoist before if0. */
   nir_def *idx_phi = nir_if_phi(&b, idx_t, idx_e);
   nir_def *h = nir_bindless_image_agx(&b, idx_phi, .desc_set = 0);

   nir_if *if1 = nir_push_if(&b, u);
   nir_store_agx(&b, nir_iadd_imm(&b, tid, 1), outA, nir_iadd_imm(&b, tid, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_push_else(&b, NULL);
   nir_store_agx(&b, nir_iadd_imm(&b, tid, 2), outB, nir_iadd_imm(&b, tid, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* Manually emit an uncleaned trivial phi(h, h) in `after` without running
    * nir_opt_remove_phis beforehand. */
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&if1->cf_node));
   nir_phi_instr *trivial_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&trivial_phi->instr, &trivial_phi->def, h->num_components,
                h->bit_size);
   nir_phi_instr_add_src(trivial_phi, nir_if_last_then_block(if1), h);
   nir_phi_instr_add_src(trivial_phi, nir_if_last_else_block(if1), h);
   nir_instr_insert(nir_before_block(after), &trivial_phi->instr);

   b.cursor = nir_after_block(after);
   nir_store_agx(&b, nir_u2u32(&b, &trivial_phi->def), outA,
                 nir_iadd_imm(&b, tid, 2), .format = PIPE_FORMAT_R32_UINT);

   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "before uncleaned trivial bindless phi");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_FALSE(agx_nir_opt_coalesce_uniform_ifs(b.shader));
   nir_validate_shader(b.shader, "after uncleaned trivial bindless phi");
   EXPECT_EQ(count_ifs(b.shader), 2u);

   ralloc_free(b.shader);
}

} // namespace
