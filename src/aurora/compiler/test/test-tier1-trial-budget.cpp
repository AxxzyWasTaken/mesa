/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

struct ScopedRetryCounts {
   struct agx_outer_retry_counts counts = {};
   ScopedRetryCounts() { agx_set_outer_retry_counts(&counts); }
   ~ScopedRetryCounts() { agx_set_outer_retry_counts(NULL); }
};

static nir_builder
make_compute_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

/* Build a compute shader combining a runtime-counted shifted-index loop,
 * preamble constant pressure, live register pressure, and scalable ALU body so
 * multiple outer retry layers (shifted_index, unroll_choice, preamble_480) and
 * inner spilling retries are all eligible. */
static nir_shader *
build_looped_spilling_shader(const char *name, unsigned fma_pairs,
                             unsigned nr_consts, unsigned nr_live)
{
   nir_builder b = make_compute_shader(name);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *desc_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *in_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 12);
   nir_def *y = nir_iadd(&b, nir_load_preamble(&b, 1, 32, .base = 16), gid);
   nir_def *scale = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 20);

   nir_def *desc = nir_load_global_constant(
      &b, 4, 32, desc_addr, .access = ACCESS_BUFFER_BINDING_AGX,
      .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));

   std::vector<nir_def *> consts(nr_consts);
   for (unsigned k = 0; k < nr_consts; ++k) {
      consts[k] = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, c_ptr, 4 * k), .align_mul = 4);
   }

   std::vector<nir_def *> live(nr_live);
   for (unsigned k = 0; k < nr_live; ++k) {
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 10), 4 * k);
      live[k] = nir_load_global(
         &b, 1, 32, nir_iadd(&b, in_ptr, nir_u2u64(&b, off)), .align_mul = 4);
   }

   nir_def *x = nir_u2f32(&b, gid);
   nir_def *xf = nir_fadd_imm(&b, x, 1.0f);
   for (unsigned k = 0; k < fma_pairs; ++k) {
      x = nir_ffma(&b, x, scale, xf);
      xf = nir_ffma(&b, xf, scale, x);
   }

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_f2u32(&b, nir_fadd(&b, x, xf)), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, i, n));
      nir_def *shifted =
         nir_ushr_imm(&b, nir_iadd(&b, y, nir_ishl_imm(&b, i, 6)), 5);
      nir_def *off =
         nir_iadd_imm(&b, nir_amul(&b, shifted, nir_imm_int(&b, 36)), 5);
      nir_def *val = nir_load_global(
         &b, 1, 8, nir_iadd(&b, base, nir_u2u64(&b, off)), .align_mul = 1);
      nir_store_var(&b, acc,
                    nir_iadd(&b, nir_load_var(&b, acc), nir_u2u32(&b, val)), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_load_var(&b, acc);
   for (unsigned k = 0; k < nr_consts; ++k) {
      nir_def *lv = nr_live ? live[k % nr_live] : gid;
      sum = nir_ixor(&b, nir_iadd(&b, sum, consts[k]), lv);
   }
   for (unsigned k = 0; k < nr_live; ++k)
      sum = nir_iadd(&b, sum, live[k]);

   nir_store_global(&b, sum, out_ptr, .align_mul = 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   return b.shader;
}

/* Build a spilling shader with an outer runtime loop enclosing 16 sequential
 * runtime inner loops (each with an internal branch) to exercise agx_spill()'s
 * loop-header dry-run visit budget. */
static nir_shader *
build_multi_loop_spilling_shader(const char *name, unsigned nr_inner_loops,
                                 unsigned nr_live)
{
   nir_builder b = make_compute_shader(name);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *outer_n = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *inner_n = nir_load_preamble(&b, 1, 32, .base = 10);

   std::vector<nir_def *> live(nr_live);
   for (unsigned k = 0; k < nr_live; ++k) {
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 10), 4 * k);
      live[k] = nir_load_global(
         &b, 1, 32, nir_iadd(&b, in_ptr, nir_u2u64(&b, off)), .align_mul = 4);
   }

   nir_variable *oi = nir_local_variable_create(b.impl, glsl_uint_type(), "oi");
   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, oi, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, gid, 1);

   nir_push_loop(&b);
   {
      nir_def *o = nir_load_var(&b, oi);
      nir_break_if(&b, nir_uge(&b, o, outer_n));

      for (unsigned l = 0; l < nr_inner_loops; ++l) {
         nir_variable *ii =
            nir_local_variable_create(b.impl, glsl_uint_type(), "ii");
         nir_store_var(&b, ii, nir_imm_int(&b, 0), 1);
         nir_push_loop(&b);
         {
            nir_def *i = nir_load_var(&b, ii);
            nir_break_if(&b, nir_uge(&b, i, inner_n));
            nir_def *cur = nir_load_var(&b, acc);
            nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, cur, 1u), 0u);
            nir_push_if(&b, cond);
            {
               nir_def *idx = nir_iadd_imm(&b, nir_iadd(&b, gid, i), l * 7u);
               nir_def *v = nir_load_global(
                  &b, 1, 32,
                  nir_iadd(&b, in_ptr, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2))),
                  .align_mul = 4);
               nir_store_var(&b, acc,
                             nir_iadd(&b, cur, nir_ixor(&b, v, live[l % nr_live])),
                             1);
            }
            nir_push_else(&b, NULL);
            {
               nir_store_var(
                  &b, acc,
                  nir_iadd(&b, cur, live[(l + 17u) % nr_live]), 1);
            }
            nir_pop_if(&b, NULL);
            nir_store_var(&b, ii, nir_iadd_imm(&b, i, 1), 1);
         }
         nir_pop_loop(&b, NULL);
      }

      nir_store_var(&b, oi, nir_iadd_imm(&b, o, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_load_var(&b, acc);
   for (unsigned k = 0; k < nr_live; ++k)
      sum = nir_iadd(&b, sum, live[k]);
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   return b.shader;
}

} /* namespace */

TEST(Tier1TrialBudget, BudgetLimitPolicy)
{
   unsigned total = 0, inner = 0, outer = 0;

   /* Normal shaders remain unthrottled up to AGX_TRIAL_BUDGET_LARGE_INSTRS. */
   EXPECT_FALSE(agx_trial_budget_limits(0u, &total, &inner, &outer));
   EXPECT_FALSE(
      agx_trial_budget_limits(AGX_TRIAL_BUDGET_LARGE_INSTRS, &total, &inner,
                              &outer));

   /* Medium-large shaders (1537..3072 instrs) keep deeper inner retries while
    * outer retry layers stay strictly bounded. */
   EXPECT_TRUE(agx_trial_budget_limits(AGX_TRIAL_BUDGET_LARGE_INSTRS + 1u,
                                       &total, &inner, &outer));
   EXPECT_EQ(total, AGX_MEDIUM_LARGE_SHADER_TOTAL_TRIALS);
   EXPECT_EQ(inner, AGX_MEDIUM_LARGE_SHADER_INNER_TRIALS);
   EXPECT_EQ(outer, AGX_LARGE_SHADER_OUTER_RETRIES);

   EXPECT_TRUE(agx_trial_budget_limits(AGX_TRIAL_BUDGET_MEDIUM_LARGE_INSTRS,
                                       &total, &inner, &outer));
   EXPECT_EQ(total, AGX_MEDIUM_LARGE_SHADER_TOTAL_TRIALS);
   EXPECT_EQ(inner, AGX_MEDIUM_LARGE_SHADER_INNER_TRIALS);
   EXPECT_EQ(outer, AGX_LARGE_SHADER_OUTER_RETRIES);

   /* Large shaders (> 3072..8192 instrs) get tighter shared budgets. */
   EXPECT_TRUE(agx_trial_budget_limits(
      AGX_TRIAL_BUDGET_MEDIUM_LARGE_INSTRS + 1u, &total, &inner, &outer));
   EXPECT_EQ(total, AGX_LARGE_SHADER_TOTAL_TRIALS);
   EXPECT_EQ(inner, AGX_LARGE_SHADER_INNER_TRIALS);
   EXPECT_EQ(outer, AGX_LARGE_SHADER_OUTER_RETRIES);

   EXPECT_TRUE(agx_trial_budget_limits(AGX_TRIAL_BUDGET_HUGE_INSTRS, &total,
                                       &inner, &outer));
   EXPECT_EQ(total, AGX_LARGE_SHADER_TOTAL_TRIALS);
   EXPECT_EQ(inner, AGX_LARGE_SHADER_INNER_TRIALS);
   EXPECT_EQ(outer, AGX_LARGE_SHADER_OUTER_RETRIES);

   /* Huge shaders get tighter bounds. */
   EXPECT_TRUE(agx_trial_budget_limits(AGX_TRIAL_BUDGET_HUGE_INSTRS + 1u,
                                       &total, &inner, &outer));
   EXPECT_EQ(total, AGX_HUGE_SHADER_TOTAL_TRIALS);
   EXPECT_EQ(inner, AGX_HUGE_SHADER_INNER_TRIALS);
   EXPECT_EQ(outer, AGX_HUGE_SHADER_OUTER_RETRIES);

   /* Spill hdr_keep dry-run visit budget policy. */
   EXPECT_TRUE(agx_spill_hdr_dry_run_allowed(
      AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_BLOCKS,
      AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_INSTRS, 0u, 0u));
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(
      AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_BLOCKS + 1u, 100u, 0u, 0u));
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(
      10u, AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_INSTRS + 1u, 0u, 0u));
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(
      16u, 256u, AGX_SPILL_HDR_DRY_RUN_MAX_BLOCKS - 8u, 0u));
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(
      16u, 256u, 0u, AGX_SPILL_HDR_DRY_RUN_MAX_INSTRS - 100u));
   /* Overflow-safe at extreme used counts. */
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(1u, 1u, UINT32_MAX, 0u));
   EXPECT_FALSE(agx_spill_hdr_dry_run_allowed(1u, 1u, 0u, UINT32_MAX));
}

TEST(Tier1TrialBudget, NormalShaderUnthrottled)
{
   nir_shader *s = build_looped_spilling_shader("normal_loop", 20, 4, 16);
   agx_preprocess_nir_native(s, AGX_CHIP_G17S);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17S;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.has_scratch = true;
   key.reserved_preamble = 24;

   struct agx_shader_part out = {};
   ASSERT_TRUE(agx_compile_shader_nir(s, &key, &out));
   EXPECT_NE(out.binary, nullptr);
   EXPECT_GT(out.info.binary_size, 0u);
   EXPECT_LE(out.info.stats.instrs, (unsigned)AGX_TRIAL_BUDGET_LARGE_INSTRS);

   free(out.binary);
   ralloc_free(s);
}

TEST(Tier1TrialBudget, LargeAndHugeLoopedSpillingShadersBounded)
{
   /* Large (> 1536, <= 8192 instrs) looped spilling shader with preamble
    * pressure: total speculative trials and outer retries stay within the
    * shared large-shader budget instead of multiplying across layers. */
   {
      nir_shader *s =
         build_looped_spilling_shader("large_loop_spill", 1200, 240, 132);
      agx_preprocess_nir_native(s, AGX_CHIP_G17S);

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17S;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.has_scratch = true;
      key.reserved_preamble = 24;

      ScopedRetryCounts scoped;
      struct agx_shader_part out = {};
      ASSERT_TRUE(agx_compile_shader_nir(s, &key, &out));
      EXPECT_NE(out.binary, nullptr);
      EXPECT_GT(out.info.binary_size, 0u);
      EXPECT_GT(out.info.stats.instrs, (unsigned)AGX_TRIAL_BUDGET_LARGE_INSTRS);
      EXPECT_LE(out.info.stats.instrs, (unsigned)AGX_TRIAL_BUDGET_HUGE_INSTRS);
      unsigned expected_total = 0u, expected_outer = 0u;
      ASSERT_TRUE(agx_trial_budget_limits(out.info.stats.instrs,
                                          &expected_total, NULL,
                                          &expected_outer));
      EXPECT_LE(scoped.counts.speculative_trials, expected_total);
      EXPECT_LE(scoped.counts.outer_retries, expected_outer);

      free(out.binary);
      ralloc_free(s);
   }

   /* Huge (> 8192 instrs) looped spilling shader: stays within the tighter
    * huge-shader budget. */
   {
      nir_shader *s =
         build_looped_spilling_shader("huge_loop_spill", 5500, 240, 132);
      agx_preprocess_nir_native(s, AGX_CHIP_G17S);

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17S;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.has_scratch = true;
      key.reserved_preamble = 24;

      ScopedRetryCounts scoped;
      struct agx_shader_part out = {};
      ASSERT_TRUE(agx_compile_shader_nir(s, &key, &out));
      EXPECT_NE(out.binary, nullptr);
      EXPECT_GT(out.info.binary_size, 0u);
      EXPECT_GT(out.info.stats.instrs, (unsigned)AGX_TRIAL_BUDGET_HUGE_INSTRS);
      EXPECT_LE(scoped.counts.speculative_trials,
                (unsigned)AGX_HUGE_SHADER_TOTAL_TRIALS);
      EXPECT_LE(scoped.counts.outer_retries,
                (unsigned)AGX_HUGE_SHADER_OUTER_RETRIES);

      free(out.binary);
      ralloc_free(s);
   }
}

TEST(Tier1TrialBudget, MultiLoopSpillingDryRunCapCompilesCleanly)
{
   nir_shader *s =
      build_multi_loop_spilling_shader("multi_loop_spill", 16, 136);
   agx_preprocess_nir_native(s, AGX_CHIP_G17S);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17S;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.has_scratch = true;
   key.reserved_preamble = 16;
   key.no_preamble = true;

   struct agx_shader_part out = {};
   ASSERT_TRUE(agx_compile_shader_nir(s, &key, &out));
   EXPECT_NE(out.binary, nullptr);
   EXPECT_GT(out.info.binary_size, 0u);
   EXPECT_GT(out.info.ra_spill_ops, 0u);

   free(out.binary);
   ralloc_free(s);
}
