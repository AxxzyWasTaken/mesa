/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

TEST(BallotCount, PreserveMembershipAcrossDemoteOnM5)
{
   for (bool m5 : {false, true}) {
      SCOPED_TRACE(m5);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ballot count across demote");
      nir_def *before = nir_bit_count(&b, nir_ballot(&b, 1, 32, nir_imm_true(&b)));
      nir_demote_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
      nir_def *after = nir_bit_count(&b, nir_ballot(&b, 1, 32, nir_imm_true(&b)));
      nir_store_global(&b, nir_isub(&b, before, after), nir_imm_int64(&b, 0x1000));

      if (m5)
         agx_nir_lower_subgroups_m5(b.shader, true, true);
      else
         agx_nir_lower_subgroups(b.shader);
      nir_opt_dce(b.shader);

      unsigned ballots = 0, counts = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            ballots += op == nir_intrinsic_ballot;
            counts += op == nir_intrinsic_load_active_subgroup_count_agx;
         }
      }
      EXPECT_EQ(ballots, m5 ? 2u : 0u);
      EXPECT_EQ(counts, m5 ? 0u : 2u);
      nir_validate_shader(b.shader, "ballot count across demote");
      ralloc_free(b.shader);
   }
}

namespace {

enum ballot_walk_variant {
   WALK_FIND_LSB_EARLY_STOP,
   WALK_UFIND_MSB_LOWBIT,
   WALK_LANE_DEPENDENT_INIT,
   WALK_NO_NONZERO_GUARD,
   WALK_NON_EMPTY_ELSE,
   WALK_MUTATED_MASK,
   WALK_IRREGULAR_CONTINUE,
   WALK_PARTITION_ESCAPING_BALLOT,
   WALK_FRAGMENT_STAGE,
};

static void
run_ballot_walk_case(enum ballot_walk_variant variant, bool expect_folded,
                     bool use_g17p)
{
   mesa_shader_stage stage = variant == WALK_FRAGMENT_STAGE
                                ? MESA_SHADER_FRAGMENT
                                : MESA_SHADER_COMPUTE;
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "ballot bit walk");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *addr = nir_imm_int64(&b, 0x1000);

   nir_def *init_mask = NULL;
   if (variant == WALK_LANE_DEPENDENT_INIT) {
      init_mask = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, lane)));
   } else if (variant == WALK_PARTITION_ESCAPING_BALLOT) {
      /* Ballot inside an earlier waterfall loop does not execute in the same
       * subgroup instance as the subsequent bit-walk loop. */
      nir_loop *part = nir_push_loop(&b);
      nir_def *pbal = nir_ballot(&b, 1, 32, nir_ine_imm(&b, lane, 0));
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, part);
      init_mask = pbal;
   } else {
      init_mask = nir_ballot(&b, 1, 32, nir_ine_imm(&b, lane, 0));
   }

   nir_if *guard = NULL;
   if (variant != WALK_NO_NONZERO_GUARD)
      guard = nir_push_if(&b, nir_ine_imm(&b, init_mask, 0));

   nir_loop *loop = nir_push_loop(&b);
   if (variant == WALK_IRREGULAR_CONTINUE)
      nir_loop_add_continue_construct(loop);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *m_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&m_phi->instr, &m_phi->def, 1, 32);
   nir_phi_instr_add_src(m_phi, pre, init_mask);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);

   nir_def *idx = NULL;
   if (variant == WALK_UFIND_MSB_LOWBIT) {
      nir_def *lb = nir_iand(&b, &m_phi->def, nir_ineg(&b, &m_phi->def));
      idx = nir_ufind_msb(&b, lb);
   } else {
      idx = nir_find_lsb(&b, &m_phi->def);
   }
   nir_def *bcast = nir_read_first_invocation(&b, idx);
   nir_def *eq = nir_ieq(&b, bcast, idx);

   nir_if *eq_if = nir_push_if(&b, eq);
   nir_def *acc_next = nir_iadd(&b, &acc_phi->def, bcast);
   nir_def *stop = nir_ieq(&b, lane, bcast);
   nir_def *m_or_0 = nir_bcsel(&b, stop, zero, &m_phi->def);
   if (variant == WALK_MUTATED_MASK)
      m_or_0 = nir_ior_imm(&b, m_or_0, 2);
   if (variant == WALK_IRREGULAR_CONTINUE) {
      nir_push_if(&b, nir_ieq_imm(&b, lane, 3));
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, NULL);
   }
   nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), nir_iand_imm(&b, bcast, 31));
   nir_def *m_cleared = nir_iand(&b, m_or_0, nir_inot(&b, bit));

   nir_push_else(&b, eq_if);
   nir_def *else_acc = &acc_phi->def;
   if (variant == WALK_NON_EMPTY_ELSE)
      else_acc = nir_iadd_imm(&b, &acc_phi->def, 7);
   nir_pop_if(&b, eq_if);

   nir_def *m_next = nir_if_phi(&b, m_cleared, &m_phi->def);
   nir_def *acc_merge = nir_if_phi(&b, acc_next, else_acc);

   nir_push_if(&b, nir_ieq_imm(&b, m_next, 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   if (variant == WALK_IRREGULAR_CONTINUE)
      nir_push_continue(&b, loop);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   if (variant == WALK_IRREGULAR_CONTINUE) {
      nir_phi_instr_add_src(m_phi, latch, &m_phi->def);
      nir_phi_instr_add_src(acc_phi, latch, &acc_phi->def);
   } else {
      nir_phi_instr_add_src(m_phi, latch, m_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_merge);
   }
   nir_instr_insert(nir_before_block(hdr), &m_phi->instr);
   nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc_merge, addr);
   if (guard)
      nir_pop_if(&b, guard);
   if (use_g17p)
      agx_nir_lower_subgroups_g17p(b.shader);
   else
      agx_nir_lower_subgroups_m5(b.shader, true, true);
   if (variant == WALK_IRREGULAR_CONTINUE)
      nir_lower_continue_constructs(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "ballot bit walk");

   unsigned read_inv = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_read_invocation ||
             op == nir_intrinsic_read_first_invocation)
            read_inv++;
      }
   }

   EXPECT_EQ(read_inv == 0, expect_folded) << "variant=" << variant;
   ralloc_free(b.shader);
}

} /* namespace */

TEST(BallotCount, CommonMaskBallotBitWalkElectionElimination)
{
   for (bool use_g17p : {false, true}) {
      SCOPED_TRACE(use_g17p);
      run_ballot_walk_case(WALK_FIND_LSB_EARLY_STOP, true, use_g17p);
      run_ballot_walk_case(WALK_UFIND_MSB_LOWBIT, true, use_g17p);
      run_ballot_walk_case(WALK_LANE_DEPENDENT_INIT, false, use_g17p);
      run_ballot_walk_case(WALK_NO_NONZERO_GUARD, false, use_g17p);
      run_ballot_walk_case(WALK_NON_EMPTY_ELSE, false, use_g17p);
      run_ballot_walk_case(WALK_MUTATED_MASK, false, use_g17p);
      run_ballot_walk_case(WALK_IRREGULAR_CONTINUE, false, use_g17p);
      run_ballot_walk_case(WALK_PARTITION_ESCAPING_BALLOT, false, use_g17p);
      run_ballot_walk_case(WALK_FRAGMENT_STAGE, false, use_g17p);
   }

   /* Verify bit-clearing equivalence of M_or_0 & (M_or_0 - 1) vs
    * M_or_0 & ~(1 << (find_lsb(M) & 31)) across bit 31, sparse masks, last
    * bit, and differing per-lane early exits. */
   const uint32_t masks[] = {0x80000000u, 0x80010014u, 0x00000001u, 0xffffffffu};
   for (uint32_t init : masks) {
      for (unsigned stop_step = 0; stop_step < 4; ++stop_step) {
         uint32_t ref = init, opt = init;
         unsigned step = 0;
         while (ref != 0 || opt != 0) {
            ASSERT_EQ(opt, ref);
            unsigned bit = ffs(ref) - 1;
            uint32_t r0 = (step == stop_step) ? 0u : ref;
            uint32_t o0 = (step == stop_step) ? 0u : opt;
            ref = r0 & ~(1u << (bit & 31u));
            opt = o0 & (o0 - 1u);
            step++;
         }
         EXPECT_EQ(opt, ref);
      }
   }
}

static unsigned
count_nir_intrinsic(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

TEST(BallotCount, UniformAtomicsNoDuplicateElectionAfterPreprocess)
{
   /* Reproduce the Nanite WaveIsFirstLane() + InterlockedAdd() pattern lowered
    * through agx_preprocess_nir_native() before nir_opt_uniform_atomics(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "elect-uniform-atomic");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_push_if(&b, nir_ine_imm(&b, lane, 0));
   nir_def *count = nir_bit_count(&b, nir_ballot(&b, 1, 32, nir_imm_true(&b)));
   nir_push_if(&b, nir_elect(&b, 1));
   nir_def *prev = nir_shared_atomic(&b, 32, zero, count,
                                     .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(&b, NULL);
   nir_def *base = nir_read_first_invocation(&b, nir_if_phi(&b, prev, zero));
   nir_store_global(&b, base, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, lane, 2))));
   nir_pop_if(&b, NULL);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   ASSERT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_elect), 0u);
   ASSERT_GE(count_nir_intrinsic(b.shader,
                                 nir_intrinsic_load_active_subgroup_invocation_agx),
             1u);

   unsigned active_before = count_nir_intrinsic(
      b.shader, nir_intrinsic_load_active_subgroup_invocation_agx);
   unsigned ballots_before = count_nir_intrinsic(b.shader, nir_intrinsic_ballot);

   EXPECT_FALSE(nir_opt_uniform_atomics(b.shader, true));
   EXPECT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_elect), 0u);
   EXPECT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_read_first_invocation), 0u);
   EXPECT_EQ(count_nir_intrinsic(b.shader,
                                 nir_intrinsic_load_active_subgroup_invocation_agx),
             active_before);
   EXPECT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_ballot), ballots_before);

   nir_validate_shader(b.shader, "elect-uniform-atomic");
   ralloc_free(b.shader);
}

TEST(BallotCount, UniformAtomicsRecognizesActiveRankVariants)
{
   enum guard_variant {
      GUARD_BCSEL_CONJUNCTION,
      GUARD_U2U32_ACTIVE_RANK,
      GUARD_ELSE_INE_ZERO,
   };

   for (enum guard_variant variant :
        {GUARD_BCSEL_CONJUNCTION, GUARD_U2U32_ACTIVE_RANK, GUARD_ELSE_INE_ZERO}) {
      SCOPED_TRACE(variant);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "active-rank-atomic");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 16;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 24), 0);
      nir_def *active = nir_load_active_subgroup_invocation_agx(&b, 16);

      if (variant == GUARD_BCSEL_CONJUNCTION) {
         nir_def *is_first = nir_ieq_imm(&b, active, 0);
         nir_def *cond = nir_bcsel(&b, is_first, ucond, nir_imm_false(&b));
         nir_push_if(&b, cond);
         nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      } else if (variant == GUARD_U2U32_ACTIVE_RANK) {
         nir_def *cond = nir_ieq_imm(&b, nir_u2u32(&b, active), 0);
         nir_push_if(&b, cond);
         nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      } else {
         nir_def *cond = nir_ine_imm(&b, active, 0);
         nir_if *nif = nir_push_if(&b, cond);
         nir_push_else(&b, nif);
         nir_shared_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, nif);
      }

      EXPECT_FALSE(nir_opt_uniform_atomics(b.shader, true));
      EXPECT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_elect), 0u);
      nir_validate_shader(b.shader, "active-rank-atomic");
      ralloc_free(b.shader);
   }
}

TEST(BallotCount, ReadFirstInvocationAgx3bCseWithBallotTrue)
{
   /* 1. Adjacent ballot(true) + read_first_invocation in divergent control flow
    * share a single ballot(true) via CSE with zero active_id / ufind_msb ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b read_first cse");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                     .align_mul = 4);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_push_if(&b, nir_uge_imm(&b, lid, 3));
      nir_def *mask = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *first_a = nir_read_first_invocation(&b, val);
      nir_def *first_b = nir_read_first_invocation(&b, nir_iadd_imm(&b, val, 7));
      nir_def *combined = nir_iadd(&b, nir_bit_count(&b, mask),
                                   nir_iadd(&b, first_a, first_b));
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, combined, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x2000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "agx3b read_first cse");

      unsigned ballots = 0, active_ids = 0, read_invs = 0, ufinds = 0,
               bit_counts = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               ballots += (op == nir_intrinsic_ballot);
               active_ids +=
                  (op == nir_intrinsic_load_active_subgroup_invocation_agx);
               read_invs += (op == nir_intrinsic_read_invocation);
            } else if (instr->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(instr)->op;
               ufinds += (op == nir_op_ufind_msb || op == nir_op_find_lsb);
               bit_counts += (op == nir_op_bit_count);
            }
         }
      }
      EXPECT_EQ(ballots, 1u);
      EXPECT_EQ(active_ids, 0u);
      EXPECT_EQ(read_invs, 2u);
      EXPECT_EQ(ufinds, 0u);
      /* One bit_count(mask) + one shared ctz(mask) for both read_first ops. */
      EXPECT_EQ(bit_counts, 2u);

      /* End-to-end AGX3B compile succeeds cleanly. */
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Divergent if/else branches must keep distinct branch-local ballots,
    * and demote_if must prevent CSE across active-mask changes. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b read_first divergent");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *val = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                     .align_mul = 4);

      nir_def *before = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_demote_if(&b, nir_ieq_imm(&b, lane, 0));

      nir_push_if(&b, nir_ult_imm(&b, lane, 16));
      nir_def *tval = nir_read_first_invocation(&b, val);
      nir_push_else(&b, NULL);
      nir_def *eval = nir_read_first_invocation(&b, val);
      nir_pop_if(&b, NULL);

      nir_def *joined = nir_if_phi(&b, tval, eval);
      nir_def *out = nir_iadd(&b, before, joined);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x2000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "agx3b read_first divergent");

      unsigned ballots = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_ballot)
               ballots++;
         }
      }
      /* 1 before demote + 1 in then branch + 1 in else branch = 3 ballots. */
      EXPECT_EQ(ballots, 3u);
      ralloc_free(b.shader);
   }
}

TEST(BallotCount, UniformAtomicsStillOptimizesNonElectedAtomics)
{
   enum negative_variant {
      NEG_UNGUARDED,
      NEG_ELSE_OF_ELECT,
      NEG_LOOP_ESCAPED_ACTIVE_RANK,
   };

   for (enum negative_variant variant :
        {NEG_UNGUARDED, NEG_ELSE_OF_ELECT, NEG_LOOP_ESCAPED_ACTIVE_RANK}) {
      SCOPED_TRACE(variant);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "non-elected-atomic");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 16;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_def *prev = NULL;

      if (variant == NEG_UNGUARDED) {
         prev = nir_shared_atomic(&b, 32, zero, one,
                                  .atomic_op = nir_atomic_op_iadd);
      } else if (variant == NEG_ELSE_OF_ELECT) {
         nir_def *active = nir_load_active_subgroup_invocation_agx(&b, 16);
         nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, active, 0));
         nir_push_else(&b, nif);
         prev = nir_shared_atomic(&b, 32, zero, one,
                                  .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, nif);
         prev = nir_if_phi(&b, zero, prev);
      } else {
         /* Active rank computed inside a waterfall loop cannot prove
          * uniqueness after lanes reconverge outside the loop. */
         nir_loop *loop = nir_push_loop(&b);
         nir_def *escaped_rank = nir_load_active_subgroup_invocation_agx(&b, 16);
         nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_pop_loop(&b, loop);

         nir_push_if(&b, nir_ieq_imm(&b, escaped_rank, 0));
         prev = nir_shared_atomic(&b, 32, zero, one,
                                  .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
         prev = nir_if_phi(&b, prev, zero);
      }

      nir_store_global(&b, prev,
                       nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, lane, 2))));

      EXPECT_TRUE(nir_opt_uniform_atomics(b.shader, true));
      EXPECT_EQ(count_nir_intrinsic(b.shader, nir_intrinsic_elect), 1u);
      nir_validate_shader(b.shader, "non-elected-atomic");
      ralloc_free(b.shader);
   }
}

TEST(BallotCount, FirstInvocationAgx3bActiveLaneExactness)
{
   /* Verify lowered ctz(ballot(true)) = bit_count(~b & (b - 1)) evaluates to
    * the exact lowest active lane for all single-bit and multi-bit masks. */
   const uint32_t extra_masks[] = {
      0xFFFFFFFFu, 0xFFFFFFFEu, 0xFFFF0000u, 0x80000000u,
      0x10204000u, 0x00010010u, 0x00F0F000u, 0xAAAAAAAAu,
      0x55555555u, 0x00000003u, 0x80000001u, 0x00800000u,
   };

   auto eval_mask = [](uint32_t mask) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b first_inv eval");
      nir_def *lane = nir_first_invocation(&b);
      nir_store_global(&b, lane, nir_imm_int64(&b, 0x2000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      nir_validate_shader(b.shader, "agx3b first_inv lowered");

      unsigned ballots = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_ballot) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, mask));
               ballots++;
            }
         }
      }
      EXPECT_EQ(ballots, 1u);

      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);

      uint32_t result = UINT32_MAX;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global) {
               EXPECT_TRUE(nir_src_is_const(intr->src[0]));
               result = nir_src_as_uint(intr->src[0]);
            }
         }
      }
      ralloc_free(b.shader);
      return result;
   };

   for (unsigned bit = 0; bit < 32; ++bit) {
      SCOPED_TRACE(bit);
      EXPECT_EQ(eval_mask(1u << bit), bit);
   }
   for (uint32_t mask : extra_masks) {
      SCOPED_TRACE(mask);
      EXPECT_EQ(eval_mask(mask), (uint32_t)__builtin_ctz(mask));
   }
}
