/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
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
