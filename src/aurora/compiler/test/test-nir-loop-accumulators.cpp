/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

enum class Difference { None, Initial, Increment, MathFlags, ResetOnSkip };

static void
check_accumulators(nir_op op, bool conditional, Difference difference)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "loop accumulators");
   nir_def *start = nir_imm_int(&b, 0);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *factor = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 2);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *a = nir_phi_instr_create(b.shader);
   nir_phi_instr *c = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, a, c})
      nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_push_if(&b, nir_uge(&b, &iv->def, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_def *term = nir_u2f32(&b, next_iv);
   if (conditional)
      nir_push_if(&b, nir_flt(&b, term, factor));

   auto update = [&](nir_def *acc, nir_def *inc) {
      return op == nir_op_ffma ? nir_ffma(&b, inc, factor, acc)
                               : nir_fadd(&b, acc, inc);
   };
   nir_def *next_a = update(&a->def, term);
   if (difference == Difference::MathFlags)
      b.fp_math_ctrl = nir_fp_exact;
   nir_def *inc = difference == Difference::Increment ? one : term;
   nir_def *next_c = update(&c->def, inc);
   b.fp_math_ctrl = nir_fp_fast_math;

   if (conditional) {
      nir_pop_if(&b, NULL);
      next_a = nir_if_phi(&b, next_a, &a->def);
      nir_def *skip = difference == Difference::ResetOnSkip ? zero : &c->def;
      next_c = nir_if_phi(&b, next_c, skip);
   }

   auto finish = [&](nir_phi_instr *phi, nir_def *init, nir_def *next) {
      nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), init);
      nir_phi_instr_add_src(phi, nir_loop_last_block(loop), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
   };
   finish(iv, start, next_iv);
   finish(a, zero, next_a);
   finish(c, difference == Difference::Initial ? one : zero, next_c);
   nir_pop_loop(&b, loop);

   /* Both loop results are observable, including on a zero-trip loop. */
   nir_intrinsic_instr *out_a =
      nir_store_global(&b, &a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_intrinsic_instr *out_c =
      nir_store_global(&b, &c->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);
   nir_validate_shader(b.shader, "before merging loop accumulators");

   const bool merge = difference == Difference::None;
   EXPECT_EQ(agx_nir_opt_loop_accumulators(b.shader), merge);
   nir_validate_shader(b.shader, "after merging loop accumulators");
   EXPECT_EQ(out_a->src[0].ssa == out_c->src[0].ssa, merge);

   nir_opt_dce(b.shader);
   unsigned updates = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            updates++;
      }
   }
   EXPECT_EQ(updates, merge ? 1u : 2u);
   EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
   ralloc_free(b.shader);
}

static void
finish_loop_phi(nir_loop *loop, nir_phi_instr *phi, nir_def *init,
                nir_def *next)
{
   nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), init);
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
}

TEST(NirLoopAccumulators, MergesIdenticalUpdates)
{
   for (nir_op op : {nir_op_fadd, nir_op_ffma}) {
      SCOPED_TRACE(op);
      check_accumulators(op, false, Difference::None);
      check_accumulators(op, true, Difference::None);
   }
}

TEST(NirLoopAccumulators, KeepsDistinctUpdates)
{
   for (Difference diff : {Difference::Initial, Difference::Increment,
                           Difference::MathFlags, Difference::ResetOnSkip}) {
      SCOPED_TRACE(static_cast<int>(diff));
      check_accumulators(nir_op_ffma, true, diff);
   }
}

TEST(NirLoopAccumulators, MergesCommutativeAndDistinctConstInitializers)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "commutative accumulators");
   nir_def *start = nir_imm_int(&b, 0);
   nir_def *zero_a = nir_imm_float(&b, 0.0f);
   nir_def *zero_b = nir_imm_float(&b, 0.0f);
   nir_def *neg_zero = nir_imm_float(&b, -0.0f);
   nir_def *one_a = nir_imm_float(&b, 1.0f);
   nir_def *one_b = nir_imm_float(&b, 1.0f);
   nir_def *factor = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 2);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *sum_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *sum_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *sum_neg0 = nir_phi_instr_create(b.shader);
   nir_phi_instr *fma_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *fma_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *horner_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *horner_b = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, sum_a, sum_b, sum_neg0, fma_a, fma_b, horner_a,
                    horner_b})
      nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_push_if(&b, nir_uge(&b, &iv->def, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_def *term = nir_u2f32(&b, next_iv);

   finish_loop_phi(loop, iv, start, next_iv);
   finish_loop_phi(loop, sum_a, zero_a, nir_fadd(&b, &sum_a->def, term));
   finish_loop_phi(loop, sum_b, zero_b, nir_fadd(&b, term, &sum_b->def));
   finish_loop_phi(loop, sum_neg0, neg_zero, nir_fadd(&b, &sum_neg0->def, term));
   finish_loop_phi(loop, fma_a, one_a, nir_ffma(&b, term, factor, &fma_a->def));
   finish_loop_phi(loop, fma_b, one_b, nir_ffma(&b, factor, term, &fma_b->def));
   finish_loop_phi(loop, horner_a, one_a,
                   nir_ffma(&b, &horner_a->def, factor, term));
   finish_loop_phi(loop, horner_b, one_b,
                   nir_ffma(&b, factor, &horner_b->def, term));
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *out_sum_a =
      nir_store_global(&b, &sum_a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_intrinsic_instr *out_sum_b =
      nir_store_global(&b, &sum_b->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);
   nir_intrinsic_instr *out_sum_neg0 =
      nir_store_global(&b, &sum_neg0->def, nir_imm_int64(&b, 0x1008), .align_mul = 4);
   nir_intrinsic_instr *out_fma_a =
      nir_store_global(&b, &fma_a->def, nir_imm_int64(&b, 0x100c), .align_mul = 4);
   nir_intrinsic_instr *out_fma_b =
      nir_store_global(&b, &fma_b->def, nir_imm_int64(&b, 0x1010), .align_mul = 4);
   nir_intrinsic_instr *out_horner_a =
      nir_store_global(&b, &horner_a->def, nir_imm_int64(&b, 0x1014), .align_mul = 4);
   nir_intrinsic_instr *out_horner_b =
      nir_store_global(&b, &horner_b->def, nir_imm_int64(&b, 0x1018), .align_mul = 4);

   nir_validate_shader(b.shader, "before merging commutative accumulators");
   EXPECT_TRUE(agx_nir_opt_loop_accumulators(b.shader));
   nir_validate_shader(b.shader, "after merging commutative accumulators");

   EXPECT_EQ(out_sum_a->src[0].ssa, out_sum_b->src[0].ssa);
   EXPECT_NE(out_sum_a->src[0].ssa, out_sum_neg0->src[0].ssa);
   EXPECT_EQ(out_fma_a->src[0].ssa, out_fma_b->src[0].ssa);
   EXPECT_EQ(out_horner_a->src[0].ssa, out_horner_b->src[0].ssa);
   EXPECT_NE(out_fma_a->src[0].ssa, out_horner_a->src[0].ssa);
   EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
   ralloc_free(b.shader);
}

TEST(NirLoopAccumulators, MergesExtendedReductionOpsAndRespectsNonCommutative)
{
   nir_op ops[] = {
      nir_op_iadd, nir_op_imul, nir_op_fmul, nir_op_fmin,     nir_op_fmax,
      nir_op_imin, nir_op_imax, nir_op_umin, nir_op_umax,     nir_op_iand,
      nir_op_ior,  nir_op_ixor, nir_op_isub, nir_op_uadd_sat, nir_op_iadd3,
   };

   for (nir_op op : ops) {
      SCOPED_TRACE(op);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "extended reduction ops");
      nir_def *start = nir_imm_int(&b, 0);
      nir_def *init_a = nir_imm_int(&b, 7);
      nir_def *init_b = nir_imm_int(&b, 7);
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *extra = nir_load_preamble(&b, 1, 32, .base = 2);

      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_phi_instr *a = nir_phi_instr_create(b.shader);
      nir_phi_instr *c = nir_phi_instr_create(b.shader);
      for (auto phi : {iv, a, c})
         nir_def_init(&phi->instr, &phi->def, 1, 32);

      nir_push_if(&b, nir_uge(&b, &iv->def, limit));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_def *next_a = NULL;
      nir_def *next_c = NULL;
      if (op == nir_op_iadd3) {
         next_a = nir_iadd3(&b, &a->def, next_iv, extra);
         next_c = nir_iadd3(&b, extra, next_iv, &c->def);
      } else if (nir_op_infos[op].algebraic_properties &
                 NIR_OP_IS_2SRC_COMMUTATIVE) {
         next_a = nir_build_alu2(&b, op, &a->def, next_iv);
         next_c = nir_build_alu2(&b, op, next_iv, &c->def);
      } else {
         next_a = nir_build_alu2(&b, op, &a->def, next_iv);
         next_c = nir_build_alu2(&b, op, &c->def, next_iv);
      }

      finish_loop_phi(loop, iv, start, next_iv);
      finish_loop_phi(loop, a, init_a, next_a);
      finish_loop_phi(loop, c, init_b, next_c);
      nir_pop_loop(&b, loop);

      nir_intrinsic_instr *out_a =
         nir_store_global(&b, &a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_intrinsic_instr *out_c =
         nir_store_global(&b, &c->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);

      nir_validate_shader(b.shader, "before merging extended op");
      EXPECT_TRUE(agx_nir_opt_loop_accumulators(b.shader));
      nir_validate_shader(b.shader, "after merging extended op");
      EXPECT_EQ(out_a->src[0].ssa, out_c->src[0].ssa);
      EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative: non-commutative isub with swapped operands & mismatched nsw. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "non-commutative negative");
   nir_def *start = nir_imm_int(&b, 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *sub_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *sub_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *nsw_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *nsw_b = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, sub_a, sub_b, nsw_a, nsw_b})
      nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_push_if(&b, nir_uge(&b, &iv->def, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_def *next_nsw_a = nir_iadd(&b, &nsw_a->def, next_iv);
   nir_def_as_alu(next_nsw_a)->no_signed_wrap = true;
   nir_def *next_nsw_b = nir_iadd(&b, &nsw_b->def, next_iv);

   finish_loop_phi(loop, iv, start, next_iv);
   finish_loop_phi(loop, sub_a, start, nir_isub(&b, &sub_a->def, next_iv));
   finish_loop_phi(loop, sub_b, start, nir_isub(&b, next_iv, &sub_b->def));
   finish_loop_phi(loop, nsw_a, start, next_nsw_a);
   finish_loop_phi(loop, nsw_b, start, next_nsw_b);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *out_sub_a =
      nir_store_global(&b, &sub_a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_intrinsic_instr *out_sub_b =
      nir_store_global(&b, &sub_b->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);
   nir_intrinsic_instr *out_nsw_a =
      nir_store_global(&b, &nsw_a->def, nir_imm_int64(&b, 0x1008), .align_mul = 4);
   nir_intrinsic_instr *out_nsw_b =
      nir_store_global(&b, &nsw_b->def, nir_imm_int64(&b, 0x100c), .align_mul = 4);

   nir_validate_shader(b.shader, "before negative non-commutative check");
   EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
   EXPECT_NE(out_sub_a->src[0].ssa, out_sub_b->src[0].ssa);
   EXPECT_NE(out_nsw_a->src[0].ssa, out_nsw_b->src[0].ssa);
   ralloc_free(b.shader);
}

TEST(NirLoopAccumulators, MergesBcselConditionalAndDirectLatchAccumulators)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bcsel accumulators");
   nir_def *start = nir_imm_int(&b, 0);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *thresh = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 2);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *sel_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *sel_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *sel_opposite = nir_phi_instr_create(b.shader);
   nir_phi_instr *latch_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *latch_b = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, sel_a, sel_b, sel_opposite, latch_a, latch_b})
      nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_push_if(&b, nir_uge(&b, &iv->def, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_def *term = nir_u2f32(&b, next_iv);
   nir_def *cond = nir_flt(&b, term, thresh);
   nir_def *ncond = nir_inot(&b, cond);

   /* sel_a and sel_b update under the same condition (one via inot + swapped
    * arms) and commuted fadd; sel_opposite updates on the opposite condition.
    */
   nir_def *next_sel_a =
      nir_bcsel(&b, cond, nir_fadd(&b, &sel_a->def, term), &sel_a->def);
   nir_def *next_sel_b =
      nir_bcsel(&b, ncond, &sel_b->def, nir_fadd(&b, term, &sel_b->def));
   nir_def *next_sel_opp =
      nir_bcsel(&b, cond, &sel_opposite->def,
                nir_fadd(&b, &sel_opposite->def, term));

   /* Direct conditional latch (e.g. tracking best hit index). */
   nir_def *next_latch_a = nir_bcsel(&b, cond, next_iv, &latch_a->def);
   nir_def *next_latch_b = nir_bcsel(&b, ncond, &latch_b->def, next_iv);

   finish_loop_phi(loop, iv, start, next_iv);
   finish_loop_phi(loop, sel_a, zero, next_sel_a);
   finish_loop_phi(loop, sel_b, zero, next_sel_b);
   finish_loop_phi(loop, sel_opposite, zero, next_sel_opp);
   finish_loop_phi(loop, latch_a, start, next_latch_a);
   finish_loop_phi(loop, latch_b, start, next_latch_b);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *out_sel_a =
      nir_store_global(&b, &sel_a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_intrinsic_instr *out_sel_b =
      nir_store_global(&b, &sel_b->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);
   nir_intrinsic_instr *out_sel_opp =
      nir_store_global(&b, &sel_opposite->def, nir_imm_int64(&b, 0x1008), .align_mul = 4);
   nir_intrinsic_instr *out_latch_a =
      nir_store_global(&b, &latch_a->def, nir_imm_int64(&b, 0x100c), .align_mul = 4);
   nir_intrinsic_instr *out_latch_b =
      nir_store_global(&b, &latch_b->def, nir_imm_int64(&b, 0x1010), .align_mul = 4);

   nir_validate_shader(b.shader, "before merging bcsel accumulators");
   EXPECT_TRUE(agx_nir_opt_loop_accumulators(b.shader));
   nir_validate_shader(b.shader, "after merging bcsel accumulators");

   EXPECT_EQ(out_sel_a->src[0].ssa, out_sel_b->src[0].ssa);
   EXPECT_NE(out_sel_a->src[0].ssa, out_sel_opp->src[0].ssa);
   EXPECT_EQ(out_latch_a->src[0].ssa, out_latch_b->src[0].ssa);
   EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
   ralloc_free(b.shader);
}

TEST(NirLoopAccumulators, MergesChainedAccumulatorsAndKeepsDistinctBitSizes)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "chained and bit sizes");
   nir_def *start = nir_imm_int(&b, 0);
   nir_def *zero32 = nir_imm_float(&b, 0.0f);
   nir_def *init_u16 = nir_imm_intN_t(&b, 2, 16);
   nir_def *step_u16 = nir_imm_intN_t(&b, 3, 16);
   nir_def *init_u32 = nir_imm_intN_t(&b, 2, 32);
   nir_def *step_u32 = nir_imm_intN_t(&b, 3, 32);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *outer_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *outer_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *inner_a = nir_phi_instr_create(b.shader);
   nir_phi_instr *inner_b = nir_phi_instr_create(b.shader);
   nir_phi_instr *cnt32 = nir_phi_instr_create(b.shader);
   nir_phi_instr *cnt16 = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, outer_a, outer_b, inner_a, inner_b, cnt32})
      nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_def_init(&cnt16->instr, &cnt16->def, 1, 16);

   nir_push_if(&b, nir_uge(&b, &iv->def, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_def *term = nir_u2f32(&b, next_iv);

   /* Insert inner phis first so outer_a/outer_b end up earlier in the header
    * block (insert at head) and require a second fixpoint iteration to merge.
    * cnt16 and cnt32 share identical constant bit patterns (2 and 3) and op
    * (iadd) and differ only in bit_size.
    */
   finish_loop_phi(loop, inner_b, zero32, nir_fadd(&b, term, &inner_b->def));
   finish_loop_phi(loop, inner_a, zero32, nir_fadd(&b, &inner_a->def, term));
   finish_loop_phi(loop, outer_b, zero32,
                   nir_fadd(&b, &outer_b->def, &inner_b->def));
   finish_loop_phi(loop, outer_a, zero32,
                   nir_fadd(&b, &outer_a->def, &inner_a->def));
   finish_loop_phi(loop, cnt32, init_u32, nir_iadd(&b, &cnt32->def, step_u32));
   finish_loop_phi(loop, cnt16, init_u16, nir_iadd(&b, &cnt16->def, step_u16));
   finish_loop_phi(loop, iv, start, next_iv);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *out_inner_a =
      nir_store_global(&b, &inner_a->def, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_intrinsic_instr *out_inner_b =
      nir_store_global(&b, &inner_b->def, nir_imm_int64(&b, 0x1004), .align_mul = 4);
   nir_intrinsic_instr *out_outer_a =
      nir_store_global(&b, &outer_a->def, nir_imm_int64(&b, 0x1008), .align_mul = 4);
   nir_intrinsic_instr *out_outer_b =
      nir_store_global(&b, &outer_b->def, nir_imm_int64(&b, 0x100c), .align_mul = 4);
   nir_intrinsic_instr *out_cnt32 =
      nir_store_global(&b, &cnt32->def, nir_imm_int64(&b, 0x1010), .align_mul = 4);
   nir_intrinsic_instr *out_cnt16 =
      nir_store_global(&b, &cnt16->def, nir_imm_int64(&b, 0x1014), .align_mul = 2);

   nir_validate_shader(b.shader, "before merging chained accumulators");
   EXPECT_TRUE(agx_nir_opt_loop_accumulators(b.shader));
   nir_validate_shader(b.shader, "after merging chained accumulators");

   EXPECT_EQ(out_inner_a->src[0].ssa, out_inner_b->src[0].ssa);
   EXPECT_EQ(out_outer_a->src[0].ssa, out_outer_b->src[0].ssa);
   EXPECT_EQ(out_cnt32->src[0].ssa->bit_size, 32u);
   EXPECT_EQ(out_cnt16->src[0].ssa->bit_size, 16u);
   EXPECT_NE(out_cnt32->src[0].ssa, out_cnt16->src[0].ssa);
   EXPECT_FALSE(agx_nir_opt_loop_accumulators(b.shader));
   ralloc_free(b.shader);
}

} // namespace
