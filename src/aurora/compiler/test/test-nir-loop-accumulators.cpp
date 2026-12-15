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

} // namespace
