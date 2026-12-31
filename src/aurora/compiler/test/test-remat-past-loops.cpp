/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

#define VALUES 12

class RematPastLoops : public testing::Test {
 protected:
   nir_builder b;
   nir_def *id, *ptr;

   RematPastLoops()
   {
      init(MESA_SHADER_COMPUTE);
   }

   void init(mesa_shader_stage stage)
   {
      b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                         "remat_past_loops");
      id = stage == MESA_SHADER_FRAGMENT
              ? nir_u2f32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
              : nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   }

   unsigned count(nir_intrinsic_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
      return n;
   }

   ~RematPastLoops()
   {
      ralloc_free(b.shader);
   }

   enum in_loop { NOTHING, STORE, RETURN };

   /* Reads `used`, and nothing else from outside. */
   nir_def *loop(nir_def *used, enum in_loop what = NOTHING)
   {
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, acc, nir_imm_float(&b, 0), 1);
      nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *n = nir_load_var(&b, i);
         nir_break_if(&b, nir_uge_imm(&b, n, 8));
         nir_store_var(&b, acc, nir_ffma(&b, nir_load_var(&b, acc), used, used), 1);
         nir_store_var(&b, i, nir_iadd_imm(&b, n, 1), 1);
         if (what == STORE)
            nir_store_shared(&b, n, nir_imm_int(&b, 0));
         if (what == RETURN) {
            nir_push_if(&b, nir_flt_imm(&b, nir_load_var(&b, acc), -1.0));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_loop(&b, loop);
      return nir_load_var(&b, acc);
   }

   void finish(nir_def *result)
   {
      nir_store_global(&b, result, ptr);
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "before");
   }

   bool run()
   {
      bool progress = agx_nir_opt_remat_past_loops(b.shader, 3, 16);
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after cleanup");
      return progress;
   }

   /* Halves that are live through the loop without being read there */
   unsigned waiting()
   {
      nir_metadata_require(b.impl, nir_metadata_block_index);
      nir_loop *loop = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_loop)
            loop = nir_cf_node_as_loop(node);
      }
      const unsigned first = nir_loop_first_block(loop)->index;
      const unsigned last = nir_loop_last_block(loop)->index;

      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         if (block->index >= first)
            break;
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || instr->type == nir_instr_type_load_const ||
                (instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_load_preamble))
               continue;
            bool in = false, after = false;
            nir_foreach_use_including_if(use, def) {
               nir_block *ub =
                  nir_src_is_if(use)
                     ? nir_cf_node_as_block(
                          nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
                     : nir_src_use_instr(use)->block;
               in |= ub->index >= first && ub->index <= last;
               after |= ub->index > last;
            }
            if (after && !in)
               n += def->num_components * def->bit_size / 16;
         }
      }
      return n;
   }
};

/* The loop needs the root of all values, so none has to wait for its end */
TEST_F(RematPastLoops, ArithmeticIsComputedAgain)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 2.5), i);
      early = nir_fadd(&b, early, nir_fsin(&b, v[i]));
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(waiting(), VALUES * 2u);
   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);
}

/* The results of an if are computed again together with the if */
TEST_F(RematPastLoops, BranchIsComputedAgain)
{
   nir_def *t[VALUES], *e[VALUES], *v[VALUES];
   nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 3.0));
   for (unsigned i = 0; i < VALUES; ++i)
      t[i] = nir_fmul_imm(&b, id, i + 1.5);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      e[i] = nir_fadd_imm(&b, id, i + 0.5);
   nir_pop_if(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_if_phi(&b, t[i], e[i]);
   nir_def *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i)
      early = nir_fadd(&b, early, v[i]);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(waiting(), VALUES * 2u);
   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body)
      ifs += node->type == nir_cf_node_if;
   EXPECT_EQ(ifs, 2u);
}

/* One value that everything comes from is all that has to be kept of a load
 * that may not be repeated. */
TEST_F(RematPastLoops, KeepsWhatCannotBeRepeated)
{
   nir_def *root = nir_load_global(&b, 1, 32, ptr);
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fmul_imm(&b, root, i + 2.5);
      early = nir_fadd(&b, early, v[i]);
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_TRUE(run());
   EXPECT_EQ(waiting(), 2u);

   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block)
         loads += instr->type == nir_instr_type_intrinsic &&
                  nir_instr_as_intrinsic(instr)->intrinsic ==
                     nir_intrinsic_load_global;
   }
   EXPECT_EQ(loads, 1u);
}

TEST_F(RematPastLoops, LeavesIndependentValuesAlone)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
      early = nir_fadd(&b, early, v[i]);
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_FALSE(run());
   EXPECT_EQ(waiting(), VALUES * 2u);
}

/* A load may be repeated only if nothing wrote memory in between. This must not
 * depend on shader_info, which these shaders do not fill in. */
TEST_F(RematPastLoops, StoreInLoopKeepsLoads)
{
   for (enum in_loop what : {NOTHING, STORE}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_COMPUTE);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early), what);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      /* At 1 half each, repeating them is worth it */
      bool progress = agx_nir_opt_remat_past_loops(b.shader, 1, 8);
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(progress, what == NOTHING);
      EXPECT_EQ(count(nir_intrinsic_load_global_constant),
                what == NOTHING ? VALUES * 2u : VALUES);
   }
}

/* Behind a return, a quad may have lost the threads that a derivative needs. */
TEST_F(RematPastLoops, ReturnInLoopKeepsDerivatives)
{
   for (enum in_loop what : {NOTHING, RETURN}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_ddx(&b, nir_fmul_imm(&b, id, i + 1.5));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early), what);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_EQ(run(), what == NOTHING);
      EXPECT_EQ(count(nir_intrinsic_ddx), what == NOTHING ? VALUES * 2u : VALUES);
   }
}

/* The arm of an if whose other arm returns hands over values without phis.
 * That if is not repeated, so they do not count as a gain. */
TEST_F(RematPastLoops, ValuesBehindReturnAreKept)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 3.0));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fmul_imm(&b, id, i + 1.5);
      early = nir_fadd(&b, early, v[i]);
   }
   nir_pop_if(&b, nif);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_FALSE(run());
   EXPECT_EQ(waiting(), VALUES * 2u);
}

/* Chains are as long as the shader */
TEST_F(RematPastLoops, LongChain)
{
   nir_def *v[VALUES], *x = id;
   for (unsigned i = 0; i < VALUES; ++i) {
      for (unsigned j = 0; j < 4000; ++j)
         x = nir_fadd_imm(&b, nir_fmul_imm(&b, x, 1.5), 0.25);
      v[i] = x;
   }
   nir_def *early = nir_fsin(&b, x);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);
}
