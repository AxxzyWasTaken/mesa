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

   unsigned count_alu(nir_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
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

   bool run(unsigned load_cost = 3, unsigned min_gain = 16,
            unsigned dup_cost_num = 0, unsigned dup_cost_den = 1)
   {
      bool progress =
         (dup_cost_num == 0 && dup_cost_den == 1)
            ? agx_nir_opt_remat_past_loops(b.shader, load_cost, min_gain)
            : agx_nir_opt_remat_past_loops_ex(b.shader, load_cost, min_gain,
                                              dup_cost_num, dup_cost_den);
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      while (nir_opt_dead_cf(b.shader))
         nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after cleanup");
      return progress;
   }

   static bool node_has_loop(const nir_cf_node *node)
   {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type != nir_cf_node_if)
         return false;
      const nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(const nir_cf_node, child, node, &nif->then_list) {
         if (node_has_loop(child))
            return true;
      }
      foreach_list_typed(const nir_cf_node, child, node, &nif->else_list) {
         if (node_has_loop(child))
            return true;
      }
      return false;
   }

   /* Halves that are live through the loop region without being read there */
   unsigned waiting()
   {
      nir_metadata_require(b.impl, nir_metadata_block_index);
      nir_cf_node *first_node = NULL, *last_node = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node_has_loop(node)) {
            last_node = node;
            first_node = first_node ? first_node : last_node;
         }
      }
      const unsigned first =
         nir_cf_node_as_block(nir_cf_node_prev(first_node))->index + 1;
      const unsigned last =
         nir_cf_node_as_block(nir_cf_node_next(last_node))->index - 1;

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

/* Loops guarded by a top-level if (e.g. if (light_count > 0) { loop { ... } })
 * are treated as a loop region so pre-loop values can be rematerialized past
 * the guarded loop. */
TEST_F(RematPastLoops, IfWrappedLoopRematsPreLoopValues)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 2.5), i);
      early = nir_fadd(&b, early, nir_fsin(&b, v[i]));
   }
   nir_if *guard = nir_push_if(&b, nir_flt_imm(&b, id, 100.0));
   nir_def *loop_res = loop(nir_fadd(&b, id, early));
   nir_push_else(&b, guard);
   nir_def *zero = nir_imm_float(&b, 0.0);
   nir_pop_if(&b, guard);
   nir_def *sum = nir_if_phi(&b, loop_res, zero);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(waiting(), VALUES * 2u);
   EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
   EXPECT_LE(waiting(), 2u);
}

/* A pure pre-loop if whose phis are only read after the loop moves past the
 * loop without duplicating the load feeding its condition, and cascading dead
 * pre-loop ifs are cleaned up completely. */
TEST_F(RematPastLoops, PurePreLoopIfMovesWithoutDuplicatingLoad)
{
   nir_def *cond_val = nir_load_global_constant(&b, 1, 32, ptr);
   nir_def *t1[VALUES], *e1[VALUES], *v1[VALUES];
   nir_if *if1 = nir_push_if(&b, nir_flt_imm(&b, cond_val, 1.0));
   for (unsigned i = 0; i < VALUES; ++i)
      t1[i] = nir_load_global_constant(&b, 1, 32,
                                       nir_iadd_imm(&b, ptr, (i + 1) * 4));
   nir_push_else(&b, if1);
   for (unsigned i = 0; i < VALUES; ++i)
      e1[i] = nir_imm_float(&b, i + 0.5);
   nir_pop_if(&b, if1);
   for (unsigned i = 0; i < VALUES; ++i)
      v1[i] = nir_if_phi(&b, t1[i], e1[i]);

   /* Second cascading pure pre-loop if driven by v1[0] */
   nir_def *t2[VALUES], *e2[VALUES], *v2[VALUES];
   nir_if *if2 = nir_push_if(&b, nir_flt_imm(&b, v1[0], 0.5));
   for (unsigned i = 0; i < VALUES; ++i)
      t2[i] = nir_fmul_imm(&b, v1[i], 2.0);
   nir_push_else(&b, if2);
   for (unsigned i = 0; i < VALUES; ++i)
      e2[i] = nir_fadd_imm(&b, v1[i], 1.0);
   nir_pop_if(&b, if2);
   for (unsigned i = 0; i < VALUES; ++i)
      v2[i] = nir_if_phi(&b, t2[i], e2[i]);

   nir_def *sum = loop(id);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fadd(&b, sum, v2[i]);
   finish(sum);

   EXPECT_EQ(count(nir_intrinsic_load_global_constant), VALUES + 1u);
   EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
   EXPECT_EQ(waiting(), 0u);
   /* Zero loads duplicated */
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), VALUES + 1u);

   /* Both dead pre-loop ifs removed; only the two moved post-loop ifs remain */
   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body)
      ifs += node->type == nir_cf_node_if;
   EXPECT_EQ(ifs, 2u);
}

/* A pre-loop if whose phi IS read inside the loop stays pre-loop, and its
 * condition load is not duplicated when load_cost forbids duplication. */
TEST_F(RematPastLoops, PreLoopIfReadInLoopKeepsConditionLoad)
{
   nir_def *cond_val = nir_load_global_constant(&b, 1, 32, ptr);
   nir_def *t[VALUES], *e[VALUES], *v[VALUES];
   nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, cond_val, 1.0));
   for (unsigned i = 0; i < VALUES; ++i)
      t[i] = nir_fmul_imm(&b, id, i + 1.5);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      e[i] = nir_fadd_imm(&b, id, i + 0.5);
   nir_pop_if(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_if_phi(&b, t[i], e[i]);

   nir_def *sum = loop(v[0]);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(count(nir_intrinsic_load_global_constant), 1u);
   EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
   /* The condition load is kept across the loop rather than duplicated */
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), 1u);
}

/* A pre-loop load not read by the loop itself, but feeding a fixed consumer
 * that stays pre-loop, must still not be duplicated when load_cost >= INF. */
TEST_F(RematPastLoops, ThreeVertexBlocksLoadDuplicationForKeptConsumer)
{
   nir_def *root = nir_load_global_constant(&b, 1, 32, ptr);
   /* Fixed non-reorderable load depending on root (not used inside the loop,
    * only after it), forcing root to remain executed pre-loop. */
   nir_def *fixed_addr =
      nir_iadd(&b, ptr, nir_u2u64(&b, nir_f2u32(&b, root)));
   nir_def *kept = nir_load_global(&b, 1, 32, fixed_addr);

   nir_def *v[VALUES];
   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_fmul_imm(&b, root, i + 2.5);

   nir_def *sum = loop(id);
   sum = nir_fadd(&b, sum, kept);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(count(nir_intrinsic_load_global_constant), 1u);
   EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
   /* root must be kept (2h) alongside kept (2h) and NEVER duplicated! */
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), 1u);
   EXPECT_EQ(count(nir_intrinsic_load_global), 1u);
   EXPECT_EQ(waiting(), 4u);
}

/* Inclusion-minimal t-side cut keeps a 1-to-1 derived ALU value in registers
 * instead of recomputing it for zero register savings. */
TEST_F(RematPastLoops, EqualCostTieKeepsDerivedValue)
{
   /* root (2h) feeds one non-reorderable fixed load (so root stays pre-loop)
    * and one 2h derived chain d (fsin(root)), plus an independent batch of
    * values that cleanly move to satisfy min_gain. */
   nir_def *root = nir_load_global(&b, 1, 32, ptr);
   nir_def *derived = nir_fsin(&b, root);
   nir_def *early = nir_fadd_imm(&b, derived, 1.0);

   nir_def *moved[VALUES];
   for (unsigned i = 0; i < VALUES; ++i)
      moved[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 2.0), i);

   nir_def *sum = loop(nir_fadd(&b, id, early));
   sum = nir_fadd(&b, sum, derived);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, moved[i]);
   finish(sum);

   /* With dup_cost=0, keeping `derived` (2h) vs keeping `root` (2h) and
    * duplicating `fsin` ties on register halves: minimal t-side keeps `derived`
    * so fsin is not duplicated. */
   EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 0, 1));
   unsigned fsins = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_fsin)
            fsins++;
      }
   }
   EXPECT_EQ(fsins, 1u);
}

/* Tests both sides of the dup_cost cutoff (1/8 half per duplicated ALU op),
 * and contrasts duplication against pure movement of an identical chain. */
TEST_F(RematPastLoops, DupCostCutoffBothSidesAndPureMoveContrast)
{
   auto count_fadd = [&]() {
      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fadd)
               n++;
         }
      }
      return n;
   };

   /* Side 1 (below cutoff): 2 duplicated ALU ops per 2 saved halves
    * (dup cost 2/8 = 0.25h < 2h) -> rematerializes cleanly. */
   {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         nir_def *x = nir_fmul_imm(&b, id, i + 1.5);
         v[i] = nir_fadd_imm(&b, x, i + 0.25);
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early));
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
      EXPECT_LE(waiting(), 2u);
   }

   /* Side 2 (above cutoff): 20 duplicated ALU ops per 2 saved halves
    * (dup cost 20/8 = 2.5h > 2h) -> stays in registers, zero duplication. */
   {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         nir_def *x = nir_fadd_imm(&b, id, i + 0.5);
         for (unsigned step = 0; step < 19; ++step)
            x = nir_fadd_imm(&b, x, 0.125 * (step + 1));
         v[i] = x;
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early));
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      const unsigned before_fadds = count_fadd();
      EXPECT_FALSE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
      EXPECT_EQ(waiting(), VALUES * 2u);
      EXPECT_EQ(count_fadd(), before_fadds);
   }

   /* Pure move contrast: identical 20-op ALU chains with NO pre-loop/in-loop
    * consumer move past the loop with zero duplication cost. */
   {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES];
      for (unsigned i = 0; i < VALUES; ++i) {
         nir_def *x = nir_fadd_imm(&b, id, i + 0.5);
         for (unsigned step = 0; step < 19; ++step)
            x = nir_fadd_imm(&b, x, 0.125 * (step + 1));
         v[i] = x;
      }
      nir_def *sum = loop(id);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      const unsigned before_fadds = count_fadd();
      EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
      EXPECT_EQ(waiting(), 0u);
      EXPECT_EQ(count_fadd(), before_fadds);
   }
}

/* Fragment intrinsics (barycentric centroid, back_face_agx) are classified
 * free, and demote/store inside an if-wrapped loop still blocks unsafe motion. */
TEST_F(RematPastLoops, FragmentFreeIntrinsicsAndIfLoopSideEffects)
{
   /* Free fragment intrinsics remat without keeping registers across the loop */
   {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *bary = nir_load_barycentric_centroid(&b, 32, .interp_mode = 0);
      nir_def *bf = nir_load_back_face_agx(&b, 1);
      nir_def *bf_f = nir_b2f32(&b, bf);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         nir_def *x = nir_fadd(&b, nir_channel(&b, bary, i & 1), bf_f);
         v[i] = nir_fmul_imm(&b, x, i + 1.5);
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early));
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_TRUE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
      EXPECT_LE(waiting(), 2u);
   }

   /* demote inside an if-wrapped loop blocks ddx rematerialization */
   {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES];
      for (unsigned i = 0; i < VALUES; ++i)
         v[i] = nir_ddx(&b, nir_fmul_imm(&b, id, i + 1.5));

      nir_if *guard = nir_push_if(&b, nir_flt_imm(&b, id, 100.0));
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *idx =
         nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
      nir_store_var(&b, acc, nir_imm_float(&b, 0), 1);
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);
      nir_loop *lp = nir_push_loop(&b);
      {
         nir_def *n = nir_load_var(&b, idx);
         nir_break_if(&b, nir_uge_imm(&b, n, 8));
         nir_demote_if(&b, nir_flt_imm(&b, id, -1.0));
         nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), id), 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, n, 1), 1);
      }
      nir_pop_loop(&b, lp);
      nir_def *lres = nir_load_var(&b, acc);
      nir_push_else(&b, guard);
      nir_def *z = nir_imm_float(&b, 0.0);
      nir_pop_if(&b, guard);
      nir_def *sum = nir_if_phi(&b, lres, z);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_FALSE(run(AGX_REMAT_NO_DUP_LOADS, 8, 1, 8));
      EXPECT_EQ(count(nir_intrinsic_ddx), (unsigned)VALUES);
   }
}

/* End-to-end AGX3B fragment compile: high live-across-loop register pressure
 * from pre-loop ALU derivations (used both before and after a guarded loop so
 * LCA sinking cannot move them) plus a pure pre-loop if lifts occupancy cleanly
 * with zero spills/scratch and zero load duplication, while a contrasting
 * tight-loop shader with all values needed inside the loop stays clean and
 * spill-free without bloating loop instructions. */
TEST_F(RematPastLoops, Agx3bFragmentCompileLiftAndContrastingTightLoop)
{
   auto compile_agx3b_fs = [](bool all_used_in_loop,
                              struct agx_shader_info *info_out) {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_remat_fs");
      nir_def *p = nir_load_preamble(&fb, 1, 64, .base = 0);
      nir_def *count_u = nir_load_preamble(&fb, 1, 32, .base = 4);
      nir_def *coord = nir_load_pixel_coord(&fb);
      nir_def *fx = nir_u2f32(&fb, nir_channel(&fb, coord, 0));
      nir_def *fy = nir_u2f32(&fb, nir_channel(&fb, coord, 1));
      nir_def *base0 = nir_load_global_constant(&fb, 4, 32, p, .align_mul = 16);
      nir_def *base1 = nir_load_global_constant(
         &fb, 4, 32, nir_iadd_imm(&fb, p, 16), .align_mul = 16);
      nir_def *bx = nir_channel(&fb, base0, 0);
      nir_def *by = nir_channel(&fb, base0, 1);
      nir_def *bz = nir_channel(&fb, base1, 0);
      nir_def *bw = nir_channel(&fb, base1, 1);

      /* Working set genuinely held across the loop (6 vec4 = 48 halves, plus
       * loop/base temporaries -> ~88 halves) so baseline sits on the 128+ GPR
       * occupancy floor unless the post-loop-only derivations below are
       * rematerialized past the loop. */
      constexpr unsigned HELD = 6;
      nir_def *held_v[HELD];
      for (unsigned i = 0; i < HELD; ++i) {
         nir_def *k = nir_imm_float(&fb, (float)(i + 1) * 0.19f);
         nir_def *v = nir_ffma(&fb, base0, nir_replicate(&fb, k, 4), base1);
         for (unsigned s = 0; s < 10; ++s) {
            nir_def *c = nir_imm_float(&fb, 0.11f * (float)(i + s + 1));
            v = nir_ffma(&fb, v, nir_replicate(&fb, fx, 4),
                         nir_ffma(&fb, base1, nir_replicate(&fb, c, 4), base0));
         }
         held_v[i] = v;
      }

      /* 10 independent cheap pre-loop ALU vec2 derivations (40 halves if kept,
       * costing only 20 ffmads to recompute) read both before the loop
       * (blocking LCA sinking) and after the guarded loop. */
      constexpr unsigned N = 10;
      nir_def *pre_vals[N];
      nir_def *early = nir_imm_float(&fb, 0.0f);
      for (unsigned i = 0; i < N; ++i) {
         nir_def *k0 = nir_imm_float(&fb, (float)(i + 1) * 0.37f);
         nir_def *k1 = nir_imm_float(&fb, (float)(i + 3) * 0.23f);
         nir_def *a = nir_ffma(&fb, fx, k0, bx);
         nir_def *c = nir_ffma(&fb, fy, k1, by);
         pre_vals[i] = nir_vec2(&fb, a, c);
         early = nir_ffma(&fb, a, c, early);
      }

      /* Pure pre-loop if whose phis (16 halves) are consumed after the loop
       * (and inside the loop in the contrasting tight-loop variant). */
      nir_def *cond = nir_flt(&fb, bw, bz);
      nir_def *if_t[2], *if_e[2], *if_phi[2];
      nir_if *pre_if = nir_push_if(&fb, cond);
      for (unsigned i = 0; i < 2; ++i)
         if_t[i] = nir_load_global_constant(
            &fb, 4, 32, nir_iadd_imm(&fb, p, 32 + i * 16), .align_mul = 16);
      nir_push_else(&fb, pre_if);
      for (unsigned i = 0; i < 2; ++i)
         if_e[i] = nir_imm_vec4(&fb, (float)i, 1.0f, 2.0f, 3.0f);
      nir_pop_if(&fb, pre_if);
      for (unsigned i = 0; i < 2; ++i)
         if_phi[i] = nir_if_phi(&fb, if_t[i], if_e[i]);

      /* Guarded dynamic loop consuming `held_v` and `early` */
      nir_variable *acc =
         nir_local_variable_create(fb.impl, glsl_vec4_type(), "acc");
      nir_variable *idx =
         nir_local_variable_create(fb.impl, glsl_uint_type(), "idx");
      nir_store_var(&fb, acc, nir_replicate(&fb, early, 4), 0xf);
      nir_store_var(&fb, idx, nir_imm_int(&fb, 0), 1);

      nir_if *guard = nir_push_if(&fb, nir_ine_imm(&fb, count_u, 0));
      nir_loop *lp = nir_push_loop(&fb);
      lp->control = nir_loop_control_dont_unroll;
      {
         nir_def *n = nir_load_var(&fb, idx);
         nir_break_if(&fb, nir_uge(&fb, n, count_u));
         nir_def *cur = nir_load_var(&fb, acc);
         nir_def *laddr = nir_iadd(&fb, p, nir_u2u64(&fb, nir_ishl_imm(&fb, n, 4)));
         nir_def *l0 = nir_load_global_constant(&fb, 4, 32, laddr, .align_mul = 16);
         nir_def *l1 = nir_load_global_constant(
            &fb, 4, 32, nir_iadd_imm(&fb, laddr, 16), .align_mul = 16);
         nir_def *prod = nir_ffma(&fb, l0, l1, cur);
         for (unsigned i = 0; i < HELD; ++i)
            prod = nir_ffma(&fb, prod, held_v[i], l0);
         if (all_used_in_loop) {
            nir_def *mix = nir_imm_float(&fb, 0.0f);
            for (unsigned i = 0; i < N; ++i)
               mix = nir_fadd(&fb, mix, nir_channel(&fb, pre_vals[i], 0));
            for (unsigned i = 0; i < 2; ++i)
               prod = nir_fadd(&fb, prod, if_phi[i]);
            prod = nir_fadd(&fb, prod, nir_replicate(&fb, mix, 4));
         }
         nir_store_var(&fb, acc, prod, 0xf);
         nir_store_var(&fb, idx, nir_iadd_imm(&fb, n, 1), 1);
      }
      nir_pop_loop(&fb, lp);
      nir_pop_if(&fb, guard);

      nir_def *out_v = nir_load_var(&fb, acc);
      for (unsigned i = 0; i < 2; ++i)
         out_v = nir_fadd(&fb, out_v, if_phi[i]);
      for (unsigned i = 0; i < N; ++i) {
         nir_def *v = pre_vals[i];
         nir_def *v4 = nir_vec4(&fb, nir_channel(&fb, v, 0),
                                nir_channel(&fb, v, 1),
                                nir_channel(&fb, v, 0),
                                nir_channel(&fb, v, 1));
         out_v = nir_ffma(&fb, out_v, v4, v4);
      }
      nir_export_agx(&fb, out_v, .base = 0);
      nir_lower_vars_to_ssa(fb.shader);
      agx_preprocess_nir_native(fb.shader, AGX_CHIP_G16G);

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.reserved_preamble = 16;
      key.no_preamble = true;
      key.has_scratch = true;
      struct agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(fb.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(fb.shader);
      return ok;
   };

   struct agx_shader_info lifted = {}, tight = {};
   ASSERT_TRUE(compile_agx3b_fs(false, &lifted));
   ASSERT_TRUE(compile_agx3b_fs(true, &tight));

   /* Both shaders compile spill-free with zero duplicated loads (2 base +
    * 2 if + 2 loop = 6 loads), and the post-loop-only shader lifts to a
    * strictly higher occupancy tier than the contrasting tight-loop shader. */
   EXPECT_EQ(lifted.stats.spills, 0u);
   EXPECT_EQ(lifted.stats.fills, 0u);
   EXPECT_EQ(lifted.scratch_size, 0u);
   EXPECT_LE(lifted.nr_gprs, 112u);
   EXPECT_LE(lifted.device_loads, 6u);
   EXPECT_LE(lifted.loop_device_loads, 2u);

   EXPECT_EQ(tight.stats.spills, 0u);
   EXPECT_EQ(tight.stats.fills, 0u);
   EXPECT_EQ(tight.scratch_size, 0u);
   EXPECT_LE(tight.device_loads, 6u);
   EXPECT_LE(tight.loop_device_loads, 2u);
   EXPECT_LE(tight.stats.instrs, 580u);
   EXPECT_GT(tight.nr_gprs, lifted.nr_gprs);
   EXPECT_GT(agx_occupancy_for_register_count(lifted.nr_gprs).max_threads,
             agx_occupancy_for_register_count(tight.nr_gprs).max_threads);
}

/* Mixed loop regions: an earlier if-wrapped helper loop before a top-level
 * main loop must not prevent values defined between the two loops from being
 * rematerialized past the main loop. */
TEST_F(RematPastLoops, MixedRegionGuardedLoopBeforeTopLoopPreservesInnerValues)
{
   nir_def *a = nir_load_global(&b, 4, 32, ptr);
   nir_def *c0 = nir_fge_imm(&b, nir_channel(&b, a, 0), 0.5f);

   nir_if *early_if = nir_push_if(&b, c0);
   nir_def *e_res = loop(nir_channel(&b, a, 1));
   nir_push_else(&b, early_if);
   nir_def *e_zero = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, early_if);
   nir_def *e_phi = nir_if_phi(&b, e_res, e_zero);

   /* Values defined after the early guarded loop, used before and after the
    * top-level main loop. */
   nir_def *v[VALUES];
   nir_def *pre = nir_fadd(&b, e_phi, nir_channel(&b, a, 2));
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fadd(&b, a, nir_imm_vec4(&b, i, i + 1, i + 2, i + 3));
      pre = nir_fadd(&b, pre, nir_channel(&b, v[i], 0));
   }

   nir_def *main_res = loop(nir_fadd(&b, pre, nir_channel(&b, a, 3)));
   nir_def *sum = nir_replicate(&b, main_res, 4);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   unsigned before_fadd = count_alu(nir_op_fadd);
   EXPECT_TRUE(run(3, 16));
   EXPECT_GE(count_alu(nir_op_fadd), before_fadd + VALUES);
}

/* Mixed loop regions: a later if-wrapped helper loop after a top-level main
 * loop must not turn values read in the middle combine into zero-cost `held`
 * values across the main loop. */
TEST_F(RematPastLoops, MixedRegionTopLoopBeforeGuardedLoopPreservesMidCombine)
{
   nir_def *a = nir_load_global(&b, 4, 32, ptr);
   nir_def *v[VALUES];
   nir_def *pre = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fadd(&b, a, nir_imm_vec4(&b, i, i + 1, i + 2, i + 3));
      pre = nir_fadd(&b, pre, nir_channel(&b, v[i], 0));
   }

   nir_def *main_res = loop(nir_fadd(&b, pre, nir_channel(&b, a, 3)));
   nir_def *mid = nir_replicate(&b, main_res, 4);
   for (unsigned i = 0; i < VALUES; ++i)
      mid = nir_fmul(&b, mid, v[i]);

   nir_def *c1 = nir_fge_imm(&b, nir_channel(&b, mid, 0), 0.5f);
   nir_if *late_if = nir_push_if(&b, c1);
   nir_def *l_res = loop(nir_channel(&b, mid, 1));
   nir_push_else(&b, late_if);
   nir_def *l_zero = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, late_if);
   nir_def *l_phi = nir_if_phi(&b, l_res, l_zero);

   finish(nir_fadd(&b, mid, nir_replicate(&b, l_phi, 4)));

   unsigned before_fadd = count_alu(nir_op_fadd);
   EXPECT_TRUE(run(3, 16));
   EXPECT_GE(count_alu(nir_op_fadd), before_fadd + VALUES);
}

/* Mixed loop regions: loads read only through a back-edge-accumulated value
 * inside an earlier if-wrapped loop must stay marked `inside` so they are
 * never duplicated under AGX_REMAT_NO_DUP_LOADS. */
TEST_F(RematPastLoops,
       MixedRegionGuardedLoopBeforeTopLoopDoesNotDuplicateEarlyLoopLoad)
{
   nir_def *a0 = nir_load_global_constant(&b, 4, 32, ptr);
   nir_def *a1 =
      nir_load_global_constant(&b, 4, 32, nir_iadd_imm(&b, ptr, 16));
   nir_def *a2 =
      nir_load_global_constant(&b, 4, 32, nir_iadd_imm(&b, ptr, 32));
   nir_def *c0 = nir_fge_imm(&b, id, 0.5f);

   nir_if *early_if = nir_push_if(&b, c0);
   nir_variable *eacc =
      nir_local_variable_create(b.impl, glsl_float_type(), "eacc");
   nir_variable *ei = nir_local_variable_create(b.impl, glsl_uint_type(), "ei");
   nir_store_var(&b, eacc, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, ei, nir_imm_int(&b, 0), 1);
   nir_loop *el = nir_push_loop(&b);
   {
      nir_def *n = nir_load_var(&b, ei);
      nir_break_if(&b, nir_uge_imm(&b, n, 4));
      /* a0, a1, a2 are read ONLY via the loop back-edge of eacc. */
      nir_def *step =
         nir_fadd(&b, nir_channel(&b, a0, 0),
                  nir_fadd(&b, nir_channel(&b, a1, 0), nir_channel(&b, a2, 0)));
      nir_store_var(&b, eacc,
                    nir_ffma(&b, nir_load_var(&b, eacc), step, id), 1);
      nir_store_var(&b, ei, nir_iadd_imm(&b, n, 1), 1);
   }
   nir_pop_loop(&b, el);
   nir_def *e_res = nir_load_var(&b, eacc);
   nir_push_else(&b, early_if);
   nir_def *e_zero = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, early_if);
   nir_def *e_phi = nir_if_phi(&b, e_res, e_zero);

   nir_def *main_res = loop(e_phi);
   nir_def *sum = nir_fadd(&b, nir_replicate(&b, main_res, 4),
                           nir_fadd(&b, a0, nir_fadd(&b, a1, a2)));
   finish(sum);

   unsigned before_loads = count(nir_intrinsic_load_global_constant);
   EXPECT_FALSE(run(AGX_REMAT_NO_DUP_LOADS, 16, 1, 8));
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), before_loads);
}
