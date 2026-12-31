/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include <functional>
#include <gtest/gtest.h>
#include <random>
#include "agx_test.h"
#include "nir_workgroup_interp.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* agx_nir_opt_shared_pingpong() drops the barrier between consecutive exchanges
 * through shared memory, and has them alternate between two buffers if they
 * need to. Every shader here also runs before and after, to check that this
 * brings no race and changes no result.
 */

namespace {

/* What each subgroup of a pair loads: the word of the other one, those of both
 * at once, or its own.
 */
enum load_form {
   LOAD_PEER,
   LOAD_PAIR,
   LOAD_SELF,
};

/* Where in an exchange something else happens */
enum step {
   AFTER_STORE,
   AFTER_MIDDLE,
   AFTER_LOAD,
   AFTER_CLOSING,
};

constexpr enum step steps[] = {AFTER_STORE, AFTER_MIDDLE, AFTER_LOAD,
                               AFTER_CLOSING};

constexpr unsigned SCRATCH = 512;

class SharedPingpong : public testing::Test {
 protected:
   SharedPingpong()
   {
      init(64, SCRATCH + 8);
   }

   ~SharedPingpong()
   {
      ralloc_free(b.shader);
   }

   void init(unsigned wg, unsigned shared_size)
   {
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "shared pingpong");
      shader_info *info = &b.shader->info;
      info->internal = false;
      info->workgroup_size[0] = wg;
      info->workgroup_size[1] = info->workgroup_size[2] = 1;
      info->min_subgroup_size = info->max_subgroup_size = 32;
      info->shared_size = shared_size;

      out = nir_load_preamble(&b, 1, 64, .base = 0);
      input = nir_load_preamble(&b, 1, 32, .base = 4);
      subgroup = nir_load_subgroup_id(&b);
      index = nir_load_local_invocation_index(&b);
      lane = nir_load_subgroup_invocation(&b);
      value = nir_iadd(&b, input, subgroup);
      results = 0;
      at_step = nullptr;
   }

   void barrier(unsigned modes = nir_var_mem_shared,
                mesa_scope exec = SCOPE_WORKGROUP)
   {
      nir_barrier(&b, .execution_scope = exec,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = (nir_variable_mode)modes);
   }

   /* The other one of a pair */
   nir_def *other(nir_def *id)
   {
      return nir_ixor(&b, id, nir_imm_int(&b, 1));
   }

   nir_def *at(nir_def *slot, unsigned base = SCRATCH)
   {
      return nir_iadd_imm(&b, nir_ishl_imm(&b, slot, 2), base);
   }

   void store(nir_def *v, nir_def *offset)
   {
      nir_store_shared(&b, v, offset, .align_mul = 4);
   }

   nir_def *load(unsigned comps, nir_def *offset)
   {
      return nir_load_shared(&b, comps, 32, offset, .align_mul = comps * 4);
   }

   nir_def *exchange_load(enum load_form form, unsigned base)
   {
      switch (form) {
      case LOAD_PEER:
         return load(1, at(other(subgroup), base));
      case LOAD_SELF:
         return load(1, at(subgroup, base));
      case LOAD_PAIR: {
         nir_def *pair =
            load(2, at(nir_iand_imm(&b, subgroup, ~1u), base));
         return nir_iadd(&b, nir_imul_imm(&b, nir_channel(&b, pair, 0), 5),
                         nir_channel(&b, pair, 1));
      }
      }
      UNREACHABLE("bad form");
   }

   void reach(enum step s)
   {
      if (at_step)
         at_step(s);
   }

   /* An exchange behind its stores */
   void finish_exchange(enum load_form form = LOAD_PEER,
                        unsigned base = SCRATCH, bool close = true)
   {
      reach(AFTER_STORE);
      barrier();
      reach(AFTER_MIDDLE);
      nir_def *loaded = exchange_load(form, base);
      value = nir_iadd(&b, nir_imul_imm(&b, value, 3), loaded);
      reach(AFTER_LOAD);
      if (close)
         barrier();
      reach(AFTER_CLOSING);
   }

   /* Each subgroup stores the last result, and loads what another one had. */
   void exchange(enum load_form form = LOAD_PEER, unsigned base = SCRATCH,
                 bool close = true)
   {
      store(value, at(subgroup, base));
      finish_exchange(form, base, close);
   }

   /* Only store where the condition is true, or where it is false. */
   void store_if(nir_def *cond, nir_def *v, nir_def *offset,
                 bool in_else = false)
   {
      nir_push_if(&b, cond);
      if (in_else)
         nir_push_else(&b, NULL);
      store(v, offset);
      nir_pop_if(&b, NULL);
   }

   nir_def *lane_is(unsigned l)
   {
      return nir_ieq_imm(&b, lane, l);
   }

   /* An if that has nothing to do with shared memory */
   void pure_if()
   {
      nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, value, 1), 0));
      nir_def *x = nir_imul_imm(&b, value, 5);
      nir_push_else(&b, NULL);
      nir_def *y = nir_iadd(&b, value, nir_load_global(&b, 1, 32, out));
      nir_pop_if(&b, NULL);
      value = nir_if_phi(&b, x, y);
   }

   void store_result(nir_def *v)
   {
      nir_def *offset =
         nir_iadd_imm(&b, nir_ishl_imm(&b, index, 8), 4 * results++);
      nir_store_global(&b, v, nir_iadd(&b, out, nir_u2u64(&b, offset)),
                       .align_mul = 4);
   }

   unsigned count(nir_intrinsic_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
         }
      }
      return n;
   }

   void clean_up()
   {
      nir_validate_shader(b.shader, "built");
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cleaned up");
   }

   bool run_pass(const workgroup_interp &before)
   {
      EXPECT_FALSE(before.error);
      EXPECT_FALSE(before.race) << "the test itself has a race";
      EXPECT_FALSE(before.global.empty());

      const bool progress = agx_nir_opt_shared_pingpong(b.shader);
      nir_validate_shader(b.shader, "pingpong");

      const workgroup_interp after(b.shader);
      EXPECT_FALSE(after.error);
      EXPECT_FALSE(after.race);
      EXPECT_EQ(before.global, after.global);
      EXPECT_LE(after.barriers, before.barriers);
      return progress;
   }

   void expect_opt(unsigned barriers, unsigned shared_size)
   {
      store_result(value);
      clean_up();
      EXPECT_TRUE(run_pass(workgroup_interp(b.shader)));
      EXPECT_EQ(count(nir_intrinsic_barrier), barriers);
      EXPECT_EQ(b.shader->info.shared_size, shared_size);

      /* Nothing is left to do. */
      EXPECT_FALSE(run_pass(workgroup_interp(b.shader)));
   }

   void expect_refused()
   {
      store_result(value);
      clean_up();
      const unsigned barriers = count(nir_intrinsic_barrier);
      const unsigned shared_size = b.shader->info.shared_size;
      EXPECT_FALSE(run_pass(workgroup_interp(b.shader)));
      EXPECT_EQ(count(nir_intrinsic_barrier), barriers);
      EXPECT_EQ(b.shader->info.shared_size, shared_size);
   }

   nir_builder b = {};
   nir_def *out, *input, *subgroup, *index, *lane, *value;
   unsigned results;

   /* Called at each step of the exchanges */
   std::function<void(enum step)> at_step;
};

/* The second buffer starts at a multiple of 16, after the first one. */
constexpr unsigned SECOND = SCRATCH + 16;

TEST_F(SharedPingpong, Two)
{
   exchange();
   exchange();
   expect_opt(3, SECOND + 8);
}

TEST_F(SharedPingpong, Pairs)
{
   exchange(LOAD_PAIR);
   exchange(LOAD_PAIR);
   exchange(LOAD_PAIR);
   expect_opt(4, SECOND + 8);
}

TEST_F(SharedPingpong, Mixed)
{
   exchange(LOAD_PEER);
   exchange(LOAD_PAIR);
   exchange(LOAD_SELF);
   exchange(LOAD_PAIR);
   expect_opt(5, SECOND + 8);
}

TEST_F(SharedPingpong, Many)
{
   for (unsigned i = 0; i < 48; ++i)
      exchange(i % 3 ? LOAD_PAIR : LOAD_PEER);
   expect_opt(49, SECOND + 8);
}

TEST_F(SharedPingpong, WorkgroupSizes)
{
   for (unsigned wg : {128, 256, 512, 1024}) {
      SCOPED_TRACE(wg);
      const unsigned bytes = wg / 32 * 4;
      init(wg, SCRATCH + bytes);
      for (unsigned i = 0; i < 4; ++i)
         exchange(LOAD_PAIR);
      expect_opt(5, SCRATCH + bytes * 2);
   }
}

TEST_F(SharedPingpong, SeveralAccesses)
{
   init(64, SCRATCH + 16);
   for (unsigned i = 0; i < 3; ++i) {
      store(value, at(subgroup));
      store(nir_imul_imm(&b, value, 11), at(subgroup, SCRATCH + 8));
      barrier();
      nir_def *x = exchange_load(LOAD_PEER, SCRATCH);
      nir_def *y = exchange_load(LOAD_PAIR, SCRATCH + 8);
      barrier();
      value = nir_iadd(&b, nir_iadd(&b, value, x), y);
   }
   expect_opt(4, SCRATCH + 32);
}

/* Moving keeps the offset within 16 bytes, for the alignment. */
TEST_F(SharedPingpong, OddStart)
{
   init(64, 28);
   for (unsigned i = 0; i < 3; ++i)
      exchange(LOAD_PEER, 20);
   expect_opt(4, 32 + 4 + 8);
}

TEST_F(SharedPingpong, ApartAlready)
{
   init(64, SCRATCH + 24);
   for (unsigned i = 0; i < 3; ++i)
      exchange(LOAD_PAIR, SCRATCH + i * 8);
   expect_opt(4, SCRATCH + 24);
}

TEST_F(SharedPingpong, SeveralClosingBarriers)
{
   exchange();
   barrier();
   exchange();
   barrier();
   expect_opt(4, SECOND + 8);
}

/* The barrier at the end stays, so an odd number of them is no problem. */
TEST_F(SharedPingpong, Loop)
{
   for (unsigned n = 2; n < 6; ++n) {
      SCOPED_TRACE(n);
      init(64, SCRATCH + 8);

      nir_variable *var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "value");
      nir_variable *i =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, var, value, 1);
      nir_store_var(&b, i, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), 5));
         value = nir_load_var(&b, var);
         for (unsigned j = 0; j < n; ++j)
            exchange(j % 2 ? LOAD_PAIR : LOAD_PEER);
         nir_store_var(&b, var, value, 1);
         nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
      }
      nir_pop_loop(&b, loop);
      value = nir_load_var(&b, var);

      expect_opt(n + 1, SECOND + 8);
   }
}

/* The last exchange of a block may be in the second buffer without a barrier
 * behind it, and other blocks use the same one.
 */
TEST_F(SharedPingpong, SeveralBlocks)
{
   exchange();
   exchange(LOAD_PEER, SCRATCH, false);
   nir_push_if(&b, nir_ieq_imm(&b, input, 0x50000));
   barrier();
   store_result(input);
   nir_pop_if(&b, NULL);
   exchange(LOAD_PAIR);
   exchange(LOAD_PAIR);
   expect_opt(6, SECOND + 8);
}

/* One lane of each subgroup stores. The lanes have different values, so it
 * matters which one does.
 */
TEST_F(SharedPingpong, ElectedStores)
{
   const struct {
      const char *name;
      std::function<nir_def *()> cond;
      bool in_else;
   } guards[] = {
      {"lane 0", [&]() { return lane_is(0); }, false},
      {"lane 19", [&]() { return lane_is(19); }, false},
      {"lane 19, else", [&]() { return nir_ine_imm(&b, lane, 19); }, true},
      {"elect", [&]() { return nir_elect(&b, 1); }, false},
      {"index", [&]() {
          return nir_ieq_imm(&b, nir_iand_imm(&b, index, 31), 7);
       }, false},
   };

   for (const auto &guard : guards) {
      for (enum load_form form : {LOAD_PEER, LOAD_PAIR, LOAD_SELF}) {
         SCOPED_TRACE(testing::Message() << guard.name << ", " << form);
         init(64, SCRATCH + 8);
         value = nir_iadd(&b, value, nir_imul_imm(&b, lane, 1000));
         for (unsigned i = 0; i < 8; ++i) {
            store_if(guard.cond(), value, at(subgroup), guard.in_else);
            finish_exchange(form);
         }
         expect_opt(9, SECOND + 8);
      }
   }
}

/* Another lane each time */
TEST_F(SharedPingpong, ElectedStoresOfSeveralLanes)
{
   value = nir_iadd(&b, value, nir_imul_imm(&b, lane, 1000));
   for (unsigned i = 0; i < 8; ++i) {
      store_if(lane_is(i * 4), value, at(subgroup));
      finish_exchange(LOAD_PAIR);
   }
   expect_opt(9, SECOND + 8);
}

TEST_F(SharedPingpong, StoresInBothBranches)
{
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *offset = at(subgroup);
      nir_push_if(&b, nir_ieq_imm(&b, subgroup, 0));
      store(value, offset);
      nir_push_else(&b, NULL);
      store(nir_imul_imm(&b, value, 11), offset);
      nir_pop_if(&b, NULL);
      finish_exchange(LOAD_PAIR);
   }
   expect_opt(4, SECOND + 8);
}

TEST_F(SharedPingpong, StoresInSeveralIfs)
{
   for (unsigned i = 0; i < 3; ++i) {
      store_if(nir_ieq_imm(&b, subgroup, 0), value, at(subgroup));
      store_if(nir_ine_imm(&b, subgroup, 0), nir_imul_imm(&b, value, 11),
               at(subgroup));
      finish_exchange(LOAD_PAIR);
   }
   expect_opt(4, SECOND + 8);
}

/* Not all of what is stored has to be known to be, only what is loaded. */
TEST_F(SharedPingpong, UnknownExtraStore)
{
   for (unsigned i = 0; i < 3; ++i) {
      store(value, at(subgroup));
      store_if(nir_ieq_imm(&b, input, 1), value, at(subgroup));
      finish_exchange(LOAD_PAIR);
   }
   expect_opt(4, SECOND + 8);
}

TEST_F(SharedPingpong, PureIfs)
{
   for (enum step where : steps) {
      for (bool elected : {false, true}) {
         SCOPED_TRACE(testing::Message() << where << ", " << elected);
         init(64, SCRATCH + 8);
         at_step = [&](enum step s) {
            if (s == where)
               pure_if();
         };
         for (unsigned i = 0; i < 4; ++i) {
            if (elected)
               store_if(lane_is(i), value, at(subgroup));
            else
               store(value, at(subgroup));
            finish_exchange(LOAD_PAIR);
         }
         expect_opt(5, SECOND + 8);
      }
   }
}

TEST_F(SharedPingpong, PureNestedIfs)
{
   at_step = [&](enum step) {
      nir_push_if(&b, nir_ieq_imm(&b, input, 0x50000));
      nir_def *before = value;
      pure_if();
      nir_pop_if(&b, NULL);
      value = nir_if_phi(&b, value, before);
   };
   for (unsigned i = 0; i < 4; ++i)
      exchange(LOAD_PAIR);
   expect_opt(5, SECOND + 8);
}

/* A row of exchanges in each branch, and one behind them. */
TEST_F(SharedPingpong, RowsInBranches)
{
   at_step = [&](enum step s) {
      if (s == AFTER_CLOSING)
         pure_if();
   };

   exchange();
   nir_def *start = value;
   nir_push_if(&b, nir_ieq_imm(&b, input, 0x50000));
   {
      exchange(LOAD_PAIR);
      exchange(LOAD_PEER);
   }
   nir_def *then_value = value;
   nir_push_else(&b, NULL);
   {
      value = start;
      for (unsigned i = 0; i < 3; ++i) {
         store_if(lane_is(i), value, at(subgroup));
         finish_exchange(LOAD_PAIR);
      }
   }
   nir_def *else_value = value;
   nir_pop_if(&b, NULL);
   value = nir_if_phi(&b, then_value, else_value);
   exchange(LOAD_PEER);
   exchange(LOAD_PAIR);
   expect_opt(2 + 3 + 4 + 3, SECOND + 8);
}

TEST_F(SharedPingpong, ElectedStoresInLoop)
{
   nir_variable *var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "value");
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, var, nir_iadd(&b, value, lane), 1);
   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), 5));
      value = nir_load_var(&b, var);
      for (unsigned j = 0; j < 3; ++j) {
         store_if(lane_is(j), value, at(subgroup));
         finish_exchange(LOAD_PAIR);
         pure_if();
      }
      nir_store_var(&b, var, value, 1);
      nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
   }
   nir_pop_loop(&b, loop);
   value = nir_load_var(&b, var);
   expect_opt(4, SECOND + 8);
}

/* Loads of global memory do not mind losing a barrier for shared memory. */
TEST_F(SharedPingpong, GlobalLoad)
{
   exchange(LOAD_PEER);
   value = nir_iadd(&b, value, nir_load_global(&b, 1, 32, out));
   exchange(LOAD_PEER);
   expect_opt(3, SECOND + 8);
}

TEST_F(SharedPingpong, GlobalStoreOutside)
{
   store_result(value);
   exchange(LOAD_PEER);
   exchange(LOAD_PEER);
   store_result(value);
   expect_opt(3, SECOND + 8);
}

/* Something else in shared memory that is known to be elsewhere */
TEST_F(SharedPingpong, OtherAccesses)
{
   nir_def *anywhere = at(nir_iand_imm(&b, nir_iadd(&b, input, index), 127), 0);
   store(index, at(index, 0));
   exchange();
   exchange();
   store_result(load(1, anywhere));
   barrier();
   expect_opt(4, SECOND + 8);
}

/* Something else in the same place that does not care what is there */
TEST_F(SharedPingpong, StoreAfterwards)
{
   exchange();
   exchange();
   nir_push_if(&b, nir_ieq_imm(&b, index, 0));
   store(input, at(subgroup));
   nir_pop_if(&b, NULL);
   expect_opt(3, SECOND + 8);
}

TEST_F(SharedPingpong, RefuseOne)
{
   exchange();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseVariableWorkgroup)
{
   exchange();
   exchange();
   b.shader->info.workgroup_size_variable = true;
   expect_refused();
}

TEST_F(SharedPingpong, RefuseInternal)
{
   exchange();
   exchange();
   b.shader->info.internal = true;
   expect_refused();
}

/* Too big to be worth it */
TEST_F(SharedPingpong, RefuseBigBuffer)
{
   init(256, SCRATCH + 1024);
   for (unsigned i = 0; i < 2; ++i) {
      store(value, at(index));
      barrier();
      nir_def *loaded = load(1, at(other(index)));
      barrier();
      value = nir_iadd(&b, value, loaded);
   }
   expect_refused();
}

TEST_F(SharedPingpong, SharedMemoryBudget)
{
   const struct {
      unsigned shared_size, new_size;
   } cases[] = {
      /* 32 bytes for each of the 64 invocations */
      {2024, 2040},
      {2040, 0},
      {2048, 0},
      /* No bigger allocation */
      {2056, 2072},
      {2096, 2112},
      {2104, 0},
      /* The most there is */
      {32760, 0},
      {32768, 0},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.shared_size);
      init(64, c.shared_size);
      exchange(LOAD_PEER, c.shared_size - 8);
      exchange(LOAD_PEER, c.shared_size - 8);
      if (c.new_size)
         expect_opt(3, c.new_size);
      else
         expect_refused();
   }
}

/* The barrier orders the other accesses too. */
TEST_F(SharedPingpong, RefuseOtherAccessBetween)
{
   exchange();
   value = nir_iadd(&b, value, load(1, nir_imm_int(&b, 0)));
   exchange();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseOtherStoreBetween)
{
   exchange(LOAD_PEER, SCRATCH, false);
   store(input, nir_imm_int(&b, 0));
   barrier();
   exchange();
   store_result(load(1, nir_imm_int(&b, 0)));
   barrier();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseGlobalStoreBetween)
{
   exchange(LOAD_PEER, SCRATCH, false);
   store_result(value);
   barrier();
   exchange();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseGlobalStoreBetweenAfterBarrier)
{
   exchange();
   store_result(value);
   exchange();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseBarrierForOtherMemory)
{
   exchange(LOAD_PEER, SCRATCH, false);
   barrier(nir_var_mem_shared | nir_var_mem_global);
   exchange();
   expect_refused();
}

TEST_F(SharedPingpong, RefuseSubgroupBarrier)
{
   store(value, at(subgroup));
   barrier();
   value = nir_iadd(&b, value, exchange_load(LOAD_PEER, SCRATCH));
   barrier();
   barrier(nir_var_mem_shared, SCOPE_SUBGROUP);
   exchange();
   expect_refused();
}

/* Loads that look for more than their own exchange has stored. The second store
 * only replaces the first half of the pair.
 */
TEST_F(SharedPingpong, RefuseStaleLoad)
{
   exchange(LOAD_PAIR);
   store(input, at(nir_imm_int(&b, 0)));
   barrier();
   value = nir_iadd(&b, value, exchange_load(LOAD_PAIR, SCRATCH));
   barrier();
   expect_refused();
}

/* The same if a condition is what keeps the second half from being replaced */
TEST_F(SharedPingpong, RefuseStaleLoadAfterElectedStore)
{
   exchange(LOAD_PAIR);
   store_if(nir_ieq_imm(&b, index, 5), value, at(subgroup));
   finish_exchange(LOAD_PAIR);
   expect_refused();
}

TEST_F(SharedPingpong, RefuseStaleLoadAfterStoreInElse)
{
   exchange(LOAD_PAIR);
   store_if(nir_ieq_imm(&b, subgroup, 1), value, at(subgroup), true);
   finish_exchange(LOAD_PAIR);
   expect_refused();
}

/* The store may not happen, for all the compiler knows. */
TEST_F(SharedPingpong, RefuseUnknownCondition)
{
   exchange();
   store_if(nir_ieq_imm(&b, input, 0x50000), value, at(subgroup));
   finish_exchange();
   expect_refused();
}

/* The condition is known, but whether anyone gets there is not. */
TEST_F(SharedPingpong, RefuseNestedStore)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, input, 0x50000));
      store_if(lane_is(0), value, at(subgroup));
      nir_pop_if(&b, NULL);
      finish_exchange();
   }
   expect_refused();
}

TEST_F(SharedPingpong, RefuseSharedLoadInIf)
{
   for (enum step where : steps) {
      SCOPED_TRACE(where);
      init(64, SCRATCH + 8);
      at_step = [&](enum step s) {
         if (s != where)
            return;
         nir_push_if(&b, nir_ieq_imm(&b, subgroup, 0));
         nir_def *x = nir_iadd(&b, value, load(1, nir_imm_int(&b, 0)));
         nir_pop_if(&b, NULL);
         value = nir_if_phi(&b, x, value);
      };
      exchange();
      exchange();
      expect_refused();
   }
}

TEST_F(SharedPingpong, RefuseGlobalStoreInIf)
{
   for (enum step where : steps) {
      SCOPED_TRACE(where);
      init(64, SCRATCH + 8);
      at_step = [&](enum step s) {
         if (s != where)
            return;
         nir_push_if(&b, nir_ieq_imm(&b, subgroup, 0));
         store_result(value);
         nir_pop_if(&b, NULL);
      };
      exchange();
      exchange();
      expect_refused();
   }
}

/* The store of the next exchange and the side effect are in the same if. */
TEST_F(SharedPingpong, RefuseGlobalStoreNextToStore)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *offset = at(subgroup);
      nir_push_if(&b, lane_is(0));
      store(value, offset);
      store_result(value);
      nir_pop_if(&b, NULL);
      finish_exchange();
   }
   expect_refused();
}

TEST_F(SharedPingpong, RefuseBarrierInIf)
{
   exchange();
   nir_push_if(&b, nir_ieq_imm(&b, input, 0x50000));
   barrier();
   nir_pop_if(&b, NULL);
   exchange();
   expect_refused();
}

/* The way out leads around the barrier that stays, and to more stores. */
TEST_F(SharedPingpong, RefuseBreakBetween)
{
   nir_variable *var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "value");
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, var, value, 1);
   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      value = nir_load_var(&b, var);
      exchange();
      nir_store_var(&b, var, value, 1);
      nir_break_if(&b, nir_uge_imm(&b, nir_load_var(&b, i), 2));
      exchange();
      nir_store_var(&b, var, value, 1);
      nir_store_var(&b, i, nir_iadd_imm(&b, nir_load_var(&b, i), 1), 1);
   }
   nir_pop_loop(&b, loop);
   value = nir_load_var(&b, var);
   exchange();
   expect_refused();
}

/* Somebody still needs the data in the old place. */
TEST_F(SharedPingpong, RefuseLoadAfterwards)
{
   exchange();
   exchange();
   nir_push_if(&b, nir_ieq_imm(&b, index, 0));
   store_result(load(1, at(subgroup)));
   nir_pop_if(&b, NULL);
   expect_refused();
}

TEST_F(SharedPingpong, RefuseUnknownLoadAfterwards)
{
   exchange();
   exchange();
   nir_push_if(&b, nir_ieq_imm(&b, index, 0));
   store_result(load(1, at(nir_ushr_imm(&b, input, 12), 0)));
   nir_pop_if(&b, NULL);
   expect_refused();
}

TEST_F(SharedPingpong, RefuseUnknownExchange)
{
   nir_def *slot = nir_iadd(&b, subgroup,
                            nir_iand_imm(&b, nir_ushr_imm(&b, input, 1), 1));
   for (unsigned i = 0; i < 2; ++i) {
      store(value, at(slot, SCRATCH - 8));
      barrier();
      nir_def *loaded = load(1, at(slot, SCRATCH - 8));
      barrier();
      value = nir_iadd(&b, value, loaded);
   }
   expect_refused();
}

/* The same exchange again gives the same result. */
TEST_F(SharedPingpong, Duplicate)
{
   nir_def *sum = value;
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   for (unsigned i = 0; i < 4; ++i) {
      store(value, slot);
      barrier();
      sum = nir_iadd(&b, nir_imul_imm(&b, sum, 3), load(1, peer));
      barrier();
   }
   value = sum;
   expect_opt(2, SCRATCH + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count(nir_intrinsic_load_shared), 1u);
}

TEST_F(SharedPingpong, DuplicateWithoutClosingBarrier)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   store(value, slot);
   barrier();
   nir_def *x = load(1, peer);
   barrier();
   store(value, slot);
   barrier();
   nir_def *y = load(1, peer);
   value = nir_iadd(&b, nir_imul_imm(&b, x, 3), y);
   nir_push_if(&b, nir_ine_imm(&b, input, 0));
   barrier();
   nir_pop_if(&b, NULL);
   expect_opt(3, SCRATCH + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 1u);
}

TEST_F(SharedPingpong, ElectedDuplicate)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   nir_def *cond = lane_is(3), *v = nir_iadd(&b, value, lane);
   for (unsigned i = 0; i < 4; ++i) {
      store_if(cond, v, slot);
      barrier();
      value = nir_iadd(&b, nir_imul_imm(&b, value, 3), load(1, peer));
      barrier();
   }
   expect_opt(2, SCRATCH + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count(nir_intrinsic_load_shared), 1u);
}

/* The same store by other invocations is not the same. */
TEST_F(SharedPingpong, SameStoreInOtherLane)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   nir_def *v = nir_iadd(&b, value, lane);
   for (unsigned l : {3, 4}) {
      store_if(lane_is(l), v, slot);
      barrier();
      value = nir_iadd(&b, nir_imul_imm(&b, value, 3), load(1, peer));
      barrier();
   }
   expect_opt(3, SECOND + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 2u);
}

TEST_F(SharedPingpong, SameStoreInOtherBranch)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   nir_def *cond = lane_is(3);
   nir_def *v = nir_bcsel(&b, cond, nir_iadd_imm(&b, value, 5), value);
   for (bool in_else : {false, true}) {
      store_if(cond, v, slot, in_else);
      barrier();
      value = nir_iadd(&b, nir_imul_imm(&b, value, 3), load(1, peer));
      barrier();
   }
   expect_opt(3, SECOND + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 2u);
}

/* A, A, B, B, A: merge what is the same, and alternate for the rest. */
TEST_F(SharedPingpong, DuplicatesAmongOthers)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   nir_def *value2 = nir_iadd_imm(&b, value, 77);
   nir_def *sum = input;
   for (nir_def *v : {value, value, value2, value2, value}) {
      store(v, slot);
      barrier();
      sum = nir_iadd(&b, nir_imul_imm(&b, sum, 3), load(1, peer));
      barrier();
   }
   value = sum;
   expect_opt(4, SECOND + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 3u);
   EXPECT_EQ(count(nir_intrinsic_load_shared), 3u);
}

/* Not the same loads, so these only alternate. */
TEST_F(SharedPingpong, DuplicateStoreWithOtherLoad)
{
   nir_def *slot = at(subgroup), *peer = at(other(subgroup));
   store(value, slot);
   barrier();
   nir_def *x = load(1, peer);
   barrier();
   store(value, slot);
   barrier();
   nir_def *y = load(1, slot);
   barrier();
   value = nir_iadd(&b, nir_imul_imm(&b, x, 3), y);
   expect_opt(3, SECOND + 8);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 2u);
}

/* Random mixes of exchanges in three overlapping buffers, with barriers missing
 * and all sorts of other accesses in between. Those without a race must still
 * have none afterwards, and the same results. The parameter says whether to
 * spread all that over ifs.
 */
class RandomPingpong : public SharedPingpong,
                       public testing::WithParamInterface<bool> {
};

TEST_P(RandomPingpong, Random)
{
   const bool ifs = GetParam();
   unsigned valid = 0, optimized = 0;

   for (unsigned seed = 0; seed < 500; ++seed) {
      SCOPED_TRACE(seed);
      std::minstd_rand rng(seed + 1);
      const auto one_in = [&](unsigned n) { return rng() / 7 % n == 0; };
      const auto pick = [&](unsigned n) { return rng() / 7 % n; };

      init(one_in(3) ? 128 : 64, SCRATCH + 48);
      nir_variable *var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "value");
      nir_def *last = value;
      const unsigned other_accesses = one_in(2) ? 4 : 40;

      const auto emit_store = [&](nir_def *v, nir_def *offset) {
         switch (ifs ? pick(8) : 0) {
         case 1:
            store_if(lane_is(pick(32)), v, offset);
            break;
         case 2:
            store_if(nir_ine_imm(&b, lane, pick(32)), v, offset, true);
            break;
         case 3:
            /* Unknown to the compiler */
            store_if(nir_ine_imm(&b, input, one_in(2) ? 0 : 0x50000), v,
                     offset);
            break;
         case 4:
            /* May leave old data in place */
            store_if(nir_ieq_imm(&b, subgroup, pick(4)), v, offset);
            break;
         case 5:
            nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, subgroup, 1), 0));
            store(v, offset);
            nir_push_else(&b, NULL);
            store(nir_iadd_imm(&b, v, 9), offset);
            nir_pop_if(&b, NULL);
            break;
         default:
            store(v, offset);
            break;
         }
      };

      const auto emit_if = [&]() {
         if (!ifs || !one_in(3))
            return;

         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, value, 1), 0));
         nir_def *v = nir_iadd_imm(&b, value, 5);
         if (one_in(12))
            store_result(v);
         if (one_in(30))
            v = nir_iadd(&b, v, load(1, at(subgroup, SCRATCH + pick(3) * 8)));
         if (one_in(30))
            store(v, at(subgroup, SCRATCH + pick(3) * 8));
         nir_pop_if(&b, NULL);
         value = nir_if_phi(&b, v, value);
      };

      /* The iteration, or NULL outside of loops */
      const auto emit_block = [&](nir_def *it) {
         value = nir_load_var(&b, var);
         const unsigned n = 1 + pick(5);
         for (unsigned i = 0; i < n; ++i) {
            const unsigned base = SCRATCH + pick(3) * (one_in(2) ? 16 : 8);
            /* This one is unknown to the compiler, but the same. */
            nir_def *slot = one_in(12) ? nir_ior(&b, subgroup,
                                                 nir_iand_imm(&b, input, 1))
                                       : subgroup;
            emit_store(one_in(4) ? last : value, at(slot, base));
            last = value;
            emit_if();
            if (one_in(other_accesses))
               store_result(value);
            if (!one_in(20))
               barrier(nir_var_mem_shared | (one_in(12) ? nir_var_mem_global
                                                        : 0u));
            emit_if();
            const enum load_form form = (enum load_form)pick(3);
            nir_def *x = exchange_load(form, one_in(12) ? SCRATCH : base);
            if (one_in(3))
               x = nir_iadd(&b, x, exchange_load(LOAD_SELF, base));
            value = nir_iadd(&b, nir_imul_imm(&b, value, 3), x);
            emit_if();
            if (one_in(other_accesses))
               store_result(value);
            if (!one_in(20))
               barrier(nir_var_mem_shared | (one_in(12) ? nir_var_mem_global
                                                        : 0u));
            if (one_in(other_accesses))
               store(value, at(subgroup, SCRATCH + pick(3) * 8));
            if (one_in(other_accesses))
               value = nir_iadd(&b, value,
                                load(1, at(subgroup, SCRATCH + pick(3) * 8)));
            emit_if();
            if (ifs && it && one_in(8)) {
               nir_store_var(&b, var, value, 1);
               nir_break_if(&b, nir_uge_imm(&b, it, 1));
            }
         }
         nir_store_var(&b, var, value, 1);
         last = value;
      };

      nir_store_var(&b, var, value, 1);
      const unsigned blocks = 1 + pick(3);
      for (unsigned i = 0; i < blocks; ++i) {
         last = input;
         if (one_in(3)) {
            nir_variable *iter =
               nir_local_variable_create(b.impl, glsl_uint_type(), "i");
            nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);
            nir_loop *loop = nir_push_loop(&b);
            nir_def *it = nir_load_var(&b, iter);
            nir_break_if(&b, nir_uge_imm(&b, it, 3));
            nir_store_var(&b, iter, nir_iadd_imm(&b, it, 1), 1);
            emit_block(it);
            nir_pop_loop(&b, loop);
         } else if (one_in(3)) {
            nir_push_if(&b, nir_ine_imm(&b, input, one_in(2) ? 0 : 0x50000));
            emit_block(NULL);
            nir_pop_if(&b, NULL);
         } else {
            emit_block(NULL);
         }
         last = input;
      }
      store_result(nir_load_var(&b, var));
      clean_up();
      nir_opt_cse(b.shader);

      const workgroup_interp before(b.shader);
      ASSERT_FALSE(before.error);
      if (before.race)
         continue;

      valid++;
      optimized += run_pass(before);
      if (HasFailure())
         break;
   }

   /* Make sure this tests something. */
   printf("%u valid, %u optimized\n", valid, optimized);
   EXPECT_GT(valid, 100u);
   EXPECT_GT(optimized, 50u);
}

INSTANTIATE_TEST_SUITE_P(Ifs, RandomPingpong, testing::Bool());

/* The whole compiler, on the wave intrinsics of a shader written for 64-wide
 * waves: its lanes find their wave with a counter in shared memory, and the two
 * subgroups of the wave trade ballots.
 */
class WideWave : public SharedPingpong {
 protected:
   struct stats {
      unsigned instrs, gprs, barriers, shared;
   };

   unsigned divergent_loads()
   {
      unsigned n = 0;
      nir_divergence_analysis(b.shader);
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_load_shared &&
                 nir_instr_as_intrinsic(instr)->src[0].ssa->divergent;
         }
      }
      return n;
   }

   /* Which lanes store the ballot of their subgroup */
   enum storing {
      STORE_ALL,
      STORE_ELECTED,
      STORE_LANE,
   };

   void build(unsigned exchanges, enum storing storing = STORE_ALL)
   {
      init(128, 20);
      constexpr unsigned COUNTER = 16;

      nir_push_if(&b, nir_ieq_imm(&b, index, 0));
      store(nir_imm_int(&b, 0), nir_imm_int(&b, COUNTER));
      nir_pop_if(&b, NULL);
      barrier();

      nir_def *undef = nir_undef(&b, 1, 32);
      nir_push_if(&b, nir_elect(&b, 1));
      nir_def *old =
         nir_shared_atomic(&b, 32, nir_imm_int(&b, COUNTER),
                           nir_imm_int(&b, 32),
                           .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
      nir_def *flat = nir_iadd(
         &b, nir_read_first_invocation(&b, nir_if_phi(&b, old, undef)), lane);

      nir_def *half = nir_ubitfield_extract(&b, flat, nir_imm_int(&b, 5),
                                            nir_imm_int(&b, 1));
      nir_def *wave = nir_ushr_imm(&b, flat, 6);
      nir_def *wave_at = nir_ishl_imm(&b, wave, 3);
      nir_def *slot = nir_iadd(&b, wave_at, nir_ishl_imm(&b, half, 2));

      nir_def *key = nir_load_global(
         &b, 1, 32,
         nir_iadd(&b, out, nir_u2u64(&b, nir_ishl_imm(&b, index, 2))),
         .align_mul = 4);
      nir_def *sum = nir_iand_imm(&b, flat, 63);

      for (unsigned i = 0; i < exchanges; ++i) {
         nir_def *bit =
            nir_ine_imm(&b, nir_iand_imm(&b, key, BITFIELD_BIT(i % 32)), 0);
         if (i >= 32)
            bit = nir_ilt(&b, nir_imul_imm(&b, key, i), sum);

         nir_def *ballot = nir_ballot(&b, 1, 32, bit);
         if (storing == STORE_ALL) {
            store(ballot, slot);
         } else {
            store_if(storing == STORE_LANE ? lane_is(5) : nir_elect(&b, 1),
                     ballot, slot);
         }
         barrier();
         nir_def *mask = load(2, wave_at);
         barrier();

         nir_def *lo = nir_bit_count(&b, nir_channel(&b, mask, 0));
         nir_def *hi = nir_bit_count(&b, nir_channel(&b, mask, 1));
         sum = nir_iadd(&b, sum, nir_bcsel(&b, bit, nir_iadd(&b, lo, hi),
                                           nir_ixor(&b, lo, hi)));
      }

      store_result(sum);
      nir_validate_shader(b.shader, "built");
   }

   stats compile(enum agx_chip chip)
   {
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 24;

      agx_preprocess_nir_native(b.shader, chip);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));

      const enum agx_isa_encoding isa = agx_chip_isa_encoding(chip);
      const auto length = isa == AGX_ISA_ENCODING_AGX2    ? agx2_instr_length
                          : isa == AGX_ISA_ENCODING_AGX3B ? agx3b_instr_length
                          : isa == AGX_ISA_ENCODING_AGX3C ? agx3c_instr_length
                                                          : agx3d_instr_length;
      const uint8_t *code =
         (const uint8_t *)part.binary + part.info.main_offset;
      stats s = {};
      for (size_t off = 0; off < part.info.main_size;) {
         const char *display = NULL;
         const signed len =
            length(code + off, part.info.main_size - off, &display);
         EXPECT_GT(len, 0);
         if (len <= 0)
            break;

         /* The name may be padded. */
         s.barriers += display && !strncmp(display, "barrier", 7) &&
                       (display[7] == '\0' || display[7] == ' ');
         off += len;
      }

      s.instrs = part.info.stats.instrs;
      s.gprs = part.info.nr_gprs;
      s.shared = part.info.local_size;
      free(part.binary);
      return s;
   }
};

TEST_F(WideWave, Compile)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (unsigned exchanges : {0, 1, 48}) {
         SCOPED_TRACE(testing::Message()
                      << "chip " << chip << ", " << exchanges << " exchanges");

         /* The passes do not touch kernels, which are the same otherwise. */
         build(exchanges);
         b.shader->info.cs.ptr_size = 64;
         const stats before = compile(chip);

         build(exchanges);
         const stats after = compile(chip);

         printf("chip %u, %2u exchanges: %u -> %u instrs, %u -> %u gprs, "
                "%u -> %u barriers, %u -> %u bytes shared\n",
                (unsigned)chip, exchanges, before.instrs, after.instrs,
                before.gprs, after.gprs, before.barriers, after.barriers,
                before.shared, after.shared);

         /* Nothing needs the last barrier of all, which may go anyway. */
         EXPECT_GE(before.barriers, exchanges ? 2 * exchanges : 1);
         EXPECT_EQ(before.shared, 20u);

         /* The counter and its barrier are gone, and every exchange has one
          * barrier, plus one for the last.
          */
         EXPECT_LE(after.barriers, exchanges ? exchanges + 1 : 0);
         EXPECT_EQ(after.shared, exchanges > 1 ? 32u : exchanges ? 16u : 0u);
         EXPECT_LT(after.instrs, before.instrs);
      }
   }
}

/* If only one lane of each subgroup stores, that takes no more barriers. */
TEST_F(WideWave, CompileElectedStores)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (enum storing storing : {STORE_ELECTED, STORE_LANE}) {
         SCOPED_TRACE(testing::Message()
                      << "chip " << chip << ", stores " << storing);
         constexpr unsigned exchanges = 8;

         build(exchanges, storing);
         b.shader->info.cs.ptr_size = 64;
         const stats before = compile(chip);

         build(exchanges, storing);
         const stats after = compile(chip);

         printf("chip %u, %u exchanges, stores %u: %u -> %u instrs, "
                "%u -> %u gprs, %u -> %u barriers, %u -> %u bytes shared\n",
                (unsigned)chip, exchanges, (unsigned)storing, before.instrs,
                after.instrs, before.gprs, after.gprs, before.barriers,
                after.barriers, before.shared, after.shared);

         EXPECT_GE(before.barriers, 2 * exchanges);
         EXPECT_LE(after.barriers, exchanges + 1);
         EXPECT_EQ(after.shared, 32u);
         EXPECT_LT(after.instrs, before.instrs);
      }
   }
}

/* With the counter gone, all lanes of a subgroup are known to load from the
 * same address.
 */
TEST_F(WideWave, LoadsAreConvergent)
{
   build(4);
   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17S);
   EXPECT_EQ(divergent_loads(), 4u);

   const nir_opt_uub_options options = {};
   EXPECT_TRUE(agx_nir_opt_wave_id_prologue(b.shader));
   EXPECT_TRUE(nir_opt_uub(b.shader, &options));
   nir_opt_algebraic(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "convergent");
   EXPECT_EQ(divergent_loads(), 0u);
}

} // namespace
