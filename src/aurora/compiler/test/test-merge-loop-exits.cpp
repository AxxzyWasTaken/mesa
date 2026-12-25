/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <map>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/macros.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

/* Runs one thread. Inputs are preamble words, outputs are the values stored to
 * the preamble. */
class Interpreter {
public:
   std::vector<uint32_t> inputs;
   std::map<unsigned, uint32_t> outputs;
   bool finished = true;

   void run(nir_function_impl *impl)
   {
      list(&impl->body);
   }

private:
   enum class Flow { next, leave };

   std::map<const nir_def *, nir_const_value> values;
   const nir_block *previous = nullptr;

   nir_const_value scalar(nir_scalar s)
   {
      if (nir_scalar_is_const(s))
         return nir_scalar_as_const_value(s);
      auto it = values.find(s.def);
      /* Reading an undefined value is a bug unless a select drops it */
      return it == values.end() ? nir_const_value_for_uint(0xdeadbeef, 32)
                                : it->second;
   }

   void phis(nir_block *block)
   {
      std::vector<std::pair<const nir_def *, nir_const_value>> now;
      nir_foreach_phi(phi, block) {
         nir_foreach_phi_src(src, phi) {
            if (src->pred == previous)
               now.push_back({&phi->def,
                              scalar(nir_get_scalar(src->src.ssa, 0))});
         }
      }
      for (auto &p : now)
         values[p.first] = p.second;
   }

   Flow block(nir_block *block)
   {
      phis(block);
      previous = block;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            EXPECT_EQ(nir_instr_as_jump(instr)->type, nir_jump_break);
            return Flow::leave;
         }
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            nir_const_value src[NIR_ALU_MAX_INPUTS], *ptr[NIR_ALU_MAX_INPUTS];
            unsigned bits = alu->def.bit_size;
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
               src[i] = scalar(nir_get_scalar(alu->src[i].src.ssa,
                                              alu->src[i].swizzle[0]));
               ptr[i] = &src[i];
               if (nir_op_infos[alu->op].output_type == nir_type_bool1)
                  bits = alu->src[i].src.ssa->bit_size;
            }
            nir_eval_const_opcode(alu->op, &values[&alu->def], nullptr, 1,
                                  bits, ptr, 0);
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               values[&intr->def] = nir_const_value_for_uint(
                  inputs.at(nir_intrinsic_base(intr) / 2), 32);
            } else {
               EXPECT_EQ(intr->intrinsic, nir_intrinsic_store_preamble);
               outputs[nir_intrinsic_base(intr)] =
                  scalar(nir_get_scalar(intr->src[0].ssa, 0)).u32;
            }
         }
      }
      return Flow::next;
   }

   Flow list(struct exec_list *l)
   {
      foreach_list_typed(nir_cf_node, node, node, l) {
         if (node->type == nir_cf_node_block) {
            if (block(nir_cf_node_as_block(node)) == Flow::leave)
               return Flow::leave;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool c = scalar(nir_get_scalar(nif->condition.ssa, 0)).b;
            if (list(c ? &nif->then_list : &nif->else_list) == Flow::leave)
               return Flow::leave;
         } else {
            unsigned i = 0;
            while (list(&nir_cf_node_as_loop(node)->body) == Flow::next) {
               if (++i == 1000) {
                  finished = false;
                  return Flow::next;
               }
            }
         }
      }
      return Flow::next;
   }
};

class MergeLoopExits : public testing::Test {
protected:
   nir_builder b;

   MergeLoopExits()
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "loop exits");
   }

   ~MergeLoopExits()
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   nir_def *input(unsigned i)
   {
      return nir_load_preamble(&b, 1, 32, .base = int(2 * i));
   }

   void output(unsigned i, nir_def *value)
   {
      if (value->bit_size == 1)
         value = nir_b2i32(&b, value);
      nir_store_preamble(&b, value, .base = int(100 + 2 * i));
   }

   nir_phi_instr *phi(unsigned bit_size)
   {
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, bit_size);
      return phi;
   }

   void insert_phi(nir_phi_instr *phi)
   {
      nir_block *block = nir_cursor_current_block(b.cursor);
      nir_instr_insert(nir_before_block(block), &phi->instr);
      b.cursor = nir_after_phis(block);
   }

   /* An if around a break; returns the block with the break */
   nir_block *leave_if(nir_def *cond, bool in_then = true)
   {
      nir_if *nif = nir_push_if(&b, in_then ? cond : nir_inot(&b, cond));
      if (!in_then)
         nir_push_else(&b, nif);
      nir_block *block = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, nif);
      return block;
   }

   bool run_pass()
   {
      nir_validate_shader(b.shader, "before");
      bool progress = agx_nir_opt_merge_loop_exits(b.shader);
      nir_validate_shader(b.shader, "after");
      return progress;
   }

   unsigned count_breaks()
   {
      unsigned n = 0;
      nir_foreach_block(block, b.impl)
         n += nir_block_ends_in_break(block);
      return n;
   }

   /* loop { t = f(x); if (t < limit) break; <between> y = x + step;
    *        if (y >= end) break; x = y } */
   struct March {
      nir_loop *loop;
      nir_def *x, *y;
      nir_block *exits[2];
   };

   template <typename F> March march(F between)
   {
      March m;
      nir_def *start = input(0), *step = input(1), *end = input(2);
      nir_def *limit = input(3), *mask = input(4);

      m.loop = nir_push_loop(&b);
      nir_phi_instr *x = phi(32);
      nir_phi_instr_add_src(x, nir_loop_predecessor_block(m.loop), start);
      m.x = &x->def;

      nir_def *t = nir_iand(&b, nir_imul_imm(&b, m.x, 0x9e3779b9), mask);
      m.exits[0] = leave_if(nir_ult(&b, t, limit));
      between();
      m.y = nir_iadd(&b, m.x, step);
      m.exits[1] = leave_if(nir_uge(&b, m.y, end));
      nir_phi_instr_add_src(x, nir_cursor_current_block(b.cursor), m.y);
      nir_pop_loop(&b, m.loop);
      nir_instr_insert(nir_before_block(nir_loop_first_block(m.loop)),
                       &x->instr);
      return m;
   }

   nir_def *choose(const March &m, nir_def *first, nir_def *second)
   {
      nir_phi_instr *p = phi(first->bit_size);
      nir_phi_instr_add_src(p, m.exits[0], first);
      nir_phi_instr_add_src(p, m.exits[1], second);
      insert_phi(p);
      return &p->def;
   }
};

TEST_F(MergeLoopExits, MarchWithTwoExits)
{
   nir_def *yes = nir_imm_true(&b), *no = nir_imm_false(&b);
   March m = march([] {});
   nir_def *where = choose(m, m.x, m.y);
   nir_def *hit = choose(m, yes, no);
   output(0, where);
   output(1, hit);

   ASSERT_EQ(count_breaks(), 2u);
   EXPECT_TRUE(run_pass());
   EXPECT_EQ(count_breaks(), 1u);
   EXPECT_FALSE(agx_nir_opt_merge_loop_exits(b.shader));

   /* The choice is made after the loop, not in it */
   nir_foreach_block_in_cf_node(block, &m.loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_bcsel)
            EXPECT_EQ(nir_instr_as_alu(instr)->def.bit_size, 1);
      }
   }
}

TEST_F(MergeLoopExits, KeepsLoadsBetweenTheExits)
{
   march([&] {
      nir_def *v = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 64));
      output(2, v);
   });
   EXPECT_FALSE(run_pass());
   EXPECT_EQ(count_breaks(), 2u);
}

TEST_F(MergeLoopExits, KeepsExpensiveMathBetweenTheExits)
{
   nir_def *v = NULL;
   march([&] {
      v = input(5);
      for (unsigned i = 0; i < 5; ++i)
         v = nir_frcp(&b, v);
   });
   EXPECT_FALSE(run_pass());
   EXPECT_EQ(count_breaks(), 2u);
}

TEST_F(MergeLoopExits, KeepsWorkInTheArms)
{
   nir_def *x = input(0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, nir_ult(&b, x, input(1)));
   output(0, x);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   leave_if(nir_ult(&b, x, input(2)));
   nir_pop_loop(&b, loop);

   EXPECT_FALSE(run_pass());
}

TEST_F(MergeLoopExits, KeepsPhisBehindTheSecondExit)
{
   March m = march([] {});
   nir_block *rest = nir_loop_last_block(m.loop);
   nir_if *nif = nir_cf_node_as_if(nir_cf_node_prev(&rest->cf_node));
   nir_phi_instr *copy = phi(32);
   nir_phi_instr_add_src(copy, nir_if_last_else_block(nif), m.y);
   nir_instr_insert(nir_before_block(rest), &copy->instr);

   EXPECT_FALSE(run_pass());
   EXPECT_EQ(count_breaks(), 2u);
}

/* Loops with two to four exits, breaks on either side of the if, and phis of
 * several sizes that take another value from each exit. A thread has to see the
 * same values with and without the pass. */
TEST_F(MergeLoopExits, RandomLoopsGiveTheSameValues)
{
   std::mt19937 rng(1);
   auto pick = [&](unsigned n) { return unsigned(rng() % n); };
   unsigned merged = 0, compared = 0;

   for (unsigned program = 0; program < 2000; ++program) {
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "random loop exits");
      const unsigned nr_exits = 2 + pick(3), nr_phis = 1 + pick(4);

      std::vector<nir_def *> pool, bools;
      for (unsigned i = 0; i < 6; ++i)
         pool.push_back(input(i));
      bools = {nir_imm_true(&b), nir_imm_false(&b)};
      nir_def *count = nir_imm_int(&b, 3 + pick(12));
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *before = nir_loop_predecessor_block(loop);
      nir_phi_instr *iv = phi(32), *state = phi(32);
      nir_phi_instr_add_src(iv, before, zero);
      nir_phi_instr_add_src(state, before, pool[0]);
      pool.push_back(&iv->def);
      pool.push_back(&state->def);

      std::vector<nir_block *> exits;
      std::vector<std::vector<nir_def *>> taken(nr_phis);
      const unsigned counter = pick(nr_exits);

      for (unsigned e = 0; e < nr_exits; ++e) {
         for (unsigned n = pick(6); n; --n) {
            nir_def *x = pool[pick(pool.size())], *y = pool[pick(pool.size())];
            switch (pick(5)) {
            case 0: pool.push_back(nir_iadd(&b, x, y)); break;
            case 1: pool.push_back(nir_ixor(&b, x, y)); break;
            case 2: pool.push_back(nir_imul(&b, x, y)); break;
            case 3: bools.push_back(nir_ult(&b, x, y)); break;
            case 4:
               pool.push_back(nir_bcsel(&b, bools[pick(bools.size())], x, y));
               break;
            }
         }
         nir_def *cond =
            e == counter
               ? nir_uge(&b, &iv->def, count)
               : nir_ieq_imm(&b, nir_iand_imm(&b, pool[pick(pool.size())], 7),
                             pick(8));
         if (e != counter && pick(4) == 0)
            cond = nir_inot(&b, cond);

         for (unsigned p = 0; p < nr_phis; ++p)
            taken[p].push_back(p == 0 ? bools[pick(bools.size())]
                                      : pool[pick(pool.size())]);
         exits.push_back(leave_if(cond, pick(2)));
      }

      nir_def *next = nir_iadd(&b, pool[pick(pool.size())], &state->def);
      nir_def *iv_next = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(iv, latch, iv_next);
      nir_phi_instr_add_src(state, latch, next);
      nir_pop_loop(&b, loop);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &iv->instr);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &state->instr);

      std::vector<nir_def *> results;
      for (unsigned p = 0; p < nr_phis; ++p) {
         nir_phi_instr *r = phi(p == 0 ? 1 : 32);
         for (unsigned e = 0; e < nr_exits; ++e)
            nir_phi_instr_add_src(r, exits[e], taken[p][e]);
         insert_phi(r);
         results.push_back(&r->def);
      }
      for (unsigned p = 0; p < nr_phis; ++p)
         output(p, results[p]);

      std::vector<Interpreter> threads(8);
      for (Interpreter &t : threads) {
         for (unsigned i = 0; i < 6; ++i)
            t.inputs.push_back(pick(3) ? pick(16) : rng());
         t.run(b.impl);
         ASSERT_TRUE(t.finished);
      }

      const unsigned breaks = count_breaks();
      const bool progress = run_pass();
      ASSERT_EQ(count_breaks() < breaks, progress);
      merged += progress;

      for (Interpreter &t : threads) {
         Interpreter u;
         u.inputs = t.inputs;
         u.run(b.impl);
         ASSERT_TRUE(u.finished);
         ASSERT_EQ(t.outputs, u.outputs) << "program " << program;
         compared++;
      }
   }

   EXPECT_GT(merged, 1500u);
   EXPECT_EQ(compared, 16000u);
}

} // namespace
