/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <random>
#include <unordered_map>
#include <vector>
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

/* Runs scalar integer NIR and records the stores. Undefs are poison, and so are
 * the phi sources marked as unobserved if marks is set: a value that is claimed
 * to be unobserved must not reach anything but a phi. */
class Interpreter {
public:
   std::vector<uint32_t> trace;
   bool read_poison = false;

   Interpreter(nir_shader *shader, const uint32_t *inputs, bool marks = false)
      : inputs(inputs), marks(marks)
   {
      exec_list(&nir_shader_get_entrypoint(shader)->body);
   }

private:
   enum class Flow { Next, Break, Halt };
   struct Value {
      uint32_t v;
      bool poison;
   };

   const uint32_t *inputs;
   const bool marks;
   std::unordered_map<const nir_def *, Value> values;
   const nir_block *prev = nullptr;
   unsigned fuel = 400;

   uint32_t read(const nir_def *def)
   {
      const Value value = values.at(def);
      read_poison |= value.poison;
      return value.v;
   }

   void exec_alu(nir_alu_instr *alu)
   {
      uint32_t s[4] = {0};
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         s[i] = read(alu->src[i].src.ssa);

      uint32_t d;
      switch (alu->op) {
      case nir_op_iadd: d = s[0] + s[1]; break;
      case nir_op_ixor: d = s[0] ^ s[1]; break;
      case nir_op_inot: d = !s[0]; break;
      case nir_op_ult: d = s[0] < s[1]; break;
      default: FAIL() << nir_op_infos[alu->op].name;
      }
      values[&alu->def] = {d, false};
   }

   Flow exec_block(nir_block *block)
   {
      if (!fuel--)
         return Flow::Halt;

      std::vector<std::pair<const nir_def *, Value>> phis;
      nir_foreach_phi(phi, block) {
         unsigned i = 0;
         nir_foreach_phi_src(src, phi) {
            const bool marked = marks && (phi->instr.pass_flags >> i++) & 1;
            if (src->pred == prev) {
               Value value = values.at(src->src.ssa);
               value.poison |= marked;
               phis.push_back({&phi->def, value});
            }
         }
      }
      for (const auto &[def, value] : phis)
         values[def] = value;
      prev = block;

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;
         case nir_instr_type_alu:
            exec_alu(nir_instr_as_alu(instr));
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            values[&lc->def] = {lc->def.bit_size == 1 ? lc->value[0].b
                                                      : lc->value[0].u32,
                                false};
            break;
         }
         case nir_instr_type_undef:
            values[&nir_instr_as_undef(instr)->def] = {0xbad, true};
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global)
               trace.push_back(read(intr->src[0].ssa));
            else
               values[&intr->def] = {inputs[nir_intrinsic_base(intr)], false};
            break;
         }
         case nir_instr_type_jump:
            EXPECT_EQ(nir_instr_as_jump(instr)->type, nir_jump_break);
            return Flow::Break;
         default:
            ADD_FAILURE() << "unexpected instruction";
         }
      }
      return Flow::Next;
   }

   Flow exec_list(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         Flow flow = Flow::Next;
         if (node->type == nir_cf_node_block) {
            flow = exec_block(nir_cf_node_as_block(node));
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            flow = exec_list(read(nif->condition.ssa) ? &nif->then_list
                                                      : &nif->else_list);
         } else {
            do {
               flow = exec_list(&nir_cf_node_as_loop(node)->body);
            } while (flow == Flow::Next);
            if (flow == Flow::Break)
               flow = Flow::Next;
         }
         if (flow != Flow::Next)
            return flow;
      }
      return Flow::Next;
   }
};

class UnobservedPhis : public ::testing::Test {
protected:
   nir_builder b;

   UnobservedPhis()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "unobserved phis");
   }

   ~UnobservedPhis()
   {
      ralloc_free(b.shader);
   }

   nir_def *input(int i)
   {
      return nir_load_preamble(&b, 1, 32, .base = i);
   }

   nir_variable *var(const glsl_type *type, const char *name)
   {
      return nir_local_variable_create(b.impl, type, name);
   }

   void store(nir_def *value)
   {
      nir_store_global(&b, value, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   }

   void to_ssa()
   {
      nir_lower_vars_to_ssa(b.shader);
      cleanup(b.shader);
      nir_validate_shader(b.shader, "before the pass");
   }

   static void cleanup(nir_shader *shader)
   {
      bool progress;
      do {
         progress = false;
         progress |= nir_opt_copy_prop(shader);
         progress |= nir_opt_remove_phis(shader);
         progress |= nir_opt_constant_folding(shader);
         progress |= nir_opt_dce(shader);
         progress |= nir_opt_cse(shader);
      } while (progress);
   }

   bool run()
   {
      const bool progress = agx_nir_opt_unobserved_phis(b.shader);
      nir_validate_shader(b.shader, "after the pass");
      cleanup(b.shader);
      nir_validate_shader(b.shader, "after cleaning up");
      return progress;
   }

   /* Values carried around any loop */
   unsigned carried() const
   {
      unsigned count = 0;
      nir_foreach_block(block, b.impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop &&
             block == nir_loop_first_block(nir_cf_node_as_loop(parent))) {
            nir_foreach_phi(phi, block)
               ++count;
         }
      }
      return count;
   }

   /* Phi sources that the backend will not write */
   unsigned marked() const
   {
      agx_nir_mark_unobserved_phi_srcs(b.impl);
      unsigned count = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_phi(phi, block)
            count += util_bitcount(phi->instr.pass_flags);
      }
      return count;
   }

   void break_if(nir_def *cond)
   {
      nir_push_if(&b, cond);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }

   nir_def *step(nir_variable *iv)
   {
      nir_def *next = nir_iadd_imm(&b, nir_load_var(&b, iv), 1);
      nir_store_var(&b, iv, next, 1);
      return next;
   }
};

enum class Use { Guarded, Always, AfterLoop, OtherIteration };

/* bool trace(out x) { if (!hit) return false; x = ...; return true; }
 * loop { if (!trace(x)) break; use(x); } */
class OutParameter : public UnobservedPhis {
protected:
   unsigned check(Use use, bool expect)
   {
      nir_variable *iv = var(glsl_uint_type(), "iv");
      nir_variable *x = var(glsl_uint_type(), "x");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, x, input(0), 1);

      nir_push_loop(&b);
      nir_def *miss = nir_ult(&b, input(1), step(iv));
      if (use == Use::OtherIteration) {
         nir_push_if(&b, nir_inot(&b, miss));
         store(nir_load_var(&b, x));
         nir_pop_if(&b, NULL);
      }
      nir_push_if(&b, nir_inot(&b, miss));
      nir_store_var(&b, x, nir_ixor(&b, input(2), nir_load_var(&b, iv)), 1);
      nir_pop_if(&b, NULL);
      if (use == Use::Always)
         store(nir_load_var(&b, x));
      break_if(miss);
      store(nir_load_var(&b, x));
      nir_pop_loop(&b, NULL);
      if (use == Use::AfterLoop)
         store(nir_load_var(&b, x));

      to_ssa();
      const uint32_t inputs[] = {7, 5, 0x100};
      const std::vector<uint32_t> before = Interpreter(b.shader, inputs).trace;
      EXPECT_EQ(carried(), 2u);
      EXPECT_EQ(run(), expect);
      Interpreter after(b.shader, inputs);
      EXPECT_EQ(after.trace, before);
      EXPECT_FALSE(after.read_poison);
      return carried();
   }
};

} /* namespace */

TEST_F(OutParameter, GuardedUseDropsTheOldValue)
{
   EXPECT_EQ(check(Use::Guarded, true), 1u);
}

TEST_F(OutParameter, UnguardedUseKeepsTheOldValue)
{
   EXPECT_EQ(check(Use::Always, false), 2u);
}

TEST_F(OutParameter, UseAfterTheLoopKeepsTheOldValue)
{
   EXPECT_EQ(check(Use::AfterLoop, false), 2u);
}

/* The guard holds now, but the value read is from the iteration before, so it
 * must be carried. Only the copy on the path that then leaves the loop goes. */
TEST_F(OutParameter, GuardFromAnotherIterationKeepsTheOldValue)
{
   EXPECT_EQ(check(Use::OtherIteration, true), 2u);
}

/* loop { found = false; if (match) { found = true; x = ...; }
 *        if (found || done) break; }
 * if (found) use(x);
 *
 * inside another loop, like the candidate loop of a ray query. The condition
 * of the use is a phi of constants several blocks away from the write. */
TEST_F(UnobservedPhis, FoundFlagDropsTheResult)
{
   nir_variable *outer = var(glsl_uint_type(), "outer");
   nir_variable *iv = var(glsl_uint_type(), "iv");
   nir_variable *x = var(glsl_uint_type(), "x");
   nir_variable *found = var(glsl_bool_type(), "found");
   nir_store_var(&b, outer, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, x, input(0), 1);

   nir_push_loop(&b);
   nir_def *o = step(outer);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_def *i = step(iv);
   nir_store_var(&b, found, nir_imm_false(&b), 1);
   nir_push_if(&b, nir_ult(&b, input(1), nir_ixor(&b, i, o)));
   nir_store_var(&b, x, nir_iadd(&b, input(2), i), 1);
   nir_store_var(&b, found, nir_imm_true(&b), 1);
   nir_pop_if(&b, NULL);
   break_if(nir_load_var(&b, found));
   break_if(nir_ult(&b, input(3), i));
   nir_pop_loop(&b, NULL);
   nir_push_if(&b, nir_load_var(&b, found));
   store(nir_load_var(&b, x));
   nir_pop_if(&b, NULL);
   break_if(nir_ult(&b, input(4), o));
   nir_pop_loop(&b, NULL);

   to_ssa();
   const uint32_t inputs[] = {9, 5, 0x200, 3, 6};
   const std::vector<uint32_t> before = Interpreter(b.shader, inputs).trace;
   EXPECT_FALSE(before.empty());
   EXPECT_EQ(carried(), 4u);
   EXPECT_TRUE(run());
   EXPECT_EQ(carried(), 2u);
   Interpreter after(b.shader, inputs);
   EXPECT_EQ(after.trace, before);
   EXPECT_FALSE(after.read_poison);
}

/* loop {
 *    if (hit) { best = ...; id = best; }
 *    if (hit) use(id);
 * }
 * use(best);
 *
 * best is carried, id is not. Where id is read, it equals best. */
TEST_F(UnobservedPhis, UsesTheSiblingWithTheSameValue)
{
   nir_variable *iv = var(glsl_uint_type(), "iv");
   nir_variable *best = var(glsl_uint_type(), "best");
   nir_variable *id = var(glsl_uint_type(), "id");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, best, input(0), 1);
   nir_store_var(&b, id, input(1), 1);

   nir_push_loop(&b);
   nir_def *i = step(iv);
   nir_def *hit = nir_ult(&b, input(2), nir_ixor(&b, i, input(3)));
   nir_push_if(&b, hit);
   nir_def *value = nir_iadd(&b, i, input(4));
   nir_store_var(&b, best, value, 1);
   nir_store_var(&b, id, value, 1);
   nir_pop_if(&b, NULL);
   nir_push_if(&b, hit);
   store(nir_load_var(&b, id));
   nir_pop_if(&b, NULL);
   break_if(nir_ult(&b, input(5), i));
   nir_pop_loop(&b, NULL);
   store(nir_load_var(&b, best));

   to_ssa();
   const uint32_t inputs[] = {11, 12, 4, 3, 100, 9};
   const std::vector<uint32_t> before = Interpreter(b.shader, inputs).trace;
   EXPECT_GT(before.size(), 1u);
   EXPECT_EQ(carried(), 3u);
   EXPECT_TRUE(run());
   EXPECT_EQ(carried(), 2u);

   /* One phi after the if and two in the loop header */
   unsigned phis = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_phi(phi, block)
         ++phis;
   }
   EXPECT_EQ(phis, 3u);

   Interpreter after(b.shader, inputs);
   EXPECT_EQ(after.trace, before);
   EXPECT_FALSE(after.read_poison);
}

/* loop { x = 0; if (hit) x = ...; if (hit) use(x); }, where the zero need not be
 * written, or with an uninitialized x and an unguarded use, where it must be:
 * the backend promises zero. */
TEST_F(UnobservedPhis, MarksOnlyWhatNoPathReads)
{
   for (bool guarded : {true, false}) {
      SCOPED_TRACE(guarded);
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "unobserved phi sources");
      nir_variable *iv = var(glsl_uint_type(), "iv");
      nir_variable *x = var(glsl_uint_type(), "x");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *i = step(iv);
      nir_def *hit = nir_ult(&b, input(0), nir_ixor(&b, i, input(1)));
      nir_store_var(&b, x, guarded ? nir_imm_int(&b, 0) : nir_undef(&b, 1, 32),
                    1);
      nir_push_if(&b, hit);
      nir_store_var(&b, x, nir_iadd(&b, i, input(2)), 1);
      nir_pop_if(&b, NULL);
      if (guarded)
         nir_push_if(&b, hit);
      store(nir_load_var(&b, x));
      if (guarded)
         nir_pop_if(&b, NULL);
      break_if(nir_ult(&b, input(3), i));
      nir_pop_loop(&b, NULL);
      to_ssa();

      EXPECT_FALSE(run());
      EXPECT_EQ(marked(), guarded ? 1u : 0u);

      if (guarded) {
         const uint32_t inputs[] = {4, 3, 100, 9};
         const Interpreter exact(b.shader, inputs);
         const Interpreter unwritten(b.shader, inputs, true);
         EXPECT_FALSE(exact.trace.empty());
         EXPECT_EQ(unwritten.trace, exact.trace);
         EXPECT_FALSE(unwritten.read_poison);
      }
   }
}

namespace {

/* Random structured programs over a few variables. All variables start out
 * defined, so any undef in the result comes from the pass. */
class RandomProgram : public UnobservedPhis {
protected:
   std::mt19937 rng;
   nir_variable *ints[4], *bools[3];

   int pick(unsigned n)
   {
      return rng() % n;
   }

   nir_def *any_int()
   {
      return nir_load_var(&b, ints[pick(ARRAY_SIZE(ints))]);
   }

   nir_def *any_bool()
   {
      nir_def *v = nir_load_var(&b, bools[pick(ARRAY_SIZE(bools))]);
      return pick(3) ? v : nir_inot(&b, v);
   }

   void assign()
   {
      if (pick(2)) {
         nir_variable *dst = ints[pick(ARRAY_SIZE(ints))];
         nir_def *x = any_int(), *y = pick(2) ? any_int() : input(pick(8));
         nir_store_var(&b, dst, pick(2) ? nir_iadd(&b, x, y)
                                        : nir_ixor(&b, x, y), 1);
      } else {
         nir_variable *dst = bools[pick(ARRAY_SIZE(bools))];
         nir_def *v = pick(2) ? nir_imm_bool(&b, pick(2))
                              : nir_ult(&b, any_int(), any_int());
         nir_store_var(&b, dst, v, 1);
      }
   }

   void loop(unsigned depth)
   {
      nir_loop *loop = nir_push_loop(&b);
      const bool can_continue = pick(2);
      if (can_continue)
         nir_loop_add_continue_construct(loop);

      statements(depth, true, can_continue);
      break_if(any_bool());

      if (can_continue) {
         nir_push_continue(&b, loop);
         assign();
      }
      nir_pop_loop(&b, loop);
   }

   void statements(unsigned depth, bool in_loop, bool can_continue)
   {
      for (unsigned n = 1 + pick(4); n; --n) {
         switch (pick(8)) {
         case 0:
         case 1:
         case 2:
            assign();
            break;
         case 3:
            nir_push_if(&b, any_bool());
            store(any_int());
            nir_pop_if(&b, NULL);
            break;
         case 4:
            if (in_loop)
               break_if(any_bool());
            break;
         case 5:
         case 6:
            if (depth) {
               nir_push_if(&b, any_bool());
               statements(depth - 1, in_loop, can_continue);
               if (in_loop && !pick(4)) {
                  nir_jump(&b, can_continue && pick(2) ? nir_jump_continue
                                                       : nir_jump_break);
               } else if (pick(2)) {
                  nir_push_else(&b, NULL);
                  statements(depth - 1, in_loop, can_continue);
               }
               nir_pop_if(&b, NULL);
            }
            break;
         default:
            if (depth)
               loop(depth - 1);
            break;
         }
      }
   }
};

} /* namespace */

TEST_F(RandomProgram, NothingReadsAnUnobservedValue)
{
   unsigned changed = 0, marked_srcs = 0, traced = 0;

   for (unsigned seed = 0; seed < 3000; ++seed) {
      SCOPED_TRACE(seed);
      rng.seed(seed);
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "unobserved phis %u", seed);
      for (int i = 0; i < (int)ARRAY_SIZE(ints); ++i) {
         ints[i] = var(glsl_uint_type(), "i");
         nir_store_var(&b, ints[i], input(i), 1);
      }
      for (int i = 0; i < (int)ARRAY_SIZE(bools); ++i) {
         bools[i] = var(glsl_bool_type(), "b");
         nir_store_var(&b, bools[i], nir_ult(&b, input(i), input(i + 1)), 1);
      }
      loop(4);
      nir_lower_continue_constructs(b.shader);
      to_ssa();

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      const bool progress = agx_nir_opt_unobserved_phis(b.shader);
      nir_validate_shader(b.shader, "after the pass");
      nir_shader *clean = nir_shader_clone(NULL, b.shader);
      cleanup(clean);
      nir_validate_shader(clean, "after cleaning up");
      const unsigned marks = marked();

      for (unsigned run = 0; (progress || marks) && run < 16; ++run) {
         uint32_t inputs[8];
         for (uint32_t &v : inputs)
            v = pick(4) ? pick(6) : rng();

         const Interpreter before(orig, inputs), after(b.shader, inputs, true),
            cleaned(clean, inputs);
         ASSERT_FALSE(before.read_poison);
         ASSERT_FALSE(after.read_poison);
         ASSERT_EQ(after.trace, before.trace);
         ASSERT_EQ(cleaned.trace, before.trace);
         traced += !before.trace.empty();
      }

      changed += progress;
      marked_srcs += marks;
      ralloc_free(orig);
      ralloc_free(clean);
   }

   /* Make sure that the comparison above means something */
   EXPECT_GT(changed, 100u);
   EXPECT_GT(marked_srcs, 100u);
   EXPECT_GT(traced, 500u);
}
