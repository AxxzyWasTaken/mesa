/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <map>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/bitscan.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr unsigned LANES = 16;
using Lanes = std::array<uint64_t, LANES>;

float
as_float(uint64_t v)
{
   return uif((uint32_t)v);
}

/* Runs a fragment shader for a subgroup of four quads. Flat inputs differ
 * between lanes, push constants do not. A quad whose lanes are all demoted
 * stops running, which changes the first active lane. Undefined values read as
 * zero. */
class Subgroup {
public:
   /* Stores by the live lanes, in program order */
   std::vector<std::vector<uint32_t>> trace;

   Subgroup(nir_shader *shader, unsigned seed) : shader(shader), rng(seed)
   {
      for (auto &input : inputs) {
         for (auto &v : input)
            v = fui((float)(int)(rng() % 64) * 0.25f - 4.0f);
      }
      for (auto &v : constants)
         v = rng() % 4;

      nir_metadata_require(nir_shader_get_entrypoint(shader),
                           nir_metadata_block_index);
      exec_list(&nir_shader_get_entrypoint(shader)->body,
                BITFIELD_MASK(LANES));
   }

private:
   nir_shader *shader;
   std::mt19937 rng;
   std::array<Lanes, 32> inputs;
   std::array<uint32_t, 32> constants;
   std::map<const nir_def *, std::vector<Lanes>> values;
   std::array<const nir_block *, LANES> prev = {};
   uint32_t demoted = 0, broken = 0;
   unsigned fuel = 2000;

   /* Lanes in quads that still have a live one */
   uint32_t running() const
   {
      uint32_t mask = 0;
      for (unsigned q = 0; q < LANES; q += 4) {
         if ((~demoted >> q) & 0xf)
            mask |= 0xfu << q;
      }
      return mask;
   }

   const Lanes &comp(const nir_def *def, unsigned c)
   {
      return values.at(def)[c];
   }

   void exec_alu(nir_alu_instr *alu, uint32_t mask)
   {
      const nir_op_info &info = nir_op_infos[alu->op];
      unsigned bit_size =
         nir_alu_type_get_type_size(info.output_type) ? 0 : alu->def.bit_size;
      for (unsigned i = 0; i < info.num_inputs; ++i) {
         if (!bit_size && !nir_alu_type_get_type_size(info.input_types[i]))
            bit_size = nir_src_bit_size(alu->src[i].src);
      }

      u_foreach_bit(lane, mask) {
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {};
         for (unsigned i = 0; i < info.num_inputs; ++i) {
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i);
                 ++c)
               src[i][c] = nir_const_value_for_raw_uint(
                  comp(alu->src[i].src.ssa, alu->src[i].swizzle[c])[lane],
                  nir_src_bit_size(alu->src[i].src));
            srcs[i] = src[i];
         }

         nir_eval_const_opcode(alu->op, dest, NULL, alu->def.num_components,
                               bit_size ? bit_size : 32, srcs, 0);
         for (unsigned c = 0; c < alu->def.num_components; ++c)
            values[&alu->def][c][lane] =
               nir_const_value_as_uint(dest[c], alu->def.bit_size);
      }
   }

   void exec_intrinsic(nir_intrinsic_instr *intr, uint32_t &mask)
   {
      auto src = [&](unsigned i, unsigned c) -> const Lanes & {
         return comp(intr->src[i].ssa, c);
      };

      for (unsigned c = 0; c < MAX2(intr->def.num_components, 1); ++c) {
         switch (intr->intrinsic) {
         case nir_intrinsic_load_input:
            values[&intr->def][c] = inputs[nir_intrinsic_base(intr) + c];
            break;
         case nir_intrinsic_load_push_constant:
            values[&intr->def][c].fill(
               constants[nir_intrinsic_base(intr) / 4 + c]);
            break;
         case nir_intrinsic_read_first_invocation: {
            const uint64_t v = src(0, c)[u_foreach_first(mask)];
            values[&intr->def][c].fill(v);
            break;
         }
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddy: {
            const unsigned step = intr->intrinsic == nir_intrinsic_ddx ? 1 : 2;
            u_foreach_bit(lane, mask) {
               /* A quad that is not complete has no derivatives */
               const bool whole = ((mask >> (lane & ~3)) & 0xf) == 0xf;
               const float d = as_float(src(0, c)[lane | step]) -
                               as_float(src(0, c)[lane & ~step]);
               values[&intr->def][c][lane] = fui(whole ? d : NAN);
            }
            break;
         }
         case nir_intrinsic_demote_if:
            u_foreach_bit(lane, mask) {
               if (src(0, 0)[lane])
                  demoted |= BITFIELD_BIT(lane);
            }
            mask &= running();
            break;
         case nir_intrinsic_store_global: {
            std::vector<uint32_t> entry;
            u_foreach_bit(lane, mask & ~demoted) {
               entry.push_back(lane);
               entry.push_back(src(0, c)[lane]);
            }
            trace.push_back(entry);
            break;
         }
         default:
            FAIL() << nir_intrinsic_infos[intr->intrinsic].name;
         }
      }
   }

   static unsigned u_foreach_first(uint32_t mask)
   {
      return ffs(mask) - 1;
   }

   void exec_block(nir_block *block, uint32_t &mask)
   {
      std::map<const nir_def *, std::vector<Lanes>> phis;
      nir_foreach_phi(phi, block) {
         auto &out = phis[&phi->def];
         out = values.count(&phi->def)
                  ? values[&phi->def]
                  : std::vector<Lanes>(phi->def.num_components, Lanes{});
         u_foreach_bit(lane, mask) {
            bool found = false;
            nir_foreach_phi_src(src, phi) {
               if (src->pred != prev[lane])
                  continue;
               for (unsigned c = 0; c < phi->def.num_components; ++c)
                  out[c][lane] = comp(src->src.ssa, c)[lane];
               found = true;
            }
            ASSERT_TRUE(found);
         }
      }
      for (auto &[def, v] : phis)
         values[def] = v;

      nir_foreach_instr(instr, block) {
         if (nir_def *def = nir_instr_def(instr);
             def && instr->type != nir_instr_type_phi)
            values.try_emplace(def, def->num_components, Lanes{});

         switch (instr->type) {
         case nir_instr_type_phi:
         case nir_instr_type_undef:
            break;
         case nir_instr_type_alu:
            exec_alu(nir_instr_as_alu(instr), mask);
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               values[&lc->def][c].fill(
                  nir_const_value_as_uint(lc->value[c], lc->def.bit_size));
            break;
         }
         case nir_instr_type_intrinsic:
            exec_intrinsic(nir_instr_as_intrinsic(instr), mask);
            break;
         case nir_instr_type_jump:
            ASSERT_EQ(nir_instr_as_jump(instr)->type, nir_jump_break);
            broken |= mask;
            break;
         default:
            FAIL() << "instruction type " << instr->type;
         }
      }

      u_foreach_bit(lane, mask)
         prev[lane] = block;
      mask &= ~broken;
   }

   /* Returns the lanes that get to the end */
   uint32_t exec_list(struct exec_list *list, uint32_t mask)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         mask &= running();
         if (!mask || !fuel--)
            return 0;

         if (node->type == nir_cf_node_block) {
            exec_block(nir_cf_node_as_block(node), mask);
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            uint32_t then = 0;
            u_foreach_bit(lane, mask) {
               if (comp(nif->condition.ssa, 0)[lane])
                  then |= BITFIELD_BIT(lane);
            }
            const uint32_t other = mask & ~then;
            mask = exec_list(&nif->then_list, then) |
                   exec_list(&nif->else_list, other);
         } else {
            const uint32_t outer = broken;
            uint32_t left = 0;
            while (mask) {
               broken = 0;
               mask = exec_list(&nir_cf_node_as_loop(node)->body, mask);
               left |= broken;
            }
            broken = outer;
            mask = left;
         }
      }

      return mask & running();
   }
};

class LaneWebs : public ::testing::Test {
protected:
   nir_builder b;
   nir_def *address = nullptr;

   void SetUp() override
   {
      begin();
   }

   void begin()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                         "lane webs");
      address = nir_imm_int64(&b, 0x1000);
   }

   void TearDown() override
   {
      ralloc_free(b.shader);
   }

   nir_def *input(unsigned i)
   {
      nir_io_semantics io = {};
      io.location = VARYING_SLOT_VAR0 + i;
      io.num_slots = 1;
      return nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = (int)i,
                            .dest_type = nir_type_float32, .io_semantics = io);
   }

   nir_def *uniform(unsigned i)
   {
      return nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = (int)(i * 4), .range = 4);
   }

   nir_def *flag(unsigned i)
   {
      return nir_ine_imm(&b, nir_iand_imm(&b, uniform(i), 1), 0);
   }

   void store(nir_def *v)
   {
      nir_store_global(&b, v, address);
   }

   nir_def *footprint(nir_def *x)
   {
      return nir_fmin(&b, nir_fabs(&b, nir_ddx(&b, x)),
                      nir_fabs(&b, nir_ddy(&b, x)));
   }

   nir_def *next_seed(nir_def *seed)
   {
      return nir_iadd_imm(&b, nir_imul_imm(&b, seed, 1664525), 1013904223);
   }

   nir_def *random_below(nir_def *seed, nir_def *limit)
   {
      return nir_flt(&b, nir_fmul_imm(&b, nir_u2f32(&b, seed), 0x1p-32),
                     nir_frcp(&b, nir_u2f32(&b, limit)));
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

   std::vector<std::vector<std::vector<uint32_t>>> run()
   {
      std::vector<std::vector<std::vector<uint32_t>>> traces;
      for (unsigned seed = 0; seed < 24; ++seed)
         traces.push_back(Subgroup(b.shader, seed).trace);
      return traces;
   }

   /* Runs both passes and compares what the program stores. The first pass
    * cleans up as well, which should not count as progress in most tests. */
   bool optimize(bool clean = true)
   {
      nir_validate_shader(b.shader, "before");
      const auto before = run();

      const nir_opt_peephole_select_options select = {.limit = 1};
      for (bool progress = clean; progress;) {
         progress = false;
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_dce);
         NIR_PASS(progress, b.shader, nir_opt_remove_phis);
         NIR_PASS(progress, b.shader, nir_opt_peephole_select, &select);
      }

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_first_lane_webs);
      NIR_PASS(progress, b.shader, agx_nir_opt_sink_derivative_webs);
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(before, run());

      if (progress) {
         NIR_PASS(_, b.shader, nir_opt_dce);
         NIR_PASS(_, b.shader, nir_opt_cse);
         nir_validate_shader(b.shader, "after cleanup");
         EXPECT_EQ(before, run());
      }
      return progress;
   }

   struct Feedback {
      nir_def *seed, *taken, *u, *id;
   };

   Feedback start()
   {
      return {nir_f2u32(&b, nir_fmul_imm(&b, nir_fabs(&b, input(0)), 977)),
              nir_imm_int(&b, 0), nir_imm_float(&b, 0), nir_imm_int(&b, 0)};
   }

   /* One optional layer of a material, see agx_nir_opt_lane_webs.c */
   Feedback layer(Feedback f, unsigned i, nir_def *enabled)
   {
      Feedback n;
      nir_push_if(&b, enabled);
      {
         nir_def *uv = nir_bcsel(&b, flag(16 + i), input(1), input(2));
         n.taken = nir_iadd_imm(&b, f.taken, 1);
         n.seed = next_seed(f.seed);
         nir_def *take = random_below(n.seed, n.taken);
         nir_def *first = nir_ine_imm(
            &b, nir_read_first_invocation(&b, nir_b2i32(&b, take)), 0);
         n.u = nir_bcsel(&b, first, footprint(uv), f.u);
         n.id = nir_bcsel(&b, take, nir_imm_int(&b, 100 + i), f.id);
      }
      nir_pop_if(&b, NULL);

      return {nir_if_phi(&b, n.seed, f.seed), nir_if_phi(&b, n.taken, f.taken),
              nir_if_phi(&b, n.u, f.u), nir_if_phi(&b, n.id, f.id)};
   }

   void report(Feedback f)
   {
      store(nir_read_first_invocation(&b, f.id));
      store(f.u);
   }
};

TEST_F(LaneWebs, LayersNeedOneReadAndOneFootprint)
{
   Feedback f = start();
   for (unsigned i = 0; i < 6; ++i)
      f = layer(f, i, flag(i));
   report(f);

   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 7u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 6u);
   EXPECT_TRUE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 1u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 1u);
   EXPECT_EQ(count(nir_intrinsic_ddy), 1u);
}

TEST_F(LaneWebs, LayersOfAUniformLoop)
{
   Feedback f = start();
   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *before = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);
   nir_def *init[5] = {f.seed, f.taken, f.u, f.id, zero}, *next[5];
   nir_phi_instr *phis[5];
   for (unsigned i = 0; i < 5; ++i) {
      phis[i] = nir_phi_instr_create(b.shader);
      nir_def_init(&phis[i]->instr, &phis[i]->def, 1, 32);
      nir_phi_instr_add_src(phis[i], before, init[i]);
   }

   nir_break_if(&b, nir_uge(&b, &phis[4]->def, uniform(9)));
   Feedback g = {&phis[0]->def, &phis[1]->def, &phis[2]->def, &phis[3]->def};
   for (unsigned i = 0; i < 3; ++i)
      g = layer(g, i, flag(i));

   next[0] = g.seed, next[1] = g.taken, next[2] = g.u, next[3] = g.id;
   next[4] = nir_iadd_imm(&b, &phis[4]->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   for (unsigned i = 0; i < 5; ++i) {
      nir_phi_instr_add_src(phis[i], latch, next[i]);
      nir_instr_insert(nir_after_phis(header), &phis[i]->instr);
   }
   nir_pop_loop(&b, loop);

   report({&phis[0]->def, &phis[1]->def, &phis[2]->def, &phis[3]->def});

   EXPECT_TRUE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 1u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 1u);
}

/* Each side of a divergent if has another first lane, and incomplete quads */
TEST_F(LaneWebs, DivergentLayersStay)
{
   Feedback f = start();
   for (unsigned i = 0; i < 4; ++i)
      f = layer(f, i, nir_flt_imm(&b, input(8 + i), 0.0));
   report(f);

   EXPECT_FALSE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 5u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 4u);
}

/* The first lane may be gone after a demotion, so read again behind it */
TEST_F(LaneWebs, DemotionSplitsTheReads)
{
   Feedback f = start();
   for (unsigned i = 0; i < 3; ++i)
      f = layer(f, i, flag(i));
   nir_demote_if(&b, nir_flt_imm(&b, input(5), 1.0));
   for (unsigned i = 3; i < 6; ++i)
      f = layer(f, i, flag(i));
   report(f);

   EXPECT_TRUE(optimize());
   /* The seed and the choice so far behind it. In front, every lane needs both
    * for the reads that follow, so computing them for the first lane as well
    * does not pay. */
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 3u + 2u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 1u);
}

TEST_F(LaneWebs, TerminationStops)
{
   Feedback f = start();
   for (unsigned i = 0; i < 3; ++i)
      f = layer(f, i, flag(i));
   nir_terminate_if(&b, nir_flt_imm(&b, input(5), 1.0));
   report(f);

   NIR_PASS(_, b.shader, agx_nir_opt_first_lane_webs);
   NIR_PASS(_, b.shader, agx_nir_opt_sink_derivative_webs);
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 4u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 3u);
}

/* What SPIR-V makes of a layer: reads of values that all lanes share, a branch
 * that only chooses a constant, and phis with one value */
TEST_F(LaneWebs, RawLayersNeedOneRead)
{
   Feedback f = start();
   for (unsigned i = 0; i < 5; ++i) {
      nir_push_if(&b, flag(i));
      nir_def *layer_id = nir_read_first_invocation(&b, uniform(20 + i));
      layer_id = nir_read_first_invocation(&b, layer_id);
      nir_def *taken =
         nir_iadd_imm(&b, nir_read_first_invocation(&b, f.taken), 1);
      nir_def *seed = next_seed(f.seed);

      nir_def *yes, *no, *id;
      nir_push_if(&b, random_below(seed, taken));
      id = nir_read_first_invocation(&b, layer_id);
      yes = nir_imm_int(&b, 1);
      nir_push_else(&b, NULL);
      no = nir_imm_int(&b, 0);
      nir_pop_if(&b, NULL);

      seed = nir_if_phi(&b, seed, seed);
      id = nir_if_phi(&b, id, f.id);
      nir_def *take = nir_ine_imm(
         &b, nir_read_first_invocation(&b, nir_if_phi(&b, yes, no)), 0);
      nir_def *u = nir_bcsel(&b, take, footprint(input(1 + i)), f.u);
      nir_pop_if(&b, NULL);

      f = {nir_if_phi(&b, seed, f.seed), nir_if_phi(&b, taken, f.taken),
           nir_if_phi(&b, u, f.u), nir_if_phi(&b, id, f.id)};
   }
   report(f);

   EXPECT_TRUE(optimize(false));
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 1u);
   EXPECT_EQ(count(nir_intrinsic_ddx), 1u);
}

/* Reads that go away on their own are not savings to pay for others with */
TEST_F(LaneWebs, FreeReadsAreNotSavings)
{
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = nir_fadd(&b, input(i), input(i + 4));
      for (unsigned j = 0; j < 3; ++j)
         x = nir_fadd(&b, x, nir_read_first_invocation(&b, uniform(i + j)));
      store(nir_read_first_invocation(&b, x));
   }

   optimize(false);
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 4u);
   EXPECT_FALSE(optimize());
}

/* Reads of unrelated inputs cannot be shared */
TEST_F(LaneWebs, IndependentReadsStay)
{
   for (unsigned i = 0; i < 4; ++i)
      store(
         nir_read_first_invocation(&b, nir_fadd(&b, input(i), input(i + 4))));

   EXPECT_FALSE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 4u);
}

/* One of them does not keep the others from sharing a read */
TEST_F(LaneWebs, IndependentReadIsLeftOut)
{
   nir_def *x = nir_fadd(&b, input(0), input(1));
   for (unsigned i = 0; i < 4; ++i)
      store(nir_read_first_invocation(&b, nir_fmul(&b, x, uniform(i))));
   store(nir_read_first_invocation(
      &b,
      nir_fadd(&b, nir_fmul(&b, input(2), input(3)), nir_ddx(&b, input(4)))));

   EXPECT_TRUE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 2u);
}

/* A lane can compare its own value with the one of the first lane, so the two
 * computations of it must not be optimized in different ways */
TEST_F(LaneWebs, ValuesOfBothKindsAreExact)
{
   nir_def *x = nir_fmul(&b, input(0), input(1));
   nir_def *y = nir_fadd(&b, x, nir_fmul(&b, x, x));
   for (unsigned i = 0; i < 4; ++i)
      store(nir_read_first_invocation(&b, nir_fadd(&b, y, uniform(i))));
   store(y);

   EXPECT_TRUE(optimize());
   EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 1u);

   unsigned exact = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu)
            exact += (nir_instr_as_alu(instr)->fp_math_ctrl & nir_fp_exact) ==
                     nir_fp_exact;
      }
   }
   EXPECT_EQ(exact, 4u);
}

/* A constant that no coordinate has as its footprint */
TEST_F(LaneWebs, OtherDefaultsKeepTheDerivatives)
{
   nir_def *u = nir_imm_float(&b, 8.0);
   for (unsigned i = 0; i < 4; ++i)
      u = nir_bcsel(&b, flag(i), footprint(input(i)), u);
   store(u);

   EXPECT_FALSE(optimize());
   EXPECT_EQ(count(nir_intrinsic_ddx), 4u);
}

/* The derivatives are needed on their own, so selecting later saves nothing */
TEST_F(LaneWebs, UsedDerivativesStay)
{
   nir_def *u = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *f = footprint(input(i));
      store(f);
      u = nir_bcsel(&b, flag(i), f, u);
   }
   store(u);

   EXPECT_FALSE(optimize());
}

/* Different functions of the derivatives cannot share one evaluation */
TEST_F(LaneWebs, MixedFunctionsStay)
{
   nir_def *u = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *x = input(i);
      nir_def *f = i & 1 ? footprint(x)
                         : nir_fmax(&b, nir_fabs(&b, nir_ddx(&b, x)),
                                    nir_fabs(&b, nir_ddy(&b, x)));
      u = nir_bcsel(&b, flag(i), f, u);
   }
   store(u);

   EXPECT_FALSE(optimize());
}

/* Derivatives of a select that differs within the quad are not a select of
 * derivatives */
TEST_F(LaneWebs, DivergentSelectsStay)
{
   nir_def *u = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 4; ++i)
      u = nir_bcsel(&b, nir_flt_imm(&b, input(8 + i), 0.0), footprint(input(i)),
                    u);
   store(u);

   EXPECT_FALSE(optimize());
}

TEST_F(LaneWebs, RandomPrograms)
{
   unsigned changed = 0;

   for (unsigned seed = 0; seed < 400; ++seed) {
      TearDown();
      begin();

      std::mt19937 rng(seed);
      Feedback f = start();
      std::vector<unsigned> open;

      for (unsigned i = 0; i < 10; ++i) {
         switch (rng() % 12) {
         case 0:
            nir_demote_if(&b, nir_flt_imm(&b, input(rng() % 12), -2.0));
            break;
         case 1:
            f = layer(f, i, nir_flt_imm(&b, input(8 + rng() % 4), 1.0));
            break;
         case 2: {
            /* Demote in only one arm of an if */
            nir_push_if(&b, flag(rng() % 12));
            nir_demote_if(&b, nir_flt_imm(&b, input(rng() % 12), -3.0));
            Feedback g = layer(f, i, flag(rng() % 12));
            nir_pop_if(&b, NULL);
            f = {nir_if_phi(&b, g.seed, f.seed),
                 nir_if_phi(&b, g.taken, f.taken), nir_if_phi(&b, g.u, f.u),
                 nir_if_phi(&b, g.id, f.id)};
            break;
         }
         case 3:
            store(nir_read_first_invocation(&b, input(rng() % 8)));
            break;
         case 4:
            store(f.u);
            break;
         case 5:
            f.id = nir_bcsel(&b, nir_flt_imm(&b, input(rng() % 8), 0.0), f.id,
                             nir_imm_int(&b, i));
            break;
         default:
            f = layer(f, i, flag(rng() % 12));
            break;
         }
      }

      report(f);
      changed += optimize();
      if (HasFailure()) {
         nir_print_shader(b.shader, stderr);
         FAIL() << "seed " << seed;
      }
   }

   EXPECT_GT(changed, 200u);
}

} // namespace
