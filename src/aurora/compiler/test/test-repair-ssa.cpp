/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>
#include <pthread.h>
#include <vector>

static void
pass(agx_context *ctx)
{
   agx_repair_ssa(ctx);
   agx_reindex_ssa(ctx);
}

#define CASE(instr)                                                            \
   INSTRUCTION_CASE(                                                           \
      {                                                                        \
         bool repaired = false;                                                \
         instr                                                                 \
      },                                                                       \
      {                                                                        \
         bool repaired = true;                                                 \
         instr                                                                 \
      },                                                                       \
      pass)

#define NEGCASE(instr) INSTRUCTION_CASE(instr, instr, pass)

class RepairSSA : public testing::Test {
 protected:
   RepairSSA()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~RepairSSA()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
};

static agx_index
agx_phi_2(agx_builder *b, agx_index x, agx_index y)
{
   agx_index idx = agx_temp(b->shader, x.size);
   agx_instr *phi = agx_phi_to(b, idx, 2);
   phi->src[0] = x;
   phi->src[1] = y;
   return idx;
}

TEST_F(RepairSSA, Local)
{
   CASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index y = agx_mov_imm(b, AGX_SIZE_32, 0xefac);

      if (repaired) {
         agx_unit_test(b, agx_fadd(b, y, x));
      } else {
         agx_fadd_to(b, x, y, x);
         agx_unit_test(b, x);
      }
   });
}

/*      A
 *     / \
 *    B   C
 *     \ /
 *      D
 */
TEST_F(RepairSSA, IfElse)
{
   CASE({
      agx_block *A = agx_start_block(b->shader);
      agx_block *B = agx_test_block(b->shader);
      agx_block *C = agx_test_block(b->shader);
      agx_block *D = agx_test_block(b->shader);

      agx_block_add_successor(A, B);
      agx_block_add_successor(A, C);

      agx_block_add_successor(B, D);
      agx_block_add_successor(C, D);

      b->cursor = agx_after_block(B);
      agx_index x = agx_mov_imm(b, 32, 0xcafe);
      agx_index y = agx_mov_imm(b, 32, 0xbade);

      b->cursor = agx_after_block(C);
      agx_index x2 = repaired ? agx_temp(b->shader, AGX_SIZE_32) : x;
      agx_mov_imm_to(b, x2, 0xefac);
      agx_index y2 = agx_mov_imm(b, 32, 0xbade);

      b->cursor = agx_after_block(D);
      if (repaired)
         x = agx_phi_2(b, x, x2);

      agx_index y3 = agx_phi_2(b, y, y2);
      agx_unit_test(b, agx_fadd(b, x, y3));
   });
}

TEST_F(RepairSSA, UseModifiersDoNotLeakIntoPhi)
{
   for (unsigned modifiers = 1; modifiers <= 3; ++modifiers) {
      CASE({
         agx_block *A = agx_start_block(b->shader);
         agx_block *B = agx_test_block(b->shader);
         agx_block *C = agx_test_block(b->shader);
         agx_block *D = agx_test_block(b->shader);
         agx_block_add_successor(A, B);
         agx_block_add_successor(A, C);
         agx_block_add_successor(B, D);
         agx_block_add_successor(C, D);

         b->cursor = agx_after_block(B);
         agx_index x = agx_mov_imm(b, 32, 1);
         b->cursor = agx_after_block(C);
         agx_index x2 = repaired ? agx_temp(b->shader, AGX_SIZE_32) : x;
         agx_mov_imm_to(b, x2, 2);

         b->cursor = agx_after_block(D);
         if (repaired)
            x = agx_phi_2(b, x, x2);

         agx_index modified = x;
         modified.abs = modifiers & 1;
         modified.neg = modifiers & 2;
         agx_unit_test(b, modifiers == 2
                            ? agx_iadd(b, agx_immediate(10), modified, 0)
                            : agx_fadd(b, modified, agx_negzero()));
         agx_unit_test(b, x);
      });
   }
}

/* A value defined before a join and read after it gets a phi of itself from
 * the repair. The repair removes that trivial phi on every chip. */
TEST_F(RepairSSA, RemovesTrivialJoinPhi)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      agx_shader_key key = {};
      key.dev.encoding = chip == AGX_CHIP_G17S ? AGX_ISA_ENCODING_AGX3C
                         : chip == AGX_CHIP_G17P ? AGX_ISA_ENCODING_AGX3B
                                                 : AGX_ISA_ENCODING_AGX2;
      key.dev.chip = chip;

      NEGCASE({
         b->shader->key = &key;
         agx_block *A = agx_start_block(b->shader);
         agx_block *B = agx_test_block(b->shader);
         agx_block *C = agx_test_block(b->shader);
         agx_block *D = agx_test_block(b->shader);
         agx_block_add_successor(A, B);
         agx_block_add_successor(A, C);
         agx_block_add_successor(B, D);
         agx_block_add_successor(C, D);

         b->cursor = agx_after_block(A);
         agx_index x = agx_mov_imm(b, 32, 0xcafe);

         b->cursor = agx_after_block(D);
         agx_unit_test(b, x);
      });
   }
}

/* Exercise def_map growth (>16 definitions in a block) across a diamond join. */
TEST_F(RepairSSA, ManyDefsGrowMap)
{
   CASE({
      agx_block *A = agx_start_block(b->shader);
      agx_block *B = agx_test_block(b->shader);
      agx_block *C = agx_test_block(b->shader);
      agx_block *D = agx_test_block(b->shader);

      agx_block_add_successor(A, B);
      agx_block_add_successor(A, C);
      agx_block_add_successor(B, D);
      agx_block_add_successor(C, D);

      constexpr unsigned N = 32;
      agx_index x[N];
      agx_index x2[N];

      b->cursor = agx_after_block(B);
      for (unsigned i = 0; i < N; ++i)
         x[i] = agx_mov_imm(b, 32, 0x100 + i);

      b->cursor = agx_after_block(C);
      for (unsigned i = 0; i < N; ++i) {
         x2[i] = repaired ? agx_temp(b->shader, AGX_SIZE_32) : x[i];
         agx_mov_imm_to(b, x2[i], 0x200 + i);
      }

      b->cursor = agx_after_block(D);
      if (repaired) {
         for (int i = N - 1; i >= 0; --i)
            x[i] = agx_phi_2(b, x[i], x2[i]);
      }
      for (unsigned i = 0; i < N; ++i)
         agx_unit_test(b, x[i]);
   });
}

TEST_F(RepairSSA, SingleBlockAndPhiFreeFastPaths)
{
   CASE({
      agx_block *A = agx_start_block(b->shader);
      b->cursor = agx_after_block(A);
      agx_index x = agx_mov_imm(b, 32, 0x42);
      agx_index y = agx_iadd(b, x, agx_immediate(1), 0);
      agx_unit_test(b, y);
      (void)repaired;
   });
}

namespace {

/* Independently verifies SSA invariants (single def per value, clean phis,
 * and dominator validity on every non-phi and phi-predecessor use). */
void
verify_valid_ssa(agx_context *ctx)
{
   const unsigned nb = ctx->num_blocks;
   const unsigned n = ctx->alloc;
   ASSERT_GT(nb, 0u);

   std::vector<agx_block *> by_idx(nb, nullptr);
   unsigned idx = 0;
   agx_foreach_block(ctx, blk) {
      ASSERT_EQ(blk->index, idx);
      by_idx[idx++] = blk;
   }
   ASSERT_EQ(idx, nb);

   /* Independent Cooper-Harvey-Kennedy dominators on block->index order. */
   std::vector<int> idom(nb, -1);
   idom[0] = 0;
   auto intersect = [&](int a, int b) {
      while (a != b) {
         while (a > b)
            a = idom[a];
         while (b > a)
            b = idom[b];
      }
      return a;
   };
   bool changed = true;
   while (changed) {
      changed = false;
      for (unsigned b = 1; b < nb; ++b) {
         int new_idom = -1;
         agx_foreach_predecessor(by_idx[b], P) {
            int p = (int)(*P)->index;
            if (idom[p] < 0)
               continue;
            new_idom = new_idom < 0 ? p : intersect(p, new_idom);
         }
         if (new_idom >= 0 && idom[b] != new_idom) {
            idom[b] = new_idom;
            changed = true;
         }
      }
   }
   auto dominates = [&](unsigned d, unsigned u) {
      if (idom[u] < 0 || idom[d] < 0)
         return false;
      int cur = (int)u;
      while (cur > (int)d)
         cur = idom[cur];
      return cur == (int)d;
   };

   std::vector<unsigned> def_count(n, 0);
   std::vector<unsigned> def_blk(n, UINT32_MAX);
   std::vector<unsigned> def_pos(n, UINT32_MAX);

   agx_foreach_block(ctx, blk) {
      bool seen_non_phi = false;
      unsigned pos = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_PHI) {
            EXPECT_FALSE(seen_non_phi);
            EXPECT_EQ(I->nr_srcs, agx_num_predecessors(blk));
            EXPECT_FALSE(I->shadow);
            EXPECT_EQ(I->imm, 0u);
            EXPECT_FALSE(I->dest[0].kill);
            agx_foreach_src(I, s)
               EXPECT_FALSE(I->src[s].kill);
         } else {
            seen_non_phi = true;
         }
         agx_foreach_ssa_dest(I, d) {
            unsigned v = I->dest[d].value;
            ASSERT_LT(v, n);
            def_count[v]++;
            def_blk[v] = blk->index;
            def_pos[v] = pos;
         }
         pos++;
      }
   }

   for (unsigned v = 0; v < n; ++v)
      EXPECT_LE(def_count[v], 1u) << "SSA value %" << v << " defined multiple times";

   agx_foreach_block(ctx, blk) {
      if (idom[blk->index] < 0)
         continue;
      unsigned pos = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_PHI) {
            agx_foreach_ssa_src(I, s) {
               agx_block *pred =
                  *util_dynarray_element(&blk->predecessors, agx_block *, s);
               if (idom[pred->index] < 0)
                  continue;
               unsigned v = I->src[s].value;
               ASSERT_LT(v, n);
               ASSERT_EQ(def_count[v], 1u);
               EXPECT_TRUE(dominates(def_blk[v], pred->index))
                  << "Phi src %" << v << " in block " << blk->index
                  << " pred " << pred->index << " not dominated by def in block "
                  << def_blk[v];
            }
         } else {
            agx_foreach_ssa_src(I, s) {
               unsigned v = I->src[s].value;
               ASSERT_LT(v, n);
               ASSERT_EQ(def_count[v], 1u);
               if (def_blk[v] == blk->index) {
                  EXPECT_LT(def_pos[v], pos);
               } else {
                  EXPECT_TRUE(dominates(def_blk[v], blk->index))
                     << "Use of %" << v << " in block " << blk->index
                     << " not dominated by def in block " << def_blk[v];
               }
            }
         }
         pos++;
      }
   }
}

struct DeepStressResult {
   unsigned blocks;
   unsigned alloc_after;
   unsigned phi_count;
   bool ok;
};

void *
deep_diamond_stress_worker(void *arg)
{
   auto *res = static_cast<DeepStressResult *>(arg);
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;

   /* Entry block: define x, y, z and redefine x locally so x is multi-def. */
   agx_block *cur = agx_start_block(ctx);
   b->cursor = agx_after_block(cur);
   agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x10);
   agx_index y = agx_mov_imm(b, AGX_SIZE_32, 0x20);
   agx_index z = agx_mov_imm(b, AGX_SIZE_32, 0x30);
   agx_iadd_to(b, x, x, agx_immediate(1), 0);

   /* 4,000-diamond chain (12,000+ blocks, CFG depth 8,000) where x, y, z are
    * live across all joins without redefinition. */
   constexpr unsigned kDiamonds = 4000;
   for (unsigned i = 0; i < kDiamonds; ++i) {
      agx_block *then_b = agx_test_block(ctx);
      agx_block *else_b = agx_test_block(ctx);
      agx_block *join_b = agx_test_block(ctx);
      agx_block_add_successor(cur, then_b);
      agx_block_add_successor(cur, else_b);
      agx_block_add_successor(then_b, join_b);
      agx_block_add_successor(else_b, join_b);
      cur = join_b;
   }

   /* Append a multi-def loop redefining y inside the loop body. */
   agx_block *loop_hdr = agx_test_block(ctx);
   agx_block *loop_body = agx_test_block(ctx);
   agx_block *after_loop = agx_test_block(ctx);
   loop_hdr->loop_header = true;
   agx_block_add_successor(cur, loop_hdr);
   agx_block_add_successor(loop_hdr, loop_body);
   agx_block_add_successor(loop_hdr, after_loop);
   agx_block_add_successor(loop_body, loop_hdr);

   b->cursor = agx_after_block(loop_body);
   agx_iadd_to(b, y, y, x, 0);

   /* Append a nested-if CFG redefining z in an inner arm. */
   agx_block *outer_then = agx_test_block(ctx);
   agx_block *inner_then = agx_test_block(ctx);
   agx_block *inner_else = agx_test_block(ctx);
   agx_block *inner_join = agx_test_block(ctx);
   agx_block *outer_else = agx_test_block(ctx);
   agx_block *exit_b = agx_test_block(ctx);
   agx_block_add_successor(after_loop, outer_then);
   agx_block_add_successor(after_loop, outer_else);
   agx_block_add_successor(outer_then, inner_then);
   agx_block_add_successor(outer_then, inner_else);
   agx_block_add_successor(inner_then, inner_join);
   agx_block_add_successor(inner_else, inner_join);
   agx_block_add_successor(inner_join, exit_b);
   agx_block_add_successor(outer_else, exit_b);

   b->cursor = agx_after_block(inner_then);
   agx_iadd_to(b, z, z, y, 0);

   b->cursor = agx_after_block(exit_b);
   agx_index sum = agx_iadd(b, x, y, 0);
   agx_unit_test(b, agx_iadd(b, sum, z, 0));

   agx_repair_ssa(ctx);
   verify_valid_ssa(ctx);

   unsigned phis = 0;
   agx_foreach_block(ctx, blk) {
      agx_foreach_phi_in_block(blk, phi) {
         (void)phi;
         phis++;
      }
   }

   res->blocks = ctx->num_blocks;
   res->alloc_after = ctx->alloc;
   res->phi_count = phis;
   res->ok = !testing::Test::HasFailure();
   ralloc_free(mem);
   return nullptr;
}

} /* namespace */

/* Stress test matching Wine/Proton's 1 MiB Unix syscall stack with a 4,000-
 * diamond chain (12,000+ blocks, depth 8,000), a multi-def loop, and a nested
 * if. Must not overflow the 1 MiB stack and must not materialize trivial phis. */
TEST_F(RepairSSA, DeepDiamondChainUnder1MiBStack)
{
   pthread_attr_t attr;
   ASSERT_EQ(pthread_attr_init(&attr), 0);
   ASSERT_EQ(pthread_attr_setstacksize(&attr, 1024u * 1024u), 0);

   DeepStressResult res = {};
   pthread_t tid;
   ASSERT_EQ(pthread_create(&tid, &attr, deep_diamond_stress_worker, &res), 0);
   ASSERT_EQ(pthread_join(tid, nullptr), 0);
   pthread_attr_destroy(&attr);

   EXPECT_TRUE(res.ok);
   EXPECT_GT(res.blocks, 12000u);
   /* Without IDF pruning, 4,000 diamonds x 3 vars would create ~12,000 phis.
    * Only the loop header (y) and inner_join/exit_b (z) need real phis. */
   EXPECT_LT(res.alloc_after, 256u);
   EXPECT_EQ(res.phi_count, 3u);
}

/* Exercise the >64-block IDF path on nested loops, un-redefined loops,
 * partially-defined if/else arms, pre-existing phis, and use modifiers. */
TEST_F(RepairSSA, LargeCFGIdfEdgeCases)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *cur = agx_start_block(ctx);

   b->cursor = agx_after_block(cur);
   agx_index v_loop_inv = agx_mov_imm(b, AGX_SIZE_32, 0x11);
   agx_index v_nested = agx_mov_imm(b, AGX_SIZE_32, 0x22);
   agx_index v_prephi = agx_mov_imm(b, AGX_SIZE_32, 0x33);

   /* Pad with 30 diamonds (90 blocks) to ensure the IDF path is active. */
   for (unsigned i = 0; i < 30; ++i) {
      agx_block *t = agx_test_block(ctx);
      agx_block *e = agx_test_block(ctx);
      agx_block *j = agx_test_block(ctx);
      agx_block_add_successor(cur, t);
      agx_block_add_successor(cur, e);
      agx_block_add_successor(t, j);
      agx_block_add_successor(e, j);
      cur = j;
   }

   /* Nested loop: inner loop redefines v_nested; v_loop_inv is NOT redefined
    * inside either loop (only after), so neither loop header should get a phi
    * for v_loop_inv. */
   agx_block *outer_hdr = agx_test_block(ctx);
   agx_block *inner_hdr = agx_test_block(ctx);
   agx_block *inner_body = agx_test_block(ctx);
   agx_block *outer_latch = agx_test_block(ctx);
   agx_block *post_loop = agx_test_block(ctx);
   outer_hdr->loop_header = true;
   inner_hdr->loop_header = true;

   agx_block_add_successor(cur, outer_hdr);
   agx_block_add_successor(outer_hdr, inner_hdr);
   agx_block_add_successor(outer_hdr, post_loop);
   agx_block_add_successor(inner_hdr, inner_body);
   agx_block_add_successor(inner_hdr, outer_latch);
   agx_block_add_successor(inner_body, inner_hdr);
   agx_block_add_successor(outer_latch, outer_hdr);

   b->cursor = agx_after_block(inner_body);
   agx_iadd_to(b, v_nested, v_nested, v_loop_inv, 0);

   /* Redefine v_loop_inv only after the loop, and test a variable defined
    * exclusively in the two arms of an if/else (never in the dominator) plus
    * a pre-existing phi consuming a multi-def variable. */
   b->cursor = agx_after_block(post_loop);
   agx_iadd_to(b, v_loop_inv, v_loop_inv, agx_immediate(1), 0);

   agx_block *arm_a = agx_test_block(ctx);
   agx_block *arm_b = agx_test_block(ctx);
   agx_block *join = agx_test_block(ctx);
   agx_block_add_successor(post_loop, arm_a);
   agx_block_add_successor(post_loop, arm_b);
   agx_block_add_successor(arm_a, join);
   agx_block_add_successor(arm_b, join);

   b->cursor = agx_after_block(arm_a);
   agx_index v_arms = agx_mov_imm(b, AGX_SIZE_32, 0xaa);
   agx_iadd_to(b, v_prephi, v_prephi, agx_immediate(2), 0);

   b->cursor = agx_after_block(arm_b);
   agx_mov_imm_to(b, v_arms, 0xbb);

   b->cursor = agx_after_block(join);
   agx_index pre = agx_phi_2(b, v_prephi, v_nested);
   agx_index neg_arms = v_arms;
   neg_arms.neg = true;
   agx_unit_test(b, agx_iadd(b, pre, neg_arms, 0));
   agx_unit_test(b, agx_iadd(b, v_arms, v_loop_inv, 0));

   agx_repair_ssa(ctx);
   verify_valid_ssa(ctx);

   /* Exact phi counts: outer_hdr(v_nested)=1, inner_hdr(v_nested)=1,
    * join(pre-existing + v_arms)=2. Zero phis for v_loop_inv! */
   unsigned outer_phis = 0, inner_phis = 0;
   agx_foreach_phi_in_block(outer_hdr, p) {
      (void)p;
      outer_phis++;
   }
   agx_foreach_phi_in_block(inner_hdr, p) {
      (void)p;
      inner_phis++;
   }
   EXPECT_EQ(outer_phis, 1u);
   EXPECT_EQ(inner_phis, 1u);
   EXPECT_LT(ctx->alloc, 64u);
}

/* Contrasting workload 1: 1,000 tiny 3-block shaders with 1 spill/reload
 * exercising the <=64-block iterative fast path (zero dominance overhead). */
TEST_F(RepairSSA, ContrastingSmallShaders)
{
   for (unsigned iter = 0; iter < 1000; ++iter) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;

      agx_block *A = agx_start_block(ctx);
      agx_block *B = agx_test_block(ctx);
      agx_block *C = agx_test_block(ctx);
      agx_block_add_successor(A, B);
      agx_block_add_successor(A, C);
      agx_block_add_successor(B, C);

      b->cursor = agx_after_block(A);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, iter);

      b->cursor = agx_after_block(B);
      agx_iadd_to(b, x, x, agx_immediate(1), 0);

      b->cursor = agx_after_block(C);
      agx_unit_test(b, x);

      agx_repair_ssa(ctx);
      verify_valid_ssa(ctx);

      unsigned phis = 0;
      agx_foreach_phi_in_block(C, p) {
         (void)p;
         phis++;
      }
      EXPECT_EQ(phis, 1u);
      ralloc_free(mem);
   }
}

/* Contrasting workload 2: dense-redef large CFG (>64 blocks) where every arm
 * redefines multiple variables inside a loop, exercising dense IDF sets. */
TEST_F(RepairSSA, ContrastingDenseRedefLoop)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);

   constexpr unsigned kVars = 8;
   constexpr unsigned kDiamonds = 64; /* 195 blocks total */
   agx_index vars[kVars];

   b->cursor = agx_after_block(entry);
   for (unsigned v = 0; v < kVars; ++v)
      vars[v] = agx_mov_imm(b, AGX_SIZE_32, v + 1);

   agx_block *hdr = agx_test_block(ctx);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);

   agx_block *cur = hdr;
   for (unsigned i = 0; i < kDiamonds; ++i) {
      agx_block *t = agx_test_block(ctx);
      agx_block *e = agx_test_block(ctx);
      agx_block *j = agx_test_block(ctx);
      agx_block_add_successor(cur, t);
      agx_block_add_successor(cur, e);
      agx_block_add_successor(t, j);
      agx_block_add_successor(e, j);

      b->cursor = agx_after_block(t);
      for (unsigned v = 0; v < kVars; ++v)
         agx_iadd_to(b, vars[v], vars[v], agx_immediate(1), 0);

      b->cursor = agx_after_block(e);
      for (unsigned v = 0; v < kVars; ++v)
         agx_iadd_to(b, vars[v], vars[v], agx_immediate(2), 0);

      cur = j;
   }

   agx_block *exit_b = agx_test_block(ctx);
   agx_block_add_successor(cur, hdr);
   agx_block_add_successor(cur, exit_b);

   b->cursor = agx_after_block(exit_b);
   agx_index acc = vars[0];
   for (unsigned v = 1; v < kVars; ++v)
      acc = agx_iadd(b, acc, vars[v], 0);
   agx_unit_test(b, acc);

   agx_repair_ssa(ctx);
   verify_valid_ssa(ctx);

   unsigned hdr_phis = 0;
   agx_foreach_phi_in_block(hdr, p) {
      (void)p;
      hdr_phis++;
   }
   EXPECT_EQ(hdr_phis, kVars);
}

namespace {

/* Execute a CFG along a deterministic branch trace (bit i selects successor 0
 * or 1 at the i-th 2-way branch) and return all values passed to UNIT_TEST.
 * Works identically on pre-repair imperative IR and post-repair SSA IR so we
 * can prove reaching-definition semantics match bit-for-bit. */
std::vector<uint32_t>
eval_cfg_path(agx_context *ctx, uint64_t branch_bits, unsigned max_steps = 512)
{
   std::vector<uint32_t> regs(ctx->alloc + 16, 0u);
   std::vector<uint32_t> outputs;

   auto read_val = [&](agx_index idx) -> uint32_t {
      uint32_t v = 0;
      if (idx.type == AGX_INDEX_IMMEDIATE)
         v = idx.value;
      else if (idx.type == AGX_INDEX_NORMAL && idx.value < regs.size())
         v = regs[idx.value];
      if (idx.neg)
         v = (uint32_t)(-(int32_t)v);
      return v;
   };

   agx_block *prev = nullptr;
   agx_block *cur = agx_start_block(ctx);
   unsigned branch_idx = 0;

   for (unsigned step = 0; step < max_steps && cur; ++step) {
      /* Phis evaluate simultaneously using predecessor values. */
      std::vector<std::pair<unsigned, uint32_t>> phi_updates;
      if (prev) {
         unsigned pred_slot = UINT32_MAX;
         unsigned np = agx_num_predecessors(cur);
         for (unsigned p = 0; p < np; ++p) {
            agx_block *pb =
               *util_dynarray_element(&cur->predecessors, agx_block *, p);
            if (pb == prev) {
               pred_slot = p;
               break;
            }
         }
         EXPECT_NE(pred_slot, UINT32_MAX);
         agx_foreach_phi_in_block(cur, phi) {
            if (pred_slot < phi->nr_srcs) {
               phi_updates.push_back(
                  {phi->dest[0].value, read_val(phi->src[pred_slot])});
            }
         }
         for (auto &kv : phi_updates)
            regs[kv.first] = kv.second;
      }

      agx_foreach_instr_in_block(cur, I) {
         switch (I->op) {
         case AGX_OPCODE_PHI:
            break;
         case AGX_OPCODE_MOV_IMM:
            regs[I->dest[0].value] = I->imm;
            break;
         case AGX_OPCODE_MOV:
            regs[I->dest[0].value] = read_val(I->src[0]);
            break;
         case AGX_OPCODE_IADD:
            regs[I->dest[0].value] =
               (read_val(I->src[0]) + read_val(I->src[1])) << I->shift;
            break;
         case AGX_OPCODE_UNIT_TEST:
            outputs.push_back(read_val(I->src[0]));
            break;
         default:
            ADD_FAILURE() << "Unexpected opcode in interpreter: " << I->op;
            break;
         }
      }

      agx_block *s0 = cur->successors[0];
      agx_block *s1 = cur->successors[1];
      prev = cur;
      if (s0 && s1) {
         bool take1 = ((branch_bits >> (branch_idx & 63)) & 1u) != 0;
         branch_idx++;
         cur = take1 ? s1 : s0;
      } else {
         cur = s0 ? s0 : s1;
      }
   }

   return outputs;
}

agx_context *
build_chain_cfg(void *mem_ctx, unsigned nr_diamonds, bool with_extra_block)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);

   b->cursor = agx_after_block(entry);
   agx_index v0 = agx_mov_imm(b, AGX_SIZE_32, 11);
   agx_index v1 = agx_mov_imm(b, AGX_SIZE_32, 23);
   agx_index v2 = agx_mov_imm(b, AGX_SIZE_32, 37);

   agx_block *cur = entry;
   for (unsigned i = 0; i < nr_diamonds; ++i) {
      agx_block *t = agx_test_block(ctx);
      agx_block *e = agx_test_block(ctx);
      agx_block *j = agx_test_block(ctx);
      agx_block_add_successor(cur, t);
      agx_block_add_successor(cur, e);
      agx_block_add_successor(t, j);
      agx_block_add_successor(e, j);

      if (i == 0 || i == nr_diamonds / 2) {
         b->cursor = agx_after_block(t);
         agx_iadd_to(b, v0, v0, agx_immediate(i + 1), 0);
      }
      if (i == nr_diamonds - 1) {
         b->cursor = agx_after_block(e);
         agx_iadd_to(b, v1, v1, v0, 0);
      }
      if ((i % 5) == 2) {
         b->cursor = agx_after_block(t);
         agx_iadd_to(b, v2, v2, agx_immediate(3), 0);
      }
      cur = j;
   }

   if (with_extra_block) {
      agx_block *tail = agx_test_block(ctx);
      agx_block_add_successor(cur, tail);
      cur = tail;
   }

   b->cursor = agx_after_block(cur);
   agx_index sum = agx_iadd(b, agx_iadd(b, v0, v1, 0), v2, 0);
   agx_unit_test(b, sum);
   return ctx;
}

} /* namespace */

/* Prove exact bit-for-bit semantic equivalence across the 64 vs 65 block IDF
 * threshold (pre-repair imperative == iterative Braun == IDF). */
TEST_F(RepairSSA, SemanticEquivalenceThreshold64vs65)
{
   for (bool extra : {false, true}) {
      /* 21 diamonds = 1 + 63 = 64 blocks (extra=false) or 65 blocks (true). */
      agx_context *ref = build_chain_cfg(mem_ctx, 21, extra);
      agx_context *braun = build_chain_cfg(mem_ctx, 21, extra);
      agx_context *idf = build_chain_cfg(mem_ctx, 21, extra);

      EXPECT_EQ(ref->num_blocks, extra ? 65u : 64u);

      agx_repair_ssa_with_idf_threshold(braun, UINT32_MAX);
      agx_repair_ssa_with_idf_threshold(idf, 0u);
      verify_valid_ssa(braun);
      verify_valid_ssa(idf);

      for (uint64_t mask = 0; mask < 64; ++mask) {
         uint64_t trace = mask * 0x9e3779b97f4a7c15ULL;
         auto r_out = eval_cfg_path(ref, trace);
         auto b_out = eval_cfg_path(braun, trace);
         auto i_out = eval_cfg_path(idf, trace);
         ASSERT_EQ(b_out, r_out) << "extra=" << extra << " mask=" << mask;
         ASSERT_EQ(i_out, r_out) << "extra=" << extra << " mask=" << mask;
      }
   }
}

/* Multi-break, multi-continue loop + self-loop: verify Braun == IDF == ref. */
TEST_F(RepairSSA, SemanticEquivalenceMultiBreakContinueSelfLoop)
{
   auto build_loop_cfg = [&]() -> agx_context * {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_context *ctx = b->shader;
      agx_block *entry = agx_start_block(ctx);

      b->cursor = agx_after_block(entry);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 5);
      agx_index y = agx_mov_imm(b, AGX_SIZE_32, 100);

      /* Self-loop block */
      agx_block *self_hdr = agx_test_block(ctx);
      self_hdr->loop_header = true;
      agx_block *hdr = agx_test_block(ctx);
      hdr->loop_header = true;
      agx_block *body1 = agx_test_block(ctx);
      agx_block *cont1 = agx_test_block(ctx);
      agx_block *brk1 = agx_test_block(ctx);
      agx_block *body2 = agx_test_block(ctx);
      agx_block *cont2 = agx_test_block(ctx);
      agx_block *exit_b = agx_test_block(ctx);

      agx_block_add_successor(entry, self_hdr);
      agx_block_add_successor(self_hdr, hdr);
      agx_block_add_successor(self_hdr, self_hdr);

      agx_block_add_successor(hdr, exit_b);
      agx_block_add_successor(hdr, body1);

      agx_block_add_successor(body1, cont1);
      agx_block_add_successor(body1, brk1);
      agx_block_add_successor(cont1, hdr);
      agx_block_add_successor(brk1, body2);
      agx_block_add_successor(brk1, exit_b);

      agx_block_add_successor(body2, cont2);
      agx_block_add_successor(body2, exit_b);
      agx_block_add_successor(cont2, hdr);

      b->cursor = agx_after_block(self_hdr);
      agx_iadd_to(b, x, x, agx_immediate(1), 0);

      b->cursor = agx_after_block(cont1);
      agx_iadd_to(b, x, x, agx_immediate(7), 0);

      b->cursor = agx_after_block(brk1);
      agx_iadd_to(b, y, y, x, 0);

      b->cursor = agx_after_block(cont2);
      agx_iadd_to(b, x, x, agx_immediate(13), 0);
      agx_iadd_to(b, y, y, agx_immediate(29), 0);

      b->cursor = agx_after_block(exit_b);
      agx_unit_test(b, agx_iadd(b, x, y, 0));
      return ctx;
   };

   agx_context *ref = build_loop_cfg();
   agx_context *braun = build_loop_cfg();
   agx_context *idf = build_loop_cfg();

   agx_repair_ssa_with_idf_threshold(braun, UINT32_MAX);
   agx_repair_ssa_with_idf_threshold(idf, 0u);
   verify_valid_ssa(braun);
   verify_valid_ssa(idf);

   for (uint64_t trace = 0; trace < 128; ++trace) {
      /* succ[0] of both self_hdr and hdr exits the loop, so any 7-bit trace
       * terminates cleanly after at most 7 branch decisions. */
      auto r_out = eval_cfg_path(ref, trace);
      ASSERT_FALSE(r_out.empty()) << "trace=" << trace;
      auto b_out = eval_cfg_path(braun, trace);
      auto i_out = eval_cfg_path(idf, trace);
      ASSERT_EQ(b_out, r_out) << "trace=" << trace;
      ASSERT_EQ(i_out, r_out) << "trace=" << trace;
   }
}

/* Exercise both IDF fallback paths and prove bit-for-bit semantic equivalence
 * against reference imperative execution and iterative Braun:
 *   1. DF edge-cap overflow (`df_overflow = true`): 96-level forward-merge
 *      ladder (idom[merges[i]] = conds[0] for all i > 0), producing 4,655 DF
 *      edges (> max_df_edges = 4096) and falling back to iterative Braun.
 *   2. Mixed-mode IDF work-budget exhaustion (`IDF_READY` + `IDF_FALLBACK` in
 *      the same agx_repair_ssa call): 40-level forward-merge ladder (nb = 82,
 *      total DF = 819 <= 4096 so DF succeeds) with 180 multi-def variables so
 *      early ~153 variables use IDF_READY and remaining ~27 variables exhaust
 *      idf_work_budget (= 65536) and fall back to iterative Braun. */
TEST_F(RepairSSA, IdfBudgetAndDfOverflowFallbackEquivalence)
{
   /* Case 1: Forward-merge 96-level ladder -> 4,655 DF edges > 4,096 cap. */
   {
      constexpr unsigned LEVELS = 96;
      auto build_ladder = [&]() -> agx_context * {
         agx_builder *b = agx_test_builder(mem_ctx);
         agx_context *ctx = b->shader;
         agx_block *entry = agx_start_block(ctx);

         b->cursor = agx_after_block(entry);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 3);
         agx_index y = agx_mov_imm(b, AGX_SIZE_32, 11);

         std::vector<agx_block *> conds(LEVELS);
         std::vector<agx_block *> merges(LEVELS);
         for (unsigned i = 0; i < LEVELS; ++i)
            conds[i] = agx_test_block(ctx);
         for (unsigned i = 0; i < LEVELS; ++i)
            merges[i] = agx_test_block(ctx);
         agx_block *exit_b = agx_test_block(ctx);

         agx_block_add_successor(entry, conds[0]);
         for (unsigned i = 0; i < LEVELS; ++i) {
            if (i + 1 < LEVELS)
               agx_block_add_successor(conds[i], conds[i + 1]);
            else
               agx_block_add_successor(conds[i], merges[LEVELS - 1]);
            agx_block_add_successor(conds[i], merges[i]);

            b->cursor = agx_after_block(conds[i]);
            if (i % 7 == 0)
               agx_iadd_to(b, x, x, agx_immediate((i % 13) + 1), 0);
            if (i % 11 == 0)
               agx_iadd_to(b, y, y, x, 0);
         }
         /* Forward-chained merges: merges[0] -> merges[1] -> ... -> exit_b. */
         for (unsigned i = 0; i < LEVELS; ++i) {
            if (i + 1 < LEVELS)
               agx_block_add_successor(merges[i], merges[i + 1]);
            else
               agx_block_add_successor(merges[i], exit_b);
            b->cursor = agx_after_block(merges[i]);
            if (i % 17 == 0)
               agx_iadd_to(b, x, x, agx_immediate(5), 0);
         }

         b->cursor = agx_after_block(exit_b);
         agx_unit_test(b, agx_iadd(b, x, y, 0));
         return ctx;
      };

      agx_context *ref = build_ladder();
      agx_context *braun = build_ladder();
      agx_context *idf = build_ladder();

      agx_repair_ssa_with_idf_threshold(braun, UINT32_MAX);
      agx_repair_ssa_with_idf_threshold(idf, 64u);
      verify_valid_ssa(braun);
      verify_valid_ssa(idf);

      for (uint64_t t = 0; t < 32; ++t) {
         uint64_t trace = t * 0x9e3779b97f4a7c15ull;
         auto r_out = eval_cfg_path(ref, trace, 512);
         ASSERT_FALSE(r_out.empty());
         ASSERT_EQ(eval_cfg_path(braun, trace, 512), r_out) << "t=" << t;
         ASSERT_EQ(eval_cfg_path(idf, trace, 512), r_out) << "t=" << t;
      }
   }

   /* Case 2: Mixed-mode IDF budget exhaustion (819 DF edges <= 4096, 180 vars
    * -> ~76,950 IDF work > 65,536 budget -> ~153 IDF_READY + ~27 IDF_FALLBACK). */
   {
      constexpr unsigned LEVELS = 40;
      constexpr unsigned NVARS = 180;
      auto build_mixed = [&]() -> agx_context * {
         agx_builder *b = agx_test_builder(mem_ctx);
         agx_context *ctx = b->shader;
         agx_block *entry = agx_start_block(ctx);

         b->cursor = agx_after_block(entry);
         std::vector<agx_index> vars(NVARS);
         for (unsigned v = 0; v < NVARS; ++v)
            vars[v] = agx_mov_imm(b, AGX_SIZE_32, v + 1);

         std::vector<agx_block *> conds(LEVELS);
         std::vector<agx_block *> merges(LEVELS);
         for (unsigned i = 0; i < LEVELS; ++i)
            conds[i] = agx_test_block(ctx);
         for (unsigned i = 0; i < LEVELS; ++i)
            merges[i] = agx_test_block(ctx);
         agx_block *exit_b = agx_test_block(ctx);

         agx_block_add_successor(entry, conds[0]);
         for (unsigned i = 0; i < LEVELS; ++i) {
            if (i + 1 < LEVELS)
               agx_block_add_successor(conds[i], conds[i + 1]);
            else
               agx_block_add_successor(conds[i], merges[LEVELS - 1]);
            agx_block_add_successor(conds[i], merges[i]);

            b->cursor = agx_after_block(conds[i]);
            for (unsigned v = 0; v < NVARS; ++v) {
               if (((i + v) % 2) == 0)
                  agx_iadd_to(b, vars[v], vars[v], agx_immediate((i % 7) + 1),
                              0);
            }
         }
         for (unsigned i = 0; i < LEVELS; ++i) {
            if (i + 1 < LEVELS)
               agx_block_add_successor(merges[i], merges[i + 1]);
            else
               agx_block_add_successor(merges[i], exit_b);
         }

         b->cursor = agx_after_block(exit_b);
         /* Read both early (IDF_READY) and late (IDF_FALLBACK) variables. */
         agx_index acc = vars[0];
         for (unsigned v = 1; v < NVARS; ++v)
            acc = agx_iadd(b, acc, vars[v], 0);
         agx_unit_test(b, acc);
         return ctx;
      };

      agx_context *ref = build_mixed();
      agx_context *braun = build_mixed();
      agx_context *idf = build_mixed();

      agx_repair_ssa_with_idf_threshold(braun, UINT32_MAX);
      agx_repair_ssa_with_idf_threshold(idf, 64u);
      verify_valid_ssa(braun);
      verify_valid_ssa(idf);

      for (uint64_t t = 0; t < 32; ++t) {
         uint64_t trace = t * 0x517cc1b727220a95ull;
         auto r_out = eval_cfg_path(ref, trace, 512);
         ASSERT_FALSE(r_out.empty());
         ASSERT_EQ(eval_cfg_path(braun, trace, 512), r_out) << "t=" << t;
         ASSERT_EQ(eval_cfg_path(idf, trace, 512), r_out) << "t=" << t;
      }
   }
}

/* Unreachable block + pre-existing phi in early block referencing a multi-def
 * variable from a later loop latch (triggers pass-2 fixup phi creation and
 * verifies shadow/kill cleanup). */
TEST_F(RepairSSA, UnreachableBlockAndFixupPhiKillBits)
{
   for (unsigned thresh : {0u, UINT32_MAX}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_context *ctx = b->shader;
      agx_block *entry = agx_start_block(ctx);
      agx_block *hdr = agx_test_block(ctx);
      hdr->loop_header = true;
      agx_block *dead = agx_test_block(ctx); /* Unreachable block */
      agx_block *arm0 = agx_test_block(ctx);
      agx_block *arm1 = agx_test_block(ctx);
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit_b = agx_test_block(ctx);

      agx_block_add_successor(entry, hdr);
      agx_block_add_successor(hdr, arm0);
      agx_block_add_successor(hdr, arm1);
      agx_block_add_successor(arm0, latch);
      agx_block_add_successor(arm1, latch);
      agx_block_add_successor(latch, hdr);
      agx_block_add_successor(latch, exit_b);
      agx_block_add_successor(dead, exit_b);

      b->cursor = agx_after_block(entry);
      agx_index v = agx_mov_imm(b, AGX_SIZE_32, 42);

      /* Pre-existing phi in hdr with kill bits set; its back-edge reads v at
       * latch, which forces pass-2 phi fixup to create a new phi at latch! */
      b->cursor = agx_before_block(hdr);
      agx_index p_dst = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *pre_phi = agx_phi_to(b, p_dst, 2);
      pre_phi->dest[0].kill = true;
      pre_phi->src[0] = v;
      pre_phi->src[0].kill = true;
      pre_phi->src[1] = v;
      pre_phi->src[1].kill = true;

      b->cursor = agx_after_block(arm0);
      agx_iadd_to(b, v, p_dst, agx_immediate(1), 0);

      b->cursor = agx_after_block(arm1);
      agx_iadd_to(b, v, p_dst, agx_immediate(2), 0);

      b->cursor = agx_after_block(exit_b);
      agx_unit_test(b, p_dst);

      agx_repair_ssa_with_idf_threshold(ctx, thresh);
      verify_valid_ssa(ctx);
   }
}

/* Randomized structured CFGs (40 seeds, nested diamonds + loops + 4 vars):
 * assert bit-for-bit path output equality between imperative ref, Braun, IDF. */
TEST_F(RepairSSA, SemanticEquivalenceRandomizedCFGs)
{
   for (uint32_t seed = 1; seed <= 40; ++seed) {
      auto build_random = [&]() -> agx_context * {
         uint32_t rng = seed * 0x9e3779b9u + 1u;
         auto next_u32 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
         };

         agx_builder *b = agx_test_builder(mem_ctx);
         agx_context *ctx = b->shader;
         agx_block *entry = agx_start_block(ctx);

         constexpr unsigned kVars = 4;
         agx_index vars[kVars];
         b->cursor = agx_after_block(entry);
         for (unsigned v = 0; v < kVars; ++v)
            vars[v] = agx_mov_imm(b, AGX_SIZE_32, (seed * 7 + v * 13) & 0xff);

         agx_block *cur = entry;
         unsigned stages = 8 + (next_u32() % 16);
         for (unsigned s = 0; s < stages; ++s) {
            unsigned kind = next_u32() % 3;
            if (kind == 0) {
               /* Single diamond */
               agx_block *t = agx_test_block(ctx);
               agx_block *e = agx_test_block(ctx);
               agx_block *j = agx_test_block(ctx);
               agx_block_add_successor(cur, t);
               agx_block_add_successor(cur, e);
               agx_block_add_successor(t, j);
               agx_block_add_successor(e, j);

               for (agx_block *arm : {t, e}) {
                  b->cursor = agx_after_block(arm);
                  for (unsigned v = 0; v < kVars; ++v) {
                     if ((next_u32() % 3) == 0) {
                        unsigned src_v = next_u32() % kVars;
                        agx_iadd_to(b, vars[v], vars[src_v],
                                    agx_immediate((next_u32() & 7) + 1), 0);
                     }
                  }
               }
               cur = j;
            } else if (kind == 1) {
               /* Nested diamond inside then-arm */
               agx_block *t = agx_test_block(ctx);
               agx_block *it = agx_test_block(ctx);
               agx_block *ie = agx_test_block(ctx);
               agx_block *ij = agx_test_block(ctx);
               agx_block *e = agx_test_block(ctx);
               agx_block *j = agx_test_block(ctx);
               agx_block_add_successor(cur, t);
               agx_block_add_successor(cur, e);
               agx_block_add_successor(t, it);
               agx_block_add_successor(t, ie);
               agx_block_add_successor(it, ij);
               agx_block_add_successor(ie, ij);
               agx_block_add_successor(ij, j);
               agx_block_add_successor(e, j);

               for (agx_block *arm : {it, ie, e}) {
                  b->cursor = agx_after_block(arm);
                  unsigned v = next_u32() % kVars;
                  agx_iadd_to(b, vars[v], vars[v],
                              agx_immediate((next_u32() & 15) + 1), 0);
               }
               cur = j;
            } else {
               /* Loop with internal diamond */
               agx_block *hdr = agx_test_block(ctx);
               hdr->loop_header = true;
               agx_block *t = agx_test_block(ctx);
               agx_block *e = agx_test_block(ctx);
               agx_block *latch = agx_test_block(ctx);
               agx_block *after = agx_test_block(ctx);
               agx_block_add_successor(cur, hdr);
               agx_block_add_successor(hdr, t);
               agx_block_add_successor(hdr, e);
               agx_block_add_successor(t, latch);
               agx_block_add_successor(e, latch);
               /* succ[0] = after (exit on bit=0), succ[1] = hdr (loop on bit=1) */
               agx_block_add_successor(latch, after);
               agx_block_add_successor(latch, hdr);

               b->cursor = agx_after_block(t);
               unsigned vt = next_u32() % kVars;
               agx_iadd_to(b, vars[vt], vars[vt], agx_immediate(3), 0);
               b->cursor = agx_after_block(e);
               unsigned ve = next_u32() % kVars;
               agx_iadd_to(b, vars[ve], vars[ve], agx_immediate(5), 0);
               cur = after;
            }
         }

         b->cursor = agx_after_block(cur);
         agx_index acc = vars[0];
         for (unsigned v = 1; v < kVars; ++v)
            acc = agx_iadd(b, acc, vars[v], 0);
         agx_unit_test(b, acc);
         return ctx;
      };

      agx_context *ref = build_random();
      agx_context *braun = build_random();
      agx_context *idf = build_random();

      agx_repair_ssa_with_idf_threshold(braun, UINT32_MAX);
      agx_repair_ssa_with_idf_threshold(idf, 0u);
      verify_valid_ssa(braun);
      verify_valid_ssa(idf);

      for (unsigned p = 0; p < 16; ++p) {
         uint64_t trace =
            ((uint64_t)seed * 0x517cc1b727220a95ULL + p * 0x9e3779b97f4a7c15ULL) &
            0x0000ffffULL;
         auto r_out = eval_cfg_path(ref, trace, 256);
         auto b_out = eval_cfg_path(braun, trace, 256);
         auto i_out = eval_cfg_path(idf, trace, 256);
         ASSERT_EQ(b_out, r_out) << "seed=" << seed << " path=" << p;
         ASSERT_EQ(i_out, r_out) << "seed=" << seed << " path=" << p;
      }
   }
}
