/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <random>
#include <vector>
#include <gtest/gtest.h>

/* Large CFGs (blocks x SSA words past the dense slab cap) take the per-value
 * path of agx_compute_liveness(). Check it against a plain round-robin solve
 * of the same equations on a random CFG with loops and phis: live_in,
 * live_out and every source's kill flag. Then move the extra uses and solve
 * again, which rebuilds every live set from the nodes of the old one. */
TEST(Liveness, LargeCfgMatchesReference)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   std::mt19937 rng(1234);

   const unsigned nr_blocks = 1100;
   std::vector<agx_block *> blocks = {agx_start_block(ctx)};
   for (unsigned i = 1; i < nr_blocks; ++i)
      blocks.push_back(agx_test_block(ctx));

   for (unsigned i = 0; i + 1 < nr_blocks; ++i) {
      agx_block_add_successor(blocks[i], blocks[i + 1]);
      if (rng() % 4 == 0) {
         unsigned j = rng() % nr_blocks;
         if (j != i + 1)
            agx_block_add_successor(blocks[i], blocks[j]);
      }
   }

   /* Spread the values over the whole SSA space (>1M block x word slab). */
   std::vector<agx_index> vals;
   for (unsigned i = 0; i < 400; ++i) {
      b->cursor = agx_after_block(blocks[0]);
      vals.push_back(agx_mov_imm(b, 32, i));
      for (unsigned k = 0; k < 80; ++k)
         agx_temp(ctx, AGX_SIZE_32);
   }
   auto pick = [&]() { return vals[rng() % vals.size()]; };

   for (unsigned i = 1; i < nr_blocks; ++i) {
      agx_block *blk = blocks[i];
      unsigned nr_preds = util_dynarray_num_elements(&blk->predecessors,
                                                     agx_block *);
      b->cursor = agx_after_block(blk);
      if (nr_preds >= 2 && rng() % 2) {
         agx_index dst = agx_temp(ctx, AGX_SIZE_32);
         agx_instr *phi = agx_phi_to(b, dst, nr_preds);
         for (unsigned p = 0; p < nr_preds; ++p)
            phi->src[p] = pick();
         vals.push_back(dst);
      }
      for (unsigned k = rng() % 4; k > 0; --k)
         vals.push_back(agx_iadd(b, pick(), pick(), 0));
      if (rng() % 3 == 0)
         agx_unit_test(b, pick());
   }
   ASSERT_GT((uint64_t)ctx->num_blocks * BITSET_WORDS(ctx->alloc), 1048576u);

   auto check = [&]() {
      /* Reference: iterate every block until nothing changes. */
      const unsigned n = ctx->alloc;
      std::vector<std::vector<bool>> in(nr_blocks, std::vector<bool>(n)),
         out(nr_blocks, std::vector<bool>(n));
      auto walk = [&](agx_block *blk, std::vector<bool> live, bool mark) {
         agx_foreach_instr_in_block_rev(blk, I) {
            if (I->op == AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(I, d)
               live[I->dest[d].value] = false;
            agx_foreach_ssa_src(I, s) {
               if (mark)
                  EXPECT_EQ(I->src[s].kill, !live[I->src[s].value]);
               live[I->src[s].value] = true;
            }
         }
         return live;
   };
   for (bool progress = true; progress;) {
      progress = false;
      for (agx_block *blk : blocks) {
         std::vector<bool> o(n);
         agx_foreach_successor(blk, succ) {
            std::vector<bool> prop = in[succ->index];
            agx_foreach_phi_in_block(succ, phi)
               prop[phi->dest[0].value] = false;
            unsigned p = agx_predecessor_index(succ, blk);
            agx_foreach_phi_in_block(succ, phi)
               prop[phi->src[p].value] = true;
            for (unsigned v = 0; v < n; ++v)
               o[v] = o[v] || prop[v];
         }
         std::vector<bool> i = walk(blk, o, false);
         if (o != out[blk->index] || i != in[blk->index]) {
            out[blk->index] = o;
            in[blk->index] = i;
            progress = true;
         }
      }
   }

   for (agx_block *blk : blocks) {
      std::vector<bool> got_in(n), got_out(n);
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_in, v)
         got_in[v] = true;
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v)
         got_out[v] = true;
      EXPECT_EQ(got_in, in[blk->index]) << "live_in of block " << blk->index;
      EXPECT_EQ(got_out, out[blk->index]) << "live_out of block " << blk->index;
      walk(blk, out[blk->index], true);
      agx_foreach_phi_in_block(blk, phi) {
         agx_foreach_src(phi, s)
            EXPECT_FALSE(phi->src[s].kill);
      }
   }
   };

   agx_compute_liveness(ctx);
   check();

   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op == AGX_OPCODE_UNIT_TEST)
         agx_remove_instruction(I);
   }
   for (unsigned i = 1; i < nr_blocks; ++i) {
      if (rng() % 3 == 0) {
         b->cursor = agx_after_block(blocks[i]);
         agx_unit_test(b, pick());
      }
   }
   agx_compute_liveness(ctx);
   check();

   ralloc_free(mem);
}
