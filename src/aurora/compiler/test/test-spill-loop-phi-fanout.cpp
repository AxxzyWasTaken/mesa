/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "agx_test_spill.h"

namespace {

unsigned
count_fills(agx_block *blk)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         n++;
   }
   return n;
}

unsigned
count_stores(agx_block *blk)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
         n++;
   }
   return n;
}

/* Build a loop with a conditionally updated loop-carried PHI web (`p_hdr` ->
 * `p_merge` -> `p_hdr`) that is read only after loop exit, alongside an active
 * in-loop pressure spike. Under a tight budget `k`, exact PHI-demand `loop_used`
 * keeps the dead-in-loop PHI web in memory with zero fills on the unchanged
 * `skip` arm and zero backedge reloads in `latch`. Under a generous budget `k`,
 * the loop leaves live-through room and keeps the PHI web in registers with
 * zero spills.
 */
void
run_dead_in_loop_phi_web(unsigned k, bool expect_spilled)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *update = agx_test_block(b->shader);
   agx_block *skip = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);

   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, update);
   agx_block_add_successor(header, skip);
   agx_block_add_successor(update, merge);
   agx_block_add_successor(skip, merge);
   agx_block_add_successor(merge, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(latch, exit);
   header->loop_header = true;

   auto leaf = [&](unsigned i) {
      return agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
   };

   b->cursor = agx_after_block(entry);
   agx_index init = leaf(0);
   agx_index hot = leaf(1);

   b->cursor = agx_after_block(header);
   agx_index p_hdr = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *hdr_phi = agx_phi_to(b, p_hdr, 2);
   agx_unit_test(b, hot);

   /* Active in-loop values consume 12 halves simultaneously. */
   agx_index body[6];
   for (unsigned i = 0; i < ARRAY_SIZE(body); ++i)
      body[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(body); ++i)
      agx_unit_test(b, body[i]);

   b->cursor = agx_after_block(update);
   agx_index updated = leaf(20);

   b->cursor = agx_after_block(merge);
   agx_index p_merge = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *merge_phi = agx_phi_to(b, p_merge, 2);
   merge_phi->src[0] = updated;
   merge_phi->src[1] = p_hdr;

   hdr_phi->src[0] = init;
   hdr_phi->src[1] = p_merge;

   b->cursor = agx_after_block(latch);
   agx_unit_test(b, hot);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, p_merge);
   agx_unit_test(b, hot);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, k);

   EXPECT_FALSE(b->shader->ra_failed);
   agx_validate(b->shader, "dead-in-loop phi web");
   agx_compute_liveness(b->shader);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             k + agx_reserved_registers(b->shader));

   if (expect_spilled) {
      EXPECT_TRUE(hdr_phi->dest[0].memory);
      EXPECT_TRUE(merge_phi->dest[0].memory);
      EXPECT_EQ(count_fills(skip), 0u);
      EXPECT_EQ(count_fills(latch), 0u);
      EXPECT_EQ(count_stores(skip), 0u);
   } else {
      EXPECT_FALSE(hdr_phi->dest[0].memory);
      EXPECT_FALSE(merge_phi->dest[0].memory);
      EXPECT_EQ(count_fills(skip), 0u);
      EXPECT_EQ(count_fills(latch), 0u);
      EXPECT_EQ(count_stores(entry), 0u);
      EXPECT_EQ(count_stores(update), 0u);
   }

   ralloc_free(mem);
}

TEST(SpillLoopPhiFanout, DeadInLoopPhiWebStaysSpilledUnderPressure)
{
   run_dead_in_loop_phi_web(14, true);
}

TEST(SpillLoopPhiFanout, DeadInLoopPhiWebStaysInRegsWhenLoopFits)
{
   run_dead_in_loop_phi_web(32, false);
}

/* An evicted loop-header PHI with zero in-loop GPR hits is pruned from
 * W_entry(header), freeing header room for a loop-invariant value read across
 * the loop body.
 */
TEST(SpillLoopPhiFanout, EvictedHeaderPhiPrunedToFreeHeaderRoom)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *spike = agx_test_block(b->shader);
   agx_block *use_blk = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);

   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, spike);
   agx_block_add_successor(spike, use_blk);
   agx_block_add_successor(use_blk, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(latch, exit);
   header->loop_header = true;

   auto leaf = [&](unsigned i) {
      return agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
   };

   b->cursor = agx_after_block(entry);
   agx_index init = leaf(0);
   agx_index hot = leaf(1);

   b->cursor = agx_after_block(header);
   agx_index p_hdr = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *hdr_phi = agx_phi_to(b, p_hdr, 2);

   /* Pressure spike (3 * 2 = 6 halves) inside `spike` leaves room for only 1
    * carried 32-bit value under k = 8. `hot` is consumed immediately after
    * `t[0..2]` while `p_hdr` is not read until `use_blk`, so `p_hdr` is
    * evicted in `spike` before delivering any GPR hit and pruned from
    * W_entry(header). */
   b->cursor = agx_after_block(spike);
   agx_index t[3];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);
   agx_unit_test(b, hot);

   b->cursor = agx_after_block(use_blk);
   agx_unit_test(b, hot);
   agx_index next_p = agx_fadd(b, p_hdr, leaf(20));

   b->cursor = agx_after_block(latch);
   agx_unit_test(b, hot);

   hdr_phi->src[0] = init;
   hdr_phi->src[1] = next_p;

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, next_p);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 8);

   EXPECT_FALSE(b->shader->ra_failed);
   agx_validate(b->shader, "evicted header phi pruning");
   agx_compute_liveness(b->shader);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             8u + agx_reserved_registers(b->shader));
   EXPECT_TRUE(hdr_phi->dest[0].memory);
   EXPECT_EQ(count_stores(spike), 0u);
   EXPECT_EQ(count_fills(spike), 0u);
   EXPECT_EQ(count_fills(latch), 0u);

   ralloc_free(mem);
}

/* Under register pressure, a value read across many distinct downstream blocks
 * (high use-block fanout) is kept resident ahead of a single-use value whose
 * single read is only slightly closer.
 */
TEST(SpillLoopPhiFanout, HighFanoutValueKeptOverSingleUse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *mid = agx_test_block(b->shader);
   agx_block *fan[6];
   for (unsigned i = 0; i < ARRAY_SIZE(fan); ++i)
      fan[i] = agx_test_block(b->shader);
   agx_block *tail = agx_test_block(b->shader);

   agx_block_add_successor(entry, mid);
   agx_block_add_successor(mid, fan[0]);
   for (unsigned i = 0; i + 1 < ARRAY_SIZE(fan); ++i)
      agx_block_add_successor(fan[i], fan[i + 1]);
   agx_block_add_successor(fan[ARRAY_SIZE(fan) - 1], tail);

   auto leaf = [&](unsigned i) {
      return agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
   };

   /* Define `hot` (fanout 6 across fan[0..5]) and `cold` (fanout 1 in `mid`),
    * plus 4 short-lived values to force exactly one eviction under k = 10. */
   b->cursor = agx_after_block(entry);
   agx_index hot = leaf(0);
   agx_index cold = leaf(1);
   agx_index s[4];
   for (unsigned i = 0; i < ARRAY_SIZE(s); ++i)
      s[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(s); ++i)
      agx_unit_test(b, s[i]);

   /* `cold` is read slightly sooner than `hot`, but `hot` has 6 distinct
    * downstream use blocks, so fanout scaling keeps `hot` resident and evicts
    * `cold` instead. */
   b->cursor = agx_after_block(mid);
   agx_unit_test(b, leaf(20));
   agx_unit_test(b, cold);

   for (unsigned i = 0; i < ARRAY_SIZE(fan); ++i) {
      b->cursor = agx_after_block(fan[i]);
      agx_unit_test(b, hot);
   }

   b->cursor = agx_after_block(tail);
   agx_unit_test(b, leaf(30));

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 10);

   EXPECT_FALSE(b->shader->ra_failed);
   agx_validate(b->shader, "high fanout retention");
   agx_compute_liveness(b->shader);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             10u + agx_reserved_registers(b->shader));

   /* `hot` stays resident across all 6 fanout blocks with zero reloads. */
   for (unsigned i = 0; i < ARRAY_SIZE(fan); ++i)
      EXPECT_EQ(count_fills(fan[i]), 0u);
   EXPECT_EQ(count_stores(entry), 1u);
   EXPECT_EQ(count_fills(mid), 1u);

   ralloc_free(mem);
}

} // namespace
