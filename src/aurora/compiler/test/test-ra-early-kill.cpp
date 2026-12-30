/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx3_matrix_core.h"
#include "agx_test.h"

/* try_kill_early_sources() checks whether the free tail [region_end, dest_end)
 * after a killed source region is unoccupied so the destination can reuse the
 * source's aligned slot in place. BITSET_TEST_RANGE() is inclusive of its end
 * bit, so passing dest_end erroneously tested the register immediately after
 * the destination (and read one bit past the 256-bit GPR bitset when
 * dest_end == AGX_NUM_REGS).
 */
TEST(RAEarlyKill, DoesNotTestBitAtDestEnd)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Killed 2x32-bit coordinates in r0..r1 (halves 0..3), r2..r3 (4..7) free,
    * live 32-bit guard at r4 (halves 8..9 == dest_end).
    */
   agx_index phys_coords = agx_register(0, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index guard = agx_preload(b, agx_register(8, AGX_SIZE_32));

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   agx_unit_test(b, guard);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 0u);
      }
   }
   EXPECT_EQ(samples, 1u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, DestEndingAtRegFileBoundDoesNotReadOOB)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill r2..r123 (halves 4..247) with live values, leaving only a 4-half gap
    * at r0..r1 (too small for the 8-half destination), place killed 2x32-bit
    * coordinates at r124..r125 (halves 248..251), leave r126..r127 (252..255)
    * free, and sample into a 4x32-bit destination spanning halves [248, 256).
    * Total demand is 244 + 4 + 8 = 256 (no spilling), and dest_end ==
    * AGX_NUM_REGS (256) sits right at the end of used_regs_gpr.
    */
   agx_index live[122];
   for (unsigned i = 0; i < 122; ++i)
      live[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));

   agx_index phys_coords = agx_register(248, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   for (unsigned i = 0; i < 122; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   unsigned moves = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 248u);
      } else if (I->op == AGX_OPCODE_MOV) {
         ++moves;
      }
   }
   EXPECT_EQ(samples, 1u);
   EXPECT_EQ(moves, 0u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionSkipsPendingAsyncResult)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill halves 4..127 (r2..r63) with live non-async 32-bit values and leave
    * only r1 (halves 2..3) free in the AGX3B 128-half low texture bank (r0 is
    * reserved). First sample lands in r1; the second independent sample must
    * evict a non-async value rather than copying r1 (which would stall the
    * scoreboard waiting for the first sample before issuing the second).
    */
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index live[60];
   for (unsigned i = 0; i < 60; ++i)
      live[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));

   agx_index s1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s1, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index s2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s2, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index sum = agx_fadd(b, s1, s2);
   agx_unit_test(b, sum);
   for (unsigned i = 0; i < 60; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned s1_reg = ~0u;
   unsigned s2_reg = ~0u;
   bool stalled_on_s1 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (s1_reg == ~0u)
            s1_reg = I->dest[0].value;
         else
            s2_reg = I->dest[0].value;
      } else if (s1_reg != ~0u && s2_reg == ~0u && I->op == AGX_OPCODE_MOV) {
         if (I->src[0].type == AGX_INDEX_REGISTER && I->src[0].value == s1_reg)
            stalled_on_s1 = true;
      }
   }
   ASSERT_NE(s1_reg, ~0u);
   ASSERT_NE(s2_reg, ~0u);
   EXPECT_LT(s1_reg, 128u);
   EXPECT_LT(s2_reg, 128u);
   EXPECT_NE(s1_reg, s2_reg);
   EXPECT_FALSE(stalled_on_s1);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionFallsBackWhenAllPending)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Issue 64 independent scalar samples so the entire 128-half low bank is
    * filled with pending async results, forcing fallback eviction of a pending
    * value without failing allocation.
    */
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index samples[64];
   for (unsigned i = 0; i < 64; ++i) {
      samples[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, samples[i], coords, agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   for (unsigned i = 0; i < 64; ++i)
      agx_unit_test(b, samples[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Agx2LoopRmwPhiCoalescesBackEdgeWithoutCopy)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, latch);
   agx_block_add_successor(hdr, exit);
   agx_block_add_successor(latch, hdr);

   /* Pre-header init value stays live past the loop so phi_web cannot alias
    * the loop-header phi with init; rmw_phi must still keep the RMW chain
    * (acc -> t1 -> t2) in the loop-header phi register so back-edge parallel
    * copy lowering emits zero permutation moves in latch. */
   b->cursor = agx_after_block(pre);
   agx_index init = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(hdr);
   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_acc = agx_phi_to(b, acc, 2);
   agx_index idx = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_idx = agx_phi_to(b, idx, 2);
   agx_while_icmp(b, idx, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index tmp0 = agx_fadd(b, step, limit);
   agx_index t1 = agx_fadd(b, acc, tmp0);
   agx_index t2 = agx_fmul(b, t1, step);
   agx_index next_idx = agx_iadd(b, idx, agx_immediate(1), 0);

   phi_acc->src[0] = init;
   phi_acc->src[1] = t2;
   phi_idx->src[0] = agx_zero();
   phi_idx->src[1] = next_idx;

   b->cursor = agx_after_block(exit);
   agx_index out = agx_fadd(b, acc, init);
   agx_unit_test(b, out);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   /* Back-edge parallel copy lowering must emit 0 register-to-register copies
    * in latch because t2 and next_idx coalesced into their loop-header phi
    * registers. */
   unsigned loop_copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         loop_copies++;
   }
   EXPECT_EQ(loop_copies, 0u);
   ralloc_free(mem);
}

/* Allocate a loop with two loop-carried values and return the number of
 * register copies left on its back edge:
 *
 *    header:  acc = phi(init, next), h = phi(seed, next_h)
 *    body:    t = acc * step       <- last use of acc, its register is free
 *             leave the loop depending on h and limit
 *    latch:   next = t + limit     <- t is still live
 *             next_h = h + t
 *
 * t is the first value allocated after acc dies, and acc's register is then
 * the lowest free one. If t takes it, next cannot be allocated to the phi's
 * register and is copied there on every iteration. Two dead pre-header values
 * leave free registers below the high-water mark that t can take instead.
 *
 * With phi_only_header, the body is a block of its own and the header holds
 * nothing but the phis. Otherwise the body is the rest of the header.
 */
static unsigned
agx2_loop_phi_target_back_edge_copies(bool phi_only_header)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *body = phi_only_header ? agx_test_block(b->shader) : hdr;
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   if (phi_only_header)
      agx_block_add_successor(hdr, body);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(body, exit);
   agx_block_add_successor(latch, hdr);

   b->cursor = agx_after_block(pre);
   agx_index init = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index seed = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index dead0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index dead1 = agx_preload(b, agx_register(10, AGX_SIZE_32));
   agx_unit_test(b, dead0);
   agx_unit_test(b, dead1);

   b->cursor = agx_after_block(hdr);
   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_acc = agx_phi_to(b, acc, 2);
   agx_index h = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_h = agx_phi_to(b, h, 2);

   b->cursor = agx_after_block(body);
   agx_index t = agx_fmul(b, acc, step);
   agx_while_icmp(b, h, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index next = agx_fadd(b, t, limit);
   agx_index next_h = agx_fadd(b, h, t);

   phi_acc->src[0] = init;
   phi_acc->src[1] = next;
   phi_h->src[0] = seed;
   phi_h->src[1] = next_h;

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, h);
   agx_stop(b);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);

   unsigned copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         copies++;
   }
   ralloc_free(mem);
   return copies;
}

/* The header's phi registers must be protected for the rest of the header. */
TEST(RAEarlyKill, Agx2LoopHeaderPhiTargetProtectedInHeader)
{
   EXPECT_EQ(agx2_loop_phi_target_back_edge_copies(false), 0u);
}

/* A header holding only phis must still protect them in the loop's blocks. */
TEST(RAEarlyKill, Agx2PhiOnlyLoopHeaderPhiTargetProtectedInLoop)
{
   EXPECT_EQ(agx2_loop_phi_target_back_edge_copies(true), 0u);
}

/* Two loop-carried values that are each read twice in the loop. The second
 * read is the last one, and its result is the only input of the value's next
 * iteration:
 *
 *    header:  p1 = phi(init1, s1), p2 = phi(init2, s2)
 *             c = p1 + p2, leave the loop depending on c and limit
 *    latch:   t1 = p1 * step, t2 = p2 * step
 *             s1 = t1 + limit, s2 = t2 + limit
 *
 * Only one register outside the phi targets is free in the latch. If target
 * protection moves t1 there, t2 finds no free register but p1's, and s1 is
 * then copied on every iteration. t1 and t2 belong in the registers of the
 * phis they return to.
 */
TEST(RAEarlyKill, Agx2LoopPhiWithTwoUsesKeepsChainInPhiRegister)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, latch);
   agx_block_add_successor(hdr, exit);
   agx_block_add_successor(latch, hdr);

   b->cursor = agx_after_block(pre);
   agx_index init1 = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index init2 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index dead = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_unit_test(b, dead);

   b->cursor = agx_after_block(hdr);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi1 = agx_phi_to(b, p1, 2);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi2 = agx_phi_to(b, p2, 2);
   agx_index c = agx_fadd(b, p1, p2);
   agx_while_icmp(b, c, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index t1 = agx_fmul(b, p1, step);
   agx_index t2 = agx_fmul(b, p2, step);
   agx_index s1 = agx_fadd(b, t1, limit);
   agx_index s2 = agx_fadd(b, t2, limit);

   phi1->src[0] = init1;
   phi1->src[1] = s1;
   phi2->src[0] = init2;
   phi2->src[1] = s2;

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, limit);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         copies++;
   }
   EXPECT_EQ(copies, 0u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Matmad16VectorSplitCoalescesWithoutMoves)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 128;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   /* Reserve an odd 4-half slot (r0..r1) so naive vec4 allocation would place
    * V0 at r2..r3 (half 4, NOT 8-half aligned) and separate V0/V1 across an
    * intervening live value, forcing 4 mov1 copies at the 8-half collect.
    */
   agx_index live_prefix = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_index phys_prefix = agx_register(0, AGX_SIZE_16);
   phys_prefix.channels_m1 = 3;
   agx_preload_to(b, live_prefix, phys_prefix);

   agx_index addr = agx_preload(b, agx_register(4, AGX_SIZE_16));

   agx_index a_lo = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_local_load_to(b, a_lo, agx_immediate(0), addr, AGX_FORMAT_I16, 0xf);
   /* Intervening live vec4 between a_lo and a_hi: without vector-split
    * matrix_group placement, this grabs the slot immediately after a_lo. */
   agx_index mid = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_local_load_to(b, mid, agx_immediate(32), addr, AGX_FORMAT_I16, 0xf);
   agx_index a_hi = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_local_load_to(b, a_hi, agx_immediate(16), addr, AGX_FORMAT_I16, 0xf);

   agx_index b_lo = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_local_load_to(b, b_lo, agx_immediate(48), addr, AGX_FORMAT_I16, 0xf);
   agx_index b_hi = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
   agx_local_load_to(b, b_hi, agx_immediate(64), addr, AGX_FORMAT_I16, 0xf);

   auto split4 = [&](agx_index vec, agx_index out[4]) {
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         out[i] = agx_temp(b->shader, AGX_SIZE_16);
         sp->dest[i] = out[i];
      }
   };

   agx_index as0[4], as1[4], bs0[4], bs1[4];
   split4(a_lo, as0);
   split4(a_hi, as1);
   split4(b_lo, bs0);
   split4(b_hi, bs1);

   agx_index mat_a = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
   agx_instr *ca = agx_collect_to(b, mat_a, 8);
   agx_index mat_b = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
   agx_instr *cb = agx_collect_to(b, mat_b, 8);
   for (unsigned i = 0; i < 4; ++i) {
      ca->src[i] = as0[i];
      ca->src[i + 4] = as1[i];
      cb->src[i] = bs0[i];
      cb->src[i + 4] = bs1[i];
   }

   agx_index acc = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, acc, mat_a, mat_b, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
   agx_unit_test(b, acc);
   agx_unit_test(b, mid);
   agx_unit_test(b, live_prefix);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned movs = 0;
   unsigned mm_a = ~0u, mm_b = ~0u;
   unsigned ld_regs[5] = {};
   unsigned ld_idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV)
         movs++;
      else if (I->op == AGX_OPCODE_LOCAL_LOAD && ld_idx < 5)
         ld_regs[ld_idx++] = I->dest[0].value;
      else if (I->op == AGX_OPCODE_MATMAD16_AGX3) {
         mm_a = I->src[0].value;
         mm_b = I->src[1].value;
      }
   }

   EXPECT_EQ(movs, 0u);
   EXPECT_EQ(ld_regs[0] % 8u, 0u);
   EXPECT_EQ(ld_regs[2], ld_regs[0] + 4u);
   EXPECT_EQ(ld_regs[3] % 8u, 0u);
   EXPECT_EQ(ld_regs[4], ld_regs[3] + 4u);
   EXPECT_EQ(mm_a, ld_regs[0]);
   EXPECT_EQ(mm_b, ld_regs[3]);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Matmad16CooldownAvoidsImmediateWarReuse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 128;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index addr = agx_preload(b, agx_register(0, AGX_SIZE_16));

   auto load_operand = [&](unsigned off0, unsigned off1) -> agx_index {
      agx_index v0 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_index v1 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_local_load_to(b, v0, agx_immediate(off0), addr, AGX_FORMAT_I16, 0xf);
      agx_local_load_to(b, v1, agx_immediate(off1), addr, AGX_FORMAT_I16, 0xf);
      agx_instr *s0 = agx_split(b, 4, v0);
      agx_instr *s1 = agx_split(b, 4, v1);
      agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
      agx_instr *col = agx_collect_to(b, mat, 8);
      for (unsigned i = 0; i < 4; ++i) {
         s0->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         s1->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         col->src[i] = s0->dest[i];
         col->src[i + 4] = s1->dest[i];
      }
      return mat;
   };

   /* First matmad16 kills a0; the immediately following local_load pair for a1
    * must pick a distinct 8-half slot so it does not stall on the in-flight
    * matmad16 read of a0. */
   agx_index a0 = load_operand(0, 16);
   agx_index b0 = load_operand(32, 48);
   agx_index acc0 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, acc0, a0, b0, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

   agx_index a1 = load_operand(64, 80);
   agx_index acc1 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, acc1, a1, b0, acc0, AGX3_MATRIX_INPUT_F16);
   agx_unit_test(b, acc1);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned movs = 0;
   unsigned mm_a[2] = {~0u, ~0u};
   unsigned mm_idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV)
         movs++;
      else if (I->op == AGX_OPCODE_MATMAD16_AGX3 && mm_idx < 2)
         mm_a[mm_idx++] = I->src[0].value;
   }

   EXPECT_EQ(movs, 0u);
   ASSERT_EQ(mm_idx, 2u);
   EXPECT_NE(mm_a[0], mm_a[1]);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Matmad16SharedOperandDoesNotPoisonCooldown)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 128;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index addr = agx_preload(b, agx_register(0, AGX_SIZE_16));

   auto load_hi_lo = [&](unsigned off_hi, unsigned off_lo) -> agx_index {
      agx_index v_hi = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_index v_lo = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_local_load_to(b, v_hi, agx_immediate(off_hi), addr, AGX_FORMAT_I16,
                        0xf);
      agx_instr *s_hi = agx_split(b, 4, v_hi);
      agx_local_load_to(b, v_lo, agx_immediate(off_lo), addr, AGX_FORMAT_I16,
                        0xf);
      agx_instr *s_lo = agx_split(b, 4, v_lo);
      agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
      agx_instr *col = agx_collect_to(b, mat, 8);
      for (unsigned i = 0; i < 4; ++i) {
         s_lo->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         s_hi->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         col->src[i] = s_lo->dest[i];
         col->src[i + 4] = s_hi->dest[i];
      }
      return mat;
   };

   /* 2x2 tile where a0, b0, b1 are each shared by two matmad16 instructions:
    * revisiting a shared collect must not create a duplicate scalar
    * matrix_group that poisons matrix_reserved and forces a1 onto a0's
    * just-read registers. */
   agx_index b0 = load_hi_lo(16, 0);
   agx_index a0 = load_hi_lo(48, 32);
   agx_index b1 = load_hi_lo(80, 64);

   agx_index acc0 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_index acc1 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, acc0, a0, b0, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
   agx_matmad16_agx3_to(b, acc1, a0, b1, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

   agx_index a1 = load_hi_lo(112, 96);
   agx_index acc2 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_index acc3 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, acc2, a1, b0, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
   agx_matmad16_agx3_to(b, acc3, a1, b1, agx_null(),
                        AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
   agx_unit_test(b, acc0);
   agx_unit_test(b, acc1);
   agx_unit_test(b, acc2);
   agx_unit_test(b, acc3);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned movs = 0;
   unsigned mm_a[4] = {~0u, ~0u, ~0u, ~0u};
   unsigned mm_b[4] = {~0u, ~0u, ~0u, ~0u};
   unsigned mm_idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV)
         movs++;
      else if (I->op == AGX_OPCODE_MATMAD16_AGX3 && mm_idx < 4) {
         mm_a[mm_idx] = I->src[0].value;
         mm_b[mm_idx] = I->src[1].value;
         mm_idx++;
      }
   }

   EXPECT_EQ(movs, 0u);
   ASSERT_EQ(mm_idx, 4u);
   EXPECT_EQ(mm_a[0], mm_a[1]);
   EXPECT_EQ(mm_a[2], mm_a[3]);
   EXPECT_NE(mm_a[0], mm_a[2]);
   /* No gaps wasted by phantom scalar matrix_groups between b0, a0, b1. */
   EXPECT_LE(b->shader->max_reg + 1u, 104u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, FallbackLoopPreheaderPreservesMatrixAccumulatorWebs)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 128;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *fast_pre = agx_test_block(b->shader);
   agx_block *fast_loop = agx_test_block(b->shader);
   agx_block *fast_latch = agx_test_block(b->shader);
   agx_block *fast_exit = agx_test_block(b->shader);
   agx_block *else_pre = agx_test_block(b->shader);
   agx_block *else_loop = agx_test_block(b->shader);
   agx_block *else_latch = agx_test_block(b->shader);
   agx_block *else_exit = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   fast_loop->loop_header = true;
   else_loop->loop_header = true;

   /* Fill r0..r7 with live-in values so the accumulator phi web starts at r8
    * (half 16) in the fast loop. */
   agx_index addr = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index cond = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index live[5];
   for (unsigned i = 0; i < 5; ++i)
      live[i] = agx_preload(b, agx_register(6 + 2 * i, AGX_SIZE_32));
   agx_begin_cf(b);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, false, else_pre);
   agx_block_add_successor(entry, fast_pre);
   agx_block_add_successor(entry, else_pre);

   auto load_mat = [&](agx_builder *lb, unsigned off0, unsigned off1) {
      agx_index v0 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_index v1 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_local_load_to(lb, v0, agx_immediate(off0), addr, AGX_FORMAT_I16, 0xf);
      agx_instr *s0 = agx_split(lb, 4, v0);
      agx_local_load_to(lb, v1, agx_immediate(off1), addr, AGX_FORMAT_I16, 0xf);
      agx_instr *s1 = agx_split(lb, 4, v1);
      agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
      agx_instr *col = agx_collect_to(lb, mat, 8);
      for (unsigned i = 0; i < 4; ++i) {
         s0->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         s1->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         col->src[i] = s0->dest[i];
         col->src[i + 4] = s1->dest[i];
      }
      return mat;
   };

   auto collect_n = [&](agx_builder *lb, agx_index dst, unsigned n,
                        agx_index *srcs) {
      agx_instr *col = agx_collect_to(lb, dst, n);
      for (unsigned i = 0; i < n; ++i)
         col->src[i] = srcs[i];
   };
   auto split_n = [&](agx_builder *lb, agx_index *dsts, agx_index src,
                      unsigned n) {
      agx_instr *sp = agx_split(lb, n, src);
      for (unsigned i = 0; i < n; ++i) {
         dsts[i] = agx_temp(b->shader, src.size);
         sp->dest[i] = dsts[i];
      }
   };

   /* Fast-path preheader -> loop. */
   agx_block_add_successor(fast_pre, fast_loop);
   agx_builder fb = agx_init_builder(b->shader, agx_after_block(fast_loop));
   agx_index f_phi[8], f_next[8];
   agx_instr *f_phi_i[8];
   for (unsigned i = 0; i < 8; ++i) {
      f_phi[i] = agx_temp(b->shader, AGX_SIZE_32);
      f_phi_i[i] = agx_phi_to(&fb, f_phi[i], 2);
      f_phi_i[i]->src[0] = agx_zero();
   }
   agx_index f_a = load_mat(&fb, 0, 16);
   agx_index f_b = load_mat(&fb, 32, 48);
   agx_index f_acc_in = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   collect_n(&fb, f_acc_in, 8, f_phi);
   agx_index f_acc_out = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(&fb, f_acc_out, f_a, f_b, f_acc_in,
                        AGX3_MATRIX_INPUT_F16);
   split_n(&fb, f_next, f_acc_out, 8);
   for (unsigned i = 0; i < 8; ++i)
      f_phi_i[i]->src[1] = f_next[i];
   agx_if_icmp(&fb, cond, agx_zero(), 1, AGX_ICOND_UEQ, false, fast_exit);
   agx_block_add_successor(fast_loop, fast_latch);
   agx_block_add_successor(fast_loop, fast_exit);
   agx_block_add_successor(fast_latch, fast_loop);
   agx_block_add_successor(fast_exit, merge);

   /* Fallback preheader: construct a 64-bit collected pointer via icmpsel
    * before entering else_loop. Without reserving else_loop's already-assigned
    * matrix accumulator phi web registers, pick_collect_affinity() places the
    * collected pointer at r8:r9 and shifts else_loop's accumulator away from
    * fast_loop's accumulator register. */
   agx_builder epb = agx_init_builder(b->shader, agx_after_block(else_pre));
   agx_else_fcmp(&epb, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, merge);
   agx_index ptr_lo = agx_icmpsel(&epb, cond, agx_immediate(8), agx_zero(),
                                  agx_uniform(0, AGX_SIZE_32), AGX_ICOND_ULT);
   agx_index ptr_hi = agx_icmpsel(&epb, cond, agx_immediate(8),
                                  agx_immediate(1), agx_uniform(2, AGX_SIZE_32),
                                  AGX_ICOND_ULT);
   agx_index ptr_parts[2] = {ptr_lo, ptr_hi};
   agx_index ptr64 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   collect_n(&epb, ptr64, 2, ptr_parts);
   agx_block_add_successor(else_pre, else_loop);

   agx_builder elb = agx_init_builder(b->shader, agx_after_block(else_loop));
   agx_index e_phi[8], e_next[8];
   agx_instr *e_phi_i[8];
   for (unsigned i = 0; i < 8; ++i) {
      e_phi[i] = agx_temp(b->shader, AGX_SIZE_32);
      e_phi_i[i] = agx_phi_to(&elb, e_phi[i], 2);
      e_phi_i[i]->src[0] = agx_zero();
   }
   agx_index loaded = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(&elb, loaded, ptr64, agx_zero(), AGX_FORMAT_I32, 1, 0,
                      false);
   agx_unit_test(&elb, loaded);
   agx_index e_a = load_mat(&elb, 0, 16);
   agx_index e_b = load_mat(&elb, 32, 48);
   agx_index e_acc_in = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   collect_n(&elb, e_acc_in, 8, e_phi);
   agx_index e_acc_out = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(&elb, e_acc_out, e_a, e_b, e_acc_in,
                        AGX3_MATRIX_INPUT_F16);
   split_n(&elb, e_next, e_acc_out, 8);
   for (unsigned i = 0; i < 8; ++i)
      e_phi_i[i]->src[1] = e_next[i];
   agx_if_icmp(&elb, cond, agx_zero(), 1, AGX_ICOND_UEQ, false, else_exit);
   agx_block_add_successor(else_loop, else_latch);
   agx_block_add_successor(else_loop, else_exit);
   agx_block_add_successor(else_latch, else_loop);
   agx_block_add_successor(else_exit, merge);

   agx_builder mb = agx_init_builder(b->shader, agx_after_block(merge));
   agx_index joined[8];
   for (unsigned i = 0; i < 8; ++i) {
      joined[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *p = agx_phi_to(&mb, joined[i], 2);
      p->src[0] = f_next[i];
      p->src[1] = e_next[i];
   }
   agx_pop_exec(&mb, 1);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(&mb, live[i]);
   for (unsigned i = 0; i < 8; ++i)
      agx_unit_test(&mb, joined[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned fast_acc = ~0u, else_acc = ~0u;
   agx_foreach_instr_in_block(fast_loop, I) {
      if (I->op == AGX_OPCODE_MATMAD16_AGX3)
         fast_acc = I->dest[0].value;
   }
   agx_foreach_instr_in_block(else_loop, I) {
      if (I->op == AGX_OPCODE_MATMAD16_AGX3)
         else_acc = I->dest[0].value;
   }
   ASSERT_NE(fast_acc, ~0u);
   ASSERT_NE(else_acc, ~0u);
   EXPECT_EQ(else_acc, fast_acc);
   ralloc_free(mem);
}

TEST(RAEarlyKill, FallbackMatmadLoopStaysWithinFastPathOccupancyTier)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 128;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);

   /* Fill r0..r15 (32 halves) so 4 matmad16 accumulators occupy r16..r47
    * (64 halves -> r47 = half 95) and 5 4-GPR matrix groups fit in r48..r67
    * (136 halves, 768 threads/CU). */
   agx_index addr = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index cond = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index keep[13];
   for (unsigned i = 0; i < 13; ++i)
      keep[i] = agx_preload(b, agx_register(6 + 2 * i, AGX_SIZE_32));
   agx_begin_cf(b);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, false, else_blk);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);

   auto load_mat = [&](agx_builder *lb, unsigned off0, unsigned off1,
                       agx_index a_reg) {
      agx_index v0 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_index v1 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_local_load_to(lb, v0, agx_immediate(off0), a_reg, AGX_FORMAT_I16, 0xf);
      agx_instr *s0 = agx_split(lb, 4, v0);
      agx_local_load_to(lb, v1, agx_immediate(off1), a_reg, AGX_FORMAT_I16, 0xf);
      agx_instr *s1 = agx_split(lb, 4, v1);
      agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
      agx_instr *col = agx_collect_to(lb, mat, 8);
      for (unsigned i = 0; i < 4; ++i) {
         s0->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         s1->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         col->src[i] = s0->dest[i];
         col->src[i + 4] = s1->dest[i];
      }
      return mat;
   };

   auto emit_tile = [&](agx_builder *lb, agx_index a_reg) {
      agx_index b0 = load_mat(lb, 0, 16, a_reg);
      agx_index a0 = load_mat(lb, 32, 48, a_reg);
      agx_index b1 = load_mat(lb, 64, 80, a_reg);
      agx_index acc0 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_index acc1 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(lb, acc0, a0, b0, agx_null(),
                           AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
      agx_matmad16_agx3_to(lb, acc1, a0, b1, agx_null(),
                           AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

      agx_index a1 = load_mat(lb, 96, 112, a_reg);
      agx_index acc2 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_index acc3 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(lb, acc2, a1, b0, agx_null(),
                           AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
      agx_matmad16_agx3_to(lb, acc3, a1, b1, agx_null(),
                           AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);

      agx_index b2 = load_mat(lb, 128, 144, a_reg);
      agx_index a2 = load_mat(lb, 160, 176, a_reg);
      agx_index acc0b = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(lb, acc0b, a2, b2, acc0, AGX3_MATRIX_INPUT_F16);
      agx_unit_test(lb, acc0b);
      agx_unit_test(lb, acc1);
      agx_unit_test(lb, acc2);
      agx_unit_test(lb, acc3);
   };

   agx_builder tb = agx_init_builder(b->shader, agx_after_block(then_blk));
   emit_tile(&tb, addr);
   agx_block_add_successor(then_blk, merge);

   /* Else arm adds one extra live scalar that sits in r48..r51, which would
    * push place_matrix_group() past 136 halves into 144 halves unless the
    * sibling else fallback stays within the fast-path occupancy tier. */
   agx_builder eb = agx_init_builder(b->shader, agx_after_block(else_blk));
   agx_else_fcmp(&eb, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, merge);
   agx_index extra_addr = agx_iadd(&eb, addr, agx_immediate(4), 0);
   emit_tile(&eb, extra_addr);
   agx_block_add_successor(else_blk, merge);

   agx_builder mb = agx_init_builder(b->shader, agx_after_block(merge));
   agx_pop_exec(&mb, 1);
   for (unsigned i = 0; i < 13; ++i)
      agx_unit_test(&mb, keep[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_LE(b->shader->max_reg + 1u, 136u);

   unsigned fast_a[5] = {};
   unsigned nfast = 0;
   agx_foreach_instr_in_block(then_blk, I) {
      if (I->op == AGX_OPCODE_MATMAD16_AGX3 && nfast < 5)
         fast_a[nfast++] = I->src[0].value;
   }
   ASSERT_EQ(nfast, 5u);
   /* Fast path still preserves full non-overlapping operand cooling. */
   EXPECT_NE(fast_a[0], fast_a[2]);
   EXPECT_NE(fast_a[2], fast_a[4]);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Matmad16TwoSlotCooldownFallbackAvoidsCurrentWAR)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 832;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   /* Occupy halves 0..79 with live-through preloads so the 128-half register
    * bound leaves room for acc (16h) and four 8-half slots (two A/B pairs).
    * Without falling back to matmad_cool_cur before dropping cooldown
    * altogether, the fourth matmad16 falls back to lowest-first and reuses
    * the third matmad16's just-read A/B slots immediately. */
   agx_index addr = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index pad[39];
   for (unsigned i = 0; i < ARRAY_SIZE(pad); ++i)
      pad[i] = agx_preload(b, agx_register(2u + i * 2u, AGX_SIZE_32));

   auto load_operand = [&](unsigned off0, unsigned off1) -> agx_index {
      agx_index v0 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_index v1 = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_local_load_to(b, v0, agx_immediate(off0), addr, AGX_FORMAT_I16, 0xf);
      agx_local_load_to(b, v1, agx_immediate(off1), addr, AGX_FORMAT_I16, 0xf);
      agx_instr *s0 = agx_split(b, 4, v0);
      agx_instr *s1 = agx_split(b, 4, v1);
      agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
      agx_instr *col = agx_collect_to(b, mat, 8);
      for (unsigned i = 0; i < 4; ++i) {
         s0->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         s1->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
         col->src[i] = s0->dest[i];
         col->src[i + 4] = s1->dest[i];
      }
      return mat;
   };

   agx_index acc = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   for (unsigned step = 0; step < 4; ++step) {
      agx_index a = load_operand(step * 64u, step * 64u + 16u);
      agx_index bb = load_operand(step * 64u + 32u, step * 64u + 48u);
      agx_index next_acc = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      if (step == 0) {
         agx_matmad16_agx3_to(b, next_acc, a, bb, agx_null(),
                              AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
      } else {
         agx_matmad16_agx3_to(b, next_acc, a, bb, acc, AGX3_MATRIX_INPUT_F16);
      }
      acc = next_acc;
   }

   agx_unit_test(b, acc);
   for (unsigned i = 0; i < ARRAY_SIZE(pad); ++i)
      agx_unit_test(b, pad[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned movs = 0;
   unsigned mm_a[4] = {~0u, ~0u, ~0u, ~0u};
   unsigned mm_b[4] = {~0u, ~0u, ~0u, ~0u};
   unsigned mm_idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV)
         movs++;
      else if (I->op == AGX_OPCODE_MATMAD16_AGX3 && mm_idx < 4) {
         mm_a[mm_idx] = I->src[0].value;
         mm_b[mm_idx] = I->src[1].value;
         mm_idx++;
      }
   }

   EXPECT_EQ(movs, 0u);
   ASSERT_EQ(mm_idx, 4u);
   EXPECT_LE(b->shader->max_reg + 1u, 128u);
   for (unsigned i = 1; i < 4; ++i) {
      EXPECT_NE(mm_a[i], mm_a[i - 1]) << "back-to-back A WAR at matmad " << i;
      EXPECT_NE(mm_a[i], mm_b[i - 1]) << "back-to-back A/B WAR at matmad " << i;
      EXPECT_NE(mm_b[i], mm_a[i - 1]) << "back-to-back B/A WAR at matmad " << i;
      EXPECT_NE(mm_b[i], mm_b[i - 1]) << "back-to-back B WAR at matmad " << i;
   }
   ralloc_free(mem);
}
