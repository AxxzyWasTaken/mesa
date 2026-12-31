/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "util/lut.h"
#include "util/u_dynarray.h"
#include "agx3_pack.h"
extern "C" {
#include "agx3_transcode.h"
}
#include "agx_test.h"

/* Register cache hints (agx_opt_register_cache). On AGX3 a last-use hint
 * releases the register for the whole SIMD-group, so a register that any
 * thread reads again never gets one. */

namespace {

struct Shader {
   void *mem;
   agx_builder *b;
   agx_shader_key key;

   Shader(enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3B)
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key = {};
      key.dev.encoding = encoding;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
   }

   ~Shader() { ralloc_free(mem); }
};

agx_index
reg(unsigned r)
{
   return agx_register(r, AGX_SIZE_32);
}

/* The first source of the first instruction in `block` that reads `r`. */
agx_index *
read_of(agx_block *block, unsigned r)
{
   agx_foreach_instr_in_block(block, I) {
      agx_foreach_reg_src(I, s) {
         if (I->src[s].value == r)
            return &I->src[s];
      }
   }
   return NULL;
}

} // namespace

/* A uniform loop whose `if (c) break;` agx_opt_break_if fused into the block
 * after the if: the edge to the exit stays on the emptied then block. The
 * break's compare source is read again after the loop, so it is not a last
 * use, in a uniform loop and in a divergent one. */
TEST(RegisterCache, FusedBreakKeepsTheExitsValue)
{
   for (int divergent = 0; divergent < 2; ++divergent) {
      Shader s;
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *header = agx_test_block(b->shader);
      agx_block *then_ = agx_test_block(b->shader);
      agx_block *else_ = agx_test_block(b->shader);
      agx_block *after = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(entry, header);
      agx_block_add_successor(header, then_);
      agx_block_add_successor(header, else_);
      agx_block_add_successor(then_, exit);
      agx_block_add_successor(else_, after);
      agx_block_add_successor(after, header);
      header->loop_header = true;
      /* A divergent loop takes AGX3's physical liveness. */
      header->cf_divergent = then_->cf_divergent = else_->cf_divergent =
         after->cf_divergent = divergent;

      b->cursor = agx_after_block(entry);
      agx_mov_imm_to(b, reg(2), 0);
      b->cursor = agx_after_block(header);
      agx_iadd_to(b, reg(0), reg(2), reg(2), 0);
      b->cursor = agx_after_block(after);
      agx_instr *brk = agx_break_if_icmp(b, reg(0), agx_immediate(9), 1, false,
                                         AGX_ICOND_UEQ, exit);
      agx_iadd_to(b, reg(2), reg(2), agx_immediate(1), 0);
      b->cursor = agx_after_block(exit);
      agx_unit_test(b, reg(0));

      agx_opt_register_cache(b->shader);
      EXPECT_FALSE(brk->src[0].discard) << "divergent " << divergent;
   }
}

/* Last-use hints in divergent control flow, on AGX3. A last use releases the
 * register for the whole SIMD-group, so a register that a masked-off thread
 * still needs never gets one. */

/* entry: v -> r0. A divergent if: the then side reuses r0 for its own
 * temporaries, the else side reads v. The then side's reads of r0 must keep
 * it (the else threads, masked off, still need v); the else side's read is
 * the last one for every thread. */
TEST(DivergentLastUse, ThenSideKeepsTheElseSidesRegister)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(0), 7);

   b->cursor = agx_after_block(then_);
   agx_mov_imm_to(b, reg(0), 3);                 /* u, then only */
   agx_iadd_to(b, reg(2), reg(0), reg(0), 0);    /* last read of u */
   agx_mov_imm_to(b, reg(0), 5);                 /* t, then only */
   agx_iadd_to(b, reg(4), reg(0), reg(2), 0);    /* last read of t, r2 */

   b->cursor = agx_after_block(else_);
   agx_iadd_to(b, reg(4), reg(0), agx_immediate(1), 0); /* reads v */

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(4));

   agx_opt_register_cache(b->shader);

   /* u's last read: r0 still holds v for the else threads. */
   EXPECT_FALSE(read_of(then_, 0)->discard);
   /* r2 is read nowhere else: its last use in a divergent block is marked. */
   EXPECT_TRUE(read_of(then_, 2)->discard);
   /* v's read on the else side is the last read of r0 for every thread. */
   EXPECT_TRUE(read_of(else_, 0)->discard);
}

/* A loop whose break is divergent: threads that broke out wait at the exit
 * with their value of r6 while the others keep iterating and reuse r6 for a
 * temporary. The loop body must not release r6. */
TEST(DivergentLastUse, LoopKeepsTheExitedThreadsRegister)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *brk = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, brk);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(brk, exit);
   agx_block_add_successor(latch, body);
   body->loop_header = true;
   body->cf_divergent = brk->cf_divergent = latch->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(brk);
   agx_iadd_to(b, reg(6), reg(8), agx_immediate(2), 0); /* y, needed at exit */

   b->cursor = agx_after_block(latch);
   agx_mov_imm_to(b, reg(6), 9);                        /* temporary in r6 */
   agx_iadd_to(b, reg(8), reg(6), reg(8), 0);           /* its last read */

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, reg(6));

   agx_opt_register_cache(b->shader);

   /* The temporary's read must not release r6: exited threads hold y in it. */
   EXPECT_FALSE(read_of(latch, 6)->discard);
}

/* Nested divergent loops:
 * - Threads that broke out of the outer loop wait at outer_exit with r6 while
 *   the inner loop runs again; outer_brk is after the inner loop, so r6 is
 *   kept in inner_latch only via the loop-propagation step.
 * - Threads that broke out of the inner loop wait at inner_exit with r10 while
 *   inner_latch runs again, so inner_latch must keep r10; after inner_exit,
 *   r10 is dead (and re-initialized at outer_hdr), so inner_exit and a later
 *   reuse in outer_latch must still get their last-use hints. */
TEST(DivergentLastUse, NestedLoopKeepsOuterExitAndReleasesInnerExit)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *outer_hdr = agx_test_block(b->shader);
   agx_block *inner_hdr = agx_test_block(b->shader);
   agx_block *inner_brk = agx_test_block(b->shader);
   agx_block *inner_latch = agx_test_block(b->shader);
   agx_block *inner_exit = agx_test_block(b->shader);
   agx_block *outer_brk = agx_test_block(b->shader);
   agx_block *outer_latch = agx_test_block(b->shader);
   agx_block *outer_exit = agx_test_block(b->shader);

   agx_block_add_successor(entry, outer_hdr);
   agx_block_add_successor(outer_hdr, inner_hdr);
   agx_block_add_successor(inner_hdr, inner_brk);
   agx_block_add_successor(inner_hdr, inner_latch);
   agx_block_add_successor(inner_brk, inner_exit);
   agx_block_add_successor(inner_latch, inner_hdr);
   agx_block_add_successor(inner_exit, outer_brk);
   agx_block_add_successor(inner_exit, outer_latch);
   agx_block_add_successor(outer_brk, outer_exit);
   agx_block_add_successor(outer_latch, outer_hdr);

   outer_hdr->loop_header = true;
   inner_hdr->loop_header = true;
   outer_hdr->cf_divergent = inner_hdr->cf_divergent =
      inner_brk->cf_divergent = inner_latch->cf_divergent =
         inner_exit->cf_divergent = outer_brk->cf_divergent =
            outer_latch->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(outer_hdr);
   agx_mov_imm_to(b, reg(10), 0);

   b->cursor = agx_after_block(inner_hdr);
   agx_mov_imm_to(b, reg(10), 7);                         /* temporary in r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* must keep r10 via inner loop step */

   b->cursor = agx_after_block(inner_brk);
   agx_iadd_to(b, reg(10), reg(8), agx_immediate(3), 0); /* needed at inner_exit */

   b->cursor = agx_after_block(inner_latch);
   agx_mov_imm_to(b, reg(6), 9);                          /* temporary in r6 */
   agx_iadd_to(b, reg(8), reg(6), reg(8), 0);             /* must keep r6 */
   agx_mov_imm_to(b, reg(10), 11);                        /* temporary in r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* must keep r10 */

   b->cursor = agx_after_block(inner_exit);
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* last read of r10 */

   b->cursor = agx_after_block(outer_brk);
   agx_iadd_to(b, reg(6), reg(8), agx_immediate(2), 0);   /* needed at outer_exit */

   b->cursor = agx_after_block(outer_latch);
   agx_mov_imm_to(b, reg(10), 13);                        /* post-exit reuse of r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* last read of r10 */

   b->cursor = agx_after_block(outer_exit);
   agx_unit_test(b, reg(6));

   agx_opt_register_cache(b->shader);

   /* Outer-exited threads hold r6 while the inner loop runs again. */
   EXPECT_FALSE(read_of(inner_latch, 6)->discard);
   /* Inner-exited threads hold r10 while the inner loop runs again
    * (inner_hdr gets inner_exit solely from the inner loop propagation step). */
   EXPECT_FALSE(read_of(inner_hdr, 10)->discard);
   EXPECT_FALSE(read_of(inner_latch, 10)->discard);
   /* r10 is live only into inner_exit, so it is released at and after inner_exit. */
   EXPECT_TRUE(read_of(inner_exit, 10)->discard);
   EXPECT_TRUE(read_of(outer_latch, 10)->discard);
   /* outer_exit is the final read of r6 for every thread. */
   EXPECT_TRUE(read_of(outer_exit, 6)->discard);
}

/* A register reused on one side of a divergent if, which no masked-off
 * thread needs (the else side and the code after never read it): each value
 * it holds gets its last use, as in uniform control flow. */
TEST(DivergentLastUse, ReuseNoMaskedThreadNeedsIsMarked)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;

   b->cursor = agx_after_block(then_);
   agx_mov_imm_to(b, reg(0), 3);                     /* u */
   agx_instr *u_read = agx_iadd_to(b, reg(2), reg(0), agx_immediate(1), 0);
   agx_mov_imm_to(b, reg(0), 5);                     /* t, same register */
   agx_iadd_to(b, reg(4), reg(0), reg(2), 0);

   b->cursor = agx_after_block(else_);
   agx_mov_imm_to(b, reg(4), 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(4));

   agx_opt_register_cache(b->shader);

   EXPECT_TRUE(u_read->src[0].discard);
}

/* All instruction sets mark the last use of ReuseNoMaskedThreadNeedsIsMarked
 * from physical liveness. Not with r0, whose low half AGX2 never releases. */
TEST(DivergentLastUse, IsMarkedOnAllInstructionSets)
{
   const struct {
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, false},
      {AGX_ISA_ENCODING_AGX3C, false},
      {AGX_ISA_ENCODING_AGX3C, true},
      {AGX_ISA_ENCODING_AGX2, false},
   };

   for (const auto &c : cases) {
      Shader s(c.encoding);
      if (c.emit_agx3d)
         agx_device_key_set_target(&s.key.dev, AGX_CHIP_G18G);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_ = agx_test_block(b->shader);
      agx_block *else_ = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);
      agx_block_add_successor(entry, then_);
      agx_block_add_successor(entry, else_);
      agx_block_add_successor(then_, merge);
      agx_block_add_successor(else_, merge);
      then_->cf_divergent = else_->cf_divergent = true;

      b->cursor = agx_after_block(then_);
      agx_mov_imm_to(b, reg(6), 3);
      agx_instr *u_read = agx_iadd_to(b, reg(2), reg(6), agx_immediate(1), 0);
      agx_mov_imm_to(b, reg(6), 5);
      agx_iadd_to(b, reg(4), reg(6), reg(2), 0);

      b->cursor = agx_after_block(else_);
      agx_mov_imm_to(b, reg(4), 1);

      b->cursor = agx_after_block(merge);
      agx_unit_test(b, reg(4));

      agx_opt_register_cache(b->shader);

      EXPECT_TRUE(u_read->src[0].discard)
         << "encoding " << c.encoding << " emit_agx3d " << c.emit_agx3d;
   }
}

/* subgroupShuffle in divergent control flow: each register lane index goes
 * through the scratch register of agx_lower_divergent_shuffle, which must
 * stay zero in every masked-off thread (the hardware adds the index up over
 * the whole quad). No read of it may release it. */
TEST(DivergentLastUse, ShuffleScratchKeepsMaskedLanesZero)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;
   b->shader->any_quad_divergent_shuffle = true;

   const agx_index scratch = reg(2);

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, scratch, 0);
   agx_mov_imm_to(b, reg(4), 1);
   agx_mov_imm_to(b, reg(6), 0);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(then_);
   agx_mov_to(b, scratch, reg(6));
   agx_instr *s0 = agx_shuffle_to(b, reg(10), reg(4), scratch);
   agx_mov_to(b, scratch, reg(8));
   agx_instr *s1 = agx_shuffle_to(b, reg(12), reg(4), scratch);
   agx_mov_imm_to(b, scratch, 0);
   agx_iadd_to(b, reg(14), reg(10), reg(12), 0);

   b->cursor = agx_after_block(else_);
   agx_mov_imm_to(b, reg(14), 0);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(14));

   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(s0->src[1].discard);
   EXPECT_FALSE(s1->src[1].discard);
}

/* Overwriting only the low half of a multi-half source must not mark the
 * source as a last use while its upper half remains live. On AGX3B and AGX3C
 * (Dynamic Caching), a discard on r0 releases both r0l and r0h; on AGX2 it is
 * a register-cache hint that likewise applies to the whole source register. */
TEST(RegisterCache, PartialOverwriteKeepsLiveUpperHalf)
{
   for (enum agx_isa_encoding enc : {AGX_ISA_ENCODING_AGX3C,
                                     AGX_ISA_ENCODING_AGX3B,
                                     AGX_ISA_ENCODING_AGX2}) {
      SCOPED_TRACE(enc);
      Shader s(enc);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      const agx_index r0 = agx_register(0, AGX_SIZE_32);
      const agx_index r0l = agx_register(0, AGX_SIZE_16);
      const agx_index r0h = agx_register(1, AGX_SIZE_16);
      const agx_index r2 = agx_register(4, AGX_SIZE_32);

      agx_mov_imm_to(b, r0, 0x01000000);
      agx_mov_imm_to(b, r2, 1);
      agx_instr *partial = agx_icmpsel_to(b, r0l, r2, r0, agx_immediate(1),
                                          agx_immediate(0), AGX_ICOND_UEQ);
      agx_unit_test(b, r0l);
      agx_unit_test(b, r0h);

      agx_opt_register_cache(b->shader);

      EXPECT_FALSE(partial->src[1].discard);
   }
}

TEST(RegisterCache, Agx3bRemovesRedundantPhysicalCopiesAllStages)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      SCOPED_TRACE(stage);
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(0), 7);
      agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_instr *use1 = agx_iadd_to(b, reg(8), reg(4), reg(0), 0);
      agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_instr *use2 = agx_iadd_to(b, reg(10), reg(4), reg(8), 0);
      agx_mov_imm_to(b, reg(6), 0x1234);
      agx_instr *imm_use1 = agx_iadd_to(b, reg(12), reg(6), reg(10), 0);
      agx_mov_imm_to(b, reg(6), 0x1234);
      agx_instr *imm_use2 = agx_iadd_to(b, reg(14), reg(6), reg(12), 0);
      agx_unit_test(b, reg(14));

      agx_opt_register_cache(b->shader);

      unsigned movs = 0, mov_imms = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x1234)
            mov_imms++;
      }
      EXPECT_EQ(movs, 1u);
      EXPECT_EQ(mov_imms, 1u);
      EXPECT_FALSE(use1->src[0].discard);
      EXPECT_TRUE(use2->src[0].discard);
      EXPECT_FALSE(imm_use1->src[0].discard);
      EXPECT_TRUE(imm_use2->src[0].discard);
   }

   /* Preambles are skipped on AGX3B. */
   Shader preamble(AGX_ISA_ENCODING_AGX3B);
   preamble.b->shader->is_preamble = true;
   agx_block *pb = agx_start_block(preamble.b->shader);
   preamble.b->cursor = agx_after_block(pb);
   agx_mov_imm_to(preamble.b, reg(0), 9);
   agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_iadd_to(preamble.b, reg(8), reg(4), reg(0), 0);
   agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_unit_test(preamble.b, reg(4));
   agx_opt_register_cache(preamble.b->shader);
   unsigned pmoves = 0;
   agx_foreach_instr_in_block(pb, I) {
      if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
         pmoves++;
   }
   EXPECT_EQ(pmoves, 2u);
}

TEST(RegisterCache, G18gRemovesRedundantPhysicalCopiesAllStages)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (mesa_shader_stage stage :
           {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
         SCOPED_TRACE(stage);
         Shader s(AGX_ISA_ENCODING_AGX3C);
         agx_device_key_set_target(&s.key.dev, chip);
         agx_builder *b = s.b;
         b->shader->stage = stage;
         agx_block *entry = agx_start_block(b->shader);
         b->cursor = agx_after_block(entry);

         agx_mov_imm_to(b, reg(0), 7);
         agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
         agx_iadd_to(b, reg(8), reg(4), reg(0), 0);
         agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
         agx_unit_test(b, reg(4));

         agx_opt_register_cache(b->shader);

         unsigned movs = 0;
         agx_foreach_instr_in_block(entry, I) {
            if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
               movs++;
         }
         EXPECT_EQ(movs, 1u);
      }

      /* Preambles remain skipped on AGX3C (M5 and G18G). */
      Shader preamble(AGX_ISA_ENCODING_AGX3C);
      agx_device_key_set_target(&preamble.key.dev, chip);
      preamble.b->shader->is_preamble = true;
      agx_block *pb = agx_start_block(preamble.b->shader);
      preamble.b->cursor = agx_after_block(pb);
      agx_mov_imm_to(preamble.b, reg(0), 9);
      agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(preamble.b, reg(8), reg(4), reg(0), 0);
      agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_unit_test(preamble.b, reg(4));
      agx_opt_register_cache(preamble.b->shader);
      unsigned pmoves = 0;
      agx_foreach_instr_in_block(pb, I) {
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            pmoves++;
      }
      EXPECT_EQ(pmoves, 2u);
   }
}

TEST(RegisterCache, Agx3bCubeSampleInvalidatesPhysicalCopyCache)
{
   /* AGX3B cube samples write undeclared physical CEM scratch GPRs during
    * packing (src[6]/+4/+6 and fixed r0/r7/r2 for immediate-descriptor cubes).
    * An identical MOV_IMM or register copy after a cube sample must NOT be
    * eliminated by agx3_remove_redundant_physical_copies(). */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      SCOPED_TRACE(stage);
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(0), 0x1234);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(8), reg(0), reg(6), 0);

      agx_texture_sample_to(b, agx_register(12, AGX_SIZE_16),
                            agx_register(16, AGX_SIZE_32), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_CUBE,
                            AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);

      /* Identical copies to r0 (immediate-descriptor CEM target) and r6 after
       * the cube sample must both survive. */
      agx_mov_imm_to(b, reg(0), 0x1234);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(0), reg(6), 0);
      agx_unit_test(b, reg(10));

      agx_opt_register_cache(b->shader);

      unsigned mov_imms = 0, movs = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x1234)
            mov_imms++;
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
      }
      EXPECT_EQ(mov_imms, 2u);
      EXPECT_EQ(movs, 2u);
   }
}

TEST(RegisterCache, Agx3bBoundsCacheWindowInLongBlock)
{
   Shader s(AGX_ISA_ENCODING_AGX3B);
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   b->cursor = agx_after_block(entry);

   /* r0 is read 20 ALU instructions later (cold); r2 is read 2 instructions
    * later (hot). AGX3B caches r2 and leaves r0 uncached. */
   agx_instr *cold_def = agx_iadd_to(b, reg(0), reg(4), reg(6), 0);
   agx_instr *hot_def = agx_iadd_to(b, reg(2), reg(4), reg(6), 0);
   agx_iadd_to(b, reg(8), reg(10), reg(12), 0);
   agx_iadd_to(b, reg(14), reg(2), reg(8), 0);
   for (unsigned i = 0; i < 18; ++i)
      agx_iadd_to(b, reg(16), reg(16), reg(14), 0);
   agx_iadd_to(b, reg(18), reg(0), reg(16), 0);
   agx_unit_test(b, reg(18));

   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(cold_def->dest[0].cache);
   EXPECT_TRUE(hot_def->dest[0].cache);
}

TEST(RegisterCache, Agx3cBoundsCacheWindowInLongBlock)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool bounded;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.chip);
      Shader s(c.enc);
      agx_device_key_set_target(&s.key.dev, c.chip);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* ALU positions 0..19:
       *  0: cold_def (r0)  -> read at 17 (distance 17 > 16)
       *  1: edge_def (r2)  -> read at 17 (distance 16 <= 16)
       *  2: hot_read (r20) -> reads r4 (next read at 4, distance 2 <= 16) and
       *                       r6 (next read at 19, distance 17 > 16)
       */
      agx_instr *cold_def = agx_iadd_to(b, reg(0), reg(10), reg(12), 0);
      agx_instr *edge_def = agx_iadd_to(b, reg(2), reg(12), reg(14), 0);
      agx_instr *hot_read = agx_iadd_to(b, reg(20), reg(4), reg(6), 0);
      agx_iadd_to(b, reg(8), reg(20), reg(10), 0);
      agx_iadd_to(b, reg(22), reg(4), reg(8), 0);
      for (unsigned i = 0; i < 12; ++i)
         agx_iadd_to(b, reg(16), reg(16), reg(22), 0);
      agx_iadd_to(b, reg(18), reg(0), reg(2), 0);
      agx_iadd_to(b, reg(24), reg(18), reg(16), 0);
      agx_iadd_to(b, reg(26), reg(6), reg(24), 0);
      agx_unit_test(b, reg(26));

      agx_opt_register_cache(b->shader);

      EXPECT_EQ(cold_def->dest[0].cache, !c.bounded);
      EXPECT_TRUE(edge_def->dest[0].cache);
      EXPECT_TRUE(hot_read->src[0].cache);
      EXPECT_EQ(hot_read->src[1].cache, !c.bounded);
   }
}

TEST(RegisterCache, Agx2RemovesRedundantPhysicalCopiesAllStages)
{
   struct {
      enum agx_isa_encoding enc;
      mesa_shader_stage stage;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT},
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_VERTEX},
   };

   for (const auto &c : cases) {
      Shader s(c.enc);
      agx_builder *b = s.b;
      b->shader->stage = c.stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* Back-to-back identical MOV_IMM and BITOP(UTIL_LUT2(a)) copies should
       * each collapse to a single instruction without extending live ranges. */
      agx_mov_imm_to(b, reg(0), 0x4242);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(8), reg(0), reg(6), 0);
      agx_mov_imm_to(b, reg(0), 0x4242);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(8), reg(0), 0);
      agx_iadd_to(b, reg(12), reg(10), reg(6), 0);
      agx_unit_test(b, reg(12));

      agx_opt_register_cache(b->shader);

      unsigned mov_imms = 0, movs = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x4242)
            mov_imms++;
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
      }
      EXPECT_EQ(mov_imms, 1u);
      EXPECT_EQ(movs, 1u);
   }
}

TEST(RegisterCache, Agx2CachesLoopCompareCounterAcrossBackEdge)
{
   Shader s(AGX_ISA_ENCODING_AGX2);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit);

   b->cursor = agx_after_block(pre);
   agx_mov_imm_to(b, reg(0), 0);
   agx_mov_imm_to(b, reg(2), 16);

   b->cursor = agx_after_block(hdr);
   agx_iadd_to(b, reg(0), reg(0), agx_immediate(1), 0);
   agx_instr *cmp =
      agx_while_icmp(b, reg(0), reg(2), 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, reg(0));
   agx_stop(b);

   agx_opt_register_cache(b->shader);

   EXPECT_TRUE(cmp->src[0].cache);
   EXPECT_FALSE(cmp->src[0].discard);
}

TEST(RegisterCache, StaticTpsSpillFillForwardingAndRedundantElimination)
{
   const struct {
      enum agx_isa_encoding enc;
      mesa_shader_stage stage;
      bool pack_agx3;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_VERTEX, true},
      {AGX_ISA_ENCODING_AGX3C, MESA_SHADER_FRAGMENT, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.enc);
      SCOPED_TRACE(c.stage);
      Shader s(c.enc);
      agx_builder *b = s.b;
      b->shader->stage = c.stage;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* 32-bit spill store, redundant duplicate store, redundant self-load,
       * and fill into another live register (forwarded to BITOP copy). */
      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_instr *first_use = agx_iadd_to(b, reg(6), reg(4), reg(2), 0);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(10), reg(8), reg(6), 0);

      /* Live-in TPS slot: first load stays, self-load & re-spill are removed,
       * and load to a second register forwards to a physical register copy. */
      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(14), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(16), reg(14), reg(10), 0);

      /* 16-bit half spill/fill forwarding. */
      const agx_index h20 = agx_register(20, AGX_SIZE_16);
      const agx_index h21 = agx_register(21, AGX_SIZE_16);
      agx_stack_store(b, h20, agx_immediate(80), AGX_FORMAT_I16, 1);
      agx_stack_load_to(b, h21, agx_immediate(80), AGX_FORMAT_I16, 1);
      agx_stop(b);

      agx_opt_register_cache(b->shader);

      unsigned stores = 0, loads = 0, reg_copies = 0;
      agx_instr *copy_from_r4 = NULL;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_STORE)
            stores++;
         else if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
         else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a) &&
                  I->src[0].type == AGX_INDEX_REGISTER) {
            reg_copies++;
            if (I->dest[0].value == 8 && I->src[0].value == 4)
               copy_from_r4 = I;
         }
      }

      /* Expect 2 stores (32-bit @32, 16-bit @80), 1 live-in load (@64), and
       * 3 forwarded physical copies (r8<-r4, r14<-r12, h21<-h20). */
      EXPECT_EQ(stores, 2u);
      EXPECT_EQ(loads, 1u);
      EXPECT_EQ(reg_copies, 3u);
      ASSERT_NE(copy_from_r4, nullptr);
      /* Register-cache liveness recomputation must keep r4 live until the
       * forwarded copy, then discard it there. */
      EXPECT_FALSE(first_use->src[0].discard);
      EXPECT_TRUE(copy_from_r4->src[0].discard);

      if (c.pack_agx3) {
         struct util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << "AGX3 pack failed: " << agx3_last_pack_refusal();
         EXPECT_GT(bin.size, 0u);
         util_dynarray_fini(&bin);
      }
   }
}

TEST(RegisterCache, StaticTpsForwardsImmediatesAndUniformsAcrossClobbersAndTexture)
{
   Shader s(AGX_ISA_ENCODING_AGX3B);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = false;
   agx_block *entry = agx_start_block(b->shader);
   b->cursor = agx_after_block(entry);

   /* Store immediate, uniform, and dynamic register values to TPS. */
   agx_mov_imm_to(b, reg(4), 0x3f800000);
   agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);

   agx_bitop_to(b, reg(6), agx_uniform(10, AGX_SIZE_32), agx_zero(),
                UTIL_LUT2(a));
   agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);

   agx_iadd_to(b, reg(12), reg(0), reg(2), 0);
   agx_stack_store(b, reg(12), agx_immediate(48), AGX_FORMAT_I32, 1);

   /* Clobber r4 and r6, then issue a cube texture sample (which resets GPR
    * value tracking because packing can clobber undeclared GPRs, while TPS
    * contents remain intact). */
   agx_iadd_to(b, reg(4), reg(0), reg(0), 0);
   agx_iadd_to(b, reg(6), reg(2), reg(2), 0);
   agx_texture_sample_to(b, agx_register(20, AGX_SIZE_16),
                         agx_register(24, AGX_SIZE_32), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_immediate(0),
                         agx_null(), AGX_DIM_CUBE, AGX_LOD_MODE_AUTO_LOD, 0xf,
                         false, false, false, AGX_GATHER_NONE, false);

   /* Reloads of immediate and uniform slots forward even across clobbers and
    * texture samples; reload of the dynamic slot must stay a STACK_LOAD. */
   agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(14), agx_immediate(48), AGX_FORMAT_I32, 1);
   agx_iadd_to(b, reg(16), reg(8), reg(10), 0);
   agx_iadd_to(b, reg(18), reg(16), reg(14), 0);
   agx_stop(b);

   agx_opt_register_cache(b->shader);

   unsigned loads = 0;
   bool saw_imm_forward = false;
   bool saw_uni_forward = false;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_STACK_LOAD) {
         loads++;
         EXPECT_EQ(I->dest[0].value, 14u);
      } else if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 8 &&
                 I->imm == 0x3f800000) {
         saw_imm_forward = true;
      } else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a) &&
                 I->dest[0].value == 10 &&
                 I->src[0].type == AGX_INDEX_UNIFORM && I->src[0].value == 10) {
         saw_uni_forward = true;
      }
   }

   EXPECT_EQ(loads, 1u);
   EXPECT_TRUE(saw_imm_forward);
   EXPECT_TRUE(saw_uni_forward);

   /* Verify forwarded MOV_IMM and uniform copies pack cleanly on AGX3B. */
   {
      Shader p(AGX_ISA_ENCODING_AGX3B);
      agx_builder *pb = p.b;
      pb->shader->stage = MESA_SHADER_COMPUTE;
      pb->shader->any_cf = false;
      agx_block *blk = agx_start_block(pb->shader);
      pb->cursor = agx_after_block(blk);

      agx_mov_imm_to(pb, reg(4), 0x3f800000);
      agx_stack_store(pb, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_bitop_to(pb, reg(6), agx_uniform(10, AGX_SIZE_32), agx_zero(),
                   UTIL_LUT2(a));
      agx_stack_store(pb, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_iadd_to(pb, reg(4), reg(0), reg(2), 0);
      agx_iadd_to(pb, reg(6), reg(0), reg(2), 0);
      agx_stack_load_to(pb, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(pb, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_iadd_to(pb, reg(12), reg(8), reg(10), 0);
      agx_stop(pb);

      agx_opt_register_cache(pb->shader);

      unsigned rem_loads = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            rem_loads++;
      }
      EXPECT_EQ(rem_loads, 0u);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(pb->shader, &bin))
         << "AGX3B pack failed after imm/uni TPS forward: "
         << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, StaticTpsPartialOverwriteAndHazardsInvalidate)
{
   /* 1. Partial 16-bit overwrite of upper half invalidates 32-bit forwarding. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, agx_register(6, AGX_SIZE_16), agx_immediate(34),
                      AGX_FORMAT_I16, 1);
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(8));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, 1u);
   }

   /* 2. Dynamic STACK_STORE and STACK_ADJUST invalidate TPS tracking. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x1234);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(6), reg(2), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);

      agx_mov_imm_to(b, reg(8), 0x5678);
      agx_stack_store(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_stack_adjust(b, 16);
      agx_stack_load_to(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(4));
      agx_unit_test(b, reg(8));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, 2u);
   }

   /* 3. DEVICE_LOAD preserves unrelated GPRs & TPS, invalidates its own dest. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_iadd_to(b, reg(6), reg(0), reg(4), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_device_load_to(b, reg(6), agx_uniform(0, AGX_SIZE_64),
                         agx_immediate(0), AGX_FORMAT_I32, 0x1, 0, false);
      /* r4 survived DEVICE_LOAD -> forwards to copy; r6 was overwritten -> stays load. */
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(8));
      agx_unit_test(b, reg(10));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      bool forwarded_r4 = false;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD) {
            loads++;
            EXPECT_EQ(I->dest[0].value, 10u);
         } else if (I->op == AGX_OPCODE_BITOP &&
                    I->truth_table == UTIL_LUT2(a) &&
                    I->dest[0].value == 8 && I->src[0].value == 4) {
            forwarded_r4 = true;
         }
      }
      EXPECT_EQ(loads, 1u);
      EXPECT_TRUE(forwarded_r4);
   }

   /* 4. Preambles keep static TPS ops untouched; non-preamble AGX3C compute
    *    (both M5/G17S and G18G) eliminates redundant self-loads. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      const bool is_preamble = (mode == 0);
      const bool is_g18g = (mode == 2);
      Shader s(is_preamble ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C);
      if (is_g18g)
         agx_device_key_set_target(&s.key.dev, AGX_CHIP_G18G);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->is_preamble = is_preamble;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x4242);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(4));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, is_preamble ? 1u : 0u);
   }

   /* 5. AGX2 inserts scoreboard waits before agx_opt_register_cache(). Back-to-
    *    back live-in loads of the same TPS offset into disjoint registers must
    *    stay separate STACK_LOADs so no synchronous copy reads before WAIT. */
   {
      Shader s(AGX_ISA_ENCODING_AGX2);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(14), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(16), reg(14), reg(10), 0);
      agx_iadd_to(b, reg(18), reg(12), reg(16), 0);
      agx_stop(b);

      agx_insert_waits(b->shader);
      agx_opt_register_cache(b->shader);

      unsigned loads = 0, copies = 0, waits = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
         else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            copies++;
         else if (I->op == AGX_OPCODE_WAIT)
            waits++;
      }
      EXPECT_EQ(loads, 2u);
      EXPECT_EQ(copies, 0u);
      EXPECT_GE(waits, 1u);
   }
}

TEST(RegisterCache, BitopAndIaddPhysicalCopyAndImmediateTracking)
{
   /* 1. BITOP identities, immediate/const LUT2, UTIL_LUT2(b), live-in self-copy,
    *    IADD-by-zero/imm folding, and TPS immediate forwarding from BITOP. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* Live-in self-copies removed. */
      agx_bitop_to(b, reg(0), reg(0), agx_immediate(0), UTIL_LUT2(a | b));
      agx_iadd_to(b, reg(0), reg(0), agx_immediate(0), 0);

      /* UTIL_LUT2(b) copy + duplicate removed. */
      agx_bitop_to(b, reg(2), agx_immediate(0), reg(0), UTIL_LUT2(b));
      agx_bitop_to(b, reg(2), reg(0), agx_immediate(0), UTIL_LUT2(a));

      /* Constant zero via a ^ a -> redundant mov_imm 0 removed + TPS forwards to MOV_IMM. */
      agx_bitop_to(b, reg(4), reg(0), reg(0), UTIL_LUT2(a ^ b));
      agx_mov_imm_to(b, reg(4), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_mov_imm_to(b, reg(4), 99);
      agx_stack_load_to(b, reg(6), agx_immediate(32), AGX_FORMAT_I32, 1);

      /* Known-immediate IADD + BITOP folding -> redundant mov_imm removed. */
      agx_bitop_to(b, reg(8), agx_immediate(0x10), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(8), agx_immediate(5), 0);
      agx_mov_imm_to(b, reg(10), 0x15);

      /* Partial-half zero tracking: bitop.32 r12, r0, #0xff, a & b clears high half r13h. */
      agx_bitop_to(b, reg(12), reg(0), agx_immediate(0xff), UTIL_LUT2(a & b));
      agx_mov_imm_to(b, agx_register(13, AGX_SIZE_16), 0);

      agx_unit_test(b, reg(2));
      agx_unit_test(b, reg(6));
      agx_unit_test(b, reg(10));
      agx_unit_test(b, reg(12));

      agx_opt_register_cache(b->shader);

      unsigned live_in_self_ops = 0;
      unsigned r2_copies = 0;
      unsigned r4_mov0 = 0;
      unsigned stack_loads = 0;
      bool r6_forwarded_imm0 = false;
      unsigned r10_mov15 = 0;
      unsigned r13h_mov0 = 0;

      agx_foreach_instr_in_block(entry, I) {
         if (I->nr_dests == 1 && I->dest[0].value == 0)
            live_in_self_ops++;
         if (I->op == AGX_OPCODE_BITOP && I->dest[0].value == 2)
            r2_copies++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 4 && I->imm == 0)
            r4_mov0++;
         if (I->op == AGX_OPCODE_STACK_LOAD)
            stack_loads++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 6 && I->imm == 0)
            r6_forwarded_imm0 = true;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 10 && I->imm == 0x15)
            r10_mov15++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 13 &&
             I->dest[0].size == AGX_SIZE_16 && I->imm == 0)
            r13h_mov0++;
      }

      EXPECT_EQ(live_in_self_ops, 0u);
      EXPECT_EQ(r2_copies, 1u);
      EXPECT_EQ(r4_mov0, 0u);
      EXPECT_EQ(stack_loads, 0u);
      EXPECT_TRUE(r6_forwarded_imm0);
      EXPECT_EQ(r10_mov15, 0u);
      EXPECT_EQ(r13h_mov0, 0u);
   }

   /* 2. Negative controls: tex_staged copies and shifted/negated/widening IADDs
    *    must never be eliminated. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x77);
      agx_instr *staged = agx_mov_imm_to(b, reg(4), 0x77);
      staged->agx3_tex_coord_stage = true;
      staged->agx3_tex_coord_start = true;

      /* Shifted IADD by 0 is (r0 << 1), NOT a no-op. */
      agx_iadd_to(b, reg(0), reg(0), agx_immediate(0), 1);
      /* Widening 16->32 IADD by 0 is NOT a 32-bit self-copy. */
      agx_iadd_to(b, reg(2), agx_register(2, AGX_SIZE_16), agx_immediate(0), 0);
      /* Negated src0 (-r6 + 0) is NOT a no-op. */
      agx_iadd_to(b, reg(6), agx_neg(reg(6)), agx_immediate(0), 0);

      agx_unit_test(b, reg(0));
      agx_unit_test(b, reg(2));
      agx_unit_test(b, reg(4));
      agx_unit_test(b, reg(6));

      agx_opt_register_cache(b->shader);

      unsigned mov77 = 0, iadds = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 4 && I->imm == 0x77)
            mov77++;
         if (I->op == AGX_OPCODE_IADD)
            iadds++;
      }
      EXPECT_EQ(mov77, 2u);
      EXPECT_EQ(iadds, 3u);
   }
}

/* Single-block divergent loop (h == l) with a self-edge and a direct exit
 * edge h -> h + 1: threads that exit on an earlier iteration wait at exit
 * with r0 live while remaining threads keep iterating and overwrite r0. */
TEST(DivergentLastUse, SingleBlockLoopKeepsExitRegister)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      Shader s(enc);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *loop = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);
      loop->loop_header = true;
      loop->cf_divergent = true;

      b->cursor = agx_after_block(entry);
      agx_mov_imm_to(b, reg(0), 1);
      agx_mov_imm_to(b, reg(2), 7);

      b->cursor = agx_after_block(loop);
      agx_instr *acc = agx_iadd_to(b, reg(0), reg(0), reg(2), 0);
      agx_mov_imm_to(b, reg(6), 3);
      agx_instr *tmp = agx_iadd_to(b, reg(8), reg(6), reg(2), 0);
      agx_unit_test(b, reg(8));

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, reg(0));

      agx_opt_register_cache(b->shader);

      /* Exited threads wait at exit with r0 live: do not release r0. */
      EXPECT_FALSE(acc->src[0].discard);
      /* r6 is purely local to the loop and dead at exit: still released. */
      EXPECT_TRUE(tmp->src[0].discard);
   }
}

/* Multi-block bottom-tested divergent loop whose latch block exits directly
 * to the immediately following exit block (l -> l + 1): every block in the
 * loop must keep exit-live registers in its inactive set. */
TEST(DivergentLastUse, BottomTestedMultiBlockLoopKeepsExitRegister)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      Shader s(enc);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *header = agx_test_block(b->shader);
      agx_block *latch = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(entry, header);
      agx_block_add_successor(header, latch);
      agx_block_add_successor(latch, header);
      agx_block_add_successor(latch, exit);
      header->loop_header = true;
      header->cf_divergent = latch->cf_divergent = true;

      b->cursor = agx_after_block(entry);
      agx_mov_imm_to(b, reg(0), 1);
      agx_mov_imm_to(b, reg(2), 7);

      b->cursor = agx_after_block(header);
      agx_instr *hdr_read = agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_iadd_to(b, reg(0), reg(4), reg(2), 0);

      b->cursor = agx_after_block(latch);
      agx_instr *latch_acc = agx_iadd_to(b, reg(0), reg(0), reg(2), 0);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, reg(0));

      agx_opt_register_cache(b->shader);

      EXPECT_FALSE(hdr_read->src[0].discard);
      EXPECT_FALSE(latch_acc->src[0].discard);
   }
}

/* Nested divergent loops with distinct inner and outer exits plus dead
 * temporaries and a post-inner-loop use before the outer backedge:
 * - r0 (live at outer exit) must stay protected across both loops.
 * - r2 (live at inner exit / outer_latch, overwritten in outer_hdr, dead at
 *   outer exit) must stay protected inside the inner loop, yet still release
 *   its last-use hint in outer_latch after inner-loop reconvergence.
 * - r6 (dead temporary in inner loop) and r10 (dead temporary in outer_latch)
 *   must both retain last-use discard hints on AGX3B and AGX3C. */
TEST(DivergentLastUse, NestedLoopsDistinctExitsPreserveDeadTempHints)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      Shader s(enc);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *outer_hdr = agx_test_block(b->shader);
      agx_block *inner = agx_test_block(b->shader);
      agx_block *outer_latch = agx_test_block(b->shader);
      agx_block *outer_exit = agx_test_block(b->shader);

      agx_block_add_successor(entry, outer_hdr);
      agx_block_add_successor(outer_hdr, inner);
      agx_block_add_successor(inner, inner);
      agx_block_add_successor(inner, outer_latch);
      agx_block_add_successor(outer_latch, outer_hdr);
      agx_block_add_successor(outer_latch, outer_exit);
      outer_hdr->loop_header = true;
      inner->loop_header = true;
      outer_hdr->cf_divergent = inner->cf_divergent =
         outer_latch->cf_divergent = true;

      b->cursor = agx_after_block(entry);
      agx_mov_imm_to(b, reg(0), 1); /* outer exit value */
      agx_mov_imm_to(b, reg(4), 7); /* loop-invariant stride */

      b->cursor = agx_after_block(outer_hdr);
      agx_mov_imm_to(b, reg(2), 2); /* inner exit value, redefined each outer iter */

      b->cursor = agx_after_block(inner);
      agx_instr *inner_r2 = agx_iadd_to(b, reg(2), reg(2), reg(4), 0);
      agx_mov_imm_to(b, reg(6), 3); /* dead temporary in inner loop */
      agx_instr *inner_tmp = agx_iadd_to(b, reg(8), reg(6), reg(4), 0);
      agx_unit_test(b, reg(8));

      b->cursor = agx_after_block(outer_latch);
      /* Last use of r2 after inner loop reconverges, before outer backedge. */
      agx_instr *latch_combine = agx_iadd_to(b, reg(0), reg(0), reg(2), 0);
      agx_mov_imm_to(b, reg(10), 5); /* dead temporary in outer latch */
      agx_instr *latch_tmp = agx_iadd_to(b, reg(12), reg(10), reg(4), 0);
      agx_unit_test(b, reg(12));

      b->cursor = agx_after_block(outer_exit);
      agx_unit_test(b, reg(0));

      agx_opt_register_cache(b->shader);

      /* Inner-exit value r2 is live for exited inner-loop lanes: protected. */
      EXPECT_FALSE(inner_r2->src[0].discard);
      /* Outer-exit value r0 is live for exited outer-loop lanes: protected. */
      EXPECT_FALSE(latch_combine->src[0].discard);
      /* After inner-loop reconvergence, r2 is dead at outer_exit and redefined
       * at outer_hdr: its last-use hint in outer_latch is preserved. */
      EXPECT_TRUE(latch_combine->src[1].discard);
      /* Temporaries dead at both exits keep their last-use discard hints. */
      EXPECT_TRUE(inner_tmp->src[0].discard);
      EXPECT_TRUE(latch_tmp->src[0].discard);
   }
}

/* On AGX2, agx_lower_pseudo() runs before agx_opt_register_cache() and turns
 * nest==1 BREAK_IF_{I,F}CMP into WHILE_{I,F}CMP. Preserving target lets
 * post-RA liveness see exit-live registers at the lowered compare. */
TEST(RegisterCache, LoweredAgx2WhileKeepsFusedBreakExitValue)
{
   Shader s(AGX_ISA_ENCODING_AGX2);
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *after = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, then_);
   agx_block_add_successor(header, else_);
   agx_block_add_successor(then_, exit);
   agx_block_add_successor(else_, after);
   agx_block_add_successor(after, header);
   header->loop_header = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(2), 0);
   b->cursor = agx_after_block(header);
   agx_iadd_to(b, reg(0), reg(2), reg(2), 0);
   b->cursor = agx_after_block(after);
   agx_break_if_icmp(b, reg(0), agx_immediate(9), 1, false, AGX_ICOND_UEQ,
                     exit);
   agx_iadd_to(b, reg(2), reg(2), agx_immediate(1), 0);
   b->cursor = agx_after_block(exit);
   agx_unit_test(b, reg(0));

   agx_lower_pseudo(b->shader);
   agx_opt_register_cache(b->shader);

   agx_instr *whl = NULL;
   agx_foreach_instr_in_block(after, I) {
      if (I->op == AGX_OPCODE_WHILE_ICMP) {
         whl = I;
         break;
      }
   }
   ASSERT_NE(whl, nullptr);
   EXPECT_EQ(whl->target, exit);
   EXPECT_FALSE(whl->src[0].discard);
}

TEST(RegisterCache, StaticTpsEliminatesOverwrittenDeadStores)
{
   struct Case {
      enum agx_chip chip;
      mesa_shader_stage stage;
   };
   const Case cases[] = {
      {AGX_CHIP_G17P, MESA_SHADER_COMPUTE},
      {AGX_CHIP_G17S, MESA_SHADER_FRAGMENT},
      {AGX_CHIP_G18G, MESA_SHADER_FRAGMENT},
      {AGX_CHIP_G18G, MESA_SHADER_COMPUTE},
      {AGX_CHIP_G18G, MESA_SHADER_VERTEX},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.chip);

      /* 1. Direct 32-bit overwrite, forwarded-load-then-overwrite, split-half
       *    full overwrite, and wide overwrite of two half stores all delete
       *    their dead earlier STACK_STORE(s). */
      {
         Shader s;
         agx_device_key_set_target(&s.key.dev, c.chip);
         agx_builder *b = s.b;
         b->shader->stage = c.stage;
         b->shader->any_cf = false;
         agx_block *entry = agx_start_block(b->shader);
         b->cursor = agx_after_block(entry);

         /* Direct 32-bit overwrite @32: first store dies. */
         agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
         agx_iadd_to(b, reg(6), reg(4), reg(2), 0);
         agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
         agx_stack_store(b, reg(6), agx_immediate(32), AGX_FORMAT_I32, 1);

         /* Forwarded load does not mark store read -> later overwrite @40 kills
          * the first store. */
         agx_stack_store(b, reg(4), agx_immediate(40), AGX_FORMAT_I32, 1);
         agx_stack_load_to(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
         agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);

         /* Two 16-bit stores covering both halves of @48 kill earlier 32-bit
          * store @48. */
         agx_stack_store(b, reg(4), agx_immediate(48), AGX_FORMAT_I32, 1);
         agx_stack_store(b, agx_register(10, AGX_SIZE_16), agx_immediate(48),
                         AGX_FORMAT_I16, 1);
         agx_stack_store(b, agx_register(11, AGX_SIZE_16), agx_immediate(50),
                         AGX_FORMAT_I16, 1);

         /* One 32-bit store @56 kills both earlier 16-bit stores @56/@58. */
         agx_stack_store(b, agx_register(12, AGX_SIZE_16), agx_immediate(56),
                         AGX_FORMAT_I16, 1);
         agx_stack_store(b, agx_register(13, AGX_SIZE_16), agx_immediate(58),
                         AGX_FORMAT_I16, 1);
         agx_stack_store(b, reg(6), agx_immediate(56), AGX_FORMAT_I32, 1);

         agx_iadd_to(b, reg(14), reg(8), reg(6), 0);
         agx_stop(b);

         agx_opt_register_cache(b->shader);

         unsigned stores = 0, loads = 0;
         agx_foreach_instr_in_block(entry, I) {
            if (I->op == AGX_OPCODE_STACK_STORE)
               stores++;
            else if (I->op == AGX_OPCODE_STACK_LOAD)
               loads++;
         }

         /* Surviving stores: @32 (1), @40 (1), @48+@50 (2), @56 (1) = 5. */
         EXPECT_EQ(stores, 5u);
         EXPECT_EQ(loads, 0u);

         struct util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << "AGX3 pack failed: " << agx3_last_pack_refusal();
         EXPECT_GT(bin.size, 0u);
         util_dynarray_fini(&bin);
      }

      /* 2. Negative cases: surviving STACK_LOAD, partial 16-bit overwrite, and
       *    dynamic STACK_STORE hazard all preserve the earlier store. */
      {
         Shader s;
         agx_device_key_set_target(&s.key.dev, c.chip);
         agx_builder *b = s.b;
         b->shader->stage = c.stage;
         b->shader->any_cf = false;
         agx_block *entry = agx_start_block(b->shader);
         b->cursor = agx_after_block(entry);

         /* Clobber r4 so STACK_LOAD @32 survives and marks first store read. */
         agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
         agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
         agx_iadd_to(b, reg(4), reg(2), reg(2), 0);
         agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
         agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);

         /* Partial 16-bit overwrite leaves low half live -> both survive. */
         agx_stack_store(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
         agx_stack_store(b, agx_register(10, AGX_SIZE_16), agx_immediate(42),
                         AGX_FORMAT_I16, 1);

         /* Dynamic STACK_STORE resets TPS epoch -> both static stores survive. */
         agx_stack_store(b, reg(8), agx_immediate(48), AGX_FORMAT_I32, 1);
         agx_stack_store(b, reg(4), reg(2), AGX_FORMAT_I32, 1);
         agx_stack_store(b, reg(4), agx_immediate(48), AGX_FORMAT_I32, 1);
         agx_unit_test(b, reg(8));

         agx_opt_register_cache(b->shader);

         unsigned static_stores = 0, loads = 0;
         agx_foreach_instr_in_block(entry, I) {
            if (I->op == AGX_OPCODE_STACK_STORE &&
                I->src[1].type == AGX_INDEX_IMMEDIATE)
               static_stores++;
            else if (I->op == AGX_OPCODE_STACK_LOAD)
               loads++;
         }
         EXPECT_EQ(static_stores, 6u);
         EXPECT_EQ(loads, 1u);
      }
   }
}

TEST(RegisterCache, StaticTpsPreservedAcrossDfdxAndBarriers)
{
   struct Case {
      enum agx_chip chip;
      mesa_shader_stage stage;
   };
   const Case cases[] = {
      {AGX_CHIP_G17P, MESA_SHADER_COMPUTE},
      {AGX_CHIP_G17S, MESA_SHADER_FRAGMENT},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, c.chip);
      agx_builder *b = s.b;
      b->shader->stage = c.stage;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* Store immediate @32, overwritten dynamic value @40, and dynamic value
       * @48 whose GPR r16 will lose tracking across dfdx/barriers. */
      agx_mov_imm_to(b, reg(4), 0x3f800000u);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(6), reg(0), reg(2), 0);
      agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(16), reg(0), reg(6), 0);
      agx_stack_store(b, reg(16), agx_immediate(48), AGX_FORMAT_I32, 1);

      /* Provably TPS-disjoint coverage/derivative/barrier ops preserve TPS
       * contents while conservatively resetting GPR tracking. */
      agx_dfdx_to(b, reg(12), reg(0));
      agx_dfdy_to(b, reg(14), reg(2));
      agx_threadgroup_barrier(b);
      agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_THREADGROUP);

      /* @32 forwards to MOV_IMM, @40 overwrite deletes dead earlier store,
       * and @48 stays a STACK_LOAD because GPR epoch was reset. */
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(12), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(18), agx_immediate(48), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(20), reg(8), reg(18), 0);
      agx_unit_test(b, reg(20));

      agx_opt_register_cache(b->shader);

      unsigned stores = 0, loads = 0;
      bool saw_imm_forward = false;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            stores++;
         } else if (I->op == AGX_OPCODE_STACK_LOAD) {
            loads++;
            EXPECT_EQ(I->dest[0].value, 18u);
         } else if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 8 &&
                    I->imm == 0x3f800000u) {
            saw_imm_forward = true;
         }
      }

      /* @32 (1), surviving overwrite @40 (1), @48 (1) = 3 stores; @48 = 1 load. */
      EXPECT_EQ(stores, 3u);
      EXPECT_EQ(loads, 1u);
      EXPECT_TRUE(saw_imm_forward);
   }
}

TEST(RegisterCache, PostRaDeadCopiesForwardAndBackwardCoalesce)
{
   struct Case {
      enum agx_chip chip;
      bool transcode_agx3d;
   };
   const Case cases[] = {
      {AGX_CHIP_G16G, false},
      {AGX_CHIP_G17S, false},
      {AGX_CHIP_G18G, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, c.chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* 1. Forward single-use copy into scalar STACK_STORE. */
      agx_bitop_to(b, reg(6), reg(4), agx_zero(), UTIL_LUT2(a));
      agx_stack_store(b, reg(6), agx_immediate(32), AGX_FORMAT_I32, 1);

      /* 2. Forward self-copy cancellation: r10 = mov r8; r8 = mov r10.discard. */
      agx_bitop_to(b, reg(10), reg(8), agx_zero(), UTIL_LUT2(a));
      agx_bitop_to(b, reg(8), reg(10), agx_zero(), UTIL_LUT2(a));

      /* 3. Forward single-use copy into bank-safe scalar ALU. */
      agx_bitop_to(b, reg(12), reg(8), agx_zero(), UTIL_LUT2(a));
      agx_iadd_to(b, reg(14), reg(12), reg(2), 0);

      /* 4. Backward ALU def-to-copy coalescing + chained backward copy. */
      agx_fadd_to(b, reg(16), reg(14), reg(2));
      agx_bitop_to(b, reg(18), reg(16), agx_zero(), UTIL_LUT2(a));
      agx_bitop_to(b, reg(20), reg(18), agx_zero(), UTIL_LUT2(a));

      /* 5. Backward MOV_IMM def-to-copy coalescing. */
      agx_mov_imm_to(b, reg(22), 0x3f800000u);
      agx_bitop_to(b, reg(24), reg(22), agx_zero(), UTIL_LUT2(a));

      agx_fadd_to(b, reg(26), reg(20), reg(24));
      agx_stop(b);

      agx_compute_register_cache(b->shader);
      ASSERT_EQ(agx_opt_postra_dead_copies(b->shader), 7u);
      agx_compute_register_cache(b->shader);

      unsigned copies = 0;
      bool saw_store_r4 = false, saw_iadd_r8 = false;
      bool saw_fadd_r20 = false, saw_imm_r24 = false;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            copies++;
         else if (I->op == AGX_OPCODE_STACK_STORE && I->src[0].value == 4)
            saw_store_r4 = true;
         else if (I->op == AGX_OPCODE_IADD && I->dest[0].value == 14 &&
                  I->src[0].value == 8)
            saw_iadd_r8 = true;
         else if (I->op == AGX_OPCODE_FADD && I->dest[0].value == 20 &&
                  I->src[0].value == 14)
            saw_fadd_r20 = true;
         else if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 24 &&
                  I->imm == 0x3f800000u)
            saw_imm_r24 = true;
      }

      EXPECT_EQ(copies, 0u);
      EXPECT_TRUE(saw_store_r4);
      EXPECT_TRUE(saw_iadd_r8);
      EXPECT_TRUE(saw_fadd_r20);
      EXPECT_TRUE(saw_imm_r24);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "AGX3 pack failed: " << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      if (c.transcode_agx3d) {
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << "AGX3D transcode failed at " << fail_off << ": "
            << (why ? why : "unknown");
         EXPECT_GT(bin.size, 0u);
      }
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, PostRaDeadCopiesRespectsSafetyGuards)
{
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* 1. Intervening read of target r6 blocks backward coalescing of r10->r6. */
      agx_instr *p_blocked = agx_fadd_to(b, reg(10), reg(0), reg(2));
      agx_fadd_to(b, reg(12), reg(6), reg(2));
      agx_bitop_to(b, reg(6), reg(10), agx_zero(), UTIL_LUT2(a));

      /* 2. Multi-use r14 blocks backward coalescing of r14->r16. */
      agx_instr *p_multi = agx_fadd_to(b, reg(14), reg(6), reg(12));
      agx_fadd_to(b, reg(18), reg(14), reg(2));
      agx_bitop_to(b, reg(16), reg(14), agx_zero(), UTIL_LUT2(a));

      /* 3. Duplicate-source alias guard: only one copy of r16 may forward into
       * fadd r20, r22 so it never becomes fadd r16, r16. */
      agx_bitop_to(b, reg(20), reg(16), agx_zero(), UTIL_LUT2(a));
      agx_bitop_to(b, reg(22), reg(16), agx_zero(), UTIL_LUT2(a));
      agx_instr *dup_add = agx_fadd_to(b, reg(24), reg(20), reg(22));

      /* 4. Bank crossing (>= 128 -> < 128) refused for forward & backward ALU. */
      agx_bitop_to(b, reg(26), reg(130), agx_zero(), UTIL_LUT2(a));
      agx_instr *bank_fwd = agx_iadd_to(b, reg(28), reg(26), reg(24), 0);
      agx_instr *bank_bwd = agx_iadd_to(b, reg(30), reg(28), reg(18), 0);
      agx_bitop_to(b, reg(132), reg(30), agx_zero(), UTIL_LUT2(a));

      /* 5. Barrier resets tracking so r34->r36 does not coalesce across it. */
      agx_instr *p_bar = agx_iadd_to(b, reg(34), reg(132), reg(2), 0);
      agx_threadgroup_barrier(b);
      agx_bitop_to(b, reg(36), reg(34), agx_zero(), UTIL_LUT2(a));

      agx_unit_test(b, reg(36));
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      agx_opt_postra_dead_copies(b->shader);
      agx_compute_register_cache(b->shader);

      EXPECT_EQ(p_blocked->dest[0].value, 10u);
      EXPECT_EQ(p_multi->dest[0].value, 14u);
      EXPECT_NE(dup_add->src[0].value, dup_add->src[1].value);
      EXPECT_EQ(bank_fwd->src[0].value, 26u);
      EXPECT_EQ(bank_bwd->dest[0].value, 30u);
      EXPECT_EQ(p_bar->dest[0].value, 34u);
   }
}

TEST(RegisterCache, PostRaDeadCopiesDivergentInactiveProtection)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_blk = agx_test_block(b->shader);
      agx_block *else_blk = agx_test_block(b->shader);
      agx_block *join_blk = agx_test_block(b->shader);
      then_blk->cf_divergent = true;
      else_blk->cf_divergent = true;
      agx_block_add_successor(entry, then_blk);
      agx_block_add_successor(entry, else_blk);
      agx_block_add_successor(then_blk, join_blk);
      agx_block_add_successor(else_blk, join_blk);

      b->cursor = agx_after_block(entry);
      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);

      /* In then_blk, r4 is in the inactive set because else_blk reads r4.
       * Writing r4 via a copy and reading it must NOT mark r4.discard, so
       * post-RA dead copy forwarding must leave the copy intact. */
      b->cursor = agx_after_block(then_blk);
      agx_bitop_to(b, reg(4), reg(2), agx_zero(), UTIL_LUT2(a));
      agx_instr *then_add = agx_iadd_to(b, reg(8), reg(4), reg(2), 0);

      b->cursor = agx_after_block(else_blk);
      agx_iadd_to(b, reg(8), reg(4), reg(2), 0);

      b->cursor = agx_after_block(join_blk);
      agx_unit_test(b, reg(8));
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(agx_opt_postra_dead_copies(b->shader), 0u);
      EXPECT_EQ(then_add->src[0].value, 4u);
   }
}

TEST(RegisterCache, PostRaDeadCopiesPreserveTrialAllowance)
{
   struct agx_shader_info base = {};
   base.nr_gprs = 124;
   base.stats.instrs = 543;
   base.stats.native = 564;
   base.postra_dead_copies_removed = 1;

   struct agx_shader_info cand = {};
   cand.nr_gprs = 112;
   cand.stats.instrs = 561;
   cand.stats.native = 582;

   /* Removing 1 dead copy from a 544-instr / 565-native baseline must not
    * shrink the 1/32 occupancy-lift allowance (544 + 17 = 561, 565 + 17 = 582)
    * and forfeit the 124 -> 112 GPR step. */
   EXPECT_TRUE(agx_m5_sampled_sched_better(&base, &cand));

   struct agx_shader_info over_air = cand;
   over_air.stats.instrs = 562;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &over_air));

   struct agx_shader_info over_nat = cand;
   over_nat.stats.native = 583;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &over_nat));

   /* Symmetry: a candidate that only fits after removing dead copies from an
    * over-budget schedule (pre-pass 562 / 583) must still be rejected. */
   struct agx_shader_info cand_bloated = cand;
   cand_bloated.stats.instrs = 558;
   cand_bloated.stats.native = 579;
   cand_bloated.postra_dead_copies_removed = 4;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &cand_bloated));

   /* When base_instrs falls just below a multiple of 32 (543 -> 543/32 = 16)
    * while base_native stays above it (557 -> 557/32 = 17), a higher-occupancy
    * trial that already fits within the native hardware budget (+17 -> 574)
    * must not be rejected by a stricter AIR-only floor-division cliff (+16). */
   struct agx_shader_info base_543 = {};
   base_543.nr_gprs = 126;
   base_543.stats.instrs = 543;
   base_543.stats.native = 557;

   struct agx_shader_info cand_560 = {};
   cand_560.nr_gprs = 112;
   cand_560.stats.instrs = 560;
   cand_560.stats.native = 574;
   EXPECT_TRUE(agx_m5_sampled_sched_better(&base_543, &cand_560));

   struct agx_shader_info over_air_543 = cand_560;
   over_air_543.stats.instrs = 561;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base_543, &over_air_543));

   struct agx_shader_info over_nat_543 = cand_560;
   over_nat_543.stats.native = 575;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base_543, &over_nat_543));
}

TEST(RegisterCache, PostRaDeadCopiesForwardIntoMemoryAndAcrossFills)
{
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      auto hreg = [](unsigned r) { return agx_register(r, AGX_SIZE_16); };

      /* Dead copies into LOCAL_LOAD index, LOCAL_STORE data, DEVICE_LOAD index
       * (preserving .abs unsigned modifier), DEVICE_STORE data, and across an
       * unrelated STACK_LOAD should all forward cleanly and pack/transcode. */
      agx_index ll_dst = reg(60);
      ll_dst.channels_m1 = 1;
      agx_bitop_to(b, hreg(35), hreg(20), agx_zero(), UTIL_LUT2(a));
      agx_instr *ll = agx_local_load_to(
         b, ll_dst, agx_immediate(4), hreg(35), AGX_FORMAT_I32, 0x3);

      agx_bitop_to(b, reg(36), reg(22), agx_zero(), UTIL_LUT2(a));
      agx_instr *ls = agx_local_store(
         b, reg(36), agx_immediate(8), hreg(20), AGX_FORMAT_I32, 0x1);

      agx_bitop_to(b, reg(38), reg(24), agx_zero(), UTIL_LUT2(a));
      agx_stack_load_to(b, reg(50), agx_immediate(0), AGX_FORMAT_I32, 0x1);
      agx_index idx = reg(38);
      idx.abs = true;
      agx_instr *dl = agx_device_load_to(
         b, reg(52), agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 0x1, 0,
         0);

      agx_bitop_to(b, reg(40), reg(26), agx_zero(), UTIL_LUT2(a));
      agx_instr *ds = agx_device_store(
         b, reg(40), agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
         AGX_FORMAT_I32, 0x1, 0, 0);

      /* Safety guard: DEVICE_LOAD register index must remain even-aligned, so
       * forwarding from odd half r21 (half 21) into r42 must be refused. */
      agx_bitop_to(b, hreg(42), hreg(21), agx_zero(), UTIL_LUT2(a));
      agx_instr *dl_odd = agx_device_load_to(
         b, reg(54), agx_uniform(0, AGX_SIZE_64), hreg(42), AGX_FORMAT_I32,
         0x1, 0, 0);

      /* Safety guard: LOCAL_LOAD whose dest overlaps copy source must not
       * forward. */
      agx_bitop_to(b, hreg(44), hreg(56), agx_zero(), UTIL_LUT2(a));
      agx_instr *ll_overlap = agx_local_load_to(
         b, reg(56), agx_immediate(4), hreg(44), AGX_FORMAT_I32, 0x1);

      agx_fadd_to(b, reg(70), reg(60), reg(62));
      agx_fadd_to(b, reg(72), reg(50), reg(52));
      agx_fadd_to(b, reg(74), reg(54), reg(56));
      agx_fadd_to(b, reg(76), reg(70), reg(72));
      agx_fadd_to(b, reg(78), reg(76), reg(74));
      agx_stop(b);

      agx_compute_register_cache(b->shader);
      EXPECT_EQ(agx_opt_postra_dead_copies(b->shader), 4u);
      EXPECT_EQ(ll->src[1].value, 20u);
      EXPECT_EQ(ls->src[0].value, 22u);
      EXPECT_EQ(dl->src[1].value, 24u);
      EXPECT_TRUE(dl->src[1].abs);
      EXPECT_EQ(ds->src[0].value, 26u);
      EXPECT_EQ(dl_odd->src[1].value, 42u);
      EXPECT_EQ(ll_overlap->src[1].value, 44u);

      agx_compute_register_cache(b->shader);
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "AGX3 pack failed: " << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      if (chip == AGX_CHIP_G18G) {
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << (why ? why : "unknown");
      }
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, RedundantCopiesAcrossSafeTextureOps)
{
   /* Plain 2D TEXTURE_LOAD and non-scratch 2D TEXTURE_SAMPLE write only their
    * explicit destination registers on AGX3, so redundant physical copies of
    * unrelated registers (such as bindless descriptor high-word zero) are
    * eliminated across them, while CUBE samples and 2D_MS_ARRAY loads still
    * reset the physical-copy table. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_mov_imm_to(b, reg(20), 0u);
      agx_bitop_to(b, reg(10), reg(20), agx_zero(), UTIL_LUT2(a));
      agx_texture_load_to(b, reg(12), reg(0), agx_immediate(0),
                          agx_immediate(0), reg(10), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                          false, false);
      /* Redundant copy across safe 2D TEXTURE_LOAD: must be removed. */
      agx_instr *dup_after_load =
         agx_bitop_to(b, reg(10), reg(20), agx_zero(), UTIL_LUT2(a));
      agx_texture_sample_to(b, reg(14), reg(0), agx_immediate(0),
                            agx_immediate(0), reg(10), agx_immediate(0),
                            agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1,
                            false, false, false, AGX_GATHER_NONE, false);
      /* Redundant copy across safe 2D TEXTURE_SAMPLE: must be removed. */
      agx_instr *dup_after_sample =
         agx_bitop_to(b, reg(10), reg(20), agx_zero(), UTIL_LUT2(a));

      /* Contrasting 1: CUBE sample may clobber scratch GPRs -> must keep. */
      agx_texture_sample_to(b, reg(16), reg(0), agx_immediate(0),
                            agx_immediate(0), reg(10), agx_immediate(0),
                            agx_null(), AGX_DIM_CUBE, AGX_LOD_MODE_AUTO_LOD,
                            0x1, false, false, false, AGX_GATHER_NONE, false);
      agx_instr *after_cube =
         agx_bitop_to(b, reg(10), reg(20), agx_zero(), UTIL_LUT2(a));

      /* Contrasting 2: 2D_MS_ARRAY load may clobber scratch GPRs -> must keep. */
      agx_texture_load_to(b, reg(18), reg(0), agx_immediate(0),
                          agx_immediate(0), reg(10), agx_immediate(0),
                          agx_null(), AGX_DIM_2D_MS_ARRAY,
                          AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      agx_instr *after_ms_array =
         agx_bitop_to(b, reg(10), reg(20), agx_zero(), UTIL_LUT2(a));

      agx_unit_test(b, reg(10));
      agx_unit_test(b, reg(12));
      agx_unit_test(b, reg(14));
      agx_unit_test(b, reg(16));
      agx_unit_test(b, reg(18));
      agx_stop(b);

      agx_opt_register_cache(b->shader);

      bool saw_dup_load = false, saw_dup_sample = false;
      bool saw_cube = false, saw_ms_array = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I == dup_after_load)
            saw_dup_load = true;
         if (I == dup_after_sample)
            saw_dup_sample = true;
         if (I == after_cube)
            saw_cube = true;
         if (I == after_ms_array)
            saw_ms_array = true;
      }
      EXPECT_FALSE(saw_dup_load);
      EXPECT_FALSE(saw_dup_sample);
      EXPECT_TRUE(saw_cube);
      EXPECT_TRUE(saw_ms_array);
   }
}

TEST(RegisterCache, PostraBackwardLoadCoalescing)
{
   /* 1. Sync loads (GET_SR) coalesce unconditionally even when live-out;
    *    async loads (STACK_LOAD) coalesce only when an in-block wait-carrying
    *    scalar ALU consumer retires the wait without an intervening async op;
    *    live-out async loads and producers that read copy_dst stay intact. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;

      /* Sync producer (GET_SR) -> dead copy, live-out: MUST coalesce to r4. */
      agx_instr *sr =
         agx_get_sr_to(b, reg(2), AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_bitop_to(b, reg(4), reg(2), agx_zero(), UTIL_LUT2(a));

      /* Async producer (STACK_LOAD) -> dead copy -> scalar ALU: MUST coalesce to r8. */
      agx_instr *sl_alu =
         agx_stack_load_to(b, reg(6), agx_immediate(0), AGX_FORMAT_I32, 1);
      agx_bitop_to(b, reg(8), reg(6), agx_zero(), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(8), reg(4), 0);

      /* Contrasting 1: Async producer -> dead copy -> block exit (stop):
       * MUST NOT coalesce (would force a wait carrier at block exit). */
      agx_instr *sl_exit =
         agx_stack_load_to(b, reg(12), agx_immediate(4), AGX_FORMAT_I32, 1);
      agx_bitop_to(b, reg(14), reg(12), agx_zero(), UTIL_LUT2(a));

      /* Contrasting 2: Async producer -> dead copy -> intervening barrier
       * -> scalar ALU: MUST NOT coalesce or forward across the barrier. */
      agx_instr *sl_inter =
         agx_stack_load_to(b, reg(16), agx_immediate(8), AGX_FORMAT_I32, 1);
      agx_bitop_to(b, reg(18), reg(16), agx_zero(), UTIL_LUT2(a));
      agx_threadgroup_barrier(b);
      agx_iadd_to(b, reg(22), reg(18), reg(10), 0);

      agx_stack_store(b, reg(10), agx_immediate(16), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(14), agx_immediate(20), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(22), agx_immediate(24), AGX_FORMAT_I32, 1);
      agx_stop(b);

      agx_compute_register_cache(b->shader);
      EXPECT_EQ(agx_opt_postra_dead_copies(b->shader), 2u);
      EXPECT_EQ(sr->dest[0].value, 4u);
      EXPECT_EQ(sl_alu->dest[0].value, 8u);
      EXPECT_EQ(sl_exit->dest[0].value, 12u);
      EXPECT_EQ(sl_inter->dest[0].value, 16u);

      agx_compute_register_cache(b->shader);
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "AGX3 pack failed: " << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      if (chip == AGX_CHIP_G18G) {
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << (why ? why : "unknown");
      }
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, DeadRaStackStoreEliminationAndCompaction)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->spill_base_B = 4;
      b->shader->scratch_size_B = 16;

      /* Slot #0 belongs to NIR scratch (< spill_base_B) and must never be
       * deleted or relocated even with no reader. */
      agx_instr *nir_st =
         agx_stack_store(b, reg(0), agx_immediate(0), AGX_FORMAT_I32, 1);

      /* Slot #4 is an RA spill slot whose only reader is forwarded to a
       * register by agx_opt_register_cache(), leaving the store dead. */
      agx_stack_store(b, reg(2), agx_immediate(4), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(4), agx_immediate(4), AGX_FORMAT_I32, 1);

      /* Slot #8 is a dead RA spill slot with zero readers. */
      agx_stack_store(b, reg(6), agx_immediate(8), AGX_FORMAT_I32, 1);

      /* Slot #12 stays live across a barrier and should compact down to #4. */
      agx_instr *live_st =
         agx_stack_store(b, reg(4), agx_immediate(12), AGX_FORMAT_I32, 1);
      agx_threadgroup_barrier(b);
      agx_instr *live_ld =
         agx_stack_load_to(b, reg(8), agx_immediate(12), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(10), reg(8), reg(0), 0);
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(agx_opt_dead_ra_stack_stores(b->shader), 2u);
      EXPECT_EQ(b->shader->scratch_size_B, 8u);
      EXPECT_EQ(nir_st->src[1].value, 0u);
      EXPECT_EQ(live_st->src[1].value, 4u);
      EXPECT_EQ(live_ld->src[0].value, 4u);

      agx_compute_register_cache(b->shader);
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "AGX3 pack failed: " << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      if (chip == AGX_CHIP_G18G) {
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << (why ? why : "unknown");
      }
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, DeadRaStackStoreDynamicOffsetBailout)
{
   Shader s;
   agx_device_key_set_target(&s.key.dev, AGX_CHIP_G17P);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->spill_base_B = 0;
   b->shader->scratch_size_B = 8;

   /* With spill_base_B == 0, a dynamic stack load may alias any slot, so the
    * pass must bail out conservatively and preserve both the store and size. */
   agx_stack_store(b, reg(2), agx_immediate(4), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(4), reg(0), AGX_FORMAT_I32, 1);
   agx_stop(b);

   EXPECT_EQ(agx_opt_dead_ra_stack_stores(b->shader), 0u);
   EXPECT_EQ(b->shader->scratch_size_B, 8u);
}

TEST(RegisterCache, DeadRaStackStoreCfgLivenessReusedSlot)
{
   Shader s;
   agx_device_key_set_target(&s.key.dev, AGX_CHIP_G17P);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->spill_base_B = 0;
   b->shader->scratch_size_B = 4;

   /* Block 0: live range 1 stores to slot #0 and its intra-block load is
    * forwarded by agx_opt_register_cache(), leaving store 1 intact because
    * agx_opt_register_cache() is block-local. Block 1 then overwrites slot #0
    * for a disjoint live range before reloading it across a barrier. Cross-
    * block backward byte-liveness proves store 1 is dead even though slot #0
    * still has a reader in block 1. */
   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b1 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);

   b->cursor = agx_after_block(b0);
   agx_stack_store(b, reg(2), agx_immediate(0), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(4), agx_immediate(0), AGX_FORMAT_I32, 1);
   agx_iadd_to(b, reg(6), reg(4), reg(2), 0);

   b->cursor = agx_after_block(b1);
   agx_instr *live_st =
      agx_stack_store(b, reg(6), agx_immediate(0), AGX_FORMAT_I32, 1);
   agx_threadgroup_barrier(b);
   agx_instr *live_ld =
      agx_stack_load_to(b, reg(8), agx_immediate(0), AGX_FORMAT_I32, 1);
   agx_iadd_to(b, reg(10), reg(8), reg(6), 0);
   agx_stop(b);

   agx_opt_register_cache(b->shader);
   EXPECT_EQ(agx_opt_dead_ra_stack_stores(b->shader), 1u);
   EXPECT_EQ(b->shader->scratch_size_B, 4u);

   unsigned stores = 0, loads = 0;
   bool saw_live_st = false, saw_live_ld = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_STACK_STORE) {
         stores++;
         if (I == live_st)
            saw_live_st = true;
      } else if (I->op == AGX_OPCODE_STACK_LOAD) {
         loads++;
         if (I == live_ld)
            saw_live_ld = true;
      }
   }
   EXPECT_EQ(stores, 1u);
   EXPECT_EQ(loads, 1u);
   EXPECT_TRUE(saw_live_st);
   EXPECT_TRUE(saw_live_ld);
}

TEST(RegisterCache, DeadRaStackStoreSkipsAgx2AndRespectsFusedBreakTarget)
{
   /* AGX2 runs agx_insert_waits() before agx_opt_register_cache(), so
    * agx_opt_dead_ra_stack_stores() must not delete STACK_STORE on AGX2. */
   {
      Shader s;
      agx_device_key_set_target(&s.key.dev, AGX_CHIP_G13G);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->spill_base_B = 0;
      b->shader->scratch_size_B = 4;

      agx_block *b0 = agx_start_block(b->shader);
      b->cursor = agx_after_block(b0);
      agx_stack_store(b, reg(2), agx_immediate(0), AGX_FORMAT_I32, 1);
      agx_stop(b);

      EXPECT_EQ(agx_opt_dead_ra_stack_stores(b->shader), 0u);
      EXPECT_EQ(b->shader->scratch_size_B, 4u);
   }

   /* On AGX3, a fused BREAK_IF_ICMP transfers control to I->target even without
    * a direct CFG edge from the current block; a STACK_STORE preceding it must
    * stay live when the break target loads that slot. */
   {
      Shader s;
      agx_device_key_set_target(&s.key.dev, AGX_CHIP_G17P);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->spill_base_B = 0;
      b->shader->scratch_size_B = 4;

      agx_block *b0 = agx_start_block(b->shader);
      agx_block *b_fall = agx_test_block(b->shader);
      agx_block *b_break = agx_test_block(b->shader);
      agx_block_add_successor(b0, b_fall);

      b->cursor = agx_after_block(b0);
      agx_stack_store(b, reg(2), agx_immediate(0), AGX_FORMAT_I32, 1);
      agx_break_if_icmp(b, reg(4), reg(6), 1, false, AGX_ICOND_UEQ, b_break);

      b->cursor = agx_after_block(b_fall);
      agx_stop(b);

      b->cursor = agx_after_block(b_break);
      agx_stack_load_to(b, reg(8), agx_immediate(0), AGX_FORMAT_I32, 1);
      agx_stop(b);

      EXPECT_EQ(agx_opt_dead_ra_stack_stores(b->shader), 0u);
      EXPECT_EQ(b->shader->scratch_size_B, 4u);
   }
}

/* A register that is only read again far away does not stay in the cache. */
TEST(RegisterCacheWindow, DistantReadIsNotCachedOnAgx2)
{
   for (unsigned between : {2u, 20u}) {
      Shader s(AGX_ISA_ENCODING_AGX2);
      agx_builder *b = s.b;
      agx_start_block(b->shader);

      agx_instr *first = agx_iadd_to(b, reg(2), reg(0), agx_immediate(1), 0);
      for (unsigned i = 0; i < between; ++i)
         agx_iadd_to(b, reg(4), reg(6), agx_immediate(i), 0);
      agx_iadd_to(b, reg(8), reg(0), agx_immediate(1), 0);

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(first->src[0].cache, between < 8) << between;
   }
}

/* r0l counts nested control flow on AGX2. Nothing reads it by name after a break
 * out of several levels, but control flow still needs it. */
TEST(DivergentLastUse, KeepsNestingCounterOnAgx2)
{
   for (bool any_cf : {true, false}) {
      Shader s(AGX_ISA_ENCODING_AGX2);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_ = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);
      agx_block_add_successor(entry, then_);
      agx_block_add_successor(entry, merge);
      agx_block_add_successor(then_, merge);
      then_->cf_divergent = true;
      b->shader->any_cf = any_cf;

      b->cursor = agx_after_block(then_);
      agx_index r0l = agx_register(0, AGX_SIZE_16);
      agx_instr *sel =
         agx_icmpsel_to(b, r0l, agx_register(4, AGX_SIZE_16), agx_zero(),
                        agx_immediate(2), r0l, AGX_ICOND_UEQ);
      b->cursor = agx_after_block(merge);
      agx_unit_test(b, reg(8));

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(sel->src[3].discard, !any_cf);
   }
}

TEST(RegisterCache, PostRaDeadCopiesForwardDestOverlappingAndZext16)
{
   /* 1. In-place ALU update consuming a dead copy (`r4 = mov1 r2; r4 = iadd
    * r4.discard, r6` -> `r4 = iadd r2, r6`) forwards across all AGX3 targets. */
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_bitop_to(b, reg(4), reg(2), agx_zero(), UTIL_LUT2(a));
      agx_instr *add = agx_iadd_to(b, reg(4), reg(4), reg(6), 0);
      agx_unit_test(b, reg(4));
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(agx_opt_postra_dead_copies(b->shader), 1u);
      agx_compute_register_cache(b->shader);
      EXPECT_EQ(add->src[0].value, 2u);
      EXPECT_EQ(add->dest[0].value, 4u);
   }

   /* 2. Divergent inactive protection: when r4 is in the inactive set, an
    * in-place update `r4 = mov1 r2; r4 = iadd r4, r6` must not mark r4.discard
    * and must keep the copy intact. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_blk = agx_test_block(b->shader);
      agx_block *else_blk = agx_test_block(b->shader);
      agx_block *join_blk = agx_test_block(b->shader);
      then_blk->cf_divergent = true;
      else_blk->cf_divergent = true;
      agx_block_add_successor(entry, then_blk);
      agx_block_add_successor(entry, else_blk);
      agx_block_add_successor(then_blk, join_blk);
      agx_block_add_successor(else_blk, join_blk);

      b->cursor = agx_after_block(entry);
      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);

      b->cursor = agx_after_block(then_blk);
      agx_bitop_to(b, reg(4), reg(2), agx_zero(), UTIL_LUT2(a));
      agx_instr *then_add = agx_iadd_to(b, reg(4), reg(4), reg(6), 0);

      b->cursor = agx_after_block(else_blk);
      agx_iadd_to(b, reg(8), reg(4), reg(2), 0);

      b->cursor = agx_after_block(join_blk);
      agx_unit_test(b, reg(8));
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      EXPECT_EQ(agx_opt_postra_dead_copies(b->shader), 0u);
      EXPECT_EQ(then_add->src[0].value, 4u);
   }

   /* 3. G18G (AGX3D) chained 16-bit copy -> 16->32 zero-extending mov1 ->
    * 16-bit BITOP collapses both moves and packs cleanly; non-AGX3D keeps
    * the zext16 mov1 while still collapsing the 16-bit copy into it. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      Shader s;
      agx_device_key_set_target(&s.key.dev, chip);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_index r1h = agx_register(3, AGX_SIZE_16);
      agx_index r4l = agx_register(8, AGX_SIZE_16);
      agx_index r4 = agx_register(8, AGX_SIZE_32);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_index r7l = agx_register(14, AGX_SIZE_16);
      agx_index r8l = agx_register(16, AGX_SIZE_16);
      agx_index r9 = agx_register(18, AGX_SIZE_32);

      /* Chain 1: r4l = mov1 r1h; r4 = mov1 r4l.discard; r7l = and r4.discard, r6l */
      agx_bitop_to(b, r4l, r1h, agx_zero(), UTIL_LUT2(a));
      agx_instr *zext1 = agx_bitop_to(b, r4, r4l, agx_zero(), UTIL_LUT2(a));
      agx_instr *and1 = agx_bitop_to(b, r7l, r4, r6l, UTIL_LUT2(a & b));

      /* Chain 2: r9 = mov1 r7l; r8l = and r9.discard, #0xff */
      agx_bitop_to(b, r9, r7l, agx_zero(), UTIL_LUT2(a));
      agx_instr *and2 =
         agx_bitop_to(b, r8l, r9, agx_immediate(0xff), UTIL_LUT2(a & b));

      /* Guard: 32-bit BITOP consumer must keep its 16->32 zext16 mov1. */
      agx_index r10 = agx_register(20, AGX_SIZE_32);
      agx_index r11 = agx_register(22, AGX_SIZE_32);
      agx_bitop_to(b, r10, r8l, agx_zero(), UTIL_LUT2(a));
      agx_instr *and32 = agx_bitop_to(b, r11, r10, reg(2), UTIL_LUT2(a & b));

      b->shader->scratch_size_B = 4;
      agx_stack_store(b, r11, agx_immediate(0), AGX_FORMAT_I32, 1);
      agx_stop(b);

      agx_opt_register_cache(b->shader);
      const unsigned removed = agx_opt_postra_dead_copies(b->shader);
      agx_compute_register_cache(b->shader);

      if (chip == AGX_CHIP_G18G) {
         EXPECT_EQ(removed, 3u);
         EXPECT_EQ(and1->src[0].value, 3u);
         EXPECT_EQ(and1->src[0].size, AGX_SIZE_16);
         EXPECT_EQ(and2->src[0].value, 14u);
         EXPECT_EQ(and2->src[0].size, AGX_SIZE_16);
         EXPECT_EQ(and32->src[0].value, 20u);
         EXPECT_EQ(and32->src[0].size, AGX_SIZE_32);

         struct util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << "AGX3 pack failed: " << agx3_last_pack_refusal();
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << "AGX3D transcode failed at " << fail_off << ": "
            << (why ? why : "unknown");
         util_dynarray_fini(&bin);
      } else {
         /* Non-AGX3D collapses r4l->r4 (1 copy) but keeps both zext16 mov1s. */
         EXPECT_EQ(removed, 1u);
         EXPECT_EQ(zext1->src[0].value, 3u);
         EXPECT_EQ(and1->src[0].value, 8u);
         EXPECT_EQ(and1->src[0].size, AGX_SIZE_32);
         EXPECT_EQ(and2->src[0].value, 18u);
         EXPECT_EQ(and2->src[0].size, AGX_SIZE_32);
         EXPECT_EQ(and32->src[0].value, 20u);
      }
   }
}
