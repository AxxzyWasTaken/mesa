/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <map>
#include <string>
#include <vector>
#include "util/ralloc.h"
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

/*
 * Scratch registers for the memory parallel copies of a spilled program.
 *
 * AGX3 keeps no register prefix for them. A phi edge that copies to memory
 * from anything but a GPR borrows a pair that is free there, or saves one
 * around the copies when RA filled the file.
 */

namespace {

struct edge_isa {
   enum agx_isa_encoding encoding;
   enum agx_chip chip;
   bool emit_agx3d;
};

const edge_isa agx3_isas[] = {
   {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, false},
   {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false},
   {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
};

class SpillEdgeScratch : public testing::TestWithParam<edge_isa> {
 protected:
   SpillEdgeScratch()
   {
      reset();
   }

   void reset()
   {
      ralloc_free(mem);
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key.dev.encoding = GetParam().encoding;
      key.dev.chip = GetParam().chip;
      key.dev.emit_agx3d = GetParam().emit_agx3d;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 1;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;
      b->shader->any_cf = true;
      b->shader->has_spill_pcopy_reserved = true;

      entry = agx_start_block(b->shader);
      then = agx_test_block(b->shader);
      els = agx_test_block(b->shader);
      merge = agx_test_block(b->shader);
      agx_block_add_successor(entry, then);
      agx_block_add_successor(entry, els);
      agx_block_add_successor(then, merge);
      agx_block_add_successor(els, merge);
   }

   ~SpillEdgeScratch()
   {
      ralloc_free(mem);
   }

   agx_index slot()
   {
      agx_index m = agx_temp(b->shader, AGX_SIZE_32);
      m.memory = true;
      return m;
   }

   agx_index stored(unsigned imm)
   {
      agx_index m = slot();
      agx_mov_to(b, m, agx_mov_imm(b, 32, imm));
      return m;
   }

   /* nr_live 32-bit values live across the diamond, and memory phis. With
    * rotate, then swaps the slots els keeps. With swap_gprs it also swaps the
    * first two values. */
   void build(unsigned nr_live, bool rotate, bool swap_gprs = false)
   {
      b->cursor = agx_after_block(entry);
      agx_index m0 = stored(0x1001), m1 = stored(0x1002);
      std::vector<agx_index> live;
      for (unsigned i = 0; i < nr_live; ++i)
         live.push_back(agx_iadd(b, agx_uniform(2 * (i % 32), AGX_SIZE_32),
                                 agx_immediate(1 + i / 32), 0));

      b->cursor = agx_after_block(merge);
      if (swap_gprs) {
         const agx_index v0 = live[0], v1 = live[1];
         for (unsigned i = 0; i < 2; ++i) {
            live[i] = agx_temp(b->shader, AGX_SIZE_32);
            agx_instr *phi = agx_phi_to(b, live[i], 2);
            phi->src[0] = i ? v0 : v1;
            phi->src[1] = i ? v1 : v0;
         }
      }
      agx_index p0 = slot(), p1 = slot();
      agx_index imm = agx_immediate(7);
      imm.size = AGX_SIZE_32;
      agx_instr *phi0 = agx_phi_to(b, p0, 2);
      phi0->src[0] = rotate ? m1 : imm;
      phi0->src[1] = m0;
      agx_instr *phi1 = agx_phi_to(b, p1, 2);
      phi1->src[0] = rotate ? m0 : m1;
      phi1->src[1] = m1;

      for (agx_index v : live)
         agx_unit_test(b, v);
      agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, r0, p0);
      agx_unit_test(b, r0);
      agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, r1, p1);
      agx_unit_test(b, r1);

      agx_compute_liveness(b->shader);
      agx_ra(b->shader);

      /* RA does this itself when it did the spilling */
      if (!b->shader->ra_failed)
         agx_lower_spill(b->shader);
   }

   /* Run the then edge on named values and return the registers and stack
    * bytes it changed. */
   void run_edge(std::map<unsigned, std::string> &regs,
                 std::map<unsigned, std::string> &stack)
   {
      auto get = [](std::map<unsigned, std::string> &m, const char *pre,
                    unsigned i) {
         auto it = m.find(i);
         return it != m.end() ? it->second : pre + std::to_string(i);
      };
      agx_foreach_instr_in_block(then, I) {
         switch (I->op) {
         case AGX_OPCODE_MOV_IMM:
            for (unsigned h = 0; h < 2; ++h)
               regs[I->dest[0].value + h] =
                  "imm" + std::to_string(I->imm) + "." + std::to_string(h);
            break;
         case AGX_OPCODE_MOV: {
            std::string v[2];
            ASSERT_EQ(I->src[0].type, AGX_INDEX_REGISTER);
            for (unsigned h = 0; h < 2; ++h)
               v[h] = get(regs, "r", I->src[0].value + h);
            for (unsigned h = 0; h < 2; ++h)
               regs[I->dest[0].value + h] = v[h];
            break;
         }
         case AGX_OPCODE_SWAP:
            for (unsigned h = 0; h < agx_size_align_16(I->src[0].size); ++h) {
               const unsigned x = I->src[0].value + h, y = I->src[1].value + h;
               const std::string vx = get(regs, "r", x), vy = get(regs, "r", y);
               regs[x] = vy;
               regs[y] = vx;
            }
            break;
         case AGX_OPCODE_STACK_STORE:
            for (unsigned h = 0; h < 2; ++h)
               stack[I->src[1].value + 2 * h] =
                  get(regs, "r", I->src[0].value + h);
            break;
         case AGX_OPCODE_STACK_LOAD:
            for (unsigned h = 0; h < 2; ++h)
               regs[I->dest[0].value + h] =
                  get(stack, "s", I->src[0].value + 2 * h);
            break;
         default:
            FAIL() << "unexpected instruction on the edge";
         }
      }
   }

   /* Registers the values read by merge's leading tests live in */
   std::vector<unsigned> live_registers(unsigned nr)
   {
      std::vector<unsigned> out;
      agx_foreach_instr_in_block(merge, I) {
         if (I->op == AGX_OPCODE_UNIT_TEST && out.size() < nr)
            out.push_back(I->src[0].value);
      }
      return out;
   }

   /* Byte offsets of the two phi slots */
   std::vector<unsigned> phi_slots()
   {
      std::vector<unsigned> out;
      agx_foreach_instr_in_block(merge, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            out.push_back(I->src[0].value);
      }
      return out;
   }

   /* Registers entry computes them in */
   std::vector<unsigned> entry_registers()
   {
      std::vector<unsigned> out;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_IADD)
            out.push_back(I->dest[0].value);
      }
      return out;
   }

   std::vector<unsigned> entry_slots()
   {
      std::vector<unsigned> out;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_STORE)
            out.push_back(I->src[1].value);
      }
      return out;
   }

   void check(unsigned nr_live, bool rotate, bool swap_gprs = false)
   {
      ASSERT_FALSE(b->shader->ra_failed);

      std::map<unsigned, std::string> regs, stack;
      run_edge(regs, stack);
      if (HasFatalFailure())
         return;

      const std::vector<unsigned> to = live_registers(nr_live);
      const std::vector<unsigned> from = entry_registers();
      ASSERT_EQ(to.size(), nr_live);
      ASSERT_EQ(from.size(), nr_live);
      for (unsigned i = 0; i < nr_live; ++i) {
         const unsigned src = from[swap_gprs && i < 2 ? 1 - i : i];
         for (unsigned h = 0; h < 2; ++h) {
            const std::string got = regs.count(to[i] + h)
                                       ? regs[to[i] + h]
                                       : "r" + std::to_string(to[i] + h);
            EXPECT_EQ(got, "r" + std::to_string(src + h));
         }
      }

      const std::vector<unsigned> phis = phi_slots(), srcs = entry_slots();
      ASSERT_EQ(phis.size(), 2u);
      ASSERT_EQ(srcs.size(), 2u);
      for (unsigned p = 0; p < 2; ++p) {
         for (unsigned h = 0; h < 2; ++h) {
            const unsigned at = phis[p] + 2 * h;
            const std::string want =
               !rotate && p == 0
                  ? "imm7." + std::to_string(h)
                  : "s" + std::to_string(srcs[rotate ? 1 - p : 1] + 2 * h);
            const std::string got =
               stack.count(at) ? stack[at] : "s" + std::to_string(at);
            EXPECT_EQ(got, want);
         }
      }
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            EXPECT_LE(I->src[1].value + 4, b->shader->scratch_size_B);
         }
      }
   }

   /* All that RA allocates, in whole vec4s, but the nesting counter's pair */
   unsigned file_pairs()
   {
      return (ROUND_DOWN_TO(agx_register_file_halves(&key.dev), 8) - 2) / 2;
   }

   void *mem = NULL;
   agx_builder *b;
   agx_shader_key key = {};
   agx_block *entry, *then, *els, *merge;
};

TEST_P(SpillEdgeScratch, BorrowsFreeRegister)
{
   build(4, false);
   check(4, false);

   /* Two spilled values, and no slot to save a register in */
   EXPECT_EQ(b->shader->scratch_size_B, 8u);
}

TEST_P(SpillEdgeScratch, SwapsSlotsThroughFreeRegisters)
{
   build(4, true);
   check(4, true);
   EXPECT_EQ(b->shader->scratch_size_B, 8u);
}

TEST_P(SpillEdgeScratch, SavesRegisterWhenFileIsFull)
{
   build(file_pairs(), false);
   check(file_pairs(), false);
   EXPECT_EQ(b->shader->scratch_size_B, 12u);
}

TEST_P(SpillEdgeScratch, SwapsSlotsWhenFileIsFull)
{
   build(file_pairs(), true);
   check(file_pairs(), true);
   EXPECT_EQ(b->shader->scratch_size_B, 16u);
}

TEST_P(SpillEdgeScratch, SwapsRegistersAndSlots)
{
   for (unsigned live : {4u, file_pairs()}) {
      SCOPED_TRACE(live);
      reset();
      build(live, true, true);
      check(live, true, true);
   }
}

/* An even max_reg with a 16-bit live-out leaves r+1 unused; borrowing that
 * pair in the nr_saved loop must still raise max_reg to r+1 so nr_gprs covers
 * both halves of the 32-bit save/copy/restore moves. */
TEST_P(SpillEdgeScratch, SavedHalfLiveOutBumpsMaxReg)
{
   const unsigned n32 = file_pairs() - 1;
   b->cursor = agx_after_block(entry);
   agx_index m0 = stored(0x2001);
   /* Occupy r0h (above the 16-bit nesting counter in r0l) so live16 lands at
    * the top even half r == 2 * file_pairs() (leaving r + 1 unused). */
   agx_index fill0h = agx_temp(b->shader, AGX_SIZE_16);
   agx_mov_imm_to(b, fill0h, 5);
   std::vector<agx_index> live32;
   for (unsigned i = 0; i < n32; ++i)
      live32.push_back(agx_iadd(b, agx_uniform(2 * (i % 32), AGX_SIZE_32),
                                agx_immediate(1 + i / 32), 0));
   agx_index live16 = agx_temp(b->shader, AGX_SIZE_16);
   agx_mov_imm_to(b, live16, 9);

   b->cursor = agx_after_block(merge);
   /* Rotate all 32-bit live values via GPR phis so every lower pair is touched
    * on the edge, leaving only the top pair (holding live16 in its even half
    * r == max_reg, with r+1 unused) available for nr_saved to borrow. */
   std::vector<agx_index> merged32(n32);
   for (unsigned i = 0; i < n32; ++i) {
      merged32[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, merged32[i], 2);
      phi->src[0] = live32[(i + 1) % n32];
      phi->src[1] = live32[i];
   }
   agx_index p0 = slot();
   agx_index imm = agx_immediate(7);
   imm.size = AGX_SIZE_32;
   agx_instr *mphi = agx_phi_to(b, p0, 2);
   mphi->src[0] = imm;
   mphi->src[1] = m0;

   for (agx_index v : merged32)
      agx_unit_test(b, v);
   agx_unit_test(b, fill0h);
   agx_unit_test(b, live16);
   agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, r0, p0);
   agx_unit_test(b, r0);

   agx_compute_liveness(b->shader);
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_lower_spill(b->shader);

   /* 4B for m0/p0 slot + 4B save slot proves the nr_saved path ran. */
   EXPECT_EQ(b->shader->scratch_size_B, 8u);

   unsigned highest_edge_half = 0;
   agx_foreach_instr_in_block(then, I) {
      agx_foreach_dest(I, d) {
         if (I->dest[d].type == AGX_INDEX_REGISTER) {
            unsigned end =
               I->dest[d].value + agx_size_align_16(I->dest[d].size) - 1;
            highest_edge_half = MAX2(highest_edge_half, end);
         }
      }
      agx_foreach_src(I, s) {
         if (I->src[s].type == AGX_INDEX_REGISTER) {
            unsigned end =
               I->src[s].value + agx_size_align_16(I->src[s].size) - 1;
            highest_edge_half = MAX2(highest_edge_half, end);
         }
      }
   }
   EXPECT_EQ(highest_edge_half, 2 * file_pairs() + 1);
   EXPECT_GE(b->shader->max_reg, highest_edge_half);
}

/* When every 32-bit pair is touched on a phi edge, emit_edge_copies() has no
 * free or savable pair and fails RA. Retrying with force_spill_pcopy_prefix
 * restores the reserved prefix at the full budget and succeeds without
 * cascading to smaller spill targets. */
TEST_P(SpillEdgeScratch, RetryUsesReservedPrefixWhenAllPairsTouched)
{
   for (bool force_prefix : {false, true}) {
      SCOPED_TRACE(force_prefix);
      reset();
      b->shader->force_spill_pcopy_prefix = force_prefix;

      const unsigned n32 = force_prefix ? file_pairs() - 4 : file_pairs();
      b->cursor = agx_after_block(entry);
      agx_index m0 = stored(0x3001);
      std::vector<agx_index> live32;
      for (unsigned i = 0; i < n32; ++i)
         live32.push_back(agx_iadd(b, agx_uniform(2 * (i % 32), AGX_SIZE_32),
                                   agx_immediate(1 + i / 32), 0));

      b->cursor = agx_after_block(merge);
      std::vector<agx_index> merged32(n32);
      for (unsigned i = 0; i < n32; ++i) {
         merged32[i] = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *phi = agx_phi_to(b, merged32[i], 2);
         phi->src[0] = live32[(i + 1) % n32];
         phi->src[1] = live32[i];
      }
      agx_index p0 = slot();
      agx_index imm = agx_immediate(7);
      imm.size = AGX_SIZE_32;
      agx_instr *mphi = agx_phi_to(b, p0, 2);
      mphi->src[0] = imm;
      mphi->src[1] = m0;

      for (agx_index v : merged32)
         agx_unit_test(b, v);
      agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, r0, p0);
      agx_unit_test(b, r0);

      agx_compute_liveness(b->shader);
      agx_ra(b->shader);
      if (!force_prefix) {
         EXPECT_TRUE(b->shader->ra_failed);
      } else {
         EXPECT_FALSE(b->shader->ra_failed);
         EXPECT_TRUE(agx_has_spill_pcopy_prefix(b->shader));
      }
   }
}

/* Any subsequent ra_budget_cut retry on AGX3 also keeps the reserved spill
 * parallel-copy prefix active instead of searching edges in emit_edge_copies(). */
TEST_P(SpillEdgeScratch, RaBudgetCutAlsoRestoresReservedPrefix)
{
   b->shader->ra_budget_cut = 16;
   EXPECT_TRUE(agx_has_spill_pcopy_prefix(b->shader));

   const unsigned cut_regs = ROUND_DOWN_TO(
      ROUND_DOWN_TO(agx_register_file_halves(&key.dev), 8) - 16, 16);
   const unsigned n32 = (cut_regs - 2 - AGX2_SPILL_PCOPY_PREFIX) / 2;
   b->cursor = agx_after_block(entry);
   agx_index m0 = stored(0x4001);
   std::vector<agx_index> live32;
   for (unsigned i = 0; i < n32; ++i)
      live32.push_back(agx_iadd(b, agx_uniform(2 * (i % 32), AGX_SIZE_32),
                                agx_immediate(1 + i / 32), 0));

   b->cursor = agx_after_block(merge);
   std::vector<agx_index> merged32(n32);
   for (unsigned i = 0; i < n32; ++i) {
      merged32[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, merged32[i], 2);
      phi->src[0] = live32[(i + 1) % n32];
      phi->src[1] = live32[i];
   }
   agx_index p0 = slot();
   agx_index imm = agx_immediate(7);
   imm.size = AGX_SIZE_32;
   agx_instr *mphi = agx_phi_to(b, p0, 2);
   mphi->src[0] = imm;
   mphi->src[1] = m0;

   for (agx_index v : merged32)
      agx_unit_test(b, v);
   agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, r0, p0);
   agx_unit_test(b, r0);

   agx_compute_liveness(b->shader);
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_lower_spill(b->shader);
}

/* End-to-end NIR compilation where 16-bit values occupy every register pair
 * across a spilling branch edge. The first attempt fails in emit_edge_copies(),
 * and the force_spill_pcopy_prefix retry compiles cleanly at the full register
 * budget instead of cascading down to reduced ra_budget_cut budgets. */
TEST_P(SpillEdgeScratch, CompileNirRetriesWithReservedPrefixOn16BitEdge)
{
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "AGX3 16-bit edge retry");
   nb.shader->info.workgroup_size[0] = 64;
   nb.shader->info.workgroup_size[1] = 1;
   nb.shader->info.workgroup_size[2] = 1;

   nir_def *in_addr = agx_test_load_preamble(&nb, 1, 64, 0);
   nir_def *lane64 = nir_u2u64(&nb, nir_load_local_invocation_index(&nb));

   const unsigned full_regs = ROUND_DOWN_TO(agx_register_file_halves(&key.dev), 8);
   const unsigned cut_regs = ROUND_DOWN_TO(full_regs - 16, 16);
   const unsigned n16 = full_regs + 4;

   std::vector<nir_def *> vals;
   vals.reserve(n16);
   nir_def *base = nir_iadd(&nb, in_addr, nir_imul_imm(&nb, lane64, n16 * 2));
   for (unsigned i = 0; i < n16; ++i) {
      nir_def *addr = nir_iadd_imm(&nb, base, i * 2);
      vals.push_back(nir_load_global(&nb, 1, 16, addr, .align_mul = 2));
   }

   /* Rotate all n16 16-bit values around a loop backedge so every live half on
    * the backedge is a non-identity phi operand (none free or savable), forcing
    * emit_edge_copies() to fail on the first attempt and retry with the
    * reserved prefix at the full register budget. */
   nir_block *preheader = nir_cursor_current_block(nb.cursor);
   nir_loop *loop = nir_push_loop(&nb);
   nir_block *header = nir_cursor_current_block(nb.cursor);

   std::vector<nir_phi_instr *> phi_instrs;
   std::vector<nir_def *> phis;
   phi_instrs.reserve(n16);
   phis.reserve(n16);
   for (unsigned i = 0; i < n16; ++i) {
      nir_phi_instr *phi = nir_phi_instr_create(nb.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 16);
      nir_phi_instr_add_src(phi, preheader, vals[i]);
      phi_instrs.push_back(phi);
      phis.push_back(&phi->def);
   }

   nir_break_if(&nb, nir_ieq_imm(&nb, phis[0], 0));
   nir_block *latch = nir_cursor_current_block(nb.cursor);
   for (unsigned i = 0; i < n16; ++i) {
      nir_phi_instr_add_src(phi_instrs[i], latch, phis[(i + 1) % n16]);
      nir_instr_insert(nir_before_block(header), &phi_instrs[i]->instr);
   }
   nir_pop_loop(&nb, loop);

   nir_def *acc = nir_imm_intN_t(&nb, 0, 16);
   for (unsigned i = 0; i < n16; ++i)
      acc = nir_iadd(&nb, acc, phis[i]);

   nir_def *out_addr = agx_test_load_preamble(&nb, 1, 64, 4);
   nir_store_global(&nb, acc, out_addr);

   agx_preprocess_nir(nb.shader);

   agx_shader_key compile_key = {};
   compile_key.dev.encoding = GetParam().encoding;
   compile_key.dev.chip = GetParam().chip;
   compile_key.dev.emit_agx3d = GetParam().emit_agx3d;
   compile_key.has_scratch = true;
   compile_key.no_preamble = true;
   compile_key.reserved_preamble = 8;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(nb.shader, &compile_key, &part);
   ASSERT_TRUE(ok);
   ASSERT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.scratch_size, 0u);
   /* Retry keeps the full register file instead of cascading to ra_budget_cut. */
   EXPECT_GT(part.info.nr_gprs, cut_regs);

   free(part.binary);
   ralloc_free(nb.shader);
}

INSTANTIATE_TEST_SUITE_P(AGX3, SpillEdgeScratch, testing::ValuesIn(agx3_isas));

/* Ten 32-bit values fit 24 halves, unless eight of them are kept free */
TEST(SpillReserve, OnlyAGX2KeepsPrefix)
{
   const edge_isa agx2 = {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false};
   std::vector<edge_isa> isas(agx3_isas, agx3_isas + ARRAY_SIZE(agx3_isas));
   isas.push_back(agx2);

   for (const edge_isa &isa : isas) {
      SCOPED_TRACE(isa.chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = isa.encoding;
      key.dev.chip = isa.chip;
      key.dev.emit_agx3d = isa.emit_agx3d;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      agx_index v[10];
      for (unsigned i = 0; i < ARRAY_SIZE(v); ++i)
         v[i] = agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
      for (agx_index x : v)
         agx_unit_test(b, x);

      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, false);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(b->shader->has_spill_pcopy_reserved,
                isa.encoding == AGX_ISA_ENCODING_AGX2);
      ralloc_free(mem);
   }
}

} // namespace
