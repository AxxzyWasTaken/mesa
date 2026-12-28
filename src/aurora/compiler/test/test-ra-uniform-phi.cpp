/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx3_compose/agx3_decode.h"
#include "agx3_copy_core.h"
#include "agx_test.h"
#include "agx_test_check.h"
extern "C" {
#include "agx3_transcode.h"
#include "aurora/isa/disasm.h"
}

/* A phi reading the uniform file becomes a move from it on that edge. On G17P
 * the 16-bit uniform copy names only the lower 128 halves, so the phi must be
 * allocated there even when its other source sits above them. */

namespace {

/* entry -> {then, else} -> merge, with `live` 32-bit values live throughout and
 * a phi of `size` taking a uniform from `then`. The phi's other source is
 * defined in `else` after values that are dead by the merge, so it sits just
 * above the lower 128 halves while they are free again for the phi. Returns
 * the program. */
agx_context *
diamond(void *mem, agx_shader_key *key, enum agx_size size, unsigned live)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G17P;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then = agx_test_block(b->shader);
   agx_block *els = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then);
   agx_block_add_successor(entry, els);
   agx_block_add_successor(then, merge);
   agx_block_add_successor(els, merge);

   b->cursor = agx_after_block(entry);
   agx_index values[96];
   CHECK(live <= ARRAY_SIZE(values));
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   for (unsigned i = 0; i < live; ++i)
      values[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

   b->cursor = agx_after_block(els);
   agx_index scratch[4];
   for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
      scratch[i] = agx_mov_imm(b, 32, 0x2000 + i);
   /* And the free half beside the reserved r0l. */
   agx_index scratch16 = agx_mov_imm(b, 16, 0x30);
   agx_index other = agx_mov_imm(b, agx_size_align_16(size) * 16, 7);
   for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
      agx_unit_test(b, scratch[i]);
   agx_unit_test(b, scratch16);

   b->cursor = agx_after_block(merge);
   agx_index phi = agx_temp(b->shader, size);
   agx_instr *I = agx_phi_to(b, phi, 2);
   I->src[0] = agx_uniform(40, size);
   I->src[1] = other;
   agx_unit_test(b, phi);
   for (unsigned i = 0; i < live; ++i)
      agx_unit_test(b, values[i]);

   return b->shader;
}

/* The highest destination of a move from the uniform file, or -1. */
int
highest_uniform_move(agx_context *ctx, enum agx_size size)
{
   int highest = -1;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM &&
          I->dest[0].size == size)
         highest = MAX2(highest, (int)I->dest[0].value);
   }
   return highest;
}

/* entry -> header <-> latch, header -> exit, with a 2-way 32-bit phi swap
 * cycle (pa <-> pb) on the back-edge, `live` additional live-through 32-bit
 * values, and optionally a dead 32-bit value allocated and killed inside latch.
 */
agx_context *
phi_swap_loop(void *mem, agx_shader_key *key, unsigned live,
              bool with_dead_pair, agx_block **latch_out)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G17P;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(header, exit);

   b->cursor = agx_after_block(entry);
   agx_index a0 = agx_mov_imm(b, 32, 0x1111);
   agx_index b0 = agx_mov_imm(b, 32, 0x2222);
   agx_index values[96];
   CHECK(live <= ARRAY_SIZE(values));
   for (unsigned i = 0; i < live; ++i)
      values[i] = agx_mov_imm(b, 32, 0x1000 + i);

   b->cursor = agx_after_block(header);
   agx_index pa = agx_temp(b->shader, AGX_SIZE_32);
   agx_index pb = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_a = agx_phi_to(b, pa, 2);
   agx_instr *phi_b = agx_phi_to(b, pb, 2);
   phi_a->src[0] = a0;
   phi_a->src[1] = pb;
   phi_b->src[0] = b0;
   phi_b->src[1] = pa;
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);

   b->cursor = agx_after_block(latch);
   if (with_dead_pair) {
      /* Must depend on loop-varying values so agx_ra() does not hoist it to
       * entry and make it live-out across the back-edge. */
      agx_index dead = agx_iadd(b, pa, pb, 0);
      agx_unit_test(b, dead);
   }

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);
   for (unsigned i = 0; i < live; ++i)
      agx_unit_test(b, values[i]);

   *latch_out = latch;
   return b->shader;
}

unsigned
count_swaps(agx_context *ctx)
{
   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_SWAP)
         n++;
   }
   return n;
}

} // namespace

/* An undef source means that nothing reads the phi after that edge (see
 * agx_nir_mark_unobserved_phi_srcs), so the edge must stay empty. */
TEST(RAUniformPhi, UndefSourceNeedsNoMove)
{
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_context *ctx = diamond(mem, &key, size, 4);
      agx_instr *phi = NULL;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_PHI)
            phi = I;
      }
      ASSERT_NE(phi, nullptr);
      phi->src[0] = agx_undef(size);
      agx_validate(ctx, "phi with an undef source");

      agx_block *then = *util_dynarray_element(
         &agx_exit_block(ctx)->predecessors, agx_block *, 0);
      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      agx_foreach_instr_in_block(then, I)
         ADD_FAILURE() << "unexpected " << agx_opcodes_info[I->op].name;
      ralloc_free(mem);
   }
}

/* The one value such a phi can have stays where it is, although the phi web was
 * first given another register, which is free again at the phi. */
TEST(RAUniformPhi, UndefSourceAgreesWithTheOther)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B}) {
      SCOPED_TRACE(encoding);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = encoding;
      key.dev.chip =
         encoding == AGX_ISA_ENCODING_AGX2 ? AGX_CHIP_G13G : AGX_CHIP_G17P;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      /* entry -> {outer, skip}, outer -> {then, els} -> merge, and then
       * {merge, skip} -> exit */
      agx_block *entry = agx_start_block(b->shader);
      agx_block *outer = agx_test_block(b->shader);
      agx_block *then = agx_test_block(b->shader);
      agx_block *els = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);
      agx_block *skip = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(entry, outer);
      agx_block_add_successor(entry, skip);
      agx_block_add_successor(outer, then);
      agx_block_add_successor(outer, els);
      agx_block_add_successor(then, merge);
      agx_block_add_successor(els, merge);
      agx_block_add_successor(merge, exit);
      agx_block_add_successor(skip, exit);

      b->cursor = agx_after_block(entry);
      agx_index first = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

      /* first is still live here, so other cannot have its register */
      b->cursor = agx_after_block(els);
      agx_index other = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_Y);
      agx_unit_test(b, first);

      b->cursor = agx_after_block(merge);
      agx_index value = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, value, 2);
      phi->src[0] = agx_undef(AGX_SIZE_32);
      phi->src[1] = other;
      agx_unit_test(b, value);

      b->cursor = agx_after_block(exit);
      agx_index last = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *web = agx_phi_to(b, last, 2);
      web->src[0] = value;
      web->src[1] = first;
      agx_unit_test(b, last);
      agx_validate(b->shader, "phi with an undef source");

      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      agx_foreach_instr_in_block(then, I)
         ADD_FAILURE() << "unexpected " << agx_opcodes_info[I->op].name;
      agx_foreach_instr_in_block(els, I) {
         EXPECT_TRUE(I->op == AGX_OPCODE_GET_SR ||
                     I->op == AGX_OPCODE_UNIT_TEST)
            << "unexpected " << agx_opcodes_info[I->op].name;
      }
      ralloc_free(mem);
   }
}

/* G17P's 16-bit uniform copy reaches the upper file via copy.ep1 (10 B),
 * so a 16-bit uniform phi may allocate above half 128 without spilling. */
TEST(RAUniformPhi, HalfPhiFromUniformMayUseTheUpperFile)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_context *ctx = diamond(mem, &key, AGX_SIZE_16, 60);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);

   const int dest = highest_uniform_move(ctx, AGX_SIZE_16);
   ASSERT_GE(dest, 0) << "the phi's edge copy";
   EXPECT_GE(dest, (int)AGX3_COPY_REG16_DEST_HALVES);
   ralloc_free(mem);
}

/* G18G (AGX3D) uniform copies reach the full 256-half file via copy.ep0/ep1
 * at both 16-bit and 32-bit widths. */
TEST(RAUniformPhi, G18GUniformPhiMayUseTheUpperFile)
{
   for (enum agx_size size : {AGX_SIZE_16, AGX_SIZE_32}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_context *ctx = diamond(mem, &key, size, 60);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);

      const int dest = highest_uniform_move(ctx, size);
      ASSERT_GE(dest, 0) << "the phi's edge copy";
      EXPECT_GE(dest, (int)AGX3_COPY_REG16_DEST_HALVES);
      ralloc_free(mem);
   }
}

/* G17P's 32-bit uniform copy names every register, so such a phi keeps the
 * whole file. */
TEST(RAUniformPhi, WordPhiFromUniformMayUseTheUpperFile)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_context *ctx = diamond(mem, &key, AGX_SIZE_32, 60);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);

   const int dest = highest_uniform_move(ctx, AGX_SIZE_32);
   ASSERT_GE(dest, 0) << "the phi's edge copy";
   EXPECT_GE(dest, (int)AGX3_COPY_REG16_DEST_HALVES);
   ralloc_free(mem);
}

/* On AGX3B, a dead register pair within ctx->max_reg breaks a phi parallel-copy
 * swap cycle with 3 MOVs instead of an XOR-lowered SWAP without increasing the
 * shader's register count. */
TEST(RAUniformPhi, Agx3bPhiCycleUsesDeadPairTemp)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_block *latch = NULL;
   agx_context *ctx = phi_swap_loop(mem, &key, 0, true, &latch);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);
   EXPECT_EQ(count_swaps(ctx), 0u);
   EXPECT_EQ(ctx->max_reg, 7u);

   unsigned latch_reg_movs = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
          I->src[0].type == AGX_INDEX_REGISTER) {
         EXPECT_LE(I->dest[0].value + 1u, ctx->max_reg);
         latch_reg_movs++;
      }
   }
   EXPECT_EQ(latch_reg_movs, 3u);
   ralloc_free(mem);
}

/* Without a dead pair inside ctx->max_reg, AGX3B falls back to SWAP rather than
 * raising the register count; when the only dead pair lies above half 128 on
 * the 192-half AGX3B file, it is still found and used in-bounds. */
TEST(RAUniformPhi, Agx3bPhiCycleHighDeadPairAndNoDeadPairFallback)
{
   /* No dead pair: keep SWAP and do not grow ctx->max_reg. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_block *latch = NULL;
      agx_context *ctx = phi_swap_loop(mem, &key, 0, false, &latch);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(count_swaps(ctx), 1u);
      EXPECT_EQ(ctx->max_reg, 5u);
      ralloc_free(mem);
   }

   /* All pairs below 128 are live; the only dead pair is >= 128 and < 192. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_block *latch = NULL;
      agx_context *ctx = phi_swap_loop(mem, &key, 62, true, &latch);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(count_swaps(ctx), 0u);
      EXPECT_LT(ctx->max_reg, (unsigned)AGX3B_NUM_REGS);

      unsigned latch_reg_movs = 0;
      int highest_dest = -1;
      agx_foreach_instr_in_block(latch, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
             I->src[0].type == AGX_INDEX_REGISTER) {
            EXPECT_LE(I->dest[0].value + 1u, ctx->max_reg);
            highest_dest = MAX2(highest_dest, (int)I->dest[0].value);
            latch_reg_movs++;
         }
      }
      EXPECT_GE(latch_reg_movs, 3u);
      EXPECT_GE(highest_dest, (int)AGX3_COPY_REG16_DEST_HALVES);
      ralloc_free(mem);
   }
}

/* A 64-bit live-out occupies 4 consecutive half-registers, though
 * reg_to_ssa_out only records its base half. Ensure the dead-pair temp scan
 * accounts for full ncomps and never clobbers its upper 32-bit half. */
TEST(RAUniformPhi, Agx3bPhiCyclePreservesLiveOut64BitUpperHalf)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(header, exit);

   b->cursor = agx_after_block(entry);
   agx_index live64 = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index a0 = agx_mov_imm(b, 32, 0x1111);
   agx_index b0 = agx_mov_imm(b, 32, 0x2222);

   b->cursor = agx_after_block(header);
   agx_index pa = agx_temp(b->shader, AGX_SIZE_32);
   agx_index pb = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_a = agx_phi_to(b, pa, 2);
   agx_instr *phi_b = agx_phi_to(b, pb, 2);
   phi_a->src[0] = a0;
   phi_a->src[1] = pb;
   phi_b->src[0] = b0;
   phi_b->src[1] = pa;
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);
   agx_unit_test(b, live64);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(count_swaps(b->shader), 1u);
   EXPECT_EQ(b->shader->max_reg, 9u);
   ralloc_free(mem);
}

/* A spilled (RA_MEM) phi with one direct GPR source and one memory source
 * should still claim the memory source's scratch slot in the source-agreement
 * pre-pass before an earlier disagreeing phi steals it and forces an extra
 * memory-to-memory copy. */
TEST(RAUniformPhi, SpilledPhiAgreementIgnoresDirectGprSource)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   agx_index g0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index g1 = agx_preload(b, agx_register(10, AGX_SIZE_32));
   agx_index m0 = agx_temp(b->shader, AGX_SIZE_32);
   m0.memory = true;
   agx_index m1 = agx_temp(b->shader, AGX_SIZE_32);
   m1.memory = true;
   agx_mov_to(b, m0, g0);
   agx_mov_to(b, m1, g1);

   b->cursor = agx_after_block(then_blk);
   agx_index g_then = agx_mov_imm(b, 32, 0x1234);

   b->cursor = agx_after_block(merge);
   agx_index ma = agx_temp(b->shader, AGX_SIZE_32);
   ma.memory = true;
   agx_index mb = agx_temp(b->shader, AGX_SIZE_32);
   mb.memory = true;
   /* Earlier disagreeing phi wants m0 or m1; later phi has direct GPR + m0. */
   agx_instr *phi_a = agx_phi_to(b, ma, 2);
   phi_a->src[0] = m0;
   phi_a->src[1] = m1;
   agx_instr *phi_b = agx_phi_to(b, mb, 2);
   phi_b->src[0] = g_then;
   phi_b->src[1] = m0;

   agx_index out_a = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out_b = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, out_a, ma);
   agx_mov_to(b, out_b, mb);
   agx_unit_test(b, out_a);
   agx_unit_test(b, out_b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   /* With source-agreement pre-pass ignoring g_then, mb claims m0's slot and
    * ma takes m1's slot, so else_blk needs zero memory-to-memory copies. */
   unsigned else_stack_loads = 0;
   agx_foreach_instr_in_block(else_blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER &&
          I->src[0].memory)
         else_stack_loads++;
   }
   EXPECT_EQ(else_stack_loads, 0u);
   ralloc_free(mem);
}

/* On G18G, TEXTURE_LOAD and IMAGE_LOAD always stage their coordinates through
 * the seven-bit 128-half COPY bank, while only TEXTURE_SAMPLE requires direct
 * coordinate bases <= 60 (64-half bank). Keeping 12 live 3-component 2D-array
 * IMAGE_LOAD coordinates (72 halves > 64) must allocate cleanly below half 128
 * instead of failing RA against the 64-half sample-coordinate bank. */
TEST(RAUniformPhi, G18GImageLoadCoordsUse128HalfBank)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index handle = agx_mov_imm(b, 64, 0);
   agx_index coords[12];
   for (unsigned i = 0; i < ARRAY_SIZE(coords); ++i) {
      agx_index x = agx_iadd(b, seed, agx_immediate(i * 3 + 0), 0);
      agx_index y = agx_iadd(b, seed, agx_immediate(i * 3 + 1), 0);
      agx_index z = agx_iadd(b, seed, agx_immediate(i * 3 + 2), 0);
      coords[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *col = agx_collect_to(b, coords[i], 3);
      col->src[0] = x;
      col->src[1] = y;
      col->src[2] = z;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(coords); ++i) {
      agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *I = agx_image_load_to(
         b, dst, coords[i], agx_immediate(0), agx_uniform(0, AGX_SIZE_64),
         handle, agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
         AGX_LOD_MODE_AUTO_LOD, 15, false, false, false);
      I->mask = 15;
      agx_unit_test(b, dst);
   }

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_IMAGE_LOAD) {
         EXPECT_LE(I->src[0].value + 6u, 128u);
         loads++;
      }
   }
   EXPECT_EQ(loads, ARRAY_SIZE(coords));
   ralloc_free(mem);
}

/* On G18G, only unsplit direct-coordinate samples (immediate-descriptor 2D
 * constant-bias) must stay within the 64-half direct bank (base <= 60, 4-half
 * aligned) under > 64 live halves. Unsplit 2D_ARRAY stays < 128 (7-bit
 * PACK_SMPIR layer), while unsplit 2D LOD_MIN stages via wide COPY across the
 * full 256-half file. */
TEST(RAUniformPhi, G18GTextureSampleCoordsStayBelow64)
{
   /* 1. Direct-coord immediate-descriptor 2D AUTO_LOD_BIAS stays <= 64. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

      agx_index seed = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index live[40];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

      agx_index x = agx_iadd(b, seed, agx_immediate(100), 0);
      agx_index y = agx_iadd(b, seed, agx_immediate(101), 0);
      agx_index coord = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = x;
      col->src[1] = y;
      agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *S = agx_texture_sample_to(
         b, dst, coord, agx_immediate(0x3c00), agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_null(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD_BIAS, 15, false, false, false, AGX_GATHER_NONE,
         false);
      S->mask = 15;
      agx_unit_test(b, dst);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         agx_unit_test(b, live[i]);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);

      unsigned samples = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
            EXPECT_LE(I->src[0].value + 4u, 64u);
            EXPECT_EQ(I->src[0].value & 3u, 0u);
            samples++;
         }
      }
      EXPECT_EQ(samples, 1u);
      ralloc_free(mem);
   }

   /* 2. Staged 2D LOD_MIN is not pinned <= 64 and stays within the 256-half
    *    file without spilling even when > 64 halves are live across it. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

      agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_index live[40];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

      agx_index x = agx_iadd(b, seed, agx_immediate(100), 0);
      agx_index y = agx_iadd(b, seed, agx_immediate(101), 0);
      agx_index coord = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = x;
      col->src[1] = y;
      agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *S = agx_texture_sample_to(
         b, dst, coord, agx_immediate(0), agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 15,
         false, false, false, AGX_GATHER_NONE, false);
      S->mask = 15;
      agx_unit_test(b, dst);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         agx_unit_test(b, live[i]);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);

      unsigned samples = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
            EXPECT_LE(I->src[0].value + 4u, 256u);
            EXPECT_EQ(I->src[0].value & 1u, 0u);
            samples++;
         }
      }
      EXPECT_EQ(samples, 1u);
      ralloc_free(mem);
   }
}

/* End-to-end AGX3B RA + agx_lower_pseudo + agx3_pack_binary under > 128 live
 * halves: 32-bit/16-bit uniform MOVs (including high uniform bank >= 256) and
 * 16-bit/32-bit register copies allocate into high halves (>= 128) without
 * spilling and pack cleanly as native copy.ep1 (10 B) instructions. */
TEST(RAUniformPhi, Agx3bHighPressureCopiesAllocateAbove128AndPack)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   /* Keep 65 32-bit values live across the moves/copies (130 + r0 > 128 halves)
    * so all subsequent destinations must allocate in the upper bank (>= 128). */
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index live[65];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

   agx_index u32_mov = agx_mov(b, agx_uniform(300, AGX_SIZE_32));
   agx_index u16_mov = agx_mov(b, agx_uniform(305, AGX_SIZE_16));
   agx_index r16_copy = agx_mov(b, u16_mov);
   agx_index r32_copy = agx_mov(b, u32_mov);

   /* Keep every live value and copy destination alive past the copies so RA
    * cannot coalesce away the register copies or reuse low halves. */
   agx_unit_test(b, u32_mov);
   agx_unit_test(b, u16_mov);
   agx_unit_test(b, r16_copy);
   agx_unit_test(b, r32_copy);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      agx_unit_test(b, live[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_GE(b->shader->max_reg, AGX3_COPY_REG16_DEST_HALVES);
   EXPECT_LT(b->shader->max_reg, (unsigned)AGX3B_NUM_REGS);

   unsigned spills = 0;
   unsigned high_u32_movs = 0, high_u16_movs = 0;
   unsigned high_r16_movs = 0, high_r32_movs = 0;
   agx_foreach_instr_global_safe(b->shader, I) {
      if (I->op == AGX_OPCODE_STACK_LOAD || I->op == AGX_OPCODE_STACK_STORE)
         spills++;
      if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
          I->dest[0].value >= AGX3_COPY_REG16_DEST_HALVES) {
         if (I->src[0].type == AGX_INDEX_UNIFORM &&
             I->dest[0].size == AGX_SIZE_32)
            high_u32_movs++;
         else if (I->src[0].type == AGX_INDEX_UNIFORM &&
                  I->dest[0].size == AGX_SIZE_16)
            high_u16_movs++;
         else if (I->src[0].type == AGX_INDEX_REGISTER &&
                  I->dest[0].size == AGX_SIZE_16)
            high_r16_movs++;
         else if (I->src[0].type == AGX_INDEX_REGISTER &&
                  I->dest[0].size == AGX_SIZE_32)
            high_r32_movs++;
      }
      if (I->op == AGX_OPCODE_UNIT_TEST)
         agx_remove_instruction(I);
   }
   EXPECT_EQ(spills, 0u);
   EXPECT_GE(high_u32_movs, 1u);
   EXPECT_GE(high_u16_movs, 1u);
   EXPECT_GE(high_r16_movs, 1u);
   EXPECT_GE(high_r32_movs, 1u);

   agx_lower_pseudo(b->shader);

   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "AGX3B high-pressure copy pack failed: " << agx3_last_pack_refusal();
   ASSERT_GT(bin.size, 0u);

   /* Verify the packed instruction stream decodes cleanly and contains our
    * 10-byte copy.ep1 instructions with dest >= 128. */
   const uint8_t *code = static_cast<const uint8_t *>(bin.data);
   unsigned off = 0;
   unsigned decoded_ep1_high_copies = 0;
   uint64_t fields[AGX3_MAX_FIELDS];
   while (off < bin.size) {
      int32_t form = -1;
      unsigned ins_len = 0;
      for (unsigned try_len = 2; try_len <= 12 && off + try_len <= bin.size;
           try_len += 2) {
         form = agx3_decode(&agx3b_table, code + off, try_len, AGX3_MN_NONE,
                            fields);
         if (form >= 0) {
            ins_len = try_len;
            break;
         }
      }
      ASSERT_GE(form, 0) << "failed to decode instruction at offset " << off;
      if (agx3b_table.forms[form].mnemonic == AGX3_MN_copy &&
          agx3b_table.forms[form].ep == 1 && fields[9] == 2 &&
          fields[2] >= AGX3_COPY_REG16_DEST_HALVES) {
         EXPECT_EQ(ins_len, 10u);
         decoded_ep1_high_copies++;
      }
      off += ins_len;
   }
   EXPECT_GE(decoded_ep1_high_copies, 4u);
   ralloc_free(mem);
}

/* End-to-end AGX3D (G18G) RA + agx_lower_pseudo + agx3_pack_binary +
 * agx3_transcode_agx3d under > 128 live halves: 32-bit/16-bit uniform MOVs
 * (including high uniform bank >= 256) and 16-bit/32-bit register copies
 * allocate into high halves (>= 128) without spilling and transcode/decode
 * cleanly in agx3d_table. */
TEST(RAUniformPhi, Agx3dHighPressureCopiesAllocateAbove128AndTranscode)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index live[65];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

   agx_index u32_mov = agx_mov(b, agx_uniform(300, AGX_SIZE_32));
   agx_index u16_mov = agx_mov(b, agx_uniform(305, AGX_SIZE_16));
   agx_index r16_copy = agx_mov(b, u16_mov);
   agx_index r32_copy = agx_mov(b, u32_mov);

   agx_unit_test(b, u32_mov);
   agx_unit_test(b, u16_mov);
   agx_unit_test(b, r16_copy);
   agx_unit_test(b, r32_copy);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      agx_unit_test(b, live[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_GE(b->shader->max_reg, AGX3_COPY_REG16_DEST_HALVES);
   EXPECT_LT(b->shader->max_reg, (unsigned)AGX3D_NUM_REGS);

   unsigned spills = 0;
   unsigned high_u32_movs = 0, high_u16_movs = 0;
   unsigned high_r16_movs = 0, high_r32_movs = 0;
   agx_foreach_instr_global_safe(b->shader, I) {
      if (I->op == AGX_OPCODE_STACK_LOAD || I->op == AGX_OPCODE_STACK_STORE)
         spills++;
      if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
          I->dest[0].value >= AGX3_COPY_REG16_DEST_HALVES) {
         if (I->src[0].type == AGX_INDEX_UNIFORM &&
             I->dest[0].size == AGX_SIZE_32)
            high_u32_movs++;
         else if (I->src[0].type == AGX_INDEX_UNIFORM &&
                  I->dest[0].size == AGX_SIZE_16)
            high_u16_movs++;
         else if (I->src[0].type == AGX_INDEX_REGISTER &&
                  I->dest[0].size == AGX_SIZE_16)
            high_r16_movs++;
         else if (I->src[0].type == AGX_INDEX_REGISTER &&
                  I->dest[0].size == AGX_SIZE_32)
            high_r32_movs++;
      }
      if (I->op == AGX_OPCODE_UNIT_TEST)
         agx_remove_instruction(I);
   }
   EXPECT_EQ(spills, 0u);
   EXPECT_GE(high_u32_movs, 1u);
   EXPECT_GE(high_u16_movs, 1u);
   EXPECT_GE(high_r16_movs, 1u);
   EXPECT_GE(high_r32_movs, 1u);

   agx_lower_pseudo(b->shader);

   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "AGX3D high-pressure copy pack failed: " << agx3_last_pack_refusal();
   ASSERT_GT(bin.size, 0u);

   const char *why = NULL;
   unsigned fail_off = 0;
   ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
      << "AGX3D transcode failed at +0x" << std::hex << fail_off << ": "
      << (why ? why : "?");

   const uint8_t *code = static_cast<const uint8_t *>(bin.data);
   unsigned decoded_high_copies = 0;
   uint64_t fields[AGX3_MAX_FIELDS];
   for (size_t off = 0; off < bin.size;) {
      int ins_len = agx3d_instr_length(code + off, bin.size - off, nullptr);
      ASSERT_GT(ins_len, 0) << "invalid AGX3D length at offset " << off;
      int32_t form = agx3_decode(&agx3d_table, code + off, ins_len,
                                 AGX3_MN_NONE, fields);
      ASSERT_GE(form, 0) << "failed to decode AGX3D instruction at offset "
                         << off;
      if (agx3d_table.forms[form].mnemonic == AGX3_MN_copy &&
          fields[9] == 2 && fields[2] >= AGX3_COPY_REG16_DEST_HALVES) {
         decoded_high_copies++;
      }
      off += (size_t)ins_len;
   }
   EXPECT_GE(decoded_high_copies, 3u);
   ralloc_free(mem);
}

/* On AGX2 (M1), pick_phi_source_agreement(), pick_phi_edge_affinity(), and
 * pick_phi_unclaimed() keep agreeing and edge-affine phis in their incoming
 * registers instead of letting an earlier immediate-only phi steal the lowest
 * free register. */
TEST(RAUniformPhi, Agx2PhiCoalescingAvoidsRedundantEdgeCopies)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   agx_index v_same = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index v_other = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_Y);

   b->cursor = agx_after_block(then_blk);
   agx_index t_val = agx_iadd(b, v_other, agx_immediate(1), 0);

   b->cursor = agx_after_block(else_blk);
   agx_index e_val = agx_iadd(b, v_other, agx_immediate(2), 0);

   b->cursor = agx_after_block(merge);
   /* Place an affinity-free immediate phi FIRST in merge so that without
    * pick_phi_source_agreement()/pick_phi_unclaimed() it would steal v_same's
    * register and force register moves on both arms. */
   agx_index p_imm = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi0 = agx_phi_to(b, p_imm, 2);
   phi0->src[0] = agx_immediate(1);
   phi0->src[1] = agx_immediate(2);

   agx_index p_agree = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi1 = agx_phi_to(b, p_agree, 2);
   phi1->src[0] = v_same;
   phi1->src[1] = v_same;

   agx_index p_arm = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi2 = agx_phi_to(b, p_arm, 2);
   phi2->src[0] = t_val;
   phi2->src[1] = e_val;

   agx_unit_test(b, p_imm);
   agx_unit_test(b, p_agree);
   agx_unit_test(b, p_arm);
   agx_stop(b);

   agx_validate(b->shader, "agx2 phi coalescing setup");
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   /* Only MOV_IMM for p_imm is needed on each edge; p_agree and p_arm must
    * coalesce without any GPR->GPR MOV or SWAP on either arm. */
   unsigned gpr_edge_copies = 0;
   for (agx_block *arm : {then_blk, else_blk}) {
      agx_foreach_instr_in_block(arm, I) {
         if (I->op == AGX_OPCODE_MOV || I->op == AGX_OPCODE_SWAP)
            gpr_edge_copies++;
      }
   }
   EXPECT_EQ(gpr_edge_copies, 0u);
   ralloc_free(mem);
}
