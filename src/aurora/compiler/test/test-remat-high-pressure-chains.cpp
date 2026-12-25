/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>
#include <vector>

static unsigned
count_ssa_uses_in_block(agx_block *blk, unsigned ssa)
{
   unsigned uses = 0;
   agx_foreach_instr_in_block(blk, I) {
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].value == ssa)
            uses++;
      }
   }
   return uses;
}

static unsigned
count_iadd_imm_in_block(agx_block *blk, unsigned imm)
{
   unsigned count = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_IADD && I->src[1].type == AGX_INDEX_IMMEDIATE &&
          I->src[1].value == imm)
         count++;
   }
   return count;
}

static agx_index
emit_load_burst(agx_builder *b, agx_index base, agx_index acc, unsigned count)
{
   std::vector<agx_index> vals;
   vals.reserve(count);
   for (unsigned i = 0; i < count; ++i) {
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, dst, base, agx_immediate((i % 32) * 4),
                         AGX_FORMAT_I32, 1, 0, false);
      vals.push_back(dst);
   }
   for (agx_index v : vals)
      acc = agx_iadd(b, acc, v, 0);
   return acc;
}

TEST(RematHighPressureChains, SingleUseChain)
{
   const enum agx_isa_encoding encodings[] = {
      AGX_ISA_ENCODING_AGX2,
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
   };

   for (enum agx_isa_encoding enc : encodings) {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = enc;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      /* 3-op single-use chain with a dead auxiliary constant def. */
      agx_index c = agx_mov_imm(&b, 32, 0x12345678u);
      agx_index s1 = agx_iadd(&b, root, agx_immediate(7), 0);
      agx_index s2 = agx_xor(&b, s1, c);
      agx_index derived = agx_iadd(&b, s2, agx_immediate(13), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *consumer = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc,
                                        derived, 0);
      agx_index out = agx_iadd(&b, consumer->dest[0], root, 0);
      agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(&b);

      agx_validate(ctx, "before single-use chain remat");
      ASSERT_EQ(count_ssa_uses_in_block(b0, derived.value), 1u);

      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after single-use chain remat");

      EXPECT_NE(consumer->src[1].value, derived.value);
      EXPECT_FALSE(consumer->src[1].kill);
      EXPECT_EQ(count_ssa_uses_in_block(b0, derived.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 7), 2u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 13), 2u);

      ralloc_free(mem);
   }
}

TEST(RematHighPressureChains, TiedSingleInstructionUses)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v2 = agx_iadd(&b, root, agx_immediate(5), 0);
   agx_index v3 = agx_iadd(&b, root, agx_immediate(9), 0);

   agx_index acc = emit_load_burst(&b, base, root, 48);

   /* Both operands reference v2 (use_count == 2 in one instruction). */
   agx_instr *tied2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), v2, v2, 0);
   /* All three operands reference v3 (use_count == 3 in one instruction). */
   agx_instr *tied3 =
      agx_ffma_to(&b, agx_temp(ctx, AGX_SIZE_32), v3, v3, v3);

   agx_index out = agx_iadd(&b, acc, tied2->dest[0], 0);
   out = agx_iadd(&b, out, tied3->dest[0], 0);
   out = agx_iadd(&b, out, root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before tied-use remat");
   ASSERT_EQ(count_ssa_uses_in_block(b0, v2.value), 2u);
   ASSERT_EQ(count_ssa_uses_in_block(b0, v3.value), 3u);

   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after tied-use remat");

   EXPECT_NE(tied2->src[0].value, v2.value);
   EXPECT_EQ(tied2->src[0].value, tied2->src[1].value);
   EXPECT_FALSE(tied2->src[0].kill);
   EXPECT_FALSE(tied2->src[1].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v2.value), 0u);

   EXPECT_NE(tied3->src[0].value, v3.value);
   EXPECT_EQ(tied3->src[0].value, tied3->src[1].value);
   EXPECT_EQ(tied3->src[0].value, tied3->src[2].value);
   EXPECT_FALSE(tied3->src[0].kill);
   EXPECT_FALSE(tied3->src[1].kill);
   EXPECT_FALSE(tied3->src[2].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v3.value), 0u);

   EXPECT_EQ(count_iadd_imm_in_block(b0, 5), 2u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 9), 2u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, MultiUsePrefixPreservedAndSuffixRewritten)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v = agx_iadd(&b, root, agx_immediate(19), 0);

   /* Immediate early use before any high-pressure region. */
   agx_instr *u0 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), root, v, 0);

   /* High-pressure burst between u0 and u1. */
   agx_index acc = emit_load_burst(&b, base, u0->dest[0], 48);

   /* Multiple suffix uses after the burst, including tied operands. */
   agx_instr *u1 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v, 0);
   agx_instr *u2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), v, v, 0);

   agx_index out = agx_iadd(&b, u1->dest[0], u2->dest[0], 0);
   out = agx_iadd(&b, out, root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before multi-use suffix remat");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after multi-use suffix remat");

   /* Prefix use stays on original v; every suffix use shares the clone. */
   EXPECT_EQ(u0->src[1].value, v.value);
   EXPECT_NE(u1->src[1].value, v.value);
   EXPECT_EQ(u2->src[0].value, u1->src[1].value);
   EXPECT_EQ(u2->src[1].value, u1->src[1].value);
   EXPECT_FALSE(u1->src[1].kill);
   EXPECT_FALSE(u2->src[0].kill);
   EXPECT_FALSE(u2->src[1].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v.value), 1u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 19), 2u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, MultiUseTwoGapsReinspection)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v = agx_iadd(&b, root, agx_immediate(11), 0);

   /* First high-pressure gap [def(v) .. u0]. */
   agx_index acc1 = emit_load_burst(&b, base, root, 40);
   agx_instr *u0 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc1, v, 0);

   /* Second, higher-pressure gap [u0 .. u1] selected first, triggering
    * re-inspection on shortened last_use[v] == pos(u0). */
   agx_index acc2 = emit_load_burst(&b, base, u0->dest[0], 56);
   agx_instr *u1 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc2, v, 0);
   agx_instr *u2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), u1->dest[0], v, 0);

   agx_index out = agx_iadd(&b, u2->dest[0], root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before multi-gap reinspection remat");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after multi-gap reinspection remat");

   /* Both gaps split: u1/u2 share one clone, u0 uses a distinct second clone,
    * and original v has zero remaining uses. */
   EXPECT_NE(u0->src[1].value, v.value);
   EXPECT_NE(u1->src[1].value, v.value);
   EXPECT_NE(u0->src[1].value, u1->src[1].value);
   EXPECT_EQ(u2->src[1].value, u1->src[1].value);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v.value), 0u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 11), 3u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, ControlFlowPinnedOutNotRewritten)
{
   /* Case 1: Live-out across a branch into successor block pins v in b0. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b1 = agx_test_block(ctx);
      agx_block_add_successor(b0, b1);

      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      agx_index v_pinned = agx_iadd(&b, root, agx_immediate(23), 0);
      agx_index v_local = agx_iadd(&b, root, agx_immediate(29), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *u_pinned =
         agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v_pinned, 0);
      agx_instr *u_local = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32),
                                       u_pinned->dest[0], v_local, 0);
      agx_index keep_root = agx_iadd(&b, u_local->dest[0], root, 0);
      agx_device_store(&b, keep_root, base, agx_immediate(128), AGX_FORMAT_I32,
                       1, 0, false);

      agx_builder b_succ = agx_init_builder(ctx, agx_after_block(b1));
      agx_device_store(&b_succ, v_pinned, base, agx_immediate(132),
                       AGX_FORMAT_I32, 1, 0, false);
      agx_stop(&b_succ);

      agx_validate(ctx, "before cross-block pinned remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after cross-block pinned remat");

      /* v_pinned is live-out to b1 so intra-block remat leaves u_pinned alone;
       * v_local is strictly intra-block single-use so it is rematerialized. */
      EXPECT_EQ(u_pinned->src[1].value, v_pinned.value);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 23), 1u);
      EXPECT_NE(u_local->src[1].value, v_local.value);
      EXPECT_EQ(count_ssa_uses_in_block(b0, v_local.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 29), 2u);

      ralloc_free(mem);
   }

   /* Case 2: Self-loop PHI back-edge pins v via live_out. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      agx_block *exit_blk = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit_blk);

      agx_builder eb = agx_init_builder(ctx, agx_after_block(entry));
      agx_index base = agx_preload(&eb, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&eb, agx_register(4, AGX_SIZE_32));
      agx_index init = agx_mov_imm(&eb, 32, 0);

      agx_builder lb = agx_init_builder(ctx, agx_after_block(loop));
      agx_instr *phi = agx_phi_to(&lb, agx_temp(ctx, AGX_SIZE_32), 2);
      agx_index v_loop = agx_iadd(&lb, root, agx_immediate(31), 0);
      phi->src[0] = init;
      phi->src[1] = v_loop;

      agx_index acc = emit_load_burst(&lb, base, phi->dest[0], 48);
      agx_instr *u_loop =
         agx_iadd_to(&lb, agx_temp(ctx, AGX_SIZE_32), acc, v_loop, 0);
      agx_index out = agx_iadd(&lb, u_loop->dest[0], root, 0);
      agx_device_store(&lb, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_if_icmp(&lb, out, agx_zero(), 1, AGX_ICOND_UEQ, false, exit_blk);

      agx_builder xb = agx_init_builder(ctx, agx_after_block(exit_blk));
      agx_stop(&xb);

      agx_validate(ctx, "before self-loop phi remat");
      EXPECT_FALSE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after self-loop phi remat");

      EXPECT_EQ(phi->src[1].value, v_loop.value);
      EXPECT_EQ(u_loop->src[1].value, v_loop.value);
      EXPECT_EQ(count_iadd_imm_in_block(loop, 31), 1u);

      ralloc_free(mem);
   }

   /* Case 3: Trailing control-flow instruction (after logical end) pins its
    * operand while allowing an unrelated single-use value before logical end
    * to rematerialize cleanly. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b1 = agx_test_block(ctx);
      agx_block *b2 = agx_test_block(ctx);
      agx_block_add_successor(b0, b1);
      agx_block_add_successor(b0, b2);

      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      agx_index v_branch = agx_iadd(&b, root, agx_immediate(37), 0);
      agx_index v_body = agx_iadd(&b, root, agx_immediate(41), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *u_body =
         agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v_body, 0);
      agx_index out = agx_iadd(&b, u_body->dest[0], root, 0);
      agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_instr *br =
         agx_if_icmp(&b, v_branch, agx_zero(), 1, AGX_ICOND_UEQ, false, b2);

      agx_builder b1b = agx_init_builder(ctx, agx_after_block(b1));
      agx_stop(&b1b);
      agx_builder b2b = agx_init_builder(ctx, agx_after_block(b2));
      agx_stop(&b2b);

      agx_validate(ctx, "before trailing-branch remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after trailing-branch remat");

      EXPECT_EQ(br->src[0].value, v_branch.value);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 37), 1u);
      EXPECT_NE(u_body->src[1].value, v_body.value);
      EXPECT_EQ(count_ssa_uses_in_block(b0, v_body.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 41), 2u);

      ralloc_free(mem);
   }
}

namespace {

/* Values computed in the entry block, live through a block that exceeds every
 * register budget, and first read in the block after it. */
class CrossBlockRemat : public testing::TestWithParam<enum agx_isa_encoding> {
 protected:
   void *mem = ralloc_context(NULL);
   agx_context *ctx = agx_test_builder(mem)->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   agx_block *entry = agx_start_block(ctx);
   agx_block *hot = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);
   agx_builder eb = agx_init_builder(ctx, agx_after_block(entry));
   agx_builder ab = agx_init_builder(ctx, agx_after_block(after));
   agx_index base, root, other;

   CrossBlockRemat()
   {
      key.dev.encoding = GetParam();
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_FRAGMENT;

      agx_block_add_successor(entry, hot);
      agx_block_add_successor(hot, after);

      base = agx_preload(&eb, agx_register(0, AGX_SIZE_64));
      root = agx_preload(&eb, agx_register(4, AGX_SIZE_32));
      other = agx_preload(&eb, agx_register(6, AGX_SIZE_32));

      agx_builder hb = agx_init_builder(ctx, agx_after_block(hot));
      agx_index acc = emit_load_burst(&hb, base, other, 140);
      agx_device_store(&hb, acc, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
   }

   ~CrossBlockRemat()
   {
      ralloc_free(mem);
   }

   agx_index saturated_add()
   {
      agx_instr *I = agx_fadd_to(&eb, agx_temp(ctx, AGX_SIZE_32), root,
                                 agx_immediate_f(1.0f));
      I->saturate = true;
      return I->dest[0];
   }

   agx_instr *def_in_after(agx_index v)
   {
      agx_foreach_instr_in_block(after, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value == v.value)
               return I;
         }
      }
      return NULL;
   }

   /* Ordinary instructions found past the logical end of the block. */
   unsigned misplaced()
   {
      unsigned count = 0;
      bool past_end = false;
      agx_foreach_instr_in_block(after, I) {
         past_end |= instr_after_logical_end(I);
         count += past_end && !instr_after_logical_end(I);
      }
      return count;
   }
};

TEST_P(CrossBlockRemat, LaterExportUse)
{
   /* The immediate operand is cloned with the add that reads it. */
   agx_index sat = saturated_add();
   agx_index sum = agx_iadd(&eb, root, agx_mov_imm(&eb, 32, 0x12345678u), 0);

   agx_index local = agx_iadd(&ab, other, agx_immediate(3), 0);
   agx_export(&ab, local, 0);
   agx_export(&ab, root, 2);
   agx_export(&ab, other, 4);
   agx_instr *sat_export = agx_export(&ab, sat, 6);
   agx_instr *sum_export = agx_export(&ab, sum, 8);

   agx_validate(ctx, "test setup");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));

   EXPECT_EQ(misplaced(), 0u);
   EXPECT_NE(sat_export->src[0].value, sat.value);
   EXPECT_NE(sum_export->src[0].value, sum.value);

   agx_instr *sat_clone = def_in_after(sat_export->src[0]);
   ASSERT_NE(sat_clone, nullptr);
   EXPECT_EQ(sat_clone->op, AGX_OPCODE_FADD);
   EXPECT_TRUE(sat_clone->saturate);
   EXPECT_EQ(sat_clone->src[0].value, root.value);

   agx_instr *sum_clone = def_in_after(sum_export->src[0]);
   ASSERT_NE(sum_clone, nullptr);
   EXPECT_EQ(sum_clone->op, AGX_OPCODE_IADD);
   agx_instr *imm_clone = def_in_after(sum_clone->src[1]);
   ASSERT_NE(imm_clone, nullptr);
   EXPECT_EQ(imm_clone->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(imm_clone->imm, 0x12345678u);

   agx_validate(ctx, "export remat");
}

TEST_P(CrossBlockRemat, OnlyExportsInBlock)
{
   agx_index sat = saturated_add();

   agx_export(&ab, root, 0);
   agx_export(&ab, other, 2);
   agx_instr *sat_export = agx_export(&ab, sat, 4);

   agx_validate(ctx, "test setup");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));

   EXPECT_EQ(misplaced(), 0u);
   EXPECT_NE(sat_export->src[0].value, sat.value);
   EXPECT_EQ(def_in_after(sat_export->src[0]), agx_first_instr(after));
   agx_validate(ctx, "export-only remat");
}

TEST_P(CrossBlockRemat, OrdinaryUseBeforeExport)
{
   agx_index sat = saturated_add();

   agx_index local = agx_iadd(&ab, other, agx_immediate(3), 0);
   agx_instr *use =
      agx_iadd_to(&ab, agx_temp(ctx, AGX_SIZE_32), local, sat, 0);
   agx_index last = agx_iadd(&ab, use->dest[0], root, 0);
   agx_export(&ab, last, 0);
   agx_instr *sat_export = agx_export(&ab, sat, 2);

   agx_validate(ctx, "test setup");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "ordinary-use remat");

   /* The clone stays right before the first use, and the export shares it. */
   EXPECT_NE(use->src[1].value, sat.value);
   EXPECT_EQ(def_in_after(use->src[1]), agx_prev_op(use));
   EXPECT_EQ(sat_export->src[0].value, use->src[1].value);
}

TEST_P(CrossBlockRemat, BranchUse)
{
   agx_block *then_block = agx_test_block(ctx);
   agx_block *exit_block = agx_test_block(ctx);
   agx_block_add_successor(after, then_block);
   agx_block_add_successor(after, exit_block);
   agx_block_add_successor(then_block, exit_block);

   agx_index sat = saturated_add();

   agx_index local = agx_iadd(&ab, other, root, 0);
   agx_device_store(&ab, local, base, agx_immediate(132), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_instr *branch = agx_if_icmp(&ab, sat, agx_zero(), 1, AGX_ICOND_UEQ,
                                   false, exit_block);
   agx_builder xb = agx_init_builder(ctx, agx_after_block(exit_block));
   agx_stop(&xb);

   agx_validate(ctx, "test setup");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "branch-use remat");

   EXPECT_NE(branch->src[0].value, sat.value);
   EXPECT_EQ(def_in_after(branch->src[0]), agx_prev_op(branch));
}

INSTANTIATE_TEST_SUITE_P(Encodings, CrossBlockRemat,
                         testing::Values(AGX_ISA_ENCODING_AGX2,
                                         AGX_ISA_ENCODING_AGX3B,
                                         AGX_ISA_ENCODING_AGX3C));

TEST(RematHighPressureChains, Agx2OccupancyRematGateEnforcesAllBounds)
{
   /* 128 halves (832 threads) -> 112 halves (896 threads):
    * occ_gain = 64 / 832 = 7.69%, so occ_gain / 2 = 3.85% (< 6.25%).
    * On 260 instrs, max overhead is floor(260 * 64 / 1664) = 10 instrs. */
   agx_shader_info base = {};
   base.nr_gprs = 128;
   base.stats.instrs = 260;
   base.stats.native = 260;
   base.device_loads = 8;
   base.shared_loads = 4;
   base.stats.texture_operations = 2;
   base.waits = 6;

   agx_shader_info cand = base;
   cand.nr_gprs = 112;
   cand.stats.instrs = 270;
   cand.stats.native = 270;
   EXPECT_TRUE(agx2_occupancy_remat_better(&base, &cand, 112));

   /* Exceeding occ_gain / 2 (11 > 10) must be rejected. */
   cand.stats.instrs = 271;
   cand.stats.native = 270;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.stats.instrs = 270;
   cand.stats.native = 271;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.stats.native = 270;

   /* Any spill, fill, or scratch must be rejected. */
   cand.stats.spills = 1;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.stats.spills = 0;
   cand.stats.fills = 1;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.stats.fills = 0;
   cand.scratch_size = 4;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.scratch_size = 0;

   /* Any increase in device_loads, shared_loads, texture_operations, or waits
    * must be rejected. */
   cand.device_loads = 9;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.device_loads = 8;
   cand.shared_loads = 5;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.shared_loads = 4;
   cand.stats.texture_operations = 3;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.stats.texture_operations = 2;
   cand.waits = 7;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   cand.waits = 6;

   /* Exceeding target or failing to lift an occupancy tier must be rejected. */
   cand.nr_gprs = 114;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 112));
   base.nr_gprs = 104;
   cand.nr_gprs = 96;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 96));

   /* 112 halves (896 threads) -> 104 halves (1024 threads):
    * occ_gain / 2 = 7.14% > 6.25%, so overhead is capped at 1/16 = 6.25%.
    * On 320 instrs, max overhead is 20 instrs. */
   base.nr_gprs = 112;
   base.stats.instrs = 320;
   base.stats.native = 320;
   cand = base;
   cand.nr_gprs = 104;
   cand.stats.instrs = 340;
   cand.stats.native = 340;
   EXPECT_TRUE(agx2_occupancy_remat_better(&base, &cand, 104));
   cand.stats.instrs = 341;
   EXPECT_FALSE(agx2_occupancy_remat_better(&base, &cand, 104));
}

TEST(RematHighPressureChains, Agx2OccupancyRematCapAllowsRematOnlyAluRepeat)
{
   /* With remat_slack_headroom and allow_remat_only_repeat enabled on AGX2,
    * an occupancy_remat_cap trial can evict and recompute pure source-covered
    * ALU values to fit a tighter static register cap with zero spills. */
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
      key.has_scratch = true;
      ctx->key = &key;
      ctx->stage = stage;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = stage;
      ctx->occupancy_remat_cap = 24;

      agx_index root = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index derived[4];
      for (unsigned i = 0; i < ARRAY_SIZE(derived); ++i)
         derived[i] = agx_iadd(b, root, agx_immediate(1 + i), 0);

      agx_index q[9];
      for (unsigned i = 0; i < ARRAY_SIZE(q); ++i)
         q[i] = agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
      for (unsigned i = 0; i < ARRAY_SIZE(q); ++i)
         agx_unit_test(b, q[i]);
      for (unsigned i = 0; i < ARRAY_SIZE(derived); ++i)
         agx_unit_test(b, derived[i]);
      agx_unit_test(b, root);
      agx_stop(b);

      agx_compute_liveness(ctx);
      ASSERT_GT(agx_calc_register_demand(ctx, true), 24u);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_LT(ctx->max_reg, 24u);
      EXPECT_EQ(ctx->scratch_size_B, 0u);
      unsigned stack_ops = 0;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD || I->op == AGX_OPCODE_STACK_STORE)
            stack_ops++;
      }
      EXPECT_EQ(stack_ops, 0u);
      ralloc_free(mem);
   }
}

} /* namespace */
