/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"
#include "nir_builder.h"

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

static unsigned
count_local_loads_in_block(agx_block *blk)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_LOCAL_LOAD)
         n++;
   }
   return n;
}

TEST(RematHighPressureChains, ReadonlyLocalLoadLiveInLateUseAndLiveThrough)
{
   /* Case 1: Post-barrier read-only vec4 local_loads loaded in def_b whose
    * narrow u16 offset dies in def_b, consumed in disjoint late-use spans
    * inside a hot compute block U. Cloning into U drops peak demand to fit
    * target with zero extra shared loads when U is the sole use block. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15S;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 104;

      agx_block *b_prep = agx_start_block(ctx);
      agx_block *b_def = agx_test_block(ctx);
      agx_block *b_hot = agx_test_block(ctx);
      agx_block_add_successor(b_prep, b_def);
      agx_block_add_successor(b_def, b_hot);

      agx_builder pb = agx_init_builder(ctx, agx_after_block(b_prep));
      agx_index base = agx_preload(&pb, agx_register(0, AGX_SIZE_64));
      agx_index off = agx_preload(&pb, agx_register(4, AGX_SIZE_16));
      agx_index seed = agx_preload(&pb, agx_register(6, AGX_SIZE_32));
      agx_local_store(&pb, seed, off, agx_immediate(0), AGX_FORMAT_I32, 0x1);
      agx_threadgroup_barrier(&pb);

      /* def_b loads 6 vec4 local_loads (48 halves) from narrow u16 offset. */
      agx_builder db = agx_init_builder(ctx, agx_after_block(b_def));
      agx_index ch[6][4];
      for (unsigned k = 0; k < 6; ++k) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_local_load_to(&db, v, off, agx_immediate(k * 4), AGX_FORMAT_I32,
                           0xf);
         agx_instr *sp = agx_split(&db, 4, v);
         for (unsigned c = 0; c < 4; ++c) {
            ch[k][c] = agx_temp(ctx, AGX_SIZE_32);
            sp->dest[c] = ch[k][c];
         }
      }

      /* b_hot holds 36 live 32-bit values (72h) + 6 vec4s (48h) = >120h > 104h,
       * consuming the 6 vec4s one at a time in disjoint spans after ALU work. */
      agx_builder hb = agx_init_builder(ctx, agx_after_block(b_hot));
      agx_index live[36];
      for (unsigned i = 0; i < 36; ++i) {
         live[i] = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(&hb, live[i], base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 1, 0, false);
      }
      agx_index acc = seed;
      for (unsigned k = 0; k < 6; ++k) {
         for (unsigned j = 0; j < 6; ++j)
            acc = agx_fadd(&hb, acc, live[k * 6 + j]);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(&hb, acc, ch[k][c]);
      }
      agx_device_store(&hb, acc, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(&hb);

      agx_validate(ctx, "before readonly local_load live-in remat");
      ASSERT_EQ(count_local_loads_in_block(b_def), 6u);
      ASSERT_EQ(count_local_loads_in_block(b_hot), 0u);

      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after readonly local_load live-in remat");

      EXPECT_GT(count_local_loads_in_block(b_hot), 0u);
      EXPECT_LT(count_local_loads_in_block(b_def), 6u);
      /* Moved into sole consumer block: net added loads == 0. */
      EXPECT_EQ(count_local_loads_in_block(b_def) +
                   count_local_loads_in_block(b_hot),
                6u);
      EXPECT_EQ(info.remat_readonly_local_loads, 0u);

      ralloc_free(mem);
   }

   /* Case 2: Read-only local_load in b_def live-through a hot intermediate
    * block b_hot into consumer block b_use (with partial use in b_def). */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15S;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 104;

      agx_block *b_def = agx_start_block(ctx);
      agx_block *b_hot = agx_test_block(ctx);
      agx_block *b_use = agx_test_block(ctx);
      agx_block_add_successor(b_def, b_hot);
      agx_block_add_successor(b_hot, b_use);

      agx_builder db = agx_init_builder(ctx, agx_after_block(b_def));
      agx_index base = agx_preload(&db, agx_register(0, AGX_SIZE_64));
      agx_index off = agx_preload(&db, agx_register(4, AGX_SIZE_16));
      agx_index seed = agx_preload(&db, agx_register(6, AGX_SIZE_32));
      agx_local_store(&db, seed, off, agx_immediate(0), AGX_FORMAT_I32, 0x1);
      agx_threadgroup_barrier(&db);

      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(&db, v, off, agx_immediate(0), AGX_FORMAT_I32, 0xf);
      agx_instr *sp = agx_split(&db, 4, v);
      agx_index c[4];
      for (unsigned j = 0; j < 4; ++j) {
         c[j] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[j] = c[j];
      }
      /* Keep c[0] used in b_def, c[1..3] live-through b_hot into b_use. */
      agx_index early = agx_fadd(&db, seed, c[0]);

      agx_builder hb = agx_init_builder(ctx, agx_after_block(b_hot));
      agx_index acc = emit_load_burst(&hb, base, early, 54);

      agx_builder ub = agx_init_builder(ctx, agx_after_block(b_use));
      agx_index out = agx_fadd(&ub, acc, c[1]);
      out = agx_fadd(&ub, out, c[2]);
      out = agx_fadd(&ub, out, c[3]);
      agx_device_store(&ub, out, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(&ub);

      agx_validate(ctx, "before readonly local_load live-through remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after readonly local_load live-through remat");

      EXPECT_EQ(count_local_loads_in_block(b_def), 1u);
      EXPECT_EQ(count_local_loads_in_block(b_use), 1u);
      EXPECT_EQ(info.remat_readonly_local_loads, 1u);

      ralloc_free(mem);
   }
}

TEST(RematHighPressureChains, ReadonlyLocalLoadSafetyGuardsRejectUnsafeCases)
{
   /* Verify ZERO local_load remat when:
    * 0: local_store occurs in a reachable successor block
    * 1: threadgroup_barrier occurs in a reachable successor block
    * 2: local_store occurs after the load in def_b
    * 3: consumer block is in a deeper loop than def_b
    * 4: a channel is consumed by a PHI instruction
    * 5: m5_dense_sample_cap is active (dense-sample-batch trial)
    * 6: local_load is coherent/atomic/volatile */
   for (unsigned mode = 0; mode < 7; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding =
         mode == 5 ? AGX_ISA_ENCODING_AGX3C : AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = mode == 5 ? AGX_CHIP_G17S : AGX_CHIP_G15S;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 104;
      if (mode == 5)
         ctx->m5_dense_sample_cap = 100;

      agx_block *b_def = agx_start_block(ctx);
      agx_block *b_hot = agx_test_block(ctx);
      agx_block *b_use = agx_test_block(ctx);
      agx_block *b_exit = agx_test_block(ctx);
      agx_block_add_successor(b_def, b_hot);
      agx_block_add_successor(b_hot, b_use);
      if (mode == 3) {
         b_use->loop_header = true;
         agx_block_add_successor(b_use, b_use);
      }
      agx_block_add_successor(b_use, b_exit);

      agx_builder db = agx_init_builder(ctx, agx_after_block(b_def));
      agx_index base = agx_preload(&db, agx_register(0, AGX_SIZE_64));
      agx_index off = agx_preload(&db, agx_register(4, AGX_SIZE_16));
      agx_index seed = agx_preload(&db, agx_register(6, AGX_SIZE_32));

      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ll = agx_local_load_to(&db, v, off, agx_immediate(0),
                                        AGX_FORMAT_I32, 0xf);
      if (mode == 6)
         ll->coherent = true;
      agx_instr *sp = agx_split(&db, 4, v);
      agx_index c[4];
      for (unsigned j = 0; j < 4; ++j) {
         c[j] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[j] = c[j];
      }
      if (mode == 2)
         agx_local_store(&db, seed, off, agx_immediate(0), AGX_FORMAT_I32, 0x1);

      agx_builder hb = agx_init_builder(ctx, agx_after_block(b_hot));
      agx_index acc = emit_load_burst(&hb, base, seed, 54);
      if (mode == 0)
         agx_local_store(&hb, acc, off, agx_immediate(0), AGX_FORMAT_I32, 0x1);
      else if (mode == 1)
         agx_threadgroup_barrier(&hb);

      agx_builder ub = agx_init_builder(ctx, agx_after_block(b_use));
      agx_index out = acc;
      if (mode == 4) {
         agx_instr *phi = agx_phi_to(&ub, agx_temp(ctx, AGX_SIZE_32), 1);
         phi->src[0] = c[0];
         out = agx_fadd(&ub, out, phi->dest[0]);
      } else {
         out = agx_fadd(&ub, out, c[0]);
      }
      out = agx_fadd(&ub, out, c[1]);
      out = agx_fadd(&ub, out, c[2]);
      out = agx_fadd(&ub, out, c[3]);
      agx_device_store(&ub, out, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                       false);
      if (mode == 3)
         agx_if_icmp(&ub, out, agx_zero(), 1, AGX_ICOND_UEQ, false, b_exit);

      agx_builder xb = agx_init_builder(ctx, agx_after_block(b_exit));
      agx_stop(&xb);

      agx_validate(ctx, "before unsafe local_load safety test");
      agx_remat_high_pressure_chains(ctx);
      agx_validate(ctx, "after unsafe local_load safety test");

      EXPECT_EQ(count_local_loads_in_block(b_def), 1u);
      EXPECT_EQ(count_local_loads_in_block(b_hot), 0u);
      EXPECT_EQ(count_local_loads_in_block(b_use), 0u);
      EXPECT_EQ(info.remat_readonly_local_loads, 0u);

      ralloc_free(mem);
   }
}

TEST(RematHighPressureChains, ReadonlyLocalLoadRejectsAtomicSharedLoadFromNir)
{
   /* Verify agx_emit_local_load() propagates ACCESS_ATOMIC / ACCESS_COHERENT /
    * ACCESS_VOLATILE onto AGX_OPCODE_LOCAL_LOAD::coherent so atomic shared
    * loads are never cloned into multiple reads during occupancy trials,
    * while an ordinary (non-coherent) shared load in the same NIR shape
    * rematerializes cleanly. */
   const enum gl_access_qualifier accesses[] = {
      (enum gl_access_qualifier)0,
      ACCESS_ATOMIC,
      ACCESS_COHERENT,
      ACCESS_VOLATILE,
   };

   for (enum gl_access_qualifier acc : accesses) {
      SCOPED_TRACE((unsigned)acc);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "atomic-shared-no-remat");
      b.shader->info.shared_size = 256;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);

      /* Shared load in b_def with channel 0 used before the branch so NIR
       * cannot sink it across the high-pressure block, and channels 1..3
       * live-through into b_use. */
      nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, lid, 3), 4);
      nir_def *v = nir_load_shared(&b, 4, 32, off, .base = 0, .access = acc,
                                   .align_mul = 16);
      nir_def *early = nir_iadd(&b, lid, nir_channel(&b, v, 0));
      nir_def *cond = nir_ine_imm(&b, early, 0x7fffffff);

      nir_def *hot_sum = early;
      nir_if *nif = nir_push_if(&b, cond);
      {
         /* High-pressure two-pass global load burst keeping ~102 halves live
          * simultaneously so adding v.yzw (6 halves) crosses the 104-half tier
          * (832 threads), while rematerializing v restores <= 104 halves
          * (1024 threads). */
         constexpr unsigned NV = 11;
         constexpr unsigned NS = 2;
         nir_def *vloads[NV];
         nir_def *sloads[NS];
         nir_def *row = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, lid, 256)));
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *a = nir_iadd_imm(&b, row, (uint64_t)i * 16);
            vloads[i] = nir_load_global(&b, 4, 32, a, .align_mul = 16);
         }
         for (unsigned i = 0; i < NS; ++i) {
            nir_def *a = nir_iadd_imm(&b, row, (uint64_t)NV * 16 + (uint64_t)i * 4);
            sloads[i] = nir_load_global(&b, 1, 32, a, .align_mul = 4);
         }
         /* Pass 1: reduce all loads to a scalar so every load must remain live
          * into Pass 2. */
         nir_def *p1 = nir_imm_float(&b, 0.0f);
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *xy = nir_fadd(&b, nir_channel(&b, vloads[i], 0),
                                   nir_channel(&b, vloads[i], 1));
            nir_def *zw = nir_fadd(&b, nir_channel(&b, vloads[i], 2),
                                   nir_channel(&b, vloads[i], 3));
            p1 = nir_fadd(&b, p1, nir_fadd(&b, xy, zw));
         }
         for (unsigned i = 0; i < NS; ++i)
            p1 = nir_fadd(&b, p1, sloads[i]);
         /* Pass 2: non-linearly combine every load with p1. */
         nir_def *p2 = p1;
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *m = nir_fmax(&b, vloads[i], p1);
            nir_def *xy = nir_fadd(&b, nir_channel(&b, m, 0),
                                   nir_channel(&b, m, 1));
            nir_def *zw = nir_fadd(&b, nir_channel(&b, m, 2),
                                   nir_channel(&b, m, 3));
            p2 = nir_fadd(&b, p2, nir_fadd(&b, xy, zw));
         }
         for (unsigned i = 0; i < NS; ++i)
            p2 = nir_fadd(&b, p2, nir_fmax(&b, sloads[i], p1));
         hot_sum = nir_iadd(&b, early, nir_f2u32(&b, p2));
      }
      nir_pop_if(&b, nif);
      nir_def *merged = nir_if_phi(&b, hot_sum, early);

      nir_def *out = nir_iadd(&b, merged, nir_channel(&b, v, 1));
      out = nir_iadd(&b, out, nir_channel(&b, v, 2));
      out = nir_iadd(&b, out, nir_channel(&b, v, 3));
      nir_store_global(&b, out, nir_iadd_imm(&b, base, 512), .write_mask = 1,
                       .align_mul = 4);

      agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G15S);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      key.no_preamble = true;
      key.reserved_preamble = 8;
      key.has_scratch = true;
      struct agx_shader_part part = {};

      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      if (acc == (enum gl_access_qualifier)0) {
         EXPECT_GT(part.info.remat_readonly_local_loads, 0u)
            << "nr_gprs=" << part.info.nr_gprs
            << " shared_loads=" << part.info.shared_loads;
      } else {
         EXPECT_EQ(part.info.remat_readonly_local_loads, 0u)
            << "nr_gprs=" << part.info.nr_gprs;
         EXPECT_EQ(part.info.shared_loads, 1u);
      }

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(RematHighPressureChains, ReadonlyLocalLoadDoesNotHoistBeforeElse)
{
   /* Direct IR regression: when a consumer of a read-only local_load sits
    * within the 6-instruction backward lead window of an else-arm entry
    * (ELSE_FCMP / ELSE_ICMP), the cloned local_load and split must stay
    * strictly after the else-entry instruction so agx_validate() passes and
    * the load runs only after else-arm lanes are enabled. */
   for (bool use_fcmp : {true, false}) {
      SCOPED_TRACE(use_fcmp ? "else_fcmp" : "else_icmp");
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15S;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 104;

      agx_block *b_def = agx_start_block(ctx);
      agx_block *b_hot = agx_test_block(ctx);
      agx_block *b_else = agx_test_block(ctx);
      agx_block *b_merge = agx_test_block(ctx);
      agx_block_add_successor(b_def, b_hot);
      agx_block_add_successor(b_def, b_else);
      agx_block_add_successor(b_hot, b_else);
      agx_block_add_successor(b_else, b_merge);

      agx_builder db = agx_init_builder(ctx, agx_after_block(b_def));
      agx_index base = agx_preload(&db, agx_register(0, AGX_SIZE_64));
      agx_index off = agx_preload(&db, agx_register(4, AGX_SIZE_16));
      agx_index seed = agx_preload(&db, agx_register(6, AGX_SIZE_32));
      agx_local_store(&db, seed, off, agx_immediate(0), AGX_FORMAT_I32, 0x1);
      agx_threadgroup_barrier(&db);

      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(&db, v, off, agx_immediate(0), AGX_FORMAT_I32, 0xf);
      agx_instr *sp = agx_split(&db, 4, v);
      agx_index c[4];
      for (unsigned j = 0; j < 4; ++j) {
         c[j] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[j] = c[j];
      }
      agx_index early = agx_fadd(&db, seed, c[0]);
      agx_if_icmp(&db, early, agx_zero(), 1, AGX_ICOND_UEQ, false, b_else);

      agx_builder hb = agx_init_builder(ctx, agx_after_block(b_hot));
      agx_index acc = emit_load_burst(&hb, base, early, 54);
      agx_device_store(&hb, acc, base, agx_immediate(252), AGX_FORMAT_I32, 1, 0,
                       false);

      agx_builder eb = agx_init_builder(ctx, agx_after_block(b_else));
      agx_instr *else_cf =
         use_fcmp ? agx_else_fcmp(&eb, agx_zero(), agx_zero(), 1,
                                  AGX_FCOND_EQ, false, b_merge)
                  : agx_else_icmp(&eb, agx_zero(), agx_zero(), 1,
                                  AGX_ICOND_UEQ, false, b_merge);
      agx_index pad0 = agx_fadd(&eb, early, seed);
      agx_index pad1 = agx_fadd(&eb, pad0, seed);
      agx_instr *first_use =
         agx_fadd_to(&eb, agx_temp(ctx, AGX_SIZE_32), pad1, c[1]);
      agx_index out = agx_fadd(&eb, first_use->dest[0], c[2]);
      out = agx_fadd(&eb, out, c[3]);
      agx_device_store(&eb, out, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                       false);

      agx_builder mb = agx_init_builder(ctx, agx_after_block(b_merge));
      agx_pop_exec(&mb, 1);
      agx_stop(&mb);

      agx_validate(ctx, "before readonly local_load else remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after readonly local_load else remat");

      EXPECT_EQ(count_local_loads_in_block(b_def), 1u);
      EXPECT_EQ(count_local_loads_in_block(b_else), 1u);
      EXPECT_EQ(info.remat_readonly_local_loads, 1u);
      EXPECT_EQ(agx_first_instr(b_else), else_cf);

      int else_pos = -1, load_pos = -1, split_pos = -1, use_pos = -1;
      int pos = 0;
      agx_foreach_instr_in_block(b_else, I) {
         if (I == else_cf)
            else_pos = pos;
         else if (I->op == AGX_OPCODE_LOCAL_LOAD && load_pos < 0)
            load_pos = pos;
         else if (I->op == AGX_OPCODE_SPLIT && split_pos < 0)
            split_pos = pos;
         else if (I == first_use)
            use_pos = pos;
         pos++;
      }
      EXPECT_EQ(else_pos, 0);
      EXPECT_GT(load_pos, else_pos);
      EXPECT_GT(split_pos, load_pos);
      EXPECT_LT(split_pos, use_pos);

      ralloc_free(mem);
   }
}

TEST(RematHighPressureChains, ReadonlyLocalLoadElseBlockFromNir)
{
   /* End-to-end NIR compute shader on AGX3 targets (G15S / G17S / G18G):
    * load a vec4 from shared memory, use channel 0 before a high-pressure
    * block, and consume channels 1..3 near the top of a downstream else-arm
    * so v.yzw is live-through the high-pressure block and the cloned
    * local_load + split must land strictly after else_fcmp with agx_validate()
    * enabled. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE((unsigned)chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "readonly-local-load-else");
      b.shader->info.shared_size = 256;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, lid, 3), 4);
      nir_def *v =
         nir_load_shared(&b, 4, 32, off, .base = 0, .align_mul = 16);
      nir_def *early = nir_iadd(&b, lid, nir_channel(&b, v, 0));
      nir_def *cond = nir_ine_imm(&b, early, 0x7fffffff);

      nir_def *hot_sum = early;
      nir_if *nif = nir_push_if(&b, cond);
      {
         constexpr unsigned NV = 11;
         constexpr unsigned NS = 2;
         nir_def *vloads[NV];
         nir_def *sloads[NS];
         nir_def *row =
            nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, lid, 256)));
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *a = nir_iadd_imm(&b, row, (uint64_t)i * 16);
            vloads[i] = nir_load_global(&b, 4, 32, a, .align_mul = 16);
         }
         for (unsigned i = 0; i < NS; ++i) {
            nir_def *a =
               nir_iadd_imm(&b, row, (uint64_t)NV * 16 + (uint64_t)i * 4);
            sloads[i] = nir_load_global(&b, 1, 32, a, .align_mul = 4);
         }
         nir_def *p1 = nir_imm_float(&b, 0.0f);
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *xy = nir_fadd(&b, nir_channel(&b, vloads[i], 0),
                                   nir_channel(&b, vloads[i], 1));
            nir_def *zw = nir_fadd(&b, nir_channel(&b, vloads[i], 2),
                                   nir_channel(&b, vloads[i], 3));
            p1 = nir_fadd(&b, p1, nir_fadd(&b, xy, zw));
         }
         for (unsigned i = 0; i < NS; ++i)
            p1 = nir_fadd(&b, p1, sloads[i]);
         nir_def *p2 = p1;
         for (unsigned i = 0; i < NV; ++i) {
            nir_def *m = nir_fmax(&b, vloads[i], p1);
            nir_def *xy = nir_fadd(&b, nir_channel(&b, m, 0),
                                   nir_channel(&b, m, 1));
            nir_def *zw = nir_fadd(&b, nir_channel(&b, m, 2),
                                   nir_channel(&b, m, 3));
            p2 = nir_fadd(&b, p2, nir_fadd(&b, xy, zw));
         }
         for (unsigned i = 0; i < NS; ++i)
            p2 = nir_fadd(&b, p2, nir_fmax(&b, sloads[i], p1));
         hot_sum = nir_iadd(&b, early, nir_f2u32(&b, p2));
      }
      nir_pop_if(&b, nif);
      nir_def *merged = nir_if_phi(&b, hot_sum, early);

      nir_def *cond2 = nir_ine_imm(&b, merged, 0x12345678);
      nir_if *nif2 = nir_push_if(&b, cond2);
      {
         nir_store_global(&b, merged, nir_iadd_imm(&b, base, 508),
                          .write_mask = 1, .align_mul = 4);
      }
      nir_push_else(&b, nif2);
      {
         nir_def *out = nir_iadd(&b, merged, nir_channel(&b, v, 1));
         out = nir_iadd(&b, out, nir_channel(&b, v, 2));
         out = nir_iadd(&b, out, nir_channel(&b, v, 3));
         nir_store_global(&b, out, nir_iadd_imm(&b, base, 512), .write_mask = 1,
                          .align_mul = 4);
      }
      nir_pop_if(&b, nif2);

      agx_preprocess_nir_m5_chip(b.shader, chip);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 8;
      key.has_scratch = true;
      struct agx_shader_part part = {};

      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.remat_readonly_local_loads, 0u)
         << "chip=" << (unsigned)chip << " nr_gprs=" << part.info.nr_gprs
         << " shared_loads=" << part.info.shared_loads;

      free(part.binary);
      ralloc_free(b.shader);
   }
}

} /* namespace */
