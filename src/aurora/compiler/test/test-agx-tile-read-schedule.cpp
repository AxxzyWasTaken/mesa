/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>

namespace {

struct tile_sched_case {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *block;
};

static void
init_case(tile_sched_case *c, enum agx_isa_encoding encoding,
          enum agx_chip chip)
{
   c->mem = ralloc_context(NULL);
   c->key = {};
   c->key.dev.encoding = encoding;
   c->key.dev.chip = chip;

   c->b = agx_test_builder(c->mem);
   c->b->shader->key = &c->key;
   c->b->shader->out = rzalloc(c->mem, agx_shader_info);
   c->b->shader->stage = MESA_SHADER_FRAGMENT;
   c->b->shader->nir = rzalloc(c->mem, nir_shader);
   c->b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;
   c->block = agx_start_block(c->b->shader);
   c->b->cursor = agx_after_block(c->block);
}

static unsigned
instr_pos(const agx_block *block, const agx_instr *target)
{
   unsigned pos = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I == target)
         return pos;
      pos++;
   }
   return ~0u;
}

static unsigned
samples_before_first_consumer(const agx_block *block)
{
   unsigned count = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD) {
         count++;
      } else if (count > 0 && I->op == AGX_OPCODE_FADD) {
         break;
      }
   }
   return count;
}

} /* namespace */

/* Multi-sample inline-blend fragment shaders must keep WAIT_PIX(0x8) and
 * LD_TILE after all texture samples, texture consumers, SFUs, and pre-blend
 * shading arithmetic while still overlapping texture samples. */
TEST(AgxTileReadSchedule, InlineBlendDefersTileReadPastSamplesAndShading)
{
   struct target_desc {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool expect_sample_overlap;
   };
   const target_desc targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false},
   };

   for (const target_desc &t : targets) {
      SCOPED_TRACE(t.chip);
      tile_sched_case c;
      init_case(&c, t.enc, t.chip);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;

      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_index u0 = agx_uniform(4, AGX_SIZE_32);
      agx_index u1 = agx_uniform(6, AGX_SIZE_32);
      agx_index acc = agx_mov_imm(b, 32, 0);

      for (unsigned i = 0; i < 4; ++i) {
         agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_texture_sample_to(b, texel, coords, agx_immediate(0),
                               agx_immediate(0), agx_immediate(i),
                               agx_immediate(0), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                               AGX_GATHER_NONE, false);
         agx_instr *sp = agx_split(b, 4, texel);
         for (unsigned ch = 0; ch < 4; ++ch)
            sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
         agx_index s0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
         agx_index s1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
         acc = agx_fadd(b, acc, agx_fadd(b, s0, s1));
      }

      /* Post-sample SFU and pre-blend arithmetic independent of LD_TILE. */
      agx_instr *sfu = agx_rsqrt_to(b, agx_temp(ctx, AGX_SIZE_32), acc);
      agx_instr *src_scale =
         agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), sfu->dest[0], u0);
      agx_instr *inv_alpha =
         agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), agx_neg(u1),
                     agx_immediate_f(1.0f));

      agx_instr *wait_rd = agx_wait_pix(b, 0x8);
      agx_instr *ld =
         agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                        agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);
      agx_instr *dst_mul = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32),
                                       ld->dest[0], inv_alpha->dest[0]);
      agx_instr *blend = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                     src_scale->dest[0], u1, dst_mul->dest[0]);
      agx_instr *wait_wr = agx_wait_pix(b, 0x4);
      agx_instr *st = agx_st_tile(b, blend->dest[0], agx_immediate(0xff),
                                  agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

      agx_pressure_schedule(ctx);
      agx_ilp_schedule(ctx);

      const unsigned pos_wait_rd = instr_pos(c.block, wait_rd);
      const unsigned pos_ld = instr_pos(c.block, ld);
      const unsigned pos_sfu = instr_pos(c.block, sfu);
      const unsigned pos_src_scale = instr_pos(c.block, src_scale);
      const unsigned pos_inv_alpha = instr_pos(c.block, inv_alpha);
      const unsigned pos_dst_mul = instr_pos(c.block, dst_mul);
      const unsigned pos_blend = instr_pos(c.block, blend);
      const unsigned pos_wait_wr = instr_pos(c.block, wait_wr);
      const unsigned pos_st = instr_pos(c.block, st);

      if (t.expect_sample_overlap) {
         EXPECT_GE(samples_before_first_consumer(c.block), 2u);
      }

      /* All shading and pre-blend arithmetic must complete before WAIT_PIX(0x8). */
      EXPECT_LT(pos_sfu, pos_wait_rd);
      EXPECT_LT(pos_src_scale, pos_wait_rd);
      EXPECT_LT(pos_inv_alpha, pos_wait_rd);

      /* Pixel lock wraps only LD_TILE -> blend -> ST_TILE. */
      EXPECT_EQ(pos_wait_rd + 1u, pos_ld);
      EXPECT_LT(pos_ld, pos_dst_mul);
      EXPECT_LT(pos_dst_mul, pos_blend);
      EXPECT_LT(pos_blend, pos_st);
      if (agx_isa_is_agx3(t.enc)) {
         EXPECT_EQ(pos_wait_wr + 1u, pos_st);
      }

      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      ralloc_free(c.mem);
   }
}

/* On a single-RT tile blend without textures (ilp_single_tile_blend path),
 * independent pre-blend arithmetic after WAIT_PIX(0x8) + LD_TILE hoists ahead
 * of the pixel lock. */
TEST(AgxTileReadSchedule, SingleTileBlendHoistsPreBlendArithBeforeWaitPix)
{
   tile_sched_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_index src = agx_uniform(2, AGX_SIZE_32);
   agx_index u0 = agx_uniform(4, AGX_SIZE_32);
   agx_index u1 = agx_uniform(6, AGX_SIZE_32);

   agx_instr *wait_rd = agx_wait_pix(b, 0x8);
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);
   agx_instr *src_mul = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), src, u0);
   agx_instr *inv_alpha =
      agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), agx_neg(u1),
                  agx_immediate_f(1.0f));
   agx_instr *dst_mul = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32),
                                    ld->dest[0], inv_alpha->dest[0]);
   agx_instr *blend = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                  src_mul->dest[0], u1, dst_mul->dest[0]);
   agx_instr *wait_wr = agx_wait_pix(b, 0x4);
   agx_instr *st = agx_st_tile(b, blend->dest[0], agx_immediate(0xff),
                               agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   agx_ilp_schedule(ctx);

   const unsigned pos_wait_rd = instr_pos(c.block, wait_rd);
   const unsigned pos_ld = instr_pos(c.block, ld);
   EXPECT_LT(instr_pos(c.block, src_mul), pos_wait_rd);
   EXPECT_LT(instr_pos(c.block, inv_alpha), pos_wait_rd);
   EXPECT_EQ(pos_wait_rd + 1u, pos_ld);
   EXPECT_EQ(instr_pos(c.block, wait_wr) + 1u, instr_pos(c.block, st));
   ralloc_free(c.mem);
}

/* Early framebuffer fetch (LD_TILE feeding shading) hoists independent setup
 * ahead of WAIT_PIX(0x8) while keeping LD_TILE and all dependent work ordered
 * cleanly after the wait. */
TEST(AgxTileReadSchedule, EarlyFramebufferFetchPreservesDependentShading)
{
   tile_sched_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_index u0 = agx_uniform(4, AGX_SIZE_32);
   agx_index u1 = agx_uniform(6, AGX_SIZE_32);

   agx_instr *wait_rd = agx_wait_pix(b, 0x8);
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);
   agx_instr *indep0 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), u0, u1);
   agx_instr *indep1 =
      agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), indep0->dest[0], u0);
   agx_instr *dep0 =
      agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), ld->dest[0], indep1->dest[0]);
   agx_instr *dep1 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), dep0->dest[0],
                                 u1);
   agx_instr *wait_wr = agx_wait_pix(b, 0x4);
   agx_instr *st = agx_st_tile(b, dep1->dest[0], agx_immediate(0xff),
                               agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   agx_ilp_schedule(ctx);

   const unsigned pos_wait_rd = instr_pos(c.block, wait_rd);
   const unsigned pos_ld = instr_pos(c.block, ld);
   EXPECT_LT(instr_pos(c.block, indep0), pos_wait_rd);
   EXPECT_LT(instr_pos(c.block, indep1), pos_wait_rd);
   EXPECT_EQ(pos_wait_rd + 1u, pos_ld);
   EXPECT_LT(pos_ld, instr_pos(c.block, dep0));
   EXPECT_LT(instr_pos(c.block, dep0), instr_pos(c.block, dep1));
   EXPECT_EQ(instr_pos(c.block, wait_wr) + 1u, instr_pos(c.block, st));
   ralloc_free(c.mem);
}

/* Depth/discard waits (WAIT_PIX(0x1) + SAMPLE_MASK) must not be deferred past
 * subsequent texture reads, while trailing colour WAIT_PIX(0x8) + LD_TILE stays
 * deferred until after shading. */
TEST(AgxTileReadSchedule, DiscardWaitPixStaysBeforeSamples)
{
   tile_sched_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index mask = agx_mov_imm(b, 16, 0x1);
   agx_instr *wait_zs = agx_wait_pix(b, 0x1);
   agx_instr *discard = agx_sample_mask_agx3(b, agx_immediate(1), mask, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   agx_instr *first_tex = NULL;
   for (unsigned i = 0; i < 3; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, texel, coords, agx_immediate(0), agx_immediate(0),
         agx_immediate(i), agx_immediate(0), agx_null(), AGX_DIM_2D,
         AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      if (!first_tex)
         first_tex = tex;
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned ch = 0; ch < 4; ++ch)
         sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
   }

   agx_instr *wait_rd = agx_wait_pix(b, 0x8);
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);
   agx_instr *blend =
      agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), acc, ld->dest[0]);
   agx_instr *wait_wr = agx_wait_pix(b, 0x4);
   agx_instr *st = agx_st_tile(b, blend->dest[0], agx_immediate(0xff),
                               agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   agx_pressure_schedule(ctx);
   agx_ilp_schedule(ctx);

   EXPECT_LT(instr_pos(c.block, wait_zs), instr_pos(c.block, discard));
   EXPECT_LT(instr_pos(c.block, discard), instr_pos(c.block, first_tex));
   EXPECT_LT(instr_pos(c.block, first_tex), instr_pos(c.block, wait_rd));
   EXPECT_EQ(instr_pos(c.block, wait_rd) + 1u, instr_pos(c.block, ld));
   EXPECT_EQ(instr_pos(c.block, wait_wr) + 1u, instr_pos(c.block, st));
   ralloc_free(c.mem);
}

/* Interlock WAIT_PIX(0xC) preceding texture loads and LD_TILE must keep every
 * guarded texture load and tile read strictly after the acquire. */
TEST(AgxTileReadSchedule, InterlockAcquireNotCrossedBySamplesOrTileRead)
{
   tile_sched_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;
   ctx->any_interlock = true;

   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_instr *wait_il = agx_wait_pix(b, 0xc);
   agx_index acc = agx_mov_imm(b, 32, 0);
   agx_instr *texes[2];
   for (unsigned i = 0; i < 2; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      texes[i] = agx_texture_load_to(b, texel, coords, agx_immediate(0),
                                     agx_immediate(0), agx_immediate(i),
                                     agx_zero(), agx_null(), AGX_DIM_2D,
                                     AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned ch = 0; ch < 4; ++ch)
         sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
   }
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);
   agx_instr *blend =
      agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), acc, ld->dest[0]);
   agx_instr *st = agx_st_tile(b, blend->dest[0], agx_immediate(0xff),
                               agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   agx_ilp_schedule(ctx);

   const unsigned pos_wait = instr_pos(c.block, wait_il);
   EXPECT_LT(pos_wait, instr_pos(c.block, texes[0]));
   EXPECT_LT(pos_wait, instr_pos(c.block, texes[1]));
   EXPECT_LT(pos_wait, instr_pos(c.block, ld));
   EXPECT_LT(instr_pos(c.block, ld), instr_pos(c.block, st));
   ralloc_free(c.mem);
}

/* Pure-store opaque MRT blocks without LD_TILE must not activate tile_read_tail
 * deferral and must still schedule and register-allocate cleanly. */
TEST(AgxTileReadSchedule, OpaqueMrtWithoutTileReadSchedulesCleanly)
{
   tile_sched_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index outs[2];
   for (unsigned i = 0; i < 2; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, texel, coords, agx_immediate(0),
                            agx_immediate(0), agx_immediate(i),
                            agx_immediate(0), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned ch = 0; ch < 4; ++ch)
         sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
      outs[i] = agx_fadd(b, sp->dest[0], sp->dest[1]);
   }

   agx_instr *wait_wr = agx_wait_pix(b, 0xc);
   agx_instr *st0 = agx_st_tile(b, outs[0], agx_immediate(0xff), agx_null(),
                                AGX_FORMAT_I32, 1, 0, false, 0);
   agx_instr *st1 = agx_st_tile(b, outs[1], agx_immediate(0xff), agx_null(),
                                AGX_FORMAT_I32, 1, 4, false, 0);

   agx_pressure_schedule(ctx);
   agx_ilp_schedule(ctx);

   EXPECT_EQ(instr_pos(c.block, wait_wr) + 1u, instr_pos(c.block, st0));
   EXPECT_LT(instr_pos(c.block, st0), instr_pos(c.block, st1));

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   ralloc_free(c.mem);
}
