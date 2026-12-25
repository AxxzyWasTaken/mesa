/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
#include "agx_test_check.h"
extern "C" {
#include "agx3_scs_core.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"
}

namespace {

static void
init_agx3b_shader(void *mem, agx_builder **b_out, agx_shader_key *key,
                  agx_shader_info *info, mesa_shader_stage stage)
{
   *key = {};
   *info = {};
   agx_device_key_set_target(&key->dev, AGX_CHIP_G17P);
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = key;
   b->shader->out = info;
   b->shader->stage = stage;
   info->stage = stage;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = stage;
   if (stage == MESA_SHADER_COMPUTE) {
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;
   }
   *b_out = b;
}

static unsigned
max_image_reads_in_flight(agx_block *block)
{
   unsigned loads = 0, writes = 0, max_in_flight = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_LOAD) {
         ++loads;
         if (loads > writes)
            max_in_flight = MAX2(max_in_flight, loads - writes);
      } else if (I->op == AGX_OPCODE_IMAGE_WRITE) {
         ++writes;
      }
   }
   return max_in_flight;
}

static void
emit_reorderable_image_copies(agx_builder *b, agx_block *body, unsigned n)
{
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index x[16];
   CHECK(n <= 16);
   for (unsigned i = 0; i < n; ++i)
      x[i] = agx_mov_imm(b, 32, i);

   b->cursor = agx_after_block(body);
   for (unsigned i = 0; i < n; ++i) {
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *collect = agx_collect_to(b, coords, 3);
      collect->src[0] = x[i];
      collect->src[1] = y;
      collect->src[2] = z;

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *load = agx_image_load_to(
         b, texel, coords, agx_zero(), agx_zero(), agx_immediate(1),
         agx_immediate(0), agx_null(), AGX_DIM_3D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false);
      load->mask = 1;
      load->memory_can_reorder = true;
      agx_image_write(b, texel, coords, agx_zero(),
                      agx_uniform(8, AGX_SIZE_64),
                      agx_register(28, AGX_SIZE_32), AGX_DIM_3D, false);
   }
}

} /* namespace */

/* AGX3B ldscs/stscs encode the full 9-bit uniform base field (u0..u510). */
TEST(AGX3BBackendParity, HighUniformSCSBasesAcceptAndPack)
{
   for (unsigned u : {0u, 254u, 256u, 384u, 508u}) {
      EXPECT_TRUE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3, 0, u,
         AGX_SIZE_64))
         << "u=" << u;
      EXPECT_TRUE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_STORE_UNIFORM_INDEXED_AGX3, 1,
         u, AGX_SIZE_64))
         << "u=" << u;
   }
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3, 0, 257,
      AGX_SIZE_64));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3, 0, 512,
      AGX_SIZE_64));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3, 1, 256,
      AGX_SIZE_64));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_STORE_UNIFORM_INDEXED_AGX3, 0, 256,
      AGX_SIZE_64));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3, 0, 256,
      AGX_SIZE_32));

   for (unsigned u : {256u, 384u, 508u}) {
      SCOPED_TRACE(u);
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key;
      agx_shader_info info;
      init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_COMPUTE);

      agx_index idx = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index val = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_instr *st = agx_scs_store_uniform_indexed_agx3(
         b, val, agx_uniform(u, AGX_SIZE_64), idx, 0, AGX_FORMAT_I32, 0x1, 0);
      agx_index loaded = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ld = agx_scs_load_uniform_indexed_agx3_to(
         b, loaded, agx_uniform(u, AGX_SIZE_64), idx, 16, AGX_FORMAT_I32, 0x1,
         0, false, false);
      agx_device_store(b, loaded, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I32, 0x1, 0, false);
      agx_stop(b);

      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(st->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(st->src[1].value, u);
      EXPECT_EQ(ld->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(ld->src[0].value, u);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      agx_validate(b->shader, "agx3b high uniform scs");
      agx_lower_pseudo(b->shader);

      util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "agx3_pack_binary refused: " << agx3_last_pack_refusal();

      unsigned decoded_stores = 0, decoded_loads = 0;
      for (unsigned off = 0; off < bin.size; off += 2) {
         const uint8_t *bytes = static_cast<const uint8_t *>(bin.data) + off;
         for (unsigned len : {12u, 14u, 16u}) {
            if (off + len > bin.size)
               continue;
            agx3_scs_desc d = {};
            if (agx3_scs_decode_store(AGX_ISA_ENCODING_AGX3B, bytes, len, &d)) {
               EXPECT_EQ(d.address_kind, AGX3_SCS_ADDRESS_UNIFORM_INDEXED);
               EXPECT_EQ(d.uniform_base, u);
               decoded_stores++;
            }
            if (agx3_scs_decode_load(AGX_ISA_ENCODING_AGX3B, bytes, len, &d)) {
               EXPECT_EQ(d.address_kind, AGX3_SCS_ADDRESS_UNIFORM_INDEXED);
               EXPECT_EQ(d.uniform_base, u);
               decoded_loads++;
            }
         }
      }
      EXPECT_EQ(decoded_stores, 1u);
      EXPECT_EQ(decoded_loads, 1u);
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }
}

/* AGX3B folds 16-bit fsat onto plain/abs GPR HMUL and plain GPR HADD, while
 * keeping disallowed forms (HMUL.neg, HADD.abs/neg, HFMA.sat) separate and
 * preventing forward optimization from inlining immediates/modifiers back into
 * the saturated half instruction. */
TEST(AGX3BBackendParity, HalfFloatSaturateFoldsAndPacks)
{
   /* Positive cases: must fold into a single saturating HMUL/HADD and pack. */
   for (unsigned mode = 0; mode < 7; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key;
      agx_shader_info info;
      init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_COMPUTE);

      agx_index a = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index c = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index prod = agx_temp(b->shader, AGX_SIZE_16);
      enum agx_opcode expected_op = AGX_OPCODE_HMUL;

      switch (mode) {
      case 0:
         agx_hmul_to(b, prod, a, c);
         expected_op = AGX_OPCODE_HMUL;
         break;
      case 1:
         agx_hmul_to(b, prod, agx_abs(a), c);
         expected_op = AGX_OPCODE_HMUL;
         break;
      case 2:
         agx_hadd_to(b, prod, a, c);
         expected_op = AGX_OPCODE_HADD;
         break;
      case 3: {
         agx_index k = agx_mov_imm(b, 16, _mesa_float_to_half(0.5f));
         agx_hmul_to(b, prod, a, k);
         expected_op = AGX_OPCODE_HMUL;
         break;
      }
      case 4: {
         agx_index k = agx_mov_imm(b, 16, _mesa_float_to_half(0.5f));
         agx_hadd_to(b, prod, a, k);
         expected_op = AGX_OPCODE_HADD;
         break;
      }
      case 5: {
         /* Forward pass must not fold .neg into HADD.sat. */
         agx_index neg_a = agx_temp(b->shader, AGX_SIZE_16);
         agx_hadd_to(b, neg_a, agx_neg(a), agx_negzero());
         agx_hadd_to(b, prod, neg_a, c);
         expected_op = AGX_OPCODE_HADD;
         break;
      }
      case 6: {
         /* Forward pass must not fold .neg into HMUL.sat. */
         agx_index neg_a = agx_temp(b->shader, AGX_SIZE_16);
         agx_hadd_to(b, neg_a, agx_neg(a), agx_negzero());
         agx_hmul_to(b, prod, neg_a, c);
         expected_op = AGX_OPCODE_HMUL;
         break;
      }
      }

      agx_index sat = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, sat, prod, agx_negzero())->saturate = true;
      agx_device_store(b, sat, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I16, 0x1, 0, false);
      agx_stop(b);

      agx_optimizer_backward(b->shader);
      agx_optimizer_forward(b->shader);
      agx_dce(b->shader, true);

      unsigned sat_ops = 0;
      unsigned sat_fmovs = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_HADD && I->saturate &&
             agx_is_equiv(I->src[1], agx_negzero())) {
            sat_fmovs++;
            continue;
         }
         if (I->op == expected_op && I->saturate) {
            sat_ops++;
            EXPECT_NE(I->src[0].type, AGX_INDEX_IMMEDIATE);
            EXPECT_NE(I->src[1].type, AGX_INDEX_IMMEDIATE);
            EXPECT_FALSE(I->src[0].neg);
            EXPECT_FALSE(I->src[1].neg);
            if (expected_op == AGX_OPCODE_HADD) {
               EXPECT_FALSE(I->src[0].abs);
               EXPECT_FALSE(I->src[1].abs);
            }
         }
      }
      EXPECT_EQ(sat_ops, 1u);
      EXPECT_EQ(sat_fmovs, 0u);

      /* Lower any standalone fneg fmov (modes 5 & 6) as the backend does, then
       * pack the full shader to verify hardware encodability. */
      if (mode < 5) {
         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_validate(b->shader, "agx3b half saturate");
         agx_lower_pseudo(b->shader);

         util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << "agx3_pack_binary refused: " << agx3_last_pack_refusal();
         util_dynarray_fini(&bin);
      }
      ralloc_free(mem);
   }

   /* Negative cases: disallowed forms must keep their separate fsat. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key;
      agx_shader_info info;
      init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_COMPUTE);

      agx_index a = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index c = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index d = agx_preload(b, agx_register(6, AGX_SIZE_16));
      agx_index prod = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *producer = NULL;

      switch (mode) {
      case 0:
         producer = agx_hmul_to(b, prod, agx_neg(a), c);
         break;
      case 1:
         producer = agx_hadd_to(b, prod, agx_neg(a), c);
         break;
      case 2:
         producer = agx_hadd_to(b, prod, agx_abs(a), c);
         break;
      case 3:
         producer = agx_hfma_to(b, prod, a, c, d);
         break;
      }

      agx_index sat = agx_temp(b->shader, AGX_SIZE_16);
      agx_hadd_to(b, sat, prod, agx_negzero())->saturate = true;
      agx_device_store(b, sat, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I16, 0x1, 0, false);
      agx_stop(b);

      agx_optimizer_backward(b->shader);
      EXPECT_FALSE(producer->saturate);
      ralloc_free(mem);
   }
}

/* Post-optimizer 16-bit MOV_IMM constant LODs on plain AGX3B fragment samples
 * fold into native 12-bit minifloat immediate LODs in agx_lower_uniform_sources
 * and pack cleanly. */
TEST(AGX3BBackendParity, ConstantLodFoldsInLowerUniformSourcesAndPacks)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = NULL;
   agx_shader_key key;
   agx_shader_info info;
   init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_FRAGMENT);

   agx_index u = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index v = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = u;
   col->src[1] = v;

   agx_index lod = agx_mov_imm(b, 16, _mesa_float_to_half(1.5f));
   agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex = agx_texture_sample_to(
      b, texel, coords, lod, agx_zero(), agx_immediate(0), agx_immediate(0),
      agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   agx_device_store(b, texel, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                    AGX_FORMAT_I32, 0xf, 0, false);
   agx_stop(b);

   agx_lower_uniform_sources(b->shader);
   EXPECT_EQ(tex->src[1].type, AGX_INDEX_IMMEDIATE);
   EXPECT_FLOAT_EQ(agx_minifloat_decode(tex->src[1].value), 1.5f);

   agx_dce(b->shader, true);
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_validate(b->shader, "agx3b folded constant lod");
   agx_lower_pseudo(b->shader);

   util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "agx3_pack_binary refused: " << agx3_last_pack_refusal();
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

/* Killed SPLIT coalescing on AGX3B must respect texture_gpr (< 128) bank
 * limits when the source vector lives above half 128 in the 192-half file. */
TEST(AGX3BBackendParity, CoalesceSplitRespectsTextureBankLimit)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = NULL;
   agx_shader_key key;
   agx_shader_info info;
   init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_FRAGMENT);

   /* Occupy halves 0..135 with 68 live 32-bit values so the 4x32-bit
    * DEVICE_LOAD vector is forced above half 128. */
   const unsigned nr_live = 68;
   agx_index live[nr_live];
   agx_index cur = agx_preload(b, agx_register(0, AGX_SIZE_32));
   for (unsigned i = 0; i < nr_live; ++i) {
      cur = agx_iadd(b, cur, agx_immediate(1), 0);
      live[i] = cur;
   }

   agx_index packed_refs = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, packed_refs, agx_uniform(0, AGX_SIZE_64),
                      agx_immediate(0), AGX_FORMAT_I32, 0xf, 0, false);

   /* Consume early live values to open low registers (< 128) before the
    * killing SPLIT, while keeping enough values live across the load. */
   for (unsigned i = 0; i < 16; ++i) {
      agx_device_store(b, live[i], agx_uniform(0, AGX_SIZE_64),
                       agx_immediate(i), AGX_FORMAT_I32, 0x1, 0, false);
   }

   agx_instr *split = agx_split(b, 4, packed_refs);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *col = agx_collect_to(b, coords, 3);
   col->src[0] = live[16];
   col->src[1] = live[17];
   col->src[2] = live[18];

   agx_index texel = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *tex = agx_texture_sample_to(
      b, texel, coords, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), split->dest[0], AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD,
      0x1, false, true, false, AGX_GATHER_NONE, false);

   agx_index acc = agx_iadd(b, texel, split->dest[1], 0);
   for (unsigned i = 19; i < nr_live; ++i)
      acc = agx_iadd(b, acc, live[i], 0);
   agx_device_store(b, acc, agx_uniform(0, AGX_SIZE_64), agx_immediate(20),
                    AGX_FORMAT_I32, 0x1, 0, false);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_GE(b->shader->max_reg, 128u);
   EXPECT_LT(b->shader->max_reg, (unsigned)AGX3B_NUM_REGS);
   ASSERT_EQ(tex->src[5].type, AGX_INDEX_REGISTER);
   EXPECT_LT(tex->src[5].value, 128u);

   agx_validate(b->shader, "agx3b split coalesce texture bank");
   agx_lower_pseudo(b->shader);

   util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "agx3_pack_binary refused: " << agx3_last_pack_refusal();
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

/* Non-dynamic AGX3B shaders (ray-traversal compute loops and geometry-side
 * copy blocks) enter copy_mode in agx_ilp_schedule and batch reads ahead of
 * writes while staying inside the 192-half file. */
TEST(AGX3BBackendParity, TraversalComputeCopyLoopAndGeometryCopySchedule)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key;
      agx_shader_info info;
      init_agx3b_shader(mem, &b, &key, &info, stage);
      info.uses_ray_traversal = true;

      agx_block *body = agx_start_block(b->shader);
      if (stage == MESA_SHADER_COMPUTE) {
         agx_block *entry = body;
         body = agx_test_block(b->shader);
         agx_block *exit = agx_test_block(b->shader);
         body->loop_header = true;
         agx_block_add_successor(entry, body);
         agx_block_add_successor(body, body);
         agx_block_add_successor(body, exit);
      }

      emit_reorderable_image_copies(b, body, 8);
      agx_ilp_schedule(b->shader);
      EXPECT_GE(max_image_reads_in_flight(body), 2u);
      agx_validate(b->shader, "agx3b non-dynamic copy schedule");
      ralloc_free(mem);
   }
}

/* Optional AGX3B occupancy caps (agx3_cube_optional_cap, LOOSE level) reject
 * hot-loop RA spills/reloads while still permitting NIR scratch accesses. */
TEST(AGX3BBackendParity, OptionalCapRejectsHotLoopSpills)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key;
      agx_shader_info info;
      init_agx3b_shader(mem, &b, &key, &info, MESA_SHADER_COMPUTE);
      agx_context *ctx = b->shader;
      ctx->spill_base_B = 16;
      ctx->scratch_size_B = 32;
      ctx->sampled_cap_applied_level = AGX_SAMPLED_CAP_LOOSE;

      agx_block *loop = agx_start_block(ctx);
      util_dynarray_init(&loop->predecessors, loop);
      loop->index = 0;
      loop->loop_header = true;
      agx_block_add_successor(loop, loop);

      b->cursor = agx_after_block(loop);
      for (unsigned i = 0; i < 32; ++i) {
         agx_texture_load_to(b, agx_register(0, AGX_SIZE_32),
                             agx_register(4, AGX_SIZE_32), agx_immediate(0),
                             agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      }
      /* NIR scratch below spill_base_B inside the loop passes. */
      agx_stack_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                      AGX_FORMAT_I32, 0x1);
      agx_stack_load_to(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                        AGX_FORMAT_I32, 0x1);
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));

      /* RA spill or reload at/above spill_base_B inside the loop is rejected. */
      if (mode == 0) {
         agx_stack_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(16),
                         AGX_FORMAT_I32, 0x1);
      } else {
         agx_stack_load_to(b, agx_register(0, AGX_SIZE_32), agx_immediate(16),
                           AGX_FORMAT_I32, 0x1);
      }
      EXPECT_TRUE(agx_sampled_cap_spills_excessive(ctx));
      ralloc_free(mem);
   }
}
