/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx3_matrix_core.h"
#include "agx3_pack.h"
}

#include <gtest/gtest.h>

static int
block_peak_halves(agx_context *ctx, agx_block *block)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   int out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      out += size16[v];
   }
   int pressure = 0, peak = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      int delta = 0;
      agx_foreach_ssa_dest(I, d) {
         if (live[I->dest[d].value])
            delta -= agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s) {
         bool dupe = false;
         for (unsigned i = 0; i < s; ++i) {
            if (agx_is_equiv(I->src[i], I->src[s])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !live[I->src[s].value])
            delta += agx_index_size_16(I->src[s]);
      }
      pressure += delta;
      peak = MAX2(peak, pressure);
      agx_foreach_ssa_dest(I, d)
         live[I->dest[d].value] = false;
      agx_foreach_ssa_src(I, s)
         live[I->src[s].value] = true;
   }
   return out + peak;
}

class Agx3bComputeOccupancySchedule : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);

   ~Agx3bComputeOccupancySchedule()
   {
      ralloc_free(mem);
   }

   agx_builder *make_compute_shader(agx_shader_key *key,
                                    enum agx_isa_encoding encoding,
                                    enum agx_chip chip, unsigned wg_x)
   {
      *key = {};
      key->dev.encoding = encoding;
      key->dev.chip = chip;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = wg_x;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->nir->info.workgroup_size_variable = false;
      return b;
   }

   agx_block *build_device_load_loop(agx_builder *b, unsigned held_f32_count,
                                     unsigned num_loads)
   {
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      body->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < held_f32_count; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < num_loads; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_index out = held[0];
      for (unsigned i = 1; i < held.size(); ++i)
         out = agx_fadd(b, out, held[i]);
      agx_unit_test(b, out);

      return body;
   }
};

/* AGX3B compute shaders bound dynamic load-hoist register growth inside their
 * current occupancy step (chained_step_cap) when at least
 * AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain in the step, so memory-bound
 * kernels keep multi-load windows without dropping resident threads per core. */
TEST_F(Agx3bComputeOccupancySchedule, StaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);
   const unsigned threads_before =
      agx_occupancy_for_register_count(before).max_threads;
   EXPECT_EQ(threads_before, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads,
             threads_before);
}

/* When fewer than AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain below the
 * occupancy-step ceiling, clamping load_growth starves the load window down
 * to single serialized loads; keep dynamic hoisting instead. */
TEST_F(Agx3bComputeOccupancySchedule, LowHeadroomKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 40, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_GT(before, 80);
   ASSERT_LE(before, 104);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 2u);
}

/* When the shader has register headroom inside its current occupancy step,
 * AGX3B compute still hoists device loads ahead of consumers while staying
 * within the step ceiling. */
TEST_F(Agx3bComputeOccupancySchedule, HoistsWithinOccupancyStepHeadroom)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 16, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LT(before, 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 4u);
}

/* AGX3C (M5) compute is unaffected by the AGX3B occupancy-step bound and keeps
 * its existing dynamic load-hoist growth. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);
}

/* Straight-line AGX3C compute blocks with device loads keep their occupancy
 * step under allocator-compatible RA demand (m5_cs_ra_cap) rather than
 * dropping resident threads per core across the whole dispatch. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeStraightLineStaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 32; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, entry);
   ASSERT_LE(before, 80);
   ASSERT_EQ(agx_occupancy_for_register_count(before).max_threads, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, entry);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);
}

/* When a sampled AGX3C compute shader is compiled under the tight sampled-cap
 * budget (144 halves), dynamic load hoisting bounds its growth to that active
 * RA cap instead of expanding against the full 240-half file and causing
 * avoidable scratch spills. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeSampledCapBoundsLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
   key.has_scratch = true;
   key.optional_spills = true;
   agx_context *ctx = b->shader;
   ctx->sampled_cap_level = AGX_SAMPLED_CAP_TIGHT;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index c0 = agx_mov_imm(b, 32, 0);
   agx_index c1 = agx_mov_imm(b, 32, 0);
   agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coord, 2);
   col->src[0] = c0;
   col->src[1] = c1;

   agx_index tex_acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index t = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, t, coord, agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, t);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      tex_acc = agx_fadd(b, tex_acc, sp->dest[0]);
   }

   /* Hold 56 f32s (112 halves) across the loop so pre-ILP peak is ~128 halves,
    * right inside the 144-half tight sampled cap. */
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 56; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x40000000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index out = tex_acc;
   for (agx_index h : held)
      out = agx_fadd(b, out, h);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 144);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 144);
}


TEST_F(Agx3bComputeOccupancySchedule, ShmemBoundedCoopLoopWidensLoadHoisting)
{
   /* On AGX3B, a cooperative-matrix compute loop whose shared_size already
    * caps resident workgroups below a lower-occupancy register tier (e.g.
    * 10752 B -> 3 workgroups x 128 threads = 384 threads <= 576 threads at
    * 184 halves) can widen flat device-load hoisting up to that occupancy-free
    * register budget without losing residency. With small shared_size (256 B),
    * the shader stays inside its tighter occupancy step. */
   for (unsigned wide = 0; wide < 2; ++wide) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G16S, 128);
      agx_context *ctx = b->shader;
      ctx->nir->info.cs.has_cooperative_matrix = true;
      ctx->nir->info.shared_size = wide ? 10752 : 256;

      agx_block *body = build_device_load_loop(b, 30, 8);
      /* Add a local_load in the loop body (matching tiled matmul) so
       * device_loads != loads. */
      b->cursor = agx_before_block(body);
      agx_index sm = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, sm, agx_immediate(0), agx_immediate(0),
                        AGX_FORMAT_I32, 1);
      agx_unit_test(b, sm);

      agx_validate(ctx, "before shmem coop ilp");
      const int before = block_peak_halves(ctx, body);
      ASSERT_LE(before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after shmem coop ilp");

      const int after = block_peak_halves(ctx, body);
      unsigned hoisted_before_first_fadd = 0;
      agx_foreach_instr_in_block(body, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            hoisted_before_first_fadd++;
      }

      if (wide) {
         EXPECT_GT(after, 104);
         EXPECT_LE(after, 184);
         EXPECT_GE(hoisted_before_first_fadd, 6u);
      } else {
         EXPECT_LE(after, 104);
         EXPECT_LE(hoisted_before_first_fadd, 4u);
      }
   }

   /* Regression: when shared_size is small (256 B at wg=128 -> does NOT cap
    * occupancy below 1024 threads) and baseline peak is in 89..95 halves,
    * ilp_agx3b_shmem_free_cap() must return 0 rather than 96, so the schedule
    * matches shared_size == 0 identically (agx3b_coop_load_loop stays false
    * and window stays <= 4). */
   {
      int after_peaks[2] = {0, 0};
      unsigned hoisted[2] = {0, 0};
      for (unsigned use_shmem = 0; use_shmem < 2; ++use_shmem) {
         struct agx_shader_key key;
         agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                              AGX_CHIP_G16S, 128);
         agx_context *ctx = b->shader;
         ctx->nir->info.cs.has_cooperative_matrix = true;
         ctx->nir->info.shared_size = use_shmem ? 256 : 0;

         agx_block *body = build_device_load_loop(b, 39, 8);
         b->cursor = agx_before_block(body);
         agx_index sm = agx_temp(ctx, AGX_SIZE_32);
         agx_local_load_to(b, sm, agx_immediate(0), agx_immediate(0),
                           AGX_FORMAT_I32, 1);
         agx_unit_test(b, sm);

         agx_validate(ctx, "before small-shmem cliff ilp");
         const int before = block_peak_halves(ctx, body);
         ASSERT_GE(before, 89);
         ASSERT_LE(before, 95);

         agx_ilp_schedule(ctx);
         agx_validate(ctx, "after small-shmem cliff ilp");

         after_peaks[use_shmem] = block_peak_halves(ctx, body);
         agx_foreach_instr_in_block(body, I) {
            if (I->op == AGX_OPCODE_FADD)
               break;
            if (I->op == AGX_OPCODE_DEVICE_LOAD)
               hoisted[use_shmem]++;
         }
      }
      EXPECT_EQ(after_peaks[1], after_peaks[0]);
      EXPECT_EQ(hoisted[1], hoisted[0]);
      EXPECT_LE(hoisted[1], 4u);
   }
}


TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleReordersIndepLoadsWhenSpilling)
{
   /* A block with many wide independent non-coherent local loads followed by
    * consumers exceeds the register budget when loads stay serialized, forcing
    * spills. Allowing independent load reordering when peak demand exceeds the
    * budget lets agx_pressure_schedule sink loads next to their consumers. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C,
                                        AGX_CHIP_G17S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   const unsigned N = 36;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(b, loads[i], agx_immediate(i * 16), agx_immediate(0),
                        AGX_FORMAT_I32, 0xf);
   }
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, loads[i]);
      acc = agx_iadd(b, acc, sp->dest[0], 0);
      acc = agx_iadd(b, acc, sp->dest[1], 0);
      acc = agx_iadd(b, acc, sp->dest[2], 0);
      acc = agx_iadd(b, acc, sp->dest[3], 0);
   }
   agx_local_store(b, acc, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 1);

   const int before_peak = block_peak_halves(ctx, blk);
   agx_pressure_schedule(ctx);
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_GT(before_peak, 240);
   EXPECT_LT(after_peak, 64);
}

static int64_t
block_excess_halves(agx_context *ctx, agx_block *block, int budget)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   int out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      out += size16[v];
   }
   int pressure = 0;
   int64_t excess = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      int delta = 0;
      agx_foreach_ssa_dest(I, d) {
         if (live[I->dest[d].value])
            delta -= agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s) {
         bool dupe = false;
         for (unsigned i = 0; i < s; ++i) {
            if (agx_is_equiv(I->src[i], I->src[s])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !live[I->src[s].value])
            delta += agx_index_size_16(I->src[s]);
      }
      pressure += delta;
      if (out + pressure > budget)
         excess += (int64_t)(out + pressure - budget);
      agx_foreach_ssa_dest(I, d)
         live[I->dest[d].value] = false;
      agx_foreach_ssa_src(I, s)
         live[I->src[s].value] = true;
   }
   return excess;
}

static std::vector<agx_instr *>
block_instr_order(agx_block *block)
{
   std::vector<agx_instr *> order;
   agx_foreach_instr_in_block(block, I)
      order.push_back(I);
   return order;
}

TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleIndepLoadRetryAppliesToAgx2AndAgx3)
{
   /* Wide independent non-coherent device loads consumed in reverse order
    * cannot be sunk while loads stay serialized in the DAG. Spilling blocks
    * retry with independent load reordering on AGX2 as well as AGX3B/AGX3C. */
   struct target_case {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      mesa_shader_stage stage;
      bool expect_reorder;
   };
   const target_case cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE, true},
   };

   for (const target_case &tc : cases) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, tc.encoding, tc.chip, 64);
      agx_context *ctx = b->shader;
      ctx->stage = tc.stage;
      ctx->nir->info.stage = tc.stage;
      agx_block *blk = agx_start_block(ctx);

      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      const unsigned N = 36;
      agx_index loads[N];
      for (unsigned i = 0; i < N; ++i) {
         loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, loads[i], base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 0xf, 0, false);
      }
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = N; i-- > 0;) {
         agx_instr *sp = agx_split(b, 4, loads[i]);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_iadd(b, acc, sp->dest[c], 0);
      }
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      const auto before_order = block_instr_order(blk);
      const int before_peak = block_peak_halves(ctx, blk);
      ASSERT_GT(before_peak, 256);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after");

      const auto after_order = block_instr_order(blk);
      const int after_peak = block_peak_halves(ctx, blk);

      if (tc.expect_reorder) {
         EXPECT_LT(after_peak, 64);
         EXPECT_NE(after_order, before_order);
      } else {
         EXPECT_EQ(after_peak, before_peak);
         EXPECT_EQ(after_order, before_order);
      }
   }
}

TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleEqualPeakTieBreakAppliesToAgx2AndAgx3)
{
   /* A block with an irreducible live-in peak above the register budget and
    * a separate grouped-def range hits the exact same peak under bottom-up
    * scheduling, but with lower integrated spill-budget excess. Equal-peak
    * tie-breaking applies to spilling AGX2 blocks as well as AGX3B/AGX3C. */
   struct target_case {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      mesa_shader_stage stage;
      bool expect_tiebreak;
   };
   const target_case cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE, true},
   };

   for (const target_case &tc : cases) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, tc.encoding, tc.chip, 64);
      agx_context *ctx = b->shader;
      ctx->stage = tc.stage;
      ctx->nir->info.stage = tc.stage;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, exit);

      /* Hold 135 32-bit values (270 halves > 256) live across body, plus 10
       * live-in values (20 halves) that pin body's irreducible peak. */
      b->cursor = agx_after_block(entry);
      std::vector<agx_index> held;
      for (unsigned i = 0; i < 135; ++i)
         held.push_back(agx_mov_imm(b, 32, 1000 + i));
      std::vector<agx_index> pin;
      for (unsigned i = 0; i < 10; ++i)
         pin.push_back(agx_mov_imm(b, 32, 2000 + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (agx_index v : pin)
         acc = agx_iadd(b, acc, v, 0);

      /* 6 grouped defs (+12 halves < +20 pin peak) whose sinking keeps peak
       * tied while reducing integrated excess above the spill budget. */
      std::vector<agx_index> grouped;
      for (unsigned i = 0; i < 6; ++i)
         grouped.push_back(agx_mov_imm(b, 32, 3000 + i));
      for (agx_index v : grouped)
         acc = agx_iadd(b, acc, v, 0);

      b->cursor = agx_after_block(exit);
      agx_index out = acc;
      for (agx_index h : held)
         out = agx_iadd(b, out, h, 0);
      agx_unit_test(b, out);

      agx_validate(ctx, "before");
      const auto before_order = block_instr_order(body);
      const int before_peak = block_peak_halves(ctx, body);
      const int64_t before_excess = block_excess_halves(ctx, body, 256);
      ASSERT_GT(before_peak, 256);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after");

      const auto after_order = block_instr_order(body);
      const int after_peak = block_peak_halves(ctx, body);
      const int64_t after_excess = block_excess_halves(ctx, body, 256);

      EXPECT_EQ(after_peak, before_peak);
      if (tc.expect_tiebreak) {
         EXPECT_LT(after_excess, before_excess);
         EXPECT_NE(after_order, before_order);
      } else {
         EXPECT_EQ(after_excess, before_excess);
         EXPECT_EQ(after_order, before_order);
      }
   }
}

TEST_F(Agx3bComputeOccupancySchedule, SpillRetriesRespectCoherentLoads)
{
   /* Reverse use order keeps all coherent loads live together. Only
    * independent loads may be sunk next to their consumers.
    */
   for (bool coherent : {false, true}) {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 64);
      agx_context *ctx = b->shader;
      agx_block *block = agx_start_block(ctx);
      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index loads[36];

      for (unsigned i = 0; i < ARRAY_SIZE(loads); ++i) {
         loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, loads[i], base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 0xf, 0, coherent);
      }

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = ARRAY_SIZE(loads); i-- > 0;) {
         agx_instr *split = agx_split(b, 4, loads[i]);
         for (unsigned c = 0; c < 4; ++c) {
            split->dest[c] = agx_temp(ctx, AGX_SIZE_32);
            acc = agx_iadd(b, acc, split->dest[c], 0);
         }
      }
      agx_unit_test(b, acc);

      ASSERT_GT(block_peak_halves(ctx, block), 256);
      agx_pressure_schedule(ctx);
      agx_validate(ctx, "compute spill retries");
      const int peak = block_peak_halves(ctx, block);
      if (coherent)
         EXPECT_GT(peak, 256);
      else
         EXPECT_LT(peak, 64);
   }
}

TEST_F(Agx3bComputeOccupancySchedule, SpillModeDrainsReadyTextureSamplesAndCollects)
{
   /* A spilling block with many texture samples reading shared 64-bit texture
    * and sampler handles plus a grid of coordinate collects: the first sample
    * has delta = -8 + 4(coord) + 4(tex) + 4(sampler) = +4, which exceeds the
    * +2 delta of fadd reductions. In spill mode, agx_pressure_schedule must
    * drain ready multi-word texture samples and eager-schedule collects rather
    * than opening all sample outputs simultaneously. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G16G, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index tex_lo = agx_temp(ctx, AGX_SIZE_32);
   agx_local_load_to(b, tex_lo, agx_immediate(0), agx_immediate(0),
                     AGX_FORMAT_I32, 0x1);
   agx_index tex_hi = agx_temp(ctx, AGX_SIZE_32);
   agx_local_load_to(b, tex_hi, agx_immediate(4), agx_immediate(0),
                     AGX_FORMAT_I32, 0x1);
   agx_index tex_h = agx_temp(ctx, AGX_SIZE_64);
   agx_instr *tc = agx_collect_to(b, tex_h, 2);
   tc->src[0] = tex_lo;
   tc->src[1] = tex_hi;
   agx_index smp_h = agx_mov(b, agx_uniform(20, AGX_SIZE_64));

   /* 4 X and 4 Y scalars forming a 4x4 grid of 16 coordinate collects. */
   agx_index xs[4], ys[4];
   for (unsigned i = 0; i < 4; ++i) {
      xs[i] = agx_fadd(b, agx_uniform(2 * i, AGX_SIZE_32), agx_immediate_f(1.0f));
      ys[i] = agx_fadd(b, agx_uniform(8 + 2 * i, AGX_SIZE_32), agx_immediate_f(2.0f));
   }

   /* 32 independent accumulators so baseline pressure exceeds the 192h budget. */
   const unsigned N = 32;
   agx_index samples[N];
   for (unsigned i = 0; i < N; ++i) {
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = xs[i & 3];
      col->src[1] = ys[(i >> 2) & 3];
      samples[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, samples[i], coord, agx_immediate(0),
                            agx_immediate(0), tex_h, smp_h, agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, samples[i]);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   agx_unit_test(b, acc);

   const int before_peak = block_peak_halves(ctx, blk);
   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after spill-mode pressure schedule");
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_GT(before_peak, 192);
   EXPECT_LT(after_peak, 64);
}

TEST_F(Agx3bComputeOccupancySchedule, OccupancyCliffPressureSchedulePromotesTier)
{
   /* A non-spilling AGX3C compute block whose independent device loads sit
    * above the 104-half (1024-thread) occupancy cliff when kept in program
    * order. Occupancy-cliff pressure scheduling reorders the independent loads
    * so the block strictly crosses into the 1024-thread tier (<= 100 halves
    * with 4-half ILP/RA headroom). */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C,
                                        AGX_CHIP_G17S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index base = agx_uniform(0, AGX_SIZE_64);
   const unsigned N = 15;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, loads[i], base, agx_immediate(i * 16),
                         AGX_FORMAT_I32, 0xf, 0, false);
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, loads[i]);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   agx_unit_test(b, acc);

   const int before_peak = block_peak_halves(ctx, blk);
   ASSERT_GT(before_peak, 104);
   ASSERT_LT(before_peak, 248);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after occupancy-cliff pressure schedule");
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_LE(after_peak, 100);
   EXPECT_LT(after_peak, before_peak);
}

/* 16 samples of one bindless texture, all held for a sum at the end: a block
 * of texture reads without a buffer load, above the 1024-thread tier in program
 * order. */
static agx_block *
build_texture_cliff(agx_builder *b)
{
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index tex_lo = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index tex_hi = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index tex_h = agx_temp(ctx, AGX_SIZE_64);
   agx_instr *tc = agx_collect_to(b, tex_h, 2);
   tc->src[0] = tex_lo;
   tc->src[1] = tex_hi;
   agx_index smp_h = agx_mov(b, agx_uniform(20, AGX_SIZE_64));

   agx_index xs[4], ys[4];
   for (unsigned i = 0; i < 4; ++i) {
      xs[i] = agx_fadd(b, agx_uniform(2 * i, AGX_SIZE_32),
                       agx_immediate_f(1.0f));
      ys[i] = agx_fadd(b, agx_uniform(8 + 2 * i, AGX_SIZE_32),
                       agx_immediate_f(2.0f));
   }

   agx_index samples[16];
   for (unsigned i = 0; i < ARRAY_SIZE(samples); ++i) {
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = xs[i & 3];
      col->src[1] = ys[i >> 2];
      samples[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, samples[i], coord, agx_immediate(0),
                            agx_immediate(0), tex_h, smp_h, agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(samples); ++i) {
      agx_instr *sp = agx_split(b, 4, samples[i]);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);
   return blk;
}

TEST_F(Agx3bComputeOccupancySchedule, TextureCliffRetryNeedsItsOwnMode)
{
   /* Default and pressure-first trials report a texture block above the tier
    * and keep it there. Only the mode for the last trials schedules it into the
    * tier. */
   for (auto mode :
        {agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT,
         agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST,
         agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES}) {
      SCOPED_TRACE(testing::Message() << "mode " << mode);
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G15S, 64);
      agx_context *ctx = b->shader;
      agx_block *blk = build_texture_cliff(b);
      ctx->sample_sched_mode = mode;
      ctx->occupancy_remat_cap = 104;
      ctx->compute_split_remat = true;
      ASSERT_GT(block_peak_halves(ctx, blk), 104);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after texture cliff pressure schedule");

      const bool retried =
         mode == agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES;
      EXPECT_EQ(ctx->skipped_texture_cliff, !retried);
      if (retried)
         EXPECT_LE(block_peak_halves(ctx, blk), 104);
      else
         EXPECT_GT(block_peak_halves(ctx, blk), 104);
   }
}

TEST_F(Agx3bComputeOccupancySchedule, TextureCliffRetryOnlyWithoutTierLift)
{
   const unsigned base_threads =
      agx_occupancy_for_register_count(144).max_threads;

   /* The other trials skipped a texture block and stayed in the tier. */
   struct agx_shader_info best = {};
   best.nr_gprs = 144;
   EXPECT_TRUE(agx3b_should_retry_texture_cliffs(&best, base_threads, true));

   /* One of them reached the next tier. Its schedule keeps the overlap that the
    * sample-batching trial restores. */
   best.nr_gprs = 136;
   ASSERT_GT(agx_occupancy_for_register_count(136).max_threads, base_threads);
   EXPECT_FALSE(agx3b_should_retry_texture_cliffs(&best, base_threads, true));

   /* No texture block was skipped, so the retry would repeat a trial. */
   best.nr_gprs = 144;
   EXPECT_FALSE(agx3b_should_retry_texture_cliffs(&best, base_threads, false));
   EXPECT_FALSE(agx3b_should_retry_texture_cliffs(NULL, base_threads, true));
}

TEST_F(Agx3bComputeOccupancySchedule, TextureCliffRetryKeepsLoopOverlap)
{
   struct agx_shader_info base = {}, cand = {};
   base.loop_sample_overlaps = 12;
   cand.loop_sample_overlaps = 0;
   EXPECT_FALSE(agx3b_texture_cliff_retry_better(&base, &cand));

   cand.loop_sample_overlaps = 12;
   EXPECT_TRUE(agx3b_texture_cliff_retry_better(&base, &cand));

   /* Outside loops, dense-sample compute shaders must preserve multi-tap
    * sample batching across all occupancy steps, including reaching the
    * 104-half (1,024-thread) tier. */
   base = cand = {};
   base.nonloop_sample_overlaps = 6;
   EXPECT_TRUE(agx3b_texture_cliff_retry_better(&base, &cand));

   base.has_dense_sample_block = true;
   base.stats.texture_operations = 49;
   base.nr_gprs = 134;
   base.nonloop_sample_overlaps = 230;
   cand.nr_gprs = 128;
   cand.nonloop_sample_overlaps = 153;
   EXPECT_FALSE(agx3b_texture_cliff_retry_better(&base, &cand));
   EXPECT_FALSE(agx3b_compute_occ_preserves_sample_overlap(&base, &cand));

   /* Reaching the 104-half (1,024-thread) tier also preserves dense non-loop
    * sample overlap rather than serializing multi-tap bursts. */
   cand.nr_gprs = 104;
   cand.nonloop_sample_overlaps = 153;
   EXPECT_FALSE(agx3b_texture_cliff_retry_better(&base, &cand));
   EXPECT_FALSE(agx3b_compute_occ_preserves_sample_overlap(&base, &cand));

   /* Few-texture ALU shaders are unaffected so they can still step down. */
   base.stats.texture_operations = 2;
   EXPECT_TRUE(agx3b_compute_occ_preserves_sample_overlap(&base, &cand));
   base.stats.texture_operations = 49;

   cand.nr_gprs = 128;
   cand.nonloop_sample_overlaps = 230;
   EXPECT_TRUE(agx3b_texture_cliff_retry_better(&base, &cand));
   EXPECT_TRUE(agx3b_compute_occ_preserves_sample_overlap(&base, &cand));

   cand.nr_gprs = 104;
   cand.nonloop_sample_overlaps = 230;
   EXPECT_TRUE(agx3b_texture_cliff_retry_better(&base, &cand));
   EXPECT_TRUE(agx3b_compute_occ_preserves_sample_overlap(&base, &cand));
}

TEST_F(Agx3bComputeOccupancySchedule, RematSplitSiblingBetterPrefersCleanerTierLift)
{
   EXPECT_FALSE(agx_remat_split_sibling_better(NULL, NULL));

   struct agx_shader_info base = {}, cand = {};
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   /* Mirrors coalesced postfx_up at the 104-half (1024-thread) occupancy tier:
    * split_remat=false over-remats around uncoalesced killed vector splits
    * (102 halves, 404 instrs, 484 native, 32 ic), while split_remat=true stays
    * in the same 1024-thread tier (104 halves) with fewer instructions and
    * lower integer-cycle overhead. */
   base.nr_gprs = 102;
   base.stats.instrs = 404;
   base.stats.native = 484;
   base.stats.ic = 32;
   base.nonloop_sample_overlaps = 92;
   base.loop_sample_overlaps = 6;

   cand = base;
   /* Exact tie keeps the baseline. */
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand.nr_gprs = 104;
   cand.stats.instrs = 398;
   cand.stats.native = 478;
   cand.stats.ic = 24;
   EXPECT_TRUE(agx_remat_split_sibling_better(&base, &cand));

   /* Pure ic or wait reduction at the same occupancy tier and size wins. */
   cand = base;
   cand.nr_gprs = 104;
   cand.stats.ic = 24;
   EXPECT_TRUE(agx_remat_split_sibling_better(&base, &cand));

   base.stats.carriers = 2;
   cand = base;
   cand.stats.carriers = 1;
   EXPECT_TRUE(agx_remat_split_sibling_better(&base, &cand));
   base.stats.carriers = 0;

   /* Reject any regression in occupancy tier, spills, scratch, loads, waits,
    * overlaps, instruction counts, or ic. */
   cand = base;
   cand.nr_gprs = 112;
   cand.stats.instrs = 380;
   cand.stats.native = 450;
   cand.stats.ic = 16;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   /* Never drop across a sub-96 Dynamic Caching granule boundary. */
   struct agx_shader_info sub96_base = base;
   sub96_base.nr_gprs = 96;
   cand = sub96_base;
   cand.nr_gprs = 104;
   cand.stats.instrs = 390;
   cand.stats.native = 470;
   cand.stats.ic = 24;
   EXPECT_FALSE(agx_remat_split_sibling_better(&sub96_base, &cand));

   /* Strict occupancy lift beats even at equal instruction count. */
   struct agx_shader_info lower_occ = base;
   lower_occ.nr_gprs = 112;
   cand = lower_occ;
   cand.nr_gprs = 104;
   EXPECT_TRUE(agx_remat_split_sibling_better(&lower_occ, &cand));

   /* Reject regressions in spills, scratch, waits, loads, overlaps, or ic. */
   auto make_good_cand = [&]() {
      struct agx_shader_info c = base;
      c.nr_gprs = 104;
      c.stats.instrs = 398;
      c.stats.native = 478;
      c.stats.ic = 24;
      return c;
   };

   cand = make_good_cand();
   cand.stats.spills = 1;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.scratch_size = 16;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.stats.carriers = 1;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.stats.cf_drains = 1;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.device_loads = 1;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.nonloop_sample_overlaps = 91;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.stats.native = 485;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));

   cand = make_good_cand();
   cand.stats.ic = 36;
   EXPECT_FALSE(agx_remat_split_sibling_better(&base, &cand));
}

/* Multi-output texture reduction mirroring LSFG-style 3x3 conv compute blocks:
 * `nr_tex` 2D texture samples (4 channels each) reduced into `nr_outputs`
 * independent reduction chains (4 outputs per IMAGE_WRITE). In FP16 mode, each
 * sample narrows to 4 fp16 channels so 36 samples hold 144 halves if all
 * samples are dragged live before the first store completes; in FP32 mode, 36
 * samples exceed the 192-half AGX3B register file and spill without slicing. */
static agx_block *
build_multi_output_tex_reduction(agx_builder *b, unsigned nr_tex,
                                 unsigned nr_outputs, bool fp16,
                                 agx_block *blk = NULL)
{
   assert(nr_outputs >= 4 && nr_outputs % 4 == 0);
   agx_context *ctx = b->shader;
   if (!blk)
      blk = agx_start_block(ctx);
   else
      b->cursor = agx_after_block(blk);

   agx_index tex_h = agx_temp(ctx, AGX_SIZE_64);
   if (blk == agx_start_block(ctx)) {
      agx_index tex_lo = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index tex_hi = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_instr *tc = agx_collect_to(b, tex_h, 2);
      tc->src[0] = tex_lo;
      tc->src[1] = tex_hi;
   } else {
      /* Only the first block can preload registers. */
      agx_mov_to(b, tex_h, agx_uniform(28, AGX_SIZE_64));
   }
   agx_index smp_h = agx_mov(b, agx_uniform(20, AGX_SIZE_64));
   agx_index img_h = agx_mov(b, agx_uniform(24, AGX_SIZE_64));

   agx_index base_x = agx_fadd(b, agx_uniform(0, AGX_SIZE_32),
                               agx_immediate_f(0.5f));
   agx_index base_y = agx_fadd(b, agx_uniform(2, AGX_SIZE_32),
                               agx_immediate_f(0.5f));
   agx_index wr_coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *wc = agx_collect_to(b, wr_coord, 2);
   wc->src[0] = agx_uniform(4, AGX_SIZE_32);
   wc->src[1] = agx_uniform(6, AGX_SIZE_32);

   std::vector<std::array<agx_index, 4>> tap_ch(nr_tex);
   for (unsigned t = 0; t < nr_tex; ++t) {
      agx_index cx = agx_fadd(b, base_x, agx_uniform(8, AGX_SIZE_32));
      agx_index cy = agx_fadd(b, base_y, agx_uniform(10, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = cx;
      col->src[1] = cy;

      agx_index sample = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, sample, coord, agx_immediate(0),
                            agx_immediate(0), tex_h, smp_h, agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, sample);
      for (unsigned c = 0; c < 4; ++c) {
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         if (fp16) {
            agx_index h = agx_temp(ctx, AGX_SIZE_16);
            agx_fadd_to(b, h, sp->dest[c], agx_immediate_f(-0.0f));
            tap_ch[t][c] = h;
         } else {
            tap_ch[t][c] = sp->dest[c];
         }
      }
   }

   std::vector<agx_index> acc(nr_outputs);
   for (unsigned o = 0; o < nr_outputs; ++o) {
      acc[o] = agx_mov_imm(b, fp16 ? 16 : 32, 0);
      for (unsigned t = 0; t < nr_tex; ++t) {
         agx_index w = agx_uniform(12 + (o & 3) * (fp16 ? 1 : 2),
                                   fp16 ? AGX_SIZE_16 : AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc[o] = agx_ffma(b, w, tap_ch[t][c], acc[o]);
      }
   }

   for (unsigned g = 0; g < nr_outputs; g += 4) {
      agx_index vals[4];
      for (unsigned c = 0; c < 4; ++c) {
         if (fp16) {
            vals[c] = agx_temp(ctx, AGX_SIZE_32);
            agx_fadd_to(b, vals[c], acc[g + c], agx_immediate_f(0.0f));
         } else {
            vals[c] = acc[g + c];
         }
      }
      agx_index out_vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *col = agx_collect_to(b, out_vec, 4);
      for (unsigned c = 0; c < 4; ++c)
         col->src[c] = vals[c];
      agx_instr *wr = agx_image_write(b, out_vec, wr_coord, agx_immediate(0),
                                      img_h, agx_immediate(g / 4), AGX_DIM_2D,
                                      false);
      wr->format = AGX_FORMAT_I32;
   }

   return blk;
}

/* Positive test: 36-texture multi-output FP16 compute reduction drops from
 * ~184 halves (576 threads) to <= 104 halves (1024 threads) with 0 spills
 * under AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES while preserving
 * agx_ilp_schedule() multi-sample overlap inside the 1024-thread tier. */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureSliceMultiOutputComputeRecovers1024Threads)
{
   /* Default mode preserves the texture-cliff bail-out so non-retry compiles
    * do not perturb texture-sample-only compute blocks unasked. */
   {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;
      agx_block *blk = build_multi_output_tex_reduction(b, 40, 16, true);
      ctx->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT;
      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after default 40-tex pressure schedule");
      EXPECT_TRUE(ctx->skipped_texture_cliff);
      EXPECT_GT(block_peak_halves(ctx, blk), 160);
      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      EXPECT_EQ(agx_occupancy_for_register_count(ctx->max_reg + 1).max_threads,
                576u);
   }

   /* Pressure-first textures retry recovers the 576 -> 1024-thread cliff
    * cleanly with zero spills post-RA and still pipelines multiple texture
    * samples inside the 104-half budget. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = build_multi_output_tex_reduction(b, 40, 16, true);
   ctx->sample_sched_mode =
      agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES;
   ctx->occupancy_remat_cap = 160;
   ctx->compute_split_remat = true;

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after texture-slice 36-tex pressure schedule");
   EXPECT_FALSE(ctx->skipped_texture_cliff);
   EXPECT_LE(block_peak_halves(ctx, blk), 104);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after texture-slice 36-tex ilp schedule");
   EXPECT_LE(block_peak_halves(ctx, blk), 104);

   unsigned samples_before_first_ffma = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_FFMA)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE)
         samples_before_first_ffma++;
   }
   EXPECT_GE(samples_before_first_ffma, 2u);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_EQ(ctx->out->stats.fills, 0u);
   const unsigned gprs = ctx->max_reg + 1;
   EXPECT_LE(gprs, 104u);
   EXPECT_EQ(agx_occupancy_for_register_count(gprs).max_threads, 1024u);
}

/* Positive test (spill path): 36-texture multi-output FP32 compute reduction
 * exceeds the 192-half AGX3B register file (~296+ halves) under greedy
 * scheduling and recovers to <= 104 halves (1024 threads, 0 spills) via
 * texture-slice spill recovery even in default mode. */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureSliceSpillingMultiOutputComputeEliminatesSpills)
{
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = build_multi_output_tex_reduction(b, 36, 16, false);
   ctx->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT;
   ASSERT_GT(block_peak_halves(ctx, blk), 192);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after texture-slice 36-tex fp32 pressure schedule");
   EXPECT_LE(block_peak_halves(ctx, blk), 104);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_EQ(ctx->out->stats.fills, 0u);
   const unsigned gprs = ctx->max_reg + 1;
   EXPECT_LE(gprs, 104u);
   EXPECT_EQ(agx_occupancy_for_register_count(gprs).max_threads, 1024u);
}

/* Contrasting control A: texture-heavy compute shader that already fits at
 * <= 104 halves (1024 threads) does not trigger occupancy-cliff rescheduling
 * and preserves full latency-hiding texture batching in agx_ilp_schedule(). */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureHeavyAlreadyAt1024ThreadsKeepsLatencyBatching)
{
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = build_multi_output_tex_reduction(b, 12, 8, true);
   ctx->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT;

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after 12-tex sub-104 pressure schedule");
   EXPECT_FALSE(ctx->skipped_texture_cliff);
   EXPECT_LE(block_peak_halves(ctx, blk), 104);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after 12-tex sub-104 ilp schedule");

   unsigned samples_before_first_ffma = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_FFMA)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE)
         samples_before_first_ffma++;
   }
   EXPECT_GE(samples_before_first_ffma, 4u);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_EQ(ctx->out->stats.fills, 0u);
   EXPECT_LE(ctx->max_reg + 1, 104u);
}

/* A texture reduction in a middle block, with f32 values that stay live across
 * it. `nr_pinned` of them come from a value that is dead by the last block, so
 * nothing can recompute them there. `nr_cheap` come from `seed`, which the last
 * block still reads, so agx_remat_high_pressure_chains() can move them past the
 * reduction. */
static agx_block *
build_tex_reduction_under_held_values(agx_builder *b, unsigned nr_tex,
                                      unsigned nr_outputs, bool fp16,
                                      unsigned nr_pinned, unsigned nr_cheap)
{
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *body = agx_test_block(ctx);
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index seed = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index dead = agx_preload(b, agx_register(6, AGX_SIZE_32));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < nr_pinned + nr_cheap; ++i) {
      held.push_back(agx_fadd(b, i < nr_pinned ? dead : seed,
                              agx_uniform(32 + 2 * i, AGX_SIZE_32)));
   }

   build_multi_output_tex_reduction(b, nr_tex, nr_outputs, fp16, body);

   b->cursor = agx_after_block(exit);
   agx_index sum = seed;
   for (agx_index value : held)
      sum = agx_fadd(b, sum, value);
   agx_unit_test(b, sum);
   return body;
}

/* Contrasting control B: when unavoidable live-across accumulator pressure
 * prevents crossing up into target_tier (144 halves / 704 threads from the
 * 160-half / 640-thread tier), neither texture slicing nor any later pass can
 * reach the tier. The retry may lower the pressure of the block, but the
 * program still does not fit, so agx_compile.c keeps the program it had. */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureSliceDeclinesWhenLiveAccumulatorsCannotLiftTier)
{
   auto run_mode = [&](enum agx_context::agx_m5_sample_sched_mode mode,
                       int *peak_out) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;

      /* 62 live-across f32 values (61 and the seed) = 124 halves live in and
       * out of the reduction, plus 8 fp16 outputs + texture/coord temporaries
       * (~24+ halves) -> irreducible peak > 144 halves even with slicing,
       * while sitting inside the 160-half (640-thread) or 184-half (576-thread)
       * tier with target_tier = 144. */
      agx_block *body =
         build_tex_reduction_under_held_values(b, 6, 8, true, 61, 0);
      ctx->sample_sched_mode = mode;
      ctx->occupancy_remat_cap = 144;
      ctx->compute_split_remat = true;

      agx_schedule_before_hoist(ctx);
      agx_validate(ctx, "after unavoidable-accumulator schedule");
      *peak_out = block_peak_halves(ctx, body);

      agx_ra(ctx);
      return !ctx->ra_failed && ctx->max_reg + 1 <= 144;
   };

   int default_peak = 0, retry_peak = 0;
   EXPECT_FALSE(
      run_mode(agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT, &default_peak));
   EXPECT_FALSE(run_mode(
      agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES, &retry_peak));

   ASSERT_GT(default_peak, 144);
   ASSERT_LE(default_peak, 192);
   EXPECT_GT(retry_peak, 144);
   EXPECT_LE(retry_peak, default_peak);
}

/* The texture retry keeps a block order that lowers the pressure without
 * reaching target_tier (104 halves / 1024 threads) by itself. Splitting the
 * cheap held values frees the rest afterwards. From the original order the same
 * split is not enough, which is why the pressure-first trial, which skips the
 * texture block, does not fit. */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureCliffRetryKeepsOrderThatLaterPassesFinish)
{
   const int cap = 104;
   auto build = [&](struct agx_shader_key *key, enum agx_chip chip,
                    enum agx_context::agx_m5_sample_sched_mode mode,
                    agx_block **body) {
      agx_builder *b =
         make_compute_shader(key, AGX_ISA_ENCODING_AGX3B, chip, 64);
      agx_context *ctx = b->shader;
      *body = build_tex_reduction_under_held_values(b, 8, 4, false, 28, 12);
      ctx->sample_sched_mode = mode;
      ctx->occupancy_remat_cap = cap;
      ctx->compute_split_remat = true;
      return ctx;
   };

   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(testing::Message() << "chip " << chip);
      struct agx_shader_key key;
      agx_block *body;

      agx_context *ctx = build(
         &key, chip, agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST, &body);
      agx_pressure_schedule(ctx);
      EXPECT_TRUE(ctx->skipped_texture_cliff);
      const int skipped_peak = block_peak_halves(ctx, body);

      ctx = build(&key, chip, agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST,
                  &body);
      agx_schedule_before_hoist(ctx);
      agx_validate(ctx, "after pressure-first schedule");
      EXPECT_GT(block_peak_halves(ctx, body), cap);

      ctx =
         build(&key, chip,
               agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES, &body);
      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after texture retry pressure schedule");
      const int retry_peak = block_peak_halves(ctx, body);
      EXPECT_LT(retry_peak, skipped_peak);
      EXPECT_GT(retry_peak, cap);

      ctx =
         build(&key, chip,
               agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES, &body);
      agx_schedule_before_hoist(ctx);
      agx_validate(ctx, "after texture retry schedule");
      EXPECT_LE(block_peak_halves(ctx, body), cap);

      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->out->stats.spills, 0u);
      EXPECT_EQ(ctx->out->stats.fills, 0u);
      EXPECT_LE(ctx->max_reg + 1, (unsigned)cap);
      EXPECT_EQ(agx_occupancy_for_register_count(ctx->max_reg + 1).max_threads,
                1024u);
   }
}

/* Contrasting control C: a shader with many independent outputs (48 f32
 * channels = 96 halves) and few textures (6 samples = 24 fp16 halves) fits
 * well under 104 halves in output-by-output order, whereas texture-slicing
 * would inflate live accumulators past 104 halves; verify it stays <= 104
 * halves (1024 threads) with zero spills. */
TEST_F(Agx3bComputeOccupancySchedule,
       TextureSliceManyOutputsFewTexturesNeverRegresses)
{
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = build_multi_output_tex_reduction(b, 6, 48, false);
   ctx->sample_sched_mode =
      agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES;

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after many-outputs few-textures pressure schedule");
   EXPECT_LE(block_peak_halves(ctx, blk), 104);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_EQ(ctx->out->stats.fills, 0u);
   EXPECT_LE(ctx->max_reg + 1, 104u);
}

TEST_F(Agx3bComputeOccupancySchedule, StraightLineLoadHoistRespectsRaStepClamp)
{
   /* Straight-line AGX3B compute block near the 128-half (832-thread) step
    * with < AGX_ILP_M5_LOAD_HEADROOM (16 halves) left in the step. Without
    * the RA-size occupancy step clamp on AGX3B, dynamic load hoisting grows
    * across the 128-half occupancy cliff into a lower-occupancy tier. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 50; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before straight-line agx3b step clamp");
   const int before = block_peak_halves(ctx, blk);
   ASSERT_LE(before, 124);
   ASSERT_GT(before, 108);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after straight-line agx3b step clamp");

   const int after = block_peak_halves(ctx, blk);
   EXPECT_LE(after, 124);
}

TEST_F(Agx3bComputeOccupancySchedule, SpillingComputeSkipsZeroGrowthLoadHoist)
{
   /* When an AGX3B compute shader already exceeds its dynamic register budget
    * (ilp_dynamic_growth() == 0), agx_ilp_schedule() must not run a
    * zero-growth load-hoisting pass that perturbs pressure-scheduled blocks
    * and widens live ranges into extra spills. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *blk = agx_test_block(ctx);
   agx_block_add_successor(entry, blk);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 96; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   std::vector<agx_index> blk_live_in;
   for (unsigned i = 0; i < 20; ++i)
      blk_live_in.push_back(agx_mov_imm(b, 32, i + 1));

   b->cursor = agx_after_block(blk);
   /* Establish a local peak from live-ins at the top of blk, then compute a
    * dependent index so the subsequent load chain sits in a lower-pressure
    * tail where a zero-growth ilp_schedule_block() pass still hoists loads. */
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : blk_live_in)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   agx_validate(ctx, "before spilling agx3b ilp");
   ASSERT_GT(block_peak_halves(ctx, entry), 192);

   std::vector<agx_instr *> before_order;
   agx_foreach_instr_in_block(blk, I)
      before_order.push_back(I);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after spilling agx3b ilp");

   std::vector<agx_instr *> after_order;
   agx_foreach_instr_in_block(blk, I)
      after_order.push_back(I);
   EXPECT_EQ(after_order, before_order);
}

static void
build_near_tier_loop_compute(nir_builder *b, unsigned nr_live, bool with_tex)
{
   b->shader->info.workgroup_size[0] = 32;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *base_addr = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(b, 1, 32, 4);
   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);

   /* Keep nr_live non-rematable loads live through the loop plus 6 distinct
    * non-minifloat 32-bit constants (hoisted across the loop by NIR/LICM) so
    * the initial compile lands in 105..120 halves (960/896T), while remat_cap
    * rematerializes the constants to reach <= 104 halves (1024T) with 0 spills
    * and identical scoreboard drains/carriers. */
   std::vector<nir_def *> live;
   live.reserve(nr_live);
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *off = nir_imul_imm(b, nir_iadd_imm(b, tid, i * 17), 4);
      nir_def *ld =
         nir_load_global(b, 1, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   nir_def *consts[6];
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      consts[k] = nir_imm_int(b, 0x3f800123u + k * 0x101u);

   nir_variable *acc_var =
      nir_local_variable_create(b->impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(b, 0.0f);
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      init_acc = nir_ffma(b, init_acc, consts[k], live[k]);
   nir_store_var(b, acc_var, init_acc, 1);
   nir_store_var(b, iter_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iter_var);
      nir_push_if(b, nir_uge(b, i, count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *acc = nir_load_var(b, acc_var);
      if (with_tex) {
         nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                           nir_vec2(b, tid, i));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(b, &tex->instr);
         nir_def *s0 = nir_fadd(b, nir_channel(b, &tex->def, 0),
                                nir_channel(b, &tex->def, 1));
         nir_def *s1 = nir_fadd(b, nir_channel(b, &tex->def, 2),
                                nir_channel(b, &tex->def, 3));
         acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      } else {
         nir_def *off = nir_imul_imm(b, nir_iadd(b, tid, i), 16);
         nir_def *vec =
            nir_load_global(b, 4, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
         nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
         nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
         nir_def *s0 = nir_fadd(b, nir_channel(b, vec, 0), nir_channel(b, vec, 1));
         nir_def *s1 = nir_fadd(b, nir_channel(b, vec, 2), nir_channel(b, vec, 3));
         acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      }
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(b, acc, consts[k % ARRAY_SIZE(consts)], live[k]);
      nir_store_var(b, acc_var, acc, 1);
      nir_store_var(b, iter_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *res = nir_load_var(b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(b, res, consts[k % ARRAY_SIZE(consts)], live[k]);

   nir_def *dst =
      nir_iadd(b, base_addr, nir_u2u64(b, nir_imul_imm(b, tid, 4)));
   nir_intrinsic_instr *st = nir_store_global(b, res, dst);
   nir_intrinsic_set_align(st, 4, 0);
}

TEST_F(Agx3bComputeOccupancySchedule, TextureComputeLiftsOccupancyTierOnAgx3b)
{
   /* Non-spilling AGX3B compute shaders that land within 16 halves of the next
    * occupancy tier retry under remat_cap to reach that tier with zero scratch
    * (and zero extra memory loads for buffer-only kernels). */
   auto compile = [](unsigned nr_live, bool with_tex,
                     struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_tier_lift");
      build_near_tier_loop_compute(&b, nr_live, with_tex);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   struct agx_shader_info tex_info = {};
   ASSERT_TRUE(compile(41, true, &tex_info));
   EXPECT_GT(tex_info.stats.texture_operations, 0u);
   EXPECT_EQ(tex_info.stats.spills, 0u);
   EXPECT_EQ(tex_info.stats.fills, 0u);
   EXPECT_EQ(tex_info.scratch_size, 0u);
   EXPECT_LE(tex_info.nr_gprs, 112u);

   struct agx_shader_info buf_info = {};
   ASSERT_TRUE(compile(41, false, &buf_info));
   EXPECT_EQ(buf_info.stats.texture_operations, 0u);
   EXPECT_EQ(buf_info.stats.spills, 0u);
   EXPECT_EQ(buf_info.stats.fills, 0u);
   EXPECT_EQ(buf_info.scratch_size, 0u);
   EXPECT_LE(buf_info.nr_gprs, 112u);
}

TEST_F(Agx3bComputeOccupancySchedule, FragmentLiftsOccupancyTierOnAgx3b)
{
   /* A non-spilling fragment shader on AGX3B that lands within 16 halves of
    * the next occupancy tier retries under remat_cap to reach that tier with
    * zero scratch. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_fs_tier_lift");
   nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);

   std::vector<nir_def *> live;
   for (unsigned i = 0; i < 38; ++i) {
      nir_def *ld = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, base_addr, 64 * i));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   nir_def *consts[10];
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      consts[k] = nir_imm_int(&b, 0x3f800123u + k * 0x101u);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      init_acc = nir_ffma(&b, init_acc, consts[k], live[k]);
   nir_store_var(&b, acc_var, init_acc, 1);
   nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter_var);
      nir_push_if(&b, nir_uge(&b, i, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *off = nir_imul_imm(&b, i, 16);
      nir_def *vec =
         nir_load_global(&b, 4, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      nir_def *s0 = nir_fadd(&b, nir_channel(&b, vec, 0), nir_channel(&b, vec, 1));
      nir_def *s1 = nir_fadd(&b, nir_channel(&b, vec, 2), nir_channel(&b, vec, 3));
      acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(&b, acc, consts[k % ARRAY_SIZE(consts)], live[k]);
      nir_store_var(&b, acc_var, acc, 1);
      nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(&b, res, consts[k % ARRAY_SIZE(consts)], live[k]);

   nir_def *v = nir_f2f16(&b, res);
   agx_test_store_local_pixel_agx(
      &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
      nir_undef(&b, 2, 16), 0, 0xf, PIPE_FORMAT_R16_FLOAT);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

   agx_preprocess_nir(b.shader);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = 1;
   BITSET_SET(key.g17p_tile_partitions, 0);

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 104u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(Agx3bComputeOccupancySchedule, TextureComputeLifts24HalfStepTo160OnAgx3b)
{
   /* The 184-half (576-thread) to 160-half (640-thread) occupancy step spans
    * 24 halves. A non-spilling texture-sampling compute shader landing in
    * 177..184 halves must still retry under remat_cap = 160 and reach <= 160
    * halves with zero scratch. */
   auto compile = [](bool with_tex, enum agx_isa_encoding encoding,
                     enum agx_chip chip, struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_tier_lift_184_160");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      std::vector<nir_def *> live;
      for (unsigned i = 0; i < 62; ++i) {
         nir_def *off = nir_imul_imm(&b, nir_iadd_imm(&b, tid, i * 17), 4);
         nir_def *ld = nir_load_global(
            &b, 1, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
         live.push_back(ld);
      }

      nir_def *consts[18];
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         consts[k] = nir_imm_int(&b, 0x3f800123u + k * 0x101u);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *iter_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_def *init_acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         init_acc = nir_ffma(&b, init_acc, consts[k], live[k]);
      nir_store_var(&b, acc_var, init_acc, 1);
      nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iter_var);
         nir_push_if(&b, nir_uge(&b, i, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *acc = nir_load_var(&b, acc_var);
         if (with_tex) {
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
            tex->op = nir_texop_txf;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                              nir_vec2(&b, tid, i));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_def *s0 = nir_fadd(&b, nir_channel(&b, &tex->def, 0),
                                   nir_channel(&b, &tex->def, 1));
            nir_def *s1 = nir_fadd(&b, nir_channel(&b, &tex->def, 2),
                                   nir_channel(&b, &tex->def, 3));
            acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
         } else {
            nir_def *off = nir_imul_imm(&b, nir_iadd(&b, tid, i), 16);
            nir_def *vec = nir_load_global(
               &b, 4, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
            nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
            nir_intrinsic_set_access(nir_def_as_intrinsic(vec),
                                       ACCESS_NON_WRITEABLE);
            nir_def *s0 = nir_fadd(&b, nir_channel(&b, vec, 0),
                                   nir_channel(&b, vec, 1));
            nir_def *s1 = nir_fadd(&b, nir_channel(&b, vec, 2),
                                   nir_channel(&b, vec, 3));
            acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
         }
         for (unsigned k = 0; k < live.size(); ++k) {
            if (k < ARRAY_SIZE(consts))
               acc = nir_ffma(&b, acc, consts[k], live[k]);
            else
               acc = nir_fadd(&b, acc, live[k]);
         }
         for (unsigned pass = 0; pass < 10; ++pass) {
            for (unsigned k = 0; k < live.size(); ++k)
               acc = nir_ffma(&b, acc, live[k], live[(k + pass + 1) % live.size()]);
         }
         nir_store_var(&b, acc_var, acc, 1);
         nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *res = nir_load_var(&b, acc_var);
      for (unsigned k = 0; k < live.size(); ++k) {
         if (k < ARRAY_SIZE(consts))
            res = nir_ffma(&b, res, consts[k], live[k]);
         else
            res = nir_fadd(&b, res, live[k]);
      }

      nir_def *dst =
         nir_iadd(&b, base_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 4)));
      nir_intrinsic_instr *st = nir_store_global(&b, res, dst);
      nir_intrinsic_set_align(st, 4, 0);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.encoding = encoding;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   struct agx_shader_info tex_info = {};
   ASSERT_TRUE(compile(true, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, &tex_info));
   EXPECT_GT(tex_info.stats.texture_operations, 0u);
   EXPECT_EQ(tex_info.stats.spills, 0u);
   EXPECT_EQ(tex_info.stats.fills, 0u);
   EXPECT_EQ(tex_info.scratch_size, 0u);
   EXPECT_LE(tex_info.nr_gprs, 160u);

   struct agx_shader_info buf_info = {};
   ASSERT_TRUE(compile(false, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, &buf_info));
   EXPECT_EQ(buf_info.stats.texture_operations, 0u);
   EXPECT_EQ(buf_info.stats.spills, 0u);
   EXPECT_EQ(buf_info.stats.fills, 0u);
   EXPECT_EQ(buf_info.scratch_size, 0u);
   EXPECT_LE(buf_info.nr_gprs, 160u);

   struct agx_shader_info m5_buf_info = {};
   ASSERT_TRUE(
      compile(false, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, &m5_buf_info));
   EXPECT_EQ(m5_buf_info.stats.texture_operations, 0u);
   EXPECT_EQ(m5_buf_info.stats.spills, 0u);
   EXPECT_EQ(m5_buf_info.stats.fills, 0u);
   EXPECT_EQ(m5_buf_info.scratch_size, 0u);
   EXPECT_LE(m5_buf_info.nr_gprs, 160u);
}

TEST_F(Agx3bComputeOccupancySchedule, M5NonMatmadLoopKeepsZeroGrowthLoadIlp)
{
   /* When a full-budget AGX3C (M5) compute shader exceeds budget - slack
    * (ilp_dynamic_growth() == 0), a non-MATMAD compute loop block (such as a
    * Q4_K dequant loop before its barrier) still runs zero-growth load/ALU
    * interleaving so independent loads hoist ahead of earlier consumers
    * without raising raw or modeled RA register pressure. */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 126; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 20; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, entry_acc);

   agx_validate(ctx, "before m5 non-matmad loop ilp");
   ASSERT_GT(block_peak_halves(ctx, entry), 240);
   const int loop_peak_before = block_peak_halves(ctx, loop);

   auto loads_before_first_fadd = [](agx_block *blk) {
      unsigned count = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            count++;
      }
      return count;
   };
   ASSERT_EQ(loads_before_first_fadd(loop), 1u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 non-matmad loop ilp");

   EXPECT_GE(loads_before_first_fadd(loop), 2u);
   EXPECT_LE(block_peak_halves(ctx, loop), loop_peak_before);
}

TEST_F(Agx3bComputeOccupancySchedule, M5MatmadLoopSkipsZeroGrowthLoadHoist)
{
   /* Unlike pure dequant loops, an M5 compute loop containing NAX MATMAD
    * instructions (both 16x16 and 8x8 forms) is already hand-pipelined with
    * its operand loads; skipping zero-growth load hoisting when
    * ilp_dynamic_growth() == 0 preserves its schedule and avoids stalling the
    * matrix unit. */
   for (bool use_matmad16 : {true, false}) {
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
      agx_context *ctx = b->shader;
      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> peak_vals;
      for (unsigned i = 0; i < 126; ++i)
         peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
      agx_index entry_acc = agx_mov_imm(b, 32, 0);
      for (agx_index v : peak_vals)
         entry_acc = agx_fadd(b, entry_acc, v);
      agx_unit_test(b, entry_acc);

      b->cursor = agx_after_block(loop);
      std::vector<agx_index> local_peak;
      for (unsigned i = 0; i < 20; ++i)
         local_peak.push_back(agx_mov_imm(b, 32, i + 1));
      agx_index idx = agx_mov_imm(b, 32, 0);
      for (agx_index v : local_peak)
         idx = agx_iadd(b, idx, v, 0);

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }

      const unsigned bf16_type =
         AGX3_MATRIX_INPUT_BF16 | (AGX3_MATRIX_INPUT_BF16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      const unsigned in_ch = use_matmad16 ? 8u : 2u;
      const unsigned out_ch = use_matmad16 ? 8u : 2u;
      std::vector<agx_index> a_elems, b_elems;
      for (unsigned c = 0; c < in_ch; ++c)
         a_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, in_ch);
      agx_instr *col_a = agx_collect_to(b, mat_a, in_ch);
      for (unsigned c = 0; c < in_ch; ++c)
         col_a->src[c] = a_elems[c];
      for (unsigned c = 0; c < in_ch; ++c)
         b_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, in_ch);
      agx_instr *col_b = agx_collect_to(b, mat_b, in_ch);
      for (unsigned c = 0; c < in_ch; ++c)
         col_b->src[c] = b_elems[c];

      agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, out_ch);
      if (use_matmad16) {
         agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
      } else {
         agx_matmad8_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
      }
      agx_instr *mm_sp = agx_split(b, out_ch, mm_dst);
      for (unsigned c = 0; c < out_ch; ++c)
         mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, mm_sp->dest[0]);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, entry_acc);

      agx_validate(ctx, "before m5 matmad loop ilp");
      ASSERT_GT(block_peak_halves(ctx, entry), 240);

      std::vector<agx_instr *> before_order;
      agx_foreach_instr_in_block(loop, I)
         before_order.push_back(I);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after m5 matmad loop ilp");

      std::vector<agx_instr *> after_order;
      agx_foreach_instr_in_block(loop, I)
         after_order.push_back(I);
      EXPECT_EQ(after_order, before_order)
         << (use_matmad16 ? "MATMAD16_AGX3" : "MATMAD8_AGX3");
   }
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5NonMatmadLoopSkipsZeroGrowthIlpOnRaBudgetCut)
{
   /* When RA explicitly cuts the register file on a retry (ctx->ra_budget_cut),
    * agx_ilp_effective_register_budget() bypasses the sampled cap and returns
    * the physical budget; the full-budget M5 loop exception must stay disabled
    * so the retry keeps its pressure schedule. */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   ctx->ra_budget_cut = true;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 126; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 20; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, entry_acc);

   agx_validate(ctx, "before m5 ra_budget_cut loop");
   ASSERT_GT(block_peak_halves(ctx, entry), 240);

   std::vector<agx_instr *> before_order;
   agx_foreach_instr_in_block(loop, I)
      before_order.push_back(I);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 ra_budget_cut loop");

   std::vector<agx_instr *> after_order;
   agx_foreach_instr_in_block(loop, I)
      after_order.push_back(I);
   EXPECT_EQ(after_order, before_order);
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5NonMatmadLoopZeroGrowthPreservesRaDemand)
{
   /* Zero growth in raw SSA liveness must not accept a schedule that increases
    * power-of-two-rounded allocator demand across the register budget (for
    * example, hoisting vec3 loads whose 6-half SSA vectors occupy 8-half RA
    * slots over a high live-through baseline). */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> live_through;
   for (unsigned i = 0; i < 104; ++i)
      live_through.push_back(agx_mov_imm(b, 32, 0x40000000u + i));

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 15; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 3);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0x7, 0, false);
      agx_instr *sp = agx_split(b, 3, v);
      for (unsigned c = 0; c < 3; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 3; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index exit_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : live_through)
      exit_acc = agx_fadd(b, exit_acc, v);
   agx_unit_test(b, exit_acc);

   agx_validate(ctx, "before m5 vec3 near-budget loop");

   auto block_ra_peak = [](agx_context *c, agx_block *blk) {
      agx_compute_liveness(c);
      std::vector<uint8_t> ra_sz(MAX2(c->alloc, 1u), 0);
      agx_foreach_instr_global(c, I) {
         agx_foreach_ssa_dest(I, d)
            ra_sz[I->dest[d].value] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
      std::vector<bool> live(MAX2(c->alloc, 1u), false);
      int out = 0;
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v) {
         live[v] = true;
         out += ra_sz[v];
      }
      int pressure = 0, peak = 0;
      agx_foreach_instr_in_block_rev(blk, I) {
         int delta = 0;
         agx_foreach_ssa_dest(I, d) {
            if (live[I->dest[d].value])
               delta -= ra_sz[I->dest[d].value];
         }
         agx_foreach_ssa_src(I, s) {
            bool dupe = false;
            for (unsigned i = 0; i < s; ++i) {
               if (agx_is_equiv(I->src[i], I->src[s])) {
                  dupe = true;
                  break;
               }
            }
            if (!dupe && !live[I->src[s].value])
               delta += ra_sz[I->src[s].value];
         }
         pressure += delta;
         peak = MAX2(peak, pressure);
         agx_foreach_ssa_dest(I, d)
            live[I->dest[d].value] = false;
         agx_foreach_ssa_src(I, s)
            live[I->src[s].value] = true;
      }
      return out + peak;
   };

   const int raw_before = block_peak_halves(ctx, loop);
   const int ra_before = block_ra_peak(ctx, loop);
   ASSERT_GT(raw_before, 240);
   ASSERT_LE(ra_before, 248);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 vec3 near-budget loop");

   EXPECT_LE(block_peak_halves(ctx, loop), raw_before);
   EXPECT_LE(block_ra_peak(ctx, loop), ra_before);
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5SampledCapSpillingComputeBatchesSubPeakChainedTextures)
{
   /* When a hot loop pushes an M5 sampled-compute shader past its tight
    * sampled register cap (144 halves -> spilling in RA, dyn_growth == 0),
    * a low-pressure non-loop pre-loop block with bindless
    * device_load -> texture_load chains must still batch its texture fetches
    * strictly below load_budget - margin without increasing spills or GPRs. */
   auto build_case = [&](struct agx_shader_key *key, agx_block **entry_out,
                         agx_block **loop_out) -> agx_context * {
      agx_builder *b =
         make_compute_shader(key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
      agx_context *ctx = b->shader;
      key->has_scratch = true;
      key->optional_spills = true;
      ctx->nir->info.workgroup_size[0] = 8;
      ctx->nir->info.workgroup_size[1] = 8;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->nir->info.textures_used[0] = 0x3fu;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(loop, exit);
      agx_block_add_successor(latch, loop);

      /* Pre-loop low-pressure block: 6 serialized bindless
       * device_load -> texture_load -> split -> fadd pairs. */
      b->cursor = agx_after_block(entry);
      agx_index desc_base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index cx = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_index gbuf_acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index desc = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 0x1, 0, 0);
         agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_texture_load_to(b, texel, coords, agx_immediate(0),
                             agx_immediate(0), desc, agx_zero(), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_instr *sp = agx_split(b, 4, texel);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
         agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
         gbuf_acc = agx_fadd(b, gbuf_acc, agx_fadd(b, t0, t1));
      }

      /* High-pressure loop body exceeding the 144-half sampled cap so
       * program_peak > 136 (dyn_growth == 0) and RA spills under tight cap. */
      b->cursor = agx_after_block(loop);
      std::vector<agx_index> vals;
      for (unsigned i = 0; i < 74; ++i)
         vals.push_back(agx_fadd(b, gbuf_acc, agx_mov_imm(b, 32, 0x3f800000u + i)));
      agx_index loop_acc = gbuf_acc;
      for (agx_index v : vals)
         loop_acc = agx_fadd(b, loop_acc, v);
      agx_unit_test(b, loop_acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, loop_acc);

      *entry_out = entry;
      *loop_out = loop;
      return ctx;
   };

   auto tex_before_first_fadd = [](agx_block *blk) {
      unsigned count = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_TEXTURE_LOAD)
            count++;
      }
      return count;
   };

   for (auto mode : {agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT,
                     agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST}) {
      struct agx_shader_key base_key, sched_key;
      agx_block *base_entry = NULL, *base_loop = NULL;
      agx_block *sched_entry = NULL, *sched_loop = NULL;
      agx_context *base_ctx = build_case(&base_key, &base_entry, &base_loop);
      agx_context *sched_ctx = build_case(&sched_key, &sched_entry, &sched_loop);
      base_ctx->sample_sched_mode = mode;
      sched_ctx->sample_sched_mode = mode;

      unsigned lvl = AGX_SAMPLED_CAP_TIGHT;
      ASSERT_EQ(agx_sampled_compute_cap_for_ctx(sched_ctx, &lvl), 144u);
      ASSERT_GT(block_peak_halves(sched_ctx, sched_loop), 144);
      ASSERT_LT(block_peak_halves(sched_ctx, sched_entry), 80);
      ASSERT_EQ(tex_before_first_fadd(sched_entry), 1u);

      const auto loop_before = block_instr_order(sched_loop);
      agx_ilp_schedule(sched_ctx);
      agx_validate(sched_ctx, "after m5 sampled-cap subpeak chained schedule");
      EXPECT_GE(tex_before_first_fadd(sched_entry), 4u);
      EXPECT_LE(block_peak_halves(sched_ctx, sched_entry), 136);
      if (mode == agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST)
         EXPECT_EQ(block_instr_order(sched_loop), loop_before);

      agx_ra(base_ctx);
      agx_ra(sched_ctx);
      EXPECT_FALSE(base_ctx->ra_failed);
      EXPECT_FALSE(sched_ctx->ra_failed);
      EXPECT_LE(sched_ctx->out->stats.spills, base_ctx->out->stats.spills);
      EXPECT_LE(sched_ctx->max_reg, base_ctx->max_reg);
   }
}

/* Non-loop AGX3B compute blocks with 2-3 independent device loads overlap
 * fetches strictly inside the shader's current occupancy step (agx3_cs_step_ra_cap),
 * while near-file-limit shaders (~186+ halves) stay in pressure order. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeNonLoopSubpeakSmallLoads)
{
   auto run_case = [&](unsigned extra_held_32, int *peak_out) -> unsigned {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < extra_held_32; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 3; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(i * 8),
                                            AGX_FORMAT_I32, 0x3, 0, false);
         ld->memory_can_reorder = true;
         agx_instr *sp = agx_split(b, 2, v);
         sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp->dest[0]);
         acc = agx_fadd(b, acc, sp->dest[1]);
      }
      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after");
      *peak_out = block_peak_halves(ctx, entry);

      unsigned loads_before_fadd = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_fadd++;
      }
      return loads_before_fadd;
   };

   /* Positive control: 3 non-loop loads overlap inside the 104-half tier. */
   int peak_lo = 0;
   EXPECT_GE(run_case(16, &peak_lo), 2u);
   EXPECT_LE(peak_lo, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(peak_lo).max_threads, 1024u);

   /* Negative control: near AGX3B's 192-half file ceiling refuses growth. */
   int peak_hi = 0;
   EXPECT_EQ(run_case(92, &peak_hi), 1u);
}

/* AGX3B compute blocks with 2-3 texture fetches (0 device loads) overlap
 * textures inside agx3_cs_step_ra_cap without crossing an occupancy step. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeSmallSampleCountOverlaps)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   std::vector<agx_index> held;
   for (unsigned i = 0; i < 16; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 3; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(), AGX_DIM_2D,
                          AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, entry);
   ASSERT_LE(before, 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   unsigned tex_before_fadd = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_LOAD)
         tex_before_fadd++;
   }
   EXPECT_GE(tex_before_fadd, 2u);
   const int after = block_peak_halves(ctx, entry);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);
}

/* When a high-pressure AGX3B compute loop forces dyn_growth == 0, a sub-peak
 * multi-sample block still overlaps textures via the bounded {6, 4, 3, 2}
 * sample fallback ladder strictly inside agx3_cs_step_ra_cap. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeSampleFallbackLadderSubPeak)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *hot = agx_test_block(ctx);
   hot->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, hot);
   agx_block_add_successor(hot, hot);
   agx_block_add_successor(hot, exit);

   /* Pre-loop sub-peak block with 6 texture loads (each vec4 = 8 halves). */
   b->cursor = agx_after_block(entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(), AGX_DIM_2D,
                          AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }

   /* High-pressure loop pushing program_peak > 176 (so dyn_growth == 0 against
    * AGX3B's 192-half file), while entry stays well below agx3_cs_step_ra_cap
    * (184 halves). */
   b->cursor = agx_after_block(hot);
   std::vector<agx_index> vals;
   for (unsigned i = 0; i < 88; ++i)
      vals.push_back(agx_fadd(b, acc, agx_mov_imm(b, 32, 0x3f800000u + i)));
   agx_index loop_acc = acc;
   for (agx_index v : vals)
      loop_acc = agx_fadd(b, loop_acc, v);
   agx_unit_test(b, loop_acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, loop_acc);

   agx_validate(ctx, "before");
   ASSERT_GT(block_peak_halves(ctx, hot), 176);
   ASSERT_LT(block_peak_halves(ctx, entry), 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   unsigned tex_before_fadd = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_LOAD)
         tex_before_fadd++;
   }
   EXPECT_GE(tex_before_fadd, 2u);
   EXPECT_LE(block_peak_halves(ctx, entry), 184);
}

/* Straight-line AGX3B vertex blocks with >= 8 independent device loads overlap
 * fetches strictly inside the shader's current occupancy step (never crossing
 * a tier or AGX_ILP_AGX3B_MAX_HALVES = 184). */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bFlatVertexOverlapsWithinOccupancyStep)
{
   auto run_vertex = [&](unsigned extra_held_32, int *peak_out) -> unsigned {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_VERTEX;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_VERTEX;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < extra_held_32; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 8; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(i * 8),
                                            AGX_FORMAT_I32, 0x3, 0, false);
         ld->memory_can_reorder = true;
         agx_instr *sp = agx_split(b, 2, v);
         sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp->dest[0]);
         acc = agx_fadd(b, acc, sp->dest[1]);
      }
      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after");
      *peak_out = block_peak_halves(ctx, entry);

      unsigned loads_before_fadd = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_fadd++;
      }
      return loads_before_fadd;
   };

   /* Positive control: straight-line vertex with 8 loads batches inside 104h. */
   int peak_lo = 0;
   EXPECT_GE(run_vertex(24, &peak_lo), 2u);
   EXPECT_LE(peak_lo, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(peak_lo).max_threads, 1024u);

   /* Negative control: near AGX3B's 184/192-half ceiling refuses batching. */
   int peak_hi = 0;
   EXPECT_EQ(run_vertex(90, &peak_hi), 1u);
}

/* A trial may add a control-flow drain outside loops for every four stack
 * accesses it saves, and one for any smaller saving. A drain in a loop is never
 * worth it.
 */
TEST_F(Agx3bComputeOccupancySchedule, SpillSavingsPayForStraightLineDrains)
{
   struct agx_shader_info base = {};
   base.nr_gprs = 192;
   base.stats.instrs = base.stats.native = 3700;
   base.stats.spills = 20;
   base.stats.fills = 23;
   base.scratch_size = 80;

   struct agx_shader_info cand = base;
   cand.stats.spills = 15;
   cand.stats.fills = 14;
   cand.scratch_size = 60;
   cand.stats.cf_drains = 3;
   EXPECT_TRUE(agx_m5_sampled_sched_better(&base, &cand));

   cand.stats.cf_drains = 4;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &cand));

   cand.stats.cf_drains = 1;
   cand.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &cand));

   cand.stats.loop_cf_drains = 0;
   cand.stats.spills = 20;
   cand.stats.fills = 22;
   EXPECT_TRUE(agx_m5_sampled_sched_better(&base, &cand));
   cand.stats.cf_drains = 2;
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &cand));
}

TEST_F(Agx3bComputeOccupancySchedule, SpillSavingWaitSlack)
{
   struct agx_shader_info base = {};
   base.stats.spills = 21;
   base.stats.fills = 25;
   base.scratch_size = 80;

   struct agx_shader_info cand = base;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 0u);

   cand.scratch_size = 76;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 1u);
   cand.stats.fills = 24;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 1u);
   cand.stats.spills = cand.stats.fills = 1;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 11u);
   cand.stats.spills = cand.stats.fills = 0;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 11u);

   /* More stack accesses never buy a wait, whatever the frame size. */
   cand.stats.fills = 47;
   EXPECT_EQ(agx_spill_saving_wait_slack(&base, &cand), 0u);
}

/* AGX3B occupancy lifting steps beyond 2 tiers while each trial remains clean,
 * and allows bounded scoreboard wait-carrier slack (1 per 512 native
 * instructions, clamped to [2, 32]) only when spills, scratch, loop drains and
 * control-flow drains do not regress. */
TEST_F(Agx3bComputeOccupancySchedule, MultiStepOccupancyAndCarrierSlackGate)
{
   EXPECT_EQ(agx_occupancy_lift_max_steps(true), 6u);
   EXPECT_EQ(agx_occupancy_lift_max_steps(false), 2u);

   struct agx_shader_info base = {};
   struct agx_shader_info cand = {};
   base.stats.native = 256;
   base.stats.cf_drains = 1;
   cand.stats.cf_drains = 1;

   /* Minimum floor of 2 carriers on small clean lifts. */
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             2u);

   /* Proportional scaling (1 carrier per 512 native instructions). */
   base.stats.native = 4096;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             8u);

   /* Hard cap at 32 carriers on very large shaders. */
   base.stats.native = 30000;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             32u);

   /* Reject non-AGX3B, target == 0, spilling base, or non-increasing threads. */
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(false, 144, false, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 0, false, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, true, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                704, 704),
             0u);

   /* Reject candidate spills, scratch, loop drains, or extra cf_drains. */
   struct agx_shader_info bad = cand;
   bad.stats.spills = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.fills = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.scratch_size = 16;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.loop_cf_drains = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.cf_drains = 2;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);
}

TEST_F(Agx3bComputeOccupancySchedule, Agx2SpillingBlockRetriesLoadReordering)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   ctx->stage = MESA_SHADER_COMPUTE;

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   key.has_scratch = true;
   ctx->key = &key;

   agx_block *blk = list_first_entry(&ctx->blocks, agx_block, link);
   agx_index base = agx_mov_imm(b, 64, 0x10000);
   agx_index out_base = agx_mov_imm(b, 64, 0x20000);

   /* 36 independent vec4 device loads = 36 * 8 = 288 halves (> AGX_NUM_REGS).
    * Without load reordering they all stay live together before the consumer
    * chain; with AGX2 spill-budget recovery, agx_pressure_schedule() reorders
    * independent loads next to their consumers so peak pressure drops well
    * below AGX_NUM_REGS. */
   constexpr unsigned N = 36;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      agx_index dst = agx_temp(ctx, AGX_SIZE_32);
      dst.channels_m1 = 3;
      agx_device_load_to(b, dst, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                         BITFIELD_MASK(4), 0, 0);
      loads[i] = dst;
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_index ch[4] = {
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
      };
      agx_instr *sp = agx_split(b, 4, loads[i]);
      for (unsigned k = 0; k < 4; ++k)
         sp->dest[k] = ch[k];
      acc = agx_fadd(b, acc, ch[0]);
      acc = agx_fadd(b, acc, ch[1]);
      acc = agx_fadd(b, acc, ch[2]);
      acc = agx_fadd(b, acc, ch[3]);
   }
   agx_device_store(b, acc, out_base, agx_immediate(0), AGX_FORMAT_I32,
                    BITFIELD_MASK(1), 0, 0);
   agx_stop(b);

   agx_pressure_schedule(ctx);

   /* Verify that loads were interleaved with their consumers rather than all
    * 36 loads remaining hoisted at the top of the block. */
   unsigned max_consecutive_loads = 0;
   unsigned cur_loads = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         cur_loads++;
         if (cur_loads > max_consecutive_loads)
            max_consecutive_loads = cur_loads;
      } else if (I->op == AGX_OPCODE_FADD) {
         cur_loads = 0;
      }
   }
   EXPECT_LT(max_consecutive_loads, N / 2);

   ralloc_free(memctx);
}

/* On AGX3B compute, a low-headroom block near the 1024-thread ceiling (~102
 * halves) with pure threadgroup local_loads (device_loads == 0 && samples == 0)
 * must stay inside the 104-half occupancy step instead of hoisting multiple
 * vec4 local_loads past 128 halves (768 threads). A matching block with
 * device_loads > 0 retains the existing low-headroom multi-load hoisting. */
TEST_F(Agx3bComputeOccupancySchedule, PureLocalLoadBlockStaysInOccupancyStep)
{
   for (unsigned use_device = 0; use_device < 2; ++use_device) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      body->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      /* Hold live 32-bit values across the loop so baseline peak is ~102 halves
       * (inside the 104-half 1024-thread tier with tight step headroom). */
      const unsigned nr_held = use_device ? 44 : 46;
      std::vector<agx_index> held;
      for (unsigned i = 0; i < nr_held; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         if (use_device) {
            agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                               0xf, 0, false);
         } else {
            agx_local_load_to(b, v, agx_immediate(i * 16), agx_immediate(0),
                              AGX_FORMAT_I32, 0xf);
         }
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }
      agx_unit_test(b, acc);
      agx_jmp_exec_any(b, body);

      b->cursor = agx_after_block(exit);
      agx_index out = acc;
      for (unsigned i = 0; i < nr_held; ++i)
         out = agx_fadd(b, out, held[i]);
      agx_unit_test(b, out);
      agx_stop(b);

      agx_validate(ctx, "before agx3b local_load step clamp");
      const int before = block_peak_halves(ctx, body);
      ASSERT_GE(before, 98);
      ASSERT_LE(before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after agx3b local_load step clamp");

      const int after = block_peak_halves(ctx, body);
      if (!use_device) {
         EXPECT_LE(after, 104);
      } else {
         EXPECT_GT(after, 104);
      }
   }
}

/* The same block when more is live than any occupancy step holds, in a program
 * that will spill. There is no step to stay in, but it must still schedule.
 */
TEST_F(Agx3bComputeOccupancySchedule, PureLocalLoadBlockPastTheFile)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 160; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(b, v, agx_immediate(i * 16), agx_immediate(0),
                        AGX_FORMAT_I32, 0xf);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);
   agx_jmp_exec_any(b, body);

   b->cursor = agx_after_block(exit);
   agx_index out = acc;
   for (agx_index v : held)
      out = agx_fadd(b, out, v);
   agx_unit_test(b, out);
   agx_stop(b);

   const int before = block_peak_halves(ctx, body);
   ASSERT_GT(before, (int)agx_max_registers_for_occupancy(1));

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after scheduling past the file");
}

/* A single tap plus a buffer read misses both multi-read thresholds.
 * Keep them in flight together and fill their latency with independent ALU.
 */
TEST_F(Agx3bComputeOccupancySchedule, FogOverlapsSingleTapAndBufferRead)
{
   static const uint8_t module[32] = {
      0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
      0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
      0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
      0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
   };
   for (bool fog : {false, true}) {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
      agx_context *ctx = b->shader;
      if (fog)
         memcpy(ctx->nir->info.source_blake3, module, sizeof(module));
      agx_block *block = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index x = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(3, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = x;
      col->src[1] = y;
      agx_index tap = agx_temp(ctx, AGX_SIZE_32);
      agx_texture_sample_to(b, tap, coord, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
                            AGX_GATHER_NONE, false);
      agx_index a = agx_fmul(b, tap, x);
      agx_index v = y;
      for (unsigned i = 0; i < 16; ++i)
         v = agx_ffma(b, v, x, y);
      agx_index data = agx_temp(ctx, AGX_SIZE_32);
      agx_device_load_to(b, data, base, agx_zero(), AGX_FORMAT_I32, 1, 0, false);
      agx_unit_test(b, agx_ffma(b, data, a, v));

      agx_validate(ctx, "before fog scheduling");
      const int before = block_peak_halves(ctx, block);
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after fog scheduling");
      agx_sample_overlap_stats stats = {};
      agx_measure_sample_overlaps(ctx, &stats);
      EXPECT_EQ(stats.nonloop_mem_overlaps, unsigned(fog));
      if (fog)
         EXPECT_GT(stats.nonloop_issue_dist, 8u);
      else
         EXPECT_EQ(stats.nonloop_issue_dist, 1u);
      EXPECT_LE(block_peak_halves(ctx, block),
                agx_occupancy_for_register_count(before).max_registers);
   }
}

/* On G18G (AGX3D), compute loops with > 4 device loads enable m5_load_loop so
 * wide_flat tries 8- and 6-load windows (beyond the 4-load non-wide limit)
 * while load_growth keeps register pressure inside the shader's occupancy step
 * and static workgroup ceiling. */
TEST_F(Agx3bComputeOccupancySchedule, G18gLoadLoopUsesWideFlatWindowWithinStepCap)
{
   auto run_g18g_loop = [&](unsigned held_f32, unsigned num_loads,
                            unsigned wg_x, int *before_out,
                            int *after_out) -> unsigned {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, wg_x);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_context *ctx = b->shader;
      agx_block *body = build_device_load_loop(b, held_f32, num_loads);

      agx_validate(ctx, "before g18g load loop");
      *before_out = block_peak_halves(ctx, body);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g load loop");
      *after_out = block_peak_halves(ctx, body);

      unsigned loads_before_first_fadd = 0;
      agx_foreach_instr_in_block(body, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_first_fadd++;
      }
      return loads_before_first_fadd;
   };

   /* Positive case: 8 device loads in a loop with headroom inside the 104-half
    * (1024-thread) tier hoists > 4 loads via wide_flat without dropping an
    * occupancy step. */
   int before_wide = 0, after_wide = 0;
   const unsigned hoisted_wide =
      run_g18g_loop(8, 8, 128, &before_wide, &after_wide);
   ASSERT_LE(before_wide, 40);
   EXPECT_GT(hoisted_wide, 4u);
   EXPECT_LE(after_wide, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after_wide).max_threads, 1024u);

   /* Static workgroup cap: a 1024-thread workgroup near the 104-half ceiling
    * stays strictly inside 104 halves. */
   int before_1024 = 0, after_1024 = 0;
   run_g18g_loop(42, 8, 1024, &before_1024, &after_1024);
   ASSERT_GE(before_1024, 88);
   ASSERT_LE(before_1024, 104);
   EXPECT_LE(after_1024, 104);
}

/* On G18G (AGX3D), wide (> 4) load-loop windows must enforce modeled
 * power-of-2 RA demand (ra_size16) against the current occupancy tier ceiling
 * minus AGX_ILP_M5_OCCUPANCY_MARGIN, so vec3/vector rounding cannot push a
 * high-pressure loop across a post-RA occupancy boundary (e.g. 184 -> 200). */
TEST_F(Agx3bComputeOccupancySchedule, G18gLoadLoopWideWindowRespectsModeledRaTier)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   /* Hold 74 live f32s (148 halves) across the loop, then issue 6 vec3 device
    * loads (6 halves raw SSA each, 8 halves RA-aligned each) so raw SSA peak
    * sits inside 184 with >= 16 halves headroom while wide-window vec3 RA
    * demand would cross 184 if unchecked. */
   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 74; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 3);
      agx_device_load_to(b, v, base, agx_immediate(i * 12), AGX_FORMAT_I32, 0x7,
                         0, false);
      agx_instr *sp = agx_split(b, 3, v);
      for (unsigned c = 0; c < 3; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 3; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index out = held[0];
   for (unsigned i = 1; i < held.size(); ++i)
      out = agx_fadd(b, out, held[i]);
   agx_unit_test(b, out);

   auto block_ra_peak = [](agx_context *c, agx_block *blk) {
      agx_compute_liveness(c);
      std::vector<uint8_t> ra_sz(MAX2(c->alloc, 1u), 0);
      agx_foreach_instr_global(c, I) {
         agx_foreach_ssa_dest(I, d)
            ra_sz[I->dest[d].value] =
               util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
      std::vector<bool> live(MAX2(c->alloc, 1u), false);
      int out_h = 0;
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v) {
         live[v] = true;
         out_h += ra_sz[v];
      }
      int pressure = 0, peak = 0;
      agx_foreach_instr_in_block_rev(blk, I) {
         int delta = 0;
         agx_foreach_ssa_dest(I, d) {
            if (live[I->dest[d].value])
               delta -= ra_sz[I->dest[d].value];
         }
         agx_foreach_ssa_src(I, s) {
            bool dupe = false;
            for (unsigned i = 0; i < s; ++i) {
               if (agx_is_equiv(I->src[i], I->src[s])) {
                  dupe = true;
                  break;
               }
            }
            if (!dupe && !live[I->src[s].value])
               delta += ra_sz[I->src[s].value];
         }
         pressure += delta;
         peak = MAX2(peak, pressure);
         agx_foreach_ssa_dest(I, d)
            live[I->dest[d].value] = false;
         agx_foreach_ssa_src(I, s)
            live[I->src[s].value] = true;
      }
      return out_h + peak;
   };

   agx_validate(ctx, "before g18g vec3 high-pressure loop");
   const int raw_before = block_peak_halves(ctx, body);
   const int ra_before = block_ra_peak(ctx, body);
   ASSERT_LE(raw_before, 168);
   ASSERT_LE(ra_before, 184);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after g18g vec3 high-pressure loop");

   EXPECT_LE(block_ra_peak(ctx, body), 184);
   EXPECT_EQ(agx_occupancy_for_register_count(block_ra_peak(ctx, body)).max_threads,
             agx_occupancy_for_register_count(ra_before).max_threads);

   /* Above the 184-half (576-thread) tier, wide (> 4) load-loop windows stay
    * disabled on G18G so high-pressure 208-half loops cannot cross into the
    * 232-half (448-thread) tier post-RA. */
   agx_shader_key high_key;
   agx_builder *hb =
      make_compute_shader(&high_key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
   agx_device_key_set_target(&high_key.dev, AGX_CHIP_G18G);
   agx_context *hctx = hb->shader;
   agx_block *hbody = build_device_load_loop(hb, 88, 8);
   agx_validate(hctx, "before g18g 208-tier load loop");
   const int high_before = block_peak_halves(hctx, hbody);
   ASSERT_GT(high_before, 184);
   ASSERT_LE(high_before, 192);
   agx_ilp_schedule(hctx);
   agx_validate(hctx, "after g18g 208-tier load loop");
   unsigned high_hoisted = 0;
   agx_foreach_instr_in_block(hbody, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         high_hoisted++;
   }
   EXPECT_LE(high_hoisted, 4u);
   EXPECT_LE(block_peak_halves(hctx, hbody), 208);
}

/* On AGX3B compute, a single block with wide fan-out chains (where multiple
 * independent state chains depend on a shared producer from lane 0) can exceed
 * the 192-half register budget under bottom-up scheduling because every
 * bottom-up root order opens multiple chains before retiring the shared
 * producer. Verify that agx_pressure_schedule() invokes the top-down LIFO
 * fallback and brings the block cleanly under the 192-half budget. */
TEST_F(Agx3bComputeOccupancySchedule, TopDownFallbackDrainsFanOutChains)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(blk);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   /* Shared lane-0 producer feeding 4 independent 26-wide reduction chains
    * (each chain requires ~54 halves live at its crest; stacking all 4
    * simultaneously exceeds the 192-half AGX3B spill budget). */
   constexpr unsigned CHAINS = 4;
   constexpr unsigned WIDTH = 26;
   agx_index shared = agx_fadd(b, seed, agx_mov_imm(b, 32, 0x3f800000u));

   std::array<std::vector<agx_index>, CHAINS> vals;
   for (unsigned w = 0; w < WIDTH; ++w) {
      for (unsigned c = 0; c < CHAINS; ++c) {
         agx_index prev = w == 0 ? shared : vals[c][w - 1];
         agx_index k = agx_mov_imm(b, 32, 0x3f800000u + (c << 8) + w);
         vals[c].push_back(agx_ffma(b, prev, shared, k));
      }
   }

   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned c = 0; c < CHAINS; ++c) {
      agx_index acc = vals[c][0];
      for (unsigned w = 1; w < WIDTH; ++w)
         acc = agx_fadd(b, acc, vals[c][w]);
      sum = agx_fadd(b, sum, acc);
   }

   agx_device_store(b, sum, base, agx_immediate(0), AGX_FORMAT_I32,
                    BITFIELD_MASK(1), 0, 0);
   agx_stop(b);

   agx_validate(ctx, "before top-down fan-out schedule");
   const int peak_before = block_peak_halves(ctx, blk);
   ASSERT_GT(peak_before, 192);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after top-down fan-out schedule");

   const int peak_after = block_peak_halves(ctx, blk);
   EXPECT_LT(peak_after, 128);
}

/* Backwards, consuming the next add opens one more live value. Opening an
 * FFMA instead would need two more. A greedy bottom-up walk can accumulate
 * all terms before it schedules the first FFMA. A forward walk can retire
 * each term into the sum as soon as its three inputs are ready.
 */
TEST_F(Agx3bComputeOccupancySchedule, ScheduleWideSumOfProducts)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S, 256);
   agx_context *ctx = b->shader;
   agx_block *blk = list_first_entry(&ctx->blocks, agx_block, link);
   b->cursor = agx_after_block(blk);
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   /* 112 live FP32 terms need 224 halves, exceeding the 192-half budget. */
   std::array<agx_index, 112> terms;
   for (unsigned i = 0; i < terms.size(); ++i) {
      auto input = [&](unsigned j) {
         return agx_fadd(b, seed, agx_mov_imm(b, 32, 0x3f800000u + 3 * i + j));
      };
      agx_index x = input(0), y = input(1), z = input(2);
      terms[i] = agx_ffma(b, x, y, z);
   }

   agx_index sum = seed;
   for (agx_index term : terms)
      sum = agx_fadd(b, sum, term);
   agx_unit_test(b, sum);

   agx_validate(ctx, "before scheduling wide reduction");
   ASSERT_GT(block_peak_halves(ctx, blk), AGX3B_NUM_REGS);
   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after scheduling wide reduction");
   EXPECT_LE(block_peak_halves(ctx, blk), AGX3B_NUM_REGS);
}

/* G18G compute ILP load-window scheduling:
 * 1. Sub-peak non-loop blocks with 2-3 device loads batch strictly inside
 *    agx3_cs_step_ra_cap (agx3_subpeak_load_mode) even when another block sits
 *    near the static occupancy tier ceiling (load_cap == 0), never crossing
 *    the static occupancy tier.
 * 2. Full-budget compute loops near the static occupancy tier ceiling keep
 *    zero-growth strict RA demand without dropping an occupancy tier. */
TEST_F(Agx3bComputeOccupancySchedule, G18GSubpeakLoadModeAndZeroGrowthRespectStaticTiers)
{
   /* Case 1: sub-peak entry block (3 device loads) + peak block near 104h. */
   {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *peak_blk = agx_test_block(ctx);
      agx_block_add_successor(entry, peak_blk);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 3; ++i) {
         agx_index v = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(b, v, base, agx_immediate(i * 64),
                            AGX_FORMAT_I32, 0x1, 2, false);
         sum = agx_fadd(b, sum, v);
      }

      /* Peak block holds 45 live f32s + sum + base (~94 halves -> load_cap=0
       * in the 104-half 1024-thread tier, while agx3_cs_step_ra_cap = 96). */
      b->cursor = agx_after_block(peak_blk);
      std::vector<agx_index> vals;
      for (unsigned i = 0; i < 45; ++i)
         vals.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));
      agx_index out = sum;
      for (unsigned i = 0; i < vals.size(); ++i)
         out = agx_fadd(b, out, vals[i]);
      agx_unit_test(b, out);

      agx_validate(ctx, "before g18g subpeak nonloop loads");
      const int peak_before = block_peak_halves(ctx, peak_blk);
      ASSERT_GT(peak_before, 88);
      ASSERT_LE(peak_before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g subpeak nonloop loads");

      unsigned hoisted = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            hoisted++;
      }
      EXPECT_GE(hoisted, 2u);
      EXPECT_LE(block_peak_halves(ctx, entry), 96);
      EXPECT_LE(block_peak_halves(ctx, peak_blk), 104);
      EXPECT_EQ(
         agx_occupancy_for_register_count(block_peak_halves(ctx, peak_blk))
            .max_threads,
         1024u);
   }

   /* Case 2: full-budget compute loop near the 104-half static tier ceiling. */
   {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;

      agx_block *body = build_device_load_loop(b, 43, 4);
      agx_validate(ctx, "before g18g zero-growth loop");
      const int before = block_peak_halves(ctx, body);
      ASSERT_GT(before, 88);
      ASSERT_LE(before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g zero-growth loop");

      const int after = block_peak_halves(ctx, body);
      EXPECT_LE(after, 104);
      EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads,
                agx_occupancy_for_register_count(before).max_threads);
   }
}

TEST_F(Agx3bComputeOccupancySchedule, G18GMatmadLoopSchedulesUnderRaCap)
{
   auto loads_before_fadd = [](agx_block *blk) {
      unsigned count = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            count++;
      }
      return count;
   };

   auto build_case = [&](struct agx_shader_key *key,
                         struct agx_shader_info *out, unsigned live_32_count,
                         bool with_matmad, bool emit_g18g) {
      memset(out, 0, sizeof(*out));
      const enum agx_chip chip = emit_g18g ? AGX_CHIP_G18G : AGX_CHIP_G17S;
      agx_builder *b =
         make_compute_shader(key, AGX_ISA_ENCODING_AGX3C, chip, 128);
      if (emit_g18g)
         agx_device_key_set_target(&key->dev, AGX_CHIP_G18G);
      key->has_scratch = true;
      agx_context *ctx = b->shader;
      ctx->out = out;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(latch, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < live_32_count; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(loop);
      agx_index idx = agx_mov_imm(b, 32, 0);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }

      if (with_matmad) {
         const unsigned bf16_type =
            AGX3_MATRIX_INPUT_BF16 | (AGX3_MATRIX_INPUT_BF16 << 4) |
            AGX3_MATRIX_ZERO_ACCUM;
         std::vector<agx_index> a_elems, b_elems;
         for (unsigned c = 0; c < 8; ++c)
            a_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
         agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
         agx_instr *col_a = agx_collect_to(b, mat_a, 8);
         for (unsigned c = 0; c < 8; ++c)
            col_a->src[c] = a_elems[c];
         for (unsigned c = 0; c < 8; ++c)
            b_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
         agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
         agx_instr *col_b = agx_collect_to(b, mat_b, 8);
         for (unsigned c = 0; c < 8; ++c)
            col_b->src[c] = b_elems[c];
         agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, 8);
         agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
         agx_instr *mm_sp = agx_split(b, 8, mm_dst);
         for (unsigned c = 0; c < 8; ++c)
            mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         acc = agx_fadd(b, acc, mm_sp->dest[0]);
      }

      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, held.front());

      return std::make_pair(ctx, loop);
   };

   /* Case 1: G18G cooperative-matrix loop with load_cap == 0 (peak ~138h,
    * cs_ra_peak ~150h) schedules under the occupancy-tier RA cap, hoists
    * independent loads ahead of the first consumer, and sets
    * m5_matmad_ilp_capped without spilling. */
   {
      struct agx_shader_key key;
      struct agx_shader_info out;
      auto [ctx, loop] = build_case(&key, &out, 56, true, true);
      agx_validate(ctx, "before g18g matmad ra cap");
      const int peak = block_peak_halves(ctx, loop);
      ASSERT_GT(peak, 128);
      ASSERT_EQ(agx_ilp_m5_device_load_cap(peak), 0);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g matmad ra cap");

      EXPECT_TRUE(ctx->out->m5_matmad_ilp_capped);
      EXPECT_GT(ctx->m5_hoist_ra_cap, 0u);
      EXPECT_GE(loads_before_fadd(loop), 2u);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->out->stats.spills, 0u);
      EXPECT_LE(ctx->max_reg + 1u, 184u);
   }

   /* Case 2: Non-matmad G18G loop at the same pressure stays untouched. */
   {
      struct agx_shader_key key;
      struct agx_shader_info out;
      auto [ctx, loop] = build_case(&key, &out, 64, false, true);
      agx_validate(ctx, "before g18g non-matmad control");
      const int peak = block_peak_halves(ctx, loop);
      ASSERT_GT(peak, 128);
      ASSERT_EQ(agx_ilp_m5_device_load_cap(peak), 0);

      std::vector<agx_instr *> before_order;
      agx_foreach_instr_in_block(loop, I)
         before_order.push_back(I);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g non-matmad control");

      EXPECT_FALSE(ctx->out->m5_matmad_ilp_capped);
      std::vector<agx_instr *> after_order;
      agx_foreach_instr_in_block(loop, I)
         after_order.push_back(I);
      EXPECT_EQ(after_order, before_order);
   }

   /* Case 3: G18G matmad loop near the 256-half spill ceiling skips the
    * occupancy-tier cap so scheduling never pushes it into spilling. */
   {
      struct agx_shader_key key;
      struct agx_shader_info out;
      auto [ctx, loop] = build_case(&key, &out, 112, true, true);
      agx_validate(ctx, "before g18g matmad near spill");
      ASSERT_GE(block_peak_halves(ctx, loop), 240);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g matmad near spill");

      EXPECT_FALSE(ctx->out->m5_matmad_ilp_capped);
   }
}

TEST_F(Agx3bComputeOccupancySchedule, G18GDirectMatmadLocalStoreSkipsIlpHoist)
{
   auto run_case = [&](bool direct_stores, bool expect_ilp_capped) {
      struct agx_shader_key key;
      struct agx_shader_info out;
      memset(&out, 0, sizeof(out));
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;
      ctx->out = &out;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(latch, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index laddr = agx_preload(b, agx_register(4, AGX_SIZE_16));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < 60; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(loop);
      agx_index idx = agx_mov_imm(b, 32, 0);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         agx_index st_val = sp->dest[0];
         if (!direct_stores)
            st_val = agx_fadd(b, st_val, agx_mov_imm(b, 32, 0x3f800000u));
         agx_local_store(b, st_val, agx_immediate(i * 4), laddr, AGX_FORMAT_I32,
                         0x1);
         acc = agx_fadd(b, acc, sp->dest[1]);
      }

      const unsigned bf16_type =
         AGX3_MATRIX_INPUT_BF16 | (AGX3_MATRIX_INPUT_BF16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      std::vector<agx_index> a_elems, b_elems;
      for (unsigned c = 0; c < 8; ++c)
         a_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_a = agx_collect_to(b, mat_a, 8);
      for (unsigned c = 0; c < 8; ++c)
         col_a->src[c] = a_elems[c];
      for (unsigned c = 0; c < 8; ++c)
         b_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_b = agx_collect_to(b, mat_b, 8);
      for (unsigned c = 0; c < 8; ++c)
         col_b->src[c] = b_elems[c];
      agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
      agx_instr *mm_sp = agx_split(b, 8, mm_dst);
      for (unsigned c = 0; c < 8; ++c)
         mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, mm_sp->dest[0]);

      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, held.front());

      agx_validate(ctx, "before g18g direct local_store ilp check");
      const int peak = block_peak_halves(ctx, loop);
      ASSERT_GT(peak, 128);
      ASSERT_EQ(agx_ilp_m5_device_load_cap(peak), 0);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g direct local_store ilp check");

      EXPECT_EQ(ctx->out->m5_matmad_ilp_capped, expect_ilp_capped);
   };

   /* Direct-copy bf16/f16-like loop skips g18_matmad_loop load hoisting. */
   run_case(true, false);
   /* ALU-converted f32/quantized-like loop keeps g18_matmad_loop scheduling. */
   run_case(false, true);
}

TEST_F(Agx3bComputeOccupancySchedule,
       G18GF2F16NarrowingLocalStoreSkipsIlpLoadHoistAtLowPeak)
{
   auto run_case = [&](bool f2f16_narrow, bool expect_hoisted_past_store) {
      struct agx_shader_key key;
      struct agx_shader_info out;
      memset(&out, 0, sizeof(out));
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;
      ctx->out = &out;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(latch, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index laddr = agx_preload(b, agx_register(4, AGX_SIZE_16));

      b->cursor = agx_after_block(loop);
      agx_index idx = agx_mov_imm(b, 32, 0);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         agx_index st_val;
         if (f2f16_narrow) {
            agx_index h0 = agx_temp(ctx, AGX_SIZE_16);
            agx_index h1 = agx_temp(ctx, AGX_SIZE_16);
            agx_fadd_to(b, h0, sp->dest[0], agx_negzero());
            agx_fadd_to(b, h1, sp->dest[1], agx_negzero());
            st_val = agx_vec_temp(ctx, AGX_SIZE_16, 2);
            agx_instr *col = agx_collect_to(b, st_val, 2);
            col->src[0] = h0;
            col->src[1] = h1;
            agx_local_store(b, st_val, agx_immediate(i * 4), laddr,
                            AGX_FORMAT_I16, 0x3);
         } else {
            st_val = agx_fadd(b, sp->dest[0], agx_mov_imm(b, 32, 0x3f800000u));
            agx_local_store(b, st_val, agx_immediate(i * 4), laddr,
                            AGX_FORMAT_I32, 0x1);
         }
         acc = agx_fadd(b, acc, sp->dest[2]);
      }

      const unsigned f16_type =
         AGX3_MATRIX_INPUT_F16 | (AGX3_MATRIX_INPUT_F16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      std::vector<agx_index> a_elems, b_elems;
      for (unsigned c = 0; c < 8; ++c) {
         a_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
         b_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
      }
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_a = agx_collect_to(b, mat_a, 8);
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_b = agx_collect_to(b, mat_b, 8);
      for (unsigned c = 0; c < 8; ++c) {
         col_a->src[c] = a_elems[c];
         col_b->src[c] = b_elems[c];
      }
      agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), f16_type);
      agx_instr *mm_sp = agx_split(b, 8, mm_dst);
      for (unsigned c = 0; c < 8; ++c)
         mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, mm_sp->dest[0]);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before g18g f2f16 local_store low-peak ilp check");
      const int peak = block_peak_halves(ctx, loop);
      ASSERT_GT(agx_ilp_m5_device_load_cap(peak), 0);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g f2f16 local_store low-peak ilp check");

      unsigned loads_before_first_store = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_LOCAL_STORE)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_first_store++;
      }
      if (expect_hoisted_past_store)
         EXPECT_GT(loads_before_first_store, 1u);
      else
         EXPECT_EQ(loads_before_first_store, 1u);
   };

   /* Narrowing f2f16 tile-load loop skips agx_ilp_schedule_ex load hoisting
    * even when load_cap > 0 (e.g. after #5016 upfront loop sinking). */
   run_case(true, false);
   /* Non-trivial ALU before local_store still hoists loads past stores. */
   run_case(false, true);
}

TEST_F(Agx3bComputeOccupancySchedule,
       G18GMatmadFastLoopUsesSiblingProgramRaTierHeadroom)
{
   /* When a loop-versioned fast matmad loop drops into the 137..144 half dead
    * zone (where cur_top=144 has < 8h headroom and next_top-16=144 also has
    * < 8h headroom) while a sibling fallback block already puts the shader in
    * the 160-half occupancy tier, g18_matmad_ra_cap must use the shader's
    * 160-half tier so the fast loop keeps matmad/load ILP scheduling. */
   struct agx_shader_key key;
   struct agx_shader_info out;
   memset(&out, 0, sizeof(out));
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;
   agx_context *ctx = b->shader;
   ctx->out = &out;

   agx_block *entry = agx_start_block(ctx);
   agx_block *fast_loop = agx_test_block(ctx);
   fast_loop->loop_header = true;
   agx_block *fast_latch = agx_test_block(ctx);
   agx_block *slow_blk = agx_test_block(ctx);
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, fast_loop);
   agx_block_add_successor(entry, slow_blk);
   agx_block_add_successor(fast_loop, fast_latch);
   agx_block_add_successor(fast_latch, fast_loop);
   agx_block_add_successor(fast_loop, exit);
   agx_block_add_successor(slow_blk, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index laddr = agx_preload(b, agx_register(4, AGX_SIZE_16));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 57; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   /* Fast matmad loop sitting around ~140-144 RA halves (dead zone if judged
    * only against its own block peak). */
   b->cursor = agx_after_block(fast_loop);
   agx_index idx = agx_mov_imm(b, 32, 0);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      agx_index st_val =
         agx_fadd(b, sp->dest[0], agx_mov_imm(b, 32, 0x3f800000u));
      agx_local_store(b, st_val, agx_immediate(i * 4), laddr, AGX_FORMAT_I32,
                      0x1);
      acc = agx_fadd(b, acc, sp->dest[1]);
   }
   std::vector<agx_index> a_elems, b_elems;
   for (unsigned c = 0; c < 8; ++c) {
      a_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
      b_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
   }
   agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
   agx_instr *col_a = agx_collect_to(b, mat_a, 8);
   agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
   agx_instr *col_b = agx_collect_to(b, mat_b, 8);
   for (unsigned c = 0; c < 8; ++c) {
      col_a->src[c] = a_elems[c];
      col_b->src[c] = b_elems[c];
   }
   const unsigned f16_type =
      AGX3_MATRIX_INPUT_F16 | (AGX3_MATRIX_INPUT_F16 << 4) |
      AGX3_MATRIX_ZERO_ACCUM;
   agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, 8);
   agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), f16_type);
   agx_instr *mm_sp = agx_split(b, 8, mm_dst);
   for (unsigned c = 0; c < 8; ++c)
      mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
   acc = agx_fadd(b, acc, mm_sp->dest[0]);
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   /* Sibling fallback block putting the shader in the 160-half tier (~152h). */
   b->cursor = agx_after_block(slow_blk);
   std::vector<agx_index> extra;
   for (unsigned i = 0; i < 16; ++i)
      extra.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index s = agx_mov_imm(b, 32, 0);
   for (agx_index e : extra)
      s = agx_fadd(b, s, e);
   for (agx_index h : held)
      s = agx_fadd(b, s, h);
   agx_unit_test(b, s);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, held.front());

   agx_validate(ctx, "before sibling tier matmad check");
   const int fast_peak = block_peak_halves(ctx, fast_loop);
   const int slow_peak = block_peak_halves(ctx, slow_blk);
   ASSERT_GE(fast_peak, 136);
   ASSERT_LE(fast_peak, 144);
   ASSERT_GT(slow_peak, 144);
   ASSERT_LE(slow_peak, 160);
   ASSERT_EQ(agx_ilp_m5_device_load_cap(slow_peak), 0);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after sibling tier matmad check");

   EXPECT_TRUE(ctx->out->m5_matmad_ilp_capped);
}

TEST_F(Agx3bComputeOccupancySchedule,
       G18GDirectMatmadLoopHoistsTrailingBarrier)
{
   /* Raw direct-load matmad loops on G18G (f16/bf16) skip full ILP load
    * hoisting to keep their pre-barrier copy waves intact, but must still
    * hoist a trailing threadgroup barrier ahead of the final register-only
    * matmad16 pair. Narrowing f2f16 loops (f32) and barriers preceded by a
    * local_store must keep the barrier in place. */
   enum case_kind {
      CASE_RAW_DIRECT,
      CASE_LEADING_BARRIER,
      CASE_LEADING_MOV_BARRIER,
      CASE_F2F16_NARROW,
      CASE_POST_MATMAD_LOCAL_STORE,
   };

   auto run_case = [&](case_kind kind, bool expect_hoisted) {
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 128);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(latch, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index laddr = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index seed = agx_mov_imm(b, 32, 0);

      b->cursor = agx_after_block(loop);
      if (kind == CASE_LEADING_BARRIER) {
         agx_scoped_barrier_agx3(b, 0x1);
      } else if (kind == CASE_LEADING_MOV_BARRIER) {
         seed = agx_mov(b, seed);
         agx_scoped_barrier_agx3(b, 0x1);
      }
      agx_index idx = seed;
      agx_index acc = agx_mov_imm(b, 32, 0);

      for (unsigned i = 0; i < 4; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         if (kind == CASE_F2F16_NARROW) {
            agx_instr *sp = agx_split(b, 4, v);
            for (unsigned c = 0; c < 4; ++c)
               sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
            agx_index h0 = agx_temp(ctx, AGX_SIZE_16);
            agx_index h1 = agx_temp(ctx, AGX_SIZE_16);
            agx_fadd_to(b, h0, sp->dest[0], agx_negzero());
            agx_fadd_to(b, h1, sp->dest[1], agx_negzero());
            agx_index st_val = agx_vec_temp(ctx, AGX_SIZE_16, 2);
            agx_instr *col = agx_collect_to(b, st_val, 2);
            col->src[0] = h0;
            col->src[1] = h1;
            agx_local_store(b, st_val, agx_immediate(i * 4), laddr,
                            AGX_FORMAT_I16, 0x3);
            acc = agx_fadd(b, acc, sp->dest[2]);
         } else {
            agx_local_store(b, v, agx_immediate(i * 16), laddr,
                            AGX_FORMAT_I32, 0xf);
         }
      }
      agx_scoped_barrier_agx3(b, 0x1);

      agx_index la0 = agx_vec_temp(ctx, AGX_SIZE_16, 4);
      agx_index la1 = agx_vec_temp(ctx, AGX_SIZE_16, 4);
      agx_index lb0 = agx_vec_temp(ctx, AGX_SIZE_16, 4);
      agx_index lb1 = agx_vec_temp(ctx, AGX_SIZE_16, 4);
      agx_local_load_to(b, la0, agx_immediate(0), laddr, AGX_FORMAT_I16, 0xf);
      agx_local_load_to(b, la1, agx_immediate(8), laddr, AGX_FORMAT_I16, 0xf);
      agx_local_load_to(b, lb0, agx_immediate(16), laddr, AGX_FORMAT_I16, 0xf);
      agx_local_load_to(b, lb1, agx_immediate(24), laddr, AGX_FORMAT_I16, 0xf);
      agx_instr *spa0 = agx_split(b, 4, la0);
      agx_instr *spa1 = agx_split(b, 4, la1);
      agx_instr *spb0 = agx_split(b, 4, lb0);
      agx_instr *spb1 = agx_split(b, 4, lb1);
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_a = agx_collect_to(b, mat_a, 8);
      agx_instr *col_b = agx_collect_to(b, mat_b, 8);
      for (unsigned c = 0; c < 4; ++c) {
         spa0->dest[c] = agx_temp(ctx, AGX_SIZE_16);
         spa1->dest[c] = agx_temp(ctx, AGX_SIZE_16);
         spb0->dest[c] = agx_temp(ctx, AGX_SIZE_16);
         spb1->dest[c] = agx_temp(ctx, AGX_SIZE_16);
         col_a->src[c] = spa0->dest[c];
         col_a->src[4 + c] = spa1->dest[c];
         col_b->src[c] = spb0->dest[c];
         col_b->src[4 + c] = spb1->dest[c];
      }

      const unsigned f16_type =
         AGX3_MATRIX_INPUT_F16 | (AGX3_MATRIX_INPUT_F16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      agx_index mm0 = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_index mm1 = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(b, mm0, mat_a, mat_b, agx_null(), f16_type);
      agx_instr *sp0 = agx_split(b, 8, mm0);
      for (unsigned c = 0; c < 8; ++c)
         sp0->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      agx_matmad16_agx3_to(b, mm1, mat_a, mat_b, agx_null(), f16_type);
      agx_instr *sp1 = agx_split(b, 8, mm1);
      for (unsigned c = 0; c < 8; ++c)
         sp1->dest[c] = agx_temp(ctx, AGX_SIZE_32);

      if (kind == CASE_POST_MATMAD_LOCAL_STORE) {
         agx_local_store(b, sp1->dest[0], agx_immediate(64), laddr,
                         AGX_FORMAT_I32, 0x1);
      }
      agx_scoped_barrier_agx3(b, 0x1);

      acc = agx_fadd(b, acc, sp0->dest[0]);
      acc = agx_fadd(b, acc, sp1->dest[0]);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before g18g trailing matmad barrier hoist");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after g18g trailing matmad barrier hoist");

      unsigned loads_before_first_store = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_LOCAL_STORE)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_first_store++;
      }
      EXPECT_EQ(loads_before_first_store, 1u);

      const bool has_leading_bar =
         kind == CASE_LEADING_BARRIER || kind == CASE_LEADING_MOV_BARRIER;
      const unsigned expected_barriers = has_leading_bar ? 3u : 2u;
      if (kind == CASE_LEADING_BARRIER) {
         agx_instr *first = agx_first_instr(loop);
         ASSERT_NE(first, nullptr);
         EXPECT_EQ(first->op, AGX_OPCODE_SCOPED_BARRIER_AGX3);
      }

      unsigned barriers_seen = 0;
      unsigned matmads_after_last_bar = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3) {
            barriers_seen++;
         } else if (barriers_seen == expected_barriers &&
                    I->op == AGX_OPCODE_MATMAD16_AGX3) {
            matmads_after_last_bar++;
         }
      }
      EXPECT_EQ(barriers_seen, expected_barriers);
      if (expect_hoisted)
         EXPECT_EQ(matmads_after_last_bar, 2u);
      else
         EXPECT_EQ(matmads_after_last_bar, 0u);
   };

   run_case(CASE_RAW_DIRECT, true);
   run_case(CASE_LEADING_BARRIER, true);
   run_case(CASE_LEADING_MOV_BARRIER, true);
   run_case(CASE_F2F16_NARROW, false);
   run_case(CASE_POST_MATMAD_LOCAL_STORE, false);
}

TEST_F(Agx3bComputeOccupancySchedule,
       G18GF2F16MatmadLoadHoistSetsMatmadIlpCapped)
{
   enum case_kind {
      CASE_F2F16_HOISTED,
      CASE_RAW_DIRECT,
      CASE_NO_HOIST,
      CASE_SINGLE_LOAD,
      CASE_NON_G18G,
   };

   auto run_case = [&](case_kind kind, bool expect_capped) {
      struct agx_shader_key key;
      struct agx_shader_info out;
      memset(&out, 0, sizeof(out));
      const enum agx_chip chip =
         kind == CASE_NON_G18G ? AGX_CHIP_G17G : AGX_CHIP_G18G;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, chip, 128);
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;
      agx_context *ctx = b->shader;
      ctx->out = &out;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      if (kind == CASE_NO_HOIST)
         loop->no_hoist_loads = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(latch, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index laddr = agx_preload(b, agx_register(4, AGX_SIZE_16));

      b->cursor = agx_after_block(loop);
      agx_index idx = agx_mov_imm(b, 32, 0);
      agx_index acc = agx_mov_imm(b, 32, 0);
      const unsigned nr_loads = kind == CASE_SINGLE_LOAD ? 1u : 4u;
      for (unsigned i = 0; i < nr_loads; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 16), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         if (kind == CASE_RAW_DIRECT) {
            agx_local_store(b, sp->dest[0], agx_immediate(i * 4), laddr,
                            AGX_FORMAT_I32, 0x1);
         } else {
            agx_index h0 = agx_temp(ctx, AGX_SIZE_16);
            agx_index h1 = agx_temp(ctx, AGX_SIZE_16);
            agx_fadd_to(b, h0, sp->dest[0], agx_negzero());
            agx_fadd_to(b, h1, sp->dest[1], agx_negzero());
            agx_index st_val = agx_vec_temp(ctx, AGX_SIZE_16, 2);
            agx_instr *col = agx_collect_to(b, st_val, 2);
            col->src[0] = h0;
            col->src[1] = h1;
            agx_local_store(b, st_val, agx_immediate(i * 4), laddr,
                            AGX_FORMAT_I16, 0x3);
         }
         acc = agx_fadd(b, acc, sp->dest[2]);
      }

      const unsigned f16_type =
         AGX3_MATRIX_INPUT_F16 | (AGX3_MATRIX_INPUT_F16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      std::vector<agx_index> a_elems, b_elems;
      for (unsigned c = 0; c < 8; ++c) {
         a_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
         b_elems.push_back(agx_mov_imm(b, 16, 0x3c00u + c));
      }
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_a = agx_collect_to(b, mat_a, 8);
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, 8);
      agx_instr *col_b = agx_collect_to(b, mat_b, 8);
      for (unsigned c = 0; c < 8; ++c) {
         col_a->src[c] = a_elems[c];
         col_b->src[c] = b_elems[c];
      }
      agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), f16_type);
      agx_instr *mm_sp = agx_split(b, 8, mm_dst);
      for (unsigned c = 0; c < 8; ++c)
         mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, mm_sp->dest[0]);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before g18g f2f16 matmad hoist cap check");
      agx_ilp_schedule(ctx);
      EXPECT_FALSE(ctx->out->m5_matmad_ilp_capped);

      ctx->m5_hoist_window = AGX_HOIST_WINDOW;
      agx_hoist_loads(ctx);
      agx_validate(ctx, "after g18g f2f16 matmad hoist cap check");

      EXPECT_EQ(ctx->out->m5_matmad_ilp_capped, expect_capped);
      if (kind == CASE_F2F16_HOISTED) {
         unsigned loads_before_first_store = 0;
         agx_foreach_instr_in_block(loop, I) {
            if (I->op == AGX_OPCODE_LOCAL_STORE)
               break;
            if (I->op == AGX_OPCODE_DEVICE_LOAD)
               loads_before_first_store++;
         }
         EXPECT_GT(loads_before_first_store, 1u);
      }
   };

   run_case(CASE_F2F16_HOISTED, true);
   run_case(CASE_RAW_DIRECT, false);
   run_case(CASE_NO_HOIST, false);
   run_case(CASE_SINGLE_LOAD, false);
   run_case(CASE_NON_G18G, false);
}

/* Wide-load spill rescue on G18G compute loops: a batched outer-product body
 * that loads A[0], then all 8 columns of B (4x vec4 = 32 half-regs each,
 * 256 half-regs total), then A[1] and reuses B[0..7] overflows 248 halves
 * under row-major scheduling. Column-batched wide device-load slicing groups
 * all 4 vec4 loads of each column into one slice and drains both rows' uses
 * of column c before opening column c+1, cutting peak pressure below 248
 * halves while keeping the column's 4 vec4 loads batched together. */
TEST_F(Agx3bComputeOccupancySchedule, DevLoadSliceSpillRescueBatchesColumns)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;
   agx_context *ctx = b->shader;

   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
   constexpr unsigned NR_ROWS = 2;
   constexpr unsigned NR_COLS = 8;
   constexpr unsigned NR_VECS = 4;
   agx_index acc_in[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r) {
      for (unsigned c = 0; c < NR_COLS; ++c) {
         acc_in[r][c] =
            agx_preload(b, agx_register(10 + (r * NR_COLS + c) * 2, AGX_SIZE_32));
      }
   }

   b->cursor = agx_after_block(loop);

   auto make_ro_load = [&](agx_index dst, agx_index base, agx_index idx,
                           unsigned mask) {
      agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                        mask, 0, false);
      L->memory_can_reorder = true;
      return L;
   };

   /* Row 0 narrow A loads (4 weights + 1 per-row scale). */
   agx_index a_val[NR_ROWS][NR_VECS];
   agx_index scale[NR_ROWS];
   for (unsigned v = 0; v < NR_VECS; ++v) {
      agx_index off = agx_iadd(b, iv, agx_immediate(v * 4), 0);
      a_val[0][v] = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(a_val[0][v], base_a, off, 0x1);
   }
   {
      agx_index off = agx_iadd(b, iv, agx_immediate(16), 0);
      scale[0] = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(scale[0], base_a, off, 0x1);
   }

   /* All 8 columns of B (4x vec4 per column = 256 half-regs) + row 0 dots. */
   agx_index b_elems[NR_COLS][NR_VECS][4];
   agx_index acc[NR_ROWS][NR_COLS];
   for (unsigned c = 0; c < NR_COLS; ++c) {
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned v = 0; v < NR_VECS; ++v) {
         agx_index off = agx_iadd(b, iv, agx_immediate((c * NR_VECS + v) * 4), 0);
         agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         make_ro_load(vec, base_b, off, 0xf);
         agx_instr *sp = agx_split(b, 4, vec);
         for (unsigned k = 0; k < 4; ++k) {
            sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
            b_elems[c][v][k] = sp->dest[k];
            sum = agx_ffma(b, b_elems[c][v][k], a_val[0][v], sum);
         }
      }
      acc[0][c] = agx_ffma(b, sum, scale[0], acc_in[0][c]);
   }

   /* Row 1 narrow A loads (4 weights + 1 per-row scale) + row 1 dots reusing
    * B[0..7]. Because scale[1] is already live across row 1's loop-carried
    * accumulators (delta=+2) while row 0's scale[0] is not (delta=+4), greedy
    * scheduling drains all 8 columns of row 1 first and holds all 256 halves
    * of B[0..7] live simultaneously unless column-batched wide device-load
    * slicing intervenes. */
   for (unsigned v = 0; v < NR_VECS; ++v) {
      agx_index off = agx_iadd(b, iv, agx_immediate(64 + v * 4), 0);
      a_val[1][v] = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(a_val[1][v], base_a, off, 0x1);
   }
   {
      agx_index off = agx_iadd(b, iv, agx_immediate(80), 0);
      scale[1] = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(scale[1], base_a, off, 0x1);
   }
   for (unsigned c = 0; c < NR_COLS; ++c) {
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned v = NR_VECS; v > 0; --v) {
         const unsigned vi = v - 1;
         for (unsigned k = 0; k < 4; ++k)
            sum = agx_ffma(b, b_elems[c][vi][k], a_val[1][vi], sum);
      }
      acc[1][c] = agx_ffma(b, sum, scale[1], acc_in[1][c]);
   }

   b->cursor = agx_after_block(exit);
   for (unsigned r = 0; r < NR_ROWS; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         agx_unit_test(b, acc[r][c]);

   agx_validate(ctx, "before dev load slice spill rescue");
   const int peak_before = block_peak_halves(ctx, loop);
   ASSERT_GT(peak_before, 248);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after dev load slice spill rescue");

   const int peak_after = block_peak_halves(ctx, loop);
   EXPECT_LE(peak_after, 144) << "before=" << peak_before << " after=" << peak_after;

   /* Verify vec4 B loads are batched (consecutive runs of 4 vec4 loads with
    * only address/split ops in between, not serialized one-by-one across
    * every FFMA). */
   unsigned max_ffma_gap_within_col = 0;
   unsigned vec4_seen = 0;
   unsigned ffmas_since_vec4 = 0;
   agx_foreach_instr_in_block(loop, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD && agx_index_size_16(I->dest[0]) == 8) {
         if ((vec4_seen % NR_VECS) != 0)
            max_ffma_gap_within_col = MAX2(max_ffma_gap_within_col, ffmas_since_vec4);
         vec4_seen++;
         ffmas_since_vec4 = 0;
      } else if (I->op == AGX_OPCODE_FFMA) {
         ffmas_since_vec4++;
      }
   }
   EXPECT_EQ(vec4_seen, NR_COLS * NR_VECS);
   EXPECT_EQ(max_ffma_gap_within_col, 0u);
}

/* Subgroup shared-memory barrier (AGX3_BARRIER_SCOPE_SUBGROUP_SHARED) only
 * orders local memory accesses. During spill rescue, provably immutable
 * (memory_can_reorder) device loads may cross it so wide B-tile loads can be
 * sliced across row 0 and row 1, while local_store -> barrier -> local_load
 * ordering remains strictly preserved. Non-reorderable device loads, real
 * workgroup barriers (AGX3_BARRIER_SCOPE_THREADGROUP), and non-spilling blocks
 * must keep device loads strictly ordered across the barrier. */
TEST_F(Agx3bComputeOccupancySchedule,
       SubgroupSharedBarrierSpillRescuePositiveAndNegative)
{
   enum case_kind {
      CASE_POS_REORDERABLE_SUBGROUP_SHARED,
      CASE_NEG_NON_REORDERABLE,
      CASE_NEG_WORKGROUP_BARRIER,
      CASE_NEG_NON_SPILLING,
      CASE_NEG_REMAT_MARGIN,
   };

   auto run_case = [&](case_kind kind) {
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
      agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index laddr = agx_preload(b, agx_register(10, AGX_SIZE_16));

      b->cursor = agx_after_block(loop);
      const unsigned nr_cols =
         kind == CASE_NEG_NON_SPILLING ? 2u
         : (kind == CASE_NEG_REMAT_MARGIN ? 7u : 8u);
      constexpr unsigned NR_VECS = 4;
      const bool reorderable = kind != CASE_NEG_NON_REORDERABLE;
      const enum agx3_barrier_scope scope =
         kind == CASE_NEG_WORKGROUP_BARRIER
            ? AGX3_BARRIER_SCOPE_THREADGROUP
            : AGX3_BARRIER_SCOPE_SUBGROUP_SHARED;

      auto make_load = [&](agx_index dst, agx_index base, agx_index idx,
                           unsigned mask) {
         agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                           mask, 0, false);
         L->memory_can_reorder = reorderable;
         return L;
      };

      /* Row 0: load scale -> local_store #128 -> barrier -> local_load #128 */
      agx_index s0_in = agx_temp(ctx, AGX_SIZE_32);
      make_load(s0_in, base_a, iv, 0x1);
      agx_local_store(b, s0_in, agx_immediate(128), laddr, AGX_FORMAT_I32, 0x1);
      agx_scoped_barrier_agx3(b, scope);
      agx_index s0 = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, s0, agx_immediate(128), laddr, AGX_FORMAT_I32, 0x1);

      /* B[0..nr_cols-1] + row 0 dots */
      agx_index b_elems[8][NR_VECS][4];
      agx_index acc[2][8];
      for (unsigned c = 0; c < nr_cols; ++c) {
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned v = 0; v < NR_VECS; ++v) {
            agx_index off =
               agx_iadd(b, iv, agx_immediate((c * NR_VECS + v) * 4), 0);
            agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
            make_load(vec, base_b, off, 0xf);
            agx_instr *sp = agx_split(b, 4, vec);
            for (unsigned k = 0; k < 4; ++k) {
               sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
               b_elems[c][v][k] = sp->dest[k];
               sum = agx_ffma(b, b_elems[c][v][k], s0, sum);
            }
         }
         acc[0][c] = sum;
      }

      /* Row 1: load scale -> local_store #0 -> barrier -> local_load #0 */
      agx_index s1_off = agx_iadd(b, iv, agx_immediate(4), 0);
      agx_index s1_in = agx_temp(ctx, AGX_SIZE_32);
      make_load(s1_in, base_a, s1_off, 0x1);
      agx_local_store(b, s1_in, agx_immediate(0), laddr, AGX_FORMAT_I32, 0x1);
      agx_scoped_barrier_agx3(b, scope);
      agx_index s1 = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, s1, agx_immediate(0), laddr, AGX_FORMAT_I32, 0x1);

      for (unsigned c = 0; c < nr_cols; ++c) {
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned v = 0; v < NR_VECS; ++v) {
            for (unsigned k = 0; k < 4; ++k)
               sum = agx_ffma(b, b_elems[c][v][k], s1, sum);
         }
         acc[1][c] = sum;
      }

      b->cursor = agx_after_block(exit);
      for (unsigned r = 0; r < 2; ++r)
         for (unsigned c = 0; c < nr_cols; ++c)
            agx_unit_test(b, acc[r][c]);

      agx_validate(ctx, "before subgroup shared barrier test");
      if (kind == CASE_NEG_REMAT_MARGIN) {
         const int peak_before = block_peak_halves(ctx, loop);
         ASSERT_GT(peak_before, 248);
         ASSERT_LE(peak_before, 272);
      }
      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after subgroup shared barrier test");

      /* Shared-memory and barrier sequence must always remain strictly in
       * original program order: st0 -> bar0 -> ld0 -> st1 -> bar1 -> ld1. */
      std::vector<enum agx_opcode> local_seq;
      unsigned vec4_after_second_bar = 0;
      unsigned barriers_seen = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_LOCAL_STORE ||
             I->op == AGX_OPCODE_LOCAL_LOAD ||
             I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3) {
            local_seq.push_back(I->op);
            if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3)
               barriers_seen++;
         } else if (barriers_seen == 2 && I->op == AGX_OPCODE_DEVICE_LOAD &&
                    agx_index_size_16(I->dest[0]) == 8) {
            vec4_after_second_bar++;
         }
      }
      const std::vector<enum agx_opcode> expected_seq = {
         AGX_OPCODE_LOCAL_STORE, AGX_OPCODE_SCOPED_BARRIER_AGX3,
         AGX_OPCODE_LOCAL_LOAD,  AGX_OPCODE_LOCAL_STORE,
         AGX_OPCODE_SCOPED_BARRIER_AGX3, AGX_OPCODE_LOCAL_LOAD,
      };
      EXPECT_EQ(local_seq, expected_seq);

      const int peak_after = block_peak_halves(ctx, loop);
      if (kind == CASE_POS_REORDERABLE_SUBGROUP_SHARED) {
         EXPECT_LE(peak_after, 144);
         /* Column 0's 4 vec4 loads may overlap with the second subgroup shared
          * barrier; columns 1..7 (28 vec4 loads) must cross it so each column
          * is loaded right before both rows consume it. */
         EXPECT_GE(vec4_after_second_bar, (nr_cols - 1) * NR_VECS);
      } else {
         EXPECT_EQ(vec4_after_second_bar, 0u);
      }
   };

   run_case(CASE_POS_REORDERABLE_SUBGROUP_SHARED);
   run_case(CASE_NEG_NON_REORDERABLE);
   run_case(CASE_NEG_WORKGROUP_BARRIER);
   run_case(CASE_NEG_NON_SPILLING);
   run_case(CASE_NEG_REMAT_MARGIN);
}

/* Negative test: even during spill rescue with cross_subgroup_shared=true,
 * memory_can_reorder && !coherent DEVICE_LOADs must stay strictly ordered
 * with respect to SCHED_MEM_DEVICE DEVICE_STORE, ATOMIC, and coherent
 * DEVICE_LOAD instructions (both WAR and RAW), whether the ordered device op
 * sits before or after an AGX3_BARRIER_SCOPE_SUBGROUP_SHARED barrier. */
TEST_F(Agx3bComputeOccupancySchedule,
       SubgroupSharedBarrierSpillRescueOrdersDeviceWritesAtomicsAndCoherent)
{
   enum mem_op_kind {
      OP_DEVICE_STORE,
      OP_ATOMIC,
      OP_COHERENT_LOAD,
   };

   auto run_case = [&](mem_op_kind kind, bool op_before_bar) {
      SCOPED_TRACE(testing::Message()
                   << "kind=" << kind << " op_before_bar=" << op_before_bar);
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      agx_context *ctx = b->shader;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
      agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index laddr = agx_preload(b, agx_register(10, AGX_SIZE_16));

      b->cursor = agx_after_block(loop);
      constexpr unsigned NR_COLS = 8;
      constexpr unsigned NR_VECS = 4;

      auto make_ro_load = [&](agx_index dst, agx_index base, agx_index idx,
                              unsigned mask) {
         agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                           mask, 0, false);
         L->memory_can_reorder = true;
         return L;
      };

      /* Row 0 shared-memory exchange. */
      agx_index s0_in = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(s0_in, base_a, iv, 0x1);
      agx_local_store(b, s0_in, agx_immediate(128), laddr, AGX_FORMAT_I32, 0x1);
      agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_SUBGROUP_SHARED);
      agx_index s0 = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, s0, agx_immediate(128), laddr, AGX_FORMAT_I32, 0x1);

      /* Pre-op B[0..7] loads (32 vec4 loads = 256 halves -> forces spill
       * rescue with cross_subgroup_shared=true) + row 0 dots. */
      std::vector<agx_instr *> pre_loads;
      agx_index b_elems[NR_COLS][NR_VECS][4];
      agx_index acc[2][NR_COLS];
      for (unsigned c = 0; c < NR_COLS; ++c) {
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned v = 0; v < NR_VECS; ++v) {
            agx_index off =
               agx_iadd(b, iv, agx_immediate((c * NR_VECS + v) * 4), 0);
            agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
            pre_loads.push_back(make_ro_load(vec, base_b, off, 0xf));
            agx_instr *sp = agx_split(b, 4, vec);
            for (unsigned k = 0; k < 4; ++k) {
               sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
               b_elems[c][v][k] = sp->dest[k];
               sum = agx_ffma(b, b_elems[c][v][k], s0, sum);
            }
         }
         acc[0][c] = sum;
      }

      agx_instr *ordered_op = NULL;
      agx_index ordered_val = agx_null();
      auto emit_ordered_op = [&](agx_index val) {
         if (kind == OP_DEVICE_STORE) {
            ordered_op = agx_device_store(b, val, base_b, agx_immediate(0),
                                          AGX_FORMAT_I32, 0x1, 0, false);
         } else if (kind == OP_ATOMIC) {
            ordered_val = agx_temp(ctx, AGX_SIZE_32);
            ordered_op = agx_atomic_to(b, ordered_val, val, base_b,
                                       agx_immediate(0), AGX_ATOMIC_OPC_ADD);
         } else {
            ordered_val = agx_temp(ctx, AGX_SIZE_32);
            ordered_op = agx_device_load_to(b, ordered_val, base_b,
                                            agx_immediate(0), AGX_FORMAT_I32,
                                            0x1, 0, false);
            ordered_op->coherent = true;
         }
      };

      if (op_before_bar)
         emit_ordered_op(s0);

      /* Row 1 shared-memory exchange with SUBGROUP_SHARED barrier. */
      agx_index s1_off = agx_iadd(b, iv, agx_immediate(4), 0);
      agx_index s1_in = agx_temp(ctx, AGX_SIZE_32);
      make_ro_load(s1_in, base_a, s1_off, 0x1);
      agx_local_store(b, s1_in, agx_immediate(0), laddr, AGX_FORMAT_I32, 0x1);
      agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_SUBGROUP_SHARED);
      agx_index s1 = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, s1, agx_immediate(0), laddr, AGX_FORMAT_I32, 0x1);

      if (!op_before_bar)
         emit_ordered_op(s1);

      /* Post-op memory_can_reorder && !coherent DEVICE_LOADs (after both the
       * ordered op and a SUBGROUP_SHARED barrier). These must not hoist above
       * ordered_op (RAW), and pre_loads must not sink below ordered_op (WAR). */
      agx_index post_off = agx_iadd(b, iv, agx_immediate(132), 0);
      agx_index post_vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *post_load = make_ro_load(post_vec, base_b, post_off, 0xf);
      agx_instr *post_sp = agx_split(b, 4, post_vec);
      for (unsigned k = 0; k < 4; ++k)
         post_sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);

      for (unsigned c = 0; c < NR_COLS; ++c) {
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned v = 0; v < NR_VECS; ++v) {
            for (unsigned k = 0; k < 4; ++k)
               sum = agx_ffma(b, b_elems[c][v][k], s1, sum);
         }
         sum = agx_ffma(b, post_sp->dest[c & 3], s1, sum);
         if (!agx_is_null(ordered_val) && c == 0)
            sum = agx_fadd(b, sum, ordered_val);
         acc[1][c] = sum;
      }

      b->cursor = agx_after_block(exit);
      for (unsigned r = 0; r < 2; ++r)
         for (unsigned c = 0; c < NR_COLS; ++c)
            agx_unit_test(b, acc[r][c]);

      agx_validate(ctx, "before device-order negative test");
      ASSERT_GT(block_peak_halves(ctx, loop), 272);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after device-order negative test");

      int ordered_pos = -1;
      int post_pos = -1;
      int max_pre_pos = -1;
      int pos = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I == ordered_op)
            ordered_pos = pos;
         else if (I == post_load)
            post_pos = pos;
         else {
            for (agx_instr *pre : pre_loads) {
               if (I == pre)
                  max_pre_pos = MAX2(max_pre_pos, pos);
            }
         }
         pos++;
      }

      ASSERT_GE(ordered_pos, 0);
      ASSERT_GE(max_pre_pos, 0);
      ASSERT_GE(post_pos, 0);
      /* WAR: every pre-op memory_can_reorder load must remain before ordered_op. */
      EXPECT_LT(max_pre_pos, ordered_pos);
      /* RAW: post-op memory_can_reorder load must remain after ordered_op. */
      EXPECT_GT(post_pos, ordered_pos);
   };

   for (auto kind : {OP_DEVICE_STORE, OP_ATOMIC, OP_COHERENT_LOAD}) {
      run_case(kind, true);
      run_case(kind, false);
   }
}

/* Column-batched wide DEVICE_LOAD spill rescue sets block->dev_load_sliced so
 * agx_ilp_schedule() (including width-capped pure-load trials) must not tear
 * apart the batched loads into serialized load->use sequences with lower
 * simultaneous in-flight DEVICE_LOAD overlap. */
TEST_F(Agx3bComputeOccupancySchedule,
       WideDevLoadBatchOverlapPreservedByIlpSchedule)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;
   agx_context *ctx = b->shader;

   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
   constexpr unsigned NR_ROWS = 2;
   constexpr unsigned NR_COLS = 8;
   constexpr unsigned NR_VECS = 8; /* 8x vec2 = 32 halves per column, 256 total */
   agx_index acc_in[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r) {
      for (unsigned c = 0; c < NR_COLS; ++c) {
         acc_in[r][c] =
            agx_preload(b, agx_register(10 + (r * NR_COLS + c) * 2, AGX_SIZE_32));
      }
   }

   b->cursor = agx_after_block(loop);
   agx_index a_w[NR_ROWS][NR_VECS];
   agx_index scale[NR_ROWS];
   for (unsigned v = 0; v < NR_VECS; ++v) {
      agx_index off = agx_iadd(b, iv, agx_immediate(v * 4), 0);
      a_w[0][v] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *L = agx_device_load_to(b, a_w[0][v], base_a, off, AGX_FORMAT_I32,
                                        0x1, 0, false);
      L->memory_can_reorder = true;
   }
   {
      agx_index off = agx_iadd(b, iv, agx_immediate(32), 0);
      scale[0] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *L = agx_device_load_to(b, scale[0], base_a, off, AGX_FORMAT_I32,
                                        0x1, 0, false);
      L->memory_can_reorder = true;
   }

   agx_index b_elems[NR_COLS][NR_VECS][2];
   agx_index acc[NR_ROWS][NR_COLS];
   for (unsigned c = 0; c < NR_COLS; ++c) {
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned v = 0; v < NR_VECS; ++v) {
         agx_index off =
            agx_iadd(b, iv, agx_immediate((c * NR_VECS + v) * 2), 0);
         agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *L = agx_device_load_to(b, vec, base_b, off, AGX_FORMAT_I32,
                                           0x3, 0, false);
         L->memory_can_reorder = true;
         agx_instr *sp = agx_split(b, 2, vec);
         for (unsigned k = 0; k < 2; ++k) {
            sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
            b_elems[c][v][k] = sp->dest[k];
            sum = agx_ffma(b, b_elems[c][v][k], a_w[0][v], sum);
         }
      }
      acc[0][c] = agx_ffma(b, sum, scale[0], acc_in[0][c]);
   }
   for (unsigned v = 0; v < NR_VECS; ++v) {
      agx_index off = agx_iadd(b, iv, agx_immediate((NR_VECS + v) * 4 + 4), 0);
      a_w[1][v] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *L = agx_device_load_to(b, a_w[1][v], base_a, off, AGX_FORMAT_I32,
                                        0x1, 0, false);
      L->memory_can_reorder = true;
   }
   {
      agx_index off = agx_iadd(b, iv, agx_immediate(68), 0);
      scale[1] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *L = agx_device_load_to(b, scale[1], base_a, off, AGX_FORMAT_I32,
                                        0x1, 0, false);
      L->memory_can_reorder = true;
   }
   for (unsigned c = 0; c < NR_COLS; ++c) {
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned v = NR_VECS; v > 0; --v) {
         const unsigned vi = v - 1;
         for (unsigned k = 0; k < 2; ++k)
            sum = agx_ffma(b, b_elems[c][vi][k], a_w[1][vi], sum);
      }
      acc[1][c] = agx_ffma(b, sum, scale[1], acc_in[1][c]);
   }

   b->cursor = agx_after_block(exit);
   for (unsigned r = 0; r < 2; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         agx_unit_test(b, acc[r][c]);

   agx_validate(ctx, "before dev_load_sliced ILP overlap test");
   ASSERT_GT(block_peak_halves(ctx, loop), 272);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after pressure schedule");
   EXPECT_TRUE(loop->dev_load_sliced);
   EXPECT_LE(block_peak_halves(ctx, loop), 248);

   struct agx_sample_overlap_stats ov_before = {0};
   agx_measure_sample_overlaps(ctx, &ov_before);
   ASSERT_GT(ov_before.loop_mem_overlaps, 0u);

   /* Both default ILP and a tight m5_load_width_budget=16 trial must preserve
    * at least the column-batched device-load overlap. */
   ctx->m5_load_width_budget = 16;
   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after width-capped ILP schedule");

   struct agx_sample_overlap_stats ov_after_wb = {0};
   agx_measure_sample_overlaps(ctx, &ov_after_wb);
   EXPECT_GE(ov_after_wb.loop_mem_overlaps, ov_before.loop_mem_overlaps);

   ctx->m5_load_width_budget = 0;
   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after default ILP schedule");

   struct agx_sample_overlap_stats ov_after_def = {0};
   agx_measure_sample_overlaps(ctx, &ov_after_def);
   EXPECT_GE(ov_after_def.loop_mem_overlaps, ov_before.loop_mem_overlaps);
}

/* 4-row x 4-col x 4-K-subtile quantized outer-product loop (mirroring
 * llama.cpp iq3_s n=4 / iq1_s n=4..8): both row-major scheduling (holding
 * 32 vec4 B loads = 256 halves) and column-major BATCH slicing (holding all
 * 4 K-subtiles of decoded A weights = 4 rows * 4 subtiles * 8 floats = 256
 * halves across columns) overflow 248 halves. K-subtile-major paired slicing
 * (PRESSURE_SLICE_DEV_LOAD_K_PAIR) drains one K-subtile across all 4 columns
 * at a time so only one subtile's decoded A weights and one column-pair of
 * vec4 B loads are live at once, collapsing peak pressure below 248 halves
 * while keeping each K-subtile's 2 vec4 B loads batched together. */
TEST_F(Agx3bComputeOccupancySchedule,
       DevLoadKSubtileSlicingRescuesHeavyDecodedATile)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;
   agx_context *ctx = b->shader;

   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index laddr = agx_preload(b, agx_register(10, AGX_SIZE_16));

   constexpr unsigned NR_ROWS = 4;
   constexpr unsigned NR_COLS = 4;
   constexpr unsigned NR_SUBTILES = 4;
   agx_index acc_in[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r) {
      for (unsigned c = 0; c < NR_COLS; ++c) {
         acc_in[r][c] = agx_preload(
            b, agx_register(12 + (r * NR_COLS + c) * 2, AGX_SIZE_32));
      }
   }

   b->cursor = agx_after_block(loop);

   auto make_ro_load = [&](agx_index dst, agx_index base, agx_index idx,
                           unsigned mask, int16_t byte_off) {
      agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                        mask, 0, false);
      L->memory_can_reorder = true;
      L->memory_byte_offset = byte_off;
      return L;
   };

   /* Per-column base index (shared across the 8 vec4 loads of that column,
    * differentiated by byte offset imm_off = 0, 16, ..., 112). */
   agx_index col_idx[NR_COLS];
   for (unsigned c = 0; c < NR_COLS; ++c)
      col_idx[c] = agx_iadd(b, iv, agx_immediate(c * 32), 0);

   /* Load B[c][s][0..1] (2 vec4 loads per subtile per column = 32 vec4 loads
    * = 256 halves) while computing Row 0, then reuse B across Rows 1..3.
    * Each (row, subtile) loads 2 LUT words via local_load and decodes 8
    * non-rematerializable float weights (32 floats/row = 256 halves across
    * all 4 rows if held simultaneously). */
   agx_index b_elems[NR_COLS][NR_SUBTILES][2][4];
   agx_index acc[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         acc[r][c] = acc_in[r][c];

   for (unsigned r = 0; r < NR_ROWS; ++r) {
      agx_index row_scale = agx_temp(ctx, AGX_SIZE_32);
      agx_index soff = agx_iadd(b, iv, agx_immediate(r * 4), 0);
      make_ro_load(row_scale, base_a, soff, 0x1, 0);

      for (unsigned s = 0; s < NR_SUBTILES; ++s) {
         agx_index w[8];
         for (unsigned p = 0; p < 2; ++p) {
            agx_index grid = agx_temp(ctx, AGX_SIZE_32);
            agx_local_load_to(b, grid, agx_immediate((r * NR_SUBTILES + s) * 8 + p * 4),
                              laddr, AGX_FORMAT_I32, 0x1);
            for (unsigned k = 0; k < 4; ++k) {
               agx_index bits = agx_ushr(b, grid, agx_immediate(k * 8));
               w[p * 4 + k] = agx_fadd(b, bits, row_scale);
            }
         }

         for (unsigned c = 0; c < NR_COLS; ++c) {
            if (r == 0) {
               for (unsigned p = 0; p < 2; ++p) {
                  agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
                  make_ro_load(vec, base_b, col_idx[c], 0xf,
                               (s * 2 + p) * 16);
                  agx_instr *sp = agx_split(b, 4, vec);
                  for (unsigned k = 0; k < 4; ++k) {
                     sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
                     b_elems[c][s][p][k] = sp->dest[k];
                  }
               }
            }
            agx_index dot = agx_fmul(b, b_elems[c][s][0][0], w[0]);
            for (unsigned k = 1; k < 4; ++k)
               dot = agx_ffma(b, b_elems[c][s][0][k], w[k], dot);
            for (unsigned k = 0; k < 4; ++k)
               dot = agx_ffma(b, b_elems[c][s][1][k], w[4 + k], dot);
            acc[r][c] = agx_ffma(b, dot, row_scale, acc[r][c]);
         }
      }
   }

   b->cursor = agx_after_block(exit);
   for (unsigned r = 0; r < NR_ROWS; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         agx_unit_test(b, acc[r][c]);

   agx_validate(ctx, "before K-subtile slicing test");
   const int peak_before = block_peak_halves(ctx, loop);
   ASSERT_GT(peak_before, 272);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after K-subtile slicing test");

   const int peak_after = block_peak_halves(ctx, loop);
   EXPECT_LE(peak_after, 248) << "before=" << peak_before << " after=" << peak_after;
   EXPECT_TRUE(loop->dev_load_sliced);

   /* Verify each K-subtile pair of vec4 B loads stays batched (0 FFMAs
    * between the 2 vec4 loads of a (col, subtile) pair). */
   unsigned vec4_seen = 0;
   unsigned ffmas_since_vec4 = 0;
   unsigned max_pair_ffma_gap = 0;
   agx_foreach_instr_in_block(loop, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD && agx_index_size_16(I->dest[0]) == 8) {
         if ((vec4_seen & 1u) == 1u)
            max_pair_ffma_gap = MAX2(max_pair_ffma_gap, ffmas_since_vec4);
         vec4_seen++;
         ffmas_since_vec4 = 0;
      } else if (I->op == AGX_OPCODE_FFMA) {
         ffmas_since_vec4++;
      }
   }
   EXPECT_EQ(vec4_seen, NR_COLS * NR_SUBTILES * 2u);
   EXPECT_EQ(max_pair_ffma_gap, 0u);
}

/* 4-row x 8-col split-nibble quantized outer-product loop (mirroring
 * llama.cpp iq4_xs n=8): each column's 8 vec4 B loads have reduction order
 * (+64B, +0B), (+80B, +16B), (+96B, +32B), (+112B, +48B), so byte-offset
 * K_PAIR pairs (+0B, +16B) across two different subtiles and overflows 248
 * halves. Topological-distance 4-column batched slicing (K_COL4) with an
 * intra-subtile A-decode prologue collapses peak pressure below 248 halves
 * while keeping 4-column B-load batches and setting dev_load_sliced. */
TEST_F(Agx3bComputeOccupancySchedule,
       DevLoadKCol4DistSlicingRescuesSplitNibbleTile)
{
   auto run_case = [&](bool fast_compile, int *peak_before_out,
                       int *peak_after_out, bool *sliced_out,
                       unsigned *max_vec4_run_out) {
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      key.fast_compile = fast_compile;
      agx_context *ctx = b->shader;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
      agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
      agx_index laddr = agx_preload(b, agx_register(10, AGX_SIZE_16));

      constexpr unsigned NR_ROWS = 4;
      constexpr unsigned NR_COLS = 8;
      constexpr unsigned NR_SUBTILES = 4;
      agx_index acc_in[NR_ROWS][NR_COLS];
      for (unsigned r = 0; r < NR_ROWS; ++r) {
         for (unsigned c = 0; c < NR_COLS; ++c) {
            acc_in[r][c] = agx_preload(
               b, agx_register(12 + (r * NR_COLS + c) * 2, AGX_SIZE_32));
         }
      }
      /* Hold extra live loop-invariant state so K_COL4 (one half-subtile of A
       * + 4 columns of B) fits below 248 halves, while byte-offset K_PAIR
       * (mixing (+0B, +16B) across two subtiles) and fast_compile column-major
       * BATCH/DEV_LOAD (holding all 4 subtiles of A) stay above 248 halves. */
      constexpr unsigned NR_HELD = 18;
      std::vector<agx_index> held;
      for (unsigned i = 0; i < NR_HELD; ++i)
         held.push_back(agx_fadd(b, iv, agx_mov_imm(b, 32, 0x3f800000u + i)));

      b->cursor = agx_after_block(loop);

      auto make_ro_load = [&](agx_index dst, agx_index base, agx_index idx,
                              unsigned mask, int16_t byte_off) {
         agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                           mask, 0, false);
         L->memory_can_reorder = true;
         L->memory_byte_offset = byte_off;
         return L;
      };

      agx_index col_idx[NR_COLS];
      for (unsigned c = 0; c < NR_COLS; ++c)
         col_idx[c] = agx_iadd(b, iv, agx_immediate(c * 32), 0);

      agx_index b_elems[NR_COLS][NR_SUBTILES][2][4];
      agx_index acc[NR_ROWS][NR_COLS];
      for (unsigned r = 0; r < NR_ROWS; ++r)
         for (unsigned c = 0; c < NR_COLS; ++c)
            acc[r][c] = acc_in[r][c];

      for (unsigned r = 0; r < NR_ROWS; ++r) {
         agx_index row_scale = agx_temp(ctx, AGX_SIZE_32);
         agx_index soff = agx_iadd(b, iv, agx_immediate(r * 4), 0);
         make_ro_load(row_scale, base_a, soff, 0x1, 0);

         for (unsigned s = 0; s < NR_SUBTILES; ++s) {
            /* Split-nibble subtile: high nibble uses B offset (s + 4) * 16,
             * low nibble uses B offset s * 16, reduced sequentially into
             * acc[r][c] so dist(high) > dist(low) across subtiles 0..3. */
            agx_index w[2][4];
            for (unsigned p = 0; p < 2; ++p) {
               agx_index packed = agx_temp(ctx, AGX_SIZE_32);
               agx_local_load_to(
                  b, packed, agx_immediate((r * NR_SUBTILES + s) * 8 + p * 4),
                  laddr, AGX_FORMAT_I32, 0x1);
               for (unsigned k = 0; k < 4; ++k) {
                  agx_index bits = agx_ushr(b, packed, agx_immediate(k * 8));
                  w[p][k] = agx_fadd(b, bits, row_scale);
               }
            }

            for (unsigned c = 0; c < NR_COLS; ++c) {
               if (r == 0) {
                  const int16_t offs[2] = {
                     (int16_t)((s + NR_SUBTILES) * 16),
                     (int16_t)(s * 16),
                  };
                  for (unsigned p = 0; p < 2; ++p) {
                     agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
                     make_ro_load(vec, base_b, col_idx[c], 0xf, offs[p]);
                     agx_instr *sp = agx_split(b, 4, vec);
                     for (unsigned k = 0; k < 4; ++k) {
                        sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
                        b_elems[c][s][p][k] = sp->dest[k];
                     }
                  }
               }
               for (unsigned p = 0; p < 2; ++p) {
                  for (unsigned k = 0; k < 4; ++k)
                     acc[r][c] = agx_ffma(b, b_elems[c][s][p][k], w[p][k],
                                          acc[r][c]);
               }
            }
         }
      }

      b->cursor = agx_after_block(exit);
      for (unsigned r = 0; r < NR_ROWS; ++r)
         for (unsigned c = 0; c < NR_COLS; ++c)
            agx_unit_test(b, acc[r][c]);
      for (agx_index h : held)
         agx_unit_test(b, h);

      agx_validate(ctx, "before K_COL4 split-nibble test");
      *peak_before_out = block_peak_halves(ctx, loop);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after K_COL4 split-nibble test");

      *peak_after_out = block_peak_halves(ctx, loop);
      *sliced_out = loop->dev_load_sliced;

      unsigned cur_run = 0;
      unsigned max_run = 0;
      unsigned first4_ok = 0;
      unsigned vec4_seen = 0;
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD &&
             agx_index_size_16(I->dest[0]) == 8) {
            if (vec4_seen < 4 && I->memory_byte_offset == NR_SUBTILES * 16)
               first4_ok++;
            vec4_seen++;
            cur_run++;
            max_run = MAX2(max_run, cur_run);
         } else if (I->op == AGX_OPCODE_FFMA) {
            cur_run = 0;
         }
      }
      *max_vec4_run_out = max_run;
      if (!fast_compile)
         EXPECT_EQ(first4_ok, 4u);
   };

   int peak_before = 0, peak_after = 0;
   bool sliced = false;
   unsigned max_run = 0;
   run_case(false, &peak_before, &peak_after, &sliced, &max_run);
   ASSERT_GT(peak_before, 272);
   /* 8 rematerializable col_idx[c] iadds add 16 halves to raw SSA peak;
    * non-remat pressure drops below 248 halves while keeping 4-column B-load
    * batches in dist-descending (+64B) order. */
   EXPECT_LE(peak_after, 264) << "before=" << peak_before << " after=" << peak_after;
   EXPECT_TRUE(sliced);
   EXPECT_GE(max_run, 4u);

   /* Tier-0 fast_compile must skip K-subtile slicing modes. */
   int fc_before = 0, fc_after = 0;
   bool fc_sliced = false;
   unsigned fc_run = 0;
   run_case(true, &fc_before, &fc_after, &fc_sliced, &fc_run);
   EXPECT_GT(fc_after, 272);
   EXPECT_LT(peak_after, fc_after);
}

/* When a split-half outer-product loop has heavy decoded A weights per subtile
 * (mirroring llama.cpp nvfp4 n=8) such that 4-column B-load batching (K_COL4)
 * still exceeds pressure_budget + 24, K_DIST_SINGLE falls back to draining one
 * column per K-subtile in topological distance order with an intra-subtile
 * A-decode prologue, fitting within 248 halves without setting dev_load_sliced
 * so post-pressure agx_ilp_schedule() can still hoist B loads for latency. */
TEST_F(Agx3bComputeOccupancySchedule,
       DevLoadKDistSingleRescuesHeavySplitSubtileAndAllowsIlp)
{
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 32);
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;
   agx_context *ctx = b->shader;

   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base_a = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index base_b = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index iv = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index laddr = agx_preload(b, agx_register(10, AGX_SIZE_16));

   constexpr unsigned NR_ROWS = 4;
   constexpr unsigned NR_COLS = 8;
   constexpr unsigned NR_SUBTILES = 4;
   /* Hold 26 extra live 32-bit values across the loop (52 halves) alongside
    * acc_in + acc (128 halves) and 16 decoded float weights per half-subtile
    * (32 halves): one column's vec4 B load (8 halves) fits below 248 halves
    * under K_DIST_SINGLE, while 4-column B-load batching (K_COL4) pushes
    * past 272 halves (pressure_budget + 24). */
   agx_index acc_in[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r) {
      for (unsigned c = 0; c < NR_COLS; ++c) {
         acc_in[r][c] = agx_preload(
            b, agx_register(12 + (r * NR_COLS + c) * 2, AGX_SIZE_32));
      }
   }
   constexpr unsigned NR_HELD = 20;
   std::vector<agx_index> held;
   for (unsigned i = 0; i < NR_HELD; ++i)
      held.push_back(agx_fadd(b, iv, agx_mov_imm(b, 32, 0x3f800000u + i)));

   b->cursor = agx_after_block(loop);

   auto make_ro_load = [&](agx_index dst, agx_index base, agx_index idx,
                           unsigned mask, int16_t byte_off) {
      agx_instr *L = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                        mask, 0, false);
      L->memory_can_reorder = true;
      L->memory_byte_offset = byte_off;
      return L;
   };

   agx_index col_idx[NR_COLS];
   for (unsigned c = 0; c < NR_COLS; ++c)
      col_idx[c] = agx_iadd(b, iv, agx_immediate(c * 32), 0);

   agx_index b_elems[NR_COLS][NR_SUBTILES][2][4];
   agx_index acc[NR_ROWS][NR_COLS];
   for (unsigned r = 0; r < NR_ROWS; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         acc[r][c] = acc_in[r][c];

   for (unsigned r = 0; r < NR_ROWS; ++r) {
      agx_index row_scale = agx_temp(ctx, AGX_SIZE_32);
      agx_index soff = agx_iadd(b, iv, agx_immediate(r * 4), 0);
      make_ro_load(row_scale, base_a, soff, 0x1, 0);

      for (unsigned s = 0; s < NR_SUBTILES; ++s) {
         /* Mirror nvfp4: each subtile s uses B(+16B) with A_hi first, then
          * B(+0B) with A_lo, with independent A decodes for each half. */
         agx_index w[2][4];
         for (unsigned p = 0; p < 2; ++p) {
            agx_index packed = agx_temp(ctx, AGX_SIZE_32);
            agx_local_load_to(
               b, packed, agx_immediate((r * NR_SUBTILES + s) * 8 + p * 4),
               laddr, AGX_FORMAT_I32, 0x1);
            for (unsigned k = 0; k < 4; ++k) {
               agx_index bits = agx_ushr(b, packed, agx_immediate(k * 8));
               w[p][k] = agx_fadd(b, bits, row_scale);
            }
         }

         for (unsigned c = 0; c < NR_COLS; ++c) {
            if (r == 0) {
               const int16_t offs[2] = {
                  (int16_t)(s * 32 + 16),
                  (int16_t)(s * 32),
               };
               for (unsigned p = 0; p < 2; ++p) {
                  agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
                  make_ro_load(vec, base_b, col_idx[c], 0xf, offs[p]);
                  agx_instr *sp = agx_split(b, 4, vec);
                  for (unsigned k = 0; k < 4; ++k) {
                     sp->dest[k] = agx_temp(ctx, AGX_SIZE_32);
                     b_elems[c][s][p][k] = sp->dest[k];
                  }
               }
            }
            for (unsigned p = 0; p < 2; ++p) {
               for (unsigned k = 0; k < 4; ++k)
                  acc[r][c] = agx_ffma(b, b_elems[c][s][p][k], w[p][k],
                                       acc[r][c]);
            }
         }
      }
   }

   b->cursor = agx_after_block(exit);
   for (unsigned r = 0; r < NR_ROWS; ++r)
      for (unsigned c = 0; c < NR_COLS; ++c)
         agx_unit_test(b, acc[r][c]);
   for (agx_index h : held)
      agx_unit_test(b, h);

   agx_validate(ctx, "before K_DIST_SINGLE test");
   const int peak_before = block_peak_halves(ctx, loop);
   ASSERT_GT(peak_before, 272);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after K_DIST_SINGLE pressure schedule");

   const int peak_after = block_peak_halves(ctx, loop);
   EXPECT_LE(peak_after, 248) << "before=" << peak_before << " after=" << peak_after;
   EXPECT_FALSE(loop->dev_load_sliced);

   /* Verify K_DIST_SINGLE ordered all 8 columns of subtile 0's high half
    * (+16B, highest reduction distance) before any +0B load. */
   unsigned first8_hi = 0;
   unsigned vec4_seen = 0;
   agx_foreach_instr_in_block(loop, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD &&
          agx_index_size_16(I->dest[0]) == 8) {
         if (vec4_seen < 8 && I->memory_byte_offset == 16)
            first8_hi++;
         vec4_seen++;
      }
   }
   EXPECT_EQ(first8_hi, 8u);

   /* Verify agx_ilp_schedule() runs cleanly on the K_DIST_SINGLE schedule. */
   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after K_DIST_SINGLE ILP schedule");
   EXPECT_LE(block_peak_halves(ctx, loop), 248);
}
