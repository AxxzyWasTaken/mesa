/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "agx_test_spill.h"

namespace {

class SpillAccumChains : public testing::Test {
 protected:
   SpillAccumChains()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~SpillAccumChains()
   {
      ralloc_free(mem);
   }

   struct build_opts {
      unsigned nr_chunks = 16;
      unsigned lanes_per_chunk = 4;
      unsigned chains_per_lane = 1;
      unsigned nr_fma_steps = 5;
      bool fp32 = false;
      bool coherent_load = false;
      bool insert_barrier = false;
      bool multi_use_mid = false;
      bool extra_succ_use = false;
      bool ssa_scale = false;
   };

   void build_row_major(const build_opts &opts)
   {
      const unsigned chunk_chains = opts.lanes_per_chunk * opts.chains_per_lane;
      const unsigned total = opts.nr_chunks * chunk_chains;
      const enum agx_size sz = opts.fp32 ? AGX_SIZE_32 : AGX_SIZE_16;
      const enum agx_format fmt = opts.fp32 ? AGX_FORMAT_I32 : AGX_FORMAT_I16;
      const unsigned elem_bytes = opts.fp32 ? 4 : 2;
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index scale = agx_uniform(0, sz);
      if (opts.ssa_scale) {
         scale = agx_temp(b->shader, sz);
         agx_device_load_to(b, scale, base, agx_immediate(512), fmt, 0x1, 0,
                            false);
      }

      /* Initialize accumulators before the region (simulating loop-carried
       * values loaded from registers/phis). */
      std::vector<agx_index> acc(total);
      for (unsigned i = 0; i < total; ++i) {
         acc[i] = agx_temp(b->shader, sz);
         agx_device_load_to(b, acc[i], base, agx_immediate(i * elem_bytes), fmt,
                            0x1, 0, false);
      }

      /* Step 0: row-major hmul/fmul across all accumulators. */
      for (unsigned i = 0; i < total; ++i)
         acc[i] = opts.fp32 ? agx_fmul(b, acc[i], scale)
                            : agx_hmul(b, acc[i], scale);

      /* Scalar setup computed inside the region (like softmax weights) that
       * depends on neither the tile loads nor the accumulator chains. */
      std::vector<agx_index> weights(opts.nr_fma_steps);
      for (unsigned s = 0; s < opts.nr_fma_steps; ++s) {
         agx_index raw = agx_uniform(4 + 2 * s, sz);
         weights[s] =
            opts.fp32 ? agx_fadd(b, raw, scale) : agx_hadd(b, raw, scale);
      }

      agx_index mid_leak = agx_null();

      /* Steps 1..nr_fma_steps: row-major tile loads + fma across all chunks. */
      for (unsigned s = 0; s < opts.nr_fma_steps; ++s) {
         if (opts.insert_barrier && s == opts.nr_fma_steps / 2)
            agx_threadgroup_barrier(b);

         for (unsigned g = 0; g < opts.nr_chunks; ++g) {
            agx_index vec = agx_vec_temp(b->shader, sz, opts.lanes_per_chunk);
            unsigned off = 1024 + (s * opts.nr_chunks + g) * 16;
            agx_instr *ld = agx_device_load_to(
               b, vec, base, agx_immediate(off), fmt,
               (1u << opts.lanes_per_chunk) - 1, 0, false);
            if (opts.coherent_load && s == 1 && g == 0)
               ld->coherent = true;

            agx_instr *sp = agx_split(b, opts.lanes_per_chunk, vec);
            for (unsigned l = 0; l < opts.lanes_per_chunk; ++l)
               sp->dest[l] = agx_temp(b->shader, sz);

            for (unsigned r = 0; r < opts.chains_per_lane; ++r) {
               for (unsigned l = 0; l < opts.lanes_per_chunk; ++l) {
                  unsigned idx = g * chunk_chains + r * opts.lanes_per_chunk + l;
                  acc[idx] = opts.fp32
                                ? agx_ffma(b, sp->dest[l], weights[s], acc[idx])
                                : agx_hfma(b, sp->dest[l], weights[s], acc[idx]);
                  if (opts.multi_use_mid && s == 2)
                     agx_unit_test(b, acc[idx]);
                  if (opts.extra_succ_use && s == 2 && idx == 0)
                     mid_leak = acc[idx];
               }
            }
         }
      }

      if (opts.extra_succ_use) {
         agx_block *cur = agx_start_block(b->shader);
         agx_block *succ = agx_test_block(b->shader);
         agx_block_add_successor(cur, succ);
         for (unsigned i = 0; i < total; ++i)
            agx_unit_test(b, acc[i]);
         b->cursor = agx_after_block(succ);
         agx_unit_test(b, mid_leak);
         agx_stop(b);
      } else {
         for (unsigned i = 0; i < total; ++i)
            agx_unit_test(b, acc[i]);
         agx_stop(b);
      }
   }

   unsigned count_mem_moves(bool stores)
   {
      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV &&
             (stores ? I->dest[0].memory : I->src[0].memory))
            n++;
      }
      return n;
   }

   /* Return the sequence of tile-load byte offsets (>= 1024) in block order. */
   std::vector<unsigned> tile_load_offsets()
   {
      std::vector<unsigned> offs;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD &&
             I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value >= 1024)
            offs.push_back(I->src[1].value);
      }
      return offs;
   }

   bool tile_loads_are_row_major()
   {
      std::vector<unsigned> offs = tile_load_offsets();
      for (size_t i = 1; i < offs.size(); ++i) {
         if (offs[i] <= offs[i - 1])
            return false;
      }
      return !offs.empty();
   }

   /* Minimum instruction distance from each tile device_load (off >= 1024) to
    * its first hfma/ffma consumer (via split). */
   unsigned min_tile_load_to_fma_dist()
   {
      agx_block *blk = agx_start_block(b->shader);
      std::vector<int> load_pos(b->shader->alloc, -1);
      std::vector<int> split_load_pos(b->shader->alloc, -1);
      unsigned min_dist = UINT32_MAX;
      int pos = 0;

      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD &&
             I->src[1].type == AGX_INDEX_IMMEDIATE &&
             I->src[1].value >= 1024 && I->dest[0].type == AGX_INDEX_NORMAL &&
             !I->dest[0].memory) {
            load_pos[I->dest[0].value] = pos;
         } else if (I->op == AGX_OPCODE_SPLIT &&
                    I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
                    load_pos[I->src[0].value] >= 0) {
            agx_foreach_ssa_dest(I, d) {
               if (!I->dest[d].memory)
                  split_load_pos[I->dest[d].value] = load_pos[I->src[0].value];
            }
         } else if (I->op == AGX_OPCODE_HFMA || I->op == AGX_OPCODE_FFMA) {
            for (unsigned s = 0; s < 2; ++s) {
               if (I->src[s].type == AGX_INDEX_NORMAL && !I->src[s].memory &&
                   split_load_pos[I->src[s].value] >= 0) {
                  unsigned d = (unsigned)(pos - split_load_pos[I->src[s].value]);
                  min_dist = std::min(min_dist, d);
               }
            }
         }
         pos++;
      }
      return min_dist;
   }

   void *mem;
   agx_builder *b;
   agx_shader_key key = {};
};

} // namespace

TEST_F(SpillAccumChains, ChunkMajorReducesSpillsAndPrefetchesTileLoads)
{
   build_opts opts;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             48u + agx_reserved_registers(b->shader));

   const unsigned chunk_stores = count_mem_moves(true);
   const unsigned chunk_fills = count_mem_moves(false);
   const unsigned min_dist = min_tile_load_to_fma_dist();

   /* Tile loads are reordered chunk-major (chunk 0 steps 0..4 before chunk 1). */
   EXPECT_FALSE(tile_loads_are_row_major());
   std::vector<unsigned> offs = tile_load_offsets();
   ASSERT_GE(offs.size(), 5u);
   for (unsigned s = 0; s < opts.nr_fma_steps; ++s)
      EXPECT_EQ(offs[s], 1024u + s * opts.nr_chunks * 16u);

   /* 1-step tile-load prefetch emits step s+1's tile load before step s's 4
    * hmuls/hfmas, keeping every tile load at least 4 instructions ahead of its
    * first hfma consumer. */
   EXPECT_GE(min_dist, 4u);

   /* Compare against the same row-major workload on AGX2 (where chunk grouping
    * does not run): chunk-major grouping must eliminate more than half of the
    * memory spill/fill traffic. */
   void *ref_mem = ralloc_context(NULL);
   agx_builder *ref_b = agx_test_builder(ref_mem);
   agx_shader_key ref_key = key;
   ref_key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   ref_key.dev.chip = AGX_CHIP_G13G;
   ref_b->shader->key = &ref_key;
   ref_b->shader->stage = MESA_SHADER_COMPUTE;

   agx_builder *saved_b = b;
   b = ref_b;
   build_row_major(opts);
   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   const unsigned ref_stores = count_mem_moves(true);
   const unsigned ref_fills = count_mem_moves(false);
   EXPECT_TRUE(tile_loads_are_row_major());
   b = saved_b;
   ralloc_free(ref_mem);

   EXPECT_LT(chunk_stores + chunk_fills, (ref_stores + ref_fills) / 2);
}

TEST_F(SpillAccumChains, RejectsCoherentLoadInRegion)
{
   build_opts opts;
   opts.coherent_load = true;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, RejectsBarrierInRegion)
{
   build_opts opts;
   opts.insert_barrier = true;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, MultiUseIntermediateBreaksChainsSafely)
{
   build_opts opts;
   opts.multi_use_mid = true;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, CrossBlockUseRespectsGlobalUseCount)
{
   build_opts opts;
   opts.extra_succ_use = true;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             48u + agx_reserved_registers(b->shader));
   EXPECT_FALSE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, SkipsWhenSingleChunkExceedsHalfBudget)
{
   build_opts opts;
   opts.nr_chunks = 2;
   opts.lanes_per_chunk = 4;
   opts.chains_per_lane = 4;
   opts.nr_fma_steps = 5;
   opts.fp32 = true;
   build_row_major(opts);

   /* Each chunk has 16 fp32 chains = 32 halves > k / 2 = 24, so grouping must
    * skip cleanly. */
   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, RecomputesLivenessKillBitsWhenHoistingScalarSetup)
{
   build_opts opts;
   opts.ssa_scale = true;
   build_row_major(opts);

   /* Before reordering, the scalar setup hadd is the last user of SSA `scale`
    * (killed there); hoisting it ahead of step-0 hmul must refresh liveness
    * before min_algorithm validates kill bits. */
   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_FALSE(tile_loads_are_row_major());
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             48u + agx_reserved_registers(b->shader));
}

TEST_F(SpillAccumChains, RematOnlyDoesNotReorder)
{
   build_opts opts;
   build_row_major(opts);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 48 + agx_reserved_registers(b->shader), true);
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, SequentialPhasesBelowPeakBudgetDoNotReorder)
{
   /* Four sequential phases, each with 16 fp32 chains (32 halves <= k / 2 = 32
    * at k = 64). Total chains = 64 (128 halves > k / 2), but peak
    * simultaneously-live grouped chain halves is only 32 <= k / 2, matching
    * unrolled quantized matmul rows (e.g. mxfp4 n=8). Reordering must skip so
    * later phases' loads/dequantizations are not hoisted ahead of phase 0. */
   const unsigned nr_phases = 4;
   const unsigned nr_chunks = 4;
   const unsigned lanes_per_chunk = 4;
   const unsigned phase_chains = nr_chunks * lanes_per_chunk;
   const unsigned nr_fma_steps = 5;

   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index scale = agx_uniform(0, AGX_SIZE_32);

   for (unsigned ph = 0; ph < nr_phases; ++ph) {
      std::vector<agx_index> acc(phase_chains);
      for (unsigned i = 0; i < phase_chains; ++i) {
         acc[i] = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, acc[i], base,
                            agx_immediate((ph * phase_chains + i) * 4),
                            AGX_FORMAT_I32, 0x1, 0, false);
         acc[i] = agx_fmul(b, acc[i], scale);
      }

      /* Emit a phase-local dequantization via local_load (like MXFP4 LUT). */
      agx_index lut_idx = agx_uniform(4 + 2 * ph, AGX_SIZE_16);
      agx_index lut = agx_temp(b->shader, AGX_SIZE_16);
      agx_local_load_to(b, lut, agx_immediate(0), lut_idx, AGX_FORMAT_I16, 0x1);
      agx_index deq = agx_fadd(b, agx_uniform(20 + 2 * ph, AGX_SIZE_32), scale);

      for (unsigned s = 0; s < nr_fma_steps; ++s) {
         for (unsigned g = 0; g < nr_chunks; ++g) {
            agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, lanes_per_chunk);
            unsigned off =
               1024 + ((ph * nr_fma_steps + s) * nr_chunks + g) * 16;
            agx_device_load_to(b, vec, base, agx_immediate(off), AGX_FORMAT_I32,
                               (1u << lanes_per_chunk) - 1, 0, false);
            agx_instr *sp = agx_split(b, lanes_per_chunk, vec);
            for (unsigned l = 0; l < lanes_per_chunk; ++l)
               sp->dest[l] = agx_temp(b->shader, AGX_SIZE_32);
            for (unsigned l = 0; l < lanes_per_chunk; ++l) {
               unsigned idx = g * lanes_per_chunk + l;
               acc[idx] = agx_ffma(b, sp->dest[l], deq, acc[idx]);
            }
         }
      }

      agx_unit_test(b, lut);
      for (unsigned i = 0; i < phase_chains; ++i)
         agx_unit_test(b, acc[i]);
   }
   agx_stop(b);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 64);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             64u + agx_reserved_registers(b->shader));
   EXPECT_TRUE(tile_loads_are_row_major());
}

TEST_F(SpillAccumChains, DoesNotHoistMidRegionLoadsAheadOfChunkZero)
{
   /* Overlapping spilling block (64 fp16 chains > k / 2 = 24 at k = 48) where
    * a later chunk's FMA step also consumes a value derived from a mid-region
    * local_load (simulating a dequantized weight tile). Reordering must still
    * run chunk-major, and must keep the mid-region local_load after chunk 0's
    * first FMA instead of hoisting it ahead of chunk 0 in step 1. */
   const unsigned nr_chunks = 16;
   const unsigned lanes_per_chunk = 4;
   const unsigned total = nr_chunks * lanes_per_chunk;
   const unsigned nr_fma_steps = 5;

   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index scale = agx_uniform(0, AGX_SIZE_16);

   std::vector<agx_index> acc(total);
   for (unsigned i = 0; i < total; ++i) {
      acc[i] = agx_temp(b->shader, AGX_SIZE_16);
      agx_device_load_to(b, acc[i], base, agx_immediate(i * 2), AGX_FORMAT_I16,
                         0x1, 0, false);
   }
   for (unsigned i = 0; i < total; ++i)
      acc[i] = agx_hmul(b, acc[i], scale);

   /* Mid-region local_load + ALU feeding only the last chunk (chunk 15). */
   agx_index mid_lut = agx_temp(b->shader, AGX_SIZE_16);
   agx_local_load_to(b, mid_lut, agx_immediate(0), agx_uniform(6, AGX_SIZE_16),
                     AGX_FORMAT_I16, 0x1);
   agx_index mid_weight = agx_hmul(b, mid_lut, agx_uniform(8, AGX_SIZE_16));

   for (unsigned s = 0; s < nr_fma_steps; ++s) {
      agx_index w = agx_hadd(b, agx_uniform(10 + 2 * s, AGX_SIZE_16), scale);
      for (unsigned g = 0; g < nr_chunks; ++g) {
         agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_16, lanes_per_chunk);
         unsigned off = 1024 + (s * nr_chunks + g) * 16;
         agx_device_load_to(b, vec, base, agx_immediate(off), AGX_FORMAT_I16,
                            (1u << lanes_per_chunk) - 1, 0, false);
         agx_instr *sp = agx_split(b, lanes_per_chunk, vec);
         for (unsigned l = 0; l < lanes_per_chunk; ++l)
            sp->dest[l] = agx_temp(b->shader, AGX_SIZE_16);
         agx_index step_w = (g == nr_chunks - 1 && s == 0) ? mid_weight : w;
         for (unsigned l = 0; l < lanes_per_chunk; ++l) {
            unsigned idx = g * lanes_per_chunk + l;
            acc[idx] = agx_hfma(b, sp->dest[l], step_w, acc[idx]);
         }
      }
   }

   for (unsigned i = 0; i < total; ++i)
      agx_unit_test(b, acc[i]);
   agx_stop(b);

   agx_compute_liveness(b->shader);
   agx_test_spill(b->shader, 48);
   agx_compute_liveness(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(agx_calc_register_demand(b->shader, false),
             48u + agx_reserved_registers(b->shader));
   EXPECT_FALSE(tile_loads_are_row_major());

   int first_hfma = -1;
   int local_ld_pos = -1;
   int pos = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (first_hfma < 0 && I->op == AGX_OPCODE_HFMA)
         first_hfma = pos;
      if (local_ld_pos < 0 && I->op == AGX_OPCODE_LOCAL_LOAD)
         local_ld_pos = pos;
      pos++;
   }
   ASSERT_GE(first_hfma, 0);
   ASSERT_GE(local_ld_pos, 0);
   EXPECT_GT(local_ld_pos, first_hfma);
}
