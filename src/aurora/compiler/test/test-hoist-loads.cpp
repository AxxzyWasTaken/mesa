/*
 * SPDX-License-Identifier: MIT
 */

#include "agx3_matrix_core.h"
#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include <vector>

static void
pass(agx_context *ctx)
{
   agx_hoist_loads(ctx);
   agx_reindex_ssa(ctx);
}

#define CASE(instr, expected) INSTRUCTION_CASE(instr, expected, pass)
#define NEGCASE(instr)        INSTRUCTION_CASE(instr, instr, pass)

class HoistLoads : public testing::Test {
 protected:
   HoistLoads()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~HoistLoads()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
};

static agx_index
load(agx_builder *b, agx_index off, bool coherent, bool can_reorder = false)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *I = agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64), off,
                                     AGX_FORMAT_I32, 1, 0, coherent);
   I->memory_can_reorder = can_reorder;
   return v;
}

TEST_F(HoistLoads, AboveAluAndThreadgroupBarrier)
{
   CASE(
      {
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index v = load(b, off, false, true);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false, true);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsPureAddrProducerChain)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false, true);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false, true);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsTwoStepAddrChainPreservingOrder)
{
   CASE(
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, AddrProducerNeverMovesDownward)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      });
}

TEST_F(HoistLoads, NotAboveDeviceStore)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_device_store(b, x, agx_uniform(0, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveMemoryBarrier)
{
   NEGCASE({
      agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
      agx_memory_barrier(b);
      agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDoorbell)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_doorbell(b, 1);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveUniformStoreConflict)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_uniform_store(b, x, agx_immediate(20), 1);
      agx_index off = agx_iadd(b, agx_uniform(20, AGX_SIZE_32), agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, AboveUniformStoreDisjoint)
{
   CASE(
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, CoherentLoadStays)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, true);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
   });
}

TEST_F(HoistLoads, ReadOnlyLoadCrossesThreadgroupBarrierStopsAtMemoryBarrier)
{
   /* Nothing writes this memory, so the rendezvous does not order the load. */
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false, true);
         agx_unit_test(b, v);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false, true);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, WritableLoadStaysBehindThreadgroupBarrier)
{
   /* Another invocation may store this memory before it arrives at the
    * threadgroup_barrier, so the load must not be issued before it. */
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_memory_barrier(b);
      agx_threadgroup_barrier(b);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

/* M5 vertex and fragment programs run the hoist with an AGX3 key. */
static agx_shader_key m5_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   return key;
}();

/* AGX2 runs the hoist on compute programs. */
static agx_shader_key agx2_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   return key;
}();

static agx_index
load_base(agx_builder *b, unsigned base, unsigned off)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, v, agx_uniform(base, AGX_SIZE_64),
                      agx_immediate(off), AGX_FORMAT_I32, 1, 0, false);
   return v;
}

TEST_F(HoistLoads, Agx3SameBaseAscendingKeepsOrder)
{
   /* An ascending same-base pair keeps its order: the higher-offset load moves
    * above intervening ALU and consumers, stopping right behind the lower load
    * so both stay in flight in ascending order without a scoreboard wait. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseDescendingSortsAscending)
{
   /* A strictly lower disjoint load from the same base crosses a higher-offset
    * load, turning a descending pair into an ascending one so scoreboard
    * assignment can keep both in flight without waits. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_index v = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index v = load_base(b, 0, 0);
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseSameRegIdxDescendingSortsAscending)
{
   /* Same base + same SSA index with strictly lower memory_byte_offset flips
    * into ascending order too (the vertex-attribute pattern). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         agx_index y = agx_fadd(b, a, a);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         la->memory_index_is_bytes = true;
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         la->memory_index_is_bytes = true;
         agx_index y = agx_fadd(b, a, a);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseOverlappingOrDynamicKeepsOrder)
{
   /* Overlapping ranges ([0, 16) vs [4, 8)) or incomparable dynamic indices
    * do not flip past an earlier same-base load. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index v = load_base(b, 0, 1);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });

   NEGCASE({
      b->shader->key = &m5_key;
      agx_index i0 = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index a = load(b, i0, false);
      agx_index i1 = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_index v = load(b, i1, false);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx3OtherBaseLoadKeepsOrder)
{
   /* Non-same-base loads in compute/fragment preserve issue order instead of
    * reversing when hoisted, keeping the earliest-consumed load issued first. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index a = load_base(b, 0, 4);
      agx_index v = load_base(b, 8, 0);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx2SameBaseLoadCrosses)
{
   /* On AGX2 the order of loads is free. */
   CASE(
      {
         b->shader->key = &agx2_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      },
      {
         b->shader->key = &agx2_key;
         agx_index v = load_base(b, 0, 4);
         agx_index a = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, Agx3HoistsAcrossSameBaseSplitAndCollectConsumers)
{
   /* Ascending loads hoist across consumers of earlier same-base loads, even
    * through splits and mixed collects (the scoreboard pass orders any
    * remaining non-ascending pair after register allocation). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_index v = load_base(b, 0, 4);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3OtherBaseConsumerCrossed)
{
   /* A later load from another base crosses intervening consumers of an
    * earlier load and stops behind that earlier load, preserving earliest-use
    * order across multi-load batches. */
   CASE(
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index y = agx_fadd(b, a, a);
         agx_index v = load_base(b, 0, 0);
         agx_index z = agx_fadd(b, v, y);
         agx_index w = load_base(b, 16, 0);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      },
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index v = load_base(b, 0, 0);
         agx_index w = load_base(b, 16, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index z = agx_fadd(b, v, y);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      });
}

TEST_F(HoistLoads, Agx3NotAboveCoverageInput)
{
   /* The fragment-input entry marker sits on an opening coverage read. */
   const enum agx_sr srs[] = {AGX_SR_INPUT_SAMPLE_MASK, AGX_SR_COVERAGE_MASK};
   for (unsigned i = 0; i < ARRAY_SIZE(srs); ++i) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index c = agx_temp(b->shader, AGX_SIZE_16);
         agx_get_sr_to(b, c, srs[i]);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
      });
   }
}

TEST_F(HoistLoads, Agx3NotAboveScopedBarrier)
{
   for (unsigned scope = AGX3_BARRIER_SCOPE_EXECUTION;
        scope <= AGX3_BARRIER_SCOPE_SCS_PUBLISH; ++scope) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_scoped_barrier_agx3(b, (enum agx3_barrier_scope)scope);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      });
   }
}

TEST_F(HoistLoads, NotAbovePixelWait)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_wait_pix(b, 0x0001);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveSampleMask)
{
   /* A load never moves above a discard, so no lane killed before it loads. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index mask = agx_mov_imm(b, 16, 1);
      agx_sample_mask(b, agx_immediate(0xff), mask);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveNativeDiscard)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index word = agx_mov_imm(b, 16, 1);
      agx_sample_mask_agx3(b, agx_mov_imm(b, 16, 1), word, 2);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDerivative)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      agx_dfdx_to(b, d, x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
      agx_unit_test(b, d);
   });
}

TEST_F(HoistLoads, AboveVertexOutput)
{
   /* ST_VARY writes only to dedicated UVS vertex-output storage and cannot
    * alias global/texture/local memory, so non-coherent loads and their pure
    * address chains may hoist across it. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
         agx_st_vary(b, agx_immediate(4), x);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         b->shader->key = &m5_key;
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
         agx_st_vary(b, agx_immediate(4), x);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, NotAboveStoreToOtherBase)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_device_store(b, x, agx_uniform(8, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

static agx_index
tex_sample(agx_builder *b, agx_index coords, enum agx_lod_mode lod_mode)
{
   agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, lod_mode, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   return v;
}

TEST_F(HoistLoads, Agx3HoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3TextureOpsDoNotCrossThreadgroupBarrierOrAutoLod)
{
   /* Explicit-LOD texture sample must not cross threadgroup_barrier. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_threadgroup_barrier(b);
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
   });

   /* Implicit-LOD samples (including AUTO_LOD_BIAS_MIN) stay in place. */
   for (enum agx_lod_mode mode :
        {AGX_LOD_MODE_AUTO_LOD, AGX_LOD_MODE_AUTO_LOD_BIAS,
         AGX_LOD_MODE_AUTO_LOD_BIAS_MIN}) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, mode);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
   }

   /* Fragment texture ops must not hoist ahead of coefficient interpolation,
    * preserving interpolation-before-pixel-entry order. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index interp = agx_temp(b->shader, AGX_SIZE_32);
      agx_interp_agx3_to(b, interp, agx_immediate(0), agx_null(),
                         AGX_INTERPOLATION_CENTER, false);
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
      agx_unit_test(b, interp);
   });
}

static agx_shader_key g18g_key = [] {
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   return key;
}();

TEST_F(HoistLoads, G18GHoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   CASE(
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

static agx_shader_key agx3b_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   return key;
}();

TEST_F(HoistLoads, Agx3BHoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, RetryRefusedHoistedCompile)
{
   /* Both the initial compile and rematerialization trials leave the
    * distance at zero on refusal. Retry once with hoisting disabled.
    */
   EXPECT_TRUE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, false, 0));
   EXPECT_FALSE(agx_needs_unhoisted_trial(0, false, 0));

   /* On success only an actual move can change the unhoisted result. */
   EXPECT_FALSE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, true, 0));
   EXPECT_TRUE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, true, 1));
}

TEST_F(HoistLoads, ReturnsMovedStatus)
{
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
      EXPECT_TRUE(agx_hoist_loads(b->shader));
   }

   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, true);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
      EXPECT_FALSE(agx_hoist_loads(b->shader));
   }
}

static void
compile_agx3_chained_loads(enum agx_chip chip, mesa_shader_stage stage,
                           unsigned num_loads, agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3 hoist occupancy/spill guard test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   /* Build a chain of independent vec4 global loads each immediately consumed
    * into an accumulator. Hoisting all loads ahead of their consumers inflates
    * live-value pressure across occupancy tiers (and into spilling for large
    * num_loads); keeping them unhoisted holds only one vec4 load at a time. */
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *stride = nir_u2u64(&b, nir_imul_imm(&b, idx, num_loads * 16));
   nir_def *row_base = nir_iadd(&b, base, stride);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *val = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
      /* Mix lanes with non-linear ops so NIR won't reassociate/eliminate loads. */
      nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * i));
      acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
   }

   nir_intrinsic_instr *store =
      nir_store_global(&b, acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   if (agx_chip_is_agx2(chip))
      agx_preprocess_nir(b.shader);
   else
      agx_preprocess_nir_m5(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

static void
compile_m5_chained_loads(mesa_shader_stage stage, unsigned num_loads,
                         agx_shader_info *info_out)
{
   compile_agx3_chained_loads(AGX_CHIP_G17S, stage, num_loads, info_out);
}

TEST_F(HoistLoads, M5FragmentHoistGuardPreservesOccupancy)
{
   /* 20 hoisted vec4 loads would require >160 halves (below the 832-thread
    * threshold); the M5 fragment unhoist guard falls back to the unhoisted
    * schedule, keeping 1024 threads and zero spills/scratch without adding
    * wait carriers. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_FRAGMENT, 20, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, M5FragmentHoistKeepsHighOccupancyShader)
{
   /* When hoisting stays at or above 832 threads, the M5 fragment guard leaves
    * the hoisted schedule intact. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_FRAGMENT, 4, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GFragmentHoistGuardPreservesOccupancy)
{
   /* G18G (AGX3D) shares the fragment unhoist guard below 832 threads. */
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, MESA_SHADER_FRAGMENT, 20, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GFragmentHoistKeepsHighOccupancyShader)
{
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, MESA_SHADER_FRAGMENT, 4, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GVertexHoistLadderImprovesOccupancy)
{
   /* Stepping down the VS hoist window ladder avoids the full-window occupancy
    * cliff on G18G (AGX3D) vertex shaders with chained device loads. */
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, MESA_SHADER_VERTEX, 14, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 896u);
}

TEST_F(HoistLoads, RespectsHoistWindowCapAndTracksMaxDist)
{
   /* Build a block with 4 independent ALU ops before a device load.
    * With m5_hoist_window == 2, the load moves across only 2 ops and records
    * m5_hoist_max_dist == 2; with default window, it moves across all 4. */
   agx_builder *b1 = agx_test_builder(mem_ctx);
   b1->shader->m5_hoist_window = 2;
   agx_index x0 = agx_mov_imm(b1, AGX_SIZE_32, 1);
   agx_index x1 = agx_mov_imm(b1, AGX_SIZE_32, 2);
   agx_index x2 = agx_mov_imm(b1, AGX_SIZE_32, 3);
   agx_index x3 = agx_mov_imm(b1, AGX_SIZE_32, 4);
   agx_index v1 = load(b1, agx_immediate(0), false);
   agx_unit_test(b1, v1);
   agx_unit_test(b1, x0);
   agx_unit_test(b1, x1);
   agx_unit_test(b1, x2);
   agx_unit_test(b1, x3);

   agx_hoist_loads(b1->shader);
   EXPECT_EQ(b1->shader->m5_hoist_max_dist, 2u);

   unsigned load_pos_capped = 0, idx = 0;
   agx_foreach_instr_global(b1->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         load_pos_capped = idx;
      idx++;
   }
   EXPECT_EQ(load_pos_capped, 2u);

   agx_builder *b2 = agx_test_builder(mem_ctx);
   agx_index y0 = agx_mov_imm(b2, AGX_SIZE_32, 1);
   agx_index y1 = agx_mov_imm(b2, AGX_SIZE_32, 2);
   agx_index y2 = agx_mov_imm(b2, AGX_SIZE_32, 3);
   agx_index y3 = agx_mov_imm(b2, AGX_SIZE_32, 4);
   agx_index v2 = load(b2, agx_immediate(0), false);
   agx_unit_test(b2, v2);
   agx_unit_test(b2, y0);
   agx_unit_test(b2, y1);
   agx_unit_test(b2, y2);
   agx_unit_test(b2, y3);

   agx_hoist_loads(b2->shader);
   EXPECT_EQ(b2->shader->m5_hoist_max_dist, 4u);

   unsigned load_pos_full = 0;
   idx = 0;
   agx_foreach_instr_global(b2->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         load_pos_full = idx;
      idx++;
   }
   EXPECT_EQ(load_pos_full, 0u);
}

TEST_F(HoistLoads, Agx3BAllTierCliffBandAndAcceptanceHelpers)
{
   /* Out-of-range and max-occupancy tier (<= 104 halves) are never cliffs. */
   EXPECT_FALSE(agx3b_in_register_cliff_band(0));
   EXPECT_FALSE(agx3b_in_register_cliff_band(64));
   EXPECT_FALSE(agx3b_in_register_cliff_band(104));
   EXPECT_FALSE(agx3b_in_register_cliff_band(193));

   /* 105..112 (above 104 -> 1024 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(105));
   EXPECT_TRUE(agx3b_in_register_cliff_band(111));
   EXPECT_TRUE(agx3b_in_register_cliff_band(112));

   /* 113..128 (above 112 -> 896 threads): <= 8 above cliff is true, interior false. */
   EXPECT_TRUE(agx3b_in_register_cliff_band(113));
   EXPECT_TRUE(agx3b_in_register_cliff_band(120));
   EXPECT_FALSE(agx3b_in_register_cliff_band(121));
   EXPECT_FALSE(agx3b_in_register_cliff_band(128));

   /* 129..136 (above 128 -> 832 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(129));
   EXPECT_TRUE(agx3b_in_register_cliff_band(135));
   EXPECT_TRUE(agx3b_in_register_cliff_band(136));

   /* 137..144 (above 136 -> 768 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(137));
   EXPECT_TRUE(agx3b_in_register_cliff_band(143));
   EXPECT_TRUE(agx3b_in_register_cliff_band(144));

   /* 145..160 (above 144 -> 704 threads, 16-half margin covers full band). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(145));
   EXPECT_TRUE(agx3b_in_register_cliff_band(153));
   EXPECT_TRUE(agx3b_in_register_cliff_band(155));
   EXPECT_TRUE(agx3b_in_register_cliff_band(159));
   EXPECT_TRUE(agx3b_in_register_cliff_band(160));

   /* 161..184 (above 160 -> 640 threads): <= 16 above cliff is true, interior false. */
   EXPECT_TRUE(agx3b_in_register_cliff_band(161));
   EXPECT_TRUE(agx3b_in_register_cliff_band(176));
   EXPECT_FALSE(agx3b_in_register_cliff_band(177));
   EXPECT_FALSE(agx3b_in_register_cliff_band(184));

   /* 185..192 (above 184 -> 576 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(185));
   EXPECT_TRUE(agx3b_in_register_cliff_band(192));

   agx_shader_info base = {};
   base.nr_gprs = 143;
   base.stats.instrs = 1000;
   base.stats.native = 1000;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;

   /* Strictly lifts occupancy (704 -> 768) with 0 spills and <= 3% instrs. */
   agx_shader_info good_136 = base;
   good_136.nr_gprs = 136;
   good_136.stats.instrs = 1030;
   good_136.stats.native = 1030;
   EXPECT_TRUE(agx3b_cliff_unhoist_better(&base, &good_136));

   /* Higher-tier cliff lifts: 111 -> 104, 153 -> 144, 159 -> 144, 176 -> 160. */
   const struct {
      unsigned from;
      unsigned to;
   } tier_lifts[] = {
      {111, 104},
      {135, 128},
      {143, 136},
      {153, 144},
      {159, 144},
      {176, 160},
      {192, 184},
   };
   for (const auto &lift : tier_lifts) {
      agx_shader_info b_info = base;
      b_info.nr_gprs = lift.from;
      agx_shader_info c_info = b_info;
      c_info.nr_gprs = lift.to;
      c_info.stats.instrs = 1025;
      c_info.stats.native = 1025;
      EXPECT_TRUE(agx3b_cliff_unhoist_better(&b_info, &c_info))
         << "from=" << lift.from << " to=" << lift.to;
   }

   /* Reject when occupancy tier does not strictly improve. */
   agx_shader_info same_tier = base;
   same_tier.nr_gprs = 137;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &same_tier));

   /* Reject any spill or scratch. */
   agx_shader_info spilled = good_136;
   spilled.stats.spills = 1;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &spilled));

   agx_shader_info filled = good_136;
   filled.stats.fills = 1;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &filled));

   agx_shader_info scratch = good_136;
   scratch.stats.scratch = 4;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &scratch));

   /* Reject > 3% AIR or native instruction overhead. */
   agx_shader_info over_air = good_136;
   over_air.stats.instrs = 1031;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &over_air));

   agx_shader_info over_native = good_136;
   over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &over_native));

   /* Reject cf_drains or loop_cf_drains regression. */
   agx_shader_info bad_cf = good_136;
   bad_cf.stats.cf_drains = 3;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &bad_cf));

   agx_shader_info bad_loop_cf = good_136;
   bad_loop_cf.stats.loop_cf_drains = 2;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &bad_loop_cf));

   /* Allow +1 non-loop cf_drain when unhoisting has zero loop drains,
    * strictly shrinks both AIR and native instructions, and keeps carriers
    * non-increasing. */
   agx_shader_info nonloop_base = base;
   nonloop_base.stats.cf_drains = 0;
   nonloop_base.stats.loop_cf_drains = 0;
   nonloop_base.stats.carriers = 8;

   agx_shader_info shrink_one_cf = nonloop_base;
   shrink_one_cf.nr_gprs = 120;
   shrink_one_cf.stats.cf_drains = 1;
   shrink_one_cf.stats.instrs = 950;
   shrink_one_cf.stats.native = 940;
   shrink_one_cf.stats.carriers = 7;
   EXPECT_TRUE(agx3b_cliff_unhoist_better(&nonloop_base, &shrink_one_cf));

   /* Reject +2 non-loop cf_drains, extra carriers, non-shrinking size, or any
    * loop_cf_drains under the same exemption. */
   agx_shader_info two_cf = shrink_one_cf;
   two_cf.stats.cf_drains = 2;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&nonloop_base, &two_cf));

   agx_shader_info more_car = shrink_one_cf;
   more_car.stats.carriers = 9;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&nonloop_base, &more_car));

   agx_shader_info same_nat = shrink_one_cf;
   same_nat.stats.native = nonloop_base.stats.native;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&nonloop_base, &same_nat));

   agx_shader_info with_loop_cf = shrink_one_cf;
   with_loop_cf.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&nonloop_base, &with_loop_cf));
}

static void
compile_agx3b_looping_fragment(unsigned num_loads, agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3B looping cliff unhoist test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *iters = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));

   nir_variable *acc_var = nir_local_variable_create(
      b.impl, glsl_vec4_type(), "acc");
   nir_variable *i_var = nir_local_variable_create(
      b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 0x1);

   nir_push_loop(&b);
   {
      nir_def *iv = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, iv, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *row_off = nir_u2u64(
         &b, nir_imul_imm(&b, nir_iadd(&b, idx, iv), num_loads * 16));
      nir_def *row_base = nir_iadd(&b, base, row_off);
      for (unsigned k = 0; k < num_loads; ++k) {
         nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)k * 16);
         nir_def *val = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
         nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * k));
         acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
      }
      nir_store_var(&b, acc_var, acc, 0xf);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_acc = nir_load_var(&b, acc_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BLoopingFragmentCliffRescueAndNoRegression)
{
   /* Small looping fragment shader already at max occupancy: must compile
    * cleanly with zero spills and full occupancy. */
   agx_shader_info small_info = {};
   compile_agx3b_looping_fragment(3, &small_info);

   EXPECT_EQ(small_info.stats.spills, 0u);
   EXPECT_GT(small_info.stats.instrs, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(small_info.nr_gprs).max_threads,
             1024u);

   /* Larger looping fragment shaders with chained loads: cliff-band unhoist
    * path must compile cleanly without introducing spills or crashing. */
   bool saw_max_occupancy = false;
   for (unsigned n : {10u, 11u, 12u, 13u, 14u}) {
      agx_shader_info info = {};
      compile_agx3b_looping_fragment(n, &info);

      const unsigned threads =
         agx_occupancy_for_register_count(info.nr_gprs).max_threads;
      EXPECT_GT(threads, 0u) << "num_loads=" << n;
      EXPECT_GT(info.stats.instrs, 0u) << "num_loads=" << n;
      if (threads == 1024u)
         saw_max_occupancy = true;
   }
   EXPECT_TRUE(saw_max_occupancy);
}

TEST_F(HoistLoads, Agx3VertexTrialReusesKilledSplitOnly)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_VERTEX;
   agx_index pair = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_device_load_to(b, pair, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                      AGX_FORMAT_I32, 0x3, 0, false);
   agx_instr *split = agx_split(b, 2, pair);
   for (unsigned i = 0; i < 2; ++i) {
      split->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, split->dest[i]);
   }
   agx_compute_liveness(ctx);
   ASSERT_TRUE(split->src[0].kill);
   const unsigned normal = agx_calc_register_demand(ctx, false);
   ctx->occupancy_remat_cap = 104;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->occupancy_remat_cap = 0;
   ctx->compute_split_remat = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->occupancy_remat_cap = 104;
   EXPECT_TRUE(agx_trial_coalesces_split(ctx, split));
   EXPECT_EQ(agx_calc_register_demand(ctx, false) + 4, normal);

   split->src[0].kill = false;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   split->src[0].kill = true;
   ctx->is_preamble = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->is_preamble = false;
   key.is_helper = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   key.is_helper = false;
   agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));

   /* AGX3B and AGX3D (G18G) queue the same vertex split trial, so they need
    * the same coalescing credit. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G18G}) {
      agx_device_key_set_target(&key.dev, chip);
      EXPECT_TRUE(agx_trial_coalesces_split(ctx, split));
      EXPECT_EQ(agx_calc_register_demand(ctx, false) + 4, normal);
   }
   ctx->compute_split_remat = false;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
}

TEST_F(HoistLoads, Agx3cVertexTrialRequiresCleanOccupancyLift)
{
   agx_shader_info base = {};
   base.stats.instrs = base.stats.native = 100;
   base.device_loads = 4;
   base.nr_gprs = 104;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 0u);
   base.nr_gprs = 128;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 0u);
   base.nr_gprs = 144;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 136u);
   base.nr_gprs = 112;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 104u);
   agx_shader_info win = base;
   win.nr_gprs = 104;
   win.stats.instrs = win.stats.native = 103;
   EXPECT_TRUE(agx3c_vertex_remat_better(&base, &win));
   EXPECT_FALSE(agx3c_vertex_remat_better(&base, &base));

   for (auto change : std::initializer_list<void (*)(agx_shader_info &)>{
           [](agx_shader_info &i) { i.stats.spills++; },
           [](agx_shader_info &i) { i.stats.fills++; },
           [](agx_shader_info &i) { i.ra_spill_ops++; },
           [](agx_shader_info &i) { i.ra_spill_bytes++; },
           [](agx_shader_info &i) { i.scratch_size = 16; },
           [](agx_shader_info &i) { i.stats.texture_operations++; },
           [](agx_shader_info &i) { i.stats.carriers++; },
           [](agx_shader_info &i) { i.stats.cf_drains++; },
           [](agx_shader_info &i) { i.stats.loop_cf_drains++; },
        }) {
      agx_shader_info dirty = base;
      change(dirty);
      EXPECT_EQ(agx3c_vertex_remat_target(&dirty), 0u);
      dirty.nr_gprs = win.nr_gprs;
      EXPECT_FALSE(agx3c_vertex_remat_better(&base, &dirty));
   }
   for (auto change : std::initializer_list<void (*)(agx_shader_info &)>{
           [](agx_shader_info &i) { i.device_loads++; },
           [](agx_shader_info &i) { i.device_loads--; },
           [](agx_shader_info &i) { i.shared_loads++; },
           [](agx_shader_info &i) { i.stats.staging_copies++; },
           [](agx_shader_info &i) { i.stats.instrs++; },
           [](agx_shader_info &i) { i.stats.native++; },
        }) {
      agx_shader_info trial = win;
      change(trial);
      EXPECT_FALSE(agx3c_vertex_remat_better(&base, &trial));
   }
}

TEST_F(HoistLoads, Agx3cVertexTrialPreservesEveryOutstandingLoad)
{
   agx_vs_event events[] = {
      {1, AGX_OPCODE_DEVICE_LOAD, 1, 0},
      {4, AGX_OPCODE_DEVICE_LOAD, 1, 0},
      {5, AGX_OPCODE_DEVICE_LOAD, 2, 0},
      {9, AGX_OPCODE_FADD, 0, 3},
   };
   agx_vs_schedule base = {events, ARRAY_SIZE(events)};
   std::vector<agx_vs_event> copy(std::begin(events), std::end(events));
   agx_vs_schedule trial = {copy.data(), base.count};
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   copy[3].pos = 8;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   /* A later wait still loses overlap if the first of two loads sharing
    * the same slot moved by more than the wait did.
    */
   copy[3].pos = 10;
   copy[0].pos = 3;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[0].pos = 2;
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   copy[2].wait = 1;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[2].wait = 0;
   copy[2].slot = 1;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[2].slot = 2;
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   trial.count--;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
}

TEST_F(HoistLoads, Agx3BGfxSplitRematEligibilityAndAcceptance)
{
   /* Null or zero-GPR info is ineligible. */
   EXPECT_FALSE(agx3b_should_try_gfx_split_remat(NULL));
   agx_shader_info zero = {};
   EXPECT_FALSE(agx3b_should_try_gfx_split_remat(&zero));

   /* Clean low-register and safe tier-interior shaders are skipped (0% cost). */
   for (unsigned g : {64u, 104u, 121u, 128u, 177u, 184u}) {
      agx_shader_info clean = {};
      clean.nr_gprs = g;
      EXPECT_FALSE(agx3b_should_try_gfx_split_remat(&clean)) << "g=" << g;
   }

   /* Non-spilling shaders in any AGX3B cliff band are eligible. */
   for (unsigned g : {105u, 112u, 120u, 135u, 143u, 153u, 155u, 159u, 176u, 192u}) {
      agx_shader_info cliff = {};
      cliff.nr_gprs = g;
      EXPECT_TRUE(agx3b_should_try_gfx_split_remat(&cliff)) << "g=" << g;
   }

   /* Clean cliff-band baseline (g=143, 704 threads): strict occupancy lift with
    * zero spills/scratch and <= 3% AIR/native overhead passes. */
   agx_shader_info clean_base = {};
   clean_base.nr_gprs = 143;
   clean_base.stats.instrs = 1000;
   clean_base.stats.native = 1000;
   clean_base.stats.cf_drains = 2;
   clean_base.stats.loop_cf_drains = 1;

   agx_shader_info lifted = clean_base;
   lifted.nr_gprs = 136;
   lifted.stats.instrs = 1030;
   lifted.stats.native = 1030;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&clean_base, &lifted));

   /* Reject > 3% AIR or native overhead. */
   agx_shader_info over_air = lifted;
   over_air.stats.instrs = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &over_air));

   agx_shader_info over_native = lifted;
   over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &over_native));

   /* Reject any newly introduced spill, fill, or scratch. */
   agx_shader_info new_spill = lifted;
   new_spill.stats.spills = 1;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_spill));

   agx_shader_info new_fill = lifted;
   new_fill.stats.fills = 1;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_fill));

   agx_shader_info new_scratch = lifted;
   new_scratch.stats.scratch = 4;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_scratch));

   /* Reject same-tier reduction without spilling. */
   agx_shader_info same_tier = clean_base;
   same_tier.nr_gprs = 137;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &same_tier));

   /* Reject scoreboard drain regressions. */
   agx_shader_info bad_cf = lifted;
   bad_cf.stats.cf_drains = 3;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &bad_cf));

   agx_shader_info bad_loop_cf = lifted;
   bad_loop_cf.stats.loop_cf_drains = 2;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &bad_loop_cf));

   /* Spilling baseline (e.g. fs sp=16, sc=28 at g=192): accept strict spill
    * reduction with scratch <= base and <= 3% overhead, or spill elimination
    * with occupancy lift. */
   agx_shader_info spill_base = {};
   spill_base.nr_gprs = 192;
   spill_base.stats.spills = 8;
   spill_base.stats.fills = 8;
   spill_base.stats.scratch = 28;
   spill_base.stats.instrs = 1000;
   spill_base.stats.native = 1000;
   spill_base.stats.cf_drains = 3;
   spill_base.stats.loop_cf_drains = 1;

   agx_shader_info fewer_spills = spill_base;
   fewer_spills.stats.spills = 5;
   fewer_spills.stats.fills = 5;
   fewer_spills.stats.instrs = 1030;
   fewer_spills.stats.native = 1030;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&spill_base, &fewer_spills));

   agx_shader_info cleared_spills = spill_base;
   cleared_spills.nr_gprs = 184;
   cleared_spills.stats.spills = 0;
   cleared_spills.stats.fills = 0;
   cleared_spills.stats.scratch = 0;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&spill_base, &cleared_spills));

   /* Reject scratch increase even when spill ops decrease. */
   agx_shader_info bigger_scratch = fewer_spills;
   bigger_scratch.stats.scratch = 32;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &bigger_scratch));

   /* Reject spill increase. */
   agx_shader_info more_spills = spill_base;
   more_spills.stats.spills = 9;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &more_spills));

   /* Reject > 3% native overhead even when spills drop. */
   agx_shader_info spill_over_native = fewer_spills;
   spill_over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &spill_over_native));

   /* Reject occupancy tier regression even when spills drop. */
   agx_shader_info spill_base_184 = spill_base;
   spill_base_184.nr_gprs = 184;
   agx_shader_info occ_regress = spill_base_184;
   occ_regress.nr_gprs = 192;
   occ_regress.stats.spills = 4;
   occ_regress.stats.fills = 4;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base_184, &occ_regress));

   /* Reject no-op (same spills, same occupancy). */
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &spill_base));
}

static void
compile_agx3b_split_remat_gfx(mesa_shader_stage stage, unsigned live_vecs,
                              agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3B gfx split_remat test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *cond_val = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   /* Create live_vecs vec4 values before a branch, then consume them across
    * the branch to create controllable register pressure (cliff bands through
    * spilling) with rematerializable address/scale arithmetic. */
   nir_def *row_base =
      nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, live_vecs * 16)));
   std::vector<nir_def *> vals;
   vals.reserve(live_vecs);
   for (unsigned i = 0; i < live_vecs; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      vals.push_back(v);
   }

   nir_variable *res_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
   nir_store_var(&b, res_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_def *branch_cond = nir_ine_imm(&b, nir_iand(&b, idx, cond_val), 0);
   nir_push_if(&b, branch_cond);
   {
      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < live_vecs; ++i) {
         nir_def *s = nir_fmul(&b, vals[i], nir_imm_float(&b, 1.0f + 0.03f * i));
         acc = nir_fadd(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *acc = nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
      for (unsigned i = live_vecs; i > 0; --i) {
         nir_def *s =
            nir_fsub(&b, vals[i - 1], nir_imm_float(&b, 0.02f * (i - 1)));
         acc = nir_fmax(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_def *final_res = nir_load_var(&b, res_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BGfxSplitRematFragmentAndVertexCompile)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      /* Low-pressure shader: clean compile at max occupancy with 0 spills. */
      agx_shader_info low = {};
      compile_agx3b_split_remat_gfx(stage, 4, &low);
      EXPECT_EQ(low.stats.spills, 0u) << "stage=" << stage;
      EXPECT_EQ(low.stats.fills, 0u) << "stage=" << stage;
      EXPECT_EQ(agx_occupancy_for_register_count(low.nr_gprs).max_threads,
                1024u)
         << "stage=" << stage;

      /* High-pressure cliff-band & spilling shaders: compile cleanly across
       * the bounded split_remat trials with valid register usage. */
      bool saw_cliff_or_spill = false;
      for (unsigned n : {16u, 20u, 26u}) {
         agx_shader_info info = {};
         compile_agx3b_split_remat_gfx(stage, n, &info);
         EXPECT_GT(info.stats.instrs, 0u) << "stage=" << stage << " n=" << n;
         EXPECT_LE(info.nr_gprs, AGX3B_NUM_REGS)
            << "stage=" << stage << " n=" << n;
         if (agx3b_should_try_gfx_split_remat(&info) || info.nr_gprs > 104u)
            saw_cliff_or_spill = true;
      }
      EXPECT_TRUE(saw_cliff_or_spill) << "stage=" << stage;
   }
}

TEST_F(HoistLoads, RespectsPerBlockRaDemandCap)
{
   /* Four live 32-bit values (8 halves) plus the first fadd result (10 halves
    * peak at s0) cross the upper half of the block; hoisting the 32-bit device
    * load (2 halves) above s0 raises peak demand to 12 halves. Under
    * m5_hoist_ra_cap == 10, the load stops below s0 (above s1, keeping peak
    * <= 10), whereas uncapped hoisting moves it to the top of the block. */
   agx_shader_key m5_key = {};
   m5_key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   m5_key.dev.chip = AGX_CHIP_G17S;

   auto build = [&](unsigned ra_cap) {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_VERTEX;
      b->shader->m5_hoist_ra_cap = ra_cap;
      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index v = load(b, agx_immediate(0), false);
      agx_unit_test(b, s2);
      agx_unit_test(b, v);
      agx_hoist_loads(b->shader);
      unsigned pos = 0, idx = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            pos = idx;
         idx++;
      }
      return pos;
   };

   const unsigned uncapped_pos = build(0);
   const unsigned capped_pos = build(10);
   EXPECT_EQ(uncapped_pos, 0u);
   EXPECT_EQ(capped_pos, 5u);
}

TEST_F(HoistLoads, M5VertexHoistCapRecoversOccupancyCliff)
{
   /* 20 chained vec4 loads push M5 vertex shaders past the 104-half
    * (1024-thread) cliff even after window / 2 and window / 4 retries.
    * Per-block RA-demand-capped load hoisting recovers 1024 threads with
    * zero spills, zero scratch, and zero wait carriers. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_VERTEX, 20, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, Agx3BAllTierCliffRescueHelperAndLoopingCompute)
{
   auto check_cliff = [](unsigned gprs, unsigned spills = 0,
                         unsigned scratch = 0) {
      agx_shader_info info = {};
      info.nr_gprs = gprs;
      info.stats.spills = spills;
      info.stats.scratch = scratch;
      return agx3b_should_try_cliff_rescue(&info);
   };

   /* Out-of-range, max-occupancy (<= 104), and spilling/scratch shaders. */
   EXPECT_FALSE(agx3b_should_try_cliff_rescue(NULL));
   EXPECT_FALSE(check_cliff(0));
   EXPECT_FALSE(check_cliff(64));
   EXPECT_FALSE(check_cliff(104));
   EXPECT_FALSE(check_cliff(193));
   EXPECT_FALSE(check_cliff(111, 1, 0));
   EXPECT_FALSE(check_cliff(111, 0, 16));

   /* Every AGX3B occupancy cliff band (104/112/128/136/144/160/184) is
    * covered, while wide tier interiors (121..128, 177..184) are skipped. */
   EXPECT_TRUE(check_cliff(105));
   EXPECT_TRUE(check_cliff(112));
   EXPECT_TRUE(check_cliff(113));
   EXPECT_TRUE(check_cliff(120));
   EXPECT_FALSE(check_cliff(121));
   EXPECT_FALSE(check_cliff(128));
   EXPECT_TRUE(check_cliff(129));
   EXPECT_TRUE(check_cliff(136));
   EXPECT_TRUE(check_cliff(137));
   EXPECT_TRUE(check_cliff(144));
   EXPECT_TRUE(check_cliff(145));
   EXPECT_TRUE(check_cliff(160));
   EXPECT_TRUE(check_cliff(161));
   EXPECT_TRUE(check_cliff(176));
   EXPECT_FALSE(check_cliff(177));
   EXPECT_FALSE(check_cliff(184));
   EXPECT_TRUE(check_cliff(185));
   EXPECT_TRUE(check_cliff(192));

   /* End-to-end AGX3B looping SSBO compute shader near an occupancy cliff:
    * compiles cleanly with zero spills through the compute cliff-rescue path. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "AGX3B looping compute cliff rescue test");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *iters = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *i_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 0x1);

   nir_push_loop(&b);
   {
      nir_def *iv = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, iv, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *row_off =
         nir_u2u64(&b, nir_imul_imm(&b, nir_iadd(&b, gid, iv), 12 * 16));
      nir_def *row_base = nir_iadd(&b, base, row_off);
      for (unsigned k = 0; k < 12; ++k) {
         nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)k * 16);
         nir_def *val = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
         nir_def *scaled =
            nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * k));
         acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
      }
      nir_store_var(&b, acc_var, acc, 0xf);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_acc = nir_load_var(&b, acc_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, gid, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_GT(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3DefersIndependentLiveOutLoadBeforeLoadDependentIf)
{
   /* Block 0 ends in an IF_ICMP whose condition depends on load `cond_ld`.
    * `indep_ld` is an independent load that is NOT consumed in block 0 (only
    * live-out into block 1). On AGX3, agx_hoist_loads() must keep `cond_ld`
    * hoistable while NOT hoisting `indep_ld` above earlier ALU/cond_ld. */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index base_a = agx_uniform(0, AGX_SIZE_64);
   agx_index base_b = agx_uniform(4, AGX_SIZE_64);
   agx_index x0 = agx_mov_imm(b, AGX_SIZE_32, 1);
   agx_index x1 = agx_mov_imm(b, AGX_SIZE_32, 2);
   agx_index x2 = agx_mov_imm(b, AGX_SIZE_32, 3);
   agx_index cond_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *cond_ld = agx_device_load_to(b, cond_val, base_a,
                                           agx_immediate(0), AGX_FORMAT_I32,
                                           1, 0, false);
   agx_index alu_mid = agx_iadd(b, x0, x1, 0);
   agx_index alu_mid2 = agx_iadd(b, alu_mid, x2, 0);
   agx_index indep_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *indep_ld = agx_device_load_to(b, indep_val, base_b,
                                            agx_immediate(0), AGX_FORMAT_I32,
                                            1, 0, false);
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_if_icmp(b, cond_val, agx_immediate(0), 1, AGX_ICOND_UEQ, true, then_blk);

   agx_builder tb = agx_init_builder(b->shader, agx_after_block(then_blk));
   agx_unit_test(&tb, agx_iadd(&tb, indep_val, alu_mid2, 0));
   agx_pop_exec(&tb, 1);
   agx_stop(&tb);

   EXPECT_TRUE(agx_hoist_loads(b->shader));

   int pos = 0, cond_pos = -1, alu2_pos = -1, indep_pos = -1;
   agx_foreach_instr_in_block(entry, I) {
      if (I == cond_ld)
         cond_pos = pos;
      else if (I->nr_dests && I->dest[0].value == alu_mid2.value)
         alu2_pos = pos;
      else if (I == indep_ld)
         indep_pos = pos;
      pos++;
   }
   /* cond_ld hoists to the top of the block, while indep_ld stays after alu_mid2. */
   EXPECT_EQ(cond_pos, 0);
   EXPECT_GT(indep_pos, alu2_pos);
   agx_validate(b->shader, "pre-branch independent load deferral");
}

TEST_F(HoistLoads, OrderSampleConsumersFifoWithAddends)
{
   /* Four texture samples issued as s0, s1, s2, s3 followed by reverse-LIFO
    * consumers (s3, add2+s2, add1+s1, add0+s0) and a reduction tree.
    * agx_order_sample_consumers() should reorder the first-level consumer
    * groups into FIFO sample order (add0+s0, add1+s1, add2+s2, s3) while
    * keeping all four sample issues and the trailing reduction untouched on
    * AGX3B across compute and fragment stages. */
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      mesa_shader_stage stage;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_FRAGMENT},
   };

   for (const auto &tc : cases) {
      agx_shader_key key = {};
      key.dev.encoding = tc.enc;
      key.dev.chip = tc.chip;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = tc.stage;

      agx_index base = agx_mov_imm(b, 32, 1);
      agx_index step = agx_mov_imm(b, 32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = base;
      col->src[1] = step;

      auto sample = [&](agx_index c) {
         agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                               agx_zero(), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                               AGX_GATHER_NONE, false);
         return dst;
      };

      agx_index s0 = sample(coords);
      agx_index s1 = sample(coords);
      agx_index s2 = sample(coords);
      agx_index s3 = sample(coords);

      /* Reverse LIFO consumption */
      agx_index c3 = agx_ffma(b, s3, s3, base);
      agx_index a2 = agx_fadd(b, base, step);
      agx_index c2 = agx_ffma(b, s2, s2, a2);
      agx_index a1 = agx_ffma(b, step, base, base);
      agx_index c1 = agx_ffma(b, s1, s1, a1);
      agx_index a0 = agx_ffma(b, step, step, base);
      agx_index c0 = agx_ffma(b, s0, s0, a0);

      agx_index r0 = agx_fadd(b, c0, c1);
      agx_index r1 = agx_fadd(b, c2, c3);
      agx_index r2 = agx_fadd(b, r0, r1);
      agx_unit_test(b, r2);

      EXPECT_TRUE(agx_order_sample_consumers(b->shader));
      agx_validate(b->shader, "order sample consumers fifo");

      unsigned pos_c0 = 0, pos_c1 = 0, pos_c2 = 0, pos_c3 = 0;
      unsigned pos_a0 = 0, pos_a1 = 0, pos_a2 = 0, pos_r0 = 0;
      unsigned idx = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL) {
            const unsigned v = I->dest[0].value;
            if (v == c0.value) pos_c0 = idx;
            if (v == c1.value) pos_c1 = idx;
            if (v == c2.value) pos_c2 = idx;
            if (v == c3.value) pos_c3 = idx;
            if (v == a0.value) pos_a0 = idx;
            if (v == a1.value) pos_a1 = idx;
            if (v == a2.value) pos_a2 = idx;
            if (v == r0.value) pos_r0 = idx;
         }
         idx++;
      }

      EXPECT_LT(pos_a0, pos_c0);
      EXPECT_LT(pos_c0, pos_a1);
      EXPECT_LT(pos_a1, pos_c1);
      EXPECT_LT(pos_c1, pos_a2);
      EXPECT_LT(pos_a2, pos_c2);
      EXPECT_LT(pos_c2, pos_c3);
      EXPECT_LT(pos_c3, pos_r0);

      /* Already in FIFO order: second call must be a no-op. */
      EXPECT_FALSE(agx_order_sample_consumers(b->shader));
   }
}

TEST_F(HoistLoads, OrderSampleConsumersVec4SplitFifoOnAgx3B)
{
   /* Vec4 texture samples immediately followed by SPLITs and reverse-LIFO
    * consumers should still be recognized and reordered into FIFO order
    * without moving any SPLIT or sample instruction. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index base = agx_mov_imm(b, 32, 1);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = base;
   col->src[1] = base;
   agx_index s[4], x[4];
   for (unsigned i = 0; i < 4; ++i) {
      s[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, s[i], coords, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   for (unsigned i = 0; i < 4; ++i) {
      x[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sp = agx_split(b, 4, s[i]);
      sp->dest[0] = x[i];
      sp->dest[1] = agx_null();
      sp->dest[2] = agx_null();
      sp->dest[3] = agx_null();
   }

   agx_index c3 = agx_ffma(b, x[3], x[3], base);
   agx_index c2 = agx_ffma(b, x[2], x[2], base);
   agx_index c1 = agx_ffma(b, x[1], x[1], base);
   agx_index c0 = agx_ffma(b, x[0], x[0], base);
   agx_index r = agx_fadd(b, agx_fadd(b, c0, c1), agx_fadd(b, c2, c3));
   agx_unit_test(b, r);

   EXPECT_TRUE(agx_order_sample_consumers(b->shader));
   agx_validate(b->shader, "order sample consumers vec4 split agx3b");

   unsigned pos_c[4] = {};
   unsigned idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL) {
         const unsigned v = I->dest[0].value;
         if (v == c0.value) pos_c[0] = idx;
         if (v == c1.value) pos_c[1] = idx;
         if (v == c2.value) pos_c[2] = idx;
         if (v == c3.value) pos_c[3] = idx;
      }
      idx++;
   }

   EXPECT_LT(pos_c[0], pos_c[1]);
   EXPECT_LT(pos_c[1], pos_c[2]);
   EXPECT_LT(pos_c[2], pos_c[3]);
   EXPECT_FALSE(agx_order_sample_consumers(b->shader));
}

TEST_F(HoistLoads, OrderSampleConsumersRespectsDependencies)
{
   /* When the consumer of the older sample depends on the consumer of the
    * newer sample, agx_order_sample_consumers() must keep the original order. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index base = agx_mov_imm(b, 32, 1);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = base;
   col->src[1] = base;
   auto sample = [&](agx_index c) {
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                            AGX_GATHER_NONE, false);
      return dst;
   };

   agx_index s0 = sample(coords);
   agx_index s1 = sample(coords);
   agx_index c1 = agx_ffma(b, s1, s1, base);
   agx_index c0 = agx_ffma(b, s0, s0, c1);
   agx_unit_test(b, c0);

   EXPECT_FALSE(agx_order_sample_consumers(b->shader));
   agx_validate(b->shader, "order sample consumers dep preserved");
}

TEST_F(HoistLoads, OrderSampleConsumersRespectsDerivativesBarriersAndSubgroups)
{
   /* Consumers separated by a derivative (dfdx), barrier, discard/sample_mask,
    * or subgroup ballot must never be reordered across the boundary. */
   enum boundary_kind {
      BOUNDARY_DFDX,
      BOUNDARY_BARRIER,
      BOUNDARY_BALLOT,
      BOUNDARY_SAMPLE_MASK,
   };

   for (enum boundary_kind kind :
        {BOUNDARY_DFDX, BOUNDARY_BARRIER, BOUNDARY_BALLOT,
         BOUNDARY_SAMPLE_MASK}) {
      SCOPED_TRACE(kind);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage =
         kind == BOUNDARY_BARRIER ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT;

      agx_index base = agx_mov_imm(b, 32, 1);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = base;
      col->src[1] = base;
      auto sample = [&](agx_index c) {
         agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                               agx_zero(), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                               AGX_GATHER_NONE, false);
         return dst;
      };

      agx_index s0 = sample(coords);
      agx_index s1 = sample(coords);
      agx_index c1 = agx_ffma(b, s1, s1, base);

      agx_index extra = base;
      if (kind == BOUNDARY_DFDX) {
         extra = agx_temp(b->shader, AGX_SIZE_32);
         agx_dfdx_to(b, extra, base);
      } else if (kind == BOUNDARY_BARRIER) {
         agx_threadgroup_barrier(b);
      } else if (kind == BOUNDARY_BALLOT) {
         extra = agx_temp(b->shader, AGX_SIZE_32);
         agx_ballot_to(b, extra, agx_icmp(b, base, agx_immediate(0), AGX_ICOND_UEQ, false));
      } else {
         agx_sample_mask_agx3(b, agx_mov_imm(b, 16, 1), agx_mov_imm(b, 16, 1), 2);
      }

      agx_index c0 = agx_ffma(b, s0, s0, base);
      agx_index out = agx_fadd(b, agx_fadd(b, c1, c0), extra);
      agx_unit_test(b, out);

      EXPECT_FALSE(agx_order_sample_consumers(b->shader));
      agx_validate(b->shader, "order sample consumers boundary safety");
   }
}

TEST_F(HoistLoads, OrderSampleConsumersEndToEndAgx3BCompile)
{
   /* Compile multi-tap sampled fragment and compute shaders on AGX3B through
    * the full backend pipeline with agx_order_sample_consumers() active. */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options, "agx3b-fifo-sample-consumers");
      if (stage == MESA_SHADER_COMPUTE) {
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
      }

      nir_def *coord =
         stage == MESA_SHADER_FRAGMENT
            ? nir_trim_vector(&b, nir_load_frag_coord(&b), 2)
            : nir_trim_vector(&b, nir_load_global_invocation_id(&b, 32), 2);
      nir_def *taps[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *uv =
            stage == MESA_SHADER_FRAGMENT
               ? nir_fadd(&b, coord, nir_imm_vec2(&b, 0.25f * i, 0.125f * i))
               : nir_iadd(&b, coord, nir_imm_ivec2(&b, i, i));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = stage == MESA_SHADER_FRAGMENT ? nir_texop_tex : nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->texture_index = 0;
         tex->sampler_index = 0;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         taps[i] = &tex->def;
      }

      /* Consume in reverse order */
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int i = 3; i >= 0; --i) {
         nir_def *c = nir_channel(&b, taps[i], 0);
         acc = nir_ffma(&b, c, c, acc);
      }

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_agx(&b, acc, ptr, nir_imm_int(&b, 0), .base = 0,
                    .format = PIPE_FORMAT_R32_UINT);
      agx_preprocess_nir_g17p(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 4;
      key.has_scratch = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_GT(part.info.stats.instrs, 0u);
      EXPECT_EQ(part.info.stats.texture_operations, 4u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

static void
compile_agx3b_chained_loads(mesa_shader_stage stage, unsigned num_loads,
                            agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3B hoist ladder/cap test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *stride = nir_u2u64(&b, nir_imul_imm(&b, idx, num_loads * 16));
   nir_def *row_base = nir_iadd(&b, base, stride);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *val = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
      nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * i));
      acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
   }

   nir_intrinsic_instr *store = nir_store_global(
      &b, acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BPerBlockRaDemandCapPreservesNonPeakHoisting)
{
   /* In the same AGX3B shader under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, 10 halves at s0) stops hoisting its device load
    *   below s0 (pos 5) instead of crossing the cap.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE}) {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->m5_hoist_ra_cap = 10;

      agx_block *peak_blk = agx_start_block(b->shader);
      agx_block *nonpeak_blk = agx_test_block(b->shader);
      agx_block_add_successor(peak_blk, nonpeak_blk);

      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s2);
      agx_unit_test(b, v0);

      agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
      agx_index y0 = agx_mov_imm(&nb, 32, 10);
      agx_index y1 = agx_mov_imm(&nb, 32, 20);
      agx_index t0 = agx_fadd(&nb, y0, y1);
      agx_index t1 = agx_fadd(&nb, t0, y0);
      agx_index t2 = agx_fadd(&nb, t1, y1);
      agx_index v1 = load(&nb, agx_immediate(4), false);
      agx_unit_test(&nb, t2);
      agx_unit_test(&nb, v1);

      EXPECT_TRUE(agx_hoist_loads(b->shader)) << "stage=" << stage;
      EXPECT_GT(b->shader->m5_hoist_max_dist, 0u) << "stage=" << stage;

      unsigned peak_pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            peak_pos = idx;
         idx++;
      }
      unsigned nonpeak_pos = ~0u;
      idx = 0;
      agx_foreach_instr_in_block(nonpeak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nonpeak_pos = idx;
         idx++;
      }

      EXPECT_EQ(peak_pos, 5u) << "stage=" << stage;
      EXPECT_EQ(nonpeak_pos, 0u) << "stage=" << stage;
      agx_validate(b->shader, "agx3b per-block hoist ra cap");
   }
}

TEST_F(HoistLoads, Agx3BVertexAndFragmentHoistCapRecoverOccupancy)
{
   /* AGX3B vertex window ladder + per-block RA-capped hoisting recovers 1024
    * threads on 20 chained vec4 loads without spilling or adding carriers. */
   {
      agx_shader_info info = {};
      compile_agx3b_chained_loads(MESA_SHADER_VERTEX, 20, &info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(info.stats.scratch, 0u);
      EXPECT_EQ(info.stats.carriers, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
   }

   /* AGX3B fragment near-104-half cliff recovers 1024 threads cleanly. */
   {
      agx_shader_info info = {};
      compile_agx3b_chained_loads(MESA_SHADER_FRAGMENT, 14, &info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(info.stats.scratch, 0u);
      EXPECT_EQ(info.stats.carriers, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
   }
}

TEST_F(HoistLoads, Agx3CFsSpillRaHoistBetterGuards)
{
   agx_shader_info base = {};
   base.nr_gprs = 247;
   base.device_loads = 24;
   base.shared_loads = 4;
   base.stats.texture_operations = 12;
   base.stats.spills = 6;
   base.stats.fills = 6;
   base.stats.scratch = 24;
   base.stats.carriers = 4;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;
   base.stats.instrs = 1600;
   base.stats.native = 1600;
   base.stats.staging_copies = 64;

   /* Clean spill elimination at equal occupancy and metrics passes. */
   agx_shader_info rescued = base;
   rescued.stats.spills = 0;
   rescued.stats.fills = 0;
   rescued.stats.scratch = 0;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &rescued, 8));

   /* Strict partial spill reduction within 1/32 AIR/native and 1/8 staging
    * slack also passes. */
   agx_shader_info partial = base;
   partial.stats.spills = 5;
   partial.stats.fills = 5;
   partial.stats.instrs = base.stats.instrs + base.stats.instrs / 32;
   partial.stats.native = base.stats.native + base.stats.native / 32;
   partial.stats.staging_copies =
      base.stats.staging_copies + base.stats.staging_copies / 8;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &partial, 4));

   /* Reject if hoisting disappeared (trial_max_dist == 0). */
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &rescued, 0));

   /* Reject non-spilling baseline or no spill-op reduction. */
   agx_shader_info no_spill_base = rescued;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&no_spill_base, &rescued, 8));
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &base, 8));

   /* Reject fills increase even if total spills+fills decreased. */
   agx_shader_info more_fills = base;
   more_fills.stats.spills = 4;
   more_fills.stats.fills = 7;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &more_fills, 8));

   /* Reject scratch increase. */
   agx_shader_info more_scratch = partial;
   more_scratch.stats.scratch = base.stats.scratch + 4;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &more_scratch, 8));

   /* Reject occupancy drop. */
   agx_shader_info lower_occ = rescued;
   lower_occ.nr_gprs = 247;
   agx_shader_info base_higher_occ = base;
   base_higher_occ.nr_gprs = 200;
   EXPECT_FALSE(
      agx3c_fs_spill_ra_hoist_better(&base_higher_occ, &lower_occ, 8));

   /* Reject memory load, texture, carrier, or CF drain regressions. */
   agx_shader_info bad = rescued;
   bad.device_loads = base.device_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.cf_drains = base.stats.cf_drains + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.loop_cf_drains = base.stats.loop_cf_drains + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   /* Reject instruction, native, and staging slack overruns. */
   bad = partial;
   bad.stats.instrs += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = partial;
   bad.stats.native += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = partial;
   bad.stats.staging_copies += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));
}

TEST_F(HoistLoads, Agx3CPerBlockRaCapPreservesNonPeakHoistingAboveCap)
{
   /* On AGX3C (M5) fragment shaders under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, original demand 12 > cap 10) gets block_eff_cap = 12
    *   so hoisting stops below the peak instead of raising peak demand.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->m5_hoist_ra_cap = 10;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 10);
   agx_index y1 = agx_mov_imm(&nb, 32, 20);
   agx_index t0 = agx_fadd(&nb, y0, y1);
   agx_index t1 = agx_fadd(&nb, t0, y0);
   agx_index t2 = agx_fadd(&nb, t1, y1);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, t2);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));
   EXPECT_GT(b->shader->m5_hoist_max_dist, 0u);

   unsigned peak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   unsigned nonpeak_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3c per-block hoist ra cap above cap");

   /* Control without m5_hoist_ra_cap hoists the peak-block load all the way
    * to pos 0, confirming the cap is what holds it back. */
   agx_builder *cb = agx_test_builder(mem_ctx);
   cb->shader->key = &key;
   cb->shader->stage = MESA_SHADER_FRAGMENT;
   cb->shader->m5_hoist_ra_cap = 0;

   agx_block *ctrl_blk = agx_start_block(cb->shader);
   agx_index cx0 = agx_mov_imm(cb, 32, 1);
   agx_index cx1 = agx_mov_imm(cb, 32, 2);
   agx_index cx2 = agx_mov_imm(cb, 32, 3);
   agx_index cx3 = agx_mov_imm(cb, 32, 4);
   agx_index cx4 = agx_mov_imm(cb, 32, 5);
   agx_index cs0 = agx_fadd(cb, cx0, cx1);
   agx_index cs1 = agx_fadd(cb, cx2, cx3);
   agx_index cs2 = agx_fadd(cb, cs0, cs1);
   agx_index cs3 = agx_fadd(cb, cs2, cx4);
   agx_index cv0 = load(cb, agx_immediate(0), false);
   agx_unit_test(cb, cs3);
   agx_unit_test(cb, cv0);

   EXPECT_TRUE(agx_hoist_loads(cb->shader));
   unsigned ctrl_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(ctrl_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         ctrl_pos = idx;
      idx++;
   }
   EXPECT_EQ(ctrl_pos, 0u);
   agx_validate(cb->shader, "agx3c uncapped hoist control");
}

TEST_F(HoistLoads, FragSinkRetryBetter)
{
   agx_shader_info base = {};
   base.nr_gprs = 192;
   base.scratch_size = 40;
   base.stats.spills = base.stats.fills = 10;
   base.stats.native = 2400;

   EXPECT_FALSE(agx_frag_sink_retry_better(&base, &base));

   /* Ten spills and fills less may cost four instructions each */
   agx_shader_info cand = base;
   cand.stats.spills = cand.stats.fills = 5;
   cand.scratch_size = 20;
   cand.stats.native = 2440;
   EXPECT_TRUE(agx_frag_sink_retry_better(&base, &cand));
   cand.stats.native = 2441;
   EXPECT_FALSE(agx_frag_sink_retry_better(&base, &cand));

   /* More threads win at any length, and fewer never do */
   cand.nr_gprs = 160;
   EXPECT_TRUE(agx_frag_sink_retry_better(&base, &cand));
   cand.nr_gprs = 256;
   cand.stats.native = 2000;
   EXPECT_FALSE(agx_frag_sink_retry_better(&base, &cand));

   /* The same spills in a smaller frame */
   cand = base;
   cand.scratch_size = 36;
   EXPECT_TRUE(agx_frag_sink_retry_better(&base, &cand));
}

TEST_F(HoistLoads, SameSpillsButShorter)
{
   agx_shader_info base = {};
   base.nr_gprs = 192;
   base.device_loads = 20;
   base.scratch_size = 8;
   base.stats.spills = base.stats.fills = 2;
   base.stats.carriers = 1;
   base.stats.cf_drains = 1;
   base.stats.instrs = 2300;
   base.stats.native = 2400;

   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &base));

   agx_shader_info shorter = base;
   shorter.stats.instrs = 2290;
   shorter.stats.native = 2390;
   EXPECT_TRUE(agx_same_spills_but_shorter(&base, &shorter));

   /* A wait costs four instructions */
   agx_shader_info cand = shorter;
   cand.stats.carriers += 2;
   EXPECT_TRUE(agx_same_spills_but_shorter(&base, &cand));
   cand.stats.carriers++;
   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &cand));

   cand = shorter;
   cand.stats.fills++;
   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &cand));
   cand = shorter;
   cand.nr_gprs++;
   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &cand));
   cand = shorter;
   cand.device_loads++;
   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &cand));
   cand = shorter;
   cand.stats.loop_cf_drains++;
   EXPECT_FALSE(agx_same_spills_but_shorter(&base, &cand));
}

TEST_F(HoistLoads, Agx3CFragSinkRescuedTieBetter)
{
   agx_shader_info base = {};
   base.nr_gprs = 247;
   base.device_loads = 24;
   base.shared_loads = 2;
   base.stats.texture_operations = 24;
   base.stats.carriers = 4;
   base.stats.cf_drains = 1;
   base.stats.loop_cf_drains = 0;
   base.stats.instrs = 2150;
   base.stats.native = 2250;

   /* Fewer carriers wins (even within 1/32 instr/native slack). */
   agx_shader_info fewer_carriers = base;
   fewer_carriers.stats.carriers = 1;
   fewer_carriers.stats.cf_drains = 0;
   fewer_carriers.stats.instrs = base.stats.instrs + base.stats.instrs / 32;
   fewer_carriers.stats.native = base.stats.native + base.stats.native / 32;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_carriers));

   /* Equal carriers, fewer cf_drains wins. */
   agx_shader_info fewer_cf = base;
   fewer_cf.stats.cf_drains = 0;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_cf));

   /* Equal carriers and cf_drains: fewer instrs with native <= wins. */
   agx_shader_info fewer_instrs = base;
   fewer_instrs.stats.instrs = base.stats.instrs - 1;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_instrs));

   agx_shader_info higher_native = fewer_instrs;
   higher_native.stats.native = base.stats.native + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &higher_native));

   /* Identical metrics tie -> reject. */
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &base));

   /* Reject regressions in loop_cf_drains, loads, tex ops, or slack. */
   agx_shader_info bad = fewer_carriers;
   bad.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.device_loads = base.device_loads + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.instrs += 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.native += 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   /* Reject unequal spills or scratch. */
   bad = fewer_carriers;
   bad.stats.spills = 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.scratch_size = 4;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));
}

TEST_F(HoistLoads, AgxFsOccTrialBetterGuards)
{
   agx_shader_info base = {};
   base.nr_gprs = 159;
   base.device_loads = 16;
   base.shared_loads = 2;
   base.stats.texture_operations = 12;
   base.stats.carriers = 9;
   base.stats.cf_drains = 1;
   base.stats.loop_cf_drains = 0;
   base.stats.instrs = 640;
   base.stats.native = 640;
   base.stats.staging_copies = 32;

   /* Strict tier lift (640 -> 832) passes on both AGX3B and M5. */
   agx_shader_info lifted = base;
   lifted.nr_gprs = 127;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &lifted, false));
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &lifted, true));

   /* Extra device or shared loads are rejected on M5 but permitted on AGX3B
    * (where remat-only may re-issue loads for an occupancy lift). */
   agx_shader_info extra_dev = lifted;
   extra_dev.device_loads = base.device_loads + 1;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &extra_dev, false));
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &extra_dev, true));

   agx_shader_info extra_shared = lifted;
   extra_shared.shared_loads = base.shared_loads + 1;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &extra_shared, false));
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &extra_shared, true));

   /* Reject same-tier GPR reduction without occupancy lift. */
   agx_shader_info same_tier = base;
   same_tier.nr_gprs = 152;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &same_tier, true));

   /* Reject carriers, cf_drains, loop_cf_drains, texture_operations, spills,
    * and scratch regressions. */
   agx_shader_info bad = lifted;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.cf_drains = base.stats.cf_drains + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.loop_cf_drains = base.stats.loop_cf_drains + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.spills = 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.scratch_size = 4;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));
}

/* A lift may add waits outside loops if it removes enough from loops. */
TEST_F(HoistLoads, AgxFsOccTrialBetterWeighsWaitsInLoops)
{
   /* A G-buffer shader of Cyberpunk 2077 on M3: 640 threads */
   agx_shader_info base = {};
   base.nr_gprs = 150;
   base.device_loads = 37;
   base.loop_carriers = 3;
   base.stats.texture_operations = 12;
   base.stats.carriers = 6;
   base.stats.instrs = 668;
   base.stats.native = 716;
   base.stats.staging_copies = 40;

   /* The same shader with 896 threads */
   agx_shader_info lifted = base;
   lifted.nr_gprs = 112;
   lifted.loop_carriers = 2;
   lifted.stats.carriers = 7;
   lifted.stats.cf_drains = 1;
   lifted.stats.instrs = 609;
   lifted.stats.native = 658;

   /* One wait moved to a branch, and nothing gained but threads */
   agx_shader_info moved = base;
   moved.nr_gprs = 112;
   moved.stats.carriers = 5;
   moved.stats.cf_drains = 1;

   /* One wait less in the loop for four more outside */
   agx_shader_info limit = base;
   limit.nr_gprs = 112;
   limit.loop_carriers = 2;
   limit.stats.carriers = 9;

   for (bool no_extra_loads : {false, true}) {
      EXPECT_TRUE(agx_fs_occ_trial_better(&base, &lifted, no_extra_loads));
      EXPECT_TRUE(agx_fs_occ_trial_better(&base, &moved, no_extra_loads));
      EXPECT_TRUE(agx_fs_occ_trial_better(&base, &limit, no_extra_loads));

      const struct {
         const char *name;
         void (*change)(agx_shader_info *);
      } worse[] = {
         {"another wait", [](agx_shader_info *i) { i->stats.carriers++; }},
         {"another branch wait",
          [](agx_shader_info *i) { i->stats.cf_drains++; }},
         {"more waits in a loop, fewer outside",
          [](agx_shader_info *i) {
             i->loop_carriers = 4;
             i->stats.carriers = 0;
             i->stats.cf_drains = 1;
          }},
         {"a branch wait in a loop",
          [](agx_shader_info *i) {
             i->loop_carriers = 0;
             i->stats.cf_drains = 1;
             i->stats.loop_cf_drains = 1;
          }},
         {"more instructions", [](agx_shader_info *i) { i->stats.instrs++; }},
         {"more native instructions",
          [](agx_shader_info *i) { i->stats.native++; }},
         {"another device load",
          [](agx_shader_info *i) { i->device_loads++; }},
         {"a shared load", [](agx_shader_info *i) { i->shared_loads++; }},
         {"another texture operation",
          [](agx_shader_info *i) { i->stats.texture_operations++; }},
         {"a spill", [](agx_shader_info *i) { i->stats.spills = 1; }},
         {"the same tier", [](agx_shader_info *i) { i->nr_gprs = 148; }},
      };
      for (const auto &w : worse) {
         for (const agx_shader_info &at_limit : {moved, limit}) {
            agx_shader_info bad = at_limit;
            w.change(&bad);
            EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, no_extra_loads))
               << w.name;
         }
      }
   }
}

TEST_F(HoistLoads, Agx3BPerBlockRaCapPreservesNonPeakHoistingAboveCap)
{
   /* On AGX3B (G17P) fragment shaders under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, original demand > cap 10) gets block_eff_cap =
    *   orig_demand so hoisting stops below the peak instead of raising demand.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->m5_hoist_ra_cap = 10;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 10);
   agx_index y1 = agx_mov_imm(&nb, 32, 20);
   agx_index t0 = agx_fadd(&nb, y0, y1);
   agx_index t1 = agx_fadd(&nb, t0, y0);
   agx_index t2 = agx_fadd(&nb, t1, y1);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, t2);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));
   EXPECT_GT(b->shader->m5_hoist_max_dist, 0u);

   unsigned peak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   unsigned nonpeak_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3b per-block hoist ra cap above cap");

   /* Uncapped control hoists the peak-block load all the way to pos 0. */
   agx_builder *cb = agx_test_builder(mem_ctx);
   cb->shader->key = &key;
   cb->shader->stage = MESA_SHADER_FRAGMENT;
   cb->shader->m5_hoist_ra_cap = 0;

   agx_block *ctrl_blk = agx_start_block(cb->shader);
   agx_index cx0 = agx_mov_imm(cb, 32, 1);
   agx_index cx1 = agx_mov_imm(cb, 32, 2);
   agx_index cx2 = agx_mov_imm(cb, 32, 3);
   agx_index cx3 = agx_mov_imm(cb, 32, 4);
   agx_index cx4 = agx_mov_imm(cb, 32, 5);
   agx_index cs0 = agx_fadd(cb, cx0, cx1);
   agx_index cs1 = agx_fadd(cb, cx2, cx3);
   agx_index cs2 = agx_fadd(cb, cs0, cs1);
   agx_index cs3 = agx_fadd(cb, cs2, cx4);
   agx_index cv0 = load(cb, agx_immediate(0), false);
   agx_unit_test(cb, cs3);
   agx_unit_test(cb, cv0);

   EXPECT_TRUE(agx_hoist_loads(cb->shader));
   unsigned ctrl_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(ctrl_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         ctrl_pos = idx;
      idx++;
   }
   EXPECT_EQ(ctrl_pos, 0u);
   agx_validate(cb->shader, "agx3b uncapped hoist control");
}

TEST_F(HoistLoads, Agx3HoistLoadsRespectsOccupancyRematCap)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      struct agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip =
         enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = 0;
      b->shader->occupancy_remat_cap = 6;

      agx_block *blk = agx_start_block(b->shader);
      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index x4 = agx_mov_imm(b, 32, 5);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index s3 = agx_fadd(b, s2, x4);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s3);
      agx_unit_test(b, v0);

      agx_hoist_loads(b->shader);
      unsigned pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            pos = idx;
         idx++;
      }
      /* Cap of 6 halves stops hoisting before x0..x4 peak (10 halves), so load
       * must not hoist all the way to pos 0 as uncapped hoisting would. */
      EXPECT_GT(pos, 0u);
      agx_validate(b->shader, "agx3 occupancy_remat_cap hoist cap");
   }
}

TEST_F(HoistLoads, Agx3BFsSpillRaHoistBetterGate)
{
   /* Verify agx3c_fs_spill_ra_hoist_better() accepts strict spill reductions
    * at AGX3B's 191-half (512-thread) register-file ceiling while rejecting
    * occupancy, scratch, load, or scoreboard regressions. */
   agx_shader_info base = {};
   base.nr_gprs = 191;
   base.device_loads = 40;
   base.shared_loads = 0;
   base.stats.texture_operations = 24;
   base.stats.spills = 18;
   base.stats.fills = 24;
   base.stats.scratch = 72;
   base.stats.carriers = 12;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;
   base.stats.instrs = 3200;
   base.stats.native = 3400;
   base.stats.staging_copies = 64;

   agx_shader_info cand = base;
   cand.stats.spills = 14;
   cand.stats.fills = 19;
   cand.stats.scratch = 56;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 16));

   /* Zero hoist distance means hoisting was lost -> reject. */
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 0));

   /* Regressing scratch or carriers -> reject. */
   agx_shader_info bad = cand;
   bad.stats.scratch = base.stats.scratch + 4;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 16));

   bad = cand;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 16));
}

TEST_F(HoistLoads, Agx3BComputeSpillRaCapHoist)
{
   /* Verify per-block RA-capped load hoisting on spilling AGX3B compute
    * shaders (AGX_HOIST_RA_CAP_TIER_SAFE): a peak block stays capped while a
    * non-peak block still hoists loads to its start. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->m5_hoist_ra_cap = 8;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 7);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, y0);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));

   unsigned peak_pos = ~0u, nonpeak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3b compute per-block hoist ra cap");

   /* Also verify agx3c_fs_spill_ra_hoist_better() guards compute shared_loads
    * regressions while accepting strict compute spill reductions. */
   agx_shader_info base = {};
   base.nr_gprs = 191;
   base.device_loads = 64;
   base.shared_loads = 16;
   base.stats.spills = 40;
   base.stats.fills = 48;
   base.stats.scratch = 120;
   base.stats.carriers = 20;
   base.stats.instrs = 16000;
   base.stats.native = 16500;

   agx_shader_info cand = base;
   cand.stats.spills = 32;
   cand.stats.fills = 38;
   cand.stats.scratch = 108;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 16));

   agx_shader_info bad_shared = cand;
   bad_shared.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad_shared, 16));
}

TEST_F(HoistLoads, Agx2SpillingComputeRetriesWithPressureSchedule)
{
   /* Build a 1024-thread workgroup AGX2 (G15S) compute shader (104-half file
    * limit) that keeps 10 vec4 accumulators live across a series of global
    * loads + SFU math (10 vec4s = 80 halves, matching the 104-half usable file
    * after AGX2 spill-prefix reclamation). On the default AGX2 compute pass (no
    * pressure schedule, agx_hoist_loads enabled), hoisting loads pushes live
    * pressure past 104 halves and forces spills. The AGX2 compute spill-retry
    * re-runs from the pre-ILP snapshot with agx_pressure_schedule() enabled and
    * load hoisting disabled, strictly reducing spills without regressing
    * occupancy. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "agx2_spilling_compute_pressure_retry");
   b.shader->info.workgroup_size[0] = 1024;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lane_off = nir_u2u64(&b, nir_imul_imm(&b, gid, 4096));
   nir_def *row_base = nir_iadd(&b, in_base, lane_off);

   constexpr unsigned A = 10;
   nir_def *acc[A];
   for (unsigned a = 0; a < A; ++a) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)a * 16);
      acc[a] = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(acc[a]), 16, 0);
   }

   for (unsigned step = 0; step < 12; ++step) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)(A + step) * 16);
      nir_def *ld = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 16, 0);
      nir_def *t = nir_fexp2(&b, nir_fmul(&b, ld, nir_imm_float(&b, 1.0f + 0.03f * step)));
      for (unsigned a = 0; a < A; ++a)
         acc[a] = nir_fadd(&b, acc[a], nir_fmul(&b, t, nir_imm_float(&b, 0.5f + 0.05f * a)));
   }

   for (unsigned a = 0; a < A; ++a) {
      nir_def *dst = nir_iadd(&b, out_base,
                              nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, A * 16), a * 16)));
      nir_intrinsic_instr *store = nir_store_global(&b, acc[a], dst);
      nir_intrinsic_set_align(store, 16, 0);
   }

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   /* Compile with fast_compile=true (default AGX2 pass, no spill retry) vs
    * fast_compile=false (enables AGX2 compute pressure-first spill retry). */
   agx_shader_key key_base = key;
   key_base.fast_compile = true;
   agx_shader_part base = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_base, &base))
      << agx_last_compile_refusal();
   ASSERT_NE(base.binary, nullptr);

   agx_shader_key key_opt = key;
   agx_shader_part opt = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_opt, &opt))
      << agx_last_compile_refusal();
   ASSERT_NE(opt.binary, nullptr);

   ASSERT_GT(base.info.stats.spills + base.info.stats.fills, 0u);
   EXPECT_LT(opt.info.stats.spills + opt.info.stats.fills,
             base.info.stats.spills + base.info.stats.fills);
   EXPECT_LE(opt.info.scratch_size, base.info.scratch_size);
   EXPECT_GE(agx_occupancy_for_register_count(opt.info.nr_gprs).max_threads,
             agx_occupancy_for_register_count(base.info.nr_gprs).max_threads);

   free(base.binary);
   free(opt.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx2NonSpillingComputeOccupancyLiftWithPressureSchedule)
{
   /* Build a 128-thread workgroup AGX2 (G13G) compute shader that does not
    * spill (256-half file) but whose default AGX2 pass (agx_hoist_loads
    * without agx_pressure_schedule) inflates live pressure above 104 halves
    * (< 1024 threads). With high ALU-to-load ratio (instrs >= 16 * device_loads),
    * the pressure-first retry lifts occupancy with zero spills and zero
    * scratch. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "agx2_nonspilling_compute_occ_lift");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *row_base =
      nir_iadd(&b, in_base, nir_u2u64(&b, nir_imul_imm(&b, gid, 4096)));

   constexpr unsigned A = 10;
   nir_def *acc[A];
   for (unsigned a = 0; a < A; ++a) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)a * 16);
      acc[a] = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(acc[a]), 16, 0);
   }

   for (unsigned step = 0; step < 6; ++step) {
      nir_def *t = NULL;
      for (unsigned k = 0; k < 4; ++k) {
         unsigned idx = step * 4 + k;
         nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)(A + idx) * 16);
         nir_def *ld = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 16, 0);
         nir_def *u = nir_fexp2(
            &b, nir_fmul(&b, ld, nir_imm_float(&b, 1.0f + 0.03f * idx)));
         t = t ? nir_fadd(&b, t, u) : u;
      }
      for (unsigned r = 0; r < 4; ++r) {
         for (unsigned a = 0; a < A; ++a) {
            acc[a] = nir_ffma(&b, t, nir_imm_float(&b, 0.5f + 0.05f * a), acc[a]);
         }
         t = nir_fadd(&b, t, nir_imm_float(&b, 0.25f));
      }
   }

   nir_def *out_row = nir_imul_imm(&b, gid, A * 16);
   for (unsigned a = 0; a < A; ++a) {
      nir_def *dst =
         nir_iadd(&b, out_base, nir_u2u64(&b, nir_iadd_imm(&b, out_row, a * 16)));
      nir_intrinsic_instr *store = nir_store_global(&b, acc[a], dst);
      nir_intrinsic_set_align(store, 16, 0);
   }

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_key key_base = key;
   key_base.fast_compile = true;
   agx_shader_part base = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_base, &base))
      << agx_last_compile_refusal();
   ASSERT_NE(base.binary, nullptr);

   agx_shader_key key_opt = key;
   agx_shader_part opt = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_opt, &opt))
      << agx_last_compile_refusal();
   ASSERT_NE(opt.binary, nullptr);

   const unsigned base_threads =
      agx_occupancy_for_register_count(base.info.nr_gprs).max_threads;
   const unsigned opt_threads =
      agx_occupancy_for_register_count(opt.info.nr_gprs).max_threads;

   ASSERT_EQ(base.info.stats.spills + base.info.stats.fills, 0u);
   ASSERT_LT(base_threads, 1024u);
   EXPECT_EQ(opt.info.stats.spills + opt.info.stats.fills, 0u);
   EXPECT_LE(opt.info.scratch_size, base.info.scratch_size);
   EXPECT_GT(opt_threads, base_threads);

   free(base.binary);
   free(opt.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx2NonSpillingLoadBoundComputeSkipsPressureRetry)
{
   /* Build a 128-thread workgroup AGX2 (G13G) compute shader with many device
    * loads and minimal ALU (instrs < 16 * device_loads, zero texture ops) that
    * sits below max occupancy without spilling. Pressure-first scheduling
    * would serialize load hoisting for only a modest occupancy bump, so the
    * gate must reject the retry and keep the baseline hoisted schedule. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "agx2_nonspilling_load_bound_skip");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *row_base =
      nir_iadd(&b, in_base, nir_u2u64(&b, nir_imul_imm(&b, gid, 4096)));

   /* Hold 17 vec4 accumulators (136 halves) while streaming 6 independent vec4
    * loads with just 1 fadd per load (low ALU-to-load ratio) so pressure-first
    * yields only a single-tier (+128 thread) jump below the +256 big_occ_jump
    * override and the gate keeps the baseline hoisted schedule. */
   constexpr unsigned A = 17;
   nir_def *acc[A];
   for (unsigned a = 0; a < A; ++a) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)a * 16);
      acc[a] = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(acc[a]), 16, 0);
   }

   for (unsigned step = 0; step < 6; ++step) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)(A + step) * 16);
      nir_def *ld = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 16, 0);
      acc[step % A] = nir_fadd(&b, acc[step % A], ld);
   }

   nir_def *out_row = nir_imul_imm(&b, gid, A * 16);
   for (unsigned a = 0; a < A; ++a) {
      nir_def *dst =
         nir_iadd(&b, out_base, nir_u2u64(&b, nir_iadd_imm(&b, out_row, a * 16)));
      nir_intrinsic_instr *store = nir_store_global(&b, acc[a], dst);
      nir_intrinsic_set_align(store, 16, 0);
   }

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_key key_base = key;
   key_base.fast_compile = true;
   agx_shader_part base = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_base, &base))
      << agx_last_compile_refusal();
   ASSERT_NE(base.binary, nullptr);

   agx_shader_key key_opt = key;
   agx_shader_part opt = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_opt, &opt))
      << agx_last_compile_refusal();
   ASSERT_NE(opt.binary, nullptr);

   const unsigned base_threads =
      agx_occupancy_for_register_count(base.info.nr_gprs).max_threads;
   const unsigned opt_threads =
      agx_occupancy_for_register_count(opt.info.nr_gprs).max_threads;
   ASSERT_EQ(base.info.stats.spills + base.info.stats.fills, 0u);
   ASSERT_LT(base_threads, 1024u);
   ASSERT_GT(opt.info.device_loads, 0u);
   ASSERT_LT(opt.info.stats.instrs, opt.info.device_loads * 16u);
   EXPECT_EQ(opt.info.stats.spills + opt.info.stats.fills, 0u);
   EXPECT_EQ(opt_threads, base_threads);

   free(base.binary);
   free(opt.binary);
   ralloc_free(b.shader);
}

/* On M5 (AGX3C), texture/image coordinate vectors must land in the low
 * 128-half texture_gpr bank (r0..r63). In a vertex copy block where live
 * texture_gpr coordinates already occupy most of the 128-half bank, ILP
 * copy-block scheduling overlaps several additional image_load coordinate
 * vectors and overflows the 128-half bank while total register demand stays
 * below the 256-half spill threshold, causing RA to fail even when scratch is
 * available. Verify that agx_compile_shader_nir() retries pressure-first with
 * load hoisting disabled and compiles cleanly with zero spills. */
TEST_F(HoistLoads, M5VertexCopyBlockRetriesPressureFirstOnTextureGprRaFailure)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options,
      "m5-vs-texture-gpr-ra-pressure-first-retry");

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *handle_rd = nir_bindless_image_agx(
      &b, agx_test_load_preamble(&b, 1, 32, 0), .desc_set = 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 8);
   nir_def *dyn_x = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *dyn_y = agx_test_load_preamble(&b, 1, 32, 14);

   nir_def *in_buf = agx_test_load_preamble(&b, 1, 64, 18);

   /* Pin 13 non-rematerializable 3x32 texture_gpr coordinate vectors (104
    * aligned halves in r0..r63) live across a guarded unrolled sequence of 40
    * volatile 2d_ms_array image_loads interleaved with stores and image
    * barriers. Under ILP copy-block scheduling, pure-ALU 3-component
    * coordinate collects hoist ahead of the earlier barriers and overflow
    * AGX3C's 128-half texture_gpr bank, forcing ra_budget_cut spilling (when
    * has_scratch=true) or compilation refusal (when has_scratch=false). Under
    * pressure-first with load hoisting disabled, each collect stays next to
    * its image_load and compiles cleanly with zero spills. */
   nir_def *acc = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *saved_coords[13];
   for (unsigned i = 0; i < 13; ++i) {
      saved_coords[i] = nir_load_agx(
         &b, 3, 32, in_buf, nir_iadd_imm(&b, vid, i * 4), .base = 0,
         .format = PIPE_FORMAT_R32_UINT);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->dest_type = nir_type_int32;
      tex->coord_components = 3;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, saved_coords[i]);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_iadd(&b, acc, &tex->def);
   }

   nir_def *acc_before = acc;
   nir_def *acc_if = acc_before;
   nir_push_if(&b, nir_ine_imm(&b, vid, 0x7fffffff));
   for (unsigned i = 0; i < 40; ++i) {
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, vid, i),
                             nir_iadd_imm(&b, dyn_x, i * 3 + 1),
                             nir_imm_int(&b, i + 7));
      nir_def *y = nir_iadd_imm(&b, dyn_y, i * 5 + 2);
      nir_def *z = nir_imm_int(&b, i & 7);
      nir_def *coord = nir_vec4(&b, x, y, z, nir_imm_int(&b, 0));
      nir_def *val = agx_test_bindless_image_load(
         &b, 4, 32, handle_rd, coord, nir_imm_intN_t(&b, i & 3, 16),
         nir_imm_intN_t(&b, 0, 16), GLSL_SAMPLER_DIM_MS, PIPE_FORMAT_R32_SINT,
         ACCESS_VOLATILE, nir_type_int32);
      nir_intrinsic_set_image_array(nir_def_as_intrinsic(val), true);
      nir_store_agx(&b, val, out, nir_iadd_imm(&b, vid, i * 4),
                    .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_barrier(&b, .execution_scope = SCOPE_NONE,
                  .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      acc_if = nir_iadd(&b, acc_if, val);
   }
   nir_pop_if(&b, NULL);
   acc = nir_if_phi(&b, acc_if, acc_before);

   for (unsigned i = 0; i < 13; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->dest_type = nir_type_int32;
      tex->coord_components = 3;
      tex->texture_index = 1;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, saved_coords[i]);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_ixor(&b, acc, &tex->def);
   }

   nir_store_agx(&b, acc, out, nir_imm_int(&b, 0), .base = 0,
                 .format = PIPE_FORMAT_R32_UINT);
   agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17G);

   for (bool has_scratch : {true, false}) {
      nir_shader *clone = nir_shader_clone(NULL, b.shader);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17G;
      key.no_preamble = true;
      key.reserved_preamble = 24;
      key.has_scratch = has_scratch;
      key.max_scratch_B = has_scratch ? 16384 : 0;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(clone, &key, &part))
         << "has_scratch=" << has_scratch << ": " << agx_last_compile_refusal();
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.scratch_size, 0u) << "has_scratch=" << has_scratch;
      EXPECT_EQ(part.info.stats.spills + part.info.stats.fills, 0u)
         << "has_scratch=" << has_scratch;

      free(part.binary);
      ralloc_free(clone);
   }
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BFragmentNonCliffUnhoistRecoversOccupancy)
{
   /* A non-spilling AGX3B fragment shader with many chained vec4 global loads
    * whose hoisted schedule lands below the 832-thread occupancy tier
    * (nr_gprs > 128, including non-cliff tier interiors where
    * agx3b_in_register_cliff_band() is false) should trigger the unhoisted
    * occupancy-recovery check and recover full occupancy cleanly. */
   EXPECT_FALSE(agx3b_in_register_cliff_band(180));

   agx_shader_info info = {};
   compile_agx3b_chained_loads(MESA_SHADER_FRAGMENT, 24, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
             agx_occupancy_for_register_count(128).max_threads);
}

TEST_F(HoistLoads, FogKeepsTextureLoadsInReductionOrder)
{
   static const uint8_t module[32] = {
      0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
      0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
      0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
      0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
   };
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      const bool fog = mode & 1;
      agx_shader_key key = {};
      key.dev.encoding =
         mode & 2 ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      nir_builder n = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog");
      n.shader->info.internal = false;
      if (fog)
         memcpy(n.shader->info.source_blake3, module, sizeof(module));
      b->shader->nir = n.shader;

      agx_index coords = agx_uniform(0, AGX_SIZE_64);
      auto tap = [&]() {
         agx_instr *I = agx_texture_sample_to(
            b, agx_temp(b->shader, AGX_SIZE_32), coords, agx_zero(), agx_zero(),
            agx_zero(), agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD,
            0x1, false, false, false, AGX_GATHER_NONE, false);
         I->op = AGX_OPCODE_TEXTURE_LOAD;
         return I;
      };
      agx_instr *first = tap();
      agx_index alu = agx_fadd(b, first->dest[0], first->dest[0]);
      agx_instr *second = tap();
      agx_unit_test(b, agx_fadd(b, alu, second->dest[0]));
      ASSERT_TRUE(agx_hoist_loads(b->shader));
      EXPECT_EQ(first->link.next, &second->link);
      ralloc_free(n.shader);
   }
}


static void
compile_agx3c_split_remat_gfx(mesa_shader_stage stage, unsigned live_vecs,
                              agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3C gfx split_remat test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *cond_val = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   nir_def *row_base =
      nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, live_vecs * 16)));
   std::vector<nir_def *> vals;
   vals.reserve(live_vecs);
   for (unsigned i = 0; i < live_vecs; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      vals.push_back(v);
   }

   nir_variable *res_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
   nir_store_var(&b, res_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_def *branch_cond = nir_ine_imm(&b, nir_iand(&b, idx, cond_val), 0);
   nir_push_if(&b, branch_cond);
   {
      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < live_vecs; ++i) {
         nir_def *s = nir_fmul(&b, vals[i], nir_imm_float(&b, 1.0f + 0.03f * i));
         acc = nir_fadd(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *acc = nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
      for (unsigned i = live_vecs; i > 0; --i) {
         nir_def *s =
            nir_fsub(&b, vals[i - 1], nir_imm_float(&b, 0.02f * (i - 1)));
         acc = nir_fmax(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_def *final_res = nir_load_var(&b, res_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_m5(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3CGfxSplitRematAndSpillRematFragmentAndVertex)
{
   /* Verify AGX3C (M5) fragment and vertex shaders exercise the unified AGX3
    * cliff split_remat, spill remat, and static fill scheduling paths cleanly
    * across low-pressure, cliff-band, and high-pressure spilling regimes. */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      agx_shader_info low = {};
      compile_agx3c_split_remat_gfx(stage, 4, &low);
      EXPECT_EQ(low.stats.spills, 0u) << "stage=" << stage;
      EXPECT_EQ(low.stats.fills, 0u) << "stage=" << stage;
      EXPECT_EQ(agx_occupancy_for_register_count(low.nr_gprs).max_threads,
                1024u)
         << "stage=" << stage;

      bool saw_cliff_or_above_104 = false;
      bool saw_spill = false;
      for (unsigned n : {16u, 20u, 26u, 36u}) {
         agx_shader_info info = {};
         compile_agx3c_split_remat_gfx(stage, n, &info);
         EXPECT_GT(info.stats.instrs, 0u) << "stage=" << stage << " n=" << n;
         EXPECT_LE(info.nr_gprs, AGX3C_NUM_REGS)
            << "stage=" << stage << " n=" << n;
         if (agx3b_should_try_gfx_split_remat(&info) || info.nr_gprs > 104u)
            saw_cliff_or_above_104 = true;
         if (info.stats.spills > 0u || info.stats.fills > 0u)
            saw_spill = true;
      }
      EXPECT_TRUE(saw_cliff_or_above_104) << "stage=" << stage;
      EXPECT_TRUE(saw_spill) << "stage=" << stage;
   }
}
/* On G18G (AGX3D) non-spilling compute shaders below max occupancy,
 * per-block RA-demand-capped load hoisting (agx3b_ra_hoist_trials) caps the
 * peak block at the occupancy tier while preserving load hoisting in non-peak
 * blocks, instead of falling back directly to shader-wide unhoist. */
TEST_F(HoistLoads, G18gComputePerBlockRaCapHoistPreservesNonPeakHoisting)
{
   /* Unit check of agx_hoist_loads() with m5_hoist_ra_cap on G18G compute. */
   {
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      key.optional_spills = true;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = 8;

      agx_block *peak_blk = agx_start_block(b->shader);
      agx_block *nonpeak_blk = agx_test_block(b->shader);
      agx_block_add_successor(peak_blk, nonpeak_blk);

      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index x4 = agx_mov_imm(b, 32, 5);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index s3 = agx_fadd(b, s2, x4);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s3);
      agx_unit_test(b, v0);

      agx_builder nb =
         agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
      agx_index y0 = agx_mov_imm(&nb, 32, 7);
      agx_index v1 = load(&nb, agx_immediate(4), false);
      agx_unit_test(&nb, y0);
      agx_unit_test(&nb, v1);

      EXPECT_TRUE(agx_hoist_loads(b->shader));

      unsigned peak_pos = ~0u, nonpeak_pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            peak_pos = idx;
         idx++;
      }
      idx = 0;
      agx_foreach_instr_in_block(nonpeak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nonpeak_pos = idx;
         idx++;
      }

      EXPECT_GT(peak_pos, 0u);
      EXPECT_EQ(nonpeak_pos, 0u);
      agx_validate(b->shader, "g18g compute per-block hoist ra cap");
   }

   /* End-to-end G18G compute compile: a shader with a high-pressure peak block
    * followed by a low-pressure non-peak block lifts occupancy via
    * agx3b_ra_hoist_trials (optional_spills=true) without spilling, instead of
    * unhoisting the entire shader (optional_spills=false). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g18g_compute_ra_hoist_trials");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *row = nir_iadd(&b, in_base, nir_u2u64(&b, nir_imul_imm(&b, gid, 512)));

   /* Peak block: 11 vec4 global loads kept live across a short ALU chain, plus
    * a late vec4 load whose uncapped hoist pushes demand past the 104-half
    * (1024-thread) tier. */
   constexpr unsigned N = 11;
   nir_def *vals[N];
   for (unsigned i = 0; i < N; ++i) {
      vals[i] = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, row, i * 16));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vals[i]), 16, 0);
   }
   nir_def *peak_acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < N; ++i) {
      nir_def *m = nir_fmul(&b, vals[i], nir_imm_float(&b, 1.0f + 0.05f * i));
      peak_acc = nir_fadd(&b, peak_acc, m);
   }
   nir_def *late = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, row, N * 16));
   nir_intrinsic_set_align(nir_def_as_intrinsic(late), 16, 0);
   peak_acc = nir_fadd(&b, peak_acc, late);

   /* Low-pressure non-peak block behind a dynamic branch: independent ALU
    * followed by a global load that benefits from hoisting. */
   nir_def *out_val = peak_acc;
   nir_push_if(&b, nir_ine_imm(&b, gid, 0x7fffffff));
   nir_def *alu = peak_acc;
   for (unsigned i = 0; i < 6; ++i)
      alu = nir_ffma(&b, alu, nir_imm_float(&b, 1.01f), nir_imm_float(&b, 0.1f * i));
   nir_def *tail =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, row, (N + 1) * 16));
   nir_intrinsic_set_align(nir_def_as_intrinsic(tail), 16, 0);
   nir_def *if_val = nir_fadd(&b, alu, tail);
   nir_pop_if(&b, NULL);
   out_val = nir_if_phi(&b, if_val, peak_acc);

   nir_intrinsic_instr *st = nir_store_global(
      &b, out_val,
      nir_iadd(&b, out_base, nir_u2u64(&b, nir_imul_imm(&b, gid, 16))));
   nir_intrinsic_set_align(st, 16, 0);

   agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G18G);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;
   key.optional_spills = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);
   EXPECT_EQ(part.info.stats.spills + part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 104u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx2HoistsExplicitLodTexAndCapsRaAndInFlight)
{
   /* 1. Explicit-LOD TEXTURE_SAMPLE hoists above ALU on AGX2 (G13G), while
    *    AUTO_LOD stays in place. */
   CASE(
      {
         b->shader->key = &agx2_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &agx2_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   NEGCASE({
      b->shader->key = &agx2_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index y = agx_fadd(b, x, x);
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_AUTO_LOD);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
   });

   /* 2. RA-demand-capped hoisting on AGX2 caps the peak block while hoisting
    *    the non-peak block. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &agx2_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->m5_hoist_ra_cap = 8;

      agx_block *peak_blk = agx_start_block(b->shader);
      agx_block *nonpeak_blk = agx_test_block(b->shader);
      agx_block_add_successor(peak_blk, nonpeak_blk);

      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index x4 = agx_mov_imm(b, 32, 5);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index s3 = agx_fadd(b, s2, x4);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s3);
      agx_unit_test(b, v0);

      agx_builder nb =
         agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
      agx_index y0 = agx_mov_imm(&nb, 32, 7);
      agx_index v1 = load(&nb, agx_immediate(4), false);
      agx_unit_test(&nb, y0);
      agx_unit_test(&nb, v1);

      EXPECT_TRUE(agx_hoist_loads(b->shader));

      unsigned peak_pos = ~0u, nonpeak_pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            peak_pos = idx;
         idx++;
      }
      idx = 0;
      agx_foreach_instr_in_block(nonpeak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nonpeak_pos = idx;
         idx++;
      }
      EXPECT_GT(peak_pos, 0u);
      EXPECT_EQ(nonpeak_pos, 0u);
      agx_validate(b->shader, "agx2 per-block hoist ra cap");
   }

   /* 3. With AGX_HOIST_RA_CAP_TIER_SAFE on AGX2, hoisting 12 independent loads
    *    bounds simultaneous in-flight async ops to <= 8 (AGX_MAX_PENDING). */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &agx2_key;
      b->shader->stage = MESA_SHADER_VERTEX;
      b->shader->m5_hoist_ra_cap = AGX_HOIST_RA_CAP_TIER_SAFE;

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 12; ++i) {
         agx_index v = load(b, agx_immediate(i * 4), false);
         acc = agx_fadd(b, acc, v);
      }
      agx_unit_test(b, acc);

      EXPECT_TRUE(agx_hoist_loads(b->shader));
      unsigned loads_before_first_fadd = 0;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_first_fadd++;
      }
      EXPECT_GT(loads_before_first_fadd, 1u);
      EXPECT_LE(loads_before_first_fadd, 8u);
      agx_validate(b->shader, "agx2 hoist async in-flight cap");
   }

   /* 4. End-to-end AGX2 (G13G) VS and FS compile of 20 chained vec4 loads
    *    preserves full 1024-thread occupancy and zero spills/scratch. */
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      SCOPED_TRACE(stage);
      agx_shader_info info = {};
      compile_agx3_chained_loads(AGX_CHIP_G13G, stage, 20, &info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(info.scratch_size, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
   }
}

TEST_F(HoistLoads, SubpeakOnlyRaCapSkipsPeakBlockAndHoistsSubpeakBlock)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(agx_chip_name(c.chip));
      agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.chip = c.chip;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->m5_hoist_ra_cap = 10u | AGX_HOIST_RA_CAP_SUBPEAK_ONLY;

      agx_block *peak_blk = agx_start_block(b->shader);
      agx_block *nonpeak_blk = agx_test_block(b->shader);
      agx_block_add_successor(peak_blk, nonpeak_blk);

      /* Peak block: 5 live 32-bit values + fadd chain = 12 halves > cap 10. */
      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index x4 = agx_mov_imm(b, 32, 5);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index s3 = agx_fadd(b, s2, x4);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s3);
      agx_unit_test(b, v0);

      unsigned orig_peak_pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            orig_peak_pos = idx;
         idx++;
      }

      /* Sub-peak block: <= 6 halves <= cap 10. */
      agx_builder nb =
         agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
      agx_index y0 = agx_mov_imm(&nb, 32, 10);
      agx_index y1 = agx_mov_imm(&nb, 32, 20);
      agx_index t0 = agx_fadd(&nb, y0, y1);
      agx_index t1 = agx_fadd(&nb, t0, y0);
      agx_index t2 = agx_fadd(&nb, t1, y1);
      agx_index v1 = load(&nb, agx_immediate(4), false);
      agx_unit_test(&nb, t2);
      agx_unit_test(&nb, v1);

      EXPECT_TRUE(agx_hoist_loads(b->shader));

      unsigned peak_pos = ~0u;
      idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            peak_pos = idx;
         idx++;
      }
      unsigned nonpeak_pos = ~0u;
      idx = 0;
      agx_foreach_instr_in_block(nonpeak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nonpeak_pos = idx;
         idx++;
      }
      /* Peak block is skipped completely; sub-peak block hoists to pos 0. */
      EXPECT_EQ(peak_pos, orig_peak_pos);
      EXPECT_EQ(nonpeak_pos, 0u);
      agx_validate(b->shader, "subpeak-only hoist ra cap");
   }
}

/* On AGX3C, pure-memory looping compute kernels (zero texture operations, no
 * ray traversal) whose ILP-scheduled baseline lands in the register cliff band
 * (<= 192h or 193..252h) must NOT run agx3_compute_cliff_pf's PRESSURE_FIRST
 * retry, which skips agx_ilp_schedule and serializes inner-loop device_load
 * batches to chase an extra occupancy tier. */
TEST_F(HoistLoads, Agx3cPureMemoryComputeLoopSkipsCliffPressureFirst)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "agx3c_pure_mem_compute_loop_skip_cliff_pf");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 512;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *row_base =
      nir_iadd(&b, in_base, nir_u2u64(&b, nir_imul_imm(&b, gid, 4096)));

   constexpr unsigned A = 17;
   nir_variable *acc_vars[A];
   for (unsigned a = 0; a < A; ++a) {
      acc_vars[a] = nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
      nir_store_var(&b, acc_vars[a],
                    nir_imm_vec4(&b, (float)a, 0.0f, 0.0f, 0.0f), 0xf);
   }

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge(&b, i, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *step_base =
         nir_iadd(&b, row_base, nir_u2u64(&b, nir_imul_imm(&b, i, 256)));
      /* Batch 6 independent loads upfront in program order (matching tiled
       * GEMM / Q8_0 kernels) so baseline keeps all 6 overlapped inside the
       * loop (loop_mem_overlaps > 0) at ~208h (512 threads, inside the AGX3C
       * cliff band), while agx3_compute_cliff_pf's PRESSURE_FIRST would
       * serialize them down into <= 160h/184h. */
      nir_def *vals[6];
      for (unsigned k = 0; k < 6; ++k) {
         nir_def *addr = nir_iadd_imm(&b, step_base, (uint64_t)(k + 1) * 16);
         nir_def *ld = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 16, 0);
         nir_intrinsic_set_access(nir_def_as_intrinsic(ld),
                                  ACCESS_NON_WRITEABLE);
         vals[k] = nir_fmax(&b, ld, nir_imm_float(&b, 0.0f));
      }
      for (unsigned k = 0; k < 6; ++k) {
         for (unsigned j = 0; j < 3; ++j) {
            unsigned a = k * 3 + j;
            if (a >= A)
               break;
            nir_def *cur = nir_load_var(&b, acc_vars[a]);
            /* Enough FMA work per group (> AGX_HOIST_WINDOW=64 across all
             * groups) so PRESSURE_FIRST separates each load beyond the
             * load-hoist window and collapses loop_mem_overlaps. */
            for (unsigned r = 0; r < 4; ++r) {
               nir_def *scale =
                  nir_imm_float(&b, 1.0f + 0.0625f * (float)(j * 4 + r + 1));
               cur = nir_ffma(&b, vals[k], scale, cur);
            }
            nir_store_var(&b, acc_vars[a], cur, 0xf);
         }
      }
      nir_store_shared(&b, nir_channel(&b, nir_load_var(&b, acc_vars[0]), 0),
                       nir_imul_imm(&b, lid, 4));
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *out_row = nir_imul_imm(&b, gid, A * 16);
   for (unsigned a = 0; a < A; ++a) {
      nir_def *dst =
         nir_iadd(&b, out_base, nir_u2u64(&b, nir_iadd_imm(&b, out_row, a * 16)));
      nir_intrinsic_instr *store =
         nir_store_global(&b, nir_load_var(&b, acc_vars[a]), dst);
      nir_intrinsic_set_align(store, 16, 0);
   }

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17C);
   key.no_preamble = true;
   key.reserved_preamble = 12;
   key.has_scratch = true;
   key.optional_spills = true;

   agx_shader_part opt = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &opt))
      << agx_last_compile_refusal();
   ASSERT_NE(opt.binary, nullptr);

   EXPECT_EQ(opt.info.stats.spills + opt.info.stats.fills, 0u);
   EXPECT_EQ(opt.info.stats.texture_operations, 0u);
   EXPECT_FALSE(opt.info.uses_ray_traversal);
   EXPECT_GT(opt.info.stats.loops, 0u);
   /* Confirm the baseline actually sits in the AGX3C cliff band (so the test
    * cannot pass vacuously) and keeps its inner-loop load batching intact. */
   EXPECT_TRUE(agx3_should_try_cliff_rescue(key.dev.encoding, &opt.info))
      << "nr_gprs=" << opt.info.nr_gprs;
   EXPECT_GE(opt.info.loop_mem_overlaps, 4u);

   free(opt.binary);
   ralloc_free(b.shader);
}

/* On AGX3 vertex shaders, paged-VBO address chains lowered through
 * read_first_invocation can span > 8 pure address-producing instructions
 * (up to AGX_HOIST_MAX_CHAIN = 20). Vertex shaders hoist such chains above
 * unrelated ALU so outer page-table loads overlap, while fragment shaders
 * keep the tighter 8-instruction chain limit. */
TEST_F(HoistLoads, Agx3VertexHoistsLongReadFirstInvocationChain)
{
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      SCOPED_TRACE(stage);
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      b->shader->stage = stage;

      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_index y = agx_fadd(b, x, x);
      agx_index z = agx_fmul(b, y, x);

      /* 12-op pure address-producer chain (> 8, <= 20) feeding a device_load. */
      agx_index cur = agx_mov_imm(b, AGX_SIZE_32, 16);
      for (unsigned i = 0; i < 11; ++i)
         cur = agx_iadd(b, cur, agx_immediate(i + 1), 0);
      agx_index v = load(b, cur, false);
      agx_unit_test(b, v);
      agx_unit_test(b, z);

      bool moved = agx_hoist_loads(b->shader);
      agx_validate(b->shader, "agx3 long vertex addr chain");

      unsigned pos = 0, pos_load = ~0u, pos_fadd = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            pos_load = pos;
         else if (I->op == AGX_OPCODE_FADD)
            pos_fadd = pos;
         pos++;
      }
      if (stage == MESA_SHADER_VERTEX) {
         EXPECT_TRUE(moved);
         EXPECT_LT(pos_load, pos_fadd);
      } else {
         EXPECT_FALSE(moved);
         EXPECT_GT(pos_load, pos_fadd);
      }
   }
}

/* When agx_hoist_loads runs on an AGX3 vertex shader, an independent outer
 * depth-0 load may hoist above earlier unrelated ALU/loads, but a dependent
 * depth-1 load whose address comes from an in-block load must not cross
 * earlier independent depth-0 loads and serialize them behind a pointer-chase
 * stall. */
TEST_F(HoistLoads, Agx3VertexHoistDoesNotCrossDepth0WithDependentLoad)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &m5_key;
   b->shader->stage = MESA_SHADER_VERTEX;

   agx_index off0 = agx_mov_imm(b, AGX_SIZE_32, 0);
   agx_index indep = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld_indep = agx_device_load_to(
      b, indep, agx_uniform(0, AGX_SIZE_64), off0, AGX_FORMAT_I32, 1, 0, false);

   agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
   agx_index y = agx_fadd(b, x, x);

   agx_index off1 = agx_mov_imm(b, AGX_SIZE_32, 4);
   agx_index ptr = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *ld_ptr = agx_device_load_to(
      b, ptr, agx_uniform(4, AGX_SIZE_64), off1, AGX_FORMAT_I32, 0x3, 0, false);

   agx_index val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld_dep = agx_device_load_to(
      b, val, ptr, off0, AGX_FORMAT_I32, 1, 0, false);

   agx_unit_test(b, agx_fadd(b, agx_fadd(b, indep, val), y));

   agx_hoist_loads(b->shader);
   agx_validate(b->shader, "agx3 vertex dependent load hoist order");

   unsigned pos = 0, pos_indep = ~0u, pos_ptr = ~0u, pos_dep = ~0u;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I == ld_indep)
         pos_indep = pos;
      else if (I == ld_ptr)
         pos_ptr = pos;
      else if (I == ld_dep)
         pos_dep = pos;
      pos++;
   }

   /* Both depth-0 loads (ld_ptr and ld_indep) issue ahead of depth-1 ld_dep. */
   EXPECT_LT(pos_ptr, pos_dep);
   EXPECT_LT(pos_indep, pos_dep);
}

/* On AGX3 compute and fragment shaders, agx_hoist_loads preserves FIFO issue
 * order across TEXTURE_SAMPLE, TEXTURE_LOAD, and IMAGE_LOAD so each tap still
 * hoists above intervening ALU without reversing the stream into LIFO. */
TEST_F(HoistLoads, Agx3PreservesFifoTextureOrderAcrossOpsAndStages)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      mesa_shader_stage stage;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, MESA_SHADER_FRAGMENT},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_FRAGMENT},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.stage);
      agx_shader_key key = {};
      key.dev.encoding = tc.enc;
      key.dev.chip = tc.chip;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = tc.stage;

      agx_index coords = agx_uniform(0, AGX_SIZE_32);
      coords.channels_m1 = 1;
      agx_index x = agx_mov_imm(b, 32, 0x3f800000);

      agx_instr *t0 = agx_texture_sample_to(
         b, agx_temp(b->shader, AGX_SIZE_32), coords, agx_zero(), agx_zero(),
         agx_zero(), agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0x1, false, false, false, AGX_GATHER_NONE, false);
      agx_instr *a0 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x, x);
      agx_instr *t1 = agx_texture_load_to(
         b, agx_temp(b->shader, AGX_SIZE_32), coords, agx_zero(), agx_zero(),
         agx_zero(), agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0x1, false, false);
      agx_instr *a1 =
         agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), a0->dest[0], x);
      agx_instr *t2 = agx_image_load_to(
         b, agx_temp(b->shader, AGX_SIZE_32), coords, agx_zero(), agx_zero(),
         agx_zero(), agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0x1, false, false, false);

      agx_unit_test(b, a1->dest[0]);
      agx_unit_test(b, t0->dest[0]);
      agx_unit_test(b, t1->dest[0]);
      agx_unit_test(b, t2->dest[0]);

      EXPECT_TRUE(agx_hoist_loads(b->shader));
      agx_validate(b->shader, "agx3 fifo texture hoist");

      unsigned pos = 0, p_t0 = ~0u, p_t1 = ~0u, p_t2 = ~0u, p_a0 = ~0u,
               p_a1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == t0)
            p_t0 = pos;
         else if (I == t1)
            p_t1 = pos;
         else if (I == t2)
            p_t2 = pos;
         else if (I == a0)
            p_a0 = pos;
         else if (I == a1)
            p_a1 = pos;
         pos++;
      }
      EXPECT_LT(p_t0, p_t1);
      EXPECT_LT(p_t1, p_t2);
      EXPECT_LT(p_t2, p_a0);
      EXPECT_LT(p_a0, p_a1);
   }
}

/* Shared-coord/grad 2D_ARRAY LOD_GRAD samples separated by intervening wide
 * vector device_loads and ALU consumers batch sequentially immediately after
 * the anchor sample (keeping each sibling's narrow descriptor slice right
 * before that sibling so descriptor live ranges never stack across A). When a
 * block is already at prog_ra_peak, grouping must never raise peak demand. */
TEST_F(HoistLoads, Agx3SharedGradSamplesGroupSequentiallyAndRespectPeakCap)
{
   auto collect_elems = [](agx_builder *b, agx_index *elems, unsigned comps) {
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, comps);
      agx_instr *col = agx_collect_to(b, vec, comps);
      for (unsigned i = 0; i < comps; i++)
         col->src[i] = elems[i];
      return vec;
   };

   auto preload_range = [](agx_builder *b, agx_index *out, unsigned reg,
                           unsigned comps) {
      for (unsigned i = 0; i < comps; i++) {
         out[i] = agx_temp(b->shader, AGX_SIZE_32);
         agx_preload_to(b, out[i], agx_register(reg + i * 2, AGX_SIZE_32));
      }
   };

   auto reduce_vec = [](agx_builder *b, agx_index vec, unsigned comps) {
      if (comps == 1)
         return vec;
      agx_instr *sp = agx_split(b, comps, vec);
      for (unsigned i = 0; i < comps; i++)
         sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index acc = sp->dest[0];
      for (unsigned i = 1; i < comps; i++)
         acc = agx_fadd(b, acc, sp->dest[i]);
      return acc;
   };

   auto emit_grad_sample = [](agx_builder *b, agx_index coords, agx_index grad,
                              agx_index desc, unsigned mask) {
      unsigned comps = util_bitcount(mask);
      agx_index dest = comps == 1 ? agx_temp(b->shader, AGX_SIZE_32)
                                  : agx_vec_temp(b->shader, AGX_SIZE_32, comps);
      return agx_texture_sample_to(
         b, dest, coords, grad, agx_immediate(0), desc,
         agx_uniform(22, AGX_SIZE_64), agx_null(), AGX_DIM_2D_ARRAY,
         AGX_LOD_MODE_LOD_GRAD, mask, false, false, false, AGX_GATHER_NONE,
         false);
   };

   /* Sub-peak block: all 3 shared-grad samples (k=2) batch ahead of both wide
    * xyzw device_loads while preserving sequential slice-before-sample order,
    * killing coords+grad early so the wide loads stay below the tight cap. */
   {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      b->shader->key = &agx3b_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->m5_hoist_ra_cap = 32u | AGX_HOIST_RA_CAP_NARROW_FIRST;

      agx_index c_el[3], g_el[4];
      preload_range(b, c_el, 0, 3);
      preload_range(b, g_el, 6, 4);
      agx_index coords = collect_elems(b, c_el, 3);
      agx_index grad = collect_elems(b, g_el, 4);

      agx_index d0_lo = load(b, agx_mov_imm(b, 32, 100), false);
      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_iadd_to(b, d0, d0_lo, agx_immediate(0), 0);
      agx_instr *s0 = emit_grad_sample(b, coords, grad, d0, 0x1);

      agx_index w0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *ld_w0 = agx_device_load_to(
         b, w0, agx_uniform(56, AGX_SIZE_64), agx_mov_imm(b, 32, 32),
         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index u0 = agx_fadd(b, s0->dest[0], reduce_vec(b, w0, 4));

      agx_index d1_lo = load(b, agx_mov_imm(b, 32, 104), false);
      agx_index d1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *c1 = agx_iadd_to(b, d1, d1_lo, agx_immediate(0), 0);
      agx_instr *s1 = emit_grad_sample(b, coords, grad, d1, 0x1);

      agx_index w1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *ld_w1 = agx_device_load_to(
         b, w1, agx_uniform(56, AGX_SIZE_64), agx_mov_imm(b, 32, 16),
         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index u1 = agx_fadd(b, agx_fadd(b, u0, s1->dest[0]),
                              reduce_vec(b, w1, 4));

      agx_index d2_lo = load(b, agx_mov_imm(b, 32, 108), false);
      agx_index d2 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *c2 = agx_iadd_to(b, d2, d2_lo, agx_immediate(0), 0);
      agx_instr *s2 = emit_grad_sample(b, coords, grad, d2, 0x7);
      agx_index out = agx_fadd(b, u1, reduce_vec(b, s2->dest[0], 3));
      agx_unit_test(b, out);

      agx_validate(b->shader, "before agx3 shared grad sequential group");
      EXPECT_TRUE(agx_hoist_loads(b->shader));
      agx_validate(b->shader, "agx3 shared grad sequential group");

      unsigned pos = 0, p_s0 = ~0u, p_c1 = ~0u, p_s1 = ~0u, p_c2 = ~0u,
               p_s2 = ~0u, p_w0 = ~0u, p_w1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == s0) p_s0 = pos;
         else if (I == c1) p_c1 = pos;
         else if (I == s1) p_s1 = pos;
         else if (I == c2) p_c2 = pos;
         else if (I == s2) p_s2 = pos;
         else if (I == ld_w0) p_w0 = pos;
         else if (I == ld_w1) p_w1 = pos;
         pos++;
      }
      /* Sequential slice order: s0 < c1 < s1 < c2 < s2, all ahead of ld_w0/w1. */
      EXPECT_LT(p_s0, p_c1);
      EXPECT_LT(p_c1, p_s1);
      EXPECT_LT(p_s1, p_c2);
      EXPECT_LT(p_c2, p_s2);
      EXPECT_LT(p_s2, p_w0);
      EXPECT_LT(p_s2, p_w1);
      ralloc_free(local);
   }

   /* Adjacent sibling + multi-group regression test: an immediately adjacent
    * shared-grad sibling (A->link.next == &S->link) must not corrupt the
    * instruction list, and a second independent shared-grad group later in
    * the same block must still batch cleanly using refreshed positions. */
   {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      b->shader->key = &agx3b_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->m5_hoist_ra_cap = 48u | AGX_HOIST_RA_CAP_NARROW_FIRST;

      agx_index cA_el[3], gA_el[4], cB_el[3], gB_el[4];
      preload_range(b, cA_el, 0, 3);
      preload_range(b, gA_el, 6, 4);
      preload_range(b, cB_el, 14, 3);
      preload_range(b, gB_el, 20, 4);
      agx_index cA = collect_elems(b, cA_el, 3);
      agx_index gA = collect_elems(b, gA_el, 4);
      agx_index cB = collect_elems(b, cB_el, 3);
      agx_index gB = collect_elems(b, gB_el, 4);

      /* Group A: two immediately adjacent siblings followed by a third after ALU. */
      agx_instr *a0 = emit_grad_sample(b, cA, gA, agx_uniform(0, AGX_SIZE_32), 0x1);
      agx_instr *a1 = emit_grad_sample(b, cA, gA, agx_uniform(2, AGX_SIZE_32), 0x1);
      agx_index a_alu_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *a_alu = agx_fadd_to(b, a_alu_dst, a0->dest[0], a1->dest[0]);
      agx_instr *a2 = emit_grad_sample(b, cA, gA, agx_uniform(4, AGX_SIZE_32), 0x1);
      agx_index a_out = agx_fadd(b, a_alu_dst, a2->dest[0]);

      /* Group B: two siblings separated by ALU + wide load. */
      agx_instr *b0 = emit_grad_sample(b, cB, gB, agx_uniform(6, AGX_SIZE_32), 0x1);
      agx_index bw = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(
         b, bw, agx_uniform(56, AGX_SIZE_64), agx_mov_imm(b, 32, 48),
         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index b_alu_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *b_alu = agx_fadd_to(b, b_alu_dst, b0->dest[0],
                                     reduce_vec(b, bw, 4));
      agx_instr *b1 = emit_grad_sample(b, cB, gB, agx_uniform(8, AGX_SIZE_32), 0x1);
      agx_index out = agx_fadd(b, a_out, agx_fadd(b, b_alu_dst, b1->dest[0]));
      agx_unit_test(b, out);

      agx_validate(b->shader, "before agx3 shared grad adjacent and multi-group");
      EXPECT_TRUE(agx_hoist_loads(b->shader));
      agx_validate(b->shader, "agx3 shared grad adjacent and multi-group");

      unsigned pos = 0, p_a0 = ~0u, p_a1 = ~0u, p_a2 = ~0u, p_a_alu = ~0u,
               p_b0 = ~0u, p_b1 = ~0u, p_b_alu = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == a0) p_a0 = pos;
         else if (I == a1) p_a1 = pos;
         else if (I == a2) p_a2 = pos;
         else if (I == a_alu) p_a_alu = pos;
         else if (I == b0) p_b0 = pos;
         else if (I == b1) p_b1 = pos;
         else if (I == b_alu) p_b_alu = pos;
         pos++;
      }
      EXPECT_LT(p_a0, p_a_alu);
      EXPECT_LT(p_a1, p_a_alu);
      EXPECT_LT(p_a2, p_a_alu);
      EXPECT_LT(p_b0, p_b_alu);
      EXPECT_LT(p_b1, p_b_alu);
      ralloc_free(local);
   }

   /* Peak-block cap regression test: when a block's demand already equals
    * prog_ra_peak (> ra_cap), a sibling whose hoisting would push demand above
    * prog_ra_peak must stay ungrouped so peak register pressure never grows. */
   {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      b->shader->key = &agx3b_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      /* Tight ra_cap below the post-collect live plateau (coords=8h, grad=8h,
       * k[0..7]=16h, s0=2h -> 34h > collect peak 24h), so orig_demand ==
       * prog_ra_peak > ra_cap and group_cap == prog_ra_peak. */
      b->shader->m5_hoist_ra_cap = 20u | AGX_HOIST_RA_CAP_NARROW_FIRST;

      agx_index c_el[3], g_el[4];
      preload_range(b, c_el, 0, 3);
      preload_range(b, g_el, 6, 4);
      agx_index coords = collect_elems(b, c_el, 3);
      agx_index grad = collect_elems(b, g_el, 4);

      /* Live values created after collect so the peak sits at s0, not collect. */
      agx_index k[8];
      for (unsigned i = 0; i < 8; i++)
         k[i] = agx_mov_imm(b, 32, 0x3f800000 + i);

      agx_instr *s0 = emit_grad_sample(b, coords, grad,
                                       agx_uniform(0, AGX_SIZE_32), 0x1);
      agx_index u0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *u0_inst = agx_fadd_to(b, u0, s0->dest[0], k[0]);

      /* s0 (2h) dies at u0_inst while u0 (2h) stays live, and k[0] dies at
       * u0_inst; placing s1 (2h) after u0_inst keeps demand == prog_ra_peak,
       * whereas hoisting s1 before u0_inst stacks s0+s1+k[0] (+2h > peak). */
      agx_instr *s1 = emit_grad_sample(b, coords, grad,
                                       agx_uniform(2, AGX_SIZE_32), 0x1);
      agx_index out = agx_fadd(b, u0, s1->dest[0]);
      for (unsigned i = 1; i < 8; i++)
         out = agx_fadd(b, out, k[i]);
      /* Keep coords and grad live past s1 so moving s1 cannot shrink them. */
      agx_instr *s2 = emit_grad_sample(b, coords, grad,
                                       agx_uniform(4, AGX_SIZE_32), 0x1);
      s2->coherent = true;
      out = agx_fadd(b, out, s2->dest[0]);
      agx_unit_test(b, out);

      agx_validate(b->shader, "before agx3 shared grad peak cap");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "agx3 shared grad peak cap");

      unsigned pos = 0, p_u0 = ~0u, p_s1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == u0_inst) p_u0 = pos;
         else if (I == s1) p_s1 = pos;
         pos++;
      }
      /* s1 must NOT hoist past u0_inst since doing so would exceed prog_ra_peak. */
      EXPECT_GT(p_s1, p_u0);
      ralloc_free(local);
   }
}

/* AGX_HOIST_RA_CAP_NARROW_FIRST hoists narrow (<= 4-half) loads ahead of wide
 * (> 4-half) vector loads within ra_cap on sub-peak blocks, and leaves wide
 * loads unhoisted when hoisting them would exceed ra_cap. */
TEST_F(HoistLoads, Agx3NarrowFirstHoistsNarrowBeforeWideWithinCap)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &agx3b_key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   /* Tight cap (32h): orig_demand is 30h at split(wide) (12h live + 2h alu_y +
    * 8h wide + 8h split dests). At alu_inst, 12h live + 10h local ALU temps +
    * 2h alu_y = 24h: Pass 0 hoists narrow (+2h -> 26h at alu_inst, 32h at
    * split(wide) <= 32h), while Pass 1 refuses to hoist wide (+8h -> 34h > 32h
    * at alu_inst). */
   b->shader->m5_hoist_ra_cap = 32u | AGX_HOIST_RA_CAP_NARROW_FIRST;

   agx_index live[6];
   for (unsigned i = 0; i < 6; i++) {
      live[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_preload_to(b, live[i], agx_register(i * 2, AGX_SIZE_32));
   }

   agx_index alu_x = agx_mov_imm(b, 32, 0x3f800000);
   agx_index a0 = agx_fadd(b, alu_x, live[0]);
   agx_index a1 = agx_fadd(b, alu_x, live[1]);
   agx_index a2 = agx_fadd(b, alu_x, live[2]);
   agx_index a3 = agx_fadd(b, alu_x, live[3]);
   agx_index a4 = agx_fadd(b, alu_x, live[4]);
   agx_index a5 = agx_fadd(b, alu_x, live[5]);
   agx_index alu_y = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *alu_inst = agx_fadd_to(b, alu_y, a0, a1);
   alu_y = agx_fadd(b, alu_y, a2);
   alu_y = agx_fadd(b, alu_y, a3);
   alu_y = agx_fadd(b, alu_y, a4);
   alu_y = agx_fadd(b, alu_y, a5);

   agx_index wide = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *ld_wide = agx_device_load_to(
      b, wide, agx_uniform(0, AGX_SIZE_64), agx_mov_imm(b, 32, 0),
      AGX_FORMAT_I32, 0xf, 0, false);
   agx_instr *spw = agx_split(b, 4, wide);
   for (unsigned i = 0; i < 4; i++)
      spw->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index w_red = agx_fadd(b, agx_fadd(b, spw->dest[0], spw->dest[1]),
                              agx_fadd(b, spw->dest[2], spw->dest[3]));

   agx_index narrow = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld_narrow = agx_device_load_to(
      b, narrow, agx_uniform(4, AGX_SIZE_64), agx_mov_imm(b, 32, 4),
      AGX_FORMAT_I32, 0x1, 0, false);

   agx_index out = agx_fadd(b, alu_y, agx_fadd(b, w_red, narrow));
   for (unsigned i = 0; i < 6; i++)
      out = agx_fadd(b, out, live[i]);
   agx_unit_test(b, out);

   agx_validate(b->shader, "before agx3 narrow-first hoist cap");
   EXPECT_TRUE(agx_hoist_loads(b->shader));
   agx_validate(b->shader, "agx3 narrow-first hoist cap");

   unsigned pos = 0, p_alu = ~0u, p_wide = ~0u, p_narrow = ~0u;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I == alu_inst) p_alu = pos;
      else if (I == ld_wide) p_wide = pos;
      else if (I == ld_narrow) p_narrow = pos;
      pos++;
   }
   /* Narrow load fits <= 32h and hoists above ALU; wide vec4 stays below ALU. */
   EXPECT_LT(p_narrow, p_alu);
   EXPECT_GT(p_wide, p_alu);
}

/* On G18G (emit_agx3d) cooperative-matrix compute blocks where at least half of
 * local_stores copy device_load results directly to shared memory (f16/bf16
 * GEMMs), agx_hoist_loads must not hoist later device_loads past earlier
 * local_stores. ALU-converted (f32), minority-direct (<50%, quantized), and
 * non-G18G (M5/AGX3C) blocks must continue hoisting past local_stores. */
TEST_F(HoistLoads, G18GMatmadDirectLocalStoreBlocksHoist)
{
   auto run_case = [](bool emit_agx3d, unsigned pre_stores,
                      unsigned pre_direct, bool final_direct,
                      bool expect_blocked) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = emit_agx3d ? AGX_CHIP_G18G : AGX_CHIP_G17G;
      key.dev.emit_agx3d = emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index laddr = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index off0 = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_index off1 = agx_mov_imm(b, AGX_SIZE_32, 16);

      agx_index v0 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_device_load_to(b, v0, agx_uniform(0, AGX_SIZE_64), off0,
                         AGX_FORMAT_I32, 0x3, 0, false);
      agx_instr *sp0 = agx_split(b, 2, v0);
      sp0->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp0->dest[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_instr *st0 = NULL;
      for (unsigned i = 0; i < pre_stores; i++) {
         agx_index val = sp0->dest[i & 1];
         if (i >= pre_direct)
            val = agx_fadd(b, val, agx_mov_imm(b, AGX_SIZE_32, 0x3f800000));
         agx_instr *st = agx_local_store(
            b, val, agx_immediate(i * 4), laddr, AGX_FORMAT_I32, 0x1);
         if (i == 0)
            st0 = st;
      }

      agx_index v1 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *ld1 = agx_device_load_to(
         b, v1, agx_uniform(0, AGX_SIZE_64), off1, AGX_FORMAT_I32, 0x3, 0,
         false);
      agx_instr *sp1 = agx_split(b, 2, v1);
      sp1->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp1->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index final_val = sp1->dest[0];
      if (!final_direct)
         final_val =
            agx_fadd(b, final_val, agx_mov_imm(b, AGX_SIZE_32, 0x3f800000));
      agx_local_store(b, final_val, agx_immediate(pre_stores * 4), laddr,
                      AGX_FORMAT_I32, 0x1);

      auto load_mat8 = [&](unsigned off_a, unsigned off_b) -> agx_index {
         agx_index lo = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_index hi = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_local_load_to(b, lo, agx_immediate(off_a), laddr, AGX_FORMAT_I16,
                           0xf);
         agx_local_load_to(b, hi, agx_immediate(off_b), laddr, AGX_FORMAT_I16,
                           0xf);
         agx_instr *s0 = agx_split(b, 4, lo);
         agx_instr *s1 = agx_split(b, 4, hi);
         agx_index mat = agx_vec_temp(b->shader, AGX_SIZE_16, 8);
         agx_instr *col = agx_collect_to(b, mat, 8);
         for (unsigned i = 0; i < 4; i++) {
            s0->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
            s1->dest[i] = agx_temp(b->shader, AGX_SIZE_16);
            col->src[i] = s0->dest[i];
            col->src[i + 4] = s1->dest[i];
         }
         return mat;
      };
      agx_index mat_a = load_mat8(0, 8);
      agx_index mat_b = load_mat8(16, 24);
      agx_index acc = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
      agx_matmad16_agx3_to(b, acc, mat_a, mat_b, agx_null(),
                           AGX3_MATRIX_INPUT_F16 | AGX3_MATRIX_ZERO_ACCUM);
      agx_instr *acc_sp = agx_split(b, 8, acc);
      for (unsigned i = 0; i < 8; i++)
         acc_sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, acc_sp->dest[0]);
      agx_unit_test(b, sp1->dest[1]);

      agx_validate(b->shader, "before g18g matmad direct local_store hoist");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after g18g matmad direct local_store hoist");

      unsigned pos = 0, p_st0 = ~0u, p_ld1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == st0) p_st0 = pos;
         else if (I == ld1) p_ld1 = pos;
         pos++;
      }
      ASSERT_NE(p_st0, ~0u);
      ASSERT_NE(p_ld1, ~0u);
      if (expect_blocked)
         EXPECT_GT(p_ld1, p_st0);
      else
         EXPECT_LT(p_ld1, p_st0);
      ralloc_free(local);
   };

   /* G18G bf16-like (2/2 direct) and f16-like (2/4 direct) block hoisting. */
   run_case(true, 1, 1, true, true);    /* 2/2 direct (100%, bf16-like) */
   run_case(true, 3, 1, true, true);    /* 2/4 direct (50%, f16-like) */

   /* Contrasting cases must still hoist ld1 past st0. */
   run_case(true, 1, 0, false, false);  /* 0/2 direct (0%, f32-like) */
   run_case(true, 3, 0, true, false);   /* 1/4 direct (25%, quantized-like) */
   run_case(false, 1, 1, true, false);  /* Non-G18G (M5 / AGX3C): unaffected */
}

/* On AGX3 compute peak blocks (orig_demand > ra_cap), AGX_HOIST_RA_CAP_NARROW_FIRST
 * (without SUBPEAK_ONLY) hoists narrow (<= 4-half) loads strictly without
 * growing orig_demand while Pass 1 keeps wide (> 4-half) loads unhoisted.
 * SUBPEAK_ONLY and non-compute (fragment) peak blocks stay unhoisted. */
TEST_F(HoistLoads, ComputeNarrowFirstPeakBlockZeroGrowth)
{
   auto run_case = [](mesa_shader_stage stage, unsigned cap,
                      bool expect_narrow_hoisted) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.emit_agx3d = true;
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->m5_hoist_ra_cap = cap;

      agx_index base0 = agx_uniform(0, AGX_SIZE_64);
      agx_index base1 = agx_uniform(4, AGX_SIZE_64);
      agx_index off0 = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_index off1 = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index off2 = agx_mov_imm(b, AGX_SIZE_32, 0);

      /* Early low-pressure decode phase: narrow load n0, ALU, narrow load n1. */
      agx_index n0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, n0, base0, off0, AGX_FORMAT_I32, 0x1, 0, false);
      agx_index alu0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_inst =
         agx_fadd_to(b, alu0, n0, agx_mov_imm(b, AGX_SIZE_32, 0x3f800000));
      agx_index alu1 = agx_fadd(b, alu0, n0);

      agx_index n1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *narrow_ld =
         agx_device_load_to(b, n1, base0, off1, AGX_FORMAT_I32, 0x1, 0, false);
      agx_index dec = agx_fadd(b, alu1, n1);

      /* Later high-pressure peak phase (> 20h live): wide vec4 load w0. */
      agx_index k[8];
      for (unsigned i = 0; i < 8; i++)
         k[i] = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000 + i);
      agx_index peak_alu = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *peak_alu_inst = agx_fadd_to(b, peak_alu, dec, k[0]);

      agx_index w0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *wide_ld =
         agx_device_load_to(b, w0, base1, off2, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *wsp = agx_split(b, 4, w0);
      for (unsigned i = 0; i < 4; i++)
         wsp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index out = peak_alu;
      for (unsigned i = 0; i < 4; i++)
         out = agx_fadd(b, out, wsp->dest[i]);
      for (unsigned i = 1; i < 8; i++)
         out = agx_fadd(b, out, k[i]);
      agx_unit_test(b, out);

      agx_validate(b->shader, "before compute narrow-first peak block");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after compute narrow-first peak block");

      unsigned pos = 0, p_alu = ~0u, p_narrow = ~0u, p_peak_alu = ~0u,
               p_wide = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == alu_inst) p_alu = pos;
         else if (I == narrow_ld) p_narrow = pos;
         else if (I == peak_alu_inst) p_peak_alu = pos;
         else if (I == wide_ld) p_wide = pos;
         pos++;
      }
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_narrow, ~0u);
      ASSERT_NE(p_peak_alu, ~0u);
      ASSERT_NE(p_wide, ~0u);
      if (expect_narrow_hoisted)
         EXPECT_LT(p_narrow, p_alu);
      else
         EXPECT_GT(p_narrow, p_alu);
      /* Wide vector load must stay unhoisted past peak_alu in all cases. */
      EXPECT_GT(p_wide, p_peak_alu);
      ralloc_free(local);
   };

   /* Compute NARROW_FIRST hoists narrow_ld above decode ALU without growing
    * peak demand, while keeping wide_ld unhoisted. */
   run_case(MESA_SHADER_COMPUTE, 20u | AGX_HOIST_RA_CAP_NARROW_FIRST, true);

   /* SUBPEAK_ONLY and non-compute (fragment) peak blocks stay unhoisted. */
   run_case(MESA_SHADER_COMPUTE,
            20u | AGX_HOIST_RA_CAP_NARROW_FIRST | AGX_HOIST_RA_CAP_SUBPEAK_ONLY,
            false);
   run_case(MESA_SHADER_FRAGMENT, 20u | AGX_HOIST_RA_CAP_NARROW_FIRST, false);
}

/* Unit test for agx3_compute_hoist_recovery_better() acceptance and rejection
 * gates across spill-free and spilling AGX3 compute shaders. */
TEST_F(HoistLoads, ComputeHoistRecoveryBetterGate)
{
   struct agx_shader_info base = {};
   base.nr_gprs = 208;
   base.stats.instrs = 2830;
   base.stats.native = 2888;
   base.stats.cf_drains = 1;
   base.device_loads = 243;
   base.loop_mem_overlaps = 80;
   base.nonloop_mem_overlaps = 93;
   base.loop_mem_issue_dist = 920;
   base.nonloop_mem_issue_dist = 387;

   /* Positive: in-tier spill-free loop memory overlap recovery. */
   struct agx_shader_info cand = base;
   cand.loop_mem_overlaps = 896;
   cand.loop_mem_issue_dist = 7284;
   EXPECT_TRUE(agx3_compute_hoist_recovery_better(&base, &cand, 208));

   /* Reject occupancy tier drop or exceeding tier_limit. */
   struct agx_shader_info bad_gprs = cand;
   bad_gprs.nr_gprs = 232;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&base, &bad_gprs, 208));

   /* Reject introducing any spill or scratch on a spill-free shader. */
   struct agx_shader_info bad_spill = cand;
   bad_spill.stats.spills = 1;
   bad_spill.stats.fills = 1;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&base, &bad_spill, 208));

   /* Reject extra CF drains or lost overlap. */
   struct agx_shader_info bad_drain = cand;
   bad_drain.stats.cf_drains = 2;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&base, &bad_drain, 208));

   struct agx_shader_info bad_ovl = cand;
   bad_ovl.nonloop_mem_overlaps = 92;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&base, &bad_ovl, 208));

   /* Reject excessive instruction overhead (> 3.125%). */
   struct agx_shader_info bad_instrs = cand;
   bad_instrs.stats.instrs = base.stats.instrs + 200;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&base, &bad_instrs, 208));

   /* Reject distance-only reorder that grows nr_gprs inside the tier. */
   struct agx_shader_info dist_only = base;
   dist_only.nr_gprs = 200;
   struct agx_shader_info dist_grow = dist_only;
   dist_grow.nr_gprs = 208;
   dist_grow.loop_mem_issue_dist += 50;
   EXPECT_FALSE(agx3_compute_hoist_recovery_better(&dist_only, &dist_grow, 208));

   /* Spilling compute shader: accept equal or fewer spills with better overlap,
    * reject any extra spill, fill, loop spill, or scratch growth. */
   struct agx_shader_info spill_base = base;
   spill_base.nr_gprs = 248;
   spill_base.stats.spills = 5;
   spill_base.stats.fills = 5;
   spill_base.ra_spill_bytes = 20;
   spill_base.scratch_size = 20;
   spill_base.loop_ra_spill_ops = 8;

   struct agx_shader_info spill_good = spill_base;
   spill_good.stats.spills = 4;
   spill_good.stats.fills = 4;
   spill_good.ra_spill_bytes = 16;
   spill_good.scratch_size = 16;
   spill_good.loop_mem_overlaps = 1606;
   spill_good.loop_mem_issue_dist = 12746;
   EXPECT_TRUE(agx3_compute_hoist_recovery_better(&spill_base, &spill_good, 252));

   struct agx_shader_info spill_worse = spill_good;
   spill_worse.stats.spills = 6;
   EXPECT_FALSE(
      agx3_compute_hoist_recovery_better(&spill_base, &spill_worse, 252));

   struct agx_shader_info scratch_worse = spill_good;
   scratch_worse.scratch_size = 24;
   EXPECT_FALSE(
      agx3_compute_hoist_recovery_better(&spill_base, &scratch_worse, 252));
}

/* On RA-capped AGX3 compute blocks, agx_hoist_loads() batches independent
 * non-coherent local_loads across ALU (preserving FIFO local_load order and
 * staying behind earlier device_loads), while uncapped, AGX2, and non-compute
 * blocks leave local_loads unhoisted. */
TEST_F(HoistLoads, ComputeRaCappedLocalLoadBatchingAndGating)
{
   auto run_case = [](enum agx_isa_encoding enc, enum agx_chip chip,
                      bool emit_agx3d, mesa_shader_stage stage, unsigned cap,
                      bool coherent, bool expect_hoisted) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = chip;
      key.dev.emit_agx3d = emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->m5_hoist_ra_cap = cap;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index off_d = agx_mov_imm(b, 32, 0);
      agx_index idx0 = agx_mov_imm(b, 16, 0);
      agx_index idx1 = agx_mov_imm(b, 16, 4);

      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *dev_ld =
         agx_device_load_to(b, d0, base, off_d, AGX_FORMAT_I32, 0x1, 0, false);

      agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll0 =
         agx_local_load_to(b, l0, agx_immediate(0), idx0, AGX_FORMAT_I32, 0x1);
      ll0->coherent = coherent;
      agx_index a0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_mid = agx_fadd_to(b, a0, d0, l0);

      agx_index l1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll1 =
         agx_local_load_to(b, l1, agx_immediate(0), idx1, AGX_FORMAT_I32, 0x1);
      ll1->coherent = coherent;
      agx_index out = agx_fadd(b, a0, l1);
      agx_unit_test(b, out);

      agx_validate(b->shader, "before local_load hoist");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after local_load hoist");

      unsigned pos = 0, p_dev = ~0u, p_ll0 = ~0u, p_alu = ~0u, p_ll1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == dev_ld) p_dev = pos;
         else if (I == ll0) p_ll0 = pos;
         else if (I == alu_mid) p_alu = pos;
         else if (I == ll1) p_ll1 = pos;
         pos++;
      }
      ASSERT_NE(p_dev, ~0u);
      ASSERT_NE(p_ll0, ~0u);
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_ll1, ~0u);

      /* FIFO order and device_load priority are always preserved. */
      EXPECT_LT(p_dev, p_ll0);
      EXPECT_LT(p_ll0, p_ll1);
      if (expect_hoisted)
         EXPECT_LT(p_ll1, p_alu);
      else
         EXPECT_GT(p_ll1, p_alu);
      ralloc_free(local);
   };

   /* Positive: RA-capped AGX3 compute (G18G / AGX3C / AGX3B) batches ll1 above alu. */
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            AGX_HOIST_RA_CAP_TIER, false, true);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, MESA_SHADER_COMPUTE,
            AGX_HOIST_RA_CAP_TIER_SAFE, false, true);
   run_case(AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, MESA_SHADER_COMPUTE,
            64u | AGX_HOIST_RA_CAP_NARROW_FIRST, false, true);

   /* Negative: coherent local_load, uncapped (ra_cap == 0), fragment, and AGX2. */
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            AGX_HOIST_RA_CAP_TIER, true, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            0u, false, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_FRAGMENT,
            AGX_HOIST_RA_CAP_TIER, false, false);
   run_case(AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false, MESA_SHADER_COMPUTE,
            AGX_HOIST_RA_CAP_TIER, false, false);
}

/* Non-coherent local_load hoisting must never cross local_store, local_atomic,
 * threadgroup_barrier, or scoped_barrier_agx3. */
TEST_F(HoistLoads, ComputeLocalLoadNeverCrossesLocalHazards)
{
   enum hazard_kind {
      HAZARD_LOCAL_STORE,
      HAZARD_LOCAL_ATOMIC,
      HAZARD_THREADGROUP_BARRIER,
      HAZARD_SCOPED_BARRIER,
   };

   auto run_hazard = [](enum hazard_kind kind) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.emit_agx3d = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = AGX_HOIST_RA_CAP_TIER;

      agx_index idx = agx_mov_imm(b, 16, 0);
      agx_index val = agx_mov_imm(b, 32, 0x3f800000);
      agx_index x = agx_fadd(b, val, val);

      agx_instr *hazard = NULL;
      switch (kind) {
      case HAZARD_LOCAL_STORE:
         hazard =
            agx_local_store(b, val, agx_immediate(0), idx, AGX_FORMAT_I32, 0x1);
         break;
      case HAZARD_LOCAL_ATOMIC: {
         agx_index old = agx_temp(b->shader, AGX_SIZE_32);
         hazard = agx_local_atomic_to(b, old, val, agx_immediate(0), idx,
                                      AGX_ATOMIC_OPC_ADD);
         agx_unit_test(b, old);
         break;
      }
      case HAZARD_THREADGROUP_BARRIER:
         hazard = agx_threadgroup_barrier(b);
         break;
      case HAZARD_SCOPED_BARRIER:
         hazard = agx_scoped_barrier_agx3(b, 0x8);
         break;
      }

      agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll0 =
         agx_local_load_to(b, l0, agx_immediate(0), idx, AGX_FORMAT_I32, 0x1);
      agx_unit_test(b, agx_fadd(b, x, l0));

      agx_validate(b->shader, "before local hazard check");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after local hazard check");

      unsigned pos = 0, p_hazard = ~0u, p_ll0 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == hazard) p_hazard = pos;
         else if (I == ll0) p_ll0 = pos;
         pos++;
      }
      ASSERT_NE(p_hazard, ~0u);
      ASSERT_NE(p_ll0, ~0u);
      EXPECT_GT(p_ll0, p_hazard);
      ralloc_free(local);
   };

   run_hazard(HAZARD_LOCAL_STORE);
   run_hazard(HAZARD_LOCAL_ATOMIC);
   run_hazard(HAZARD_THREADGROUP_BARRIER);
   run_hazard(HAZARD_SCOPED_BARRIER);
}

/* Three-pass hierarchy on RA-capped AGX3 compute blocks with local_loads:
 * Pass 0 hoists narrow device_loads first, Pass 1 batches local_loads ahead of
 * wide (> 4-half) vector device_loads so wide loads cannot starve shared LUT
 * batching out of tight RA headroom. */
TEST_F(HoistLoads, ComputeThreePassLocalLoadPrioritizedOverWideDeviceLoad)
{
   void *local = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(local);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index base0 = agx_uniform(0, AGX_SIZE_64);
   agx_index base1 = agx_uniform(4, AGX_SIZE_64);
   agx_index off0 = agx_mov_imm(b, 32, 0);
   agx_index off1 = agx_mov_imm(b, 32, 16);
   agx_index idx0 = agx_mov_imm(b, 16, 0);
   agx_index idx1 = agx_mov_imm(b, 16, 4);

   /* Anchor wide load w0, followed by two local_loads separated by ALU,
    * followed by a later wide load w1 that would consume 8 halves if hoisted
    * ahead of the local_load pass. */
   agx_index w0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, w0, base0, off0, AGX_FORMAT_I32, 0xf, 0, false);
   agx_instr *sp0 = agx_split(b, 4, w0);
   for (unsigned i = 0; i < 4; i++)
      sp0->dest[i] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ll0 =
      agx_local_load_to(b, l0, agx_immediate(0), idx0, AGX_FORMAT_I32, 0x1);
   agx_index a0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *alu_mid = agx_fadd_to(b, a0, sp0->dest[0], l0);
   agx_index a1 = agx_fadd(b, a0, sp0->dest[1]);
   agx_index a2 = agx_fadd(b, a1, sp0->dest[2]);
   agx_index a3 = agx_fadd(b, a2, sp0->dest[3]);

   agx_index l1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ll1 =
      agx_local_load_to(b, l1, agx_immediate(0), idx1, AGX_FORMAT_I32, 0x1);
   agx_index mid = agx_fadd(b, a3, l1);

   agx_index w1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *wide1 =
      agx_device_load_to(b, w1, base1, off1, AGX_FORMAT_I32, 0xf, 0, false);
   agx_instr *sp1 = agx_split(b, 4, w1);
   for (unsigned i = 0; i < 4; i++)
      sp1->dest[i] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index out = mid;
   for (unsigned i = 0; i < 4; i++)
      out = agx_fadd(b, out, sp1->dest[i]);
   agx_unit_test(b, out);

   /* Tight RA cap: enough for local_load batching (2 halves) but not enough
    * for both wide1 (8 halves) and ll1 to sit in flight simultaneously. */
   b->shader->m5_hoist_ra_cap = 18u | AGX_HOIST_RA_CAP_NARROW_FIRST;

   agx_validate(b->shader, "before 3-pass local priority");
   agx_hoist_loads(b->shader);
   agx_validate(b->shader, "after 3-pass local priority");

   unsigned pos = 0, p_ll0 = ~0u, p_alu = ~0u, p_ll1 = ~0u, p_w1 = ~0u;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I == ll0) p_ll0 = pos;
      else if (I == alu_mid) p_alu = pos;
      else if (I == ll1) p_ll1 = pos;
      else if (I == wide1) p_w1 = pos;
      pos++;
   }
   ASSERT_NE(p_ll0, ~0u);
   ASSERT_NE(p_alu, ~0u);
   ASSERT_NE(p_ll1, ~0u);
   ASSERT_NE(p_w1, ~0u);
   EXPECT_LT(p_ll0, p_ll1);
   EXPECT_LT(p_ll1, p_alu);
   EXPECT_GT(p_w1, p_alu);
   ralloc_free(local);
}

/* On uncapped (m5_hoist_ra_cap == 0) AGX3 compute blocks, agx_hoist_loads()
 * runs a second RA-capped pass that batches narrow (<= 2-half) non-coherent
 * local_loads directly behind an earlier local_load or device_load within 24
 * instructions strictly without exceeding the block's existing peak RA demand.
 * Wide (> 2-half) vector local_loads, coherent loads, preambles, non-compute
 * stages, AGX2, and loads beyond the 24-instruction batch window stay put. */
TEST_F(HoistLoads, ComputeUncappedNarrowLocalLoadBatching)
{
   auto run_case = [](enum agx_isa_encoding enc, enum agx_chip chip,
                      bool emit_agx3d, mesa_shader_stage stage, bool is_preamble,
                      bool coherent, unsigned channels, unsigned extra_alu,
                      bool add_headroom, bool expect_hoisted) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = chip;
      key.dev.emit_agx3d = emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->is_preamble = is_preamble;
      b->shader->m5_hoist_ra_cap = 0;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index off_d = agx_mov_imm(b, 32, 0);
      agx_index idx0 = agx_mov_imm(b, 16, 0);
      agx_index idx1 = agx_mov_imm(b, 16, 4);

      /* Optional earlier wide vector load establishes a higher existing peak RA
       * demand in the block so batching ll1 stays within orig_demand. */
      agx_index acc = agx_mov_imm(b, 32, 0);
      if (add_headroom) {
         agx_index w = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_device_load_to(b, w, base, off_d, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, w);
         for (unsigned i = 0; i < 4; i++)
            sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
         for (unsigned i = 0; i < 4; i++)
            acc = agx_fadd(b, acc, sp->dest[i]);
      }

      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *dev_ld =
         agx_device_load_to(b, d0, base, off_d, AGX_FORMAT_I32, 0x1, 0, false);

      agx_index l0 = agx_vec_temp(b->shader, AGX_SIZE_32, channels);
      agx_instr *ll0 = agx_local_load_to(
         b, l0, agx_immediate(0), idx0, AGX_FORMAT_I32, BITFIELD_MASK(channels));
      ll0->coherent = coherent;

      agx_index l0_scalar = l0;
      if (channels > 1) {
         agx_instr *sp = agx_split(b, channels, l0);
         for (unsigned i = 0; i < channels; i++)
            sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
         l0_scalar = sp->dest[0];
      }

      agx_index a = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_mid = agx_fadd_to(b, a, d0, l0_scalar);
      for (unsigned i = 0; i < extra_alu; i++)
         a = agx_fadd(b, a, acc);

      agx_index l1 = agx_vec_temp(b->shader, AGX_SIZE_32, channels);
      agx_instr *ll1 = agx_local_load_to(
         b, l1, agx_immediate(0), idx1, AGX_FORMAT_I32, BITFIELD_MASK(channels));
      ll1->coherent = coherent;

      agx_index l1_scalar = l1;
      if (channels > 1) {
         agx_instr *sp = agx_split(b, channels, l1);
         for (unsigned i = 0; i < channels; i++)
            sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
         l1_scalar = sp->dest[0];
      }

      agx_unit_test(b, agx_fadd(b, a, l1_scalar));

      agx_validate(b->shader, "before uncapped local_load hoist");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after uncapped local_load hoist");

      unsigned pos = 0, p_dev = ~0u, p_ll0 = ~0u, p_alu = ~0u, p_ll1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == dev_ld) p_dev = pos;
         else if (I == ll0) p_ll0 = pos;
         else if (I == alu_mid) p_alu = pos;
         else if (I == ll1) p_ll1 = pos;
         pos++;
      }
      ASSERT_NE(p_dev, ~0u);
      ASSERT_NE(p_ll0, ~0u);
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_ll1, ~0u);

      EXPECT_LT(p_dev, p_ll0);
      EXPECT_LT(p_ll0, p_ll1);
      if (expect_hoisted)
         EXPECT_LT(p_ll1, p_alu);
      else
         EXPECT_GT(p_ll1, p_alu);
      ralloc_free(local);
   };

   /* Positive: uncapped AGX3 compute (G18G / AGX3C / AGX3B) batches narrow
    * (1x32-bit = 2-half) non-coherent local_load when block has RA headroom. */
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            false, false, 1, 0, true, true);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, MESA_SHADER_COMPUTE,
            false, false, 1, 0, true, true);
   run_case(AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, MESA_SHADER_COMPUTE,
            false, false, 1, 0, true, true);

   /* Negative: strict orig_demand cap (no headroom), wide (>2-half) vector
    * local_load (4x32-bit = 8-half), beyond 24-instr batch window (30 ALUs),
    * coherent, preamble, fragment, and AGX2. */
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            false, false, 1, 0, false, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            false, false, 4, 0, true, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            false, false, 1, 30, true, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            false, true, 1, 0, true, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_COMPUTE,
            true, false, 1, 0, true, false);
   run_case(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, MESA_SHADER_FRAGMENT,
            false, false, 1, 0, true, false);
   run_case(AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false, MESA_SHADER_COMPUTE,
            false, false, 1, 0, true, false);
}

/* On uncapped AGX3 compute blocks, a narrow non-coherent local_load separated
 * from an earlier device_load by ALU hoists directly behind that device_load
 * when within the 24-instruction window and orig_demand cap, but stays put
 * when no local_load/device_load anchor exists (e.g. blocked by local_store). */
TEST_F(HoistLoads, ComputeUncappedLocalLoadDeviceAnchorAndNoStrand)
{
   auto run_anchor = [](bool with_local_store, bool expect_hoisted) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.emit_agx3d = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = 0;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index off_d = agx_mov_imm(b, 32, 0);
      agx_index idx = agx_mov_imm(b, 16, 0);

      /* Establish RA headroom. */
      agx_index w = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, w, base, off_d, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, w);
      for (unsigned i = 0; i < 4; i++)
         sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index acc = agx_fadd(b, sp->dest[0], sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);

      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *dev_ld =
         agx_device_load_to(b, d0, base, acc, AGX_FORMAT_I32, 0x1, 0, false);
      if (with_local_store)
         agx_local_store(b, acc, agx_immediate(0), idx, AGX_FORMAT_I32, 0x1);

      agx_index a0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_mid = agx_fadd_to(b, a0, d0, acc);

      agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll0 =
         agx_local_load_to(b, l0, agx_immediate(0), idx, AGX_FORMAT_I32, 0x1);
      agx_unit_test(b, agx_fadd(b, a0, l0));

      agx_validate(b->shader, "before uncapped anchor check");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after uncapped anchor check");

      unsigned pos = 0, p_dev = ~0u, p_alu = ~0u, p_ll0 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == dev_ld) p_dev = pos;
         else if (I == alu_mid) p_alu = pos;
         else if (I == ll0) p_ll0 = pos;
         pos++;
      }
      ASSERT_NE(p_dev, ~0u);
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_ll0, ~0u);
      EXPECT_LT(p_dev, p_ll0);
      if (expect_hoisted)
         EXPECT_LT(p_ll0, p_alu);
      else
         EXPECT_GT(p_ll0, p_alu);
      ralloc_free(local);
   };

   run_anchor(false, true);
   run_anchor(true, false);
}

/* On large (>2048-SSA) uncapped AGX3 compute blocks, ilp_block_ra_demand_ex()
 * heap-allocates its liveness scratch bitset. Any scratch allocation failure
 * (baseline, candidate, or both) must fail closed without hoisting. */
TEST_F(HoistLoads, ComputeUncappedLocalLoadLargeSsaAllocFailClosed)
{
   struct AllocState {
      unsigned calls = 0;
      unsigned fail_mask = 0;
   };
   static AllocState *active_state = nullptr;

   auto alloc_cb = [](void *memctx, unsigned words) -> BITSET_WORD * {
      const unsigned idx = active_state->calls++;
      if (idx < 32 && (active_state->fail_mask & (1u << idx)))
         return NULL;
      return ralloc_array(memctx, BITSET_WORD, words);
   };

   struct AllocGuard {
      explicit AllocGuard(AllocState *s, agx_ra_demand_alloc_fn fn)
      {
         active_state = s;
         agx_set_ra_demand_alloc_for_test(fn);
      }
      ~AllocGuard()
      {
         agx_set_ra_demand_alloc_for_test(NULL);
         active_state = nullptr;
      }
   };

   auto run_large = [&](enum agx_isa_encoding enc, enum agx_chip chip,
                        bool emit_agx3d, unsigned cap, unsigned fail_mask,
                        bool expect_hoisted, unsigned expect_calls) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = chip;
      key.dev.emit_agx3d = emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = cap;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx0 = agx_mov_imm(b, 16, 0);
      agx_index idx1 = agx_mov_imm(b, 16, 4);

      /* Push ctx->alloc past the 2048-SSA stack threshold of
       * ilp_block_ra_demand_ex() while keeping live register demand low. */
      agx_index acc = agx_mov_imm(b, 32, 1);
      for (unsigned i = 0; i < 2050; i++)
         acc = agx_fadd(b, acc, acc);

      /* Establish RA headroom above the batched local_load pair. */
      agx_index w = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, w, base, acc, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, w);
      for (unsigned i = 0; i < 4; i++)
         sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned i = 0; i < 4; i++)
         acc = agx_fadd(b, acc, sp->dest[i]);

      /* Depend on acc so Pass 0 keeps dev_ld anchored in place. */
      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *dev_ld =
         agx_device_load_to(b, d0, base, acc, AGX_FORMAT_I32, 0x1, 0, false);

      agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll0 =
         agx_local_load_to(b, l0, agx_immediate(0), idx0, AGX_FORMAT_I32, 0x1);
      agx_index a0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_mid = agx_fadd_to(b, a0, d0, l0);

      agx_index l1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll1 =
         agx_local_load_to(b, l1, agx_immediate(0), idx1, AGX_FORMAT_I32, 0x1);
      agx_unit_test(b, agx_fadd(b, a0, l1));

      ASSERT_GT(b->shader->alloc, 2048u);
      agx_validate(b->shader, "before large-SSA fail-closed hoist");

      AllocState state = {};
      state.fail_mask = fail_mask;
      bool moved = false;
      {
         AllocGuard guard(&state, alloc_cb);
         moved = agx_hoist_loads(b->shader);
      }

      agx_validate(b->shader, "after large-SSA fail-closed hoist");

      unsigned pos = 0, p_dev = ~0u, p_ll0 = ~0u, p_alu = ~0u, p_ll1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == dev_ld) p_dev = pos;
         else if (I == ll0) p_ll0 = pos;
         else if (I == alu_mid) p_alu = pos;
         else if (I == ll1) p_ll1 = pos;
         pos++;
      }
      ASSERT_NE(p_dev, ~0u);
      ASSERT_NE(p_ll0, ~0u);
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_ll1, ~0u);

      EXPECT_EQ(state.calls, expect_calls);
      EXPECT_EQ(moved, expect_hoisted);
      EXPECT_LT(p_dev, p_ll0);
      EXPECT_LT(p_ll0, p_ll1);
      if (expect_hoisted)
         EXPECT_LT(p_ll1, p_alu);
      else
         EXPECT_GT(p_ll1, p_alu);
      ralloc_free(local);
   };

   /* Uncapped AGX3 compute (G18G, G17S, G17P): large-SSA heap scratch succeeds
    * -> batches ll1 before alu_mid. */
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, 0u, 0u, true, 2u);
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, 0u, 0u, true, 2u);
   run_large(AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, 0u, 0u, true, 2u);

   /* Baseline scratch allocation failure -> skips block immediately, zero
    * hoisting (1 alloc attempt). */
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, 0u, 1u << 0, false,
             1u);
   run_large(AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, 0u, 1u << 0, false,
             1u);

   /* Valid baseline, candidate scratch allocation failure -> rejects candidate
    * and restores original instruction order (2 alloc attempts). */
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, 0u, 1u << 1, false,
             2u);
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, 0u, 1u << 1, false,
             2u);

   /* Both baseline and candidate allocation failures -> skips at baseline. */
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, 0u,
             (1u << 0) | (1u << 1), false, 1u);

   /* RA-capped path: baseline prog_ra_peak succeeds, candidate scratch alloc
    * fails -> rejects candidate fail-closed. */
   run_large(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true, 64u, 1u << 1, false,
             2u);
}

/* Uncapped AGX3 compute narrow local_load batching must never hoist across
 * local_store, coherent or non-coherent atomics, device_load, coherent loads,
 * or threadgroup/memory/scoped barriers, nor strand mid-ALU behind them. */
TEST_F(HoistLoads, ComputeUncappedLocalLoadNeverCrossesHazards)
{
   enum hazard_kind {
      HAZARD_LOCAL_STORE,
      HAZARD_LOCAL_ATOMIC,
      HAZARD_COHERENT_LOCAL_ATOMIC,
      HAZARD_COHERENT_DEVICE_ATOMIC,
      HAZARD_THREADGROUP_BARRIER,
      HAZARD_MEMORY_BARRIER,
      HAZARD_SCOPED_BARRIER,
      HAZARD_COHERENT_DEVICE_LOAD,
      HAZARD_COHERENT_LOCAL_LOAD,
   };

   struct target_cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool emit_agx3d;
   };
   const target_cfg targets[] = {
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false},
   };

   auto run_hazard = [](const target_cfg &t, enum hazard_kind kind) {
      void *local = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(local);
      agx_shader_key key = {};
      key.dev.encoding = t.enc;
      key.dev.chip = t.chip;
      key.dev.emit_agx3d = t.emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = 0;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index off_d = agx_mov_imm(b, 32, 0);
      agx_index idx0 = agx_mov_imm(b, 16, 0);
      agx_index idx1 = agx_mov_imm(b, 16, 4);

      /* Establish RA headroom above the narrow local_load pair. */
      agx_index w = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, w, base, off_d, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, w);
      for (unsigned i = 0; i < 4; i++)
         sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index acc = agx_fadd(b, sp->dest[0], sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);

      /* Earlier non-coherent device_load + local_load anchor before hazard. */
      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *dev_ld =
         agx_device_load_to(b, d0, base, acc, AGX_FORMAT_I32, 0x1, 0, false);
      agx_index l0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_local_load_to(b, l0, agx_immediate(0), idx0, AGX_FORMAT_I32, 0x1);
      agx_index anchor_val = agx_fadd(b, d0, l0);

      agx_instr *hazard = NULL;
      switch (kind) {
      case HAZARD_LOCAL_STORE:
         hazard = agx_local_store(b, anchor_val, agx_immediate(0), idx1,
                                  AGX_FORMAT_I32, 0x1);
         break;
      case HAZARD_LOCAL_ATOMIC: {
         agx_index old = agx_temp(b->shader, AGX_SIZE_32);
         hazard = agx_local_atomic_to(b, old, anchor_val, agx_immediate(0),
                                      idx1, AGX_ATOMIC_OPC_ADD);
         agx_unit_test(b, old);
         break;
      }
      case HAZARD_COHERENT_LOCAL_ATOMIC: {
         agx_index old = agx_temp(b->shader, AGX_SIZE_32);
         hazard = agx_local_atomic_to(b, old, anchor_val, agx_immediate(0),
                                      idx1, AGX_ATOMIC_OPC_ADD);
         hazard->coherent = true;
         agx_unit_test(b, old);
         break;
      }
      case HAZARD_COHERENT_DEVICE_ATOMIC: {
         agx_index old = agx_temp(b->shader, AGX_SIZE_32);
         hazard = agx_atomic_to(b, old, anchor_val, base, acc,
                                AGX_ATOMIC_OPC_ADD);
         hazard->coherent = true;
         agx_unit_test(b, old);
         break;
      }
      case HAZARD_THREADGROUP_BARRIER:
         hazard = agx_threadgroup_barrier(b);
         break;
      case HAZARD_MEMORY_BARRIER:
         hazard = agx_memory_barrier(b);
         break;
      case HAZARD_SCOPED_BARRIER:
         hazard = agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_THREADGROUP);
         break;
      case HAZARD_COHERENT_DEVICE_LOAD: {
         agx_index cd = agx_temp(b->shader, AGX_SIZE_32);
         hazard =
            agx_device_load_to(b, cd, base, acc, AGX_FORMAT_I32, 0x1, 0, true);
         agx_unit_test(b, cd);
         break;
      }
      case HAZARD_COHERENT_LOCAL_LOAD: {
         agx_index cl = agx_temp(b->shader, AGX_SIZE_32);
         hazard = agx_local_load_to(b, cl, agx_immediate(0), idx1,
                                    AGX_FORMAT_I32, 0x1);
         hazard->coherent = true;
         agx_unit_test(b, cl);
         break;
      }
      }

      agx_index a_mid = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *alu_mid = agx_fadd_to(b, a_mid, anchor_val, acc);

      agx_index l1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ll1 =
         agx_local_load_to(b, l1, agx_immediate(0), idx1, AGX_FORMAT_I32, 0x1);
      agx_unit_test(b, agx_fadd(b, a_mid, l1));

      agx_validate(b->shader, "before uncapped local hazard check");
      agx_hoist_loads(b->shader);
      agx_validate(b->shader, "after uncapped local hazard check");

      unsigned pos = 0, p_dev = ~0u, p_haz = ~0u, p_alu = ~0u, p_ll1 = ~0u;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I == dev_ld) p_dev = pos;
         else if (I == hazard) p_haz = pos;
         else if (I == alu_mid) p_alu = pos;
         else if (I == ll1) p_ll1 = pos;
         pos++;
      }
      ASSERT_NE(p_dev, ~0u);
      ASSERT_NE(p_haz, ~0u);
      ASSERT_NE(p_alu, ~0u);
      ASSERT_NE(p_ll1, ~0u);
      EXPECT_LT(p_dev, p_haz);
      EXPECT_GT(p_ll1, p_haz);
      EXPECT_GT(p_ll1, p_alu);
      ralloc_free(local);
   };

   const enum hazard_kind hazards[] = {
      HAZARD_LOCAL_STORE,
      HAZARD_LOCAL_ATOMIC,
      HAZARD_COHERENT_LOCAL_ATOMIC,
      HAZARD_COHERENT_DEVICE_ATOMIC,
      HAZARD_THREADGROUP_BARRIER,
      HAZARD_MEMORY_BARRIER,
      HAZARD_SCOPED_BARRIER,
      HAZARD_COHERENT_DEVICE_LOAD,
      HAZARD_COHERENT_LOCAL_LOAD,
   };
   for (const target_cfg &t : targets) {
      for (enum hazard_kind kind : hazards)
         run_hazard(t, kind);
   }
}
