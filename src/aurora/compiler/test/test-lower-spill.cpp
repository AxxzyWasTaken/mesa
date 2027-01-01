/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx3_compute_program.h"
#include "agx3_static_spill_core.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_test.h"
extern "C" {
#include "aurora/isa/disasm.h"
}
#include "compiler/nir/nir_builder.h"

#include "util/macros.h"
#include "util/u_dynarray.h"
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

#define CASE(instr, expected)                                                  \
   do {                                                                        \
      agx_builder *A = agx_test_builder(mem_ctx);                              \
      agx_builder *B = agx_test_builder(mem_ctx);                              \
      {                                                                        \
         agx_builder *b = A;                                                   \
         instr;                                                                \
      }                                                                        \
      {                                                                        \
         agx_builder *b = B;                                                   \
         expected;                                                             \
      }                                                                        \
      A->shader->scratch_size_B = 1024;                                        \
      agx_lower_spill(A->shader);                                              \
      ASSERT_SHADER_EQUAL(A->shader, B->shader);                               \
   } while (0)

class LowerSpill : public testing::Test {
 protected:
   LowerSpill()
   {
      mem_ctx = ralloc_context(NULL);

      wx = agx_register(0, AGX_SIZE_32);
      hy = agx_register(2, AGX_SIZE_16);

      mw4 = agx_memory_register(0, AGX_SIZE_32);
      mh4 = agx_memory_register(0, AGX_SIZE_16);
      mw4.channels_m1 = 4 - 1;
      mh4.channels_m1 = 4 - 1;

      wx4 = wx;
      wx4.channels_m1 = 4 - 1;

      hy4 = hy;
      hy4.channels_m1 = 4 - 1;
   }

   ~LowerSpill()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
   agx_index wx, hy, wx4, hy4;
   agx_index mw4, mh4;

   unsigned scalar = BITFIELD_MASK(1);
   unsigned vec4 = BITFIELD_MASK(4);

   enum agx_format i16 = AGX_FORMAT_I16;
   enum agx_format i32 = AGX_FORMAT_I32;
};

TEST_F(LowerSpill, ScalarSpills)
{
   CASE(agx_mov_to(b, agx_memory_register(11, AGX_SIZE_16), hy),
        agx_stack_store(b, hy, agx_immediate(22), i16, scalar));

   CASE(agx_mov_to(b, agx_memory_register(18, AGX_SIZE_32), wx),
        agx_stack_store(b, wx, agx_immediate(36), i32, scalar));
}

TEST_F(LowerSpill, ScalarFills)
{
   CASE(agx_mov_to(b, hy, agx_memory_register(11, AGX_SIZE_16)),
        agx_stack_load_to(b, hy, agx_immediate(22), i16, scalar));

   CASE(agx_mov_to(b, wx, agx_memory_register(18, AGX_SIZE_32)),
        agx_stack_load_to(b, wx, agx_immediate(36), i32, scalar));
}

TEST_F(LowerSpill, VectorSpills)
{
   CASE(agx_mov_to(b, mh4, hy4),
        agx_stack_store(b, hy4, agx_immediate(0), i16, vec4));

   CASE(agx_mov_to(b, mw4, wx4),
        agx_stack_store(b, wx4, agx_immediate(0), i32, vec4));
}

TEST_F(LowerSpill, VectorFills)
{
   CASE(agx_mov_to(b, hy4, mh4),
        agx_stack_load_to(b, hy4, agx_immediate(0), i16, vec4));

   CASE(agx_mov_to(b, wx4, mw4),
        agx_stack_load_to(b, wx4, agx_immediate(0), i32, vec4));
}

TEST_F(LowerSpill, ScalarSpill64)
{
   CASE(agx_mov_to(b, agx_memory_register(16, AGX_SIZE_64),
                   agx_register(8, AGX_SIZE_64)),
        agx_stack_store(b, agx_register(8, AGX_SIZE_64), agx_immediate(32), i32,
                        BITFIELD_MASK(2)));
}

TEST_F(LowerSpill, ScalarFill64)
{
   CASE(agx_mov_to(b, agx_register(16, AGX_SIZE_64),
                   agx_memory_register(8, AGX_SIZE_64)),
        agx_stack_load_to(b, agx_register(16, AGX_SIZE_64), agx_immediate(16),
                          i32, BITFIELD_MASK(2)));
}

/* A 64-bit component is two 32-bit words, so a 64-bit vec3 or vec4 is split
 * into vec2 chunks to keep each mask within the 4-word limit.
 */
TEST_F(LowerSpill, Vec4Spill64)
{
   CASE(
      {
         agx_index mvec4 = agx_memory_register(16, AGX_SIZE_64);
         agx_index vec4 = agx_register(8, AGX_SIZE_64);
         vec4.channels_m1 = 4 - 1;
         mvec4.channels_m1 = 4 - 1;

         agx_mov_to(b, mvec4, vec4);
      },
      {
         agx_index lo = agx_register(8, AGX_SIZE_64);
         agx_index hi = agx_register(8 + (2 * 4), AGX_SIZE_64);
         lo.channels_m1 = 2 - 1;
         hi.channels_m1 = 2 - 1;

         agx_stack_store(b, lo, agx_immediate(32), i32, BITFIELD_MASK(4));
         agx_stack_store(b, hi, agx_immediate(32 + 2 * 8), i32,
                         BITFIELD_MASK(4));
      });
}

TEST_F(LowerSpill, Vec3Fill64)
{
   CASE(
      {
         agx_index mvec3 = agx_memory_register(16, AGX_SIZE_64);
         agx_index vec3 = agx_register(8, AGX_SIZE_64);
         vec3.channels_m1 = 3 - 1;
         mvec3.channels_m1 = 3 - 1;

         agx_mov_to(b, vec3, mvec3);
      },
      {
         agx_index lo = agx_register(8, AGX_SIZE_64);
         agx_index hi = agx_register(8 + (2 * 4), AGX_SIZE_64);
         lo.channels_m1 = 2 - 1;

         agx_stack_load_to(b, lo, agx_immediate(32), i32, BITFIELD_MASK(4));
         agx_stack_load_to(b, hi, agx_immediate(32 + 2 * 8), i32,
                           BITFIELD_MASK(2));
      });
}

TEST_F(LowerSpill, Vec6Spill)
{
   CASE(
      {
         agx_index mvec6 = agx_memory_register(16, AGX_SIZE_32);
         agx_index vec6 = agx_register(8, AGX_SIZE_32);
         vec6.channels_m1 = 6 - 1;
         mvec6.channels_m1 = 6 - 1;

         agx_mov_to(b, mvec6, vec6);
      },
      {
         agx_index vec4 = agx_register(8, AGX_SIZE_32);
         agx_index vec2 = agx_register(8 + (4 * 2), AGX_SIZE_32);
         vec4.channels_m1 = 4 - 1;
         vec2.channels_m1 = 2 - 1;

         agx_stack_store(b, vec4, agx_immediate(32), i32, BITFIELD_MASK(4));
         agx_stack_store(b, vec2, agx_immediate(32 + 4 * 4), i32,
                         BITFIELD_MASK(2));
      });
}

TEST_F(LowerSpill, Vec6Fill)
{
   CASE(
      {
         agx_index mvec6 = agx_memory_register(16, AGX_SIZE_32);
         agx_index vec6 = agx_register(8, AGX_SIZE_32);
         vec6.channels_m1 = 6 - 1;
         mvec6.channels_m1 = 6 - 1;

         agx_mov_to(b, vec6, mvec6);
      },
      {
         agx_index vec4 = agx_register(8, AGX_SIZE_32);
         agx_index vec2 = agx_register(8 + (4 * 2), AGX_SIZE_32);
         vec4.channels_m1 = 4 - 1;
         vec2.channels_m1 = 2 - 1;

         agx_stack_load_to(b, vec4, agx_immediate(32), i32, BITFIELD_MASK(4));
         agx_stack_load_to(b, vec2, agx_immediate(32 + 4 * 4), i32,
                           BITFIELD_MASK(2));
      });
}

TEST_F(LowerSpill, AGX3SplitsVectorStackAccess)
{
   agx_builder *A = agx_test_builder(mem_ctx);
   agx_builder *B = agx_test_builder(mem_ctx);

   {
      agx_builder *b = A;
      agx_index h3_aligned = agx_register(6, AGX_SIZE_16);
      h3_aligned.channels_m1 = 3 - 1;
      agx_index h3_unaligned = agx_register(5, AGX_SIZE_16);
      h3_unaligned.channels_m1 = 3 - 1;
      agx_index w2 = agx_register(4, AGX_SIZE_32);
      w2.channels_m1 = 2 - 1;

      agx_stack_store(b, h3_aligned, agx_immediate(12), i16, BITFIELD_MASK(3));
      agx_stack_store(b, h3_unaligned, agx_immediate(20), i16,
                      BITFIELD_MASK(3));
      agx_stack_load_to(b, w2, agx_immediate(8), i32, BITFIELD_MASK(2));
   }
   {
      agx_builder *b = B;
      /* Aligned h3 at (6, 12) widens its aligned pair (6..7, 12..15) to I32. */
      agx_stack_store(b, agx_register(6, AGX_SIZE_32), agx_immediate(12), i32,
                      1);
      agx_stack_store(b, agx_register(8, AGX_SIZE_16), agx_immediate(16), i16,
                      1);
      /* Mismatched parity (odd reg 5, 4B-aligned offset 20) stays scalar I16. */
      for (unsigned c = 0; c < 3; ++c) {
         agx_stack_store(b, agx_register(5 + c, AGX_SIZE_16),
                         agx_immediate(20 + 2 * c), i16, 1);
      }
      for (unsigned c = 0; c < 2; ++c) {
         agx_stack_load_to(b, agx_register(4 + 2 * c, AGX_SIZE_32),
                           agx_immediate(8 + 4 * c), i32, 1);
      }
   }

   agx3_split_vector_stack_access(A->shader);
   ASSERT_SHADER_EQUAL(A->shader, B->shader);
}

TEST_F(LowerSpill, AGX2CoalescesContiguousScalarSpillsAndFills)
{
   /* 1. Scrambled scalar I32 spills coalesce to vec4 (128-bit) and scrambled
    *    scalar I16 fills coalesce to vec3, packing cleanly on AGX2. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->scratch_size_B = 256;

      /* Out-of-order contiguous I32 spills: r4..r10 -> bytes 20..35. */
      agx_mov_to(b, agx_memory_register(14, AGX_SIZE_32),
                 agx_register(8, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(10, AGX_SIZE_32),
                 agx_register(4, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(16, AGX_SIZE_32),
                 agx_register(10, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(12, AGX_SIZE_32),
                 agx_register(6, AGX_SIZE_32));

      /* Out-of-order contiguous I16 fills: bytes 2..7 -> h1..h3. */
      agx_mov_to(b, agx_register(3, AGX_SIZE_16),
                 agx_memory_register(3, AGX_SIZE_16));
      agx_mov_to(b, agx_register(1, AGX_SIZE_16),
                 agx_memory_register(1, AGX_SIZE_16));
      agx_mov_to(b, agx_register(2, AGX_SIZE_16),
                 agx_memory_register(2, AGX_SIZE_16));
      agx_stop(b);

      agx_lower_spill(b->shader);

      unsigned stores = 0, loads = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            stores++;
            EXPECT_EQ(I->format, AGX_FORMAT_I32);
            EXPECT_EQ(I->mask, BITFIELD_MASK(4));
            EXPECT_EQ(I->src[0].value, 4u);
            EXPECT_EQ(agx_channels(I->src[0]), 4u);
            EXPECT_EQ(I->src[1].value, 20u);
         } else if (I->op == AGX_OPCODE_STACK_LOAD) {
            loads++;
            EXPECT_EQ(I->format, AGX_FORMAT_I16);
            EXPECT_EQ(I->mask, BITFIELD_MASK(3));
            EXPECT_EQ(I->dest[0].value, 1u);
            EXPECT_EQ(agx_channels(I->dest[0]), 3u);
            EXPECT_EQ(I->src[0].value, 2u);
         }
      }
      EXPECT_EQ(stores, 1u);
      EXPECT_EQ(loads, 1u);

      struct util_dynarray binary = UTIL_DYNARRAY_INIT;
      agx_pack_binary(b->shader, &binary);
      EXPECT_GE(binary.size, 16u);
      util_dynarray_fini(&binary);
      ralloc_free(mem);
   }

   /* 2. Hazards (overlapping stores, overlapping load dests, intervening ALU)
    *    break coalescing runs cleanly without reordering across WAW. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
      b->shader->key = &key;
      b->shader->scratch_size_B = 256;

      /* Overlapping store to slot 10 breaks run; non-contiguous GPRs do not
       * merge. */
      agx_mov_to(b, agx_memory_register(10, AGX_SIZE_32),
                 agx_register(4, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(10, AGX_SIZE_32),
                 agx_register(6, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(12, AGX_SIZE_32),
                 agx_register(6, AGX_SIZE_32));

      /* Intervening ALU prevents merging contiguous stores across it. */
      agx_mov_to(b, agx_memory_register(20, AGX_SIZE_32),
                 agx_register(12, AGX_SIZE_32));
      agx_iadd_to(b, agx_register(14, AGX_SIZE_32),
                  agx_register(12, AGX_SIZE_32), agx_immediate(1), 0);
      agx_mov_to(b, agx_memory_register(22, AGX_SIZE_32),
                 agx_register(14, AGX_SIZE_32));

      /* Overlapping load dest r4 breaks run before second r4 load, which then
       * merges with contiguous r6 load while preserving WAW order. */
      agx_mov_to(b, agx_register(4, AGX_SIZE_32),
                 agx_memory_register(10, AGX_SIZE_32));
      agx_mov_to(b, agx_register(4, AGX_SIZE_32),
                 agx_memory_register(12, AGX_SIZE_32));
      agx_mov_to(b, agx_register(6, AGX_SIZE_32),
                 agx_memory_register(14, AGX_SIZE_32));

      agx_lower_spill(b->shader);

      unsigned stores = 0, loads = 0;
      agx_instr *first_load = NULL, *second_load = NULL;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            stores++;
            EXPECT_EQ(I->mask, 1u);
         } else if (I->op == AGX_OPCODE_STACK_LOAD) {
            loads++;
            if (!first_load)
               first_load = I;
            else
               second_load = I;
         }
      }
      EXPECT_EQ(stores, 5u);
      EXPECT_EQ(loads, 2u);
      ASSERT_NE(first_load, nullptr);
      ASSERT_NE(second_load, nullptr);
      EXPECT_EQ(first_load->mask, 1u);
      EXPECT_EQ(first_load->src[0].value, 20u);
      EXPECT_EQ(second_load->mask, BITFIELD_MASK(2));
      EXPECT_EQ(second_load->dest[0].value, 4u);
      EXPECT_EQ(second_load->src[0].value, 24u);

      ralloc_free(mem);
   }
}

TEST_F(LowerSpill, AGX3WidensAligned16BitSpillPairsToW32)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->scratch_size_B = 256;

      /* 1. Aligned half4 store (reg=6, off=12) -> 2x I32 W32. */
      agx_index h4 = agx_register(6, AGX_SIZE_16);
      h4.channels_m1 = 3;
      agx_stack_store(b, h4, agx_immediate(12), i16, BITFIELD_MASK(4));

      /* 2. Odd-started half4 load (reg=5, off=10) -> I16(5,10) + I32(6,12) +
       *    I16(8,16). */
      agx_index h4_odd = agx_register(5, AGX_SIZE_16);
      h4_odd.channels_m1 = 3;
      agx_stack_load_to(b, h4_odd, agx_immediate(10), i16, BITFIELD_MASK(4));

      /* 3. Out-of-order scalar I16 store pair interleaved with disjoint I32 ->
       *    widens to I32(10, 32) alongside I32(12, 36). */
      agx_stack_store(b, agx_register(11, AGX_SIZE_16), agx_immediate(34), i16,
                      1);
      agx_stack_store(b, agx_register(12, AGX_SIZE_32), agx_immediate(36), i32,
                      1);
      agx_stack_store(b, agx_register(10, AGX_SIZE_16), agx_immediate(32), i16,
                      1);

      /* 4. Out-of-order scalar I16 load pair -> widens to I32(14, 32). */
      agx_stack_load_to(b, agx_register(15, AGX_SIZE_16), agx_immediate(34),
                        i16, 1);
      agx_stack_load_to(b, agx_register(14, AGX_SIZE_16), agx_immediate(32),
                        i16, 1);

      /* 5. Negative cases: odd-reg pair (17,40)+(18,42) and 2-mod-4 offset pair
       *    (20,42)+(21,44) must remain scalar I16. */
      agx_stack_store(b, agx_register(17, AGX_SIZE_16), agx_immediate(40), i16,
                      1);
      agx_stack_store(b, agx_register(18, AGX_SIZE_16), agx_immediate(42), i16,
                      1);
      agx_stack_load_to(b, agx_register(20, AGX_SIZE_16), agx_immediate(42),
                        i16, 1);
      agx_stack_load_to(b, agx_register(21, AGX_SIZE_16), agx_immediate(44),
                        i16, 1);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);

      unsigned i32_stores = 0, i16_stores = 0;
      unsigned i32_loads = 0, i16_loads = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            EXPECT_EQ(I->mask, 1u);
            if (I->format == AGX_FORMAT_I32) {
               i32_stores++;
               EXPECT_EQ(I->src[0].size, AGX_SIZE_32);
               EXPECT_EQ(I->src[0].value & 1u, 0u);
               EXPECT_EQ(I->src[1].value & 3u, 0u);
            } else {
               EXPECT_EQ(I->format, AGX_FORMAT_I16);
               i16_stores++;
            }
         } else if (I->op == AGX_OPCODE_STACK_LOAD) {
            EXPECT_EQ(I->mask, 1u);
            if (I->format == AGX_FORMAT_I32) {
               i32_loads++;
               EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
               EXPECT_EQ(I->dest[0].value & 1u, 0u);
               EXPECT_EQ(I->src[0].value & 3u, 0u);
            } else {
               EXPECT_EQ(I->format, AGX_FORMAT_I16);
               i16_loads++;
            }
         }
      }

      /* Stores: 2 from h4 + 1 widened scalar pair + 1 existing I32 = 4 I32,
       *         2 from odd-reg negative pair = 2 I16.
       * Loads:  1 middle pair from odd h4 + 1 widened scalar pair = 2 I32,
       *         2 edges from odd h4 + 2 from 2-mod-4 negative pair = 4 I16. */
      EXPECT_EQ(i32_stores, 4u);
      EXPECT_EQ(i16_stores, 2u);
      EXPECT_EQ(i32_loads, 2u);
      EXPECT_EQ(i16_loads, 4u);

      /* Full AGX3B/AGX3C/AGX3D binary packing must accept every widened op. */
      struct util_dynarray binary = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &binary))
         << "AGX3 pack failed: " << agx3_last_pack_refusal();
      ASSERT_GT(binary.size, 0u);

      /* First encoded instruction is the widened W32 store of (r3w=6, off=12). */
      const uint8_t *code = (const uint8_t *)binary.data;
      agx3_static_spill_store_desc first_store = {};
      size_t first_len = 0;
      for (size_t len : {10u, 8u, 6u, 4u}) {
         if (len <= binary.size &&
             agx3_static_spill_decode_store(key.dev.encoding, code, len,
                                            &first_store)) {
            first_len = len;
            break;
         }
      }
      ASSERT_GT(first_len, 0u);
      EXPECT_EQ(first_store.width, AGX3_MEM_W32);
      EXPECT_EQ(first_store.src, 6u);
      EXPECT_EQ(first_store.tps_half, 6u);

      util_dynarray_fini(&binary);
      ralloc_free(mem);
   }
}

static void
build_live_rcp_chain(agx_builder *b, unsigned count)
{
   std::vector<agx_index> vals(count);
   agx_index seed = agx_uniform(0, AGX_SIZE_32);
   for (unsigned i = 0; i < count; ++i) {
      vals[i] = agx_rcp(b, seed);
      seed = vals[i];
   }
   for (unsigned i = 0; i < count; ++i)
      agx_unit_test(b, vals[i]);
}

TEST(SpillSlots, LargeSpillFrameHonorsLaunchCeiling)
{
   struct Case {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      mesa_shader_stage stage;
      uint32_t max_scratch_B;
      bool expect_success;
   };

   const Case cases[] = {
      /* AGX2 defaults to AGX2_MAX_SPILL_SLOTS (4096 B) when max_scratch_B is
       * unset or explicitly capped at 4 KiB, and admits up to 16 KiB when the
       * driver sets max_scratch_B (e.g. Vulkan GS raster replays). */
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE, 0, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_VERTEX,
       AGX3_G17P_MAX_SPILL_B, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_VERTEX,
       2u * AGX_NUM_MODELED_REGS, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE,
       2u * AGX_NUM_MODELED_REGS, true},
      /* Graphics with the default or legacy launch limits is capped at 4 KiB. */
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_VERTEX, 0, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_FRAGMENT,
       AGX3_G17P_MAX_SPILL_B, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_VERTEX, 0, false},
      /* HAL300 hardware vertex launches can publish the full linked TPS
       * frame through render resources, including for a GS raster replay. */
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_VERTEX,
       2u * AGX_NUM_MODELED_REGS, true},
      /* AGX3 CDM stages (compute / GS) admit > 4 KiB up to 16 KiB in RA. */
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_GEOMETRY,
       AGX3_G17P_MAX_COMPUTE_SPILL_B, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_COMPUTE,
       AGX3_G17P_MAX_COMPUTE_SPILL_B, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE, 1u << 16,
       true},
   };

   /* Keep 2400 16-bit halves (> 4096 B) simultaneously live across non-remat
    * instructions so RA must allocate spill slots above the 2048-half
    * (4096 B) boundary. */
   constexpr unsigned N = 1200;

   for (const Case &c : cases) {
      SCOPED_TRACE(c.chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = c.enc;
      key.dev.chip = c.chip;
      key.has_scratch = true;
      key.max_scratch_B = c.max_scratch_B;
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = c.stage;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = c.stage;

      build_live_rcp_chain(b, N);

      agx_ra(b->shader);
      if (c.expect_success) {
         EXPECT_FALSE(b->shader->ra_failed);
         EXPECT_FALSE(b->shader->ra_mem_exhausted);
         EXPECT_GT(b->shader->scratch_size_B, AGX3_G17P_MAX_SPILL_B);
         EXPECT_LE(b->shader->scratch_size_B, AGX_NUM_MODELED_REGS * 2u);
      } else {
         EXPECT_TRUE(b->shader->ra_failed);
         EXPECT_TRUE(b->shader->ra_mem_exhausted);
      }
      ralloc_free(mem);
   }
}

TEST(SpillSlots, SpillSlotExhaustionFailsClosedWithEarlyKill)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   key.max_scratch_B = AGX3_G17P_MAX_COMPUTE_SPILL_B;
   struct agx_shader_info out = {};
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   /* Exceed AGX_NUM_MODELED_REGS in RA_MEM while spilling killed GPR sources:
    * must fail closed with ra_failed + ra_mem_exhausted instead of tripping
    * early-kill asserts or falling through into GPR live-range splitting. */
   constexpr unsigned N = AGX_NUM_MODELED_REGS / 2 + 128;
   build_live_rcp_chain(b, N);

   agx_ra(b->shader);
   EXPECT_TRUE(b->shader->ra_failed);
   EXPECT_TRUE(b->shader->ra_mem_exhausted);
   ralloc_free(mem);
}

TEST(SpillSlots, HighSlotEncodeRoundTripAGX3AndAGX2)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } agx3_targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   };
   const unsigned tps_halves[] = {2048u, 4096u, 8190u};
   const enum agx_size sizes[] = {AGX_SIZE_16, AGX_SIZE_32};

   for (const auto &target : agx3_targets) {
      for (unsigned tps_half : tps_halves) {
         for (enum agx_size size : sizes) {
            SCOPED_TRACE(tps_half);
            void *mem = ralloc_context(NULL);
            agx_builder *b = agx_test_builder(mem);
            agx_shader_key key = {};
            key.dev.encoding = target.enc;
            key.dev.chip = target.chip;
            key.has_scratch = true;
            key.max_scratch_B = AGX3_G17P_MAX_COMPUTE_SPILL_B;
            struct agx_shader_info out = {};
            b->shader->key = &key;
            b->shader->out = &out;
            b->shader->stage = MESA_SHADER_COMPUTE;
            b->shader->scratch_size_B = AGX_NUM_MODELED_REGS * 2u;

            agx_index src_gpr = agx_register(4, size);
            agx_index dst_gpr = agx_register(8, size);
            agx_index slot = agx_memory_register(tps_half, size);
            agx_mov_to(b, slot, src_gpr);
            agx_mov_to(b, dst_gpr, slot);
            agx_stop(b);

            agx_lower_spill(b->shader);
            agx3_split_vector_stack_access(b->shader);

            struct util_dynarray binary = UTIL_DYNARRAY_INIT;
            ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
            ASSERT_GE(binary.size, 12u);

            const uint8_t *code = (const uint8_t *)binary.data;
            agx3_static_spill_store_desc store = {};
            size_t store_len = 0;
            for (size_t len : {10u, 8u, 6u, 4u}) {
               if (len <= binary.size &&
                   agx3_static_spill_decode_store(target.enc, code, len,
                                                  &store)) {
                  store_len = len;
                  break;
               }
            }
            ASSERT_GT(store_len, 0u);
            EXPECT_EQ(store.tps_half, tps_half);
            EXPECT_EQ(store.src, 4u);
            EXPECT_EQ(store.width,
                      size == AGX_SIZE_16 ? AGX3_MEM_W16 : AGX3_MEM_W32);

            agx3_static_spill_load_desc load = {};
            size_t load_len = 0;
            for (size_t len : {10u, 8u, 6u, 4u}) {
               if (store_len + len <= binary.size &&
                   agx3_static_spill_decode_load(target.enc, code + store_len,
                                                 len, &load)) {
                  load_len = len;
                  break;
               }
            }
            ASSERT_GT(load_len, 0u);
            EXPECT_EQ(load.tps_half, tps_half);
            EXPECT_EQ(load.dest, 8u);
            EXPECT_EQ(load.width,
                      size == AGX_SIZE_16 ? AGX3_MEM_W16 : AGX3_MEM_W32);

            util_dynarray_fini(&binary);
            ralloc_free(mem);
         }
      }
   }

   /* Verify AGX2 stack_store/stack_load immediate packing handles offsets
    * >= 4096 bytes cleanly (16-bit immediate field) up to the modeled
    * spill-slot ceiling. */
   for (unsigned tps_half : {2048u, 8190u}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = AGX_CHIP_G13G;
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->scratch_size_B = AGX_NUM_MODELED_REGS * 2u;

      agx_index slot = agx_memory_register(tps_half, AGX_SIZE_32);
      agx_mov_to(b, slot, agx_register(4, AGX_SIZE_32));
      agx_mov_to(b, agx_register(8, AGX_SIZE_32), slot);
      agx_stop(b);

      agx_lower_spill(b->shader);

      struct util_dynarray binary = UTIL_DYNARRAY_INIT;
      agx_pack_binary(b->shader, &binary);
      ASSERT_GE(binary.size, 16u);

      char *disasm = NULL;
      size_t disasm_len = 0;
      FILE *fp = open_memstream(&disasm, &disasm_len);
      ASSERT_NE(fp, nullptr);
      signed store_bytes = agx2_disassemble_instr(
         (BITSET_WORD *)binary.data, fp, 0, binary.size, false);
      ASSERT_GT(store_bytes, 0);
      signed load_bytes = agx2_disassemble_instr(
         (BITSET_WORD *)((uint8_t *)binary.data + store_bytes), fp, 0,
         binary.size - store_bytes, false);
      ASSERT_GT(load_bytes, 0);
      fclose(fp);

      char expected_offs[32];
      snprintf(expected_offs, sizeof(expected_offs), "%u", tps_half * 2u);
      ASSERT_NE(disasm, nullptr);
      EXPECT_NE(strstr(disasm, "stack_store"), nullptr);
      EXPECT_NE(strstr(disasm, "stack_load"), nullptr);
      EXPECT_NE(strstr(disasm, expected_offs), nullptr);

      free(disasm);
      util_dynarray_fini(&binary);
      ralloc_free(mem);
   }
}

TEST(SpillSlots, FullCompileRefusesOnRaMemExhaustion)
{
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "ra_mem_exhaust");
   nb.shader->info.internal = false;
   nir_def *addr = nir_load_preamble(&nb, 1, 64, .base = 0);
   nir_def *seed = nir_load_global(&nb, 1, 32, addr, .align_mul = 4);

   /* 2600 simultaneously-live 32-bit values exceed a 4096-byte spill ceiling
    * and force RA_MEM exhaustion; agx_compile_shader_nir must refuse cleanly
    * without retrying GPR budget cuts or hitting early-kill asserts. */
   constexpr unsigned N = 2600;
   std::vector<nir_def *> vals(N);
   nir_def *cur = seed;
   for (unsigned i = 0; i < N; ++i) {
      cur = nir_fadd(&nb, nir_frcp(&nb, cur), seed);
      vals[i] = cur;
   }
   nir_def *acc = vals[N - 1];
   for (int i = N - 2; i >= 0; --i)
      acc = nir_fadd(&nb, acc, vals[i]);
   nir_store_global(&nb, acc, addr, .align_mul = 4);
   agx_preprocess_nir(nb.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   key.max_scratch_B = AGX3_G17P_MAX_SPILL_B;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   EXPECT_FALSE(agx_compile_shader_nir(nb.shader, &key, &part));
   free(part.binary);
   ralloc_free(nb.shader);
}

TEST(SpillSlots, FullCompileAtomicReturnRespectsTargetCeiling)
{
   glsl_type_singleton_init_or_ref();
   for (bool allow_cdm : {false, true}) {
      SCOPED_TRACE(allow_cdm);
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "atomic_return_ceiling");
      nb.shader->info.internal = false;

      nir_def *addr = nir_load_preamble(&nb, 1, 64, .base = 0);
      nir_def *val = nir_load_preamble(&nb, 1, 32, .base = 4);
      nir_def *old = nir_global_atomic(&nb, 32, addr, val,
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *loaded = nir_load_scratch(&nb, 1, 32, nir_imm_int(&nb, 0),
                                         .align_mul = 4);
      nir_store_global(&nb, nir_iadd(&nb, old, loaded), addr, .align_mul = 4);
      agx_preprocess_nir(nb.shader);
      nb.shader->scratch_size = AGX3_G17P_MAX_SPILL_B;

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = true;
      key.max_scratch_B = allow_cdm ? AGX3_G17P_MAX_COMPUTE_SPILL_B : 0;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(nb.shader, &key, &part);
      if (allow_cdm) {
         EXPECT_TRUE(ok);
         EXPECT_EQ(part.info.scratch_size, AGX3_G17P_MAX_SPILL_B);
         EXPECT_EQ(part.info.agx3_spectpr_scratch_size,
                   AGX3_G17P_MAX_SPILL_B + 16u);
      } else {
         /* 4096 B NIR scratch + 16 B returned-atomic reservation = 4112 B,
          * which exceeds the 4096 B graphics/default ceiling. */
         EXPECT_FALSE(ok);
      }

      free(part.binary);
      ralloc_free(nb.shader);
   }
   glsl_type_singleton_decref();
}

TEST(SpillSlots, AtomicReturnAbiScratchDoesNotBlockZeroSpillOccupancyHelpers)
{
   /* AGX3B reserves 16 bytes in agx3_spectpr_scratch_size when a shader
    * consumes a device atomic's return value. That fixed ABI slot is not
    * allocator-created spill traffic and must not block zero-spill occupancy
    * retries. */
   struct agx_shader_info base = {};
   base.nr_gprs = 136;
   base.agx3_spectpr_scratch_size = 16;
   base.stats.instrs = 1000;
   base.stats.native = 1000;

   struct agx_shader_info cand = base;
   cand.nr_gprs = 128;
   cand.stats.instrs = 1010;
   cand.stats.native = 1010;

   EXPECT_TRUE(agx3b_should_try_cliff_rescue(&base));
   EXPECT_TRUE(agx3b_cliff_unhoist_better(&base, &cand));
   EXPECT_TRUE(agx_m5_sampled_sched_better(&base, &cand));
   EXPECT_TRUE(agx_m5_fragment_remat_better(&base, &cand));

   /* Real spill scratch still disqualifies zero-spill helpers even when
    * agx3_spectpr_scratch_size is also populated. */
   struct agx_shader_info spilled = cand;
   spilled.scratch_size = 4;
   spilled.agx3_spectpr_scratch_size = 20;
   EXPECT_FALSE(agx3b_should_try_cliff_rescue(&spilled));
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &spilled));
   EXPECT_FALSE(agx_m5_sampled_sched_better(&base, &spilled));
   EXPECT_FALSE(agx_m5_fragment_remat_better(&base, &spilled));
}

TEST(SpillSlots, FullCompileAtomicReturnRetainsZeroSpillOccupancyLift)
{
   glsl_type_singleton_init_or_ref();
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "atomic_return_occ_lift");
   nb.shader->info.internal = false;
   nb.shader->info.workgroup_size[0] = 64;
   nb.shader->info.workgroup_size[1] = 1;
   nb.shader->info.workgroup_size[2] = 1;

   nir_def *addr = nir_load_preamble(&nb, 1, 64, .base = 0);
   nir_def *lid = nir_channel(&nb, nir_load_local_invocation_id(&nb), 0);
   nir_def *x = nir_u2f32(&nb, lid);

   /* Build a live set of 54 32-bit values (108 halves > 104-half max-occ tier),
    * where part of the set is cheap rematerializable ALU from x, plus a
    * returned global atomic so AGX3B populates agx3_spectpr_scratch_size = 16. */
   nir_def *old = nir_global_atomic(&nb, 32, addr, lid,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_def *vals[54];
   for (unsigned i = 0; i < 40; ++i) {
      nir_def *off = nir_iadd_imm(&nb, nir_imul_imm(&nb, lid, 4u), i * 256u);
      vals[i] = nir_load_global(&nb, 1, 32,
                                nir_iadd(&nb, addr, nir_u2u64(&nb, off)),
                                .align_mul = 4);
   }
   for (unsigned i = 40; i < 54; ++i)
      vals[i] = nir_fadd_imm(&nb, x, (double)(i + 1) * 0.25);

   nir_def *acc = nir_u2f32(&nb, old);
   for (unsigned i = 0; i < 54; ++i)
      acc = nir_fadd(&nb, acc, vals[i]);
   nir_store_global(&nb, acc, addr, .align_mul = 4);
   agx_preprocess_nir(nb.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   key.has_scratch = true;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_EQ(part.info.agx3_spectpr_scratch_size, 16u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_LE(part.info.nr_gprs, 104u);

   free(part.binary);
   ralloc_free(nb.shader);
   glsl_type_singleton_decref();
}

TEST(SpillSlots, RaMemBoundReservesAtomicReturnAndG18GAlignment)
{
   /* AGX3B returned atomic reserves 16 bytes above align(scratch_size_B, 4).
    * With 4080 bytes of scratch and max_scratch_B = 4096, zero spill slots
    * remain so any spill must fail closed with ra_mem_exhausted. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = true;
      key.max_scratch_B = AGX3_G17P_MAX_SPILL_B;
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->scratch_size_B = AGX3_G17P_MAX_SPILL_B - 16u;

      agx_index addr = agx_mov(b, agx_uniform(0, AGX_SIZE_64));
      agx_index val = agx_mov(b, agx_uniform(4, AGX_SIZE_32));
      agx_index old = agx_atomic(b, val, addr, agx_immediate(0),
                                 AGX_ATOMIC_OPC_ADD);
      agx_unit_test(b, old);
      build_live_rcp_chain(b, 200);

      agx_ra(b->shader);
      EXPECT_TRUE(b->shader->ra_failed);
      EXPECT_TRUE(b->shader->ra_mem_exhausted);
      ralloc_free(mem);
   }

   /* G18G aligns its published TPS frame to 16 bytes: under a 4088-byte limit,
    * max aligned frame is 4080, so 4080 bytes of scratch leave 0 spill slots. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.has_scratch = true;
      key.max_scratch_B = 4088u;
      struct agx_shader_info out = {};
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->scratch_size_B = 4080u;

      build_live_rcp_chain(b, 200);

      agx_ra(b->shader);
      EXPECT_TRUE(b->shader->ra_failed);
      EXPECT_TRUE(b->shader->ra_mem_exhausted);
      ralloc_free(mem);
   }
}

class Agx3SpillConstantPhi : public testing::Test {
protected:
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   Agx3SpillConstantPhi() {
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      b->shader->key = &key;
   }
   ~Agx3SpillConstantPhi() { ralloc_free(mem); }
   agx_index literal(uint64_t bits, enum agx_size size = AGX_SIZE_32) {
      agx_index x = agx_temp(b->shader, size);
      agx_mov_imm_to(b, x, bits);
      return x;
   }
   void join() { b->cursor = agx_after_block(agx_test_block(b->shader)); }
   agx_instr *phi(agx_index x, agx_index y, agx_index dest) {
      agx_instr *I = agx_phi_to(b, dest, 2);
      I->src[0] = x; I->src[1] = y;
      return I;
   }
   agx_instr *definition(agx_index x) {
      agx_foreach_instr_global(b->shader, I) {
         if (I->nr_dests == 1 && agx_is_equiv(I->dest[0], x)) return I;
      }
      return nullptr;
   }
};

TEST_F(Agx3SpillConstantPhi, SameLiteralCopiesJoin)
{
   agx_index x = literal(0x3f800000), y = literal(0x3f800000);
   agx_index copy = agx_mov(b, x);
   join();
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   phi(copy, y, out);
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   ASSERT_EQ(definition(out)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(out)->imm, 0x3f800000u);
}

TEST_F(Agx3SpillConstantPhi, GroundedLoopWebPreservesLiteralPayload)
{
   agx_index root = literal(0x7fc01234);
   join();
   agx_index a = agx_temp(b->shader, AGX_SIZE_32);
   agx_index c = agx_temp(b->shader, AGX_SIZE_32);
   phi(root, c, a); phi(root, a, c);
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(a)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(c)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(a)->imm, 0x7fc01234u);
   EXPECT_EQ(definition(c)->imm, 0x7fc01234u);
}

TEST_F(Agx3SpillConstantPhi, ChangingLoopInputRemainsPhi)
{
   agx_index zero = literal(0), one = literal(1);
   join();
   agx_index a = agx_temp(b->shader, AGX_SIZE_32);
   agx_index c = agx_temp(b->shader, AGX_SIZE_32);
   phi(zero, c, a); phi(one, a, c);
   EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(a)->op, AGX_OPCODE_PHI);
   EXPECT_EQ(definition(c)->op, AGX_OPCODE_PHI);
}

TEST_F(Agx3SpillConstantPhi, RootFreeCycleCannotBorrowAnotherRootsValue)
{
   agx_index root = literal(1);
   join();
   agx_index a = agx_temp(b->shader, AGX_SIZE_32);
   agx_index c = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   phi(c, c, a); phi(a, a, c); phi(root, a, out);
   EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(out)->op, AGX_OPCODE_PHI);
}

TEST_F(Agx3SpillConstantPhi, RejectsUnprovenOrModifiedSources)
{
   for (unsigned mode = 0; mode < 9; ++mode) {
      agx_builder *old = b;
      b = agx_test_builder(mem); b->shader->key = &key;
      agx_index root = literal(1), other = root;
      switch (mode) {
      case 0: other.abs = true; break;
      case 1: other.neg = true; break;
      case 2: other.memory = true; break;
      case 3: other.size = AGX_SIZE_16; break;
      case 4: other.channels_m1 = 1; break;
      case 5: other = agx_uniform(2, AGX_SIZE_32); break;
      case 6: other = agx_register(2, AGX_SIZE_32); break;
      case 7: other = agx_immediate(1); break;
      case 8: other = agx_undef(AGX_SIZE_32); break;
      }
      join();
      agx_index out = agx_temp(b->shader, AGX_SIZE_32);
      phi(root, other, out);
      EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
      EXPECT_EQ(definition(out)->op, AGX_OPCODE_PHI);
      b = old;
   }
}

TEST_F(Agx3SpillConstantPhi, LiteralWidthsAndSignedZeroBits)
{
   agx_index zero = literal(0), negzero = literal(0x80000000);
   agx_index short1 = literal(0x10001, AGX_SIZE_16);
   agx_index short2 = literal(1, AGX_SIZE_16);
   join();
   agx_index wide = agx_temp(b->shader, AGX_SIZE_32);
   agx_index narrow = agx_temp(b->shader, AGX_SIZE_16);
   phi(zero, negzero, wide); phi(short1, short2, narrow);
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(wide)->op, AGX_OPCODE_PHI);
   EXPECT_EQ(definition(narrow)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(narrow)->imm, 1u);
}

TEST_F(Agx3SpillConstantPhi, PreservesParallelPhiPrefix)
{
   agx_index zero = literal(0), one = literal(1);
   join();
   agx_index folded = agx_temp(b->shader, AGX_SIZE_32);
   agx_index varying = agx_temp(b->shader, AGX_SIZE_32);
   phi(zero, zero, folded); phi(zero, one, varying);
   agx_index result = agx_iadd(b, folded, varying, 0);
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(varying)->op, AGX_OPCODE_PHI);
   EXPECT_EQ(definition(folded)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(result)->op, AGX_OPCODE_IADD);
   bool body = false;
   agx_foreach_block(b->shader, block) {
      body = false;
      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_PHI) body = true;
         else EXPECT_FALSE(body);
      }
   }
}

TEST_F(Agx3SpillConstantPhi, FoldsOnAgx2AndAgx3WhilePreambleUnchanged)
{
   agx_index root = literal(1); join();
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   phi(root, root, out);

   b->shader->is_preamble = true;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   EXPECT_FALSE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(out)->op, AGX_OPCODE_PHI);

   b->shader->is_preamble = false;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(out)->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(definition(out)->imm, 1u);
}

TEST_F(Agx3SpillConstantPhi, SameUniformAndGetSrCopiesJoin)
{
   /* Identical immutable uniform copies and GET_SR copies fold like literals,
    * while distinct uniforms/SRs or shaders with uniform stores remain PHIs. */
   agx_index u0 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index u1 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index u_other = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
   agx_index sr0 = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sr1 = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sr_other = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_Y);
   join();
   agx_index out_u = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out_u_diff = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out_sr = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out_sr_diff = agx_temp(b->shader, AGX_SIZE_32);
   phi(u0, u1, out_u);
   phi(u0, u_other, out_u_diff);
   phi(sr0, sr1, out_sr);
   phi(sr0, sr_other, out_sr_diff);

   /* When uniforms_written is set, uniform PHIs must not fold (only GET_SR). */
   b->shader->uniforms_written = true;
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   EXPECT_EQ(definition(out_u)->op, AGX_OPCODE_PHI);
   EXPECT_EQ(definition(out_u_diff)->op, AGX_OPCODE_PHI);
   ASSERT_EQ(definition(out_sr)->op, AGX_OPCODE_GET_SR);
   EXPECT_EQ(definition(out_sr)->sr, AGX_SR_THREAD_POSITION_IN_GRID_X);
   EXPECT_EQ(definition(out_sr_diff)->op, AGX_OPCODE_PHI);

   /* Without uniform writes, identical uniform copies fold cleanly. */
   b->shader->uniforms_written = false;
   ASSERT_TRUE(agx_fold_agx3_spill_constant_phis(b->shader));
   ASSERT_EQ(definition(out_u)->op, AGX_OPCODE_MOV);
   EXPECT_EQ(definition(out_u)->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(definition(out_u)->src[0].value, 8u);
   EXPECT_EQ(definition(out_u_diff)->op, AGX_OPCODE_PHI);
}

TEST(SpillSlots, Agx2SpillBoundHonorsImmediateOffsetCeiling)
{
   /* AGX2 stack_load/stack_store immediate byte offsets are 16-bit (< 64 KiB).
    * When NIR scratch (scratch_size_B) already consumes >= 64 KiB, RA_MEM must
    * fail closed instead of emitting an out-of-range stack immediate. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   key.has_scratch = true;
   key.max_scratch_B = 2u * AGX_NUM_MODELED_REGS;
   struct agx_shader_info out = {};
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_VERTEX;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_VERTEX;
   b->shader->scratch_size_B = 0x10000u;

   build_live_rcp_chain(b, 200);

   agx_ra(b->shader);
   EXPECT_TRUE(b->shader->ra_failed);
   EXPECT_TRUE(b->shader->ra_mem_exhausted);
   ralloc_free(mem);
}

TEST_F(LowerSpill, Agx3bScheduleStaticFillsComputeFragmentVertex)
{
   /* Verify agx3_schedule_static_fills hoists independent static STACK_LOADs
    * above scalar FP ALU while respecting memory, register-overlap, and
    * tex-coord-stage boundaries, and packs cleanly on AGX3B for CS/FS/VS. */
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      void *lmem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = true;

      agx_builder *b = agx_test_builder(lmem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->stage = stage;
      ctx->scratch_size_B = 16;
      ctx->max_reg = 15;

      agx_index x = agx_register(6, AGX_SIZE_32);
      agx_index y = agx_register(8, AGX_SIZE_32);
      agx_index z = agx_register(10, AGX_SIZE_32);
      agx_index wx_r = agx_register(0, AGX_SIZE_32);

      auto *store = agx_stack_store(b, y, agx_immediate(4), i32, scalar);
      auto *add = agx_fadd_to(b, y, y, wx_r);
      auto *mul = agx_fmul_to(b, z, y, wx_r);
      auto *load = agx_stack_load_to(b, x, agx_immediate(4), i32, scalar);
      auto *use = agx_ffma_to(b, y, x, wx_r, y);

      /* A tex-coord-staged ALU must act as a barrier for static fill motion. */
      auto *tc = agx_fadd_to(b, z, z, wx_r);
      tc->agx3_tex_coord_stage = true;
      auto *load_after_tc =
         agx_stack_load_to(b, x, agx_immediate(8), i32, scalar);
      agx_fadd_to(b, y, x, y);
      agx_stop(b);

      agx3_schedule_static_fills(ctx);

      /* First static fill hoists above add+mul right after store. */
      EXPECT_EQ(store->link.next, &load->link);
      EXPECT_EQ(load->link.next, &add->link);
      EXPECT_EQ(add->link.next, &mul->link);
      EXPECT_EQ(mul->link.next, &use->link);
      /* Second static fill must NOT cross the tex-coord-staged ALU. */
      EXPECT_EQ(tc->link.next, &load_after_tc->link);

      /* Verify AGX3B register-cache hints and native binary packing succeed. */
      tc->agx3_tex_coord_stage = false;
      agx_opt_register_cache(ctx);
      util_dynarray binary;
      util_dynarray_init(&binary, lmem);
      EXPECT_TRUE(agx3_pack_binary(ctx, &binary));
      EXPECT_GT(binary.size, 0u);

      ralloc_free(lmem);
   }
}

TEST_F(LowerSpill, Agx3bScheduleStaticFillsWideScalarAluWindow)
{
   void *lmem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(lmem);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->scratch_size_B = 16;
   ctx->max_reg = 15;

   agx_index x = agx_register(6, AGX_SIZE_32);
   agx_index y = agx_register(8, AGX_SIZE_32);
   agx_index z = agx_register(10, AGX_SIZE_32);
   agx_index w = agx_register(12, AGX_SIZE_32);

   auto *store = agx_stack_store(b, y, agx_immediate(4), i32, scalar);
   /* 37th instruction before load: stays above the 36-op hoist window. */
   auto *op0 = agx_fadd_to(b, y, y, w);
   /* 36 pure side-effect-free scalar/SFU ALU instructions. */
   auto *op1 = agx_mov_imm_to(b, z, 7);
   agx_mov_to(b, y, z);
   agx_iadd_to(b, y, y, w, 0);
   agx_imad_to(b, z, y, w, z, 0);
   agx_bitop_to(b, y, y, z, 0x6);
   agx_bfi_to(b, z, agx_immediate(0), y, z, 0x10);
   agx_bfeil_to(b, y, y, z, agx_immediate(0), 0x8);
   agx_extr_to(b, z, y, z, agx_immediate(4), 0x0);
   agx_asr_to(b, y, z, agx_immediate(2));
   agx_icmpsel_to(b, z, y, w, y, z, AGX_ICOND_UEQ);
   agx_fcmpsel_to(b, y, y, w, y, z, AGX_FCOND_LT);
   agx_convert_to(b, z, agx_immediate(AGX_CONVERT_F_TO_S32), y, AGX_ROUND_RTZ);
   agx_fadd_to(b, y, y, w);
   agx_fmul_to(b, z, y, w);
   agx_ffma_to(b, y, y, z, w);
   agx_iadd_to(b, z, z, y, 0);
   agx_rcp_to(b, y, z);
   agx_rsqrt_to(b, z, y);
   agx_srsqrt_to(b, y, z);
   agx_log2_to(b, z, y);
   agx_exp2_to(b, y, z);
   agx_sinc_agx3_to(b, z, y);
   agx_signext_to(b, y, z);
   agx_not_to(b, z, y);
   agx_popcount_to(b, y, z);
   agx_ffs_to(b, z, y);
   agx_get_sr_to(b, y, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_floor_to(b, z, y);
   agx_ceil_to(b, y, z);
   agx_trunc_to(b, z, y);
   agx_roundeven_to(b, y, z);
   agx_fadd_to(b, z, y, w);
   agx_fmul_to(b, y, z, w);
   agx_ffma_to(b, z, y, w, z);
   agx_iadd_to(b, y, z, w, 0);
   agx_iadd_to(b, z, z, y, 0);

   auto *load = agx_stack_load_to(b, x, agx_immediate(4), i32, scalar);
   agx_fadd_to(b, y, x, z);
   agx_stop(b);

   agx3_schedule_static_fills(ctx);

   /* Hoists across all 36 pure scalar/SFU ALU ops, stopping after op0. */
   EXPECT_EQ(store->link.next, &op0->link);
   EXPECT_EQ(op0->link.next, &load->link);
   EXPECT_EQ(load->link.next, &op1->link);

   ralloc_free(lmem);
}

TEST_F(LowerSpill, Agx3bScheduleStaticFillsCrossesSfuDisjointStackAndAsyncReads)
{
   void *lmem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(lmem);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->scratch_size_B = 32;
   ctx->max_reg = 31;

   agx_index x = agx_register(6, AGX_SIZE_32);
   agx_index y = agx_register(8, AGX_SIZE_32);
   agx_index z = agx_register(10, AGX_SIZE_32);
   agx_index coord = agx_register(12, AGX_SIZE_32);
   coord.channels_m1 = 1;
   agx_index tex_dst = agx_register(16, AGX_SIZE_32);
   tex_dst.channels_m1 = 3;
   agx_index base = agx_uniform(0, AGX_SIZE_64);

   /* Same-slot store acts as the upper anchor for the fill of [4, 8). */
   auto *same_store = agx_stack_store(b, y, agx_immediate(4), i32, scalar);
   /* Disjoint constant-offset stack store [8, 12) and pinned stack load [12, 16). */
   auto *disjoint_store = agx_stack_store(b, y, agx_immediate(8), i32, scalar);
   auto *pin_store = agx_stack_store(b, z, agx_immediate(12), i32, scalar);
   auto *disjoint_load = agx_stack_load_to(b, z, agx_immediate(12), i32, scalar);
   /* Multi-cycle SFU ops. */
   auto *rsqrt_op = agx_rsqrt_to(b, y, y);
   auto *rcp_op = agx_rcp_to(b, z, z);
   /* Disjoint-address-space async reads: device_load, texture_sample, local_load. */
   auto *dev_ld = agx_device_load_to(b, y, base, agx_immediate(0),
                                     AGX_FORMAT_I32, 1, 0, false);
   auto *tex = agx_texture_sample_to(
      b, tex_dst, coord, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0,
      false, false, false, AGX_GATHER_NONE, false);
   tex->mask = 15;
   auto *loc_ld = agx_local_load_to(b, z, agx_immediate(0), agx_immediate(0),
                                    AGX_FORMAT_I32, 1);

   auto *fill = agx_stack_load_to(b, x, agx_immediate(4), i32, scalar);
   auto *use = agx_fadd_to(b, y, x, z);
   agx_stop(b);

   agx3_schedule_static_fills(ctx);

   /* fill [4, 8) hoists past local_load, texture_sample, device_load, SFUs,
    * disjoint stack load/stores, and stops strictly after same_store [4, 8). */
   EXPECT_EQ(same_store->link.next, &fill->link);
   EXPECT_EQ(fill->link.next, &disjoint_store->link);
   EXPECT_EQ(disjoint_store->link.next, &pin_store->link);
   EXPECT_EQ(pin_store->link.next, &disjoint_load->link);
   EXPECT_EQ(disjoint_load->link.next, &rsqrt_op->link);
   EXPECT_EQ(rsqrt_op->link.next, &rcp_op->link);
   EXPECT_EQ(rcp_op->link.next, &dev_ld->link);
   EXPECT_EQ(dev_ld->link.next, &tex->link);
   EXPECT_EQ(tex->link.next, &loc_ld->link);
   EXPECT_EQ(loc_ld->link.next, &use->link);

   /* Verify AGX3B register-cache hints and native binary packing succeed. */
   agx_opt_register_cache(ctx);
   util_dynarray binary;
   util_dynarray_init(&binary, lmem);
   EXPECT_TRUE(agx3_pack_binary(ctx, &binary));
   EXPECT_GT(binary.size, 0u);

   ralloc_free(lmem);
}

TEST_F(LowerSpill, Agx3bScheduleStaticFillsBlocksStackAliasAndAsyncHazards)
{
   void *lmem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(lmem);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->scratch_size_B = 64;
   ctx->max_reg = 31;

   agx_index r6_32 = agx_register(6, AGX_SIZE_32);
   agx_index r8_32 = agx_register(8, AGX_SIZE_32);
   agx_index r8_16 = agx_register(8, AGX_SIZE_16);
   agx_index r10_32 = agx_register(10, AGX_SIZE_32);
   agx_index r12_vec2 = agx_register(12, AGX_SIZE_32);
   r12_vec2.channels_m1 = 1;
   agx_index r6_vec4 = agx_register(4, AGX_SIZE_32);
   r6_vec4.channels_m1 = 3;
   agx_index coord = agx_register(16, AGX_SIZE_32);
   coord.channels_m1 = 1;
   agx_index base = agx_uniform(0, AGX_SIZE_64);

   /* 1. Partial byte-range overlap: 16-bit store to [6, 8) overlaps 32-bit fill [4, 8). */
   auto *partial_st = agx_stack_store(b, r8_16, agx_immediate(6), AGX_FORMAT_I16, 1);
   auto *l1 = agx_stack_load_to(b, r6_32, agx_immediate(4), i32, scalar);

   /* 2. Vector store [0, 8) overlaps 32-bit fill [4, 8). */
   auto *vec_st = agx_stack_store(b, r12_vec2, agx_immediate(0), i32, 0x3);
   auto *l2 = agx_stack_load_to(b, r6_32, agx_immediate(4), i32, scalar);

   /* 3. Dynamic register-offset stack store must block hoisting. */
   auto *dyn_st = agx_stack_store(b, r8_32, r10_32, i32, scalar);
   auto *l3 = agx_stack_load_to(b, r6_32, agx_immediate(16), i32, scalar);

   /* 4. Disjoint stack store with WAR register hazard on r6_32 must block hoisting. */
   auto *war_st = agx_stack_store(b, r6_32, agx_immediate(24), i32, scalar);
   auto *l4 = agx_stack_load_to(b, r6_32, agx_immediate(16), i32, scalar);

   /* 5. DEVICE_LOAD with WAW overlap on r6_32 (inside vec4 r4..r11) must block. */
   auto *dev_waw = agx_device_load_to(b, r6_vec4, base, agx_immediate(0),
                                      AGX_FORMAT_I32, 0xf, 0, false);
   auto *l5 = agx_stack_load_to(b, r6_32, agx_immediate(20), i32, scalar);

   /* 6. DEVICE_LOAD with WAR overlap on index register r6_32 must block. */
   auto *dev_war = agx_device_load_to(b, r8_32, base, r6_32,
                                      AGX_FORMAT_I32, 1, 0, false);
   auto *l6 = agx_stack_load_to(b, r6_32, agx_immediate(20), i32, scalar);

   /* 7. Staged TEXTURE_SAMPLE must block hoisting. */
   auto *staged_tex = agx_texture_sample_to(
      b, r12_vec2, coord, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0,
      false, false, false, AGX_GATHER_NONE, false);
   staged_tex->mask = 0x3;
   staged_tex->agx3_tex_coords_staged = true;
   auto *l7 = agx_stack_load_to(b, r6_32, agx_immediate(28), i32, scalar);

   /* 8. Threadgroup barrier must block hoisting. */
   auto *bar = agx_threadgroup_barrier(b);
   auto *l8 = agx_stack_load_to(b, r6_32, agx_immediate(32), i32, scalar);

   agx_stop(b);

   agx3_schedule_static_fills(ctx);

   EXPECT_EQ(partial_st->link.next, &l1->link);
   EXPECT_EQ(vec_st->link.next, &l2->link);
   EXPECT_EQ(dyn_st->link.next, &l3->link);
   EXPECT_EQ(war_st->link.next, &l4->link);
   EXPECT_EQ(dev_waw->link.next, &l5->link);
   EXPECT_EQ(dev_war->link.next, &l6->link);
   EXPECT_EQ(staged_tex->link.next, &l7->link);
   EXPECT_EQ(bar->link.next, &l8->link);

   ralloc_free(lmem);
}

TEST_F(LowerSpill, Agx3bScheduleStaticFillsRefusesHazardsAndSideEffects)
{
   void *lmem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(lmem);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_FRAGMENT;
   ctx->scratch_size_B = 32;
   ctx->max_reg = 15;

   agx_index r6_32 = agx_register(6, AGX_SIZE_32);
   agx_index r6h_16 = agx_register(7, AGX_SIZE_16);
   agx_index r8_32 = agx_register(8, AGX_SIZE_32);
   agx_index r10_32 = agx_register(10, AGX_SIZE_32);
   agx_index r0l = agx_register(0, AGX_SIZE_16);

   /* 1. Partial half-register write hazard (r6h overlaps 32-bit r6). */
   auto *w_haz = agx_iadd_to(b, r6h_16, r6h_16, agx_immediate(1), 0);
   auto *l1 = agx_stack_load_to(b, r6_32, agx_immediate(4), i32, scalar);

   /* 2. Partial half-register read hazard (32-bit r6 read overlaps r6h load). */
   auto *r_haz = agx_mov_to(b, r8_32, r6_32);
   auto *l2 = agx_stack_load_to(b, r6h_16, agx_immediate(8), i16, scalar);

   /* 3. Exec-mask r0l write must block hoisting. */
   auto *r0l_wr = agx_mov_imm_to(b, r0l, 0);
   auto *l3 = agx_stack_load_to(b, r10_32, agx_immediate(12), i32, scalar);

   /* 4. Coverage / derivative side-effect op must block hoisting. */
   auto *cov = agx_dfdx_to(b, r8_32, r8_32);
   auto *l4 = agx_stack_load_to(b, r10_32, agx_immediate(16), i32, scalar);

   /* 5. Memory / stack op must block hoisting. */
   auto *mem = agx_stack_store(b, r8_32, agx_immediate(20), i32, scalar);
   auto *l5 = agx_stack_load_to(b, r10_32, agx_immediate(20), i32, scalar);

   agx_stop(b);

   agx3_schedule_static_fills(ctx);

   EXPECT_EQ(w_haz->link.next, &l1->link);
   EXPECT_EQ(r_haz->link.next, &l2->link);
   EXPECT_EQ(r0l_wr->link.next, &l3->link);
   EXPECT_EQ(cov->link.next, &l4->link);
   EXPECT_EQ(mem->link.next, &l5->link);

   ralloc_free(lmem);
}

TEST_F(LowerSpill, SinkFillCrossBlockToTargetEntry)
{
   /* Cross-block sinking moves a cold-branch fill out of the hot predecessor
    * to the entry of the cold target block (before unrelated leading work, NOT
    * sunk onto first_use). */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   b->cursor = agx_after_block(hdr);
   agx_index cond = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index val = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index other = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index mem = agx_temp(ctx, AGX_SIZE_32);
   mem.memory = true;
   agx_mov_to(b, mem, val);

   agx_index filled = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *fill = agx_mov_to(b, filled, mem);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_index lead_val = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *lead_work = agx_fadd_to(b, lead_val, other, agx_immediate_f(2.0f));
   agx_index sum = agx_fadd(b, filled, lead_val);
   agx_unit_test(b, sum);

   b->cursor = agx_after_block(else_blk);
   agx_else_icmp(b, agx_zero(), agx_zero(), 1, AGX_ICOND_UEQ, false, else_blk);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_stop(b);

   agx_spill_sink_fills(ctx);
   agx_validate(ctx, "SinkFillCrossBlockToTargetEntry");

   bool in_hdr = false, in_then = false;
   agx_foreach_instr_in_block(hdr, I)
      in_hdr |= (I == fill);
   agx_foreach_instr_in_block(then_blk, I)
      in_then |= (I == fill);
   EXPECT_FALSE(in_hdr);
   EXPECT_TRUE(in_then);
   /* Placed at entry of then_blk, ahead of lead_work so reload latency hides. */
   EXPECT_EQ(agx_first_instr(then_blk), fill);
   EXPECT_EQ(fill->link.next, &lead_work->link);
}

TEST_F(LowerSpill, SinkFillCrossBlockAfterElseHeader)
{
   /* Sinking into an else block inserts immediately after ELSE_ICMP header
    * and ahead of unrelated leading body instructions. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   agx_block *hdr = agx_start_block(ctx);
   agx_block *then_blk = agx_test_block(ctx);
   agx_block *else_blk = agx_test_block(ctx);
   agx_block *after = agx_test_block(ctx);

   agx_block_add_successor(hdr, then_blk);
   agx_block_add_successor(hdr, else_blk);
   agx_block_add_successor(then_blk, after);
   agx_block_add_successor(else_blk, after);

   b->cursor = agx_after_block(hdr);
   agx_index cond = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index val = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index other = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index mem = agx_temp(ctx, AGX_SIZE_32);
   mem.memory = true;
   agx_mov_to(b, mem, val);

   agx_index filled = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *fill = agx_mov_to(b, filled, mem);
   agx_if_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, else_blk);

   b->cursor = agx_after_block(then_blk);
   agx_unit_test(b, other);

   b->cursor = agx_after_block(else_blk);
   agx_instr *else_hdr =
      agx_else_icmp(b, agx_zero(), agx_zero(), 1, AGX_ICOND_UEQ, false, else_blk);
   agx_index lead_val = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *lead_work = agx_fadd_to(b, lead_val, other, agx_immediate_f(2.0f));
   agx_index sum = agx_fadd(b, filled, lead_val);
   agx_unit_test(b, sum);
   agx_pop_exec(b, 1);

   b->cursor = agx_after_block(after);
   agx_stop(b);

   agx_spill_sink_fills(ctx);
   agx_validate(ctx, "SinkFillCrossBlockAfterElseHeader");

   bool in_hdr = false, in_else = false;
   agx_foreach_instr_in_block(hdr, I)
      in_hdr |= (I == fill);
   agx_foreach_instr_in_block(else_blk, I)
      in_else |= (I == fill);
   EXPECT_FALSE(in_hdr);
   EXPECT_TRUE(in_else);
   EXPECT_EQ(else_hdr->link.next, &fill->link);
   EXPECT_EQ(fill->link.next, &lead_work->link);
}

TEST_F(LowerSpill, DoNotSinkFillIntraBlock)
{
   /* Intra-block fills must NOT be sunk onto first_use so post-RA latency
    * hiding across intervening work is preserved. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   agx_block *blk = agx_start_block(ctx);

   b->cursor = agx_after_block(blk);
   agx_index v0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index v1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index mem = agx_temp(ctx, AGX_SIZE_32);
   mem.memory = true;
   agx_mov_to(b, mem, v1);

   agx_index filled = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *fill = agx_mov_to(b, filled, mem);
   agx_index work0 = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *w0 = agx_fadd_to(b, work0, v0, agx_immediate_f(1.0f));
   agx_index work1 = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *w1 = agx_rsqrt_to(b, work1, work0);
   agx_index sum = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *first_use = agx_fadd_to(b, sum, filled, work1);
   agx_unit_test(b, sum);
   agx_stop(b);

   agx_spill_sink_fills(ctx);
   agx_validate(ctx, "DoNotSinkFillIntraBlock");

   EXPECT_EQ(fill->link.next, &w0->link);
   EXPECT_EQ(w0->link.next, &w1->link);
   EXPECT_EQ(w1->link.next, &first_use->link);
}

TEST_F(LowerSpill, DoNotSinkFillIntoLoop)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   ctx->key = &key;
   agx_block *pre = agx_start_block(ctx);
   agx_block *loop_hdr = agx_test_block(ctx);
   agx_block *exit_blk = agx_test_block(ctx);
   loop_hdr->loop_header = true;

   agx_block_add_successor(pre, loop_hdr);
   agx_block_add_successor(loop_hdr, loop_hdr);
   agx_block_add_successor(loop_hdr, exit_blk);

   b->cursor = agx_after_block(pre);
   agx_index cond = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index val = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index mem = agx_temp(ctx, AGX_SIZE_32);
   mem.memory = true;
   agx_mov_to(b, mem, val);

   agx_index filled = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *fill = agx_mov_to(b, filled, mem);

   b->cursor = agx_after_block(loop_hdr);
   agx_index sum = agx_fadd(b, filled, agx_immediate_f(1.0f));
   agx_unit_test(b, sum);
   agx_while_icmp(b, cond, agx_zero(), 1, AGX_ICOND_UEQ, true, loop_hdr);

   b->cursor = agx_after_block(exit_blk);
   agx_stop(b);

   agx_spill_sink_fills(ctx);
   agx_validate(ctx, "DoNotSinkFillIntoLoop");

   bool in_pre = false, in_loop = false;
   agx_foreach_instr_in_block(pre, I)
      in_pre |= (I == fill);
   agx_foreach_instr_in_block(loop_hdr, I)
      in_loop |= (I == fill);
   EXPECT_TRUE(in_pre);
   EXPECT_FALSE(in_loop);
}


TEST_F(LowerSpill, Agx3cScheduleStaticFillsComputeFragmentVertexAndM5Hazards)
{
   /* Verify agx3_schedule_static_fills hoists independent static STACK_LOADs
    * on AGX3C (M5) and AGX3D (G18G) for CS/FS/VS, packs cleanly, and strictly
    * refuses to cross M5 SCS, M5 RT, tex-coord-stage, and overlapping cube
    * transient-scratch hazards. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (mesa_shader_stage stage :
           {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
         void *lmem = ralloc_context(NULL);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.has_scratch = true;

         agx_builder *b = agx_test_builder(lmem);
         agx_context *ctx = b->shader;
         ctx->key = &key;
         ctx->stage = stage;
         ctx->scratch_size_B = 24;
         ctx->max_reg = 49;

         agx_index x = agx_register(6, AGX_SIZE_32);
         agx_index y = agx_register(8, AGX_SIZE_32);
         agx_index z = agx_register(16, AGX_SIZE_32);
         agx_index wx_r = agx_register(0, AGX_SIZE_32);

         auto *store = agx_stack_store(b, y, agx_immediate(4), i32, scalar);
         auto *add = agx_fadd_to(b, y, y, wx_r);
         auto *mul = agx_fmul_to(b, z, y, wx_r);
         auto *load = agx_stack_load_to(b, x, agx_immediate(4), i32, scalar);
         auto *use = agx_ffma_to(b, y, x, wx_r, y);

         /* Tex-coord-staged ALU must block static fill motion. */
         auto *tc = agx_fadd_to(b, z, z, wx_r);
         tc->agx3_tex_coord_stage = true;
         auto *load_after_tc =
            agx_stack_load_to(b, x, agx_immediate(8), i32, scalar);
         agx_fadd_to(b, y, x, y);

         /* M5 SCS store/load and M5 RT intersect/continue ops must all block
          * static fill motion. */
         agx_index scs_val = agx_register(20, AGX_SIZE_32);
         scs_val.channels_m1 = 1;
         auto *scs_st = agx_scs_store_register_indexed_agx3(
            b, scs_val, agx_register(32, AGX_SIZE_32),
            agx_register(28, AGX_SIZE_32), 0, AGX_FORMAT_I32, 3, 3);
         auto *load_after_scs_st =
            agx_stack_load_to(b, x, agx_immediate(12), i32, scalar);
         agx_fadd_to(b, y, x, y);

         auto *scs_ld = agx_scs_load_register_indexed_agx3_to(
            b, agx_register(2, AGX_SIZE_32), agx_register(32, AGX_SIZE_32),
            agx_register(28, AGX_SIZE_32), 512, AGX_FORMAT_I32, 1, 3, true,
            false);
         auto *load_after_scs_ld =
            agx_stack_load_to(b, x, agx_immediate(12), i32, scalar);
         agx_fadd_to(b, y, x, y);

         auto *rt_isect = agx_intersect_ray_m5(
            b, agx_register(0, AGX_SIZE_64), agx_uniform(96, AGX_SIZE_64),
            agx_register(10, AGX_SIZE_32), agx_register(12, AGX_SIZE_32),
            agx_register(14, AGX_SIZE_32));
         auto *load_after_rt_isect =
            agx_stack_load_to(b, x, agx_immediate(16), i32, scalar);
         agx_fadd_to(b, y, x, y);

         auto *rt_cont = agx_continue_ray_m5(b, agx_register(14, AGX_SIZE_32));
         auto *load_after_rt_cont =
            agx_stack_load_to(b, x, agx_immediate(16), i32, scalar);
         agx_fadd_to(b, y, x, y);

         /* A cube sample carrying transient CEM scratch in src[6] overlapping
          * the fill destination must also block hoisting. */
         agx_index cube_dst = agx_register(24, AGX_SIZE_32);
         cube_dst.channels_m1 = 3;
         agx_index cube_coord = agx_register(34, AGX_SIZE_32);
         cube_coord.channels_m1 = 2;
         agx_index cube_scratch = agx_register(6, AGX_SIZE_32);
         cube_scratch.channels_m1 = 3;
         agx_instr *cube = agx_alloc_instr(b, AGX_OPCODE_TEXTURE_SAMPLE, 1, 7);
         cube->dest[0] = cube_dst;
         cube->src[0] = cube_coord;
         cube->src[1] = agx_zero();
         cube->src[2] = agx_zero();
         cube->src[3] = agx_zero();
         cube->src[4] = agx_zero();
         cube->src[5] = agx_null();
         cube->src[6] = cube_scratch;
         cube->dim = AGX_DIM_CUBE;
         cube->lod_mode = AGX_LOD_MODE_AUTO_LOD;
         cube->mask = 0xf;
         agx_builder_insert(&b->cursor, cube);
         auto *load_after_cube =
            agx_stack_load_to(b, x, agx_immediate(20), i32, scalar);
         agx_fadd_to(b, y, x, y);
         agx_stop(b);

         agx3_schedule_static_fills(ctx);

         /* First static fill hoists above add+mul right after store. */
         EXPECT_EQ(store->link.next, &load->link);
         EXPECT_EQ(load->link.next, &add->link);
         EXPECT_EQ(add->link.next, &mul->link);
         EXPECT_EQ(mul->link.next, &use->link);

         /* Every M5 hazard boundary must stop fill hoisting. */
         EXPECT_EQ(tc->link.next, &load_after_tc->link);
         EXPECT_EQ(scs_st->link.next, &load_after_scs_st->link);
         EXPECT_EQ(scs_ld->link.next, &load_after_scs_ld->link);
         EXPECT_EQ(rt_isect->link.next, &load_after_rt_isect->link);
         EXPECT_EQ(rt_cont->link.next, &load_after_rt_cont->link);
         EXPECT_EQ(cube->link.next, &load_after_cube->link);

         /* Verify AGX3C/AGX3D register-cache hints and native packing succeed
          * on a clean scheduled block. */
         void *pmem = ralloc_context(NULL);
         agx_builder *pb = agx_test_builder(pmem);
         agx_context *pctx = pb->shader;
         pctx->key = &key;
         pctx->stage = stage;
         pctx->scratch_size_B = 16;
         pctx->max_reg = 15;
         agx_stack_store(pb, y, agx_immediate(4), i32, scalar);
         agx_fadd_to(pb, y, y, wx_r);
         agx_fmul_to(pb, z, y, wx_r);
         agx_stack_load_to(pb, x, agx_immediate(4), i32, scalar);
         agx_ffma_to(pb, y, x, wx_r, y);
         agx_stop(pb);
         agx3_schedule_static_fills(pctx);
         agx_opt_register_cache(pctx);
         util_dynarray binary;
         util_dynarray_init(&binary, pmem);
         EXPECT_TRUE(agx3_pack_binary(pctx, &binary));
         EXPECT_GT(binary.size, 0u);

         ralloc_free(pmem);
         ralloc_free(lmem);
      }
   }
}

TEST_F(LowerSpill, Agx3WidenScalarI16WindowLoadsAndStores)
{
   /* Verify agx3_split_vector_stack_access pairs aligned scalar W16 static TPS
    * loads and stores across independent scalar ALU ops (hoisting or sinking
    * as hazards dictate) and hoists a single disjoint blocking stack_store of
    * the second load's half so both halves coalesce into a single W32 op. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;

      /* Case 1: Hoist second load across independent hmul (l->h and h->l). */
      for (bool rev : {false, true}) {
         void *lmem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(lmem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->scratch_size_B = 32;
         b->shader->max_reg = 15;

         agx_index r2l = agx_register(4, AGX_SIZE_16);
         agx_index r2h = agx_register(5, AGX_SIZE_16);
         agx_index r4l = agx_register(8, AGX_SIZE_16);
         agx_index r6l = agx_register(12, AGX_SIZE_16);

         if (!rev) {
            agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
            agx_hmul_to(b, r4l, r2l, r6l);
            agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
         } else {
            agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
            agx_hmul_to(b, r4l, r2h, r6l);
            agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
         }
         agx_stop(b);

         agx3_split_vector_stack_access(b->shader);

         unsigned loads = 0;
         agx_instr *ld = NULL;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_STACK_LOAD) {
               loads++;
               ld = I;
            }
         }
         ASSERT_EQ(loads, 1u);
         EXPECT_EQ(ld->format, AGX_FORMAT_I32);
         EXPECT_EQ(ld->dest[0].size, AGX_SIZE_32);
         EXPECT_EQ(ld->dest[0].value, 4u);
         EXPECT_EQ(ld->src[0].value, 4u);

         agx_opt_register_cache(b->shader);
         util_dynarray bin;
         util_dynarray_init(&bin, lmem);
         EXPECT_TRUE(agx3_pack_binary(b->shader, &bin));
         EXPECT_GT(bin.size, 0u);
         ralloc_free(lmem);
      }

      /* Case 2: Sink first load when intervening ALU reads second's half. */
      {
         void *lmem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(lmem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->scratch_size_B = 32;
         b->shader->max_reg = 15;

         agx_index r2l = agx_register(4, AGX_SIZE_16);
         agx_index r2h = agx_register(5, AGX_SIZE_16);
         agx_index r4l = agx_register(8, AGX_SIZE_16);
         agx_index r6l = agx_register(12, AGX_SIZE_16);

         agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
         agx_instr *mul = agx_hmul_to(b, r4l, r2h, r6l);
         agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
         agx_stop(b);

         agx3_split_vector_stack_access(b->shader);

         unsigned loads = 0;
         agx_instr *ld = NULL;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_STACK_LOAD) {
               loads++;
               ld = I;
            }
         }
         ASSERT_EQ(loads, 1u);
         EXPECT_EQ(mul->link.next, &ld->link);
         EXPECT_EQ(ld->format, AGX_FORMAT_I32);
         EXPECT_EQ(ld->dest[0].value, 4u);
         EXPECT_EQ(ld->src[0].value, 4u);
         ralloc_free(lmem);
      }

      /* Case 3: Disjoint blocking stack_store of second's half is hoisted
       * before the first load so both halves merge into W32. */
      {
         void *lmem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(lmem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->scratch_size_B = 32;
         b->shader->max_reg = 15;

         agx_index r2l = agx_register(4, AGX_SIZE_16);
         agx_index r2h = agx_register(5, AGX_SIZE_16);
         agx_index r6l = agx_register(12, AGX_SIZE_16);

         agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
         agx_instr *mul = agx_hmul_to(b, r2l, r2l, r6l);
         agx_instr *st = agx_stack_store(b, r2h, agx_immediate(20), i16, scalar);
         agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
         agx_stop(b);

         agx3_split_vector_stack_access(b->shader);

         unsigned loads = 0, stores = 0;
         agx_instr *ld = NULL;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_STACK_LOAD) {
               loads++;
               ld = I;
            } else if (I->op == AGX_OPCODE_STACK_STORE) {
               stores++;
            }
         }
         ASSERT_EQ(loads, 1u);
         ASSERT_EQ(stores, 1u);
         EXPECT_EQ(st->link.next, &ld->link);
         EXPECT_EQ(ld->link.next, &mul->link);
         EXPECT_EQ(ld->format, AGX_FORMAT_I32);
         EXPECT_EQ(ld->dest[0].value, 4u);
         EXPECT_EQ(ld->src[0].value, 4u);

         agx_opt_register_cache(b->shader);
         util_dynarray bin;
         util_dynarray_init(&bin, lmem);
         EXPECT_TRUE(agx3_pack_binary(b->shader, &bin));
         EXPECT_GT(bin.size, 0u);
         ralloc_free(lmem);
      }

      /* Case 4: Stores separated by ALU (sink first, and hoist second when
       * first's register is overwritten by the intervening ALU). */
      for (bool overwrite_first : {false, true}) {
         void *lmem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(lmem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->scratch_size_B = 32;
         b->shader->max_reg = 15;

         agx_index r2l = agx_register(4, AGX_SIZE_16);
         agx_index r2h = agx_register(5, AGX_SIZE_16);
         agx_index r4l = agx_register(8, AGX_SIZE_16);
         agx_index r6l = agx_register(12, AGX_SIZE_16);

         agx_stack_store(b, r2l, agx_immediate(8), i16, scalar);
         agx_instr *mul =
            agx_hmul_to(b, overwrite_first ? r2l : r4l, r4l, r6l);
         agx_stack_store(b, r2h, agx_immediate(10), i16, scalar);
         agx_stop(b);

         agx3_split_vector_stack_access(b->shader);

         unsigned stores = 0;
         agx_instr *st = NULL;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_STACK_STORE) {
               stores++;
               st = I;
            }
         }
         ASSERT_EQ(stores, 1u);
         EXPECT_EQ(st->format, AGX_FORMAT_I32);
         EXPECT_EQ(st->src[0].size, AGX_SIZE_32);
         EXPECT_EQ(st->src[0].value, 4u);
         EXPECT_EQ(st->src[1].value, 8u);
         if (overwrite_first)
            EXPECT_EQ(st->link.next, &mul->link);
         else
            EXPECT_EQ(mul->link.next, &st->link);
         ralloc_free(lmem);
      }
   }
}

TEST_F(LowerSpill, Agx3WidenScalarI16WindowRejectsHazardsAndMisalignment)
{
   /* Negative tests: aliasing stack accesses, register hazards on both halves,
    * misaligned offsets, r0l/r0h nesting counter, barriers, tex-coord-staged
    * ops, and distances beyond max_window must never be paired. */
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.has_scratch = true;

   auto count_stack = [](agx_context *ctx, enum agx_opcode op) {
      unsigned n = 0;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == op)
            n++;
      }
      return n;
   };

   /* 1. Aliasing stack_store to first load's slot blocks hoisting store. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      agx_hmul_to(b, r2l, r2l, r6l);
      agx_stack_store(b, r2h, agx_immediate(4), i16, scalar);
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_STORE), 1u);
      ralloc_free(lmem);
   }

   /* 2. Intervening ALU touching both r2l (read) and r2h (write) blocks both
    * hoist and sink. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      agx_hmul_to(b, r2h, r2l, r6l);
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      ralloc_free(lmem);
   }

   /* 3. Misaligned offset (#2 + #4) and r0l/r0h (reg 0) must not pair. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r0l = agx_register(0, AGX_SIZE_16);
      agx_index r0h = agx_register(1, AGX_SIZE_16);
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(2), i16, scalar);
      agx_hmul_to(b, r6l, r6l, r6l);
      agx_stack_load_to(b, r2h, agx_immediate(4), i16, scalar);
      agx_stack_load_to(b, r0l, agx_immediate(8), i16, scalar);
      agx_hmul_to(b, r6l, r6l, r6l);
      agx_stack_load_to(b, r0h, agx_immediate(10), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 4u);
      ralloc_free(lmem);
   }

   /* 4. Tex-coord-staged ALU blocks pairing across it. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      agx_instr *tc = agx_hmul_to(b, r6l, r6l, r6l);
      tc->agx3_tex_coord_stage = true;
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      ralloc_free(lmem);
   }

   /* 5. Aliasing stack_load of both store slots prevents store pairing. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6 = agx_register(12, AGX_SIZE_32);
      agx_stack_store(b, r2l, agx_immediate(4), i16, scalar);
      agx_stack_load_to(b, r6, agx_immediate(4), i32, scalar);
      agx_stack_store(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_STORE), 2u);
      ralloc_free(lmem);
   }

   /* 6. Distance beyond max_window (17 independent ops) does not pair. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r6l = agx_register(12, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      for (unsigned i = 0; i < 17; ++i)
         agx_hmul_to(b, r6l, r6l, r6l);
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      ralloc_free(lmem);
   }

   /* 7. Intervening TEXTURE_SAMPLE with agx3_tex_coords_staged blocks pairing. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_index r4 = agx_register(8, AGX_SIZE_32);
      agx_index r6 = agx_register(12, AGX_SIZE_32);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      agx_instr *tex = agx_texture_sample_to(
         b, r6, r4, agx_immediate(0), agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
         false, false, false, AGX_GATHER_NONE, false);
      tex->agx3_tex_coords_staged = true;
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      ralloc_free(lmem);
   }

   /* 8. Intervening barrier blocks pairing across it. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      agx_stack_load_to(b, r2l, agx_immediate(4), i16, scalar);
      agx_threadgroup_barrier(b);
      agx_stack_load_to(b, r2h, agx_immediate(6), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);
      EXPECT_EQ(count_stack(b->shader, AGX_OPCODE_STACK_LOAD), 2u);
      ralloc_free(lmem);
   }

   /* 9. Hoisting a store across an intervening reader of want_reg clears both
    * .kill and .discard on the merged store source. */
   {
      void *lmem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(lmem);
      b->shader->key = &key;
      b->shader->scratch_size_B = 32;
      agx_index r2l = agx_register(4, AGX_SIZE_16);
      r2l.kill = true;
      r2l.discard = true;
      agx_index r2h = agx_register(5, AGX_SIZE_16);
      r2h.kill = true;
      r2h.discard = true;
      agx_index r6l = agx_register(12, AGX_SIZE_16);

      agx_stack_store(b, r2l, agx_immediate(8), i16, scalar);
      agx_instr *mul = agx_hmul_to(b, agx_register(4, AGX_SIZE_16),
                                   agx_register(5, AGX_SIZE_16), r6l);
      agx_stack_store(b, r2h, agx_immediate(10), i16, scalar);
      agx_stop(b);

      agx3_split_vector_stack_access(b->shader);

      unsigned stores = 0;
      agx_instr *st = NULL;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_STACK_STORE) {
            stores++;
            st = I;
         }
      }
      ASSERT_EQ(stores, 1u);
      EXPECT_EQ(st->link.next, &mul->link);
      EXPECT_EQ(st->format, AGX_FORMAT_I32);
      EXPECT_EQ(st->src[0].size, AGX_SIZE_32);
      EXPECT_EQ(st->src[0].value, 4u);
      EXPECT_EQ(st->src[1].value, 8u);
      EXPECT_FALSE(st->src[0].kill);
      EXPECT_FALSE(st->src[0].discard);
      ralloc_free(lmem);
   }
}
