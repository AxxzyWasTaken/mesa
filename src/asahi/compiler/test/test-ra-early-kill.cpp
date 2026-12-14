/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"

/* try_kill_early_sources() checks whether the free tail [region_end, dest_end)
 * after a killed source region is unoccupied so the destination can reuse the
 * source's aligned slot in place. BITSET_TEST_RANGE() is inclusive of its end
 * bit, so passing dest_end erroneously tested the register immediately after
 * the destination (and read one bit past the 256-bit GPR bitset when
 * dest_end == AGX_NUM_REGS).
 */
TEST(RAEarlyKill, DoesNotTestBitAtDestEnd)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Killed 2x32-bit coordinates in r0..r1 (halves 0..3), r2..r3 (4..7) free,
    * live 32-bit guard at r4 (halves 8..9 == dest_end).
    */
   agx_index phys_coords = agx_register(0, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index guard = agx_preload(b, agx_register(8, AGX_SIZE_32));

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   agx_unit_test(b, guard);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 0u);
      }
   }
   EXPECT_EQ(samples, 1u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, DestEndingAtRegFileBoundDoesNotReadOOB)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill r2..r123 (halves 4..247) with live values, leaving only a 4-half gap
    * at r0..r1 (too small for the 8-half destination), place killed 2x32-bit
    * coordinates at r124..r125 (halves 248..251), leave r126..r127 (252..255)
    * free, and sample into a 4x32-bit destination spanning halves [248, 256).
    * Total demand is 244 + 4 + 8 = 256 (no spilling), and dest_end ==
    * AGX_NUM_REGS (256) sits right at the end of used_regs_gpr.
    */
   agx_index live[122];
   for (unsigned i = 0; i < 122; ++i)
      live[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));

   agx_index phys_coords = agx_register(248, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   for (unsigned i = 0; i < 122; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   unsigned moves = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 248u);
      } else if (I->op == AGX_OPCODE_MOV) {
         ++moves;
      }
   }
   EXPECT_EQ(samples, 1u);
   EXPECT_EQ(moves, 0u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionSkipsPendingAsyncResult)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill halves 4..127 (r2..r63) with live non-async 32-bit values and leave
    * only r1 (halves 2..3) free in the AGX3B 128-half low texture bank (r0 is
    * reserved). First sample lands in r1; the second independent sample must
    * evict a non-async value rather than copying r1 (which would stall the
    * scoreboard waiting for the first sample before issuing the second).
    */
   agx_index live[62];
   for (unsigned i = 0; i < 62; ++i)
      live[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));

   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index s1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s1, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index s2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s2, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index sum = agx_fadd(b, s1, s2);
   agx_unit_test(b, sum);
   for (unsigned i = 0; i < 62; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned s1_reg = ~0u;
   unsigned s2_reg = ~0u;
   bool stalled_on_s1 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (s1_reg == ~0u)
            s1_reg = I->dest[0].value;
         else
            s2_reg = I->dest[0].value;
      } else if (s1_reg != ~0u && s2_reg == ~0u && I->op == AGX_OPCODE_MOV) {
         if (I->src[0].type == AGX_INDEX_REGISTER && I->src[0].value == s1_reg)
            stalled_on_s1 = true;
      }
   }
   ASSERT_NE(s1_reg, ~0u);
   ASSERT_NE(s2_reg, ~0u);
   EXPECT_LT(s1_reg, 128u);
   EXPECT_LT(s2_reg, 128u);
   EXPECT_NE(s1_reg, s2_reg);
   EXPECT_FALSE(stalled_on_s1);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionFallsBackWhenAllPending)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Issue 64 independent scalar samples so the entire 128-half low bank is
    * filled with pending async results, forcing fallback eviction of a pending
    * value without failing allocation.
    */
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index samples[64];
   for (unsigned i = 0; i < 64; ++i) {
      samples[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, samples[i], coords, agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   for (unsigned i = 0; i < 64; ++i)
      agx_unit_test(b, samples[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}
