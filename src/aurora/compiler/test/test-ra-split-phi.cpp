/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

/*
 * Both arms of an if load a vector, and phis merge the vectors channel by
 * channel. Only the channels are in phi webs, not the vectors. The first arm
 * fixes the registers of the webs, at whatever place its vector got; the second
 * arm should load its vector there instead of into the lowest free registers.
 */

namespace {

agx_index
load(agx_builder *b, unsigned uniform, unsigned nr)
{
   agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, nr);
   agx_device_load_to(b, vec, agx_uniform(uniform, AGX_SIZE_64), agx_zero(),
                      AGX_FORMAT_I32, BITFIELD_MASK(nr), 0, false);
   return vec;
}

void
split(agx_builder *b, agx_index *channels, agx_index vec, unsigned nr)
{
   agx_instr *I = agx_split(b, nr, vec);
   for (unsigned i = 0; i < nr; ++i)
      I->dest[i] = channels[i] = agx_temp(b->shader, AGX_SIZE_32);
}

unsigned
copies(agx_block *block)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      n += (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER) ||
           I->op == AGX_OPCODE_BITOP;
   }
   return n;
}

/* The copies in the second arm. `busy` values live only through the first arm
 * push its vector up; `reverse` merges the second vector back to front, so at
 * most one of its channels can stay in place. */
unsigned
second_arm_copies(unsigned nr, unsigned busy, bool reverse)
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
   agx_block *then = agx_test_block(b->shader);
   agx_block *els = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then);
   agx_block_add_successor(entry, els);
   agx_block_add_successor(then, merge);
   agx_block_add_successor(els, merge);

   agx_index arm[2][4];

   b->cursor = agx_after_block(then);
   agx_index low[4];
   for (unsigned i = 0; i < busy; ++i)
      low[i] = agx_mov_imm(b, 32, 0x1000 + i);
   agx_index vec = load(b, 0, nr);
   for (unsigned i = 0; i < busy; ++i)
      agx_unit_test(b, low[i]);
   split(b, arm[0], vec, nr);

   b->cursor = agx_after_block(els);
   vec = load(b, 4, nr);
   split(b, arm[1], vec, nr);

   b->cursor = agx_after_block(merge);
   agx_index merged[4];
   for (unsigned i = 0; i < nr; ++i) {
      merged[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, merged[i], 2);
      phi->src[0] = arm[0][i];
      phi->src[1] = arm[1][reverse ? nr - 1 - i : i];
   }
   for (unsigned i = 0; i < nr; ++i)
      agx_unit_test(b, merged[i]);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);

   const unsigned n = copies(els);
   ralloc_free(mem);
   return n;
}

} // namespace

TEST(RASplitPhi, SecondVectorLandsInThePhiRegisters)
{
   for (unsigned nr = 2; nr <= 4; ++nr) {
      for (unsigned busy = 0; busy <= 4; busy += 2)
         EXPECT_EQ(second_arm_copies(nr, busy, false), 0u)
            << nr << " channels, " << busy << " busy";
   }
}

TEST(RASplitPhi, PermutedChannelsStillAllocate)
{
   /* No placement lines up more than one channel. */
   for (unsigned nr = 2; nr <= 4; ++nr)
      EXPECT_GT(second_arm_copies(nr, 2, true), 0u) << nr << " channels";
}
