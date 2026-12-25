/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Bit scans on AGX3B, which has no usable find-top-bit instruction. A general
 * ufind_msb reads the exponent of the value converted to float. find_lsb, which
 * NIR lowers to ufind_msb(x & -x), counts the zeros below the bit. Both return
 * -1 for zero, which costs extra unless the value was tested first. The shader
 * copies one loaded word, or a scan of it; the difference is what the scan
 * costs.
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

enum scan { COPY, FIND_LSB, FIND_MSB, FIND_MSB_AND_31 };

/* What an if around the scan tests. */
enum guard { NONE, OTHER_WORD, SCANNED_WORD, SCANNED_WORD_INVERTED };

nir_shader *
build(enum scan scan, enum guard guard)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "bit_scan");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *dst = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *offs = nir_u2u64(&b, nir_imul_imm(&b, gid, 8));
   nir_def *words = nir_load_global(&b, 2, 32, nir_iadd(&b, src, offs));
   nir_def *x = nir_channel(&b, words, 0);
   nir_def *other = nir_channel(&b, words, 1);

   nir_if *nif = NULL;
   if (guard != NONE) {
      nir_def *tested = guard == OTHER_WORD ? other : x;
      nif = guard == SCANNED_WORD_INVERTED
               ? nir_push_if(&b, nir_ieq_imm(&b, tested, 0))
               : nir_push_if(&b, nir_ine_imm(&b, tested, 0));
      if (guard == SCANNED_WORD_INVERTED)
         nir_push_else(&b, nif);
   }

   nir_def *v = x;
   if (scan == FIND_LSB)
      v = nir_find_lsb(&b, x);
   else if (scan != COPY)
      v = nir_ufind_msb(&b, x);
   if (scan == FIND_MSB_AND_31)
      v = nir_iand_imm(&b, v, 31);

   /* Read both words in every variant. */
   v = nir_ixor(&b, v, other);
   nir_intrinsic_instr *st = nir_store_global(&b, v, nir_iadd(&b, dst, offs));
   nir_intrinsic_set_align(st, 4, 0);

   if (nif)
      nir_pop_if(&b, nif);
   return b.shader;
}

unsigned
instrs(agx_chip chip, enum scan scan, enum guard guard = NONE)
{
   nir_shader *nir = build(scan, guard);
   agx_preprocess_nir(nir);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = chip;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   unsigned n = part.info.stats.instrs;
   free(part.binary);
   ralloc_free(nir);
   return n;
}

const agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P};

TEST(AGX3BitScan, FindLsb)
{
   for (agx_chip chip : chips) {
      /* iadd, bitop, popcount, icmpsel, and at most a move */
      EXPECT_LE(instrs(chip, FIND_LSB), instrs(chip, COPY) + 5)
         << "chip " << chip;
   }
}

TEST(AGX3BitScan, FindMsb)
{
   for (agx_chip chip : chips) {
      /* shift, bitop, convert, shift, iadd, iadd, and at most a move. Smearing
       * the top bit down and counting took 12. */
      EXPECT_LE(instrs(chip, FIND_MSB), instrs(chip, COPY) + 7)
         << "chip " << chip;
   }
}

/* A dominating test of the scanned word against zero drops the zero case. */
TEST(AGX3BitScan, NonzeroWordSkipsTheZeroCase)
{
   for (agx_chip chip : chips) {
      for (enum scan scan : {FIND_LSB, FIND_MSB}) {
         const unsigned unknown = instrs(chip, scan, OTHER_WORD);
         EXPECT_LT(instrs(chip, scan, SCANNED_WORD), unknown)
            << "chip " << chip << " scan " << scan;
         EXPECT_LT(instrs(chip, scan, SCANNED_WORD_INVERTED), unknown)
            << "chip " << chip << " scan " << scan;
      }
   }
}

/* The index of a set bit is already below 32; that of a zero word is -1, and
 * its mask has to stay. */
TEST(AGX3BitScan, ShiftCountMaskOfABitIndex)
{
   for (agx_chip chip : chips) {
      EXPECT_EQ(instrs(chip, FIND_MSB_AND_31, SCANNED_WORD),
                instrs(chip, FIND_MSB, SCANNED_WORD))
         << "chip " << chip;
      EXPECT_GT(instrs(chip, FIND_MSB_AND_31, OTHER_WORD),
                instrs(chip, FIND_MSB, OTHER_WORD))
         << "chip " << chip;
   }
}

} // namespace
