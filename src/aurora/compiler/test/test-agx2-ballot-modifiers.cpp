/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

enum modifier { MOD_NONE, MOD_ABS, MOD_NEG };

static nir_def *
modify(nir_builder *b, nir_def *x, enum modifier mod)
{
   return mod == MOD_ABS   ? nir_fabs(b, x)
          : mod == MOD_NEG ? nir_fneg(b, x)
                           : x;
}

/* The machine code of ballot(x < y) of per-lane floats for the M1, over the
 * subgroup or over the quad. */
static std::vector<uint8_t>
ballot_of_comparison(bool quad, unsigned bit_size, enum modifier mod_x,
                     enum modifier mod_y)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "AGX2 ballot of a compare");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *buf = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *at = nir_iadd(&b, buf, nir_u2u64(&b, nir_imul_imm(&b, lane, 8)));
   nir_def *xy = nir_load_global(&b, 2, bit_size, at, .align_mul = 8);
   nir_def *lt = nir_flt(&b, modify(&b, nir_channel(&b, xy, 0), mod_x),
                         modify(&b, nir_channel(&b, xy, 1), mod_y));
   nir_def *ballot = quad ? nir_u2u32(&b, nir_quad_ballot_agx(&b, 16, lt))
                          : nir_ballot(&b, 1, 32, lt);
   nir_store_global(&b, ballot, at, .align_mul = 8);

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.no_preamble = true;
   key.reserved_preamble = 4;

   agx_shader_part part = {};
   std::vector<uint8_t> code;
   if (agx_compile_shader_nir(b.shader, &key, &part)) {
      const uint8_t *main =
         static_cast<const uint8_t *>(part.binary) + part.info.main_offset;
      code.assign(main, main + part.info.main_size);
   }
   free(part.binary);
   ralloc_free(b.shader);
   return code;
}

/* A modifier on a source of the comparison has to reach the fused ballot
 * compare: its bit is set there, and nothing else differs from the plain
 * comparison. */
static void
expect_only_modifier_bit(bool quad, unsigned bit_size, enum modifier mod_x,
                         enum modifier mod_y, unsigned expected_bit)
{
   const auto plain = ballot_of_comparison(quad, bit_size, MOD_NONE, MOD_NONE);
   const auto modified = ballot_of_comparison(quad, bit_size, mod_x, mod_y);
   ASSERT_FALSE(plain.empty());
   ASSERT_EQ(plain.size(), modified.size());

   std::vector<size_t> bits;
   for (size_t i = 0; i < plain.size() * 8; ++i) {
      if (((plain[i / 8] ^ modified[i / 8]) >> (i % 8)) & 1)
         bits.push_back(i);
   }
   ASSERT_EQ(bits.size(), 1u);
   EXPECT_TRUE((modified[bits[0] / 8] >> (bits[0] % 8)) & 1);
   ASSERT_GE(bits[0], expected_bit);
   const size_t start = bits[0] - expected_bit;
   ASSERT_EQ(start % 16, 0u);
   ASSERT_LE(start / 8 + 8, plain.size());
   EXPECT_EQ(plain[start / 8] & 0x7f, 0x22) << "not a float ballot compare";
   EXPECT_EQ(plain[start / 8 + 6] & 1, quad ? 0 : 1);
}

TEST(AGX2BallotModifiers, ModifiersReachTheFusedCompare)
{
   for (bool quad : {false, true}) {
      for (unsigned bit_size : {16u, 32u}) {
         SCOPED_TRACE(testing::Message()
                      << (quad ? "quad, " : "subgroup, ") << bit_size);
         expect_only_modifier_bit(quad, bit_size, MOD_ABS, MOD_NONE, 26);
         expect_only_modifier_bit(quad, bit_size, MOD_NEG, MOD_NONE, 27);
         expect_only_modifier_bit(quad, bit_size, MOD_NONE, MOD_ABS, 38);
         expect_only_modifier_bit(quad, bit_size, MOD_NONE, MOD_NEG, 39);
      }
   }
}
