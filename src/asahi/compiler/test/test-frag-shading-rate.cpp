/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

static void
store_rate(nir_builder *b, nir_def *rate)
{
   agx_test_store_local_pixel_agx(b, rate, nir_imm_intN_t(b, 0xff, 16),
                                  nir_undef(b, 2, 16), 0, 1,
                                  PIPE_FORMAT_R32_UINT);
   b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
}

TEST(FragShadingRate, PreprocessFoldsToZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment shading rate");
   nir_def *rate = nir_load_frag_shading_rate(&b);
   nir_push_if(&b, nir_ine_imm(&b, rate, 0));
   store_rate(&b, nir_imm_int(&b, 42));
   nir_push_else(&b, NULL);
   store_rate(&b, rate);
   nir_pop_if(&b, NULL);

   agx_preprocess_nir(b.shader);

   EXPECT_EQ(nir_start_block(b.impl), nir_impl_last_block(b.impl));
   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         EXPECT_NE(intr->intrinsic, nir_intrinsic_load_frag_shading_rate);
         if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
            stores++;
            EXPECT_TRUE(nir_src_is_zero(intr->src[0]));
         }
      }
   }
   EXPECT_EQ(stores, 1u);
   ralloc_free(b.shader);
}

TEST(FragShadingRate, CompileWithoutPreprocessing)
{
   for (agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fragment shading rate");
      b.shader->info.io_lowered = true;
      store_rate(&b, nir_load_frag_shading_rate(&b));

      agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = agx_chip_isa_encoding(chip);
      key.fs.nr_samples = 1;
      key.no_preamble = true;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_NE(part.binary, nullptr);
      free(part.binary);
      ralloc_free(b.shader);
   }
}
