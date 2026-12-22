/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* Compile a shader that allocates exactly nr_gprs half-registers: it reads a
 * 16-bit value handed over in the last of them and needs few others. */
static void
compile_with_registers(enum agx_chip chip, unsigned nr_gprs,
                       struct agx_shader_info *info)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "register_stats");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *value = nir_load_exported_agx(&b, 1, 16);
   nir_intrinsic_set_base(nir_def_as_intrinsic(value), nr_gprs - 1);
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_intrinsic_set_align(nir_store_global(&b, value, addr), 2, 0);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = chip;
   key.no_preamble = true;
   key.reserved_preamble = 16;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   *info = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

/* The reported statistics describe the count the shader is launched with, on
 * both sides of a step in the occupancy table. */
TEST(RegisterStats, MatchAllocation)
{
   static const struct {
      unsigned nr_gprs, threads;
   } cases[] = {
      {103, 1024}, {104, 1024}, {105, 896}, {112, 896},
      {113, 832},  {232, 448},  {233, 384}, {256, 384},
   };

   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      for (const auto &c : cases) {
         SCOPED_TRACE(testing::Message()
                      << "chip " << chip << ", " << c.nr_gprs << " halves");

         struct agx_shader_info info = {};
         ASSERT_NO_FATAL_FAILURE(
            compile_with_registers(chip, c.nr_gprs, &info));
         ASSERT_EQ(info.nr_gprs, c.nr_gprs);
         EXPECT_EQ(info.stats.gprs, c.nr_gprs);
         EXPECT_EQ(info.stats.threads, c.threads);
         EXPECT_EQ(info.stats.spills + info.stats.fills, 0u);
      }
   }
}
