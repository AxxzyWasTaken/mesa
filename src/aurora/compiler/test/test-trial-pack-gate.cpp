/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* The occupancy ladders keep a trial only if it needs fewer registers than the
 * program they have. Register allocation settles that, so a trial that fails
 * it must not reach the binary packer, which is the most expensive step of a
 * trial. */

/* Every value in live is loaded up front and read both inside and after the
 * loop, so no schedule can take the program below that many registers. */
static nir_shader *
build_shader(mesa_shader_stage stage, unsigned nr_live)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "trial_pack_gate");
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *index = nir_imm_int(&b, 0);
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   }

   std::vector<nir_def *> live;
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *off = nir_imul_imm(&b, nir_iadd_imm(&b, index, i * 17), 4);
      nir_def *load =
         nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(load), 4, 0);
      live.push_back(load);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter_var);
      nir_break_if(&b, nir_uge(&b, i, count));
      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *off = nir_imul_imm(&b, nir_iadd(&b, index, i), 16);
      nir_def *vec =
         nir_load_global(&b, 4, 32, nir_iadd(&b, base, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(&b, acc, nir_channel(&b, vec, k % 4), live[k]);
      nir_store_var(&b, acc_var, acc, 1);
      nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(&b, res, live[(k + 1) % live.size()], live[k]);

   if (stage == MESA_SHADER_FRAGMENT) {
      nir_def *v = nir_f2f16(&b, res);
      agx_test_store_local_pixel_agx(
         &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
         nir_undef(&b, 2, 16), 0, 0xf, PIPE_FORMAT_R16_FLOAT);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   } else {
      nir_def *dst =
         nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, index, 4)));
      nir_intrinsic_set_align(nir_store_global(&b, res, dst), 4, 0);
   }

   agx_preprocess_nir(b.shader);
   return b.shader;
}

/* Compile and count the programs packed on the way, through the line that
 * AGX_MESA_DEBUG=binaries prints for each. */
static unsigned
count_packed(mesa_shader_stage stage, unsigned nr_live,
             enum agx_isa_encoding encoding, enum agx_chip chip)
{
   nir_shader *nir = build_shader(stage, nr_live);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = chip;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   if (stage == MESA_SHADER_FRAGMENT) {
      key.fs.nr_samples = 1;
      BITSET_SET(key.g17p_tile_partitions, 0);
   }

   setenv("AGX_MESA_DEBUG", "binaries,internal", 1);
   testing::internal::CaptureStderr();
   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(nir, &key, &part);
   fflush(stderr);
   const std::string log = testing::internal::GetCapturedStderr();
   free(part.binary);
   ralloc_free(nir);

   unsigned packed = 0;
   for (size_t at = 0; (at = log.find("AGX3 binary:", at)) != std::string::npos;
        ++at)
      packed++;
   return ok ? packed : 0;
}

/* The debug flags are read once per process, so count in a fresh one and hand
 * the result back as its exit code. Zero means that the shader did not compile
 * or that the debug line changed. */
#define EXPECT_PACKED_AT_MOST(stage, live, encoding, chip, most)               \
   EXPECT_EXIT(                                                                \
      _exit(count_packed(stage, live, encoding, chip)),                        \
      [](int status) {                                                         \
         return WIFEXITED(status) && WEXITSTATUS(status) >= 1 &&               \
                WEXITSTATUS(status) <= (most);                                 \
      },                                                                       \
      "")

TEST(TrialPackGateDeathTest, DiscardedTrialsAreNotPacked)
{
   GTEST_FLAG_SET(death_test_style, "threadsafe");

   /* No trial can reach a higher tier. Without the gate on every ladder, about
    * ten of them get packed. One or two are expected with it, and the bound
    * leaves room for a few trials that are kept for other reasons. */
   EXPECT_PACKED_AT_MOST(MESA_SHADER_FRAGMENT, 66, AGX_ISA_ENCODING_AGX3B,
                         AGX_CHIP_G17P, 4);
   EXPECT_PACKED_AT_MOST(MESA_SHADER_FRAGMENT, 66, AGX_ISA_ENCODING_AGX3C,
                         AGX_CHIP_G17S, 4);
}
