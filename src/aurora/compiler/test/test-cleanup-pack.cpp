/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class CleanupPack : public testing::Test {
 protected:
   CleanupPack()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "cleanup-pack");
   }
   ~CleanupPack() { ralloc_free(b.shader); }

   nir_def *input(unsigned bits)
   {
      nir_intrinsic_instr *intr =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_shared);
      intr->num_components = 1;
      intr->src[0] = nir_src_for_ssa(nir_imm_int(&b, 0));
      nir_intrinsic_set_base(intr, 4 * nr_inputs++);
      nir_intrinsic_set_align(intr, 4, 0);
      nir_def_init(&intr->instr, &intr->def, 1, bits);
      nir_builder_instr_insert(&b, &intr->instr);
      return &intr->def;
   }

   void output(nir_def *def)
   {
      nir_store_shared(&b, def, nir_imm_int(&b, 256));
   }

   static unsigned nr_alu(nir_shader *s)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, s)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               n += instr->type == nir_instr_type_alu;
      return n;
   }

   /* The first output, if every input is a different constant. */
   static uint32_t eval(const nir_shader *shader)
   {
      nir_shader *s = nir_shader_clone(NULL, shader);
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_shared)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            const uint32_t x = 0x9e3779b9u * (nir_intrinsic_base(intr) + 1);
            nir_def_rewrite_uses(
               &intr->def,
               nir_imm_intN_t(&c, x & BITFIELD_MASK(intr->def.bit_size),
                              intr->def.bit_size));
         }
      }
      nir_opt_constant_folding(s);
      nir_opt_copy_prop(s);

      uint32_t value = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_shared) {
               nir_src src = nir_instr_as_intrinsic(instr)->src[0];
               EXPECT_TRUE(nir_src_is_const(src));
               value = nir_src_as_uint(src);
            }
         }
      }
      ralloc_free(s);
      return value;
   }

   void check(unsigned expected_alu)
   {
      const uint32_t before = eval(b.shader);
      EXPECT_TRUE(agx_nir_cleanup_pack(b.shader));
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cleanup-pack");
      EXPECT_EQ(nr_alu(b.shader), expected_alu);
      EXPECT_EQ(eval(b.shader), before);
   }

   nir_builder b;
   unsigned nr_inputs = 0;
};

TEST_F(CleanupPack, UnpackOfPack)
{
   nir_def *word = nir_pack_32_2x16_split(&b, input(16), input(16));
   output(nir_iadd(&b, nir_unpack_32_2x16_split_x(&b, word),
                   nir_unpack_32_2x16_split_y(&b, word)));
   check(1);
}

TEST_F(CleanupPack, OrOfHalves)
{
   nir_def *zero = nir_imm_intN_t(&b, 0, 16);
   output(nir_ior(&b, nir_pack_32_2x16_split(&b, input(16), zero),
                  nir_pack_32_2x16_split(&b, zero, input(16))));
   check(1);
}

/* f32tof16(x) | (f32tof16(y) << 16), taken apart again */
TEST_F(CleanupPack, OrOfExtendedHalf)
{
   nir_def *word =
      nir_ior(&b, nir_u2u32(&b, input(16)),
              nir_pack_32_2x16_split(&b, nir_imm_intN_t(&b, 0, 16), input(16)));
   output(nir_iadd(&b, nir_unpack_32_2x16_split_x(&b, word),
                   nir_unpack_32_2x16_split_y(&b, word)));
   check(1);
}

TEST_F(CleanupPack, OrOfMaskedWord)
{
   nir_def *high =
      nir_pack_32_2x16_split(&b, nir_imm_intN_t(&b, 0, 16), input(16));
   output(nir_ior(&b, nir_iand_imm(&b, input(32), 0x7fff), high));
   check(3);
}

TEST_F(CleanupPack, KeepsWideMask)
{
   nir_def *high =
      nir_pack_32_2x16_split(&b, nir_imm_intN_t(&b, 0, 16), input(16));
   output(nir_ior(&b, nir_iand_imm(&b, input(32), 0x1ffff), high));
   EXPECT_FALSE(agx_nir_cleanup_pack(b.shader));
}

} // namespace
