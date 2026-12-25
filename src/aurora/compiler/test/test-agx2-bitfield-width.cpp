/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* Run the late rules on one extract and return the value that gets stored. */
static nir_def *
lower_extract(nir_builder *b, bool is_signed, unsigned bits)
{
   nir_def *addr = nir_load_preamble(b, 1, 64, .base = 0);
   nir_def *value = nir_load_preamble(b, 1, 32, .base = 4);
   nir_def *offset = nir_load_preamble(b, 1, 32, .base = 6);
   nir_def *width = nir_imm_int(b, bits);

   nir_store_global(b,
                    is_signed ? nir_ibitfield_extract(b, value, offset, width)
                              : nir_ubitfield_extract(b, value, offset, width),
                    addr);

   EXPECT_TRUE(agx_nir_lower_algebraic_late(b->shader));
   nir_validate_shader(b->shader, "late algebraic");

   nir_instr *last = nir_block_last_instr(nir_impl_last_block(b->impl));
   return nir_instr_as_intrinsic(last)->src[0].ssa;
}

/* GLSL and SPIR-V define an extract of 0 bits as 0. A bfeil mask of 0 means no
 * mask, so the extract must not reach the backend. */
TEST(AGX2BitfieldWidth, ZeroBitsIsZero)
{
   for (bool is_signed : {false, true}) {
      SCOPED_TRACE(is_signed ? "signed" : "unsigned");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "extract 0 bits");

      nir_scalar res = nir_get_scalar(lower_extract(&b, is_signed, 0), 0);
      EXPECT_TRUE(nir_scalar_is_const(res));
      if (nir_scalar_is_const(res))
         EXPECT_EQ(nir_scalar_as_uint(res), 0u);

      ralloc_free(b.shader);
   }
}

TEST(AGX2BitfieldWidth, OtherWidthsStayAnExtract)
{
   for (unsigned bits : {1u, 5u, 31u, 32u}) {
      SCOPED_TRACE(bits);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "extract n bits");

      nir_alu_instr *alu = nir_def_as_alu(lower_extract(&b, false, bits));
      EXPECT_EQ(alu->op, nir_op_ubitfield_extract);
      EXPECT_EQ(nir_src_as_uint(alu->src[2].src), bits);

      ralloc_free(b.shader);
   }
}
