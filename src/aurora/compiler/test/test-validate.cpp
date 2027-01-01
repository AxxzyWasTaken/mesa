/* SPDX-License-Identifier: MIT */

#include <cstdlib>
#include <gtest/gtest.h>

#include "agx_debug.h"
#include "agx_test.h"

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST

namespace {

class ValidateDeathTest : public testing::Test {
 protected:
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_shader_key key = {};

   ValidateDeathTest()
   {
      ctx->key = &key;
   }

   ~ValidateDeathTest()
   {
      ralloc_free(mem_ctx);
   }

   /* Run in the child so a rejected shader cannot exit the test runner. */
   void validate()
   {
      agx_compiler_debug &= ~AGX_DBG_NOVALIDATE;
      agx_validate(ctx, "test");
      std::_Exit(0);
   }

   agx_instr *build_loop(unsigned bits, unsigned phi_srcs = 2)
   {
      agx_block *header = agx_test_block(ctx);
      agx_block *latch = agx_test_block(ctx);
      agx_block_add_successor(agx_start_block(ctx), header);
      agx_block_add_successor(header, latch);
      agx_block_add_successor(latch, header);
      header->loop_header = true;

      agx_index init = agx_mov_imm(b, bits, 1);
      agx_index next = agx_temp(ctx, init.size);
      b->cursor = agx_after_block(header);
      agx_instr *phi = agx_phi_to(b, agx_temp(ctx, init.size), phi_srcs);
      phi->src[0] = init;
      if (phi_srcs > 1)
         phi->src[1] = next;
      for (unsigned s = 2; s < phi_srcs; ++s)
         phi->src[s] = init;

      b->cursor = agx_after_block(latch);
      agx_instr *add = agx_iadd_to(b, next, phi->dest[0], agx_immediate(1), 0);
      agx_jmp_exec_any(b, header);
      agx_pop_exec(b, 1);
      return add;
   }
};

TEST_F(ValidateDeathTest, LoopBackedge)
{
   build_loop(32);
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(0), "");
}

TEST_F(ValidateDeathTest, HalfLoopBackedge)
{
   /* AGX_SIZE_16 is zero, but the backedge still has a definition. */
   build_loop(16);
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(0), "");
}

TEST_F(ValidateDeathTest, MissingPhiSource)
{
   build_loop(32, 1);
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(1),
               "Invalid block form after test");
}

TEST_F(ValidateDeathTest, ExtraPhiSource)
{
   build_loop(32, 3);
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(1),
               "Invalid block form after test");
}

TEST_F(ValidateDeathTest, WrongBackedgeSize)
{
   /* Keep both phi operands consistent with the result. Only the definition
    * in the latch disagrees with the use in the header.
    */
   build_loop(32)->dest[0].size = AGX_SIZE_16;
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(1),
               "^source 1, expected el size 1, got el size 2");
}

/* Match one instruction per diagnostic. GoogleTest's simple regex engine
 * lacks negated character classes.
 */
#if !defined(GTEST_USES_SIMPLE_RE)
TEST_F(ValidateDeathTest, PartialSplitDefinitions)
{
   agx_index old = agx_mov_imm(b, 16, 3);
   agx_index x = agx_mov_imm(b, 32, 7);
   agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(b, vec, 3);
   for (unsigned i = 0; i < 3; ++i)
      collect->src[i] = x;

   /* Definition checking stops at the duplicate. The first result remains
    * usable, but the phi cannot use the last one.
    */
   agx_instr *split = agx_split(b, 3, vec);
   split->dest[0] = agx_temp(ctx, AGX_SIZE_32);
   split->dest[1] = agx_get_index(old.value, AGX_SIZE_32);
   split->dest[2] = agx_temp(ctx, AGX_SIZE_32);
   agx_mov(b, split->dest[0]);
   agx_mov(b, old);

   agx_block *join = agx_test_block(ctx);
   agx_block_add_successor(agx_start_block(ctx), join);
   b->cursor = agx_after_block(join);
   agx_instr *phi = agx_phi_to(b, agx_temp(ctx, AGX_SIZE_32), 1);
   phi->src[0] = split->dest[2];

   /* Size checking sees all three writes. Only the use of old disagrees.
    * Skip each printed instruction, keeping the diagnostics consecutive.
    */
   EXPECT_EXIT(validate(), ::testing::ExitedWithCode(1),
               "^Invalid defs after test\n[^\n]*\n"
               "Undefined phi source [0-9]+ after test\n[^\n]*\n"
               "source 0, expected el size 2, got el size 1\n[^\n]*\n+"
               "Invalid vectors after test");
}
#endif

} /* namespace */

#endif
