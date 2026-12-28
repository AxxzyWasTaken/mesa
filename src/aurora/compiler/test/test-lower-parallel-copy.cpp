/*
 * Copyright 2021 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>

#define CASE(copies, expected)                                                 \
   do {                                                                        \
      agx_builder *A = agx_test_builder(mem_ctx);                              \
      agx_builder *B = agx_test_builder(mem_ctx);                              \
                                                                               \
      agx_emit_parallel_copies(A, copies, ARRAY_SIZE(copies));                 \
                                                                               \
      {                                                                        \
         agx_builder *b = B;                                                   \
         expected;                                                             \
      }                                                                        \
                                                                               \
      ASSERT_SHADER_EQUAL(A->shader, B->shader);                               \
   } while (0)

class LowerParallelCopy : public testing::Test {
 protected:
   LowerParallelCopy()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~LowerParallelCopy()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
};

TEST_F(LowerParallelCopy, UnrelatedCopies)
{
   struct agx_copy test_1[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 4, .src = agx_register(6, AGX_SIZE_32)},
   };

   CASE(test_1, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(4, AGX_SIZE_32), agx_register(6, AGX_SIZE_32));
   });

   struct agx_copy test_2[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 4, .src = agx_register(5, AGX_SIZE_16)},
   };

   CASE(test_2, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
      agx_mov_to(b, agx_register(4, AGX_SIZE_16), agx_register(5, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, RelatedSource)
{
   struct agx_copy test_1[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 4, .src = agx_register(2, AGX_SIZE_32)},
   };

   CASE(test_1, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(4, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
   });

   struct agx_copy test_2[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 4, .src = agx_register(1, AGX_SIZE_16)},
   };

   CASE(test_2, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
      agx_mov_to(b, agx_register(4, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, DependentCopies)
{
   struct agx_copy test_1[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 4, .src = agx_register(0, AGX_SIZE_32)},
   };

   CASE(test_1, {
      agx_mov_to(b, agx_register(4, AGX_SIZE_32), agx_register(0, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
   });

   struct agx_copy test_2[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 4, .src = agx_register(0, AGX_SIZE_16)},
   };

   CASE(test_2, {
      agx_mov_to(b, agx_register(4, AGX_SIZE_16), agx_register(0, AGX_SIZE_16));
      agx_mov_to(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, ManyDependentCopies)
{
   struct agx_copy test_1[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 4, .src = agx_register(0, AGX_SIZE_32)},
      {.dest = 8, .src = agx_register(6, AGX_SIZE_32)},
      {.dest = 6, .src = agx_register(4, AGX_SIZE_32)},
   };

   CASE(test_1, {
      agx_mov_to(b, agx_register(8, AGX_SIZE_32), agx_register(6, AGX_SIZE_32));
      agx_mov_to(b, agx_register(6, AGX_SIZE_32), agx_register(4, AGX_SIZE_32));
      agx_mov_to(b, agx_register(4, AGX_SIZE_32), agx_register(0, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
   });

   struct agx_copy test_2[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 2, .src = agx_register(0, AGX_SIZE_16)},
      {.dest = 4, .src = agx_register(3, AGX_SIZE_16)},
      {.dest = 3, .src = agx_register(2, AGX_SIZE_16)},
   };

   CASE(test_2, {
      agx_mov_to(b, agx_register(4, AGX_SIZE_16), agx_register(3, AGX_SIZE_16));
      agx_mov_to(b, agx_register(3, AGX_SIZE_16), agx_register(2, AGX_SIZE_16));
      agx_mov_to(b, agx_register(2, AGX_SIZE_16), agx_register(0, AGX_SIZE_16));
      agx_mov_to(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, Swap)
{
   struct agx_copy test_1[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 2, .src = agx_register(0, AGX_SIZE_32)},
   };

   CASE(test_1, {
      agx_swap(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
   });

   struct agx_copy test_2[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 1, .src = agx_register(0, AGX_SIZE_16)},
   };

   CASE(test_2, {
      agx_swap(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, Cycle3)
{
   struct agx_copy test[] = {
      {.dest = 0, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 1, .src = agx_register(2, AGX_SIZE_16)},
      {.dest = 2, .src = agx_register(0, AGX_SIZE_16)},
   };

   CASE(test, {
      agx_swap(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
      agx_swap(b, agx_register(1, AGX_SIZE_16), agx_register(2, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, Immediate64)
{
   agx_index imm = agx_immediate(10);
   imm.size = AGX_SIZE_64;

   struct agx_copy test_1[] = {
      {.dest = 4, .src = imm},
   };

   CASE(test_1, {
      agx_mov_imm_to(b, agx_register(4, AGX_SIZE_32), 10);
      agx_mov_imm_to(b, agx_register(6, AGX_SIZE_32), 0);
   });
}

/* Test case from Hack et al */
TEST_F(LowerParallelCopy, TwoSwaps)
{
   struct agx_copy test[] = {
      {.dest = 4, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 6, .src = agx_register(4, AGX_SIZE_32)},
      {.dest = 2, .src = agx_register(6, AGX_SIZE_32)},
      {.dest = 8, .src = agx_register(8, AGX_SIZE_32)},
   };

   CASE(test, {
      agx_swap(b, agx_register(4, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_swap(b, agx_register(6, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
   });
}

TEST_F(LowerParallelCopy, VectorizeAlignedHalfRegs)
{
   struct agx_copy test[] = {
      {.dest = 0, .src = agx_register(10, AGX_SIZE_16)},
      {.dest = 1, .src = agx_register(11, AGX_SIZE_16)},
      {.dest = 2, .src = agx_uniform(8, AGX_SIZE_16)},
      {.dest = 3, .src = agx_uniform(9, AGX_SIZE_16)},
   };

   CASE(test, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_register(10, AGX_SIZE_32));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32), agx_uniform(8, AGX_SIZE_32));
   });
}

TEST_F(LowerParallelCopy, StackCopies)
{
   struct agx_copy test[] = {
      {.dest = 21, .dest_mem = true, .src = agx_register(20, AGX_SIZE_16)},
      {.dest = 22, .dest_mem = true, .src = agx_register(22, AGX_SIZE_32)},
      {.dest = 0, .src = agx_memory_register(10, AGX_SIZE_16)},
      {.dest = 1, .src = agx_memory_register(11, AGX_SIZE_16)},
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(12, AGX_SIZE_16)},
      {.dest = 1, .dest_mem = true, .src = agx_memory_register(13, AGX_SIZE_16)},
      {.dest = 2,
       .dest_mem = true,
       .src = agx_memory_register(804, AGX_SIZE_32)},
      {.dest = 804,
       .dest_mem = true,
       .src = agx_memory_register(2, AGX_SIZE_32)},
      {.dest = 807,
       .dest_mem = true,
       .src = agx_memory_register(808, AGX_SIZE_16)},
      {.dest = 808,
       .dest_mem = true,
       .src = agx_memory_register(807, AGX_SIZE_16)},
   };

   CASE(test, {
      /* Vectorized fill */
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_memory_register(10, AGX_SIZE_32));

      /* Regular spills */
      agx_mov_to(b, agx_memory_register(21, AGX_SIZE_16),
                 agx_register(20, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(22, AGX_SIZE_32),
                 agx_register(22, AGX_SIZE_32));

      /* Vectorized stack->stack copy */
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(12, AGX_SIZE_32));

      agx_mov_to(b, agx_memory_register(0, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));

      /* Stack swap: 32-bit */
      agx_index temp1 = agx_register(4, AGX_SIZE_32);
      agx_index temp2 = agx_register(6, AGX_SIZE_32);
      agx_index spilled_gpr_vec2 = agx_register(0, AGX_SIZE_32);
      spilled_gpr_vec2.channels_m1++;

      agx_mov_to(b, temp1, agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(b, temp2, agx_memory_register(804, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(804, AGX_SIZE_32), temp1);
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_32), temp2);

      /* Stack swap: 16-bit */
      spilled_gpr_vec2.size = AGX_SIZE_16;
      temp1.size = AGX_SIZE_16;
      temp2.size = AGX_SIZE_16;

      agx_mov_to(b, temp1, agx_memory_register(807, AGX_SIZE_16));
      agx_mov_to(b, temp2, agx_memory_register(808, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(808, AGX_SIZE_16), temp1);
      agx_mov_to(b, agx_memory_register(807, AGX_SIZE_16), temp2);
   });
}

TEST_F(LowerParallelCopy, G17PStackCopiesAvoidDivergentShuffleScratch)
{
   struct agx_copy copies[] = {
      {.dest = 0,
       .dest_mem = true,
       .src = agx_memory_register(12, AGX_SIZE_32)},
   };

   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   actual->shader->key = &key;
   actual->shader->any_quad_divergent_shuffle = true;

   agx_emit_parallel_copies(actual, copies, ARRAY_SIZE(copies));
   agx_mov_to(expected, agx_register(4, AGX_SIZE_32),
              agx_memory_register(12, AGX_SIZE_32));
   agx_mov_to(expected, agx_memory_register(0, AGX_SIZE_32),
              agx_register(4, AGX_SIZE_32));

   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* Given registers replace the reserved prefix, for copies and for swaps */
TEST_F(LowerParallelCopy, MemoryCopiesUseGivenTemps)
{
   struct agx_copy copies[] = {
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(12, AGX_SIZE_32)},
      {.dest = 20,
       .dest_mem = true,
       .src = agx_memory_register(24, AGX_SIZE_32)},
      {.dest = 24,
       .dest_mem = true,
       .src = agx_memory_register(20, AGX_SIZE_32)},
   };
   const struct agx_pcopy_temps temps = {
      .gpr = agx_null(),
      .mem = {agx_register(30, AGX_SIZE_32), agx_register(44, AGX_SIZE_32)},
   };

   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);

   agx_emit_parallel_copies_temps(actual, copies, ARRAY_SIZE(copies), &temps);
   agx_mov_to(expected, temps.mem[0], agx_memory_register(12, AGX_SIZE_32));
   agx_mov_to(expected, agx_memory_register(0, AGX_SIZE_32), temps.mem[0]);
   agx_mov_to(expected, temps.mem[0], agx_memory_register(20, AGX_SIZE_32));
   agx_mov_to(expected, temps.mem[1], agx_memory_register(24, AGX_SIZE_32));
   agx_mov_to(expected, agx_memory_register(24, AGX_SIZE_32), temps.mem[0]);
   agx_mov_to(expected, agx_memory_register(20, AGX_SIZE_32), temps.mem[1]);

   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerParallelCopy, CountsMemoryTemps)
{
   const agx_index m0 = agx_memory_register(0, AGX_SIZE_32);
   const agx_index m2 = agx_memory_register(2, AGX_SIZE_32);
   const agx_index m8 = agx_memory_register(8, AGX_SIZE_32);
   agx_index imm = agx_immediate(7);
   imm.size = AGX_SIZE_32;

   const struct agx_copy gpr[] = {
      {.dest = 0, .dest_mem = true, .src = agx_register(4, AGX_SIZE_32)},
      {.dest = 4, .src = m2},
      {.dest = 8, .src = imm},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(gpr, ARRAY_SIZE(gpr)), 0u);

   const struct agx_copy path[] = {
      {.dest = 0, .dest_mem = true, .src = m8},
      {.dest = 2, .dest_mem = true, .src = imm},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(path, ARRAY_SIZE(path)), 1u);

   const struct agx_copy cycle[] = {
      {.dest = 0, .dest_mem = true, .src = m2},
      {.dest = 2, .dest_mem = true, .src = m0},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(cycle, ARRAY_SIZE(cycle)), 2u);
}

TEST_F(LowerParallelCopy, CountsMemoryTempsAcyclicChainVsCycle)
{
   const agx_index m0 = agx_memory_register(0, AGX_SIZE_32);
   const agx_index m2 = agx_memory_register(2, AGX_SIZE_32);
   const agx_index m4 = agx_memory_register(4, AGX_SIZE_32);
   const agx_index m6 = agx_memory_register(6, AGX_SIZE_32);
   agx_index imm = agx_immediate(3);
   imm.size = AGX_SIZE_32;

   /* Acyclic shift chains peel completely and only need 1 scratch register. */
   const struct agx_copy shift_fwd[] = {
      {.dest = 0, .dest_mem = true, .src = m2},
      {.dest = 2, .dest_mem = true, .src = m4},
      {.dest = 4, .dest_mem = true, .src = m6},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(shift_fwd, ARRAY_SIZE(shift_fwd)),
             1u);

   const struct agx_copy shift_rev_with_imm[] = {
      {.dest = 2, .dest_mem = true, .src = m0},
      {.dest = 4, .dest_mem = true, .src = m2},
      {.dest = 6, .dest_mem = true, .src = m4},
      {.dest = 8, .dest_mem = true, .src = imm},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(shift_rev_with_imm,
                                           ARRAY_SIZE(shift_rev_with_imm)),
             1u);

   /* Pure 3-cycle needs 2 temps. */
   const struct agx_copy cycle3[] = {
      {.dest = 0, .dest_mem = true, .src = m2},
      {.dest = 2, .dest_mem = true, .src = m4},
      {.dest = 4, .dest_mem = true, .src = m0},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(cycle3, ARRAY_SIZE(cycle3)), 2u);

   /* Cycle plus acyclic tail peels the tail and still needs 2 temps. */
   const struct agx_copy cycle_with_tail[] = {
      {.dest = 8, .dest_mem = true, .src = m0},
      {.dest = 0, .dest_mem = true, .src = m2},
      {.dest = 2, .dest_mem = true, .src = m0},
   };
   EXPECT_EQ(agx_parallel_copies_mem_temps(cycle_with_tail,
                                           ARRAY_SIZE(cycle_with_tail)),
             2u);

   /* Mixed 64-bit/32-bit overlapping cycle conservatively reports 2 temps. */
   const struct agx_copy mixed_cycle[] = {
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(4, AGX_SIZE_64)},
      {.dest = 4, .dest_mem = true, .src = agx_memory_register(2, AGX_SIZE_32)},
      {.dest = 6, .dest_mem = true, .src = agx_memory_register(0, AGX_SIZE_32)},
   };
   EXPECT_EQ(
      agx_parallel_copies_mem_temps(mixed_cycle, ARRAY_SIZE(mixed_cycle)), 2u);
}

TEST_F(LowerParallelCopy, MemoryCycle3And4Optimal2K)
{
   /* Pure 3-cycle lowers in 6 stack ops (2*k) instead of 8 (2 swaps). */
   struct agx_copy cycle3[] = {
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(2, AGX_SIZE_32)},
      {.dest = 2, .dest_mem = true, .src = agx_memory_register(4, AGX_SIZE_32)},
      {.dest = 4, .dest_mem = true, .src = agx_memory_register(0, AGX_SIZE_32)},
   };

   CASE(cycle3, {
      agx_index t1 = agx_register(4, AGX_SIZE_32);
      agx_index t2 = agx_register(6, AGX_SIZE_32);
      agx_mov_to(b, t2, agx_memory_register(0, AGX_SIZE_32));
      agx_mov_to(b, t1, agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(0, AGX_SIZE_32), t1);
      agx_mov_to(b, t1, agx_memory_register(4, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_32), t1);
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32), t2);
   });

   /* Pure 4-cycle with explicit RA temps lowers in 8 stack ops (2*k) instead
    * of 12 (3 swaps). */
   struct agx_copy cycle4[] = {
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(2, AGX_SIZE_32)},
      {.dest = 2, .dest_mem = true, .src = agx_memory_register(4, AGX_SIZE_32)},
      {.dest = 4, .dest_mem = true, .src = agx_memory_register(6, AGX_SIZE_32)},
      {.dest = 6, .dest_mem = true, .src = agx_memory_register(0, AGX_SIZE_32)},
   };
   const struct agx_pcopy_temps temps = {
      .gpr = agx_null(),
      .mem = {agx_register(10, AGX_SIZE_32), agx_register(12, AGX_SIZE_32)},
   };

   {
      agx_builder *actual = agx_test_builder(mem_ctx);
      agx_builder *expected = agx_test_builder(mem_ctx);
      agx_emit_parallel_copies_temps(actual, cycle4, ARRAY_SIZE(cycle4),
                                     &temps);
      agx_mov_to(expected, temps.mem[1], agx_memory_register(0, AGX_SIZE_32));
      agx_mov_to(expected, temps.mem[0], agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(expected, agx_memory_register(0, AGX_SIZE_32), temps.mem[0]);
      agx_mov_to(expected, temps.mem[0], agx_memory_register(4, AGX_SIZE_32));
      agx_mov_to(expected, agx_memory_register(2, AGX_SIZE_32), temps.mem[0]);
      agx_mov_to(expected, temps.mem[0], agx_memory_register(6, AGX_SIZE_32));
      agx_mov_to(expected, agx_memory_register(4, AGX_SIZE_32), temps.mem[0]);
      agx_mov_to(expected, agx_memory_register(6, AGX_SIZE_32), temps.mem[1]);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* Pure 16-bit 3-cycle lowers in 6 half-word stack ops. */
   struct agx_copy cycle3_16[] = {
      {.dest = 1, .dest_mem = true, .src = agx_memory_register(3, AGX_SIZE_16)},
      {.dest = 3, .dest_mem = true, .src = agx_memory_register(5, AGX_SIZE_16)},
      {.dest = 5, .dest_mem = true, .src = agx_memory_register(1, AGX_SIZE_16)},
   };

   CASE(cycle3_16, {
      agx_index t1 = agx_register(4, AGX_SIZE_16);
      agx_index t2 = agx_register(6, AGX_SIZE_16);
      agx_mov_to(b, t2, agx_memory_register(1, AGX_SIZE_16));
      agx_mov_to(b, t1, agx_memory_register(3, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(1, AGX_SIZE_16), t1);
      agx_mov_to(b, t1, agx_memory_register(5, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(3, AGX_SIZE_16), t1);
      agx_mov_to(b, agx_memory_register(5, AGX_SIZE_16), t2);
   });

   /* Negative control: mixed-width cycle falls back cleanly to swap lowering. */
   struct agx_copy mixed[] = {
      {.dest = 0, .dest_mem = true, .src = agx_memory_register(2, AGX_SIZE_32)},
      {.dest = 2, .dest_mem = true, .src = agx_memory_register(1, AGX_SIZE_16)},
      {.dest = 3, .dest_mem = true, .src = agx_memory_register(0, AGX_SIZE_16)},
   };
   CASE(mixed, {
      agx_index t1 = agx_register(4, AGX_SIZE_32);
      agx_index t2 = agx_register(6, AGX_SIZE_32);
      agx_mov_to(b, t1, agx_memory_register(0, AGX_SIZE_32));
      agx_mov_to(b, t2, agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_32), t1);
      agx_mov_to(b, agx_memory_register(0, AGX_SIZE_32), t2);

      agx_index h1 = agx_register(4, AGX_SIZE_16);
      agx_index h2 = agx_register(6, AGX_SIZE_16);
      agx_mov_to(b, h1, agx_memory_register(2, AGX_SIZE_16));
      agx_mov_to(b, h2, agx_memory_register(3, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(3, AGX_SIZE_16), h1);
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_16), h2);
   });
}

#if 0
TEST_F(LowerParallelCopy, LooksLikeASwap) {
   struct agx_copy test[] = {
        { .dest = 0, .src = agx_register(2, AGX_SIZE_32) },
        { .dest = 2, .src = agx_register(0, AGX_SIZE_32) },
        { .dest = 4, .src = agx_register(2, AGX_SIZE_32) },
   };

   CASE(test, {
         agx_mov_to(b, agx_register(4, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
         agx_mov_to(b, agx_register(2, AGX_SIZE_32), agx_register(0, AGX_SIZE_32));
         agx_mov_to(b, agx_register(0, AGX_SIZE_32), agx_register(4, AGX_SIZE_32));
   });
}
#endif

TEST_F(LowerParallelCopy, EmptyCopies)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);

   agx_emit_parallel_copies(actual, NULL, 0);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerParallelCopy, MemoryOnlyAtFileEnd)
{
   struct agx_copy copies[] = {
      {.dest = 2047, .dest_mem = true,
       .src = agx_memory_register(2045, AGX_SIZE_16)},
   };

   CASE(copies, {
      agx_mov_to(b, agx_register(2, AGX_SIZE_16),
                 agx_memory_register(2045, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(2047, AGX_SIZE_16),
                 agx_register(2, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, MemoryOnly64AtFileEnd)
{
   struct agx_copy copies[] = {
      {.dest = 2044, .dest_mem = true,
       .src = agx_memory_register(2040, AGX_SIZE_64)},
   };

   CASE(copies, {
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(2040, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(2044, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(2042, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(2046, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
   });
}

TEST_F(LowerParallelCopy, IndependentClassesWithSameIndices)
{
   struct agx_copy copies[] = {
      {.dest = 8, .dest_mem = true,
       .src = agx_memory_register(10, AGX_SIZE_32)},
      {.dest = 8, .src = agx_register(10, AGX_SIZE_32)},
   };

   CASE(copies, {
      agx_mov_to(b, agx_register(8, AGX_SIZE_32),
                 agx_register(10, AGX_SIZE_32));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(10, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(8, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
   });
}

TEST_F(LowerParallelCopy, HighSlotMemoryAt8191)
{
   struct agx_copy copies[] = {
      {.dest = AGX_NUM_MODELED_REGS - 1,
       .dest_mem = true,
       .src = agx_memory_register(AGX_NUM_MODELED_REGS - 3, AGX_SIZE_16)},
   };

   CASE(copies, {
      agx_mov_to(b, agx_register(2, AGX_SIZE_16),
                 agx_memory_register(AGX_NUM_MODELED_REGS - 3, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(AGX_NUM_MODELED_REGS - 1, AGX_SIZE_16),
                 agx_register(2, AGX_SIZE_16));
   });
}

TEST_F(LowerParallelCopy, HighSlotMemory64AndSwap)
{
   struct agx_copy copies[] = {
      {.dest = AGX_NUM_MODELED_REGS - 4,
       .dest_mem = true,
       .src = agx_memory_register(AGX_NUM_MODELED_REGS - 8, AGX_SIZE_64)},
      {.dest = 4096,
       .dest_mem = true,
       .src = agx_memory_register(6000, AGX_SIZE_32)},
      {.dest = 6000,
       .dest_mem = true,
       .src = agx_memory_register(4096, AGX_SIZE_32)},
   };

   CASE(copies, {
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(AGX_NUM_MODELED_REGS - 8, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(AGX_NUM_MODELED_REGS - 4, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_memory_register(AGX_NUM_MODELED_REGS - 6, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(AGX_NUM_MODELED_REGS - 2, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));

      agx_index temp1 = agx_register(4, AGX_SIZE_32);
      agx_index temp2 = agx_register(6, AGX_SIZE_32);
      agx_mov_to(b, temp1, agx_memory_register(4096, AGX_SIZE_32));
      agx_mov_to(b, temp2, agx_memory_register(6000, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(6000, AGX_SIZE_32), temp1);
      agx_mov_to(b, agx_memory_register(4096, AGX_SIZE_32), temp2);
   });
}

/* Memory is written from a register only, so an immediate or uniform copied to
 * memory (a spilled phi's constant source) goes through the scratch register
 * of memory-memory copies. A 64-bit uniform is copied a word at a time.
 */
TEST_F(LowerParallelCopy, ImmediateAndUniformToMemory)
{
   agx_index imm = agx_immediate(7);
   imm.size = AGX_SIZE_32;

   struct agx_copy test[] = {
      {.dest = 4, .dest_mem = true, .src = imm},
      {.dest = 8, .dest_mem = true, .src = agx_uniform(6, AGX_SIZE_32)},
      {.dest = 12, .dest_mem = true, .src = agx_uniform(20, AGX_SIZE_64)},
      {.dest = 17, .dest_mem = true, .src = agx_uniform(9, AGX_SIZE_16)},
   };

   CASE(test, {
      agx_index scratch = agx_register(2, AGX_SIZE_32);

      agx_mov_imm_to(b, scratch, 7);
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32), scratch);
      agx_mov_to(b, scratch, agx_uniform(6, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(8, AGX_SIZE_32), scratch);
      agx_mov_to(b, scratch, agx_uniform(20, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(12, AGX_SIZE_32), scratch);
      agx_mov_to(b, scratch, agx_uniform(22, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(14, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_register(2, AGX_SIZE_16), agx_uniform(9, AGX_SIZE_16));
      agx_mov_to(b, agx_memory_register(17, AGX_SIZE_16),
                 agx_register(2, AGX_SIZE_16));
   });
}

/* When a memory copy reads a GPR overwritten by a GPR copy in the same
 * parallel copy (e.g. a spilled phi reading a live GPR while a GPR phi writes
 * that register), memory copies must run before GPR copies. */
TEST_F(LowerParallelCopy, MemoryReadsOverwrittenGprOrderedFirst)
{
   struct agx_copy test[] = {
      {.dest = 8, .dest_mem = false, .src = agx_register(10, AGX_SIZE_32)},
      {.dest = 4, .dest_mem = true, .src = agx_register(8, AGX_SIZE_32)},
   };

   CASE(test, {
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32),
                 agx_register(8, AGX_SIZE_32));
      agx_mov_to(b, agx_register(8, AGX_SIZE_32),
                 agx_register(10, AGX_SIZE_32));
   });
}

/* When a direct GPR->memory store reads a GPR overwritten by a GPR copy that
 * reads a preload in the reserved scratch prefix (r2..r7), and another memory
 * copy on the same edge uses scratch, emit the direct GPR->memory store first
 * (touching zero scratch), then the GPR copy (preserving r2), and finally the
 * scratch-using memory copy. */
TEST_F(LowerParallelCopy, MemoryReadsOverwrittenGprPreservesScratchPreload)
{
   agx_index five = agx_immediate(5);
   five.size = AGX_SIZE_32;

   struct agx_copy test[] = {
      {.dest = 8, .dest_mem = false, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 4, .dest_mem = true, .src = agx_register(8, AGX_SIZE_32)},
      {.dest = 8, .dest_mem = true, .src = five},
   };

   CASE(test, {
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32),
                 agx_register(8, AGX_SIZE_32));
      agx_mov_to(b, agx_register(8, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
      agx_mov_imm_to(b, agx_register(2, AGX_SIZE_32), 5);
      agx_mov_to(b, agx_memory_register(8, AGX_SIZE_32),
                 agx_register(2, AGX_SIZE_32));
   });
}

/* Repeated immediate, uniform, or memory sources written to multiple spill
 * slots reuse the reserved scratch register instead of reloading it per slot.
 */
TEST_F(LowerParallelCopy, ReusesScratchRegisterAcrossIdenticalMemorySources)
{
   agx_index zero = agx_immediate(0);
   zero.size = AGX_SIZE_32;

   struct agx_copy test[] = {
      {.dest = 4, .dest_mem = true, .src = zero},
      {.dest = 8, .dest_mem = true, .src = agx_register(12, AGX_SIZE_32)},
      {.dest = 12, .dest_mem = true, .src = zero},
      {.dest = 16, .dest_mem = true, .src = agx_uniform(6, AGX_SIZE_32)},
      {.dest = 20, .dest_mem = true, .src = zero},
      {.dest = 24, .dest_mem = true, .src = agx_uniform(6, AGX_SIZE_32)},
   };

   CASE(test, {
      agx_index scratch = agx_register(2, AGX_SIZE_32);

      agx_mov_imm_to(b, scratch, 0);
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_memory_register(12, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_memory_register(20, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_memory_register(8, AGX_SIZE_32),
                 agx_register(12, AGX_SIZE_32));
      agx_mov_to(b, scratch, agx_uniform(6, AGX_SIZE_32));
      agx_mov_to(b, agx_memory_register(16, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_memory_register(24, AGX_SIZE_32), scratch);
   });
}

/* Aligned pairs of 16-bit immediate parallel copies pack into a single 32-bit
 * mov_imm for both GPRs and spilled stack slots (also unlocking scratch-register
 * reuse across aligned zero-filled 16-bit vector spill slots). */
TEST_F(LowerParallelCopy, VectorizeAlignedImmediate16)
{
   struct agx_copy gpr[] = {
      {.dest = 0, .src = agx_immediate(0x1234)},
      {.dest = 1, .src = agx_immediate(0x5678)},
   };

   CASE(gpr, {
      agx_mov_imm_to(b, agx_register(0, AGX_SIZE_32), 0x56781234u);
   });

   struct agx_copy mem[] = {
      {.dest = 4, .dest_mem = true, .src = agx_immediate(0)},
      {.dest = 5, .dest_mem = true, .src = agx_immediate(0)},
      {.dest = 6, .dest_mem = true, .src = agx_immediate(0)},
      {.dest = 7, .dest_mem = true, .src = agx_immediate(0)},
   };

   CASE(mem, {
      agx_index scratch = agx_register(2, AGX_SIZE_32);
      agx_mov_imm_to(b, scratch, 0);
      agx_mov_to(b, agx_memory_register(4, AGX_SIZE_32), scratch);
      agx_mov_to(b, agx_memory_register(6, AGX_SIZE_32), scratch);
   });
}

/* Negative boundaries: unaligned odd destinations, out-of-range 16-bit
 * immediates, mixed immediate/register pairs, and modified float half sources
 * must not be vectorized into 32-bit operations. */
TEST_F(LowerParallelCopy, Immediate16AndModifierVectorizeNegativeBoundaries)
{
   agx_index oob = agx_immediate(0);
   oob.value = 0x10000u;

   struct agx_copy unaligned[] = {
      {.dest = 1, .src = agx_immediate(0x11)},
      {.dest = 2, .src = agx_immediate(0x22)},
      {.dest = 4, .src = oob},
      {.dest = 5, .src = agx_immediate(0x22)},
      {.dest = 6, .src = agx_immediate(0x33)},
      {.dest = 7, .src = agx_register(10, AGX_SIZE_16)},
      {.dest = 8, .src = agx_abs(agx_register(12, AGX_SIZE_16))},
      {.dest = 9, .src = agx_register(13, AGX_SIZE_16)},
   };

   CASE(unaligned, {
      agx_mov_imm_to(b, agx_register(1, AGX_SIZE_16), 0x11);
      agx_mov_imm_to(b, agx_register(2, AGX_SIZE_16), 0x22);
      agx_mov_imm_to(b, agx_register(4, AGX_SIZE_16), 0x10000u);
      agx_mov_imm_to(b, agx_register(5, AGX_SIZE_16), 0x22);
      agx_mov_imm_to(b, agx_register(6, AGX_SIZE_16), 0x33);
      agx_mov_to(b, agx_register(7, AGX_SIZE_16),
                 agx_register(10, AGX_SIZE_16));
      agx_mov_to(b, agx_register(8, AGX_SIZE_16),
                 agx_abs(agx_register(12, AGX_SIZE_16)));
      agx_mov_to(b, agx_register(9, AGX_SIZE_16),
                 agx_register(13, AGX_SIZE_16));
   });
}

/* Post-RA 64-bit lowering elides no-op register self-moves and copies the high
 * word before the low word when the destination overlaps the source's high
 * half. */
TEST_F(LowerParallelCopy, Lower64BitSelfMoveAndOverlap)
{
   agx_builder *actual = agx_test_builder(mem_ctx);
   agx_builder *expected = agx_test_builder(mem_ctx);

   /* Self-move: elided completely. */
   agx_mov_to(actual, agx_register(0, AGX_SIZE_64),
              agx_register(0, AGX_SIZE_64));
   /* Overlapping move (dst = r2..r5, src = r0..r3): high word first. */
   agx_mov_to(actual, agx_register(2, AGX_SIZE_64),
              agx_register(0, AGX_SIZE_64));
   /* Reverse overlap (dst = r0..r3, src = r2..r5): low word first. */
   agx_mov_to(actual, agx_register(0, AGX_SIZE_64),
              agx_register(2, AGX_SIZE_64));

   agx_lower_64bit_postra(actual->shader);

   agx_mov_to(expected, agx_register(4, AGX_SIZE_32),
              agx_register(2, AGX_SIZE_32));
   agx_mov_to(expected, agx_register(2, AGX_SIZE_32),
              agx_register(0, AGX_SIZE_32));
   agx_mov_to(expected, agx_register(0, AGX_SIZE_32),
              agx_register(2, AGX_SIZE_32));
   agx_mov_to(expected, agx_register(2, AGX_SIZE_32),
              agx_register(4, AGX_SIZE_32));

   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

#define CASE_AGX3(copies, temps_ptr, expected)                                 \
   do {                                                                        \
      agx_shader_key key = {};                                                 \
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;                               \
      key.dev.chip = AGX_CHIP_G17S;                                            \
      agx_builder *A = agx_test_builder(mem_ctx);                              \
      agx_builder *B = agx_test_builder(mem_ctx);                              \
      A->shader->key = &key;                                                   \
      B->shader->key = &key;                                                   \
                                                                               \
      agx_emit_parallel_copies_temps(A, copies, ARRAY_SIZE(copies),            \
                                     temps_ptr);                               \
                                                                               \
      {                                                                        \
         UNUSED agx_builder *b = B;                                            \
         expected;                                                             \
      }                                                                        \
                                                                               \
      ASSERT_SHADER_EQUAL(A->shader, B->shader);                               \
   } while (0)

TEST_F(LowerParallelCopy, Agx3SelfCopyWithModifier)
{
   struct agx_pcopy_temps temps = {
      .gpr = agx_register(10, AGX_SIZE_32),
      .mem = {agx_null(), agx_null()},
   };

   struct agx_copy self_abs[] = {
      {.dest = 0, .src = agx_abs(agx_register(0, AGX_SIZE_32))},
   };
   CASE_AGX3(self_abs, NULL, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_abs(agx_register(0, AGX_SIZE_32)));
   });
   CASE_AGX3(self_abs, &temps, {
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_abs(agx_register(0, AGX_SIZE_32)));
   });

   struct agx_copy self_and_reader[] = {
      {.dest = 0, .src = agx_abs(agx_register(0, AGX_SIZE_32))},
      {.dest = 4, .src = agx_register(0, AGX_SIZE_32)},
   };
   CASE_AGX3(self_and_reader, NULL, {
      agx_mov_to(b, agx_register(4, AGX_SIZE_32),
                 agx_register(0, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_abs(agx_register(0, AGX_SIZE_32)));
   });
   CASE_AGX3(self_and_reader, &temps, {
      agx_mov_to(b, agx_register(4, AGX_SIZE_32),
                 agx_register(0, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_abs(agx_register(0, AGX_SIZE_32)));
   });

   struct agx_copy self_plain[] = {
      {.dest = 0, .src = agx_register(0, AGX_SIZE_32)},
   };
   CASE_AGX3(self_plain, NULL, {});
   CASE_AGX3(self_plain, &temps, {});
}

TEST_F(LowerParallelCopy, Agx3Swap2CycleWithModifiers)
{
   struct agx_copy both_neg[] = {
      {.dest = 0, .src = agx_neg(agx_register(2, AGX_SIZE_32))},
      {.dest = 2, .src = agx_neg(agx_register(0, AGX_SIZE_32))},
   };
   CASE_AGX3(both_neg, NULL, {
      agx_swap(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_neg(agx_register(0, AGX_SIZE_32)));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_neg(agx_register(2, AGX_SIZE_32)));
   });

   struct agx_copy first_neg[] = {
      {.dest = 0, .src = agx_neg(agx_register(2, AGX_SIZE_32))},
      {.dest = 2, .src = agx_register(0, AGX_SIZE_32)},
   };
   CASE_AGX3(first_neg, NULL, {
      agx_swap(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_neg(agx_register(0, AGX_SIZE_32)));
   });

   struct agx_copy second_neg[] = {
      {.dest = 0, .src = agx_register(2, AGX_SIZE_32)},
      {.dest = 2, .src = agx_neg(agx_register(0, AGX_SIZE_32))},
   };
   CASE_AGX3(second_neg, NULL, {
      agx_swap(b, agx_register(0, AGX_SIZE_32), agx_register(2, AGX_SIZE_32));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_neg(agx_register(2, AGX_SIZE_32)));
   });

   struct agx_pcopy_temps temps = {
      .gpr = agx_register(6, AGX_SIZE_32),
      .mem = {agx_null(), agx_null()},
   };
   struct agx_copy both_with_temp[] = {
      {.dest = 0, .src = agx_abs(agx_register(2, AGX_SIZE_32))},
      {.dest = 2, .src = agx_neg(agx_abs(agx_register(0, AGX_SIZE_32)))},
   };
   CASE_AGX3(both_with_temp, &temps, {
      agx_mov_to(b, agx_register(6, AGX_SIZE_32),
                 agx_register(0, AGX_SIZE_32));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_abs(agx_register(2, AGX_SIZE_32)));
      agx_mov_to(b, agx_register(2, AGX_SIZE_32),
                 agx_neg(agx_abs(agx_register(6, AGX_SIZE_32))));
   });
}

TEST_F(LowerParallelCopy, Agx3Split32BitCopyDefersModifier)
{
   struct agx_copy split_cycle[] = {
      {.dest = 2, .src = agx_register(1, AGX_SIZE_16)},
      {.dest = 3, .src = agx_register(0, AGX_SIZE_16)},
      {.dest = 0, .src = agx_neg(agx_register(2, AGX_SIZE_32))},
   };
   CASE_AGX3(split_cycle, NULL, {
      agx_swap(b, agx_register(2, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
      agx_swap(b, agx_register(3, AGX_SIZE_16), agx_register(0, AGX_SIZE_16));
      agx_swap(b, agx_register(0, AGX_SIZE_16), agx_register(1, AGX_SIZE_16));
      agx_mov_to(b, agx_register(0, AGX_SIZE_32),
                 agx_neg(agx_register(0, AGX_SIZE_32)));
   });
}

TEST_F(LowerParallelCopy, Agx3MemoryCopyAndSwapWithModifiers)
{
   struct agx_copy mem_self[] = {
      {.dest = 0,
       .dest_mem = true,
       .src = agx_neg(agx_memory_register(0, AGX_SIZE_32))},
   };
   CASE_AGX3(mem_self, NULL, {
      agx_index scratch = agx_register(2, AGX_SIZE_32);
      agx_mov_to(b, scratch, agx_memory_register(0, AGX_SIZE_32));
      agx_mov_to(b, scratch, agx_neg(scratch));
      agx_mov_to(b, agx_memory_register(0, AGX_SIZE_32), scratch);
   });

   struct agx_copy mem_swap[] = {
      {.dest = 0,
       .dest_mem = true,
       .src = agx_neg(agx_memory_register(2, AGX_SIZE_32))},
      {.dest = 2,
       .dest_mem = true,
       .src = agx_abs(agx_memory_register(0, AGX_SIZE_32))},
   };
   CASE_AGX3(mem_swap, NULL, {
      agx_index t1 = agx_register(4, AGX_SIZE_32);
      agx_index t2 = agx_register(6, AGX_SIZE_32);
      agx_index s = agx_register(2, AGX_SIZE_32);
      agx_mov_to(b, t1, agx_memory_register(0, AGX_SIZE_32));
      agx_mov_to(b, t2, agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(b, t2, agx_neg(t2));
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_32), t1);
      agx_mov_to(b, agx_memory_register(0, AGX_SIZE_32), t2);
      agx_mov_to(b, s, agx_memory_register(2, AGX_SIZE_32));
      agx_mov_to(b, s, agx_abs(s));
      agx_mov_to(b, agx_memory_register(2, AGX_SIZE_32), s);
   });
}

#undef CASE_AGX3
