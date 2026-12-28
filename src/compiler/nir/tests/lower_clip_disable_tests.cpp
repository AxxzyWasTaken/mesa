/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>

#include "nir_test.h"

/* A vertex shader with clip distances and cull distances behind them. Distance
 * i is i + 1 before the pass.
 */
class nir_lower_clip_disable_test : public nir_test {
protected:
   nir_lower_clip_disable_test()
      : nir_test::nir_test("nir_lower_clip_disable_test", MESA_SHADER_VERTEX)
   {
      b->shader->info.io_lowered = true;
   }

   void sizes(unsigned clip, unsigned cull)
   {
      b->shader->info.clip_distance_array_size = clip;
      b->shader->info.cull_distance_array_size = cull;
   }

   /* Store distances first to first + count - 1, all in one slot. */
   void store(unsigned first, unsigned count, unsigned location,
              unsigned num_slots, nir_def *offset)
   {
      nir_def *values[4];
      for (unsigned i = 0; i < count; ++i)
         values[i] = nir_imm_float(b, first + i + 1);

      nir_intrinsic_instr *store =
         nir_store_output(b, nir_vec(b, values, count), offset);
      nir_intrinsic_set_component(store, first % 4);
      nir_intrinsic_set_src_type(store, nir_type_float32);
      nir_io_semantics semantics = {};
      semantics.location = location;
      semantics.num_slots = num_slots;
      nir_intrinsic_set_io_semantics(store, semantics);
   }

   void store(unsigned first, unsigned count)
   {
      store(first, count, VARYING_SLOT_CLIP_DIST0 + first / 4, 1,
            nir_imm_int(b, 0));
   }

   bool run(unsigned enable)
   {
      const bool progress = nir_lower_clip_disable(b->shader, enable);
      nir_validate_shader(b->shader, "nir_lower_clip_disable");
      NIR_PASS(_, b->shader, nir_opt_constant_folding);
      return progress;
   }

   /* The value that the shader writes to a distance now. */
   float distance(unsigned index)
   {
      float value = NAN;

      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;

            const unsigned base =
               4 * (nir_intrinsic_io_semantics(intr).location -
                    VARYING_SLOT_CLIP_DIST0 + nir_src_as_uint(intr->src[1])) +
               nir_intrinsic_component(intr);
            if (index < base || index >= base + intr->num_components)
               continue;

            nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, index - base);
            EXPECT_TRUE(nir_scalar_is_const(s));
            if (nir_scalar_is_const(s))
               value = nir_scalar_as_float(s);
         }
      }
      return value;
   }
};

TEST_F(nir_lower_clip_disable_test, all_enabled)
{
   sizes(2, 1);
   store(0, 3);

   /* A plane without a distance changes nothing. */
   ASSERT_FALSE(run(0x3));
   ASSERT_FALSE(run(0xb));
   EXPECT_EQ(distance(0), 1.0f);
   EXPECT_EQ(distance(1), 2.0f);
   EXPECT_EQ(distance(2), 3.0f);
}

TEST_F(nir_lower_clip_disable_test, one_enabled)
{
   sizes(2, 0);
   store(0, 1);
   store(1, 1);

   ASSERT_TRUE(run(0x2));
   EXPECT_EQ(distance(0), 0.0f);
   EXPECT_EQ(distance(1), 2.0f);
}

TEST_F(nir_lower_clip_disable_test, second_slot)
{
   sizes(6, 0);
   store(0, 4);
   store(4, 2);

   ASSERT_TRUE(run(0x2d));
   for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(distance(i), i == 1 || i == 4 ? 0.0f : i + 1.0f) << i;
}

TEST_F(nir_lower_clip_disable_test, cull_distances_stay)
{
   sizes(2, 3);
   store(0, 4);
   store(4, 1);

   ASSERT_TRUE(run(0x1));
   EXPECT_EQ(distance(0), 1.0f);
   EXPECT_EQ(distance(1), 0.0f);
   for (unsigned i = 2; i < 5; ++i)
      EXPECT_EQ(distance(i), i + 1.0f);
}

TEST_F(nir_lower_clip_disable_test, only_cull_distances)
{
   sizes(0, 2);
   store(0, 2);

   ASSERT_FALSE(run(0x1));
   EXPECT_EQ(distance(0), 1.0f);
   EXPECT_EQ(distance(1), 2.0f);
}

/* The slot is only known after constant folding. */
TEST_F(nir_lower_clip_disable_test, indirect_slot)
{
   sizes(6, 2);
   for (unsigned slot = 0; slot < 2; ++slot) {
      store(4 * slot, 4, VARYING_SLOT_CLIP_DIST0, 2,
            nir_iadd(b, nir_imm_int(b, slot), nir_imm_int(b, 0)));
   }

   ASSERT_TRUE(run(0x12));
   for (unsigned i = 0; i < 8; ++i) {
      const bool kept = i == 1 || i == 4 || i >= 6;
      EXPECT_EQ(distance(i), kept ? i + 1.0f : 0.0f) << i;
   }
}
