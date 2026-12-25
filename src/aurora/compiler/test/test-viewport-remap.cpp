/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"

namespace {

constexpr unsigned ROOT_B = 0x120;

nir_builder
vertex_shader()
{
   return nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options,
                                         "viewport remap");
}

nir_intrinsic_instr *
store(nir_builder *b, unsigned slot, nir_def *v, unsigned component = 0)
{
   nir_store_output(b, v, nir_imm_int(b, 0),
                    .write_mask = nir_component_mask(v->num_components),
                    .component = component,
                    .src_type = (nir_alu_type)(nir_type_uint | v->bit_size),
                    .io_semantics = {.location = slot, .num_slots = 1});
   return nir_instr_as_intrinsic(nir_builder_last_instr(b));
}

unsigned
count(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
         }
      }
   }
   return n;
}

/* The new x or y is pos * scale + w * offset if the root table has an address,
 * and the old one, as it is, if not. */
void
expect_remapped(nir_scalar value, nir_scalar pos, nir_scalar w, unsigned axis)
{
   value = nir_scalar_chase_movs(value);
   ASSERT_TRUE(nir_def_is_phi(value.def)) << "axis " << axis;

   unsigned moved = 0, kept = 0;
   nir_foreach_phi_src(src, nir_def_as_phi(value.def)) {
      nir_scalar s =
         nir_scalar_chase_movs(nir_get_scalar(src->src.ssa, value.comp));
      if (nir_scalar_equal(s, pos)) {
         ++kept;
         continue;
      }

      ASSERT_TRUE(nir_scalar_is_alu(s));
      ASSERT_EQ(nir_scalar_alu_op(s), nir_op_ffma);
      EXPECT_TRUE(nir_alu_instr_no_reassoc(nir_def_as_alu(s.def)));
      EXPECT_TRUE(nir_scalar_equal(
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0)), pos));

      nir_scalar scale = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar move = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      ASSERT_TRUE(nir_scalar_is_alu(move));
      ASSERT_EQ(nir_scalar_alu_op(move), nir_op_fmul);
      EXPECT_TRUE(nir_scalar_equal(
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(move, 0)), w));
      nir_scalar offset =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(move, 1));

      /* struct agx_viewport_remap */
      ASSERT_TRUE(nir_scalar_is_intrinsic(scale));
      EXPECT_EQ(nir_scalar_intrinsic_op(scale),
                nir_intrinsic_load_global_constant);
      EXPECT_EQ(scale.comp, axis);
      EXPECT_EQ(offset.def, scale.def);
      EXPECT_EQ(offset.comp, 2 + axis);
      ++moved;
   }
   EXPECT_EQ(moved, 1u);
   EXPECT_EQ(kept, 1u);
}

} // namespace

TEST(ViewportRemap, WholePosition)
{
   nir_builder b = vertex_shader();
   nir_def *pos = agx_test_load_preamble(&b, 4, 32, 0);
   nir_intrinsic_instr *st = store(&b, VARYING_SLOT_POS, pos);

   ASSERT_TRUE(agx_nir_lower_viewport_remap(b.shader, ROOT_B));
   nir_validate_shader(b.shader, "viewport remap");

   nir_scalar w = nir_get_scalar(pos, 3);
   for (unsigned c = 0; c < 2; ++c)
      expect_remapped(nir_get_scalar(st->src[0].ssa, c), nir_get_scalar(pos, c),
                      w, c);
   for (unsigned c = 2; c < 4; ++c)
      EXPECT_TRUE(nir_scalar_equal(
         nir_scalar_chase_movs(nir_get_scalar(st->src[0].ssa, c)),
         nir_get_scalar(pos, c)));

   /* The address and the first entry. */
   EXPECT_EQ(count(b.shader, nir_intrinsic_load_global_constant), 2u);
   ralloc_free(b.shader);
}

/* One store for each component, w first, and other outputs in between. */
TEST(ViewportRemap, SplitPosition)
{
   nir_builder b = vertex_shader();
   nir_def *pos[4];
   nir_intrinsic_instr *st[4];

   for (int c = 3; c >= 0; --c) {
      pos[c] = agx_test_load_preamble(&b, 1, 32, 2 * c);
      st[c] = store(&b, VARYING_SLOT_POS, pos[c], c);
      store(&b, VARYING_SLOT_VAR0, pos[c], c);
   }

   ASSERT_TRUE(agx_nir_lower_viewport_remap(b.shader, ROOT_B));
   nir_validate_shader(b.shader, "viewport remap");

   nir_scalar w = nir_get_scalar(pos[3], 0);
   for (unsigned c = 0; c < 2; ++c)
      expect_remapped(nir_get_scalar(st[c]->src[0].ssa, 0),
                      nir_get_scalar(pos[c], 0), w, c);
   EXPECT_EQ(st[2]->src[0].ssa, pos[2]);
   EXPECT_EQ(st[3]->src[0].ssa, pos[3]);
   EXPECT_EQ(count(b.shader, nir_intrinsic_store_output), 8u);
   ralloc_free(b.shader);
}

/* The viewport index can be written after the position. It picks the entry, but
 * none behind the last one. */
TEST(ViewportRemap, ViewportIndex)
{
   nir_builder b = vertex_shader();
   store(&b, VARYING_SLOT_POS, agx_test_load_preamble(&b, 4, 32, 0));
   nir_def *index = agx_test_load_preamble(&b, 1, 32, 8);
   store(&b, VARYING_SLOT_VIEWPORT, index);

   ASSERT_TRUE(agx_nir_lower_viewport_remap(b.shader, ROOT_B));
   nir_validate_shader(b.shader, "viewport remap");

   bool clamped = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            clamped |= alu->op == nir_op_umin &&
                       alu->src[0].src.ssa == index &&
                       nir_src_as_uint(alu->src[1].src) == 15;
         }
      }
   }
   EXPECT_TRUE(clamped);
   ralloc_free(b.shader);
}

TEST(ViewportRemap, NoPosition)
{
   nir_builder b = vertex_shader();
   nir_def *v = agx_test_load_preamble(&b, 4, 32, 0);
   nir_intrinsic_instr *st = store(&b, VARYING_SLOT_VAR0, v);

   agx_nir_lower_viewport_remap(b.shader, ROOT_B);
   nir_validate_shader(b.shader, "viewport remap");
   EXPECT_EQ(st->src[0].ssa, v);
   EXPECT_EQ(count(b.shader, nir_intrinsic_load_global_constant), 0u);
   ralloc_free(b.shader);
}

/* Outputs computed after position stay below the remap branch so they do not
 * remain live across the conditional block, while every store_output still
 * lands in the final block. */
TEST(ViewportRemap, KeepsLaterVaryingsBelowBranch)
{
   nir_builder b = vertex_shader();
   nir_def *pos = agx_test_load_preamble(&b, 4, 32, 0);
   nir_intrinsic_instr *pos_st = store(&b, VARYING_SLOT_POS, pos);
   nir_def *later = agx_test_load_preamble(&b, 4, 32, 8);
   nir_intrinsic_instr *var_st = store(&b, VARYING_SLOT_VAR0, later);

   ASSERT_TRUE(agx_nir_lower_viewport_remap(b.shader, ROOT_B));
   nir_validate_shader(b.shader, "viewport remap");

   nir_block *last = nir_impl_last_block(nir_shader_get_entrypoint(b.shader));
   EXPECT_EQ(nir_def_instr(later)->block, last);
   EXPECT_EQ(pos_st->instr.block, last);
   EXPECT_EQ(var_st->instr.block, last);

   nir_scalar w = nir_get_scalar(pos, 3);
   for (unsigned c = 0; c < 2; ++c)
      expect_remapped(nir_get_scalar(pos_st->src[0].ssa, c),
                      nir_get_scalar(pos, c), w, c);
   ralloc_free(b.shader);
}

TEST(ViewportRemap, ViewportIndexKeepsLaterVaryingsBelowBranch)
{
   nir_builder b = vertex_shader();
   nir_def *pos = agx_test_load_preamble(&b, 4, 32, 0);
   nir_intrinsic_instr *pos_st = store(&b, VARYING_SLOT_POS, pos);
   nir_def *index = agx_test_load_preamble(&b, 1, 32, 8);
   nir_intrinsic_instr *vp_st = store(&b, VARYING_SLOT_VIEWPORT, index);
   nir_def *later = agx_test_load_preamble(&b, 4, 32, 12);
   nir_intrinsic_instr *var_st = store(&b, VARYING_SLOT_VAR0, later);

   ASSERT_TRUE(agx_nir_lower_viewport_remap(b.shader, ROOT_B));
   nir_validate_shader(b.shader, "viewport remap");

   nir_block *last = nir_impl_last_block(nir_shader_get_entrypoint(b.shader));
   EXPECT_EQ(nir_def_instr(later)->block, last);
   EXPECT_EQ(pos_st->instr.block, last);
   EXPECT_EQ(vp_st->instr.block, last);
   EXPECT_EQ(var_st->instr.block, last);
   ralloc_free(b.shader);
}
