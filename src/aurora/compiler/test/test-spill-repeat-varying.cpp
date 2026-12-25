/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "agx_test_spill.h"

/*
 * A varying is reloaded by interpolating it again, and so is arithmetic on it,
 * instead of going through scratch. On AGX3 that includes the 1/w it is scaled
 * by, whose two halves register allocation must keep together.
 */

namespace {

constexpr unsigned W_CF = 3;
constexpr unsigned V_CF = 8;

struct target {
   enum agx_isa_encoding encoding;
   enum agx_chip chip;
};

const target agx3_targets[] = {
   {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G},
};

class SpillVarying : public testing::Test {
 protected:
   SpillVarying()
   {
      mem = ralloc_context(NULL);
   }

   ~SpillVarying()
   {
      ralloc_free(mem);
   }

   void start(target t)
   {
      b = agx_test_builder(mem);
      key = {};
      key.dev.encoding = t.encoding;
      key.dev.chip = t.chip;
      key.dev.emit_agx3d = t.chip == AGX_CHIP_G18G;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;
   }

   /* A value that cannot be computed again */
   agx_index leaf(unsigned i)
   {
      return agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
   }

   agx_index center_rcp_w()
   {
      agx_index rhw = agx_temp(b->shader, AGX_SIZE_32);
      agx_rhw_interp_agx3_to(b, rhw, agx_immediate(W_CF), agx_zero(),
                             AGX_INTERPOLATION_CENTER);
      return agx_persp_rcp_agx3(b, rhw, W_CF);
   }

   agx_index varying(unsigned c, agx_index rcp_w)
   {
      agx_index raw = agx_temp(b->shader, AGX_SIZE_32);
      agx_interp_agx3_to(b, raw, agx_immediate(V_CF + c), agx_zero(),
                         AGX_INTERPOLATION_CENTER, true);
      return agx_persp_mul_agx3(b, raw, rcp_w, V_CF + c);
   }

   /* More values than fit a budget of 16 halves, all read before the rest */
   void peak()
   {
      agx_index p[8];
      for (unsigned i = 0; i < 8; ++i)
         p[i] = leaf(10 + i);
      for (unsigned i = 0; i < 8; ++i)
         agx_unit_test(b, p[i]);
   }

   void spill()
   {
      agx_compute_liveness(b->shader);
      agx_test_spill(b->shader, 16);
      agx_validate(b->shader, "test");
   }

   unsigned count(enum agx_opcode op)
   {
      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I)
         n += I->op == op;
      return n;
   }

   unsigned scratch()
   {
      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I)
         n +=
            I->op == AGX_OPCODE_MOV && (I->src[0].memory || I->dest[0].memory);
      return n;
   }

   void *mem;
   agx_builder *b;
   agx_shader_key key = {};
};

} // namespace

TEST_F(SpillVarying, Agx3InterpolatesAgain)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index rcp_w = center_rcp_w();
      agx_index v[2] = {varying(0, rcp_w), varying(1, rcp_w)};
      agx_unit_test(b, v[0]);
      agx_unit_test(b, v[1]);
      peak();
      agx_unit_test(b, v[0]);
      agx_unit_test(b, v[1]);
      spill();

      EXPECT_EQ(scratch(), 0u);
      EXPECT_EQ(count(AGX_OPCODE_INTERP_AGX3), 4u);
      EXPECT_EQ(count(AGX_OPCODE_PERSP_MUL_AGX3), 4u);

      /* The RHW never leaves its reciprocal */
      EXPECT_EQ(count(AGX_OPCODE_RHW_INTERP_AGX3), 1u);
      EXPECT_EQ(count(AGX_OPCODE_PERSP_RCP_AGX3), 1u);
      EXPECT_GE(count(AGX_OPCODE_CENTER_RCP_W_AGX3), 1u);

      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_CENTER_RCP_W_AGX3)
            EXPECT_EQ(I->imm, W_CF);
      }
   }
}

TEST_F(SpillVarying, Agx3RepeatsArithmeticOnVaryings)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index v = varying(0, center_rcp_w());
      agx_index x = agx_fmul(b, v, agx_uniform(2, AGX_SIZE_32));
      agx_unit_test(b, x);
      peak();
      agx_unit_test(b, x);
      spill();

      EXPECT_EQ(scratch(), 0u);
      EXPECT_EQ(count(AGX_OPCODE_FMUL), 2u);
      EXPECT_EQ(count(AGX_OPCODE_INTERP_AGX3), 2u);
   }
}

/* While 1/w is in a register, a varying is scaled by that one. */
TEST_F(SpillVarying, Agx3SharesResidentReciprocal)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index rcp_w = center_rcp_w();
      agx_index v = varying(0, rcp_w);
      agx_unit_test(b, v);
      agx_index p[8];
      for (unsigned i = 0; i < 7; ++i)
         p[i] = leaf(10 + i);
      agx_unit_test(b, rcp_w);
      p[7] = leaf(17);
      for (unsigned i = 0; i < 8; ++i)
         agx_unit_test(b, p[i]);
      agx_unit_test(b, rcp_w);
      agx_unit_test(b, v);
      agx_unit_test(b, rcp_w);
      spill();

      EXPECT_EQ(scratch(), 0u);
      EXPECT_EQ(count(AGX_OPCODE_PERSP_MUL_AGX3), 2u);
      EXPECT_LE(count(AGX_OPCODE_CENTER_RCP_W_AGX3), 1u);
   }
}

/* The packer follows an interpolation token to its producer. */
TEST_F(SpillVarying, Agx3KeepsTokenInterpolationInScratch)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index token = agx_temp(b->shader, AGX_SIZE_32);
      agx_itrcoords_agx3_to(b, token, leaf(1), AGX_INTERPOLATION_CENTROID);
      agx_index raw = agx_temp(b->shader, AGX_SIZE_32);
      agx_interp_agx3_to(b, raw, agx_immediate(V_CF), token,
                         AGX_INTERPOLATION_CENTROID, false);
      agx_unit_test(b, raw);
      peak();
      agx_unit_test(b, raw);
      spill();

      EXPECT_EQ(count(AGX_OPCODE_INTERP_AGX3), 1u);
      EXPECT_EQ(scratch(), 2u);
   }
}

/* The first interpolation of a program without samples carries its input start
 * mark, so it stays where it is. */
TEST_F(SpillVarying, Agx3KeepsInputStartWithoutSamples)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index rcp_w = center_rcp_w();
      agx_index v[9];
      for (unsigned i = 0; i < 9; ++i)
         v[i] = varying(i, rcp_w);
      for (unsigned i = 0; i < 9; ++i)
         agx_unit_test(b, v[i]);
      spill();

      EXPECT_EQ(count(AGX_OPCODE_CENTER_RCP_W_AGX3), 0u);
      EXPECT_EQ(count(AGX_OPCODE_INTERP_AGX3), 9u);
   }
}

TEST_F(SpillVarying, Agx3AllocationKeepsReciprocalPairTogether)
{
   for (const target &t : agx3_targets) {
      SCOPED_TRACE(t.chip);
      start(t);

      agx_index v = agx_temp(b->shader, AGX_SIZE_32);
      agx_center_rcp_w_agx3_to(b, v, W_CF);
      agx_unit_test(b, v);
      agx_ra(b->shader);

      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(count(AGX_OPCODE_CENTER_RCP_W_AGX3), 0u);
      EXPECT_EQ(count(AGX_OPCODE_RHW_INTERP_AGX3), 1u);

      const agx_instr *rhw = NULL;
      agx_foreach_instr_global(b->shader, I) {
         if (rhw) {
            ASSERT_EQ(I->op, AGX_OPCODE_PERSP_RCP_AGX3);
            EXPECT_EQ(I->src[0].type, AGX_INDEX_REGISTER);
            EXPECT_EQ(I->src[0].value, rhw->dest[0].value);
            EXPECT_EQ(I->dest[0].value, rhw->dest[0].value);
            EXPECT_EQ(I->imm, rhw->src[0].value);
            break;
         }
         if (I->op == AGX_OPCODE_RHW_INTERP_AGX3)
            rhw = I;
      }
      EXPECT_NE(rhw, nullptr);
   }
}

TEST_F(SpillVarying, Agx2IteratesOneComponentAgain)
{
   for (bool perspective : {false, true}) {
      SCOPED_TRACE(perspective);
      start({AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G});

      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      if (perspective) {
         agx_iterproj_to(b, vec, agx_immediate(V_CF), agx_immediate(W_CF),
                         agx_zero(), 4, AGX_INTERPOLATION_CENTER);
      } else {
         agx_iter_to(b, vec, agx_immediate(V_CF), agx_zero(), 4,
                     AGX_INTERPOLATION_CENTER);
      }

      agx_index c[4];
      agx_instr *split = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         split->dest[i] = c[i] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned i = 0; i < 4; ++i)
         agx_unit_test(b, c[i]);
      peak();
      agx_unit_test(b, c[2]);
      spill();

      EXPECT_EQ(scratch(), 0u);

      const enum agx_opcode op =
         perspective ? AGX_OPCODE_ITERPROJ : AGX_OPCODE_ITER;
      EXPECT_EQ(count(op), 2u);

      const agx_instr *last = NULL;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == op)
            last = I;
      }
      ASSERT_NE(last, nullptr);
      EXPECT_EQ(last->channels, 1u);
      EXPECT_EQ(agx_channels(last->dest[0]), 1u);
      EXPECT_EQ(last->src[0].value, V_CF + 2);
   }
}
