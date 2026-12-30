/*
 * Copyright 2021 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"
#include "util/lut.h"

#include <gtest/gtest.h>

#define CASE(instr, expected)                                                  \
   INSTRUCTION_CASE(instr, expected, agx_lower_pseudo)
#define NEGCASE(instr) CASE(instr, instr)

class LowerPseudo : public testing::Test {
 protected:
   LowerPseudo()
   {
      mem_ctx = ralloc_context(NULL);

      wx = agx_register(0, AGX_SIZE_32);
      wy = agx_register(2, AGX_SIZE_32);
      wz = agx_register(4, AGX_SIZE_32);
   }

   ~LowerPseudo()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
   agx_index wx, wy, wz;
};

TEST_F(LowerPseudo, Move)
{
   CASE(agx_mov_to(b, wx, wy), agx_bitop_to(b, wx, wy, agx_zero(), 0xA));
}

TEST_F(LowerPseudo, Agx3ImmediateMove)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   agx_mov_to(actual, wx, agx_immediate(7));

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   agx_mov_imm_to(expected, wx, 7);

   agx_lower_pseudo(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, Not)
{
   CASE(agx_not_to(b, wx, wy), agx_bitop_to(b, wx, wy, agx_zero(), 0x5));
}

/* No AGX3 table encodes an f32 add of two immediates, so every AGX3 encoding
 * (agx3b, agx3c, and agx3c re-encoded as agx3d for G18G) lowers it: an exact
 * sum folds to one literal move; modifiers or a clamp keep the add with the
 * first constant in the destination register. */
TEST_F(LowerPseudo, Agx3MaterializesImmediateFloatAdd)
{
   const struct {
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
   } encodings[] = {
      {AGX_ISA_ENCODING_AGX3B, false},
      {AGX_ISA_ENCODING_AGX3C, false},
      {AGX_ISA_ENCODING_AGX3C, true},
   };

   for (auto e : encodings) {
      SCOPED_TRACE(e.encoding * 2 + e.emit_agx3d);
      agx_shader_key key = {};
      key.dev.encoding = e.encoding;
      if (e.emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      /* +0 + -0 = +0, -0 + -0 = -0, 1 + -0 = 1, 1 + 1 = 2 */
      const uint8_t constants[] = {0x00, 0x80, 0x30, 0x30};
      const uint8_t addends[] = {0x80, 0x80, 0x80, 0x30};
      const uint32_t bits[] = {0x00000000, 0x80000000, 0x3f800000,
                               0x40000000};
      for (unsigned i = 0; i < ARRAY_SIZE(constants); ++i) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         actual->shader->key = &key;
         agx_fadd_to(actual, wx, agx_immediate(constants[i]),
                     agx_immediate(addends[i]));

         agx_builder *expected = agx_test_builder(mem_ctx);
         expected->shader->key = &key;
         agx_mov_imm_to(expected, wx, bits[i]);

         agx_lower_pseudo(actual->shader);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }

      /* Saturated, or with a source modifier: the add stays on the GPU. */
      for (unsigned v = 0; v < 2; ++v) {
         agx_builder *actual = agx_test_builder(mem_ctx);
         actual->shader->key = &key;
         agx_index a = agx_immediate(0x30);
         if (v == 1)
            a = agx_neg(a);
         agx_instr *add = agx_fadd_to(actual, wx, a, agx_negzero());
         add->saturate = v == 0;

         agx_builder *expected = agx_test_builder(mem_ctx);
         expected->shader->key = &key;
         agx_mov_imm_to(expected, wx, 0x3f800000);
         agx_instr *want = agx_fadd_to(expected, wx, v == 1 ? agx_neg(wx) : wx,
                                       agx_negzero());
         want->saturate = v == 0;

         agx_lower_pseudo(actual->shader);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }

   /* AGX2 encodes an immediate in either source: nothing to lower. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   agx_fadd_to(actual, wx, agx_immediate(0x30), agx_negzero());
   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   agx_fadd_to(expected, wx, agx_immediate(0x30), agx_negzero());
   agx_lower_pseudo(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, LowersAgx3UnconditionalBreak)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   agx_begin_cf(actual);
   agx_break_if_icmp(actual, wx, wy, 1, false, AGX_ICOND_ULT, NULL);
   agx_break(actual, 2, NULL);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   agx_begin_cf(expected);
   agx_break_if_icmp(expected, wx, wy, 1, false, AGX_ICOND_ULT, NULL);
   agx_index r0l = agx_register(0, AGX_SIZE_16);
   agx_break_if_icmp(expected, r0l, r0l, 2, false, AGX_ICOND_UEQ, NULL);

   agx_lower_pseudo(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

/* NEST carries through at any depth: the packer, not this pass, turns it into
 * the native exec-mask level count, and CNDCF encodes an arbitrary one. */
TEST_F(LowerPseudo, LowersAgx3UnconditionalBreakAtEveryDepth)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index r0l = agx_register(0, AGX_SIZE_16);

   for (unsigned nest = 1; nest <= 8; ++nest) {
      agx_builder *actual = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      agx_begin_cf(actual);
      agx_break(actual, nest, NULL);

      agx_builder *expected = agx_test_builder(mem_ctx);
      expected->shader->key = &key;
      agx_begin_cf(expected);
      agx_break_if_icmp(expected, r0l, r0l, nest, false, AGX_ICOND_UEQ, NULL);

      agx_lower_pseudo(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(LowerPseudo, Agx3ConstantControlFlowComparesUseTheIdentity)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index r0l = agx_register(0, AGX_SIZE_16);

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   agx_begin_cf(actual);
   /* if (true), as emitted for a constant condition: taken. */
   agx_if_icmp(actual, agx_immediate(1), agx_zero(), 1, AGX_ICOND_UEQ, true,
               NULL);
   /* if (1 == 0): never taken. */
   agx_if_icmp(actual, agx_immediate(1), agx_zero(), 1, AGX_ICOND_UEQ, false,
               NULL);
   agx_break_if_icmp(actual, agx_immediate(2), agx_immediate(3), 1, false,
                     AGX_ICOND_ULT, NULL);
   agx_break_if_icmp(actual, agx_immediate(2), agx_immediate(3), 1, true,
                     AGX_ICOND_ULT, NULL);
   /* A sign-dependent compare of immediates is left alone. */
   agx_if_icmp(actual, agx_immediate(0x8000), agx_zero(), 1, AGX_ICOND_SLT,
               false, NULL);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   agx_begin_cf(expected);
   agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, false, NULL);
   agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, true, NULL);
   agx_break_if_icmp(expected, r0l, r0l, 1, false, AGX_ICOND_UEQ, NULL);
   agx_break_if_icmp(expected, r0l, r0l, 1, true, AGX_ICOND_UEQ, NULL);
   agx_if_icmp(expected, agx_immediate(0x8000), agx_zero(), 1, AGX_ICOND_SLT,
               false, NULL);

   agx_lower_pseudo(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, Agx3DivergentShuffleUsesFullRegisterLane)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index result = agx_register(12, AGX_SIZE_32);
   agx_index value = agx_register(4, AGX_SIZE_32);
   agx_index lane = agx_register(8, AGX_SIZE_32);

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   actual->shader->any_cf = true;
   actual->shader->any_quad_divergent_shuffle = true;
   agx_shuffle_to(actual, result, value, lane);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   expected->shader->any_cf = true;
   expected->shader->any_quad_divergent_shuffle = true;
   /* AGX3 reserves r1 so r0h remains the control-flow nesting counter. */
   agx_index scratch = agx_register(2, AGX_SIZE_32);
   agx_mov_imm_to(expected, scratch, 0);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, result, value, scratch);
   agx_mov_imm_to(expected, scratch, 0);

   agx_lower_divergent_shuffle(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, DivergentShuffleZeroesScratchAfterLastShuffle)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index result = agx_register(12, AGX_SIZE_32);
   agx_index value = agx_register(4, AGX_SIZE_32);
   agx_index lane = agx_register(8, AGX_SIZE_32);

   /* A vertex output after the shuffle must stay last before STOP. */
   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   actual->shader->any_cf = true;
   actual->shader->any_quad_divergent_shuffle = true;
   agx_shuffle_to(actual, result, value, lane);
   agx_st_vary(actual, agx_immediate(4), result);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   expected->shader->any_cf = true;
   expected->shader->any_quad_divergent_shuffle = true;
   agx_index scratch = agx_register(2, AGX_SIZE_32);
   agx_mov_imm_to(expected, scratch, 0);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, result, value, scratch);
   agx_mov_imm_to(expected, scratch, 0);
   agx_st_vary(expected, agx_immediate(4), result);

   agx_lower_divergent_shuffle(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, Agx3ImmediateFcmpselHalfMinifloatAndUnorderedFcond)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_index hx = agx_register(0, AGX_SIZE_16);

   /* 0x30 decodes to 1.0f (fp16 0x3c00), 0x40 decodes to 2.0f (fp16 0x4000).
    * Folding a 16-bit minifloat select must encode fp16 bits rather than
    * truncating the 32-bit float representation (0x3f800000 -> 0x0000). */
   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   agx_instr *sel_half_lt = agx_fcmpsel_to(actual, hx, agx_immediate(0x30),
                                           agx_immediate(0x40),
                                           agx_immediate(0x30),
                                           agx_immediate(0x40), AGX_FCOND_LT);
   sel_half_lt->fcmpsel_minifloat_select = true;

   agx_instr *sel_half_ltn = agx_fcmpsel_to(actual, hx, agx_immediate(0x30),
                                            agx_immediate(0x40),
                                            agx_immediate(0x30),
                                            agx_immediate(0x40), AGX_FCOND_LTN);
   sel_half_ltn->fcmpsel_minifloat_select = true;

   agx_instr *sel_word = agx_fcmpsel_to(actual, wx, agx_immediate(0x40),
                                        agx_immediate(0x30),
                                        agx_immediate(0x40),
                                        agx_immediate(0x30), AGX_FCOND_GTN);
   sel_word->fcmpsel_minifloat_select = true;

   /* A negated minifloat select immediate must not have its sign dropped. */
   agx_instr *sel_neg = agx_fcmpsel_to(actual, wx, agx_immediate(0x30),
                                       agx_immediate(0x40),
                                       agx_neg(agx_immediate(0x30)),
                                       agx_immediate(0x40), AGX_FCOND_LT);
   sel_neg->fcmpsel_minifloat_select = true;

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   agx_mov_imm_to(expected, hx, 0x3c00);
   agx_mov_imm_to(expected, hx, 0x3c00);
   agx_mov_imm_to(expected, wx, 0x40000000);
   agx_instr *exp_neg = agx_fcmpsel_to(expected, wx, agx_immediate(0x30),
                                       agx_immediate(0x40),
                                       agx_neg(agx_immediate(0x30)),
                                       agx_immediate(0x40), AGX_FCOND_LT);
   exp_neg->fcmpsel_minifloat_select = true;

   agx_lower_pseudo(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, Agx3ConstantFloatAndAgx3dControlFlowCompares)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   agx_index r0l = agx_register(0, AGX_SIZE_16);

   for (auto chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_builder *actual = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      agx_begin_cf(actual);
      /* Integer CF compare must lower on G18G as well as G17P and G17G. */
      agx_if_icmp(actual, agx_immediate(1), agx_zero(), 1, AGX_ICOND_UEQ, true,
                  NULL);
      /* Float CF compares of two minifloats lower to the r0l == r0l identity. */
      agx_if_fcmp(actual, agx_immediate(0x30), agx_immediate(0x40), 1,
                  AGX_FCOND_LTN, false, NULL);
      agx_else_fcmp(actual, agx_immediate(0x30), agx_immediate(0x40), 1,
                    AGX_FCOND_GTN, false, NULL);
      agx_while_fcmp(actual, agx_immediate(0x40), agx_immediate(0x30), 1,
                     AGX_FCOND_GT, true, NULL);
      agx_break_if_fcmp(actual, agx_immediate(0x30), agx_immediate(0x30), 1,
                        false, AGX_FCOND_EQ, NULL);

      agx_builder *expected = agx_test_builder(mem_ctx);
      expected->shader->key = &key;
      agx_begin_cf(expected);
      agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, false, NULL);
      agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, false, NULL);
      agx_else_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, true, NULL);
      agx_while_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, true, NULL);
      agx_break_if_icmp(expected, r0l, r0l, 1, false, AGX_ICOND_UEQ, NULL);

      agx_lower_pseudo(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(LowerPseudo, Agx3PreservesCanonicalZeroFloatControlFlowShapes)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   agx_index r0l = agx_register(0, AGX_SIZE_16);

   for (auto chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_block target = {};
      agx_builder *actual = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      agx_begin_cf(actual);
      /* Canonical packer-matched shapes must remain untouched: */
      agx_push_exec(actual, 0);
      agx_push_exec(actual, 1);
      agx_else_fcmp(actual, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                    NULL);
      agx_else_fcmp(actual, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                    &target);
      /* Non-canonical two-immediate float CF compares must still lower: */
      agx_if_fcmp(actual, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                  &target);
      agx_if_fcmp(actual, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, true, NULL);
      agx_if_fcmp(actual, agx_immediate(0x30), agx_immediate(0x40), 1,
                  AGX_FCOND_LT, false, NULL);
      agx_else_fcmp(actual, agx_immediate(0x30), agx_immediate(0x40), 1,
                    AGX_FCOND_EQ, false, NULL);

      agx_builder *expected = agx_test_builder(mem_ctx);
      expected->shader->key = &key;
      agx_begin_cf(expected);
      agx_push_exec(expected, 0);
      agx_push_exec(expected, 1);
      agx_else_fcmp(expected, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                    NULL);
      agx_else_fcmp(expected, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false,
                    &target);
      agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, false, &target);
      agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, true, NULL);
      agx_if_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, false, NULL);
      agx_else_icmp(expected, r0l, r0l, 1, AGX_ICOND_UEQ, true, NULL);

      agx_lower_pseudo(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(LowerPseudo, Agx3ImmediateCmpselPreservesSaturateAndInvertCond)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   agx_index hx = agx_register(0, AGX_SIZE_16);
   agx_index hy = agx_register(1, AGX_SIZE_16);

   for (auto chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_builder *actual = agx_test_builder(mem_ctx);
      actual->shader->key = &key;

      /* 1. Saturated fcmpsel selecting minifloat 2.0f (0x40) -> clamped 1.0f. */
      agx_instr *sat_hi_f32 = agx_fcmpsel_to(
         actual, wx, agx_immediate(0x30), agx_immediate(0x40),
         agx_immediate(0x40), agx_immediate(0x20), AGX_FCOND_LT);
      sat_hi_f32->fcmpsel_minifloat_select = true;
      sat_hi_f32->saturate = true;

      /* 2. Saturated fcmpsel selecting minifloat -1.0f (0xb0) in f16 -> +0.0h. */
      agx_instr *sat_lo_f16 = agx_fcmpsel_to(
         actual, hx, agx_immediate(0x30), agx_immediate(0x40),
         agx_immediate(0xb0), agx_immediate(0x30), AGX_FCOND_LT);
      sat_lo_f16->fcmpsel_minifloat_select = true;
      sat_lo_f16->saturate = true;

      /* 3. Saturated fcmpsel selecting minifloat -0.0f (0x80) -> +0.0f. */
      agx_instr *sat_negzero = agx_fcmpsel_to(
         actual, wx, agx_immediate(0x30), agx_immediate(0x40),
         agx_immediate(0x80), agx_immediate(0x30), AGX_FCOND_LT);
      sat_negzero->fcmpsel_minifloat_select = true;
      sat_negzero->saturate = true;

      /* 4. Saturated fcmpsel selecting f32/f16 registers -> fadd.sat/hadd.sat
       * against #-0.0 (never a raw bitwise copy that drops saturation). */
      agx_instr *sat_reg_f32 = agx_fcmpsel_to(
         actual, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      sat_reg_f32->saturate = true;

      agx_instr *sat_reg_f16 = agx_fcmpsel_to(
         actual, hx, agx_immediate(0x30), agx_immediate(0x40),
         hy, hx, AGX_FCOND_LT);
      sat_reg_f16->saturate = true;

      /* 5. Inverted two-immediate fcmpsel and icmpsel must fold by flipping the
       * selected arm instead of leaving an unencodable two-immediate select. */
      agx_instr *inv_fcmp = agx_fcmpsel_to(
         actual, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      inv_fcmp->invert_cond = true;

      agx_instr *inv_icmp = agx_icmpsel_to(
         actual, wx, agx_immediate(1), agx_immediate(1),
         agx_immediate(10), agx_immediate(20), AGX_ICOND_UEQ);
      inv_icmp->invert_cond = true;

      /* 6. Contrasting hot-path input: unsaturated non-inverted register select
       * still lowers to a single bitwise move (no float ALU overhead). */
      agx_fcmpsel_to(actual, wx, agx_immediate(0x30), agx_immediate(0x40),
                     wy, wz, AGX_FCOND_LT);

      agx_builder *expected = agx_test_builder(mem_ctx);
      expected->shader->key = &key;
      agx_mov_imm_to(expected, wx, 0x3f800000);
      agx_mov_imm_to(expected, hx, 0x0000);
      agx_mov_imm_to(expected, wx, 0x00000000);
      agx_instr *exp_f32 = agx_fadd_to(expected, wx, wy, agx_negzero());
      exp_f32->saturate = true;
      agx_instr *exp_f16 = agx_hadd_to(expected, hx, hy, agx_negzero());
      exp_f16->saturate = true;
      agx_bitop_to(expected, wx, wz, agx_zero(), UTIL_LUT2(a));
      agx_mov_imm_to(expected, wx, 20);
      agx_bitop_to(expected, wx, wy, agx_zero(), UTIL_LUT2(a));

      agx_lower_pseudo(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }

   /* Contrasting AGX2 input: AGX2 encodes two-immediate selects directly and
    * must remain completely untouched. */
   {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      agx_builder *actual = agx_test_builder(mem_ctx);
      actual->shader->key = &key;
      agx_instr *sel = agx_fcmpsel_to(
         actual, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      sel->saturate = true;
      sel->invert_cond = true;

      agx_builder *expected = agx_test_builder(mem_ctx);
      expected->shader->key = &key;
      agx_instr *exp_sel = agx_fcmpsel_to(
         expected, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      exp_sel->saturate = true;
      exp_sel->invert_cond = true;

      agx_lower_pseudo(actual->shader);
      ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
   }
}

TEST_F(LowerPseudo, Agx3ImmediateCmpselLoweredFormsPackCleanly)
{
   /* Verify that the lowered saturated f32/f16 register moves and inverted
    * two-immediate select actually pack cleanly on AGX3B, AGX3C, and G18G. */
   agx_index hx = agx_register(0, AGX_SIZE_16);
   agx_index hy = agx_register(1, AGX_SIZE_16);

   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      struct agx_shader_info info = {};
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->out = &info;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_instr *sat_f32 = agx_fcmpsel_to(
         b, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      sat_f32->saturate = true;

      agx_instr *sat_f16 = agx_fcmpsel_to(
         b, hx, agx_immediate(0x30), agx_immediate(0x40),
         hy, hx, AGX_FCOND_LT);
      sat_f16->saturate = true;

      agx_instr *inv_sel = agx_fcmpsel_to(
         b, wx, agx_immediate(0x30), agx_immediate(0x40),
         wy, wz, AGX_FCOND_LT);
      inv_sel->invert_cond = true;

      agx_stop(b);

      agx_lower_pseudo(b->shader);

      struct util_dynarray bin;
      util_dynarray_init(&bin, mem_ctx);
      EXPECT_TRUE(agx3_pack_binary(b->shader, &bin)) << "chip=" << chip;
      EXPECT_GT(bin.size, 0u);
   }
}

TEST_F(LowerPseudo, DivergentShuffleReusesSameBlockLaneAndInvalidates)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index r_dst1 = agx_register(12, AGX_SIZE_32);
   agx_index r_dst2 = agx_register(14, AGX_SIZE_32);
   agx_index r_dst3 = agx_register(16, AGX_SIZE_32);
   agx_index r_dst4 = agx_register(18, AGX_SIZE_32);
   agx_index r_val = agx_register(4, AGX_SIZE_32);
   agx_index r_tmp = agx_register(6, AGX_SIZE_32);
   agx_index lane = agx_register(8, AGX_SIZE_32);
   agx_index other = agx_register(10, AGX_SIZE_32);

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   actual->shader->any_cf = true;
   actual->shader->any_quad_divergent_shuffle = true;
   actual->cursor.block->cf_divergent = true;
   /* Back-to-back shuffles with same unmodified lane reuse scratch. */
   agx_shuffle_to(actual, r_dst1, r_val, lane);
   agx_iadd_to(actual, r_tmp, r_val, agx_immediate(1), 0);
   agx_shuffle_to(actual, r_dst2, r_tmp, lane);
   /* Overwriting lane invalidates cache and forces a reload. */
   agx_iadd_to(actual, lane, lane, agx_immediate(1), 0);
   agx_shuffle_to(actual, r_dst3, r_val, lane);
   /* SWAP invalidates cache even though it has no explicit dests. */
   agx_swap(actual, lane, other);
   agx_shuffle_to(actual, r_dst4, r_val, lane);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   expected->shader->any_cf = true;
   expected->shader->any_quad_divergent_shuffle = true;
   expected->cursor.block->cf_divergent = true;
   agx_index scratch = agx_register(2, AGX_SIZE_32);
   agx_mov_imm_to(expected, scratch, 0);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst1, r_val, scratch);
   agx_iadd_to(expected, r_tmp, r_val, agx_immediate(1), 0);
   agx_shuffle_to(expected, r_dst2, r_tmp, scratch);
   agx_iadd_to(expected, lane, lane, agx_immediate(1), 0);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst3, r_val, scratch);
   agx_swap(expected, lane, other);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst4, r_val, scratch);
   agx_mov_imm_to(expected, scratch, 0);

   agx_lower_divergent_shuffle(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, DivergentShuffleSkipsConvergentBlocks)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_index r_dst1 = agx_register(12, AGX_SIZE_32);
   agx_index r_dst2 = agx_register(14, AGX_SIZE_32);
   agx_index r_val = agx_register(4, AGX_SIZE_32);
   agx_index lane = agx_register(8, AGX_SIZE_32);

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   actual->shader->any_cf = true;
   actual->shader->any_quad_divergent_shuffle = true;
   agx_block *b0 = actual->cursor.block;
   b0->cf_divergent = false;
   agx_shuffle_to(actual, r_dst1, r_val, lane);
   agx_block *b1 = rzalloc(actual->shader, agx_block);
   b1->index = 1;
   b1->cf_divergent = true;
   list_inithead(&b1->instructions);
   util_dynarray_init(&b1->predecessors, b1);
   list_addtail(&b1->link, &actual->shader->blocks);
   agx_block_add_successor(b0, b1);
   actual->cursor = agx_after_block(b1);
   agx_shuffle_to(actual, r_dst2, r_val, lane);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   expected->shader->any_cf = true;
   expected->shader->any_quad_divergent_shuffle = true;
   agx_block *eb0 = expected->cursor.block;
   eb0->cf_divergent = false;
   agx_index scratch = agx_register(2, AGX_SIZE_32);
   agx_mov_imm_to(expected, scratch, 0);
   agx_shuffle_to(expected, r_dst1, r_val, lane);
   agx_block *eb1 = rzalloc(expected->shader, agx_block);
   eb1->index = 1;
   eb1->cf_divergent = true;
   list_inithead(&eb1->instructions);
   util_dynarray_init(&eb1->predecessors, eb1);
   list_addtail(&eb1->link, &expected->shader->blocks);
   agx_block_add_successor(eb0, eb1);
   expected->cursor = agx_after_block(eb1);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst2, r_val, scratch);
   agx_mov_imm_to(expected, scratch, 0);

   agx_lower_divergent_shuffle(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}

TEST_F(LowerPseudo, DivergentShuffleZeroesBeforeMidBlockExecChange)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_index r_dst1 = agx_register(12, AGX_SIZE_32);
   agx_index r_dst2 = agx_register(14, AGX_SIZE_32);
   agx_index r_val = agx_register(4, AGX_SIZE_32);
   agx_index lane = agx_register(8, AGX_SIZE_32);
   agx_index cond = agx_register(10, AGX_SIZE_32);

   agx_builder *actual = agx_test_builder(mem_ctx);
   actual->shader->key = &key;
   actual->shader->any_cf = true;
   actual->shader->any_quad_divergent_shuffle = true;
   actual->cursor.block->cf_divergent = true;
   agx_shuffle_to(actual, r_dst1, r_val, lane);
   agx_break_if_icmp(actual, cond, agx_zero(), 1, false, AGX_ICOND_UEQ, NULL);
   agx_shuffle_to(actual, r_dst2, r_val, lane);

   agx_builder *expected = agx_test_builder(mem_ctx);
   expected->shader->key = &key;
   expected->shader->any_cf = true;
   expected->shader->any_quad_divergent_shuffle = true;
   expected->cursor.block->cf_divergent = true;
   agx_index scratch = agx_register(2, AGX_SIZE_32);
   agx_mov_imm_to(expected, scratch, 0);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst1, r_val, scratch);
   agx_mov_imm_to(expected, scratch, 0);
   agx_break_if_icmp(expected, cond, agx_zero(), 1, false, AGX_ICOND_UEQ, NULL);
   agx_mov_to(expected, scratch, lane);
   agx_shuffle_to(expected, r_dst2, r_val, scratch);
   agx_mov_imm_to(expected, scratch, 0);

   agx_lower_divergent_shuffle(actual->shader);
   ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
}
