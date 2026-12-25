/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

/* An expensive uniform expression repeated in both arms of a non-uniform if:
 * neither copy dominates the other, so CSE keeps both. nir_opt_preamble must
 * give the equal values one slot, and every main-shader use must read it.
 */
#define SPEC ((gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER))

struct share_result {
   unsigned main_loads;
   unsigned distinct_main_bases;
   unsigned stores;
   unsigned used_halves;
};

static share_result
run_share(bool uniform_if, unsigned arms_sharing)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "preamble share values");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *cond = uniform_if
                      ? nir_ine_imm(&b,
                                    agx_test_load_global_constant(
                                       &b, 1, 32, nir_iadd_imm(&b, addr, 64), 4,
                                       (gl_access_qualifier)0),
                                    0)
                      : nir_ine_imm(&b, nir_load_sample_id(&b), 0);

   nir_def *values[2];
   nir_push_if(&b, cond);
   {
      nir_def *x = agx_test_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, addr, 16), 4, SPEC);
      values[0] = nir_fmul_imm(&b, nir_fsqrt(&b, x), 3.0);
   }
   nir_push_else(&b, NULL);
   {
      /* arms_sharing == 2: the same expression; otherwise a different load */
      nir_def *x = agx_test_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, addr, arms_sharing == 2 ? 16 : 32), 4,
         SPEC);
      values[1] = nir_fmul_imm(&b, nir_fsqrt(&b, x), 3.0);
   }
   nir_pop_if(&b, NULL);
   nir_def *phi = nir_if_phi(&b, values[0], values[1]);
   agx_test_store_output(&b, nir_vec4(&b, phi, phi, phi, phi),
                         nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {4, 0, 0};
   EXPECT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "after preamble");

   share_result r = {};
   r.used_halves = sizes[0] - 4;
   unsigned bases[8];
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (impl->function->is_preamble &&
                I->intrinsic == nir_intrinsic_store_preamble)
               r.stores++;
            if (!impl->function->is_preamble &&
                I->intrinsic == nir_intrinsic_load_preamble &&
                nir_intrinsic_base(I) >= 4 && I->def.bit_size == 32) {
               unsigned base = nir_intrinsic_base(I);
               bool seen = false;
               for (unsigned i = 0; i < r.distinct_main_bases; ++i)
                  seen |= bases[i] == base;
               if (!seen && r.distinct_main_bases < 8)
                  bases[r.distinct_main_bases++] = base;
               r.main_loads++;
            }
         }
      }
   }
   ralloc_free(b.shader);
   return r;
}

TEST(PreambleShareValues, EqualArmsShareOneSlot)
{
   share_result r = run_share(false, 2);
   EXPECT_EQ(r.main_loads, 2u);
   EXPECT_EQ(r.distinct_main_bases, 1u);
   EXPECT_EQ(r.used_halves, 2u);
   /* Both copies are speculated to the top of the preamble: one store. */
   EXPECT_EQ(r.stores, 1u);
}

TEST(PreambleShareValues, DifferentArmsKeepTwoSlots)
{
   share_result r = run_share(false, 1);
   EXPECT_EQ(r.main_loads, 2u);
   EXPECT_EQ(r.distinct_main_bases, 2u);
   EXPECT_EQ(r.used_halves, 4u);
   EXPECT_EQ(r.stores, 2u);
}

TEST(PreambleShareValues, UniformIfSharesSlot)
{
   share_result r = run_share(true, 2);
   EXPECT_EQ(r.distinct_main_bases, 1u);
   EXPECT_GE(r.stores, 1u);
}

struct bound_result {
   unsigned used_halves;
   unsigned stores;
   unsigned main_subs, preamble_subs;
};

/* x < n and x < sat(n - 4) for a uniform n: the bounds of two fields of one
 * robust uniform buffer record. */
static bound_result
run_reduced_bound(bool g17p, bool agx3c, unsigned max_uniforms)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "preamble reduced bound");

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *size = agx_test_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, addr, 16), 4, SPEC);
   nir_def *n = nir_umin(&b, nir_ushr_imm(&b, size, 4), nir_imm_int(&b, 4096));
   nir_def *x = nir_imul_imm(&b, nir_load_sample_id(&b), 24);
   nir_def *first = nir_b2f32(&b, nir_ult(&b, x, n));
   nir_def *second =
      nir_b2f32(&b, nir_ult(&b, x, nir_usub_sat(&b, n, nir_imm_int(&b, 4))));
   agx_test_store_output(&b, nir_vec4(&b, first, second, first, second),
                         nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {4, 0, 0};
   EXPECT_TRUE(agx_nir_opt_preamble_capped(b.shader, sizes, g17p, agx3c, false,
                                           false, max_uniforms, NULL));
   nir_validate_shader(b.shader, "after preamble");

   bound_result r = {};
   r.used_halves = sizes[0] - 4;
   nir_foreach_function_impl(impl, b.shader) {
      const bool preamble = impl->function->is_preamble;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               r.stores += nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_store_preamble;
            } else if (instr->type == nir_instr_type_alu &&
                       nir_instr_as_alu(instr)->op == nir_op_usub_sat) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               EXPECT_EQ(nir_alu_src_as_uint(alu->src[1]), 4u);
               (preamble ? r.preamble_subs : r.main_subs)++;
               if (preamble) {
                  /* It reduces the exported bound and is exported itself. */
                  nir_scalar src =
                     nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
                  EXPECT_TRUE(nir_scalar_is_alu(src) &&
                              nir_scalar_alu_op(src) == nir_op_umin);
                  EXPECT_TRUE(list_is_singular(&alu->def.uses));
               }
            }
         }
      }
   }
   ralloc_free(b.shader);
   return r;
}

TEST(PreambleReducedBounds, TakeOnlySpareUniforms)
{
   /* AGX2, AGX3B and AGX3C have room: both bounds are uniforms. */
   for (unsigned isa = 0; isa < 3; ++isa) {
      SCOPED_TRACE(isa);
      bound_result r = run_reduced_bound(isa > 0, isa == 2, 0);
      EXPECT_EQ(r.used_halves, 4u);
      EXPECT_EQ(r.stores, 2u);
      EXPECT_EQ(r.preamble_subs, 1u);
      EXPECT_EQ(r.main_subs, 0u);
   }

   /* With room for one, the full bound gets it. */
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c);
      bound_result r = run_reduced_bound(true, agx3c, 6);
      EXPECT_EQ(r.used_halves, 2u);
      EXPECT_EQ(r.stores, 1u);
      EXPECT_EQ(r.preamble_subs, 0u);
      EXPECT_EQ(r.main_subs, 1u);
   }
}

/* Both arms of a uniform if compute the same bound, so they share its slot and
 * each arm stores it. A reduced bound stored next to only one of them would be
 * undefined in the other arm. */
TEST(PreambleReducedBounds, SlotStoredInBothArms)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "preamble reduced bound arms");

   const gl_access_qualifier none = (gl_access_qualifier)0;
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *cond =
      nir_ine_imm(&b,
                  agx_test_load_global_constant(
                     &b, 1, 32, nir_iadd_imm(&b, addr, 64), 4, none),
                  0);
   nir_def *x = nir_imul_imm(&b, nir_load_sample_id(&b), 24);
   nir_def *values[2];

   nir_push_if(&b, cond);
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(&b, NULL);

      nir_def *size = agx_test_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, addr, 16), 4, none);
      nir_def *n =
         nir_umin(&b, nir_ushr_imm(&b, size, 4), nir_imm_int(&b, 4096));
      nir_def *reduced = nir_usub_sat(&b, n, nir_imm_int(&b, 4));
      values[arm] = nir_fadd(&b, nir_b2f32(&b, nir_ult(&b, x, n)),
                             nir_b2f32(&b, nir_ult(&b, x, reduced)));
   }
   nir_pop_if(&b, NULL);
   nir_def *phi = nir_if_phi(&b, values[0], values[1]);
   agx_test_store_output(&b, nir_vec4(&b, phi, phi, phi, phi),
                         nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {4, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "after preamble");

   unsigned stores[AGX_NUM_UNIFORMS] = {}, main_subs = 0, most = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               main_subs += !impl->function->is_preamble &&
                            nir_instr_as_alu(instr)->op == nir_op_usub_sat;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic == nir_intrinsic_store_preamble) {
               const unsigned n = ++stores[nir_intrinsic_base(I)];
               most = MAX2(most, n);
            }
         }
      }
   }
   EXPECT_EQ(most, 2u);
   EXPECT_EQ(main_subs, 2u);
   ralloc_free(b.shader);
}
