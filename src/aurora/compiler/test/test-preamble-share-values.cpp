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

/* Reproduces the speculated-load CSE and unconditional-store coalescing bug:
 * a speculatable load inside a reconstructed uniform `if` (leader) plus
 * identical speculatable loads in sibling non-uniform branches must CSE into
 * a single load in `@preamble` and emit one unconditional `@store_preamble`
 * instead of cloning the load and storing per branch. */
TEST(PreambleShareValues, SpeculatedClonesDedupAndHoistUnconditionalStore)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "preamble speculated clones dedup");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const gl_access_qualifier none = (gl_access_qualifier)0;
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *ucond =
      nir_ine_imm(&b,
                  agx_test_load_global_constant(
                     &b, 1, 32, nir_iadd_imm(&b, addr, 64), 4, none),
                  0);
   nir_def *lid = nir_load_local_invocation_index(&b);

   nir_def *lid4 = nir_replicate(&b, lid, 4);
   auto mix_vec4 = [&](nir_def *base, nir_def *v) {
      nir_def *p = nir_imul(&b, lid4, v);
      return nir_iadd(&b, base,
                      nir_iadd(&b, nir_iadd(&b, nir_channel(&b, p, 0),
                                            nir_channel(&b, p, 1)),
                               nir_iadd(&b, nir_channel(&b, p, 2),
                                        nir_channel(&b, p, 3))));
   };

   /* First copy inside a uniform if that MUST be reconstructed because of a
    * non-speculatable load in the same branch; mixing each channel with lid
    * keeps the vec4 load itself as the candidate so lead becomes the shared
    * group's leader inside the reconstructed if. */
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *v_lead = zero;
   nir_push_if(&b, ucond);
   {
      nir_def *ns = agx_test_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, addr, 128), 4, none);
      nir_def *lead = agx_test_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, addr, 256), 16, SPEC);
      v_lead = mix_vec4(nir_iadd(&b, lid, ns), lead);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *acc = nir_if_phi(&b, v_lead, zero);

   /* Six identical speculatable copies in sibling non-uniform ifs: neither
    * dominates the other in main, and all hoist unconditionally in preamble. */
   for (unsigned i = 0; i < 6; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, lid, i));
      nir_def *dup = agx_test_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, addr, 256), 16, SPEC);
      nir_def *sum = mix_vec4(acc, dup);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      acc = nir_if_phi(&b, sum, acc);
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, addr, 512));

   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {4, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "after preamble");
   nir_opt_dce(b.shader);

   nir_function_impl *pre = nir_shader_get_preamble(b.shader);
   ASSERT_NE(pre, nullptr);

   unsigned pre_vec4_loads = 0;
   unsigned pre_vec4_stores = 0;
   unsigned pre_vec4_uncond_stores = 0;
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
         if (I->intrinsic == nir_intrinsic_load_global_constant &&
             I->def.num_components == 4) {
            pre_vec4_loads++;
         } else if (I->intrinsic == nir_intrinsic_store_preamble &&
                    I->src[0].ssa->num_components == 4) {
            pre_vec4_stores++;
            if (block->cf_node.parent == &pre->cf_node)
               pre_vec4_uncond_stores++;
         }
      }
   }
   EXPECT_EQ(pre_vec4_loads, 1u);
   EXPECT_EQ(pre_vec4_stores, 1u);
   EXPECT_EQ(pre_vec4_uncond_stores, 1u);

   unsigned main_vec4_loads = 0;
   unsigned vec4_base = ~0u;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
         if (I->intrinsic == nir_intrinsic_load_preamble &&
             I->def.num_components == 4) {
            main_vec4_loads++;
            if (vec4_base == ~0u)
               vec4_base = nir_intrinsic_base(I);
            else
               EXPECT_EQ(nir_intrinsic_base(I), vec4_base);
         }
      }
   }
   EXPECT_EQ(main_vec4_loads, 7u);
   ralloc_free(b.shader);
}

TEST(PreambleShareValues, ReducedBoundDedupAcrossArms)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "preamble reduced bound dedup");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lid = nir_load_local_invocation_index(&b);

   /* Export one shared bound via preamble, then repeat the exact same
    * usub_sat(bound, 3) across 6 sibling divergent switch arms so CSE cannot
    * merge them. Also leave uniform room for only one reduced-bound slot so
    * deduplication is required for all 6 arms to reuse it. */
   nir_def *bound = agx_test_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, addr, 64), 4, SPEC);
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 6; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, lid, i));
      nir_def *red = nir_usub_sat(&b, bound, nir_imm_int(&b, 3));
      nir_def *in_bounds = nir_ult(&b, lid, red);
      nir_def *v = nir_bcsel(&b, in_bounds, nir_iadd_imm(&b, lid, i + 1), acc);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      acc = nir_if_phi(&b, v, acc);
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, addr, 128));

   nir_validate_shader(b.shader, "before reduced bound dedup");
   /* Start at 500 half-uniforms (compute preamble limit 504): 2 halves for
    * `bound` + 2 halves for ONE reduced bound = 504. Without dedup, arms 1..5
    * would either burn 10 extra halves or miss the slot once 504 is reached. */
   unsigned sizes[] = {500, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "after reduced bound dedup");
   nir_opt_dce(b.shader);

   nir_function_impl *pre = nir_shader_get_preamble(b.shader);
   ASSERT_NE(pre, nullptr);

   unsigned pre_usub = 0;
   unsigned pre_stores = 0;
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_usub_sat) {
            pre_usub++;
         } else if (instr->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(instr)->intrinsic ==
                       nir_intrinsic_store_preamble) {
            pre_stores++;
         }
      }
   }
   EXPECT_EQ(pre_usub, 1u);
   EXPECT_EQ(pre_stores, 2u);
   EXPECT_EQ(sizes[0], 504u);

   unsigned main_usub = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_usub_sat)
            main_usub++;
      }
   }
   EXPECT_EQ(main_usub, 0u);
   ralloc_free(b.shader);
}

TEST(PreambleShareValues, ReducedBoundMultiImmDedupAcrossArms)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "preamble reduced bound multi-imm dedup");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lid = nir_load_local_invocation_index(&b);

   /* Repeat two distinct reduced bounds (sub 3 and sub 1) of the same preamble
    * bound across 6 sibling divergent arms: export_reduced_bounds must emit
    * exactly 2 reduced-bound preamble slots (not 12) and reuse both across all
    * arms. */
   nir_def *bound = agx_test_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, addr, 64), 4, SPEC);
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 6; ++i) {
      nir_push_if(&b, nir_ieq_imm(&b, lid, i));
      nir_def *red3 = nir_usub_sat(&b, bound, nir_imm_int(&b, 3));
      nir_def *red1 = nir_usub_sat(&b, bound, nir_imm_int(&b, 1));
      nir_def *ok = nir_iand(&b, nir_ult(&b, lid, red3), nir_ult(&b, lid, red1));
      nir_def *v = nir_bcsel(&b, ok, nir_iadd_imm(&b, lid, i + 1), acc);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      acc = nir_if_phi(&b, v, acc);
   }
   nir_store_global(&b, acc, addr);

   nir_validate_shader(b.shader, "before multi-imm reduced bound dedup");
   unsigned sizes[] = {498, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   nir_validate_shader(b.shader, "after multi-imm reduced bound dedup");
   nir_opt_dce(b.shader);

   nir_function_impl *pre = nir_shader_get_preamble(b.shader);
   ASSERT_NE(pre, nullptr);

   unsigned pre_usub = 0;
   unsigned pre_stores = 0;
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_usub_sat) {
            pre_usub++;
         } else if (instr->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(instr)->intrinsic ==
                       nir_intrinsic_store_preamble) {
            pre_stores++;
         }
      }
   }
   EXPECT_EQ(pre_usub, 2u);
   EXPECT_EQ(pre_stores, 3u);
   EXPECT_EQ(sizes[0], 504u);

   unsigned main_usub = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_usub_sat)
            main_usub++;
      }
   }
   EXPECT_EQ(main_usub, 0u);
   ralloc_free(b.shader);
}
