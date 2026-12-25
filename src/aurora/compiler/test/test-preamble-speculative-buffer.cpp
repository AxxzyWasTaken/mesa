/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

#define BUFFER_READ \
   ((gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))

/* Whether `cond`, a comparison of a buffer's bound size with a constant, holds
 * for `bound`. */
static bool
guard_passes(nir_def *cond, uint32_t bound)
{
   nir_alu_instr *alu = nir_def_as_alu(cond);
   if (nir_src_is_const(alu->src[0].src)) {
      EXPECT_EQ(alu->op, nir_op_ult);
      return nir_alu_src_as_uint(alu->src[0]) < bound;
   }
   EXPECT_EQ(alu->op, nir_op_uge);
   return bound >= nir_alu_src_as_uint(alu->src[1]);
}

struct speculative_result {
   unsigned main_loads, preamble_loads;
   /* Reads through a selected base, and the smallest bound size for which the
    * base is the buffer and not the zero page */
   unsigned guarded, min_bound;
   bool main_speculatable;
};

/* A constant read of a uniform buffer under a non-uniform if. */
static speculative_result
run_speculative(gl_access_qualifier desc_access, unsigned index,
                unsigned used_halves)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "speculative buffer read");

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
      .access = desc_access, .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));

   nir_def *elsewhere = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_push_if(&b, nir_ine_imm(&b, nir_load_sample_id(&b), 0));
   nir_def *read = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, index), .access = BUFFER_READ,
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);
   agx_test_store_output(&b, nir_if_phi(&b, read, elsewhere), zero,
                         nir_type_float32, FRAG_RESULT_DATA0);

   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {used_halves, 0, 0};
   agx_nir_opt_preamble(b.shader, sizes, true, false, NULL);
   nir_validate_shader(b.shader, "after preamble");

   speculative_result r = {};
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic != nir_intrinsic_load_constant_agx ||
                !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
               continue;

            if (impl->function->is_preamble) {
               nir_alu_instr *base = nir_src_as_alu(I->src[0]);
               r.preamble_loads++;
               if (base && base->op == nir_op_bcsel &&
                   nir_alu_src_as_uint(base->src[2]) == AGX_ZERO_PAGE_ADDRESS) {
                  r.guarded++;
                  while (r.min_bound <= AGX_ZERO_PAGE_SIZE &&
                         !guard_passes(base->src[0].src.ssa, r.min_bound))
                     r.min_bound++;
               }
            } else {
               r.main_loads++;
               r.main_speculatable |=
                  nir_intrinsic_access(I) & ACCESS_CAN_SPECULATE;
            }
         }
      }
   }
   ralloc_free(b.shader);
   return r;
}

#define VALID_DESCRIPTOR \
   ((gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_BUFFER_DESCRIPTOR_AGX))

TEST(PreambleSpeculativeBuffer, MovesGuardedByTheBoundSize)
{
   speculative_result r = run_speculative(VALID_DESCRIPTOR, 3, 4);
   EXPECT_EQ(r.main_loads, 0u);
   EXPECT_EQ(r.preamble_loads, 1u);
   EXPECT_EQ(r.guarded, 1u);
   /* The fourth vec4 is bytes 48 to 64. Any part of it may be in range: the
    * shader reads the rest only on a path it does not take. */
   EXPECT_EQ(r.min_bound, 49u);
}

TEST(PreambleSpeculativeBuffer, UnknownDescriptorStays)
{
   speculative_result r = run_speculative(ACCESS_CAN_SPECULATE, 3, 4);
   EXPECT_EQ(r.main_loads, 1u);
   EXPECT_EQ(r.guarded, 0u);
   EXPECT_FALSE(r.main_speculatable);
}

TEST(PreambleSpeculativeBuffer, StaysWhenStorageIsTaken)
{
   speculative_result r = run_speculative(VALID_DESCRIPTOR, 3, 510);
   EXPECT_EQ(r.main_loads, 1u);
   EXPECT_EQ(r.guarded, 0u);
   EXPECT_FALSE(r.main_speculatable);
}

TEST(PreambleSpeculativeBuffer, StaysPastTheZeroPage)
{
   speculative_result r =
      run_speculative(VALID_DESCRIPTOR, AGX_ZERO_PAGE_SIZE / 16, 4);
   EXPECT_EQ(r.main_loads, 1u);
   EXPECT_EQ(r.guarded, 0u);
   EXPECT_FALSE(r.main_speculatable);
}

TEST(PreambleSpeculativeBuffer, MovesInComputeAndAgx2)
{
   for (bool g17p : {false, true}) {
      SCOPED_TRACE(g17p);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "speculative compute read");

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
         .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *elsewhere = nir_imm_vec4(&b, 0, 0, 0, 0);
      nir_push_if(&b, nir_ine_imm(&b, lid, 0));
      nir_def *read = nir_load_constant_agx(
         &b, 4, 32, addr, nir_imm_int(&b, 2), .access = BUFFER_READ,
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, read, elsewhere);
      nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                       .align_mul = 16);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned sizes[] = {4, 0, 0};
      agx_nir_opt_preamble(b.shader, sizes, g17p, false, NULL);
      nir_validate_shader(b.shader, "after compute preamble");

      unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
               if (I->intrinsic != nir_intrinsic_load_constant_agx ||
                   !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
                  continue;
               if (impl->function->is_preamble) {
                  nir_alu_instr *base = nir_src_as_alu(I->src[0]);
                  preamble_loads++;
                  guarded += base && base->op == nir_op_bcsel &&
                             nir_alu_src_as_uint(base->src[2]) ==
                                AGX_ZERO_PAGE_ADDRESS;
               } else {
                  main_loads++;
               }
            }
         }
      }
      EXPECT_EQ(main_loads, 0u);
      EXPECT_EQ(preamble_loads, 1u);
      EXPECT_EQ(guarded, 1u);
      ralloc_free(b.shader);
   }
}

/* When loads already carry ACCESS_CAN_SPECULATE (e.g. soft_fault on AGX2),
 * agx_nir_opt_preamble() must neither wrap hoisted loads in spurious zero-page
 * bcsel guards nor strip ACCESS_CAN_SPECULATE from main-shader loads. */
TEST(PreambleSpeculativeBuffer, SoftFaultAlreadySpeculatableUntouched)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault speculative read");

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
      .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *elsewhere = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *hoisted = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, 2),
      .access = (gl_access_qualifier)(BUFFER_READ | ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *dynamic = nir_load_constant_agx(
      &b, 4, 32, addr, lid,
      .access = (gl_access_qualifier)(BUFFER_READ | ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, hoisted, dynamic);
   nir_pop_if(&b, NULL);
   nir_def *val = nir_if_phi(&b, sum, elsewhere);
   nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                    .align_mul = 16);

   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   unsigned sizes[] = {4, 0, 0};
   agx_nir_opt_preamble(b.shader, sizes, false, false, NULL);
   nir_validate_shader(b.shader, "after soft-fault preamble");

   unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
   bool main_speculatable = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic != nir_intrinsic_load_constant_agx ||
                !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
               continue;
            if (impl->function->is_preamble) {
               nir_alu_instr *base = nir_src_as_alu(I->src[0]);
               preamble_loads++;
               guarded += base && base->op == nir_op_bcsel &&
                          nir_alu_src_as_uint(base->src[2]) ==
                             AGX_ZERO_PAGE_ADDRESS;
            } else {
               main_loads++;
               main_speculatable |=
                  (nir_intrinsic_access(I) & ACCESS_CAN_SPECULATE) != 0;
            }
         }
      }
   }
   EXPECT_EQ(preamble_loads, 1u);
   EXPECT_EQ(guarded, 0u);
   EXPECT_EQ(main_loads, 1u);
   EXPECT_TRUE(main_speculatable);
   ralloc_free(b.shader);
}

/* Promoting a non-speculatable conditional buffer load must not strip
 * ACCESS_CAN_SPECULATE from unrelated main-shader loads that already had it. */
TEST(PreambleSpeculativeBuffer, PreservesPreexistingMainSpeculateFlag)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "preserve main speculate");

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
      .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *elsewhere = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *promoted = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, 2), .access = BUFFER_READ,
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *preexisting = nir_load_constant_agx(
      &b, 4, 32, addr, lid,
      .access = (gl_access_qualifier)(BUFFER_READ | ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, promoted, preexisting);
   nir_pop_if(&b, NULL);
   nir_def *val = nir_if_phi(&b, sum, elsewhere);
   nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                    .align_mul = 16);

   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   unsigned sizes[] = {4, 0, 0};
   agx_nir_opt_preamble(b.shader, sizes, true, false, NULL);
   nir_validate_shader(b.shader, "after mixed speculate preamble");

   unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
   bool main_speculatable = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic != nir_intrinsic_load_constant_agx ||
                !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
               continue;
            if (impl->function->is_preamble) {
               nir_alu_instr *base = nir_src_as_alu(I->src[0]);
               preamble_loads++;
               guarded += base && base->op == nir_op_bcsel &&
                          nir_alu_src_as_uint(base->src[2]) ==
                             AGX_ZERO_PAGE_ADDRESS;
            } else {
               main_loads++;
               main_speculatable |=
                  (nir_intrinsic_access(I) & ACCESS_CAN_SPECULATE) != 0;
            }
         }
      }
   }
   EXPECT_EQ(preamble_loads, 1u);
   EXPECT_EQ(guarded, 1u);
   EXPECT_EQ(main_loads, 1u);
   EXPECT_TRUE(main_speculatable);
   ralloc_free(b.shader);
}

TEST(PreambleSpeculativeBuffer, MovesInFragmentAndComputeOnAgx3c)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      SCOPED_TRACE(stage);
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options, "speculative agx3c read");

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
         .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));

      nir_def *cond_src = stage == MESA_SHADER_FRAGMENT
                             ? nir_load_sample_id(&b)
                             : nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *elsewhere = nir_imm_vec4(&b, 0, 0, 0, 0);
      nir_push_if(&b, nir_ine_imm(&b, cond_src, 0));
      nir_def *read = nir_load_constant_agx(
         &b, 4, 32, addr, nir_imm_int(&b, 2), .access = BUFFER_READ,
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, read, elsewhere);
      if (stage == MESA_SHADER_FRAGMENT) {
         agx_test_store_output(&b, val, zero, nir_type_float32, FRAG_RESULT_DATA0);
      } else {
         nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                          .align_mul = 16);
      }

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned sizes[] = {4, 0, 0};
      agx_nir_opt_preamble(b.shader, sizes, true, true, NULL);
      nir_validate_shader(b.shader, "after agx3c preamble");

      unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
               if (I->intrinsic != nir_intrinsic_load_constant_agx ||
                   !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
                  continue;
               if (impl->function->is_preamble) {
                  nir_alu_instr *base = nir_src_as_alu(I->src[0]);
                  preamble_loads++;
                  guarded += base && base->op == nir_op_bcsel &&
                             nir_alu_src_as_uint(base->src[2]) ==
                                AGX_ZERO_PAGE_ADDRESS;
               } else {
                  main_loads++;
               }
            }
         }
      }
      EXPECT_EQ(main_loads, 0u);
      EXPECT_EQ(preamble_loads, 1u);
      EXPECT_EQ(guarded, 1u);
      ralloc_free(b.shader);
   }
}

/* Widened 2x32 / 4x32 robust buffer loads (from hk_nir_merge_buffer_words /
 * m5_load_uniform_windows) can be partially in-bounds: start + 4 <= bound <
 * start + num_components * 4. Guarding on bound >= end would redirect the whole
 * vector to AGX_ZERO_PAGE_ADDRESS and silently zero strictly in-bounds low
 * words. On soft-fault targets, guard_speculative_load() must check
 * bound > start (ult(start, bound)) so partially in-bounds loads read real
 * memory while null/wholly-OOB descriptors still redirect to the zero page. */
TEST(PreambleSpeculativeBuffer, WidenedRobustLoadSoftFaultGuardsOnStart)
{
   struct {
      unsigned num_components;
      unsigned index;
      unsigned base;
      unsigned expected_start;
      unsigned expected_end;
      bool is_constant;
   } cases[] = {
      /* Two merged scalar SSBO words at offsets 0 and 4: range = 4 is valid
       * for word 0, OOB for word 1. */
      {2, 0, 0, 0, 8, false},
      /* Four merged UBO words at offsets 16..28: range = 20 is valid for
       * word 0, OOB for words 1..3. */
      {4, 1, 2, 16, 32, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.expected_start);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "widened robust soft-fault");

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
         .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_push_if(&b, nir_ine_imm(&b, lid, 0));
      nir_def *raw =
         c.is_constant
            ? nir_load_constant_agx(&b, c.num_components, 32, addr,
                                    nir_imm_int(&b, c.index),
                                    .access = BUFFER_READ, .base = (int)c.base,
                                    .format = PIPE_FORMAT_R32_UINT)
            : nir_load_agx(&b, c.num_components, 32, addr,
                           nir_imm_int(&b, c.index), .access = BUFFER_READ,
                           .base = (int)c.base, .format = PIPE_FORMAT_R32_UINT);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < c.num_components; ++i) {
         nir_def *w = nir_bounds_agx(
            &b, nir_channel(&b, raw, i),
            nir_imm_int(&b, c.expected_start + (i + 1) * 4), bound);
         sum = nir_iadd(&b, sum, w);
      }
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, sum, zero);
      nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                       .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned sizes[] = {4, 0, 0};
      agx_nir_opt_preamble_capped(b.shader, sizes, true, false, false, true, 0,
                                  NULL);
      nir_validate_shader(b.shader, "after soft-fault widened robust preamble");

      unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
      bool saw_uge_guard = false;
      bool saw_ugt_guard = false;
      unsigned guard_start = ~0u;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
               if ((I->intrinsic != nir_intrinsic_load_constant_agx &&
                    I->intrinsic != nir_intrinsic_load_agx) ||
                   !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
                  continue;
               if (impl->function->is_preamble) {
                  preamble_loads++;
                  nir_alu_instr *sel = nir_src_as_alu(I->src[0]);
                  if (sel && sel->op == nir_op_bcsel &&
                      nir_alu_src_as_uint(sel->src[2]) ==
                         AGX_ZERO_PAGE_ADDRESS) {
                     guarded++;
                     nir_alu_instr *cond = nir_src_as_alu(sel->src[0].src);
                     ASSERT_NE(cond, nullptr);
                     if (cond->op == nir_op_uge)
                        saw_uge_guard = true;
                     if (cond->op == nir_op_ult &&
                         nir_src_is_const(cond->src[0].src)) {
                        saw_ugt_guard = true;
                        guard_start = nir_alu_src_as_uint(cond->src[0]);
                     }
                  }
               } else {
                  main_loads++;
               }
            }
         }
      }

      EXPECT_EQ(main_loads, 0u);
      EXPECT_EQ(preamble_loads, 1u);
      EXPECT_EQ(guarded, 1u);
      EXPECT_FALSE(saw_uge_guard);
      EXPECT_TRUE(saw_ugt_guard);
      EXPECT_EQ(guard_start, c.expected_start);
      /* Partially in-bounds range (start + 4 < end) must pass the guard;
       * null (0) and wholly-OOB (start) must redirect to the zero page. */
      EXPECT_TRUE((c.expected_start + 4u) > guard_start);
      EXPECT_FALSE(0u > guard_start);
      EXPECT_FALSE(c.expected_start > guard_start);
      ralloc_free(b.shader);
   }
}

/* On non-soft-fault targets, widened robust loads feeding bounds_agx or
 * descriptor-bound bcsels stay in the main shader. */
TEST(PreambleSpeculativeBuffer, WidenedRobustLoadHardFaultNotPromoted)
{
   for (bool use_bcsel : {false, true}) {
      SCOPED_TRACE(use_bcsel);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "widened robust hard-fault");

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
         .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_push_if(&b, nir_ine_imm(&b, lid, 0));
      nir_def *raw = nir_load_agx(&b, 2, 32, addr, zero, .access = BUFFER_READ,
                                  .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *w0, *w1;
      if (use_bcsel) {
         nir_def *lo16 = nir_u2u16(&b, nir_channel(&b, raw, 0));
         w0 = nir_u2u32(&b, nir_bcsel(&b, nir_uge_imm(&b, bound, 2), lo16,
                                      nir_imm_intN_t(&b, 0, 16)));
         w1 = nir_bcsel(&b, nir_uge_imm(&b, bound, 8), nir_channel(&b, raw, 1),
                        zero);
      } else {
         w0 = nir_bounds_agx(&b, nir_channel(&b, raw, 0), nir_imm_int(&b, 4),
                             bound);
         w1 = nir_bounds_agx(&b, nir_channel(&b, raw, 1), nir_imm_int(&b, 8),
                             bound);
      }
      nir_def *sum = nir_iadd(&b, w0, w1);
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, sum, zero);
      nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                       .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned sizes[] = {4, 0, 0};
      agx_nir_opt_preamble(b.shader, sizes, true, false, NULL);
      nir_validate_shader(b.shader, "after hard-fault widened robust preamble");

      unsigned main_loads = 0, preamble_loads = 0;
      bool main_speculatable = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
               if (I->intrinsic != nir_intrinsic_load_agx ||
                   !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
                  continue;
               if (impl->function->is_preamble) {
                  preamble_loads++;
               } else {
                  main_loads++;
                  main_speculatable |=
                     (nir_intrinsic_access(I) & ACCESS_CAN_SPECULATE) != 0;
               }
            }
         }
      }

      EXPECT_EQ(preamble_loads, 0u);
      EXPECT_EQ(main_loads, 1u);
      EXPECT_FALSE(main_speculatable);
      ralloc_free(b.shader);
   }
}

/* speculative_descriptor() must decode AGX_NIR_MEMORY_* bitfields (byte offset,
 * byte-indexed flag, shift, packed/unpack flags) without shifting by >= 64,
 * include byte_offset in start/end bounds, and reject loads straddling
 * AGX_ZERO_PAGE_SIZE, negative offsets, or packed/unpack encodings. */
TEST(PreambleSpeculativeBuffer, DecodesMemoryBaseBitfieldsAndByteOffset)
{
   struct {
      const char *name;
      unsigned num_components;
      uint32_t index;
      unsigned base;
      bool sign_extend;
      bool soft_fault;
      bool expect_hoist;
      unsigned expected_start;
   } cases[] = {
      /* base = 0x40000 (byte_off=4, shift=0): index=1 -> start=8, end=16. */
      {"byte_off_4_hard", 2, 1u, (4u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
       false, false, true, 8u},
      {"byte_off_4_soft", 2, 1u, (4u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
       false, true, true, 8u},
      /* base = 0x80002 (byte_off=8, shift=2): index=3 -> start=56, end=64. */
      {"byte_off_8_shift2_hard", 2, 3u,
       2u | (8u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT), false, false, true, 56u},
      {"byte_off_8_shift2_soft", 2, 3u,
       2u | (8u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT), false, true, true, 56u},
      /* Exact AGX_ZERO_PAGE_SIZE boundary with byte index + byte offset:
       * index = 65516, byte_off = 12, 2x32 => [65528, 65536] -> accepted. */
      {"zero_page_exact_end", 2, AGX_ZERO_PAGE_SIZE - 20u,
       AGX_NIR_MEMORY_INDEX_BYTES | (12u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
       false, false, true, AGX_ZERO_PAGE_SIZE - 8u},
      /* Straddling AGX_ZERO_PAGE_SIZE because of byte offset:
       * index = 65520, byte_off = 12, 2x32 => [65532, 65540] -> rejected. */
      {"zero_page_straddle_byte_off", 2, AGX_ZERO_PAGE_SIZE - 16u,
       AGX_NIR_MEMORY_INDEX_BYTES | (12u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
       false, false, false, 0u},
      /* Negative effective byte offset -> rejected. */
      {"negative_byte_off", 1, 0u,
       ((uint32_t)(uint16_t)-4 << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT), false,
       false, false, 0u},
      /* Negative sign-extended index cancelled by positive byte offset:
       * index = -1 (scaled by 4 => -4), byte_off = 8 => [4, 8] -> accepted. */
      {"sext_neg_index_with_byte_off", 1, UINT32_MAX,
       (8u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT), true, false, true, 4u},
      /* Packed count flag -> rejected. */
      {"packed_count_rejected", 1, 0u,
       (2u << AGX_NIR_MEMORY_PACKED_COUNT_SHIFT), false, false, false, 0u},
      /* W8 unpack flag -> rejected. */
      {"unpack_w8_rejected", 1, 0u, AGX_NIR_MEMORY_UNPACK_W8_WORD, false, false,
       false, 0u},
      /* Byte-indexed with non-zero shift -> rejected. */
      {"byte_index_nonzero_shift_rejected", 1, 0u,
       AGX_NIR_MEMORY_INDEX_BYTES | 1u, false, false, false, 0u},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", c.name);

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, agx_test_load_preamble(&b, 1, 64, 0), zero,
         .access = VALID_DESCRIPTOR, .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *elsewhere = nir_imm_zero(&b, c.num_components, 32);
      nir_push_if(&b, nir_ine_imm(&b, lid, 0));
      nir_def *read = nir_load_agx(
         &b, c.num_components, 32, addr, nir_imm_int(&b, c.index),
         .access = BUFFER_READ, .base = (int)c.base,
         .format = PIPE_FORMAT_R32_UINT, .sign_extend = c.sign_extend);
      nir_pop_if(&b, NULL);
      nir_def *val = nir_if_phi(&b, read, elsewhere);
      nir_store_global(&b, val, nir_imm_int64(&b, UINT64_C(0x2000000000)),
                       .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned sizes[] = {4, 0, 0};
      agx_nir_opt_preamble_capped(b.shader, sizes, true, false, false,
                                  c.soft_fault, 0, NULL);
      nir_validate_shader(b.shader, "after byte-offset speculative preamble");

      unsigned main_loads = 0, preamble_loads = 0, guarded = 0;
      nir_def *guard = NULL;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
               if (I->intrinsic != nir_intrinsic_load_agx ||
                   !(nir_intrinsic_access(I) & ACCESS_CAN_REORDER))
                  continue;
               if (impl->function->is_preamble) {
                  preamble_loads++;
                  nir_alu_instr *sel = nir_src_as_alu(I->src[0]);
                  if (sel && sel->op == nir_op_bcsel &&
                      nir_alu_src_as_uint(sel->src[2]) ==
                         AGX_ZERO_PAGE_ADDRESS) {
                     guarded++;
                     guard = sel->src[0].src.ssa;
                  }
               } else {
                  main_loads++;
               }
            }
         }
      }

      if (c.expect_hoist) {
         EXPECT_EQ(main_loads, 0u);
         EXPECT_EQ(preamble_loads, 1u);
         ASSERT_EQ(guarded, 1u);
         EXPECT_FALSE(guard_passes(guard, 0));
         EXPECT_FALSE(guard_passes(guard, c.expected_start));
         EXPECT_TRUE(guard_passes(guard, c.expected_start + 1));
      } else {
         EXPECT_EQ(main_loads, 1u);
         EXPECT_EQ(preamble_loads, 0u);
         EXPECT_EQ(guarded, 0u);
      }
      ralloc_free(b.shader);
   }
}
