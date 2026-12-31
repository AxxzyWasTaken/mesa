/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for:
 *  - Post-dominator (arm, merge) non-speculative duplicate load hoisting in
 *    agx_nir_opt_hoist_if_loads()
 *  - Monotonic zero-page UBO validity implication in
 *    agx_nir_opt_ubo_zero_page_implication()
 *  - Contiguous multi-granule UBO mux cluster collapse in
 *    agx_nir_opt_ubo_zero_page_clusters()
 */

#include <gtest/gtest.h>
#include <stdint.h>

#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "agx_test.h"

extern "C" {
#include "agx_nir.h"
}

namespace {

class UboZeroPageAndPostdomHoist : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

unsigned
count_loads_in_cf_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_constant_agx ||
                op == nir_intrinsic_load_agx)
               n++;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_loads_in_cf_list(&nif->then_list);
         n += count_loads_in_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_loads_in_cf_list(&loop->body);
         n += count_loads_in_cf_list(&loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return n;
}

unsigned
count_loads_in_block(nir_block *blk)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      if (op == nir_intrinsic_load_constant_agx || op == nir_intrinsic_load_agx)
         n++;
   }
   return n;
}

unsigned
count_alu_op_in_cf_list(struct exec_list *cf_list, nir_op op)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_alu_op_in_cf_list(&nif->then_list, op);
         n += count_alu_op_in_cf_list(&nif->else_list, op);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_alu_op_in_cf_list(&loop->body, op);
         n += count_alu_op_in_cf_list(&loop->continue_list, op);
         break;
      }
      default:
         break;
      }
   }
   return n;
}

unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   return count_alu_op_in_cf_list(&nir_shader_get_entrypoint(s)->body, op);
}

nir_if *
find_first_if(nir_function_impl *impl)
{
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

nir_def *
emit_zp_mux_split(nir_builder *b, nir_def *valid, nir_def *base_lo,
                  nir_def *base_hi)
{
   nir_def *zero_lo = nir_imm_int(b, (uint32_t)AGX_ZERO_PAGE_ADDRESS);
   nir_def *zero_hi = nir_imm_int(b, (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32));
   nir_def *lo = nir_bcsel(b, valid, base_lo, zero_lo);
   nir_def *hi = nir_bcsel(b, valid, base_hi, zero_hi);
   return nir_pack_64_2x32_split(b, lo, hi);
}

nir_def *
emit_zp_mux_64(nir_builder *b, nir_def *valid, nir_def *base64)
{
   return nir_bcsel(b, valid, base64, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
}

nir_def *
emit_load_const_vec(nir_builder *b, unsigned comps, nir_def *ptr,
                    nir_def *index, unsigned access,
                    nir_intrinsic_instr **out_intr)
{
   nir_def *v = nir_load_constant_agx(b, comps, 32, ptr, index);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(v);
   nir_intrinsic_set_access(intr, (enum gl_access_qualifier)access);
   nir_intrinsic_set_base(intr, 2);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);
   if (out_intr)
      *out_intr = intr;
   return v;
}

nir_def *
emit_load_agx_vec(nir_builder *b, unsigned comps, nir_def *ptr, nir_def *index,
                  unsigned access)
{
   nir_def *v = nir_load_agx(b, comps, 32, ptr, index);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(v);
   nir_intrinsic_set_access(intr, (enum gl_access_qualifier)access);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);
   return v;
}

void
emit_store_agx(nir_builder *b, nir_def *val, nir_def *ptr, nir_def *idx)
{
   nir_intrinsic_instr *intr = nir_store_agx(b, val, ptr, idx);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);
}

nir_def *
emit_six_vec3_cluster(nir_builder *b, nir_def *base_lo, nir_def *base_hi,
                      nir_def *limit, nir_def *x, nir_def *acc_in,
                      bool interleave_fma)
{
   const uint32_t offsets[4] = {0x100u, 0x102u, 0x104u, 0x106u};
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE;

   nir_def *ptrs[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *idx =
         nir_imadshl_agx(b, x, nir_imm_int(b, 6u), nir_imm_int(b, offsets[i]),
                         nir_imm_int(b, 0u));
      nir_def *valid = nir_ult(b, idx, limit);
      ptrs[i] = emit_zp_mux_split(b, valid, base_lo, base_hi);
   }

   nir_def *acc = acc_in;
   nir_def *v0 = emit_load_const_vec(b, 3, ptrs[0], nir_imm_int(b, 0u), access,
                                     NULL);
   nir_def *v1 = emit_load_const_vec(b, 3, ptrs[0], nir_imm_int(b, 3u), access,
                                     NULL);
   if (interleave_fma) {
      acc = nir_ffma(b, nir_channel(b, v0, 0), nir_channel(b, v1, 1), acc);
   }

   nir_def *v2 = emit_load_const_vec(b, 3, ptrs[1], nir_imm_int(b, 0u), access,
                                     NULL);
   nir_def *v3 = emit_load_const_vec(b, 3, ptrs[1], nir_imm_int(b, 3u), access,
                                     NULL);
   if (interleave_fma) {
      acc = nir_ffma(b, nir_channel(b, v2, 1), nir_channel(b, v3, 2), acc);
   }

   nir_def *v4 = emit_load_const_vec(b, 3, ptrs[2], nir_imm_int(b, 0u), access,
                                     NULL);
   nir_def *v5 = emit_load_const_vec(b, 3, ptrs[3], nir_imm_int(b, 0u), access,
                                     NULL);

   nir_def *s0 = nir_fadd(b, nir_channel(b, v0, 2), nir_channel(b, v1, 0));
   nir_def *s1 = nir_fadd(b, nir_channel(b, v2, 0), nir_channel(b, v3, 1));
   nir_def *s2 = nir_fadd(b, nir_channel(b, v4, 0), nir_channel(b, v5, 2));
   acc = nir_ffma(b, s0, s1, acc);
   return nir_fadd(b, acc, s2);
}

void
emit_out_store(nir_builder *b, nir_def *val, nir_def *idx)
{
   nir_def *out_ptr = agx_test_load_preamble(b, 1, 64, 64);
   emit_store_agx(b, val, out_ptr, idx);
}

/* ============================================================================
 * Part 1: Post-Dominator (arm, merge) Non-Speculative Duplicate Load Hoisting
 * ============================================================================
 */

TEST_F(UboZeroPageAndPostdomHoist,
       PostdomThenMergeSixVec3LoadsUniformEmptyElse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "postdom_then_merge_6vec3");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 6), 0);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   nir_push_if(&b, ucond);
   {
      nir_def *sum_then = emit_six_vec3_cluster(
         &b, base_lo, base_hi, limit, x, nir_imm_float(&b, 1.0f), false);
      emit_out_store(&b, sum_then, x);
   }
   nir_pop_if(&b, NULL);

   nir_def *sum_merge = emit_six_vec3_cluster(
      &b, base_lo, base_hi, limit, x, nir_imm_float(&b, 2.0f), false);
   emit_out_store(&b, sum_merge, nir_iadd_imm(&b, x, 1));

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before postdom 6vec3");
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 12u);

   EXPECT_TRUE(agx_nir_opt_hoist_if_loads(b.shader));
   nir_validate_shader(b.shader, "after postdom 6vec3");

   nir_if *nif = find_first_if(b.impl);
   ASSERT_NE(nif, nullptr);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 6u);
   EXPECT_EQ(count_loads_in_block(pre), 6u);
   EXPECT_EQ(count_loads_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_loads_in_block(merge), 0u);

   EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomElseMergeEmptyThen)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_else_merge");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   nir_push_if(&b, ucond);
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_load_const_vec(&b, 4, base, lane, access, NULL);
      emit_out_store(&b, nir_channel(&b, v, 0), lane);
   }
   nir_pop_if(&b, NULL);

   nir_def *vm = emit_load_const_vec(&b, 4, base, lane, access, NULL);
   emit_out_store(&b, nir_channel(&b, vm, 1), nir_iadd_imm(&b, lane, 1));

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before postdom else");
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);

   EXPECT_TRUE(agx_nir_opt_hoist_if_loads(b.shader));
   nir_validate_shader(b.shader, "after postdom else");

   nir_if *nif = find_first_if(b.impl);
   ASSERT_NE(nif, nullptr);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 1u);
   EXPECT_EQ(count_loads_in_block(pre), 1u);

   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomNegativeTerminateAndDemote)
{
   for (unsigned kind = 0; kind < 2; ++kind) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         kind == 0 ? "postdom_neg_terminate" : "postdom_neg_demote");

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_push_if(&b, nir_ult_imm(&b, x, 8));
      {
         nir_def *v = emit_load_const_vec(&b, 1, base, x, access, NULL);
         emit_out_store(&b, v, x);
         if (kind == 0)
            nir_terminate_if(&b, nir_ieq_imm(&b, x, 3));
         else
            nir_demote_if(&b, nir_ieq_imm(&b, x, 3));
      }
      nir_pop_if(&b, NULL);

      nir_def *vm = emit_load_const_vec(&b, 1, base, x, access, NULL);
      emit_out_store(&b, vm, nir_iadd_imm(&b, x, 1));

      nir_validate_shader(b.shader, "before postdom neg discard");
      EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
      nir_validate_shader(b.shader, "after postdom neg discard");
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomNegativeLoopBreak)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_neg_break");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   nir_push_loop(&b);
   {
      nir_push_if(&b, nir_ult_imm(&b, lane, 8));
      {
         nir_def *v = emit_load_const_vec(&b, 1, base, lane, access, NULL);
         emit_out_store(&b, v, lane);
      }
      nir_push_else(&b, NULL);
      {
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);

      nir_def *vm = emit_load_const_vec(&b, 1, base, lane, access, NULL);
      emit_out_store(&b, vm, nir_iadd_imm(&b, lane, 1));
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, NULL);

   nir_validate_shader(b.shader, "before postdom neg break");
   EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
   nir_validate_shader(b.shader, "after postdom neg break");
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomNegativeInterveningStoreAndBarrier)
{
   /* Case A: non-read-only load_agx with intervening store_agx in arm. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_neg_store");
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *ucond =
         nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
      nir_def *lane = nir_load_local_invocation_index(&b);

      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_load_agx_vec(&b, 1, base, lane, ACCESS_CAN_REORDER);
         emit_store_agx(&b, nir_iadd_imm(&b, v, 1), base, lane);
      }
      nir_pop_if(&b, NULL);

      nir_def *vm = emit_load_agx_vec(&b, 1, base, lane, ACCESS_CAN_REORDER);
      emit_out_store(&b, vm, lane);

      nir_validate_shader(b.shader, "before postdom neg store");
      EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
      nir_validate_shader(b.shader, "after postdom neg store");
      ralloc_free(b.shader);
   }

   /* Case B: read-only load_constant_agx across workgroup barrier in arm. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_neg_barrier");
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *ucond =
         nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
      nir_def *lane = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_load_const_vec(&b, 1, base, lane, access, NULL);
         emit_out_store(&b, v, lane);
         nir_intrinsic_set_execution_scope(nir_barrier(&b), SCOPE_WORKGROUP);
      }
      nir_pop_if(&b, NULL);

      nir_def *vm = emit_load_const_vec(&b, 1, base, lane, access, NULL);
      emit_out_store(&b, vm, nir_iadd_imm(&b, lane, 1));

      nir_validate_shader(b.shader, "before postdom neg barrier");
      EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
      nir_validate_shader(b.shader, "after postdom neg barrier");
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomAliasedRoRejectsAndRestrictHoists)
{
   /* 0: aliased RO load_agx (no RESTRICT) with store_agx in else arm -> blocked
    * 1: restrict RO load_agx with global_atomic in else arm -> blocked
    * 2: restrict RO load_agx with store_agx in else arm -> hoists (perf control)
    * 3: aliased RO load_agx (no RESTRICT) with no writes in arms -> hoists */
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_alias_ro");
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *other_base = agx_test_load_preamble(&b, 1, 64, 8);
      nir_def *ucond =
         nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
      nir_def *lane = nir_load_local_invocation_index(&b);
      const unsigned acc =
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         ((mode == 1 || mode == 2) ? ACCESS_RESTRICT : 0);

      nir_def *t_val = NULL;
      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_load_agx_vec(&b, 1, base, lane, acc);
         t_val = nir_iadd_imm(&b, v, 1);
      }
      nir_push_else(&b, NULL);
      {
         if (mode == 0 || mode == 2) {
            emit_store_agx(&b, lane, other_base, lane);
         } else if (mode == 1) {
            nir_global_atomic(&b, 32, other_base, lane,
                              .atomic_op = nir_atomic_op_iadd);
         }
      }
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, t_val, lane);

      nir_def *vm = emit_load_agx_vec(&b, 1, base, lane, acc);
      emit_out_store(&b, nir_iadd(&b, p, vm), lane);

      const bool expect_hoist = mode >= 2;
      nir_validate_shader(b.shader, "before postdom_alias_ro");
      EXPECT_EQ(agx_nir_opt_hoist_if_loads(b.shader), expect_hoist);
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body),
                expect_hoist ? 1u : 2u);
      nir_validate_shader(b.shader, "after postdom_alias_ro");
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist,
       PostdomDisjointStoresHoistAndUnknownSideEffectBlocks)
{
   /* 0: store_shared in else arm + non-restrict RO load_agx -> hoists
    * 1: store_scratch in else arm + non-restrict RO load_agx -> hoists
    * 2: store_output in else arm (FS) + non-restrict RO load_agx -> hoists
    * 3: sample_mask_agx in else arm (FS) + restrict RO load_agx -> blocked
    * 4: intersect_ray_agx in else arm + restrict RO load_agx -> blocked */
   for (unsigned mode = 0; mode < 5; ++mode) {
      SCOPED_TRACE(mode);
      const bool is_fs = mode == 2 || mode == 3;
      nir_builder b = nir_builder_init_simple_shader(
         is_fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE, &agx_nir_options,
         "postdom_disjoint_and_unknown");
      if (mode == 0)
         b.shader->info.shared_size = 256;
      else if (mode == 1)
         b.shader->scratch_size = 256;

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *ucond =
         nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
      nir_def *lane =
         is_fs ? nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
               : nir_load_local_invocation_index(&b);
      const unsigned acc = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           (mode >= 3 ? ACCESS_RESTRICT : 0);

      nir_def *t_val = NULL;
      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_load_agx_vec(&b, 1, base, lane, acc);
         t_val = nir_iadd_imm(&b, v, 1);
      }
      nir_push_else(&b, NULL);
      {
         if (mode == 0) {
            nir_store_shared(&b, lane,
                             nir_u2u16(&b, nir_ishl_imm(&b, lane, 2)),
                             .write_mask = 1, .align_mul = 4);
         } else if (mode == 1) {
            nir_store_scratch(&b, lane, nir_imm_int(&b, 0), .align_mul = 4,
                              .write_mask = 1);
         } else if (mode == 2) {
            nir_store_output(&b, lane, nir_imm_int(&b, 0), .write_mask = 1);
         } else if (mode == 3) {
            nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                                nir_imm_intN_t(&b, 0, 16));
         } else {
            nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                                  nir_imm_int64(&b, 0x200),
                                  nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                  lane);
         }
      }
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, t_val, lane);

      nir_def *vm = emit_load_agx_vec(&b, 1, base, lane, acc);
      emit_out_store(&b, nir_iadd(&b, p, vm), lane);

      const bool expect_hoist = mode < 3;
      nir_validate_shader(b.shader, "before postdom_disjoint_and_unknown");
      EXPECT_EQ(agx_nir_opt_hoist_if_loads(b.shader), expect_hoist);
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body),
                expect_hoist ? 1u : 2u);
      nir_validate_shader(b.shader, "after postdom_disjoint_and_unknown");
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomNegativeMergePhiOperand)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "postdom_neg_phi");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   nir_push_if(&b, ucond);
   nir_def *idx_t = nir_iadd_imm(&b, lane, 1);
   nir_def *v = emit_load_const_vec(&b, 1, base, idx_t, access, NULL);
   emit_out_store(&b, v, lane);
   nir_push_else(&b, NULL);
   nir_def *idx_e = nir_iadd_imm(&b, lane, 2);
   nir_pop_if(&b, NULL);

   nir_def *idx_m = nir_if_phi(&b, idx_t, idx_e);
   nir_def *vm = emit_load_const_vec(&b, 1, base, idx_m, access, NULL);
   emit_out_store(&b, vm, nir_iadd_imm(&b, lane, 1));

   nir_validate_shader(b.shader, "before postdom neg phi");
   EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
   nir_validate_shader(b.shader, "after postdom neg phi");
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, PostdomNegativeAlreadySpillingPressureGuard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "postdom_neg_spilling");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 0);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   /* Keep 100 live 32-bit values (200 halves > AGX3B_NUM_REGS - 8 = 184)
    * across the if so the shader is already spilling and hoisting would push
    * live pressure strictly above the existing peak. */
   nir_def *live[100];
   for (unsigned i = 0; i < 100; ++i)
      live[i] = nir_imul_imm(&b, x, 3 + 2 * i);

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_load_const_vec(&b, 4, base, x, access, NULL);
      emit_out_store(&b, nir_channel(&b, v, 0), x);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *extra[6];
      for (unsigned i = 0; i < 6; ++i)
         extra[i] = nir_imul_imm(&b, x, 1001 + 2 * i);
      nir_def *esum = extra[0];
      for (unsigned i = 1; i < 6; ++i)
         esum = nir_ixor(&b, esum, extra[i]);
      emit_out_store(&b, esum, x);
   }
   nir_pop_if(&b, NULL);

   nir_def *sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 100; ++i)
      sum = nir_ixor(&b, sum, live[i]);
   nir_def *vm = emit_load_const_vec(&b, 4, base, x, access, NULL);
   emit_out_store(&b, nir_iadd(&b, sum, nir_channel(&b, vm, 1)),
                  nir_iadd_imm(&b, x, 1));

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before postdom neg spilling");
   EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
   nir_validate_shader(b.shader, "after postdom neg spilling");
   ralloc_free(b.shader);
}

/* ============================================================================
 * Part 2(a): Monotonic Zero-Page UBO Validity Implication
 * ============================================================================
 */

TEST_F(UboZeroPageAndPostdomHoist,
       ImplicationDynamicFlagsMaskMonotonicAndSpeculateClear)
{
   for (unsigned sf = 0; sf < 2; ++sf) {
      const bool soft_fault = sf != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         soft_fault ? "zp_imp_dyn_sf" : "zp_imp_dyn_nosf");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      /* Zero-page load guarded by ult(idx, usub_sat(limit, 4)). */
      nir_def *v_hdr =
         nir_ult(&b, idx, nir_usub_sat(&b, limit, nir_imm_int(&b, 4u)));
      nir_def *p_hdr = emit_zp_mux_split(&b, v_hdr, base_lo, base_hi);
      nir_def *flags =
         emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

      nir_intrinsic_instr *l_exact = NULL;
      nir_intrinsic_instr *l_sub2 = NULL;
      nir_intrinsic_instr *l_iadd4 = NULL;
      nir_intrinsic_instr *l_sub8 = NULL;

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 0x10u), 0u));
      {
         /* Implied: ult(idx, limit) */
         nir_def *p0 =
            emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
         nir_def *d0 = emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u),
                                           access, &l_exact);

         /* Implied: ult(idx, usub_sat(limit, 2)) since 2 <= 4 */
         nir_def *v1 =
            nir_ult(&b, idx, nir_usub_sat(&b, limit, nir_imm_int(&b, 2u)));
         nir_def *p1 = emit_zp_mux_split(&b, v1, base_lo, base_hi);
         nir_def *d1 = emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 2u),
                                           access, &l_sub2);

         /* Implied: ult(iadd(idx, 4), limit) since idx + 4 < limit */
         nir_def *v2 = nir_ult(&b, nir_iadd_imm(&b, idx, 4u), limit);
         nir_def *p2 = emit_zp_mux_split(&b, v2, base_lo, base_hi);
         nir_def *d2 = emit_load_const_vec(&b, 1, p2, nir_imm_int(&b, 3u),
                                           access, &l_iadd4);

         /* NOT implied: ult(idx, usub_sat(limit, 8)) since 8 > 4 */
         nir_def *v3 =
            nir_ult(&b, idx, nir_usub_sat(&b, limit, nir_imm_int(&b, 8u)));
         nir_def *p3 = emit_zp_mux_split(&b, v3, base_lo, base_hi);
         nir_def *d3 = emit_load_const_vec(&b, 1, p3, nir_imm_int(&b, 4u),
                                           access, &l_sub8);

         emit_out_store(&b, nir_iadd(&b, nir_iadd(&b, d0, d1),
                                     nir_iadd(&b, d2, d3)),
                        idx);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before zp_imp_dyn");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 5u);

      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, soft_fault));
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after zp_imp_dyn");

      /* 3 dominated ults folded; header ult and sub8 ult remain. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);
      EXPECT_EQ((nir_intrinsic_access(l_exact) & ACCESS_CAN_SPECULATE) != 0,
                soft_fault);
      EXPECT_EQ((nir_intrinsic_access(l_sub2) & ACCESS_CAN_SPECULATE) != 0,
                soft_fault);
      EXPECT_EQ((nir_intrinsic_access(l_iadd4) & ACCESS_CAN_SPECULATE) != 0,
                soft_fault);
      EXPECT_NE(nir_intrinsic_access(l_sub8) & ACCESS_CAN_SPECULATE, 0u);

      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, ImplicationUminAndPreambleBound)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_umin_preamble");

   nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);

   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *pre_lim = agx_test_load_preamble(&pb, 1, 32, 4);
   nir_def *pre_sub4 = nir_usub_sat(&pb, pre_lim, nir_imm_int(&pb, 4u));
   agx_test_store_preamble(&pb, pre_sub4, 20, nir_preamble_class_general);

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *sub4 = agx_test_load_preamble(&b, 1, 32, 20,
                                          nir_preamble_class_general);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *other = nir_iadd_imm(&b, idx, 7u);
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE;

   nir_def *p_hdr =
      emit_zp_mux_split(&b, nir_ult(&b, idx, sub4), base_lo, base_hi);
   nir_def *flags =
      emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

   nir_def *cond =
      nir_ine_imm(&b, nir_umin(&b, other, nir_iand_imm(&b, flags, 0xffu)), 0u);
   nir_push_if(&b, cond);
   {
      nir_def *p0 =
         emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, d0, idx);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before zp_imp_umin_preamble");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);

   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after zp_imp_umin_preamble");

   EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 1u);
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist,
       ImplicationBcselMultiLoadAndConstGranuleMonotonic)
{
   /* Case A: bcsel(ult(0xff, v), (flags & 2) != 0, false) proves both. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_bcsel_multi");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *lim_a = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *lim_b = agx_test_load_preamble(&b, 1, 32, 6);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *pa =
         emit_zp_mux_split(&b, nir_ult(&b, idx, lim_a), base_lo, base_hi);
      nir_def *va =
         emit_load_const_vec(&b, 1, pa, nir_imm_int(&b, 0u), access, NULL);
      nir_def *pb =
         emit_zp_mux_split(&b, nir_ult(&b, idx, lim_b), base_lo, base_hi);
      nir_def *vb =
         emit_load_const_vec(&b, 1, pb, nir_imm_int(&b, 0u), access, NULL);

      nir_def *cond = nir_bcsel(
         &b, nir_ult(&b, nir_imm_int(&b, 0xffu), va),
         nir_ine_imm(&b, nir_iand_imm(&b, vb, 2u), 0u), nir_imm_false(&b));
      nir_push_if(&b, cond);
      {
         nir_def *pa2 =
            emit_zp_mux_split(&b, nir_ult(&b, idx, lim_a), base_lo, base_hi);
         nir_def *pb2 =
            emit_zp_mux_split(&b, nir_ult(&b, idx, lim_b), base_lo, base_hi);
         nir_def *da =
            emit_load_const_vec(&b, 1, pa2, nir_imm_int(&b, 1u), access, NULL);
         nir_def *db =
            emit_load_const_vec(&b, 1, pb2, nir_imm_int(&b, 1u), access, NULL);
         emit_out_store(&b, nir_iadd(&b, da, db), idx);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before zp_imp_bcsel_multi");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 5u);

      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after zp_imp_bcsel_multi");

      /* Both dominated ults folded (5 -> 3). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 3u);
      ralloc_free(b.shader);
   }

   /* Case B: inot(bcsel(other, true, uge(x, f2u32(val)))) with const granule
    * ult(0x380, limit) folds dominated ult(0x80, limit) and ine(limit, 0). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_const_f2u32");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *other =
         nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 6), 0u);
      nir_def *x = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *p_hdr = emit_zp_mux_split(
         &b, nir_ult(&b, nir_imm_int(&b, 0x380u), limit), base_lo, base_hi);
      nir_def *val =
         emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

      nir_def *cond = nir_inot(
         &b, nir_bcsel(&b, other, nir_imm_true(&b),
                       nir_uge(&b, x, nir_f2u32(&b, val))));
      nir_push_if(&b, cond);
      {
         nir_def *p0 = emit_zp_mux_split(
            &b, nir_ult(&b, nir_imm_int(&b, 0x80u), limit), base_lo, base_hi);
         nir_def *p1 = emit_zp_mux_split(
            &b, nir_ine_imm(&b, limit, 0u), base_lo, base_hi);
         nir_def *d0 =
            emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u), access, NULL);
         nir_def *d1 =
            emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 2u), access, NULL);
         emit_out_store(&b, nir_iadd(&b, d0, d1), x);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before zp_imp_const_f2u32");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);

      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
      nir_opt_constant_folding(b.shader);
      agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after zp_imp_const_f2u32");

      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ine), 1u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 3u); /* other + hdr lo/hi */
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, ImplicationUnlowered64BitBcsel)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "zp_imp_64bit_bcsel");

   nir_def *base64 = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *idx = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE;

   nir_def *p_hdr = emit_zp_mux_64(
      &b, nir_ult(&b, idx, nir_usub_sat(&b, limit, nir_imm_int(&b, 4u))),
      base64);
   nir_def *flags =
      emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

   nir_push_if(&b, nir_ine_imm(&b, flags, 0u));
   {
      nir_def *p0 = emit_zp_mux_64(&b, nir_ult(&b, idx, limit), base64);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, d0, idx);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before zp_imp_64bit_bcsel");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);

   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, false));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after zp_imp_64bit_bcsel");

   EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 1u);
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, ImplicationNegativeZeroSatisfiesBranch)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_neg_eq_zero");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *idx = nir_load_local_invocation_index(&b);
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE;

   nir_def *p_hdr =
      emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
   nir_def *flags =
      emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

   /* Zero satisfies (flags & 0x10) == 0 -> then proves NOTHING; else proves! */
   nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, flags, 0x10u), 0u));
   {
      nir_def *pt =
         emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *dt =
         emit_load_const_vec(&b, 1, pt, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, dt, idx);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *pe =
         emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *de =
         emit_load_const_vec(&b, 1, pe, nir_imm_int(&b, 2u), access, NULL);
      emit_out_store(&b, de, idx);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before zp_imp_neg_eq_zero");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 3u);

   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after zp_imp_neg_eq_zero");

   nir_if *nif = find_first_if(b.impl);
   ASSERT_NE(nif, nullptr);
   /* Then arm kept its ult; else arm folded its ult. */
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->then_list, nir_op_ult), 1u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_ult), 0u);
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist,
       ImplicationNegativeFloatMulNaNAndWrappingAdd)
{
   /* Case A: fmul(val, unknown) != 0.0f can be true when val == 0.0f (0*Inf=NaN). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_neg_fmul_nan");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *unk = agx_test_load_preamble(&b, 1, 32, 6);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *p_hdr =
         emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *val =
         emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

      nir_push_if(&b, nir_fneu(&b, nir_fmul(&b, val, unk),
                               nir_imm_float(&b, 0.0f)));
      {
         nir_def *p0 =
            emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
         nir_def *d0 =
            emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u), access, NULL);
         emit_out_store(&b, d0, idx);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before zp_imp_neg_fmul_nan");
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);
      nir_validate_shader(b.shader, "after zp_imp_neg_fmul_nan");
      ralloc_free(b.shader);
   }

   /* Case B: wrapping ult(iadd(idx, 4), limit) without no_unsigned_wrap must
    * NOT imply ult(idx, limit) (idx = 0xffffffff wraps to 3 < limit). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_imp_neg_wrap_add");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *p_hdr = emit_zp_mux_split(
         &b, nir_ult(&b, nir_iadd_imm(&b, idx, 4u), limit), base_lo, base_hi);
      nir_def *flags =
         emit_load_const_vec(&b, 1, p_hdr, nir_imm_int(&b, 0u), access, NULL);

      nir_push_if(&b, nir_ine_imm(&b, flags, 0u));
      {
         nir_def *p0 =
            emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
         nir_def *d0 =
            emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 1u), access, NULL);
         emit_out_store(&b, d0, idx);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before zp_imp_neg_wrap_add");
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ult), 2u);
      nir_validate_shader(b.shader, "after zp_imp_neg_wrap_add");
      ralloc_free(b.shader);
   }
}

/* ============================================================================
 * Part 2(b): Contiguous Multi-Granule Cluster Collapse
 * ============================================================================
 */

TEST_F(UboZeroPageAndPostdomHoist,
       ClusterCollapseDynamicImadshlSixVec3LoadsWithInterleavedFma)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "zp_cluster_6vec3_fma");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   nir_def *res = emit_six_vec3_cluster(
      &b, base_lo, base_hi, limit, x, nir_imm_float(&b, 0.5f), true);
   emit_out_store(&b, res, x);

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before zp_cluster_6vec3_fma");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 3u);

   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   nir_validate_shader(b.shader, "after zp_cluster_6vec3_fma");

   nir_if *nif = find_first_if(b.impl);
   ASSERT_NE(nif, nullptr);

   /* Verify guard is ult(imul(x, 6), usub_sat(limit, 0x106)). */
   nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
   ASSERT_TRUE(nir_scalar_is_alu(cond));
   EXPECT_EQ(nir_scalar_alu_op(cond), nir_op_ult);
   nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
   ASSERT_TRUE(nir_scalar_is_alu(lhs));
   EXPECT_EQ(nir_scalar_alu_op(lhs), nir_op_imul);
   ASSERT_TRUE(nir_scalar_is_alu(rhs));
   EXPECT_EQ(nir_scalar_alu_op(rhs), nir_op_usub_sat);
   nir_scalar c_max_s = nir_scalar_chase_alu_src(rhs, 1);
   ASSERT_TRUE(nir_scalar_is_const(c_max_s));
   EXPECT_EQ(nir_scalar_as_uint(c_max_s), 0x106u);

   /* Fast arm: 6 direct loads, 0 muxes/ults/ffmas, ACCESS_CAN_SPECULATE off. */
   EXPECT_EQ(count_loads_in_cf_list(&nif->then_list), 6u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->then_list, nir_op_bcsel), 0u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->then_list, nir_op_ult), 0u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->then_list, nir_op_ffma), 0u);
   nir_foreach_instr(instr, nir_if_first_then_block(nif)) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
            EXPECT_EQ(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE, 0u);
         }
      }
   }

   /* Cold slow arm: preserves all 4 zero-page muxes + 6 loads, 0 ffmas. */
   EXPECT_EQ(count_loads_in_cf_list(&nif->else_list), 6u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_ult), 4u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_bcsel), 8u);
   EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_ffma), 0u);

   /* All 3 interleaved FMAs stay outside the if (in post_block). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 3u);

   /* Idempotent on a second invocation. */
   EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, ClusterCollapseDynamicIaddAndConstGranules)
{
   /* Case A: 2-mux dynamic iadd(base_idx, {0x20, 0x24}) cluster. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_dyn_iadd");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *p0 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x20u), limit), base_lo, base_hi);
      nir_def *p1 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x24u), limit), base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);
      nir_def *d1 =
         emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, nir_iadd(&b, d0, d1), idx);

      nir_validate_shader(b.shader, "before zp_cluster_dyn_iadd");
      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      nir_validate_shader(b.shader, "after zp_cluster_dyn_iadd");

      nir_if *nif = find_first_if(b.impl);
      ASSERT_NE(nif, nullptr);
      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(cond));
      EXPECT_EQ(nir_scalar_alu_op(cond), nir_op_ult);
      nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
      ASSERT_TRUE(nir_scalar_is_alu(rhs));
      EXPECT_EQ(nir_scalar_alu_op(rhs), nir_op_usub_sat);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(rhs, 1)), 0x24u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->then_list), 2u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->else_list), 2u);
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      ralloc_free(b.shader);
   }

   /* Case B: 3-mux constant granule ult({0x40, 0x80, 0xc0}, limit) cluster. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_const_3mux");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *lane = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      const uint32_t gs[3] = {0x40u, 0x80u, 0xc0u};
      nir_def *sum = nir_imm_int(&b, 0u);
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *p = emit_zp_mux_split(
            &b, nir_ult(&b, nir_imm_int(&b, gs[i]), limit), base_lo, base_hi);
         nir_def *d = emit_load_const_vec(&b, 1, p, nir_imm_int(&b, i), access,
                                          NULL);
         sum = nir_iadd(&b, sum, d);
      }
      emit_out_store(&b, sum, lane);

      nir_validate_shader(b.shader, "before zp_cluster_const_3mux");
      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      nir_validate_shader(b.shader, "after zp_cluster_const_3mux");

      nir_if *nif = find_first_if(b.impl);
      ASSERT_NE(nif, nullptr);
      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(cond));
      EXPECT_EQ(nir_scalar_alu_op(cond), nir_op_ult);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(cond, 0)), 0xc0u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->then_list), 3u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->else_list), 3u);
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, ClusterCollapseNegativeThresholdsAndOverflow)
{
   /* Case A: single mux -> no split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_neg_single");
      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_def *p =
         emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *d =
         emit_load_const_vec(&b, 1, p, nir_imm_int(&b, 0u), access, NULL);
      emit_out_store(&b, d, idx);

      nir_validate_shader(b.shader, "before zp_cluster_neg_single");
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      ralloc_free(b.shader);
   }

   /* Case B: 2 constant granules (below 3-mux threshold) -> no split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_neg_const2");
      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_def *p0 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_imm_int(&b, 0x40u), limit), base_lo, base_hi);
      nir_def *p1 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_imm_int(&b, 0x80u), limit), base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);
      nir_def *d1 =
         emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, nir_iadd(&b, d0, d1), idx);

      nir_validate_shader(b.shader, "before zp_cluster_neg_const2");
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      ralloc_free(b.shader);
   }

   /* Case C: overflowing offset + usub_sat (> UINT32_MAX) -> cleanly skipped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_neg_overflow");
      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_def *p0 = emit_zp_mux_split(
         &b, nir_ult(&b, idx, limit), base_lo, base_hi);
      nir_def *p1 = emit_zp_mux_split(
         &b,
         nir_ult(&b, nir_iadd_imm(&b, idx, 0xfffffffeu),
                 nir_usub_sat(&b, limit, nir_imm_int(&b, 4u))),
         base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);
      nir_def *d1 =
         emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, nir_iadd(&b, d0, d1), idx);

      nir_validate_shader(b.shader, "before zp_cluster_neg_overflow");
      EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist,
       ClusterCollapseWraparoundAndPartialOobSemantics)
{
   const uint32_t max_cases[2] = {8u, UINT32_MAX - 1u};
   for (unsigned ci = 0; ci < 2; ++ci) {
      const uint32_t c_lo = ci == 0 ? 4u : 0u;
      const uint32_t c_hi = max_cases[ci];

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         ci == 0 ? "zp_cluster_wrap_8" : "zp_cluster_wrap_u32max");
      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE;

      nir_def *i0 = c_lo ? nir_iadd_imm(&b, idx, c_lo) : idx;
      nir_def *i1 = nir_iadd_imm(&b, idx, c_hi);
      nir_def *p0 =
         emit_zp_mux_split(&b, nir_ult(&b, i0, limit), base_lo, base_hi);
      nir_def *p1 =
         emit_zp_mux_split(&b, nir_ult(&b, i1, limit), base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);
      nir_def *d1 =
         emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);
      emit_out_store(&b, nir_iadd(&b, d0, d1), idx);

      nir_validate_shader(b.shader, "before zp_cluster_wrap");
      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      nir_validate_shader(b.shader, "after zp_cluster_wrap");

      nir_if *nif = find_first_if(b.impl);
      ASSERT_NE(nif, nullptr);

      /* Verify emitted guard is ult(idx, usub_sat(limit, c_hi)).
       * For base_idx = 0xffffffff, limit = 0, or partial-OOB (c_lo < limit <=
       * c_hi), usub_sat(limit, c_hi) guarantees ult(idx, usub_sat(limit, c_hi))
       * is false so execution routes to the cold slow arm. */
      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(cond));
      EXPECT_EQ(nir_scalar_alu_op(cond), nir_op_ult);
      nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
      ASSERT_TRUE(nir_scalar_is_alu(rhs));
      EXPECT_EQ(nir_scalar_alu_op(rhs), nir_op_usub_sat);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(rhs, 1)), c_hi);

      /* Verify the cold slow arm preserves both original per-granule ults and
       * zero-page bcsel muxes verbatim. */
      EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_ult), 2u);
      EXPECT_EQ(count_alu_op_in_cf_list(&nif->else_list, nir_op_bcsel), 4u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->else_list), 2u);
      EXPECT_EQ(count_loads_in_cf_list(&nif->then_list), 2u);

      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, EndToEndPostdomHoistThenClusterCollapse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "e2e_postdom_then_cluster");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 6), 0);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   nir_push_if(&b, ucond);
   {
      nir_def *s_then = emit_six_vec3_cluster(
         &b, base_lo, base_hi, limit, x, nir_imm_float(&b, 1.0f), false);
      emit_out_store(&b, s_then, x);
   }
   nir_pop_if(&b, NULL);

   nir_def *s_merge = emit_six_vec3_cluster(
      &b, base_lo, base_hi, limit, x, nir_imm_float(&b, 2.0f), false);
   emit_out_store(&b, s_merge, nir_iadd_imm(&b, x, 1));

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before e2e");
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 12u);

   /* Step 1: Part 1 hoists 12 -> 6 loads from (then, merge) into pre. */
   EXPECT_TRUE(agx_nir_opt_hoist_if_loads(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after e2e hoist");
   EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 6u);

   /* Step 2: Part 2(b) collapses the single hoisted cluster in pre into one
    * fast/slow guard, followed by scalar phi lowering. */
   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   nir_lower_all_phis_to_scalar(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after e2e cluster");

   nir_if *cluster_if = find_first_if(b.impl);
   ASSERT_NE(cluster_if, nullptr);
   EXPECT_EQ(count_loads_in_cf_list(&cluster_if->then_list), 6u);
   EXPECT_EQ(count_alu_op_in_cf_list(&cluster_if->then_list, nir_op_bcsel), 0u);
   EXPECT_EQ(count_loads_in_cf_list(&cluster_if->else_list), 6u);
   EXPECT_EQ(count_alu_op_in_cf_list(&cluster_if->else_list, nir_op_ult), 4u);

   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, ClusterCollapseLoopWithEmptyContinueList)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cluster_loop_empty_continue");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *x = nir_load_local_invocation_index(&b);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *sum = emit_six_vec3_cluster(&b, base_lo, base_hi, limit, x,
                                           nir_imm_float(&b, 1.0f), false);
      emit_out_store(&b, sum, x);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   EXPECT_FALSE(nir_loop_has_continue_construct(loop));
   EXPECT_TRUE(exec_list_is_empty(&loop->continue_list));

   nir_validate_shader(b.shader, "before loop cluster collapse");
   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   nir_validate_shader(b.shader, "after loop cluster collapse");

   /* Second pass must be idempotent and still handle empty continue_list. */
   EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));

   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist, ImplicationFactStrengtheningDoesNotLeak)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "imp_fact_no_leak");

   nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
   const unsigned access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;

   /* Outer branch establishes ult(1, limit). */
   nir_def *v_outer = nir_ult(&b, nir_imm_int(&b, 1u), limit);
   nir_push_if(&b, v_outer);
   {
      /* Inner then strengthens to ult(4, limit); must stay scoped to then. */
      nir_def *v_inner = nir_ult(&b, nir_imm_int(&b, 4u), limit);
      nir_push_if(&b, v_inner);
      {
         nir_def *v_then = nir_ult(&b, nir_imm_int(&b, 3u), limit);
         nir_def *p_then = emit_zp_mux_split(&b, v_then, base_lo, base_hi);
         nir_def *ld =
            emit_load_const_vec(&b, 1, p_then, nir_imm_int(&b, 0u), access,
                                NULL);
         emit_out_store(&b, ld, x);
      }
      nir_push_else(&b, NULL);
      {
         /* Must NOT be folded true by inner then's strengthened ult(4, limit). */
         nir_def *v_else = nir_ult(&b, nir_imm_int(&b, 3u), limit);
         nir_def *p_else = emit_zp_mux_split(&b, v_else, base_lo, base_hi);
         nir_def *ld =
            emit_load_const_vec(&b, 1, p_else, nir_imm_int(&b, 0u), access,
                                NULL);
         emit_out_store(&b, ld, nir_iadd_imm(&b, x, 1));
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before nested imp");
   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_implication(b.shader, true));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after nested imp");

   nir_if *outer_if = find_first_if(b.impl);
   ASSERT_NE(outer_if, nullptr);
   nir_if *inner_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &outer_if->then_list) {
      if (n->type == nir_cf_node_if) {
         inner_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(inner_if, nullptr);
   EXPECT_EQ(count_alu_op_in_cf_list(&inner_if->then_list, nir_op_ult), 0u);
   EXPECT_EQ(count_alu_op_in_cf_list(&inner_if->else_list, nir_op_ult), 1u);

   ralloc_free(b.shader);
}

TEST_F(UboZeroPageAndPostdomHoist,
       PostdomNegativeMediumGprAndHighGlobalPeakGuards)
{
   const unsigned access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;

   /* Case A: Medium-GPR shader (peak ~148h, well below AGX3B_NUM_REGS - 8).
    * Hoisting a shared vec4 load (+8h) across else must not raise else above
    * its peak / AGX_AGX3B_RT_REGISTER_BUDGET (144h) and drop occupancy tiers. */
   /* Case B: High global peak earlier in the shader (~210h, already dead
    * before the if) must not inflate postdom_shared for a lower-pressure if. */
   for (unsigned with_global_spike = 0; with_global_spike < 2;
        ++with_global_spike) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         with_global_spike ? "postdom_neg_global_spike"
                           : "postdom_neg_medium_gpr");

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *ucond = nir_ine_imm(&b, agx_test_load_preamble(&b, 1, 32, 6), 0);
      nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

      if (with_global_spike) {
         nir_def *spike[105];
         for (unsigned i = 0; i < 105; ++i)
            spike[i] = nir_imul_imm(&b, x, 2001 + 2 * i);
         nir_def *ssum = spike[0];
         for (unsigned i = 1; i < 105; ++i)
            ssum = nir_ixor(&b, ssum, spike[i]);
         emit_out_store(&b, ssum, nir_iadd_imm(&b, x, 7));
      }

      /* 68 live 32-bit values (136 halves) carried across the if into merge. */
      nir_def *live[68];
      for (unsigned i = 0; i < 68; ++i)
         live[i] = nir_imul_imm(&b, x, 3 + 2 * i);

      nir_push_if(&b, ucond);
      {
         nir_def *vt = emit_load_const_vec(&b, 4, base, x, access, NULL);
         emit_out_store(&b, nir_channel(&b, vt, 0), x);
      }
      nir_push_else(&b, NULL);
      {
         /* 6 extra live 32-bit temps (+12h -> other_peak ~148h > 144h). */
         nir_def *extra[6];
         for (unsigned i = 0; i < 6; ++i)
            extra[i] = nir_imul_imm(&b, x, 1001 + 2 * i);
         nir_def *esum = extra[0];
         for (unsigned i = 1; i < 6; ++i)
            esum = nir_ixor(&b, esum, extra[i]);
         emit_out_store(&b, esum, x);
      }
      nir_pop_if(&b, NULL);

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 68; ++i)
         sum = nir_ixor(&b, sum, live[i]);
      nir_def *vm = emit_load_const_vec(&b, 4, base, x, access, NULL);
      emit_out_store(&b, nir_iadd(&b, sum, nir_channel(&b, vm, 1)),
                     nir_iadd_imm(&b, x, 1));

      nir_opt_cse(b.shader);
      nir_validate_shader(b.shader, "before postdom pressure cap");
      EXPECT_FALSE(agx_nir_opt_hoist_if_loads(b.shader));
      EXPECT_EQ(count_loads_in_cf_list(&b.impl->body), 2u);
      nir_validate_shader(b.shader, "after postdom pressure cap");
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, ClusterCollapsePressureGuard)
{
   const unsigned access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;

   /* Sequentially consumed 6-vec3 dynamic zero-page cluster: each vec3 is
    * consumed immediately before the next load, so collapsing all 6 loads
    * across a diamond turns 6h of transient load pressure into 36h of
    * simultaneous merge PHIs. Allowed within full occupancy (0 extra live),
    * rejected when live pressure already exceeds max_occ_regs (56 live = 112h). */
   for (unsigned high_pressure = 0; high_pressure < 2; ++high_pressure) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         high_pressure ? "zp_cluster_pressure_reject"
                       : "zp_cluster_pressure_low_ok");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

      nir_def *live[56];
      if (high_pressure) {
         for (unsigned i = 0; i < 56; ++i)
            live[i] = nir_imul_imm(&b, x, 5 + 2 * i);
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      const uint32_t offsets[6] = {0x100u, 0x102u, 0x104u,
                                   0x106u, 0x108u, 0x10au};
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *idx =
            nir_imadshl_agx(&b, x, nir_imm_int(&b, 6u),
                            nir_imm_int(&b, offsets[i]), nir_imm_int(&b, 0u));
         nir_def *ptr =
            emit_zp_mux_split(&b, nir_ult(&b, idx, limit), base_lo, base_hi);
         nir_def *v =
            emit_load_const_vec(&b, 3, ptr, nir_imm_int(&b, i * 3u), access,
                                NULL);
         acc = nir_ffma(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), acc);
         acc = nir_fadd(&b, acc, nir_channel(&b, v, 2));
      }

      if (high_pressure) {
         nir_def *sum = nir_imm_int(&b, 0);
         for (unsigned i = 0; i < 56; ++i)
            sum = nir_ixor(&b, sum, live[i]);
         acc = nir_fadd(&b, acc, nir_u2f32(&b, sum));
      }
      emit_out_store(&b, acc, x);

      nir_validate_shader(b.shader, "before zp cluster pressure");
      const bool progress = agx_nir_opt_ubo_zero_page_clusters(b.shader);
      nir_validate_shader(b.shader, "after zp cluster pressure");

      if (high_pressure) {
         EXPECT_FALSE(progress);
         EXPECT_EQ(find_first_if(b.impl), nullptr);
      } else {
         EXPECT_TRUE(progress);
         EXPECT_NE(find_first_if(b.impl), nullptr);
      }
      ralloc_free(b.shader);
   }

   /* Above max_occ_regs (54 live = 108h), a cluster whose collapsed diamond
    * peak does not exceed orig_span_peak still collapses cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "zp_cluster_high_pressure_no_increase_ok");

      nir_def *base_lo = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *base_hi = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *limit = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *idx = nir_load_local_invocation_index(&b);

      nir_def *live[54];
      for (unsigned i = 0; i < 54; ++i)
         live[i] = nir_imul_imm(&b, idx, 7 + 2 * i);

      nir_def *p0 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x20u), limit), base_lo, base_hi);
      nir_def *d0 =
         emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);

      /* 8 temporary values inside the span raise orig_span_peak (~128h) well
       * above the collapsed diamond peak (~118h). */
      nir_def *tmp[8];
      for (unsigned i = 0; i < 8; ++i)
         tmp[i] = nir_imul_imm(&b, d0, 101 + 2 * i);
      nir_def *tsum = tmp[0];
      for (unsigned i = 1; i < 8; ++i)
         tsum = nir_ixor(&b, tsum, tmp[i]);

      nir_def *p1 = emit_zp_mux_split(
         &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x24u), limit), base_lo, base_hi);
      nir_def *d1 =
         emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);

      nir_def *sum = nir_iadd(&b, tsum, d1);
      for (unsigned i = 0; i < 54; ++i)
         sum = nir_ixor(&b, sum, live[i]);
      emit_out_store(&b, sum, idx);

      nir_validate_shader(b.shader, "before zp cluster no increase");
      EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
      nir_validate_shader(b.shader, "after zp cluster no increase");
      EXPECT_NE(find_first_if(b.impl), nullptr);
      ralloc_free(b.shader);
   }
}

TEST_F(UboZeroPageAndPostdomHoist, ClusterCollapseFreshAndMultiClusterMetadata)
{
   /* Freshly built single-block shader with NO prior nir_validate_shader() or
    * nir_index_blocks() (impl->num_blocks == 0) containing two independent
    * dynamic clusters so collapse #1 splits the CFG and invalidates metadata
    * before collapse #2 recomputes liveness. Exercises nir_metadata_block_index
    * requirement in both debug and NDEBUG builds. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "zp_cluster_fresh_multi");

   nir_def *base0_lo = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *base0_hi = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *limit0 = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *base1_lo = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *base1_hi = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *limit1 = agx_test_load_preamble(&b, 1, 32, 10);
   nir_def *idx = nir_load_local_invocation_index(&b);
   const unsigned access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;

   nir_def *p0 = emit_zp_mux_split(
      &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x20u), limit0), base0_lo,
      base0_hi);
   nir_def *p1 = emit_zp_mux_split(
      &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x24u), limit0), base0_lo,
      base0_hi);
   nir_def *d0 =
      emit_load_const_vec(&b, 1, p0, nir_imm_int(&b, 0u), access, NULL);
   nir_def *d1 =
      emit_load_const_vec(&b, 1, p1, nir_imm_int(&b, 1u), access, NULL);

   nir_def *q0 = emit_zp_mux_split(
      &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x40u), limit1), base1_lo,
      base1_hi);
   nir_def *q1 = emit_zp_mux_split(
      &b, nir_ult(&b, nir_iadd_imm(&b, idx, 0x44u), limit1), base1_lo,
      base1_hi);
   nir_def *e0 =
      emit_load_const_vec(&b, 1, q0, nir_imm_int(&b, 2u), access, NULL);
   nir_def *e1 =
      emit_load_const_vec(&b, 1, q1, nir_imm_int(&b, 3u), access, NULL);

   emit_out_store(&b, nir_iadd(&b, nir_iadd(&b, d0, d1), nir_iadd(&b, e0, e1)),
                  idx);

   ASSERT_EQ(b.impl->num_blocks, 0u);
   ASSERT_EQ(b.impl->valid_metadata, nir_metadata_none);
   EXPECT_TRUE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   nir_validate_shader(b.shader, "after zp_cluster_fresh_multi");

   unsigned num_ifs = 0;
   foreach_list_typed(nir_cf_node, n, node, &b.impl->body) {
      if (n->type == nir_cf_node_if)
         num_ifs++;
   }
   EXPECT_EQ(num_ifs, 2u);
   EXPECT_FALSE(agx_nir_opt_ubo_zero_page_clusters(b.shader));
   ralloc_free(b.shader);
}

} /* namespace */
