/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class AgxCseGuardedIfs : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_alu_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_ifs_in_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_ifs_in_list(&nif->then_list) +
              count_ifs_in_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_list(&loop->body) +
              count_ifs_in_list(&loop->continue_list);
      }
   }
   return n;
}

static unsigned
count_ifs(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      n += count_ifs_in_list(&impl->body);
   }
   return n;
}

struct diamond_out {
   nir_def *valid;
   nir_def *page;
};

static struct diamond_out
emit_page_lookup_diamond(nir_builder *b, nir_def *cond, nir_def *table,
                         nir_def *base, nir_def *off, nir_def *limit,
                         enum gl_access_qualifier access,
                         bool swap_add = false, bool inline_limit = false)
{
   nir_def *valid_then = NULL;
   nir_def *page_then = NULL;
   nir_def *valid_else = NULL;
   nir_def *page_else = NULL;

   nir_push_if(b, cond);
   {
      nir_def *idx = swap_add ? nir_iadd(b, off, base) : nir_iadd(b, base, off);
      nir_def *loaded =
         nir_load_agx(b, 1, 32, table, idx, .access = access, .base = 0,
                      .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *lim = inline_limit ? nir_imm_int(b, 2048) : limit;
      valid_then = nir_ult(b, loaded, lim);
      page_then = nir_bcsel(b, valid_then, loaded, nir_imm_int(b, 0));
   }
   nir_push_else(b, NULL);
   {
      valid_else = nir_imm_false(b);
      page_else = nir_imm_int(b, 0);
   }
   nir_pop_if(b, NULL);

   nir_def *valid = nir_if_phi(b, valid_then, valid_else);
   nir_def *page = nir_if_phi(b, page_then, page_else);
   return (struct diamond_out){valid, page};
}

TEST_F(AgxCseGuardedIfs, CseAcrossSharedStoreAndBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "cse_shared_barrier");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_int(&b, 2048);
   nir_def *cond = nir_ult(&b, off, limit);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   struct diamond_out d1 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);

   nir_store_shared(&b, d1.page, nir_imm_int(&b, 0));
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   struct diamond_out d2 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);

   nir_def *sum = nir_iadd(&b, d1.page, d2.page);
   nir_def *sel = nir_bcsel(&b, nir_iand(&b, d1.valid, d2.valid), sum,
                            nir_imm_int(&b, 0));
   nir_store_agx(&b, sel, out_ptr, off, .format = PIPE_FORMAT_R32_UINT);

   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);
   EXPECT_EQ(count_ifs(b.shader), 2u);

   EXPECT_TRUE(agx_nir_opt_cse_guarded_ifs(b.shader));
   nir_opt_dce(b.shader);
   nir_opt_dead_cf(b.shader);
   nir_validate_shader(b.shader, "after cse_guarded_ifs");

   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
   EXPECT_EQ(count_ifs(b.shader), 1u);

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, CseDominatorIntoNestedIf)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "cse_nested_if");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_int(&b, 2048);
   nir_def *cond = nir_ult(&b, off, limit);
   nir_def *outer_cond = nir_ult(&b, base, limit);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   struct diamond_out d1 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);

   nir_push_if(&b, outer_cond);
   {
      struct diamond_out d2 = emit_page_lookup_diamond(
         &b, cond, table, base, off, limit, ro, true, true);
      nir_store_agx(&b, nir_iadd(&b, d1.page, d2.page), out_ptr, off,
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);
   EXPECT_TRUE(agx_nir_opt_cse_guarded_ifs(b.shader));
   nir_opt_dce(b.shader);
   nir_opt_dead_cf(b.shader);
   nir_validate_shader(b.shader, "after nested cse_guarded_ifs");

   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
   EXPECT_EQ(count_ifs(b.shader), 2u); /* dominating diamond + outer_cond */

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, NoCseAcrossGlobalStore)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "no_cse_global_store");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_int(&b, 2048);
   nir_def *cond = nir_ult(&b, off, limit);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   struct diamond_out d1 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);
   nir_store_agx(&b, d1.page, out_ptr, off, .format = PIPE_FORMAT_R32_UINT);
   struct diamond_out d2 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);
   nir_store_agx(&b, nir_iadd(&b, d1.page, d2.page), out_ptr,
                 nir_iadd_imm(&b, off, 1), .format = PIPE_FORMAT_R32_UINT);

   EXPECT_FALSE(agx_nir_opt_cse_guarded_ifs(b.shader));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, NoCseAcrossGlobalBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "no_cse_global_barrier");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_int(&b, 2048);
   nir_def *cond = nir_ult(&b, off, limit);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   struct diamond_out d1 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_ssbo);
   struct diamond_out d2 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);
   nir_store_agx(&b, nir_iadd(&b, d1.page, d2.page), out_ptr, off,
                 .format = PIPE_FORMAT_R32_UINT);

   EXPECT_FALSE(agx_nir_opt_cse_guarded_ifs(b.shader));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, NoCseAcrossLoopWithExternalStore)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "no_cse_loop_store");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_local_invocation_index(&b);
   nir_def *limit = nir_imm_int(&b, 2048);
   nir_def *cond = nir_ult(&b, off, limit);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   struct diamond_out d1 =
      emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);

   nir_loop *loop = nir_push_loop(&b);
   {
      struct diamond_out d2 =
         emit_page_lookup_diamond(&b, cond, table, base, off, limit, ro);
      nir_store_agx(&b, nir_iadd(&b, d1.page, d2.page), out_ptr, off,
                    .format = PIPE_FORMAT_R32_UINT);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, loop);

   EXPECT_FALSE(agx_nir_opt_cse_guarded_ifs(b.shader));
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, NoCseUnsafeLoadAccess)
{
   const enum gl_access_qualifier bad_accesses[] = {
      ACCESS_CAN_REORDER,
      ACCESS_NON_WRITEABLE,
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_VOLATILE),
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_COHERENT),
   };

   for (enum gl_access_qualifier acc : bad_accesses) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "no_cse_bad_access");
      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *base = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *off = nir_load_local_invocation_index(&b);
      nir_def *limit = nir_imm_int(&b, 2048);
      nir_def *cond = nir_ult(&b, off, limit);

      struct diamond_out d1 =
         emit_page_lookup_diamond(&b, cond, table, base, off, limit, acc);
      struct diamond_out d2 =
         emit_page_lookup_diamond(&b, cond, table, base, off, limit, acc);
      nir_store_agx(&b, nir_iadd(&b, d1.page, d2.page), out_ptr, off,
                    .format = PIPE_FORMAT_R32_UINT);

      EXPECT_FALSE(agx_nir_opt_cse_guarded_ifs(b.shader));
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 2u);
      ralloc_free(b.shader);
   }
}

TEST_F(AgxCseGuardedIfs, HoistSiblingIfMaximalPureAluRoot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "hoist_sibling_alu");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *page = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 5);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *row_off = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *cond = nir_ult(&b, lane, nir_imm_int(&b, 32));

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *acc = zero;
   for (unsigned k = 0; k < 3; k++) {
      nir_def *val_then = NULL;
      nir_push_if(&b, cond);
      {
         nir_def *a = nir_ushr_imm(&b, lane, 3);
         nir_def *ab = nir_iadd(&b, a, row_off);
         nir_def *ps = nir_imul(&b, page, stride);
         nir_def *ps_s = nir_ushr_imm(&b, ps, 2);
         nir_def *base_idx = nir_iadd(&b, ab, ps_s);
         nir_def *elem_idx = nir_iadd_imm(&b, base_idx, k * 4);
         val_then = nir_load_agx(&b, 1, 32, ptr, elem_idx, .access = ro,
                                 .format = PIPE_FORMAT_R32_UINT);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *v = nir_if_phi(&b, val_then, zero);
      acc = nir_iadd(&b, acc, v);
   }

   nir_store_agx(&b, acc, out_ptr, lane, .format = PIPE_FORMAT_R32_UINT);

   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 3u);
   EXPECT_TRUE(agx_nir_opt_hoist_sibling_if_alu(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after hoist_sibling_if_alu");

   /* Maximal shared root hoisted once before first sibling if; all 3 copies
    * of the 5-op base expression collapse to 1. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ushr), 2u);

   ralloc_free(b.shader);
}

TEST_F(AgxCseGuardedIfs, NoHoistSiblingIfDivOrSmallTree)
{
   /* Case 1: udiv must never be speculated out of guarded ifs. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "no_hoist_udiv");
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *d = nir_load_preamble(&b, 1, 32, .base = 5);
      nir_def *cond = nir_ine_imm(&b, d, 0);

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *acc = zero;
      for (unsigned k = 0; k < 5; k++) {
         nir_def *v = NULL;
         nir_push_if(&b, cond);
         {
            nir_def *q = nir_udiv(&b, x, d);
            v = nir_iadd_imm(&b, q, k);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         acc = nir_iadd(&b, acc, nir_if_phi(&b, v, zero));
      }
      nir_store_agx(&b, acc, out_ptr, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);

      EXPECT_FALSE(agx_nir_opt_hoist_sibling_if_alu(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_udiv), 5u);
      ralloc_free(b.shader);
   }

   /* Case 2: 2 sibling ifs with 2-op chain (score = 2 < 4) must not hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "no_hoist_small");
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 3);
      nir_def *cond = nir_ult(&b, x, y);

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *acc = zero;
      for (unsigned k = 0; k < 2; k++) {
         nir_def *v = NULL;
         nir_push_if(&b, cond);
         {
            nir_def *t = nir_iadd(&b, x, y);
            nir_def *s = nir_ushr_imm(&b, t, 2);
            v = nir_iadd_imm(&b, s, k);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         acc = nir_iadd(&b, acc, nir_if_phi(&b, v, zero));
      }
      nir_store_agx(&b, acc, out_ptr, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);

      EXPECT_FALSE(agx_nir_opt_hoist_sibling_if_alu(b.shader));
      ralloc_free(b.shader);
   }
}

TEST_F(AgxCseGuardedIfs, NoHoistSiblingIfVectorInputScalarOutput)
{
   /* Case 1: fdot3 (scalar output, 3-component vector inputs) must not be
    * hoisted or keyed using only swizzle[0]. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "no_hoist_fdot3");
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *v0 = nir_load_preamble(&b, 3, 32, .base = 2);
      nir_def *v1 = nir_load_preamble(&b, 3, 32, .base = 5);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ult(&b, lane, nir_imm_int(&b, 32));

      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *acc = zero;
      for (unsigned k = 0; k < 5; k++) {
         nir_def *v = NULL;
         nir_push_if(&b, cond);
         {
            nir_def *d = nir_fdot3(&b, v0, v1);
            v = nir_fadd_imm(&b, d, (double)k);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         acc = nir_fadd(&b, acc, nir_if_phi(&b, v, zero));
      }
      nir_store_agx(&b, acc, out_ptr, lane, .format = PIPE_FORMAT_R32_FLOAT);

      EXPECT_FALSE(agx_nir_opt_hoist_sibling_if_alu(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fdot3), 5u);
      nir_validate_shader(b.shader, "after no_hoist_fdot3");
      ralloc_free(b.shader);
   }

   /* Case 2: pack_32_2x16 (scalar 32-bit output, vec2 16-bit input) must not
    * be hoisted with truncated swizzle[0]. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "no_hoist_pack_32_2x16");
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *pair = nir_load_preamble(&b, 2, 16, .base = 2);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ult(&b, lane, nir_imm_int(&b, 32));

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *acc = zero;
      for (unsigned k = 0; k < 5; k++) {
         nir_def *v = NULL;
         nir_push_if(&b, cond);
         {
            nir_def *p = nir_pack_32_2x16(&b, pair);
            v = nir_iadd_imm(&b, p, k);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         acc = nir_iadd(&b, acc, nir_if_phi(&b, v, zero));
      }
      nir_store_agx(&b, acc, out_ptr, lane, .format = PIPE_FORMAT_R32_UINT);

      EXPECT_FALSE(agx_nir_opt_hoist_sibling_if_alu(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_pack_32_2x16), 5u);
      nir_validate_shader(b.shader, "after no_hoist_pack_32_2x16");
      ralloc_free(b.shader);
   }
}

} // namespace
