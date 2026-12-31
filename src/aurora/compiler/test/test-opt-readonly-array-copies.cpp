/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class AgxOptReadonlyArrayCopies : public ::testing::Test {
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
count_deref_mode_loads(nir_shader *nir, nir_variable_mode mode)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intrin->src[0]);
            if (d && nir_deref_mode_is(d, mode))
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_temp_vars(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_function_temp_variable(var, impl) {
         (void)var;
         n++;
      }
   }
   return n;
}

static nir_deref_instr *
build_ubo_array_deref(nir_builder *b, const struct glsl_type *arr_type,
                      nir_variable_mode mode = nir_var_mem_ubo,
                      int base_reg = 0)
{
   nir_def *desc = nir_load_preamble(b, 1, 64, .base = base_reg);
   return nir_build_deref_cast(b, desc, mode, arr_type, 0);
}

static nir_deref_instr *
build_bounded_ubo_array_deref(nir_builder *b, const struct glsl_type *arr_type,
                              int base_reg = 0)
{
   nir_def *desc = nir_load_preamble(b, 4, 32, .base = base_reg);
   return nir_build_deref_cast(b, desc, nir_var_mem_ubo, arr_type, 0);
}

static nir_intrinsic_instr *
find_single_mode_load(nir_shader *nir, nir_variable_mode mode)
{
   nir_intrinsic_instr *found = NULL;
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intrin->src[0]);
            if (d && nir_deref_mode_is(d, mode)) {
               found = intrin;
               count++;
            }
         }
      }
   }
   EXPECT_EQ(count, 1u);
   return found;
}

static nir_def *
strip_int_widening(nir_def *def)
{
   while (def && nir_def_is_alu(def)) {
      nir_alu_instr *alu = nir_def_as_alu(def);
      if (alu->op == nir_op_i2i64 || alu->op == nir_op_u2u64 ||
          alu->op == nir_op_mov) {
         def = alu->src[0].src.ssa;
         continue;
      }
      break;
   }
   return def;
}

/* Unwrap a deref chain back to expected_root, verifying exact array indices. */
static void
expect_deref_chain_1(nir_deref_instr *leaf, nir_deref_instr *expected_root,
                     nir_def *expected_idx0)
{
   ASSERT_NE(leaf, nullptr);
   EXPECT_EQ(leaf->deref_type, nir_deref_type_array);
   EXPECT_EQ(strip_int_widening(leaf->arr.index.ssa), expected_idx0);
   EXPECT_EQ(nir_deref_instr_parent(leaf), expected_root);
}

static void
expect_deref_chain_2_const_inner(nir_deref_instr *leaf,
                                 nir_deref_instr *expected_root,
                                 nir_def *expected_outer_idx,
                                 unsigned expected_inner_const)
{
   ASSERT_NE(leaf, nullptr);
   EXPECT_EQ(leaf->deref_type, nir_deref_type_array);
   ASSERT_TRUE(nir_src_is_const(leaf->arr.index));
   EXPECT_EQ(nir_src_as_uint(leaf->arr.index), expected_inner_const);

   nir_deref_instr *outer = nir_deref_instr_parent(leaf);
   ASSERT_NE(outer, nullptr);
   EXPECT_EQ(outer->deref_type, nir_deref_type_array);
   EXPECT_EQ(strip_int_widening(outer->arr.index.ssa), expected_outer_idx);
   EXPECT_EQ(nir_deref_instr_parent(outer), expected_root);
}

/* Minimal lowering of load_global_constant_bounded for standalone compiler
 * tests (mirrors hk_shader.c's lower_load_global_bounded() without pulling in
 * the Vulkan runtime). */
static bool
lower_bounded_global_const_for_test(nir_builder *b, nir_intrinsic_instr *intr,
                                    void *)
{
   if (intr->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = intr->src[0].ssa;
   nir_def *off = intr->src[1].ssa;
   nir_def *bound = intr->src[2].ssa;
   const unsigned size_B = intr->num_components * (intr->def.bit_size / 8);

   nir_def *in_bounds = nir_ult(b, nir_uadd_sat(b, off, nir_imm_int(b, size_B)),
                                nir_iadd_imm(b, bound, 1));
   nir_def *clamped_off = nir_bcsel(b, in_bounds, off, nir_imm_int(b, 0));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, clamped_off));
   nir_def *loaded = nir_load_global_constant(
      b, intr->num_components, intr->def.bit_size, addr,
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr));
   nir_def *zero = nir_imm_zero(b, intr->num_components, intr->def.bit_size);
   nir_def_replace(&intr->def, nir_bcsel(b, in_bounds, loaded, zero));
   return true;
}

TEST_F(AgxOptReadonlyArrayCopies, EliminatesScratchSizedUboCopyInLoop)
{
   /* Mirrors a 320 B (uvec4[20]) bounded 32x4 UBO array copied via deref_cast
    * into a function_temp parameter inside an outer loop and read dynamically
    * in both the outer loop and a nested inner loop. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "ubo_array_loop");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *ubo_arr_type = glsl_array_type(elem, 20, 16);
   const struct glsl_type *tmp_arr_type = glsl_array_type(elem, 20, 0);

   nir_variable *param =
      nir_local_variable_create(b.impl, tmp_arr_type, "param");
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_variable *acc = nir_local_variable_create(b.impl, elem, "acc");
   nir_store_var(&b, acc, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   nir_def *i_val = nir_load_var(&b, iv);
   nir_push_if(&b, nir_uge_imm(&b, i_val, 4));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_deref_instr *ubo_arr = build_bounded_ubo_array_deref(&b, ubo_arr_type);
   nir_deref_instr *tmp_var = nir_build_deref_var(&b, param);
   for (unsigned k = 0; k < 20; k++) {
      nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, ubo_arr, k));
      nir_store_deref(&b, nir_build_deref_array_imm(&b, tmp_var, k), v, 0xf);
   }

   /* Dynamic read in init_block after stores. */
   nir_def *idx0 = nir_imul_imm(&b, i_val, 5);
   nir_def *v0 = nir_load_deref(&b, nir_build_deref_array(&b, tmp_var, idx0));

   /* Dynamic read inside a nested loop dominated by init_block. */
   nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
   nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_def *j_val = nir_load_var(&b, jv);
   nir_push_if(&b, nir_uge_imm(&b, j_val, 4));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *idx1 = nir_iadd(&b, nir_iadd_imm(&b, idx0, 1), j_val);
   nir_def *v1 = nir_load_deref(&b, nir_build_deref_array(&b, tmp_var, idx1));
   nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), nir_iadd(&b, v0, v1)),
                 0xf);
   nir_store_var(&b, jv, nir_iadd_imm(&b, j_val, 1), 1);
   nir_pop_loop(&b, NULL);

   nir_store_var(&b, iv, nir_iadd_imm(&b, i_val, 1), 1);
   nir_pop_loop(&b, NULL);

   nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, lane, 4));
   nir_store_global(&b, nir_load_var(&b, acc), nir_iadd(&b, out_addr, off),
                    .align_mul = 16);

   nir_validate_shader(b.shader, "before");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_copy_prop(b.shader);
   ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
   nir_validate_shader(b.shader, "after");

   nir_opt_dce(b.shader);
   nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);

   /* Verify the exact rewritten load deref chains (both roots and indices). */
   expect_deref_chain_1(
      nir_src_as_deref(nir_def_as_intrinsic(v0)->src[0]), ubo_arr, idx0);
   expect_deref_chain_1(
      nir_src_as_deref(nir_def_as_intrinsic(v1)->src[0]), ubo_arr, idx1);

   /* All 20 temp stores and dead UBO loads disappear; only the 2 dynamic UBO
    * loads remain, and param is eliminated before scratch lowering. */
   EXPECT_EQ(count_deref_mode_loads(b.shader, nir_var_mem_ubo), 2u);
   EXPECT_FALSE(agx_nir_lower_indexed_temps(b.shader, true));
   EXPECT_EQ(b.shader->scratch_size, 0u);
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_store_scratch), 0u);
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_scratch), 0u);

   ralloc_free(b.shader);
}

TEST_F(AgxOptReadonlyArrayCopies, OutOfOrderMatrixWholeCopyAndChainedCopies)
{
   /* 1. Out-of-order element stores from constant buffer (uvec4[17], 272 B —
    * exact just-above-cutoff size) with scalar component read tmp[idx][2]. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "out_of_order_272B");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *const_arr = glsl_array_type(elem, 17, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 17, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_deref_instr *src =
         build_ubo_array_deref(&b, const_arr, nir_var_mem_constant);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      for (int k = 16; k >= 0; k--) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem_d = nir_build_deref_array(&b, dst, idx);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array_imm(&b, elem_d, 2));
      nir_intrinsic_instr *sg =
         nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                          .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_constant);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(ld->num_components, 4u);
      expect_deref_chain_1(nir_src_as_deref(ld->src[0]), src, idx);
      nir_scalar stored = nir_get_scalar(sg->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(stored));
      EXPECT_EQ(nir_scalar_alu_op(stored), nir_op_mov);
      nir_scalar ch = nir_scalar_chase_alu_src(stored, 0);
      EXPECT_EQ(ch.def, &ld->def);
      EXPECT_EQ(ch.comp, 2u);
      ralloc_free(b.shader);
   }

   /* 1b. Dynamic scalar component read tmp[idx][comp] from constant buffer
    * (not in nir_var_vec_indexable_modes) must lower to vector load + extract,
    * while UBO scalar component read tmp[idx][2] keeps the direct deref. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "const_dyn_comp_272B");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *const_arr = glsl_array_type(elem, 17, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 17, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_deref_instr *src =
         build_ubo_array_deref(&b, const_arr, nir_var_mem_constant);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      for (unsigned k = 0; k < 17; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *comp = nir_iand_imm(&b, idx, 3);
      nir_deref_instr *elem_d = nir_build_deref_array(&b, dst, idx);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, elem_d, comp));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_constant);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(ld->num_components, 4u);
      expect_deref_chain_1(nir_src_as_deref(ld->src[0]), src, idx);
      ralloc_free(b.shader);
   }

   /* 1c. Scalar component read tmp[idx][2] from UBO (in
    * nir_var_vec_indexable_modes) keeps the direct component deref. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ubo_comp_272B");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *ubo_arr = glsl_array_type(elem, 17, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 17, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      for (unsigned k = 0; k < 17; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem_d = nir_build_deref_array(&b, dst, idx);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array_imm(&b, elem_d, 2));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_ubo);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(&ld->def, val);
      expect_deref_chain_2_const_inner(nir_src_as_deref(ld->src[0]), src, idx,
                                       2u);
      ralloc_free(b.shader);
   }

   /* 2. Column-major mat4[5] (320 B) copied from UBO, reading mats[idx][3]. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mat4_array");
      const struct glsl_type *mat = glsl_matrix_type(GLSL_TYPE_FLOAT, 4, 4);
      const struct glsl_type *ubo_mat =
         glsl_get_explicit_std140_type(mat, false);
      const struct glsl_type *ubo_arr = glsl_array_type(ubo_mat, 5, 64);
      const struct glsl_type *tmp_arr = glsl_array_type(mat, 5, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "mats");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      for (unsigned m = 0; m < 5; m++) {
         nir_deref_instr *sm = nir_build_deref_array_imm(&b, src, m);
         nir_deref_instr *dm = nir_build_deref_array_imm(&b, dst, m);
         for (unsigned c = 0; c < 4; c++) {
            nir_def *col =
               nir_load_deref(&b, nir_build_deref_array_imm(&b, sm, c));
            nir_store_deref(&b, nir_build_deref_array_imm(&b, dm, c), col, 0xf);
         }
      }

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_deref_instr *dm = nir_build_deref_array(&b, dst, idx);
      nir_def *col = nir_load_deref(&b, nir_build_deref_array_imm(&b, dm, 3));
      nir_store_global(&b, col, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_ubo);
      ASSERT_NE(ld, nullptr);
      EXPECT_EQ(&ld->def, col);
      expect_deref_chain_2_const_inner(nir_src_as_deref(ld->src[0]), src, idx,
                                       3u);
      ralloc_free(b.shader);
   }

   /* 3. Whole-array wildcard copy_deref(&dst[*], &src[*]) from constant. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wildcard_copy");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      const struct glsl_type *const_arr = glsl_array_type(elem, 20, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 20, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_deref_instr *src =
         build_ubo_array_deref(&b, const_arr, nir_var_mem_constant);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      nir_copy_deref(&b, nir_build_deref_array_wildcard(&b, dst),
                     nir_build_deref_array_wildcard(&b, src));

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_constant);
      ASSERT_NE(ld, nullptr);
      expect_deref_chain_1(nir_src_as_deref(ld->src[0]), src, idx);
      ralloc_free(b.shader);
   }

   /* 4. Direct whole-array copy_deref(&dst, &src) without wildcards. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "direct_whole_copy");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      const struct glsl_type *ubo_arr = glsl_array_type(elem, 20, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 20, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      nir_copy_deref(&b, dst, src);

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_ubo);
      ASSERT_NE(ld, nullptr);
      expect_deref_chain_1(nir_src_as_deref(ld->src[0]), src, idx);
      ralloc_free(b.shader);
   }

   /* 5. Two candidates sharing one source deref (both promoted, src alive). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared_src");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *ubo_arr = glsl_array_type(elem, 20, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 20, 0);

      nir_variable *tmp_a = nir_local_variable_create(b.impl, tmp_arr, "a");
      nir_variable *tmp_b = nir_local_variable_create(b.impl, tmp_arr, "b");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr);
      nir_deref_instr *dst_a = nir_build_deref_var(&b, tmp_a);
      nir_deref_instr *dst_b = nir_build_deref_var(&b, tmp_b);

      for (unsigned k = 0; k < 20; k++) {
         nir_def *va = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst_a, k), va, 0xf);
         nir_def *vb = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst_b, k), vb, 0xf);
      }

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *idx_a = nir_umod_imm(&b, lane, 20);
      nir_def *idx_b = nir_umod_imm(&b, nir_iadd_imm(&b, lane, 1), 20);
      nir_def *va = nir_load_deref(&b, nir_build_deref_array(&b, dst_a, idx_a));
      nir_def *vb = nir_load_deref(&b, nir_build_deref_array(&b, dst_b, idx_b));
      nir_store_global(&b, nir_iadd(&b, va, vb),
                       nir_load_preamble(&b, 1, 64, .base = 4), .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);
      EXPECT_EQ(count_deref_mode_loads(b.shader, nir_var_mem_ubo), 2u);
      expect_deref_chain_1(
         nir_src_as_deref(nir_def_as_intrinsic(va)->src[0]), src, idx_a);
      expect_deref_chain_1(
         nir_src_as_deref(nir_def_as_intrinsic(vb)->src[0]), src, idx_b);
      ralloc_free(b.shader);
   }

   /* 6. Chained element-wise copies UBO -> A -> B (both promoted via
    * fixed-point iteration). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "chained_ubo_a_b");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *ubo_arr = glsl_array_type(elem, 20, 16);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 20, 0);

      nir_variable *tmp_a = nir_local_variable_create(b.impl, tmp_arr, "a");
      nir_variable *tmp_b = nir_local_variable_create(b.impl, tmp_arr, "b");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr);
      nir_deref_instr *dst_a = nir_build_deref_var(&b, tmp_a);
      nir_deref_instr *dst_b = nir_build_deref_var(&b, tmp_b);

      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst_a, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *idx_a = nir_umod_imm(&b, lane, 20);
      nir_def *va = nir_load_deref(&b, nir_build_deref_array(&b, dst_a, idx_a));

      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, dst_a, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst_b, k), v, 0xf);
      }
      nir_def *idx_b = nir_umod_imm(&b, nir_iadd_imm(&b, lane, 3), 20);
      nir_def *vb = nir_load_deref(&b, nir_build_deref_array(&b, dst_b, idx_b));
      nir_store_global(&b, nir_iadd(&b, va, vb),
                       nir_load_preamble(&b, 1, 64, .base = 4), .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);
      EXPECT_EQ(count_temp_vars(b.shader), 0u);
      EXPECT_EQ(count_deref_mode_loads(b.shader, nir_var_mem_ubo), 2u);
      expect_deref_chain_1(
         nir_src_as_deref(nir_def_as_intrinsic(va)->src[0]), src, idx_a);
      expect_deref_chain_1(
         nir_src_as_deref(nir_def_as_intrinsic(vb)->src[0]), src, idx_b);
      ralloc_free(b.shader);
   }

   /* 7. Loop-variant source ubo.s[i].arr with dynamic load after the loop:
    * src_arr dominates init_block which dominates the post-loop load, so the
    * last iteration's src_arr still matches the last iteration's copy. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop_variant_src");
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *inner_arr = glsl_array_type(elem, 20, 16);
      const struct glsl_type *outer_arr = glsl_array_type(inner_arr, 4, 320);
      const struct glsl_type *tmp_arr = glsl_array_type(elem, 20, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr, "tmp");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_deref_instr *ubo_outer = build_ubo_array_deref(&b, outer_arr);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      nir_push_loop(&b);
      nir_def *i_val = nir_load_var(&b, iv);
      nir_deref_instr *src_i =
         nir_build_deref_array(&b, ubo_outer, nir_u2u64(&b, i_val));
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src_i, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *next_i = nir_iadd_imm(&b, i_val, 1);
      nir_store_var(&b, iv, next_i, 1);
      nir_push_if(&b, nir_uge_imm(&b, next_i, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      ASSERT_TRUE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_remove_dead_variables(b.shader, nir_var_function_temp, NULL);

      nir_intrinsic_instr *ld =
         find_single_mode_load(b.shader, nir_var_mem_ubo);
      ASSERT_NE(ld, nullptr);
      expect_deref_chain_1(nir_src_as_deref(ld->src[0]), src_i, idx);
      ralloc_free(b.shader);
   }
}

TEST_F(AgxOptReadonlyArrayCopies, ContrastingSmallAndBoundedLoopWorkloads)
{
   /* 1. Arrays at or below AGX_SCRATCH_ARRAY_THRESHOLD_B (256 B) stay on the
    * csel-over-uniform-registers ladder. */
   const unsigned small_lens[] = {4, 16};
   for (unsigned len : small_lens) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "small_ubo_%u", len);
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      const struct glsl_type *ubo_arr_t = glsl_array_type(elem, len, 16);
      const struct glsl_type *tmp_arr_t = glsl_array_type(elem, len, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);

      for (unsigned k = 0; k < len; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }

      nir_def *idx = nir_iand_imm(&b, nir_load_local_invocation_index(&b),
                                  len - 1);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader)) << "len=" << len;
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(count_deref_mode_loads(b.shader, nir_var_mem_ubo), len);
      EXPECT_EQ(count_deref_mode_loads(b.shader, nir_var_function_temp), 1u);
      ralloc_free(b.shader);
   }

   /* 2. Contrasting bounded-UBO loser: 320 B (uvec4[20]) array copied ONCE
    * outside a hot loop (init_depth == 0) and read dynamically 1, 4, or 16
    * times per iteration inside the loop (load_depth == 1).
    * - 32x4 UBO (may lower to 64bit_bounded_global): MUST reject so per-load
    *   bounds checks never slow down the hot loop.
    * - 64x1 UBO (64bit_global, unbounded): MUST promote because device_load is
    *   strictly cheaper per iteration than stack_load. */
   const unsigned load_counts[] = {1, 4, 16};
   for (unsigned n_loads : load_counts) {
      for (bool bounded : {true, false}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "b2_loads_%u_%s", n_loads,
            bounded ? "bounded" : "global64");
         const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
         const struct glsl_type *ubo_arr_t = glsl_array_type(elem, 20, 16);
         const struct glsl_type *tmp_arr_t = glsl_array_type(elem, 20, 0);

         nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
         nir_variable *acc = nir_local_variable_create(b.impl, elem, "acc");
         nir_variable *iv =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i");
         nir_store_var(&b, acc, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
         nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

         nir_deref_instr *src = bounded
                                   ? build_bounded_ubo_array_deref(&b, ubo_arr_t)
                                   : build_ubo_array_deref(&b, ubo_arr_t);
         nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
         for (unsigned k = 0; k < 20; k++) {
            nir_def *v =
               nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
            nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
         }

         nir_def *lane = nir_load_local_invocation_index(&b);
         nir_def *trips = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_push_loop(&b);
         nir_def *i_val = nir_load_var(&b, iv);
         nir_push_if(&b, nir_uge(&b, i_val, trips));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *sum = nir_load_var(&b, acc);
         for (unsigned l = 0; l < n_loads; l++) {
            nir_def *idx =
               nir_umod_imm(&b, nir_iadd_imm(&b, nir_iadd(&b, lane, i_val), l),
                            20);
            nir_def *v =
               nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
            sum = nir_iadd(&b, sum, v);
         }
         nir_store_var(&b, acc, sum, 0xf);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i_val, 1), 1);
         nir_pop_loop(&b, NULL);

         nir_store_global(&b, nir_load_var(&b, acc),
                          nir_load_preamble(&b, 1, 64, .base = 4),
                          .align_mul = 16);

         nir_validate_shader(b.shader, "before");
         nir_lower_vars_to_ssa(b.shader);
         nir_opt_copy_prop(b.shader);
         bool changed = agx_nir_opt_readonly_array_copies(b.shader);
         nir_validate_shader(b.shader, "after");
         EXPECT_EQ(changed, !bounded)
            << "n_loads=" << n_loads << " bounded=" << bounded;
         ralloc_free(b.shader);
      }
   }

   /* 3. Bounded-UBO fan-out cutoff at same depth (depth 0): 10 dynamic loads
    * on a 20-element array passes (10 * 2 <= 20), while 11 is rejected. */
   for (unsigned n_loads : {10u, 11u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bounded_fanout_%u", n_loads);
      const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
      const struct glsl_type *ubo_arr_t = glsl_array_type(elem, 20, 16);
      const struct glsl_type *tmp_arr_t = glsl_array_type(elem, 20, 0);

      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_bounded_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *sum = nir_imm_ivec4(&b, 0, 0, 0, 0);
      for (unsigned l = 0; l < n_loads; l++) {
         nir_def *idx = nir_umod_imm(&b, nir_iadd_imm(&b, lane, l), 20);
         sum = nir_iadd(&b, sum,
                        nir_load_deref(&b, nir_build_deref_array(&b, dst, idx)));
      }
      nir_store_global(&b, sum, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);

      EXPECT_EQ(agx_nir_opt_readonly_array_copies(b.shader), n_loads <= 10u)
         << "n_loads=" << n_loads;
      ralloc_free(b.shader);
   }
}

TEST_F(AgxOptReadonlyArrayCopies, BoundedNestedAndSiblingLoopCutoffs)
{
   const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *ubo_arr_t = glsl_array_type(elem, 20, 16);
   const struct glsl_type *tmp_arr_t = glsl_array_type(elem, 20, 0);

   /* Helper: copy bounded 32x4 UBO uvec4[20] into local tmp inside an outer
    * loop (init_depth == 1), then read dynamically inside a nested inner loop. */
   auto run_nested_case = [&](const char *name, unsigned inner_trips,
                              unsigned n_inner_loads, bool dynamic_trips,
                              bool monotonic_scan, bool add_outer_load) -> bool {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      nir_variable *param = nir_local_variable_create(b.impl, tmp_arr_t, "param");
      nir_variable *acc = nir_local_variable_create(b.impl, elem, "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
      nir_store_var(&b, acc, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *dyn_limit = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_push_loop(&b);
      nir_def *i_val = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i_val, 2));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_deref_instr *src = build_bounded_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, param);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }

      nir_def *base = nir_imul_imm(&b, i_val, 5);
      if (add_outer_load) {
         nir_def *hdr = nir_load_deref(&b, nir_build_deref_array(&b, dst, base));
         nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), hdr), 0xf);
      }

      nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *j_val = nir_load_var(&b, jv);
      nir_def *cond = dynamic_trips ? nir_uge(&b, j_val, dyn_limit)
                                    : nir_uge_imm(&b, j_val, inner_trips);
      nir_push_if(&b, cond);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sum = nir_load_var(&b, acc);
      for (unsigned l = 0; l < n_inner_loads; l++) {
         nir_def *idx;
         if (monotonic_scan) {
            nir_def *off = nir_udiv_imm(&b, j_val, 2);
            idx = nir_iadd(&b, nir_iadd_imm(&b, base, 1 + l), off);
         } else {
            idx = nir_umod_imm(&b, nir_iadd_imm(&b, nir_iadd(&b, lane, j_val), l),
                               20);
         }
         sum = nir_iadd(&b, sum,
                        nir_load_deref(&b, nir_build_deref_array(&b, dst, idx)));
      }
      nir_store_var(&b, acc, sum, 0xf);
      nir_store_var(&b, jv, nir_iadd_imm(&b, j_val, monotonic_scan ? 2 : 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, iv, nir_iadd_imm(&b, i_val, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_copy_prop(b.shader);
      bool changed = agx_nir_opt_readonly_array_copies(b.shader);
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
      return changed;
   };

   /* 1. Nested static-trip cutoff (20 leaves -> static cap = 10 weighted loads):
    *    - 4-trip inner loop: 2 loads/iter (8 <= 10) passes; 3 loads/iter (12 > 10) rejects.
    *    - 10-trip inner loop: 1 load/iter (10 <= 10) passes; 11-trip (11 > 10) rejects.
    *    - 2-trip outer around 64-trip inner: 1 load/iter (64 > 10) rejects. */
   EXPECT_TRUE(run_nested_case("nested_4t_2l", 4, 2, false, false, false));
   EXPECT_FALSE(run_nested_case("nested_4t_3l", 4, 3, false, false, false));
   EXPECT_TRUE(run_nested_case("nested_10t_1l", 10, 1, false, false, false));
   EXPECT_FALSE(run_nested_case("nested_11t_1l", 11, 1, false, false, false));
   EXPECT_FALSE(run_nested_case("nested_64t_1l", 64, 1, false, false, false));

   /* 2. Nested unknown-trip inner loop:
    *    - Wraparound (% 20) dynamic index must reject even with 1 load.
    *    - Strictly monotonic linear scan param[i*5 + 1 + j/2] (Hi-Z shape)
    *      passes with 1 scan load + 1 outer load, and rejects with 2 scan loads. */
   EXPECT_FALSE(run_nested_case("nested_dyn_wrap", 0, 1, true, false, false));
   EXPECT_TRUE(run_nested_case("nested_dyn_scan_1l", 0, 1, true, true, true));
   EXPECT_FALSE(run_nested_case("nested_dyn_scan_2l", 0, 2, true, true, false));

   /* 3. Sibling loops at the same depth (copy in loop A, loads in later loop B):
    *    loop_depth matches (both depth 1), but load_loop != init_loop so loop B
    *    must be treated as an extra loop, NOT same-loop. */
   auto run_sibling_case = [&](const char *name, unsigned b_trips,
                               unsigned n_loads, bool dynamic_trips,
                               bool monotonic_idx) -> bool {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      nir_variable *param = nir_local_variable_create(b.impl, tmp_arr_t, "param");
      nir_variable *acc = nir_local_variable_create(b.impl, elem, "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
      nir_store_var(&b, acc, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *dyn_limit = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_deref_instr *src = build_bounded_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, param);

      /* Loop A (do-while so init_block strictly dominates Loop B). */
      nir_push_loop(&b);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *next_i = nir_iadd_imm(&b, nir_load_var(&b, iv), 1);
      nir_store_var(&b, iv, next_i, 1);
      nir_push_if(&b, nir_uge_imm(&b, next_i, 2));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);

      /* Sibling Loop B at the same depth (depth 1). */
      nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *j_val = nir_load_var(&b, jv);
      nir_def *cond = dynamic_trips ? nir_uge(&b, j_val, dyn_limit)
                                    : nir_uge_imm(&b, j_val, b_trips);
      nir_push_if(&b, cond);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sum = nir_load_var(&b, acc);
      for (unsigned l = 0; l < n_loads; l++) {
         nir_def *idx =
            monotonic_idx
               ? j_val
               : nir_umod_imm(&b, nir_iadd_imm(&b, nir_iadd(&b, lane, j_val), l),
                              20);
         sum = nir_iadd(&b, sum,
                        nir_load_deref(&b, nir_build_deref_array(&b, dst, idx)));
      }
      nir_store_var(&b, acc, sum, 0xf);
      nir_store_var(&b, jv, nir_iadd_imm(&b, j_val, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_copy_prop(b.shader);
      bool changed = agx_nir_opt_readonly_array_copies(b.shader);
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
      return changed;
   };

   EXPECT_FALSE(run_sibling_case("sibling_dyn_wrap", 0, 1, true, false));
   EXPECT_FALSE(run_sibling_case("sibling_dyn_monotonic", 0, 1, true, true));
   EXPECT_FALSE(run_sibling_case("sibling_64t_1l", 64, 1, false, false));
   EXPECT_FALSE(run_sibling_case("sibling_2t_10l", 2, 10, false, false));
   EXPECT_FALSE(run_sibling_case("sibling_2t_6l", 2, 6, false, false));
   EXPECT_TRUE(run_sibling_case("sibling_2t_5l", 2, 5, false, false));

   /* 4. Doubly nested inner loop (init_depth == 1, load_depth == 3):
    *    2x2 = 4 trips passes; 4x4 = 16 trips (> 10) rejects. */
   for (unsigned trip : {2u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "doubly_nested_%u", trip);
      nir_variable *param = nir_local_variable_create(b.impl, tmp_arr_t, "param");
      nir_variable *acc = nir_local_variable_create(b.impl, elem, "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
      nir_variable *kv = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
      nir_store_var(&b, acc, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_push_loop(&b);
      nir_def *i_val = nir_load_var(&b, iv);
      nir_push_if(&b, nir_uge_imm(&b, i_val, 2));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_deref_instr *src = build_bounded_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, param);
      for (unsigned e = 0; e < 20; e++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, e));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, e), v, 0xf);
      }

      nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *j_val = nir_load_var(&b, jv);
      nir_push_if(&b, nir_uge_imm(&b, j_val, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *k_val = nir_load_var(&b, kv);
      nir_push_if(&b, nir_uge_imm(&b, k_val, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *idx =
         nir_umod_imm(&b, nir_iadd(&b, nir_iadd(&b, lane, j_val), k_val), 20);
      nir_def *v = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 0xf);
      nir_store_var(&b, kv, nir_iadd_imm(&b, k_val, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, jv, nir_iadd_imm(&b, j_val, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, iv, nir_iadd_imm(&b, i_val, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 16);

      nir_validate_shader(b.shader, "before");
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_copy_prop(b.shader);
      EXPECT_EQ(agx_nir_opt_readonly_array_copies(b.shader), trip == 2u)
         << "trip=" << trip;
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }
}

TEST_F(AgxOptReadonlyArrayCopies, SoundnessNegativeBoundaries)
{
   const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *ubo_arr_t = glsl_array_type(elem, 20, 16);
   const struct glsl_type *tmp_arr_t = glsl_array_type(elem, 20, 0);

   /* 1. Missing element (only 19 of 20 written). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_partial_init");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 19; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Overwritten element after copy. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_mutated");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, 3),
                      nir_imm_ivec4(&b, 1, 2, 3, 4), 0xf);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Non-dominating conditional copy (must not speculate UBO read). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_non_dom");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_pop_if(&b, NULL);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Load before all stores finish in init_block. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_early_load");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *early = NULL;
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
         if (k == 10)
            early = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      }
      nir_store_global(&b, early, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Mutable SSBO and unsupported push_const sources must be rejected. */
   for (nir_variable_mode bad_mode : {nir_var_mem_ssbo, nir_var_mem_push_const}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_bad_mode");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t, bad_mode);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 6. Permuted index mapping tmp[k] = ubo[19 - k]. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_permuted");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v =
            nir_load_deref(&b, nir_build_deref_array_imm(&b, src, 19 - k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 7. Row-major UBO matrix array must not be aliased to column-major temp. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_row_major");
      const struct glsl_type *mat = glsl_matrix_type(GLSL_TYPE_FLOAT, 4, 4);
      const struct glsl_type *ubo_mat =
         glsl_get_explicit_std140_type(mat, true /* row_major */);
      const struct glsl_type *ubo_mat_arr = glsl_array_type(ubo_mat, 5, 64);
      const struct glsl_type *tmp_mat_arr = glsl_array_type(mat, 5, 0);

      nir_variable *tmp =
         nir_local_variable_create(b.impl, tmp_mat_arr, "mats");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_mat_arr);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned m = 0; m < 5; m++) {
         nir_deref_instr *sm = nir_build_deref_array_imm(&b, src, m);
         nir_deref_instr *dm = nir_build_deref_array_imm(&b, dst, m);
         for (unsigned c = 0; c < 4; c++) {
            nir_def *col =
               nir_load_deref(&b, nir_build_deref_array_imm(&b, sm, c));
            nir_store_deref(&b, nir_build_deref_array_imm(&b, dm, c), col, 0xf);
         }
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_deref_instr *dm = nir_build_deref_array(&b, dst, lane);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array_imm(&b, dm, 0));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 8. Narrow 8-bit dynamic index into 64-bit UBO deref must not sign-extend. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_narrow_idx");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *idx8 = nir_u2u8(&b, nir_load_local_invocation_index(&b));
      nir_deref_instr *dst_narrow = nir_build_deref_var(&b, tmp);
      dst_narrow->def.bit_size = 8;
      nir_def *val =
         nir_load_deref(&b, nir_build_deref_array(&b, dst_narrow, idx8));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      nir_validate_shader(b.shader, "before");
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      nir_validate_shader(b.shader, "after");
      ralloc_free(b.shader);
   }

   /* 9. Two different UBO sources mixed into one local array must be rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_two_ubos");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src0 = build_ubo_array_deref(&b, ubo_arr_t, nir_var_mem_ubo, 0);
      nir_deref_instr *src1 = build_ubo_array_deref(&b, ubo_arr_t, nir_var_mem_ubo, 2);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_deref_instr *s = (k < 10) ? src0 : src1;
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, s, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 10. Second write from another block (even with matching source) must reject. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_second_block_write");
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, k));
         nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_def *v0 = nir_load_deref(&b, nir_build_deref_array_imm(&b, src, 0));
      nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, 0), v0, 0xf);
      nir_pop_if(&b, NULL);
      nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, lane));
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
      ralloc_free(b.shader);
   }

   /* 11. Volatile access on source load, temp store, or temp load must reject. */
   for (unsigned which = 0; which < 3; which++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_volatile_%u", which);
      nir_variable *tmp = nir_local_variable_create(b.impl, tmp_arr_t, "tmp");
      nir_deref_instr *src = build_ubo_array_deref(&b, ubo_arr_t);
      nir_deref_instr *dst = nir_build_deref_var(&b, tmp);
      for (unsigned k = 0; k < 20; k++) {
         nir_def *v = nir_load_deref_with_access(
            &b, nir_build_deref_array_imm(&b, src, k),
            (which == 0 && k == 5) ? ACCESS_VOLATILE : (enum gl_access_qualifier)0);
         nir_store_deref_with_access(
            &b, nir_build_deref_array_imm(&b, dst, k), v, 0xf,
            (which == 1 && k == 5) ? ACCESS_VOLATILE : (enum gl_access_qualifier)0);
      }
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref_with_access(
         &b, nir_build_deref_array(&b, dst, lane),
         (which == 2) ? ACCESS_VOLATILE : (enum gl_access_qualifier)0);
      nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                       .align_mul = 16);
      EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader)) << "which=" << which;
      ralloc_free(b.shader);
   }
}

TEST_F(AgxOptReadonlyArrayCopies, EndToEndCrossGpuZeroScratchCompile)
{
   struct ChipCase {
      const char *name;
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      bool emit_agx3d;
   };
   const ChipCase chips[] = {
      {"agx2_g13g", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {"agx3b_t6041", AGX_CHIP_G16C, AGX_ISA_ENCODING_AGX3B, false},
      {"agx3c_g17c", AGX_CHIP_G17C, AGX_ISA_ENCODING_AGX3C, false},
      {"agx3d_g18g", AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };

   const struct glsl_type *elem = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *ubo_arr_t = glsl_array_type(elem, 20, 16);
   const struct glsl_type *tmp_arr_t = glsl_array_type(elem, 20, 0);

   /* Test both unbounded 64bit_global and robust 64bit_bounded_global across
    * all four GPU encodings (AGX2, AGX3B, AGX3C, AGX3D). */
   for (bool robust : {false, true}) {
      for (const ChipCase &cc : chips) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_%s_%s", cc.name,
            robust ? "bounded" : "global");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_variable *param =
            nir_local_variable_create(b.impl, tmp_arr_t, "param");
         nir_deref_instr *ubo_arr =
            robust ? build_bounded_ubo_array_deref(&b, ubo_arr_t, 0)
                   : build_ubo_array_deref(&b, ubo_arr_t, nir_var_mem_ubo, 0);
         nir_deref_instr *dst = nir_build_deref_var(&b, param);
         for (unsigned k = 0; k < 20; k++) {
            nir_def *v =
               nir_load_deref(&b, nir_build_deref_array_imm(&b, ubo_arr, k));
            nir_store_deref(&b, nir_build_deref_array_imm(&b, dst, k), v, 0xf);
         }

         nir_def *lane = nir_load_local_invocation_index(&b);
         nir_def *idx = nir_umod_imm(&b, lane, 20);
         nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, dst, idx));
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 6);
         nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, lane, 4));
         nir_store_global(&b, val, nir_iadd(&b, out_addr, off), .align_mul = 16);

         /* Lower indexed temps (our pass runs inside it), then explicit UBO IO. */
         agx_preprocess_nir_for_encoding(b.shader, cc.enc);
         nir_lower_explicit_io(b.shader, nir_var_mem_ubo,
                               robust ? nir_address_format_64bit_bounded_global
                                      : nir_address_format_64bit_global);
         if (robust) {
            /* nir_lower_explicit_io scalarizes the 4-component uvec4 bounded
             * load into four 32-bit load_global_constant_bounded intrinsics. */
            EXPECT_EQ(count_intrinsics(b.shader,
                                       nir_intrinsic_load_global_constant_bounded),
                      4u)
               << cc.name;
            nir_shader_intrinsics_pass(b.shader,
                                       lower_bounded_global_const_for_test,
                                       nir_metadata_control_flow, NULL);
         }

         EXPECT_EQ(b.shader->scratch_size, 0u)
            << cc.name << " robust=" << robust;
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_store_scratch), 0u)
            << cc.name << " robust=" << robust;
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_scratch), 0u)
            << cc.name << " robust=" << robust;

         struct agx_shader_key key = {};
         key.dev.chip = cc.chip;
         key.dev.encoding = cc.enc;
         key.dev.emit_agx3d = cc.emit_agx3d;
         key.reserved_preamble = 16;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << cc.name << " robust=" << robust;
         EXPECT_EQ(part.info.scratch_size, 0u)
            << cc.name << " robust=" << robust;
         EXPECT_EQ(part.info.stats.spills, 0u)
            << cc.name << " robust=" << robust;
         EXPECT_EQ(part.info.stats.fills, 0u)
            << cc.name << " robust=" << robust;
         EXPECT_GT(part.info.main_size, 0u) << cc.name << " robust=" << robust;

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(AgxOptReadonlyArrayCopies, SkipsCooperativeMatrixVariables)
{
   struct glsl_cmat_description cmat_desc = {};
   cmat_desc.rows = 16;
   cmat_desc.cols = 16;
   cmat_desc.element_type = GLSL_TYPE_FLOAT16;
   cmat_desc.scope = SCOPE_SUBGROUP;
   cmat_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   const struct glsl_type *cmat_t = glsl_cmat_type(&cmat_desc);
   const struct glsl_type *cmat_1d_t = glsl_array_type(cmat_t, 4, 0);
   const struct glsl_type *cmat_2d_t = glsl_array_type(cmat_1d_t, 2, 0);

   struct glsl_struct_field fields[2] = {};
   fields[0].type = cmat_t;
   fields[0].name = "m";
   fields[1].type = glsl_array_type(glsl_float_type(), 8, 0);
   fields[1].name = "vals";
   const struct glsl_type *cmat_struct_t =
      glsl_struct_type(fields, 2, "cmat_holder", false);
   const struct glsl_type *cmat_struct_arr_t =
      glsl_array_type(cmat_struct_t, 2, 0);

   const struct glsl_type *plain_arr_t = glsl_array_type(glsl_float_type(), 8, 0);
   struct glsl_struct_field plain_field = {};
   plain_field.type = plain_arr_t;
   plain_field.name = "vals";
   const struct glsl_type *plain_struct_t =
      glsl_struct_type(&plain_field, 1, "plain_holder", false);

   EXPECT_TRUE(glsl_type_contains_cmat(cmat_t));
   EXPECT_TRUE(glsl_type_contains_cmat(cmat_1d_t));
   EXPECT_TRUE(glsl_type_contains_cmat(cmat_2d_t));
   EXPECT_TRUE(glsl_type_contains_cmat(cmat_struct_t));
   EXPECT_TRUE(glsl_type_contains_cmat(cmat_struct_arr_t));
   EXPECT_FALSE(glsl_type_contains_cmat(glsl_float_type()));
   EXPECT_FALSE(glsl_type_contains_cmat(plain_arr_t));
   EXPECT_FALSE(glsl_type_contains_cmat(plain_struct_t));

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_local_arrays");
   b.shader->info.cs.has_cooperative_matrix = true;

   nir_variable *v1d = nir_local_variable_create(b.impl, cmat_1d_t, "tile1d");
   nir_variable *v2d = nir_local_variable_create(b.impl, cmat_2d_t, "tile2d");
   nir_variable *vs =
      nir_local_variable_create(b.impl, cmat_struct_arr_t, "holders");

   nir_deref_instr *d1d = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, v1d), 0);
   nir_deref_instr *d2d = nir_build_deref_array_imm(
      &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, v2d), 0), 0);
   nir_cmat_construct(&b, &d1d->def, nir_imm_float16(&b, 0.0f));
   nir_cmat_copy(&b, &d2d->def, &d1d->def);

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_deref_instr *ds_elem =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, vs), 0);
   nir_deref_instr *ds_m = nir_build_deref_struct(&b, ds_elem, 0);
   nir_cmat_copy(&b, &ds_m->def, &d2d->def);

   nir_deref_instr *ds_vals = nir_build_deref_struct(&b, ds_elem, 1);
   nir_store_deref(&b, nir_build_deref_array_imm(&b, ds_vals, 0),
                   nir_imm_float(&b, 1.0f), 0x1);
   nir_def *val = nir_load_deref(&b, nir_build_deref_array(&b, ds_vals, lane));
   nir_store_global(&b, val, nir_load_preamble(&b, 1, 64, .base = 4),
                    .align_mul = 4);

   nir_validate_shader(b.shader, "before cmat readonly-array-copies");
   EXPECT_FALSE(agx_nir_opt_readonly_array_copies(b.shader));
   nir_validate_shader(b.shader, "after cmat readonly-array-copies");

   /* agx_nir_lower_indexed_temps() runs both agx_nir_opt_readonly_array_copies()
    * and nir_lower_vars_to_scratch(); neither may query natural size on
    * variables containing cooperative matrices. */
   agx_nir_lower_indexed_temps(b.shader, true);
   EXPECT_EQ(b.shader->scratch_size, 0u);
   nir_validate_shader(b.shader, "after cmat lower_indexed_temps");

   ralloc_free(b.shader);
}

} // namespace
