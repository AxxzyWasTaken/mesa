/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_select_load:
 *  - rejects scalar bcsel selecting different components of two vector loads
 *  - rejects vector bcsel whose lane 0 selects mismatched components
 *  - rejects loads whose index operands have mismatched bit sizes
 *  - rejects non-reorderable load_agx
 *  - folds scalar and vector bcsel over matching components and index widths
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_intrinsic(const nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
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

static void
test_reject_scalar_mismatched_components(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_scalar_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);

   /* Component 0 on true side (.x) vs component 1 on false side (.y). */
   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 0), nir_channel(&b, lf, 1));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_vector_lane0_mismatched_components(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_vec_lane0_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);

   /* Lane 0 mismatches (.x vs .y) while lane 1 matches (.z vs .z). */
   nir_def *t_vec = nir_vec2(&b, nir_channel(&b, lt, 0), nir_channel(&b, lt, 2));
   nir_def *f_vec = nir_vec2(&b, nir_channel(&b, lf, 1), nir_channel(&b, lf, 2));
   nir_def *sel = nir_bcsel(&b, cond, t_vec, f_vec);
   nir_store_global(&b, sel, base, .write_mask = 0x3, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_index_bit_size(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_index_bitsize_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx16 = nir_u2u16(&b, nir_channel(&b, gid, 0));
   nir_def *idx32 = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_agx(&b, 4, 32, base, idx16,
                              .access = ACCESS_CAN_REORDER,
                              .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_agx(&b, 4, 32, base, idx32,
                              .access = ACCESS_CAN_REORDER,
                              .format = PIPE_FORMAT_R32_UINT);

   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 0), nir_channel(&b, lf, 0));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_non_reorderable_load(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_non_reorderable");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt =
      nir_load_agx(&b, 4, 32, base, idx_t, .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf =
      nir_load_agx(&b, 4, 32, base, idx_f, .format = PIPE_FORMAT_R32_UINT);

   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 1), nir_channel(&b, lf, 1));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_fold_matching_scalar_and_vector_components(void)
{
   /* Scalar select on matching non-zero component (.y). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_scalar_match");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx_t = nir_channel(&b, gid, 0);
      nir_def *idx_f = nir_channel(&b, gid, 1);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                          .format = PIPE_FORMAT_R32_UINT);

      nir_def *sel =
         nir_bcsel(&b, cond, nir_channel(&b, lt, 1), nir_channel(&b, lf, 1));
      nir_intrinsic_instr *store =
         nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 1);

      nir_scalar stored = nir_scalar_resolved(store->src[0].ssa, 0);
      CHECK(nir_scalar_is_intrinsic(stored));
      CHECK(nir_scalar_intrinsic_op(stored) == nir_intrinsic_load_constant_agx);
      CHECK(stored.comp == 1);

      ralloc_free(b.shader);
   }

   /* Vector select on matching swizzled components (.zx). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_vector_match");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx_t = nir_channel(&b, gid, 0);
      nir_def *idx_f = nir_channel(&b, gid, 1);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      nir_def *lt = nir_load_agx(&b, 4, 32, base, idx_t,
                                 .access = ACCESS_CAN_REORDER,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *lf = nir_load_agx(&b, 4, 32, base, idx_f,
                                 .access = ACCESS_CAN_REORDER,
                                 .format = PIPE_FORMAT_R32_UINT);

      nir_def *t_vec =
         nir_vec2(&b, nir_channel(&b, lt, 2), nir_channel(&b, lt, 0));
      nir_def *f_vec =
         nir_vec2(&b, nir_channel(&b, lf, 2), nir_channel(&b, lf, 0));
      nir_def *sel = nir_bcsel(&b, cond, t_vec, f_vec);
      nir_intrinsic_instr *store =
         nir_store_global(&b, sel, base, .write_mask = 0x3, .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 1);

      nir_scalar s0 = nir_scalar_resolved(store->src[0].ssa, 0);
      nir_scalar s1 = nir_scalar_resolved(store->src[0].ssa, 1);
      CHECK(nir_scalar_is_intrinsic(s0) && s0.comp == 2);
      CHECK(nir_scalar_is_intrinsic(s1) && s1.comp == 0);
      CHECK(s0.def == s1.def);

      ralloc_free(b.shader);
   }
}

static unsigned
count_tex(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
make_tex2d(nir_builder *b, nir_texop op, nir_def *coord, unsigned tex_idx)
{
   const bool has_lod = (op == nir_texop_txl || op == nir_texop_txf);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, has_lod ? 2 : 1);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (has_lod) {
      nir_def *lod =
         op == nir_texop_txf ? nir_imm_int(b, 0) : nir_imm_float(b, 0.0f);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   }
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static void
test_reject_both_loads_live_no_duplication(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_no_dup");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 1, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 1, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, lt, lf);
   nir_def *sel = nir_bcsel(&b, cond, lt, lf);
   nir_store_global(&b, nir_vec2(&b, sum, sel), base, .write_mask = 0x3,
                    .align_mul = 4);

   nir_validate_shader(b.shader, "before no_dup");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after no_dup");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);
   ralloc_free(b.shader);
}

static void
test_fold_different_base_same_index(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_diff_base");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base_a = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *base_b = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base_a, idx,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base_b, idx,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *sel = nir_bcsel(&b, cond, lt, lf);
   nir_store_global(&b, sel, base_a, .write_mask = 0xf, .align_mul = 4);

   nir_validate_shader(b.shader, "before diff_base");
   CHECK(agx_nir_opt_select_load(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after diff_base");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 1);
   ralloc_free(b.shader);
}

static void
test_fold_reorderable_shared_load(void)
{
   for (unsigned reorder = 0; reorder < 2; ++reorder) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_shared");
      b.shader->info.shared_size = 256;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off_t = nir_ishl_imm(&b, nir_channel(&b, gid, 0), 2);
      nir_def *off_f = nir_ishl_imm(&b, nir_channel(&b, gid, 1), 2);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      enum gl_access_qualifier acc =
         reorder ? ACCESS_CAN_REORDER : (enum gl_access_qualifier)0;
      nir_def *lt = nir_load_shared(&b, 1, 32, off_t, .access = acc,
                                    .align_mul = 4);
      nir_def *lf = nir_load_shared(&b, 1, 32, off_f, .access = acc,
                                    .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared");
      CHECK(agx_nir_opt_select_load(b.shader) == (bool)reorder);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after shared");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) ==
            (reorder ? 1u : 2u));
      ralloc_free(b.shader);
   }
}

static void
test_fold_explicit_lod_tex_and_guards(void)
{
   /* 1. Positive: two txl differing only in coord collapse into 1 txl. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_txl");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

      nir_def *t0 = make_tex2d(&b, nir_texop_txl, uv0, 0);
      nir_def *t1 = make_tex2d(&b, nir_texop_txl, uv1, 0);
      nir_def *sel = nir_bcsel(&b, cond, t0, t1);
      nir_store_global(&b, sel, base, .write_mask = 0xf, .align_mul = 4);

      nir_validate_shader(b.shader, "before tex_txl");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after tex_txl");
      CHECK(count_tex(b.shader) == 1);
      ralloc_free(b.shader);
   }

   /* 2. Negative controls: implicit-derivative tex, intervening store,
    *    differing texture_index, or surviving extra use must stay 2 tex ops. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_neg");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

      nir_texop op = mode == 0 ? nir_texop_tex : nir_texop_txl;
      nir_def *t0 = make_tex2d(&b, op, uv0, 0);
      nir_def *t1 = make_tex2d(&b, op, uv1, mode == 2 ? 1 : 0);
      if (mode == 1)
         nir_store_global(&b, nir_imm_int(&b, 0), base, .write_mask = 0x1,
                          .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, t0, t1);
      if (mode == 3)
         sel = nir_fadd(&b, sel, t0);
      nir_store_global(&b, sel, base, .write_mask = 0xf, .align_mul = 4);

      nir_validate_shader(b.shader, "before tex_neg");
      CHECK(!agx_nir_opt_select_load(b.shader));
      nir_validate_shader(b.shader, "after tex_neg");
      CHECK(count_tex(b.shader) == 2);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_reject_scalar_mismatched_components();
   test_reject_vector_lane0_mismatched_components();
   test_reject_mismatched_index_bit_size();
   test_reject_non_reorderable_load();
   test_fold_matching_scalar_and_vector_components();
   test_reject_both_loads_live_no_duplication();
   test_fold_different_base_same_index();
   test_fold_reorderable_shared_load();
   test_fold_explicit_lod_tex_and_guards();

   if (failures) {
      fprintf(stderr, "test-opt-select-load: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   printf("test-opt-select-load: all checks passed\n");
   return EXIT_SUCCESS;
}
