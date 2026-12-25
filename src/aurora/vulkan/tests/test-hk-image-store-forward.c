/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_forward_image_stores.h"
#include "nir_builder.h"
#include "compiler/glsl_types.h"
#include <stdio.h>
#include <string.h>

enum event { NONE, ALIAS_STORE, IMAGE_BARRIER, SHARED_BARRIER, ATOMIC, VOLATILE,
             COHERENT, ROBUST_ALIAS_STORE, ROBUST_ALIAS_OOB, ROBUST_ATOMIC_OOB,
             INDEPENDENT_STORE, VOLATILE_STORE };

static bool
check(enum event event, bool expect_forwarded)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                 "image-store-forward");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   nir_variable *a = nir_variable_create(b.shader, nir_var_image, type, "a");
   nir_variable *alias = nir_variable_create(b.shader, nir_var_image, type, "alias");
   if (event == INDEPENDENT_STORE) {
      a->data.access = ACCESS_RESTRICT;
      alias->data.access = ACCESS_RESTRICT;
   }
   a->data.binding = 0;
   alias->data.binding = 1;
   nir_def *da = &nir_build_deref_var(&b, a)->def;
   nir_def *db = &nir_build_deref_var(&b, alias)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, da, coord, zero, nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                        .image_dim = GLSL_SAMPLER_DIM_2D,
                        .format = PIPE_FORMAT_R32_SINT, .src_type = nir_type_int32,
                        .access = event == VOLATILE_STORE ? ACCESS_VOLATILE : 0);
   nir_def *other_coord = (event == ROBUST_ALIAS_OOB || event == ROBUST_ATOMIC_OOB)
      ? nir_imm_ivec4(&b, -1, 0, 0, 0) : coord;
   if (event == ALIAS_STORE || event == ROBUST_ALIAS_STORE || event == ROBUST_ALIAS_OOB || event == INDEPENDENT_STORE)
      nir_image_deref_store(&b, db, other_coord, zero, nir_imm_ivec4(&b, 7, 0, 0, 0), zero,
                           .image_dim = GLSL_SAMPLER_DIM_2D,
                           .format = PIPE_FORMAT_R32_SINT, .src_type = nir_type_int32);
   if (event == IMAGE_BARRIER || event == SHARED_BARRIER)
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = event == IMAGE_BARRIER ? nir_var_image : nir_var_mem_shared);
   if (event == ATOMIC || event == ROBUST_ATOMIC_OOB)
      nir_image_deref_atomic(&b, 32, db, other_coord, zero, nir_imm_int(&b, 7),
                             .image_dim = GLSL_SAMPLER_DIM_2D,
                             .format = PIPE_FORMAT_R32_SINT,
                             .atomic_op = nir_atomic_op_iadd);
   /* The alias overwrite tests publish the write through the second
    * binding before reading through the first one. */
   if (event == ALIAS_STORE || event == ROBUST_ALIAS_STORE || event == ATOMIC)
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
   nir_def *value = nir_image_deref_load(&b, 4, 32, da, coord, zero, zero,
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .format = PIPE_FORMAT_R32_SINT,
                                        .dest_type = nir_type_int32,
                                        .access = event == VOLATILE ? ACCESS_VOLATILE :
                                                  event == COHERENT ? ACCESS_COHERENT : 0);
   nir_intrinsic_instr *out = nir_store_ssbo(&b, value, zero, zero,
                                            .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before image forwarding");
   hk_nir_forward_image_stores(b.shader, event == ROBUST_ALIAS_STORE ||
                                event == ROBUST_ALIAS_OOB || event == ROBUST_ATOMIC_OOB);
   /* Resolve the fixture's image dimensions so the test checks the value
    * selected by robust in/out-of-bounds writes, not a particular IR shape. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_builder sizes = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_image_deref_size) {
               sizes.cursor = nir_after_instr(instr);
               nir_def_rewrite_uses(&intr->def, nir_imm_ivec2(&sizes, 4, 4));
               nir_instr_remove(instr);
            }
         }
      }
   }
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_validate_shader(b.shader, "after image forwarding");
   bool forwarded = nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
   bool ok = forwarded == expect_forwarded;
   if (event == VOLATILE_STORE) {
      bool kept = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               kept |= intr->intrinsic == nir_intrinsic_image_deref_store &&
                       (nir_intrinsic_access(intr) & ACCESS_VOLATILE);
            }
         }
      }
      ok &= kept;
   }
   printf("%s event=%u forwarded=%u expected=%u\n", ok ? "PASS" : "FAIL", event,
          forwarded, expect_forwarded);
   ralloc_free(b.shader);
   return ok;
}

static void
fold_shader(nir_shader *shader)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_algebraic);
      NIR_PASS(progress, shader, nir_opt_dce);
   } while (progress);
}

static void
replace_image_sizes(nir_shader *shader, unsigned comps, const int dims[4])
{
   nir_foreach_function_impl(impl, shader) {
      nir_builder sizes = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_image_deref_size) {
               if (intr->def.num_components != comps)
                  continue;
               sizes.cursor = nir_after_instr(instr);
               nir_const_value vals[4] = {0};
               for (unsigned i = 0; i < comps; ++i)
                  vals[i].i32 = dims[i];
               nir_def *c = nir_build_imm(&sizes, comps, 32, vals);
               nir_def_rewrite_uses(&intr->def, c);
               nir_instr_remove(instr);
            }
         }
      }
   }
}

/* Negative control 1: imageCubeArray uses 3 coordinate components (x, y,
 * face_layer), not 4. With robust_images=true the old code emitted a 4-comp
 * image_deref_size and compared a 4-comp coord against a 3-comp size (SIGABRT);
 * with robust_images=false it compared the unused 4th component coord.w. */
static bool
check_cube_array(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   for (unsigned r = 0; r < 2; ++r) {
      const bool robust = r != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cube-array-forward");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_CUBE, true, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "cube");
      img->data.binding = 0;
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *zero = nir_imm_int(&b, 0);
      /* Same (x, y, face_layer) = (1, 2, 11), different unused w component. */
      nir_def *store_coord = nir_imm_ivec4(&b, 1, 2, 11, 100);
      nir_def *load_coord = nir_imm_ivec4(&b, 1, 2, 11, 200);
      nir_image_deref_store(&b, d, store_coord, zero,
                            nir_imm_ivec4(&b, 789, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_CUBE,
                            .image_array = true,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, load_coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_CUBE,
                                          .image_array = true,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cube-array forward");
      bool progress = hk_nir_forward_image_stores(b.shader, robust);
      nir_validate_shader(b.shader, "after cube-array forward");

      if (robust) {
         const int dims[4] = {4, 4, 2, 0}; /* 2 cubes = 12 faces, face 11 in bounds */
         replace_image_sizes(b.shader, 3, dims);
      }
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cube-array fold");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 789;
      bool case_ok = progress && forwarded;
      printf("%s cube_array robust=%u progress=%u forwarded=%u\n",
             case_ok ? "PASS" : "FAIL", robust, progress, forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Out-of-bounds cube-array face (>= cubes * 6) must not forward under robust. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cube-array-oob");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_CUBE, true, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "cube");
      img->data.binding = 0;
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 12, 0); /* face 12 >= 2 * 6 */
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 789, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_CUBE,
                            .image_array = true,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_CUBE,
                                          .image_array = true,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      hk_nir_forward_image_stores(b.shader, true);
      const int dims[4] = {4, 4, 2, 0};
      replace_image_sizes(b.shader, 3, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cube-array oob");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 789;
      bool case_ok = !forwarded;
      printf("%s cube_array_oob forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 2: non-deref src[0] on image_deref_* (nir_src_as_deref == NULL)
 * must fail closed instead of dereferencing NULL / type-confusing the source. */
static bool
check_null_deref(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* Case A: non-deref constant src[0] (value 1 matches nir_deref_type_array
    * at the same struct offset, crashing via UB/type-confusion even at -O2). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "null-deref-const");
      nir_def *not_a_deref = nir_imm_int(&b, 1);
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, not_a_deref, coord, zero,
                            nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, not_a_deref, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before null-deref-const");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      bool case_ok = !progress;
      printf("%s null_deref_const progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Case B: bcsel between two image derefs (valid NIR, nir_src_as_deref == NULL). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "null-deref-bcsel");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *a = nir_variable_create(b.shader, nir_var_image, type, "a");
      nir_variable *c = nir_variable_create(b.shader, nir_var_image, type, "c");
      nir_def *da = &nir_build_deref_var(&b, a)->def;
      nir_def *dc = &nir_build_deref_var(&b, c)->def;
      nir_def *cond = nir_load_local_invocation_index(&b);
      nir_def *sel = nir_bcsel(&b, nir_ieq_imm(&b, cond, 0), da, dc);
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, sel, coord, zero,
                            nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, sel, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before null-deref-bcsel");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      bool case_ok = !progress;
      printf("%s null_deref_bcsel progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

/* Negative control 3: 64-bit array deref index must fail closed rather than
 * aborting on 64-bit vs 32-bit bcsel/ieq mismatch. */
static bool
check_index_bitsize(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "index-bitsize");
   const struct glsl_type *elem =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   const struct glsl_type *arr_t = glsl_array_type(elem, 4, 0);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, arr_t, "imgs");
   nir_deref_instr *base = nir_build_deref_var(&b, img);
   base->def.bit_size = 64;
   nir_def *idx64 = nir_imm_int64(&b, 1);
   nir_def *d = &nir_build_deref_array(&b, base, idx64)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 321, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_SINT,
                         .src_type = nir_type_int32);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R32_SINT,
                                       .dest_type = nir_type_int32);
   nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before index-bitsize");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   nir_validate_shader(b.shader, "after index-bitsize");
   bool ok = !progress;
   printf("%s index_bitsize progress=%u\n", ok ? "PASS" : "FAIL", progress);
   ralloc_free(b.shader);
   return ok;
}

/* Negative control 4: 16-bit coord or sample operand must fail closed rather
 * than aborting on bit-size mismatch in nir_bcsel/nir_ieq. */
static bool
check_coord_sample_bitsize(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* 16-bit coord */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "coord-16bit");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord16 = nir_imm_zero(&b, 4, 16);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord16, zero,
                            nir_imm_ivec4(&b, 111, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord16, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after coord-16bit");
      bool case_ok = !progress;
      printf("%s coord_16bit progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 16-bit sample index on MS image */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "sample-16bit");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_MS, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "ms");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *sample16 = nir_imm_intN_t(&b, 1, 16);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, sample16,
                            nir_imm_ivec4(&b, 222, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_MS,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, sample16, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_MS,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after sample-16bit");
      bool case_ok = !progress;
      printf("%s sample_16bit progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 5: storing at LOD 0 and loading at LOD 1 must NOT forward
 * across different LODs, while matching non-zero LODs still forward. */
static bool
check_lod_mismatch(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* Different LODs (store LOD 0, load LOD 1) -> must not forward. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "lod-mismatch");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, one,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before lod-mismatch");
      hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after lod-mismatch");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool case_ok = !forwarded;
      printf("%s lod_mismatch forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Matching non-zero LOD (store LOD 1, load LOD 1) -> forwards 456. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "lod-match");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), one,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, one,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after lod-match");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool case_ok = forwarded;
      printf("%s lod_match forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 6: ALU type / format base-type mismatch (e.g. UNORM format
 * with nir_type_uint32) must not forward through float-to-unorm conversion. */
static bool
check_format_type_mismatch(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "format-type-mismatch");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
   nir_def *d = &nir_build_deref_var(&b, img)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                         .src_type = nir_type_uint32);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                                       .dest_type = nir_type_uint32);
   nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before format-type-mismatch");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   nir_validate_shader(b.shader, "after format-type-mismatch");
   bool ok = !progress;
   printf("%s format_type_mismatch progress=%u\n", ok ? "PASS" : "FAIL", progress);
   ralloc_free(b.shader);
   return ok;
}

/* Negative control 7: image_deref_store_block_agx overwriting the tracked
 * image must disable forwarding so stale pre-overwrite values are not read. */
static bool
check_store_block_agx(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "store-block-agx");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
   nir_def *d = &nir_build_deref_var(&b, img)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_SINT,
                         .src_type = nir_type_int32);
   nir_image_deref_store_block_agx(&b, d, zero, nir_imm_ivec2(&b, 0, 0),
                                   .image_dim = GLSL_SAMPLER_DIM_2D,
                                   .format = PIPE_FORMAT_R32_SINT);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R32_SINT,
                                       .dest_type = nir_type_int32);
   nir_intrinsic_instr *out =
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before store-block-agx");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   fold_shader(b.shader);
   nir_validate_shader(b.shader, "after store-block-agx");
   bool forwarded =
      nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
   bool ok = !progress && !forwarded;
   printf("%s store_block_agx progress=%u forwarded=%u\n",
          ok ? "PASS" : "FAIL", progress, forwarded);
   ralloc_free(b.shader);
   return ok;
}

/* 64-bit integer storage images (R64_UINT, R64_SINT, and formatless 64-bit)
 * must forward (val.x, 0, 0, 1) on G17P while leaving ACCESS_ATOMIC and
 * mismatched-type accesses untouched. */
static bool
check_r64_forward(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* 1. R64_UINT vec4 store -> vec4 load forwards (val.x, 0, 0, 1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "r64-uint-forward");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT64);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 2, 3, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      const uint64_t expected = UINT64_C(0x0123456789abcdef);
      nir_def *store_val = nir_vec4(&b, nir_imm_int64(&b, expected),
                                    nir_imm_int64(&b, 7), nir_imm_int64(&b, 8),
                                    nir_imm_int64(&b, 9));
      nir_image_deref_store(&b, d, coord, zero, store_val, zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R64_UINT,
                            .src_type = nir_type_uint64);
      nir_def *val = nir_image_deref_load(&b, 4, 64, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R64_UINT,
                                          .dest_type = nir_type_uint64);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 8, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before r64-uint-forward");
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after r64-uint-forward");
      bool case_ok = progress && nir_src_is_const(out->src[0]) &&
                     nir_src_comp_as_uint(out->src[0], 0) == expected &&
                     nir_src_comp_as_uint(out->src[0], 1) == 0 &&
                     nir_src_comp_as_uint(out->src[0], 2) == 0 &&
                     nir_src_comp_as_uint(out->src[0], 3) == 1;
      printf("%s r64_uint_forward progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 2. R64_SINT vec4 store -> scalar 64-bit load forwards signed value. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "r64-sint-scalar-forward");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT64);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 1, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      const int64_t expected = -INT64_C(0x123456789abcdef);
      nir_def *store_val = nir_vec4(&b, nir_imm_int64(&b, expected),
                                    nir_imm_int64(&b, 2), nir_imm_int64(&b, 3),
                                    nir_imm_int64(&b, 4));
      nir_image_deref_store(&b, d, coord, zero, store_val, zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R64_SINT,
                            .src_type = nir_type_int64);
      nir_def *val = nir_image_deref_load(&b, 1, 64, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R64_SINT,
                                          .dest_type = nir_type_int64);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 8, .write_mask = 0x1);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after r64-sint-scalar-forward");
      bool case_ok = progress && nir_src_is_const(out->src[0]) &&
                     nir_src_comp_as_int(out->src[0], 0) == expected;
      printf("%s r64_sint_scalar_forward progress=%u\n",
             case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 3. Formatless 64-bit uint store -> load forwards (val.x, 0, 0, 1) and
    *    respects robust OOB store rejection. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "r64-formatless-robust");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT64);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *oob = nir_imm_ivec4(&b, 9, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      const uint64_t good = UINT64_C(0xfedcba9876543210);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_vec4(&b, nir_imm_int64(&b, good),
                                     nir_imm_int64(&b, 0), nir_imm_int64(&b, 0),
                                     nir_imm_int64(&b, 0)),
                            zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_NONE,
                            .src_type = nir_type_uint64);
      nir_image_deref_store(&b, d, oob, zero,
                            nir_vec4(&b, nir_imm_int64(&b, 99),
                                     nir_imm_int64(&b, 0), nir_imm_int64(&b, 0),
                                     nir_imm_int64(&b, 0)),
                            zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_NONE,
                            .src_type = nir_type_uint64);
      nir_def *val = nir_image_deref_load(&b, 4, 64, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_NONE,
                                          .dest_type = nir_type_uint64);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 8, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, true);
      const int dims[4] = {4, 4, 1, 1};
      replace_image_sizes(b.shader, 2, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after r64-formatless-robust");
      bool case_ok = progress && nir_src_is_const(out->src[0]) &&
                     nir_src_comp_as_uint(out->src[0], 0) == good &&
                     nir_src_comp_as_uint(out->src[0], 1) == 0 &&
                     nir_src_comp_as_uint(out->src[0], 2) == 0 &&
                     nir_src_comp_as_uint(out->src[0], 3) == 1;
      printf("%s r64_formatless_robust progress=%u\n",
             case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 4. ACCESS_ATOMIC 64-bit store or load must NOT be forwarded. */
   for (unsigned atomic_store = 0; atomic_store < 2; ++atomic_store) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "r64-atomic-no-forward");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT64);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_vec4(&b, nir_imm_int64(&b, 1234),
                                     nir_imm_int64(&b, 0), nir_imm_int64(&b, 0),
                                     nir_imm_int64(&b, 0)),
                            zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R64_UINT,
                            .src_type = nir_type_uint64,
                            .access = atomic_store ? ACCESS_ATOMIC : 0);
      nir_def *val = nir_image_deref_load(&b, 4, 64, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R64_UINT,
                                          .dest_type = nir_type_uint64,
                                          .access = atomic_store ? 0 : ACCESS_ATOMIC);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 8, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after r64-atomic-no-forward");
      bool case_ok = !progress;
      printf("%s r64_atomic_no_forward(%u) progress=%u\n",
             case_ok ? "PASS" : "FAIL", atomic_store, progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 5. Type/format mismatch (R64_UINT with int64) must fail closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "r64-type-mismatch");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT64);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_vec4(&b, nir_imm_int64(&b, 55),
                                     nir_imm_int64(&b, 0), nir_imm_int64(&b, 0),
                                     nir_imm_int64(&b, 0)),
                            zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R64_UINT,
                            .src_type = nir_type_int64);
      nir_def *val = nir_image_deref_load(&b, 4, 64, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R64_UINT,
                                          .dest_type = nir_type_int64);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 8, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after r64-type-mismatch");
      bool case_ok = !progress;
      printf("%s r64_type_mismatch progress=%u\n",
             case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

/* Distinct nir_variables sharing the same (descriptor_set, binding) alias the
 * same descriptor without needing a barrier: a write/atomic through a sibling
 * variable must disable forwarding, while a read-only alias preserves it.
 * Variable-level ACCESS_COHERENT / ACCESS_VOLATILE must also block forwarding
 * even when the load intrinsic itself has access=0. */
static bool
check_same_binding_alias_and_var_access(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* 1. Same (set, binding) store through a second variable with different format. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "same-binding-alias");
      const struct glsl_type *type_i =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      const struct glsl_type *type_u =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
      nir_variable *a = nir_variable_create(b.shader, nir_var_image, type_i, "a");
      nir_variable *alias = nir_variable_create(b.shader, nir_var_image, type_u, "b");
      a->data.descriptor_set = 1;
      a->data.binding = 3;
      alias->data.descriptor_set = 1;
      alias->data.binding = 3;
      nir_def *da = &nir_build_deref_var(&b, a)->def;
      nir_def *db = &nir_build_deref_var(&b, alias)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_image_deref_store(&b, da, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      if (mode == 0) {
         nir_image_deref_store(&b, db, coord, zero,
                               nir_imm_ivec4(&b, 7, 0, 0, 0), zero,
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32_UINT,
                               .src_type = nir_type_uint32);
      } else if (mode == 1) {
         nir_image_deref_atomic(&b, 32, db, coord, zero, nir_imm_int(&b, 7),
                                .image_dim = GLSL_SAMPLER_DIM_2D,
                                .format = PIPE_FORMAT_R32_UINT,
                                .atomic_op = nir_atomic_op_iadd);
      } else {
         nir_def *ro = nir_image_deref_load(&b, 4, 32, db, coord, zero, zero,
                                            .image_dim = GLSL_SAMPLER_DIM_2D,
                                            .format = PIPE_FORMAT_R32_UINT,
                                            .dest_type = nir_type_uint32);
         nir_store_ssbo(&b, ro, zero, nir_imm_int(&b, 16),
                        .align_mul = 4, .write_mask = 0xf);
      }
      nir_def *val = nir_image_deref_load(&b, 4, 32, da, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before same-binding-alias");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after same-binding-alias");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool expect = (mode == 2);
      bool case_ok = (progress == expect) && (forwarded == expect);
      printf("%s same_binding_alias(mode=%u) progress=%u forwarded=%u expected=%u\n",
             case_ok ? "PASS" : "FAIL", mode, progress, forwarded, expect);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 2. Variable-level ACCESS_COHERENT / ACCESS_VOLATILE with intrinsic access=0. */
   const enum gl_access_qualifier var_flags[2] = {ACCESS_COHERENT, ACCESS_VOLATILE};
   for (unsigned i = 0; i < 2; ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "var-access");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      img->data.access = var_flags[i];
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before var-access");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after var-access");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool case_ok = !progress && !forwarded;
      printf("%s var_access(%u) progress=%u forwarded=%u\n",
             case_ok ? "PASS" : "FAIL", i, progress, forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

/* Fragment helper and demoted invocations drop image stores in hardware while
 * subsequent image loads still read memory. Forwarding must gate recording on
 * !is_helper_invocation() so helper stores never fabricate forwarded values or
 * clobber an earlier active store made before demote. */
static bool
check_fragment_helper_invocation(void)
{
   nir_shader_compiler_options options = {0};
   bool ok = true;

   /* 1. Single store + load in a fragment shader, tested for both robust modes
    *    and both active (helper=false) and helper (helper=true) invocations. */
   for (unsigned robust = 0; robust < 2; ++robust) {
      for (unsigned is_helper = 0; is_helper < 2; ++is_helper) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &options, "frag-helper-store");
         const struct glsl_type *type =
            glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
         nir_variable *img =
            nir_variable_create(b.shader, nir_var_image, type, "img");
         nir_def *d = &nir_build_deref_var(&b, img)->def;
         nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_image_deref_store(&b, d, coord, zero,
                               nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32_SINT,
                               .src_type = nir_type_int32);
         nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                             .image_dim = GLSL_SAMPLER_DIM_2D,
                                             .format = PIPE_FORMAT_R32_SINT,
                                             .dest_type = nir_type_int32);
         nir_intrinsic_instr *out = nir_store_ssbo(
            &b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
         nir_validate_shader(b.shader, "before frag-helper-store");

         bool progress = hk_nir_forward_image_stores(b.shader, robust != 0);
         nir_validate_shader(b.shader, "after frag-helper-store");

         unsigned helper_intr_count = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_builder fix = nir_builder_create(impl);
            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_image_deref_size) {
                     fix.cursor = nir_after_instr(instr);
                     nir_def_rewrite_uses(&intr->def,
                                          nir_imm_ivec2(&fix, 4, 4));
                     nir_instr_remove(instr);
                  } else if (intr->intrinsic ==
                             nir_intrinsic_is_helper_invocation) {
                     helper_intr_count++;
                     fix.cursor = nir_after_instr(instr);
                     nir_def_rewrite_uses(&intr->def,
                                          nir_imm_bool(&fix, is_helper != 0));
                     nir_instr_remove(instr);
                  }
               }
            }
         }

         fold_shader(b.shader);
         nir_validate_shader(b.shader, "after frag-helper-store fold");

         bool forwarded = nir_src_is_const(out->src[0]) &&
                          nir_src_comp_as_int(out->src[0], 0) == 123;
         bool expected = !is_helper;
         bool case_ok = progress && helper_intr_count == 1 &&
                        forwarded == expected;
         printf("%s frag_helper(robust=%u helper=%u) progress=%u helpers=%u "
                "forwarded=%u expected=%u\n",
                case_ok ? "PASS" : "FAIL", robust, is_helper, progress,
                helper_intr_count, forwarded, expected);
         ok &= case_ok;
         ralloc_free(b.shader);
      }
   }

   /* 2. Active pixel stores 111, demotes, then executes a post-demote store of
    *    222 at the same coordinate. The post-demote store is dropped by
    *    hardware, so a subsequent load must observe 111, not 222. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &options, "frag-demote-store");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img =
         nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 111, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_demote(&b);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 222, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before frag-demote-store");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_lower_is_helper_invocation(b.shader);
      nir_lower_vars_to_ssa(b.shader);

      nir_foreach_function_impl(impl, b.shader) {
         nir_builder fix = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_helper_invocation) {
                  fix.cursor = nir_after_instr(instr);
                  nir_def_rewrite_uses(&intr->def, nir_imm_false(&fix));
                  nir_instr_remove(instr);
               }
            }
         }
      }

      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after frag-demote-store");

      bool forwarded_111 = nir_src_is_const(out->src[0]) &&
                           nir_src_comp_as_int(out->src[0], 0) == 111;
      bool case_ok = progress && forwarded_111;
      printf("%s frag_demote_preserves_pre_demote_store progress=%u "
             "forwarded_111=%u\n",
             case_ok ? "PASS" : "FAIL", progress, forwarded_111);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

static void
count_forward_ops(nir_shader *shader, const nir_variable *filter_var,
                  unsigned *image_sizes, unsigned *bcsels)
{
   *image_sizes = 0;
   *bcsels = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               if (nir_instr_as_alu(instr)->op == nir_op_bcsel)
                  (*bcsels)++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_image_deref_size) {
                  if (!filter_var) {
                     (*image_sizes)++;
                  } else {
                     nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
                     if (deref &&
                         nir_deref_instr_get_variable(deref) == filter_var)
                        (*image_sizes)++;
                  }
               }
            }
         }
      }
   }
}

/* CFG reachability: forward an image only when an imageStore can actually
 * reach a subsequent imageLoad of that image without crossing a nir_var_image
 * barrier (including across loop back-edges), and emit record_store /
 * forward_load only for stores/loads on such paths. */
static bool
check_cfg_reachability(void)
{
   static const nir_shader_compiler_options options = {0};
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   bool ok = true;

   /* 1. Linear load-then-store (pure RMW): must be completely skipped for both
    *    robust=false and robust=true (no imageSize, no bcsel, !progress). */
   for (unsigned r = 0; r < 2; ++r) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-linear-rmw");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_iadd_imm(&b, val, 1), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_validate_shader(b.shader, "before cfg-linear-rmw");

      bool progress = hk_nir_forward_image_stores(b.shader, r != 0);
      nir_validate_shader(b.shader, "after cfg-linear-rmw");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);
      bool case_ok = !progress && sizes == 0 && bcsels == 0;
      printf("%s cfg_linear_rmw(robust=%u) progress=%u sizes=%u bcsels=%u\n",
             case_ok ? "PASS" : "FAIL", r, progress, sizes, bcsels);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 2. Loop with load-then-store: back-edge carries store to next iteration's
    *    load -> MUST forward. With a nir_var_image barrier before the
    *    back-edge -> MUST skip. */
   for (unsigned with_barrier = 0; with_barrier < 2; ++with_barrier) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-loop-rmw");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_iadd_imm(&b, val, 1), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      if (with_barrier) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_image);
      }
      nir_break_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_pop_loop(&b, loop);
      nir_validate_shader(b.shader, "before cfg-loop-rmw");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-loop-rmw");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);
      bool expect = !with_barrier;
      bool case_ok = (progress == expect) &&
                     (expect ? (sizes == 1 && bcsels >= 1)
                             : (sizes == 0 && bcsels == 0));
      printf("%s cfg_loop_rmw(barrier=%u) progress=%u sizes=%u bcsels=%u\n",
             case_ok ? "PASS" : "FAIL", with_barrier, progress, sizes, bcsels);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 3. Mutually exclusive if/else (store in then, load in else): no path from
    *    store to load -> MUST skip. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-if-else-disjoint");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *cond = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);

      nir_if *nif = nir_push_if(&b, cond);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_push_else(&b, nif);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_pop_if(&b, nif);
      nir_validate_shader(b.shader, "before cfg-if-else-disjoint");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-if-else-disjoint");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);
      bool case_ok = !progress && sizes == 0 && bcsels == 0;
      printf("%s cfg_if_else_disjoint progress=%u sizes=%u bcsels=%u\n",
             case_ok ? "PASS" : "FAIL", progress, sizes, bcsels);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 4. Conditional store before merge load: if (cond) store; load; -> MUST
    *    forward because then-branch store reaches post-if load. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-if-store-then-load");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *cond = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);

      nir_if *nif = nir_push_if(&b, cond);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_pop_if(&b, nif);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cfg-if-store-then-load");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-if-store-then-load");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);
      bool case_ok = progress && sizes == 1 && bcsels >= 1;
      printf("%s cfg_if_store_then_load progress=%u sizes=%u bcsels=%u\n",
             case_ok ? "PASS" : "FAIL", progress, sizes, bcsels);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 5. Nested loops: outer loop loads before inner loop, inner loop stores ->
    *    outer back-edge carries inner store back to outer load (MUST forward).
    *    Adding a nir_var_image barrier after inner loop kills the outer
    *    back-edge path (MUST skip). */
   for (unsigned with_barrier = 0; with_barrier < 2; ++with_barrier) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-nested-loops");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *tid = nir_load_local_invocation_index(&b);

      nir_loop *outer = nir_push_loop(&b);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_loop *inner = nir_push_loop(&b);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_iadd_imm(&b, val, 1), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_break_if(&b, nir_ieq_imm(&b, tid, 1));
      nir_pop_loop(&b, inner);
      if (with_barrier) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_image);
      }
      nir_break_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_pop_loop(&b, outer);
      nir_validate_shader(b.shader, "before cfg-nested-loops");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-nested-loops");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);
      bool expect = !with_barrier;
      bool case_ok = (progress == expect) &&
                     (expect ? (sizes == 1 && bcsels >= 1)
                             : (sizes == 0 && bcsels == 0));
      printf("%s cfg_nested_loops(barrier=%u) progress=%u sizes=%u bcsels=%u\n",
             case_ok ? "PASS" : "FAIL", with_barrier, progress, sizes, bcsels);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 6. Multiple images in one shader: image A is pure RMW (load->store,
    *    skipped) while image B is store->load (forwarded). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-multi-image");
      nir_variable *a = nir_variable_create(b.shader, nir_var_image, type, "a");
      nir_variable *img_b =
         nir_variable_create(b.shader, nir_var_image, type, "b");
      a->data.binding = 0;
      img_b->data.binding = 1;
      nir_def *da = &nir_build_deref_var(&b, a)->def;
      nir_def *db = &nir_build_deref_var(&b, img_b)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *va = nir_image_deref_load(&b, 4, 32, da, coord, zero, zero,
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .format = PIPE_FORMAT_R32_SINT,
                                         .dest_type = nir_type_int32);
      nir_image_deref_store(&b, da, coord, zero,
                            nir_iadd_imm(&b, va, 1), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_image_deref_store(&b, db, coord, zero,
                            nir_imm_ivec4(&b, 777, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *vb = nir_image_deref_load(&b, 4, 32, db, coord, zero, zero,
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .format = PIPE_FORMAT_R32_SINT,
                                         .dest_type = nir_type_int32);
      nir_intrinsic_instr *out_a = nir_store_ssbo(
         &b, va, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_intrinsic_instr *out_b = nir_store_ssbo(
         &b, vb, zero, nir_imm_int(&b, 16), .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cfg-multi-image");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-multi-image");
      unsigned sizes_a, sizes_b, bcsels;
      count_forward_ops(b.shader, a, &sizes_a, &bcsels);
      count_forward_ops(b.shader, img_b, &sizes_b, &bcsels);

      const int dims[4] = {4, 4, 1, 1};
      replace_image_sizes(b.shader, 2, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cfg-multi-image fold");

      bool a_unforwarded = out_a->src[0].ssa == va;
      bool b_forwarded = nir_src_is_const(out_b->src[0]) &&
                         nir_src_comp_as_int(out_b->src[0], 0) == 777;
      bool case_ok = progress && sizes_a == 0 && sizes_b == 1 &&
                     a_unforwarded && b_forwarded;
      printf("%s cfg_multi_image progress=%u sizes_a=%u sizes_b=%u "
             "a_unfwd=%u b_fwd=%u\n",
             case_ok ? "PASS" : "FAIL", progress, sizes_a, sizes_b,
             a_unforwarded, b_forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 7. Per-instruction precision on a forwarded image (L0; S1; L1; S2;):
    *    L0 has no reaching store and S2 cannot reach any load, so only S1
    *    emits image_deref_size and only L1 forwards. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-trailing-dead-store");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *c0 = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *c1 = nir_imm_ivec4(&b, 1, 1, 0, 0);
      nir_def *c2 = nir_imm_ivec4(&b, 2, 2, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *v0 = nir_image_deref_load(&b, 4, 32, d, c0, zero, zero,
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .format = PIPE_FORMAT_R32_SINT,
                                         .dest_type = nir_type_int32);
      nir_image_deref_store(&b, d, c1, zero,
                            nir_imm_ivec4(&b, 321, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *v1 = nir_image_deref_load(&b, 4, 32, d, c1, zero, zero,
                                         .image_dim = GLSL_SAMPLER_DIM_2D,
                                         .format = PIPE_FORMAT_R32_SINT,
                                         .dest_type = nir_type_int32);
      nir_image_deref_store(&b, d, c2, zero,
                            nir_imm_ivec4(&b, 654, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_intrinsic_instr *out0 = nir_store_ssbo(
         &b, v0, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_intrinsic_instr *out1 = nir_store_ssbo(
         &b, v1, zero, nir_imm_int(&b, 16), .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cfg-trailing-dead-store");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-trailing-dead-store");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);

      const int dims[4] = {4, 4, 1, 1};
      replace_image_sizes(b.shader, 2, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cfg-trailing-dead-store fold");

      bool v0_unforwarded = out0->src[0].ssa == v0;
      bool v1_forwarded = nir_src_is_const(out1->src[0]) &&
                          nir_src_comp_as_int(out1->src[0], 0) == 321;
      bool case_ok = progress && sizes == 1 && v0_unforwarded && v1_forwarded;
      printf("%s cfg_trailing_dead_store progress=%u sizes=%u v0_unfwd=%u "
             "v1_fwd=%u\n",
             case_ok ? "PASS" : "FAIL", progress, sizes, v0_unforwarded,
             v1_forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 8. Barrier isolation: S1; barrier(image); S2; L1; skips record_store on
    *    S1 (killed by barrier before reaching L1) and forwards S2 to L1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-barrier-splits-stores");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 1, 1, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 111, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 888, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out = nir_store_ssbo(
         &b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cfg-barrier-splits-stores");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      nir_validate_shader(b.shader, "after cfg-barrier-splits-stores");
      unsigned sizes, bcsels;
      count_forward_ops(b.shader, NULL, &sizes, &bcsels);

      const int dims[4] = {4, 4, 1, 1};
      replace_image_sizes(b.shader, 2, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cfg-barrier-splits-stores fold");

      bool forwarded_888 = nir_src_is_const(out->src[0]) &&
                           nir_src_comp_as_int(out->src[0], 0) == 888;
      bool case_ok = progress && sizes == 1 && forwarded_888;
      printf("%s cfg_barrier_splits_stores progress=%u sizes=%u fwd888=%u\n",
             case_ok ? "PASS" : "FAIL", progress, sizes, forwarded_888);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 9. Diamond with barrier on one branch + OOB second store: S0 (live via
    *    else branch's L0) must still be invalidated at the then branch's
    *    barrier so an OOB S2 after the barrier cannot leak S0's value to L1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cfg-diamond-barrier-oob");
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *c0 = nir_imm_ivec4(&b, 1, 1, 0, 0);
      nir_def *oob = nir_imm_ivec4(&b, -1, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *cond = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);

      nir_image_deref_store(&b, d, c0, zero,
                            nir_imm_ivec4(&b, 111, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_if *nif = nir_push_if(&b, cond);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      nir_image_deref_store(&b, d, oob, zero,
                            nir_imm_ivec4(&b, 222, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *v_then = nir_image_deref_load(&b, 4, 32, d, c0, zero, zero,
                                             .image_dim = GLSL_SAMPLER_DIM_2D,
                                             .format = PIPE_FORMAT_R32_SINT,
                                             .dest_type = nir_type_int32);
      nir_intrinsic_instr *out_then = nir_store_ssbo(
         &b, v_then, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_push_else(&b, nif);
      nir_def *v_else = nir_image_deref_load(&b, 4, 32, d, c0, zero, zero,
                                             .image_dim = GLSL_SAMPLER_DIM_2D,
                                             .format = PIPE_FORMAT_R32_SINT,
                                             .dest_type = nir_type_int32);
      nir_intrinsic_instr *out_else = nir_store_ssbo(
         &b, v_else, zero, nir_imm_int(&b, 16), .align_mul = 4, .write_mask = 0xf);
      nir_pop_if(&b, nif);
      nir_validate_shader(b.shader, "before cfg-diamond-barrier-oob");

      bool progress = hk_nir_forward_image_stores(b.shader, true);
      const int dims[4] = {4, 4, 1, 1};
      replace_image_sizes(b.shader, 2, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cfg-diamond-barrier-oob");

      bool else_fwd_111 = nir_src_is_const(out_else->src[0]) &&
                          nir_src_comp_as_int(out_else->src[0], 0) == 111;
      bool then_not_fwd = !nir_src_is_const(out_then->src[0]);
      bool case_ok = progress && else_fwd_111 && then_not_fwd;
      printf("%s cfg_diamond_barrier_oob progress=%u else111=%u then_unfwd=%u\n",
             case_ok ? "PASS" : "FAIL", progress, else_fwd_111, then_not_fwd);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   unsigned failed = 0;

   if (argc > 1) {
      if (!strcmp(argv[1], "--check-cube-array"))
         failed += !check_cube_array();
      else if (!strcmp(argv[1], "--check-null-deref"))
         failed += !check_null_deref();
      else if (!strcmp(argv[1], "--check-index-bitsize"))
         failed += !check_index_bitsize();
      else if (!strcmp(argv[1], "--check-coord-sample-bitsize"))
         failed += !check_coord_sample_bitsize();
      else if (!strcmp(argv[1], "--check-lod-mismatch"))
         failed += !check_lod_mismatch();
      else if (!strcmp(argv[1], "--check-format-type-mismatch"))
         failed += !check_format_type_mismatch();
      else if (!strcmp(argv[1], "--check-store-block-agx"))
         failed += !check_store_block_agx();
      else if (!strcmp(argv[1], "--check-r64-forward"))
         failed += !check_r64_forward();
      else if (!strcmp(argv[1], "--check-same-binding-alias"))
         failed += !check_same_binding_alias_and_var_access();
      else if (!strcmp(argv[1], "--check-fragment-helper"))
         failed += !check_fragment_helper_invocation();
      else if (!strcmp(argv[1], "--check-cfg-reachability"))
         failed += !check_cfg_reachability();
      else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         failed = 1;
      }
      glsl_type_singleton_decref();
      return failed != 0;
   }

   failed += !check(NONE, true);
   failed += !check(ALIAS_STORE, false);
   failed += !check(IMAGE_BARRIER, false);
   failed += !check(SHARED_BARRIER, true);
   failed += !check(ATOMIC, false);
   failed += !check(VOLATILE, false);
   failed += !check(COHERENT, false);
   failed += !check(ROBUST_ALIAS_STORE, false);
   failed += !check(ROBUST_ALIAS_OOB, true);
   failed += !check(ROBUST_ATOMIC_OOB, true);
   failed += !check(INDEPENDENT_STORE, true);
   failed += !check(VOLATILE_STORE, true);
   failed += !check_cube_array();
   failed += !check_null_deref();
   failed += !check_index_bitsize();
   failed += !check_coord_sample_bitsize();
   failed += !check_lod_mismatch();
   failed += !check_format_type_mismatch();
   failed += !check_store_block_agx();
   failed += !check_r64_forward();
   failed += !check_same_binding_alias_and_var_access();
   failed += !check_fragment_helper_invocation();
   failed += !check_cfg_reachability();
   glsl_type_singleton_decref();
   printf("image-store forwarding: %u failures\n", failed);
   return failed != 0;
}
