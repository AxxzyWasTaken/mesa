/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>

#include "agx_compile.h"
#include "agx_nir.h"
#include "hk_instance.h"
#include "hk_shader.h"
#include "nir.h"
#include "nir_builder.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool coord_is_checked(nir_tex_instr *tex, unsigned comp);

static unsigned
count_nan_sanitizers(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel)
               continue;
            nir_def *cond = alu->src[0].src.ssa;
            if (nir_def_instr(cond)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond));
            if (cmp->op != nir_op_fneu)
               continue;
            if (cmp->src[0].src.ssa != cmp->src[1].src.ssa)
               continue;
            if (!nir_src_is_const(alu->src[1].src))
               continue;
            if (nir_src_as_float(alu->src[1].src) != 0.0)
               continue;
            if (alu->src[2].src.ssa != cmp->src[0].src.ssa)
               continue;
            count++;
         }
      }
   }
   return count;
}

static nir_tex_instr *
emit_tex(nir_builder *b, nir_texop op, enum glsl_sampler_dim dim, bool is_array,
         nir_def *coord)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = op;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->coord_components = coord->num_components;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static void
test_3d_lut_after_flog2(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "lut3d_flog2");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, gid, 0), 4));
   nir_def *addr = nir_iadd(&b, base, off);
   nir_def *hdr = nir_load_global(&b, 3, 32, addr, .align_mul = 16);
   nir_def *r = nir_flog2(&b, nir_channel(&b, hdr, 0));
   nir_def *g = nir_flog2(&b, nir_channel(&b, hdr, 1));
   nir_def *bl = nir_flog2(&b, nir_channel(&b, hdr, 2));
   nir_def *coord = nir_vec3(&b, r, g, bl);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
   tex->is_array = false;
   tex->coord_components = 3;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, addr, .align_mul = 16);

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after lut3d_flog2");
   CHECK(count_nan_sanitizers(b.shader) == 3u);

   /* Verify that the NaN sanitizers survive texture lowering, AGX
    * preprocessing, and full backend compilation on both G16G and G17C. */
   const enum agx_chip chips[] = { AGX_CHIP_G16G, AGX_CHIP_G17C };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      nir_shader *clone = nir_shader_clone(NULL, b.shader);
      agx_nir_lower_texture_for_generation(
         clone, agx_chip_descriptor_generation(chips[i]));
      agx_preprocess_nir_native(clone, chips[i]);
      CHECK(count_nan_sanitizers(clone) == 3u);

      struct agx_shader_key key = {0};
      agx_device_key_set_target(&key.dev, chips[i]);
      key.no_preamble = true;
      key.reserved_preamble = 4;
      struct agx_shader_part part = {0};
      nir_shader *optimized = NULL;
      CHECK(agx_compile_shader_nir_capture_ex(clone, &key, &part, NULL,
                                              &optimized));
      CHECK(optimized != NULL);
      CHECK(count_nan_sanitizers(optimized) == 3u);
      free(part.binary);
      ralloc_free(optimized);
      ralloc_free(clone);
   }

   ralloc_free(b.shader);
}

static void
test_interpolated_uv_untouched(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "interp_uv");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *uv = nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
   nir_def *scale = nir_load_global_constant(&b, 2, 32, nir_load_root_agx(&b));
   nir_def *scaled = nir_ffma(&b, uv, scale, nir_imm_vec2(&b, 0.5f, 0.5f));
   nir_tex_instr *tex = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, scaled);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   CHECK(count_nan_sanitizers(b.shader) == 0u);
   ralloc_free(b.shader);
}

static void
test_partial_component_and_array_slice(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "partial_and_array");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *uv = nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
   nir_def *z = nir_flog2(&b, nir_channel(&b, uv, 0));

   /* 3D texture with (interp.x, interp.y, flog2): sanitize ONLY .z. */
   nir_def *coord3 = nir_vec3(&b, nir_channel(&b, uv, 0), nir_channel(&b, uv, 1), z);
   nir_tex_instr *t3 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_3D, false, coord3);

   /* 2D array texture with (interp.x, interp.y, flog2_slice): slice is not a
    * spatial coordinate, so 0 sanitizers added for t_arr. */
   nir_tex_instr *t_arr = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, true, coord3);

   /* 2D array texture with (flog2, interp.y, flog2_slice): sanitize ONLY .x. */
   nir_def *coord_arr2 = nir_vec3(&b, z, nir_channel(&b, uv, 1), z);
   nir_tex_instr *t_arr2 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, true, coord_arr2);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &t3->def, &t_arr->def), &t_arr2->def);
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after partial_and_array");
   CHECK(!coord_is_checked(t3, 0) && !coord_is_checked(t3, 1) &&
         coord_is_checked(t3, 2));
   CHECK(!coord_is_checked(t_arr, 0) && !coord_is_checked(t_arr, 1) &&
         !coord_is_checked(t_arr, 2));
   CHECK(coord_is_checked(t_arr2, 0) && !coord_is_checked(t_arr2, 1) &&
         !coord_is_checked(t_arr2, 2));
   /* Both t3.z and t_arr2.x reuse the single sanitizer emitted for z. */
   CHECK(count_nan_sanitizers(b.shader) == 1u);
   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   ralloc_free(b.shader);
}

static void
test_fsat_and_non_sampled_untouched(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "fsat_and_txf");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *in = nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
   nir_def *clamped = nir_fsat(&b, nir_flog2(&b, in));
   nir_tex_instr *t_sat = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, clamped);
   nir_tex_instr *t_txf = emit_tex(&b, nir_texop_txf, GLSL_SAMPLER_DIM_2D, false,
                                   nir_imm_ivec2(&b, 1, 2));
   nir_tex_instr *t_buf = emit_tex(&b, nir_texop_txf, GLSL_SAMPLER_DIM_BUF, false,
                                   nir_imm_int(&b, 3));

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &t_sat->def, &t_txf->def), &t_buf->def);
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   /* The only change is that the clamps now preserve NaN. */
   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   CHECK(count_nan_sanitizers(b.shader) == 0u);
   ralloc_free(b.shader);
}

static void
test_fp16_coord(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "fp16_coord");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *in = nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
   nir_def *c16 = nir_f2f16(&b, nir_flog2(&b, in));
   nir_tex_instr *tex = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, c16);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after fp16_coord");
   CHECK(count_nan_sanitizers(b.shader) == 2u);
   ralloc_free(b.shader);
}

static void
test_lod_array_coords(void)
{
   const struct {
      enum glsl_sampler_dim dim;
      unsigned comps;
      const char *name;
   } cases[] = {
      {GLSL_SAMPLER_DIM_1D, 1, "lod_1d_array"},
      {GLSL_SAMPLER_DIM_2D, 2, "lod_2d_array"},
      {GLSL_SAMPLER_DIM_CUBE, 3, "lod_cube_array"},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "%s", cases[i].name);
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in =
         nir_load_interpolated_input(&b, cases[i].comps, 32, bary,
                                     nir_imm_int(&b, 0));
      nir_def *coord = nir_flog2(&b, in);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_lod;
      tex->sampler_dim = cases[i].dim;
      tex->is_array = true;
      tex->coord_components = cases[i].comps;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, cases[i].name);
      CHECK(count_nan_sanitizers(b.shader) == cases[i].comps);
      ralloc_free(b.shader);
   }
}

static void
test_finite_clamped_3d_lut_and_single_sided_clamp_elided(void)
{
   /* 1. Finite-clamped 3D LUT coordinate (e.g. [0.5/N, 1 - 0.5/N]) followed by
    *    scale/bias cannot be NaN or +-Inf and needs zero sanitizers. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "lut3d_finite_clamp");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *hdr = nir_load_global(&b, 3, 32, base, .align_mul = 16);
      nir_def *logged = nir_flog2(&b, hdr);
      nir_def *clamped =
         nir_fmin(&b, nir_fmax(&b, logged, nir_imm_float(&b, 0.015625f)),
                  nir_imm_float(&b, 0.984375f));
      nir_def *scaled = nir_fadd_imm(&b, nir_fmul_imm(&b, clamped, 0.5f), 0.25f);
      nir_tex_instr *tex =
         emit_tex(&b, nir_texop_txl, GLSL_SAMPLER_DIM_3D, false, scaled);
      nir_store_global(&b, &tex->def, base, .align_mul = 16);

      /* The only change is that the clamps now preserve NaN. */
      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      CHECK(count_nan_sanitizers(b.shader) == 0u);
      nir_validate_shader(b.shader, "after lut3d_finite_clamp");
      ralloc_free(b.shader);
   }

   /* 2. Direct single-sided clamps fmax(x, finite) and fmin(y, finite) cannot
    *    produce NaN (only +Inf / -Inf, which fisnan leaves untouched). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "single_sided_clamp");
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in =
         nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
      nir_def *u = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, in, 0)),
                            nir_imm_float(&b, 0.0f));
      nir_def *v = nir_fmin(&b, nir_flog2(&b, nir_channel(&b, in, 1)),
                            nir_imm_float(&b, 1.0f));
      nir_tex_instr *tex = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                    false, nir_vec2(&b, u, v));
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      /* The only change is that the clamps now preserve NaN. */
      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      CHECK(count_nan_sanitizers(b.shader) == 0u);
      nir_validate_shader(b.shader, "after single_sided_clamp");
      ralloc_free(b.shader);
   }
}

static void
test_inf_to_nan_and_both_nan_minmax_still_sanitized(void)
{
   /* Contrasting safety cases:
    * - fmax(flog2(x), 0.0) can still be +Inf, so multiplying by 0.0 or taking
    *   ddx(+Inf) can synthesize NaN and MUST still be sanitized.
    * - fmax(flog2(x), flog2(y)) has NaN on both operands and MUST still be
    *   sanitized. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "inf_to_nan_contrast");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *in =
      nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
   nir_def *pos = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, in, 0)),
                           nir_imm_float(&b, 0.0f));
   nir_def *inf_times_zero = nir_fmul_imm(&b, pos, 0.0f);
   nir_def *inf_ddx = nir_ddx(&b, pos);
   nir_def *both_nan = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, in, 0)),
                                nir_flog2(&b, nir_channel(&b, in, 1)));

   nir_tex_instr *t0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                                nir_vec2(&b, inf_times_zero, inf_ddx));
   nir_tex_instr *t1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                                nir_vec2(&b, both_nan, nir_channel(&b, in, 1)));
   nir_store_output(&b, nir_fadd(&b, &t0->def, &t1->def), nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   CHECK(count_nan_sanitizers(b.shader) == 3u);
   nir_validate_shader(b.shader, "after inf_to_nan_contrast");
   ralloc_free(b.shader);
}

/* The NaN check in front of component comp of a texture coordinate, if any. */
static bool
coord_is_checked(nir_tex_instr *tex, unsigned comp)
{
   const int idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_scalar s = nir_scalar_resolved(tex->src[idx].src.ssa, comp);
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel;
}

static unsigned
count_clamps(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_op op = nir_instr_as_alu(instr)->op;
            count += op == nir_op_fmax || op == nir_op_fmax_agx ||
                     op == nir_op_fsat || op == nir_op_fclamp_pos;
         }
      }
   }
   return count;
}

static nir_def *
load_uv(nir_builder *b)
{
   nir_def *bary =
      nir_load_barycentric_pixel(b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   return nir_load_interpolated_input(b, 2, 32, bary, nir_imm_int(b, 0));
}

static void
test_components_tracked_apart_in_vector_alu(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "vector_alu");
   nir_def *uv = load_uv(&b);
   nir_def *mixed = nir_vec2(&b, nir_flog2(&b, nir_channel(&b, uv, 0)),
                             nir_channel(&b, uv, 1));
   nir_def *scaled =
      nir_ffma(&b, mixed, nir_imm_vec2(&b, 0.5f, 0.25f), uv);

   /* Only .x comes from the log. */
   nir_tex_instr *t0 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, scaled);
   /* The same vector swizzled in the ALU source. */
   nir_def *swapped = nir_fneg(&b, nir_swizzle(&b, scaled, (unsigned[]){1, 0}, 2));
   nir_tex_instr *t1 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, swapped);
   /* A dot product reads both components. */
   nir_def *dot = nir_fdot2(&b, scaled, uv);
   nir_tex_instr *t2 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                                nir_vec2(&b, nir_channel(&b, uv, 0), dot));
   nir_store_output(&b, nir_fadd(&b, nir_fadd(&b, &t0->def, &t1->def), &t2->def),
                    nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after vector_alu");
   CHECK(coord_is_checked(t0, 0) && !coord_is_checked(t0, 1));
   CHECK(!coord_is_checked(t1, 0) && coord_is_checked(t1, 1));
   CHECK(!coord_is_checked(t2, 0) && coord_is_checked(t2, 1));
   CHECK(count_nan_sanitizers(b.shader) == 3u);
   ralloc_free(b.shader);
}

static void
test_components_tracked_apart_in_phis(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "vector_phi");
   nir_def *uv = load_uv(&b);
   nir_def *x = nir_channel(&b, uv, 0), *y = nir_channel(&b, uv, 1);

   nir_push_if(&b, nir_flt_imm(&b, x, 0.5f));
   nir_def *then_uv = nir_vec2(&b, x, nir_fsqrt(&b, y));
   nir_push_else(&b, NULL);
   nir_def *else_uv = nir_fmul_imm(&b, uv, 2.0f);
   nir_pop_if(&b, NULL);
   nir_tex_instr *t_if =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_if_phi(&b, then_uv, else_uv));

   /* The first iteration samples a finite coordinate. Only the value from the
    * back edge, which is visited after the texture, may be NaN in .x. */
   nir_block *preheader = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 2, 32);
   nir_phi_instr_add_src(phi, preheader, uv);
   nir_tex_instr *t_loop =
      emit_tex(&b, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, &phi->def);
   nir_break_if(&b, nir_flt_imm(&b, nir_channel(&b, &t_loop->def, 0), 0.5f));
   nir_def *next = nir_vec2(&b, nir_flog2(&b, nir_channel(&b, &phi->def, 0)),
                            nir_fadd_imm(&b, nir_channel(&b, &phi->def, 1), 0.1f));
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);
   b.cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(&b, &phi->instr);
   b.cursor = nir_after_impl(b.impl);
   nir_store_output(&b, &t_if->def, nir_imm_int(&b, 0));
   nir_validate_shader(b.shader, "before vector_phi");

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after vector_phi");
   CHECK(!coord_is_checked(t_if, 0) && coord_is_checked(t_if, 1));
   CHECK(coord_is_checked(t_loop, 0) && !coord_is_checked(t_loop, 1));
   CHECK(count_nan_sanitizers(b.shader) == 2u);
   ralloc_free(b.shader);
}

static void
test_negated_infinity_is_clamped(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "neg_inf_clamp");
   nir_def *uv = load_uv(&b);
   /* fmax leaves +Inf, which fneg turns into -Inf. The lower bound removes it,
    * an upper bound does not. */
   nir_def *neg = nir_fneg(&b, nir_fmax(&b, nir_flog2(&b, uv),
                                        nir_imm_vec2(&b, 0.0f, 0.0f)));
   nir_def *lower = nir_fmax(&b, neg, nir_imm_vec2(&b, -8.0f, -8.0f));
   nir_def *upper = nir_fmin(&b, neg, nir_imm_vec2(&b, 8.0f, 8.0f));
   nir_def *coord = nir_vec2(&b, nir_channel(&b, lower, 0),
                             nir_channel(&b, upper, 1));
   nir_tex_instr *tex = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                                 nir_ffract(&b, coord));
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after neg_inf_clamp");
   CHECK(!coord_is_checked(tex, 0) && coord_is_checked(tex, 1));
   ralloc_free(b.shader);
}

static void
test_fast_math_clamp_is_kept(void)
{
   /* fmax(fsqrt(x), 0.0) without nir_fp_preserve_nan is fsqrt(x) to
    * nir_opt_algebraic, and that is NaN for a negative x. A coordinate that is
    * not checked because of the clamp needs the clamp to stay. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "fast_math_clamp");
   nir_def *uv = load_uv(&b);
   nir_def *x = nir_fmax(&b, nir_fsqrt(&b, nir_channel(&b, uv, 0)),
                         nir_imm_float(&b, 0.0f));
   CHECK(!nir_alu_instr_is_nan_preserve(nir_def_as_alu(x)));
   nir_tex_instr *tex = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                                 nir_vec2(&b, x, nir_channel(&b, uv, 1)));
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

   nir_shader *unlowered = nir_shader_clone(NULL, b.shader);
   while (nir_opt_algebraic(unlowered))
      ;
   nir_opt_dce(unlowered);
   CHECK(count_clamps(unlowered) == 0u);
   ralloc_free(unlowered);

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after fast_math_clamp");
   CHECK(count_nan_sanitizers(b.shader) == 0u);
   CHECK(nir_alu_instr_is_nan_preserve(nir_def_as_alu(x)));
   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   while (nir_opt_algebraic(b.shader))
      ;
   nir_opt_dce(b.shader);
   CHECK(count_clamps(b.shader) == 1u);
   ralloc_free(b.shader);
}

static void
test_soft_fault_bounded_ubo_vs_ssbo(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "soft_fault_ubo_vs_ssbo");
   nir_def *uv = load_uv(&b);
   nir_def *root = nir_load_root_agx(&b);
   nir_def *bound = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *dyn_off = nir_load_preamble(&b, 1, 32, .base = 1);

   /* Soft-fault robust scalar UBO loads use bounds_agx / bounds_lt_agx around
    * load_global_constant (plus pre-bounds load_global_constant_offset /
    * load_global_constant_bounded). All stay finite and need 0 sanitizers. */
   nir_def *ubo_s0 = nir_bounds_agx(
      &b, nir_load_global_constant(&b, 1, 32, root), nir_imm_int(&b, 4), bound);
   nir_def *ubo_s1 = nir_bounds_lt_agx(
      &b, nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 4)),
      dyn_off, bound);
   nir_def *ubo_off = nir_load_global_constant_offset(
      &b, 1, 32, root, nir_imm_int(&b, 8), .align_mul = 4);
   nir_def *ubo_bnd = nir_load_global_constant_bounded(
      &b, 1, 32, root, dyn_off, bound, .align_mul = 4);

   nir_def *c_ubo = nir_vec2(
      &b, nir_ffma(&b, nir_channel(&b, uv, 0), ubo_s0, ubo_off),
      nir_ffma(&b, nir_channel(&b, uv, 1), ubo_s1, ubo_bnd));
   nir_tex_instr *t_ubo =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, c_ubo);

   /* Contrasting SSBO loads wrapped in bounds_agx / bounds_lt_agx may still
    * contain NaN when in bounds and MUST still be sanitized. */
   nir_def *ssbo0 = nir_bounds_agx(
      &b, nir_load_global(&b, 1, 32, root, .align_mul = 4), nir_imm_int(&b, 4),
      bound);
   nir_def *ssbo1 = nir_bounds_lt_agx(
      &b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, root, 4), .align_mul = 4),
      dyn_off, bound);
   nir_tex_instr *t_ssbo =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, ssbo0, ssbo1));

   nir_store_output(&b, nir_fadd(&b, &t_ubo->def, &t_ssbo->def),
                    nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after soft_fault_ubo_vs_ssbo");
   CHECK(!coord_is_checked(t_ubo, 0) && !coord_is_checked(t_ubo, 1));
   CHECK(coord_is_checked(t_ssbo, 0) && coord_is_checked(t_ssbo, 1));
   CHECK(count_nan_sanitizers(b.shader) == 2u);
   ralloc_free(b.shader);
}

static void
test_single_sided_clamp_arithmetic(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "single_sided_arith");
   nir_def *uv = load_uv(&b);
   nir_def *ubo = nir_load_global_constant(&b, 1, 32, nir_load_root_agx(&b));
   nir_def *pos0 = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, uv, 0)),
                            nir_imm_float(&b, 0.0f));
   nir_def *pos1 = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, uv, 1)),
                            nir_imm_float(&b, 0.0f));

   /* Safe: +Inf * positive_const + const, +Inf / positive_const, +Inf + +Inf,
    * and (+Inf * negative_const) clamped below before ffract. */
   nir_def *ok_scale = nir_fadd_imm(&b, nir_fmul_imm(&b, pos0, 0.5f), 0.25f);
   nir_def *ok_div = nir_fdiv(&b, pos0, nir_imm_float(&b, 16.0f));
   nir_def *ok_add = nir_fadd(&b, pos0, pos1);
   nir_def *ok_neg_clamped =
      nir_ffract(&b, nir_fmax(&b, nir_fmul_imm(&b, pos0, -0.5f),
                              nir_imm_float(&b, -8.0f)));

   nir_tex_instr *t_ok0 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, ok_scale, ok_div));
   nir_tex_instr *t_ok1 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, ok_add, ok_neg_clamped));

   /* Unsafe contrasts: +Inf - +Inf, +Inf * unknown (may be 0), +Inf / 0,
    * and +Inf / +Inf. */
   nir_def *bad_sub = nir_fsub(&b, pos0, pos1);
   nir_def *bad_mul_ubo = nir_fmul(&b, pos0, ubo);
   nir_def *bad_div0 = nir_fdiv(&b, pos0, nir_imm_float(&b, 0.0f));
   nir_def *bad_div_inf =
      nir_fdiv(&b, pos0, nir_fmax(&b, nir_flog2(&b, nir_channel(&b, uv, 1)),
                                  nir_imm_float(&b, 1e-6f)));

   nir_tex_instr *t_bad0 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, bad_sub, bad_mul_ubo));
   nir_tex_instr *t_bad1 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, bad_div0, bad_div_inf));

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &t_ok0->def, &t_ok1->def),
                           nir_fadd(&b, &t_bad0->def, &t_bad1->def));
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after single_sided_arith");
   CHECK(!coord_is_checked(t_ok0, 0) && !coord_is_checked(t_ok0, 1));
   CHECK(!coord_is_checked(t_ok1, 0) && !coord_is_checked(t_ok1, 1));
   CHECK(coord_is_checked(t_bad0, 0) && coord_is_checked(t_bad0, 1));
   CHECK(coord_is_checked(t_bad1, 0) && coord_is_checked(t_bad1, 1));
   CHECK(count_nan_sanitizers(b.shader) == 4u);
   ralloc_free(b.shader);
}

static void
test_trig_exp2_and_fp16_int_conversions(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "trig_exp2_fp16_int");
   nir_def *uv = load_uv(&b);
   nir_def *ubo = nir_load_global_constant(&b, 1, 32, nir_load_root_agx(&b));
   nir_def *pid = nir_load_primitive_id(&b);

   /* Finite trig and exp2 stay non-NaN. */
   nir_def *ok_trig = nir_vec2(&b, nir_fsin(&b, nir_channel(&b, uv, 0)),
                               nir_fcos(&b, nir_channel(&b, uv, 1)));
   nir_def *ok_exp =
      nir_vec2(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, nir_fexp2(&b, nir_channel(&b, uv, 0)), 0.5f), 0.25f),
               nir_fmul(&b, nir_fmin(&b, nir_fexp2(&b, nir_channel(&b, uv, 1)),
                                     nir_imm_float(&b, 1.0f)),
                        ubo));

   nir_tex_instr *t_ok_trig =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, ok_trig);
   nir_tex_instr *t_ok_exp =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, ok_exp);

   /* u2f16(u32) cannot be NaN directly; i2f16(i16) is always finite even when
    * multiplied by 0.0. */
   nir_def *u16_from_32 = nir_u2f16(&b, pid);
   nir_def *i16_from_16 = nir_i2f16(&b, nir_u2u16(&b, pid));
   nir_def *ok_fp16 =
      nir_vec2(&b, u16_from_32,
               nir_fmul(&b, i16_from_16, nir_imm_float16(&b, 0.0f)));
   nir_tex_instr *t_ok_fp16 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, ok_fp16);

   /* Unsafe contrasts: sin(+Inf), exp2(NaN), exp2(finite)*0, and overflowing
    * u2f16(u32)*0 / i2f16(i32)*0. */
   nir_def *pos = nir_fmax(&b, nir_flog2(&b, nir_channel(&b, uv, 0)),
                           nir_imm_float(&b, 0.0f));
   nir_tex_instr *t_bad0 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fsin(&b, pos),
               nir_fexp2(&b, nir_flog2(&b, nir_channel(&b, uv, 0)))));
   nir_tex_instr *t_bad1 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul_imm(&b, nir_fexp2(&b, nir_channel(&b, uv, 0)), 0.0f),
               nir_channel(&b, uv, 1)));
   nir_def *bad_fp16 = nir_vec2(
      &b, nir_fmul(&b, u16_from_32, nir_imm_float16(&b, 0.0f)),
      nir_fmul(&b, nir_i2f16(&b, pid), nir_imm_float16(&b, 0.0f)));
   nir_tex_instr *t_bad_fp16 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, bad_fp16);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &t_ok_trig->def, &t_ok_exp->def),
                           nir_fadd(&b, &t_ok_fp16->def,
                                    nir_fadd(&b, &t_bad0->def,
                                             nir_fadd(&b, &t_bad1->def,
                                                      &t_bad_fp16->def))));
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after trig_exp2_fp16_int");
   CHECK(!coord_is_checked(t_ok_trig, 0) && !coord_is_checked(t_ok_trig, 1));
   CHECK(!coord_is_checked(t_ok_exp, 0) && !coord_is_checked(t_ok_exp, 1));
   CHECK(!coord_is_checked(t_ok_fp16, 0) && !coord_is_checked(t_ok_fp16, 1));
   CHECK(coord_is_checked(t_bad0, 0) && coord_is_checked(t_bad0, 1));
   CHECK(coord_is_checked(t_bad1, 0) && !coord_is_checked(t_bad1, 1));
   CHECK(coord_is_checked(t_bad_fp16, 0) && coord_is_checked(t_bad_fp16, 1));
   CHECK(count_nan_sanitizers(b.shader) == 5u);
   ralloc_free(b.shader);
}

static void
test_nonneg_fsqrt_and_positive_normalize_log_div(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "nonneg_pos_ops");
   nir_def *uv = load_uv(&b);
   nir_def *x = nir_channel(&b, uv, 0);
   nir_def *y = nir_channel(&b, uv, 1);
   nir_def *ubo = nir_load_global_constant(&b, 1, 32, nir_load_root_agx(&b));
   nir_def *hdr = nir_load_global(&b, 1, 32, nir_load_root_agx(&b), .align_mul = 4);
   nir_def *v = nir_vec3(&b, x, y, ubo);

   /* Non-negative fsqrt forms. */
   nir_def *clamped_log = nir_fmax(&b, nir_flog2(&b, x), nir_imm_float(&b, 0.0f));
   nir_def *sq0 = nir_fsqrt(&b, clamped_log);
   nir_def *sq1 = nir_fsqrt(&b, nir_fsat(&b, nir_flog2(&b, y)));
   nir_def *sq2 = nir_fsqrt(&b, nir_fabs(&b, x));
   nir_def *sq3 = nir_fsqrt(&b, nir_fmul(&b, x, x));
   nir_def *sq4 = nir_fsqrt(&b, nir_fdot3(&b, v, v));
   nir_tex_instr *t_sq0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, sq0, sq1));
   nir_tex_instr *t_sq1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_3D,
                                   false, nir_vec3(&b, sq2, sq3, sq4));

   /* normalize(v) with positive epsilon in both fdot3 and scalarized ffma forms. */
   nir_def *len2_dot = nir_fadd_imm(&b, nir_fdot3(&b, v, v), 1e-6f);
   nir_def *norm_dot = nir_fmul(&b, v, nir_frsq(&b, len2_dot));
   nir_def *len2_fma = nir_ffma(
      &b, ubo, ubo,
      nir_ffma(&b, y, y, nir_ffma(&b, x, x, nir_imm_float(&b, 1e-6f))));
   nir_def *norm_fma = nir_fmul(&b, v, nir_frsq(&b, len2_fma));
   nir_tex_instr *t_norm0 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_CUBE, false, norm_dot);
   nir_tex_instr *t_norm1 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_CUBE, false, norm_fma);

   /* Positive-clamped log2, division, and reciprocal. */
   nir_def *log_pos =
      nir_fadd_imm(&b, nir_fmul_imm(&b, nir_flog2(&b, nir_fmax(&b, hdr, nir_imm_float(&b, 1e-6f))), 0.5f), 0.25f);
   nir_def *log_bounded = nir_fmul(
      &b, nir_flog2(&b, nir_fmin(&b, nir_fmax(&b, hdr, nir_imm_float(&b, 1e-6f)),
                                 nir_imm_float(&b, 65504.0f))),
      ubo);
   nir_def *pos_w = nir_fmax(&b, ubo, nir_imm_float(&b, 1e-6f));
   nir_def *proj_div = nir_fdiv(&b, x, pos_w);
   nir_def *proj_rcp = nir_fmul(&b, y, nir_frcp(&b, pos_w));
   nir_tex_instr *t_pos0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                    false, nir_vec2(&b, log_pos, log_bounded));
   nir_tex_instr *t_pos1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                    false, nir_vec2(&b, proj_div, proj_rcp));

   /* Contrasting unsafe cases:
    * - fsqrt(x) (may be negative), fsqrt(fabs(flog2(x))) (may be NaN)
    * - frsq(dot(v, v)) without epsilon (may be 0)
    * - flog2(fmax(hdr, 0.0)) (may be 0)
    * - frcp(f2f16(1e-6f)) (fp32 normal narrows to fp16 subnormal/zero)
    * - frcp(loop_phi) where loop halves phi *= 0.5 each iteration */
   nir_tex_instr *t_bad_sq = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fsqrt(&b, x), nir_fsqrt(&b, nir_fabs(&b, nir_flog2(&b, x)))));
   nir_tex_instr *t_bad_zero = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul(&b, x, nir_frsq(&b, nir_fdot3(&b, v, v))),
               nir_flog2(&b, nir_fmax(&b, hdr, nir_imm_float(&b, 0.0f)))));
   nir_def *narrow_rcp =
      nir_frcp(&b, nir_f2f16(&b, nir_fmax(&b, ubo, nir_imm_float(&b, 1e-6f))));
   nir_tex_instr *t_bad_narrow = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, narrow_rcp, nir_imm_float16(&b, 0.5f)));

   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_block *preheader = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, preheader, one);
   nir_tex_instr *t_bad_loop = emit_tex(
      &b, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_frcp(&b, &phi->def), y));
   nir_break_if(&b, nir_flt_imm(&b, nir_channel(&b, &t_bad_loop->def, 0), 0.5f));
   nir_def *halved = nir_fmul_imm(&b, &phi->def, 0.5f);
   nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), halved);
   nir_pop_loop(&b, loop);
   b.cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(&b, &phi->instr);
   b.cursor = nir_after_impl(b.impl);

   nir_def *sum = nir_fadd(
      &b, nir_fadd(&b, nir_fadd(&b, &t_sq0->def, &t_sq1->def),
                   nir_fadd(&b, &t_norm0->def, &t_norm1->def)),
      nir_fadd(&b, nir_fadd(&b, &t_pos0->def, &t_pos1->def),
               nir_fadd(&b, nir_fadd(&b, &t_bad_sq->def, &t_bad_zero->def),
                        &t_bad_narrow->def)));
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after nonneg_pos_ops");
   CHECK(nir_alu_instr_is_nan_preserve(nir_def_as_alu(clamped_log)));
   CHECK(!coord_is_checked(t_sq0, 0) && !coord_is_checked(t_sq0, 1));
   CHECK(!coord_is_checked(t_sq1, 0) && !coord_is_checked(t_sq1, 1) &&
         !coord_is_checked(t_sq1, 2));
   CHECK(!coord_is_checked(t_norm0, 0) && !coord_is_checked(t_norm0, 1) &&
         !coord_is_checked(t_norm0, 2));
   CHECK(!coord_is_checked(t_norm1, 0) && !coord_is_checked(t_norm1, 1) &&
         !coord_is_checked(t_norm1, 2));
   CHECK(!coord_is_checked(t_pos0, 0) && !coord_is_checked(t_pos0, 1));
   CHECK(!coord_is_checked(t_pos1, 0) && !coord_is_checked(t_pos1, 1));
   CHECK(coord_is_checked(t_bad_sq, 0) && coord_is_checked(t_bad_sq, 1));
   CHECK(coord_is_checked(t_bad_zero, 0) && coord_is_checked(t_bad_zero, 1));
   CHECK(coord_is_checked(t_bad_narrow, 0) && !coord_is_checked(t_bad_narrow, 1));
   CHECK(coord_is_checked(t_bad_loop, 0) && !coord_is_checked(t_bad_loop, 1));
   CHECK(count_nan_sanitizers(b.shader) == 6u);
   ralloc_free(b.shader);
}

static void
test_narrowing_float_conversion_overflow(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "narrowing_float_overflow");
   nir_def *root = nir_load_root_agx(&b);
   nir_def *f32_ubo = nir_load_global_constant(&b, 1, 32, root);

   /* Narrowing f2f16 / f2f16_rtne can overflow finite fp32 (> 65504.0f) to +Inf
    * (or -Inf), so h * 0.0f16 can produce NaN and MUST keep its sanitizer. */
   nir_def *h_rtne = nir_f2f16_rtne(&b, f32_ubo);
   nir_def *h_def = nir_f2f16(&b, f32_ubo);
   nir_def *nan_rtne = nir_fmul_imm(&b, h_rtne, 0.0);
   nir_def *nan_def = nir_fmul_imm(&b, h_def, 0.0);

   /* Narrowing f2f16_rtz clamps finite overflow to +-65504.0, so finite * 0
    * remains finite; widening f2f32(f16) also preserves finiteness. */
   nir_def *h_rtz = nir_f2f16_rtz(&b, f32_ubo);
   nir_def *fin_rtz = nir_fmul_imm(&b, h_rtz, 0.0);
   nir_def *fin_widen = nir_fmul_imm(&b, nir_f2f32(&b, h_rtz), 0.0);

   /* Narrowing f2f32 from fp64 can overflow finite fp64 (> FLT_MAX) to +-Inf. */
   nir_def *f64_ubo = nir_load_global_constant(&b, 1, 64, root);
   nir_def *nan_f64 = nir_fmul_imm(&b, nir_f2f32(&b, f64_ubo), 0.0);

   nir_tex_instr *t_rtne = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_f2f32(&b, nan_rtne), nir_imm_float(&b, 0.5f)));
   nir_tex_instr *t_def = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_f2f32(&b, nan_def), nir_imm_float(&b, 0.5f)));
   nir_tex_instr *t_rtz = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_f2f32(&b, fin_rtz), fin_widen));
   nir_tex_instr *t_f64 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nan_f64, nir_imm_float(&b, 0.5f)));

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, &t_rtne->def, &t_def->def),
                           nir_fadd(&b, &t_rtz->def, &t_f64->def));
   nir_store_output(&b, sum, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after narrowing_float_overflow");
   CHECK(coord_is_checked(t_rtne, 0) && !coord_is_checked(t_rtne, 1));
   CHECK(coord_is_checked(t_def, 0) && !coord_is_checked(t_def, 1));
   CHECK(!coord_is_checked(t_rtz, 0) && !coord_is_checked(t_rtz, 1));
   CHECK(coord_is_checked(t_f64, 0) && !coord_is_checked(t_f64, 1));
   CHECK(count_nan_sanitizers(b.shader) == 3u);
   ralloc_free(b.shader);
}

static void
test_fdiv_subnormal_and_small_const_divisor(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "fdiv_subnormal_small");
   nir_def *root = nir_load_root_agx(&b);
   nir_def *x32 = nir_load_global_constant(&b, 1, 32, root);
   nir_def *x16 = nir_load_global_constant(&b, 1, 16, root);
   nir_def *x64 = nir_load_global_constant(&b, 1, 64, root);

   /* 1. Subnormal constant divisors flush to 0.0 under FTZ and MUST be
    *    sanitized even when used directly as texture coordinates. */
   nir_def *sub32 = nir_fdiv(&b, x32, nir_imm_float(&b, 1e-40f));
   nir_def *sub16 = nir_fdiv(&b, x16, nir_imm_float16(&b, 0x1p-15f));
   nir_def *sub64 =
      nir_f2f32(&b, nir_fdiv(&b, x64, nir_imm_double(&b, 0x1p-1030)));

   nir_tex_instr *t_sub32 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, sub32, sub64));
   nir_tex_instr *t_sub16 =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, sub16, nir_imm_float16(&b, 0.5f)));

   /* 2. Small normal constant divisors (min_normal <= |v| < 1.0) cannot
    *    produce NaN directly, but CAN overflow finite inputs to +-Inf, so
    *    downstream q * 0.0 and q - q MUST be sanitized. */
   nir_def *q_small32 = nir_fdiv(&b, x32, nir_imm_float(&b, 0.25f));
   nir_def *q_small32_neg = nir_fdiv(&b, x32, nir_imm_float(&b, -1e-20f));
   nir_def *q_small16 = nir_fdiv(&b, x16, nir_imm_float16(&b, 0.5f));

   nir_tex_instr *t_small_direct =
      emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
               nir_vec2(&b, q_small32, q_small32_neg));
   nir_tex_instr *t_small_nan32 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul_imm(&b, q_small32, 0.0f),
               nir_fsub(&b, q_small32, q_small32)));
   nir_tex_instr *t_small_nan_neg = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul_imm(&b, q_small32_neg, 0.0f),
               nir_imm_float(&b, 0.5f)));
   nir_tex_instr *t_small_nan16 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul(&b, q_small16, nir_imm_float16(&b, 0.0f)),
               nir_imm_float16(&b, 0.5f)));

   /* 3. Contrasting normal constant divisors with |v| >= 1.0 cannot overflow
    *    finite inputs, so q * 0.0 and q - q stay finite. */
   nir_def *q_safe32 = nir_fdiv(&b, x32, nir_imm_float(&b, 2.0f));
   nir_def *q_safe16 = nir_fdiv(&b, x16, nir_imm_float16(&b, -2.0f));
   nir_tex_instr *t_safe32 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul_imm(&b, q_safe32, 0.0f),
               nir_fsub(&b, q_safe32, q_safe32)));
   nir_tex_instr *t_safe16 = emit_tex(
      &b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
      nir_vec2(&b, nir_fmul(&b, q_safe16, nir_imm_float16(&b, 0.0f)),
               nir_imm_float16(&b, 0.5f)));

   nir_def *acc = nir_fadd(&b, &t_sub32->def, &t_sub16->def);
   acc = nir_fadd(&b, acc, &t_small_direct->def);
   acc = nir_fadd(&b, acc, &t_small_nan32->def);
   acc = nir_fadd(&b, acc, &t_small_nan_neg->def);
   acc = nir_fadd(&b, acc, &t_small_nan16->def);
   acc = nir_fadd(&b, acc, &t_safe32->def);
   acc = nir_fadd(&b, acc, &t_safe16->def);
   nir_store_output(&b, acc, nir_imm_int(&b, 0));

   CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after fdiv_subnormal_small");
   CHECK(coord_is_checked(t_sub32, 0) && coord_is_checked(t_sub32, 1));
   CHECK(coord_is_checked(t_sub16, 0) && !coord_is_checked(t_sub16, 1));
   CHECK(!coord_is_checked(t_small_direct, 0) &&
         !coord_is_checked(t_small_direct, 1));
   CHECK(coord_is_checked(t_small_nan32, 0) &&
         coord_is_checked(t_small_nan32, 1));
   CHECK(coord_is_checked(t_small_nan_neg, 0) &&
         !coord_is_checked(t_small_nan_neg, 1));
   CHECK(coord_is_checked(t_small_nan16, 0) &&
         !coord_is_checked(t_small_nan16, 1));
   CHECK(!coord_is_checked(t_safe32, 0) && !coord_is_checked(t_safe32, 1));
   CHECK(!coord_is_checked(t_safe16, 0) && !coord_is_checked(t_safe16, 1));
   CHECK(count_nan_sanitizers(b.shader) == 7u);
   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   ralloc_free(b.shader);
}

static void
test_existing_nan_sanitizer_idempotent(void)
{
   /* 1. Existing NaN-preserving bcsel(fneu/feq(x, x), ...) checks clear NF_NAN
    *    and do not get double-sanitized. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "existing_san_ok");
      nir_def *uv = load_uv(&b);
      nir_def *z = nir_flog2(&b, nir_channel(&b, uv, 0));
      b.fp_math_ctrl |= nir_fp_preserve_nan;
      nir_def *ne_z = nir_fneu(&b, z, z);
      nir_def *eq_z = nir_feq(&b, z, z);
      b.fp_math_ctrl &= ~nir_fp_preserve_nan;
      nir_def *san_fneu =
         nir_bcsel(&b, ne_z, nir_imm_float(&b, 0.0f), z);
      nir_def *san_feq = nir_bcsel(&b, eq_z, z, nir_imm_float(&b, 0.0f));

      nir_tex_instr *tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, san_fneu, san_feq));
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after existing_san_ok");
      ralloc_free(b.shader);
   }

   /* 2. Contrasts: sanitized +-Inf multiplied by 0.0 and fast-math (non-NaN-
    *    preserving) fneu(x, x) checks MUST still be sanitized. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "existing_san_unsafe");
      nir_def *uv = load_uv(&b);
      nir_def *z = nir_flog2(&b, nir_channel(&b, uv, 0));
      b.fp_math_ctrl |= nir_fp_preserve_nan;
      nir_def *nan_z = nir_fneu(&b, z, z);
      b.fp_math_ctrl &= ~nir_fp_preserve_nan;
      nir_def *san_mul0 = nir_fmul_imm(
         &b, nir_bcsel(&b, nan_z, nir_imm_float(&b, 0.0f), z),
         0.0f);
      nir_def *san_fast =
         nir_bcsel(&b, nir_fneu(&b, z, z), nir_imm_float(&b, 0.0f), z);

      nir_tex_instr *tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, san_mul0, san_fast));
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      CHECK(count_nan_sanitizers(b.shader) == 2u);
      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after existing_san_unsafe");
      CHECK(coord_is_checked(tex, 0) && coord_is_checked(tex, 1));
      CHECK(count_nan_sanitizers(b.shader) == 4u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }
}

static void
test_dedup_same_block_and_dominated(void)
{
   /* 1. Duplicated scalar within a single tex coord, reused in same block, and
    *    reused inside a dominated child block. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "dedup_dominated");
      nir_def *uv = load_uv(&b);
      nir_def *u = nir_flog2(&b, nir_channel(&b, uv, 0));
      nir_def *v = nir_flog2(&b, nir_channel(&b, uv, 1));

      nir_tex_instr *t0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, u, u));
      nir_tex_instr *t1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, u, v));
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_tex_instr *t2 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, u, v));
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, &t2->def, &t1->def);
      nir_store_output(&b, nir_fadd(&b, &t0->def, res), nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after dedup_dominated");
      CHECK(coord_is_checked(t0, 0) && coord_is_checked(t0, 1));
      CHECK(coord_is_checked(t1, 0) && coord_is_checked(t1, 1));
      CHECK(coord_is_checked(t2, 0) && coord_is_checked(t2, 1));
      CHECK(count_nan_sanitizers(b.shader) == 2u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Long-span dominated reuse: tex-only u still merges (+0 live regs),
    *    while w (also has non-tex uses) splits so an extra live register is
    *    not stretched across >128 instructions. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "dedup_dom_long_span");
      nir_def *uv = load_uv(&b);
      nir_def *u = nir_flog2(&b, nir_channel(&b, uv, 0));
      nir_def *w = nir_flog2(&b, nir_channel(&b, uv, 1));

      nir_tex_instr *t0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, u, w));
      nir_def *pad = nir_channel(&b, &t0->def, 0);
      for (unsigned i = 0; i < 200; i++)
         pad = nir_fadd_imm(&b, pad, 1.0f);
      nir_tex_instr *t1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                   false, nir_vec2(&b, u, w));

      nir_def *out = nir_fadd(&b, nir_fadd(&b, &t0->def, &t1->def),
                              nir_vec4(&b, w, pad, pad, pad));
      nir_store_output(&b, out, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after dedup_dom_long_span");
      CHECK(coord_is_checked(t0, 0) && coord_is_checked(t0, 1));
      CHECK(coord_is_checked(t1, 0) && coord_is_checked(t1, 1));
      /* 1 (tex-only u) + 2 (non-tex w split across >128-instr gap) = 3. */
      CHECK(count_nan_sanitizers(b.shader) == 3u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }
}

static void
test_dedup_sibling_if_and_if_else_hoist(void)
{
   /* 1. Direct if/else sharing a coordinate with a large tail in the then arm:
    *    hoisting before the if is non-speculative, does not stretch either
    *    arm's live range, and emits 1 sanitizer shared across both arms. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "dedup_if_else");
      nir_def *uv = load_uv(&b);
      nir_def *u = nir_flog2(&b, nir_channel(&b, uv, 0));

      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_tex_instr *t_then =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, nir_channel(&b, uv, 1)));
      nir_def *pad = nir_channel(&b, &t_then->def, 0);
      for (unsigned i = 0; i < 600; i++)
         pad = nir_fadd_imm(&b, pad, 1.0f);
      nir_def *then_out = nir_vec4(&b, pad, pad, pad, pad);
      nir_push_else(&b, NULL);
      nir_tex_instr *t_else =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, nir_channel(&b, uv, 1)));
      nir_tex_instr *t_else2 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, nir_channel(&b, uv, 1)));
      nir_def *else_out = nir_fadd(&b, &t_else->def, &t_else2->def);
      nir_pop_if(&b, NULL);

      nir_def *phi = nir_if_phi(&b, then_out, else_out);
      /* Non-tex use of u keeps u live after the if/else. */
      nir_store_output(&b, nir_fadd(&b, phi, nir_vec4(&b, u, u, u, u)),
                       nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after dedup_if_else");
      CHECK(coord_is_checked(t_then, 0) && !coord_is_checked(t_then, 1));
      CHECK(coord_is_checked(t_else, 0) && !coord_is_checked(t_else, 1));
      CHECK(coord_is_checked(t_else2, 0) && !coord_is_checked(t_else2, 1));
      CHECK(count_nan_sanitizers(b.shader) == 1u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Sibling if blocks:
    *    - u (tex-only uses) merges across >600 instructions -> 1 sanitizer.
    *    - v (non-tex use, nearby sibling ifs <=128 span) merges -> 1 sanitizer.
    *    - w (non-tex use, >600 instructions apart) splits -> 2 sanitizers. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "dedup_sibling_ifs");
      nir_def *uv = load_uv(&b);
      nir_def *x = nir_channel(&b, uv, 0);
      nir_def *y = nir_channel(&b, uv, 1);
      nir_def *u = nir_flog2(&b, x);
      nir_def *v = nir_flog2(&b, y);
      nir_def *w = nir_fsqrt(&b, x);

      nir_push_if(&b, nir_flt_imm(&b, x, 0.25f));
      nir_tex_instr *tu0 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, v));
      nir_tex_instr *tw0 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, w, y));
      nir_def *t0_sum = nir_fadd(&b, &tu0->def, &tw0->def);
      nir_push_else(&b, NULL);
      nir_def *e0_zero = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      nir_pop_if(&b, NULL);
      nir_def *r0 = nir_if_phi(&b, t0_sum, e0_zero);

      nir_push_if(&b, nir_flt_imm(&b, y, 0.5f));
      nir_tex_instr *tv1 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, x, v));
      nir_pop_if(&b, NULL);
      nir_def *r1 = nir_if_phi(&b, &tv1->def, r0);

      /* Insert >128 instructions so w splits into 2 local sanitizers while
       * tex-only u still shares a single hoisted sanitizer. */
      nir_def *pad = nir_channel(&b, r1, 0);
      for (unsigned i = 0; i < 600; i++)
         pad = nir_fadd_imm(&b, pad, 1.0f);

      nir_push_if(&b, nir_flt_imm(&b, x, 0.75f));
      nir_tex_instr *tu2 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, y));
      nir_tex_instr *tw1 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, w, y));
      nir_def *t2_sum = nir_fadd(&b, &tu2->def, &tw1->def);
      nir_push_else(&b, NULL);
      nir_def *e2_pad = nir_vec4(&b, pad, pad, pad, pad);
      nir_pop_if(&b, NULL);
      nir_def *r2 = nir_if_phi(&b, t2_sum, e2_pad);

      /* Non-tex uses of v and w (u remains tex-only). */
      nir_def *out = nir_fadd(&b, r2, nir_vec4(&b, v, w, pad, pad));
      nir_store_output(&b, out, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after dedup_sibling_ifs");
      CHECK(coord_is_checked(tu0, 0) && coord_is_checked(tu0, 1));
      CHECK(coord_is_checked(tw0, 0) && !coord_is_checked(tw0, 1));
      CHECK(!coord_is_checked(tv1, 0) && coord_is_checked(tv1, 1));
      CHECK(coord_is_checked(tu2, 0) && !coord_is_checked(tu2, 1));
      CHECK(coord_is_checked(tw1, 0) && !coord_is_checked(tw1, 1));
      /* 1 (u) + 1 (v) + 2 (w split across 600-instr gap) = 4 sanitizers. */
      CHECK(count_nan_sanitizers(b.shader) == 4u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Unreachable block sharing a coordinate with a reachable block does not
    *    crash or corrupt dominance. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "dedup_unreachable");
      nir_def *uv = load_uv(&b);
      nir_def *u = nir_flog2(&b, nir_channel(&b, uv, 0));

      nir_tex_instr *t_live =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, nir_channel(&b, uv, 1)));
      nir_store_output(&b, &t_live->def, nir_imm_int(&b, 0));

      nir_def *cond2 = nir_flt_imm(&b, nir_channel(&b, uv, 1), 0.5f);
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, uv, 0), 0.5f));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
      nir_jump(&b, nir_jump_return);

      /* Unreachable code after unconditional return. */
      nir_push_if(&b, cond2);
      nir_tex_instr *t_dead =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, u, nir_channel(&b, uv, 1)));
      nir_store_output(&b, &t_dead->def, nir_imm_int(&b, 0));
      nir_pop_if(&b, NULL);

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after dedup_unreachable");
      CHECK(coord_is_checked(t_live, 0) && !coord_is_checked(t_live, 1));
      CHECK(coord_is_checked(t_dead, 0) && !coord_is_checked(t_dead, 1));
      CHECK(count_nan_sanitizers(b.shader) == 2u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }
}

static unsigned
count_alu_op(nir_shader *nir, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}

static void
test_bcsel_float_cmp_guards(void)
{
   /* 1. Manual clamps and guarded math skip NaN sanitization, while unsafe
    *    branch polarities, subnormal thresholds, and <1.0 guarded divides
    *    multiplied by 0.0 are still sanitized. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "bcsel_cmp_guards");
      nir_def *uv = load_uv(&b);
      nir_def *u = nir_channel(&b, uv, 0);
      nir_def *v = nir_channel(&b, uv, 1);
      nir_def *x = nir_flog2(&b, u);
      nir_def *d = nir_flog2(&b, v);

      /* Safe manual clamps and dual unordered guard. */
      nir_def *cmp_ge = nir_fge(&b, x, nir_imm_float(&b, 0.0f));
      nir_def *ok_clamp_lo = nir_bcsel(&b, cmp_ge, x, nir_imm_float(&b, 0.0f));
      nir_def *ok_clamp_hi =
         nir_bcsel(&b, nir_flt(&b, x, nir_imm_float(&b, 1.0f)), x,
                   nir_imm_float(&b, 1.0f));
      nir_def *ok_fltu =
         nir_bcsel(&b, nir_fltu(&b, x, nir_imm_float(&b, 0.0f)),
                   nir_imm_float(&b, 0.0f), x);

      /* Safe guarded sqrt, div, rsq, log2, fabs-guarded div, and >=2.0 div*0. */
      nir_def *ok_sqrt =
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 0.0f)),
                   nir_fsqrt(&b, d), nir_imm_float(&b, 0.0f));
      nir_def *ok_div =
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 1e-4f)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f));
      nir_def *ok_rsq =
         nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 1e-4f), d),
                   nir_frsq(&b, d), nir_imm_float(&b, 0.0f));
      nir_def *ok_log =
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 1e-4f)),
                   nir_flog2(&b, d), nir_imm_float(&b, 0.0f));
      nir_def *ok_abs_div =
         nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 1e-4f), nir_fabs(&b, d)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f));
      nir_def *ok_div_ge2_mul0 = nir_fmul_imm(
         &b,
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 2.0f)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f)),
         0.0f);

      nir_tex_instr *t_ok0 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, ok_clamp_lo, ok_clamp_hi));
      nir_tex_instr *t_ok1 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, ok_fltu, ok_sqrt));
      nir_tex_instr *t_ok2 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, ok_div, ok_rsq));
      nir_tex_instr *t_ok3 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, ok_log, ok_abs_div));
      nir_tex_instr *t_ok4 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, ok_div_ge2_mul0, u));

      /* Unsafe contrasts:
       * - flt(x, 0) false arm takes NaN
       * - fgeu(x, 0) true arm takes NaN
       * - fneu(d, 0) true arm takes NaN and subnormals
       * - flt(0, d) allows positive subnormals that FTZ to 0 in fdiv
       * - fge(d, 1e-40) subnormal threshold < min_normal
       * - fge(d, 1e-4) div * 0.0 can overflow finite u / 1e-4 -> Inf * 0 = NaN
       */
      nir_def *bad_wrong_arm =
         nir_bcsel(&b, nir_flt(&b, x, nir_imm_float(&b, 0.0f)),
                   nir_imm_float(&b, 0.0f), x);
      nir_def *bad_fgeu =
         nir_bcsel(&b, nir_fgeu(&b, x, nir_imm_float(&b, 0.0f)), x,
                   nir_imm_float(&b, 0.0f));
      nir_def *bad_fneu_div =
         nir_bcsel(&b, nir_fneu(&b, d, nir_imm_float(&b, 0.0f)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f));
      nir_def *bad_gt0_div =
         nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), d),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f));
      nir_def *bad_subnorm_div =
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 1e-40f)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f));
      nir_def *bad_small_div_mul0 = nir_fmul_imm(
         &b,
         nir_bcsel(&b, nir_fge(&b, d, nir_imm_float(&b, 1e-4f)),
                   nir_fdiv(&b, u, d), nir_imm_float(&b, 0.0f)),
         0.0f);

      nir_tex_instr *t_bad0 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, bad_wrong_arm, bad_fgeu));
      nir_tex_instr *t_bad1 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, bad_fneu_div, bad_gt0_div));
      nir_tex_instr *t_bad2 =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, bad_subnorm_div, bad_small_div_mul0));

      nir_def *acc = nir_fadd(&b, &t_ok0->def, &t_ok1->def);
      acc = nir_fadd(&b, acc, &t_ok2->def);
      acc = nir_fadd(&b, acc, &t_ok3->def);
      acc = nir_fadd(&b, acc, &t_ok4->def);
      acc = nir_fadd(&b, acc, &t_bad0->def);
      acc = nir_fadd(&b, acc, &t_bad1->def);
      acc = nir_fadd(&b, acc, &t_bad2->def);
      nir_store_output(&b, acc, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after bcsel_cmp_guards");
      CHECK(nir_alu_instr_is_nan_preserve(nir_def_as_alu(cmp_ge)));
      CHECK(!coord_is_checked(t_ok0, 0) && !coord_is_checked(t_ok0, 1));
      CHECK(!coord_is_checked(t_ok1, 0) && !coord_is_checked(t_ok1, 1));
      CHECK(!coord_is_checked(t_ok2, 0) && !coord_is_checked(t_ok2, 1));
      CHECK(!coord_is_checked(t_ok3, 0) && !coord_is_checked(t_ok3, 1));
      CHECK(!coord_is_checked(t_ok4, 0) && !coord_is_checked(t_ok4, 1));
      CHECK(coord_is_checked(t_bad0, 0) && coord_is_checked(t_bad0, 1));
      CHECK(coord_is_checked(t_bad1, 0) && coord_is_checked(t_bad1, 1));
      CHECK(coord_is_checked(t_bad2, 0) && coord_is_checked(t_bad2, 1));
      CHECK(count_nan_sanitizers(b.shader) == 6u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. nir_opt_algebraic survival: flt(0.0, fabs(x)) must NOT be rewritten to
    *    unordered fneu(x, 0.0) once we rely on it to drop NF_NAN. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "bcsel_flt_fabs_preserve");
      nir_def *uv = load_uv(&b);
      nir_def *x = nir_flog2(&b, nir_channel(&b, uv, 0));
      nir_def *cmp = nir_flt(&b, nir_imm_float(&b, 0.0f), nir_fabs(&b, x));
      nir_def *guarded = nir_bcsel(&b, cmp, x, nir_imm_float(&b, 0.0f));
      nir_tex_instr *tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, guarded, nir_channel(&b, uv, 1)));
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      nir_shader *unlowered = nir_shader_clone(NULL, b.shader);
      while (nir_opt_algebraic(unlowered))
         ;
      nir_opt_dce(unlowered);
      CHECK(count_alu_op(unlowered, nir_op_flt) == 0u);
      ralloc_free(unlowered);

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after bcsel_flt_fabs_preserve");
      CHECK(count_nan_sanitizers(b.shader) == 0u);
      CHECK(nir_alu_instr_is_nan_preserve(nir_def_as_alu(cmp)));
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));

      while (nir_opt_algebraic(b.shader))
         ;
      nir_opt_dce(b.shader);
      CHECK(count_alu_op(b.shader, nir_op_fneu) == 0u);
      CHECK(count_alu_op(b.shader, nir_op_flt) == 1u);
      ralloc_free(b.shader);
   }

   /* 3. nir_opt_algebraic survival: bcsel(flt(0.0, fsqrt(u)), fsqrt(fsqrt(u)),
    *    0.0) lowers to fsqrt(fmax(preserve_nan, fsqrt(u), 0.0)) and retains
    *    the clamp instead of folding it away. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "bcsel_fsqrt_preserve");
      nir_def *uv = load_uv(&b);
      nir_def *x = nir_fsqrt(&b, nir_channel(&b, uv, 0));
      nir_def *cmp = nir_flt(&b, nir_imm_float(&b, 0.0f), x);
      nir_def *guarded =
         nir_bcsel(&b, cmp, nir_fsqrt(&b, x), nir_imm_float(&b, 0.0f));
      nir_tex_instr *tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
                  nir_vec2(&b, guarded, nir_channel(&b, uv, 1)));
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      nir_shader *unlowered = nir_shader_clone(NULL, b.shader);
      while (nir_opt_algebraic(unlowered))
         ;
      nir_opt_dce(unlowered);
      CHECK(count_clamps(unlowered) == 0u);
      ralloc_free(unlowered);

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after bcsel_fsqrt_preserve");
      CHECK(count_nan_sanitizers(b.shader) == 0u);
      CHECK(nir_alu_instr_is_nan_preserve(nir_def_as_alu(cmp)));
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));

      while (nir_opt_algebraic(b.shader))
         ;
      nir_opt_dce(b.shader);
      CHECK(count_clamps(b.shader) == 1u);
      ralloc_free(b.shader);
   }
}

static void
test_vector_component_tex_only_dedup(void)
{
   /* 1. vec4 tex result where .xy are only used as sanitized spatial coords
    *    across >200 instructions while .z has both tex and ALU uses and .w has
    *    only ALU uses. .x and .y each merge to 1 sanitizer; .z splits to 2. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "vec4_comp_dedup");
      nir_def *uv = load_uv(&b);
      nir_tex_instr *src_tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, uv);
      nir_def *v = &src_tex->def;
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);
      nir_def *vz = nir_channel(&b, v, 2);
      nir_def *vw = nir_channel(&b, v, 3);

      nir_tex_instr *t0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_3D,
                                   false, nir_vec3(&b, vx, vy, vz));
      nir_def *pad = nir_channel(&b, &t0->def, 0);
      for (unsigned i = 0; i < 200; i++)
         pad = nir_fadd_imm(&b, pad, 1.0f);
      nir_tex_instr *t1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_3D,
                                   false, nir_vec3(&b, vx, vy, vz));

      nir_def *out = nir_fadd(&b, nir_fadd(&b, &t0->def, &t1->def),
                              nir_vec4(&b, vz, vw, pad, pad));
      nir_store_output(&b, out, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after vec4_comp_dedup");
      CHECK(coord_is_checked(t0, 0) && coord_is_checked(t0, 1) &&
            coord_is_checked(t0, 2));
      CHECK(coord_is_checked(t1, 0) && coord_is_checked(t1, 1) &&
            coord_is_checked(t1, 2));
      /* 1 (.x) + 1 (.y) + 2 (.z split across 200-instr gap) = 4 sanitizers. */
      CHECK(count_nan_sanitizers(b.shader) == 4u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Negative contrast: .x also used as unsanitized array layer in a 2D
    *    array tex is NOT tex-only, so it splits across >200 instructions. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "vec4_array_layer_split");
      nir_def *uv = load_uv(&b);
      nir_tex_instr *src_tex =
         emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false, uv);
      nir_def *v = &src_tex->def;
      nir_def *vx = nir_channel(&b, v, 0);
      nir_def *vy = nir_channel(&b, v, 1);

      nir_tex_instr *t0 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, true,
                                   nir_vec3(&b, vx, vy, vx));
      nir_def *pad = nir_channel(&b, &t0->def, 0);
      for (unsigned i = 0; i < 200; i++)
         pad = nir_fadd_imm(&b, pad, 1.0f);
      nir_tex_instr *t1 = emit_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D, true,
                                   nir_vec3(&b, vx, vy, vx));

      nir_def *out = nir_fadd(&b, nir_fadd(&b, &t0->def, &t1->def),
                              nir_vec4(&b, pad, pad, pad, pad));
      nir_store_output(&b, out, nir_imm_int(&b, 0));

      CHECK(hk_nir_lower_d3d_nan_texcoord(b.shader));
      nir_validate_shader(b.shader, "after vec4_array_layer_split");
      CHECK(coord_is_checked(t0, 0) && coord_is_checked(t0, 1) &&
            !coord_is_checked(t0, 2));
      CHECK(coord_is_checked(t1, 0) && coord_is_checked(t1, 1) &&
            !coord_is_checked(t1, 2));
      /* 2 (.x split due to unsanitized array-layer use) + 1 (.y merged) = 3. */
      CHECK(count_nan_sanitizers(b.shader) == 3u);
      CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
      ralloc_free(b.shader);
   }
}

static void
test_additional_finite_intrinsics(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "extra_finite_intrinsics");
   nir_def *ubo = nir_load_ubo_vec4(&b, 2, 32, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0));
   nir_def *did = nir_u2f32(&b, nir_load_draw_id(&b));
   nir_def *bv = nir_i2f32(&b, nir_load_base_vertex(&b));
   nir_def *coord = nir_vec2(&b, nir_fadd(&b, nir_channel(&b, ubo, 0), did),
                             nir_fadd(&b, nir_channel(&b, ubo, 1), bv));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = false;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

   CHECK(!hk_nir_lower_d3d_nan_texcoord(b.shader));
   nir_validate_shader(b.shader, "after extra_finite_intrinsics");
   CHECK(count_nan_sanitizers(b.shader) == 0u);
   ralloc_free(b.shader);
}

static void
check_drirc_option(const char *engine_name, bool expect_enabled)
{
   struct hk_instance instance = {0};
   const driConfigFileParseParams params = {
      .driverName = "hk",
      .engineName = engine_name,
   };
   hk_parse_dri_options(&instance.drirc, &params);
   CHECK(instance.drirc.misc.d3d_nan_texcoord == expect_enabled);
   driDestroyOptionCache(&instance.drirc.options);
   driDestroyOptionInfo(&instance.drirc.available_options);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_3d_lut_after_flog2();
   test_interpolated_uv_untouched();
   test_partial_component_and_array_slice();
   test_fsat_and_non_sampled_untouched();
   test_fp16_coord();
   test_lod_array_coords();
   test_finite_clamped_3d_lut_and_single_sided_clamp_elided();
   test_inf_to_nan_and_both_nan_minmax_still_sanitized();
   test_components_tracked_apart_in_vector_alu();
   test_components_tracked_apart_in_phis();
   test_negated_infinity_is_clamped();
   test_fast_math_clamp_is_kept();
   test_soft_fault_bounded_ubo_vs_ssbo();
   test_single_sided_clamp_arithmetic();
   test_trig_exp2_and_fp16_int_conversions();
   test_nonneg_fsqrt_and_positive_normalize_log_div();
   test_narrowing_float_conversion_overflow();
   test_fdiv_subnormal_and_small_const_divisor();
   test_existing_nan_sanitizer_idempotent();
   test_dedup_same_block_and_dominated();
   test_dedup_sibling_if_and_if_else_hoist();
   test_bcsel_float_cmp_guards();
   test_vector_component_tex_only_dedup();
   test_additional_finite_intrinsics();
   glsl_type_singleton_decref();

   check_drirc_option("DXVK", true);
   check_drirc_option("vkd3d", true);
   check_drirc_option("vkd3d-proton", true);
   check_drirc_option("other", false);
   check_drirc_option(NULL, false);

   printf("hk_d3d_nan_texcoord: OK\n");
   return 0;
}
