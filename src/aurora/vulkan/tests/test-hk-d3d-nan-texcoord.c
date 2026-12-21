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
   CHECK(count_nan_sanitizers(b.shader) == 2u);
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
   glsl_type_singleton_decref();

   check_drirc_option("DXVK", true);
   check_drirc_option("vkd3d", true);
   check_drirc_option("vkd3d-proton", true);
   check_drirc_option("other", false);
   check_drirc_option(NULL, false);

   printf("hk_d3d_nan_texcoord: OK\n");
   return 0;
}
