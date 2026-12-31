/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end tests for pressure-aware early vertex output writeout and
 * unconditional-spine ST_VARY hoisting on 192-half Dynamic Caching and
 * 252-half AGX3 register files.
 */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

class EarlyVertexOutputs : public ::testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static nir_shader *
build_high_varying_vs(unsigned nr_vec4s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "high-varying-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *buf0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf1 = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *stride = nir_imul_imm(&b, vid, 256);

   /* Compute many independent per-vertex attributes; holding all of them live
    * until the end of the shader requires well over 72 half-registers. */
   for (unsigned v = 0; v < nr_vec4s; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *c = nir_load_global(&b, 4, 32, nir_iadd(&b, buf1, off),
                                   .align_mul = 16);
      nir_def *res = nir_ffma(&b, a, c, nir_imm_float(&b, 0.25f * (v + 1)));
      for (unsigned ch = 0; ch < 4; ++ch) {
         nir_store_uvs_agx(&b, nir_channel(&b, res, ch),
                           nir_imm_intN_t(&b, v * 4 + ch, 16));
      }
   }

   return b.shader;
}

static nir_shader *
build_diamond_spine_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "diamond-spine-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   /* Entry spine computes 24 varying components (48 halves) plus position. */
   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 128));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   std::vector<nir_def *> spine_vals;
   for (unsigned v = 0; v < 6; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 128),
                                                16 + v * 16));
      nir_def *attr = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, off),
                                      .align_mul = 16);
      nir_def *scaled = nir_fadd_imm(&b, attr, 0.125f * (v + 1));
      for (unsigned ch = 0; ch < 4; ++ch)
         spine_vals.push_back(nir_channel(&b, scaled, ch));
   }

   /* Bounds-checked 4x4 matrix load in an if/else diamond (32 halves live
    * across the arm). Without hoisting the 24 spine outputs ahead of this
    * diamond, the shader stays well above 72 halves. */
   nir_def *m_rows[4];
   nir_def *in_bounds = nir_ult(&b, iid, limit);
   nir_push_if(&b, in_bounds);
   {
      nir_def *m_then[4];
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *moff =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
         m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                     .align_mul = 16);
      }
      nir_push_else(&b, NULL);
      nir_def *m_else[4];
      for (unsigned r = 0; r < 4; ++r) {
         float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
         id[r] = 1.0f;
         m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
      }
      nir_pop_if(&b, NULL);
      for (unsigned r = 0; r < 4; ++r)
         m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
   }

   /* Emit position using the loaded matrix, then emit all spine varyings in
    * the final block (matching NIR output placement). */
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *d = nir_fdot4(&b, pos, m_rows[r]);
      nir_store_uvs_agx(&b, d, nir_imm_intN_t(&b, r, 16));
   }
   for (unsigned i = 0; i < spine_vals.size(); ++i)
      nir_store_uvs_agx(&b, spine_vals[i], nir_imm_intN_t(&b, 4 + i, 16));

   return b.shader;
}

TEST_F(EarlyVertexOutputs, HighVaryingVertexDropsTo72HalvesOn192HalfFile)
{
   nir_shader *nir = build_high_varying_vs(8); /* 32 scalar outputs = 64h */

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;
   key.g17p_uvs_reloc_base = 0;
   key.g17p_uvs_reloc_size = 32;

   agx_preprocess_nir_g17p(nir);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.stats.carriers, 0u);
   EXPECT_EQ(part.info.stats.cf_drains, 0u);
   EXPECT_EQ(part.info.agx3_uvs_reloc_count, 32u);

   const uint8_t *relocs =
      (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
   EXPECT_TRUE(agx3_vary_relocate_uvsw(
      AGX_ISA_ENCODING_AGX3B,
      (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
      relocs, part.info.agx3_uvs_reloc_count, NULL));

   free(part.binary);
   ralloc_free(nir);
}

TEST_F(EarlyVertexOutputs, SpineHoistAcrossDiamondDropsTo72HalvesOn192HalfFile)
{
   nir_shader *nir = build_diamond_spine_vs();

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;
   key.g17p_uvs_reloc_base = 0;
   key.g17p_uvs_reloc_size = 28;

   agx_preprocess_nir_g17p(nir);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.stats.carriers, 0u);
   EXPECT_EQ(part.info.stats.cf_drains, 0u);
   EXPECT_EQ(part.info.agx3_uvs_reloc_count, 28u);

   const uint8_t *relocs =
      (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
   EXPECT_TRUE(agx3_vary_relocate_uvsw(
      AGX_ISA_ENCODING_AGX3B,
      (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
      relocs, part.info.agx3_uvs_reloc_count, NULL));

   free(part.binary);
   ralloc_free(nir);
}

TEST_F(EarlyVertexOutputs, VertexWithTextureAheadOfOutputsPacksCleanly)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "tex-early-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *buf0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.5f));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *stride = nir_imul_imm(&b, vid, 256);
   for (unsigned v = 0; v < 8; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *res = nir_fadd(&b, a, &tex->def);
      for (unsigned ch = 0; ch < 4; ++ch) {
         nir_store_uvs_agx(&b, nir_channel(&b, res, ch),
                           nir_imm_intN_t(&b, v * 4 + ch, 16));
      }
   }

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;

   agx_nir_lower_texture_for_generation(b.shader, 9);
   agx_preprocess_nir_g17p(b.shader);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(EarlyVertexOutputs, Sub72HalfVertexPreservesHoistedLoadOverlaps)
{
   /* 4 vec4 outputs = 16 scalar outputs (32h) + 8 independent loads fits well
    * inside the 72-half occupancy cliff without needing early writeout; verify
    * early writeout does not serialize its hoisted loads to chase 48 halves. */
   nir_shader *nir = build_high_varying_vs(4);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;
   key.g17p_uvs_reloc_base = 0;
   key.g17p_uvs_reloc_size = 16;

   agx_preprocess_nir_g17p(nir);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_GT(part.info.nonloop_mem_overlaps, 0u);

   free(part.binary);
   ralloc_free(nir);
}

static nir_shader *
build_252h_spine_diamond_loop_tex_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "spine-diamond-loop-tex-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   /* Entry spine loads 3 base vec4s and derives 36 varying components (72
    * halves) plus position, keeping load pressure low while making spine
    * liveness across the following diamond + loop exceed 104 halves. */
   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 64));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   nir_def *base_a = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 16)),
      .align_mul = 16);
   nir_def *base_b = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 32)),
      .align_mul = 16);
   std::vector<nir_def *> spine_vals;
   for (unsigned v = 0; v < 9; ++v) {
      nir_def *k = nir_imm_float(&b, 0.125f * (v + 1));
      nir_def *scaled = nir_ffma(&b, base_a, k, base_b);
      for (unsigned ch = 0; ch < 4; ++ch)
         spine_vals.push_back(nir_channel(&b, scaled, ch));
   }

   /* Texture read + bounds-checked 4x4 matrix load in an if/else diamond,
    * followed by a small counted loop accumulating into position. Holding all
    * 36 spine varyings live across the texture/diamond/loop exceeds 104h. */
   nir_def *uv = nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.25f));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *m_rows[4];
   nir_def *in_bounds = nir_ult(&b, iid, limit);
   nir_push_if(&b, in_bounds);
   {
      nir_def *m_then[4];
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *moff =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
         m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                     .align_mul = 16);
      }
      nir_push_else(&b, NULL);
      nir_def *m_else[4];
      for (unsigned r = 0; r < 4; ++r) {
         float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
         id[r] = 1.0f;
         m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
      }
      nir_pop_if(&b, NULL);
      for (unsigned r = 0; r < 4; ++r)
         m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, nir_fadd(&b, pos, &tex->def), 0xf);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
   nir_push_loop(&b);
   {
      nir_def *cur_i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, cur_i, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *cur_a = nir_load_var(&b, acc_var);
      nir_def *loff = nir_u2u64(&b, nir_imul_imm(&b, cur_i, 16));
      nir_def *ld = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, loff),
                                    .align_mul = 16);
      nir_store_var(&b, acc_var, nir_fadd(&b, cur_a, ld), 0xf);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_i, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_pos = nir_load_var(&b, acc_var);
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *d = nir_fdot4(&b, final_pos, m_rows[r]);
      nir_store_uvs_agx(&b, d, nir_imm_intN_t(&b, r, 16));
   }
   /* Feed a pure scalar ALU chain in the output block from spine values too. */
   for (unsigned i = 0; i < spine_vals.size(); ++i) {
      nir_def *v =
         (i < 4)
            ? nir_ffma(&b, spine_vals[i], nir_imm_float(&b, 0.5f),
                       nir_imm_float(&b, 0.25f))
            : spine_vals[i];
      nir_store_uvs_agx(&b, v, nir_imm_intN_t(&b, 4 + i, 16));
   }

   return b.shader;
}

TEST_F(EarlyVertexOutputs, HighVaryingVertexDropsTo104HalvesOn252HalfFiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_high_varying_vs(14); /* 56 scalar outputs = 112h */

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, SpineHoistAcrossDiamondLoopAndTextureOn252HalfFiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_252h_spine_diamond_loop_tex_vs();

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_nir_lower_texture_for_generation(nir, 10);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, Sub104HalfVertexPreservesHoistedLoadOverlapsOn252HalfFiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_high_varying_vs(6); /* 24 scalar outputs = 48h */

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_GT(part.info.nonloop_mem_overlaps, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, OtherRegisterFilesCompileCleanly)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G14G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_high_varying_vs(6);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      if (key.dev.encoding != AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir_g17p(nir);
      else
         agx_preprocess_nir(nir);

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }
}

static nir_shader *
build_252h_dense_sample_and_varying_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "dense-sample-varying-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   /* Compute 40 varying components (80 halves) on the entry spine before a
    * dense multi-texture block + conditional matrix load, pushing live
    * pressure well above 104 halves unless early vertex outputs hoists the
    * spine while keeping the dense texture block overlapped. */
   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 64));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   nir_def *base_a = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 16)),
      .align_mul = 16);
   nir_def *base_b = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 32)),
      .align_mul = 16);
   std::vector<nir_def *> spine_vals;
   for (unsigned v = 0; v < 10; ++v) {
      nir_def *k = nir_imm_float(&b, 0.125f * (v + 1));
      nir_def *scaled = nir_ffma(&b, base_a, k, base_b);
      for (unsigned ch = 0; ch < 4; ++ch)
         spine_vals.push_back(nir_channel(&b, scaled, ch));
   }

   /* Dense block of 8 independent texture fetches accumulated into pos. */
   nir_def *tex_acc = pos;
   nir_def *u0 = nir_u2f32(&b, vid);
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *uv = nir_vec2(
         &b, nir_fadd_imm(&b, u0, 0.0625f * (t + 1)),
         nir_imm_float(&b, 0.125f * (t + 1)));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->texture_index = t % 4;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      tex_acc = nir_fadd(&b, tex_acc, &tex->def);
   }

   nir_def *m_rows[4];
   nir_push_if(&b, nir_ult(&b, iid, limit));
   {
      nir_def *m_then[4];
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *moff =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
         m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                     .align_mul = 16);
      }
      nir_push_else(&b, NULL);
      nir_def *m_else[4];
      for (unsigned r = 0; r < 4; ++r) {
         float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
         id[r] = 1.0f;
         m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
      }
      nir_pop_if(&b, NULL);
      for (unsigned r = 0; r < 4; ++r)
         m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
   }

   for (unsigned r = 0; r < 4; ++r) {
      nir_def *d = nir_fdot4(&b, tex_acc, m_rows[r]);
      nir_store_uvs_agx(&b, d, nir_imm_intN_t(&b, r, 16));
   }
   for (unsigned i = 0; i < spine_vals.size(); ++i)
      nir_store_uvs_agx(&b, spine_vals[i], nir_imm_intN_t(&b, 4 + i, 16));

   return b.shader;
}

TEST_F(EarlyVertexOutputs, DenseSampleVertexPreservesSampleOverlapsOn252HalfFiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_252h_dense_sample_and_varying_vs();

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_nir_lower_texture_for_generation(nir, 10);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);
      EXPECT_GT(part.info.nonloop_sample_overlaps, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

static struct agx_shader_info
make_early_vs_info(unsigned nr_gprs, unsigned instrs, unsigned native,
                   unsigned carriers, unsigned nm, unsigned ns)
{
   struct agx_shader_info info = {};
   info.nr_gprs = nr_gprs;
   info.stats.instrs = instrs;
   info.stats.native = native;
   info.stats.carriers = carriers;
   info.nonloop_mem_overlaps = nm;
   info.nonloop_sample_overlaps = ns;
   return info;
}

TEST_F(EarlyVertexOutputs, BetterPredicateBudgetsCarriersAndCumulativeGrowthOn252Half)
{
   /* Clean multi-tier lift with +1/+2 carriers and modest native growth
    * within slack must be accepted, while +3 carriers is rejected. */
   const struct agx_shader_info orig =
      make_early_vs_info(184, 1158, 1291, 0, 76, 25);
   struct agx_shader_info cand_ok =
      make_early_vs_info(128, 1169, 1303, 1, 76, 25);
   EXPECT_TRUE(
      agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig, &orig, &cand_ok));

   struct agx_shader_info cand_two_car =
      make_early_vs_info(128, 1169, 1303, 2, 76, 25);
   EXPECT_TRUE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig, &orig,
                                                &cand_two_car));

   struct agx_shader_info cand_three_car =
      make_early_vs_info(128, 1169, 1303, 3, 76, 25);
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig, &orig,
                                                 &cand_three_car));

   /* Step-over-step carrier reduction (2 -> 1) on a single-tier lift with
    * modest native growth within slack must be accepted, while +2 carriers on
    * a single-tier step is rejected. */
   const struct agx_shader_info base_step1 =
      make_early_vs_info(144, 1406, 1555, 2, 87, 25);
   const struct agx_shader_info orig_step1 =
      make_early_vs_info(184, 1418, 1566, 0, 69, 24);
   struct agx_shader_info cand_drop_car =
      make_early_vs_info(136, 1427, 1575, 1, 87, 25);
   EXPECT_TRUE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig_step1,
                                                &base_step1, &cand_drop_car));

   struct agx_shader_info cand_single_two_car =
      make_early_vs_info(112, 1190, 1320, 3, 76, 25);
   EXPECT_FALSE(agx3_early_vertex_outputs_better(
      AGX3C_NUM_REGS, &orig, &cand_ok, &cand_single_two_car));

   /* When step 0 shrinks instructions, step 1 must not be penalized below
    * orig's instruction baseline; cumulative growth beyond slack is rejected. */
   const struct agx_shader_info orig_dip =
      make_early_vs_info(160, 1151, 1286, 3, 71, 25);
   const struct agx_shader_info base_dip =
      make_early_vs_info(128, 1114, 1247, 2, 71, 25);
   struct agx_shader_info cand_recover =
      make_early_vs_info(112, 1154, 1288, 2, 71, 25);
   EXPECT_TRUE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig_dip,
                                                &base_dip, &cand_recover));

   struct agx_shader_info cand_bloat =
      make_early_vs_info(104, 1300, 1450, 1, 76, 25);
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig,
                                                 &cand_ok, &cand_bloat));

   /* Follow-on single-tier step preserving base's memory overlap after a
    * multi-tier step 0 (within 10% of orig) is accepted, while losing sample
    * overlap or adding spills is rejected. */
   const struct agx_shader_info orig_nm =
      make_early_vs_info(184, 1298, 1444, 1, 85, 25);
   const struct agx_shader_info base_nm =
      make_early_vs_info(128, 1243, 1390, 2, 83, 25);
   struct agx_shader_info cand_nm_ok =
      make_early_vs_info(112, 1274, 1421, 2, 84, 25);
   EXPECT_TRUE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig_nm,
                                                &base_nm, &cand_nm_ok));

   struct agx_shader_info cand_ns_drop = cand_nm_ok;
   cand_ns_drop.nonloop_sample_overlaps = 24;
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig_nm,
                                                 &base_nm, &cand_ns_drop));

   struct agx_shader_info cand_spill = cand_nm_ok;
   cand_spill.stats.spills = 1;
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3C_NUM_REGS, &orig_nm,
                                                 &base_nm, &cand_spill));
}

TEST_F(EarlyVertexOutputs, BetterPredicatePreservesStrict192HalfPolicy)
{
   const struct agx_shader_info orig =
      make_early_vs_info(104, 400, 440, 0, 20, 4);
   struct agx_shader_info cand_clean =
      make_early_vs_info(72, 410, 450, 0, 20, 4);
   EXPECT_TRUE(agx3_early_vertex_outputs_better(AGX3B_NUM_REGS, &orig, &orig,
                                                &cand_clean));

   struct agx_shader_info cand_extra_car = cand_clean;
   cand_extra_car.stats.carriers = 1;
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3B_NUM_REGS, &orig, &orig,
                                                 &cand_extra_car));

   struct agx_shader_info cand_extra_cf = cand_clean;
   cand_extra_cf.stats.cf_drains = 1;
   EXPECT_FALSE(agx3_early_vertex_outputs_better(AGX3B_NUM_REGS, &orig, &orig,
                                                 &cand_extra_cf));
}

/* Build a vertex shader matching the FH6 Family #1 pattern: a 2-deep
 * empty-else if chain where 36 varying values are computed across an inner
 * texture + conditional matrix diamond, merged through phis in the outer
 * merge block, and transformed by a small post-phi scalar ALU cone before
 * store_uvs_agx. */
static nir_shader *
build_phi_empty_else_252h_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "phi-empty-else-252h-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);
   nir_def *cond0 = nir_ine_imm(&b, nir_iand_imm(&b, vid, 1), 0);

   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 256));
   nir_def *pos0 = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                   .align_mul = 16);

   nir_def *zero = nir_imm_float(&b, 0.0f);
   std::vector<nir_def *> outer_vals(36, zero);
   nir_def *outer_pos = pos0;

   nir_push_if(&b, cond0);
   {
      /* Compute 36 varyings from vertex loads before an inner texture +
       * matrix diamond. */
      std::vector<nir_def *> arm_vals;
      for (unsigned v = 0; v < 9; ++v) {
         nir_def *off = nir_u2u64(
            &b, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 256), 16 + v * 16));
         nir_def *attr = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, off),
                                         .align_mul = 16);
         nir_def *s = nir_fadd_imm(&b, attr, 0.125f * (v + 1));
         for (unsigned ch = 0; ch < 4; ++ch)
            arm_vals.push_back(nir_channel(&b, s, ch));
      }

      /* Inner texture sample + conditional 4x4 matrix load. */
      nir_def *uv =
         nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.25f));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_def *m_rows[4];
      nir_push_if(&b, nir_ult(&b, iid, limit));
      {
         nir_def *m_then[4];
         for (unsigned r = 0; r < 4; ++r) {
            nir_def *moff = nir_u2u64(
               &b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
            m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                        .align_mul = 16);
         }
         nir_push_else(&b, NULL);
         nir_def *m_else[4];
         for (unsigned r = 0; r < 4; ++r) {
            float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            id[r] = 1.0f;
            m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
         }
         nir_pop_if(&b, NULL);
         for (unsigned r = 0; r < 4; ++r)
            m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
      }

      nir_def *p_tex = nir_fadd(&b, pos0, &tex->def);
      nir_def *p_out = nir_vec4(&b, nir_fdot4(&b, p_tex, m_rows[0]),
                                nir_fdot4(&b, p_tex, m_rows[1]),
                                nir_fdot4(&b, p_tex, m_rows[2]),
                                nir_fdot4(&b, p_tex, m_rows[3]));

      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      outer_pos = nir_if_phi(&b, p_out, pos0);
      for (unsigned i = 0; i < 36; ++i)
         outer_vals[i] = nir_if_phi(&b, arm_vals[i], zero);
   }

   for (unsigned r = 0; r < 4; ++r)
      nir_store_uvs_agx(&b, nir_channel(&b, outer_pos, r),
                        nir_imm_intN_t(&b, r, 16));
   for (unsigned i = 0; i < 36; ++i) {
      nir_def *v = outer_vals[i];
      if (i == 0)
         v = nir_fsub(&b, nir_imm_float(&b, 1.0f), v);
      else if (i == 1)
         v = nir_fabs(&b, v);
      nir_store_uvs_agx(&b, v, nir_imm_intN_t(&b, 4 + i, 16));
   }

   return b.shader;
}

static nir_shader *
build_phi_diamond_192h_vs(unsigned nr_vec4s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "phi-diamond-192h-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 128));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   const unsigned n = nr_vec4s * 4;
   std::vector<nir_def *> merged(n, NULL);
   nir_def *merged_pos = NULL;

   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   {
      std::vector<nir_def *> then_vals;
      for (unsigned v = 0; v < nr_vec4s; ++v) {
         nir_def *off =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 128),
                                       16 + v * 16));
         nir_def *attr = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, off),
                                         .align_mul = 16);
         nir_def *scaled = nir_fadd_imm(&b, attr, 0.125f * (v + 1));
         for (unsigned ch = 0; ch < 4; ++ch)
            then_vals.push_back(nir_channel(&b, scaled, ch));
      }

      /* Inner diamond holding 4x4 matrix live while then_vals wait. */
      nir_def *m_rows[4];
      nir_push_if(&b, nir_ult(&b, iid, limit));
      {
         nir_def *m_then[4];
         for (unsigned r = 0; r < 4; ++r) {
            nir_def *moff = nir_u2u64(
               &b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
            m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                        .align_mul = 16);
         }
         nir_push_else(&b, NULL);
         nir_def *m_else[4];
         for (unsigned r = 0; r < 4; ++r) {
            float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            id[r] = 1.0f;
            m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
         }
         nir_pop_if(&b, NULL);
         for (unsigned r = 0; r < 4; ++r)
            m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
      }

      nir_def *p_then = nir_vec4(&b, nir_fdot4(&b, pos, m_rows[0]),
                                 nir_fdot4(&b, pos, m_rows[1]),
                                 nir_fdot4(&b, pos, m_rows[2]),
                                 nir_fdot4(&b, pos, m_rows[3]));

      nir_push_else(&b, NULL);
      std::vector<nir_def *> else_vals;
      for (unsigned i = 0; i < n; ++i)
         else_vals.push_back(nir_imm_float(&b, 0.0625f * i));

      nir_pop_if(&b, NULL);
      merged_pos = nir_if_phi(&b, p_then, pos);
      for (unsigned i = 0; i < n; ++i)
         merged[i] = nir_if_phi(&b, then_vals[i], else_vals[i]);
   }

   for (unsigned r = 0; r < 4; ++r)
      nir_store_uvs_agx(&b, nir_channel(&b, merged_pos, r),
                        nir_imm_intN_t(&b, r, 16));
   for (unsigned i = 0; i < n; ++i)
      nir_store_uvs_agx(&b, merged[i], nir_imm_intN_t(&b, 4 + i, 16));

   return b.shader;
}

TEST_F(EarlyVertexOutputs, PhiSplitEmptyElseDropsTo104HalvesOn252HalfFiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_phi_empty_else_252h_vs();
      EXPECT_TRUE(agx_nir_has_phi_vertex_outputs(nir, true));
      EXPECT_TRUE(agx_nir_all_vertex_outputs_phi_trapped(nir, true));

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_nir_lower_texture_for_generation(nir, 10);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);
      EXPECT_EQ(part.info.stats.carriers, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, PhiSplitDiamondDropsTo72HalvesOn192HalfFilesWithRelocs)
{
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G15S}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_phi_diamond_192h_vs(6); /* 28 outputs total */
      EXPECT_TRUE(agx_nir_has_phi_vertex_outputs(nir, false));
      EXPECT_TRUE(agx_nir_all_vertex_outputs_phi_trapped(nir, false));

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;
      key.g17p_uvs_reloc_base = 0;
      key.g17p_uvs_reloc_size = 28;

      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 72u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.carriers, 0u);
      EXPECT_EQ(part.info.stats.cf_drains, 0u);
      EXPECT_GT(part.info.agx3_uvs_reloc_count, 28u);

      const uint8_t *relocs =
         (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
      EXPECT_TRUE(agx3_vary_relocate_uvsw(
         AGX_ISA_ENCODING_AGX3B,
         (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
         relocs, part.info.agx3_uvs_reloc_count, NULL));

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, PhiSplitSubThresholdAndAGX2CompileCleanly)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G16G, AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G14G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_phi_diamond_192h_vs(3); /* 16 outputs total */

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      if (key.dev.encoding != AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir_g17p(nir);
      else
         agx_preprocess_nir(nir);

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(EarlyVertexOutputs, RejectTrailingIfWithoutTwoMergePhis)
{
   for (bool one_phi : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "too-few-output-phis");
      nir_def *id = nir_load_vertex_id(&b);
      nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_def *t = nir_iadd_imm(&b, id, 1);
      nir_push_else(&b, nullptr);
      nir_def *f = nir_iadd_imm(&b, id, 2);
      nir_pop_if(&b, nullptr);
      nir_def *value = one_phi ? nir_if_phi(&b, t, f) : id;
      for (unsigned i = 0; i < 4; ++i)
         nir_store_uvs_agx(&b, value, nir_imm_intN_t(&b, i, 16));

      EXPECT_FALSE(agx_nir_has_phi_vertex_outputs(b.shader, true));
      EXPECT_FALSE(agx_nir_opt_split_phi_vertex_outputs(b.shader, false));
      nir_validate_shader(b.shader, "after declining vertex phi split");
      ralloc_free(b.shader);
   }
}

TEST_F(EarlyVertexOutputs, NirSplitPhiVertexOutputsHazardsAndValidation)
{
   /* 1. Positive: 2-deep empty-else splits cleanly and validates SSA. */
   {
      nir_shader *nir = build_phi_empty_else_252h_vs();
      EXPECT_TRUE(agx_nir_has_phi_vertex_outputs(nir, true));
      EXPECT_TRUE(agx_nir_all_vertex_outputs_phi_trapped(nir, true));
      EXPECT_TRUE(agx_nir_opt_split_phi_vertex_outputs(nir, true));
      nir_validate_shader(nir, "after split_phi_vertex_outputs");

      /* Outer merge block should have no remaining phi-fed UVS stores. */
      EXPECT_FALSE(agx_nir_has_phi_vertex_outputs(nir, true));
      ralloc_free(nir);
   }

   /* 2. Texture in else arm: allowed for AGX3C (allow_before_tex=true),
    * refused for AGX3B (allow_before_tex=false). */
   {
      auto make_else_tex_vs = []() {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "else-tex-phi-vs");
         b.shader->info.io_lowered = true;
         nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
         nir_def *vid = nir_load_vertex_id(&b);
         nir_def *merged[4];
         nir_push_if(&b, nir_ine_imm(&b, flag, 0));
         {
            nir_def *a = nir_vec4(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 1),
                                  nir_imm_float(&b, 2), nir_imm_float(&b, 3));
            nir_def *a_ch[4];
            for (unsigned c = 0; c < 4; ++c)
               a_ch[c] = nir_channel(&b, a, c);
            nir_push_else(&b, NULL);
            nir_def *uv =
               nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.5f));
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
            tex->op = nir_texop_txl;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->coord_components = 2;
            tex->dest_type = nir_type_float32;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
            tex->src[1] =
               nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_def *t_ch[4];
            for (unsigned c = 0; c < 4; ++c)
               t_ch[c] = nir_channel(&b, &tex->def, c);
            nir_pop_if(&b, NULL);
            for (unsigned c = 0; c < 4; ++c)
               merged[c] = nir_if_phi(&b, a_ch[c], t_ch[c]);
         }
         for (unsigned c = 0; c < 4; ++c)
            nir_store_uvs_agx(&b, merged[c], nir_imm_intN_t(&b, c, 16));
         return b.shader;
      };

      nir_shader *nir_b = make_else_tex_vs();
      EXPECT_FALSE(agx_nir_opt_split_phi_vertex_outputs(nir_b, false));
      nir_validate_shader(nir_b, "after refused agx3b split");
      ralloc_free(nir_b);

      nir_shader *nir_c = make_else_tex_vs();
      EXPECT_TRUE(agx_nir_opt_split_phi_vertex_outputs(nir_c, true));
      nir_validate_shader(nir_c, "after allowed agx3c split");
      ralloc_free(nir_c);
   }

   /* 3. Side-effect store in else arm refuses even with allow_before_tex. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "else-store-hazard-vs");
      b.shader->info.io_lowered = true;
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *merged[4];
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      {
         nir_def *a = nir_u2f32(&b, vid);
         nir_push_else(&b, NULL);
         nir_store_global(&b, vid, buf, .align_mul = 4);
         nir_def *e = nir_imm_float(&b, 2.0f);
         nir_pop_if(&b, NULL);
         for (unsigned c = 0; c < 4; ++c)
            merged[c] = nir_if_phi(&b, a, e);
      }
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, merged[c], nir_imm_intN_t(&b, c, 16));

      EXPECT_FALSE(agx_nir_opt_split_phi_vertex_outputs(b.shader, true));
      nir_validate_shader(b.shader, "after refused store-hazard split");
      ralloc_free(b.shader);
   }

   /* 4. Non-constant UVS slot is ignored cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "indirect-uvs-phi-vs");
      b.shader->info.io_lowered = true;
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *slot = nir_u2u16(&b, nir_load_preamble(&b, 1, 32, .base = 2));
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *merged[4];
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      {
         nir_def *a = nir_u2f32(&b, vid);
         nir_push_else(&b, NULL);
         nir_def *e = nir_imm_float(&b, 1.0f);
         nir_pop_if(&b, NULL);
         for (unsigned c = 0; c < 4; ++c)
            merged[c] = nir_if_phi(&b, a, e);
      }
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, merged[c], nir_iadd_imm(&b, slot, c));

      EXPECT_FALSE(agx_nir_has_phi_vertex_outputs(b.shader, true));
      EXPECT_FALSE(agx_nir_opt_split_phi_vertex_outputs(b.shader, true));
      ralloc_free(b.shader);
   }
}

} /* namespace */
