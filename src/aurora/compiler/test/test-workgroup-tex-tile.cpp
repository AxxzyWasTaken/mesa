/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

struct TileCounts {
   unsigned txf = 0;
   unsigned load_shared = 0;
   unsigned store_shared = 0;
   unsigned wg_barriers = 0;
   unsigned loops = 0;
   unsigned ifs = 0;
};

static void
count_cf_list(struct exec_list *list, TileCounts *c)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_tex) {
               if (nir_instr_as_tex(instr)->op == nir_texop_txf)
                  c->txf++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_load_shared:
                  c->load_shared++;
                  break;
               case nir_intrinsic_store_shared:
                  c->store_shared++;
                  break;
               case nir_intrinsic_barrier:
                  if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
                      (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
                     c->wg_barriers++;
                  break;
               default:
                  break;
               }
            }
         }
      } else if (node->type == nir_cf_node_if) {
         c->ifs++;
         nir_if *nif = nir_cf_node_as_if(node);
         count_cf_list(&nif->then_list, c);
         count_cf_list(&nif->else_list, c);
      } else if (node->type == nir_cf_node_loop) {
         c->loops++;
         count_cf_list(&nir_cf_node_as_loop(node)->body, c);
      }
   }
}

static TileCounts
count_shader(nir_shader *s)
{
   TileCounts c;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   count_cf_list(&impl->body, &c);
   return c;
}

static nir_def *
emit_txf_2d(nir_builder *b, nir_def *tex_off, nir_def *x, nir_def *y,
            bool use_backend1 = true, bool is_array = false,
            nir_def *layer = NULL, nir_alu_type dest_type = nir_type_float32,
            nir_tex_src_type desc_src_type = nir_tex_src_texture_offset)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, tex_off ? 3 : 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = is_array;
   tex->dest_type = dest_type;
   nir_def *coord;
   if (is_array) {
      coord = nir_vec3(b, x, y, layer ? layer : nir_imm_int(b, 0));
      tex->coord_components = 3;
   } else {
      coord = nir_vec2(b, x, y);
      tex->coord_components = 2;
   }
   tex->src[0] = nir_tex_src_for_ssa(
      use_backend1 ? nir_tex_src_backend1 : nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   if (tex_off)
      tex->src[2] = nir_tex_src_for_ssa(desc_src_type, tex_off);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_shader *
make_static_3x3_shader(bool clamped, bool use_backend1, bool is_array,
                       unsigned num_textures = 1, bool conditional = false,
                       unsigned orig_shared = 0, bool use_tex_offset = true)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "static-3x3");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = orig_shared;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *cond = NULL;
   if (conditional) {
      nir_def *cx_ok = nir_ilt(&b, gx, max_x);
      cond = nir_iand(&b, cx_ok, nir_ilt(&b, gy, max_y));
      nir_push_if(&b, cond);
   }

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned t = 0; t < num_textures; t++) {
      nir_def *tex_off =
         use_tex_offset ? nir_load_preamble(&b, 1, 16, .base = (int)(32 + t))
                        : NULL;
      for (int dy = -1; dy <= 1; dy++) {
         for (int dx = -1; dx <= 1; dx++) {
            nir_def *x = dx ? nir_iadd_imm(&b, gx, dx) : gx;
            nir_def *y = dy ? nir_iadd_imm(&b, gy, dy) : gy;
            if (clamped) {
               x = nir_imin(&b, nir_imax(&b, x, zero), max_x);
               y = nir_imin(&b, nir_imax(&b, y, zero), max_y);
            }
            nir_def *v =
               emit_txf_2d(&b, tex_off, x, y, use_backend1, is_array, zero);
            if (t == 0 && num_textures > 1) {
               /* 3 channels on texture 0, 1 channel on textures 1.. */
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 1));
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 2));
            } else {
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
            }
         }
      }
   }

   nir_def *idx = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 10));
   nir_store_global(&b, acc, nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2))));

   if (conditional)
      nir_pop_if(&b, NULL);

   return b.shader;
}

enum class TexBinding { Direct, Indexed, Bindless };

static nir_shader *
make_dynamic_4x4_shader(unsigned orig_shared, TexBinding binding,
                        bool guarded = true, unsigned samples = 0)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dynamic-4x4");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = orig_shared;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *mv_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *desc = NULL;
   nir_tex_src_type desc_type = nir_tex_src_texture_offset;
   if (binding == TexBinding::Indexed) {
      desc = nir_load_preamble(&b, 1, 16, .base = 32);
   } else if (binding == TexBinding::Bindless) {
      desc = nir_bindless_image_agx(&b, nir_imm_int(&b, 32), .desc_set = 0);
      desc_type = nir_tex_src_texture_handle;
   }
   nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *pix = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 10));
   nir_def *mv = nir_load_global(
      &b, 2, 32, nir_iadd(&b, mv_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 3))));
   nir_def *bx = nir_iadd(&b, gx, nir_channel(&b, mv, 0));
   nir_def *by = nir_iadd(&b, gy, nir_channel(&b, mv, 1));
   if (guarded) {
      nir_def *in_bounds =
         nir_iand(&b, nir_ilt(&b, gx, max_x), nir_ilt(&b, gy, max_y));
      nir_push_if(&b, in_bounds);
   }
   nir_def *xs[4], *ys[4];
   for (int i = 0; i < 4; i++) {
      xs[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, bx, i - 1), zero), max_x);
      ys[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, by, i - 1), zero), max_y);
   }

   nir_def *taps[16];
   for (int j = 0; j < 4; j++) {
      for (int i = 0; i < 4; i++) {
         taps[j * 4 + i] = emit_txf_2d(&b, desc, xs[i], ys[j], true, false,
                                       NULL, nir_type_float32, desc_type);
      }
   }

   /* Row-by-row reduction matching separable 4x4 Lanczos/bicubic consumers. */
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (int j = 0; j < 4; j++) {
      nir_def *row = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < 4; i++) {
         row = nir_ffma(&b, taps[j * 4 + i],
                        nir_imm_float(&b, 0.25f + 0.05f * i), row);
      }
      acc = nir_ffma(&b, row, nir_imm_float(&b, 0.25f + 0.05f * j), acc);
   }

   for (unsigned i = 0; i < samples; i++) {
      nir_def *coord = nir_i2f32(&b, nir_vec2(&b, xs[i % 4], ys[i / 4]));
      nir_def *sample = nir_build_tex(
         &b, nir_texop_txl, .coord = coord, .lod = nir_imm_float(&b, 0),
         .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
      acc = nir_fadd(&b, acc, sample);
   }

   nir_store_global(
      &b, acc, nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 4))));
   if (guarded)
      nir_pop_if(&b, NULL);

   return b.shader;
}

TEST(WorkgroupTexTile, Static3x3ClampedAndUnclamped)
{
   for (bool clamped : { false, true }) {
      for (bool use_backend1 : { false, true }) {
         for (bool is_array : { false, true }) {
            nir_shader *s = make_static_3x3_shader(clamped, use_backend1, is_array);
            EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
            nir_validate_shader(s, "after static 3x3");

            TileCounts c = count_shader(s);
            /* 10x10 = 100 texels on 8x8 (64t) -> 2 unrolled fill iterations. */
            EXPECT_EQ(c.txf, 2u);
            EXPECT_EQ(c.store_shared, 2u);
            EXPECT_EQ(c.load_shared, 9u);
            EXPECT_EQ(c.wg_barriers, 1u);
            EXPECT_EQ(c.loops, 0u);
            EXPECT_GE(s->info.shared_size, 400u);
            EXPECT_LE(s->info.shared_size, 512u);

            ralloc_free(s);
         }
      }
   }
}

TEST(WorkgroupTexTile, StaticMultiTextureSameGridBatched)
{
   /* 3 textures (vec3 + scalar + scalar) on identical 10x10 clamped grid:
    * 1200 + 400 + 400 = 2000 B <= 2016 B budget -> single fill + single barrier. */
   nir_shader *s = make_static_3x3_shader(true, true, true, 3, false);
   EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
   nir_validate_shader(s, "after multi-tex batch");

   TileCounts c = count_shader(s);
   /* 2 unrolled iterations * 3 textures = 6 static txf (down from 27). */
   EXPECT_EQ(c.txf, 6u);
   EXPECT_EQ(c.store_shared, 6u);
   EXPECT_EQ(c.load_shared, 27u);
   EXPECT_EQ(c.wg_barriers, 1u);
   EXPECT_LE(s->info.shared_size, 2048u);

   ralloc_free(s);
}

TEST(WorkgroupTexTile, StaticConditionalWithWgAnyBallot)
{
   nir_shader *s = make_static_3x3_shader(true, true, false, 1, true);
   EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
   nir_validate_shader(s, "after conditional static 3x3");

   TileCounts c = count_shader(s);
   EXPECT_EQ(c.txf, 2u);
   EXPECT_EQ(c.load_shared, 10u); /* 1 vec2 meta load + 9 tap loads */
   EXPECT_GE(c.wg_barriers, 2u);  /* meta barrier + tile barrier */
   EXPECT_LE(s->info.shared_size, 512u);

   ralloc_free(s);
}

TEST(WorkgroupTexTile, Static1DRemap64x1LoopFill)
{
   /* 64x1 Remap8x8 pattern: 4 quadrants of 5-tap cross = 20 taps over 18x18. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "remap-64x1");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wgid = nir_load_workgroup_id(&b);
   nir_def *wx = nir_ishl_imm(&b, nir_channel(&b, wgid, 0), 4);
   nir_def *wy = nir_ishl_imm(&b, nir_channel(&b, wgid, 1), 4);

   /* Disjoint-bit Remap8x8: lx = (lid&1) | ((ubfe(lid,2,2))<<1),
    * ly = ubfe(lid,1,1) | ((ubfe(lid,4,2))<<1). */
   nir_def *lx = nir_ior(&b, nir_iand_imm(&b, lid, 1),
                         nir_ishl_imm(&b, nir_ubfe_imm(&b, lid, 2, 2), 1));
   nir_def *ly = nir_ior(&b, nir_ubfe_imm(&b, lid, 1, 1),
                         nir_ishl_imm(&b, nir_ubfe_imm(&b, lid, 4, 2), 1));

   nir_def *bx = nir_iadd(&b, wx, lx);
   nir_def *by = nir_iadd(&b, wy, ly);
   nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   const int qx[4] = { 0, 8, 0, 8 };
   const int qy[4] = { 0, 0, 8, 8 };
   const int ox[5] = { 0, -1, 1, 0, 0 };
   const int oy[5] = { 0, 0, 0, -1, 1 };
   for (int q = 0; q < 4; q++) {
      for (int k = 0; k < 5; k++) {
         nir_def *v = emit_txf_2d(
            &b, tex_off, nir_iadd_imm(&b, bx, qx[q] + ox[k]),
            nir_iadd_imm(&b, by, qy[q] + oy[k]), true, false);
         acc = nir_fadd(&b, acc, nir_trim_vector(&b, v, 3));
      }
   }
   nir_store_global(&b, acc, out_ptr);

   EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
   nir_validate_shader(b.shader, "after remap 64x1");

   TileCounts c = count_shader(b.shader);
   /* 18x18 = 324 texels on 64t -> compact 1-txf cooperative loop! */
   EXPECT_EQ(c.txf, 1u);
   EXPECT_EQ(c.loops, 1u);
   EXPECT_EQ(c.load_shared, 20u);
   EXPECT_EQ(c.wg_barriers, 1u);
   EXPECT_LE(b.shader->info.shared_size, 4096u);

   ralloc_free(b.shader);
}

TEST(WorkgroupTexTile, Dynamic4x4MixedSampling)
{
   for (bool guarded : { false, true }) {
      for (unsigned samples : { 7u, 8u }) {
         nir_shader *s =
            make_dynamic_4x4_shader(0, TexBinding::Indexed, guarded, samples);
         const bool tile = samples < 8;
         EXPECT_EQ(agx_nir_opt_workgroup_tex_tile(s), tile);
         nir_validate_shader(s, "after mixed dynamic 4x4");

         TileCounts c = count_shader(s);
         EXPECT_EQ(c.txf, tile ? 17u : 16u);
         EXPECT_EQ(c.loops, tile ? 1u : 0u);
         if (!tile) {
            EXPECT_EQ(c.wg_barriers, 0u);
            EXPECT_EQ(s->info.shared_size, 0u);
         }
         ralloc_free(s);
      }

      nir_shader *s =
         make_dynamic_4x4_shader(0, TexBinding::Bindless, guarded, 8);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after bindless mixed dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      ralloc_free(s);

      /* One subgroup needs no shared reduction for the bounding box. */
      s = make_dynamic_4x4_shader(0, TexBinding::Indexed, guarded, 8);
      s->info.workgroup_size[1] = 4;
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after single-subgroup mixed dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      ralloc_free(s);
   }
}

TEST(WorkgroupTexTile, Dynamic4x4BoundingBoxChunked)
{
   for (bool guarded : { true, false }) {
      nir_shader *s = make_dynamic_4x4_shader(0, TexBinding::Indexed, guarded);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after dynamic 4x4");

      TileCounts c = count_shader(s);
      /* 1 fill txf inside loop + 16 fallback txf in chunked else branches = 17. */
      EXPECT_EQ(c.txf, 17u);
      EXPECT_EQ(c.loops, 1u);
      EXPECT_GE(c.load_shared, 16u);
      EXPECT_GE(c.wg_barriers, 2u);
      /* Keeps 768 threads/core TG-memory occupancy on 8x8 WG (<= 2560 B). */
      EXPECT_LE(s->info.shared_size, 2560u);

      /* Verify the cooperative fill loop + barrier strictly precedes every
       * tile-consumer load_shared (regression test for unguarded top-level
       * block splitting). */
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_metadata_require(impl, nir_metadata_block_index);
      unsigned fill_store_blk = UINT_MAX;
      unsigned first_tile_load_blk = UINT_MAX;
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_shared &&
                blk->index > 0) {
               /* Tile fill store sits inside the cooperative fill loop, after
                * the subgroup meta store. */
               fill_store_blk = blk->index;
            } else if (intr->intrinsic == nir_intrinsic_load_shared &&
                       !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)) {
               if (first_tile_load_blk == UINT_MAX)
                  first_tile_load_blk = blk->index;
            }
         }
      }
      ASSERT_NE(fill_store_blk, UINT_MAX);
      ASSERT_NE(first_tile_load_blk, UINT_MAX);
      EXPECT_LT(fill_store_blk, first_tile_load_blk);

      ralloc_free(s);
   }
}

TEST(WorkgroupTexTile, MultiPhaseScratchReuseAndWarBarrier)
{
   /* Two disjoint 3x3 phases separated by a global store: must reuse the same
    * scratch tile_base (shared_size = single phase, not 2x) with a WAR barrier. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "two-phase");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *tex0 = nir_load_preamble(&b, 1, 16, .base = 32);
   nir_def *tex1 = nir_load_preamble(&b, 1, 16, .base = 34);
   nir_def *out0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out1 = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *sum0 = nir_imm_float(&b, 0.0f);
   for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
         sum0 = nir_fadd(&b, sum0,
                         nir_channel(&b, emit_txf_2d(&b, tex0, nir_iadd_imm(&b, gx, dx),
                                                     nir_iadd_imm(&b, gy, dy)), 0));
   nir_store_global(&b, sum0, out0);

   nir_def *sum1 = nir_imm_float(&b, 0.0f);
   for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
         sum1 = nir_fadd(&b, sum1,
                         nir_channel(&b, emit_txf_2d(&b, tex1, nir_iadd_imm(&b, gx, dx),
                                                     nir_iadd_imm(&b, gy, dy)), 0));
   nir_store_global(&b, sum1, out1);

   EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
   nir_validate_shader(b.shader, "after two-phase reuse");

   TileCounts c = count_shader(b.shader);
   EXPECT_EQ(c.txf, 4u);          /* 2 per phase (down from 18) */
   EXPECT_EQ(c.load_shared, 18u); /* 9 per phase */
   /* Phase 1 write->read barrier + WAR read->write barrier + Phase 2 barrier. */
   EXPECT_GE(c.wg_barriers, 3u);
   /* Scratch tile reused: 32 meta + 400 B tile = 432 B (NOT 832 B). */
   EXPECT_LE(b.shader->info.shared_size, 512u);

   ralloc_free(b.shader);
}

TEST(WorkgroupTexTile, RejectsNegativeAndUnsafeCases)
{
   /* 1. Early exit (return inside if) must not introduce workgroup barriers. */
   {
      nir_shader *s = make_static_3x3_shader(false, true, false);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_push_if(&b, nir_ieq_imm(&b, nir_channel(&b, gid, 0), 0));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      ralloc_free(s);
   }

   /* 2. Variable workgroup size, wz > 1, wg_size < 32 or > 256, already element-indexed. */
   {
      nir_shader *s = make_static_3x3_shader(false, true, false);
      s->info.workgroup_size_variable = true;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.workgroup_size_variable = false;
      s->info.workgroup_size[2] = 2;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.workgroup_size[2] = 1;
      s->info.workgroup_size[0] = 4;
      s->info.workgroup_size[1] = 4;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.workgroup_size[0] = 32;
      s->info.workgroup_size[1] = 16;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.workgroup_size[0] = 8;
      s->info.workgroup_size[1] = 8;
      s->info.shared_element_index_agx = true;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.shared_element_index_agx = false;
      s->info.internal = true;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      s->info.internal = false;
      s->info.cs.image_block_size_per_thread_agx = 8;
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      ralloc_free(s);
   }

   /* 3. Non-uniform array layer rejects tiling. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "nonuniform-layer");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int dy = -1; dy <= 1; dy++)
         for (int dx = -1; dx <= 1; dx++)
            acc = nir_fadd(&b, acc,
                           nir_channel(&b, emit_txf_2d(&b, tex_off, nir_iadd_imm(&b, gx, dx),
                                                       nir_iadd_imm(&b, gy, dy), true, true, gx),
                                       0));
      nir_store_global(&b, acc, out_ptr);
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Shared memory budget overflow rejects tiling. */
   {
      nir_shader *s = make_static_3x3_shader(false, true, false, 1, false, 16384);
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      ralloc_free(s);
   }

   /* 5. Fewer than 5 taps (2x2 = 4 taps) does not fire. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "small-2x2");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int dy = 0; dy <= 1; dy++)
         for (int dx = 0; dx <= 1; dx++)
            acc = nir_fadd(&b, acc,
                           nir_channel(&b, emit_txf_2d(&b, tex_off, nir_iadd_imm(&b, gx, dx),
                                                       nir_iadd_imm(&b, gy, dy)), 0));
      nir_store_global(&b, acc, out_ptr);
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(WorkgroupTexTile, RejectsNonUniformHandlesAndUniformLoads)
{
   enum class DescKind {
      BindlessImage,
      TextureHandle,
      PushConstant,
      Uniform,
      VboBase,
   };

   for (DescKind kind : { DescKind::BindlessImage, DescKind::TextureHandle,
                          DescKind::PushConstant, DescKind::Uniform,
                          DescKind::VboBase }) {
      for (bool uniform_src : { false, true }) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "nonuniform-desc");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 8;
         b.shader->info.workgroup_size[1] = 8;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *lane_bit = nir_iand_imm(&b, gx, 1);

         nir_def *desc = NULL;
         nir_tex_src_type desc_type = nir_tex_src_texture_offset;
         switch (kind) {
         case DescKind::BindlessImage: {
            nir_def *off =
               uniform_src ? nir_imm_int(&b, 32) : nir_ishl_imm(&b, lane_bit, 5);
            desc = nir_bindless_image_agx(&b, off, .desc_set = 0);
            desc_type = nir_tex_src_texture_handle;
            break;
         }
         case DescKind::TextureHandle: {
            nir_def *idx = uniform_src ? nir_imm_int(&b, 0) : lane_bit;
            desc = nir_load_texture_handle_agx(&b, idx);
            desc_type = nir_tex_src_texture_handle;
            break;
         }
         case DescKind::PushConstant: {
            nir_def *off =
               uniform_src ? nir_imm_int(&b, 0) : nir_ishl_imm(&b, lane_bit, 2);
            desc = nir_load_push_constant(&b, 1, 32, off);
            desc_type = nir_tex_src_texture_offset;
            break;
         }
         case DescKind::Uniform: {
            nir_def *off =
               uniform_src ? nir_imm_int(&b, 0) : nir_ishl_imm(&b, lane_bit, 2);
            desc = nir_load_uniform(&b, 1, 32, off);
            desc_type = nir_tex_src_texture_offset;
            break;
         }
         case DescKind::VboBase: {
            nir_def *idx = uniform_src ? nir_imm_int(&b, 0) : lane_bit;
            desc = nir_u2u32(&b, nir_load_vbo_base_agx(&b, idx));
            desc_type = nir_tex_src_texture_offset;
            break;
         }
         }

         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
               nir_def *v = emit_txf_2d(&b, desc, nir_iadd_imm(&b, gx, dx),
                                        nir_iadd_imm(&b, gy, dy), true, false,
                                        NULL, nir_type_float32, desc_type);
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
            }
         }
         nir_store_global(&b, acc, out_ptr);

         if (uniform_src) {
            EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
            nir_validate_shader(b.shader, "after uniform handle/load 3x3");
            TileCounts c = count_shader(b.shader);
            EXPECT_EQ(c.txf, 2u);
            EXPECT_EQ(c.load_shared, 9u);
            EXPECT_EQ(c.wg_barriers, 1u);
         } else {
            EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
            TileCounts c = count_shader(b.shader);
            EXPECT_EQ(c.txf, 9u);
            EXPECT_EQ(c.load_shared, 0u);
         }
         ralloc_free(b.shader);
      }
   }
}

TEST(WorkgroupTexTile, RejectsSpeculativeDynamicOffsetHoistOutOfGuard)
{
   enum class LoadKind {
      PushConstant,
      Uniform,
      BindlessImage,
      TextureHandle,
   };

   enum class OffsetMode {
      Dynamic,
      Const,
      DynamicCanSpeculate,
   };

   /* 1. Guarded static 3x3 stencil: inputs inside `if (guard_cond)` must not
    *    hoist out of the guard when their offset/index is dynamic without
    *    ACCESS_CAN_SPECULATE, while constant offset/index (or explicit
    *    ACCESS_CAN_SPECULATE on loads with ACCESS) still tiles. */
   for (LoadKind kind : { LoadKind::PushConstant, LoadKind::Uniform,
                          LoadKind::BindlessImage, LoadKind::TextureHandle }) {
      for (OffsetMode mode :
           { OffsetMode::Dynamic, OffsetMode::Const,
             OffsetMode::DynamicCanSpeculate }) {
         if (mode == OffsetMode::DynamicCanSpeculate &&
             (kind == LoadKind::BindlessImage ||
              kind == LoadKind::TextureHandle))
            continue;

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "guarded-speculate");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 8;
         b.shader->info.workgroup_size[1] = 8;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
         nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
         nir_def *dyn_off = nir_load_preamble(&b, 1, 32, .base = 20);
         nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);

         nir_def *cond =
            nir_iand(&b, nir_ilt(&b, gx, max_x), nir_ilt(&b, gy, max_y));
         nir_push_if(&b, cond);

         nir_def *src =
            (mode == OffsetMode::Const) ? nir_imm_int(&b, 0) : dyn_off;
         nir_def *desc = NULL;
         nir_tex_src_type desc_type = nir_tex_src_texture_offset;
         switch (kind) {
         case LoadKind::PushConstant:
            desc = (mode == OffsetMode::DynamicCanSpeculate)
                      ? nir_load_push_constant(&b, 1, 32, src,
                                               .access = ACCESS_CAN_SPECULATE)
                      : nir_load_push_constant(&b, 1, 32, src);
            desc_type = nir_tex_src_texture_offset;
            break;
         case LoadKind::Uniform:
            desc = (mode == OffsetMode::DynamicCanSpeculate)
                      ? nir_load_uniform(&b, 1, 32, src,
                                         .access = ACCESS_CAN_SPECULATE)
                      : nir_load_uniform(&b, 1, 32, src);
            desc_type = nir_tex_src_texture_offset;
            break;
         case LoadKind::BindlessImage:
            desc = nir_bindless_image_agx(&b, src, .desc_set = 0);
            desc_type = nir_tex_src_texture_handle;
            break;
         case LoadKind::TextureHandle:
            desc = nir_load_texture_handle_agx(&b, src);
            desc_type = nir_tex_src_texture_handle;
            break;
         }

         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
               nir_def *v = emit_txf_2d(&b, desc, nir_iadd_imm(&b, gx, dx),
                                        nir_iadd_imm(&b, gy, dy), true, false,
                                        NULL, nir_type_float32, desc_type);
               acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
            }
         }
         nir_store_global(&b, acc, out_ptr);
         nir_pop_if(&b, NULL);

         if (mode == OffsetMode::Dynamic) {
            EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
            TileCounts c = count_shader(b.shader);
            EXPECT_EQ(c.txf, 9u);
            EXPECT_EQ(c.load_shared, 0u);
         } else {
            EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
            nir_validate_shader(b.shader, "after guarded const/speculate 3x3");
            TileCounts c = count_shader(b.shader);
            EXPECT_EQ(c.txf, 2u);
            EXPECT_EQ(c.load_shared, 10u);
            EXPECT_GE(c.wg_barriers, 2u);
         }
         ralloc_free(b.shader);
      }
   }

   /* 2. Guarded dynamic 4x4 stencil: per-lane dynamic-offset load_push_constant
    *    computing coordinates inside `if (in_bounds)` must not hoist out of
    *    the guard, while a constant-offset load_push_constant still tiles. */
   for (bool const_off : { false, true }) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guarded-dyn-4x4-pc");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *mv_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *pix = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 10));
      nir_def *mv = nir_load_global(
         &b, 2, 32,
         nir_iadd(&b, mv_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 3))));
      nir_def *bx0 = nir_iadd(&b, gx, nir_channel(&b, mv, 0));
      nir_def *by = nir_iadd(&b, gy, nir_channel(&b, mv, 1));

      nir_def *in_bounds =
         nir_iand(&b, nir_ilt(&b, gx, max_x), nir_ilt(&b, gy, max_y));
      nir_push_if(&b, in_bounds);

      nir_def *pc_off = const_off ? nir_imm_int(&b, 0) : nir_ishl_imm(&b, gx, 2);
      nir_def *pc_bias = nir_load_push_constant(&b, 1, 32, pc_off);
      nir_def *bx = nir_iadd(&b, bx0, pc_bias);

      nir_def *xs[4], *ys[4];
      for (int i = 0; i < 4; i++) {
         xs[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, bx, i - 1), zero),
                          max_x);
         ys[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, by, i - 1), zero),
                          max_y);
      }

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (int j = 0; j < 4; j++) {
         for (int i = 0; i < 4; i++) {
            nir_def *tap = emit_txf_2d(&b, tex_off, xs[i], ys[j], true, false);
            acc = nir_fadd(&b, acc, tap);
         }
      }
      nir_store_global(
         &b, acc,
         nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 4))));
      nir_pop_if(&b, NULL);

      if (const_off) {
         EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
         nir_validate_shader(b.shader, "after guarded dyn 4x4 const pc");
         TileCounts c = count_shader(b.shader);
         EXPECT_EQ(c.txf, 17u);
         EXPECT_EQ(c.loops, 1u);
         EXPECT_GE(c.wg_barriers, 2u);
      } else {
         EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
         TileCounts c = count_shader(b.shader);
         EXPECT_EQ(c.txf, 16u);
         EXPECT_EQ(c.load_shared, 0u);
      }
      ralloc_free(b.shader);
   }
}

TEST(WorkgroupTexTile, InBlockBlockerStaysBeforeStaticFillAndBarrier)
{
   enum class Blocker {
      StoreGlobal,
      FenceMemToTex,
      Barrier,
   };

   for (Blocker kind :
        { Blocker::StoreGlobal, Blocker::FenceMemToTex, Blocker::Barrier }) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "in-block-blocker");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *pre_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

      nir_instr *blocker_instr = NULL;
      switch (kind) {
      case Blocker::StoreGlobal:
         blocker_instr =
            &nir_store_global(&b, nir_imm_float(&b, 1.0f), pre_ptr)->instr;
         break;
      case Blocker::FenceMemToTex:
         blocker_instr = &nir_fence_mem_to_tex_agx(&b)->instr;
         break;
      case Blocker::Barrier:
         blocker_instr =
            &nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                         .memory_scope = SCOPE_WORKGROUP,
                         .memory_semantics = NIR_MEMORY_ACQ_REL,
                         .memory_modes = nir_var_mem_shared)
                ->instr;
         break;
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int dy = -1; dy <= 1; dy++) {
         for (int dx = -1; dx <= 1; dx++) {
            nir_def *v = emit_txf_2d(&b, tex_off, nir_iadd_imm(&b, gx, dx),
                                     nir_iadd_imm(&b, gy, dy));
            acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
         }
      }
      nir_store_global(&b, acc, out_ptr);

      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
      nir_validate_shader(b.shader, "after in-block blocker static 3x3");

      TileCounts c = count_shader(b.shader);
      EXPECT_EQ(c.txf, 2u);
      EXPECT_EQ(c.store_shared, 2u);
      EXPECT_EQ(c.load_shared, 9u);
      EXPECT_EQ(c.wg_barriers, kind == Blocker::Barrier ? 2u : 1u);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_instr_index);
      unsigned blocker_idx = UINT_MAX;
      unsigned first_txf_idx = UINT_MAX;
      unsigned first_store_shared_idx = UINT_MAX;
      unsigned last_store_shared_idx = 0;
      unsigned tile_barrier_idx = UINT_MAX;
      unsigned first_load_shared_idx = UINT_MAX;

      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr == blocker_instr) {
               blocker_idx = instr->index;
               continue;
            }
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == nir_texop_txf) {
               if (instr->index < first_txf_idx)
                  first_txf_idx = instr->index;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_shared) {
                  if (instr->index < first_store_shared_idx)
                     first_store_shared_idx = instr->index;
                  if (instr->index > last_store_shared_idx)
                     last_store_shared_idx = instr->index;
               } else if (intr->intrinsic == nir_intrinsic_barrier &&
                          nir_intrinsic_execution_scope(intr) >=
                             SCOPE_WORKGROUP &&
                          (nir_intrinsic_memory_modes(intr) &
                           nir_var_mem_shared)) {
                  if (instr->index < tile_barrier_idx)
                     tile_barrier_idx = instr->index;
               } else if (intr->intrinsic == nir_intrinsic_load_shared) {
                  if (instr->index < first_load_shared_idx)
                     first_load_shared_idx = instr->index;
               }
            }
         }
      }

      ASSERT_NE(blocker_idx, UINT_MAX);
      ASSERT_NE(first_txf_idx, UINT_MAX);
      ASSERT_NE(first_store_shared_idx, UINT_MAX);
      ASSERT_NE(tile_barrier_idx, UINT_MAX);
      ASSERT_NE(first_load_shared_idx, UINT_MAX);
      EXPECT_LT(blocker_idx, first_txf_idx);
      EXPECT_LT(blocker_idx, first_store_shared_idx);
      EXPECT_LT(last_store_shared_idx, tile_barrier_idx);
      EXPECT_LT(blocker_idx, tile_barrier_idx);
      EXPECT_LT(tile_barrier_idx, first_load_shared_idx);

      ralloc_free(b.shader);
   }
}

TEST(WorkgroupTexTile, EndToEndCompileMultiChipAndG18Guard)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   auto preprocess_for_chip = [](nir_shader *s, enum agx_chip chip) {
      if (chip == AGX_CHIP_G18G)
         agx_preprocess_nir_g18g(s);
      else if (chip == AGX_CHIP_G17S)
         agx_preprocess_nir_native(s, chip);
      else if (chip == AGX_CHIP_G15S)
         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX3B);
      else
         agx_preprocess_nir(s);
   };

   for (enum agx_chip chip : chips) {
      /* Static 3x3 starting from shared_size == 0. */
      {
         nir_shader *s =
            make_static_3x3_shader(true, true, false, 1, false, 0, false);
         preprocess_for_chip(s, chip);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 64;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
            << "static 3x3 compile failed on chip " << chip;
         EXPECT_EQ(part.info.scratch_size, 0u);
         if (chip == AGX_CHIP_G18G) {
            /* G18 guard: never introduce brand-new shared allocation from 0. */
            EXPECT_EQ(part.info.local_size, 0u);
         } else {
            EXPECT_GE(part.info.local_size, 400u);
         }
         free(part.binary);
         ralloc_free(s);
      }

      /* Dynamic 4x4 starting from shared_size == 0 (and 64 B on G18G). */
      {
         unsigned orig_sh = (chip == AGX_CHIP_G18G) ? 64u : 0u;
         nir_shader *s = make_dynamic_4x4_shader(orig_sh, TexBinding::Direct);
         preprocess_for_chip(s, chip);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 64;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
            << "dynamic 4x4 compile failed on chip " << chip;
         EXPECT_EQ(part.info.scratch_size, 0u);
         EXPECT_GT(part.info.local_size, orig_sh);
         EXPECT_LE(part.info.local_size, 2560u);
         free(part.binary);
         ralloc_free(s);
      }
   }
}

static nir_shader *
make_fp_heavy_dynamic_4x4_shader(TexBinding binding, bool guarded,
                                 unsigned extra_fp_iters,
                                 unsigned extra_sfu_iters,
                                 bool downstream_if = true,
                                 bool uniform_only_fp = false,
                                 bool fp_in_else_only = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp-heavy-dyn-4x4");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *mv_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *desc = NULL;
   nir_tex_src_type desc_type = nir_tex_src_texture_offset;
   if (binding == TexBinding::Indexed) {
      desc = nir_load_preamble(&b, 1, 16, .base = 32);
   } else if (binding == TexBinding::Bindless) {
      desc = nir_bindless_image_agx(&b, nir_imm_int(&b, 32), .desc_set = 0);
      desc_type = nir_tex_src_texture_handle;
   }
   nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *mode_flag = nir_load_preamble(&b, 1, 32, .base = 20);
   nir_def *u_seed = nir_load_preamble(&b, 1, 32, .base = 22);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *pix = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 10));
   nir_def *mv = nir_load_global(
      &b, 2, 32, nir_iadd(&b, mv_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 3))));
   nir_def *bx = nir_iadd(&b, gx, nir_channel(&b, mv, 0));
   nir_def *by = nir_iadd(&b, gy, nir_channel(&b, mv, 1));

   nir_def *u_acc = u_seed;
   if (uniform_only_fp) {
      for (unsigned i = 0; i < extra_fp_iters; i++)
         u_acc = nir_ffma(&b, u_acc, nir_imm_float(&b, 1.01f),
                          nir_imm_float(&b, 0.01f * (i + 1)));
      for (unsigned i = 0; i < extra_sfu_iters; i++)
         u_acc = nir_fadd(&b, u_acc, nir_frcp(&b, nir_fadd_imm(&b, u_acc, 2.0f)));
   }

   nir_if *outer_if = NULL;
   if (guarded) {
      nir_def *cond = fp_in_else_only
                         ? nir_ine_imm(&b, mode_flag, 0)
                         : nir_iand(&b, nir_ilt(&b, gx, max_x),
                                    nir_ilt(&b, gy, max_y));
      outer_if = nir_push_if(&b, cond);
   }

   nir_def *xs[4], *ys[4];
   for (int i = 0; i < 4; i++) {
      xs[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, bx, i - 1), zero),
                       max_x);
      ys[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, by, i - 1), zero),
                       max_y);
   }

   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (int j = 0; j < 4; j++) {
      for (int i = 0; i < 4; i++) {
         nir_def *tap = emit_txf_2d(&b, desc, xs[i], ys[j], true, false, NULL,
                                    nir_type_float32, desc_type);
         acc = nir_ffma(&b, tap, nir_imm_float(&b, 0.25f), acc);
      }
   }

   auto emit_fp_chain = [&](nir_def *seed) {
      nir_def *v = seed;
      for (unsigned i = 0; i < extra_fp_iters; i++)
         v = nir_ffma(&b, v, nir_imm_float(&b, 0.99f),
                      nir_imm_float(&b, 0.001f * (i + 1)));
      for (unsigned i = 0; i < extra_sfu_iters; i++)
         v = nir_fadd(&b, v, nir_frcp(&b, nir_fadd_imm(&b, v, 2.0f)));
      return v;
   };

   if (!uniform_only_fp && !fp_in_else_only) {
      if (downstream_if) {
         nir_push_if(&b, nir_ine_imm(&b, mode_flag, 0));
         nir_def *heavy = emit_fp_chain(nir_channel(&b, acc, 0));
         nir_store_global(
            &b, heavy,
            nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 2))));
         nir_pop_if(&b, NULL);
      } else {
         nir_def *heavy = emit_fp_chain(nir_channel(&b, acc, 0));
         acc = nir_fadd(&b, acc, heavy);
      }
   }

   if (uniform_only_fp)
      acc = nir_fadd(&b, acc, u_acc);

   nir_store_global(
      &b, acc, nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 4))));

   if (guarded) {
      if (fp_in_else_only) {
         nir_push_else(&b, outer_if);
         nir_def *heavy = emit_fp_chain(nir_i2f32(&b, gx));
         nir_store_global(
            &b, heavy,
            nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 2))));
      }
      nir_pop_if(&b, outer_if);
   }

   return b.shader;
}

TEST(WorkgroupTexTile, Dynamic4x4FpBoundRejectedAllBindings)
{
   /* FP/SFU-bound dynamic 4x4 (16 txf + 64 vec1 ffma + 16*4 + 80*4 SFU =
    * ~480+ FP-eq / 16 tex >= 24) must be rejected regardless of descriptor
    * binding or whether heavy math sits in downstream control flow. */
   for (TexBinding binding :
        { TexBinding::Direct, TexBinding::Indexed, TexBinding::Bindless }) {
      for (bool guarded : { false, true }) {
         for (bool downstream_if : { false, true }) {
            nir_shader *s = make_fp_heavy_dynamic_4x4_shader(
               binding, guarded, 200, 40, downstream_if);
            EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s))
               << "binding=" << (int)binding << " guarded=" << guarded
               << " downstream_if=" << downstream_if;
            TileCounts c = count_shader(s);
            EXPECT_EQ(c.txf, 16u);
            EXPECT_EQ(c.loops, 0u);
            EXPECT_EQ(c.wg_barriers, 0u);
            EXPECT_EQ(c.load_shared, 0u);
            EXPECT_EQ(s->info.shared_size, 0u);
            ralloc_free(s);
         }
      }
   }

   /* Below-threshold TEX-bound bindless dynamic 4x4 still tiles. */
   {
      nir_shader *s = make_fp_heavy_dynamic_4x4_shader(
         TexBinding::Bindless, true, 64, 8, true);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after moderate-fp bindless dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      ralloc_free(s);
   }

   /* Workgroup-uniform FP/SFU setup (hoisted to preamble) must not block
    * dynamic tiling of a TEX-bound shader. */
   {
      nir_shader *s = make_fp_heavy_dynamic_4x4_shader(
         TexBinding::Bindless, true, 400, 100, false, true);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after uniform-fp dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      ralloc_free(s);
   }

   /* Heavy FP math in a mutually-exclusive else branch must not block tiling
    * a TEX-bound stencil inside the then branch. */
   {
      nir_shader *s = make_fp_heavy_dynamic_4x4_shader(
         TexBinding::Indexed, true, 400, 100, false, false, true);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after mutually-exclusive else dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      ralloc_free(s);
   }
}

TEST(WorkgroupTexTile, StaticHighAluStillTiles)
{
   /* Static 3x3 and static 64x1 Remap8x8 (RCAS-like) must still tile even with
    * heavy FP/SFU math, for both indexed and bindless descriptors. */
   for (bool bindless : { false, true }) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "static-high-alu-rcas");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *wgid = nir_load_workgroup_id(&b);
      nir_def *wx = nir_ishl_imm(&b, nir_channel(&b, wgid, 0), 4);
      nir_def *wy = nir_ishl_imm(&b, nir_channel(&b, wgid, 1), 4);
      nir_def *lx = nir_ior(&b, nir_iand_imm(&b, lid, 1),
                            nir_ishl_imm(&b, nir_ubfe_imm(&b, lid, 2, 2), 1));
      nir_def *ly = nir_ior(&b, nir_ubfe_imm(&b, lid, 1, 1),
                            nir_ishl_imm(&b, nir_ubfe_imm(&b, lid, 4, 2), 1));
      nir_def *bx = nir_iadd(&b, wx, lx);
      nir_def *by = nir_iadd(&b, wy, ly);
      nir_def *desc =
         bindless ? nir_bindless_image_agx(&b, nir_imm_int(&b, 32), .desc_set = 0)
                  : nir_load_preamble(&b, 1, 16, .base = 32);
      nir_tex_src_type desc_type = bindless ? nir_tex_src_texture_handle
                                            : nir_tex_src_texture_offset;
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_def *acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
      const int qx[4] = { 0, 8, 0, 8 };
      const int qy[4] = { 0, 0, 8, 8 };
      const int ox[5] = { 0, -1, 1, 0, 0 };
      const int oy[5] = { 0, 0, 0, -1, 1 };
      for (int q = 0; q < 4; q++) {
         for (int k = 0; k < 5; k++) {
            nir_def *v = emit_txf_2d(
               &b, desc, nir_iadd_imm(&b, bx, qx[q] + ox[k]),
               nir_iadd_imm(&b, by, qy[q] + oy[k]), true, false, NULL,
               nir_type_float32, desc_type);
            acc = nir_fadd(&b, acc, nir_trim_vector(&b, v, 3));
         }
      }
      nir_def *s = nir_channel(&b, acc, 0);
      for (unsigned i = 0; i < 400; i++)
         s = nir_ffma(&b, s, nir_imm_float(&b, 0.99f), nir_imm_float(&b, 0.01f));
      for (unsigned i = 0; i < 80; i++)
         s = nir_fadd(&b, s, nir_frcp(&b, nir_fadd_imm(&b, s, 2.0f)));
      nir_store_global(&b, nir_fadd(&b, acc, s), out_ptr);

      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(b.shader));
      nir_validate_shader(b.shader, "after high-alu static remap 64x1");
      TileCounts c = count_shader(b.shader);
      EXPECT_EQ(c.txf, 1u);
      EXPECT_EQ(c.load_shared, 20u);
      EXPECT_EQ(c.wg_barriers, 1u);
      ralloc_free(b.shader);
   }
}

TEST(WorkgroupTexTile, DynamicRespectsOrigSharedOccupancyBudget)
{
   /* Pre-existing 4096 B or 2048 B shared memory on 8x8 already exhausts the
    * 2560 B dynamic occupancy budget; do not push total shared_size over the
    * occupancy cliff for a speculative dynamic tile. */
   for (unsigned orig_sh : { 4096u, 2048u }) {
      nir_shader *s = make_dynamic_4x4_shader(orig_sh, TexBinding::Indexed);
      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(s));
      TileCounts c = count_shader(s);
      EXPECT_EQ(c.txf, 16u);
      EXPECT_EQ(c.wg_barriers, 0u);
      EXPECT_EQ(s->info.shared_size, orig_sh);
      ralloc_free(s);
   }

   /* Small pre-existing shared memory (64 B) still tiles and stays <= 2560 B. */
   {
      nir_shader *s = make_dynamic_4x4_shader(64u, TexBinding::Indexed);
      EXPECT_TRUE(agx_nir_opt_workgroup_tex_tile(s));
      nir_validate_shader(s, "after small orig_shared dynamic 4x4");
      EXPECT_EQ(count_shader(s).loops, 1u);
      EXPECT_LE(s->info.shared_size, 2560u);
      ralloc_free(s);
   }
}

TEST(WorkgroupTexTile, DynamicRejectsProvablyOversizedAxisSpan)
{
   /* 1. SPD-like 256x1 downsampler fetching 4 quads separated by `ior ..., 32`
    *    (intra-lane span 34 > MAX_DYN_DIM=24, workgroup span 64x64). Both
    *    clamped-to-uniform and unclamped forms must be rejected without
    *    emitting dead bbox reductions or barriers. */
   for (bool clamped : { false, true }) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "spd-64x64-span");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lidx = nir_load_local_invocation_index(&b);
      nir_def *wgid = nir_load_workgroup_id(&b);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *max_x = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *max_y = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *lx = nir_ishl_imm(&b, nir_iand_imm(&b, lidx, 0xf), 1);
      nir_def *ly = nir_ishl_imm(&b, nir_ushr_imm(&b, lidx, 4), 1);
      nir_def *bx = nir_ior(&b, lx, nir_ishl_imm(&b, nir_channel(&b, wgid, 0), 6));
      nir_def *by = nir_iadd(&b, ly, nir_ishl_imm(&b, nir_channel(&b, wgid, 1), 6));

      nir_def *xs[4] = {
         bx,
         nir_ior_imm(&b, bx, 1),
         nir_ior_imm(&b, bx, 32),
         nir_ior_imm(&b, bx, 33),
      };
      nir_def *ys[4] = {
         by,
         nir_ior_imm(&b, by, 1),
         nir_iadd_imm(&b, by, 32),
         nir_iadd_imm(&b, by, 33),
      };
      if (clamped) {
         for (int i = 0; i < 4; i++) {
            xs[i] = nir_imax(&b, zero, nir_imin(&b, xs[i], max_x));
            ys[i] = nir_imax(&b, zero, nir_imin(&b, ys[i], max_y));
         }
      }

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (int j = 0; j < 4; j++)
         for (int i = 0; i < 4; i++)
            acc = nir_fadd(&b, acc, emit_txf_2d(&b, tex_off, xs[i], ys[j]));
      nir_store_global(&b, acc, out_ptr);

      EXPECT_FALSE(agx_nir_opt_workgroup_tex_tile(b.shader));
      TileCounts c = count_shader(b.shader);
      EXPECT_EQ(c.txf, 16u);
      EXPECT_EQ(c.loops, 0u);
      EXPECT_EQ(c.wg_barriers, 0u);
      EXPECT_EQ(b.shader->info.shared_size, 0u);
      ralloc_free(b.shader);
   }

   /* 2. Dynamic-base wide additive stride (bx + 32) rejected unless clamped to
    *    a compile-time constant range <= MAX_DYN_DIM. */
   for (bool tiny_const_clamp : { false, true }) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dyn-wide-stride");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *mv_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tex_off = nir_load_preamble(&b, 1, 16, .base = 32);
      nir_def *hi = tiny_const_clamp
                       ? nir_imm_int(&b, 15)
                       : nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *pix = nir_iadd(&b, gx, nir_ishl_imm(&b, gy, 10));
      nir_def *mv = nir_load_global(
         &b, 2, 32,
         nir_iadd(&b, mv_ptr, nir_u2u64(&b, nir_ishl_imm(&b, pix, 3))));
      nir_def *bx = nir_iadd(&b, gx, nir_channel(&b, mv, 0));
      nir_def *by = nir_iadd(&b, gy, nir_channel(&b, mv, 1));

      const int offs[4] = { 0, 1, 32, 33 };
      nir_def *xs[4], *ys[4];
      for (int i = 0; i < 4; i++) {
         xs[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, bx, offs[i]), zero),
                          hi);
         ys[i] = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, by, i), zero), hi);
      }

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (int j = 0; j < 4; j++)
         for (int i = 0; i < 4; i++)
            acc = nir_fadd(&b, acc, emit_txf_2d(&b, tex_off, xs[i], ys[j]));
      nir_store_global(&b, acc, out_ptr);

      EXPECT_EQ(agx_nir_opt_workgroup_tex_tile(b.shader), tiny_const_clamp);
      if (tiny_const_clamp)
         nir_validate_shader(b.shader, "after tiny const clamp dynamic");
      ralloc_free(b.shader);
   }
}

TEST(WorkgroupTexTile, EndToEndCompileHighAluDynamicSkippedMultiChip)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   auto preprocess_for_chip = [](nir_shader *s, enum agx_chip chip) {
      if (chip == AGX_CHIP_G18G)
         agx_preprocess_nir_g18g(s);
      else if (chip == AGX_CHIP_G17S)
         agx_preprocess_nir_native(s, chip);
      else if (chip == AGX_CHIP_G15S)
         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX3B);
      else
         agx_preprocess_nir(s);
   };

   for (enum agx_chip chip : chips) {
      nir_shader *s = make_fp_heavy_dynamic_4x4_shader(
         TexBinding::Direct, true, 200, 40, true);
      preprocess_for_chip(s, chip);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 64;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
         << "fp-heavy dynamic 4x4 compile failed on chip " << chip;
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_EQ(part.info.local_size, 0u);
      free(part.binary);
      ralloc_free(s);
   }
}

} // namespace
