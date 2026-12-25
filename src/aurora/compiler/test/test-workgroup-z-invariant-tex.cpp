/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_nir.h"
#include "aurora/lib/agx_chip.h"
}

namespace {

class WorkgroupZInvariantTex : public testing::Test {
 protected:
   WorkgroupZInvariantTex()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~WorkgroupZInvariantTex()
   {
      glsl_type_singleton_decref();
   }
};

static nir_def *
build_txf_2d(nir_builder *b, nir_def *coord, nir_def *lod, nir_def *tex_offset,
             nir_texop op = nir_texop_txf, bool lowered_coord = true)
{
   unsigned nr_srcs = 1;
   if (lod)
      nr_srcs++;
   if (tex_offset)
      nr_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, nr_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(
      lowered_coord ? nir_tex_src_backend1 : nir_tex_src_coord, coord);
   if (lod)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   if (tex_offset)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_offset);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_intrinsic(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_tex(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

static nir_shader *
make_4x4x4_pyramid_shader(unsigned wx, unsigned wy, unsigned wz,
                          unsigned init_shared, bool uniform_cond,
                          unsigned num_taps)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "zinv-pyramid");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = wx;
   b.shader->info.workgroup_size[1] = wy;
   b.shader->info.workgroup_size[2] = wz;
   b.shader->info.shared_size = init_shared;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_flag = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *gz = nir_channel(&b, gid, 2);

   nir_def *cond = uniform_cond ? nir_ine_imm(&b, u_flag, 0)
                                : nir_ult_imm(&b, gz, 3);

   nir_push_if(&b, cond);
   nir_def *acc = NULL;
   for (unsigned i = 0; i < num_taps; i++) {
      int dx = (int)(i % 3) - 1;
      int dy = (int)(i / 3) - 1;
      nir_def *coord =
         nir_vec2(&b, nir_iadd_imm(&b, gx, dx), nir_iadd_imm(&b, gy, dy));
      nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL);
      nir_def *ch = nir_channel(&b, t, 0);
      acc = acc ? nir_fmax(&b, acc, ch) : ch;
   }
   nir_push_else(&b, NULL);
   nir_def *fallback = nir_imm_float(&b, 1000.0f);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, acc, fallback);
   nir_def *lidx = nir_load_local_invocation_index(&b);
   nir_def *ptr = nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, lidx, 2)));
   nir_store_global(&b, res, ptr, .write_mask = 1);
   return b.shader;
}

TEST_F(WorkgroupZInvariantTex, Deduplicates4x4x4DivergentCondAndCompilesAllChips)
{
   nir_shader *orig = make_4x4x4_pyramid_shader(4, 4, 4, 100, false, 9);
   nir_shader *s = nir_shader_clone(NULL, orig);

   EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(s));
   nir_validate_shader(s, "after z-invariant tex dedup");

   /* 100 existing + 16*4 table + 2*4 subgroup flags = 172 bytes. */
   EXPECT_EQ(s->info.shared_size, 172u);
   EXPECT_EQ(count_tex(s), 9u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_ballot), 1u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_load_subgroup_invocation), 1u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_load_subgroup_id), 1u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_barrier), 2u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_load_shared), 2u);
   EXPECT_TRUE(
      BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_ID));
   EXPECT_TRUE(BITSET_TEST(s->info.system_values_read,
                           SYSTEM_VALUE_SUBGROUP_INVOCATION));
   EXPECT_TRUE(
      BITSET_TEST(s->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID));

   /* Second run must be a no-op (original region no longer has tex ops). */
   EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(s));
   ralloc_free(s);

   /* Full end-to-end compile across AGX2, AGX3B, AGX3C, and AGX3D. */
   const std::array<enum agx_chip, 4> chips = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_shader *cs = nir_shader_clone(NULL, orig);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(cs, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(cs->info.shared_size, 172u);
      free(part.binary);
      ralloc_free(cs);
   }

   ralloc_free(orig);
}

TEST_F(WorkgroupZInvariantTex, DeduplicatesWorkgroupUniformCondWithSingleBarrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "zinv-uniform");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 4;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_flag = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_push_if(&b, nir_ine_imm(&b, u_flag, 0));
   nir_def *sum_x = nir_imm_float(&b, 0.0f);
   nir_def *sum_y = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; i++) {
      nir_def *coord = nir_vec2(&b, nir_iadd_imm(&b, gx, i), gy);
      nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL);
      sum_x = nir_fadd(&b, sum_x, nir_channel(&b, t, 0));
      sum_y = nir_fadd(&b, sum_y, nir_channel(&b, t, 1));
   }
   nir_def *pair = nir_vec2(&b, sum_x, sum_y);
   nir_push_else(&b, NULL);
   nir_def *zero = nir_imm_vec2(&b, 0.0f, 0.0f);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, pair, zero);
   nir_store_global(&b, res, out_addr, .write_mask = 0x3);

   EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
   nir_validate_shader(b.shader, "after uniform cond dedup");

   /* 16 xy lanes * 2 exported scalars * 4 bytes = 128 bytes; 0 flag bytes. */
   EXPECT_EQ(b.shader->info.shared_size, 128u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_ballot), 0u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_load_subgroup_id), 0u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_load_shared), 2u);

   ralloc_free(b.shader);
}

TEST_F(WorkgroupZInvariantTex, SingleSubgroupDivergentCondSkipsFlagSharedMemory)
{
   nir_shader *s = make_4x4x4_pyramid_shader(4, 4, 2, 0, false, 4);

   EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(s));
   nir_validate_shader(s, "after single-subgroup dedup");

   /* 16 xy lanes * 4 bytes = 64 bytes; single subgroup needs no flag slots. */
   EXPECT_EQ(s->info.shared_size, 64u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_ballot), 1u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_load_subgroup_id), 0u);
   EXPECT_EQ(count_intrinsic(s, nir_intrinsic_barrier), 1u);

   ralloc_free(s);
}

TEST_F(WorkgroupZInvariantTex, PreLoweredSharedElementIndexModeEmits16BitOffsets)
{
   nir_shader *s = make_4x4x4_pyramid_shader(4, 4, 4, 16, false, 4);
   s->info.shared_element_index_agx = true;

   EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(s));
   nir_validate_shader(s, "after pre-lowered element-index dedup");
   EXPECT_EQ(s->info.shared_size, 16u + 16u * 4u + 2u * 4u);

   unsigned shared_ops = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_shared) {
            EXPECT_EQ(intr->src[0].ssa->bit_size, 16u);
            shared_ops++;
         } else if (intr->intrinsic == nir_intrinsic_store_shared) {
            EXPECT_EQ(intr->src[1].ssa->bit_size, 16u);
            shared_ops++;
         }
      }
   }
   EXPECT_EQ(shared_ops, 4u);

   ralloc_free(s);
}

TEST_F(WorkgroupZInvariantTex, RejectsUnsafeAndIneligibleRegions)
{
   /* 1. Z-dependent coordinate (`gid.z`). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zdep-gidz");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gz = nir_channel(&b, gid, 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ult_imm(&b, gz, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gz), nir_imm_int(&b, 0),
                                   NULL, nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "zdep-gidz");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Implicit-LOD texture op (`nir_texop_tex`). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "implicit-lod");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_u2f32(&b, nir_channel(&b, gid, 0));
      nir_def *gy = nir_u2f32(&b, nir_channel(&b, gid, 1));
      nir_def *gz = nir_channel(&b, gid, 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ult_imm(&b, gz, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), NULL, NULL,
                                   nir_texop_tex, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "implicit-lod");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Non-workgroup-uniform texture descriptor offset. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div-desc");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *gz = nir_channel(&b, gid, 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ult_imm(&b, gz, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), nir_imm_int(&b, 0),
                                   gx, nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "div-desc");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Preceding early return before the candidate `if`. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "early-exit");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *gz = nir_channel(&b, gid, 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_uge_imm(&b, gx, 16));
      nir_jump(&b, nir_jump_return);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, nir_ult_imm(&b, gz, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), nir_imm_int(&b, 0),
                                   NULL, nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "early-exit");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Fewer than 4 tex ops, `wz == 1`, variable WG size, internal, and shared overflow. */
   {
      nir_shader *too_few = make_4x4x4_pyramid_shader(4, 4, 4, 0, false, 3);
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(too_few));
      ralloc_free(too_few);

      nir_shader *flat = make_4x4x4_pyramid_shader(4, 4, 1, 0, false, 9);
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(flat));
      ralloc_free(flat);

      nir_shader *var_wg = make_4x4x4_pyramid_shader(4, 4, 4, 0, false, 9);
      var_wg->info.workgroup_size_variable = true;
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(var_wg));
      ralloc_free(var_wg);

      nir_shader *internal = make_4x4x4_pyramid_shader(4, 4, 4, 0, false, 9);
      internal->info.internal = true;
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(internal));
      ralloc_free(internal);

      nir_shader *big_shared =
         make_4x4x4_pyramid_shader(4, 4, 4, 16360, false, 9);
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(big_shared));
      ralloc_free(big_shared);
   }

   /* 6. Side-effecting store inside `then_block`. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sidefx");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *gz = nir_channel(&b, gid, 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ult_imm(&b, gz, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), nir_imm_int(&b, 0),
                                   NULL, nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x2000));
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "sidefx");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }

   /* 7. Already single-Z-slice guard (`if (lid.z == 0)`). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "already-single-z");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ieq_imm(&b, nir_channel(&b, lid, 2), 0));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), nir_imm_int(&b, 0),
                                   NULL, nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "already-single-z");
      EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      ralloc_free(b.shader);
   }
}

TEST_F(WorkgroupZInvariantTex, UndefCondDoesNotUseUniformBarrierPath)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "undef-cond");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 4;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_push_if(&b, nir_undef(&b, 1, 1));
   nir_def *acc = zero;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *t = build_txf_2d(&b, nir_vec2(&b, gx, gy), nir_imm_int(&b, 0),
                                NULL, nir_texop_txf, false);
      acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
   }
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, acc, zero);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
   nir_validate_shader(b.shader, "before undef cond dedup");

   EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
   nir_validate_shader(b.shader, "after undef cond dedup");
   /* Must reduce via ballot + subgroup flags (not treat undef as wg-uniform). */
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_ballot), 1u);
   EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_barrier), 2u);
   ralloc_free(b.shader);
}

TEST_F(WorkgroupZInvariantTex, RejectsZDependentPushConstantAndUniformOffsets)
{
   for (bool use_uniform : {false, true}) {
      for (bool inside_then : {false, true}) {
         SCOPED_TRACE(use_uniform ? "load_uniform" : "load_push_constant");
         SCOPED_TRACE(inside_then ? "inside_then" : "before_if");

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "zdep-const-offset");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 4;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *gz = nir_channel(&b, gid, 2);
         nir_def *zero = nir_imm_float(&b, 0.0f);

         /* Compute the Z-dependent byte offset before `if` so the region check
          * specifically exercises scalar_is_inv() on the load's offset src. */
         nir_def *z_off = nir_ishl_imm(&b, gz, 2);
         nir_def *bias = NULL;
         if (!inside_then) {
            bias = use_uniform ? nir_load_uniform(&b, 1, 32, z_off)
                               : nir_load_push_constant(&b, 1, 32, z_off);
         }

         nir_push_if(&b, nir_ult_imm(&b, gz, 3));
         if (inside_then) {
            /* Mark speculatable so only Z-invariance of src[0] rejects it. */
            bias = use_uniform
                      ? nir_load_uniform(&b, 1, 32, z_off,
                                         .access = ACCESS_CAN_SPECULATE)
                      : nir_load_push_constant(&b, 1, 32, z_off,
                                               .access = ACCESS_CAN_SPECULATE);
         }
         nir_def *acc = zero;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *coord =
               nir_vec2(&b, nir_iadd(&b, nir_iadd_imm(&b, gx, i), bias), gy);
            nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                      nir_texop_txf, false);
            acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
         }
         nir_pop_if(&b, NULL);

         nir_def *res = nir_if_phi(&b, acc, zero);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "zdep-const-offset");
         EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
         ralloc_free(b.shader);
      }
   }
}

TEST_F(WorkgroupZInvariantTex, NonUniformPushConstantAndUniformCondUsesBallotPath)
{
   for (bool use_uniform : {false, true}) {
      for (bool use_z_offset : {false, true}) {
         SCOPED_TRACE(use_uniform ? "load_uniform" : "load_push_constant");
         SCOPED_TRACE(use_z_offset ? "gid.z" : "gid.x");

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "non-uniform-const-cond");
         b.shader->info.internal = false;
         b.shader->info.io_lowered = true;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 4;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *gz = nir_channel(&b, gid, 2);
         nir_def *zero = nir_imm_float(&b, 0.0f);

         nir_def *off = nir_ishl_imm(&b, use_z_offset ? gz : gx, 2);
         nir_def *flag = use_uniform ? nir_load_uniform(&b, 1, 32, off)
                                     : nir_load_push_constant(&b, 1, 32, off);
         nir_push_if(&b, nir_ine_imm(&b, flag, 0));
         nir_def *acc = zero;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *coord = nir_vec2(&b, nir_iadd_imm(&b, gx, i), gy);
            nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                      nir_texop_txf, false);
            acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
         }
         nir_pop_if(&b, NULL);

         nir_def *res = nir_if_phi(&b, acc, zero);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "before non-uniform const cond");

         EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
         nir_validate_shader(b.shader, "after non-uniform const cond");
         /* Must not treat dynamic-offset load as wg-uniform (no divergent
          * barrier inside `if (cond)`). */
         EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_ballot), 1u);
         EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_barrier), 2u);
         EXPECT_EQ(b.shader->info.shared_size, 72u);
         ralloc_free(b.shader);
      }

      /* Constant offset remains workgroup-uniform and uses the 1-barrier path. */
      SCOPED_TRACE(use_uniform ? "load_uniform-const" : "load_push_constant-const");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "uniform-const-cond");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 4;
      b.shader->info.workgroup_size[1] = 4;
      b.shader->info.workgroup_size[2] = 4;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *gx = nir_channel(&b, gid, 0);
      nir_def *gy = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *flag =
         use_uniform ? nir_load_uniform(&b, 1, 32, nir_imm_int(&b, 0))
                     : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *coord = nir_vec2(&b, nir_iadd_imm(&b, gx, i), gy);
         nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                   nir_texop_txf, false);
         acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, acc, zero);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
      nir_validate_shader(b.shader, "before uniform const cond");

      EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
      nir_validate_shader(b.shader, "after uniform const cond");
      EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_ballot), 0u);
      EXPECT_EQ(count_intrinsic(b.shader, nir_intrinsic_barrier), 1u);
      EXPECT_EQ(b.shader->info.shared_size, 64u);
      ralloc_free(b.shader);
   }
}

TEST_F(WorkgroupZInvariantTex,
       RejectsSpeculativeDynamicPushConstantAndUniformInThenBlock)
{
   for (bool use_uniform : {false, true}) {
      SCOPED_TRACE(use_uniform ? "load_uniform" : "load_push_constant");

      /* 1. Dynamic Z-invariant offset without ACCESS_CAN_SPECULATE -> reject. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "spec-dyn-const-reject");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 4;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *gz = nir_channel(&b, gid, 2);
         nir_def *zero = nir_imm_float(&b, 0.0f);
         nir_def *x_off = nir_ishl_imm(&b, gx, 2);

         nir_push_if(&b, nir_ult_imm(&b, gz, 3));
         nir_def *bias = use_uniform ? nir_load_uniform(&b, 1, 32, x_off)
                                     : nir_load_push_constant(&b, 1, 32, x_off);
         nir_def *acc = zero;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *coord =
               nir_vec2(&b, nir_iadd(&b, nir_iadd_imm(&b, gx, i), bias), gy);
            nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                      nir_texop_txf, false);
            acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
         }
         nir_pop_if(&b, NULL);

         nir_def *res = nir_if_phi(&b, acc, zero);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "spec-dyn-const-reject");
         EXPECT_FALSE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
         ralloc_free(b.shader);
      }

      /* 2. Constant offset without ACCESS_CAN_SPECULATE -> allow. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "spec-imm-const-allow");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 4;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *gz = nir_channel(&b, gid, 2);
         nir_def *zero = nir_imm_float(&b, 0.0f);

         nir_push_if(&b, nir_ult_imm(&b, gz, 3));
         nir_def *bias =
            use_uniform ? nir_load_uniform(&b, 1, 32, nir_imm_int(&b, 4))
                        : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
         nir_def *acc = zero;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *coord =
               nir_vec2(&b, nir_iadd(&b, nir_iadd_imm(&b, gx, i), bias), gy);
            nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                      nir_texop_txf, false);
            acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
         }
         nir_pop_if(&b, NULL);

         nir_def *res = nir_if_phi(&b, acc, zero);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "before spec-imm-const-allow");
         EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
         nir_validate_shader(b.shader, "after spec-imm-const-allow");
         ralloc_free(b.shader);
      }

      /* 3. Dynamic Z-invariant offset with ACCESS_CAN_SPECULATE -> allow. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "spec-dyn-const-allow");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 4;
         b.shader->info.workgroup_size[2] = 4;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *gx = nir_channel(&b, gid, 0);
         nir_def *gy = nir_channel(&b, gid, 1);
         nir_def *gz = nir_channel(&b, gid, 2);
         nir_def *zero = nir_imm_float(&b, 0.0f);
         nir_def *x_off = nir_ishl_imm(&b, gx, 2);

         nir_push_if(&b, nir_ult_imm(&b, gz, 3));
         nir_def *bias =
            use_uniform
               ? nir_load_uniform(&b, 1, 32, x_off,
                                  .access = ACCESS_CAN_SPECULATE)
               : nir_load_push_constant(&b, 1, 32, x_off,
                                        .access = ACCESS_CAN_SPECULATE);
         nir_def *acc = zero;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *coord =
               nir_vec2(&b, nir_iadd(&b, nir_iadd_imm(&b, gx, i), bias), gy);
            nir_def *t = build_txf_2d(&b, coord, nir_imm_int(&b, 0), NULL,
                                      nir_texop_txf, false);
            acc = nir_fmax(&b, acc, nir_channel(&b, t, 0));
         }
         nir_pop_if(&b, NULL);

         nir_def *res = nir_if_phi(&b, acc, zero);
         nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));
         nir_validate_shader(b.shader, "before spec-dyn-const-allow");
         EXPECT_TRUE(agx_nir_opt_workgroup_z_invariant_tex(b.shader));
         nir_validate_shader(b.shader, "after spec-dyn-const-allow");
         ralloc_free(b.shader);
      }
   }
}

TEST_F(WorkgroupZInvariantTex, G18ZeroSharedDoesNotIntroduceSharedMemory)
{
   nir_shader *orig = make_4x4x4_pyramid_shader(4, 4, 4, 0, false, 9);

   /* On G15S and G17S, a shader starting with shared_size == 0 is eligible. */
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G17S}) {
      SCOPED_TRACE(chip);
      nir_shader *cs = nir_shader_clone(NULL, orig);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(cs, &key, &part));
      EXPECT_EQ(part.info.local_size, 72u);
      free(part.binary);
      ralloc_free(cs);
   }

   /* On G18G, threadgroup memory base is preloaded in uniform half 8 only when
    * the frontend already saw shared_size > 0; keep local_size == 0 here. */
   {
      nir_shader *cs = nir_shader_clone(NULL, orig);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(cs, &key, &part));
      EXPECT_EQ(part.info.local_size, 0u);
      free(part.binary);
      ralloc_free(cs);
   }

   ralloc_free(orig);
}

} /* namespace */
