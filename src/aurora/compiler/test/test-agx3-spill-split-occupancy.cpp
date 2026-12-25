/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <vector>

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"
#include "agx_test_spill.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

TEST(Agx3SpillSplitOccupancy, FragmentSpillTrialCoalescesKilledSplit)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;

      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_FRAGMENT;

      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, vec, base, agx_immediate(0), AGX_FORMAT_I32, 0xf, 0,
                         false);
      agx_instr *split = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         split->dest[i] = agx_temp(ctx, AGX_SIZE_32);
         agx_unit_test(b, split->dest[i]);
      }
      agx_unit_test(b, base);
      agx_stop(b);

      agx_compute_liveness(ctx);
      ASSERT_TRUE(split->src[0].kill);

      const unsigned normal = agx_calc_register_demand(ctx, false);
      EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));

      /* Spilling fragment retry uses occupancy_remat_cap == 0 with
       * compute_split_remat == true and must receive coalesced-split credit. */
      ctx->occupancy_remat_cap = 0;
      ctx->compute_split_remat = true;
      EXPECT_TRUE(agx_trial_coalesces_split(ctx, split));
      EXPECT_EQ(agx_calc_register_demand(ctx, false) + 8u, normal);

      /* Non-killed split never coalesces. */
      split->src[0].kill = false;
      EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
      split->src[0].kill = true;

      /* AGX2 never enables AGX3 trial coalescing. */
      agx_device_key_set_target(&key.dev, AGX_CHIP_G13G);
      EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));

      ralloc_free(mem);
   }
}

TEST(Agx3SpillSplitOccupancy, HoistPaddedVec3TextureAndLoadSplitsBothChips)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (mesa_shader_stage stage :
           {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
         for (bool remat_only : {true, false}) {
            SCOPED_TRACE(::testing::Message()
                         << "chip=" << chip << " stage=" << stage
                         << " remat_only=" << remat_only);
            void *mem = ralloc_context(NULL);
            agx_builder *b = agx_test_builder(mem);
            agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, chip);
            key.has_scratch = true;
            b->shader->key = &key;
            b->shader->stage = stage;
            b->shader->compute_split_remat = true;

            agx_index coord = agx_preload(b, agx_register(0, AGX_SIZE_32));
            agx_index base = agx_preload(b, agx_register(2, AGX_SIZE_64));

            /* 6 back-to-back vec3 producers (4 local_loads + 2 device_loads):
             * each reserves 8 POT halves until SPLIT, wasting 12 halves across
             * the batch until hoisted. */
            agx_instr *prods[6];
            agx_index vecs[6];
            for (unsigned i = 0; i < 4; ++i) {
               vecs[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
               prods[i] = agx_local_load_to(b, vecs[i], coord,
                                            agx_immediate(i * 12),
                                            AGX_FORMAT_I32, 0x7);
            }
            for (unsigned i = 4; i < 6; ++i) {
               vecs[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
               prods[i] = agx_device_load_to(b, vecs[i], base,
                                             agx_immediate(i * 12),
                                             AGX_FORMAT_I32, 0x7, 0, false);
            }

            agx_instr *splits[6];
            agx_index scalars[18];
            unsigned s = 0;
            for (unsigned i = 0; i < 6; ++i) {
               splits[i] = agx_split(b, 3, vecs[i]);
               for (unsigned c = 0; c < 3; ++c) {
                  scalars[s] = agx_temp(b->shader, AGX_SIZE_32);
                  splits[i]->dest[c] = scalars[s++];
               }
            }
            for (unsigned i = 0; i < s; ++i)
               agx_unit_test(b, scalars[i]);
            agx_stop(b);

            agx_compute_liveness(b->shader);
            const unsigned before = agx_calc_register_demand(b->shader, false);
            ASSERT_GE(before, 48u);

            const unsigned k = remat_only ? before - 4u : before;
            agx_spill(b->shader, k, remat_only);
            ASSERT_FALSE(b->shader->ra_failed);
            agx_validate(b->shader, "hoist_padded_vec3_splits");
            agx_compute_liveness(b->shader);
            const unsigned after = agx_calc_register_demand(b->shader, false);
            EXPECT_LE(after + 10u, before);

            for (unsigned i = 0; i < 6; ++i)
               EXPECT_EQ(prods[i]->link.next, &splits[i]->link);

            ralloc_free(mem);
         }
      }
   }
}

TEST(Agx3SpillSplitOccupancy, HoistFullVec4SplitSpillsOnlyColdChannel)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (mesa_shader_stage stage :
           {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " stage=" << stage);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.has_scratch = true;
         b->shader->key = &key;
         b->shader->stage = stage;
         b->shader->compute_split_remat = true;

         agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
         agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_instr *ld = agx_device_load_to(b, vec, base, agx_immediate(0),
                                            AGX_FORMAT_I32, 0xf, 0, false);

         /* Pressure spike between ld and its delayed split: 6 live 32-bit
          * values = 12 halves plus 8 halves for vec = 20 halves > k. */
         agx_index live[6];
         for (unsigned i = 0; i < 6; ++i) {
            live[i] = agx_temp(b->shader, AGX_SIZE_32);
            agx_device_load_to(b, live[i], base, agx_immediate(64 + i * 4),
                               AGX_FORMAT_I32, 0x1, 0, false);
         }

         agx_instr *split = agx_split(b, 4, vec);
         agx_index ch[4];
         for (unsigned c = 0; c < 4; ++c) {
            ch[c] = agx_temp(b->shader, AGX_SIZE_32);
            split->dest[c] = ch[c];
         }

         /* Hot channels ch[0..2] are consumed right after the spike; cold
          * channel ch[3] stays live across a second pressure region. */
         agx_index hot = agx_fadd(b, agx_fadd(b, ch[0], ch[1]), ch[2]);
         agx_unit_test(b, hot);
         for (unsigned i = 0; i < 6; ++i)
            agx_unit_test(b, live[i]);

         agx_index tail[6];
         for (unsigned i = 0; i < 6; ++i) {
            tail[i] = agx_temp(b->shader, AGX_SIZE_32);
            agx_device_load_to(b, tail[i], base, agx_immediate(128 + i * 4),
                               AGX_FORMAT_I32, 0x1, 0, false);
         }
         for (unsigned i = 0; i < 6; ++i)
            agx_unit_test(b, tail[i]);

         agx_unit_test(b, ch[3]);
         agx_stop(b);

         agx_compute_liveness(b->shader);
         /* Tight register budget forces spilling, but hoisting split right
          * after ld lets Belady evict only cold ch[3] instead of all 4
          * channels of vec. */
         agx_spill(b->shader, 20u, false);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_validate(b->shader, "hoist_vec4_partial_spill");

         /* Verify split moved right after ld (not preceded by a vec4 spill of
          * vec), no 4-channel memory spill was emitted, and hot channels
          * stayed in registers while cold ch[3] spilled cleanly. */
         EXPECT_EQ(ld->link.next, &split->link);
         unsigned vec4_mem_copies = 0;
         unsigned scalar_mem_stores = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_MOV) {
               if ((I->dest[0].memory && agx_channels(I->dest[0]) == 4) ||
                   (I->src[0].memory && agx_channels(I->src[0]) == 4))
                  vec4_mem_copies++;
               if (I->dest[0].memory && agx_channels(I->dest[0]) == 1)
                  scalar_mem_stores++;
            }
         }
         EXPECT_EQ(vec4_mem_copies, 0u);
         EXPECT_GT(scalar_mem_stores, 0u);

         ralloc_free(mem);
      }
   }
}

TEST(Agx3SpillSplitOccupancy, HoistVectorSplitsSafetyInvariants)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->compute_split_remat = true;

   /* Preloads must sit at block entry. */
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));

   /* 1) Uniform-base constant-offset device_load must remain unhoisted so
    * whole-vector uniform-base load remat stays intact. */
   agx_index uvec = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *uld =
      agx_device_load_to(b, uvec, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0x7, 0, false);

   /* 2) Multi-use vector must never hoist its split. */
   agx_index mvec = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *mld = agx_device_load_to(b, mvec, base, agx_immediate(0),
                                       AGX_FORMAT_I32, 0x7, 0, false);
   agx_instr *mid = agx_split(b, 3, mvec);
   mid->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   mid->dest[1] = mid->dest[2] = agx_null();
   agx_unit_test(b, mid->dest[0]);

   agx_instr *usplit = agx_split(b, 3, uvec);
   for (unsigned c = 0; c < 3; ++c) {
      usplit->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, usplit->dest[c]);
   }
   agx_instr *msplit = agx_split(b, 3, mvec);
   for (unsigned c = 0; c < 3; ++c) {
      msplit->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, msplit->dest[c]);
   }
   agx_stop(b);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 64u, true);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_validate(b->shader, "hoist_safety");

   EXPECT_NE(uld->link.next, &usplit->link);
   EXPECT_NE(mld->link.next, &msplit->link);
   EXPECT_EQ(mld->link.next, &mid->link);

   ralloc_free(mem);
}

TEST(Agx3SpillSplitOccupancy, UniformWordSplit16BitRematOnAgx3)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      SCOPED_TRACE(::testing::Message() << "chip=" << chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      /* Lowered 16-bit uniform pattern: 32-bit uniform mov at an even
       * uniform slot followed by a 2-way 16-bit split. Even half (dest[0])
       * must rematerialize directly without spilling to scratch. */
      std::vector<agx_index> evens;
      for (unsigned i = 0; i < 16; ++i) {
         agx_index word = agx_mov(b, agx_uniform(400 - 2 * i, AGX_SIZE_32));
         agx_instr *sp = agx_split(b, 2, word);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_16);
         sp->dest[1] = agx_null();
         evens.push_back(sp->dest[0]);
      }
      for (agx_index v : evens)
         agx_unit_test(b, v);
      agx_stop(b);

      agx_compute_liveness(b->shader);
      agx_test_spill(b->shader, 12u);

      unsigned mem_ops = 0;
      unsigned remat_u16 = 0;
      agx_foreach_instr_global(b->shader, I) {
         agx_foreach_src(I, s)
            mem_ops += I->src[s].memory;
         agx_foreach_dest(I, d)
            mem_ops += I->dest[d].memory;
         if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM &&
             I->dest[0].size == AGX_SIZE_16)
            remat_u16++;
      }
      EXPECT_EQ(mem_ops, 0u);
      EXPECT_GT(remat_u16, 0u);

      ralloc_free(mem);
   }
}

TEST(Agx3SpillSplitOccupancy, Agx3RegisterCliffBandCoversAgx3cAbove192)
{
   /* AGX3B stays capped at AGX3B_NUM_REGS (192). */
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3B, 104));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3B, 185));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3B, 192));
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3B, 193));

   /* AGX3C covers the full 252-half register file including 193..252 above the
    * 192-half occupancy cliff. */
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 0));
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 104));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 185));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 192));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 193));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 208));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 209));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 232));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 233));
   EXPECT_TRUE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 252));
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX3C, 253));

   /* AGX2 is outside the AGX3 cliff bands. */
   EXPECT_FALSE(agx3_in_register_cliff_band(AGX_ISA_ENCODING_AGX2, 192));

   agx_shader_info info = {};
   info.nr_gprs = 200;
   EXPECT_FALSE(agx3_should_try_cliff_rescue(AGX_ISA_ENCODING_AGX3B, &info));
   EXPECT_TRUE(agx3_should_try_cliff_rescue(AGX_ISA_ENCODING_AGX3C, &info));

   info.stats.spills = 1;
   EXPECT_FALSE(agx3_should_try_cliff_rescue(AGX_ISA_ENCODING_AGX3C, &info));
}

static void
compile_high_pressure_vec3_fragment(agx_chip chip, unsigned num_loads,
                                    agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3 high-pressure vec3 fragment");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   nir_def *row = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, 16)));

   std::vector<nir_def *> vals;
   vals.reserve(num_loads);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row, (uint64_t)i * 12);
      nir_def *v = nir_load_global(&b, 3, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 4, 0);
      vals.push_back(v);
   }

   /* Cross-combine every loaded vec3 so all vectors overlap in flight. */
   nir_def *acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *p = vals[i];
      nir_def *q = vals[(i + num_loads / 2) % num_loads];
      acc = nir_ffma(&b, p, q, acc);
   }
   for (unsigned i = 0; i < num_loads; ++i)
      acc = nir_fadd(&b, acc, vals[num_loads - 1 - i]);

   nir_def *res =
      nir_vec4(&b, nir_channel(&b, acc, 0), nir_channel(&b, acc, 1),
               nir_channel(&b, acc, 2), nir_imm_float(&b, 1.0f));
   nir_intrinsic_instr *st = nir_store_global(
      &b, res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(st, 16, 0);

   agx_nir_lower_texture(b.shader);
   if (chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(b.shader);
   else
      agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

static void
compile_spilling_vec4_hot_rgb_cold_a_fragment(agx_chip chip,
                                              unsigned num_vecs,
                                              agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3 spilling vec4 hot-rgb cold-a fragment");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   nir_def *row = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, 16)));

   std::vector<nir_def *> vecs;
   vecs.reserve(num_vecs);
   for (unsigned i = 0; i < num_vecs; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row, (uint64_t)i * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      vecs.push_back(v);
   }

   /* Consume hot .rgb channels immediately across overlapping pairs, while
    * keeping cold .a channels live across a heavy intervening compute chain. */
   nir_def *rgb = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < num_vecs; ++i) {
      nir_def *p = nir_trim_vector(&b, vecs[i], 3);
      nir_def *q = nir_trim_vector(&b, vecs[(i + num_vecs / 2) % num_vecs], 3);
      rgb = nir_ffma(&b, p, q, rgb);
   }

   /* Second live wave of vec4 loads creating high GPR pressure before cold .a
    * channels are reduced at the tail. */
   std::vector<nir_def *> mid;
   mid.reserve(num_vecs);
   for (unsigned i = 0; i < num_vecs; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row, (uint64_t)(num_vecs + i) * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      mid.push_back(v);
   }
   for (unsigned i = 0; i < num_vecs; ++i) {
      nir_def *p = nir_trim_vector(&b, mid[i], 3);
      nir_def *q = nir_trim_vector(&b, mid[(i + num_vecs / 2) % num_vecs], 3);
      rgb = nir_ffma(&b, p, q, rgb);
   }

   nir_def *alpha = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < num_vecs; ++i)
      alpha = nir_ffma(&b, nir_channel(&b, vecs[i], 3),
                       nir_channel(&b, mid[i], 3), alpha);

   nir_def *res =
      nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
               nir_channel(&b, rgb, 2), alpha);
   nir_intrinsic_instr *st = nir_store_global(
      &b, res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(st, 16, 0);

   agx_nir_lower_texture(b.shader);
   if (chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(b.shader);
   else
      agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

static nir_def *
emit_tex2d(nir_builder *b, nir_def *coord, unsigned tex_idx, unsigned num_comps)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return num_comps == 4 ? &tex->def : nir_trim_vector(b, &tex->def, num_comps);
}

static void
compile_multi_tex_fragment(agx_chip chip, unsigned num_taps, unsigned comps,
                           agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3 multi-texture PBR fragment");

   nir_def *out = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv0 = nir_trim_vector(&b, fc, 2);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));

   std::vector<nir_def *> taps;
   taps.reserve(num_taps);
   for (unsigned i = 0; i < num_taps; ++i) {
      nir_def *uv = nir_fadd(&b, uv0,
                             nir_imm_vec2(&b, 0.01f * (float)i,
                                          0.02f * (float)(i & 7)));
      taps.push_back(emit_tex2d(&b, uv, i & 7, comps));
   }

   /* Cross-combine rgb hot, defer alpha (when comps == 4) across a second
    * texture wave so spilling shaders show hot/cold channel divergence. */
   nir_def *rgb = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < num_taps; ++i) {
      nir_def *p = nir_trim_vector(&b, taps[i], 3);
      nir_def *q = nir_trim_vector(&b, taps[(i + num_taps / 2) % num_taps], 3);
      rgb = nir_ffma(&b, p, q, rgb);
   }

   nir_def *alpha = nir_imm_float(&b, 1.0f);
   if (comps == 4) {
      std::vector<nir_def *> wave2;
      wave2.reserve(num_taps);
      for (unsigned i = 0; i < num_taps; ++i) {
         nir_def *uv = nir_fadd(&b, uv0,
                                nir_imm_vec2(&b, 0.03f * (float)i,
                                             0.04f * (float)(i & 7)));
         wave2.push_back(emit_tex2d(&b, uv, (i + 3) & 7, 4));
      }
      for (unsigned i = 0; i < num_taps; ++i) {
         nir_def *p = nir_trim_vector(&b, wave2[i], 3);
         nir_def *q =
            nir_trim_vector(&b, wave2[(i + num_taps / 2) % num_taps], 3);
         rgb = nir_ffma(&b, p, q, rgb);
      }
      for (unsigned i = 0; i < num_taps; ++i)
         alpha = nir_ffma(&b, nir_channel(&b, taps[i], 3),
                          nir_channel(&b, wave2[i], 3), alpha);
   } else {
      for (unsigned i = 0; i < num_taps; ++i)
         rgb = nir_fadd(&b, rgb, taps[num_taps - 1 - i]);
   }

   nir_def *res =
      nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
               nir_channel(&b, rgb, 2), alpha);
   nir_intrinsic_instr *st = nir_store_global(
      &b, res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(st, 16, 0);

   agx_nir_lower_texture(b.shader);
   if (chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(b.shader);
   else
      agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(Agx3SpillSplitOccupancy, EndToEndMultiTextureFragment)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (unsigned comps : {3u, 4u}) {
         for (unsigned n : {16u, 22u, 28u, 34u}) {
            SCOPED_TRACE(::testing::Message()
                         << "chip=" << chip << " comps=" << comps
                         << " n=" << n);
            agx_shader_info info = {};
            compile_multi_tex_fragment(chip, n, comps, &info);
            EXPECT_GT(info.stats.instrs, 0u);
            EXPECT_GT(info.stats.native, 0u);
            EXPECT_GT(info.nr_gprs, 0u);
            if (chip == AGX_CHIP_G17P && comps == 3 && n == 16) {
               EXPECT_LE(info.nr_gprs, 104u);
               EXPECT_GE(
                  agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                  1024u);
               EXPECT_EQ(info.stats.spills, 0u);
               EXPECT_EQ(info.scratch_size, 0u);
            }
            if (chip == AGX_CHIP_G17S && comps == 4 && n == 34) {
               EXPECT_LE(info.scratch_size, 68u);
            }
         }
      }
   }
}

TEST(Agx3SpillSplitOccupancy, EndToEndHighPressureVec3FragmentPacksCleanly)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (unsigned n : {20u, 28u, 36u}) {
         SCOPED_TRACE(::testing::Message() << "chip=" << chip << " n=" << n);
         agx_shader_info info = {};
         compile_high_pressure_vec3_fragment(chip, n, &info);
         EXPECT_GT(info.stats.instrs, 0u);
         EXPECT_GT(info.stats.native, 0u);
         EXPECT_GT(info.nr_gprs, 0u);
         if (chip == AGX_CHIP_G17P && n == 36) {
            EXPECT_LE(info.stats.spills, 24u);
            EXPECT_LE(info.scratch_size, 64u);
         }
      }
   }
}

TEST(Agx3SpillSplitOccupancy, EndToEndSpillingVec4HotRgbColdAFragment)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (unsigned n : {20u, 28u, 36u}) {
         SCOPED_TRACE(::testing::Message() << "chip=" << chip << " n=" << n);
         agx_shader_info info = {};
         compile_spilling_vec4_hot_rgb_cold_a_fragment(chip, n, &info);
         EXPECT_GT(info.stats.instrs, 0u);
         EXPECT_GT(info.stats.native, 0u);
         EXPECT_GT(info.nr_gprs, 0u);
         if (chip == AGX_CHIP_G17P && n == 28) {
            EXPECT_LE(info.stats.spills, 25u);
            EXPECT_LE(info.scratch_size, 84u);
         }
         if (chip == AGX_CHIP_G17S && n == 36) {
            EXPECT_LE(info.stats.spills, 29u);
            EXPECT_LE(info.scratch_size, 100u);
         }
      }
   }
}

TEST(Agx3SpillSplitOccupancy, Agx3cLoopEvictsLiveThroughBeforeInLoopRepeat)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      SCOPED_TRACE(::testing::Message() << "stage=" << stage);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *hdr = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      hdr->loop_header = true;
      agx_block_add_successor(entry, hdr);
      agx_block_add_successor(hdr, hdr);
      agx_block_add_successor(hdr, exit_blk);

      b->cursor = agx_after_block(entry);
      /* post is live-through the loop and only consumed after loop exit. */
      agx_index post = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));
      /* s and repeatable rep = fmul(s, u20) are used inside the loop. */
      agx_index s = agx_dfdx(b, agx_uniform(2, AGX_SIZE_32));
      agx_index rep = agx_fmul(b, s, agx_uniform(40, AGX_SIZE_32));
      agx_index keep[5];
      for (unsigned i = 0; i < 5; ++i)
         keep[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));

      /* Inside hdr: post(2) + s(2) + rep(2) + keep[0..4](10) + spike(2) =
       * 18h > 16h. On AGX3, live-through post (dist >= LOOP_EXIT_PENALTY)
       * must be evicted ahead of in-loop repeatable rep so the loop body
       * emits zero repeated fmul instructions and zero in-loop fills. */
      b->cursor = agx_after_block(hdr);
      agx_index spike = agx_dfdx(b, agx_uniform(20, AGX_SIZE_32));
      agx_unit_test(b, spike);
      agx_unit_test(b, s);
      for (unsigned i = 0; i < 5; ++i)
         agx_unit_test(b, keep[i]);
      agx_unit_test(b, rep);

      b->cursor = agx_after_block(exit_blk);
      agx_unit_test(b, post);
      agx_stop(b);

      agx_compute_liveness(b->shader);
      agx_test_spill(b->shader, 16);
      ASSERT_FALSE(b->shader->ra_failed);
      agx_validate(b->shader, "agx3c_loop_exit_priority");

      unsigned loop_fmuls = 0, loop_fills = 0;
      agx_foreach_instr_in_block(hdr, I) {
         if (I->op == AGX_OPCODE_FMUL)
            loop_fmuls++;
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            loop_fills++;
      }
      EXPECT_EQ(loop_fmuls, 0u);
      EXPECT_EQ(loop_fills, 0u);

      ralloc_free(mem);
   }
}

TEST(Agx3SpillSplitOccupancy, Agx3cFragmentLoopPromotesFarCleanEviction)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      SCOPED_TRACE(::testing::Message() << "stage=" << stage);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *loop = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit_blk);

      b->cursor = agx_after_block(loop);
      agx_index v = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));
      agx_index a[8];
      for (unsigned i = 0; i < 8; ++i)
         a[i] = agx_dfdx(b, agx_uniform(2 + 2 * i, AGX_SIZE_32));
      for (unsigned i = 0; i < 8; ++i)
         agx_unit_test(b, a[i]);
      agx_unit_test(b, v);

      agx_index s = agx_dfdx(b, agx_uniform(34, AGX_SIZE_32));
      agx_index t = agx_fmul(b, s, agx_uniform(40, AGX_SIZE_32));
      agx_index p[6];
      for (unsigned i = 0; i < 6; ++i)
         p[i] = agx_dfdx(b, agx_uniform(20 + 2 * i, AGX_SIZE_32));
      agx_unit_test(b, s);
      for (unsigned i = 0; i < 6; ++i)
         agx_unit_test(b, p[i]);

      agx_unit_test(b, t);
      agx_unit_test(b, s);
      agx_index pad_val = agx_dfdx(b, agx_uniform(80, AGX_SIZE_32));
      for (unsigned i = 0; i < 120; ++i)
         agx_unit_test(b, pad_val);
      agx_unit_test(b, v);

      b->cursor = agx_after_block(exit_blk);
      agx_stop(b);

      agx_compute_liveness(b->shader);
      agx_test_spill(b->shader, 16);
      ASSERT_FALSE(b->shader->ra_failed);

      unsigned stores = 0, fills = 0;
      bool seen_t = false;
      unsigned leaves_after_t = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
            stores++;
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            fills++;
         if (I->op == AGX_OPCODE_FMUL)
            seen_t = true;
         else if (seen_t && I->op == AGX_OPCODE_DFDX)
            leaves_after_t++;
      }

      if (stage == MESA_SHADER_FRAGMENT) {
         EXPECT_EQ(stores, 1u);
         EXPECT_EQ(fills, 2u);
         EXPECT_GE(leaves_after_t, 6u);
      } else {
         EXPECT_EQ(fills, 1u);
         EXPECT_LT(leaves_after_t, 6u);
      }

      ralloc_free(mem);
   }
}

TEST(Agx3SpillSplitOccupancy, Agx3cGraphicsSplitTrialRunsExtractPairRemat)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      for (bool split_remat : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "stage=" << stage << " split_remat=" << split_remat);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
         b->shader->key = &key;
         b->shader->stage = stage;
         b->shader->compute_split_remat = split_remat;
         agx_shader_info info = {};
         b->shader->out = &info;

         agx_block *b0 = agx_start_block(b->shader);
         agx_block *b1 = agx_test_block(b->shader);
         agx_block_add_successor(b0, b1);

         agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
         agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
         agx_index packed = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
         agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
         agx_index hi = agx_temp(b->shader, AGX_SIZE_32);
         agx_bfeil_to(&bld, lo, agx_immediate(0), packed, agx_immediate(0), 0);
         agx_bfeil_to(&bld, hi, agx_immediate(0), packed, agx_immediate(8), 0);
         agx_index c0 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col0 = agx_collect_to(&bld, c0, 2);
         col0->src[0] = lo;
         col0->src[1] = hi;
         agx_device_store(&bld, c0, base, agx_immediate(0), AGX_FORMAT_I32, 0x3,
                          0, false);

         bld = agx_init_builder(b->shader, agx_after_block(b1));
         agx_index c1 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col1 = agx_collect_to(&bld, c1, 2);
         col1->src[0] = lo;
         col1->src[1] = hi;
         agx_device_store(&bld, c1, base, agx_immediate(16), AGX_FORMAT_I32,
                          0x3, 0, false);
         agx_stop(&bld);

         agx_compute_liveness(b->shader);
         EXPECT_EQ(agx_remat_high_pressure_chains(b->shader), split_remat);
         unsigned bfeils_in_b1 = 0;
         agx_foreach_instr_in_block(b1, I) {
            if (I->op == AGX_OPCODE_BFEIL)
               bfeils_in_b1++;
         }
         EXPECT_EQ(bfeils_in_b1, split_remat ? 2u : 0u);
         ralloc_free(mem);
      }
   }
}

TEST(Agx3SpillSplitOccupancy, FragmentAndVertexJoinRepeatedPackedHalves)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (mesa_shader_stage stage :
           {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " stage=" << stage);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.has_scratch = true;
         b->shader->key = &key;
         b->shader->stage = stage;

         agx_index base = agx_uniform(0, AGX_SIZE_64);
         agx_index word = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *orig_load = agx_device_load_to(
            b, word, base, agx_immediate(0), AGX_FORMAT_I32, 1, 0, false);
         orig_load->memory_can_reorder = true;

         agx_instr *sp = agx_split(b, 2, word);
         agx_index lo = agx_temp(b->shader, AGX_SIZE_16);
         agx_index hi = agx_temp(b->shader, AGX_SIZE_16);
         sp->dest[0] = lo;
         sp->dest[1] = hi;

         agx_index live[12];
         for (unsigned i = 0; i < 12; ++i)
            live[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
         for (unsigned i = 0; i < 12; ++i)
            agx_unit_test(b, live[i]);

         agx_unit_test(b, lo);
         agx_unit_test(b, hi);
         agx_stop(b);

         agx_compute_liveness(b->shader);
         agx_test_spill(b->shader, 28);
         ASSERT_FALSE(b->shader->ra_failed);

         unsigned loads = 0, stores = 0, fills = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_DEVICE_LOAD)
               loads++;
            if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
               stores++;
            if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
               fills++;
         }
         EXPECT_EQ(stores, 0u);
         EXPECT_EQ(fills, 0u);
         EXPECT_EQ(loads, 1u);
         ralloc_free(mem);
      }
   }
}

static void
compile_spilling_loop_fragment(agx_chip chip, unsigned num_post,
                               unsigned num_loop_loads,
                               agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3 spilling lighting loop fragment");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *trip = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   nir_def *row = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, 16)));

   /* Pre-loop live-through post-FX values (consumed only after loop exit). */
   std::vector<nir_def *> post;
   post.reserve(num_post);
   for (unsigned i = 0; i < num_post; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row, (uint64_t)i * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      post.push_back(v);
   }

   /* Pre-loop base material vector used inside every loop iteration. */
   nir_def *mat = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, row, 1024));
   nir_intrinsic_set_align(nir_def_as_intrinsic(mat), 16, 0);

   nir_variable *var_i =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *var_acc =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_store_var(&b, var_i, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, var_acc, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, var_i);
      nir_push_if(&b, nir_uge(&b, i, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, var_acc);
      nir_def *lbase =
         nir_iadd(&b, row, nir_u2u64(&b, nir_imul_imm(&b, i, 256)));
      std::vector<nir_def *> lights;
      lights.reserve(num_loop_loads);
      for (unsigned k = 0; k < num_loop_loads; ++k) {
         nir_def *v = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, lbase, 2048 + (uint64_t)k * 16));
         nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
         lights.push_back(v);
      }
      nir_def *scaled = nir_fmul_imm(&b, mat, 1.375f);
      for (unsigned k = 0; k < num_loop_loads; ++k) {
         nir_def *other = lights[(k + num_loop_loads / 2) % num_loop_loads];
         acc = nir_ffma(&b, nir_fmul(&b, lights[k], scaled), other, acc);
      }
      nir_store_var(&b, var_acc, acc, 0xf);
      nir_store_var(&b, var_i, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, var_acc);
   for (unsigned i = 0; i < num_post; ++i)
      res = nir_ffma(&b, post[i], nir_imm_float(&b, 0.25f), res);

   nir_intrinsic_instr *st = nir_store_global(
      &b, res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(st, 16, 0);

   agx_nir_lower_texture(b.shader);
   if (chip == AGX_CHIP_G17P)
      agx_preprocess_nir_g17p(b.shader);
   else
      agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 12;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(Agx3SpillSplitOccupancy, EndToEndSpillingLoopFragment)
{
   for (agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (unsigned npost : {16u, 24u}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " npost=" << npost);
         agx_shader_info info = {};
         compile_spilling_loop_fragment(chip, npost, 14, &info);
         EXPECT_GT(info.stats.instrs, 0u);
         EXPECT_GT(info.stats.native, 0u);
         EXPECT_GT(info.nr_gprs, 0u);
      }
   }
}
