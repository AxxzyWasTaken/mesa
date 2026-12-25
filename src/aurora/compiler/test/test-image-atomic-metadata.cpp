/* SPDX-License-Identifier: MIT */
#include <map>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "aurora/lib/agx_abi.h"
}

TEST(ImageAtomicMetadata, AddressLoadsFollowDescriptorABI)
{
   for (unsigned generation : {9u, 10u, 10u | AGX_NIR_TEXTURE_IMAGE_SIDEBAND}) {
      for (bool metadata : {false, true}) {
         /* The sideband flag is a variant of the plain lowering only. */
         if (metadata && (generation & AGX_NIR_TEXTURE_IMAGE_SIDEBAND))
            continue;
         SCOPED_TRACE(generation);
         SCOPED_TRACE(metadata);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "image atomic metadata");
         nir_def *coord = nir_pad_vector(
            &b, nir_load_global_invocation_id(&b, 32), 4);
         nir_bindless_image_atomic(
            &b, 32, nir_imm_int(&b, 1), coord, nir_imm_int(&b, 0),
            nir_imm_int(&b, 1), .image_dim = GLSL_SAMPLER_DIM_2D,
            .image_array = true, .format = PIPE_FORMAT_R32_UINT,
            .atomic_op = nir_atomic_op_iadd);

         if (metadata)
            agx_nir_lower_texture_with_buffer_metadata(b.shader, generation,
                                                       false, 0, false);
         else
            agx_nir_lower_texture_for_generation(b.shader, generation);

         /* Give the descriptor a known base so we can check the actual memory
          * reads produced by the address helper, including its high word.
          */
         const uint64_t base = 0x100000;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
                  b.cursor = nir_before_instr(instr);
                  nir_def_rewrite_uses(&intr->def, nir_imm_int64(&b, base));
               }
            }
         }
         while (nir_opt_constant_folding(b.shader)) {}

         std::map<uint64_t, unsigned> loads;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                   nir_src_is_const(intr->src[0]))
                  loads[nir_src_as_uint(intr->src[0])] =
                     intr->def.bit_size * intr->def.num_components;
            }
         }
         /* A caller that declares the storage sideband (hk on G18G) reads
          * the word after the texture/PBE pair, as the metadata ABI does. */
         const unsigned offset = generation == 10 && !metadata
            ? AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET : AGX_G17P_IMAGE_ATOMIC_SW_FROM_PBE;
         EXPECT_EQ(loads.count(base + offset), 1u);
         EXPECT_EQ(loads[base + offset], 64u);
         const unsigned other = offset == 24 ? 40 : 24;
         EXPECT_EQ(loads.count(base + other), 0u);
         nir_validate_shader(b.shader, "image atomic descriptor addressing");
         ralloc_free(b.shader);
      }
   }
}

/* The sideband flag only moves non-buffer image atomics: a texel-buffer
 * atomic under it still takes the plain Gen10 form, which reads the word
 * from the PBE's last eight bytes. */
TEST(ImageAtomicMetadata, SidebandLeavesBufferAtomics)
{
   for (unsigned generation : {10u, 10u | AGX_NIR_TEXTURE_IMAGE_SIDEBAND}) {
      SCOPED_TRACE(generation);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "buffer atomic metadata");
      nir_def *coord = nir_pad_vector(
         &b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 4);
      nir_bindless_image_atomic(
         &b, 32, nir_imm_int(&b, 1), coord, nir_imm_int(&b, 0),
         nir_imm_int(&b, 1), .image_dim = GLSL_SAMPLER_DIM_BUF,
         .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_iadd);

      agx_nir_lower_texture_for_generation(b.shader, generation);

      const uint64_t base = 0x100000;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
               b.cursor = nir_before_instr(instr);
               nir_def_rewrite_uses(&intr->def, nir_imm_int64(&b, base));
            }
         }
      }
      while (nir_opt_constant_folding(b.shader)) {}

      std::map<uint64_t, unsigned> loads;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                nir_src_is_const(intr->src[0]))
               loads[nir_src_as_uint(intr->src[0])] =
                  intr->def.bit_size * intr->def.num_components;
         }
      }
      EXPECT_EQ(loads.count(base + AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET), 1u);
      EXPECT_EQ(loads[base + AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET], 64u);
      EXPECT_EQ(loads.count(base + AGX_G17P_IMAGE_ATOMIC_SW_FROM_PBE), 0u);
      nir_validate_shader(b.shader, "buffer atomic descriptor addressing");
      ralloc_free(b.shader);
   }
}

static unsigned
count_global_atomics_for_pbe(unsigned generation, enum glsl_sampler_dim dim,
                             enum pipe_format format, unsigned bit_size,
                             bool swap, uint32_t pbe_w0, uint32_t pbe_w3)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "pbe atomic blocksize guard");
   nir_def *coord =
      nir_pad_vector(&b, nir_load_global_invocation_id(&b, 32), 4);
   nir_def *res = swap
      ? nir_bindless_image_atomic_swap(
           &b, bit_size, nir_imm_int(&b, 1), coord, nir_imm_int(&b, 0),
           nir_imm_intN_t(&b, 0, bit_size), nir_imm_intN_t(&b, 1, bit_size),
           .image_dim = dim, .image_array = false, .format = format,
           .atomic_op = nir_atomic_op_cmpxchg)
      : nir_bindless_image_atomic(
           &b, bit_size, nir_imm_int(&b, 1), coord, nir_imm_int(&b, 0),
           nir_imm_intN_t(&b, 1, bit_size), .image_dim = dim,
           .image_array = false, .format = format,
           .atomic_op = nir_atomic_op_ior);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x200000), .align_mul = 4);

   agx_nir_lower_texture_with_buffer_metadata(b.shader, generation, false, 0,
                                              false);

   const uint64_t base = 0x100000;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
            b.cursor = nir_before_instr(instr);
            nir_def_rewrite_uses(&intr->def, nir_imm_int64(&b, base));
         }
      }
   }
   while (nir_opt_constant_folding(b.shader)) {}

   /* Substitute the PBE's word 0 (layout/channels) and word 3 (extended) so
    * constant folding + dead-CF can evaluate the guard statically. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global_constant ||
             !nir_src_is_const(intr->src[0]) || intr->def.bit_size != 32 ||
             intr->def.num_components != 1)
            continue;
         const uint64_t addr = nir_src_as_uint(intr->src[0]);
         if (addr == base) {
            b.cursor = nir_before_instr(instr);
            nir_def_rewrite_uses(&intr->def, nir_imm_int(&b, pbe_w0));
         } else if (addr == base + 12) {
            b.cursor = nir_before_instr(instr);
            nir_def_rewrite_uses(&intr->def, nir_imm_int(&b, pbe_w3));
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   const nir_intrinsic_op expected_op =
      swap ? nir_intrinsic_global_atomic_swap : nir_intrinsic_global_atomic;
   unsigned atomics = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == expected_op)
            atomics++;
      }
   }
   nir_validate_shader(b.shader, "pbe atomic blocksize guard");
   ralloc_free(b.shader);
   return atomics;
}

TEST(ImageAtomicMetadata, GuardsMismatchedPbeBlocksize)
{
   const uint32_t linear = 1u << 4; /* AGX_LAYOUT_LINEAR */
   const uint32_t tiled = 2u << 4; /* AGX_LAYOUT_GPU */
   const uint32_t interchange = 3u << 4; /* AGX_LAYOUT_INTERCHANGE */
   const uint32_t ch_r8 = 0x00u << 6;
   const uint32_t ch_r16 = 0x09u << 6;
   const uint32_t ch_r32 = 0x21u << 6;
   const uint32_t ch_rgba8 = 0x28u << 6;
   const uint32_t ch_r32g32 = 0x31u << 6;
   const uint32_t extended = 1u << 31;

   for (unsigned generation : {9u, 10u}) {
      SCOPED_TRACE(generation);
      /* 32-bit atomic: only 4-byte-per-texel uncompressed non-extended PBEs
       * may run; R8/R16/zeroed/R32G32/extended/interchange are dropped. */
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_r32, 0),
                1u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_rgba8, 0),
                1u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_r8, 0),
                0u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_r16, 0),
                0u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             0, 0),
                0u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_r32g32, 0),
                0u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             tiled | ch_r32, extended),
                0u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R32_UINT, 32, false,
                                             interchange | ch_r32, 0),
                0u);

      /* 64-bit atomic: accepts 8-byte-per-texel PBE, rejects 4-byte R32. */
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R64_UINT, 64, false,
                                             tiled | ch_r32g32, 0),
                1u);
      EXPECT_EQ(count_global_atomics_for_pbe(generation, GLSL_SAMPLER_DIM_2D,
                                             PIPE_FORMAT_R64_UINT, 64, false,
                                             tiled | ch_r32, 0),
                0u);

      /* Storage texel buffer (GLSL_SAMPLER_DIM_BUF) atomics (#2664):
       * linear PBE carries the view's texel size; reject narrower, wider,
       * zeroed, extended, or interchange views on both atomic and swap. */
      for (bool swap : {false, true}) {
         SCOPED_TRACE(swap);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_r32, 0),
                   1u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_rgba8, 0),
                   1u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_r8, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_r16, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, 0, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_r32g32, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, linear | ch_r32, extended),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R32_UINT,
                      32, swap, interchange | ch_r32, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R64_UINT,
                      64, swap, linear | ch_r32g32, 0),
                   1u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R64_UINT,
                      64, swap, linear | ch_r8, 0),
                   0u);
         EXPECT_EQ(count_global_atomics_for_pbe(
                      generation, GLSL_SAMPLER_DIM_BUF, PIPE_FORMAT_R64_UINT,
                      64, swap, linear | ch_r32, 0),
                   0u);
      }
   }
}

TEST(ImageAtomicMetadata, ZeroDescriptorTextureQueriesReturnZero)
{
   for (unsigned generation : {9u, 10u}) {
      SCOPED_TRACE(generation);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zero desc txs");
      nir_def *size = nir_bindless_image_size(
         &b, 2, 32, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false);
      nir_store_global(&b, size, nir_imm_int64(&b, 0x200000), .align_mul = 4);

      agx_nir_lower_texture_with_buffer_metadata(b.shader, generation, false, 0,
                                                 false);

      const uint64_t base = 0x100000;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
               b.cursor = nir_before_instr(instr);
               nir_def_rewrite_uses(&intr->def, nir_imm_int64(&b, base));
            }
         }
      }
      while (nir_opt_constant_folding(b.shader)) {}

      /* Replace every descriptor read with zero (all-zero AGX3 null texel
       * buffer / uninitialized mutable slot). */
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               b.cursor = nir_before_instr(instr);
               nir_def_rewrite_uses(
                  &intr->def,
                  nir_imm_zero(&b, intr->def.num_components,
                               intr->def.bit_size));
            }
         }
      }

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dead_cf(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      bool found_store = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global) {
               found_store = true;
               ASSERT_TRUE(nir_src_is_const(intr->src[0]));
               EXPECT_EQ(nir_src_comp_as_uint(intr->src[0], 0), 0u);
               EXPECT_EQ(nir_src_comp_as_uint(intr->src[0], 1), 0u);
            }
         }
      }
      EXPECT_TRUE(found_store);
      nir_validate_shader(b.shader, "zero descriptor txs");
      ralloc_free(b.shader);
   }
}

TEST(ImageAtomicMetadata, ImageLoadStore64NonAtomicAndAtomic)
{
   for (unsigned generation : {0u, 9u, 10u}) {
      SCOPED_TRACE(generation);
      /* Non-atomic 64-bit image load/store lowers to 32-bit R32G32_UINT
       * image ops with pack_64_2x32_split / unpack_64_2x32. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "img64_plain");
         nir_def *handle = nir_imm_int(&b, 1);
         nir_def *coord = nir_imm_ivec4(&b, 3, 5, 0, 0);
         nir_def *sample = nir_undef(&b, 1, 32);
         nir_def *lod = nir_imm_int(&b, 0);
         nir_def *loaded = nir_bindless_image_load(
            &b, 4, 64, handle, coord, sample, lod,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R64_UINT,
            .dest_type = nir_type_uint64);
         nir_bindless_image_store(
            &b, handle, coord, sample, loaded, lod,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R64_UINT,
            .src_type = nir_type_uint64);

         if (generation)
            agx_nir_lower_texture_with_buffer_metadata(b.shader, generation,
                                                       false, 0, false);
         else
            agx_nir_lower_texture(b.shader);

         nir_validate_shader(b.shader, "img64_plain");

         unsigned load32 = 0, store32 = 0, load64 = 0, store64 = 0;
         unsigned pack64 = 0, unpack64 = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_bindless_image_load) {
                     if (intr->def.bit_size == 32) {
                        load32++;
                        EXPECT_EQ(nir_intrinsic_format(intr),
                                  PIPE_FORMAT_R32G32_UINT);
                     } else {
                        load64++;
                     }
                  } else if (intr->intrinsic ==
                             nir_intrinsic_bindless_image_store) {
                     if (nir_src_bit_size(intr->src[3]) == 32) {
                        store32++;
                        EXPECT_EQ(nir_src_num_components(intr->src[3]), 2u);
                        EXPECT_EQ(nir_intrinsic_format(intr),
                                  PIPE_FORMAT_R32G32_UINT);
                     } else {
                        store64++;
                     }
                  }
               } else if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_pack_64_2x32_split)
                     pack64++;
                  else if (alu->op == nir_op_unpack_64_2x32)
                     unpack64++;
               }
            }
         }
         EXPECT_EQ(load32, 1u);
         EXPECT_EQ(store32, 1u);
         EXPECT_EQ(load64, 0u);
         EXPECT_EQ(store64, 0u);
         EXPECT_EQ(pack64, 1u);
         EXPECT_EQ(unpack64, 1u);
         ralloc_free(b.shader);
      }

      /* 64-bit 4-component imageLoad (both formatted and formatless) must
       * derive comps[3] from u2u64(load32.w) rather than hardcoding 1, so
       * valid R32G32_UINT descriptors return 1 and null descriptors return 0. */
      for (enum pipe_format fmt : {PIPE_FORMAT_R64_UINT, PIPE_FORMAT_NONE}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "img64_alpha_from_load32");
         nir_def *handle = nir_imm_int(&b, 1);
         nir_def *coord = nir_imm_ivec4(&b, 3, 5, 0, 0);
         nir_def *sample = nir_undef(&b, 1, 32);
         nir_def *lod = nir_imm_int(&b, 0);
         nir_def *loaded = nir_bindless_image_load(
            &b, 4, 64, handle, coord, sample, lod,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = fmt,
            .dest_type = nir_type_uint64);
         nir_intrinsic_instr *out = nir_store_ssbo(
            &b, loaded, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .write_mask = 0xf, .align_mul = 8);

         if (generation)
            agx_nir_lower_texture_with_buffer_metadata(b.shader, generation,
                                                       false, 0, false);
         else
            agx_nir_lower_texture(b.shader);

         nir_validate_shader(b.shader, "img64_alpha_from_load32");

         /* Inspect the vec4 stored to SSBO: channel 3 must be u2u64 of
          * component 3 of the 32-bit load (not a constant 1). */
         nir_instr *vec_instr = nir_def_instr(out->src[0].ssa);
         ASSERT_EQ(vec_instr->type, nir_instr_type_alu);
         nir_alu_instr *vec = nir_instr_as_alu(vec_instr);
         ASSERT_EQ(vec->op, nir_op_vec4);
         EXPECT_FALSE(nir_src_is_const(vec->src[3].src));
         nir_instr *w_instr = nir_def_instr(vec->src[3].src.ssa);
         ASSERT_EQ(w_instr->type, nir_instr_type_alu);
         nir_alu_instr *w_conv = nir_instr_as_alu(w_instr);
         EXPECT_EQ(w_conv->op, nir_op_u2u64);
         nir_scalar w_src = nir_scalar_chase_movs(
            nir_get_scalar(w_conv->src[0].src.ssa, w_conv->src[0].swizzle[0]));
         EXPECT_EQ(w_src.comp, 3u);
         nir_instr *load32_instr = nir_def_instr(w_src.def);
         ASSERT_EQ(load32_instr->type, nir_instr_type_intrinsic);
         EXPECT_EQ(nir_instr_as_intrinsic(load32_instr)->intrinsic,
                   nir_intrinsic_bindless_image_load);
         EXPECT_EQ(w_src.def->bit_size, 32u);
         ralloc_free(b.shader);
      }

      /* ACCESS_ATOMIC 64-bit image load/store lowers to 64-bit ACCESS_ATOMIC
       * global load/store (and mem_to_tex fence), ready for
       * agx_nir_lower_global_atomic64(). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "img64_atomic_ls");
         nir_def *handle = nir_imm_int(&b, 1);
         nir_def *coord = nir_imm_ivec4(&b, 3, 5, 0, 0);
         nir_def *sample = nir_undef(&b, 1, 32);
         nir_def *lod = nir_imm_int(&b, 0);
         nir_def *loaded = nir_bindless_image_load(
            &b, 1, 64, handle, coord, sample, lod,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R64_UINT,
            .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
            .dest_type = nir_type_uint64);
         nir_bindless_image_store(
            &b, handle, coord, sample, loaded, lod,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R64_UINT,
            .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
            .src_type = nir_type_uint64);

         if (generation)
            agx_nir_lower_texture_with_buffer_metadata(b.shader, generation,
                                                       false, 0, false);
         else
            agx_nir_lower_texture(b.shader);

         nir_validate_shader(b.shader, "img64_atomic_ls");

         unsigned atomic_gload = 0, atomic_gstore = 0;
         unsigned remaining_img = 0, mem_to_tex = 0, pbe_to_tex = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_load_global:
                  if (intr->def.bit_size == 64 &&
                      (nir_intrinsic_access(intr) & ACCESS_ATOMIC))
                     atomic_gload++;
                  break;
               case nir_intrinsic_store_global:
                  if (nir_src_bit_size(intr->src[0]) == 64 &&
                      (nir_intrinsic_access(intr) & ACCESS_ATOMIC))
                     atomic_gstore++;
                  break;
               case nir_intrinsic_bindless_image_load:
               case nir_intrinsic_bindless_image_store:
                  remaining_img++;
                  break;
               case nir_intrinsic_fence_mem_to_tex_agx:
                  mem_to_tex++;
                  break;
               case nir_intrinsic_fence_pbe_to_tex_agx:
                  pbe_to_tex++;
                  break;
               default:
                  break;
               }
            }
         }
         EXPECT_EQ(atomic_gload, 1u);
         EXPECT_EQ(atomic_gstore, 1u);
         EXPECT_EQ(remaining_img, 0u);
         EXPECT_GE(mem_to_tex, 1u);
         EXPECT_EQ(pbe_to_tex, 0u);
         EXPECT_TRUE(b.shader->info.use_lowered_image_to_global);
         ralloc_free(b.shader);
      }
   }
}

TEST(EarlyTextureLowering, Widens16BitCoordsInAgx3EarlyPasses)
{
   /* 1. agx_nir_lower_agx3d_min_lod on 16-bit 2D and Cube implicit-LOD coords. */
   for (enum glsl_sampler_dim dim : {GLSL_SAMPLER_DIM_2D, GLSL_SAMPLER_DIM_CUBE}) {
      SCOPED_TRACE(dim);
      const unsigned comps = dim == GLSL_SAMPLER_DIM_CUBE ? 3u : 2u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3d_min_lod_fp16");
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in = nir_load_interpolated_input(&b, comps, 32, bary, nir_imm_int(&b, 0));
      nir_def *coord16 = nir_f2f16(&b, in);
      nir_def *min_lod16 = nir_imm_float16(&b, 1.0f);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_tex;
      tex->sampler_dim = dim;
      tex->coord_components = comps;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord16);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_min_lod, min_lod16);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_agx3d_min_lod(b.shader));
      nir_validate_shader(b.shader, "agx3d_min_lod_fp16");
      EXPECT_EQ(tex->op, nir_texop_txl);

      /* Implicit LOD uses 0.5 * log2(max(dx^2, dy^2)) with zero fsqrt ops. */
      unsigned fsqrt_count = 0, flog2_count = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               fsqrt_count += op == nir_op_fsqrt;
               flog2_count += op == nir_op_flog2;
            }
         }
      }
      EXPECT_EQ(fsqrt_count, 0u);
      EXPECT_EQ(flog2_count, 1u);
      ralloc_free(b.shader);
   }

   /* 2. agx_nir_lower_agx3d_texture_early txl runtime offset with 16-bit 2D array coord. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3d_txl_off_fp16");
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in = nir_load_interpolated_input(&b, 3, 32, bary, nir_imm_int(&b, 0));
      nir_def *coord16 = nir_f2f16(&b, in);
      nir_def *lod16 = nir_imm_float16(&b, 2.0f);
      nir_def *off = nir_load_preamble(&b, 2, 32, .base = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord16);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod16);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_agx3d_texture_early(b.shader, false, false));
      nir_validate_shader(b.shader, "agx3d_txl_off_fp16");
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_offset), -1);
      const int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      ASSERT_GE(cidx, 0);
      EXPECT_EQ(tex->src[cidx].src.ssa->bit_size, 32u);
      EXPECT_EQ(tex->src[cidx].src.ssa->num_components, 3u);
      ralloc_free(b.shader);
   }

   /* 3. agx_nir_lower_g17p_texture_early projected 3D runtime offset with 16-bit coord/projector. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "g17p_proj3d_off_fp16");
      nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in = nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0));
      nir_def *in16 = nir_f2f16(&b, in);
      nir_def *coord16 = nir_trim_vector(&b, in16, 3);
      nir_def *proj16 = nir_channel(&b, in16, 3);
      nir_def *off = nir_load_preamble(&b, 3, 32, .base = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord16);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_projector, proj16);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_g17p_texture_early(b.shader, false, false));
      nir_validate_shader(b.shader, "g17p_proj3d_off_fp16");
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_projector), -1);
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_offset), -1);
      const int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      ASSERT_GE(cidx, 0);
      EXPECT_EQ(tex->src[cidx].src.ssa->bit_size, 32u);
      ralloc_free(b.shader);
   }
}

TEST(EarlyTextureLowering, RewritesCoordAfterStealingPrecedingSources)
{
   /* 1. G17P projected 3D runtime offset when projector/offset precede coord
    *    and another source (bias) follows coord: stealing projector and offset
    *    shifts coord's slot left, so rewriting the stale index would overwrite
    *    bias (or write out of bounds). */
   for (unsigned order = 0; order < 2; ++order) {
      SCOPED_TRACE(order);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "g17p_proj3d_src_order");
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in =
         nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0));
      nir_def *coord = nir_trim_vector(&b, in, 3);
      nir_def *proj = nir_channel(&b, in, 3);
      nir_def *off = nir_load_preamble(&b, 3, 32, .base = 0);
      nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 6);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txb;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      if (order == 0) {
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_projector, proj);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);
      } else {
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_projector, proj);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_g17p_texture_early(b.shader, false, false));
      nir_validate_shader(b.shader, "g17p_proj3d_src_order");
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_projector), -1);
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_offset), -1);
      const int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      const int bidx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      ASSERT_GE(cidx, 0);
      ASSERT_GE(bidx, 0);
      EXPECT_NE(tex->src[cidx].src.ssa, coord);
      EXPECT_EQ(tex->src[cidx].src.ssa->num_components, 3u);
      EXPECT_EQ(tex->src[bidx].src.ssa, bias);
      EXPECT_EQ(tex->src[bidx].src.ssa->num_components, 1u);
      ralloc_free(b.shader);
   }

   /* 2. AGX3D txl runtime offset when offset precedes coord (with lod either
    *    after coord so the stale index overwrites lod, or before coord so the
    *    stale index lands out of bounds). */
   for (unsigned order = 0; order < 2; ++order) {
      SCOPED_TRACE(order);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3d_txl_src_order");
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *coord =
         nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
      nir_def *lod = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *off = nir_load_preamble(&b, 2, 32, .base = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      if (order == 0) {
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      } else {
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_agx3d_texture_early(b.shader, false, false));
      nir_validate_shader(b.shader, "agx3d_txl_src_order");
      EXPECT_EQ(nir_tex_instr_src_index(tex, nir_tex_src_offset), -1);
      const int cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      const int lidx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      ASSERT_GE(cidx, 0);
      ASSERT_GE(lidx, 0);
      EXPECT_NE(tex->src[cidx].src.ssa, coord);
      EXPECT_EQ(tex->src[cidx].src.ssa->num_components, 2u);
      EXPECT_EQ(tex->src[lidx].src.ssa, lod);
      EXPECT_EQ(tex->src[lidx].src.ssa->num_components, 1u);
      ralloc_free(b.shader);
   }

   /* 3. Contrasting unaffected inputs: constant-offset projected 3D (G17P)
    *    leaves the constant offset intact without emitting txs, and
    *    constant-offset txl (AGX3D) is a strict no-op. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "const_offset_proj3d");
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in =
         nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0));
      nir_def *coord3 = nir_trim_vector(&b, in, 3);
      nir_def *proj = nir_channel(&b, in, 3);

      nir_tex_instr *t3d = nir_tex_instr_create(b.shader, 3);
      t3d->op = nir_texop_tex;
      t3d->sampler_dim = GLSL_SAMPLER_DIM_3D;
      t3d->coord_components = 3;
      t3d->dest_type = nir_type_float32;
      t3d->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec3(&b, 1, -1, 0));
      t3d->src[1] = nir_tex_src_for_ssa(nir_tex_src_projector, proj);
      t3d->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord3);
      nir_def_init(&t3d->instr, &t3d->def, 4, 32);
      nir_builder_instr_insert(&b, &t3d->instr);
      nir_store_output(&b, &t3d->def, nir_imm_int(&b, 0));

      EXPECT_TRUE(agx_nir_lower_g17p_texture_early(b.shader, false, false));
      EXPECT_GE(nir_tex_instr_src_index(t3d, nir_tex_src_offset), 0);
      unsigned txs_count = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_tex &&
                   nir_instr_as_tex(instr)->op == nir_texop_txs)
                  ++txs_count;
            }
         }
      }
      EXPECT_EQ(txs_count, 0u);
      nir_validate_shader(b.shader, "const_offset_proj3d");
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "const_offset_txl_noop");
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *coord2 =
         nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0));
      nir_def *lod = nir_imm_float(&b, 1.0f);

      nir_tex_instr *txl = nir_tex_instr_create(b.shader, 3);
      txl->op = nir_texop_txl;
      txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txl->coord_components = 2;
      txl->dest_type = nir_type_float32;
      txl->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, 1, -1));
      txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord2);
      txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&txl->instr, &txl->def, 4, 32);
      nir_builder_instr_insert(&b, &txl->instr);
      nir_store_output(&b, &txl->def, nir_imm_int(&b, 0));

      EXPECT_FALSE(agx_nir_lower_agx3d_texture_early(b.shader, false, false));
      EXPECT_GE(nir_tex_instr_src_index(txl, nir_tex_src_offset), 0);
      nir_validate_shader(b.shader, "const_offset_txl_noop");
      ralloc_free(b.shader);
   }
}
