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
