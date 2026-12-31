/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify bit-exactness of the 3-stage packed SWAR Morton spread used by
 * libagx_twiddle_coordinates_gen9() and lower_m5_store_window(), and verify
 * Gen9/Gen10 bindless image atomic lowering emits 3-stage packed spreading
 * without 0x00ff00ff constants on AGX3B/AGX3C/AGX3D.
 */

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_compiler.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_chip.h"
#include "compiler/nir/nir_builder.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

static uint32_t
morton_ref(uint16_t x, uint16_t y)
{
   uint32_t out = 0;
   for (unsigned bit = 0; bit < 16; ++bit) {
      out |= ((uint32_t)((x >> bit) & 1u)) << (2u * bit);
      out |= ((uint32_t)((y >> bit) & 1u)) << (2u * bit + 1u);
   }
   return out;
}

static uint32_t
twiddle_ref(uint16_t cx, uint16_t cy, uint16_t tile_w, uint16_t tile_h,
            uint32_t aligned_w)
{
   const uint16_t mask_x = tile_w - 1;
   const uint16_t mask_y = tile_h - 1;
   const uint32_t off = morton_ref(cx & mask_x, cy & mask_y);
   const uint32_t tx = cx & (uint16_t)~mask_x;
   const uint32_t ty = cy & (uint16_t)~mask_y;
   return ty * aligned_w + tx * tile_h + off;
}

static uint32_t
twiddle_packed3(uint16_t cx, uint16_t cy, uint16_t tile_w, uint16_t tile_h,
                uint32_t aligned_w)
{
   const uint16_t mask_x = tile_w - 1;
   const uint16_t mask_y = tile_h - 1;
   const uint32_t tile_mask = ((uint32_t)mask_y << 16) | (uint32_t)mask_x;
   const uint32_t coord_xy = ((uint32_t)cy << 16) | (uint32_t)cx;
   uint32_t xy = coord_xy & tile_mask;
   xy = (xy | (xy << 4)) & 0x0f0f0f0fu;
   xy = (xy | (xy << 2)) & 0x33333333u;
   xy = (xy | (xy << 1)) & 0x55555555u;
   const uint32_t off = (uint16_t)(xy | (xy >> 15));
   const uint32_t masked_tile = coord_xy & ~tile_mask;
   const uint32_t tx = masked_tile & 0xffffu;
   const uint32_t ty = masked_tile >> 16;
   return ty * aligned_w + tx * tile_h + off;
}

static void
test_morton_exhaustive(void)
{
   static const uint16_t dims[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};
   static const uint16_t edge_coords[] = {
      0, 1, 2, 3, 7, 15, 31, 63, 64, 127, 128, 255, 256, 511, 1024, 4095, 8191,
      16383, 32768, 65534, 65535,
   };

   /* Exhaustive over all 8-bit in-tile offsets for every valid tile shape. */
   for (unsigned xi = 0; xi < 256; ++xi) {
      for (unsigned yi = 0; yi < 256; ++yi) {
         const uint32_t got = twiddle_packed3(xi, yi, 256, 256, 256);
         const uint32_t want = twiddle_ref(xi, yi, 256, 256, 256);
         CHECK(got == want);
      }
   }

   /* All tile dimension pairs (including non-square AGX tiles) and large
    * coordinates (up to 65535, covering 8192x8192 VSMs and max textures). */
   for (unsigned wi = 0; wi < ARRAY_SIZE(dims); ++wi) {
      for (unsigned hi = 0; hi < ARRAY_SIZE(dims); ++hi) {
         const uint16_t tw = dims[wi];
         const uint16_t th = dims[hi];
         const uint32_t aligned_w = 8192u;
         for (unsigned ci = 0; ci < ARRAY_SIZE(edge_coords); ++ci) {
            for (unsigned cj = 0; cj < ARRAY_SIZE(edge_coords); ++cj) {
               const uint16_t cx = edge_coords[ci];
               const uint16_t cy = edge_coords[cj];
               CHECK(twiddle_packed3(cx, cy, tw, th, aligned_w) ==
                     twiddle_ref(cx, cy, tw, th, aligned_w));
            }
         }
      }
   }
}

static bool
nir_has_const_u32(nir_shader *nir, uint32_t val)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size != 32)
               continue;
            for (unsigned c = 0; c < lc->def.num_components; ++c) {
               if (lc->value[c].u32 == val)
                  return true;
            }
         }
      }
   }
   return false;
}

static void
test_lowered_bindless_image_atomic(enum agx_chip chip, unsigned gen)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "morton_gen%u", gen);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *coord = nir_vec4(&b, nir_channel(&b, gid, 0),
                             nir_channel(&b, gid, 1),
                             nir_channel(&b, gid, 2), nir_imm_int(&b, 0));
   nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 64), .desc_set = 0);
   nir_def *val = nir_load_preamble(&b, 1, 32, .base = 20);
   nir_bindless_image_atomic(
      &b, 32, handle, coord, nir_imm_int(&b, 0), val,
      .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
      .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_umin,
      .access = ACCESS_COHERENT | ACCESS_INCLUDE_HELPERS);
   b.shader->info.writes_memory = true;
   b.shader->info.io_lowered = true;

   agx_nir_lower_texture_for_generation(b.shader, gen);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   /* Packed 3-stage SWAR uses 0x0f0f0f0f / 0x33333333 / 0x55555555 and must
    * not emit the removed 4th stage mask 0x00ff00ff. */
   CHECK(!nir_has_const_u32(b.shader, 0x00ff00ffu));
   CHECK(nir_has_const_u32(b.shader, 0x0f0f0f0fu));
   CHECK(nir_has_const_u32(b.shader, 0x33333333u));
   CHECK(nir_has_const_u32(b.shader, 0x55555555u));

   struct agx_shader_key key = {
      .no_preamble = true,
   };
   agx_device_key_set_target(&key.dev, chip);
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(part.info.main_size > 0);
   free(part.binary);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_morton_exhaustive();
   test_lowered_bindless_image_atomic(AGX_CHIP_G15S, 9);
   test_lowered_bindless_image_atomic(AGX_CHIP_G17P, 9);
   test_lowered_bindless_image_atomic(AGX_CHIP_G17G, 10);
   test_lowered_bindless_image_atomic(
      AGX_CHIP_G18G, 10 | AGX_NIR_TEXTURE_GENERATION_G18G);
   return 0;
}
