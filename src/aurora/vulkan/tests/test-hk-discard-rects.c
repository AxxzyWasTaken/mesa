/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The discard rectangle test in the fragment shader prolog: what it hides,
 * found by folding the prolog for one pixel, and that every generation
 * compiles it.
 */

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_linker.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"

#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define TABLE_VA UINT64_C(0x11000040)

/* (x0, y0, x1, y1), with x1 and y1 outside. The third one is empty. */
static const uint16_t rects[MESA_VK_MAX_DISCARD_RECTANGLES][4] = {
   {2, 3, 6, 7},   {5, 5, 9, 12},  {4, 4, 4, 9},   {11, 0, 14, 2},
   {0, 14, 16, 16}, {15, 7, 65535, 9}, {13, 13, 14, 14}, {8, 1, 9, 2},
};

struct pixel {
   unsigned x, y;
};

static bool
lower_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pixel *p = data;
   nir_def *value;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_pixel_coord:
      value = nir_vec2(b, nir_imm_intN_t(b, p->x, 16),
                       nir_imm_intN_t(b, p->y, 16));
      break;
   case nir_intrinsic_load_discard_rects_agx:
      value = nir_imm_int64(b, TABLE_VA);
      break;
   case nir_intrinsic_load_global_constant: {
      if (!nir_src_is_const(intr->src[0]))
         return false;
      const uint64_t offset = nir_src_as_uint(intr->src[0]) - TABLE_VA;
      assert(offset < sizeof(rects) && offset % sizeof(rects[0]) == 0);
      const uint16_t *r = rects[offset / sizeof(rects[0])];
      value = nir_vec4(b, nir_imm_intN_t(b, r[0], 16),
                       nir_imm_intN_t(b, r[1], 16),
                       nir_imm_intN_t(b, r[2], 16),
                       nir_imm_intN_t(b, r[3], 16));
      break;
   }
   default:
      return false;
   }

   nir_def_replace(&intr->def, value);
   return true;
}

static nir_builder
build_prolog(const struct agx_fs_prolog_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "discard_rects_prolog");
   b.shader->info.internal = true;
   agx_nir_fs_prolog(&b, key);
   assert(b.shader->info.fs.uses_discard);
   return b;
}

static bool
prolog_shows(unsigned count, bool inclusive, struct pixel p)
{
   nir_builder b = build_prolog(&(struct agx_fs_prolog_key){
      .api_sample_mask = 0xff,
      .discard_rects = count,
      .discard_rects_inclusive = inclusive,
      .run_zs_tests = true,
      .nr_samples = 1,
   });

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_shader_intrinsics_pass, lower_inputs,
               nir_metadata_control_flow, &p);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   unsigned live = 0xff, updates = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         assert(intr->intrinsic == nir_intrinsic_sample_mask_agx);
         live &= ~nir_src_as_uint(intr->src[0]) | nir_src_as_uint(intr->src[1]);
         updates++;
      }
   }
   assert(updates && (live == 0 || live == 0xff));
   ralloc_free(b.shader);
   return live;
}

static void
test_pixels(void)
{
   unsigned shown = 0, hidden = 0;
   for (unsigned count = 1; count <= MESA_VK_MAX_DISCARD_RECTANGLES; ++count) {
      for (unsigned i = 0; i < 17 * 17; ++i) {
         const struct pixel p = {i % 17, i / 17};
         bool inside = false;
         for (unsigned r = 0; r < count; ++r)
            inside |= p.x >= rects[r][0] && p.x < rects[r][2] &&
                      p.y >= rects[r][1] && p.y < rects[r][3];

         assert(prolog_shows(count, true, p) == inside);
         assert(prolog_shows(count, false, p) == !inside);
         shown += inside;
         hidden += !inside;
      }
   }
   assert(shown > 100 && hidden > 100);
}

static bool
lower_root(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT));
   return true;
}

static void
test_compile(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < 2 * ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i / 2];
      const unsigned samples = i & 1 ? 4 : 1;
      nir_builder b = build_prolog(&(struct agx_fs_prolog_key){
         .api_sample_mask = 0xff,
         .discard_rects = MESA_VK_MAX_DISCARD_RECTANGLES,
         .run_zs_tests = true,
         .nr_samples = agx_chip_agx3_path(chip) ? samples : 0,
      });
      NIR_PASS(_, b.shader, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, 0);
      NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_root,
               nir_metadata_control_flow, NULL);

      struct agx_shader_key key = {
         .reserved_preamble = AGX_ABI_FUNI_ROOT + 4,
         .no_preamble = true,
         .fs.nr_samples = agx_chip_agx3_path(chip) ? samples : 0,
      };
      agx_device_key_set_target(&key.dev, chip);
      struct agx_shader_part part = {0};
      assert(agx_compile_shader_nir(b.shader, &key, &part));
      assert(part.binary && part.info.binary_size);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_pixels();
   test_compile();
   puts("hk_discard_rects: OK");
   return 0;
}
