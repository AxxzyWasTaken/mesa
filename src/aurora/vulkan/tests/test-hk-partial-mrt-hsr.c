/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_linker.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "hk_partial_mrt_hsr.h"
#include "util/u_math.h"

static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void
test_classify_clear_value(void)
{
   const uint32_t f_zero[4] = {0u, 0u, 0u, 0u};
   const uint32_t f_neg_zero[4] = {0x80000000u, 0u, 0u, 0u};
   const uint32_t f_black_opaque[4] = {0u, 0u, 0u, 0x3f800000u};
   const uint32_t f_white[4] = {0x3f800000u, 0x3f800000u, 0x3f800000u,
                                0x3f800000u};
   const uint32_t f_blue[4] = {0u, 0u, 0x3f800000u, 0x3f800000u};
   const uint32_t i_black_opaque[4] = {0u, 0u, 0u, 1u};
   const uint32_t i_white[4] = {1u, 1u, 1u, 1u};
   const uint32_t i_neg_one[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu,
                                  0xffffffffu};

   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R8G8B8A8_UNORM,
                                             f_zero) ==
         AGX_EPILOG_CLEAR_FILL_ZERO);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R16G16B16A16_FLOAT,
                                             f_black_opaque) ==
         AGX_EPILOG_CLEAR_FILL_BLACK_OPAQUE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_B8G8R8A8_SRGB,
                                             f_white) ==
         AGX_EPILOG_CLEAR_FILL_WHITE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R8G8B8A8_UNORM,
                                             f_blue) ==
         AGX_EPILOG_CLEAR_FILL_NONE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R16G16B16A16_FLOAT,
                                             f_neg_zero) ==
         AGX_EPILOG_CLEAR_FILL_NONE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_A8_UNORM,
                                             f_black_opaque) ==
         AGX_EPILOG_CLEAR_FILL_BLACK_OPAQUE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_A8_UNORM, f_zero) ==
         AGX_EPILOG_CLEAR_FILL_ZERO);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R32_UINT, f_zero) ==
         AGX_EPILOG_CLEAR_FILL_ZERO);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R32G32B32A32_UINT,
                                             i_black_opaque) ==
         AGX_EPILOG_CLEAR_FILL_BLACK_OPAQUE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R32G32B32A32_SINT,
                                             i_white) ==
         AGX_EPILOG_CLEAR_FILL_WHITE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_R32G32B32A32_SINT,
                                             i_neg_one) ==
         AGX_EPILOG_CLEAR_FILL_NONE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_Z32_FLOAT, f_zero) ==
         AGX_EPILOG_CLEAR_FILL_NONE);
   CHECK(hk_partial_mrt_classify_clear_value(PIPE_FORMAT_NONE, f_zero) ==
         AGX_EPILOG_CLEAR_FILL_NONE);
}

static void
test_pass_type_selection(void)
{
   uint8_t opq = 0;

   /* DONT_CARE unwritten RT4 (preserved_color_mask == 0x0f): promote to OPAQUE. */
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT, true, false, false, false, false, 0x0f,
            0x0f, &opq) == AGX_PASS_TYPE_OPAQUE);
   CHECK(opq == 0x0f);

   /* Live BG or prior user write on unwritten RT4 (preserved_color_mask == 0x1f):
    * must stay TRANSLUCENT so ISP does not skip BG or clobber RT4. */
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT, true, false, false, false, false, 0x0f,
            0x1f, &opq) == AGX_PASS_TYPE_TRANSLUCENT);
   CHECK(opq == 0);

   /* Cross-draw opaque conflict: Draw 1 writes {0,1} OPAQUE, Draw 2 writes {0}
    * only (even with DONT_CARE preserved mask) -> must flush as TRANSLUCENT. */
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_OPAQUE, false, false, false, false, false, 0x03, 0x00,
            &opq) == AGX_PASS_TYPE_OPAQUE);
   CHECK(opq == 0x03);
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT, true, false, false, false, false, 0x01,
            0x00, &opq) == AGX_PASS_TYPE_TRANSLUCENT);
   CHECK(opq == 0);

   /* Punch-through promotion and full-quad override. */
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, true, false, false, false,
            false, 0x0f, 0x0f, &opq) == AGX_PASS_TYPE_PUNCH_THROUGH);
   CHECK(opq == 0x0f);
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, true, false, false, false,
            true, 0x0f, 0x0f, &opq) == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
   CHECK(opq == 0);

   /* force_translucent (vkCmdClearAttachments) flushes pending opaque writes. */
   opq = 0x1f;
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_OPAQUE, false, false, false, true, false, 0x1f, 0x1f,
            &opq) == AGX_PASS_TYPE_TRANSLUCENT);
   CHECK(opq == 0);

   /* tag_write_disable and rasterizer_discard leave opaque_color_written intact. */
   opq = 0x0f;
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT, true, true, false, false, false, 0x01,
            0x1f, &opq) == AGX_PASS_TYPE_TRANSLUCENT);
   CHECK(opq == 0x0f);
   CHECK(hk_partial_mrt_hsr_select_pass_type(
            AGX_PASS_TYPE_TRANSLUCENT, true, false, true, false, false, 0x01,
            0x1f, &opq) == AGX_PASS_TYPE_TRANSLUCENT);
   CHECK(opq == 0x0f);
}

static unsigned
count_tile_loads(const nir_shader *s)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_local_pixel_agx)
               count++;
         }
      }
   }
   return count;
}

static unsigned
count_tile_stores(const nir_shader *s)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_local_pixel_agx)
               count++;
         }
      }
   }
   return count;
}

static void
test_epilog_clear_fill_nir(void)
{
   const unsigned opaque_blend = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

   /* Mirror render.deferred 5-RT G-buffer layout: RT0..3 written by shader,
    * RT4 bound and cleared to (0,0,0,0). Test both 1x and 4x MSAA. */
   const unsigned sample_counts[2] = {1, 4};
   for (unsigned s = 0; s < 2; ++s) {
      struct agx_fs_epilog_key key = {
         .link.loc_written = 0x0f,
         .link.size_32 = 0x0f,
         .nr_samples = sample_counts[s],
         .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
         .native_imageblock = true,
         .max_bytes_per_tile = 32768,
         .max_samples_per_tile = 1024,
         .rt_formats = {
            PIPE_FORMAT_R8G8B8A8_UNORM,
            PIPE_FORMAT_R8G8B8A8_UNORM,
            PIPE_FORMAT_R16G16B16A16_FLOAT,
            PIPE_FORMAT_R8G8B8A8_UNORM,
            PIPE_FORMAT_R8G8B8A8_UNORM,
         },
         .remap = {0, 1, 2, 3, -1, -1, -1, -1},
      };
      for (unsigned rt = 0; rt < 5; ++rt) {
         key.blend.rt[rt] = (struct agx_blend_rt_key){
            .colormask = 0xf,
            .mode = opaque_blend,
         };
      }
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &key);

      /* Without clear_fill_rt: RT4 unwritten -> epilog forces translucent
       * solely because of the unwritten RT. */
      struct agx_fs_epilog_result res_plain = {0};
      nir_builder b_plain =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                        "epilog_plain");
      agx_nir_fs_epilog_ex(&b_plain, &key, &res_plain);
      CHECK(b_plain.shader->info.fs.uses_fbfetch_output == true);
      CHECK(res_plain.translucent_only_for_unwritten_rts == true);
      CHECK(res_plain.color_rts_written == 0x0f);
      CHECK(count_tile_stores(b_plain.shader) == 4);
      ralloc_free(b_plain.shader);

      /* With clear_fill_rt on RT4 (ZERO): all 5 bound RTs stored -> OPAQUE. */
      key.clear_fill_rt = (uint16_t)(AGX_EPILOG_CLEAR_FILL_ZERO << (4 * 2));
      struct agx_fs_epilog_result res_fill = {0};
      nir_builder b_fill =
         nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                        "epilog_clear_fill");
      agx_nir_fs_epilog_ex(&b_fill, &key, &res_fill);
      CHECK(b_fill.shader->info.fs.uses_fbfetch_output == false);
      CHECK(res_fill.translucent_only_for_unwritten_rts == false);
      CHECK(res_fill.color_rts_written == 0x1f);
      CHECK(count_tile_stores(b_fill.shader) == 5);
      ralloc_free(b_fill.shader);
   }

   /* Verify that any other translucency cause clears
    * translucent_only_for_unwritten_rts even when an RT is unwritten. */
   const struct agx_fs_epilog_key base_partial = {
      .link.loc_written = 0x0f,
      .link.size_32 = 0x0f,
      .nr_samples = 1,
      .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
      .native_imageblock = true,
      .max_bytes_per_tile = 32768,
      .max_samples_per_tile = 1024,
      .rt_formats = {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R16G16B16A16_FLOAT,
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
      },
      .remap = {0, 1, 2, 3, -1, -1, -1, -1},
      .blend.rt = {
         {.colormask = 0xf, .mode = opaque_blend},
         {.colormask = 0xf, .mode = opaque_blend},
         {.colormask = 0xf, .mode = opaque_blend},
         {.colormask = 0xf, .mode = opaque_blend},
         {.colormask = 0xf, .mode = opaque_blend},
      },
   };

   /* Blending on RT0 -> not solely unwritten RTs. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
         PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLEND_ADD,
         PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_blend");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(r.translucent_only_for_unwritten_rts == false);
      ralloc_free(b.shader);
   }

   /* Partial colormask on RT0 -> not solely unwritten RTs. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.blend.rt[0].colormask = 0x7;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_mask");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(r.translucent_only_for_unwritten_rts == false);
      ralloc_free(b.shader);
   }

   /* Resident 1x preserve_rt on a shader-written RT behaves like an unwritten
    * RT: 0 tile loads, 4 stores, color_rts_written == 0x0f, eligible for
    * partial-MRT HSR when RT4 is DONT_CARE, and stays TRANSLUCENT when RT4 is
    * live. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.link.loc_written = 0x1f;
      k.link.size_32 = 0x1f;
      k.remap[4] = 4;
      k.preserve_rt = BITFIELD_BIT(4);
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_preserve");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(count_tile_loads(b.shader) == 0);
      CHECK(count_tile_stores(b.shader) == 4);
      CHECK(r.color_rts_written == 0x0f);
      CHECK(r.translucent_only_for_unwritten_rts == true);
      uint8_t opq = 0;
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_TRANSLUCENT, r.translucent_only_for_unwritten_rts,
               false, false, false, false, r.color_rts_written, 0x1f, &opq) ==
            AGX_PASS_TYPE_TRANSLUCENT);
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_TRANSLUCENT, r.translucent_only_for_unwritten_rts,
               false, false, false, false, r.color_rts_written, 0x0f, &opq) ==
            AGX_PASS_TYPE_OPAQUE);
      ralloc_free(b.shader);
   }

   /* Spilled-eMRT preserve_rt must NOT claim translucent_only_for_unwritten_rts. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.max_sample_size_B = 32;
      for (unsigned rt = 0; rt < 5; ++rt)
         k.rt_formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      k.link.loc_written = 0x1f;
      k.link.size_32 = 0x1f;
      k.remap[4] = 4;
      k.preserve_rt = BITFIELD_BIT(4);
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_preserve_spilled");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(r.translucent_only_for_unwritten_rts == false);
      ralloc_free(b.shader);
   }

   /* Logic op XOR -> not solely unwritten RTs. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.blend.logicop_enable = true;
      k.blend.logicop_func = PIPE_LOGICOP_XOR;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_logicop");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(r.translucent_only_for_unwritten_rts == false);
      ralloc_free(b.shader);
   }

   /* Deferred API sample mask -> not solely unwritten RTs. */
   {
      struct agx_fs_epilog_key k = base_partial;
      k.defer_api_sample_mask = true;
      k.api_sample_mask = 0x5;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &k);
      struct agx_fs_epilog_result r = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_sample_mask");
      agx_nir_fs_epilog_ex(&b, &k, &r);
      CHECK(b.shader->info.fs.uses_fbfetch_output == true);
      CHECK(r.translucent_only_for_unwritten_rts == false);
      ralloc_free(b.shader);
   }

   /* Pure-integer attachment clear-fill (BLACK_OPAQUE + WHITE) with non-opaque
    * app blend state ignored on the clear-filled RT. */
   struct agx_fs_epilog_key ikey = {
      .link.loc_written = 0x01,
      .link.size_32 = 0x01,
      .nr_samples = 1,
      .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
      .native_imageblock = true,
      .max_bytes_per_tile = 32768,
      .max_samples_per_tile = 1024,
      .rt_formats = {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R32_UINT,
         PIPE_FORMAT_R16G16B16A16_SINT,
      },
      .remap = {0, -1, -1, -1, -1, -1, -1, -1},
      .clear_fill_rt =
         (uint16_t)((AGX_EPILOG_CLEAR_FILL_WHITE << (1 * 2)) |
                    (AGX_EPILOG_CLEAR_FILL_BLACK_OPAQUE << (2 * 2))),
   };
   ikey.blend.rt[0] = (struct agx_blend_rt_key){
      .colormask = 0xf,
      .mode = opaque_blend,
   };
   ikey.blend.rt[1] = (struct agx_blend_rt_key){.colormask = 0};
   ikey.blend.rt[2] = (struct agx_blend_rt_key){.colormask = 0};
   agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &ikey);

   nir_builder b_int = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "epilog_clear_fill_int");
   agx_nir_fs_epilog(&b_int, &ikey);
   CHECK(b_int.shader->info.fs.uses_fbfetch_output == false);
   CHECK(count_tile_stores(b_int.shader) == 3);
   ralloc_free(b_int.shader);
}

/* The pass type agx_fast_link() gives an epilog that ends a discarding main. */
static uint8_t
cutout_link_pass_type(const nir_shader *epilog)
{
   return epilog->info.fs.uses_fbfetch_output
             ? AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH
             : AGX_PASS_TYPE_PUNCH_THROUGH;
}

static void
test_mrt_cutout_pass_type(void)
{
   for (unsigned rts = 1; rts <= 8; ++rts) {
      const unsigned all = BITFIELD_MASK(rts);

      /* A cutout that writes every attachment keeps hidden-surface removal
       * over the opaque draws and the background behind it. */
      uint8_t opq = 0;
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_OPAQUE, false, false, false, false, false, all,
               all, &opq) == AGX_PASS_TYPE_OPAQUE);
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_PUNCH_THROUGH, false, false, false, false, false,
               all, all, &opq) == AGX_PASS_TYPE_PUNCH_THROUGH);
      CHECK(opq == all);

      /* The opaque colour behind the cutout is still pending, so a later draw
       * that leaves one of those attachments untouched stays ordered. */
      if (rts > 1) {
         const unsigned some = BITFIELD_MASK(rts - 1);
         CHECK(hk_partial_mrt_hsr_select_pass_type(
                  AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, true, false, false,
                  false, false, some, 0,
                  &opq) == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
         CHECK(opq == 0);

         /* Same if the untouched attachment is live from the background. */
         CHECK(hk_partial_mrt_hsr_select_pass_type(
                  AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, true, false, false,
                  false, false, some, all,
                  &opq) == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
         CHECK(opq == 0);

         /* With nothing to lose in it, the cutout may cull. */
         CHECK(hk_partial_mrt_hsr_select_pass_type(
                  AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, true, false, false,
                  false, false, some, some,
                  &opq) == AGX_PASS_TYPE_PUNCH_THROUGH);
         CHECK(opq == some);
      }

      /* Shaders that test before they kill are linked translucent and are not
       * eligible for promotion. */
      opq = all;
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH, false, false, false,
               false, false, all, all,
               &opq) == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(opq == 0);

      /* Full-quad fragments still ask for ordering. */
      opq = all;
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               AGX_PASS_TYPE_PUNCH_THROUGH, false, false, false, false, true,
               all, all, &opq) == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(opq == 0);
   }
}

enum cutout_shape {
   CUTOUT_FLAT,
   CUTOUT_BRANCH,
   CUTOUT_BRANCH_THEN_FLAT,
   CUTOUT_FLAT_THEN_BRANCH,
   CUTOUT_BOTH_ARMS,
   CUTOUT_SHAPES,
};

static nir_shader *
build_cutout(enum cutout_shape shape, bool early, bool derivative, unsigned rts)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "cutout");
   b.shader->info.fs.early_fragment_tests = early;
   b.shader->info.fs.uses_discard = true;
   b.shader->info.fs.needs_coarse_quad_helper_invocations = derivative;

   nir_def *pos = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, pos, 0);
   nir_def *c1 = nir_flt_imm(&b, x, 16.0f);
   nir_def *c2 = nir_flt_imm(&b, nir_channel(&b, pos, 1), 8.0f);

   if (shape == CUTOUT_FLAT || shape == CUTOUT_FLAT_THEN_BRANCH)
      nir_demote_if(&b, c1);

   if (shape != CUTOUT_FLAT) {
      nir_push_if(&b, shape == CUTOUT_FLAT_THEN_BRANCH ? c2 : c1);
      nir_demote(&b);
      if (shape == CUTOUT_BOTH_ARMS) {
         nir_push_else(&b, NULL);
         nir_demote_if(&b, c2);
      }
      nir_pop_if(&b, NULL);
   }

   if (shape == CUTOUT_BRANCH_THEN_FLAT)
      nir_demote_if(&b, c2);

   nir_def *v = derivative ? nir_ddx(&b, x) : x;
   for (unsigned rt = 0; rt < rts; ++rt) {
      nir_store_output(&b, nir_replicate(&b, v, 4), nir_imm_int(&b, 0),
                       .base = rt, .range = 1, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                       .io_semantics.num_slots = 1);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   b.shader->info.io_lowered = true;
   return b.shader;
}

/* The main shader owns the depth/stencil tests, as in a draw whose epilog does
 * not discard. */
static bool
own_tests(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_intN_t(b, UINT16_MAX, intr->def.bit_size));
   return true;
}

/* What the coverage updates of a piece of control flow do, over all paths. */
struct coverage_walk {
   bool may_test, must_test;
   unsigned kills;
   bool ordered;
};

static void
walk_coverage(struct exec_list *list, struct coverage_walk *w)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         struct coverage_walk t = *w, e = *w;
         walk_coverage(&nif->then_list, &t);
         walk_coverage(&nif->else_list, &e);
         w->may_test = t.may_test || e.may_test;
         w->must_test = t.must_test && e.must_test;
         w->ordered = t.ordered && e.ordered;
         w->kills = t.kills + e.kills - w->kills;
         continue;
      }

      if (node->type != nir_cf_node_block) {
         w->ordered = false;
         continue;
      }

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_sample_mask_agx)
            continue;

         /* The deferred lowering ends a forced-early shader with an update of
          * no samples once its discards have moved to the epilog. */
         if (nir_src_is_const(intr->src[0]) &&
             nir_src_as_uint(intr->src[0]) == 0)
            continue;

         /* Nothing may follow the tests: neither a kill nor other tests. */
         if (w->may_test)
            w->ordered = false;

         if (nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == 0)
            w->kills++;
         else
            w->may_test = w->must_test = true;
      }
   }
}

/* The fragment lowering of hk_shader.c up to the coverage updates. */
static void
lower_cutout(nir_shader *nir, enum agx_chip chip,
             struct agx_fs_epilog_link_info *link)
{
   NIR_PASS(_, nir, agx_nir_lower_discard_zs_emit);
   NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog_for_device, chip, link);
   if (agx_chip_hal300_path(chip))
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5,
               agx_chip_g17_m5(chip));
   else
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_g17p, NULL);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, own_tests,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
}

static void
test_cutout_tests_after_kills(void)
{
   const unsigned opaque_blend = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
                                  AGX_CHIP_G17G, AGX_CHIP_G17S};

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c)
   for (unsigned shape = 0; shape < CUTOUT_SHAPES; ++shape)
   for (unsigned derivative = 0; derivative < 2; ++derivative)
   for (unsigned early = 0; early < 2; ++early)
   for (unsigned rts = 1; rts <= 8; ++rts) {
      const unsigned before = failures;
      struct agx_fs_epilog_key key = {
         .nr_samples = 1,
         .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
         .native_imageblock = true,
         .max_bytes_per_tile = 32768,
         .max_samples_per_tile = 1024,
         .remap = {-1, -1, -1, -1, -1, -1, -1, -1},
      };
      for (unsigned rt = 0; rt < rts; ++rt) {
         key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
         key.remap[rt] = rt;
         key.blend.rt[rt] = (struct agx_blend_rt_key){
            .colormask = 0xf,
            .mode = opaque_blend,
         };
      }
      agx_fs_epilog_apply_device_policy(chips[c], &key);

      nir_shader *nir = build_cutout(shape, early, derivative, rts);
      lower_cutout(nir, chips[c], &key.link);
      key.link.already_ran_zs = early;

      struct coverage_walk w = {.ordered = true};
      walk_coverage(&nir_shader_get_entrypoint(nir)->body, &w);
      CHECK(w.must_test);
      CHECK(w.ordered);
      /* Forced-early discards leave the main shader through the epilog. */
      CHECK(key.link.sample_mask_after_force_early == early);
      if (early)
         CHECK(w.kills == 0);
      ralloc_free(nir);

      struct agx_fs_epilog_result res = {0};
      nir_builder e = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "cutout_epilog");
      agx_nir_fs_epilog_ex(&e, &key, &res);
      const uint8_t linked = cutout_link_pass_type(e.shader);
      ralloc_free(e.shader);

      /* Tests-last cutouts cull at any attachment count; tests-first ones are
       * ordered by their epilog alone. */
      const uint8_t expected = early ? AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH
                                     : AGX_PASS_TYPE_PUNCH_THROUGH;
      const unsigned all = BITFIELD_MASK(rts);
      uint8_t opq = all;
      CHECK(linked == expected);
      CHECK(res.color_rts_written == all);
      CHECK(!res.translucent_only_for_unwritten_rts);
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               linked, res.translucent_only_for_unwritten_rts, false, false,
               false, false, all, all, &opq) == expected);
      CHECK(opq == (early ? 0 : all));

      if (failures != before)
         fprintf(stderr, "  chip %u shape %u derivative %u early %u rts %u\n",
                 c, shape, derivative, early, rts);
   }

   /* Leaving a bound attachment unwritten must not make a tests-first cutout
    * eligible for promotion. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct agx_fs_epilog_key key = {
         .nr_samples = 1,
         .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
         .native_imageblock = true,
         .max_bytes_per_tile = 32768,
         .max_samples_per_tile = 1024,
         .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM},
         .remap = {0, -1, -1, -1, -1, -1, -1, -1},
         .blend.rt = {{.colormask = 0xf, .mode = opaque_blend},
                      {.colormask = 0xf, .mode = opaque_blend}},
      };
      agx_fs_epilog_apply_device_policy(chips[c], &key);
      nir_shader *nir = build_cutout(CUTOUT_FLAT, true, false, 1);
      lower_cutout(nir, chips[c], &key.link);
      ralloc_free(nir);
      key.link.already_ran_zs = true;

      struct agx_fs_epilog_result res = {0};
      nir_builder e = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "partial_cutout_epilog");
      agx_nir_fs_epilog_ex(&e, &key, &res);
      CHECK(cutout_link_pass_type(e.shader) ==
            AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(!res.translucent_only_for_unwritten_rts);
      ralloc_free(e.shader);
   }

   /* Forced-early shader that writes memory and has no main-shader discard,
    * drawn with alpha-to-coverage: main tests at start (already_ran_zs),
    * epilog kills without testing, so the epilog must stay translucent and
    * ineligible for partial-MRT promotion for 1 and 2 attachments. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c)
   for (unsigned rts = 1; rts <= 2; ++rts) {
      struct agx_fs_epilog_key key = {
         .nr_samples = 1,
         .max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE,
         .native_imageblock = true,
         .max_bytes_per_tile = 32768,
         .max_samples_per_tile = 1024,
         .blend.alpha_to_coverage = true,
         .remap = {-1, -1, -1, -1, -1, -1, -1, -1},
      };
      for (unsigned rt = 0; rt < rts; ++rt) {
         key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
         key.remap[rt] = rt;
         key.blend.rt[rt] = (struct agx_blend_rt_key){
            .colormask = 0xf,
            .mode = opaque_blend,
         };
      }
      agx_fs_epilog_apply_device_policy(chips[c], &key);

      nir_builder mb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "forced_early_a2c");
      mb.shader->info.fs.early_fragment_tests = true;
      mb.shader->info.writes_memory = true;
      nir_def *v = nir_load_frag_coord(&mb);
      for (unsigned rt = 0; rt < rts; ++rt) {
         nir_store_output(&mb, v, nir_imm_int(&mb, 0),
                          .base = rt, .range = 1, .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                          .io_semantics.num_slots = 1);
         mb.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      }
      mb.shader->info.io_lowered = true;
      lower_cutout(mb.shader, chips[c], &key.link);
      key.link.already_ran_zs = true;
      ralloc_free(mb.shader);

      struct agx_fs_epilog_result res = {0};
      nir_builder e = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "forced_early_a2c_epilog");
      agx_nir_fs_epilog_ex(&e, &key, &res);
      const uint8_t linked = cutout_link_pass_type(e.shader);
      const unsigned all = BITFIELD_MASK(rts);
      uint8_t opq = all;
      CHECK(linked == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(!res.translucent_only_for_unwritten_rts);
      CHECK(hk_partial_mrt_hsr_select_pass_type(
               linked, res.translucent_only_for_unwritten_rts, false, false,
               false, false, all, all, &opq) ==
            AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(opq == 0);
      ralloc_free(e.shader);
   }

   /* Spilled-attachment forced-early cutouts (main discard, alpha-to-coverage
    * without main discard, and partial/unwritten-RT) must stay translucent. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c)
   for (unsigned variant = 0; variant < 3; ++variant) {
      const bool a2c = (variant == 1);
      const bool unwritten_rt = (variant == 2);
      const unsigned written_rts = unwritten_rt ? 4 : 5;
      struct agx_fs_epilog_key key = {
         .nr_samples = 1,
         .max_sample_size_B = 32,
         .native_imageblock = true,
         .max_bytes_per_tile = 32768,
         .max_samples_per_tile = 1024,
         .blend.alpha_to_coverage = a2c || unwritten_rt,
         .remap = {-1, -1, -1, -1, -1, -1, -1, -1},
      };
      for (unsigned rt = 0; rt < 5; ++rt) {
         key.rt_formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         if (rt < written_rts)
            key.remap[rt] = rt;
         key.blend.rt[rt] = (struct agx_blend_rt_key){
            .colormask = 0xf,
            .mode = opaque_blend,
         };
      }
      agx_fs_epilog_apply_device_policy(chips[c], &key);
      struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(&key);
      CHECK(agx_tilebuffer_spills(&tib));

      if (variant == 0) {
         nir_shader *nir = build_cutout(CUTOUT_FLAT, true, false, 5);
         lower_cutout(nir, chips[c], &key.link);
         ralloc_free(nir);
      } else {
         nir_builder mb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "spilled_early_a2c");
         mb.shader->info.fs.early_fragment_tests = true;
         mb.shader->info.writes_memory = true;
         nir_def *v = nir_load_frag_coord(&mb);
         for (unsigned rt = 0; rt < written_rts; ++rt) {
            nir_store_output(&mb, v, nir_imm_int(&mb, 0),
                             .base = rt, .range = 1, .write_mask = 0xf,
                             .src_type = nir_type_float32,
                             .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                             .io_semantics.num_slots = 1);
            mb.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
         }
         mb.shader->info.io_lowered = true;
         lower_cutout(mb.shader, chips[c], &key.link);
         ralloc_free(mb.shader);
      }
      key.link.already_ran_zs = true;

      struct agx_fs_epilog_result res = {0};
      nir_builder e = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "spilled_cutout_epilog");
      agx_nir_fs_epilog_ex(&e, &key, &res);
      CHECK(cutout_link_pass_type(e.shader) ==
            AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      CHECK(!res.translucent_only_for_unwritten_rts);
      ralloc_free(e.shader);
   }
}

static void
test_noop_blend_and_full_sub4_mask_hsr(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };
   const uint32_t opaque_blend = agx_opaque_blend_mode();
   const uint32_t replace_rgb_blend_a = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
      PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   const uint32_t add_alpha_only = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE);
   const uint32_t dst_alpha_rgb = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_DST_ALPHA,
      PIPE_BLENDFACTOR_INV_DST_ALPHA, PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      PIPE_BLENDFACTOR_ONE);
   const uint32_t adv_multiply = agx_pack_blend_advanced(
      PIPE_ADVANCED_BLEND_MULTIPLY, PIPE_BLEND_OVERLAP_UNCORRELATED, true, true,
      true);

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool agx3 = agx_chip_agx3_path(chip);

      /* 1. R11G11B10_FLOAT with full RGB write mask 0x7 (1x and 4x MSAA):
       * must NOT fall back to blend/RMW or sample shading. */
      const unsigned samples_list[2] = {1, 4};
      for (unsigned si = 0; si < 2; ++si) {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = samples_list[si],
            .rt_formats = {PIPE_FORMAT_R11G11B10_FLOAT},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0x7, .mode = opaque_blend}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         struct agx_fs_epilog_result res = {0};
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "r11g11b10_rgb_mask");
         agx_nir_fs_epilog_ex(&b, &key, &res);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(b.shader->info.fs.uses_sample_shading == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         ralloc_free(b.shader);
      }

      /* 2. Sub-4-channel non-alpha formats with replace RGB + blended Alpha:
       * alpha does not exist, so blend canonicalizes to opaque. */
      static const struct {
         enum pipe_format fmt;
         uint8_t mask;
      } non_alpha_cases[] = {
         {PIPE_FORMAT_R11G11B10_FLOAT, 0x7},
         {PIPE_FORMAT_R16G16_FLOAT, 0x3},
         {PIPE_FORMAT_R8_UNORM, 0x1},
         {PIPE_FORMAT_R8G8B8X8_UNORM, 0x7},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(non_alpha_cases); ++i) {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {non_alpha_cases[i].fmt},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{
               .colormask = non_alpha_cases[i].mask,
               .mode = replace_rgb_blend_a,
            }},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "non_alpha_dead_blend");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         ralloc_free(b.shader);
      }

      /* 3. DST_ALPHA / INV_DST_ALPHA on non-alpha R11G11B10_FLOAT folds to
       * ONE / ZERO (opaque). */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R11G11B10_FLOAT},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0xf, .mode = dst_alpha_rgb}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "dst_alpha_no_alpha");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         ralloc_free(b.shader);
      }

      /* 4. Pure-integer RTs ignore standard and advanced blending. */
      for (unsigned adv = 0; adv < 2; ++adv) {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {adv ? PIPE_FORMAT_R8G8B8A8_SINT
                               : PIPE_FORMAT_R32_UINT},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{
               .colormask = adv ? 0xf : 0x1,
               .advanced_blend = adv != 0,
               .mode = adv ? adv_multiply : add_alpha_only,
            }},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "pure_int_blend");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         ralloc_free(b.shader);
      }

      /* 5. RGBA8 with colormask 0x7 + replace RGB + blended Alpha: alpha is
       * masked out so no tile load is needed (hardware masked store only). */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0x7, .mode = add_alpha_only}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         struct agx_fs_epilog_result res = {0};
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "rgba8_rgb_mask_dead_a");
         agx_nir_fs_epilog_ex(&b, &key, &res);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         if (agx3)
            CHECK(res.translucent_only_for_unwritten_rts == false);
         ralloc_free(b.shader);
      }

      /* 6. PIPE_LOGICOP_COPY on UNORM, and PIPE_LOGICOP_XOR on all-float MRT:
       * both are canonical no-ops and stay OPAQUE with 0 loads. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend = {
               .logicop_enable = true,
               .logicop_func = PIPE_LOGICOP_COPY,
               .rt = {{.colormask = 0xf, .mode = add_alpha_only}},
            },
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "logicop_copy");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         ralloc_free(b.shader);
      }
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x3,
            .link.size_32 = 0x3,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R16G16B16A16_FLOAT,
                           PIPE_FORMAT_R11G11B10_FLOAT},
            .remap = {0, 1, -1, -1, -1, -1, -1, -1},
            .blend = {
               .logicop_enable = true,
               .logicop_func = PIPE_LOGICOP_XOR,
               .rt = {
                  {.colormask = 0xf, .mode = add_alpha_only},
                  {.colormask = 0x7, .mode = add_alpha_only},
               },
            },
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "logicop_xor_all_float");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == false);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 2);
         ralloc_free(b.shader);
      }

      /* 7. Alpha-only mask 0x8 on RGB-only R11G11B10_FLOAT beside written RT0:
       * effective mask is 0 -> kept RT, 0 loads, 1 store, partial-MRT HSR. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x3,
            .link.size_32 = 0x3,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM,
                           PIPE_FORMAT_R11G11B10_FLOAT},
            .remap = {0, 1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {
               {.colormask = 0xf, .mode = opaque_blend},
               {.colormask = 0x8, .mode = add_alpha_only},
            },
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         struct agx_fs_epilog_result res = {0};
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "alpha_mask_on_rgb_rt");
         agx_nir_fs_epilog_ex(&b, &key, &res);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         if (agx3) {
            CHECK(res.color_rts_written == 0x1);
            CHECK(res.translucent_only_for_unwritten_rts == true);
         }
         ralloc_free(b.shader);
      }

      /* Negative 1: R11G11B10_FLOAT partial mask 0x3 (RG only) must load dst
       * and stay translucent. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R11G11B10_FLOAT},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0x3, .mode = opaque_blend}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_r11g11b10_rg");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) >= 1);
         ralloc_free(b.shader);
      }

      /* Negative 2: A8_UNORM with colormask 0x8 and blended alpha must keep
       * the alpha blend. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_A8_UNORM},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0x8, .mode = add_alpha_only}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_a8_blend");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) >= 1);
         ralloc_free(b.shader);
      }

      /* Negative 3: RGBA8 full-mask with blended alpha must keep blend. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{.colormask = 0xf, .mode = add_alpha_only}},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_rgba8_blend_a");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) >= 1);
         ralloc_free(b.shader);
      }

      /* Negative 4: RGBA8 advanced blend with partial mask 0x7 must stay
       * blended (advanced blend mixes RGB and A jointly). */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x1,
            .link.size_32 = 0x1,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
            .remap = {0, -1, -1, -1, -1, -1, -1, -1},
            .blend.rt = {{
               .colormask = 0x7,
               .advanced_blend = true,
               .mode = adv_multiply,
            }},
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_rgba8_adv");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) >= 1);
         ralloc_free(b.shader);
      }

      /* Negative 5: Mixed UNORM + float MRT with PIPE_LOGICOP_XOR must keep
       * logicop active on the UNORM target. */
      {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x3,
            .link.size_32 = 0x3,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM,
                           PIPE_FORMAT_R16G16B16A16_FLOAT},
            .remap = {0, 1, -1, -1, -1, -1, -1, -1},
            .blend = {
               .logicop_enable = true,
               .logicop_func = PIPE_LOGICOP_XOR,
               .rt = {
                  {.colormask = 0xf, .mode = opaque_blend},
                  {.colormask = 0xf, .mode = opaque_blend},
               },
            },
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_mixed_logicop_xor");
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         CHECK(b.shader->info.fs.uses_fbfetch_output == true);
         CHECK(count_tile_loads(b.shader) >= 1);
         ralloc_free(b.shader);
      }

      /* Negative 6: RT0 masked out (colormask=0) with alpha-to-coverage beside
       * written RT1 on AGX3 must keep a2c discard while excluding RT0 from
       * color_rts_written. */
      if (agx3) {
         struct agx_fs_epilog_key key = {
            .link.loc_written = 0x3,
            .link.size_32 = 0x3,
            .nr_samples = 1,
            .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM,
                           PIPE_FORMAT_R8G8B8A8_UNORM},
            .remap = {0, 1, -1, -1, -1, -1, -1, -1},
            .blend = {
               .alpha_to_coverage = true,
               .rt = {
                  {.colormask = 0x0, .mode = opaque_blend},
                  {.colormask = 0xf, .mode = opaque_blend},
               },
            },
         };
         agx_fs_epilog_apply_device_policy(chip, &key);
         struct agx_fs_epilog_result res = {0};
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "neg_a2c_rt0_mask0");
         agx_nir_fs_epilog_ex(&b, &key, &res);
         CHECK(b.shader->info.fs.uses_discard == true);
         CHECK(count_tile_loads(b.shader) == 0);
         CHECK(count_tile_stores(b.shader) == 1);
         CHECK(res.color_rts_written == 0x2);
         ralloc_free(b.shader);
      }
   }
}

int
main(void)
{
   test_classify_clear_value();
   test_pass_type_selection();
   test_epilog_clear_fill_nir();
   test_mrt_cutout_pass_type();
   test_cutout_tests_after_kills();
   test_noop_blend_and_full_sub4_mask_hsr();
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
