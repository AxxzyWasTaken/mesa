/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx3_compose/agx3_decode.h"
#include "agx3_graphics_program.h"
#include "agx3_pixel_core.h"
#include "agx_abi.h"
#include "agx_bg_eot_key.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_tilebuffer.h"
#include "aurora/isa/disasm.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "util/blob.h"
#include "util/format/u_formats.h"
#include "util/set.h"
#include "../../compiler/test/probes/g17p-sparse-mrt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t
blend_mode(bool additive)
{
   return agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      additive ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      additive ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO);
}

static bool
test_r11g11b10_mrt_layout(void)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R11G11B10_FLOAT,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, 2, 1, false);
   if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_R11G11B10 ||
       agx_tilebuffer_offset_B(&tib, 0) != 0 ||
       agx_tilebuffer_offset_B(&tib, 1) != 4 || tib.sample_size_B != 8)
      return false;

   struct agx_tilebuffer_layout bad = tib;
   bad._offset_B[1] = 8;
   if (agx_g17p_classify_mrt(&bad) != AGX_G17P_MRT_NONE)
      return false;

   bad = tib;
   bad.logical_format[1] = PIPE_FORMAT_R8G8B8A8_UNORM;
   if (agx_g17p_classify_mrt(&bad) != AGX_G17P_MRT_MIXED ||
       !agx_g17p_rt0_tile_layout_supported(&bad))
      return false;

   bad = tib;
   bad.logical_format[2] = PIPE_FORMAT_R11G11B10_FLOAT;
   return agx_g17p_classify_mrt(&bad) == AGX_G17P_MRT_NONE;
}

static bool
test_bgrx8_mrt_eot_selectors(void)
{
   static const struct {
      enum pipe_format format;
      uint8_t selector;
   } cases[] = {
      /* Positive controls: sibling 8-bit BGRA/RGBX spellings. */
      {PIPE_FORMAT_B8G8R8A8_SNORM, 0x75},
      {PIPE_FORMAT_R8G8B8X8_SNORM, 0x75},
      {PIPE_FORMAT_B8G8R8A8_UINT, 0x55},
      {PIPE_FORMAT_R8G8B8X8_UINT, 0x55},
      {PIPE_FORMAT_B8G8R8A8_SINT, 0x55},
      {PIPE_FORMAT_R8G8B8X8_SINT, 0x55},
      /* Regression cases: BGRX8 SNORM/UINT/SINT share the exact same
       * R8G8B8A8 tile format and IMGWBLK selector as their siblings. */
      {PIPE_FORMAT_B8G8R8X8_SNORM, 0x75},
      {PIPE_FORMAT_B8G8R8X8_UINT, 0x55},
      {PIPE_FORMAT_B8G8R8X8_SINT, 0x55},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const enum pipe_format fmt = cases[i].format;
      const uint8_t expected = cases[i].selector;
      if (agx_g17p_mrt_eot_selector(fmt) != expected ||
          agx_mrt_eot_selector(AGX_CHIP_G17P, fmt) != expected ||
          agx_mrt_eot_selector(AGX_CHIP_G17G, fmt) != expected) {
         fprintf(stderr,
                 "MRT EOT selector mismatch for format %u: got 0x%02x want 0x%02x\n",
                 fmt, agx_g17p_mrt_eot_selector(fmt), expected);
         return false;
      }

      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         fmt,
      };
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(formats, 2, 1, false);
      if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_MIXED ||
          !agx_g17p_rt0_tile_layout_supported(&tib)) {
         fprintf(stderr, "Mixed MRT rejected format %u\n", fmt);
         return false;
      }
   }

   /* HAL300 (M5 and G18G) keeps R11G11B10F in packed-float tiles (0x75) and
    * stores through its own R11G11B10F PBE; HAL200 (G17P) uses raw 32-bit. */
   if (agx_mrt_eot_selector(AGX_CHIP_G17P, PIPE_FORMAT_R11G11B10_FLOAT) != 0x35 ||
       agx_mrt_eot_selector(AGX_CHIP_G17G, PIPE_FORMAT_R11G11B10_FLOAT) != 0x75 ||
       agx_mrt_eot_selector(AGX_CHIP_G18G, PIPE_FORMAT_R11G11B10_FLOAT) != 0x75 ||
       agx_rt0_pbe_format(AGX_CHIP_G17P, PIPE_FORMAT_R11G11B10_FLOAT) != PIPE_FORMAT_R32_UINT ||
       agx_rt0_pbe_format(AGX_CHIP_G17G, PIPE_FORMAT_R11G11B10_FLOAT) != PIPE_FORMAT_R11G11B10_FLOAT ||
       agx_rt0_pbe_format(AGX_CHIP_G18G, PIPE_FORMAT_R11G11B10_FLOAT) != PIPE_FORMAT_R11G11B10_FLOAT)
      return false;

   /* Unsupported formats must still fail closed. */
   if (agx_g17p_mrt_eot_selector(PIPE_FORMAT_NONE) != 0 ||
       agx_g17p_mrt_eot_selector(PIPE_FORMAT_R32G32B32_FLOAT) != 0)
      return false;

   return true;
}

static bool
compile_epilog(const struct agx_fs_epilog_link_info *link,
               enum pipe_format rt1_format, bool rt0_additive,
               bool rt1_additive, struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   key.rt_formats[1] = rt1_format;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = blend_mode(rt0_additive);
   key.blend.rt[1].colormask = 0x1;
   key.blend.rt[1].mode = blend_mode(rt1_additive);

   nir_builder b =
      nir_builder_init_simple_shader(0, &agx_nir_options, "G17P MRT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_rgba8_mrt_epilog(const struct agx_fs_epilog_link_info *link,
                         enum pipe_format rt1_format, bool rt1_additive,
                         struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   key.rt_formats[1] = rt1_format;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = blend_mode(false);
   key.blend.rt[1].colormask = 0xf;
   key.blend.rt[1].mode = blend_mode(rt1_additive);

   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P two-RGBA8 MRT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_vkquake_mboit_epilog(const struct agx_fs_epilog_link_info *link,
                             struct agx_shader_part *part)
{
   struct agx_fs_epilog_key key = {
      .link = *link,
      .nr_samples = 1,
      .g17p_tile_formats = true,
      .preserve_zero_mask = true,
   };
   memset(key.remap, -1, sizeof(key.remap));
   key.remap[0] = 0;
   key.remap[1] = 1;
   key.rt_formats[0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
   key.rt_formats[1] = PIPE_FORMAT_R8_UNORM;
   key.blend.rt[0].colormask = 0xf;
   key.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE);
   key.blend.rt[1].colormask = 0x1;
   key.blend.rt[1].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLENDFACTOR_INV_SRC_COLOR, PIPE_BLEND_ADD,
      PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_INV_SRC_ALPHA);

   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P vkQuake MBOIT epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key backend_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   const bool ok = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_wboit_background_clear(void)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8_UNORM,
   };
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, 2, 1, false);
   if (agx_g17p_classify_mrt(&tib) != AGX_G17P_MRT_WBOIT ||
       agx_tilebuffer_offset_B(&tib, 0) != 0 ||
       agx_tilebuffer_offset_B(&tib, 1) != 8)
      return false;

   /* Follow the production background-clear path from logical output stores
    * through the real tilebuffer lowering, rather than constructing backend
    * intrinsics directly. RT1 has its own preamble value at halves12..13. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P WBOIT background clear");
   b.shader->info.fs.untyped_color_outputs = true;
   nir_store_output(
      &b, nir_load_preamble(&b, 4, 32, .base = 4), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_DATA0,
      .io_semantics.num_slots = 1);
   nir_store_output(
      &b, nir_load_preamble(&b, 1, 32, .base = 12), nir_imm_int(&b, 0),
      .write_mask = 0x1, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_DATA1,
      .io_semantics.num_slots = 1);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0) |
                                     BITFIELD64_BIT(FRAG_RESULT_DATA1);

   agx_preprocess_nir(b.shader);
   unsigned bindless_base = 0;
   NIR_PASS(_, b.shader, agx_nir_lower_tilebuffer, &tib, NULL,
            &bindless_base, NULL, NULL, false, false);
   NIR_PASS(_, b.shader, agx_nir_lower_monolithic_msaa, tib.nr_samples);
   NIR_PASS(_, b.shader, agx_nir_lower_multisampled_image_store);
   NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, tib.nr_samples);

   struct agx_shader_key key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .fs.ignore_tib_dependencies = true,
      .reserved_preamble = AGX3_G17P_WBOIT_MRT_CLEAR_PUSH_HALFS,
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   const bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   static const uint8_t expected[] = {
      0x0b,0x04,0x01,0x08,0x01,0x01,0x1c,0x81,0x00,0x02,
      0x1b,0x06,0x01,0x08,0x01,0x03,0x1c,0x81,0x04,0x02,
      0x1b,0x08,0x01,0x08,0x11,0x03,0x1c,0x81,0x00,0x02,
      0x2b,0x0a,0x01,0x08,0x11,0x05,0x1c,0x81,0x04,0x02,
      0x97,0x04,0x54,0x04,0x02,0x18,0x00,0x90,0x04,0xc0,
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x04,0x00,0x04,0x01,0x42,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x0e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   const bool ok = compiled && part.binary &&
                   part.info.binary_size == sizeof(expected) &&
                   part.info.main_offset == 0 &&
                   part.info.main_size == sizeof(expected) &&
                   part.info.push_count ==
                      AGX3_G17P_WBOIT_MRT_CLEAR_PUSH_HALFS &&
                   !memcmp(part.binary, expected, sizeof(expected));

   if (!ok) {
      fprintf(stderr, "G17P WBOIT background clear changed size=%u bytes=",
              part.info.main_size);
      if (part.binary) {
         for (unsigned i = 0; i < part.info.main_size; ++i)
            fprintf(stderr, "%02x", ((uint8_t *)part.binary +
                                      part.info.main_offset)[i]);
      }
      fputc('\n', stderr);
   }
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_lower_reload_handle(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_texture_handle_agx)
      return false;
   b->cursor = nir_instr_remove(&intr->instr);
   nir_def_rewrite_uses(&intr->def, nir_bindless_image_agx(
      b, nir_imul_imm(b, intr->src[0].ssa, 32), .desc_set = 0));
   return true;
}

static bool
test_wide_rgba8_background(unsigned count, bool reload,
                           unsigned target_mask, unsigned partition_mask)
{
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P wide RGBA8 background");
   b.shader->info.fs.untyped_color_outputs = true;
   for (unsigned rt = 0; rt < count; ++rt) {
      if (!(target_mask & BITFIELD_BIT(rt)))
         continue;
      formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      nir_def *color = reload
         ? nir_txf(&b, nir_u2u32(&b, nir_load_pixel_coord(&b)),
                   .texture_index = rt * 2, .dim = GLSL_SAMPLER_DIM_2D,
                   .dest_type = nir_type_uint32,
                   .backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP)
         : nir_load_preamble(&b, 4, 32, .base = 4 + 8 * rt);
      nir_store_output(&b, color,
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_uint32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                       .io_semantics.num_slots = 1);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(formats, count, 1, false);
   agx_nir_lower_texture(b.shader);
   agx_preprocess_nir(b.shader);
   unsigned bindless_base = 0;
   NIR_PASS(_, b.shader, agx_nir_lower_tilebuffer, &tib, NULL,
            &bindless_base, NULL, NULL, false, false);
   NIR_PASS(_, b.shader, agx_nir_lower_monolithic_msaa, 1);
   NIR_PASS(_, b.shader, agx_nir_lower_multisampled_image_store);
   NIR_PASS(_, b.shader, agx_nir_lower_texture);
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, test_lower_reload_handle,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, 1);
   struct agx_shader_key key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .fs.ignore_tib_dependencies = true,
      .reserved_preamble = reload ? 0 : 4 + 8 * util_last_bit(target_mask),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   const bool compiled = agx_compile_shader_nir(b.shader, &key, &part);
   bool ok = compiled && part.binary &&
             part.info.agx3_colour_link.colour_classes == partition_mask &&
             part.info.agx3_colour_link.entry_emitted &&
             part.info.push_count ==
                (reload ? 0 : 4 + 8 * util_last_bit(target_mask));
   const unsigned active = util_bitcount(target_mask);
   /* This traverses real NIR lowering and pre-RA store ordering. Inspect the
    * terminal transaction rather than accepting a successful compile alone:
    * all targets must survive RA at descending physical byte offsets. */
   if (ok) {
      const uint8_t *code = (uint8_t *)part.binary + part.info.main_offset;
      unsigned stores = 0;
      for (unsigned i = 0; i + 12 <= part.info.main_size; ++i) {
         if (code[i] == 0xe7 && code[i+1] == 0x06 && code[i+2] == 0x54) {
            ok &= stores < active && code[i+5] == 2 * (active - stores - 1);
            ++stores;
            i += 11;
         }
      }
      ok &= stores == active;
   }
   if (!ok)
      fprintf(stderr, "G17P %u-target background failed lowering/RA/transaction\n", count);
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_wide_rgba8_epilog(unsigned count, unsigned target_mask,
                       unsigned partition_mask)
{
   struct agx_fs_epilog_key key = {
      .link = {.size_32 = target_mask, .loc_written = target_mask},
      .nr_samples = 1,
   };
   memset(key.remap, -1, sizeof(key.remap));
   for (unsigned rt = 0; rt < count; ++rt) {
      if (!(target_mask & BITFIELD_BIT(rt)))
         continue;
      key.remap[rt] = rt;
      key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      key.blend.rt[rt].colormask = 0xf;
      key.blend.rt[rt].mode = blend_mode(false);
   }
   nir_builder b = nir_builder_init_simple_shader(
      0, &agx_nir_options, "G17P wide RGBA8 epilog");
   agx_nir_fs_epilog(&b, &key);
   agx_nir_lower_g17p_1x_tile_samples(b.shader);
   agx_preprocess_nir(b.shader);
   struct agx_shader_key backend = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .secondary = true,
   };
   struct agx_shader_part part = {0};
   fprintf(stderr, "Compiling RGBA8 epilog target mask 0x%x\n", target_mask);
   bool ok = agx_compile_shader_nir(b.shader, &backend, &part) && part.binary &&
             part.info.agx3_colour_link.colour_classes == partition_mask;
   const unsigned active = util_bitcount(target_mask);
   if (ok) {
      const uint8_t *code = (uint8_t *)part.binary + part.info.main_offset;
      unsigned stores = 0;
      for (unsigned i = 0; i + 12 <= part.info.main_size; ++i) {
         if (code[i] == 0xe7 && code[i + 1] == 0x06 && code[i + 2] == 0x54) {
            ok &= stores < active && code[i + 5] == 2 * (active - stores - 1);
            ++stores;
            i += 11;
         }
      }
      ok &= stores == active;
   }
   free(part.binary);
   ralloc_free(b.shader);
   return ok;
}

static bool
test_agx3_spilled_mrt_16bit_epilog(void)
{
   static const struct {
      enum pipe_format fmt;
      nir_alu_type expected_type;
      const char *name;
   } cases[] = {
      {PIPE_FORMAT_R8_UNORM, nir_type_float32, "R8_UNORM"},
      {PIPE_FORMAT_R16G16B16A16_FLOAT, nir_type_float32, "RGBA16F"},
      {PIPE_FORMAT_R8_SINT, nir_type_int32, "R8_SINT"},
      {PIPE_FORMAT_R16G16B16A16_UINT, nir_type_uint32, "RGBA16UI"},
   };
   static const struct {
      enum agx_chip chip;
      bool native_spills;
      unsigned native_spill_generation;
      unsigned emrt_heap_base;
      const char *label;
   } configs[] = {
      /* Gen9 native_spills=true (pins the path whose widening was moved out
       * of lower_native_emrt_uniforms() into agx_nir_lower_texture). */
      {AGX_CHIP_G17P, true, 0, 8, "G17P-native"},
      /* M5 Gallium one-pass MRT (rt0_resident=true, native_spills=false). */
      {AGX_CHIP_G17G, false, 0, 0, "G17G-rt0"},
      {AGX_CHIP_G17S, false, 0, 0, "G17S-rt0"},
      {AGX_CHIP_G17C, false, 0, 0, "G17C-rt0"},
      /* G18G native_spills=true (Gen10 descriptors, AGX3D encoding). */
      {AGX_CHIP_G18G, true, 10, 0, "G18G-native"},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(configs); ++c) {
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct agx_fs_epilog_key key = {
            .link = {
               .size_32 = configs[c].native_spills ? 0x1 : 0x0,
               .loc_written = 0x7,
            },
            .nr_samples = 1,
            .max_sample_size_B = configs[c].native_spills ? 16 : 0,
            .max_bytes_per_tile = 32768,
            .max_samples_per_tile = 2048,
            .rt0_resident = !configs[c].native_spills,
            .native_spills = configs[c].native_spills,
            .native_spill_generation = configs[c].native_spill_generation,
            .emrt_heap_base = configs[c].emrt_heap_base,
         };
         agx_fs_epilog_apply_device_policy(configs[c].chip, &key);
         memset(key.remap, -1, sizeof(key.remap));
         for (unsigned rt = 0; rt < 3; ++rt) {
            key.remap[rt] = rt;
            key.rt_formats[rt] =
               (configs[c].native_spills && rt == 0)
                  ? PIPE_FORMAT_R32G32B32A32_FLOAT
                  : cases[i].fmt;
            key.blend.rt[rt].colormask = 0xf;
            key.blend.rt[rt].mode = blend_mode(false);
         }

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options,
            "AGX3 16-bit spilled MRT epilog");
         agx_nir_fs_epilog(&b, &key);

         const nir_intrinsic_op expected_op =
            configs[c].native_spills ? nir_intrinsic_bindless_image_store
                                     : nir_intrinsic_image_store;
         unsigned stores = 0;
         bool widened_ok = true;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != expected_op)
                  continue;
               stores++;
               widened_ok &= intr->src[3].ssa->bit_size == 32 &&
                             nir_intrinsic_src_type(intr) ==
                                cases[i].expected_type;
            }
         }

         if (configs[c].chip == AGX_CHIP_G17P)
            agx_nir_lower_g17p_1x_tile_samples(b.shader);
         else if (configs[c].chip == AGX_CHIP_G18G)
            agx_nir_lower_g18_tile_samples(b.shader, 1);

         agx_preprocess_nir(b.shader);
         struct agx_shader_key backend = {
            .secondary = true,
         };
         agx_device_key_set_target(&backend.dev, configs[c].chip);
         struct agx_shader_part part = {0};
         bool compiled =
            agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
         free(part.binary);
         ralloc_free(b.shader);

         if (stores != 2 || !widened_ok || !compiled) {
            fprintf(stderr,
                    "AGX3 16-bit spilled MRT epilog failed (%s %s, stores=%u "
                    "widened=%u compiled=%u)\n",
                    configs[c].label, cases[i].name, stores, widened_ok,
                    compiled);
            return false;
         }
      }
   }

   return true;
}

static bool
test_agx3_image_store_widening(void)
{
   static const struct {
      nir_alu_type in_type;
      enum pipe_format fmt;
      nir_alu_type expected_type;
      nir_op expected_op;
   } cases[] = {
      {nir_type_float16, PIPE_FORMAT_R16G16B16A16_FLOAT, nir_type_float32,
       nir_op_f2f32},
      {nir_type_int16, PIPE_FORMAT_R16G16B16A16_SINT, nir_type_int32,
       nir_op_i2i32},
      {nir_type_uint16, PIPE_FORMAT_R16G16B16A16_UINT, nir_type_uint32,
       nir_op_u2u32},
      {nir_type_invalid, PIPE_FORMAT_R8_SINT, nir_type_int32, nir_op_i2i32},
      {nir_type_invalid, PIPE_FORMAT_R8_UINT, nir_type_uint32, nir_op_u2u32},
      {nir_type_invalid, PIPE_FORMAT_R8_UNORM, nir_type_float32, nir_op_f2f32},
   };
   static const unsigned gens[] = {0, 9, 10};

   for (unsigned g = 0; g < ARRAY_SIZE(gens); ++g) {
      const unsigned gen = gens[g];
      for (unsigned bindless = 0; bindless < 2; ++bindless) {
         for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "image store widen");
            nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
            nir_def *sample = nir_imm_intN_t(&b, 0, 16);
            nir_def *lod = nir_imm_intN_t(&b, 0, 16);
            nir_def *val = nir_load_preamble(&b, 4, 16, .base = 0);
            if (bindless) {
               nir_def *handle =
                  nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
               nir_bindless_image_store(&b, handle, coord, sample, val, lod,
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .format = cases[i].fmt,
                                        .src_type = cases[i].in_type);
            } else {
               nir_image_store(&b, nir_imm_intN_t(&b, 1, 16), coord, sample,
                               val, lod, .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = cases[i].fmt,
                               .src_type = cases[i].in_type);
            }

            agx_nir_lower_texture_for_generation(b.shader, gen);

            bool found = false;
            bool ok = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_image_store &&
                      intr->intrinsic != nir_intrinsic_bindless_image_store)
                     continue;
                  found = true;
                  if (gen == 0) {
                     ok = intr->src[3].ssa->bit_size == 16 &&
                          nir_intrinsic_src_type(intr) == cases[i].in_type;
                  } else {
                     nir_instr *def_instr = nir_def_instr(intr->src[3].ssa);
                     ok = intr->src[3].ssa->bit_size == 32 &&
                          nir_intrinsic_src_type(intr) ==
                             cases[i].expected_type &&
                          def_instr->type == nir_instr_type_alu &&
                          nir_instr_as_alu(def_instr)->op ==
                             cases[i].expected_op;
                  }
               }
            }
            ralloc_free(b.shader);

            if (!found || !ok) {
               fprintf(stderr,
                       "image_store widening failed gen=%u bindless=%u case=%u "
                       "(found=%u ok=%u)\n",
                       gen, bindless, i, found, ok);
               return false;
            }
         }
      }
   }

   return true;
}

static bool
test_g18g_rgb565_msaa_epilogs(void)
{
   static const struct {
      const char *name;
      unsigned samples;
      bool additive;
      uint8_t colormask;
      bool sample_shading;
      bool expect_loads;
   } cases[] = {
      {"1x_blend", 1, true, 0x7, false, true},
      {"2x_blend", 2, true, 0x7, false, true},
      {"4x_blend", 4, true, 0x7, false, true},
      {"2x_blend_partial_mask", 2, true, 0x3, false, true},
      {"4x_blend_partial_mask", 4, true, 0x3, false, true},
      {"2x_store", 2, false, 0x7, false, false},
      {"4x_store", 4, false, 0x7, false, false},
      {"2x_preserve_zero", 2, false, 0x0, false, true},
      {"4x_preserve_zero", 4, false, 0x0, false, true},
      {"2x_sample_shaded_blend", 2, true, 0x7, true, true},
      {"4x_sample_shaded_blend", 4, true, 0x7, true, true},
      {"2x_sample_shaded_store", 2, false, 0x7, true, false},
      {"4x_sample_shaded_store", 4, false, 0x7, true, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct agx_fs_epilog_key key = {
         .link.loc_written = 1,
         .link.size_32 = 1,
         .link.colour_comps = 0x4,
         .link.sample_shading = cases[i].sample_shading,
         .nr_samples = cases[i].samples,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
      memset(key.remap, -1, sizeof(key.remap));
      key.remap[0] = 0;
      key.rt_formats[0] = PIPE_FORMAT_B5G6R5_UNORM;
      key.blend.rt[0].colormask = cases[i].colormask;
      key.blend.rt[0].mode = blend_mode(cases[i].additive);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", cases[i].name);

      if (cases[i].sample_shading) {
         struct agx_fs_epilog_key pixel = key;
         pixel.link.sample_shading = false;
         pixel.defer_monolithic_msaa = true;
         agx_nir_fs_epilog_ex(&b, &pixel, NULL);

         struct agx_g17p_colour_layout layout;
         agx_g17p_colour_layout_init(&layout, key.link.loc_written,
                                     key.link.size_32, key.link.colour_comps,
                                     key.link.packed_colour);
         NIR_PASS(_, b.shader, agx_nir_lower_to_per_sample);
         NIR_PASS(_, b.shader, agx_nir_unroll_g17p_samples_layout,
                  key.nr_samples, &layout);
         bool progress;
         do {
            progress = false;
            NIR_PASS(progress, b.shader, nir_opt_constant_folding);
            NIR_PASS(progress, b.shader, nir_opt_algebraic);
         } while (progress);
         NIR_PASS(_, b.shader, agx_nir_hoist_g17p_zs_writes);
      } else {
         agx_nir_fs_epilog_ex(&b, &key, NULL);
         if (cases[i].samples > 1) {
            nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
            foreach_list_typed(nir_cf_node, node, node, &impl->body) {
               if (node->type == nir_cf_node_loop)
                  nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
            }
            bool progress;
            do {
               progress = false;
               NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
               NIR_PASS(progress, b.shader, nir_opt_copy_prop);
               NIR_PASS(progress, b.shader, nir_opt_constant_folding);
               NIR_PASS(progress, b.shader, nir_opt_loop_unroll);
               NIR_PASS(progress, b.shader, nir_opt_dead_cf);
               NIR_PASS(progress, b.shader, nir_opt_dce);
            } while (progress);
         }
      }

      NIR_PASS(_, b.shader, agx_nir_lower_g18_tile_samples, key.nr_samples);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key backend = {
         .secondary = true,
         .fs.nr_samples = cases[i].samples,
      };
      agx_device_key_set_target(&backend.dev, AGX_CHIP_G18G);
      struct agx_shader_part part = {0};
      bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      ralloc_free(b.shader);
      if (!compiled) {
         fprintf(stderr, "G18G RGB565 epilog failed to compile (%s)\n",
                 cases[i].name);
         free(part.binary);
         return false;
      }

      const uint8_t *code = (const uint8_t *)part.binary + part.info.main_offset;
      const size_t size = part.info.main_size;
      unsigned loads = 0, stores = 0, pixwaits = 0, pixrels = 0;
      uint32_t wait_classes = 0, rel_classes = 0;
      for (size_t off = 0; off < size;) {
         signed n = agx3d_instr_length(code + off, size - off, NULL);
         if (n <= 0 || off + (size_t)n > size) {
            fprintf(stderr, "G18G RGB565 bad AGX3D length (%s off=%zu)\n",
                    cases[i].name, off);
            free(part.binary);
            return false;
         }
         uint64_t fields[AGX3_MAX_FIELDS];
         int32_t form = agx3_decode(&agx3d_table, code + off, (unsigned)n,
                                    AGX3_MN_NONE, fields);
         if (form < 0) {
            fprintf(stderr, "G18G RGB565 AGX3D decode failed (%s off=%zu)\n",
                    cases[i].name, off);
            free(part.binary);
            return false;
         }
         const enum agx3_mnemonic mn = agx3d_table.forms[form].mnemonic;
         if (mn == AGX3_MN_lldcol) {
            loads++;
            const unsigned expected_mask = cases[i].samples > 1 ? 15u : 7u;
            const unsigned expected_sample_kind = cases[i].samples > 1 ? 2u : 1u;
            if (fields[10] != 1 || fields[26] != expected_mask ||
                fields[51] != expected_sample_kind || fields[57] != 0 ||
                fields[79] != 2 ||
                (cases[i].samples > 1 && fields[74] != 2)) {
               fprintf(stderr,
                       "G18G RGB565 unexpected lldcol (%s w=%" PRIu64
                       " mask=%" PRIu64 " sk=%" PRIu64 " off=%" PRIu64
                       " f79=%" PRIu64 " f74=%" PRIu64 ")\n",
                       cases[i].name, fields[10], fields[26], fields[51],
                       fields[57], fields[79], fields[74]);
               free(part.binary);
               return false;
            }
         } else if (mn == AGX3_MN_lstcol) {
            stores++;
            const unsigned expected_sample_kind = cases[i].samples > 1 ? 2u : 1u;
            if (fields[10] != 1 || fields[26] != 7 ||
                fields[51] != expected_sample_kind || fields[57] != 0) {
               fprintf(stderr,
                       "G18G RGB565 unexpected lstcol (%s w=%" PRIu64
                       " mask=%" PRIu64 " sk=%" PRIu64 " off=%" PRIu64 ")\n",
                       cases[i].name, fields[10], fields[26], fields[51],
                       fields[57]);
               free(part.binary);
               return false;
            }
         } else if (mn == AGX3_MN_pixwait) {
            pixwaits++;
            wait_classes |= (uint32_t)fields[14];
         } else if (mn == AGX3_MN_pixrel) {
            pixrels++;
            rel_classes |= (uint32_t)fields[14];
         }
         off += (size_t)n;
      }
      free(part.binary);

      /* A draw that writes no colour puts one covered sample back. */
      const bool one_sample = !cases[i].colormask && !cases[i].sample_shading;
      const unsigned expected_loads =
         !cases[i].expect_loads ? 0 : one_sample ? 1 : cases[i].samples;
      const unsigned expected_stores =
         !one_sample && (cases[i].expect_loads || cases[i].sample_shading)
            ? cases[i].samples
            : 1;
      const bool classes_ok =
         cases[i].samples == 1
            ? (pixwaits >= 2 && (wait_classes & 12u) == 12u)
            : (pixwaits >= 1 && pixrels >= 1 &&
               (wait_classes & 12u) == 12u &&
               (rel_classes & 0x20cu) == 0x20cu);
      if (loads != expected_loads || stores != expected_stores ||
          !classes_ok) {
         fprintf(stderr,
                 "G18G RGB565 unexpected counts (%s loads=%u/%u stores=%u/%u "
                 "waits=%u(0x%x) rels=%u(0x%x))\n",
                 cases[i].name, loads, expected_loads, stores, expected_stores,
                 pixwaits, wait_classes, pixrels, rel_classes);
         return false;
      }
   }

   return true;
}

/* A multisampled M6 draw that writes none of its targets loads and stores one
 * of them once, between one wait for its pixel classes and the final release. */
static bool
test_g18g_kept_targets(void)
{
   static const struct {
      enum pipe_format formats[3];
      /* The target that is put back. */
      unsigned target;
   } cases[] = {
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM}, 0},
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16_FLOAT}, 1},
      {{PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R32_FLOAT}, 2},
      {{PIPE_FORMAT_R11G11B10_FLOAT, PIPE_FORMAT_R8G8B8A8_SRGB,
        PIPE_FORMAT_R16G16B16A16_FLOAT}, 0},
   };

   for (unsigned i = 0; i < 2 * ARRAY_SIZE(cases); ++i) {
      const unsigned c = i / 2, samples = i & 1 ? 4 : 2;
      struct agx_fs_epilog_key key = {
         .nr_samples = samples,
         .max_sample_size_B = 48,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
      memset(key.remap, -1, sizeof(key.remap));
      for (unsigned rt = 0; rt < ARRAY_SIZE(cases[c].formats) &&
                            cases[c].formats[rt] != PIPE_FORMAT_NONE; ++rt) {
         key.remap[rt] = rt;
         key.rt_formats[rt] = cases[c].formats[rt];
         key.blend.rt[rt].mode = blend_mode(false);
         key.link.loc_written |= BITFIELD_BIT(rt);
         key.link.size_32 |= BITFIELD_BIT(rt);
         key.link.colour_comps |= 0xfu << (4 * rt);
      }
      const struct agx_tilebuffer_layout tib =
         agx_fs_epilog_tilebuffer_layout(&key);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "G18G kept targets");
      agx_nir_fs_epilog(&b, &key);
      agx_nir_lower_g18_tile_samples(b.shader, samples);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key backend = {
         .secondary = true,
         .fs.nr_samples = samples,
      };
      agx_device_key_set_target(&backend.dev, AGX_CHIP_G18G);
      for (unsigned rt = 0; rt < ARRAY_SIZE(tib.logical_format); ++rt) {
         if (tib.logical_format[rt] != PIPE_FORMAT_NONE)
            BITSET_SET(backend.g17p_tile_partitions, tib._offset_B[rt]);
      }
      struct agx_shader_part part = {0};
      const bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      ralloc_free(b.shader);

      char ops[256] = "";
      size_t used = 0;
      unsigned accesses = 0;
      bool decoded = compiled;
      const uint8_t *code = (const uint8_t *)part.binary + part.info.main_offset;
      for (unsigned at = 0; decoded && at < part.info.main_size;) {
         const unsigned left = part.info.main_size - at;
         const signed length = agx3d_instr_length(code + at, left, NULL);
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         const int32_t form =
            length <= 0 ? -1
                        : agx3_decode(&agx3d_table, code + at, length,
                                      AGX3_MN_NONE, fields);
         decoded = form >= 0;
         if (!decoded)
            break;
         const enum agx3_mnemonic mn = agx3d_table.forms[form].mnemonic;
         const char op = mn == AGX3_MN_pixwait  ? 'W'
                         : mn == AGX3_MN_pixrel ? 'R'
                         : mn == AGX3_MN_lldcol ? 'L'
                         : mn == AGX3_MN_lstcol ? 'S'
                                                : 0;
         const bool access = op == 'L' || op == 'S';
         accesses += access;
         if (op && used < sizeof(ops)) {
            const unsigned value = fields[access ? 57 : 14];
            used += snprintf(ops + used, sizeof(ops) - used, " %c%u", op, value);
         }
         at += length;
      }
      free(part.binary);

      /* The first three places in the tile have pixel classes of their own. */
      const unsigned offset = tib._offset_B[cases[c].target];
      unsigned place = 0;
      for (unsigned rt = 0; rt < ARRAY_SIZE(tib.logical_format); ++rt)
         place += tib.logical_format[rt] != PIPE_FORMAT_NONE &&
                  tib._offset_B[rt] < offset;
      const unsigned classes = 12 << (2 * place);
      char wanted[64];
      const size_t length = snprintf(wanted, sizeof(wanted), " W%u L%u S%u R%u",
                                     classes, offset, offset, classes | 512);
      if (!decoded || agx_tilebuffer_spills(&tib) || accesses != 2 ||
          used < length || used >= sizeof(ops) ||
          strcmp(ops + used - length, wanted)) {
         fprintf(stderr, "G18G %ux kept targets, case %u:%s instead of%s%s%s\n",
                 samples, c, ops, wanted, compiled ? "" : ", refused: ",
                 compiled ? "" : agx_last_compile_refusal());
         return false;
      }
   }

   return true;
}

static bool
test_g18g_mrt_epilog_tile_budget(void)
{
   enum pipe_format formats[8];
   for (unsigned rt = 0; rt < 8; ++rt)
      formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;

   /* Gallium's single-sample G18G 8x RGBA32 MRT render-pass layout keeps all
    * eight targets resident with a 128 B sample and 128 KiB tile budget. */
   struct agx_tilebuffer_layout render = agx_build_tilebuffer_layout_with_limits(
      formats, 8, 1, false, 128, 131072, 1024);
   if (render.sample_size_B != 128 || render.max_bytes_per_tile != 131072 ||
       render.max_samples_per_tile != 1024 || agx_tilebuffer_spills(&render)) {
      fprintf(stderr,
              "G18G 8x RGBA32 render layout unexpectedly spilled "
              "(sample=%u max_bytes=%u spills=%u)\n",
              render.sample_size_B, render.max_bytes_per_tile,
              agx_tilebuffer_spills(&render));
      return false;
   }

   /* Copying the render-pass budget into the epilog key before
    * agx_fs_epilog_apply_device_policy() must preserve it so the epilog does
    * not spill RT7 while the render pass keeps RT7 resident. */
   struct agx_fs_epilog_key key = {
      .nr_samples = 1,
      .max_sample_size_B = render.max_sample_size_B,
      .max_bytes_per_tile = render.max_bytes_per_tile,
      .max_samples_per_tile = render.max_samples_per_tile,
   };
   memcpy(key.rt_formats, formats, sizeof(formats));
   agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
   if (key.max_bytes_per_tile != 131072 || key.max_samples_per_tile != 1024) {
      fprintf(stderr,
              "G18G epilog policy clobbered caller tile budget "
              "(max_bytes=%u max_samples=%u)\n",
              key.max_bytes_per_tile, key.max_samples_per_tile);
      return false;
   }

   struct agx_tilebuffer_layout epilog = agx_fs_epilog_tilebuffer_layout(&key);
   if (epilog.sample_size_B != render.sample_size_B ||
       epilog.tile_size != render.tile_size ||
       agx_tilebuffer_spills(&epilog)) {
      fprintf(stderr,
              "G18G 8x RGBA32 epilog layout diverged from render pass "
              "(sample=%u/%u tile=%u/%u rt7_spilled=%u)\n",
              epilog.sample_size_B, render.sample_size_B,
              epilog.tile_size, render.tile_size,
              epilog.spilled[7]);
      return false;
   }
   for (unsigned rt = 0; rt < 8; ++rt) {
      if (epilog.spilled[rt] != render.spilled[rt] ||
          agx_tilebuffer_offset_B(&epilog, rt) !=
             agx_tilebuffer_offset_B(&render, rt)) {
         fprintf(stderr,
                 "G18G 8x RGBA32 RT%u layout mismatch "
                 "(spilled=%u/%u offset=%u/%u)\n",
                 rt, epilog.spilled[rt], render.spilled[rt],
                 agx_tilebuffer_offset_B(&epilog, rt),
                 agx_tilebuffer_offset_B(&render, rt));
         return false;
      }
   }

   /* Callers that leave tile limits zeroed still receive the G18G defaults. */
   const struct {
      uint8_t samples;
      uint32_t expected_bytes;
      uint16_t expected_samples;
   } defaults[] = {
      {1, 32768, 1024},
      {2, 98304, 2048},
      {4, 98304, 2048},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(defaults); ++i) {
      struct agx_fs_epilog_key def_key = {
         .nr_samples = defaults[i].samples,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &def_key);
      if (def_key.max_bytes_per_tile != defaults[i].expected_bytes ||
          def_key.max_samples_per_tile != defaults[i].expected_samples) {
         fprintf(stderr,
                 "G18G default epilog policy wrong for %ux "
                 "(bytes=%u/%u samples=%u/%u)\n",
                 defaults[i].samples, def_key.max_bytes_per_tile,
                 defaults[i].expected_bytes, def_key.max_samples_per_tile,
                 defaults[i].expected_samples);
         return false;
      }
   }

   return true;
}

/* G18G 2x/4x MSAA passes wider than 48 B/sample spill excess attachments
 * through the Gen10 native eMRT table (AGX_NIR_TEXTURE_GENERATION_G18G).
 * Verify that spilled stores are ordered before resident tile ops (keeping
 * resident partitions ascending) and lower/pack cleanly to AGX3D. */
static bool
test_g18g_msaa_native_spills(void)
{
   for (unsigned samples = 2; samples <= 4; samples += 2) {
      struct agx_fs_epilog_key key = {
         .link = {
            .size_32 = 0xf,
            .loc_written = 0xf,
         },
         .nr_samples = samples,
         .native_imageblock = true,
         .max_sample_size_B = 48,
         .max_bytes_per_tile = 98304,
         .max_samples_per_tile = 2048,
         .native_spills = true,
         .native_spill_generation = 10,
         .emrt_heap_base = 20,
      };
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
      memset(key.remap, -1, sizeof(key.remap));
      for (unsigned rt = 0; rt < 5; ++rt) {
         key.rt_formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         key.blend.rt[rt].colormask = 0xf;
         key.blend.rt[rt].mode = blend_mode(false);
         if (rt >= 1)
            key.remap[rt] = rt - 1;
      }

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "G18G MSAA native spilled MRT epilog");
      agx_nir_fs_epilog(&b, &key);

      unsigned bindless_stores = 0;
      unsigned tile_stores = 0;
      bool lowered_to_2d = true;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
               bindless_stores++;
               lowered_to_2d &=
                  nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D;
            } else if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
               tile_stores++;
            }
         }
      }

      agx_nir_lower_g18_tile_samples(b.shader, samples);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key backend = {
         .fs.nr_samples = samples,
         .secondary = true,
      };
      agx_device_key_set_target(&backend.dev, AGX_CHIP_G18G);
      BITSET_SET(backend.g17p_tile_partitions, 0);
      BITSET_SET(backend.g17p_tile_partitions, 16);
      BITSET_SET(backend.g17p_tile_partitions, 32);

      struct agx_shader_part part = {0};
      bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      free(part.binary);
      ralloc_free(b.shader);

      if (bindless_stores != 2 || tile_stores != 3 ||
          !lowered_to_2d || !compiled) {
         fprintf(stderr,
                 "G18G %ux MSAA native spilled MRT epilog failed "
                 "(bindless=%u tile=%u 2d=%u compiled=%u)\n",
                 samples, bindless_stores, tile_stores, lowered_to_2d,
                 compiled);
         return false;
      }
   }

   return true;
}

static bool
test_agx3_16bit_tilebuffer_lowering(void)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
      enum pipe_format format;
      uint8_t colormask;
      bool additive;
      bool g18_native_mixed;
      unsigned expected_load_bits;
      unsigned expected_store_bits;
   } cases[] = {
      /* Zero-masked 16-bit outputs must preserve the tile at its native
       * precision/width instead of inheriting the discarded 16-bit output. */
      {"G17P RGBA32F zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0x0, false, false, 32, 32},
      {"G17G RGBA32F zero-mask 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0x0, false, false, 32, 32},
      {"G18G RGBA32F zero-mask 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0x0, false, false, 32, 32},
      {"G17P RGBA32UI zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R32G32B32A32_UINT, 0x0, false, false, 32, 32},
      {"G17P RGB10A2 zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R10G10B10A2_UNORM, 0x0, false, false, 32, 32},
      {"G17G RGB10A2 zero-mask 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R10G10B10A2_UNORM, 0x0, false, false, 32, 32},
      {"G18G RGB10A2 zero-mask 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R10G10B10A2_UNORM, 0x0, false, false, 32, 32},
      {"G17P RGB9E5 zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0x0, false, false, 32, 32},
      {"G17G RGB9E5 zero-mask 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0x0, false, false, 32, 32},
      {"G17P RGBA16_UNORM zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R16G16B16A16_UNORM, 0x0, false, false, 32, 32},
      /* Pure half-float zero-mask preservation stays raw 16-bit. */
      {"G17P RGBA16F zero-mask 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R16G16B16A16_FLOAT, 0x0, false, false, 16, 16},
      /* 16-bit blended loads and stores on 32-bit, packed-float, and RGB10A2 tiles. */
      {"G17P RGBA32F blend 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0xf, true, false, 32, 32},
      {"G17G RGBA32F blend 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0xf, true, false, 32, 32},
      {"G18G RGBA32F blend 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R32G32B32A32_FLOAT, 0xf, true, false, 32, 32},
      {"G17P RGB9E5 store 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, false, false, 0, 32},
      {"G17G RGB9E5 store 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, false, false, 0, 32},
      {"G17P RGB9E5 blend 16-bit", AGX_CHIP_G17P,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, true, false, 32, 32},
      {"G17G RGB9E5 blend 16-bit", AGX_CHIP_G17G,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, true, false, 32, 32},
      {"G18G R11G11B10 store 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R11G11B10_FLOAT, 0xf, false, false, 0, 32},
      {"G18G R11G11B10 blend 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R11G11B10_FLOAT, 0xf, true, false, 32, 32},
      {"G18G RGB9E5 store 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, false, false, 0, 32},
      {"G18G RGB9E5 blend 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R9G9B9E5_FLOAT, 0xf, true, false, 32, 32},
      {"G18G RGB10A2 blend 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R10G10B10A2_UNORM, 0xf, true, false, 32, 16},
      {"G18G RGB10A2 native-mixed blend 16-bit", AGX_CHIP_G18G,
       PIPE_FORMAT_R10G10B10A2_UNORM, 0xf, true, true, 32, 16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const bool g18g = agx_chip_is_agx3d(cases[i].chip);
      struct agx_fs_epilog_key key = {
         .link.loc_written = BITFIELD_BIT(0),
         .link.size_32 = 0,
         .link.colour_comps = 0x4,
         .nr_samples = 1,
         .g18_native_mixed = cases[i].g18_native_mixed,
      };
      agx_fs_epilog_apply_device_policy(cases[i].chip, &key);
      memset(key.remap, -1, sizeof(key.remap));
      key.remap[0] = 0;
      key.rt_formats[0] = cases[i].format;
      key.blend.rt[0].colormask = cases[i].colormask;
      key.blend.rt[0].mode = blend_mode(cases[i].additive);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", cases[i].name);
      agx_nir_fs_epilog(&b, &key);
      nir_validate_shader(b.shader, cases[i].name);

      unsigned loads = 0, stores = 0;
      unsigned load_bits = 0, store_bits = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx) {
               loads++;
               load_bits = intr->def.bit_size;
            } else if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
               stores++;
               store_bits = intr->src[0].ssa->bit_size;
            }
         }
      }

      if (cases[i].expected_load_bits == 0) {
         if (loads != 0) {
            fprintf(stderr, "%s: unexpected tile load (%u)\n",
                    cases[i].name, loads);
            ralloc_free(b.shader);
            return false;
         }
      } else if (loads != 1 || load_bits != cases[i].expected_load_bits) {
         fprintf(stderr,
                 "%s: expected 1 tile load of %u-bit, got %u loads of %u-bit\n",
                 cases[i].name, cases[i].expected_load_bits, loads, load_bits);
         ralloc_free(b.shader);
         return false;
      }

      if (stores != 1 || store_bits != cases[i].expected_store_bits) {
         fprintf(stderr,
                 "%s: expected 1 tile store of %u-bit, got %u stores of %u-bit\n",
                 cases[i].name, cases[i].expected_store_bits, stores,
                 store_bits);
         ralloc_free(b.shader);
         return false;
      }

      if (cases[i].chip == AGX_CHIP_G17P)
         agx_nir_lower_g17p_1x_tile_samples(b.shader);
      if (g18g)
         agx_preprocess_nir_g18g(b.shader);
      else
         agx_preprocess_nir(b.shader);

      struct agx_shader_key backend = {
         .dev.chip = g18g ? AGX_CHIP_G17G : cases[i].chip,
         .dev.encoding = g18g ? AGX_ISA_ENCODING_AGX3C
                              : agx_chip_isa_encoding(cases[i].chip),
         .dev.emit_agx3d = g18g,
         .secondary = true,
         .no_preamble = true,
      };
      struct agx_shader_part part = {0};
      const bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      free(part.binary);
      ralloc_free(b.shader);
      if (!compiled) {
         fprintf(stderr, "%s: epilog failed to compile\n", cases[i].name);
         return false;
      }
   }

   /* Direct 16-bit load_output from 32-bit RTs (e.g. fbfetch) must issue a
    * 32-bit I32 tile load and narrow explicitly. */
   static const struct {
      enum pipe_format format;
      nir_alu_type dest_type;
      nir_op narrow_op;
   } r32_fbfetch_cases[] = {
      {PIPE_FORMAT_R32G32B32A32_UINT, nir_type_uint16, nir_op_u2u16},
      {PIPE_FORMAT_R32G32B32A32_SINT, nir_type_int16, nir_op_u2u16},
      {PIPE_FORMAT_R32G32B32A32_FLOAT, nir_type_float16, nir_op_f2f16},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(r32_fbfetch_cases); ++i) {
      enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {
         r32_fbfetch_cases[i].format,
      };
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(formats, 1, 1, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "r32_fbfetch_16bit");
      nir_def *dst = nir_load_output(
         &b, 4, 16, nir_imm_int(&b, 0),
         .io_semantics.location = FRAG_RESULT_DATA0,
         .dest_type = r32_fbfetch_cases[i].dest_type);
      nir_export_agx(&b, dst, .base = 0);

      bool translucent = false;
      if (!agx_nir_lower_tilebuffer(b.shader, &tib, NULL, NULL, NULL,
                                    &translucent, false, true)) {
         fprintf(stderr, "r32 fbfetch 16-bit lowering made no progress\n");
         ralloc_free(b.shader);
         return false;
      }
      nir_validate_shader(b.shader, "r32_fbfetch_16bit");

      unsigned load_bits = 0, loads = 0, narrows = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == r32_fbfetch_cases[i].narrow_op)
               narrows++;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx) {
               loads++;
               load_bits = intr->def.bit_size;
            }
         }
      }
      ralloc_free(b.shader);
      if (loads != 1 || load_bits != 32 || narrows != 1) {
         fprintf(stderr,
                 "r32 fbfetch 16-bit: expected 1 32-bit load + 1 narrow, "
                 "got %u loads of %u-bit, %u narrows\n",
                 loads, load_bits, narrows);
         return false;
      }
   }

   return true;
}

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            count += instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
   }
   return count;
}

/* The samples that a mask can name. A part that is not known names them all.
 * "live" tells whether the coverage register is part of it. */
static unsigned
named_samples(nir_scalar mask, bool *live)
{
   mask = nir_scalar_resolved(mask.def, mask.comp);
   if (nir_scalar_is_const(mask))
      return nir_scalar_as_uint(mask);
   if (nir_scalar_is_intrinsic(mask))
      *live |= nir_scalar_intrinsic_op(mask) == nir_intrinsic_load_sample_mask;
   if (nir_scalar_is_alu(mask)) {
      const nir_op op = nir_scalar_alu_op(mask);
      if (op == nir_op_u2u16 || op == nir_op_u2u32)
         return named_samples(nir_scalar_chase_alu_src(mask, 0), live);
      if (op == nir_op_iand)
         return named_samples(nir_scalar_chase_alu_src(mask, 0), live) &
                named_samples(nir_scalar_chase_alu_src(mask, 1), live);
   }
   return ~0u;
}

enum late_mask { LATE_NONE, LATE_API, LATE_SHADER };
#define LATE_API_MASK 0xa5

/* What a draw does with one of its colours. The last two keep the target. */
enum colour_use { STORED, BLENDED, MASK_NONE, WRITE_OFF };

/* The samples that a mask names in a pixel with the given coverage, or -1 if
 * that is not known. A mask that reads the coverage has to do so behind all of
 * its "updates": pass_flags numbers those ahead of each read. */
static int
masked_samples(nir_scalar mask, unsigned coverage, unsigned updates)
{
   mask = nir_scalar_resolved(mask.def, mask.comp);
   if (nir_scalar_is_const(mask))
      return nir_scalar_as_uint(mask) & 0xffff;
   if (nir_scalar_is_intrinsic(mask) &&
       nir_scalar_intrinsic_op(mask) == nir_intrinsic_load_sample_mask &&
       nir_def_instr(mask.def)->pass_flags == updates)
      return coverage;
   if (!nir_scalar_is_alu(mask))
      return -1;

   const nir_op op = nir_scalar_alu_op(mask);
   if (op != nir_op_u2u16 && op != nir_op_u2u32 && op != nir_op_ineg &&
       op != nir_op_iand)
      return -1;
   const int a =
      masked_samples(nir_scalar_chase_alu_src(mask, 0), coverage, updates);
   const int b =
      op != nir_op_iand
         ? a
         : masked_samples(nir_scalar_chase_alu_src(mask, 1), coverage, updates);
   return a < 0 || b < 0 ? -1 : op == nir_op_ineg ? -a & 0xffff : a & b;
}

/* A draw whose fragment shader runs once for each pixel. */
struct kept_draw {
   enum agx_chip chip;
   unsigned samples;
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS];
   enum colour_use use[AGX_MAX_RENDER_TARGETS];
   /* The colours that the shader does not write. */
   uint8_t no_output;
   bool a2c;
   /* Blending is on also for the targets with a write mask of 0. */
   bool blend_kept;
   /* The logic op NO_OP. */
   bool no_op;
   /* A pass whose wide targets go to memory (hk's g17p_wide_ms_to_memory). */
   bool narrow_tile;
   /* The target that takes the fewest registers to put back, then the fewest
    * bytes in the tile. */
   unsigned cheapest;
   /* The shader has run the depth/stencil tests. */
   bool early;
   /* 1 for depth, 2 for stencil. */
   unsigned zs;
   enum late_mask late;
};

static void
print_kept_draw(const struct kept_draw *d)
{
   static const char *const uses[] = {"stored", "blended", "write mask 0",
                                      "write off"};
   fprintf(stderr, "%s %ux,", agx_chip_name(d->chip), d->samples);
   for (unsigned rt = 0;
        rt < ARRAY_SIZE(d->formats) && d->formats[rt] != PIPE_FORMAT_NONE; ++rt)
      fprintf(stderr, " %s %s%s,", util_format_short_name(d->formats[rt]),
              uses[d->use[rt]],
              d->no_output & BITFIELD_BIT(rt) ? " without an output" : "");
   fprintf(stderr, "%s%s%s%s depth/stencil write %u, %s",
           d->early ? " early tests," : "",
           d->a2c ? " alpha to coverage," : "",
           d->no_op ? " logic op NO_OP," : "",
           d->narrow_tile ? " narrow tile," : "", d->zs,
           d->late == LATE_NONE  ? "no late mask"
           : d->late == LATE_API ? "API mask 0xa5"
                                 : "mask from the shader");
}

/* Logic ops do not apply to float and sRGB targets. */
static bool
no_op_keeps(const struct kept_draw *d, unsigned rt)
{
   return d->no_op && !util_format_is_float(d->formats[rt]) &&
          !util_format_is_srgb(d->formats[rt]);
}

static bool
draw_keeps(const struct kept_draw *d, unsigned rt)
{
   return d->use[rt] >= MASK_NONE || (d->no_output & BITFIELD_BIT(rt)) ||
          no_op_keeps(d, rt);
}

/* Whether the draw keeps all of its targets, and has them in the tile. */
static bool
draw_keeps_all(const struct kept_draw *d, const struct agx_fs_epilog_key *key)
{
   bool keeps = !key->native_spills;
   for (unsigned rt = 0; rt < ARRAY_SIZE(d->formats); ++rt)
      keeps &= d->formats[rt] == PIPE_FORMAT_NONE || draw_keeps(d, rt);
   return keeps;
}

/* The key that hk_fs_link_key_build() makes, with the tile limits of
 * hk_tilebuffer_layout(). */
static struct agx_fs_epilog_key
kept_draw_key(const struct kept_draw *d)
{
   const bool m5 = agx_chip_g17_m5(d->chip);
   struct agx_fs_epilog_key key = {
      .nr_samples = d->samples,
      .native_imageblock = m5,
      .max_sample_size_B = m5 ? AGX_MAX_RENDER_TARGETS * 16
                           : d->narrow_tile
                              ? AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE
                              : AGX_G17P_MAX_BYTES_PER_SAMPLE,
      .max_bytes_per_tile = m5 ? 65536 : AGX_NATIVE_TILE_BUFFER_BYTES,
      .max_samples_per_tile = 2048,
      .blend.alpha_to_coverage = d->a2c,
      .blend.logicop_enable = d->no_op,
      .blend.logicop_func = d->no_op ? PIPE_LOGICOP_NOOP : 0,
      .defer_api_sample_mask = d->late == LATE_API,
      .api_sample_mask =
         d->late == LATE_API ? LATE_API_MASK & BITFIELD_MASK(d->samples) : 0,
      .link.sample_mask_after_force_early = d->late == LATE_SHADER,
      .link.already_ran_zs = d->early,
      .link.write_z = d->zs & 1,
      .link.write_s = d->zs >> 1,
   };
   agx_fs_epilog_apply_device_policy(d->chip, &key);

   memset(key.remap, -1, sizeof(key.remap));
   for (unsigned rt = 0;
        rt < ARRAY_SIZE(d->formats) && d->formats[rt] != PIPE_FORMAT_NONE;
        ++rt) {
      key.remap[rt] = rt;
      key.rt_formats[rt] = d->formats[rt];
      key.preserve_rt |= d->use[rt] == WRITE_OFF ? BITFIELD_BIT(rt) : 0;
      key.blend.rt[rt].mode = blend_mode(
         d->use[rt] == BLENDED ||
         (d->blend_kept &&
          (d->use[rt] == MASK_NONE || d->use[rt] == WRITE_OFF)));
      key.blend.rt[rt].colormask = d->use[rt] == MASK_NONE ? 0 : 0xf;
      if (!(d->no_output & BITFIELD_BIT(rt))) {
         key.link.loc_written |= BITFIELD_BIT(rt);
         key.link.size_32 |= BITFIELD_BIT(rt);
         key.link.colour_comps |= 0xfu << (4 * rt);
      }
   }

   const struct agx_tilebuffer_layout tib =
      agx_fs_epilog_tilebuffer_layout(&key);
   key.native_spills = agx_tilebuffer_spills(&tib);
   if (key.native_spills) {
      key.emrt_heap_base = 16;
      key.blend_constant_base = 20;
   }
   return key;
}

/* Which of the driver's two builders the epilog takes. */
static bool
kept_draw_g17p_builder(const struct kept_draw *d,
                       const struct agx_fs_epilog_key *key)
{
   return !agx_chip_g17_m5(d->chip) || key->native_spills ||
          key->link.sample_shading;
}

/* As hk_get_prolog_epilog_locked() builds the epilog of a draw.
 * Only one of its builders joins several depth/stencil writes or coverage
 * updates. */
static nir_shader *
build_kept_epilog(const struct kept_draw *d,
                  const struct agx_fs_epilog_key *key,
                  struct agx_fs_epilog_result *result)
{
   const bool g17p = kept_draw_g17p_builder(d, key);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "kept samples");
   if (g17p)
      agx_nir_fs_epilog_g17p_ex(&b, key, result);
   else
      agx_nir_fs_epilog_ex(&b, key, result);
   agx_preprocess_nir(b.shader);
   if (g17p && !key->link.sample_shading &&
       (count_intrinsics(b.shader, nir_intrinsic_store_zs_agx) > 1 ||
        count_intrinsics(b.shader, nir_intrinsic_sample_mask_agx) > 1))
      agx_nir_hoist_g17p_zs_writes(b.shader);
   agx_nir_lower_g17p_tile_samples(b.shader, d->samples);
   return b.shader;
}

static bool
compile_kept_epilog(const struct kept_draw *d,
                    const struct agx_fs_epilog_key *key,
                    const struct agx_tilebuffer_layout *tib, nir_shader *s,
                    BITSET_WORD *partitions, struct agx_shader_part *part)
{
   struct agx_shader_key backend = {
      .dev.encoding = agx_chip_isa_encoding(d->chip),
      .dev.chip = d->chip,
      .secondary = true,
      .no_preamble = true,
      .fs.nr_samples = d->samples,
      .fs.generated_blend = kept_draw_g17p_builder(d, key),
      .g17p_emrt = key->native_spills,
   };

   /* As hk_fs_tile_partitions(). */
   for (unsigned rt = 0; rt < ARRAY_SIZE(tib->logical_format); ++rt) {
      if (tib->logical_format[rt] != PIPE_FORMAT_NONE && !tib->spilled[rt])
         BITSET_SET(backend.g17p_tile_partitions, tib->_offset_B[rt]);
   }
   if (BITSET_COUNT(backend.g17p_tile_partitions) < 2)
      BITSET_ZERO(backend.g17p_tile_partitions);
   memcpy(partitions, backend.g17p_tile_partitions,
          sizeof(backend.g17p_tile_partitions));

   if (backend.g17p_emrt) {
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if ((op == nir_intrinsic_store_local_pixel_agx ||
                 op == nir_intrinsic_load_local_pixel_agx) &&
                !nir_block_dominates(block, nir_impl_last_block(impl)))
               backend.g17p_emrt = false;
         }
      }
   }
   return agx_compile_shader_nir(s, &backend, part);
}

/* Where a value comes from. */
struct origin {
   struct set *seen;
   /* The shader's colours, by location. */
   uint8_t colours;
   /* The targets that the tile was read for, and the samples of those reads. */
   uint8_t targets, samples;
};

static bool
trace_src(nir_src *src, void *data)
{
   struct origin *o = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   bool seen = false;
   _mesa_set_search_or_add(o->seen, instr, &seen);
   if (seen)
      return true;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_local_pixel_agx) {
         bool live = false;
         o->targets |= BITFIELD_BIT(nir_intrinsic_target(intr));
         o->samples |=
            named_samples(nir_get_scalar(intr->src[0].ssa, 0), &live);
         return true;
      }
      const unsigned colours = AGX_ABI_FOUT_COLOUR(0);
      if (intr->intrinsic == nir_intrinsic_load_exported_agx &&
          nir_intrinsic_base(intr) >= colours)
         o->colours |= BITFIELD_BIT((nir_intrinsic_base(intr) - colours) /
                                    (AGX_ABI_FOUT_COLOUR(1) - colours));
   }
   return nir_foreach_src(instr, trace_src, o);
}

static struct origin
trace_origin(nir_def *def)
{
   struct origin o = {.seen = _mesa_pointer_set_create(NULL)};
   nir_src src = nir_src_for_ssa(def);
   trace_src(&src, &o);
   _mesa_set_destroy(o.seen, NULL);
   o.seen = NULL;
   return o;
}

/* The target of an image write to a target in memory. */
static unsigned
image_store_target(nir_intrinsic_instr *intr)
{
   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_bindless_image_agx ||
       !nir_src_is_const(handle->src[0]))
      return ~0u;
   return nir_src_as_uint(handle->src[0]) * 32 / AGX_G17P_EMRT_DESCRIPTOR_SIZE;
}

/* What is wrong with the way a finished epilog treats a target, if anything.
 * The samples of a pixel differ wherever an edge was drawn, and a tile load
 * returns one value, so a target that is read has to be read and stored sample
 * by sample. A target that the draw keeps gets each sample back from the same
 * sample, or is left alone beside another one that the draw stores. In memory
 * it is left alone. */
static const char *
target_fault(nir_shader *s, const struct kept_draw *d,
             const struct agx_tilebuffer_layout *tib, unsigned rt,
             unsigned wanted, bool beside_store)
{
   const unsigned bit = BITFIELD_BIT(rt);
   const bool keeps = draw_keeps(d, rt);
   const bool reads = keeps || d->use[rt] == BLENDED;
   unsigned loaded = 0, stored = 0, images = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
               const unsigned target = image_store_target(intr);
               if (target >= AGX_MAX_RENDER_TARGETS)
                  return "an image write to an unknown target";
               images += target == rt;
               continue;
            }

            const bool load =
               intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
            if ((!load &&
                 intr->intrinsic != nir_intrinsic_store_local_pixel_agx) ||
                nir_intrinsic_target(intr) != rt)
               continue;
            if (tib->spilled[rt] ||
                nir_intrinsic_base(intr) != tib->_offset_B[rt])
               return "a tile access in the wrong place";

            bool live = false;
            const unsigned named =
               named_samples(nir_get_scalar(intr->src[load ? 0 : 1].ssa, 0),
                             &live) &
               BITFIELD_MASK(d->samples);
            if (!live)
               return "a tile access without the coverage";
            if (load) {
               if (!util_is_power_of_two_nonzero(named))
                  return "samples loaded together";
               loaded |= named;
               continue;
            }

            if (!named || (named & stored))
               return "a sample stored twice, or none";
            stored |= named;
            const struct origin o = trace_origin(intr->src[0].ssa);
            if (o.colours != (keeps ? 0 : bit) ||
                o.targets != (reads ? bit : 0) ||
                (reads && (o.samples & BITFIELD_MASK(d->samples)) != named))
               return "a wrong value stored";
         }
      }
   }

   if (tib->spilled[rt])
      return keeps == (images == 0) ? NULL
             : keeps               ? "kept, but written to memory"
                                   : "not written to memory";
   if (stored == wanted || (keeps && beside_store && !stored && !loaded))
      return NULL;
   return "samples missing, or not covered";
}

/* What is wrong with the way a finished epilog keeps all targets, if anything.
 *
 * A pixel that is covered, but that nothing is stored in, loses the tile's clear
 * or load. Storing one sample keeps the pixel. It has to be one that is covered
 * behind the last coverage update and depth/stencil write, or nothing is stored
 * at the edge of a triangle. So the epilog reads the lowest covered sample of
 * the cheapest target and stores it back, once and without control flow. */
static const char *
all_kept_fault(nir_shader *s, const struct kept_draw *d,
               const struct agx_tilebuffer_layout *tib)
{
   nir_intrinsic_instr *load = NULL, *store = NULL;
   unsigned updates = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_bindless_image_store:
               return "written to memory";
            case nir_intrinsic_sample_mask_agx:
            case nir_intrinsic_store_zs_agx:
               updates++;
               break;
            case nir_intrinsic_load_sample_mask:
               instr->pass_flags = updates;
               break;
            case nir_intrinsic_load_local_pixel_agx:
            case nir_intrinsic_store_local_pixel_agx: {
               const bool first =
                  intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
               if (first ? load || store : !load || store)
                  return "more than one sample or target put back";
               if (block->cf_node.parent != &impl->cf_node)
                  return "a sample put back in control flow";
               *(first ? &load : &store) = intr;
               break;
            }
            default:
               break;
            }
         }
      }
   }
   if (!store)
      return "nothing stored";
   if (nir_intrinsic_target(load) != d->cheapest ||
       nir_intrinsic_target(store) != d->cheapest ||
       nir_intrinsic_base(load) != tib->_offset_B[d->cheapest] ||
       nir_intrinsic_base(store) != tib->_offset_B[d->cheapest])
      return "another target put back than the cheapest";

   const struct origin o = trace_origin(store->src[0].ssa);
   if (o.colours || o.targets != BITFIELD_BIT(d->cheapest))
      return "a wrong value stored";

   for (unsigned coverage = 0; coverage <= BITFIELD_MASK(d->samples);
        ++coverage) {
      const int lowest = coverage & -coverage;
      if (masked_samples(nir_get_scalar(load->src[0].ssa, 0), coverage,
                         updates) != lowest ||
          masked_samples(nir_get_scalar(store->src[1].ssa, 0), coverage,
                         updates) != lowest)
         return "not the lowest covered sample";
   }
   return NULL;
}

/* Pixel-rate depth/stencil writes on M5, and those carrying the shader's
 * mask on AGX3B, apply alpha through both store masks. A separate coverage
 * update would test the surviving samples twice. */
static bool
alpha_in_store_masks(const struct kept_draw *d)
{
   return d->zs && (agx_chip_g17_m5(d->chip) ||
                    (agx_chip_native_agx3(d->chip) && d->late == LATE_SHADER));
}

/* Alpha to coverage takes the alpha of the shader's colour 0, also where the
 * draw keeps target 0. A sample that is only put back needs none. */
static const char *
coverage_fault(nir_shader *s, const struct kept_draw *d, bool keeps_all)
{
   const unsigned alpha = d->a2c && !(d->no_output & 1);
   const bool in_masks = alpha && alpha_in_store_masks(d);
   unsigned colours = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool update =
               intr->intrinsic == nir_intrinsic_sample_mask_agx;
            if (update || intr->intrinsic == nir_intrinsic_store_zs_agx) {
               for (unsigned i = 0; i < (update ? 2 : 1); ++i) {
                  const struct origin o = trace_origin(intr->src[i].ssa);
                  if (o.targets)
                     return "coverage from the tile";
                  if (in_masks && !update && o.colours != 1)
                     return "a depth/stencil write without alpha to coverage";
                  colours |= o.colours;
               }
            } else if (in_masks && !keeps_all &&
                       intr->intrinsic == nir_intrinsic_store_local_pixel_agx &&
                       trace_origin(intr->src[1].ssa).colours != 1) {
               return "a colour store without alpha to coverage";
            }
         }
      }
   }
   return colours == alpha ? NULL : "coverage from the wrong colour";
}

/* Each sample's depth or stencil is written once, ahead of the tile accesses.
 * M3, M4 and A18 Pro may write depth alone sample by sample, each ahead of its
 * own sample's tile accesses (agx_nir_hoist_g17p_zs_writes()). Alpha to
 * coverage and a late sample mask update the coverage once, if no depth or
 * stencil write carries them. */
static const char *
zs_fault(nir_shader *s, const struct kept_draw *d, unsigned wanted, bool spills)
{
   const bool m5 = agx_chip_g17_m5(d->chip);
   const bool in_turn = !m5 && d->zs == 1;
   unsigned zs_samples = 0, updates = 0, tile_samples = 0;
   bool zs_once = true, zs_first = true, updates_first = true;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_zs_agx: {
               bool live = false;
               const unsigned named =
                  named_samples(nir_get_scalar(intr->src[0].ssa, 0), &live) &
                  BITFIELD_MASK(d->samples);
               zs_once &= named && !(named & zs_samples);
               zs_samples |= named;
               zs_first &= !(tile_samples & (in_turn ? named : ~0u));
               break;
            }
            case nir_intrinsic_sample_mask_agx:
               updates++;
               updates_first &= !tile_samples;
               break;
            case nir_intrinsic_load_local_pixel_agx:
            case nir_intrinsic_store_local_pixel_agx: {
               const bool load =
                  intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
               bool live = false;
               tile_samples |=
                  named_samples(nir_get_scalar(intr->src[load ? 0 : 1].ssa, 0),
                                &live) &
                  BITFIELD_MASK(d->samples);
               break;
            }
            default:
               break;
            }
         }
      }
   }

   if (!zs_once || zs_samples != (d->zs ? wanted : 0))
      return "depth/stencil of the wrong samples";
   /* Image writes put control flow around the samples. */
   if (spills)
      return NULL;
   if (!updates_first || !zs_first)
      return "depth/stencil or coverage behind the tile";
   /* The alpha of a colour that the shader does not write is not specified. */
   if (d->a2c && (d->no_output & 1))
      return NULL;
   /* A second update would run the depth/stencil tests again. */
   if (d->early)
      return updates ? "a coverage update behind early tests" : NULL;
   const bool expect_update = d->zs ? d->a2c && !alpha_in_store_masks(d)
                                    : d->a2c || d->late != LATE_NONE;
   return updates == expect_update ? NULL : "a wrong number of coverage updates";
}

/* Pixel classes keep the tile accesses of overlapping fragments in order. A
 * target's place in the tile picks its pair: 48 for the second, 192 for the
 * third and 12 for all others, each with a read half (8, 32, 128) and a write
 * half. A fragment waits for a half once, and releases a pair once, after its
 * last access to any target with that pair: from then on the fragment behind it
 * may read the tile, also the samples that this one has yet to store.
 *
 * A class that is never released, or that two fragments wait for in a different
 * order, can hang the GPU. So depth and coverage are waited for ahead of the
 * colours, and the last of all is the one final release, which gives up every
 * class that is still held. M6, which this test leaves out, repeats it.
 *
 * Lists the finished program's waits, releases, loads and stores in "ops". */
static const char *
class_fault(const struct kept_draw *d, const BITSET_WORD *partitions,
            const struct agx_shader_part *part, char *ops, size_t size)
{
   static const struct {
      const char *name;
      enum agx3_mnemonic mnemonic;
   } kinds[] = {
      {"pixwait", AGX3_MN_pixwait},
      {"pixrel", AGX3_MN_pixrel},
      {"lldcol", AGX3_MN_lldcol},
      {"lstcol", AGX3_MN_lstcol},
   };
   const bool agx3b = agx_chip_isa_encoding(d->chip) == AGX_ISA_ENCODING_AGX3B;
   const uint8_t *code = (const uint8_t *)part->binary + part->info.main_offset;
   unsigned held = 0, released = 0;
   bool closed = false;
   const char *fault = NULL;
   size_t used = 0;
   ops[0] = 0;

   for (unsigned at = 0; at < part->info.main_size;) {
      const char *name = NULL;
      const unsigned left = part->info.main_size - at;
      const signed length = agx3b ? agx3b_instr_length(code + at, left, &name)
                                  : agx3c_instr_length(code + at, left, &name);
      if (length <= 0)
         return "an unknown instruction";

      unsigned kind = 0;
      while (kind < ARRAY_SIZE(kinds) &&
             (!name ||
              strncmp(name, kinds[kind].name, strlen(kinds[kind].name))))
         kind++;
      if (kind < ARRAY_SIZE(kinds)) {
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         if (agx3_decode(agx3b ? &agx3b_table : &agx3c_table, code + at, length,
                         kinds[kind].mnemonic, fields) < 0)
            return "a tile access that does not decode";

         const bool access = kind >= 2;
         const unsigned value = fields[access ? 57 : 14];
         if (used < size)
            used += snprintf(ops + used, size - used, "%s%c%u",
                             used ? " " : "", "WRLS"[kind], value);
         if (closed)
            fault = "something behind the final release";
         if (!access) {
            /* 1 is the class of depth and coverage, 512 opens and closes the
             * colours. */
            const unsigned classes = value & 0xfd;
            if (kind == 0) {
               if (classes & 0xfc & (held | released))
                  fault = "a pixel class waited for again";
               if ((classes & 1) && ((held & ~released) & 0xfc))
                  fault = "depth or coverage waited for behind a colour";
               released &= ~(classes & 1);
               held |= classes;
            } else {
               if (classes & ~held)
                  fault = "a pixel class released that is not held";
               released |= classes;
               closed = value & 512;
            }
         } else {
            unsigned place = 0;
            for (unsigned i = 0; i < value; ++i)
               place += BITSET_TEST(partitions, i) ? 1 : 0;
            const unsigned pair = place < 3 ? place : 0;
            const unsigned half = (kind == 2 ? 8 : 4) << (2 * pair);
            if (released & half)
               fault = "a tile access behind the release of its pixel class";
            else if (!(held & half))
               fault = "a tile access without its pixel class";
         }
      }
      at += length;
   }
   if (!fault && !closed)
      fault = "no final release";
   return fault;
}

/* The faults found so far, by kind, chip and sample count. */
static struct fault_count {
   const char *fault;
   enum agx_chip chip;
   unsigned samples, count;
} fault_counts[128];

static unsigned
count_fault(const char *fault, const struct kept_draw *d)
{
   unsigned i = 0;
   while (i < ARRAY_SIZE(fault_counts) - 1 && fault_counts[i].fault &&
          (fault_counts[i].fault != fault || fault_counts[i].chip != d->chip ||
           fault_counts[i].samples != d->samples))
      i++;
   fault_counts[i].fault = fault;
   fault_counts[i].chip = d->chip;
   fault_counts[i].samples = d->samples;
   return ++fault_counts[i].count;
}

/* An epilog, as built and as compiled. */
struct kept_epilog {
   struct agx_fs_epilog_result result;
   struct blob nir;
   struct agx_shader_part part;
   /* The draw may not hide what is behind it. */
   bool translucent;
};

static void
free_kept_epilog(struct kept_epilog *epilog)
{
   blob_finish(&epilog->nir);
   free(epilog->part.binary);
}

static bool
same_epilog(const struct kept_epilog *a, const struct kept_epilog *b)
{
   return a->nir.size == b->nir.size &&
          !memcmp(a->nir.data, b->nir.data, a->nir.size) &&
          a->result.translucent_only_for_unwritten_rts ==
             b->result.translucent_only_for_unwritten_rts &&
          a->result.color_rts_written == b->result.color_rts_written;
}

/* Builds and checks the epilog of a draw. It is not compiled again if it is the
 * same as "other". */
static bool
check_kept_draw(const struct kept_draw *d, const struct kept_epilog *other,
                struct kept_epilog *epilog)
{
   const struct agx_fs_epilog_key key = kept_draw_key(d);
   const struct agx_tilebuffer_layout tib =
      agx_fs_epilog_tilebuffer_layout(&key);
   const unsigned wanted = BITFIELD_MASK(d->samples) &
                           (d->late == LATE_API ? LATE_API_MASK : 0xff);

   /* The targets in the tile that the draw stores. With NO_OP a target that is
    * put back is enough beside the ones that the logic op leaves alone. A target
    * with its write off is put back also if the shader does not write it. */
   uint8_t tile_stores = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(tib.logical_format); ++rt) {
      if (tib.logical_format[rt] != PIPE_FORMAT_NONE && !tib.spilled[rt] &&
          (d->no_op ? !no_op_keeps(d, rt) &&
                         (d->use[rt] == WRITE_OFF ||
                          !(d->no_output & BITFIELD_BIT(rt)))
                    : !draw_keeps(d, rt)))
         tile_stores |= BITFIELD_BIT(rt);
   }

   *epilog = (struct kept_epilog){{0}};
   struct agx_shader_part *part = &epilog->part;
   nir_shader *s = build_kept_epilog(d, &key, &epilog->result);
   blob_init(&epilog->nir);
   nir_serialize(&epilog->nir, s, true);
   epilog->translucent = s->info.fs.uses_fbfetch_output;
   if (!count_intrinsics(s, nir_intrinsic_store_local_pixel_agx))
      tile_stores = 0;
   const bool keeps_all = draw_keeps_all(d, &key);
   const char *fault = keeps_all ? all_kept_fault(s, d, &tib) : NULL;
   int target = -1;
   for (unsigned rt = 0;
        !keeps_all && !fault && rt < ARRAY_SIZE(tib.logical_format); ++rt) {
      if (tib.logical_format[rt] == PIPE_FORMAT_NONE)
         continue;
      /* An epilog with targets in memory stores every one in the tile. */
      fault = target_fault(s, d, &tib, rt, wanted,
                           tile_stores && !key.native_spills);
      target = fault ? (int)rt : -1;
   }
   /* Behind early tests nothing is left for the coverage to change: a draw
    * that writes no colour may drop it. */
   if (!fault && !d->early)
      fault = coverage_fault(s, d, keeps_all);
   if (!fault)
      fault = zs_fault(s, d, wanted, key.native_spills);

   char ops[1024] = "";
   BITSET_DECLARE(partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
   if (!other || !same_epilog(epilog, other)) {
      if (!compile_kept_epilog(d, &key, &tib, s, partitions, part))
         fault = fault ? fault : "refused by the compiler";
      else if (!fault)
         fault = class_fault(d, partitions, part, ops, sizeof(ops));
   }
   ralloc_free(s);
   if (!fault)
      return true;

   if (count_fault(fault, d) <= 2) {
      print_kept_draw(d);
      if (target >= 0)
         fprintf(stderr, ": target %d", target);
      fprintf(stderr, ": %s", fault);
      if (!strcmp(fault, "refused by the compiler"))
         fprintf(stderr, " (%s)", agx_last_compile_refusal());
      fprintf(stderr, "%s%s\n", ops[0] ? ": " : "", ops);
   }
   return false;
}

struct kept_count {
   unsigned wrong, total;
   /* Draws that leave their kept targets alone. */
   unsigned bare;
   /* Epilogs that put one sample back for all targets. */
   unsigned one;
};

/* Whether the draw stores a target in the tile, reads none, and has none in
 * memory. It then leaves the targets that it keeps alone. */
static bool
draw_only_stores(const struct kept_draw *d)
{
   const struct agx_fs_epilog_key key = kept_draw_key(d);
   bool stores = false;
   /* Lowering a logic op reads the targets. */
   if (d->no_op)
      return false;
   for (unsigned rt = 0; rt < ARRAY_SIZE(d->formats); ++rt) {
      if (d->formats[rt] == PIPE_FORMAT_NONE)
         continue;
      if (d->use[rt] == BLENDED)
         return false;
      stores |= d->use[rt] == STORED;
   }
   return stores && !key.native_spills;
}

/* What is wrong with an epilog that should be the same as "bare", that of the
 * shader without outputs for the kept targets, if anything. That one has no
 * instruction for them. */
static const char *
bare_fault(const struct kept_draw *d, const struct kept_epilog *epilog,
           const struct kept_epilog *bare)
{
   uint8_t kept = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(d->formats); ++rt) {
      if (d->formats[rt] != PIPE_FORMAT_NONE && draw_keeps(d, rt))
         kept |= BITFIELD_BIT(rt);
   }
   if (!epilog->translucent ||
       (epilog->result.color_rts_written & kept) ||
       epilog->result.color_rts_written != bare->result.color_rts_written)
      return "it may hide the colours behind it";
   /* Alpha to coverage needs the shader's first colour. */
   if (d->a2c && draw_keeps(d, 0))
      return NULL;
   if (epilog->result.translucent_only_for_unwritten_rts !=
       bare->result.translucent_only_for_unwritten_rts)
      return "its partial-MRT HSR eligibility differs from without the kept outputs";
   const struct agx_shader_info *a = &epilog->part.info, *b = &bare->part.info;
   return a->binary_size == b->binary_size && a->main_size == b->main_size &&
                !memcmp(epilog->part.binary, bare->part.binary, a->binary_size)
             ? NULL : "it does more than without the kept outputs";
}

/* Checks a draw with each way to keep the colours that it marks MASK_NONE. A
 * colour with its write off has to give the very same epilog as one with a
 * write mask of 0, if the shader writes it. */
static void
check_kept_draws(struct kept_draw d, struct kept_count *count)
{
   uint8_t kept = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(d.formats); ++rt)
      kept |= d.use[rt] == MASK_NONE && d.formats[rt] != PIPE_FORMAT_NONE
                 ? BITFIELD_BIT(rt) : 0;

   struct kept_epilog ways[2][2];
   for (unsigned output = 0; output < (kept ? 2 : 1); ++output) {
      struct kept_epilog *epilogs = ways[output];
      d.no_output = output ? 0 : kept;
      for (unsigned off = 0; off < (kept ? 2 : 1); ++off) {
         u_foreach_bit(rt, kept)
            d.use[rt] = off ? WRITE_OFF : MASK_NONE;
         const struct agx_fs_epilog_key key = kept_draw_key(&d);
         count->one += draw_keeps_all(&d, &key);
         count->wrong += !check_kept_draw(
            &d, off && output ? &epilogs[0] : NULL, &epilogs[off]);
         count->total++;
      }
      if (kept && output && !same_epilog(&epilogs[0], &epilogs[1])) {
         print_kept_draw(&d);
         fprintf(stderr, ": another epilog than with a write mask of 0\n");
         count->wrong++;
      }
   }

   if (kept && draw_only_stores(&d)) {
      const char *fault = bare_fault(&d, &ways[1][0], &ways[0][0]);
      if (fault) {
         print_kept_draw(&d);
         fprintf(stderr, ": %s\n", fault);
         count->wrong++;
      }
      count->bare++;
   }

   for (unsigned output = 0; output < (kept ? 2 : 1); ++output) {
      for (unsigned off = 0; off < (kept ? 2 : 1); ++off)
         free_kept_epilog(&ways[output][off]);
   }
}

/* A pass with the given targets on each chip and sample count, and each draw
 * that "uses" lists: s stores a colour, b blends it, k keeps it. */
struct kept_pass {
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS];
   const char *uses[20];
   bool narrow_tile;
   bool no_op;
   unsigned cheapest;
};

static void
check_kept_pass(const struct kept_pass *pass, enum agx_chip chip,
                unsigned samples, struct kept_count *count)
{
   /* The epilogs of M4 and A18 Pro go the way of M3's: a third of them. */
   const unsigned step = chip == AGX_CHIP_G16G || chip == AGX_CHIP_G17P ? 3 : 1;
   for (unsigned u = chip == AGX_CHIP_G17P ? step / 2 : 0;
        u < ARRAY_SIZE(pass->uses) && pass->uses[u]; u += step) {
      const unsigned targets = strlen(pass->uses[u]);
      /* Alpha to coverage, depth/stencil write and late mask: all of them
       * together with one or two targets, and some with more. */
      for (unsigned side = 0; side < 2 * 4 * 3; ++side) {
         const bool a2c = side & 1;
         const unsigned zs = (side >> 1) & 3;
         const enum late_mask late = side >> 3;
         const bool some = (zs == 0 && late != LATE_SHADER) ||
                           (zs == 1 && late == LATE_SHADER && !a2c) ||
                           (zs == 3 && late == LATE_NONE && a2c);
         if (!some && (targets > 2 || pass->narrow_tile))
            continue;
         /* These epilogs are long, and the API mask only leaves samples out. */
         if (pass->narrow_tile && late == LATE_API)
            continue;

         struct kept_draw d = {
            .chip = chip,
            .samples = samples,
            .a2c = a2c,
            .no_op = pass->no_op,
            .narrow_tile = pass->narrow_tile,
            .cheapest = pass->cheapest,
            .zs = zs,
            .late = late,
         };
         memcpy(d.formats, pass->formats, sizeof(d.formats));
         for (unsigned rt = 0; rt < targets; ++rt)
            d.use[rt] = pass->uses[u][rt] == 's'   ? STORED
                        : pass->uses[u][rt] == 'b' ? BLENDED
                                                   : MASK_NONE;
         check_kept_draws(d, count);
      }
   }
}

/* Whether two draws get the same epilog, as built. */
static bool
same_built(const struct kept_draw *a, const struct kept_draw *b)
{
   const struct kept_draw *const draws[] = {a, b};
   struct kept_epilog epilogs[2] = {{{0}}};
   for (unsigned i = 0; i < 2; ++i) {
      const struct agx_fs_epilog_key key = kept_draw_key(draws[i]);
      nir_shader *s = build_kept_epilog(draws[i], &key, &epilogs[i].result);
      blob_init(&epilogs[i].nir);
      nir_serialize(&epilogs[i].nir, s, true);
      ralloc_free(s);
   }
   const bool same = same_epilog(&epilogs[0], &epilogs[1]);
   for (unsigned i = 0; i < 2; ++i)
      free_kept_epilog(&epilogs[i]);
   return same;
}

/* With targets in memory, a target that a draw leaves alone costs nothing but
 * its loads and stores, whatever the draw's other state:
 *
 * - The logic op NO_OP gives the epilog of empty write masks.
 * - Blending has no effect on a target without an output.
 * - Neither has alpha to coverage on the draw, if that is target 0. */
static bool
test_kept_beside_memory(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S};
   static const struct kept_pass passes[] = {
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
        PIPE_FORMAT_R11G11B10_FLOAT},
       {"sss", "kss", "ssk", "ksb", "kbs", "bsk", "kbb", "kks"}, true},
      {{PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R8G8B8A8_UNORM},
       {"sss", "kss", "sks", "ssk", "kbs", "bks", "bkk"}, true},
   };
   static const struct kept_pass passes_m5[] = {
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R10G10B10A2_UNORM,
        PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"sssss", "kssss", "sksss", "kbsss", "bksks"}},
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R10G10B10A2_UNORM,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"sss", "kss", "sks", "kbs", "bks"}},
   };

   unsigned total = 0, wrong = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const bool m5 = agx_chip_g17_m5(chips[c]);
      for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
         const struct kept_pass *pass = m5 ? &passes_m5[i] : &passes[i];
         for (unsigned samples = m5 ? 4 << i : 2; samples <= (m5 ? 4 << i : 4);
              samples *= 2) {
            for (unsigned side = 0; side < ARRAY_SIZE(pass->uses) * 4 * 3;
                 ++side) {
               const char *uses = pass->uses[side / 12];
               if (!uses)
                  break;
               struct kept_draw d = {
                  .chip = chips[c],
                  .samples = samples,
                  .narrow_tile = pass->narrow_tile,
                  .zs = side & 3,
                  .late = (side >> 2) % 3,
               };
               memcpy(d.formats, pass->formats, sizeof(d.formats));
               for (unsigned rt = 0; uses[rt]; ++rt) {
                  d.use[rt] = uses[rt] == 's' ? STORED
                              : uses[rt] == 'b' ? BLENDED : MASK_NONE;
                  if (uses[rt] == 'k')
                     d.no_output |= BITFIELD_BIT(rt);
               }

               struct kept_draw masked = d, no_op = d;
               no_op.no_op = true;
               for (unsigned rt = 0; uses[rt]; ++rt) {
                  if (no_op_keeps(&no_op, rt))
                     masked.use[rt] = MASK_NONE;
                  else if (d.use[rt] == BLENDED)
                     masked.use[rt] = STORED;
               }
               total++;
               if (!same_built(&no_op, &masked) && wrong++ < 10) {
                  print_kept_draw(&no_op);
                  fprintf(stderr, ": not the epilog of empty write masks\n");
               }
               if (!d.no_output)
                  continue;

               struct kept_draw blended = d;
               blended.blend_kept = true;
               total++;
               if (!same_built(&blended, &d) && wrong++ < 10) {
                  print_kept_draw(&d);
                  fprintf(stderr, ": another epilog if blending is left on\n");
               }
               struct kept_draw a2c = d;
               a2c.a2c = true;
               total += d.no_output & 1;
               if ((d.no_output & 1) && !same_built(&a2c, &d) && wrong++ < 10) {
                  print_kept_draw(&a2c);
                  fprintf(stderr, ": another epilog than without it\n");
               }
            }
         }
      }
   }
   printf("kept beside memory: %u pairs of epilogs that should be the same "
          "(%u not)\n", total, wrong);
   return !wrong;
}

/* A covered draw that leaves a multisampled colour alone keeps every sample of
 * it, whatever it does with the other targets, its coverage and its depth or
 * stencil. */
static bool
test_kept_samples(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S};
   static const struct kept_pass one_or_two[] = {
      {{PIPE_FORMAT_R8G8B8A8_UNORM}, {"k", "b"}},
      {{PIPE_FORMAT_R16G16B16A16_FLOAT}, {"k", "b"}},
      {{PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_R16G16_FLOAT},
       {"kk", "sk", "bk", "bb"}, .cheapest = 1},
      {{PIPE_FORMAT_R11G11B10_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT},
       {"kk", "ks", "sk", "kb", "bk", "bb"}},
   };
   static const struct kept_pass more[] = {
      {{PIPE_FORMAT_R11G11B10_FLOAT, PIPE_FORMAT_R8G8B8A8_SRGB,
        PIPE_FORMAT_R16G16B16A16_FLOAT},
       {"kkk", "skk", "ksk", "kks", "kss", "sks", "ssk", "bkk", "kbk", "kkb",
        "kbb", "bkb", "bbk", "skb", "sbk", "bsk", "bks", "ksb", "kbs"}},
      {{PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
        PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT},
       {"kkkk", "skkk", "kkks", "sksk", "ksss", "kkkb", "kbbb", "skbk"}},
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM},
       {"skkkkkkk", "kkkkkkks", "ssksssss", "kkkbkkkk", "bkbkbkbk",
        "skbkskbk"}},
   };
   /* M3, M4 and A18 Pro keep eight bytes of each sample in the tile. */
   static const struct kept_pass memory[] = {
      {{PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT},
       {"kk", "ks", "sk", "kb", "bk"}, true},
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
        PIPE_FORMAT_R11G11B10_FLOAT},
       {"kkk", "skk", "ksk", "kks", "kss", "sks", "ssk", "bkk", "kbk", "kkb",
        "kbb", "bkb", "bbk", "skb", "sbk", "bsk", "bks", "ksb", "kbs"}, true},
   };
   /* M5 has 64 bytes for each of four samples, and 32 for each of eight. */
   static const struct kept_pass memory_m5[] = {
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
        PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"kkkkk", "skkkk", "kkkks", "bkkkb", "kssss", "kbkbk"}},
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"kkk", "skk", "kks", "kss", "sks", "ssk", "bkk", "kkb", "kbb", "skb",
        "bks"}},
   };
   /* The logic op NO_OP keeps the UNORM targets, also one in memory. */
   static const struct kept_pass no_op = {
      {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
       PIPE_FORMAT_R10G10B10A2_UNORM},
      {"sss", "sks", "kss", "ssk", "skk"}, .no_op = true, .cheapest = 1};
   static const struct kept_pass no_op_memory[] = {
      {{PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
        PIPE_FORMAT_R11G11B10_FLOAT},
       {"sss", "ssk", "sks", "kss", "kks", "skk"}, true, true},
      {{PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R8G8B8A8_UNORM,
        PIPE_FORMAT_R8G8B8A8_UNORM},
       {"sss", "ssk", "kss", "sks", "kks"}, true, true},
   };
   static const struct kept_pass no_op_memory_m5[] = {
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R10G10B10A2_UNORM,
        PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"sssss", "ksssk", "sskks", "sksss"}, .no_op = true},
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R10G10B10A2_UNORM,
        PIPE_FORMAT_R32G32B32A32_FLOAT},
       {"sss", "kss", "sks", "ssk"}, .no_op = true},
   };

   struct kept_count few = {0}, many = {0}, spilled = {0};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const bool m5 = agx_chip_g17_m5(chips[c]);
      for (unsigned samples = 2; samples <= (m5 ? 8 : 4); samples *= 2) {
         for (unsigned i = 0; i < ARRAY_SIZE(one_or_two); ++i)
            check_kept_pass(&one_or_two[i], chips[c], samples, &few);
         for (unsigned i = 0; i < ARRAY_SIZE(more); ++i) {
            check_kept_pass(&more[i], chips[c], samples, &many);
         }
         check_kept_pass(&no_op, chips[c], samples, &many);
         for (unsigned i = 0; !m5 && i < ARRAY_SIZE(memory); ++i)
            check_kept_pass(&memory[i], chips[c], samples, &spilled);
         for (unsigned i = 0; !m5 && i < ARRAY_SIZE(no_op_memory); ++i)
            check_kept_pass(&no_op_memory[i], chips[c], samples, &spilled);
      }
      if (m5) {
         check_kept_pass(&memory_m5[0], chips[c], 4, &spilled);
         check_kept_pass(&memory_m5[1], chips[c], 8, &spilled);
         check_kept_pass(&no_op_memory_m5[0], chips[c], 4, &spilled);
         check_kept_pass(&no_op_memory_m5[1], chips[c], 8, &spilled);
      }
   }
   for (unsigned i = 0;
        i < ARRAY_SIZE(fault_counts) && fault_counts[i].fault; ++i)
      fprintf(stderr, "%s %ux: %u times %s\n",
              agx_chip_name(fault_counts[i].chip), fault_counts[i].samples,
              fault_counts[i].count, fault_counts[i].fault);
   printf("kept samples: %u epilogs of one or two targets (%u wrong), %u of "
          "three to eight (%u wrong), %u with targets in memory (%u wrong); "
          "%u draws leave their kept targets alone, and %u epilogs put one "
          "sample back for all targets\n",
          few.total, few.wrong, many.total, many.wrong, spilled.total,
          spilled.wrong, few.bare + many.bare + spilled.bare,
          few.one + many.one + spilled.one);
   return !few.wrong && !many.wrong && !spilled.wrong;
}

/* Draws that write no colour, as a depth prepass with alpha testing. */
static bool
test_all_kept(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S};
   static const struct {
      enum pipe_format formats[AGX_MAX_RENDER_TARGETS];
      unsigned cheapest;
   } passes[] = {
      {{PIPE_FORMAT_R8G8B8A8_UNORM}, 0},
      {{PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R8G8B8A8_UNORM}, 1},
      {{PIPE_FORMAT_R32G32B32A32_UINT, PIPE_FORMAT_R16G16B16A16_FLOAT,
        PIPE_FORMAT_R32_UINT}, 2},
      {{PIPE_FORMAT_R16G16B16A16_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM,
        PIPE_FORMAT_R8G8_SNORM, PIPE_FORMAT_R8_UINT}, 3},
   };

   unsigned total = 0, wrong = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const unsigned most = agx_chip_g17_m5(chips[c]) ? 8 : 4;
      for (unsigned samples = 2; samples <= most; samples *= 2) {
         for (unsigned side = 0; side < ARRAY_SIZE(passes) * 2 * 2 * 3;
              ++side) {
            struct kept_draw d = {
               .chip = chips[c],
               .samples = samples,
               .cheapest = passes[side / 12].cheapest,
               .a2c = side & 1,
               .early = side & 2,
               .late = (side >> 2) % 3,
            };
            memcpy(d.formats, passes[side / 12].formats, sizeof(d.formats));
            for (unsigned rt = 0; rt < ARRAY_SIZE(d.use); ++rt)
               d.use[rt] = MASK_NONE;

            struct kept_epilog epilog;
            total++;
            wrong += !check_kept_draw(&d, NULL, &epilog);
            free_kept_epilog(&epilog);

            /* Blending and the logic op NO_OP change nothing. */
            struct kept_draw blended = d, no_op = d;
            blended.blend_kept = true;
            no_op.no_op = true;
            total += 2;
            if (!same_built(&blended, &d) || !same_built(&no_op, &d)) {
               print_kept_draw(&d);
               fprintf(stderr, ": another epilog with blending or NO_OP\n");
               wrong++;
            }
         }
      }
   }
   printf("all targets kept: %u epilogs (%u wrong)\n", total, wrong);
   return !wrong;
}

/* A shader that runs for each sample exports the colours of all of them, and
 * its epilog stores every target sample by sample, also one that it does not
 * blend. The pixel classes of a draw that leaves targets alone follow the same
 * rule there. A draw that keeps all targets puts one back, each sample its
 * own. */
static bool
test_sample_shaded_classes(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S};
   unsigned total = 0, wrong = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const unsigned most = agx_chip_g17_m5(chips[c]) ? 8 : 4;
      for (unsigned samples = 2; samples <= most; samples *= 2) {
         /* Each target is stored, blended or left alone. */
         for (unsigned mix = 0; mix < 3 * 3 * 3; ++mix) {
            struct kept_draw d = {
               .chip = chips[c],
               .samples = samples,
               .formats = {PIPE_FORMAT_R8G8B8A8_UNORM,
                           PIPE_FORMAT_R16G16_FLOAT,
                           PIPE_FORMAT_R11G11B10_FLOAT},
            };
            unsigned left = mix;
            for (unsigned rt = 0; rt < 3; ++rt, left /= 3) {
               d.use[rt] = left % 3 == 0   ? MASK_NONE
                           : left % 3 == 1 ? STORED
                                           : BLENDED;
               d.no_output |= left % 3 ? 0 : BITFIELD_BIT(rt);
            }

            struct agx_fs_epilog_key key = kept_draw_key(&d);
            key.link.sample_shading = true;
            key.link.size_32 = 0;
            const struct agx_tilebuffer_layout tib =
               agx_fs_epilog_tilebuffer_layout(&key);
            struct agx_fs_epilog_result result;
            struct agx_shader_part part = {0};
            BITSET_DECLARE(partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
            char ops[1024] = "";
            nir_shader *s = build_kept_epilog(&d, &key, &result);
            const bool each_once =
               count_intrinsics(s, nir_intrinsic_load_local_pixel_agx) ==
                  samples &&
               count_intrinsics(s, nir_intrinsic_store_local_pixel_agx) ==
                  samples;
            const char *fault =
               !compile_kept_epilog(&d, &key, &tib, s, partitions, &part)
                  ? agx_last_compile_refusal()
               : !mix && !each_once
                  ? "not one target put back, each sample once"
                  : class_fault(&d, partitions, &part, ops, sizeof(ops));
            ralloc_free(s);
            free(part.binary);
            total++;
            if (fault && wrong++ < 20) {
               print_kept_draw(&d);
               fprintf(stderr, ", sample shading: %s: %s\n", fault, ops);
            }
         }
      }
   }
   printf("sample shading: %u epilogs of three targets (%u wrong)\n", total,
          wrong);
   return !wrong;
}

/* Verify 1x kept-target elision (beside both stored and blended targets,
 * including multi-block monolithic inline-blend shaders where the single-block
 * backend pass cannot run) and 4x MSAA kept targets with stale blend enabled. */
static bool
test_1x_kept_and_noop_blend(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S};
   static const struct {
      const char *name;
      unsigned samples;
      enum colour_use rt0;
      enum colour_use rt1;
      bool blend_kept;
      unsigned expected_loads;
      unsigned expected_stores;
      bool expected_partial_hsr;
   } cases[] = {
      {"1x_stored_mask0_blended", 1, STORED, MASK_NONE, true, 0, 1, true},
      {"1x_stored_writeoff_blended", 1, STORED, WRITE_OFF, true, 0, 1, true},
      {"1x_blended_mask0_blended", 1, BLENDED, MASK_NONE, true, 1, 1, false},
      {"1x_blended_writeoff_blended", 1, BLENDED, WRITE_OFF, true, 1, 1, false},
      {"4x_stored_mask0_blended", 4, STORED, MASK_NONE, true, 0, 1, true},
      {"4x_stored_writeoff_blended", 4, STORED, WRITE_OFF, true, 0, 1, true},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct kept_draw d = {
            .chip = chips[c],
            .samples = cases[i].samples,
            .formats = {PIPE_FORMAT_R8G8B8A8_UNORM,
                        PIPE_FORMAT_R16G16B16A16_FLOAT},
            .use = {cases[i].rt0, cases[i].rt1},
            .blend_kept = cases[i].blend_kept,
         };
         const struct agx_fs_epilog_key key = kept_draw_key(&d);
         const struct agx_tilebuffer_layout tib =
            agx_fs_epilog_tilebuffer_layout(&key);
         struct agx_fs_epilog_result result = {0};
         nir_shader *s = build_kept_epilog(&d, &key, &result);
         const unsigned loads =
            count_intrinsics(s, nir_intrinsic_load_local_pixel_agx);
         const unsigned stores =
            count_intrinsics(s, nir_intrinsic_store_local_pixel_agx);

         BITSET_DECLARE(partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
         struct agx_shader_part part = {0};
         char ops[1024] = "";
         const bool compiled =
            compile_kept_epilog(&d, &key, &tib, s, partitions, &part);
         const char *cf =
            compiled ? class_fault(&d, partitions, &part, ops, sizeof(ops))
                     : agx_last_compile_refusal();
         const bool ok =
            compiled && !cf && s->info.fs.uses_fbfetch_output &&
            loads == cases[i].expected_loads &&
            stores == cases[i].expected_stores &&
            result.color_rts_written == 0x1 &&
            result.translucent_only_for_unwritten_rts ==
               cases[i].expected_partial_hsr;
         if (!ok) {
            fprintf(stderr,
                    "1x/4x kept case failed (%s %s): loads=%u/%u stores=%u/%u "
                    "written=0x%x partial_hsr=%u/%u compiled=%u fault=%s ops=%s\n",
                    agx_chip_name(chips[c]), cases[i].name, loads,
                    cases[i].expected_loads, stores, cases[i].expected_stores,
                    result.color_rts_written,
                    result.translucent_only_for_unwritten_rts,
                    cases[i].expected_partial_hsr, compiled,
                    cf ? cf : "(none)", ops);
         }
         ralloc_free(s);
         free(part.binary);
         if (!ok)
            return false;
      }
   }

   /* Multi-block 1x monolithic inline-blend shader: backend
    * agx3_drop_unchanged_tile_stores() only runs on single-block shaders, so
    * NIR-level keeps_without_access() must drop the kept RT1 load/store. */
   static const enum agx_chip mono_chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};
   for (unsigned c = 0; c < ARRAY_SIZE(mono_chips); ++c) {
      enum pipe_format fmts[2] = {PIPE_FORMAT_R8G8B8A8_UNORM,
                                  PIPE_FORMAT_R16G16B16A16_FLOAT};
      struct agx_tilebuffer_layout tib =
         agx_build_tilebuffer_layout(fmts, 2, 1, false);
      uint8_t colormasks[8] = {0xf, 0x0};
      bool translucent = false;
      struct agx_tilebuffer_lower_info info = {0};

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mono_1x_kept");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *col = nir_load_preamble(&b, 4, 32, .base = 4);
      nir_def *cond = nir_flt(&b, nir_channel(&b, col, 0), nir_imm_float(&b, 0.5f));
      nir_push_if(&b, cond);
      nir_def *mem = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
      nir_pop_if(&b, NULL);
      nir_def *out_col = nir_if_phi(&b, mem, col);

      for (unsigned rt = 0; rt < 2; ++rt) {
         nir_store_output(&b, out_col, nir_imm_int(&b, 0),
                          .base = rt, .range = 1, .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                          .io_semantics.num_slots = 1);
         b.shader->info.outputs_written |=
            BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      }
      b.shader->info.io_lowered = true;

      agx_nir_lower_tilebuffer_with_conversions_info(
         b.shader, &tib, colormasks, NULL, NULL, &translucent, true, false,
         false, false, true, true, false, &info);
      agx_preprocess_nir(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, 1);

      const unsigned nir_loads =
         count_intrinsics(b.shader, nir_intrinsic_load_local_pixel_agx);
      const unsigned nir_stores =
         count_intrinsics(b.shader, nir_intrinsic_store_local_pixel_agx);
      const bool multi_block =
         exec_list_length(&nir_shader_get_entrypoint(b.shader)->body) > 1;

      struct agx_shader_key backend = {
         .dev.encoding = agx_chip_isa_encoding(mono_chips[c]),
         .dev.chip = mono_chips[c],
         .reserved_preamble = 12,
         .no_preamble = true,
         .fs.nr_samples = 1,
      };
      BITSET_SET(backend.g17p_tile_partitions, tib._offset_B[0]);
      BITSET_SET(backend.g17p_tile_partitions, tib._offset_B[1]);

      struct agx_shader_part part = {0};
      const bool compiled =
         agx_compile_shader_nir(b.shader, &backend, &part) && part.binary;
      ralloc_free(b.shader);

      unsigned bin_loads = 0, bin_stores = 0;
      if (compiled) {
         const bool agx3b = backend.dev.encoding == AGX_ISA_ENCODING_AGX3B;
         const uint8_t *code =
            (const uint8_t *)part.binary + part.info.main_offset;
         for (unsigned at = 0; at < part.info.main_size;) {
            const char *name = NULL;
            const unsigned left = part.info.main_size - at;
            const signed length = agx3b
                                     ? agx3b_instr_length(code + at, left, &name)
                                     : agx3c_instr_length(code + at, left, &name);
            if (length <= 0) {
               bin_loads = ~0u;
               break;
            }
            if (name && !strncmp(name, "lldcol", 6))
               bin_loads++;
            else if (name && !strncmp(name, "lstcol", 6))
               bin_stores++;
            at += (unsigned)length;
         }
      }
      free(part.binary);

      if (!compiled || !multi_block || !translucent ||
          info.outputs_written != 0x1 || !info.has_unwritten_rt ||
          info.translucent_other || nir_loads != 0 || nir_stores != 1 ||
          bin_loads != 0 || bin_stores != 1) {
         fprintf(stderr,
                 "1x multi-block kept test failed (%s): compiled=%u multi=%u "
                 "translucent=%u written=0x%x unw=%u other=%u nir=%u/%u "
                 "bin=%u/%u\n",
                 agx_chip_name(mono_chips[c]), compiled, multi_block,
                 translucent, info.outputs_written, info.has_unwritten_rt,
                 info.translucent_other, nir_loads, nir_stores, bin_loads,
                 bin_stores);
         return false;
      }
   }

   return true;
}

int
main(void)
{
   if (!test_agx3_16bit_tilebuffer_lowering() || !test_kept_beside_memory() ||
       !test_kept_samples() || !test_all_kept() ||
       !test_sample_shaded_classes() || !test_1x_kept_and_noop_blend())
      return 1;

   if (!test_r11g11b10_mrt_layout())
      return 1;

   if (!test_bgrx8_mrt_eot_selectors())
      return 1;

   if (!test_g18g_rgb565_msaa_epilogs())
      return 1;

   if (!test_g18g_kept_targets())
      return 1;

   if (!test_g18g_mrt_epilog_tile_budget())
      return 1;

   if (!test_agx3_spilled_mrt_16bit_epilog())
      return 1;

   if (!test_g18g_msaa_native_spills())
      return 1;

   if (!test_agx3_image_store_widening())
      return 1;

   if (!test_wboit_background_clear())
      return 1;


   if (!test_wide_rgba8_epilog(4, 0xf, 7) ||
       !test_wide_rgba8_epilog(8, 0xff, 7))
      return 1;
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_sparse_mrt_oracles); ++i) {
      if (!test_wide_rgba8_epilog(8, g17p_sparse_mrt_oracles[i].target_mask,
                                 g17p_sparse_mrt_oracles[i].partition_mask))
         return 1;
   }

   /* No background case here. The wide-MRT class protocol is witnessed on
    * Apple's FRAGMENT programs; its BG constructors keep the ascending,
    * transaction-free shape, and agx3_g17p_rt0_bg_program_generate()'s loader
    * descriptor is built for that. Compiling a clear with the transaction
    * aborts KHR-GL30.draw_buffers.draw_buffers_1 on hardware at "background
    * Ioto program". */

   nir_builder mb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P MRT main");
   nir_store_output(&mb, nir_imm_vec4(&mb, 0.75f, 0.5f, 0.25f, 1.0f),
                    nir_imm_int(&mb, 0), .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .src_type = nir_type_float32);
   nir_store_output(&mb, nir_imm_float(&mb, 0.5f), nir_imm_int(&mb, 0),
                    .write_mask = 0x1,
                    .io_semantics.location = FRAG_RESULT_DATA1,
                    .src_type = nir_type_float32);
   mb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0) |
                                     BITFIELD64_BIT(FRAG_RESULT_DATA1);
   struct agx_fs_epilog_link_info actual_link = {0};
   agx_nir_lower_fs_output_to_epilog_g17p(mb.shader, &actual_link);
   agx_preprocess_nir(mb.shader);
   struct agx_shader_key main_key = {
      .dev.encoding = AGX_ISA_ENCODING_AGX3B,
      .no_stop = true,
      .no_preamble = true,
      .promote_constants = true,
      .promote_textures = true,
   };
   struct agx_shader_part main_part = {0};
   if (!agx_compile_shader_nir(mb.shader, &main_key, &main_part)) {
      fprintf(stderr, "G17P RGBA16F+R8 MRT main did not compile\n");
      return 1;
   }
   if (actual_link.loc_written != 3 || actual_link.size_32 != 3 ||
       actual_link.loc0_w_1) {
      fprintf(stderr, "G17P MRT main did not preserve the full export ABI\n");
      return 1;
   }

   struct agx_shader_part vkquake_part = {0};
   const bool vkquake_ok =
      compile_vkquake_mboit_epilog(&actual_link, &vkquake_part) &&
      vkquake_part.binary && vkquake_part.info.main_offset == 0 &&
      vkquake_part.info.main_size == vkquake_part.info.binary_size &&
      vkquake_part.info.agx3_colour_link.entry_emitted &&
      vkquake_part.info.agx3_colour_link.straight_line &&
      vkquake_part.info.agx3_colour_link.colour_classes == 3 &&
      vkquake_part.info.agx3_colour_link.entry_offset == 0;
   if (!vkquake_ok) {
      fprintf(stderr,
              "G17P vkQuake MBOIT epilog did not preserve one transaction\n");
      return 1;
   }
   /* Full post-RA oracle for the exact vkQuake blend state.  Its partition
    * fences and tile-op order match the clean-room native witness cited in
    * agx3_pack_binary.c, while the complete byte string also keeps both MRT
    * payloads live through the descending stores. RT0's RGBA16F additive
    * blend reads the loaded half channels directly through native mixed-width
    * f32+f16 adds, the last of which takes the clamp as its own saturate,
    * and the second payload is produced directly in its store registers so
    * the second LSTCOL reads r6 without IADD payload copies. */
   static const uint8_t expected_vkquake_coalesced[] = {
      0x87,0x02,0x54,0x00,0x06,0x00,0x87,0x02,0x54,0x20,
      0x08,0x00,0x67,0x06,0x54,0x00,0x00,0x04,0x01,0xc2,
      0x02,0x00,0x00,0x00,0x87,0x02,0x54,0x08,0x08,0x00,
      0x67,0x06,0x54,0x04,0x00,0x00,0x01,0x8e,0x02,0x00,
      0x00,0x00,0x19,0x09,0x3c,0x04,0x00,0xc0,0x29,0x0b,
      0x3c,0x04,0x10,0x00,0x49,0x0d,0x3c,0x06,0x00,0x00,
      0x39,0x0f,0x3c,0x06,0x10,0x00,0x61,0x03,0x1c,0x81,
      0x00,0x02,0x61,0x05,0x1c,0x81,0x04,0x02,0x71,0x09,
      0x1c,0x81,0x00,0x02,0x71,0x07,0x1c,0x81,0x04,0x02,
      0x19,0xb1,0x14,0x11,0x81,0x08,0x00,0x02,0x17,0x04,
      0x54,0x00,0x01,0x00,0x14,0x6a,0x09,0x03,0x19,0x01,
      0x97,0x04,0x54,0x00,0x02,0x00,0x02,0x10,0x44,0xc0,
      0x87,0x02,0x54,0x10,0x08,0x00,0xe7,0x06,0x54,0x00,
      0x00,0x04,0x01,0x42,0x00,0x00,0x00,0x00,0x07,0x02,
      0x54,0x30,0x00,0x00,0x87,0x02,0x54,0x04,0x08,0x00,
      0xe7,0x06,0x54,0x0c,0x00,0x00,0x01,0x0e,0x00,0x00,
      0x00,0x00,0x07,0x02,0x54,0x0c,0x02,0x00,0x0e,0x00,
      0x00,0x00,
   };
   const uint8_t *vkquake_expected = expected_vkquake_coalesced;
   const size_t vkquake_expected_size = sizeof(expected_vkquake_coalesced);
   if (vkquake_part.info.main_size != vkquake_expected_size ||
       memcmp((uint8_t *)vkquake_part.binary + vkquake_part.info.main_offset,
              vkquake_expected, vkquake_expected_size)) {
      fprintf(stderr, "G17P vkQuake phased MRT bytes changed size=%u bytes=",
              vkquake_part.info.main_size);
      for (unsigned i = 0; i < vkquake_part.info.main_size; ++i)
         fprintf(stderr, "%02x", ((uint8_t *)vkquake_part.binary +
                                   vkquake_part.info.main_offset)[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(vkquake_part.binary);

   /* 0.5 is used twice and takes the first constant uniform; the other
    * constants follow in first-use order (0.75, 0.25, 1.0). */
   static const uint8_t expected_main[] = {
      0x4b,0x02,0x01,0x08,0x5b,0x00,0x01,0x08,0x6b,0x04,
      0x01,0x08,0x7b,0x06,0x01,0x08,0x8b,0x00,0x01,0x08,
   };
   if (main_part.info.main_size != sizeof(expected_main) ||
       memcmp((uint8_t *)main_part.binary + main_part.info.main_offset,
              expected_main, sizeof(expected_main)) != 0) {
      fprintf(stderr, "G17P MRT main did not keep distinct RT0/RT1 exports\n");
      return 1;
   }

   struct agx_shader_part part = {0};
   const bool compiled = compile_epilog(&actual_link, PIPE_FORMAT_R8_UNORM,
                                        false, true, &part);
   const bool ok = compiled &&
                   part.info.agx3_colour_link.entry_emitted &&
                   part.info.agx3_colour_link.straight_line &&
                   part.info.agx3_colour_link.colour_classes == 3 &&
                   part.info.agx3_colour_link.entry_offset == 32 &&
                   part.info.main_offset == 0 &&
                   part.info.main_size == part.info.binary_size;
   if (!ok)
      fprintf(stderr,
              "G17P RGBA16F+R8 MRT epilog did not compile "
              "(compiled=%u entry=%u straight=%u classes=%u off=%u "
              "main_off=%u main_sz=%u bin_sz=%u)\n",
              compiled, part.info.agx3_colour_link.entry_emitted,
              part.info.agx3_colour_link.straight_line,
              part.info.agx3_colour_link.colour_classes,
              part.info.agx3_colour_link.entry_offset, part.info.main_offset,
              part.info.main_size, part.info.binary_size);
   static const uint8_t expected_epilog[] = {
      0x01,0x09,0x1c,0x81,0x00,0x02,0x01,0x0b,0x1c,0x81,
      0x04,0x02,0x11,0x0d,0x1c,0x81,0x00,0x02,0x11,0x0f,
      0x1c,0x81,0x04,0x02,0x29,0x11,0x1c,0x81,0x01,0x02,
      0x00,0x02,0x87,0x02,0x54,0x00,0x06,0x00,0x87,0x02,
      0x54,0x20,0x08,0x00,0x67,0x06,0x54,0x06,0x00,0x04,
      0x01,0xc2,0x02,0x00,0x00,0x00,0x17,0x04,0x56,0x06,
      0x01,0x0c,0x14,0x6a,0x29,0x07,0x18,0x05,0x97,0x04,
      0x54,0x04,0x02,0x08,0x02,0x10,0x44,0xc0,0x87,0x02,
      0x54,0x10,0x08,0x00,0xe7,0x06,0x54,0x04,0x00,0x04,
      0x01,0x42,0x00,0x00,0x00,0x00,0x07,0x02,0x54,0x30,
      0x00,0x00,0x87,0x02,0x54,0x0c,0x08,0x00,0xe7,0x06,
      0x54,0x00,0x00,0x00,0x01,0x0e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,0x0e,0x00,0x00,0x00,
   };
   uint8_t entry[AGX3_PIXEL_MAX_LENGTH] = {0};
   uint8_t entry_size = 0;
   static const uint8_t stop[] = {0x0e, 0x00, 0x00, 0x00};
   if (ok &&
       (!agx3_pixel_colour_entry(AGX_ISA_ENCODING_AGX3B, entry,
                                 &entry_size) ||
        entry_size != AGX3_PIXEL_MAX_LENGTH ||
        memcmp((uint8_t *)part.binary + part.info.main_offset +
                  part.info.agx3_colour_link.entry_offset,
               entry, entry_size) != 0 ||
        memcmp((uint8_t *)part.binary + part.info.main_offset +
                  part.info.main_size - sizeof(stop),
               stop, sizeof(stop)) != 0)) {
      fprintf(stderr, "G17P MRT epilog entry/stop ABI changed\n");
      return 1;
   }
   if (ok && (part.info.main_size != sizeof(expected_epilog) ||
              memcmp((uint8_t *)part.binary + part.info.main_offset,
                     expected_epilog, sizeof(expected_epilog)) != 0)) {
      fprintf(stderr, "G17P MRT epilog bytes changed size=%u bytes=",
              part.info.main_size);
      for (unsigned i = 0; i < part.info.main_size; ++i)
         fprintf(stderr, "%02x", ((uint8_t *)part.binary +
                                   part.info.main_offset)[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(part.binary);

   memset(&part, 0, sizeof(part));
   if (!compile_rgba8_mrt_epilog(&actual_link,
                                 PIPE_FORMAT_R8G8B8A8_UNORM, false, &part)) {
      fprintf(stderr, "G17P two-RGBA8 MRT did not compile\n");
      return 1;
   }
   static const uint8_t expected_rgba8_mrt[] = {
      0x97,0x0c,0x54,0x00,0x02,0x10,0x2a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x01,0x02,0x18,0x3a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x02,0x02,0x20,0x4a,0x54,0x44,0xc2,
      0x97,0x04,0x54,0x03,0x02,0x28,0x5a,0x54,0x44,0xc2,
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x02,0x00,0x02,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   static const uint8_t apple_transaction[] = {
      0x87,0x02,0x54,0x00,0x06,0x00,
      0x87,0x02,0x54,0x30,0x08,0x00,
      0xe7,0x06,0x54,0x02,0x00,0x02,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x30,0x00,0x00,
      0x87,0x02,0x54,0x0c,0x08,0x00,
      0xe7,0x06,0x54,0x00,0x00,0x00,0x01,0x4e,0x00,0x00,0x00,0x00,
      0x07,0x02,0x54,0x0c,0x02,0x00,
      0x0e,0x00,0x00,0x00,
   };
   const uint8_t *rgba8_code =
      (uint8_t *)part.binary + part.info.main_offset;
   if (part.info.main_size != sizeof(expected_rgba8_mrt) ||
       memcmp(rgba8_code, expected_rgba8_mrt,
              sizeof(expected_rgba8_mrt)) ||
       !part.info.agx3_colour_link.entry_emitted ||
       !part.info.agx3_colour_link.straight_line ||
       part.info.agx3_colour_link.colour_classes != 3 ||
       part.info.agx3_colour_link.entry_offset != 40 ||
       memcmp(rgba8_code + 40, apple_transaction,
              sizeof(apple_transaction))) {
      fprintf(stderr, "G17P two-RGBA8 MRT transaction changed size=%u bytes=",
              part.info.main_size);
      for (unsigned i = 0; i < part.info.main_size; ++i)
         fprintf(stderr, "%02x", rgba8_code[i]);
      fputc('\n', stderr);
      return 1;
   }
   free(part.binary);

   free(main_part.binary);
   ralloc_free(mb.shader);
   return ok ? 0 : 1;
}
