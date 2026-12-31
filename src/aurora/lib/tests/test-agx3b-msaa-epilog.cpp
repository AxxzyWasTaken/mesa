/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include <array>
#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "agx_tilebuffer.h"
#include "agx_linker.h"
#include "agx_ppp_hal200_graphics_core.h"
#include "util/u_debug.h"
extern "C" {
#include "agx_ppp_hal300_graphics_core.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_debug.h"
extern "C" {
#include "aurora/compiler/agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
}
}


class G17PMSAAEpilog : public ::testing::Test {
 protected:
   G17PMSAAEpilog() { glsl_type_singleton_init_or_ref(); }
   ~G17PMSAAEpilog() { glsl_type_singleton_decref(); }
};

TEST_F(G17PMSAAEpilog, SharedEdgeTriangleMerging)
{
   enum Input {
      Constant, Pixel, ExplicitLod, Derivative, ImplicitLod, Quad, Primitive,
      Smooth, Facing, Helper, Coverage, LiveMask, MemoryWrite
   };
   for (Input input : {Constant, Pixel, ExplicitLod, Derivative, ImplicitLod,
                       Quad, Primitive, Smooth, Facing, Helper, Coverage,
                       LiveMask, MemoryWrite}) {
      SCOPED_TRACE(input);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "shared edge");
      nir_def *xy = nir_u2f32(&b, nir_load_pixel_coord(&b));
      nir_def *x = nir_channel(&b, xy, 0);
      switch (input) {
      case Constant:
         x = nir_imm_float(&b, 0.5);
         break;
      case Pixel:
         x = nir_fmul(&b, x, x);
         break;
      case Derivative:
         x = nir_ddx(&b, nir_fmul(&b, x, x));
         break;
      case ExplicitLod:
      case ImplicitLod: {
         bool lod = input == ExplicitLod;
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, lod ? 2 : 1);
         tex->op = lod ? nir_texop_txl : nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, xy);
         if (lod)
            tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                              nir_imm_float(&b, 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         x = nir_channel(&b, &tex->def, 0);
         break;
      }
      case Quad:
         x = nir_quad_swap_horizontal(&b, x);
         break;
      case Primitive: {
         nir_def *cf = nir_load_coefficients_agx(
            &b, nir_imm_int(&b, 0),
            .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID,
                             .num_slots = 1},
            .interp_mode = INTERP_MODE_FLAT);
         x = nir_u2f32(&b, nir_channel(&b, cf, 2));
         break;
      }
      case Smooth: {
         nir_def *bary = nir_load_barycentric_pixel(
            &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
         x = nir_load_interpolated_input(
            &b, 1, 32, bary, nir_imm_int(&b, 0),
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         break;
      }
      case Facing:
         x = nir_b2f32(&b, nir_load_front_face(&b, 1));
         break;
      case Helper:
         x = nir_b2f32(&b, nir_load_helper_invocation(&b, 1));
         break;
      case Coverage:
         x = nir_u2f32(&b, nir_load_sample_mask_in(&b));
         break;
      case LiveMask:
         x = nir_u2f32(&b, nir_u2u16(&b, nir_load_sample_mask(&b)));
         break;
      case MemoryWrite:
         b.shader->info.fs.early_fragment_tests = true;
         nir_store_global(&b, x, nir_imm_int64(&b, 0x1000), .align_mul = 4);
         break;
      }

      nir_store_output(&b, nir_vec4(&b, x, x, x, x), nir_imm_int(&b, 0),
                       .write_mask = 15, .src_type = nir_type_float32,
                       .io_semantics = {.location = FRAG_RESULT_DATA0,
                                        .num_slots = 1});
      b.shader->info.io_lowered = true;
      nir_shader_gather_info(b.shader, b.impl);
      agx_preprocess_nir_g17p(b.shader);
      agx_nir_lower_discard_zs_emit(b.shader);
      agx_fs_epilog_link_info link = {};
      agx_nir_lower_fs_output_to_epilog_g17p(b.shader, &link);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.no_stop = true;
      key.fs.nr_samples = 4;
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();

      agx_linked_shader linked = {};
      linked.msaa_tri_merge_safe = part.info.msaa_tri_merge_safe;
      agx_ppp_hal200_fragment_control_fields fields = {};
      fields.shader_tri_merge_disable = part.info.needs_quad_derivatives;
      fields.coverage_tri_merge_disable =
         agx_hal200_msaa_tri_merge_disable(4, &linked, &link);
      EXPECT_FALSE(agx_hal200_msaa_tri_merge_disable(1, &linked, &link));
      uint32_t primary, secondary;
      ASSERT_TRUE(agx_ppp_hal200_fragment_controls_pack(
         AGX_CHIP_G17P, &fields, 0, 0, &primary, &secondary));
      bool invariant = input == Constant || input == Pixel || input == ExplicitLod;
      EXPECT_EQ(part.info.msaa_tri_merge_safe, invariant);
      EXPECT_EQ(bool(secondary & BITFIELD_BIT(26)), !invariant);
      EXPECT_EQ(part.info.needs_quad_derivatives,
                input == Derivative || input == ImplicitLod);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(G17PMSAAEpilog, SharedEdgeTriangleMergingHal300AndAgx2)
{
   for (enum agx_chip chip : {AGX_CHIP_G17G, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      struct agx_ppp_hal300_graphics_fields base = {};
      base.fragment_program = UINT64_C(0x10000170700);
      base.object_type = agx_ppp_hal300_graphics_fields::AGX_PPP_HAL300_TRIANGLES;
      base.viewport_count = 1;
      base.uvs_words = 4;

      agx_linked_shader linked = {};
      agx_fs_epilog_link_info link = {};

      /* Single-sample never disables triangle merging via the MSAA guard. */
      linked.msaa_tri_merge_safe = false;
      base.disable_tri_merging = agx_msaa_tri_merge_disable(1, &linked, &link);
      EXPECT_FALSE(base.disable_tri_merging);
      struct agx_ppp_hal300_graphics_core out = {};
      ASSERT_TRUE(agx_ppp_hal300_graphics_core_pack(chip, &base, &out));
      const uint8_t *isp = out.bytes + out.offsets[5] + 4;
      uint32_t word = isp[0] | ((uint32_t)isp[1] << 8) |
                      ((uint32_t)isp[2] << 16) | ((uint32_t)isp[3] << 24);
      EXPECT_EQ(word & 0x04000000u, 0u);

      /* Multisample with non-invariant varying/primitive state disables it. */
      base.disable_tri_merging = agx_msaa_tri_merge_disable(4, &linked, &link);
      EXPECT_TRUE(base.disable_tri_merging);
      ASSERT_TRUE(agx_ppp_hal300_graphics_core_pack(chip, &base, &out));
      isp = out.bytes + out.offsets[5] + 4;
      word = isp[0] | ((uint32_t)isp[1] << 8) |
             ((uint32_t)isp[2] << 16) | ((uint32_t)isp[3] << 24);
      EXPECT_NE(word & 0x04000000u, 0u);

      /* Invariant multisample shaders keep triangle merging unless sample
       * shading or Z/S export forces per-primitive shading. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "hal300 msaa merge");
         nir_def *c = nir_imm_float(&b, 0.5f);
         nir_store_output(&b, nir_vec4(&b, c, c, c, c), nir_imm_int(&b, 0),
                          .write_mask = 15, .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0,
                                           .num_slots = 1});
         b.shader->info.io_lowered = true;
         nir_shader_gather_info(b.shader, b.impl);
         if (agx_chip_is_agx3d(chip))
            agx_preprocess_nir_g18g(b.shader);
         else
            agx_preprocess_nir_m5_chip(b.shader, chip);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_fs_epilog_link_info elink = {};
         agx_nir_lower_fs_output_to_epilog_for_device(b.shader, chip, &elink);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.no_stop = true;
         key.fs.nr_samples = 4;
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         EXPECT_TRUE(part.info.msaa_tri_merge_safe);
         linked.msaa_tri_merge_safe = part.info.msaa_tri_merge_safe;
         free(part.binary);
         ralloc_free(b.shader);
      }
      base.disable_tri_merging = agx_msaa_tri_merge_disable(4, &linked, &link);
      EXPECT_FALSE(base.disable_tri_merging);
      ASSERT_TRUE(agx_ppp_hal300_graphics_core_pack(chip, &base, &out));
      isp = out.bytes + out.offsets[5] + 4;
      word = isp[0] | ((uint32_t)isp[1] << 8) |
             ((uint32_t)isp[2] << 16) | ((uint32_t)isp[3] << 24);
      EXPECT_EQ(word & 0x04000000u, 0u);

      for (int reason = 0; reason < 3; ++reason) {
         agx_fs_epilog_link_info forced = {};
         forced.sample_shading = reason == 0;
         forced.write_z = reason == 1;
         forced.write_s = reason == 2;
         base.disable_tri_merging =
            agx_msaa_tri_merge_disable(4, &linked, &forced);
         EXPECT_TRUE(base.disable_tri_merging);
         ASSERT_TRUE(agx_ppp_hal300_graphics_core_pack(chip, &base, &out));
         isp = out.bytes + out.offsets[5] + 4;
         word = isp[0] | ((uint32_t)isp[1] << 8) |
                ((uint32_t)isp[2] << 16) | ((uint32_t)isp[3] << 24);
         EXPECT_NE(word & 0x04000000u, 0u);
      }
   }

   /* AGX2 merges the MSAA disable bit into FRAGMENT_CONTROL word 0 bit 26. */
   agx_linked_shader linked = {};
   agx_fs_epilog_link_info link = {};
   struct AGX_FRAGMENT_CONTROL cfg_1x = {}, cfg_4x = {};
   cfg_1x.disable_tri_merging = agx_msaa_tri_merge_disable(1, &linked, &link);
   cfg_4x.disable_tri_merging = agx_msaa_tri_merge_disable(4, &linked, &link);
   struct agx_fragment_control_packed fc_1x = {}, fc_4x = {};
   AGX_FRAGMENT_CONTROL_pack(fc_1x.opaque, &cfg_1x);
   AGX_FRAGMENT_CONTROL_pack(fc_4x.opaque, &cfg_4x);
   EXPECT_EQ(fc_1x.opaque[0] & BITFIELD_BIT(26), 0u);
   EXPECT_NE(fc_4x.opaque[0] & BITFIELD_BIT(26), 0u);
}

TEST_F(G17PMSAAEpilog, SharedEdgeColourEpilog)
{
   agx_fs_epilog_key fs = {};
   fs.nr_samples = 4;
   fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
   fs.max_bytes_per_tile = 32768;
   fs.max_samples_per_tile = 2048;
   fs.link.loc_written = 1;
   fs.link.size_32 = 1;
   fs.link.colour_comps = 15;
   fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   fs.blend.rt[0].colormask = 15;
   enum Mode { Replace, Add, FramebufferFetch };
   for (bool gallium : {false, true}) {
      SCOPED_TRACE(gallium);
      for (Mode mode : {Replace, Add, FramebufferFetch}) {
         SCOPED_TRACE(mode);
         const auto dst =
            mode == Replace ? PIPE_BLENDFACTOR_ZERO : PIPE_BLENDFACTOR_ONE;
         fs.blend.rt[0].mode = agx_pack_blend_standard(
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, dst,
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, dst);
         agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "shared edge epilog");
         if (gallium) {
            agx_nir_fs_epilog(&b, &fs);
            agx_nir_lower_g17p_tile_samples(b.shader, 4);
         } else {
            agx_nir_fs_epilog_g17p(&b, &fs);
         }
         agx_preprocess_nir(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, 4);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = AGX_CHIP_G17P;
         key.no_preamble = true;
         key.secondary = true;
         key.fs.nr_samples = 4;
         key.fs.generated_blend = mode != FramebufferFetch;
         BITSET_SET(key.g17p_tile_partitions, 0);
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         agx_linked_shader linked = {};
         linked.msaa_tri_merge_safe = part.info.msaa_tri_merge_safe;
         EXPECT_EQ(part.info.reads_tib, mode != Replace);
         EXPECT_EQ(agx_hal200_msaa_tri_merge_disable(4, &linked, &fs.link),
                   mode == FramebufferFetch);
         fs.link.write_z = true;
         EXPECT_TRUE(agx_hal200_msaa_tri_merge_disable(4, &linked, &fs.link));
         fs.link.write_z = false;
         fs.link.write_s = true;
         EXPECT_TRUE(agx_hal200_msaa_tri_merge_disable(4, &linked, &fs.link));
         fs.link.write_s = false;
         fs.link.sample_shading = true;
         EXPECT_TRUE(agx_hal200_msaa_tri_merge_disable(4, &linked, &fs.link));
         fs.link.sample_shading = false;

         /* A destination read must not supply a different sample's store. */
         if (mode == Add) {
            ASSERT_TRUE(agx_nir_msaa_tri_merge_safe(b.shader, true));
            nir_def *first = nullptr;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  auto *io = nir_instr_as_intrinsic(instr);
                  if (io->intrinsic != nir_intrinsic_store_local_pixel_agx)
                     continue;
                  if (!first)
                     first = io->src[0].ssa;
                  else
                     nir_src_rewrite(&io->src[0], first);
               }
            }
            ASSERT_NE(first, nullptr);
            EXPECT_FALSE(agx_nir_msaa_tri_merge_safe(b.shader, true));
         }
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(G17PMSAAEpilog, M5SampleAlphaCoveragePrecedesAllColourStores)
{
   for (unsigned samples : {2u, 4u, 8u}) {
      SCOPED_TRACE(samples);
      agx_fs_epilog_key fs = {};
      fs.nr_samples = samples;
      fs.max_sample_size_B = 248;
      fs.max_bytes_per_tile = 65536;
      fs.max_samples_per_tile = 2048;
      fs.link.loc_written = 1;
      fs.link.size_32 = 1;
      fs.link.colour_comps = 15;
      fs.link.sample_shading = true;
      fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fs.remap[0] = 0;
      fs.blend.rt[0].colormask = 15;
      fs.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      fs.blend.alpha_to_coverage = true;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17S, &fs);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "M5 sample alpha coverage");
      agx_nir_fs_epilog_g17p(&b, &fs);
      agx_preprocess_nir(b.shader);
      nir_validate_shader(b.shader, "M5 sample alpha coverage ordering");

      unsigned updates = 0, stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_sample_mask_agx) {
               EXPECT_EQ(stores, 0u);
               EXPECT_EQ(block->cf_node.parent, &b.impl->cf_node);
               updates++;
            }
            if (in->intrinsic == nir_intrinsic_store_local_pixel_agx)
               stores++;
         }
      }
      EXPECT_EQ(updates, 1u);
      EXPECT_EQ(stores, samples);
      ralloc_free(b.shader);
   }
}

/* Two testing updates lose depth samples and can hang G17P, so an epilog must
 * not update coverage again after a main part that applied alpha-to-coverage. */
TEST_F(G17PMSAAEpilog, AlphaCoverageInMainLeavesNoUpdateInTheEpilog)
{
   for (bool a2c_in_main : {false, true}) {
      SCOPED_TRACE(a2c_in_main);
      agx_fs_epilog_key fs = {};
      fs.nr_samples = 2;
      fs.max_sample_size_B = 248;
      fs.max_bytes_per_tile = 65536;
      fs.max_samples_per_tile = 2048;
      fs.link.loc_written = 1;
      fs.link.size_32 = 1;
      fs.link.colour_comps = 15;
      fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fs.remap[0] = 0;
      fs.blend.rt[0].colormask = 15;
      fs.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      fs.blend.alpha_to_coverage = true;
      fs.a2c_in_main = a2c_in_main;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P alpha coverage");
      agx_nir_fs_epilog_g17p(&b, &fs);
      nir_validate_shader(b.shader, "G17P alpha coverage epilog");

      unsigned updates = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            updates += instr->type == nir_instr_type_intrinsic &&
                       (nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_sample_mask_agx ||
                        nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_demote_samples);
         }
      }
      EXPECT_EQ(updates != 0, !a2c_in_main);
      ralloc_free(b.shader);
   }
}

TEST_F(G17PMSAAEpilog, ForceEarlyAppliesApiMaskBeforeSampleCounting)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (unsigned samples : {2u, 4u, 8u}) {
         for (bool early : {false, true}) {
            for (bool sample_shading : {false, true}) {
               for (unsigned mask : {0u, 0xaau, 0xffu}) {
                  SCOPED_TRACE(::testing::Message() << chip << ", " << samples
                     << " samples, early=" << early << ", shading="
                     << sample_shading << ", mask=" << mask);
                  nir_builder b = nir_builder_init_simple_shader(
                     MESA_SHADER_FRAGMENT, &agx_nir_options, "forced early API mask");
                  b.shader->info.fs.early_fragment_tests = early;
                  b.shader->info.fs.uses_sample_shading = sample_shading;
                  b.shader->info.fs.uses_discard = true;
                  nir_intrinsic_instr *first = nir_sample_mask_agx(
                     &b, nir_imm_intN_t(&b, 0xff, 16),
                     nir_imm_intN_t(&b, 0xff, 16));
                  nir_intrinsic_instr *last = nir_sample_mask_agx(
                     &b, nir_imm_intN_t(&b, 0xff, 16),
                     nir_imm_intN_t(&b, 0, 16));
                  const bool changed = early && agx_chip_agx3_path(chip);
                  EXPECT_EQ(agx_nir_apply_api_mask_to_force_early(b.shader, chip),
                            changed);
                  unsigned api_loads = 0;
                  nir_foreach_block(block, b.impl) {
                     nir_foreach_instr_safe(instr, block) {
                        if (instr->type != nir_instr_type_intrinsic)
                           continue;
                        nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                        if (in->intrinsic != nir_intrinsic_load_api_sample_mask_agx)
                           continue;
                        api_loads++;
                        b.cursor = nir_before_instr(instr);
                        nir_def_replace(&in->def, nir_imm_intN_t(
                           &b, mask & BITFIELD_MASK(samples), in->def.bit_size));
                     }
                  }
                  EXPECT_EQ(api_loads, changed ? 1u : 0u);
                  nir_opt_constant_folding(b.shader);
                  EXPECT_EQ(nir_src_as_uint(first->src[0]), 0xffu);
                  EXPECT_EQ(nir_src_as_uint(first->src[1]),
                            changed ? (mask & BITFIELD_MASK(samples)) : 0xffu);
                  EXPECT_EQ(nir_src_as_uint(last->src[0]), 0xffu);
                  EXPECT_EQ(nir_src_as_uint(last->src[1]), 0u);
                  nir_validate_shader(b.shader, "forced early API mask");
                  ralloc_free(b.shader);
               }
            }
         }
      }
   }
}

TEST_F(G17PMSAAEpilog, PerSampleColourImportsCompile)
{
   for (unsigned samples : {2u, 4u}) {
      for (unsigned targets : {1u, 4u}) {
         for (bool blend : {false, true}) {
            for (bool depth : {false, true}) {
               for (unsigned mask : {1u, 5u, 15u}) {
                  SCOPED_TRACE(::testing::Message() << samples << " samples, "
                     << targets << " targets, blend=" << blend << " depth="
                     << depth << " mask=" << mask);
                  agx_fs_epilog_key fs = {};
                  fs.nr_samples = samples;
                  fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
                  fs.max_bytes_per_tile = 32768;
                  fs.max_samples_per_tile = 2048;
                  fs.link.loc_written = (uint8_t)BITFIELD_MASK(targets);
                  fs.link.size_32 = (uint8_t)BITFIELD_MASK(targets);
                  fs.link.colour_comps = BITFIELD_MASK(4 * targets);
                  fs.link.sample_shading = true;
                  fs.link.write_z = depth;
                  fs.defer_api_sample_mask = true;
                  fs.api_sample_mask = mask & BITFIELD_MASK(samples);
                  agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);
                  for (unsigned rt = 0; rt < targets; ++rt) {
                     fs.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
                     fs.remap[rt] = rt;
                     fs.blend.rt[rt].colormask = 0xf;
                     fs.blend.rt[rt].mode = agx_pack_blend_standard(
                        PIPE_BLEND_ADD, blend ? PIPE_BLENDFACTOR_SRC_ALPHA : PIPE_BLENDFACTOR_ONE,
                        blend ? PIPE_BLENDFACTOR_INV_SRC_ALPHA : PIPE_BLENDFACTOR_ZERO,
                        PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
                  }
                  nir_builder b = nir_builder_init_simple_shader(
                     MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P sample epilog");
                  agx_nir_fs_epilog_g17p(&b, &fs);
                  agx_preprocess_nir(b.shader);
                  agx_nir_lower_g17p_tile_samples(b.shader, samples);
                  agx_shader_key key = {};
                  key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
                  key.dev.chip = AGX_CHIP_G17P;
                  key.no_preamble = true;
                  key.secondary = true;
                  key.fs.nr_samples = samples;
                  for (unsigned rt = 0; rt < targets; ++rt)
                     BITSET_SET(key.g17p_tile_partitions, 4 * rt);
                  agx_shader_part part = {};
                  EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << agx_last_compile_refusal();
                  free(part.binary);
                  ralloc_free(b.shader);
               }
            }
         }
      }
   }
}

TEST_F(G17PMSAAEpilog, PerSampleMainExportsCompile)
{
   for (unsigned samples : {2u, 4u}) {
      for (unsigned targets : {1u, 4u, 8u}) {
         for (unsigned components : {2u, 4u}) {
            SCOPED_TRACE(::testing::Message() << samples << " samples, "
               << targets << " targets, " << components << " components");
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P sample main");
            b.shader->info.fs.uses_sample_shading = true;
            nir_def *sample = nir_u2f32(&b, nir_load_sample_id(&b));
            nir_def *color = components == 2 ? nir_vec2(&b, sample, sample)
               : nir_vec4(&b, sample, sample, sample, sample);
            for (unsigned rt = 0; rt < targets; ++rt) {
               nir_intrinsic_instr *store =
                  nir_intrinsic_instr_create(b.shader, nir_intrinsic_store_output);
               store->num_components = components;
               store->src[0] = nir_src_for_ssa(color);
               store->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
               nir_intrinsic_set_base(store, rt);
               nir_intrinsic_set_write_mask(store, (1u << components) - 1);
               nir_intrinsic_set_src_type(store, nir_type_float32);
               nir_io_semantics sem = {};
               sem.location = FRAG_RESULT_DATA0 + rt;
               sem.num_slots = 1;
               nir_intrinsic_set_io_semantics(store, sem);
               nir_builder_instr_insert(&b, &store->instr);
               b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
            }
            agx_fs_epilog_link_info link = {};
            agx_nir_lower_fs_output_to_epilog_for_device(b.shader, AGX_CHIP_G17P, &link);
            bool fits = agx_nir_lower_g17p_sample_shading(b.shader, &link, samples);
            if (samples == 4 && targets == 8 && components == 4) {
               EXPECT_FALSE(fits);
               ralloc_free(b.shader);
               continue;
            }
            ASSERT_TRUE(fits);
            EXPECT_TRUE(link.sample_shading);
            EXPECT_FALSE(b.shader->info.fs.uses_sample_shading);
            if (samples == 4 && targets == 8) {
               EXPECT_TRUE(link.packed_colour);
            }
            agx_preprocess_nir(b.shader);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = AGX_CHIP_G17P;
            key.no_preamble = true;
            key.no_stop = true;
            key.fs.nr_samples = samples;
            agx_shader_part part = {};
            EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << agx_last_compile_refusal();
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

/* A sample-shaded main that kills coverage is unrolled per sample, then tests
 * its coverage once: every copy's kill goes into that one update. Kill-only
 * updates of part of a multisampled pixel lose the killed samples' previous
 * contents, and a testing update per copy can stall the GPU beside another
 * context's fragment work. */
TEST_F(G17PMSAAEpilog, PerSampleKillsUseOneCoverageUpdate)
{
   for (unsigned samples : {2u, 4u}) {
      SCOPED_TRACE(samples);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P per-sample kill");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_discard = true;

      /* Odd samples are discarded. */
      nir_def *id = nir_load_sample_id(&b);
      nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0));

      nir_def *value = nir_u2f32(&b, id);
      nir_intrinsic_instr *store =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_store_output);
      store->num_components = 4;
      store->src[0] = nir_src_for_ssa(nir_vec4(&b, value, value, value, value));
      store->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
      nir_intrinsic_set_base(store, 0);
      nir_intrinsic_set_write_mask(store, 15);
      nir_intrinsic_set_src_type(store, nir_type_float32);
      nir_io_semantics sem = {};
      sem.location = FRAG_RESULT_DATA0;
      sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(store, sem);
      nir_builder_instr_insert(&b, &store->instr);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

      /* As both drivers order it: discards to demotes, the unroll, then the
       * coverage lowering. */
      agx_nir_lower_discard_zs_emit(b.shader);
      agx_fs_epilog_link_info link = {};
      agx_nir_lower_fs_output_to_epilog_for_device(b.shader, AGX_CHIP_G17P, &link);
      ASSERT_TRUE(agx_nir_lower_g17p_sample_shading(b.shader, &link, samples));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(agx_nir_lower_sample_mask_one_update(b.shader));
      nir_validate_shader(b.shader, "G17P per-sample kill coverage");

      unsigned testing = 0, kill_only = 0, demotes = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_demote_samples)
                  demotes++;
               if (in->intrinsic != nir_intrinsic_sample_mask_agx)
                  continue;
               if (nir_src_is_const(in->src[1]) && nir_src_as_uint(in->src[1]) == 0)
                  kill_only++;
               else
                  testing++;
            }
         }
      }
      EXPECT_EQ(demotes, 0u);
      EXPECT_EQ(testing, 1u);
      EXPECT_LE(kill_only, 1u);

      /* The drivers bind or fold the update's test selector; here the
       * fragment always tests. */
      nir_shader_intrinsics_pass(
         b.shader,
         [](nir_builder *nb, nir_intrinsic_instr *in, void *) -> bool {
            if (in->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
               return false;
            nb->cursor = nir_before_instr(&in->instr);
            nir_def_replace(&in->def,
                            nir_imm_intN_t(nb, UINT16_MAX, in->def.bit_size));
            return true;
         },
         nir_metadata_control_flow, NULL);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.no_stop = true;
      key.fs.nr_samples = samples;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << agx_last_compile_refusal();
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* M5 unrolls sample-shaded mains like G17P (in its larger register file) and
 * collects the copies' kills into one testing update too, in M5's uniformly
 * selected form: one testing update, a kill-only update at most on the branch
 * where the draw does not test, no demote left, and the result compiles for
 * G17S at 2x and 4x. */
TEST_F(G17PMSAAEpilog, M5PerSampleKillsUseOneTestingUpdate)
{
   /* hk_native_fs_registers() on M5: the whole register file (AGX_NUM_REGS). */
   const unsigned m5_registers = 256;
   for (unsigned samples : {2u, 4u}) {
      SCOPED_TRACE(samples);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "M5 per-sample kill");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_discard = true;

      /* Odd samples are discarded. */
      nir_def *id = nir_load_sample_id(&b);
      nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0));

      nir_def *value = nir_u2f32(&b, id);
      nir_intrinsic_instr *store =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_store_output);
      store->num_components = 4;
      store->src[0] = nir_src_for_ssa(nir_vec4(&b, value, value, value, value));
      store->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
      nir_intrinsic_set_base(store, 0);
      nir_intrinsic_set_write_mask(store, 15);
      nir_intrinsic_set_src_type(store, nir_type_float32);
      nir_io_semantics sem = {};
      sem.location = FRAG_RESULT_DATA0;
      sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(store, sem);
      nir_builder_instr_insert(&b, &store->instr);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

      /* As Honeykrisp orders it on M5: discards to demotes, the unroll, then
       * the coverage lowering. */
      agx_nir_lower_discard_zs_emit(b.shader);
      agx_fs_epilog_link_info link = {};
      agx_nir_lower_fs_output_to_epilog_for_device(b.shader, AGX_CHIP_G17S, &link);
      ASSERT_TRUE(agx_nir_lower_g17p_sample_shading_file(b.shader, &link, samples,
                                                         m5_registers, true));
      nir_opt_constant_folding(b.shader);
      ASSERT_TRUE(agx_nir_lower_sample_mask_one_update_m5(b.shader));
      nir_validate_shader(b.shader, "M5 per-sample kill coverage");

      unsigned testing = 0, kill_only = 0, demotes = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_demote_samples)
                  demotes++;
               if (in->intrinsic != nir_intrinsic_sample_mask_agx)
                  continue;
               if (nir_src_is_const(in->src[1]) && nir_src_as_uint(in->src[1]) == 0)
                  kill_only++;
               else
                  testing++;
            }
         }
      }
      EXPECT_EQ(demotes, 0u);
      EXPECT_EQ(testing, 1u);
      EXPECT_LE(kill_only, 1u);

      /* The drivers bind or fold the update's test selector; here the
       * fragment always tests. */
      nir_shader_intrinsics_pass(
         b.shader,
         [](nir_builder *nb, nir_intrinsic_instr *in, void *) -> bool {
            if (in->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
               return false;
            nb->cursor = nir_before_instr(&in->instr);
            nir_def_replace(&in->def,
                            nir_imm_intN_t(nb, UINT16_MAX, in->def.bit_size));
            return true;
         },
         nir_metadata_control_flow, NULL);

      agx_preprocess_nir(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.no_preamble = true;
      key.secondary = true;
      key.fs.nr_samples = samples;
      BITSET_SET(key.g17p_tile_partitions, 0);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << agx_last_compile_refusal();
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(G17PMSAAEpilog, NativeSpillEpilogsCompile)
{
   for (unsigned samples : {2u, 4u}) {
      for (unsigned targets : {4u, 8u}) {
         for (unsigned variant = 0; variant < 3; ++variant) {
            const bool blend = variant == 1, a2c = variant == 2;
            agx_fs_epilog_key fs = {};
            fs.nr_samples = samples;
            fs.blend.alpha_to_coverage = a2c;
            fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
            fs.max_bytes_per_tile = 32768;
            fs.max_samples_per_tile = 2048;
            fs.native_spills = true;
            fs.emrt_heap_base = 16;
            fs.blend_constant_base = 20;
            fs.link.loc_written = (uint8_t)BITFIELD_MASK(targets);
            fs.link.size_32 = (uint8_t)BITFIELD_MASK(targets);
            fs.link.colour_comps = BITFIELD_MASK(4 * targets);
            fs.link.write_z = true;
            fs.defer_api_sample_mask = true;
            fs.api_sample_mask = 5 & BITFIELD_MASK(samples);
            agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);
            for (unsigned rt = 0; rt < targets; ++rt) {
               fs.rt_formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
               fs.remap[rt] = rt;
               fs.blend.rt[rt].colormask = 0xf;
               fs.blend.rt[rt].mode = agx_pack_blend_standard(
                  PIPE_BLEND_ADD,
                  blend ? PIPE_BLENDFACTOR_CONST_COLOR : PIPE_BLENDFACTOR_ONE,
                  blend ? PIPE_BLENDFACTOR_INV_CONST_COLOR : PIPE_BLENDFACTOR_ZERO,
                  PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
            }
            const agx_tilebuffer_layout tib = agx_build_tilebuffer_layout_with_limits(
               fs.rt_formats, targets, samples, false, fs.max_sample_size_B,
               fs.max_bytes_per_tile, fs.max_samples_per_tile);
            if (!agx_tilebuffer_spills(&tib))
               continue;
            SCOPED_TRACE(::testing::Message() << samples << " samples, "
                         << targets << " targets, blend=" << blend
                         << ", alpha-to-coverage=" << a2c);
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P spilled MRT epilog");
            agx_nir_fs_epilog_g17p(&b, &fs);
            agx_preprocess_nir(b.shader);
            agx_nir_hoist_g17p_zs_writes(b.shader);
            agx_nir_lower_g17p_tile_samples(b.shader, samples);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = AGX_CHIP_G17P;
            key.no_preamble = true;
            key.secondary = true;
            key.g17p_emrt = true;
            for (unsigned rt = 0; rt < targets; ++rt) {
               if (!tib.spilled[rt])
                  BITSET_SET(key.g17p_tile_partitions, tib._offset_B[rt]);
            }
            if (BITSET_COUNT(key.g17p_tile_partitions) < 2)
               BITSET_ZERO(key.g17p_tile_partitions);
            key.fs.nr_samples = samples;
            agx_shader_part part = {};
            EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << agx_last_compile_refusal();
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

/* Transport Fever 3 at 4x: a reloaded multisample pass keeps 8-byte samples
 * (AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE), and its compressed targets
 * stay resident. The written, blended R11G11B10 target spills, and every
 * sample loads and stores the two resident targets the draw does not write
 * (colour-masked, or write-disabled).
 * Those loads must take the native descending order as the stores do. */
TEST_F(G17PMSAAEpilog, SpilledBlendedTargetOrdersResidentLoads)
{
   const enum pipe_format formats[] = {PIPE_FORMAT_R11G11B10_FLOAT,
                                       PIPE_FORMAT_B10G10R10A2_UNORM,
                                       PIPE_FORMAT_R8G8B8A8_UNORM};
   const unsigned blend = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
      PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
      PIPE_BLENDFACTOR_INV_SRC_ALPHA);
   for (unsigned samples : {2u, 4u}) {
      for (bool preserve : {false, true}) {
         SCOPED_TRACE(::testing::Message() << samples << " samples, preserve="
                      << preserve);
         const agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout_with_limits_resident(
               formats, ARRAY_SIZE(formats), samples, false,
               AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE, 32768, 2048,
               BITFIELD_RANGE(1, 2));
         ASSERT_TRUE(tib.spilled[0]);
         agx_fs_epilog_key fs = {};
         fs.nr_samples = samples;
         fs.link.loc_written = 1;
         fs.link.size_32 = 1;
         fs.link.colour_comps = 15;
         agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);
         fs.native_spills = true;
         fs.emrt_heap_base = 476;
         fs.blend_constant_base = 480;
         fs.max_sample_size_B = tib.max_sample_size_B;
         fs.resident_mask = tib.resident_mask;
         fs.max_bytes_per_tile = tib.max_bytes_per_tile;
         fs.max_samples_per_tile = tib.max_samples_per_tile;
         for (unsigned rt = 0; rt < ARRAY_SIZE(formats); ++rt) {
            fs.rt_formats[rt] = formats[rt];
            fs.remap[rt] = rt;
            fs.blend.rt[rt].mode = blend;
            fs.blend.rt[rt].colormask = rt == 0 ? 15 : 0;
            /* hk's form of a write-disabled target. */
            if (rt && preserve) {
               fs.preserve_rt |= BITFIELD_BIT(rt);
               fs.blend.rt[rt].colormask = 15;
               fs.blend.rt[rt].mode = agx_pack_blend_standard(
                  PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
                  PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
            }
         }

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P spilled blend epilog");
         agx_nir_fs_epilog_g17p(&b, &fs);
         agx_preprocess_nir(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
         key.secondary = true;
         key.g17p_emrt = true;
         key.fs.nr_samples = samples;
         const agx_tilebuffer_layout etib = agx_fs_epilog_tilebuffer_layout(&fs);
         for (unsigned rt = 0; rt < ARRAY_SIZE(formats); ++rt) {
            if (!etib.spilled[rt])
               BITSET_SET(key.g17p_tile_partitions, etib._offset_B[rt]);
         }
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(G17PMSAAEpilog, SingleSampleCollapsePreservesHelperCoverage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "single-sample helper check");
   b.shader->info.fs.uses_sample_shading = true;
   nir_def *helper = nir_load_helper_invocation(&b, 1);
   nir_intrinsic_instr *exported =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
   exported->num_components = 1;
   exported->src[0] = nir_src_for_ssa(nir_b2i32(&b, helper));
   nir_intrinsic_set_base(exported, 8);
   nir_builder_instr_insert(&b, &exported->instr);
   ASSERT_TRUE(agx_nir_lower_sample_intrinsics(b.shader, true));
   ASSERT_TRUE(agx_nir_lower_g17p_1x_sample_shading(b.shader));
   EXPECT_FALSE(b.shader->info.fs.uses_sample_shading);
   unsigned active = 0, coverage = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            active += op == nir_intrinsic_load_active_samples_agx;
            coverage += op == nir_intrinsic_load_sample_mask;
         }
      }
   }
   EXPECT_EQ(active, 0u);
   EXPECT_EQ(coverage, 1u);
   ralloc_free(b.shader);
}

TEST_F(G17PMSAAEpilog, DeferredApiMaskGuardsLateHelperWrites)
{
   /* 1. Per-pixel late-test fragment with load_helper_invocation (as emitted
    * by agx_nir_lower_frag_sidefx + nir_lower_is_helper_invocation):
    * load_helper_invocation must become (load_sample_mask & api_mask) == 0 so
    * edge pixels whose covered samples are all masked out by a deferred
    * partial pSampleMask suppress memory writes. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "deferred-api-mask per-pixel");
      nir_def *helper = nir_load_helper_invocation(&b, 1);
      nir_push_if(&b, nir_inot(&b, helper));
      nir_store_global(&b, nir_imm_int(&b, 1),
                       nir_imm_int64(&b, 0x100000000ull), .write_mask = 1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);

      ASSERT_TRUE(agx_nir_apply_api_mask_to_deferred_helper(b.shader));
      nir_validate_shader(b.shader, "after deferred helper mask (per-pixel)");

      unsigned helpers = 0, cov = 0, api = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_load_helper_invocation:
                  helpers++;
                  break;
               case nir_intrinsic_load_sample_mask:
                  cov++;
                  break;
               case nir_intrinsic_load_api_sample_mask_agx:
                  api++;
                  break;
               default:
                  break;
               }
            }
         }
      }
      EXPECT_EQ(helpers, 0u);
      EXPECT_EQ(cov, 1u);
      EXPECT_EQ(api, 1u);

      /* Replace load_api_sample_mask_agx with a uniform preamble load (as
       * hk_lower_uvs_index() does) and verify clean AGX3B compilation across
       * M3, M4 and A18 Pro with zero spills. */
      nir_foreach_function_impl(impl, b.shader) {
         nir_builder lb = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_api_sample_mask_agx)
                  continue;
               lb.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def,
                               nir_load_preamble(&lb, 1, 16, .base = 0));
            }
         }
      }
      for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
         for (unsigned samples : {2u, 4u}) {
            nir_shader *clone = nir_shader_clone(NULL, b.shader);
            clone->info.io_lowered = true;
            struct agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = chip;
            key.fs.nr_samples = samples;
            struct agx_shader_part part = {};
            EXPECT_TRUE(agx_compile_shader_nir(clone, &key, &part))
               << agx_last_compile_refusal();
            EXPECT_EQ(part.info.scratch_size, 0u);
            free(part.binary);
            ralloc_free(clone);
         }
      }
      ralloc_free(b.shader);
   }

   /* 2. Sample-shaded late-test fragment: both pre-lowered
    * agx_nir_lower_sample_intrinsics() coverage reads and any remaining
    * load_helper_invocation must intersect load_api_sample_mask_agx. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "deferred-api-mask sample-shaded");
      b.shader->info.fs.uses_sample_shading = true;
      nir_def *h1 = nir_load_helper_invocation(&b, 1);
      nir_push_if(&b, nir_inot(&b, h1));
      nir_store_global(&b, nir_imm_int(&b, 1),
                       nir_imm_int64(&b, 0x100000000ull), .write_mask = 1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);

      ASSERT_TRUE(agx_nir_lower_sample_intrinsics(b.shader, false));
      /* Simulate a late-synthesized helper check (e.g. 64-bit atomic lowering
       * running after agx_nir_lower_sample_intrinsics). */
      b.cursor = nir_after_impl(b.impl);
      nir_def *h2 = nir_load_helper_invocation(&b, 1);
      nir_push_if(&b, nir_inot(&b, h2));
      nir_store_global(&b, nir_imm_int(&b, 2),
                       nir_imm_int64(&b, 0x100000004ull), .write_mask = 1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);

      ASSERT_TRUE(agx_nir_apply_api_mask_to_deferred_helper(b.shader));
      nir_validate_shader(b.shader,
                          "after deferred helper mask (sample-shaded)");

      unsigned helpers = 0, cov = 0, api = 0, active = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_load_helper_invocation:
                  helpers++;
                  break;
               case nir_intrinsic_load_sample_mask:
                  cov++;
                  break;
               case nir_intrinsic_load_api_sample_mask_agx:
                  api++;
                  break;
               case nir_intrinsic_load_active_samples_agx:
                  active++;
                  break;
               default:
                  break;
               }
            }
         }
      }
      EXPECT_EQ(helpers, 0u);
      EXPECT_EQ(cov, 2u);
      EXPECT_EQ(api, 2u);
      EXPECT_EQ(active, 2u);
      ralloc_free(b.shader);
   }

   /* 3. Early fragment tests already apply pSampleMask ahead of main
    * (agx_nir_apply_api_mask_to_force_early): must remain untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "deferred-api-mask early-tests");
      b.shader->info.fs.early_fragment_tests = true;
      nir_def *helper = nir_load_helper_invocation(&b, 1);
      nir_push_if(&b, nir_inot(&b, helper));
      nir_store_global(&b, nir_imm_int(&b, 1),
                       nir_imm_int64(&b, 0x100000000ull), .write_mask = 1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_apply_api_mask_to_deferred_helper(b.shader));
      ralloc_free(b.shader);
   }
}

TEST_F(G17PMSAAEpilog, BroadcastNoopPreservesBoundTargets)
{
   for (unsigned samples : {1u, 2u, 4u}) {
      for (unsigned targets : {1u, 2u, 4u}) {
         SCOPED_TRACE(::testing::Message() << samples << " samples, "
                                           << targets << " targets");
         agx_fs_epilog_key fs = {};
         fs.nr_samples = samples;
         fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
         fs.max_bytes_per_tile = 32768;
         fs.max_samples_per_tile = 2048;
         fs.link.loc_written = 1;
         fs.link.size_32 = 1;
         fs.link.colour_comps = 15;
         fs.link.broadcast_rt0 = true;
         fs.blend.logicop_enable = true;
         fs.blend.logicop_func = PIPE_LOGICOP_NOOP;
         agx_fs_epilog_apply_device_policy(AGX_CHIP_G17P, &fs);
         for (unsigned rt = 0; rt < targets; ++rt) {
            fs.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
            fs.blend.rt[rt].colormask = 15;
            fs.blend.rt[rt].mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
         }

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "broadcast noop epilog");
         agx_nir_fs_epilog_g17p(&b, &fs);
         agx_preprocess_nir(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         /* At one sample, each target is loaded and stored back. With more,
          * the lowest covered sample of one target is enough. */
         unsigned loads = 0, stores = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  const bool load =
                     intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
                  if (!load &&
                      intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
                     continue;

                  ++(load ? loads : stores);
                  if (samples == 1)
                     continue;

                  /* coverage & -coverage */
                  EXPECT_EQ(nir_intrinsic_target(intr), 0u);
                  EXPECT_EQ(block->cf_node.parent, &impl->cf_node);
                  const nir_scalar mask =
                     nir_scalar_resolved(intr->src[load ? 0 : 1].ssa, 0);
                  ASSERT_TRUE(nir_scalar_is_alu(mask));
                  ASSERT_EQ(nir_scalar_alu_op(mask), nir_op_iand);
                  nir_scalar covered = nir_scalar_chase_alu_src(mask, 0);
                  nir_scalar negated = nir_scalar_chase_alu_src(mask, 1);
                  if (nir_scalar_is_alu(covered) &&
                      nir_scalar_alu_op(covered) == nir_op_ineg)
                     std::swap(covered, negated);
                  ASSERT_TRUE(nir_scalar_is_alu(negated));
                  ASSERT_EQ(nir_scalar_alu_op(negated), nir_op_ineg);
                  EXPECT_TRUE(nir_scalar_equal(
                     nir_scalar_chase_alu_src(negated, 0), covered));
                  while (nir_scalar_is_alu(covered) &&
                         nir_scalar_alu_op(covered) == nir_op_u2u16)
                     covered = nir_scalar_chase_alu_src(covered, 0);
                  ASSERT_TRUE(nir_scalar_is_intrinsic(covered));
                  EXPECT_EQ(nir_scalar_intrinsic_op(covered),
                            nir_intrinsic_load_sample_mask);
               }
            }
         }
         EXPECT_EQ(loads, samples == 1 ? targets : 1u);
         EXPECT_EQ(stores, samples == 1 ? targets : 1u);
         EXPECT_TRUE(b.shader->info.fs.uses_fbfetch_output);
         ralloc_free(b.shader);
      }
   }
}

TEST(G17pMsaaEpilog, NativeLateSampleMaskCrossesEpilogBoundary)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (bool sample_mask : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "late coverage boundary");
      b.shader->info.io_lowered = true;
      b.shader->info.fs.uses_discard = true;
      b.shader->info.writes_memory = !sample_mask;
      b.shader->info.outputs_written =
         BITFIELD64_BIT(FRAG_RESULT_DATA0) |
         (sample_mask ? BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK) : 0);
      nir_demote_samples(&b, nir_imm_intN_t(&b, 0x5555, 16));
      nir_store_output(&b, nir_imm_vec4(&b, 1, 1, 0, 1),
         nir_imm_int(&b, 0), .write_mask = 15, .src_type = nir_type_float32,
         .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1});
      struct agx_fs_epilog_link_info info = {};
      ASSERT_TRUE(agx_nir_lower_fs_output_to_epilog_for_device(b.shader, chip, &info));
      unsigned demotes = 0, masks = 0;
      nir_foreach_block(block, b.impl) nir_foreach_instr(in, block) {
         if (in->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(in);
         demotes += intr->intrinsic == nir_intrinsic_demote_samples;
         masks += intr->intrinsic == nir_intrinsic_export_agx &&
            nir_intrinsic_base(intr) == AGX_ABI_FOUT_WRITE_SAMPLES;
      }
      const bool native = chip == AGX_CHIP_G17P ||
         (chip == AGX_CHIP_G17S && sample_mask);
      EXPECT_EQ(info.sample_mask_after_force_early, native);
      EXPECT_EQ(info.loc0_w_1, chip != AGX_CHIP_G17P);
      EXPECT_EQ(demotes, native ? 0u : 1u);
      EXPECT_EQ(masks, native ? 1u : 0u);
      nir_validate_shader(b.shader, "late coverage transport");
      ralloc_free(b.shader);
      }
   }
}

TEST(LegacyFragments, EpilogUsesUpstreamDepthCoverage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "legacy depth epilog");
   agx_fs_epilog_key key = {};
   key.nr_samples = 2;
   key.link.write_z = true;
   key.link.already_ran_zs = true;
   key.link.sample_mask_after_force_early = true;
   for (auto &r : key.remap) r = -1;
   agx_nir_fs_epilog(&b, &key);
   unsigned zs = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_zs_agx) continue;
         zs++;
         EXPECT_TRUE(nir_src_is_const(intr->src[0]));
         if (nir_src_is_const(intr->src[0])) {
            EXPECT_EQ(nir_src_as_uint(intr->src[0]), 0xffu);
         }
      }
   }
   EXPECT_EQ(zs, 1u);
   ralloc_free(b.shader);
}

TEST(LegacyFragments, EarlyCoverageIsPerSample)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "legacy early coverage");
   b.shader->info.fs.early_fragment_tests = true;
   nir_intrinsic_instr *mask = nir_sample_mask_agx(
      &b, nir_imm_intN_t(&b, 0xff, 16), nir_imm_intN_t(&b, 0xff, 16));
   EXPECT_TRUE(agx_nir_lower_to_per_sample_agx2(b.shader));
   EXPECT_FALSE(nir_src_is_const(mask->src[0]));
   ralloc_free(b.shader);
}

TEST_F(G17PMSAAEpilog, PerSampleFramebufferFetchMainCompilesForNativeAGX3)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      for (unsigned samples : {2u, 4u}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "sample framebuffer fetch");
         b.shader->info.fs.uses_sample_shading = true;
         nir_def *color = nir_load_local_pixel_agx(
            &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16),
            .format = PIPE_FORMAT_R8_UNORM);
         nir_store_output(&b, color, nir_imm_int(&b, 0),
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA0});
         b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
         agx_fs_epilog_link_info link = {};
         agx_nir_lower_fs_output_to_epilog_for_device(b.shader, chip, &link);
         ASSERT_TRUE(agx_nir_lower_g17p_sample_shading(b.shader, &link, samples));
         nir_opt_constant_folding(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         agx_preprocess_nir(b.shader);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = chip;
         key.no_preamble = true;
         key.no_stop = true;
         key.fs.nr_samples = samples;
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(G17PMSAAEpilog, ReadOnlyEarlyRejectPrologCompilesForAGX3)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "read-only early reject");
      struct agx_fs_prolog_key pkey = {};
      pkey.api_sample_mask = 0xff;
      pkey.run_zs_tests = true;
      pkey.nr_samples = 1;
      agx_nir_fs_prolog(&b, &pkey);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = chip == AGX_CHIP_G17S ? AGX_ISA_ENCODING_AGX3C
                                               : AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.no_stop = true;
      key.fs.nr_samples = 1;

      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip " << chip << ": " << agx_last_compile_refusal();
      EXPECT_TRUE(part.info.writes_sample_mask) << "chip " << chip;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(G17PMSAAEpilog, MonolithicLocalReadSampleEquivFastPathCompiles)
{
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(chip);
      const unsigned samples = 4;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read sample equiv");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *src = nir_load_local_pixel_agx(
         &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8_UNORM);
      nir_def *half = nir_fmul_imm(&b, src, 0.5);
      nir_store_local_pixel_agx(&b, half, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, 1, 0, 0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
      } while (progress);
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "local-read sample equiv");

      unsigned ballots = 0, loads = 0, raw_probes = 0, stores = 0,
               decodes = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_op op = intr->intrinsic;
            ballots += op == nir_intrinsic_ballot;
            if (op == nir_intrinsic_unpack_local_pixel_agx) {
               EXPECT_EQ(intr->def.bit_size, 16u);
               decodes++;
            }
            if (op == nir_intrinsic_load_local_pixel_agx) {
               loads++;
               raw_probes +=
                  nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT &&
                  intr->def.num_components == 1 && intr->def.bit_size == 32;
            }
            stores += op == nir_intrinsic_store_local_pixel_agx;
         }
      }
      EXPECT_EQ(ballots, 1u);
      /* The RGBA8 target is probed as one raw 32-bit word per sample (4), plus
       * one raw word in the coalesced slow loop and one in its inner dedup scan
       * (6 total). Fast path, slow Pass 0 and slow loop all decode the raw word
       * (3 decodes, 3 stores). */
      EXPECT_EQ(raw_probes, 6u);
      EXPECT_EQ(loads, 6u);
      EXPECT_EQ(decodes, 3u);
      /* 1 whole-pixel store in fast path + Pass 0 store + 1 slow-loop store. */
      EXPECT_EQ(stores, 3u);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = samples;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 32u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Ineligible: reads gl_SampleID. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read sample_id");
      nir_def *src = nir_load_local_pixel_agx(
         &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8_UNORM);
      nir_def *sid = nir_f2f16(&b, nir_u2f32(&b, nir_load_sample_id(&b)));
      nir_def *out = nir_fadd(&b, src, nir_vec4(&b, sid, sid, sid, sid));
      nir_store_local_pixel_agx(&b, out, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);
      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, 1, 0, 0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      ralloc_free(b.shader);
   }

   /* Ineligible: uses discard. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read discard");
      b.shader->info.fs.uses_discard = true;
      nir_def *src = nir_load_local_pixel_agx(
         &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8_UNORM);
      nir_store_local_pixel_agx(&b, src, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);
      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, 1, 0, 0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, MonolithicLocalReadDeferred4MRTMsaa4EquivCompiles)
{
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G16G};
   const unsigned samples = 4;
   static const struct {
      int base;
      unsigned target;
      enum pipe_format fmt;
   } inputs[4] = {
      {0, 0, PIPE_FORMAT_R8_UNORM},
      {4, 1, PIPE_FORMAT_R16_FLOAT},
      {12, 2, PIPE_FORMAT_R8_UNORM},
      {16, 3, PIPE_FORMAT_R8_UNORM},
   };
   static const unsigned partition_offsets[] = {0, 4, 12, 16, 20};

   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "local-read deferred 4-MRT msaa4 equiv");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned k = 0; k < ARRAY_SIZE(inputs); ++k) {
         nir_def *v = nir_load_local_pixel_agx(
            &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = inputs[k].base,
            .format = inputs[k].fmt, .target = inputs[k].target);
         acc = nir_fadd(&b, acc, v);
      }
      nir_def *lit = nir_fmul_imm(&b, acc, 0.25f);
      nir_store_local_pixel_agx(&b, lit, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 20,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM, .target = 4);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(4), BITFIELD_BIT(4),
                                  0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "deferred 4-MRT local-read equiv");

      unsigned ballots = 0, loads = 0, stores = 0, raw32_probes = 0,
               raw32_vec2_probes = 0, raw32_vec4_probes = 0, raw16_probes = 0,
               active_reads = 0, sample_mask_reads = 0, ieqs = 0, decodes = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               const nir_op aop = nir_instr_as_alu(instr)->op;
               ieqs += aop == nir_op_ieq;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const nir_intrinsic_op op = intr->intrinsic;
            ballots += op == nir_intrinsic_ballot;
            active_reads += op == nir_intrinsic_load_active_samples_agx;
            sample_mask_reads += op == nir_intrinsic_load_sample_mask;
            decodes += op == nir_intrinsic_unpack_local_pixel_agx;
            if (op == nir_intrinsic_load_local_pixel_agx) {
               loads++;
               const enum pipe_format fmt = nir_intrinsic_format(intr);
               raw32_probes += fmt == PIPE_FORMAT_R32_UINT &&
                               intr->def.num_components == 1 &&
                               intr->def.bit_size == 32;
               raw32_vec2_probes += fmt == PIPE_FORMAT_R32_UINT &&
                                    intr->def.num_components == 2 &&
                                    intr->def.bit_size == 32;
               raw32_vec4_probes += fmt == PIPE_FORMAT_R32_UINT &&
                                    intr->def.num_components == 4 &&
                                    intr->def.bit_size == 32;
               raw16_probes += fmt == PIPE_FORMAT_R16_UINT &&
                               intr->def.num_components == 4 &&
                               intr->def.bit_size == 16;
            }
            stores += op == nir_intrinsic_store_local_pixel_agx;
         }
      }
      EXPECT_EQ(ballots, 1u);
      /* One native SR39 read is shared across probe, fast and slow blocks. */
      EXPECT_EQ(active_reads, 1u);
      EXPECT_EQ(sample_mask_reads, 0u);
      /* 8 probe loads (4x vec4 + 4x scalar) plus 4 coalesced loads in the slow
       * loop and its inner dedup scan (2x vec4 + 2x scalar): 12 total loads
       * with zero unmerged body reloads. Fast path, slow Pass 0 and slow loop
       * decode the three RGBA8 targets (3 x 3 = 9 decodes). */
      EXPECT_EQ(loads, 12u);
      EXPECT_EQ(decodes, 9u);
      EXPECT_EQ(raw32_vec4_probes, 6u);
      EXPECT_EQ(raw32_probes, 6u);
      EXPECT_EQ(raw32_vec2_probes, 0u);
      EXPECT_EQ(raw16_probes, 0u);
      /* Entry block uses one ballot-zero equality test; slow path compares
       * per-sample diffs and loop/dedup exit conditions. */
      EXPECT_LE(ieqs, 8u);
      /* 1 fast-path store + 1 slow Pass 0 store + 1 slow-loop store. */
      EXPECT_EQ(stores, 3u);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = samples;
      for (unsigned off : partition_offsets)
         BITSET_SET(key.g17p_tile_partitions, off);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, MonolithicLocalReadDeferred4MRTMsaa4Half16EquivCompiles)
{
   /* Mirrors load_tilebuffer()'s real RGBA16F lowering (R16_UINT 4x16 + f2f32)
    * so sample-0 2x32->4x16 zero-copy unpack reuse is covered directly. */
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G16G};
   const unsigned samples = 4;
   static const unsigned partition_offsets[] = {0, 8, 16, 20, 24};

   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "local-read deferred 4-MRT msaa4 r16u equiv");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *g0 = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 16,
         .format = PIPE_FORMAT_R8_UNORM, .target = 2);
      nir_def *g1_raw = nir_load_local_pixel_agx(
         &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 8,
         .format = PIPE_FORMAT_R16_UINT, .target = 1);
      nir_def *g1 = nir_f2f32(&b, g1_raw);
      nir_def *g2 = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 20,
         .format = PIPE_FORMAT_R8_UNORM, .target = 3);
      nir_def *g3 = nir_load_local_pixel_agx(
         &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 24,
         .format = PIPE_FORMAT_R8_UNORM, .target = 4);
      nir_def *acc = nir_fadd(&b, nir_fadd(&b, g0, g1), nir_fadd(&b, g2, g3));
      nir_def *lit = nir_fmul_imm(&b, acc, 0.25f);
      nir_store_local_pixel_agx(&b, lit, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM, .target = 0);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(0), BITFIELD_BIT(0),
                                  0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "deferred 4-MRT r16u local-read equiv");

      unsigned loads = 0, raw32_vec2_probes = 0, raw32_vec4_probes = 0,
               r16_reloads = 0, decodes = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            decodes += intr->intrinsic == nir_intrinsic_unpack_local_pixel_agx;
            if (intr->intrinsic != nir_intrinsic_load_local_pixel_agx)
               continue;
            loads++;
            const enum pipe_format fmt = nir_intrinsic_format(intr);
            raw32_vec2_probes += fmt == PIPE_FORMAT_R32_UINT &&
                                 intr->def.num_components == 2 &&
                                 intr->def.bit_size == 32;
            raw32_vec4_probes += fmt == PIPE_FORMAT_R32_UINT &&
                                 intr->def.num_components == 4 &&
                                 intr->def.bit_size == 32;
            r16_reloads += fmt == PIPE_FORMAT_R16_UINT &&
                           intr->def.num_components == 4 &&
                           intr->def.bit_size == 16;
         }
      }
      /* Targets 1, 2 and 3 fill bytes 8-23 and are read as one 4x32-bit chunk
       * and target 4 as 1x32-bit: 8 probe loads + 4 coalesced slow-loop/dedup
       * loads = 12 loads total, 0 unmerged R16_UINT reloads, 9 RGBA8 decodes. */
      EXPECT_EQ(loads, 12u);
      EXPECT_EQ(decodes, 9u);
      EXPECT_EQ(raw32_vec4_probes, 6u);
      EXPECT_EQ(raw32_vec2_probes, 0u);
      EXPECT_EQ(r16_reloads, 0u);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = samples;
      for (unsigned off : partition_offsets)
         BITSET_SET(key.g17p_tile_partitions, off);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Built without the nir_builder macros' mixed designated initializers. */
static nir_def *
equiv_test_load_pixel(nir_builder *b, unsigned base, unsigned target)
{
   nir_intrinsic_instr *intr = nir_intrinsic_instr_create(
      b->shader, nir_intrinsic_load_local_pixel_agx);
   intr->num_components = 4;
   intr->src[0] = nir_src_for_ssa(nir_imm_intN_t(b, 0xff, 16));
   nir_intrinsic_set_base(intr, base);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R8_UNORM);
   nir_intrinsic_set_target(intr, target);
   nir_def_init(&intr->instr, &intr->def, 4, 32);
   nir_builder_instr_insert(b, &intr->instr);
   return &intr->def;
}

static void
equiv_test_store_pixel(nir_builder *b, nir_def *value, unsigned base,
                       unsigned target)
{
   nir_intrinsic_instr *intr = nir_intrinsic_instr_create(
      b->shader, nir_intrinsic_store_local_pixel_agx);
   intr->num_components = value->num_components;
   intr->src[0] = nir_src_for_ssa(value);
   intr->src[1] = nir_src_for_ssa(nir_imm_intN_t(b, 0xff, 16));
   intr->src[2] = nir_src_for_ssa(nir_undef(b, 2, 16));
   nir_intrinsic_set_base(intr, base);
   nir_intrinsic_set_write_mask(intr, 0xf);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R8_UNORM);
   nir_intrinsic_set_target(intr, target);
   nir_builder_instr_insert(b, &intr->instr);
}

TEST(G17PMsaaEpilog, LocalReadEquivMergesAdjacentProbesIntoTwoOrFourWords)
{
   /* Three adjacent RGBA8 targets (bytes 0-11): a merged probe read is two or
    * four words, never three, so targets 0 and 1 share one 2x32-bit read per
    * sample and target 2 keeps its own 1x32-bit read. */
   const unsigned samples = 4;
   static const unsigned partition_offsets[] = {0, 4, 8, 12};

   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "local-read three adjacent rgba8 equiv");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned t = 0; t < 3; ++t)
         acc = nir_fadd(&b, acc, equiv_test_load_pixel(&b, 4 * t, t));
      equiv_test_store_pixel(&b, nir_fmul_imm(&b, acc, 0.25f), 12, 3);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(3), BITFIELD_BIT(3),
                                  0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "three adjacent rgba8 equiv");

      unsigned loads = 0, raw32 = 0, raw32_vec2 = 0, raw32_wider = 0,
               decodes = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_unpack_local_pixel_agx) {
               EXPECT_EQ(intr->src[0].ssa->num_components, 1u);
               EXPECT_EQ(intr->src[0].ssa->bit_size, 32u);
               EXPECT_EQ(nir_intrinsic_format(intr), PIPE_FORMAT_R8_UNORM);
               decodes++;
            }
            if (intr->intrinsic != nir_intrinsic_load_local_pixel_agx)
               continue;
            loads++;
            if (nir_intrinsic_format(intr) != PIPE_FORMAT_R32_UINT)
               continue;
            raw32 += intr->def.num_components == 1;
            raw32_vec2 += intr->def.num_components == 2;
            raw32_wider += intr->def.num_components > 2;
            if (intr->def.num_components == 2)
               EXPECT_EQ(nir_intrinsic_base(intr), 0);
         }
      }
      /* 8 probe loads + 4 coalesced slow-loop/dedup loads (2x vec2 + 2x scalar)
       * = 12 loads; fast path, slow Pass 0 and slow loop decode all three
       * targets (3 x 3 = 9 decodes). */
      EXPECT_EQ(raw32_vec2, 6u);
      EXPECT_EQ(raw32, 6u);
      EXPECT_EQ(raw32_wider, 0u);
      EXPECT_EQ(loads, 12u);
      EXPECT_EQ(decodes, 9u);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = samples;
      for (unsigned off : partition_offsets)
         BITSET_SET(key.g17p_tile_partitions, off);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, LocalReadMergedProbeHoldsEveryPartitionItReads)
{
   /* Targets 0 and 1 are adjacent RGBA8 targets, so the sample-equivalence
    * probe compares both with one 2x32-bit read per sample at offset 0. The
    * body never uses target 1, so dead-code elimination leaves the merged
    * probe as the only access to partition 4. The local-read protocol must
    * still hold that partition's pixel classes (pair 1), or the probe reads
    * its bytes unordered against overlapping fragments. Targets 0, 1 and 2
    * are partitions 0, 1 and 2, so pairs 0, 1 and 2 are all held. */
   const unsigned samples = 4;
   static const unsigned partition_offsets[] = {0, 4, 8};

   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         "local-read merged probe of a dead target");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *used = equiv_test_load_pixel(&b, 0, 0);
      equiv_test_load_pixel(&b, 4, 1);
      equiv_test_store_pixel(&b, nir_fmul_imm(&b, used, 0.5f), 8, 2);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(2), BITFIELD_BIT(2),
                                  0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

      bool progress;
      do {
         progress = false;
         progress |= nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "merged probe of a dead target");

      unsigned merged = 0, partition1_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_local_pixel_agx)
               continue;
            merged += nir_intrinsic_base(intr) == 0 &&
                      nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT &&
                      intr->def.num_components == 2;
            partition1_loads += nir_intrinsic_base(intr) == 4;
         }
      }
      /* The case under test: merged 2x32-bit reads (4 probe + 2 slow/dedup),
       * and nothing else reads partition 4. */
      EXPECT_EQ(merged, 6u);
      EXPECT_EQ(partition1_loads, 0u);

      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = samples;
      for (unsigned off : partition_offsets)
         BITSET_SET(key.g17p_tile_partitions, off);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.agx3_colour_link.colour_classes, 0x7u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, LocalReadFirstMaskMatchesEpilogAndPartitions)
{
   /* Deferred 5-RT 4x MSAA tile pass where RT4 (final lighting output) is
    * packed at offset 0 via first_mask to stay inside the 8B uncovered-tile
    * budget on G17P. Local-read load lowering must apply the same first_mask
    * layout as the epilog and g17p_tile_partitions; omitting it leaves RT0 at
    * offset 12 (outside partitions {0, 4, 8, 16, 20}) and causes AGX3 pack
    * refusal. */
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G16G};
   const unsigned samples = 4;

   for (enum agx_chip chip : chips) {
      agx_fs_epilog_key ekey = {};
      ekey.nr_samples = samples;
      ekey.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
      ekey.max_bytes_per_tile = 32768;
      ekey.max_samples_per_tile = 2048;
      ekey.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.rt_formats[1] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      ekey.rt_formats[2] = PIPE_FORMAT_R8G8B8A8_UNORM;
      ekey.rt_formats[3] = PIPE_FORMAT_R32_FLOAT;
      ekey.rt_formats[4] = PIPE_FORMAT_R8G8B8A8_UNORM;
      for (unsigned i = 0; i < 8; ++i)
         ekey.remap[i] = -1;
      ekey.remap[4] = 0;
      ekey.blend.rt[4].colormask = 0xf;
      ekey.blend.rt[4].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      ekey.link.loc_written = BITFIELD_BIT(0);
      ekey.link.size_32 = BITFIELD_BIT(0);
      ekey.link.colour_comps = 0xf;
      ekey.first_mask = BITFIELD_BIT(4);
      agx_fs_epilog_apply_device_policy(chip, &ekey);

      struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(&ekey);
      ASSERT_EQ(agx_tilebuffer_offset_B(&tib, 4), 0u);
      ASSERT_EQ(agx_tilebuffer_offset_B(&tib, 3), 4u);
      ASSERT_EQ(agx_tilebuffer_offset_B(&tib, 1), 8u);
      ASSERT_EQ(agx_tilebuffer_offset_B(&tib, 0), 16u);
      ASSERT_EQ(agx_tilebuffer_offset_B(&tib, 2), 20u);

      struct agx_tilebuffer_layout unreordered =
         agx_build_tilebuffer_layout_with_limits_resident(
            ekey.rt_formats, ARRAY_SIZE(ekey.rt_formats), ekey.nr_samples, true,
            ekey.max_sample_size_B, ekey.max_bytes_per_tile,
            ekey.max_samples_per_tile, ekey.resident_mask);
      ASSERT_EQ(agx_tilebuffer_offset_B(&unreordered, 0), 12u);

      auto compile_with_tib = [&](struct agx_tilebuffer_layout *load_tib,
                                  bool use_equiv, bool *compiled_ok,
                                  unsigned *scratch_out) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options,
            "local-read first_mask deferred msaa4");
         b.shader->info.fs.uses_sample_shading = true;
         b.shader->info.fs.uses_fbfetch_output = true;
         b.shader->info.outputs_read = BITFIELD64_RANGE(FRAG_RESULT_DATA0, 4);
         b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

         nir_def *g0 = nir_load_output(
            &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA0,
                             .num_slots = 1,
                             .fb_fetch_output = 1});
         nir_def *g1 = nir_load_output(
            &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA1,
                             .num_slots = 1,
                             .fb_fetch_output = 1});
         nir_def *g2 = nir_load_output(
            &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA2,
                             .num_slots = 1,
                             .fb_fetch_output = 1});
         nir_def *g3 = nir_load_output(
            &b, 1, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = {.location = FRAG_RESULT_DATA3,
                             .num_slots = 1,
                             .fb_fetch_output = 1});
         nir_def *sum = nir_fadd(&b, nir_fadd(&b, g0, g1), g2);
         nir_def *lit = nir_fmul(&b, sum, g3);

         agx_nir_lower_tilebuffer_with_conversions(
            b.shader, load_tib, NULL, NULL, NULL, NULL, false, ekey.lower_srgb,
            ekey.lower_r11g11b10, ekey.ms_whole_sample, ekey.g17p_tile_formats,
            ekey.native_epilog);

         /* Store to RT4 at its first_mask offset (0), matching the epilog. */
         b.cursor = nir_after_impl(b.impl);
         nir_store_local_pixel_agx(
            &b, lit, nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
            .base = (int)agx_tilebuffer_offset_B(&tib, 4), .write_mask = 0xf,
            .format = PIPE_FORMAT_R8_UNORM, .target = 4);

         struct agx_g17p_colour_layout layout;
         agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(0), BITFIELD_BIT(0),
                                     0xf, false);
         ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
         if (use_equiv)
            ASSERT_TRUE(
               agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));
         else
            ASSERT_TRUE(
               agx_nir_unroll_g17p_samples_layout(b.shader, samples, &layout));

         bool progress;
         do {
            progress = false;
            progress |= nir_opt_constant_folding(b.shader);
            progress |= nir_opt_algebraic(b.shader);
            progress |= nir_opt_dce(b.shader);
         } while (progress);
         agx_nir_hoist_g17p_zs_writes(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         b.shader->info.fs.uses_sample_shading = false;
         agx_preprocess_nir(b.shader);

         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = chip;
         key.no_preamble = true;
         key.agx3_local_read = true;
         key.fs.nr_samples = samples;
         for (unsigned rt = 0; rt < 5; ++rt)
            BITSET_SET(key.g17p_tile_partitions, agx_tilebuffer_offset_B(&tib, rt));

         agx_shader_part part = {};
         *compiled_ok = agx_compile_shader_nir(b.shader, &key, &part);
         *scratch_out = part.info.scratch_size;
         free(part.binary);
         ralloc_free(b.shader);
      };

      bool ok = false;
      unsigned scratch = 0;
      compile_with_tib(&tib, true, &ok, &scratch);
      EXPECT_TRUE(ok) << agx_last_compile_refusal();
      EXPECT_EQ(scratch, 0u);

      /* Negative control: lowering loads without first_mask mismatches
       * g17p_tile_partitions (RT0 offset 12 not in {0, 4, 8, 16, 20}) and must
       * fail closed in AGX3 packing when loads keep their own offsets (coalesced
       * equiv merges contiguous offsets {0, 8, 12} into a single 4-word read at
       * offset 0). */
      bool bad_ok = true;
      unsigned bad_scratch = 0;
      compile_with_tib(&unreordered, false, &bad_ok, &bad_scratch);
      EXPECT_FALSE(bad_ok);
   }
}

static unsigned
count_cf_loops(struct exec_list *cf_list, unsigned *dont_unroll_out)
{
   unsigned loops = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         loops += count_cf_loops(&nif->then_list, dont_unroll_out);
         loops += count_cf_loops(&nif->else_list, dont_unroll_out);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         loops++;
         if (dont_unroll_out && loop->control == nir_loop_control_dont_unroll)
            (*dont_unroll_out)++;
         loops += count_cf_loops(&loop->body, dont_unroll_out);
      }
   }
   return loops;
}

TEST(G17PMsaaEpilog, LocalReadEquivDedupLoopMsaa2And4AndNonReusable)
{
   /* Positive: 2x MSAA emits 1 dont_unroll slow loop (no inner dedup);
    * 4x MSAA emits 2 dont_unroll loops (outer + inner dedup), both compile
    * cleanly on G17P and G16G with zero scratch. */
   for (unsigned samples : {2u, 4u}) {
      for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
         SCOPED_TRACE(samples);
         SCOPED_TRACE(chip);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read dedup loop");
         b.shader->info.fs.uses_sample_shading = true;
         b.shader->info.fs.uses_fbfetch_output = true;

         nir_def *g0 = equiv_test_load_pixel(&b, 0, 0);
         nir_def *g1 = equiv_test_load_pixel(&b, 4, 1);
         equiv_test_store_pixel(&b, nir_fadd(&b, g0, g1), 8, 2);

         struct agx_g17p_colour_layout layout;
         agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(2), BITFIELD_BIT(2),
                                     0xf, false);
         ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
         ASSERT_TRUE(
            agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));
         agx_nir_hoist_g17p_zs_writes(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         b.shader->info.fs.uses_sample_shading = false;
         nir_validate_shader(b.shader, "dedup loop msaa");

         unsigned dont_unroll = 0;
         unsigned loops = count_cf_loops(&b.impl->body, &dont_unroll);
         EXPECT_EQ(loops, samples == 4u ? 2u : 1u);
         EXPECT_EQ(dont_unroll, loops);

         agx_preprocess_nir(b.shader);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = chip;
         key.no_preamble = true;
         key.agx3_local_read = true;
         key.fs.nr_samples = samples;
         BITSET_SET(key.g17p_tile_partitions, 0);
         BITSET_SET(key.g17p_tile_partitions, 4);
         BITSET_SET(key.g17p_tile_partitions, 8);
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         EXPECT_EQ(part.info.scratch_size, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }

   /* Wide (> 8 dwords) local-read shader disables cross-branch reuse and keeps
    * Pass 0 dedup + 1-copy unmerged slow loop without inner dedup. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read wide non-reusable");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;

      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      /* 3x RGBA32F (12 dwords > G17P_EQUIV_REUSE_DWORDS=8). */
      for (unsigned t = 0; t < 3; ++t) {
         nir_intrinsic_instr *ld = nir_intrinsic_instr_create(
            b.shader, nir_intrinsic_load_local_pixel_agx);
         ld->num_components = 4;
         ld->src[0] = nir_src_for_ssa(nir_imm_intN_t(&b, 0xff, 16));
         nir_intrinsic_set_base(ld, 16 * t);
         nir_intrinsic_set_format(ld, PIPE_FORMAT_R32_UINT);
         nir_intrinsic_set_target(ld, t);
         nir_def_init(&ld->instr, &ld->def, 4, 32);
         nir_builder_instr_insert(&b, &ld->instr);
         acc = nir_fadd(&b, acc, &ld->def);
      }
      equiv_test_store_pixel(&b, acc, 48, 3);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(3), BITFIELD_BIT(3),
                                  0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      agx_nir_hoist_g17p_zs_writes(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, 4);
      b.shader->info.fs.uses_sample_shading = false;
      nir_validate_shader(b.shader, "wide non-reusable dedup loop");

      unsigned dont_unroll = 0;
      EXPECT_EQ(count_cf_loops(&b.impl->body, &dont_unroll), 1u);
      EXPECT_EQ(dont_unroll, 1u);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.agx3_local_read = true;
      key.fs.nr_samples = 4;
      for (unsigned off : {0u, 16u, 32u, 48u})
         BITSET_SET(key.g17p_tile_partitions, off);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, LocalReadEquivNegativeControlsDerivativesAndSideEffects)
{
   struct agx_g17p_colour_layout layout;
   agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(1), BITFIELD_BIT(1), 0xf,
                               false);

   /* Explicit derivative (dFdx): must NOT emit a divergent dedup loop; keeps
    * the uniform unrolled slow path (0 loops, 5 stores). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read ddx");
      nir_def *g0 = equiv_test_load_pixel(&b, 0, 0);
      nir_def *dx = nir_ddx(&b, g0);
      equiv_test_store_pixel(&b, dx, 4, 1);

      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      nir_validate_shader(b.shader, "local-read ddx");

      EXPECT_EQ(count_cf_loops(&b.impl->body, NULL), 0u);
      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_local_pixel_agx)
               stores++;
         }
      }
      EXPECT_EQ(stores, 5u);
      ralloc_free(b.shader);
   }

   /* Implicit-derivative texture sample (nir_texop_tex): must NOT emit a
    * divergent dedup loop (0 loops, 5 stores). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read implicit tex");
      nir_def *g0 = equiv_test_load_pixel(&b, 0, 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_trim_vector(&b, g0, 2));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      equiv_test_store_pixel(&b, &tex->def, 4, 1);

      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      ASSERT_TRUE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      nir_validate_shader(b.shader, "local-read implicit tex");

      EXPECT_EQ(count_cf_loops(&b.impl->body, NULL), 0u);
      ralloc_free(b.shader);
   }

   /* Side-effecting memory write: must be rejected completely. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read writes_memory");
      b.shader->info.writes_memory = true;
      nir_def *g0 = equiv_test_load_pixel(&b, 0, 0);
      equiv_test_store_pixel(&b, g0, 4, 1);

      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      ralloc_free(b.shader);
   }

   /* Helper-invocation query: must be rejected completely. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read helper");
      nir_def *g0 = equiv_test_load_pixel(&b, 0, 0);
      nir_def *h = nir_b2f32(&b, nir_is_helper_invocation(&b, 1));
      equiv_test_store_pixel(&b, nir_fadd(&b, g0, h), 4, 1);

      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      ralloc_free(b.shader);
   }
}

/* The deferred lighting shape: RGBA8, RGBA16F (read as 16-bit lanes and
 * widened, as load_tilebuffer() lowers it), RGBA8 and RGBA8 reads, one RGBA8
 * result. With sample groups the body runs once per group in a loop. */
static nir_shader *
build_deferred_local_read(bool sample_id, bool discard, bool quad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read sample groups");
   b.shader->info.fs.uses_sample_shading = true;
   b.shader->info.fs.uses_fbfetch_output = true;
   b.shader->info.fs.uses_discard = discard;

   nir_def *g0 = nir_load_local_pixel_agx(
      &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 16,
      .format = PIPE_FORMAT_R8_UNORM, .target = 2);
   nir_def *g1 = nir_f2f32(&b, nir_load_local_pixel_agx(
      &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 8,
      .format = PIPE_FORMAT_R16_UINT, .target = 1));
   nir_def *g2 = nir_load_local_pixel_agx(
      &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 20,
      .format = PIPE_FORMAT_R8_UNORM, .target = 3);
   nir_def *g3 = nir_load_local_pixel_agx(
      &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 24,
      .format = PIPE_FORMAT_R8_UNORM, .target = 4);
   nir_def *acc = nir_fadd(&b, nir_fadd(&b, g0, g1), nir_fadd(&b, g2, g3));
   if (sample_id) {
      nir_def *sid = nir_u2f32(&b, nir_load_sample_id(&b));
      acc = nir_fadd(&b, acc, nir_vec4(&b, sid, sid, sid, sid));
   }
   if (quad)
      acc = nir_quad_broadcast(&b, acc, nir_imm_int(&b, 1));
   nir_def *lit = nir_fmul_imm(&b, acc, 0.25f);
   nir_store_local_pixel_agx(&b, lit, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0,
                             .write_mask = 0xf,
                             .format = PIPE_FORMAT_R8_UNORM, .target = 0);
   EXPECT_TRUE(agx_nir_lower_to_per_sample(b.shader));
   return b.shader;
}

/* Whether `def` is `target` or an iand tree with `target` as a leaf. */
static bool
iand_reaches(nir_def *def, const nir_def *target)
{
   if (def == target)
      return true;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu ||
       nir_instr_as_alu(instr)->op != nir_op_iand)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return iand_reaches(alu->src[0].src.ssa, target) ||
          iand_reaches(alu->src[1].src.ssa, target);
}

TEST(G17PMsaaEpilog, MonolithicLocalReadSampleGroupsLoop)
{
   static const unsigned partition_offsets[] = {0, 8, 16, 20, 24};

   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      for (unsigned samples : {2u, 4u}) {
         SCOPED_TRACE(testing::Message() << "chip " << chip << " samples "
                                         << samples);
         nir_shader *s = build_deferred_local_read(false, false, false);
         ASSERT_TRUE(agx_nir_unroll_g17p_samples_groups(
            s, samples, AGX_ISA_ENCODING_AGX3B));

         bool progress;
         do {
            progress = false;
            progress |= nir_opt_constant_folding(s);
            progress |= nir_opt_algebraic(s);
            progress |= nir_opt_dce(s);
         } while (progress);
         agx_nir_hoist_g17p_zs_writes(s);
         agx_nir_lower_g17p_tile_samples(s, samples);
         s->info.fs.uses_sample_shading = false;
         nir_validate_shader(s, "local-read sample groups");

         /* One coverage read and one PIXINFO ahead of one loop; the body is
          * not cloned and nothing compares samples in software. */
         nir_function_impl *impl = nir_shader_get_entrypoint(s);
         unsigned loops = 0;
         foreach_list_typed(nir_cf_node, node, node, &impl->body)
            loops += node->type == nir_cf_node_loop;
         EXPECT_EQ(loops, 1u);

         unsigned groups = 0, active = 0, sample_masks = 0, loads = 0,
                  stores = 0, ballots = 0, const_masks = 0, xors = 0;
         nir_def *coverage = NULL, *sample_groups = NULL;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu) {
                  xors += nir_instr_as_alu(instr)->op == nir_op_ixor;
                  continue;
               }
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_load_sample_groups_agx:
                  groups++;
                  sample_groups = &intr->def;
                  EXPECT_EQ(intr->src[0].ssa, coverage);
                  EXPECT_EQ(intr->def.bit_size, 16u);
                  break;
               case nir_intrinsic_load_active_samples_agx:
                  active++;
                  coverage = &intr->def;
                  break;
               case nir_intrinsic_load_sample_mask:
                  sample_masks++;
                  break;
               case nir_intrinsic_load_local_pixel_agx:
                  loads++;
                  const_masks += nir_src_is_const(intr->src[0]);
                  break;
               case nir_intrinsic_store_local_pixel_agx:
                  stores++;
                  const_masks += nir_src_is_const(intr->src[1]);
                  /* The store mask is the coverage ANDed with the group. */
                  EXPECT_TRUE(iand_reaches(intr->src[1].ssa, coverage));
                  break;
               case nir_intrinsic_ballot:
                  ballots++;
                  break;
               default:
                  break;
               }
            }
         }
         EXPECT_EQ(active, 1u);
         EXPECT_EQ(sample_masks, 0u);
         EXPECT_EQ(groups, 1u);
         EXPECT_NE(sample_groups, nullptr);
         EXPECT_EQ(loads, 4u);
         EXPECT_EQ(stores, 1u);
         EXPECT_EQ(const_masks, 0u);
         EXPECT_EQ(ballots, 0u);
         EXPECT_EQ(xors, 0u);

         agx_preprocess_nir(s);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = chip;
         key.no_preamble = true;
         key.agx3_local_read = true;
         key.fs.nr_samples = samples;
         for (unsigned off : partition_offsets)
            BITSET_SET(key.g17p_tile_partitions, off);
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
            << agx_last_compile_refusal();
         EXPECT_EQ(part.info.scratch_size, 0u);

         /* One PIXINFO, the four target reads once and the result stored
          * once, with the sample groups as a register mask. */
         unsigned pixinfo = 0, lldcol = 0, lstcol = 0;
         const uint8_t *code = (const uint8_t *)part.binary;
         for (size_t off = 0; off < part.info.binary_size;) {
            const signed n = agx3b_instr_length(code + off,
                                                part.info.binary_size - off,
                                                NULL);
            ASSERT_GT(n, 0);
            uint64_t f[AGX3_MAX_FIELDS];
            if (agx3_decode(&agx3b_table, code + off, (unsigned)n,
                            AGX3_MN_pixinfo, f) >= 0) {
               pixinfo++;
               EXPECT_EQ(f[51], 2u);
            }
            if (agx3_decode(&agx3b_table, code + off, (unsigned)n,
                            AGX3_MN_lldcol, f) >= 0) {
               lldcol++;
               EXPECT_EQ(f[51], 2u);
            }
            lstcol += agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                  AGX3_MN_lstcol, f) >= 0;
            off += (size_t)n;
         }
         EXPECT_EQ(pixinfo, 1u);
         EXPECT_EQ(lldcol, 4u);
         EXPECT_EQ(lstcol, 1u);
         free(part.binary);
         ralloc_free(s);
      }
   }
}

TEST(G17PMsaaEpilog, MonolithicLocalReadSampleGroupsIneligible)
{
   /* Only the AGX3B encoding has PIXINFO here, and only up to four groups. */
   {
      nir_shader *s = build_deferred_local_read(false, false, false);
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_groups(
         s, 4, AGX_ISA_ENCODING_AGX3C));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_groups(
         s, 8, AGX_ISA_ENCODING_AGX3B));
      ralloc_free(s);
   }
   /* The sample index, discard, and quad operations across a divergent group
    * loop keep the per-sample paths. */
   for (unsigned i = 0; i < 3; ++i) {
      SCOPED_TRACE(i);
      nir_shader *s = build_deferred_local_read(i == 0, i == 1, i == 2);
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_groups(
         s, 4, AGX_ISA_ENCODING_AGX3B));
      ralloc_free(s);
   }
   /* Volatile memory loads carry NIR_INTRINSIC_CAN_ELIMINATE but must not be
    * collapsed across equivalent samples by either PIXINFO grouping or
    * software sample equivalence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "local-read volatile load");
      b.shader->info.fs.uses_sample_shading = true;
      b.shader->info.fs.uses_fbfetch_output = true;
      nir_def *src = nir_load_local_pixel_agx(
         &b, 4, 16, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
         .format = PIPE_FORMAT_R8_UNORM);
      nir_def *vol = nir_load_global(
         &b, 1, 32, nir_imm_int64(&b, 0x1000), .access = ACCESS_VOLATILE,
         .align_mul = 4);
      nir_def *scale = nir_f2f16(&b, vol);
      nir_def *out = nir_fmul(&b, src, nir_vec4(&b, scale, scale, scale, scale));
      nir_store_local_pixel_agx(&b, out, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);
      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, 1, 0, 0xf, false);
      ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_groups(
         b.shader, 4, AGX_ISA_ENCODING_AGX3B));
      EXPECT_FALSE(agx_nir_unroll_g17p_samples_equiv(b.shader, 4, &layout));
      ralloc_free(b.shader);
   }
}

TEST(G17PMsaaEpilog, PaddedThreeChannelRgbWidensFullWriteMask)
{
   struct Case {
      enum pipe_format api_fmt;
      enum pipe_format phys_fmt;
      uint8_t colormask;
      unsigned want_mask;
   } cases[] = {
      {PIPE_FORMAT_B8G8R8_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM, 0xf, 0xf},
      {PIPE_FORMAT_B8G8R8_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM, 0x7, 0xf},
      {PIPE_FORMAT_B8G8R8_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM, 0x3, 0x3},
      {PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, 0xf, 0xf},
      {PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x7, 0xf},
      {PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x5, 0x5},
   };

   for (const auto &c : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "padded-rgb-epilog");
      agx_fs_epilog_key key = {};
      key.nr_samples = 1;
      key.max_sample_size_B = 128;
      key.max_bytes_per_tile = 131072;
      key.max_samples_per_tile = 1024;
      agx_fs_epilog_apply_device_policy(AGX_CHIP_G18G, &key);
      for (auto &r : key.remap)
         r = -1;
      for (unsigned rt = 0; rt < 4; ++rt) {
         key.remap[rt] = rt;
         key.link.loc_written |= BITFIELD_BIT(rt);
         key.link.size_32 |= BITFIELD_BIT(rt);
         key.rt_formats[rt] = c.phys_fmt;
         key.blend_formats[rt] = c.api_fmt;
         key.blend.rt[rt].colormask = c.colormask;
         key.blend.rt[rt].mode = agx_pack_blend_standard(
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
      }

      agx_nir_fs_epilog(&b, &key);
      nir_validate_shader(b.shader, "padded-rgb-epilog");

      unsigned stores = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
               continue;
            stores++;
            EXPECT_EQ(nir_intrinsic_write_mask(intr), c.want_mask);
         }
      }
      EXPECT_EQ(stores, 4u);
      ralloc_free(b.shader);
   }
}

static bool
mask_reaches_load_sample_mask(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_sample_mask;
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_u2u16 || alu->op == nir_op_mov)
      return mask_reaches_load_sample_mask(alu->src[0].src.ssa);
   if (alu->op == nir_op_iand)
      return mask_reaches_load_sample_mask(alu->src[0].src.ssa) ||
             mask_reaches_load_sample_mask(alu->src[1].src.ssa);
   return false;
}

TEST(G17PMsaaEpilog, AlreadyRanZsMultisampleMasksStoresWithoutKill)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (unsigned samples : {2u, 4u}) {
         for (bool sample_shading : {false, true}) {
            for (bool blend : {false, true}) {
               SCOPED_TRACE(::testing::Message()
                            << "chip=" << chip << " samples=" << samples
                            << " ss=" << sample_shading << " blend=" << blend);
               agx_fs_epilog_key fs = {};
               fs.nr_samples = samples;
               fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
               fs.max_bytes_per_tile = 32768;
               fs.max_samples_per_tile = 2048;
               agx_fs_epilog_apply_device_policy(chip, &fs);
               for (auto &r : fs.remap)
                  r = -1;
               fs.remap[0] = 0;
               fs.link.loc_written = 1;
               fs.link.size_32 = 1;
               fs.link.colour_comps = 0xf;
               fs.link.already_ran_zs = true;
               fs.link.sample_mask_after_force_early = true;
               fs.link.sample_shading = sample_shading;
               fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
               fs.blend.rt[0].colormask = 0xf;
               fs.blend.rt[0].mode =
                  blend ? agx_pack_blend_standard(
                             PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                             PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLEND_ADD,
                             PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO)
                        : agx_pack_blend_standard(
                             PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                             PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                             PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_FRAGMENT, &agx_nir_options,
                  "already-ran-zs-msaa-epilog");
               agx_nir_fs_epilog_g17p(&b, &fs);
               agx_preprocess_nir(b.shader);
               agx_nir_lower_g17p_tile_samples(b.shader, samples);
               nir_validate_shader(b.shader, "already-ran-zs-msaa-epilog");

               unsigned kills = 0, stores = 0, sr39_reads = 0;
               nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic == nir_intrinsic_sample_mask_agx ||
                         intr->intrinsic == nir_intrinsic_demote_samples)
                        kills++;
                     if (intr->intrinsic == nir_intrinsic_load_sample_mask)
                        sr39_reads++;
                     if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx) {
                        stores++;
                        EXPECT_FALSE(nir_src_is_const(intr->src[1]));
                        EXPECT_TRUE(
                           mask_reaches_load_sample_mask(intr->src[1].ssa));
                     }
                  }
               }
               EXPECT_EQ(kills, 0u);
               EXPECT_GE(stores, 1u);
               EXPECT_GE(sr39_reads, 1u);
               EXPECT_TRUE(b.shader->info.fs.uses_fbfetch_output);

               agx_shader_key key = {};
               agx_device_key_set_target(&key.dev, chip);
               key.secondary = true;
               key.fs.nr_samples = samples;
               const agx_tilebuffer_layout etib =
                  agx_fs_epilog_tilebuffer_layout(&fs);
               BITSET_SET(key.g17p_tile_partitions, etib._offset_B[0]);
               agx_shader_part part = {};
               EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
                  << agx_last_compile_refusal();
               free(part.binary);
               ralloc_free(b.shader);
            }
         }
      }
   }
}

/* A fragment shader that writes memory or gl_SampleMask without early tests runs
 * the tests itself, and hands its sample mask to the epilog. That mask names
 * every sample the shader kept, also those that the triangle does not cover, and
 * the epilog runs once for the pixel. So each store has to stay within the live
 * coverage. */
TEST(G17PMsaaEpilog, LateSampleMaskStoresOnlyCoveredSamples)
{
   for (unsigned v = 0; v < 3 * 8; ++v) {
      const enum agx_chip chip =
         std::array{AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}[v / 8];
      const unsigned samples = v & 1 ? 4 : 2;
      const bool write_z = v & 2, blend = v & 4;
      SCOPED_TRACE(::testing::Message()
                   << "chip=" << chip << " samples=" << samples
                   << " write_z=" << write_z << " blend=" << blend);
      agx_fs_epilog_key fs = {};
      fs.nr_samples = samples;
      agx_fs_epilog_apply_device_policy(chip, &fs);
      for (auto &r : fs.remap)
         r = -1;
      fs.remap[0] = 0;
      fs.link.loc_written = 1;
      fs.link.size_32 = 1;
      fs.link.colour_comps = 0xf;
      fs.link.sample_mask_after_force_early = true;
      fs.link.write_z = write_z;
      fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fs.blend.rt[0].colormask = 0xf;
      fs.blend.rt[0].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
         blend ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
         PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "late-mask-msaa-epilog");
      agx_nir_fs_epilog_g17p(&b, &fs);
      agx_preprocess_nir(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, samples);
      nir_validate_shader(b.shader, "late-mask-msaa-epilog");

      unsigned stores = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_local_pixel_agx)
               continue;
            stores++;
            EXPECT_TRUE(mask_reaches_load_sample_mask(intr->src[1].ssa));
         }
      }
      EXPECT_EQ(stores, blend ? samples : 1u);
      ralloc_free(b.shader);
   }
}

/* A sample-shaded fragment shader that discards some of a pixel's samples and
 * writes depth, stencil or both. */
struct sample_discard_shape {
   enum agx_chip chip;
   unsigned samples;
   bool write_z, write_s;
   bool writes_memory;
   unsigned targets;
};

static nir_builder
build_sample_discard_main(const sample_discard_shape &shape)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sample discard with depth");
   b.shader->info.io_lowered = true;
   b.shader->info.fs.uses_sample_shading = true;
   b.shader->info.fs.uses_discard = true;
   b.shader->info.writes_memory = shape.writes_memory;

   /* Which samples go depends on the pixel, so no mask folds to a constant. */
   nir_def *id = nir_load_sample_id(&b);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
   nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, nir_iadd(&b, x, id), 1),
                                 0));

   auto store = [&](nir_def *value, unsigned location, nir_alu_type type) {
      nir_io_semantics sem = {};
      sem.location = location;
      sem.num_slots = 1;
      nir_store_output(&b, value, nir_imm_int(&b, 0),
                       .write_mask = nir_component_mask(value->num_components),
                       .src_type = type, .io_semantics = sem);
      b.shader->info.outputs_written |= BITFIELD64_BIT(location);
   };

   nir_def *value = nir_u2f32(&b, id);
   for (unsigned rt = 0; rt < shape.targets; ++rt)
      store(nir_vec4(&b, value, value, value, value), FRAG_RESULT_DATA0 + rt,
            nir_type_float32);
   if (shape.write_z)
      store(nir_fmul_imm(&b, value, 0.25), FRAG_RESULT_DEPTH, nir_type_float32);
   if (shape.write_s)
      store(id, FRAG_RESULT_STENCIL, nir_type_uint32);

   return b;
}

/* Whether `mask` can only name samples that the main shader's exported sample
 * mask has. */
static bool
mask_within_exported_samples(nir_def *mask)
{
   nir_instr *instr = nir_def_instr(mask);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_exported_agx &&
             nir_intrinsic_base(intr) == AGX_ABI_FOUT_WRITE_SAMPLES;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_u2u16 || alu->op == nir_op_mov)
      return mask_within_exported_samples(alu->src[0].src.ssa);
   return alu->op == nir_op_iand &&
          (mask_within_exported_samples(alu->src[0].src.ssa) ||
           mask_within_exported_samples(alu->src[1].src.ssa));
}

static unsigned
count_agx3b_instrs(const agx_shader_part &part, enum agx3_mnemonic mnemonic)
{
   const uint8_t *code = (const uint8_t *)part.binary + part.info.main_offset;
   unsigned count = 0;
   for (size_t off = 0; off < part.info.main_size;) {
      const signed n =
         agx3b_instr_length(code + off, part.info.main_size - off, NULL);
      if (n <= 0) {
         ADD_FAILURE() << "undecodable instruction at " << off;
         break;
      }
      uint64_t f[AGX3_MAX_FIELDS];
      count +=
         agx3_decode(&agx3b_table, code + off, (unsigned)n, mnemonic, f) >= 0;
      off += (size_t)n;
   }
   return count;
}

static agx_fs_epilog_key
sample_discard_epilog_key(const sample_discard_shape &shape,
                          const agx_fs_epilog_link_info &link, bool blend)
{
   agx_fs_epilog_key fs = {};
   fs.nr_samples = shape.samples;
   fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
   fs.max_bytes_per_tile = 32768;
   fs.max_samples_per_tile = 2048;
   fs.link = link;
   agx_fs_epilog_apply_device_policy(shape.chip, &fs);
   for (auto &r : fs.remap)
      r = -1;
   for (unsigned rt = 0; rt < shape.targets; ++rt) {
      fs.remap[rt] = rt;
      fs.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fs.blend.rt[rt].colormask = 0xf;
      fs.blend.rt[rt].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
         blend ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
         PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
   }
   return fs;
}

static bool
compile_sample_discard_epilog(nir_shader *s, const agx_fs_epilog_key &fs,
                              const sample_discard_shape &shape,
                              agx_shader_part *part)
{
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, shape.chip);
   key.no_preamble = true;
   key.secondary = true;
   key.fs.nr_samples = shape.samples;
   const agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(&fs);
   for (unsigned rt = 0; rt < shape.targets; ++rt)
      BITSET_SET(key.g17p_tile_partitions, tib._offset_B[rt]);
   return agx_compile_shader_nir(s, &key, part);
}

/* Pixel-rate late depth with a shader mask, alpha coverage and an optional
 * API mask (#4742). Only the depth words should trigger tests. */
TEST_F(G17PMSAAEpilog, LateDepthWithAlphaCoverage)
{
   for (unsigned samples : {2u, 4u}) {
      for (bool partial : {false, true}) {
         SCOPED_TRACE(::testing::Message() << "samples=" << samples
                                          << " partial=" << partial);
         const sample_discard_shape shape = {
            AGX_CHIP_G15G, samples, true, false, true, 1};
         agx_fs_epilog_key fs = sample_discard_epilog_key(shape, {}, false);
         fs.link.loc_written = fs.link.size_32 = 1;
         fs.link.colour_comps = 0xf;
         fs.link.write_z = true;
         fs.link.sample_mask_after_force_early = true;
         fs.blend.alpha_to_coverage = true;
         fs.defer_api_sample_mask = partial;
         fs.api_sample_mask = (partial ? 0x5 : 0xf) & BITFIELD_MASK(samples);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "late depth and coverage");
         agx_nir_fs_epilog_g17p(&b, &fs);
         agx_preprocess_nir(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         nir_validate_shader(b.shader, "late depth and coverage");

         agx_shader_part part = {};
         const bool ok = compile_sample_discard_epilog(b.shader, fs, shape, &part);
         EXPECT_TRUE(ok) << agx_last_compile_refusal();
         if (ok) {
            EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_movmsk), 0u);
            EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_depthf),
                      util_bitcount(fs.api_sample_mask));
         }
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* The main part hands its discards to the epilog and updates no coverage. */
static void
check_sample_discard_main(const sample_discard_shape &shape,
                          agx_fs_epilog_link_info *link)
{
   nir_builder b = build_sample_discard_main(shape);

   /* As both drivers order it. */
   agx_nir_lower_discard_zs_emit(b.shader);
   agx_nir_lower_fs_output_to_epilog_for_device(b.shader, shape.chip, link);
   EXPECT_TRUE(link->sample_shading);
   EXPECT_TRUE(link->sample_mask_after_force_early);
   EXPECT_EQ(link->write_z, shape.write_z);
   EXPECT_EQ(link->write_s, shape.write_s);
   EXPECT_TRUE(
      agx_nir_lower_g17p_sample_shading(b.shader, link, shape.samples));
   nir_opt_constant_folding(b.shader);
   nir_validate_shader(b.shader, "sample discard main");

   unsigned kills = 0, masks = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         kills += intr->intrinsic == nir_intrinsic_demote_samples ||
                  intr->intrinsic == nir_intrinsic_sample_mask_agx;
         masks += intr->intrinsic == nir_intrinsic_export_agx &&
                  nir_intrinsic_base(intr) == AGX_ABI_FOUT_WRITE_SAMPLES;
      }
   }
   EXPECT_EQ(kills, 0u);
   EXPECT_EQ(masks, 1u);

   /* The backend takes no demote. */
   if (!kills) {
      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, shape.chip);
      key.no_preamble = true;
      key.no_stop = true;
      key.fs.nr_samples = shape.samples;
      agx_shader_part part = {};
      const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      EXPECT_TRUE(ok) << agx_last_compile_refusal();
      if (ok) {
         EXPECT_FALSE(part.info.writes_sample_mask);
         EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_movmsk), 0u);
      }
      free(part.binary);
   }
   ralloc_free(b.shader);
}

/* The epilog names the kept samples in every depth/stencil word and colour
 * store, and updates no coverage either. */
static void
check_sample_discard_epilog(const sample_discard_shape &shape,
                            const agx_fs_epilog_link_info &link, bool blend,
                            unsigned api_mask)
{
   const unsigned all = BITFIELD_MASK(shape.samples);
   agx_fs_epilog_key fs = sample_discard_epilog_key(shape, link, blend);
   fs.defer_api_sample_mask = (api_mask & all) != all;
   fs.api_sample_mask = api_mask & all;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sample discard epilog");
   agx_nir_fs_epilog_g17p(&b, &fs);
   nir_validate_shader(b.shader, "sample discard epilog");

   unsigned kills = 0, zs = 0, stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_demote_samples:
         case nir_intrinsic_sample_mask_agx:
            kills++;
            break;
         case nir_intrinsic_store_zs_agx:
            zs++;
            EXPECT_TRUE(mask_within_exported_samples(intr->src[0].ssa));
            break;
         case nir_intrinsic_store_local_pixel_agx:
            stores++;
            EXPECT_TRUE(mask_within_exported_samples(intr->src[1].ssa));
            EXPECT_TRUE(mask_reaches_load_sample_mask(intr->src[1].ssa));
            break;
         default:
            break;
         }
      }
   }
   const unsigned kept = util_bitcount(api_mask & all);
   EXPECT_EQ(kills, 0u);
   EXPECT_EQ(zs, kept);
   EXPECT_EQ(stores, kept * shape.targets);

   agx_preprocess_nir(b.shader);
   agx_nir_lower_g17p_tile_samples(b.shader, shape.samples);
   agx_shader_part part = {};
   const bool ok = compile_sample_discard_epilog(b.shader, fs, shape, &part);
   EXPECT_TRUE(ok) << agx_last_compile_refusal();
   if (ok) {
      EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_movmsk), 0u);
      EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_depthf), kept);
      /* The pass type has to allow for the samples that the stores leave. */
      EXPECT_TRUE(part.info.writes_sample_mask);
      if (shape.targets) {
         EXPECT_TRUE(part.info.reads_tib);
      }
   }
   free(part.binary);
   ralloc_free(b.shader);
}

/* On AGX3B a MOVMSK that kills some of a multisampled pixel's samples runs the
 * depth/stencil tests on the others. Ahead of a sample-shaded shader's own
 * depth or stencil writes, that tests them with the interpolated depth, and
 * they lose the depth and colour that the shader wrote (#4030). */
TEST(G17PMsaaEpilog, SampleShadedDiscardWithDepthKillsNoSample)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      for (unsigned samples : {2u, 4u}) {
         for (unsigned zs : {1u, 2u, 3u}) {
            for (bool writes_memory : {false, true}) {
               for (unsigned targets : {0u, 1u, 4u}) {
                  const sample_discard_shape shape = {
                     chip, samples, (zs & 1) != 0, (zs & 2) != 0,
                     writes_memory, targets};
                  SCOPED_TRACE(::testing::Message()
                               << "chip=" << chip << " samples=" << samples
                               << " write_z=" << shape.write_z
                               << " write_s=" << shape.write_s
                               << " memory=" << writes_memory
                               << " targets=" << targets);
                  agx_fs_epilog_link_info link = {};
                  check_sample_discard_main(shape, &link);
                  for (bool blend : {false, true}) {
                     if (blend && !targets)
                        continue;
                     for (unsigned api_mask : {0xffu, 0x5u}) {
                        SCOPED_TRACE(::testing::Message()
                                     << "epilog blend=" << blend
                                     << " api_mask=" << api_mask);
                        check_sample_discard_epilog(shape, link, blend,
                                                    api_mask);
                     }
                  }
               }
            }
         }
      }
   }
}

/* One sample has no survivor to test twice, and its depth word has no mask: the
 * kill has to stay. This also shows that the test above can see a MOVMSK. */
TEST(G17PMsaaEpilog, SingleSampleDiscardWithDepthKeepsTheKill)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(chip);
      const sample_discard_shape shape = {chip, 1, true, false, true, 1};
      agx_fs_epilog_link_info link = {};
      link.loc_written = 1;
      link.size_32 = 1;
      link.colour_comps = 0xf;
      link.write_z = true;
      link.sample_mask_after_force_early = true;
      const agx_fs_epilog_key fs =
         sample_discard_epilog_key(shape, link, false);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "1x discard epilog");
      agx_nir_fs_epilog_g17p(&b, &fs);
      agx_preprocess_nir(b.shader);
      agx_nir_lower_g17p_tile_samples(b.shader, 1);
      agx_shader_part part = {};
      const bool ok = compile_sample_discard_epilog(b.shader, fs, shape, &part);
      EXPECT_TRUE(ok) << agx_last_compile_refusal();
      if (ok) {
         EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_movmsk), 1u);
         EXPECT_EQ(count_agx3b_instrs(part, AGX3_MN_depthf), 1u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* The other ISAs keep the discard in the main part. */
TEST(G17PMsaaEpilog, SampleShadedDiscardWithDepthStaysInOtherMains)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (unsigned samples : {2u, 4u}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " samples=" << samples);
         nir_builder b = build_sample_discard_main(
            {chip, samples, true, false, false, 1});
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_fs_epilog_link_info link = {};
         agx_nir_lower_fs_output_to_epilog_for_device(b.shader, chip, &link);
         EXPECT_FALSE(link.sample_mask_after_force_early);

         unsigned demotes = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               demotes += instr->type == nir_instr_type_intrinsic &&
                          nir_instr_as_intrinsic(instr)->intrinsic ==
                             nir_intrinsic_demote_samples;
            }
         }
         EXPECT_EQ(demotes, 1u);
         ralloc_free(b.shader);
      }
   }
}

TEST(G17PMsaaEpilog, AlreadyRanZsMultisampleAlphaToCoverageSpilledDominance)
{
   const enum pipe_format formats[8] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S}) {
      for (bool also_sample_mask : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " sm=" << also_sample_mask);
         agx_fs_epilog_key fs = {};
         fs.nr_samples = 4;
         fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
         fs.max_bytes_per_tile = 32768;
         fs.max_samples_per_tile = 2048;
         agx_fs_epilog_apply_device_policy(chip, &fs);
         fs.native_spills = true;
         fs.link.already_ran_zs = true;
         fs.link.sample_mask_after_force_early = also_sample_mask;
         fs.blend.alpha_to_coverage = true;
         for (unsigned rt = 0; rt < 8; ++rt) {
            fs.remap[rt] = rt;
            fs.link.loc_written |= BITFIELD_BIT(rt);
            fs.link.size_32 |= BITFIELD_BIT(rt);
            fs.link.colour_comps |= 0xfu << (rt * 4);
            fs.rt_formats[rt] = formats[rt];
            fs.blend.rt[rt].colormask = 0xf;
            fs.blend.rt[rt].mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
         }
         const agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(&fs);
         ASSERT_TRUE(agx_tilebuffer_spills(&tib));

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options,
            "already-ran-zs-spilled-a2c");
         agx_nir_fs_epilog_g17p(&b, &fs);
         nir_validate_shader(b.shader, "already-ran-zs-spilled-a2c preopt");
         agx_preprocess_nir(b.shader);
         agx_nir_hoist_g17p_zs_writes(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, 4);
         nir_validate_shader(b.shader, "already-ran-zs-spilled-a2c postopt");

         unsigned kills = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               kills += op == nir_intrinsic_sample_mask_agx ||
                        op == nir_intrinsic_demote_samples;
            }
         }
         EXPECT_EQ(kills, 0u);
         EXPECT_TRUE(b.shader->info.fs.uses_fbfetch_output);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.secondary = true;
         key.g17p_emrt = true;
         for (unsigned rt = 0; rt < 8; ++rt) {
            if (!tib.spilled[rt])
               BITSET_SET(key.g17p_tile_partitions, tib._offset_B[rt]);
         }
         if (BITSET_COUNT(key.g17p_tile_partitions) < 2)
            BITSET_ZERO(key.g17p_tile_partitions);
         key.fs.nr_samples = 4;
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(G17PMsaaEpilog, AlreadyRanZsSingleSampleKeepsKillOnlyMask)
{
   agx_fs_epilog_key fs = {};
   fs.nr_samples = 1;
   fs.max_sample_size_B = AGX_G17P_MAX_BYTES_PER_SAMPLE;
   fs.max_bytes_per_tile = 32768;
   fs.max_samples_per_tile = 2048;
   agx_fs_epilog_apply_device_policy(AGX_CHIP_G16G, &fs);
   for (auto &r : fs.remap)
      r = -1;
   fs.remap[0] = 0;
   fs.link.loc_written = 1;
   fs.link.size_32 = 1;
   fs.link.colour_comps = 0xf;
   fs.link.already_ran_zs = true;
   fs.link.sample_mask_after_force_early = true;
   fs.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   fs.blend.rt[0].colormask = 0xf;
   fs.blend.rt[0].mode = agx_pack_blend_standard(
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
      PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "already-ran-zs-1x");
   agx_nir_fs_epilog_g17p(&b, &fs);
   nir_validate_shader(b.shader, "already-ran-zs-1x");

   unsigned kills = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
            kills++;
            EXPECT_TRUE(nir_src_is_const(intr->src[1]));
            if (nir_src_is_const(intr->src[1])) {
               EXPECT_EQ(nir_src_as_uint(intr->src[1]), 0u);
            }
         }
      }
   }
   EXPECT_EQ(kills, 1u);
   EXPECT_TRUE(b.shader->info.fs.uses_fbfetch_output);
   ralloc_free(b.shader);
}

TEST(G17PMsaaEpilog, UnrollForceEarlyPreservesApiSampleMask)
{
   enum mask_mode { MODE_PLAIN, MODE_SYSVAL, MODE_LOWERED_ROOT };
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (unsigned samples : {2u, 4u, 8u}) {
         if (samples == 8u && chip != AGX_CHIP_G17S)
            continue;
         for (mask_mode mode : {MODE_PLAIN, MODE_SYSVAL, MODE_LOWERED_ROOT}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "force-early-unroll");
            b.shader->info.fs.early_fragment_tests = true;
            b.shader->info.fs.uses_sample_shading = true;

            nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                                nir_imm_intN_t(&b, 0xff, 16));
            nir_def *sid = nir_u2f32(&b, nir_load_sample_id(&b));
            nir_export_agx(&b, nir_vec4(&b, sid, sid, sid, sid),
                           .base = AGX_ABI_FOUT_COLOUR(0));

            if (mode != MODE_PLAIN) {
               EXPECT_TRUE(agx_nir_apply_api_mask_to_force_early(b.shader, chip));
            }
         if (mode == MODE_LOWERED_ROOT) {
            /* Simulate a caller that already lowered load_api_sample_mask_agx
             * to a root-table load before unrolling. */
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_load_api_sample_mask_agx)
                     continue;
                  nir_builder rb = nir_builder_at(nir_before_instr(instr));
                  nir_def *base = nir_load_preamble(&rb, 1, 64, .base = 0);
                  nir_def *addr = nir_iadd_imm(&rb, base, 64);
                  nir_def *val = nir_load_global_constant(&rb, 1, 16, addr);
                  nir_def_rewrite_uses(&intr->def, val);
                  nir_instr_remove(instr);
               }
            }
         }

         struct agx_fs_epilog_link_info link = {};
         link.loc_written = 1;
         link.size_32 = 1;
         link.colour_comps = 0xf;
         EXPECT_TRUE(agx_nir_lower_g17p_sample_shading_file(
            b.shader, &link, samples,
            agx_chip_hal300_path(chip) ? 256u : 128u,
            agx_chip_hal300_path(chip)));
         nir_validate_shader(b.shader, "unrolled-force-early");

         unsigned mask_updates = 0;
         unsigned source_loads = 0;
         nir_intrinsic_instr *mask_intr = NULL;
         nir_intrinsic_instr *source_intr = NULL;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if ((mode == MODE_SYSVAL &&
                    intr->intrinsic == nir_intrinsic_load_api_sample_mask_agx) ||
                   (mode == MODE_LOWERED_ROOT &&
                    intr->intrinsic == nir_intrinsic_load_global_constant)) {
                  source_loads++;
                  source_intr = intr;
               } else if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
                  mask_updates++;
                  mask_intr = intr;
               }
            }
         }

         ASSERT_EQ(mask_updates, 1u);
         EXPECT_EQ(source_loads, mode == MODE_PLAIN ? 0u : 1u);
         ASSERT_NE(mask_intr, nullptr);
         ASSERT_TRUE(nir_src_is_const(mask_intr->src[0]));
         EXPECT_EQ(nir_src_as_uint(mask_intr->src[0]), 0xffu);

         if (mode == MODE_PLAIN) {
            ASSERT_TRUE(nir_src_is_const(mask_intr->src[1]));
            EXPECT_EQ(nir_src_as_uint(mask_intr->src[1]), 0xffu);
         } else {
            EXPECT_FALSE(nir_src_is_const(mask_intr->src[1]));
            ASSERT_NE(source_intr, nullptr);
            /* Substitute concrete API mask 0x5 and fold to verify exact math. */
            nir_builder fb = nir_builder_at(nir_before_instr(&source_intr->instr));
            nir_def *const_mask =
               nir_imm_intN_t(&fb, 0x5u, source_intr->def.bit_size);
            nir_def_rewrite_uses(&source_intr->def, const_mask);
            nir_instr_remove(&source_intr->instr);
            nir_opt_constant_folding(b.shader);
            ASSERT_TRUE(nir_src_is_const(mask_intr->src[1]));
            EXPECT_EQ(nir_src_as_uint(mask_intr->src[1]), 0x5u);
         }
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(G17PMsaaEpilog, UnrollForceEarlyLocalReadBackendCompiles)
{
   enum lr_mask_case {
      LR_PLAIN,
      LR_CONST_ALL,
      LR_CONST_PARTIAL,
      LR_CONST_ZERO,
      LR_RUNTIME_LOAD,
   };

   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   for (enum agx_chip chip : chips) {
      for (unsigned samples : {2u, 4u}) {
         const unsigned partial = samples == 2u ? 0x1u : 0x5u;
         auto compile_case = [&](lr_mask_case mode, agx_shader_part *out) -> bool {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "force-early-lr-msaa");
            b.shader->info.fs.early_fragment_tests = true;
            b.shader->info.fs.uses_sample_shading = true;
            b.shader->info.writes_memory = true;

            nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                                nir_imm_intN_t(&b, 0xff, 16));
            nir_def *sid = nir_load_sample_id(&b);
            nir_def *buf_addr = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_store_global(&b, sid, buf_addr, .write_mask = 0x1,
                             .align_mul = 4);

            nir_def *prior = nir_load_local_pixel_agx(
               &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
               .format = PIPE_FORMAT_R8_UNORM, .target = 0);
            nir_def *scale =
               nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, sid), 0.1f), 0.5f);
            nir_def *col = nir_vec4(&b, nir_fmul(&b, nir_channel(&b, prior, 0), scale),
                                    nir_channel(&b, prior, 1),
                                    nir_channel(&b, prior, 2),
                                    nir_imm_float(&b, 1.0f));
            nir_store_local_pixel_agx(
               &b, col, nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
               .base = 0, .write_mask = 0xf, .format = PIPE_FORMAT_R8_UNORM,
               .target = 0);

            if (mode != LR_PLAIN) {
               EXPECT_TRUE(agx_nir_apply_api_mask_to_force_early(b.shader, chip));
               nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
                  nir_foreach_instr_safe(instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic != nir_intrinsic_load_api_sample_mask_agx)
                        continue;
                     nir_builder rb = nir_builder_at(nir_before_instr(instr));
                     nir_def *val = NULL;
                     if (mode == LR_RUNTIME_LOAD) {
                        nir_def *base = nir_load_preamble(&rb, 1, 64, .base = 0);
                        nir_def *addr = nir_iadd_imm(&rb, base, 64);
                        val = nir_load_global_constant(&rb, 1, 16, addr);
                     } else {
                        const unsigned c = mode == LR_CONST_ALL     ? 0xffu
                                         : mode == LR_CONST_PARTIAL ? partial
                                                                    : 0x0u;
                        val = nir_imm_intN_t(&rb, c, intr->def.bit_size);
                     }
                     nir_def_rewrite_uses(&intr->def, val);
                     nir_instr_remove(instr);
                  }
               }
               nir_opt_constant_folding(b.shader);
               nir_opt_dce(b.shader);
            }

            struct agx_g17p_colour_layout layout;
            agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(0),
                                        BITFIELD_BIT(0), 0xf, false);
            EXPECT_TRUE(agx_nir_lower_to_per_sample(b.shader));
            EXPECT_TRUE(
               agx_nir_unroll_g17p_samples_layout(b.shader, samples, &layout));

            bool progress;
            do {
               progress = false;
               progress |= nir_opt_constant_folding(b.shader);
               progress |= nir_opt_algebraic(b.shader);
               progress |= nir_opt_dce(b.shader);
            } while (progress);
            agx_nir_hoist_g17p_zs_writes(b.shader);
            agx_nir_lower_g17p_tile_samples(b.shader, samples);
            b.shader->info.fs.uses_sample_shading = false;
            agx_preprocess_nir(b.shader);

            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = chip;
            key.no_preamble = true;
            key.agx3_local_read = true;
            key.fs.nr_samples = samples;
            key.reserved_preamble = 8;

            bool ok = agx_compile_shader_nir(b.shader, &key, out);
            ralloc_free(b.shader);
            return ok;
         };

         agx_shader_part plain = {}, all_ones = {}, part_mask = {}, zero_mask = {},
                         runtime = {};
         ASSERT_TRUE(compile_case(LR_PLAIN, &plain)) << agx_last_compile_refusal();
         ASSERT_TRUE(compile_case(LR_CONST_ALL, &all_ones))
            << agx_last_compile_refusal();
         ASSERT_TRUE(compile_case(LR_CONST_PARTIAL, &part_mask))
            << agx_last_compile_refusal();
         ASSERT_TRUE(compile_case(LR_CONST_ZERO, &zero_mask))
            << agx_last_compile_refusal();

         EXPECT_TRUE(all_ones.info.agx3_colour_link.entry_emitted);
         EXPECT_NE(all_ones.info.agx3_colour_link.colour_classes, 0u);
         EXPECT_TRUE(part_mask.info.agx3_colour_link.entry_emitted);
         EXPECT_NE(part_mask.info.agx3_colour_link.colour_classes, 0u);
         EXPECT_TRUE(zero_mask.info.agx3_colour_link.entry_emitted);
         EXPECT_NE(zero_mask.info.agx3_colour_link.colour_classes, 0u);

         /* Folded all-ones mask emits the exact same binary as plain 0xff/0xff. */
         ASSERT_EQ(plain.info.main_size, all_ones.info.main_size);
         EXPECT_EQ(memcmp((const uint8_t *)plain.binary + plain.info.main_offset,
                          (const uint8_t *)all_ones.binary + all_ones.info.main_offset,
                          plain.info.main_size),
                   0);

         /* Partial and zero masks produce distinct valid local-read programs. */
         auto same_bin = [](const agx_shader_part &a, const agx_shader_part &b) {
            return a.info.main_size == b.info.main_size &&
                   memcmp((const uint8_t *)a.binary + a.info.main_offset,
                          (const uint8_t *)b.binary + b.info.main_offset,
                          a.info.main_size) == 0;
         };
         EXPECT_FALSE(same_bin(all_ones, part_mask));
         EXPECT_FALSE(same_bin(all_ones, zero_mask));
         EXPECT_FALSE(same_bin(part_mask, zero_mask));

         /* Negative control: leaving a runtime root load un-folded triggers the
          * AGX3B split into control flow and backend local-read refusal. */
         EXPECT_FALSE(compile_case(LR_RUNTIME_LOAD, &runtime));

         free(plain.binary);
         free(all_ones.binary);
         free(part_mask.binary);
         free(zero_mask.binary);
         free(runtime.binary);
      }
   }
}

TEST(G17PMsaaEpilog, LocalReadEquivReusesPackedNormAndIntProbeWords)
{
   struct Case {
      const char *name;
      enum pipe_format fmt;
      unsigned comps;
      unsigned bit_size;
      bool is_int;
      bool expect_reuse;
      unsigned expect_unpack_format;
      unsigned expect_unpack_local;
   };

   static const Case cases[] = {
      {"rgb10a2_4x32", PIPE_FORMAT_R10G10B10A2_UNORM, 4, 32, false, true, 3, 0},
      {"rg11b10f_3x32", PIPE_FORMAT_R11G11B10_FLOAT, 3, 32, false, true, 3, 0},
      {"rg11b10f_4x32", PIPE_FORMAT_R11G11B10_FLOAT, 4, 32, false, true, 3, 0},
      {"u16norm_2x16", PIPE_FORMAT_R16_UNORM, 2, 16, false, true, 3, 0},
      {"u16norm_2x32", PIPE_FORMAT_R16_UNORM, 2, 32, false, true, 3, 0},
      {"u16norm_4x16", PIPE_FORMAT_R16_UNORM, 4, 16, false, true, 6, 0},
      {"u16norm_4x32", PIPE_FORMAT_R16_UNORM, 4, 32, false, true, 6, 0},
      {"u16norm_1x32", PIPE_FORMAT_R16_UNORM, 1, 32, false, true, 3, 0},
      {"s16norm_4x32", PIPE_FORMAT_R16_SNORM, 4, 32, false, true, 6, 0},
      {"u8norm_2x16", PIPE_FORMAT_R8_UNORM, 2, 16, false, true, 0, 3},
      {"u8norm_2x32", PIPE_FORMAT_R8_UNORM, 2, 32, false, true, 0, 3},
      {"i8_4x16", PIPE_FORMAT_R8_UINT, 4, 16, true, true, 0, 0},
      {"i8_4x32", PIPE_FORMAT_R8_UINT, 4, 32, true, true, 0, 0},
      {"i8_2x16", PIPE_FORMAT_R8_UINT, 2, 16, true, true, 0, 0},
      {"f16_1x16", PIPE_FORMAT_R16_FLOAT, 1, 16, false, true, 0, 0},
      {"f16_1x32", PIPE_FORMAT_R16_FLOAT, 1, 32, false, true, 0, 0},
      /* Negative control: RGB9E5 is not accepted by agx_emit_unpack_format. */
      {"rgb9e5_4x32_no_reuse", PIPE_FORMAT_R9G9B9E5_FLOAT, 4, 32, false, false,
       0, 0},
   };

   const unsigned samples = 4;

   for (enum agx_chip chip : {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G}) {
      for (const Case &c : cases) {
         SCOPED_TRACE(::testing::Message() << "chip=" << chip << " " << c.name);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "equiv-reuse-%s", c.name);
         b.shader->info.fs.uses_sample_shading = true;
         b.shader->info.fs.uses_fbfetch_output = true;

         nir_intrinsic_instr *ld = nir_intrinsic_instr_create(
            b.shader, nir_intrinsic_load_local_pixel_agx);
         ld->num_components = c.comps;
         ld->src[0] = nir_src_for_ssa(nir_imm_intN_t(&b, 0xff, 16));
         nir_intrinsic_set_base(ld, 0);
         nir_intrinsic_set_format(ld, c.fmt);
         nir_intrinsic_set_target(ld, 0);
         nir_def_init(&ld->instr, &ld->def, c.comps, c.bit_size);
         nir_builder_instr_insert(&b, &ld->instr);

         nir_def *val = &ld->def;
         if (c.is_int)
            val = nir_u2f32(&b, val);
         else if (c.bit_size == 16)
            val = nir_f2f32(&b, val);

         /* Keep every loaded component live so DCE retains all unpack lanes. */
         nir_def *sum = nir_channel(&b, val, 0);
         for (unsigned i = 1; i < c.comps; ++i)
            sum = nir_fadd(&b, sum, nir_channel(&b, val, i));
         nir_def *out = nir_vec4(&b, sum, sum, sum, sum);
         equiv_test_store_pixel(&b, out, 8, 1);

         struct agx_g17p_colour_layout layout;
         agx_g17p_colour_layout_init(&layout, BITFIELD_BIT(1), BITFIELD_BIT(1),
                                     0xf, false);
         ASSERT_TRUE(agx_nir_lower_to_per_sample(b.shader));
         ASSERT_TRUE(
            agx_nir_unroll_g17p_samples_equiv(b.shader, samples, &layout));

         bool progress;
         do {
            progress = false;
            progress |= nir_opt_constant_folding(b.shader);
            progress |= nir_opt_algebraic(b.shader);
            progress |= nir_opt_dce(b.shader);
         } while (progress);
         agx_nir_hoist_g17p_zs_writes(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
         b.shader->info.fs.uses_sample_shading = false;
         nir_validate_shader(b.shader, c.name);

         unsigned loads = 0, unpack_fmt = 0, unpack_local = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               loads += op == nir_intrinsic_load_local_pixel_agx;
               unpack_fmt += op == nir_intrinsic_unpack_format_agx;
               unpack_local += op == nir_intrinsic_unpack_local_pixel_agx;
            }
         }

         EXPECT_EQ(loads, c.expect_reuse ? 6u : 7u);
         EXPECT_EQ(unpack_fmt, c.expect_unpack_format);
         EXPECT_EQ(unpack_local, c.expect_unpack_local);

         agx_preprocess_nir(b.shader);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.agx3_local_read = true;
         key.fs.nr_samples = samples;
         BITSET_SET(key.g17p_tile_partitions, 0);
         BITSET_SET(key.g17p_tile_partitions, 8);
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         EXPECT_EQ(part.info.scratch_size, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* Single-sample spilled render targets must test bit 0 ((samples & 1) != 0)
 * rather than samples != 0, predicate on !helper_invocation on AGX3 (G17P/
 * G17S/G18G) while leaving AGX2 untouched, fold 1x alpha-to-coverage into
 * write_samples when spilling, and never mark epilogs writes_memory = true. */
TEST_F(G17PMSAAEpilog, SingleSampleSpillBit0HelperPredicateAndA2C)
{
   /* 1. Direct agx_nir_lower_tilebuffer_with_conversions_info() checks for
    *    1x spilled RT: samples == 0xFE (bit 0 clear, upper bits set) must fold
    *    away the store; samples == 0x01 must keep it; AGX3 emits
    *    load_helper_invocation + ACCESS_INCLUDE_HELPERS while AGX2 does not. */
   enum TargetKind { TK_AGX2, TK_G17P_M5, TK_G18G };
   for (TargetKind tk : {TK_AGX2, TK_G17P_M5, TK_G18G}) {
      const bool lower_g17p = tk == TK_G17P_M5;
      const bool x_alpha_one = tk == TK_G18G;
      const bool expect_helper = lower_g17p || x_alpha_one;

      for (uint16_t sample_mask : {uint16_t(0xfe), uint16_t(0x01)}) {
         SCOPED_TRACE(::testing::Message()
                      << "tk=" << tk << " sample_mask=0x" << std::hex
                      << sample_mask);
         enum pipe_format fmts[2] = {
            PIPE_FORMAT_R32G32B32A32_FLOAT,
            PIPE_FORMAT_R32G32B32A32_FLOAT,
         };
         struct agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout_with_limits(fmts, 2, 1, false, 16,
                                                    32768, 2048);
         ASSERT_FALSE(tib.spilled[0]);
         ASSERT_TRUE(tib.spilled[1]);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "spill-1x-bit0");
         nir_def *samples = nir_imm_intN_t(&b, sample_mask, 16);
         nir_def *col = nir_imm_vec4(&b, 1.0f, 0.5f, 0.25f, 1.0f);
         nir_store_output(&b, col, nir_imm_int(&b, 0), .base = 1,
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = FRAG_RESULT_DATA1,
                                           .num_slots = 1});
         b.shader->info.io_lowered = true;
         b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA1);

         uint8_t colormasks[8] = {0xf, 0xf};
         unsigned bindless_base = 16;
         bool translucent = false;
         agx_nir_lower_tilebuffer_with_conversions_info(
            b.shader, &tib, colormasks, &bindless_base, samples, &translucent,
            false, false, false, false, lower_g17p, x_alpha_one, false, NULL);

         EXPECT_FALSE(b.shader->info.writes_memory);

         bool progress;
         do {
            progress = false;
            progress |= nir_opt_constant_folding(b.shader);
            progress |= nir_opt_algebraic(b.shader);
            progress |= nir_opt_dead_cf(b.shader);
            progress |= nir_opt_dce(b.shader);
         } while (progress);
         nir_validate_shader(b.shader, "spill-1x-bit0");

         unsigned img_stores = 0, helper_loads = 0;
         unsigned include_helpers_stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_bindless_image_store) {
                  img_stores++;
                  if (nir_intrinsic_access(in) & ACCESS_INCLUDE_HELPERS)
                     include_helpers_stores++;
               } else if (in->intrinsic ==
                          nir_intrinsic_load_helper_invocation) {
                  helper_loads++;
               }
            }
         }

         if (sample_mask == 0xfe) {
            EXPECT_EQ(img_stores, 0u);
            EXPECT_EQ(helper_loads, 0u);
         } else {
            EXPECT_EQ(img_stores, 1u);
            EXPECT_EQ(helper_loads, expect_helper ? 1u : 0u);
            EXPECT_EQ(include_helpers_stores, expect_helper ? 1u : 0u);
         }
         ralloc_free(b.shader);
      }
   }

   /* 2. Full 1x spilled + alpha-to-coverage epilogs across G17P (AGX3B),
    *    G17S (M5/AGX3C), and G18G (AGX3D), plus non-spilled 1x fast path. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (bool spill : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << chip << " spill=" << spill);
         agx_fs_epilog_key fs = {};
         const unsigned targets = spill ? 3u : 1u;
         fs.nr_samples = 1;
         fs.blend.alpha_to_coverage = true;
         fs.max_sample_size_B = spill ? 16 : 64;
         fs.max_bytes_per_tile = 32768;
         fs.max_samples_per_tile = 2048;
         fs.native_spills = true;
         fs.emrt_heap_base = 16;
         fs.blend_constant_base = 20;
         fs.link.loc_written = (uint8_t)BITFIELD_MASK(targets);
         fs.link.size_32 = (uint8_t)BITFIELD_MASK(targets);
         fs.link.colour_comps = BITFIELD_MASK(4 * targets);
         for (unsigned rt = 0; rt < targets; ++rt) {
            fs.rt_formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;
            fs.remap[rt] = rt;
            fs.blend.rt[rt].colormask = 0xf;
            fs.blend.rt[rt].mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO);
         }
         agx_fs_epilog_apply_device_policy(chip, &fs);

         const agx_tilebuffer_layout tib =
            agx_build_tilebuffer_layout_with_limits(
               fs.rt_formats, targets, 1, false, fs.max_sample_size_B,
               fs.max_bytes_per_tile, fs.max_samples_per_tile);
         ASSERT_EQ(agx_tilebuffer_spills(&tib), spill);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "spill-1x-a2c");
         if (chip == AGX_CHIP_G18G)
            agx_nir_fs_epilog(&b, &fs);
         else
            agx_nir_fs_epilog_g17p(&b, &fs);
         EXPECT_FALSE(b.shader->info.writes_memory);
         nir_validate_shader(b.shader, "spill-1x-a2c");

         unsigned img_stores = 0, helper_loads = 0, sample_mask_updates = 0;
         unsigned local_stores = 0;
         bool seen_img_store = false;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_sample_mask_agx ||
                   in->intrinsic == nir_intrinsic_demote_samples) {
                  EXPECT_FALSE(seen_img_store)
                     << "1x A2C coverage update must precede spilled stores";
                  sample_mask_updates++;
               } else if (in->intrinsic == nir_intrinsic_bindless_image_store) {
                  seen_img_store = true;
                  img_stores++;
                  EXPECT_NE(nir_intrinsic_access(in) & ACCESS_INCLUDE_HELPERS,
                            0u);
               } else if (in->intrinsic ==
                          nir_intrinsic_load_helper_invocation) {
                  helper_loads++;
               } else if (in->intrinsic == nir_intrinsic_store_local_pixel_agx) {
                  local_stores++;
                  EXPECT_TRUE(nir_src_is_const(in->src[1]));
                  EXPECT_EQ(nir_src_as_uint(in->src[1]), 0xffu);
               }
            }
         }
         EXPECT_GE(sample_mask_updates, 1u);
         EXPECT_EQ(local_stores, 1u);
         if (spill) {
            EXPECT_EQ(img_stores, 2u);
            EXPECT_EQ(helper_loads, 2u);
         } else {
            EXPECT_EQ(img_stores, 0u);
            EXPECT_EQ(helper_loads, 0u);
         }

         /* Full preprocess + compile must succeed without spurious depth
          * writes (insert_late_test) on all three AGX3 generations. */
         agx_preprocess_nir(b.shader);
         if (chip == AGX_CHIP_G17P)
            agx_nir_hoist_g17p_zs_writes(b.shader);
         agx_nir_lower_g17p_tile_samples(b.shader, 1);

         unsigned depth_stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_zs_agx)
                  depth_stores++;
            }
         }
         EXPECT_EQ(depth_stores, 0u);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.secondary = true;
         key.g17p_emrt = spill;
         key.fs.nr_samples = 1;
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx_last_compile_refusal();
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(G17PMsaaEpilog, FeedbackLoopMaskedDepthWritesPrecedeColour)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "M5 masked depth writes");
   const unsigned api_mask = 0x03;
   for (unsigned s = 0; s < 8; ++s) {
      const unsigned covered = (1u << s) & api_mask;
      nir_store_zs_agx(&b, nir_imm_intN_t(&b, covered, 16),
                       nir_channel(&b, nir_load_frag_coord(&b), 2),
                       nir_undef(&b, 1, 16), .base = 1);
      if (covered)
         equiv_test_store_pixel(&b, nir_imm_vec4(&b, 1, 0, 0, 1), 0, 0);
   }

   ASSERT_TRUE(agx_nir_hoist_m5_zs_writes_after_reads(b.shader));
   nir_validate_shader(b.shader, "masked depth before colour");

   unsigned at = 0, writes = 0, written_samples = 0;
   unsigned last_write = 0, first_colour = 0;
   nir_foreach_instr(instr, nir_start_block(b.impl)) {
      ++at;
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
         ASSERT_TRUE(nir_src_is_const(intr->src[0]));
         written_samples |= nir_src_as_uint(intr->src[0]);
         last_write = at;
         ++writes;
      } else if (intr->intrinsic == nir_intrinsic_store_local_pixel_agx &&
                 !first_colour) {
         first_colour = at;
      }
   }
   EXPECT_EQ(writes, 2u);
   EXPECT_EQ(written_samples, api_mask);
   EXPECT_LT(last_write, first_colour);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

/* Why a read of a feedback loop shader cannot run first. */
enum class FeedbackRead {
   Movable,
   TileValue,
   Conditional,
   MemoryWrite,
   Interlock
};

/* The unrolled copies of an eight-sample shader that reads the depth attachment
 * it writes. Each kills, samples, writes its depth and stores its colour. */
static nir_shader *
build_feedback_loop_copies(FeedbackRead last)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "feedback loop copies");
   b.shader->info.writes_memory = last == FeedbackRead::MemoryWrite;
   b.shader->info.fs.sample_interlock_ordered = last == FeedbackRead::Interlock;
   nir_def *zero = nir_imm_intN_t(&b, 0, 16);

   for (unsigned s = 0; s < 8; ++s) {
      nir_def *mask = nir_imm_intN_t(&b, 1u << s, 16);
      nir_sample_mask_agx(&b, mask, zero);

      nir_def *xy = nir_u2f32(&b, nir_load_pixel_coord(&b));
      if (s == 7 && last == FeedbackRead::TileValue) {
         nir_def *tile = equiv_test_load_pixel(&b, 0, 0);
         xy = nir_fadd(&b, xy, nir_trim_vector(&b, tile, 2));
      }
      if (s == 7 && last == FeedbackRead::Conditional)
         nir_push_if(&b, nir_load_helper_invocation(&b, 1));
      if (last == FeedbackRead::Interlock)
         nir_begin_invocation_interlock(&b);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, xy);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      if (last == FeedbackRead::Interlock)
         nir_end_invocation_interlock(&b);
      if (s == 7 && last == FeedbackRead::Conditional)
         nir_pop_if(&b, NULL);

      nir_store_zs_agx(&b, mask, nir_channel(&b, nir_load_frag_coord(&b), 2),
                       nir_undef(&b, 1, 16), .base = 1);

      equiv_test_store_pixel(&b, nir_imm_vec4(&b, 1, 0, 0, 1), 0, 0);
   }
   return b.shader;
}

/* Where the reads, depth operations and colour accesses of a shader are. */
struct FeedbackOrder {
   unsigned reads = 0, first_read = 0, last_read = 0;
   unsigned first_depth = 0, last_depth = 0, first_colour = 0;
};

static FeedbackOrder
feedback_order(nir_shader *s)
{
   FeedbackOrder o;
   unsigned at = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         ++at;
         const bool read = instr->type == nir_instr_type_tex;
         bool depth = false, colour = false;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_sample_mask_agx:
            case nir_intrinsic_store_zs_agx:
               depth = true;
               break;
            case nir_intrinsic_load_local_pixel_agx:
            case nir_intrinsic_store_local_pixel_agx:
               colour = true;
               break;
            default:
               break;
            }
         }
         if (read) {
            o.reads++;
            o.first_read = o.first_read ? o.first_read : at;
            o.last_read = at;
         }
         if (depth) {
            o.first_depth = o.first_depth ? o.first_depth : at;
            o.last_depth = at;
         }
         if (colour && !o.first_colour)
            o.first_colour = at;
      }
   }
   return o;
}

TEST(G17PMsaaEpilog, FeedbackLoopReadsPrecedeHoistedDepthWrites)
{
   glsl_type_singleton_init_or_ref();
   nir_shader *s = build_feedback_loop_copies(FeedbackRead::Movable);
   ASSERT_TRUE(agx_nir_hoist_m5_zs_writes_after_reads(s));
   nir_validate_shader(s, "reads before depth writes");
   const FeedbackOrder o = feedback_order(s);
   EXPECT_EQ(o.reads, 8u);
   EXPECT_LT(o.last_read, o.first_depth);
   EXPECT_LT(o.last_depth, o.first_colour);
   ralloc_free(s);
   glsl_type_singleton_decref();
}

TEST(G17PMsaaEpilog, DepthHoistWithoutFeedbackLoopLeavesReadsInPlace)
{
   glsl_type_singleton_init_or_ref();
   nir_shader *s = build_feedback_loop_copies(FeedbackRead::Movable);
   ASSERT_TRUE(agx_nir_hoist_m5_zs_writes(s));
   const FeedbackOrder o = feedback_order(s);
   EXPECT_EQ(o.reads, 8u);
   EXPECT_GT(o.first_read, o.last_depth);
   ralloc_free(s);
   glsl_type_singleton_decref();
}

TEST(G17PMsaaEpilog, FeedbackLoopReadThatCannotMoveKeepsDepthWritesInPlace)
{
   glsl_type_singleton_init_or_ref();
   for (FeedbackRead last :
        {FeedbackRead::TileValue, FeedbackRead::Conditional,
         FeedbackRead::MemoryWrite, FeedbackRead::Interlock}) {
      SCOPED_TRACE((int)last);
      /* Two clones, so that both print the same SSA indices. */
      nir_shader *copies = build_feedback_loop_copies(last);
      nir_shader *before = nir_shader_clone(NULL, copies);
      nir_shader *after = nir_shader_clone(NULL, copies);
      EXPECT_FALSE(agx_nir_hoist_m5_zs_writes_after_reads(after));
      EXPECT_STREQ(nir_shader_as_str(after, after),
                   nir_shader_as_str(before, before));
      ralloc_free(before);
      ralloc_free(after);
      ralloc_free(copies);
   }
   glsl_type_singleton_decref();
}

TEST(G17PMsaaEpilog, M5MaskedDepthWritesPrecedeColour)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "M5 masked depth writes");
   const unsigned api_mask = 0x03;
   for (unsigned s = 0; s < 8; ++s) {
      const unsigned covered = (1u << s) & api_mask;
      nir_store_zs_agx(&b, nir_imm_intN_t(&b, covered, 16),
                       nir_channel(&b, nir_load_frag_coord(&b), 2),
                       nir_undef(&b, 1, 16), .base = 1);
      if (covered)
         equiv_test_store_pixel(&b, nir_imm_vec4(&b, 1, 0, 0, 1), 0, 0);
   }

   ASSERT_TRUE(agx_nir_hoist_m5_zs_writes(b.shader));
   nir_validate_shader(b.shader, "masked depth before colour");
   const FeedbackOrder o = feedback_order(b.shader);
   EXPECT_LT(o.last_depth, o.first_colour);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}
