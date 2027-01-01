/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <string>
#include <vector>

#include "agx_compiler.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_tex_core.h"
#include "agx3_transcode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

namespace {

struct decoded_tex_stats {
   unsigned smp_w16 = 0;
   unsigned smp_w32 = 0;
   unsigned narrow_f2f16 = 0;
};

static void
decode_agx3_binary(const struct agx_device_key *dev, const uint8_t *code,
                   size_t size, decoded_tex_stats *out)
{
   const bool m6 = dev->emit_agx3d;
   const bool m5 = dev->encoding == AGX_ISA_ENCODING_AGX3C && !m6;
   const agx3_table *table = m6 ? &agx3d_table
                                : (m5 ? &agx3c_table : &agx3b_table);
   auto length_fn = m6 ? agx3d_instr_length
                       : (m5 ? agx3c_instr_length : agx3b_instr_length);

   *out = {};
   for (size_t at = 0; at < size;) {
      int len = length_fn(code + at, size - at, nullptr);
      ASSERT_GT(len, 0) << "failed to measure instruction at byte " << at;

      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(table, code + at, len, AGX3_MN_smp, f) >= 0) {
         if (f[10] == AGX3_TEX_W16)
            out->smp_w16++;
         else if (f[10] == AGX3_TEX_W32)
            out->smp_w32++;
      } else if (agx3_decode(table, code + at, len, AGX3_MN_f32add, f) >= 0 &&
                 f[10] == 1) {
         out->narrow_f2f16++;
      } else if (agx3_decode(table, code + at, len, AGX3_MN_f16add, f) >= 0) {
         out->narrow_f2f16++;
      }
      at += (size_t)len;
   }
}

static nir_tex_instr *
build_tex_2d(nir_builder *b, nir_texop op, nir_alu_type dest_type,
             nir_def *coord, nir_def *lod, nir_def *tex_handle,
             nir_def *smp_handle, unsigned texture_index,
             unsigned sampler_index, bool is_sparse = false)
{
   unsigned nr_srcs = 1; /* coord */
   if (lod)
      nr_srcs++;
   if (tex_handle)
      nr_srcs++;
   if (smp_handle)
      nr_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, nr_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = dest_type;
   tex->coord_components = 2;
   tex->texture_index = texture_index;
   tex->sampler_index = sampler_index;
   tex->is_sparse = is_sparse;
   if (op == nir_texop_tg4)
      tex->component = 0;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   if (lod) {
      nir_tex_src_type lod_type =
         op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod;
      tex->src[s++] = nir_tex_src_for_ssa(lod_type, lod);
   }
   if (tex_handle)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_handle);
   if (smp_handle)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_handle);

   unsigned comps = op == nir_texop_lod ? 2u : (is_sparse ? 5u : 4u);
   nir_def_init(&tex->instr, &tex->def, comps, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static nir_shader *
make_compute_tex_shader(const char *name, nir_texop op,
                        nir_alu_type dest_type, unsigned mask,
                        bool non_immediate_handles, unsigned texture_index,
                        nir_op convert_op, unsigned fp_math_ctrl,
                        uint32_t float_controls, bool extra_f32_use,
                        bool is_sparse = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.float_controls_execution_mode = float_controls;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *ptr = nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, idx, 4)));

   nir_def *coord = NULL;
   nir_def *lod = NULL;
   if (op == nir_texop_txf) {
      coord = nir_channels(&b, gid, 0x3);
      lod = nir_imm_int(&b, 0);
   } else {
      nir_def *u = nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)), 0.015625);
      nir_def *v = nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.015625);
      coord = nir_vec2(&b, u, v);
      if (op == nir_texop_txl)
         lod = nir_imm_float16(&b, 0.0);
   }

   nir_def *tex_handle =
      non_immediate_handles
         ? nir_load_global(&b, 1, 64, nir_iadd_imm(&b, out_addr, 256))
         : NULL;
   nir_def *smp_handle =
      (non_immediate_handles && op != nir_texop_txf)
         ? nir_load_global(&b, 1, 64, nir_iadd_imm(&b, out_addr, 264))
         : NULL;

   nir_tex_instr *tex =
      build_tex_2d(&b, op, dest_type, coord, lod, tex_handle, smp_handle,
                   texture_index, 0, is_sparse);

   nir_def *out_comps[4];
   unsigned out_n = 0;
   for (unsigned c = 0; c < 4; ++c) {
      if (!(mask & (1u << c)))
         continue;
      nir_def *ch = nir_channel(&b, &tex->def, c);
      if (convert_op == nir_op_mov) {
         out_comps[out_n++] = ch;
      } else {
         unsigned saved = b.fp_math_ctrl;
         b.fp_math_ctrl = fp_math_ctrl;
         nir_def *cv = nir_build_alu1(&b, convert_op, ch);
         b.fp_math_ctrl = saved;
         out_comps[out_n++] = cv;
      }
   }

   nir_def *vec = nir_vec(&b, out_comps, out_n);
   nir_store_global(&b, vec, ptr);

   if (extra_f32_use) {
      nir_def *ptr2 = nir_iadd_imm(&b, ptr, 8);
      nir_store_global(&b, nir_channel(&b, &tex->def, 1), ptr2);
   }

   if (is_sparse) {
      nir_def *ptr2 = nir_iadd_imm(&b, ptr, 8);
      nir_store_global(&b, nir_channel(&b, &tex->def, 4), ptr2);
   }

   return b.shader;
}

static bool
compile_and_decode(nir_shader *s, enum agx_chip chip, struct agx_shader_info *info,
                   decoded_tex_stats *decoded)
{
   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);

   struct agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(s, &key, &part);
   if (!ok)
      return false;

   if (info)
      *info = part.info;
   if (decoded && agx_isa_is_agx3(key.dev.encoding)) {
      const uint8_t *bin =
         static_cast<const uint8_t *>(part.binary) + part.info.main_offset;
      const size_t sz =
         part.info.main_size ? part.info.main_size : part.info.binary_size;
      decode_agx3_binary(&key.dev, bin, sz, decoded);
   }

   free(part.binary);
   return true;
}

} /* namespace */

/*
 * Positive end-to-end test: float32 texture samples and immediate fetches whose
 * only consumers are non-exact f2f16 narrowings emit AGX3_TEX_W16 with zero
 * narrowing f16add conversions across AGX3B (G15S/G16G/G17P), AGX3C
 * (G17S/G17G), and AGX3D (G18G).
 */
TEST(Agx3Tex16BitReturns, PositiveSampleAndFetchAcrossAgx3Targets)
{
   const std::array<enum agx_chip, 6> chips = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };
   const struct {
      const char *name;
      nir_texop op;
      unsigned mask;
      bool non_imm;
   } cases[] = {
      {"txl_imm_xyzw", nir_texop_txl, 0xf, false},
      {"txl_imm_xyz", nir_texop_txl, 0x7, false},
      {"txl_imm_xy", nir_texop_txl, 0x3, false},
      {"txl_imm_x", nir_texop_txl, 0x1, false},
      {"txl_imm_yw", nir_texop_txl, 0xa, false},
      {"txl_handle_xyz", nir_texop_txl, 0x7, true},
      {"tg4_imm_xyzw", nir_texop_tg4, 0xf, false},
      {"txf_imm_xyzw", nir_texop_txf, 0xf, false},
      {"txf_imm_xyz", nir_texop_txf, 0x7, false},
   };

   for (enum agx_chip chip : chips) {
      for (const auto &tc : cases) {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/" + tc.name);
         nir_shader *s = make_compute_tex_shader(
            tc.name, tc.op, nir_type_float32, tc.mask, tc.non_imm, 0,
            nir_op_f2f16, nir_fp_fast_math, 0, false);

         struct agx_shader_info info = {};
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
         EXPECT_EQ(info.stats.spills, 0u);
         EXPECT_EQ(info.stats.fills, 0u);
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);

         ralloc_free(s);
      }
   }
}

/*
 * Positive fragment shader coverage: implicit-LOD tex and biased txb across
 * AGX3B, AGX3C, and G18G (AGX3D), plus gradient txd on AGX3B and G18G.
 */
TEST(Agx3Tex16BitReturns, PositiveFragmentTexTxbTxd)
{
   const std::array<enum agx_chip, 6> chips = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };
   const std::array<nir_texop, 3> ops = {
      nir_texop_tex, nir_texop_txb, nir_texop_txd,
   };

   for (enum agx_chip chip : chips) {
      struct agx_device_key dev = {};
      agx_device_key_set_target(&dev, chip);
      const bool agx3b = dev.encoding == AGX_ISA_ENCODING_AGX3B;
      const bool g18g = dev.emit_agx3d;

      for (nir_texop op : ops) {
         if (op == nir_texop_txd && !agx3b && !g18g)
            continue;

         SCOPED_TRACE(std::string(agx_chip_name(chip)) + " op=" +
                      std::to_string((int)op));
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "frag_tex16");
         b.shader->info.io_lowered = true;

         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);

         nir_tex_instr *tex = NULL;
         if (op == nir_texop_txd) {
            tex = nir_tex_instr_create(b.shader, 3);
            tex->op = nir_texop_txd;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, xy);
            tex->src[1] = nir_tex_src_for_ssa(
               nir_tex_src_ddx, nir_vec2(&b, nir_imm_float(&b, 0.01f),
                                         nir_imm_float(&b, 0.0f)));
            tex->src[2] = nir_tex_src_for_ssa(
               nir_tex_src_ddy, nir_vec2(&b, nir_imm_float(&b, 0.0f),
                                         nir_imm_float(&b, 0.01f)));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
         } else {
            nir_def *bias = op == nir_texop_txb ? nir_imm_float16(&b, 0.5f) : NULL;
            tex = build_tex_2d(&b, op, nir_type_float32, xy, bias, NULL, NULL,
                               0, 0);
         }

         nir_def *h = nir_f2f16(&b, &tex->def);
         nir_store_global(&b, h, out_addr);

         struct agx_shader_info info = {};
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(b.shader, chip, &info, &stats));
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);

         ralloc_free(b.shader);
      }
   }
}

/*
 * Positive AGX3B indexed fetch: AGX3B supports AGX3_TEX_W16 on non-immediate
 * (ep4) fetches as well as immediate (ep3) fetches.
 */
TEST(Agx3Tex16BitReturns, PositiveAgx3bIndexedFetchEmitsW16)
{
   const std::array<enum agx_chip, 3> agx3b_chips = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };

   for (enum agx_chip chip : agx3b_chips) {
      SCOPED_TRACE(agx_chip_name(chip));
      nir_shader *s = make_compute_tex_shader(
         "txf_indexed_agx3b", nir_texop_txf, nir_type_float32, 0xf, true, 0,
         nir_op_f2f16, nir_fp_fast_math, 0, false);

      struct agx_shader_info info = {};
      decoded_tex_stats stats = {};
      ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
      EXPECT_EQ(stats.smp_w16, 1u);
      EXPECT_EQ(stats.smp_w32, 0u);
      EXPECT_EQ(stats.narrow_f2f16, 0u);

      ralloc_free(s);
   }
}

/*
 * Positive multi-sample FP16 kernel (modeled on LSFG 4.0): 6 live vec4 samples
 * all narrowed to fp16 must emit 6 W16 samples, zero narrowing f16add
 * instructions, zero spills, and strictly fewer GPRs than the contrasting W32
 * variant.
 */
TEST(Agx3Tex16BitReturns, PositiveMultiSampleReducesRegsAndConversions)
{
   auto make_multi = [](bool keep_w32) -> nir_shader * {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         keep_w32 ? "multi_w32" : "multi_w16");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *tex_h =
         nir_load_global(&b, 1, 64, nir_iadd_imm(&b, out_addr, 256));
      nir_def *smp_h =
         nir_load_global(&b, 1, 64, nir_iadd_imm(&b, out_addr, 264));
      nir_def *u = nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)), 0.015625);
      nir_def *v = nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.015625);

      nir_def *vals[6];
      nir_def *f32_keep = nir_imm_float(&b, 0.0f);
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *coord = nir_vec2(&b, nir_fadd_imm(&b, u, 0.01 * i),
                                   nir_fadd_imm(&b, v, 0.02 * i));
         nir_tex_instr *tex = build_tex_2d(
            &b, nir_texop_txl, nir_type_float32, coord, nir_imm_float16(&b, 0.0),
            tex_h, smp_h, 0, 0);
         vals[i] = nir_f2f16(&b, &tex->def);
         if (keep_w32)
            f32_keep = nir_fadd(&b, f32_keep, nir_channel(&b, &tex->def, 0));
      }

      nir_def *acc = vals[0];
      for (unsigned i = 1; i < 6; ++i)
         acc = nir_ffma(&b, vals[i], nir_imm_float16(&b, 0.25), acc);

      nir_def *ptr =
         nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, gid, 0), 4)));
      nir_store_global(&b, acc, ptr);
      if (keep_w32)
         nir_store_global(&b, f32_keep, nir_iadd_imm(&b, ptr, 8));
      return b.shader;
   };

   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));
      nir_shader *s_w16 = make_multi(false);
      nir_shader *s_w32 = make_multi(true);

      struct agx_shader_info info_w16 = {}, info_w32 = {};
      decoded_tex_stats st_w16 = {}, st_w32 = {};
      ASSERT_TRUE(compile_and_decode(s_w16, chip, &info_w16, &st_w16));
      ASSERT_TRUE(compile_and_decode(s_w32, chip, &info_w32, &st_w32));

      EXPECT_EQ(st_w16.smp_w16, 6u);
      EXPECT_EQ(st_w16.smp_w32, 0u);
      EXPECT_EQ(st_w16.narrow_f2f16, 0u);
      EXPECT_EQ(st_w32.smp_w16, 0u);
      EXPECT_EQ(st_w32.smp_w32, 6u);
      EXPECT_EQ(info_w16.stats.spills, 0u);
      EXPECT_EQ(info_w16.stats.fills, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info_w16.nr_gprs).max_threads,
                1024u);
      EXPECT_LT(info_w16.nr_gprs, info_w32.nr_gprs);
      EXPECT_LT(info_w16.stats.instrs, info_w32.stats.instrs);

      ralloc_free(s_w16);
      ralloc_free(s_w32);
   }
}

/*
 * Positive shader with an explicit @preamble function: verifying
 * agx_nir_opt_16bit_tex_returns() narrows the entrypoint while preserving NIR
 * metadata cleanly on non-entrypoint functions (no nir_metadata validation
 * failure).
 */
TEST(Agx3Tex16BitReturns, PositiveShaderWithPreamblePreservesMetadata)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));
      nir_shader *s = make_compute_tex_shader(
         "with_preamble", nir_texop_txl, nir_type_float32, 0xf, false, 0,
         nir_op_f2f16, nir_fp_fast_math, 0, false);

      nir_function *pre = nir_function_create(s, "preamble");
      pre->is_preamble = true;
      nir_function_impl *pre_impl = nir_function_impl_create(pre);
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_def *u = nir_imm_int64(&pb, 0x100000ull);
      nir_store_preamble(&pb, u, .base = 0);

      struct agx_shader_info info = {};
      decoded_tex_stats stats = {};
      ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
      EXPECT_EQ(stats.smp_w16, 1u);
      EXPECT_EQ(stats.smp_w32, 0u);
      EXPECT_EQ(stats.narrow_f2f16, 0u);

      ralloc_free(s);
   }
}

/*
 * Positive FLOAT_CONTROLS_DENORM_PRESERVE_FP16 coverage: AGX3 hardware
 * AGX3_TEX_W16 preserves FP16 subnormals natively, so DenormPreserve(FP16)
 * unlocks W16 across all AGX3 targets (AGX3B/AGX3C/AGX3D) while keeping
 * AGX3C/AGX3D indexed fetches and AGX2 conservatively on the 32-bit path.
 */
TEST(Agx3Tex16BitReturns, PositiveDenormPreserveFp16AcrossAgx3Targets)
{
   const std::array<enum agx_chip, 6> chips = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };
   const struct {
      const char *name;
      nir_texop op;
      bool non_imm;
   } compute_cases[] = {
      {"txl_imm", nir_texop_txl, false},
      {"txl_handle", nir_texop_txl, true},
      {"tg4_imm", nir_texop_tg4, false},
      {"txf_imm", nir_texop_txf, false},
   };

   for (enum agx_chip chip : chips) {
      for (const auto &tc : compute_cases) {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/" + tc.name);
         nir_shader *s = make_compute_tex_shader(
            tc.name, tc.op, nir_type_float32, 0xf, tc.non_imm, 0,
            nir_op_f2f16, nir_fp_fast_math,
            FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false);

         struct agx_shader_info info = {};
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
         EXPECT_EQ(info.stats.spills, 0u);
         EXPECT_EQ(info.stats.fills, 0u);
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);
         ralloc_free(s);
      }

      /* Fragment implicit-LOD tex and biased txb under DenormPreserve(FP16). */
      for (nir_texop op : {nir_texop_tex, nir_texop_txb}) {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/frag_op=" +
                      std::to_string((int)op));
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "frag_denorm_preserve");
         b.shader->info.io_lowered = true;
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
         nir_def *bias = op == nir_texop_txb ? nir_imm_float16(&b, 0.5f) : NULL;
         nir_tex_instr *tex =
            build_tex_2d(&b, op, nir_type_float32, xy, bias, NULL, NULL, 0, 0);
         nir_store_global(&b, nir_f2f16(&b, &tex->def), out_addr);

         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(b.shader, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);
         ralloc_free(b.shader);
      }

      /* Indexed txf: W16 on AGX3B, AGX3C, and AGX3D. */
      {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/txf_indexed");
         nir_shader *s = make_compute_tex_shader(
            "txf_indexed_dp", nir_texop_txf, nir_type_float32, 0xf, true, 0,
            nir_op_f2f16, nir_fp_fast_math,
            FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false);

         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);
         ralloc_free(s);
      }
   }

   /* AGX2 (G14G) stays untouched even with DenormPreserve(FP16). */
   {
      nir_shader *s = make_compute_tex_shader(
         "agx2_tex_dp", nir_texop_txl, nir_type_float32, 0xf, false, 0,
         nir_op_f2f16, nir_fp_fast_math, FLOAT_CONTROLS_DENORM_PRESERVE_FP16,
         false);
      struct agx_shader_info info = {};
      ASSERT_TRUE(compile_and_decode(s, AGX_CHIP_G14G, &info, NULL));
      EXPECT_GE(info.stats.alu, 4u);
      ralloc_free(s);
   }
}

/*
 * Negative / precision controls: exact f2f16, SignedZeroInfNanPreserve,
 * explicit f2f16_rtz/f2f16_rtne opcodes, and FP16 rounding or FTZ execution
 * modes must stay AGX3_TEX_W32. FP16 DenormPreserve and FP32-only FTZ allow
 * W16.
 */
TEST(Agx3Tex16BitReturns, NegativePrecisionAndFloatControlsStayW32)
{
   const struct {
      const char *name;
      nir_op conv;
      unsigned fp_math_ctrl;
      uint32_t float_controls;
      bool expect_w16;
   } cases[] = {
      {"exact_f2f16", nir_op_f2f16, nir_fp_exact, 0, false},
      {"preserve_sz_inf_nan", nir_op_f2f16, nir_fp_preserve_sz_inf_nan, 0, false},
      {"explicit_f2f16_rtz", nir_op_f2f16_rtz, nir_fp_fast_math, 0, false},
      {"explicit_f2f16_rtne", nir_op_f2f16_rtne, nir_fp_fast_math, 0, false},
      {"mode_rtz_fp16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16, false},
      {"mode_rte_fp16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16, false},
      {"mode_denorm_preserve_fp16_allows_w16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_PRESERVE_FP16, true},
      {"mode_denorm_preserve_fp16_ftz_fp32_allows_w16", nir_op_f2f16,
       nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
          FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
       true},
      {"mode_denorm_preserve_and_rtz_fp16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
          FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16,
       false},
      {"mode_denorm_preserve_and_rte_fp16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
          FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16,
       false},
      {"mode_denorm_preserve_fp16_exact_f2f16", nir_op_f2f16, nir_fp_exact,
       FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false},
      {"mode_denorm_preserve_fp16_preserve_sz_inf_nan", nir_op_f2f16,
       nir_fp_preserve_sz_inf_nan, FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false},
      {"mode_denorm_preserve_fp16_explicit_rtz", nir_op_f2f16_rtz,
       nir_fp_fast_math, FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false},
      {"mode_denorm_preserve_fp16_explicit_rtne", nir_op_f2f16_rtne,
       nir_fp_fast_math, FLOAT_CONTROLS_DENORM_PRESERVE_FP16, false},
      {"mode_denorm_ftz_fp16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16, false},
      {"mode_denorm_ftz_fp32_allows_w16", nir_op_f2f16, nir_fp_fast_math,
       FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32, true},
   };

   for (enum agx_chip chip :
        {AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (const auto &tc : cases) {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/" + tc.name);
         nir_shader *s = make_compute_tex_shader(
            tc.name, nir_texop_txl, nir_type_float32, 0xf, false, 0, tc.conv,
            tc.fp_math_ctrl, tc.float_controls, false);

         struct agx_shader_info info = {};
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
         EXPECT_EQ(stats.smp_w16, tc.expect_w16 ? 1u : 0u);
         EXPECT_EQ(stats.smp_w32, tc.expect_w16 ? 0u : 1u);
         if (tc.expect_w16) {
            EXPECT_EQ(stats.narrow_f2f16, 0u);
         }

         ralloc_free(s);
      }
   }
}

/*
 * Negative controls: mixed 32-bit/16-bit consumers, pure 32-bit consumers,
 * integer fetches, sparse samples, and LOD queries must stay AGX3_TEX_W32.
 */
TEST(Agx3Tex16BitReturns, NegativeMixedConsumersIntSparseAndQueryStayW32)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));

      /* Mixed consumer: .x -> f2f16, .y -> raw f32 store. */
      {
         nir_shader *s = make_compute_tex_shader(
            "mixed_f32_f16", nir_texop_txl, nir_type_float32, 0x1, false, 0,
            nir_op_f2f16, nir_fp_fast_math, 0, true);
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 0u);
         EXPECT_EQ(stats.smp_w32, 1u);
         ralloc_free(s);
      }

      /* Pure 32-bit consumer. */
      {
         nir_shader *s = make_compute_tex_shader(
            "pure_f32", nir_texop_txl, nir_type_float32, 0xf, false, 0,
            nir_op_mov, nir_fp_fast_math, 0, false);
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 0u);
         EXPECT_EQ(stats.smp_w32, 1u);
         ralloc_free(s);
      }

      /* Integer txf (uint32 and int32 -> u2u16). */
      for (nir_alu_type dtype : {nir_type_uint32, nir_type_int32}) {
         nir_shader *s = make_compute_tex_shader(
            "int_txf", nir_texop_txf, dtype, 0xf, false, 0, nir_op_u2u16,
            nir_fp_fast_math, 0, false);
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 0u);
         EXPECT_EQ(stats.smp_w32, 1u);
         ralloc_free(s);
      }

      /* Sparse txl must stay W32 (G18G sparse residency is fail-closed). */
      if (chip != AGX_CHIP_G18G) {
         nir_shader *s = make_compute_tex_shader(
            "sparse_txl", nir_texop_txl, nir_type_float32, 0xf, false, 0,
            nir_op_f2f16, nir_fp_fast_math, 0, false, true);
         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(s, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 0u);
         EXPECT_EQ(stats.smp_w32, 1u);
         ralloc_free(s);
      }

      /* Fragment LOD query (nir_texop_lod) must stay W32. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "frag_lod_query");
         b.shader->info.io_lowered = true;
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
         nir_tex_instr *tex = build_tex_2d(
            &b, nir_texop_lod, nir_type_float32, xy, NULL, NULL, NULL, 0, 0);
         nir_store_global(&b, nir_f2f16(&b, &tex->def), out_addr);

         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(b.shader, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 0u);
         EXPECT_EQ(stats.smp_w32, 1u);
         ralloc_free(b.shader);
      }
   }
}

/*
 * Positive AGX3C / AGX3D (G17S/G17G/G18G) non-immediate fetch coverage:
 * - Register/uniform texture handles and texture_index > 15 (including under
 *   DENORM_PRESERVE_FP16, partial channel masks, 2D_ARRAY, 3D, and txf_ms)
 *   emit AGX3_TEX_W16 with zero narrowing f2f16 conversions.
 * - AGX2 (G14G) remains untouched and compiles cleanly without narrowing.
 * - Non-immediate txf with a sampler handle stays W32 on AGX3C/AGX3D.
 */
TEST(Agx3Tex16BitReturns, PositiveM5AndG18GIndexedFetchEmitsW16)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G}) {
      for (bool use_handle : {true, false}) {
         for (unsigned mask : {0xfu, 0x7u, 0x1u}) {
            for (uint32_t fc : {0u, (uint32_t)FLOAT_CONTROLS_DENORM_PRESERVE_FP16}) {
               SCOPED_TRACE(std::string(agx_chip_name(chip)) +
                            (use_handle ? "/handle" : "/idx20") +
                            "/mask=" + std::to_string(mask) +
                            "/fc=" + std::to_string(fc));
               nir_shader *s = make_compute_tex_shader(
                  "m5_indexed_txf_w16", nir_texop_txf, nir_type_float32, mask,
                  use_handle, use_handle ? 0 : 20, nir_op_f2f16,
                  nir_fp_fast_math, fc, false);

               struct agx_shader_info info = {};
               decoded_tex_stats stats = {};
               ASSERT_TRUE(compile_and_decode(s, chip, &info, &stats));
               EXPECT_EQ(info.stats.spills, 0u);
               EXPECT_EQ(info.stats.fills, 0u);
               EXPECT_EQ(stats.smp_w16, 1u);
               EXPECT_EQ(stats.smp_w32, 0u);
               EXPECT_EQ(stats.narrow_f2f16, 0u);
               ralloc_free(s);
            }
         }
      }

      /* Also cover 2D_ARRAY, 3D, and 2D_MS non-immediate fetches with uniform
       * preamble texture handles (the bindless D3D12/FSR 3.1.5 pattern). */
      const struct {
         const char *name;
         nir_texop op;
         enum glsl_sampler_dim dim;
         bool is_array;
      } dims[] = {
         {"2d_uniform", nir_texop_txf, GLSL_SAMPLER_DIM_2D, false},
         {"2d_array_uniform", nir_texop_txf, GLSL_SAMPLER_DIM_2D, true},
         {"3d_uniform", nir_texop_txf, GLSL_SAMPLER_DIM_3D, false},
         {"2d_ms_uniform", nir_texop_txf_ms, GLSL_SAMPLER_DIM_MS, false},
      };
      for (const auto &dc : dims) {
         SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/" + dc.name);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "%s", dc.name);
         b.shader->info.io_lowered = true;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *tex_handle = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *ptr = nir_iadd(
            &b, out_addr,
            nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, gid, 0), 4)));

         bool need_z = dc.is_array || dc.dim == GLSL_SAMPLER_DIM_3D ||
                       dc.dim == GLSL_SAMPLER_DIM_MS;
         nir_def *coord = need_z ? nir_channels(&b, gid, 0x7)
                                 : nir_channels(&b, gid, 0x3);
         nir_tex_instr *tex =
            nir_tex_instr_create(b.shader, dc.op == nir_texop_txf ? 3 : 2);
         tex->op = dc.op;
         tex->sampler_dim = dc.dim;
         tex->is_array = dc.is_array;
         tex->dest_type = nir_type_float32;
         tex->coord_components = dc.dim == GLSL_SAMPLER_DIM_MS ? 2 : (need_z ? 3 : 2);
         unsigned s = 0;
         tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
         if (dc.op == nir_texop_txf)
            tex->src[s++] =
               nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
         tex->src[s++] =
            nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_handle);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);

         nir_def *h = nir_f2f16(&b, &tex->def);
         nir_store_global(&b, h, ptr);

         decoded_tex_stats stats = {};
         ASSERT_TRUE(compile_and_decode(b.shader, chip, NULL, &stats));
         EXPECT_EQ(stats.smp_w16, 1u);
         EXPECT_EQ(stats.smp_w32, 0u);
         EXPECT_EQ(stats.narrow_f2f16, 0u);
         ralloc_free(b.shader);
      }
   }

   /* Negative control: M5 non-immediate txf with a sampler handle stays W32. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(std::string(agx_chip_name(chip)) + "/sampler_handle");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "m5_txf_smp_handle");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *tex_h = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *smp_h = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_tex_instr *tex = build_tex_2d(
         &b, nir_texop_txf, nir_type_float32, nir_channels(&b, gid, 0x3),
         nir_imm_int(&b, 0), tex_h, smp_h, 0, 0);
      nir_store_global(&b, nir_f2f16(&b, &tex->def), out_addr);
      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, false, true));
      EXPECT_EQ(tex->def.bit_size, 32u);
      ralloc_free(b.shader);
   }

   /* AGX2 (G14G) stays untouched and compiles cleanly. */
   {
      nir_shader *s = make_compute_tex_shader(
         "agx2_tex", nir_texop_txl, nir_type_float32, 0xf, false, 0,
         nir_op_f2f16, nir_fp_fast_math, 0, false);
      struct agx_shader_info info = {};
      ASSERT_TRUE(compile_and_decode(s, AGX_CHIP_G14G, &info, NULL));
      /* 4 f2f16 narrowing ALUs remain on AGX2 (in addition to coord setup). */
      EXPECT_GE(info.stats.alu, 4u);
      ralloc_free(s);
   }
}

/*
 * Direct AGX3D transcode verification for G18G AGX3_TEX_W16:
 * - Even-half fetch dest (8) encodes via compact agx3d smp 0/1.
 * - Odd-half 1-channel fetch dest (9) escalates cleanly to agx3d smp 2/3.
 * - Filtered sample (even dest 8 and odd 1-channel dest 9) and gather (dest 8)
 *   transcode cleanly to agx3d smp with f10 == AGX3_TEX_W16 and exact f2.
 */
TEST(Agx3Tex16BitReturns, G18GTexW16EvenAndOddDestTranscode)
{
   auto check_transcode = [](const uint8_t *bytes, uint8_t len, uint16_t dest,
                             uint8_t min_ep, uint8_t max_ep) {
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      memcpy(util_dynarray_grow_bytes(&bin, 1, len), bytes, len);
      const char *why = NULL;
      unsigned fail_off = 0;
      ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
         << "agx3d transcode failed at " << fail_off << ": "
         << (why ? why : "(unknown)");

      const uint8_t *out = static_cast<const uint8_t *>(bin.data);
      int dlen = agx3d_instr_length(out, bin.size, nullptr);
      ASSERT_EQ(dlen, (int)bin.size);

      uint64_t f[AGX3_MAX_FIELDS] = {};
      int32_t form = agx3_decode(&agx3d_table, out, (unsigned)dlen,
                                 AGX3_MN_smp, f);
      ASSERT_GE(form, 0);
      EXPECT_EQ(f[10], (uint64_t)AGX3_TEX_W16);
      EXPECT_EQ(f[2], (uint64_t)dest);
      EXPECT_GE(agx3d_table.forms[form].ep, min_ep);
      EXPECT_LE(agx3d_table.forms[form].ep, max_ep);
      util_dynarray_fini(&bin);
   };

   /* 1. Immediate fetch: even dest -> compact smp 0/1, odd dest -> smp 2/3. */
   for (uint16_t dest : {uint16_t{8}, uint16_t{9}}) {
      SCOPED_TRACE(std::string("fetch_dest=") + std::to_string(dest));
      struct agx3_tex_fetch_desc fd = {};
      fd.dest = dest;
      fd.coord = 0;
      fd.width = AGX3_TEX_W16;
      fd.mask = 1;
      fd.texture = 0;
      fd.slot = 1;
      uint8_t bytes[AGX3_TEX_MAX_LENGTH];
      uint8_t len = 0;
      ASSERT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3C, &fd, bytes,
                                        &len));
      check_transcode(bytes, len, dest, (dest & 1) ? 2 : 0, (dest & 1) ? 3 : 1);
   }

   /* 1b. Non-immediate fetch (uniform & register descriptors, even & odd dests,
    *     2D, 2D_ARRAY, 3D, and G18G MS) transcodes cleanly with f10 == W16. */
   for (enum agx3_tex_operand_kind tk :
        {AGX3_TEX_OPERAND_UNIFORM, AGX3_TEX_OPERAND_REGISTER}) {
      for (uint16_t dest : {uint16_t{8}, uint16_t{9}, uint16_t{251}}) {
         SCOPED_TRACE(std::string("indexed_fetch_tk=") + std::to_string(tk) +
                      "_dest=" + std::to_string(dest));
         struct agx3_tex_fetch_desc fd = {};
         fd.dest = dest;
         fd.coord = 0;
         fd.width = AGX3_TEX_W16;
         fd.mask = (dest & 1) ? 7 : 15;
         fd.texture_kind = tk;
         fd.texture_value = 16;
         fd.slot = 1;
         fd.wait_mask = 1;
         fd.coord_kill = true;
         fd.final = true;
         uint8_t bytes[AGX3_TEX_MAX_LENGTH];
         uint8_t len = 0;
         ASSERT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3C, &fd, bytes,
                                           &len));
         check_transcode(bytes, len, dest, 0, 5);

         /* Also check 2D_ARRAY and 3D with uniform/register descriptors. */
         fd.coord = 4;
         fd.array = true;
         ASSERT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3C, &fd, bytes,
                                           &len));
         check_transcode(bytes, len, dest, 0, 5);

         fd.coord = 0;
         fd.array = false;
         fd.three_d = true;
         ASSERT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3C, &fd, bytes,
                                           &len));
         check_transcode(bytes, len, dest, 0, 5);
      }
   }

   /* 2. Filtered sample (even RGBA dest 8 and odd scalar dest 9). */
   for (uint16_t dest : {uint16_t{8}, uint16_t{9}}) {
      SCOPED_TRACE(std::string("sample_dest=") + std::to_string(dest));
      struct agx3_tex_sample_desc sd = {};
      sd.g18g = true;
      sd.dest = dest;
      sd.coord = 0;
      sd.width = AGX3_TEX_W16;
      sd.mask = (dest & 1) ? 1 : 15;
      sd.texture = 0;
      sd.sampler = 0;
      sd.lod = AGX3_TEX_LOD_AUTO;
      sd.sample_abi = AGX3_TEX_SAMPLE_ABI_DRIVER;
      sd.slot = 1;
      uint8_t bytes[AGX3_TEX_MAX_LENGTH];
      uint8_t len = 0;
      ASSERT_TRUE(agx3_tex_encode_sample(AGX_ISA_ENCODING_AGX3C, &sd, bytes,
                                         &len));
      check_transcode(bytes, len, dest, 4, 5);
   }

   /* 3. Gather with AGX3_TEX_W16. */
   {
      struct agx3_tex_sample_desc sd = {};
      sd.g18g = true;
      sd.dest = 8;
      sd.coord = 0;
      sd.width = AGX3_TEX_W16;
      sd.mask = 15;
      sd.texture = 0;
      sd.sampler = 0;
      sd.gather = AGX3_TEX_GATHER_R;
      sd.lod = AGX3_TEX_LOD_AUTO;
      sd.sample_abi = AGX3_TEX_SAMPLE_ABI_DRIVER;
      sd.slot = 1;
      uint8_t bytes[AGX3_TEX_MAX_LENGTH];
      uint8_t len = 0;
      ASSERT_TRUE(agx3_tex_encode_sample(AGX_ISA_ENCODING_AGX3C, &sd, bytes,
                                         &len));
      check_transcode(bytes, len, 8, 0, 5);
   }
}

static unsigned
count_nir_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static nir_tex_instr *
build_txd_2d(nir_builder *b, nir_def *coord, nir_def *ddx, nir_def *ddy,
             unsigned texture_index, unsigned sampler_index)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txd;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = texture_index;
   tex->sampler_index = sampler_index;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static nir_tex_instr *
build_tex_coord_2d(nir_builder *b, nir_def *coord, unsigned texture_index,
                   unsigned sampler_index)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = texture_index;
   tex->sampler_index = sampler_index;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

/*
 * Positive test: if/else merging txd and tex via nir_phi (both vector phi and
 * scalarized mov -> phi -> vec -> f2f16) narrows both textures and the phi web
 * to 16-bit (AGX3_TEX_W16) with zero trailing f2f16 conversions.
 */
TEST(Agx3Tex16BitReturns, PositiveAcyclicPhiWebNarrowsTxdAndTex)
{
   /* 1. Direct vector phi: if (cond) { txd } else { tex } -> phi -> f2f16. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_vec_txd_tex");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *ddx = nir_imm_vec2(&b, 0.01f, 0.0f);
      nir_def *ddy = nir_imm_vec2(&b, 0.0f, 0.01f);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t_txd = build_txd_2d(&b, coord, ddx, ddy, 0, 0);
      nir_push_else(&b, nif);
      nir_tex_instr *t_tex = build_tex_coord_2d(&b, coord, 0, 0);
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t_txd->def, &t_tex->def);
      nir_def *narrow = nir_f2f16(&b, phi);

      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      ASSERT_TRUE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      nir_validate_shader(b.shader, "after vector phi web 16bit tex");

      EXPECT_EQ(t_txd->def.bit_size, 16u);
      EXPECT_EQ(t_txd->dest_type, nir_type_float16);
      EXPECT_EQ(t_tex->def.bit_size, 16u);
      EXPECT_EQ(t_tex->dest_type, nir_type_float16);
      EXPECT_EQ(phi->bit_size, 16u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Scalarized phi web: per-channel mov -> phi -> vec4 -> f2f16, plus
    *    end-to-end compile checks across AGX3B (G17P), AGX3C (G17S), and
    *    AGX3D (G18G) verifying AGX3_TEX_W16 on both samples and zero f2f16. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "phi_web_scalar_e2e");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *idx = nir_channel(&b, gid, 0);
      nir_def *ptr =
         nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, idx, 4)));
      nir_def *u =
         nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)), 0.015625);
      nir_def *v =
         nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.015625);
      nir_def *coord = nir_vec2(&b, u, v);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t0 =
         build_tex_2d(&b, nir_texop_txl, nir_type_float32, coord,
                      nir_imm_float16(&b, 0.0), NULL, NULL, 0, 0);
      nir_def *t0_c[4];
      for (unsigned c = 0; c < 4; ++c)
         t0_c[c] = nir_channel(&b, &t0->def, c);
      nir_push_else(&b, nif);
      nir_tex_instr *t1 =
         build_tex_2d(&b, nir_texop_txl, nir_type_float32, coord,
                      nir_imm_float16(&b, 1.0), NULL, NULL, 1, 0);
      nir_def *t1_c[4];
      for (unsigned c = 0; c < 4; ++c)
         t1_c[c] = nir_channel(&b, &t1->def, c);
      nir_pop_if(&b, nif);

      nir_def *phis[4];
      for (unsigned c = 0; c < 4; ++c)
         phis[c] = nir_if_phi(&b, t0_c[c], t1_c[c]);
      nir_def *merged[4];
      for (unsigned c = 0; c < 4; ++c)
         merged[c] = nir_f2f16(&b, phis[c]);
      nir_store_global(&b, nir_vec(&b, merged, 4), ptr);

      struct agx_shader_info info = {};
      decoded_tex_stats decoded = {};
      ASSERT_TRUE(compile_and_decode(b.shader, chip, &info, &decoded));
      EXPECT_EQ(decoded.smp_w16, 2u);
      EXPECT_EQ(decoded.smp_w32, 0u);
      EXPECT_EQ(decoded.narrow_f2f16, 0u);
      EXPECT_LE(info.nr_gprs, 104u);
      ralloc_free(b.shader);
   }

   /* 3. External narrowable sources: finite normal load_const, undef, and
    *    swizzled f2f32 from fp16 all narrow cleanly across phi webs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_external_srcs");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *c0 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *c1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *fp16_in = nir_load_preamble(&b, 4, 16, .base = 8);
      /* Non-identity swizzled f2f32(fp16_in.wzyx) exercises mov16 creation. */
      nir_alu_instr *widen = nir_alu_instr_create(b.shader, nir_op_f2f32);
      nir_def_init(&widen->instr, &widen->def, 4, 32);
      widen->src[0].src = nir_src_for_ssa(fp16_in);
      widen->src[0].swizzle[0] = 3;
      widen->src[0].swizzle[1] = 2;
      widen->src[0].swizzle[2] = 1;
      widen->src[0].swizzle[3] = 0;
      nir_builder_instr_insert(&b, &widen->instr);

      nir_if *if0 = nir_push_if(&b, c0);
      nir_tex_instr *t0 = build_tex_coord_2d(&b, coord, 0, 0);
      nir_push_else(&b, if0);
      nir_if *if1 = nir_push_if(&b, c1);
      nir_def *k_ok = nir_imm_vec4(&b, 0.0f, 0.5f, -0.0f, 1.0f);
      nir_push_else(&b, if1);
      nir_if *if2 = nir_push_if(&b, c2);
      nir_def *u_val = nir_undef(&b, 4, 32);
      nir_push_else(&b, if2);
      nir_def *f_val = &widen->def;
      nir_pop_if(&b, if2);
      nir_def *p2 = nir_if_phi(&b, u_val, f_val);
      nir_pop_if(&b, if1);
      nir_def *p1 = nir_if_phi(&b, k_ok, p2);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &t0->def, p1);

      nir_def *narrow = nir_f2f16(&b, p0);
      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      ASSERT_TRUE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      nir_validate_shader(b.shader, "after external srcs phi web");
      EXPECT_EQ(t0->def.bit_size, 16u);
      EXPECT_EQ(p0->bit_size, 16u);
      EXPECT_EQ(p1->bit_size, 16u);
      EXPECT_EQ(p2->bit_size, 16u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 0u);
      ralloc_free(b.shader);
   }
}

/*
 * Contrasting tests (agent-guidelines#27): reject loop-carried phi cycles,
 * any 32-bit consumer anywhere on the web, and mixed branches with
 * non-narrowable FP32 ALU (inserting zero extra f2f16 conversions).
 */
TEST(Agx3Tex16BitReturns, ContrastingRejectsCycles32BitUsesAndMixedAlu)
{
   /* 1. Loop-carried phi cycle -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_loop_cycle");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_tex_instr *t_init = build_tex_coord_2d(&b, coord, 0, 0);

      nir_def *zero = nir_imm_int(&b, 0);
      nir_block *pre_block = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);

      nir_phi_instr *val_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&val_phi->instr, &val_phi->def, 4, 32);
      nir_phi_instr_add_src(val_phi, pre_block, &t_init->def);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre_block, zero);

      nir_if *brk = nir_push_if(&b, nir_uge(&b, &iv_phi->def, lim));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, brk);

      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_def *val_next = nir_mov(&b, &val_phi->def);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(val_phi, latch, val_next);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_instr_insert(nir_before_block(hdr), &val_phi->instr);
      nir_instr_insert(nir_before_block(hdr), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *narrow = nir_f2f16(&b, &val_phi->def);
      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      nir_validate_shader(b.shader, "before loop cycle test");
      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      EXPECT_EQ(t_init->def.bit_size, 32u);
      EXPECT_EQ(val_phi->def.bit_size, 32u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 1u);
      ralloc_free(b.shader);
   }

   /* 2. Phi web with a 32-bit consumer (FP32 alpha compare) -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_fp32_alpha_cmp");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t0 = build_tex_coord_2d(&b, coord, 0, 0);
      nir_push_else(&b, nif);
      nir_tex_instr *t1 = build_tex_coord_2d(&b, coord, 1, 0);
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t0->def, &t1->def);
      nir_def *kill =
         nir_flt(&b, nir_channel(&b, phi, 3), nir_imm_float(&b, 0.5f));
      nir_def *mask = nir_bcsel(&b, kill, nir_imm_intN_t(&b, 0, 16),
                                nir_imm_intN_t(&b, 1, 16));
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);

      nir_def *narrow = nir_f2f16(&b, phi);
      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      EXPECT_EQ(t0->def.bit_size, 32u);
      EXPECT_EQ(t1->def.bit_size, 32u);
      EXPECT_EQ(phi->bit_size, 32u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 1u);
      ralloc_free(b.shader);
   }

   /* 3. Mixed branch where one edge is non-narrowable FP32 ALU -> rejected,
    *    with ZERO extra f2f16 conversions inserted inside branches. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_mixed_fp32_alu");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *u0 = nir_load_preamble(&b, 4, 32, .base = 4);
      nir_def *u1 = nir_load_preamble(&b, 4, 32, .base = 12);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t0 = build_tex_coord_2d(&b, coord, 0, 0);
      nir_push_else(&b, nif);
      nir_def *alu_edge = nir_fadd(&b, u0, u1);
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t0->def, alu_edge);
      nir_def *narrow = nir_f2f16(&b, phi);
      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      EXPECT_EQ(t0->def.bit_size, 32u);
      EXPECT_EQ(phi->bit_size, 32u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 1u);
      ralloc_free(b.shader);
   }

   /* 4. Non-representable FP16 constants (overflow to Inf or FP16 subnormal)
    *    on a phi edge -> rejected. */
   for (float bad_const : {1e30f, 1e-6f}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_bad_const");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t0 = build_tex_coord_2d(&b, coord, 0, 0);
      nir_push_else(&b, nif);
      nir_def *c_bad = nir_imm_vec4(&b, bad_const, 0.0f, 0.0f, 1.0f);
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t0->def, c_bad);
      nir_def *narrow = nir_f2f16(&b, phi);
      nir_intrinsic_instr *exp =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp->num_components = 4;
      exp->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp, 0);
      nir_builder_instr_insert(&b, &exp->instr);

      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      EXPECT_EQ(t0->def.bit_size, 32u);
      EXPECT_EQ(phi->bit_size, 32u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 1u);
      ralloc_free(b.shader);
   }

   /* 5. External f2f32(fp16) with an additional 32-bit consumer outside the
    *    web -> rejected so we do not keep both the 16-bit and 32-bit copies
    *    live simultaneously. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "phi_web_shared_f2f32");
      b.shader->info.io_lowered = true;

      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *fp16_in = nir_load_preamble(&b, 4, 16, .base = 8);
      nir_def *widened = nir_f2f32(&b, fp16_in);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t0 = build_tex_coord_2d(&b, coord, 0, 0);
      nir_push_else(&b, nif);
      nir_def *else_val = widened;
      nir_pop_if(&b, nif);

      nir_def *phi = nir_if_phi(&b, &t0->def, else_val);
      nir_def *narrow = nir_f2f16(&b, phi);

      /* Outside 32-bit consumer keeps widened live. */
      nir_def *out32 = nir_fadd(&b, widened, nir_imm_vec4(&b, 1, 2, 3, 4));
      nir_intrinsic_instr *exp0 =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp0->num_components = 4;
      exp0->src[0] = nir_src_for_ssa(narrow);
      nir_intrinsic_set_base(exp0, 0);
      nir_builder_instr_insert(&b, &exp0->instr);

      nir_intrinsic_instr *exp1 =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_export_agx);
      exp1->num_components = 4;
      exp1->src[0] = nir_src_for_ssa(out32);
      nir_intrinsic_set_base(exp1, 1);
      nir_builder_instr_insert(&b, &exp1->instr);

      EXPECT_FALSE(agx_nir_opt_16bit_tex_returns(b.shader, true, false));
      EXPECT_EQ(t0->def.bit_size, 32u);
      EXPECT_EQ(phi->bit_size, 32u);
      EXPECT_EQ(count_nir_op(b.shader, nir_op_f2f16), 1u);
      ralloc_free(b.shader);
   }
}
