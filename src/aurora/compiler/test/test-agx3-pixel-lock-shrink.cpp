/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <vector>

#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "aurora/isa/disasm.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

namespace {

struct shrink_case {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *block;
};

static void
init_case(shrink_case *c, enum agx_isa_encoding enc, enum agx_chip chip,
          mesa_shader_stage stage = MESA_SHADER_FRAGMENT, bool preamble = false,
          bool ignore_tib = false)
{
   c->mem = ralloc_context(nullptr);
   c->key = {};
   c->key.dev.encoding = enc;
   c->key.dev.chip = chip;
   c->key.fs.ignore_tib_dependencies = ignore_tib;

   c->b = agx_test_builder(c->mem);
   c->b->shader->key = &c->key;
   c->b->shader->out = rzalloc(c->mem, agx_shader_info);
   c->b->shader->stage = stage;
   c->b->shader->is_preamble = preamble;
   c->b->shader->nir = rzalloc(c->mem, nir_shader);
   c->b->shader->nir->info.stage = stage;
   c->block = agx_start_block(c->b->shader);
   c->b->cursor = agx_after_block(c->block);
}

static unsigned
instr_pos(const agx_block *block, const agx_instr *target)
{
   unsigned pos = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I == target)
         return pos;
      pos++;
   }
   return ~0u;
}

static std::vector<agx_instr *>
block_order(const agx_block *block)
{
   std::vector<agx_instr *> v;
   agx_foreach_instr_in_block(block, I)
      v.push_back(I);
   return v;
}

static signed
peak_halves(agx_context *ctx)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   signed peak = 0;
   agx_foreach_block(ctx, block)
      peak = MAX2(peak, agx_block_peak_pressure(ctx, block, size16.data()));
   return peak;
}

struct decoded_op {
   enum agx3_mnemonic mn;
   uint64_t f14;
};

static std::vector<decoded_op>
decode_binary_ops(const struct agx_device_key *dev, const uint8_t *code,
                  size_t size)
{
   const bool m6 = dev->emit_agx3d;
   const bool m5 = dev->encoding == AGX_ISA_ENCODING_AGX3C && !m6;
   const agx3_table *table =
      m6 ? &agx3d_table : (m5 ? &agx3c_table : &agx3b_table);
   auto length_fn =
      m6 ? agx3d_instr_length : (m5 ? agx3c_instr_length : agx3b_instr_length);

   static const enum agx3_mnemonic tracked[] = {
      AGX3_MN_pixwait, AGX3_MN_pixrel,  AGX3_MN_depthf, AGX3_MN_fltnorm,
      AGX3_MN_lldcol,  AGX3_MN_lstcol,  AGX3_MN_smp,    AGX3_MN_f32mul,
      AGX3_MN_f32add,
   };

   std::vector<decoded_op> ops;
   for (size_t at = 0; at < size;) {
      int len = length_fn(code + at, size - at, nullptr);
      EXPECT_GT(len, 0) << "failed to measure instruction at byte " << at;
      if (len <= 0)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      for (enum agx3_mnemonic mn : tracked) {
         if (agx3_decode(table, code + at, len, mn, f) >= 0) {
            ops.push_back({mn, f[14]});
            break;
         }
      }
      at += (size_t)len;
   }
   return ops;
}

static nir_def *
build_sample_2d(nir_builder *b, nir_def *coord, unsigned tex_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static bool
lower_driver_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *_)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_api_sample_mask_agx:
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0xFF, 16));
      return true;
   case nir_intrinsic_load_shader_part_tests_zs_agx:
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, 16));
      return true;
   case nir_intrinsic_load_active_samples_agx:
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0xFF, 16));
      return true;
   case nir_intrinsic_load_is_first_fan_agx:
      nir_def_replace(&intr->def, nir_imm_false(b));
      return true;
   default:
      return false;
   }
}

static void
lower_test_fs(nir_shader *s)
{
   NIR_PASS(_, s, agx_nir_lower_discard_zs_emit);
   NIR_PASS(_, s, agx_nir_lower_sample_mask);
   NIR_PASS(_, s, agx_nir_lower_interpolation, false);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_driver_sysvals,
            nir_metadata_control_flow, nullptr);
}

} /* namespace */

/* Pressure scheduling and post-schedule shrinking must release class-1 depth
 * locks immediately after ZS_EMIT_AGX3 rather than holding SIGNAL_PIX(1)
 * across subsequent texture samples and shading ALU. */
TEST(Agx3PixelLockShrink, SignalPixHoistsAfterZsEmitAcrossSamples)
{
   struct target_desc {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   };
   const target_desc targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   };

   for (const target_desc &t : targets) {
      SCOPED_TRACE(t.chip);
      for (bool run_pressure_sched : {false, true}) {
         SCOPED_TRACE(run_pressure_sched);
         shrink_case c;
         init_case(&c, t.enc, t.chip);
         agx_builder *b = c.b;
         agx_context *ctx = b->shader;

         agx_index z = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cx = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *cc = agx_collect_to(b, coords, 2);
         cc->src[0] = cx;
         cc->src[1] = cy;

         agx_instr *wait_zs = agx_wait_pix(b, 0x1);
         agx_instr *zs = agx_zs_emit_agx3(b, z, 1);

         std::vector<agx_instr *> samples;
         std::vector<agx_index> texels;
         for (unsigned i = 0; i < 3; ++i) {
            agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
            agx_instr *smp = agx_texture_sample_to(
               b, texel, coords, agx_immediate(0), agx_immediate(0),
               agx_immediate(i), agx_immediate(0), agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false, AGX_GATHER_NONE,
               false);
            samples.push_back(smp);
            texels.push_back(texel);
         }
         /* Consuming all 3 live vec4 texels after issuing them creates a peak
          * pressure reduction opportunity for agx_pressure_schedule(). */
         agx_index acc = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 3; ++i) {
            agx_instr *sp = agx_split(b, 4, texels[i]);
            for (unsigned ch = 0; ch < 4; ++ch)
               sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
            acc = agx_fadd(b, acc, agx_rcp(b, sp->dest[0]));
         }

         /* Sunk SIGNAL_PIX(1) right before the colour write lock. */
         agx_instr *sig_zs = agx_signal_pix(b, 0x1);
         agx_instr *wait_col = agx_wait_pix(b, 0xc);
         agx_instr *st = agx_st_tile(b, acc, agx_immediate(0xff), agx_null(),
                                     AGX_FORMAT_I32, 1, 0, false, 0);

         if (run_pressure_sched) {
            agx_pressure_schedule(ctx);
         } else {
            EXPECT_TRUE(agx3_shrink_pixel_locks(ctx));
            EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
         }

         const unsigned p_wait_zs = instr_pos(c.block, wait_zs);
         const unsigned p_zs = instr_pos(c.block, zs);
         const unsigned p_sig_zs = instr_pos(c.block, sig_zs);
         const unsigned p_wait_col = instr_pos(c.block, wait_col);
         const unsigned p_st = instr_pos(c.block, st);

         EXPECT_LT(p_wait_zs, p_zs);
         EXPECT_LT(p_zs, p_sig_zs);
         EXPECT_EQ(p_zs + 1u, p_sig_zs);
         for (agx_instr *smp : samples)
            EXPECT_LT(p_sig_zs, instr_pos(c.block, smp));
         EXPECT_LT(p_sig_zs, p_wait_col);
         EXPECT_LT(p_wait_col, p_st);

         ralloc_free(c.mem);
      }
   }
}

/* In a <4-sample blended fragment shader (with preamble enabled, so neither
 * agx3_hoist_pixel_independent nor agx3b_fragment_ilp runs), pure pre-blend
 * per-pixel ALU sunk after WAIT_PIX(8)+LD_TILE hoists ahead of WAIT_PIX(8),
 * and pure format packing hoists ahead of WAIT_PIX(4), without raising block
 * register pressure. */
TEST(Agx3PixelLockShrink, PreBlendIndependentAluAndPackHoistAheadOfWaitPix)
{
   shrink_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   c.key.no_preamble = false;
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);
   agx_instr *sp = agx_split(b, 4, texel);
   for (unsigned ch = 0; ch < 4; ++ch)
      sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);

   agx_index u0 = agx_uniform(4, AGX_SIZE_32);
   agx_index u1 = agx_uniform(6, AGX_SIZE_32);

   agx_instr *wait_rd = agx_wait_pix(b, 0x8);
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   /* Independent pre-blend scaling sunk inside the pixel read lock. */
   agx_instr *scale_r =
      agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), sp->dest[0], u0);
   scale_r->saturate = true;
   agx_instr *scale_g =
      agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), sp->dest[1], u0);
   scale_g->saturate = true;

   /* Tile-dependent blend ops must stay after LD_TILE. */
   agx_instr *blend_r = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                    scale_r->dest[0], u1, ld->dest[0]);
   agx_instr *blend_g = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                    scale_g->dest[0], u1, ld->dest[0]);

   /* Format packing emitted after WAIT_PIX(4) must also hoist before it. */
   agx_instr *wait_wr = agx_wait_pix(b, 0x4);
   agx_instr *pack = agx_fltnorm_agx3_to(
      b, agx_temp(ctx, AGX_SIZE_16), blend_r->dest[0], blend_g->dest[0],
      AGX_FORMAT_U8NORM);
   agx_instr *st = agx_st_tile(b, pack->dest[0], agx_immediate(0xff),
                               agx_null(), AGX_FORMAT_U8NORM, 0x3, 0, false, 0);

   const signed peak_before = peak_halves(ctx);
   EXPECT_TRUE(agx3_shrink_pixel_locks(ctx));
   EXPECT_LE(peak_halves(ctx), peak_before);

   const unsigned p_wait_rd = instr_pos(c.block, wait_rd);
   const unsigned p_ld = instr_pos(c.block, ld);
   const unsigned p_scale_r = instr_pos(c.block, scale_r);
   const unsigned p_scale_g = instr_pos(c.block, scale_g);
   const unsigned p_blend_r = instr_pos(c.block, blend_r);
   const unsigned p_blend_g = instr_pos(c.block, blend_g);
   const unsigned p_pack = instr_pos(c.block, pack);
   const unsigned p_wait_wr = instr_pos(c.block, wait_wr);
   const unsigned p_st = instr_pos(c.block, st);

   EXPECT_LT(p_scale_r, p_wait_rd);
   EXPECT_LT(p_scale_g, p_wait_rd);
   EXPECT_EQ(p_wait_rd + 1u, p_ld);
   EXPECT_LT(p_ld, p_blend_r);
   EXPECT_LT(p_ld, p_blend_g);
   EXPECT_LT(p_pack, p_wait_wr);
   EXPECT_EQ(p_wait_wr + 1u, p_st);

   /* Second run is a no-op. */
   EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
   ralloc_free(c.mem);
}

/* Hoisting independent ALU across WAIT_PIX must never increase block peak
 * register pressure. */
TEST(Agx3PixelLockShrink, PressureGuardRejectsPeakGrowth)
{
   shrink_case c;
   init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   agx_builder *b = c.b;
   agx_context *ctx = b->shader;

   agx_instr *wait_rd = agx_wait_pix(b, 0x8);
   agx_instr *ld =
      agx_ld_tile_to(b, agx_temp(ctx, AGX_SIZE_32), agx_immediate(0xff),
                     agx_null(), AGX_FORMAT_I32, 1, 0, false, 0);

   agx_index sum = ld->dest[0];
   std::vector<agx_instr *> products;
   for (unsigned i = 0; i < 16; ++i) {
      agx_instr *p = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32),
                                 agx_uniform(4 + 2 * (i % 4), AGX_SIZE_32),
                                 agx_uniform(16 + 2 * (i % 4), AGX_SIZE_32));
      products.push_back(p);
      sum = agx_fadd(b, sum, p->dest[0]);
   }
   agx_st_tile(b, sum, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32, 1, 0,
               false, 0);

   const signed peak_before = peak_halves(ctx);
   agx3_shrink_pixel_locks(ctx);
   EXPECT_LE(peak_halves(ctx), peak_before);

   /* At most the first product can hoist without exceeding the original peak;
    * the rest stay after WAIT_PIX. */
   unsigned hoisted = 0;
   const unsigned p_wait = instr_pos(c.block, wait_rd);
   for (agx_instr *p : products) {
      if (instr_pos(c.block, p) < p_wait)
         hoisted++;
   }
   EXPECT_LT(hoisted, products.size());
   ralloc_free(c.mem);
}

/* Safety invariants: never cross texture/memory ops, uniform writes, early
 * depth/discard emits, interlock critical sections, or non-AGX3/non-FS/
 * preamble/background shaders. */
TEST(Agx3PixelLockShrink, SafetyGuardsPreserveOrdering)
{
   /* 1. any_interlock leaves both scheduler and shrink pass untouched. */
   {
      shrink_case c;
      init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;
      ctx->any_interlock = true;

      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_instr *wait = agx_wait_pix(b, 0x1);
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *smp = agx_texture_sample_to(
         b, texel, coords, agx_immediate(0), agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *sig = agx_signal_pix(b, 0x1);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned ch = 0; ch < 4; ++ch)
         sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
      agx_st_tile(b, sp->dest[0], agx_immediate(0xff), agx_null(),
                  AGX_FORMAT_I32, 1, 0, false, 0);

      const auto before = block_order(c.block);
      EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
      EXPECT_EQ(block_order(c.block), before);

      agx_pressure_schedule(ctx);
      EXPECT_LT(instr_pos(c.block, wait), instr_pos(c.block, sig));
      EXPECT_LT(instr_pos(c.block, smp), instr_pos(c.block, sig));
      ralloc_free(c.mem);
   }

   /* 2. WAIT_PIX ahead of TEXTURE_SAMPLE (even without any_interlock) never
    * sinks past the sample, and ALU after the sample never hoists past it. */
   {
      shrink_case c;
      init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;

      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_instr *wait = agx_wait_pix(b, 0xc);
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *smp = agx_texture_sample_to(
         b, texel, coords, agx_immediate(0), agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *indep =
         agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), cx,
                     agx_uniform(4, AGX_SIZE_32));
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned ch = 0; ch < 4; ++ch)
         sp->dest[ch] = agx_temp(ctx, AGX_SIZE_32);
      agx_index sum = agx_fadd(b, sp->dest[0], indep->dest[0]);
      agx_st_tile(b, sum, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32, 1, 0,
                  false, 0);

      const auto before = block_order(c.block);
      EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
      EXPECT_EQ(block_order(c.block), before);
      EXPECT_LT(instr_pos(c.block, wait), instr_pos(c.block, smp));
      ralloc_free(c.mem);
   }

   /* 3. Early depth/discard after WAIT_PIX(1): post-test shading ALU never
    * hoists above WAIT_PIX(1). */
   {
      shrink_case c;
      init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;

      agx_index z = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x = agx_preload(b, agx_register(2, AGX_SIZE_32));

      agx_instr *wait_zs = agx_wait_pix(b, 0x1);
      agx_instr *zs = agx_zs_emit_agx3(b, z, 1);
      agx_instr *sig_zs = agx_signal_pix(b, 0x1);
      agx_instr *post_alu =
         agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), x,
                     agx_uniform(4, AGX_SIZE_32));
      agx_wait_pix(b, 0xc);
      agx_st_tile(b, post_alu->dest[0], agx_immediate(0xff), agx_null(),
                  AGX_FORMAT_I32, 1, 0, false, 0);

      const auto before = block_order(c.block);
      EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
      EXPECT_EQ(block_order(c.block), before);
      EXPECT_LT(instr_pos(c.block, zs), instr_pos(c.block, post_alu));
      EXPECT_LT(instr_pos(c.block, wait_zs), instr_pos(c.block, post_alu));
      EXPECT_LT(instr_pos(c.block, sig_zs), instr_pos(c.block, post_alu));
      ralloc_free(c.mem);
   }

   /* 4. Uniform store after WAIT_PIX stops scan. */
   {
      shrink_case c;
      init_case(&c, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_wait_pix(b, 0x8);
      agx_uniform_store(b, agx_immediate(0), agx_immediate(4), 0x3);
      agx_index prod = agx_fmul(b, x, agx_uniform(4, AGX_SIZE_32));
      agx_st_tile(b, prod, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32, 1,
                  0, false, 0);

      const auto before = block_order(c.block);
      EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
      EXPECT_EQ(block_order(c.block), before);
      ralloc_free(c.mem);
   }

   /* 5. Non-AGX3, non-fragment, preamble, and background shaders are untouched. */
   struct skip_cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      mesa_shader_stage stage;
      bool preamble;
      bool ignore_tib;
   };
   const skip_cfg skips[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_FRAGMENT, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_COMPUTE, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_VERTEX, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_FRAGMENT, true, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_FRAGMENT, false, true},
   };
   for (const skip_cfg &sc : skips) {
      shrink_case c;
      init_case(&c, sc.enc, sc.chip, sc.stage, sc.preamble, sc.ignore_tib);
      agx_builder *b = c.b;
      agx_context *ctx = b->shader;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_wait_pix(b, 0x4);
      agx_index y = agx_fmul(b, x, agx_uniform(4, AGX_SIZE_32));
      agx_st_tile(b, y, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32, 1, 0,
                  false, 0);

      const auto before = block_order(c.block);
      EXPECT_FALSE(agx3_shrink_pixel_locks(ctx));
      EXPECT_EQ(block_order(c.block), before);
      ralloc_free(c.mem);
   }
}

/* End-to-end AGX3B/AGX3C compile: RGB-only (mask=0x7) RGBA8_UNORM store emits
 * fltnorm packing ahead of pixwait(12) and lstcol. */
TEST(Agx3PixelLockShrink, EndToEndPartialMaskRgbFltnormBeforeWaitPix)
{
   struct target_desc {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   };
   const target_desc targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   };

   for (const target_desc &t : targets) {
      SCOPED_TRACE(t.chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "AGX3 RGB-only fltnorm FS");

      nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = VARYING_SLOT_VAR0,
                                   .io_semantics = {
                                      .location = VARYING_SLOT_VAR0,
                                      .num_slots = 1,
                                   });
      nir_def *u = nir_load_preamble(&b, 4, 32, .base = 4);
      nir_def *col = nir_vec4(&b,
                              nir_fmul(&b, nir_channel(&b, uv, 0),
                                       nir_channel(&b, u, 0)),
                              nir_fmul(&b, nir_channel(&b, uv, 1),
                                       nir_channel(&b, u, 1)),
                              nir_fadd(&b, nir_channel(&b, uv, 0),
                                       nir_channel(&b, u, 2)),
                              nir_imm_float(&b, 1.0f));
      nir_store_local_pixel_agx(&b, col, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0x7,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);
      b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      agx_preprocess_nir(b.shader);
      lower_test_fs(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = t.enc;
      key.dev.chip = t.chip;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      auto ops = decode_binary_ops(&key.dev, (const uint8_t *)part.binary,
                                   part.info.binary_size);
      int last_fltnorm = -1, first_pixwait = -1, lstcol_idx = -1;
      for (int i = 0; i < (int)ops.size(); ++i) {
         if (ops[i].mn == AGX3_MN_fltnorm)
            last_fltnorm = i;
         else if (ops[i].mn == AGX3_MN_pixwait && first_pixwait < 0)
            first_pixwait = i;
         else if (ops[i].mn == AGX3_MN_lstcol)
            lstcol_idx = i;
      }

      ASSERT_GE(last_fltnorm, 0);
      ASSERT_GE(first_pixwait, 0);
      ASSERT_GE(lstcol_idx, 0);
      EXPECT_LT(last_fltnorm, first_pixwait);
      EXPECT_LT(first_pixwait, lstcol_idx);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* End-to-end G18G constant RGBA8 store keeps the deferred colour-wait protocol
 * intact when WAIT_PIX(12) is emitted after FLTNORM. */
TEST(Agx3PixelLockShrink, EndToEndG18GConstantRgba8PreservesDeferredProtocol)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G18G constant RGBA8 FS");

   nir_def *col = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
   nir_store_local_pixel_agx(&b, col, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0,
                             .write_mask = 0xf,
                             .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   agx_preprocess_nir(b.shader);
   lower_test_fs(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   auto ops = decode_binary_ops(&key.dev, (const uint8_t *)part.binary,
                                part.info.binary_size);
   int fltnorm_count = 0, last_fltnorm = -1, first_pixwait = -1, lstcol_idx = -1;
   for (int i = 0; i < (int)ops.size(); ++i) {
      if (ops[i].mn == AGX3_MN_fltnorm) {
         fltnorm_count++;
         last_fltnorm = i;
      } else if (ops[i].mn == AGX3_MN_pixwait && first_pixwait < 0) {
         first_pixwait = i;
      } else if (ops[i].mn == AGX3_MN_lstcol) {
         lstcol_idx = i;
      }
   }

   EXPECT_EQ(fltnorm_count, 2);
   ASSERT_GE(first_pixwait, 0);
   ASSERT_GE(lstcol_idx, 0);
   EXPECT_LT(last_fltnorm, first_pixwait);
   EXPECT_LT(first_pixwait, lstcol_idx);

   free(part.binary);
   ralloc_free(b.shader);
}

/* End-to-end AGX3B depth-writing fragment shader with 3 texture samples:
 * pixrel(1) releases the depth pixel lock before the texture samples execute. */
TEST(Agx3PixelLockShrink, EndToEndDepthWriteReleasesClass1BeforeSamples)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P depth+samples FS");

   nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                .base = VARYING_SLOT_VAR0,
                                .io_semantics = {
                                   .location = VARYING_SLOT_VAR0,
                                   .num_slots = 1,
                                });
   nir_def *z = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                               .base = VARYING_SLOT_VAR1,
                               .io_semantics = {
                                  .location = VARYING_SLOT_VAR1,
                                  .num_slots = 1,
                               });

   nir_store_zs_agx(&b, nir_imm_intN_t(&b, 0xff, 16), z, nir_undef(&b, 1, 16),
                    .base = 1);

   nir_def *t0 = build_sample_2d(&b, uv, 0);
   nir_def *t1 = build_sample_2d(&b, uv, 1);
   nir_def *t2 = build_sample_2d(&b, uv, 2);
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, t0, t1), t2);
   nir_store_local_pixel_agx(&b, sum, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0,
                             .write_mask = 0xf,
                             .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);

   b.shader->info.inputs_read =
      BITFIELD64_BIT(VARYING_SLOT_VAR0) | BITFIELD64_BIT(VARYING_SLOT_VAR1);
   b.shader->info.outputs_written =
      BITFIELD64_BIT(FRAG_RESULT_DATA0) | BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   agx_preprocess_nir(b.shader);
   lower_test_fs(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   auto ops = decode_binary_ops(&key.dev, (const uint8_t *)part.binary,
                                part.info.binary_size);
   int depthf_idx = -1, pixrel1_idx = -1, first_smp_idx = -1, smp_count = 0;
   for (int i = 0; i < (int)ops.size(); ++i) {
      if (ops[i].mn == AGX3_MN_depthf)
         depthf_idx = i;
      else if (ops[i].mn == AGX3_MN_pixrel && ops[i].f14 == 1 &&
               pixrel1_idx < 0)
         pixrel1_idx = i;
      else if (ops[i].mn == AGX3_MN_smp) {
         if (first_smp_idx < 0)
            first_smp_idx = i;
         smp_count++;
      }
   }

   ASSERT_GE(depthf_idx, 0);
   ASSERT_GE(pixrel1_idx, 0);
   ASSERT_EQ(smp_count, 3);
   EXPECT_LT(depthf_idx, pixrel1_idx);
   EXPECT_LT(pixrel1_idx, first_smp_idx);

   free(part.binary);
   ralloc_free(b.shader);
}

/* End-to-end AGX3B <4-sample blended fragment shader with preamble enabled:
 * independent pre-blend sat(sample * uniform) ALU hoists ahead of pixwait(8)
 * + lldcol, and fltnorm packing executes ahead of pixwait(4) + lstcol. */
TEST(Agx3PixelLockShrink, EndToEndBlendedFragmentHoistsPreBlendAluAndFltnorm)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "G17P blended 2-sample FS");

   nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                .base = VARYING_SLOT_VAR0,
                                .io_semantics = {
                                   .location = VARYING_SLOT_VAR0,
                                   .num_slots = 1,
                                });
   nir_def *u0 = nir_load_preamble(&b, 4, 32, .base = 4);
   nir_def *u1 = nir_load_preamble(&b, 4, 32, .base = 12);

   nir_def *t0 = build_sample_2d(&b, uv, 0);
   nir_def *t1 = build_sample_2d(&b, uv, 1);
   nir_def *src = nir_fadd(&b, t0, t1);

   /* Independent pre-blend work (per-channel saturated scale). */
   nir_def *scaled = nir_fsat(&b, nir_fmul(&b, src, u0));

   /* Tilebuffer read + alpha-like blend. */
   nir_def *dst = nir_load_local_pixel_agx(
      &b, 4, 32, nir_imm_intN_t(&b, 0xff, 16), .base = 0,
      .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);
   nir_def *blended = nir_ffma(&b, dst, u1, scaled);

   nir_store_local_pixel_agx(&b, blended, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0,
                             .write_mask = 0x7,
                             .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM);

   b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   agx_preprocess_nir(b.shader);
   lower_test_fs(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = false;
   key.reserved_preamble = 24;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   auto ops = decode_binary_ops(&key.dev, (const uint8_t *)part.binary,
                                part.info.binary_size);
   int wait_rd = -1, lldcol_idx = -1, last_f32mul = -1, last_fltnorm = -1;
   int wait_wr = -1, lstcol_idx = -1;
   for (int i = 0; i < (int)ops.size(); ++i) {
      if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 8 && wait_rd < 0)
         wait_rd = i;
      else if (ops[i].mn == AGX3_MN_lldcol)
         lldcol_idx = i;
      else if (ops[i].mn == AGX3_MN_f32mul)
         last_f32mul = i;
      else if (ops[i].mn == AGX3_MN_fltnorm)
         last_fltnorm = i;
      else if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 4)
         wait_wr = i;
      else if (ops[i].mn == AGX3_MN_lstcol)
         lstcol_idx = i;
   }

   ASSERT_GE(wait_rd, 0);
   ASSERT_GE(lldcol_idx, 0);
   ASSERT_GE(last_f32mul, 0);
   ASSERT_GE(last_fltnorm, 0);
   ASSERT_GE(wait_wr, 0);
   ASSERT_GE(lstcol_idx, 0);
   EXPECT_LT(last_f32mul, wait_rd);
   EXPECT_LT(wait_rd, lldcol_idx);
   EXPECT_LT(lldcol_idx, last_fltnorm);
   EXPECT_LT(last_fltnorm, wait_wr);
   EXPECT_LT(wait_wr, lstcol_idx);

   free(part.binary);
   ralloc_free(b.shader);
}
