/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <array>
#include <vector>

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_pack.h"
#include "agx3_transcode.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

static void
count_mov_imms(const agx_context *ctx, unsigned *cnt16, unsigned *cnt32,
               std::vector<uint32_t> *imm32s = nullptr)
{
   unsigned c16 = 0, c32 = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op != AGX_OPCODE_MOV_IMM || I->nr_dests != 1)
         continue;
      if (I->dest[0].size == AGX_SIZE_16) {
         c16++;
      } else if (I->dest[0].size == AGX_SIZE_32) {
         c32++;
         if (imm32s)
            imm32s->push_back((uint32_t)I->imm);
      }
   }
   *cnt16 = c16;
   *cnt32 = c32;
}

static void
decode_ldimms(const struct agx_device_key *dev, const uint8_t *code,
              size_t size, unsigned *ldimm16_out, unsigned *ldimm32_out,
              std::vector<uint32_t> *imm32s_out)
{
   const bool m6 = dev->emit_agx3d;
   const bool m5 = dev->encoding == AGX_ISA_ENCODING_AGX3C && !m6;
   const agx3_table *table = m6 ? &agx3d_table
                                : (m5 ? &agx3c_table : &agx3b_table);
   auto length_fn = m6 ? agx3d_instr_length
                       : (m5 ? agx3c_instr_length : agx3b_instr_length);

   unsigned l16 = 0, l32 = 0;
   for (size_t at = 0; at < size;) {
      int len = length_fn(code + at, size - at, nullptr);
      ASSERT_GT(len, 0) << "failed to measure instruction at byte " << at;

      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(table, code + at, len, AGX3_MN_ldimm, f) >= 0) {
         if (f[10] == 1) {
            l16++;
         } else if (f[10] == 2) {
            l32++;
            EXPECT_EQ(f[2] & 1u, 0u) << "32-bit ldimm dest must be even";
            if (imm32s_out)
               imm32s_out->push_back((uint32_t)f[14]);
         }
      }
      at += (size_t)len;
   }

   *ldimm16_out = l16;
   *ldimm32_out = l32;
}

class Agx3PairMovImm16 : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);

   ~Agx3PairMovImm16()
   {
      ralloc_free(mem);
   }

   agx_builder *make_shader(agx_shader_key *key, enum agx_isa_encoding enc,
                            enum agx_chip chip)
   {
      *key = {};
      agx_device_key_set_target(&key->dev, chip);
      key->dev.encoding = enc;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = key;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->out = rzalloc(mem, struct agx_shader_info);
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      return b;
   }
};

/*
 * Positive end-to-end test: nearby 16-bit FP16 weight constants (> 0xff,
 * overflowing uniform promotion) merge into 32-bit `ldimm` pairs across AGX3B
 * (G15S/G16G/G17P) and AGX3C (G17S/G17G), halving ldimm count and cutting
 * 8 bytes per pair while preserving exact constant bit patterns in the decoded
 * binary.
 */
TEST_F(Agx3PairMovImm16, PositiveEndToEndPackAndDecode)
{
   static constexpr std::array<uint16_t, 8> weights = {
      0x2565, 0xad9f, 0x2f86, 0xb2ea, 0x304c, 0xa82b, 0x9c39, 0xb5fd,
   };
   const std::array<enum agx_chip, 6> chips = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17S, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3_pair_mov_imm16_pos");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ptr = nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 1)));
      nir_def *x = nir_load_global(&b, 1, 16, ptr);
      nir_def *y = nir_fadd(&b, x, x);

      nir_def *acc = nir_fmul(&b, x, nir_imm_intN_t(&b, weights[0], 16));
      for (unsigned i = 1; i < weights.size(); ++i) {
         nir_def *w = nir_imm_intN_t(&b, weights[i], 16);
         acc = nir_ffma(&b, (i & 1) ? y : x, w, acc);
      }
      nir_store_global(&b, acc, ptr);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.promote_constants = false;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
                1024u);

      unsigned ldimm16 = 0, ldimm32 = 0;
      std::vector<uint32_t> decoded_imm32;
      decode_ldimms(&key.dev, static_cast<const uint8_t *>(part.binary),
                    part.info.binary_size, &ldimm16, &ldimm32, &decoded_imm32);

      /* All 8 16-bit FP16 weights must have been paired into 4 32-bit ldimms
       * with zero 16-bit ldimms remaining. */
      EXPECT_EQ(ldimm16, 0u);
      EXPECT_EQ(ldimm32, 4u);
      EXPECT_EQ(part.info.stats.native_ldimm, 4u);

      /* Check every original 16-bit weight bit pattern survives intact across
       * the decoded (lo, hi) halves of the 4 32-bit ldimm instructions. */
      std::vector<uint16_t> recovered;
      for (uint32_t v : decoded_imm32) {
         recovered.push_back((uint16_t)(v & 0xffffu));
         recovered.push_back((uint16_t)(v >> 16));
      }
      std::vector<uint16_t> expected(weights.begin(), weights.end());
      std::sort(recovered.begin(), recovered.end());
      std::sort(expected.begin(), expected.end());
      EXPECT_EQ(recovered, expected);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/*
 * Direct IR + RA + binary pack verification: verifies coalesced (rXl, rXh)
 * allocation with zero extra copy instructions and exact packed 32-bit values.
 */
TEST_F(Agx3PairMovImm16, PositiveDirectIRCoalescesSplitWithZeroCopies)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G},
   };

   for (const auto &t : targets) {
      SCOPED_TRACE(agx_chip_name(t.chip));
      agx_shader_key key;
      agx_builder *b = make_shader(&key, t.enc, t.chip);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index y = agx_preload(b, agx_register(1, AGX_SIZE_16));

      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index a0 = agx_hmul(b, w0, x);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index a1 = agx_hfma(b, w1, y, a0);
      agx_index w2 = agx_mov_imm(b, 16, 0x2f86u);
      agx_index a2 = agx_hfma(b, w2, x, a1);
      agx_index w3 = agx_mov_imm(b, 16, 0xb2eau);
      agx_index a3 = agx_hfma(b, w3, y, a2);
      agx_unit_test(b, a3);
      agx_stop(b);

      if (key.dev.emit_agx3d) {
         agx_lower_agx3_immediates(ctx);
         agx_dce(ctx, true);
      }
      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      agx_lower_pseudo(ctx);
      agx_opt_register_cache(ctx);

      unsigned c16 = 0, c32 = 0, copies = 0;
      std::vector<uint32_t> imm32s;
      count_mov_imms(ctx, &c16, &c32, &imm32s);
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_MOV ||
             (I->op == AGX_OPCODE_BITOP && (I->truth_table & 0xfu) == 0xa))
            copies++;
      }

      EXPECT_EQ(c16, 0u);
      EXPECT_EQ(c32, 2u);
      EXPECT_EQ(copies, 0u);
      ASSERT_EQ(imm32s.size(), 2u);
      EXPECT_EQ(imm32s[0], 0xad9f2565u);
      EXPECT_EQ(imm32s[1], 0xb2ea2f86u);

      /* Verify binary packing succeeds cleanly for the paired shader. */
      agx_foreach_instr_global_safe(ctx, I) {
         if (I->op == AGX_OPCODE_UNIT_TEST)
            agx_remove_instruction(I);
      }
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_program(ctx, &bin));
      if (key.dev.emit_agx3d) {
         const char *why = nullptr;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << "agx3d transcode failed at " << fail_off << ": "
            << (why ? why : "(unknown)");
      }
      unsigned l16 = 0, l32 = 0;
      std::vector<uint32_t> bin_imms;
      decode_ldimms(&key.dev, static_cast<const uint8_t *>(bin.data), bin.size,
                    &l16, &l32, &bin_imms);
      EXPECT_EQ(l16, 0u);
      EXPECT_EQ(l32, 2u);
      EXPECT_EQ(bin_imms, imm32s);
      /* Two 32-bit ldimms (16B on AGX3B/C; 12B on AGX3D) vs four unpaired. */
      const size_t paired_size = bin.size;
      util_dynarray_fini(&bin);

      /* Compare exact packed binary size against the identical shader with
       * pairing bypassed (straight-line, no LICM/CSE opportunities). */
      agx_shader_key key_base;
      agx_builder *b_base = make_shader(&key_base, t.enc, t.chip);
      agx_context *ctx_base = b_base->shader;
      agx_index bx = agx_preload(b_base, agx_register(0, AGX_SIZE_16));
      agx_index by = agx_preload(b_base, agx_register(1, AGX_SIZE_16));
      agx_index bw0 = agx_mov_imm(b_base, 16, 0x2565u);
      agx_index ba0 = agx_hmul(b_base, bw0, bx);
      agx_index bw1 = agx_mov_imm(b_base, 16, 0xad9fu);
      agx_index ba1 = agx_hfma(b_base, bw1, by, ba0);
      agx_index bw2 = agx_mov_imm(b_base, 16, 0x2f86u);
      agx_index ba2 = agx_hfma(b_base, bw2, bx, ba1);
      agx_index bw3 = agx_mov_imm(b_base, 16, 0xb2eau);
      agx_index ba3 = agx_hfma(b_base, bw3, by, ba2);
      agx_unit_test(b_base, ba3);
      agx_stop(b_base);

      if (key_base.dev.emit_agx3d) {
         agx_lower_agx3_immediates(ctx_base);
         agx_dce(ctx_base, true);
      }
      const int saved_debug = agx_compiler_debug;
      agx_compiler_debug |= AGX_DBG_NOOPT;
      agx_ra(ctx_base);
      agx_compiler_debug = saved_debug;
      ASSERT_FALSE(ctx_base->ra_failed);
      agx_lower_pseudo(ctx_base);
      agx_opt_register_cache(ctx_base);
      agx_foreach_instr_global_safe(ctx_base, I) {
         if (I->op == AGX_OPCODE_UNIT_TEST)
            agx_remove_instruction(I);
      }
      struct util_dynarray bin_base = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_program(ctx_base, &bin_base));
      if (key_base.dev.emit_agx3d) {
         const char *why = nullptr;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin_base, 0, &why, &fail_off))
            << "agx3d transcode failed at " << fail_off << ": "
            << (why ? why : "(unknown)");
         unsigned base_l16 = 0, base_l32 = 0;
         decode_ldimms(&key_base.dev,
                       static_cast<const uint8_t *>(bin_base.data),
                       bin_base.size, &base_l16, &base_l32, nullptr);
         EXPECT_EQ(base_l16, 0u);
         EXPECT_EQ(base_l32, 4u);
         EXPECT_LT(paired_size, bin_base.size);
      } else {
         EXPECT_EQ(paired_size + 16u, bin_base.size);
      }
      util_dynarray_fini(&bin_base);
   }
}

/*
 * Contrasting control A: at the 104-half (1024-thread) occupancy cliff (and
 * AGX3B's 96-half Dynamic Caching boundary), pairing must NOT fire when it
 * would push register demand past the tier ceiling or introduce spills.
 */
TEST_F(Agx3PairMovImm16, ContrastingControlA_PreservesOccupancyCliff)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      unsigned live_halves;
      unsigned tier_cap;
   } cases[] = {
      /* 102 live halves + 1 mov_imm + 1 consumer dest = 104 halves (1024t) */
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 102u, 104u},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 102u, 104u},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 102u, 104u},
      /* AGX3B 96-half Dynamic Caching boundary: 94 live + 2 = 96 halves */
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 94u, 96u},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(std::string(agx_chip_name(tc.chip)) + " cap=" +
                   std::to_string(tc.tier_cap));
      agx_shader_key key;
      agx_builder *b = make_shader(&key, tc.enc, tc.chip);
      agx_context *ctx = b->shader;

      std::vector<agx_index> live(tc.live_halves);
      for (unsigned i = 0; i < tc.live_halves; ++i)
         live[i] = agx_preload(b, agx_register(i, AGX_SIZE_16));

      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index r0 = agx_hmul(b, w0, live[0]);
      agx_unit_test(b, r0);

      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index r1 = agx_hmul(b, w1, live[1]);
      agx_unit_test(b, r1);

      for (unsigned i = 0; i < tc.live_halves; ++i)
         agx_unit_test(b, live[i]);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->scratch_size_B, 0u);
      EXPECT_LE(ctx->max_reg + 1u, tc.tier_cap);
      EXPECT_EQ(agx_occupancy_for_register_count(ctx->max_reg + 1u).max_threads,
                1024u);

      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }

   /* Intervening pressure spike between w0 (d_before=96, passes split_extra)
    * and w1 (d_before=96, dist=6 <= 12): demand peaks at 101 halves between
    * them (101 + 1 = 102 > pair_cap=100), so the span check must reject
    * hoisting w1 across the spike. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      std::vector<agx_index> live(94u);
      for (unsigned i = 0; i < live.size(); ++i)
         live[i] = agx_preload(b, agx_register(i, AGX_SIZE_16));
      agx_index v32 = agx_preload(b, agx_register(94u, AGX_SIZE_32));

      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index t0 = agx_fadd(b, v32, v32);
      agx_index t1 = agx_fadd(b, t0, v32);
      agx_unit_test(b, t1);
      agx_index r0 = agx_hmul(b, w0, live[0]);
      agx_unit_test(b, r0);

      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index r1 = agx_hmul(b, w1, live[1]);
      agx_unit_test(b, r1);

      for (unsigned i = 0; i < live.size(); ++i)
         agx_unit_test(b, live[i]);
      agx_unit_test(b, v32);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->scratch_size_B, 0u);
      EXPECT_LE(ctx->max_reg + 1u, 104u);
      EXPECT_EQ(agx_occupancy_for_register_count(ctx->max_reg + 1u).max_threads,
                1024u);

      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }
}

/*
 * Pairs at the exact limit. With 96 halves live and a demand in the 104-half
 * tier, pair_cap is 100. What counts is the demand before the first mov_imm,
 * without what the instruction ahead of it read last, and the demand with the
 * results of each instruction between the two live.
 */
TEST_F(Agx3PairMovImm16, ExactLimit)
{
   for (bool peak_between : {false, true}) {
      SCOPED_TRACE(peak_between ? "peak between" : "peak ahead");
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      std::vector<agx_index> live(94u);
      for (unsigned i = 0; i < live.size(); ++i)
         live[i] = agx_preload(b, agx_register(i, AGX_SIZE_16));
      agx_index v32 = agx_preload(b, agx_register(94u, AGX_SIZE_32));

      if (peak_between) {
         /* 100 halves with the result of the fadd, and the pair needs one
          * more there: too many. */
         agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
         agx_index a = agx_hadd(b, live[0], live[1]);
         agx_index t = agx_fadd(b, v32, v32);
         agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
         agx_unit_test(b, t);
         agx_unit_test(b, a);
         agx_unit_test(b, agx_hmul(b, w0, live[0]));
         agx_unit_test(b, agx_hmul(b, w1, live[1]));
      } else {
         /* The result of the fadd is free again at the first mov_imm. That
          * leaves 96 halves, and the pair needs four more: just enough. */
         agx_unit_test(b, agx_fadd(b, v32, v32));
         agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
         agx_unit_test(b, agx_hmul(b, w0, live[0]));
         agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
         agx_unit_test(b, agx_hmul(b, w1, live[1]));
      }

      for (unsigned i = 0; i < live.size(); ++i)
         agx_unit_test(b, live[i]);
      agx_unit_test(b, v32);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->scratch_size_B, 0u);
      EXPECT_LE(ctx->max_reg + 1u, 104u);

      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, peak_between ? 2u : 0u);
      EXPECT_EQ(c32, peak_between ? 0u : 1u);
   }
}

/*
 * Contrasting control A2: distant 16-bit mov_imm instructions (> 12 real
 * instructions apart) and barrier-separated 16-bit mov_imm instructions must
 * not be paired across long live ranges or barriers.
 */
TEST_F(Agx3PairMovImm16, ContrastingControlA_DistantAndBarrierSeparatedNotPaired)
{
   /* Case 1: 15 real instructions between w0 and w1 (> max dist 12). */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index acc = agx_hmul(b, w0, x);
      for (unsigned i = 0; i < 14; ++i)
         acc = agx_hadd(b, acc, x);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      acc = agx_hfma(b, w1, x, acc);
      agx_unit_test(b, acc);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }

   /* Case 2: threadgroup_barrier between w0 and w1. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index a0 = agx_hmul(b, w0, x);
      agx_threadgroup_barrier(b);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index a1 = agx_hfma(b, w1, x, a0);
      agx_unit_test(b, a1);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }
}

/*
 * Contrasting control B: small (<= 0xff), odd-count trailing, collect-bound,
 * and AGX2 16-bit mov_imm instructions stay untouched with zero regressions.
 */
TEST_F(Agx3PairMovImm16, ContrastingControlB_SmallOddCollectAndAgx2Untouched)
{
   /* Small immediates (<= 0xff) stay untouched. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index s0 = agx_mov_imm(b, 16, 0x0000u);
      agx_index a0 = agx_hadd(b, s0, x);
      agx_index s1 = agx_mov_imm(b, 16, 0x007fu);
      agx_index a1 = agx_hadd(b, s1, a0);
      agx_index s2 = agx_mov_imm(b, 16, 0x00ffu);
      agx_index a2 = agx_hadd(b, s2, a1);
      agx_unit_test(b, a2);
      agx_stop(b);

      EXPECT_FALSE(agx3_opt_pair_mov_imm16(ctx, 92u));
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 3u);
      EXPECT_EQ(c32, 0u);
   }

   /* Odd count (3 genuine 16-bit mov_imms + interleaved 32-bit mov_imm):
    * first two pair, trailing 3rd stays 16-bit, 32-bit stays untouched. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index z = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index a0 = agx_hmul(b, w0, x);
      agx_index w32 = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index z1 = agx_fadd(b, z, w32);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index a1 = agx_hfma(b, w1, x, a0);
      agx_index w2 = agx_mov_imm(b, 16, 0x304cu);
      agx_index a2 = agx_hfma(b, w2, x, a1);
      agx_unit_test(b, a2);
      agx_unit_test(b, z1);
      agx_stop(b);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      unsigned c16 = 0, c32 = 0;
      std::vector<uint32_t> imm32s;
      count_mov_imms(ctx, &c16, &c32, &imm32s);
      EXPECT_EQ(c16, 1u);
      EXPECT_EQ(c32, 2u);
      EXPECT_TRUE(std::find(imm32s.begin(), imm32s.end(), 0xad9f2565u) !=
                  imm32s.end());
      EXPECT_TRUE(std::find(imm32s.begin(), imm32s.end(), 0x3f800000u) !=
                  imm32s.end());
   }

   /* COLLECT sources stay untouched to preserve register coalescing. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_16, 2);
      agx_instr *col = agx_collect_to(b, vec, 2);
      col->src[0] = w0;
      col->src[1] = w1;
      agx_unit_test(b, vec);
      agx_stop(b);

      EXPECT_FALSE(agx3_opt_pair_mov_imm16(ctx, 92u));
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }

   /* PHI sources stay untouched to preserve phi-web coalescing. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
      agx_context *ctx = b->shader;

      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index p0 = agx_temp(ctx, AGX_SIZE_16);
      agx_instr *phi = agx_phi_to(b, p0, 2);
      phi->src[0] = w0;
      phi->src[1] = w1;
      agx_unit_test(b, p0);
      agx_stop(b);

      EXPECT_FALSE(agx3_opt_pair_mov_imm16(ctx, 92u));
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }

   /* AGX2 stays untouched. */
   {
      agx_shader_key key;
      agx_builder *b = make_shader(&key, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G);
      agx_context *ctx = b->shader;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index w0 = agx_mov_imm(b, 16, 0x2565u);
      agx_index a0 = agx_hmul(b, w0, x);
      agx_index w1 = agx_mov_imm(b, 16, 0xad9fu);
      agx_index a1 = agx_hfma(b, w1, x, a0);
      agx_unit_test(b, a1);
      agx_stop(b);

      EXPECT_FALSE(agx3_opt_pair_mov_imm16(ctx, 92u));
      unsigned c16 = 0, c32 = 0;
      count_mov_imms(ctx, &c16, &c32);
      EXPECT_EQ(c16, 2u);
      EXPECT_EQ(c32, 0u);
   }
}
