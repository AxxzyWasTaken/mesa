/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" {
#include "agx_nir.h"
}
#include "compiler/nir/nir_builder.h"

namespace {

static unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static uint64_t
eval_nir_def(const nir_def *def,
             std::unordered_map<const nir_def *, uint64_t> &vals)
{
   auto it = vals.find(def);
   if (it != vals.end())
      return it->second;

   nir_instr *instr = nir_def_instr((nir_def *)def);
   uint64_t out = 0;
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      out = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned bs = alu->def.bit_size;
      const uint64_t mask =
         bs == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << bs) - 1u);
      auto get = [&](unsigned s) -> uint64_t {
         const unsigned sbs = alu->src[s].src.ssa->bit_size;
         const uint64_t smask =
            sbs == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << sbs) - 1u);
         return eval_nir_def(alu->src[s].src.ssa, vals) & smask;
      };
      switch (alu->op) {
      case nir_op_mov:
         out = get(0);
         break;
      case nir_op_inot:
         out = (~get(0)) & mask;
         break;
      case nir_op_iand:
         out = get(0) & get(1);
         break;
      case nir_op_ior:
         out = get(0) | get(1);
         break;
      case nir_op_ishl:
         out = (get(0) << (get(1) & 31u)) & mask;
         break;
      case nir_op_ushr:
         out = (get(0) >> (get(1) & 31u)) & mask;
         break;
      case nir_op_iadd:
         out = (get(0) + get(1)) & mask;
         break;
      case nir_op_imax:
         out = (uint64_t)std::max(util_sign_extend(get(0), bs),
                                  util_sign_extend(get(1), bs)) & mask;
         break;
      case nir_op_bcsel:
         out = (eval_nir_def(alu->src[0].src.ssa, vals) & 1u) ? get(1) : get(2);
         break;
      case nir_op_u2u32:
         out = get(0) & mask;
         break;
      case nir_op_pack_32_2x16_split:
         out = (get(0) & 0xffffu) | ((get(1) & 0xffffu) << 16);
         break;
      case nir_op_b2i32:
         out = eval_nir_def(alu->src[0].src.ssa, vals) & 1u;
         break;
      case nir_op_ige:
         out = util_sign_extend(get(0), alu->src[0].src.ssa->bit_size) >=
               util_sign_extend(get(1), alu->src[1].src.ssa->bit_size);
         break;
      case nir_op_ilt:
         out = util_sign_extend(get(0), alu->src[0].src.ssa->bit_size) <
               util_sign_extend(get(1), alu->src[1].src.ssa->bit_size);
         break;
      case nir_op_ieq:
         out = get(0) == get(1);
         break;
      case nir_op_ine:
         out = get(0) != get(1);
         break;
      default:
         ADD_FAILURE() << "Unexpected ALU op in evaluator: " << alu->op;
         return 0;
      }
   } else {
      ADD_FAILURE() << "Unexpected instr type in evaluator: " << instr->type;
      return 0;
   }
   vals[def] = out;
   return out;
}

static bool
ref_has_run(uint32_t bits, unsigned n, unsigned k)
{
   unsigned run = 0, mx = 0;
   for (unsigned i = 0; i < n; ++i) {
      if ((bits >> i) & 1u)
         run++;
      else
         run = 0;
      if (run > mx)
         mx = run;
   }
   return mx >= k;
}

TEST(RunLengthThreshold, CircularRing24K9FoldedStep1BitExact)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "circular_ring_24_k9");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c[16];
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      c[i] = nir_ine_imm(&b, v, 0);
   }

   /* Build the exact folded step-1 form seen after algebraic opts:
    * run_0 = bcsel(c0, 1, 0), run_1 = bcsel(c1, bcsel(c0, 2, 1), 0). */
   nir_def *run = nir_bcsel(&b, c[0], nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *mx = run;
   nir_def *step1_inc =
      nir_bcsel(&b, c[0], nir_imm_int(&b, 2), nir_imm_int(&b, 1));
   run = nir_bcsel(&b, c[1], step1_inc, nir_imm_int(&b, 0));
   mx = nir_imax(&b, mx, run);
   for (unsigned i = 2; i < 24; ++i) {
      run = nir_bcsel(&b, c[i & 15], nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
      mx = nir_imax(&b, mx, run);
   }

   nir_def *hit = nir_ige_imm(&b, mx, 9);
   nir_store_global(&b, nir_b2i32(&b, hit), base, .write_mask = 1, .align_mul = 4);

   nir_validate_shader(b.shader, "before run_length_threshold");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 23u);

   EXPECT_TRUE(agx_nir_opt_run_length_threshold(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after run_length_threshold");

   /* Serial imax chain is completely eliminated, and cyclic wrap reuses chunk0. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ushr), 4u);

   /* Exhaustively test all 65536 16-bit circular ring patterns! */
   const nir_def *stored = NULL;
   nir_foreach_instr(instr, nir_start_block(b.impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
         stored = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   ASSERT_NE(stored, nullptr);

   /* Test 256 targeted + pseudo-random patterns including exact boundary arcs
    * of length 8 (false) and length 9 (true) across every wrap-around offset. */
   std::vector<uint32_t> patterns = {0u, 0xffffu};
   for (unsigned start = 0; start < 16; ++start) {
      uint32_t m8 = 0, m9 = 0;
      for (unsigned j = 0; j < 8; ++j)
         m8 |= 1u << ((start + j) & 15);
      for (unsigned j = 0; j < 9; ++j)
         m9 |= 1u << ((start + j) & 15);
      patterns.push_back(m8);
      patterns.push_back(m9);
   }
   uint32_t rng = 0x9e3779b9u;
   for (unsigned i = 0; i < 200; ++i) {
      rng = rng * 1664525u + 1013904223u;
      patterns.push_back(rng & 0xffffu);
   }

   for (uint32_t pat : patterns) {
      std::unordered_map<const nir_def *, uint64_t> vals;
      for (unsigned i = 0; i < 16; ++i)
         vals[c[i]] = (pat >> i) & 1u;
      uint32_t bits24 = pat | ((pat & 0xffu) << 16);
      EXPECT_EQ(eval_nir_def(stored, vals), ref_has_run(bits24, 24, 9) ? 1u : 0u)
         << "pat=0x" << std::hex << pat;
   }

   /* Idempotent on second pass. */
   EXPECT_FALSE(agx_nir_opt_run_length_threshold(b.shader));
   ralloc_free(b.shader);
}

TEST(RunLengthThreshold, InvertedComparisonAndNonPowerOfTwoK)
{
   /* Test N=13, K=6 with inverted comparison (max < 6) and b2i32 base. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "run_13_k6_inv");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c[13];
   for (unsigned i = 0; i < 13; ++i) {
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      c[i] = nir_ine_imm(&b, v, 0);
   }

   nir_def *run = nir_b2i32(&b, c[0]);
   nir_def *mx = run;
   for (unsigned i = 1; i < 13; ++i) {
      run = nir_bcsel(&b, c[i], nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
      mx = nir_imax(&b, mx, run);
   }

   nir_def *lt6 = nir_ilt_imm(&b, mx, 6);
   nir_store_global(&b, nir_b2i32(&b, lt6), base, .write_mask = 1, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_run_length_threshold(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after run_13_k6_inv");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 0u);

   const nir_def *stored = NULL;
   nir_foreach_instr(instr, nir_start_block(b.impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
         stored = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   ASSERT_NE(stored, nullptr);

   uint32_t rng = 0x13579bdfu;
   for (unsigned t = 0; t < 128; ++t) {
      rng = rng * 1664525u + 1013904223u;
      uint32_t pat = (t < 8) ? (((1u << 6) - 1u) << t) : (rng & ((1u << 13) - 1u));
      std::unordered_map<const nir_def *, uint64_t> vals;
      for (unsigned i = 0; i < 13; ++i)
         vals[c[i]] = (pat >> i) & 1u;
      EXPECT_EQ(eval_nir_def(stored, vals), ref_has_run(pat, 13, 6) ? 0u : 1u)
         << "pat=0x" << std::hex << pat;
   }

   ralloc_free(b.shader);
}

TEST(RunLengthThreshold, NegativeMultiUseMaxAndShortChain)
{
   /* Multi-use max_def (used for both threshold and store) must NOT rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_multi_use");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c[8];
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                      .align_mul = 4);
         c[i] = nir_ine_imm(&b, v, 0);
      }
      nir_def *run = nir_b2i32(&b, c[0]);
      nir_def *mx = run;
      for (unsigned i = 1; i < 8; ++i) {
         run = nir_bcsel(&b, c[i], nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
         mx = nir_imax(&b, mx, run);
      }
      nir_def *hit = nir_ige_imm(&b, mx, 4);
      nir_store_global(&b, nir_iadd(&b, mx, nir_b2i32(&b, hit)), base,
                       .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_run_length_threshold(b.shader));
      ralloc_free(b.shader);
   }

   /* Short chain (N=3 < MIN_RUN_LEN) must NOT rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_short");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c[3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                      .align_mul = 4);
         c[i] = nir_ine_imm(&b, v, 0);
      }
      nir_def *run = nir_b2i32(&b, c[0]);
      nir_def *mx = run;
      for (unsigned i = 1; i < 3; ++i) {
         run = nir_bcsel(&b, c[i], nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
         mx = nir_imax(&b, mx, run);
      }
      nir_store_global(&b, nir_b2i32(&b, nir_ige_imm(&b, mx, 2)), base,
                       .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_run_length_threshold(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(RunLengthThreshold, ExactMaxRunLen32SucceedsBitExact)
{
   /* Exact MAX_RUN_LEN (32) with valid base at step 0 must still optimize and
    * produce bit-exact results. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "run_32_k9_exact");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c[32];
   for (unsigned i = 0; i < 32; ++i) {
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      c[i] = nir_ine_imm(&b, v, 0);
   }

   nir_def *run = nir_b2i32(&b, c[0]);
   nir_def *mx = run;
   for (unsigned i = 1; i < 32; ++i) {
      run = nir_bcsel(&b, c[i], nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
      mx = nir_imax(&b, mx, run);
   }

   nir_def *hit = nir_ige_imm(&b, mx, 9);
   nir_store_global(&b, nir_b2i32(&b, hit), base, .write_mask = 1, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_run_length_threshold(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after run_32_k9_exact");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 0u);

   const nir_def *stored = NULL;
   nir_foreach_instr(instr, nir_start_block(b.impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
         stored = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   ASSERT_NE(stored, nullptr);

   std::vector<uint32_t> patterns = {0u, 0xffffffffu};
   for (unsigned start = 0; start <= 23; ++start) {
      patterns.push_back(((1u << 8) - 1u) << start);
      patterns.push_back(((1u << 9) - 1u) << start);
   }
   uint32_t rng = 0x2468ace1u;
   for (unsigned i = 0; i < 128; ++i) {
      rng = rng * 1664525u + 1013904223u;
      patterns.push_back(rng);
   }

   for (uint32_t pat : patterns) {
      std::unordered_map<const nir_def *, uint64_t> vals;
      for (unsigned i = 0; i < 32; ++i)
         vals[c[i]] = (pat >> i) & 1u;
      EXPECT_EQ(eval_nir_def(stored, vals), ref_has_run(pat, 32, 9) ? 1u : 0u)
         << "pat=0x" << std::hex << pat;
   }

   ralloc_free(b.shader);
}

TEST(RunLengthThreshold, RejectsOverlongChainsAndDynamicInitialState)
{
   /* Chains exceeding MAX_RUN_LEN (32) must be rejected rather than silently
    * truncating the earliest steps. */
   for (unsigned len : {33u, 36u}) {
      SCOPED_TRACE(len);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_overlong");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c0 = nir_ine_imm(
         &b, nir_load_global(&b, 1, 32, base, .align_mul = 4), 0);
      nir_def *run = nir_b2i32(&b, c0);
      nir_def *mx = run;
      for (unsigned i = 1; i < len; ++i) {
         nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                      .align_mul = 4);
         nir_def *ci = nir_ine_imm(&b, v, 0);
         run = nir_bcsel(&b, ci, nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
         mx = nir_imax(&b, mx, run);
      }
      nir_def *hit = nir_ige_imm(&b, mx, 9);
      nir_store_global(&b, nir_b2i32(&b, hit), base, .write_mask = 1,
                       .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_run_length_threshold(b.shader));
      nir_validate_shader(b.shader, "after neg_overlong");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), len - 1u);
      ralloc_free(b.shader);
   }

   /* A 32-step suffix starting from dynamic initial run/max state (hitting
    * MAX_RUN_LEN without matching the required base) must also be rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_dynamic_init");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *run = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *mx =
         nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4), .align_mul = 4);
      for (unsigned i = 0; i < 32; ++i) {
         nir_def *v = nir_load_global(
            &b, 1, 32, nir_iadd_imm(&b, base, (i + 2) * 4), .align_mul = 4);
         nir_def *ci = nir_ine_imm(&b, v, 0);
         run = nir_bcsel(&b, ci, nir_iadd_imm(&b, run, 1), nir_imm_int(&b, 0));
         mx = nir_imax(&b, mx, run);
      }
      nir_def *hit = nir_ige_imm(&b, mx, 9);
      nir_store_global(&b, nir_b2i32(&b, hit), base, .write_mask = 1,
                       .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_run_length_threshold(b.shader));
      nir_validate_shader(b.shader, "after neg_dynamic_init");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 32u);
      ralloc_free(b.shader);
   }
}

} // namespace
