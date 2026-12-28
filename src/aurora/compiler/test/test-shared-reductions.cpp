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
         return eval_nir_def(alu->src[s].src.ssa, vals) & mask;
      };
      switch (alu->op) {
      case nir_op_mov:
         out = get(0);
         break;
      case nir_op_imin:
         out = (uint64_t)std::min(util_sign_extend(get(0), bs),
                                  util_sign_extend(get(1), bs)) & mask;
         break;
      case nir_op_imax:
         out = (uint64_t)std::max(util_sign_extend(get(0), bs),
                                  util_sign_extend(get(1), bs)) & mask;
         break;
      case nir_op_umin:
         out = std::min(get(0), get(1));
         break;
      case nir_op_umax:
         out = std::max(get(0), get(1));
         break;
      case nir_op_iand:
         out = get(0) & get(1);
         break;
      case nir_op_ior:
         out = get(0) | get(1);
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

static uint64_t
eval_nir_scalar_block(nir_block *block,
                      const std::unordered_map<const nir_def *, uint64_t> &inputs,
                      const nir_def *target)
{
   (void)block;
   std::unordered_map<const nir_def *, uint64_t> vals = inputs;
   return eval_nir_def(target, vals);
}

TEST(SharedReductions, SlidingWindowRingMinBitExact)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "sliding_window_ring_min");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *d[16];
   for (unsigned i = 0; i < 16; ++i) {
      d[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                             .align_mul = 4);
   }

   nir_def *score = nir_imm_int(&b, 0);
   for (unsigned start = 0; start < 16; ++start) {
      nir_def *w = nir_imm_int(&b, 255);
      for (unsigned k = 0; k < 9; ++k)
         w = nir_imin(&b, w, d[(start + k) % 16]);
      score = nir_imax(&b, score, w);
   }
   nir_store_global(&b, score, base, .write_mask = 1, .align_mul = 4);

   nir_block *blk = nir_start_block(b.impl);
   nir_validate_shader(b.shader, "before shared_reductions");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imin), 144u);

   /* Capture reference outputs across 32 deterministic pseudo-random vectors. */
   std::vector<std::unordered_map<const nir_def *, uint64_t>> cases;
   std::vector<uint64_t> expected;
   uint32_t rng = 0x12345678u;
   for (unsigned t = 0; t < 32; ++t) {
      std::unordered_map<const nir_def *, uint64_t> in;
      for (unsigned i = 0; i < 16; ++i) {
         rng = rng * 1664525u + 1013904223u;
         int32_t v = (int32_t)((rng >> 23) - 256);
         in[d[i]] = (uint32_t)v;
      }
      expected.push_back(eval_nir_scalar_block(blk, in, score));
      cases.push_back(std::move(in));
   }

   EXPECT_TRUE(agx_nir_opt_shared_reductions(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after shared_reductions");

   const unsigned after_imin = count_alu_op(b.shader, nir_op_imin);
   EXPECT_LE(after_imin, 56u);

   /* Find the rewritten score def fed into store_global. */
   const nir_def *new_score = NULL;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
         new_score = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   ASSERT_NE(new_score, nullptr);
   for (unsigned t = 0; t < cases.size(); ++t) {
      EXPECT_EQ(eval_nir_scalar_block(blk, cases[t], new_score), expected[t])
         << "case " << t;
   }

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_shared_reductions(b.shader));
   ralloc_free(b.shader);
}

TEST(SharedReductions, MultiUseRootAsLeafAndBitSizes)
{
   for (unsigned bs : {16u, 32u, 64u}) {
      SCOPED_TRACE(bs);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "multi_use_root_leaf");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x[6];
      for (unsigned i = 0; i < 6; ++i) {
         x[i] = nir_load_global(&b, 1, bs, nir_iadd_imm(&b, base, i * 8),
                                .align_mul = bs / 8);
      }

      /* r0 = x0 | x1 | x2 | x3 (used both externally and as a leaf of r3). */
      nir_def *r0 = nir_ior(&b, nir_ior(&b, nir_ior(&b, x[0], x[1]), x[2]), x[3]);
      nir_def *r1 = nir_ior(&b, nir_ior(&b, nir_ior(&b, x[0], x[1]), x[2]), x[4]);
      nir_def *r2 = nir_ior(&b, nir_ior(&b, nir_ior(&b, x[0], x[1]), x[2]), x[5]);
      nir_def *r3 = nir_ior(&b, r0, nir_ior(&b, x[4], x[5]));
      nir_def *out = nir_ixor(&b, nir_ixor(&b, r0, r1), nir_ixor(&b, r2, r3));
      nir_store_global(&b, out, base, .write_mask = 1, .align_mul = bs / 8);

      nir_validate_shader(b.shader, "before multi_use_root");
      const unsigned before = count_alu_op(b.shader, nir_op_ior);
      EXPECT_TRUE(agx_nir_opt_shared_reductions(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after multi_use_root");
      EXPECT_LT(count_alu_op(b.shader, nir_op_ior), before);
      ralloc_free(b.shader);
   }
}

TEST(SharedReductions, NegativeDisjointAndNonIdempotentAndPreamble)
{
   /* 1. Disjoint reductions have no shared pairs -> no progress. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "disjoint_min");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x[8];
      for (unsigned i = 0; i < 8; ++i)
         x[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4), .align_mul = 4);
      nir_def *a = nir_imin(&b, nir_imin(&b, x[0], x[1]), nir_imin(&b, x[2], x[3]));
      nir_def *c = nir_imin(&b, nir_imin(&b, x[4], x[5]), nir_imin(&b, x[6], x[7]));
      nir_store_global(&b, nir_iadd(&b, a, c), base, .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before disjoint");
      EXPECT_FALSE(agx_nir_opt_shared_reductions(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Preamble functions are skipped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "preamble_skip");
      b.impl->function->is_preamble = true;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x[6];
      for (unsigned i = 0; i < 6; ++i)
         x[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4), .align_mul = 4);
      nir_def *r0 = nir_iand(&b, nir_iand(&b, x[0], x[1]), nir_iand(&b, x[2], x[3]));
      nir_def *r1 = nir_iand(&b, nir_iand(&b, x[0], x[1]), nir_iand(&b, x[2], x[4]));
      nir_def *r2 = nir_iand(&b, nir_iand(&b, x[0], x[1]), nir_iand(&b, x[2], x[5]));
      nir_store_preamble(&b, nir_ixor(&b, nir_ixor(&b, r0, r1), r2), .base = 4);
      EXPECT_FALSE(agx_nir_opt_shared_reductions(b.shader));
      ralloc_free(b.shader);
   }
}

} /* namespace */
