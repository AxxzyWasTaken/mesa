/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>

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
         out = get(0) & mask;
         break;
      case nir_op_u2u32:
         out = get(0) & mask;
         break;
      case nir_op_iand:
         out = (get(0) & get(1)) & mask;
         break;
      case nir_op_isub:
         out = (get(0) - get(1)) & mask;
         break;
      case nir_op_imin:
         out = (uint64_t)std::min(util_sign_extend(get(0), bs),
                                  util_sign_extend(get(1), bs)) & mask;
         break;
      case nir_op_imax:
         out = (uint64_t)std::max(util_sign_extend(get(0), bs),
                                  util_sign_extend(get(1), bs)) & mask;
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

TEST(FactorOffsetMinMax, BrightAndDarkRingScoreBitExact)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "ring_score_factor_isub");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c_raw = nir_load_global(&b, 1, 8, base, .align_mul = 1);
   nir_def *c = nir_u2u32(&b, c_raw);
   nir_def *r_raw[16], *r[16];
   for (unsigned i = 0; i < 16; ++i) {
      r_raw[i] = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, base, i + 1),
                                 .align_mul = 1);
      r[i] = nir_u2u32(&b, r_raw[i]);
   }

   /* Bright: max(0, max_k(min(255, min_j(r[(k+j)&15] - c)))). */
   nir_def *best_b = nir_imm_int(&b, 0);
   for (unsigned k = 0; k < 16; ++k) {
      nir_def *m = nir_imm_int(&b, 255);
      for (unsigned j = 0; j < 9; ++j)
         m = nir_imin(&b, m, nir_isub(&b, r[(k + j) & 15], c));
      best_b = nir_imax(&b, best_b, m);
   }

   /* Dark: max(0, max_k(min(255, min_j(c - r[(k+j)&15])))). */
   nir_def *best_d = nir_imm_int(&b, 0);
   for (unsigned k = 0; k < 16; ++k) {
      nir_def *m = nir_imm_int(&b, 255);
      for (unsigned j = 0; j < 9; ++j)
         m = nir_imin(&b, m, nir_isub(&b, c, r[(k + j) & 15]));
      best_d = nir_imax(&b, best_d, m);
   }
   best_d = nir_imax(&b, best_b, best_d);

   nir_store_global(&b, best_d, base, .write_mask = 1, .align_mul = 4);

   nir_opt_cse(b.shader);
   nir_validate_shader(b.shader, "before factor_offset_minmax");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_isub), 32u);

   EXPECT_TRUE(agx_nir_opt_factor_offset_minmax(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after factor_offset_minmax");

   /* All 32 inner isubs collapse to 2 boundary isubs (1 bright, 1 dark). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_isub), 2u);

   const nir_def *stored = NULL;
   nir_foreach_instr(instr, nir_start_block(b.impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
         stored = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   ASSERT_NE(stored, nullptr);

   uint32_t rng = 0xfeedfaceu;
   for (unsigned t = 0; t < 64; ++t) {
      std::unordered_map<const nir_def *, uint64_t> vals;
      rng = rng * 1664525u + 1013904223u;
      int cv = (int)((rng >> 24) & 0xffu);
      vals[c_raw] = (uint64_t)cv;
      int rv[16];
      for (unsigned i = 0; i < 16; ++i) {
         rng = rng * 1664525u + 1013904223u;
         rv[i] = (int)((rng >> 24) & 0xffu);
         vals[r_raw[i]] = (uint64_t)rv[i];
      }
      int ref = 0;
      for (unsigned k = 0; k < 16; ++k) {
         int mb = 255, md = 255;
         for (unsigned j = 0; j < 9; ++j) {
            mb = std::min(mb, rv[(k + j) & 15] - cv);
            md = std::min(md, cv - rv[(k + j) & 15]);
         }
         ref = std::max(ref, std::max(mb, md));
      }
      EXPECT_EQ((int32_t)eval_nir_def(stored, vals), ref) << "case " << t;
   }

   EXPECT_FALSE(agx_nir_opt_factor_offset_minmax(b.shader));
   ralloc_free(b.shader);
}

TEST(FactorOffsetMinMax, NegativeSignedOverflowAndExternalUse)
{
   /* Full 32-bit unconstrained inputs may signed-overflow on isub -> must skip. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_overflow");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4), .align_mul = 4);
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8), .align_mul = 4);
      nir_def *res = nir_imin(&b, nir_isub(&b, x, c), nir_isub(&b, y, c));
      nir_store_global(&b, res, base, .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_offset_minmax(b.shader));
      ralloc_free(b.shader);
   }

   /* Non-negative inputs where both isubs have external uses -> no net savings. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "neg_ext_uses");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *c = nir_u2u32(&b, nir_load_global(&b, 1, 8, base, .align_mul = 1));
      nir_def *x = nir_u2u32(&b, nir_load_global(&b, 1, 8, nir_iadd_imm(&b, base, 1), .align_mul = 1));
      nir_def *y = nir_u2u32(&b, nir_load_global(&b, 1, 8, nir_iadd_imm(&b, base, 2), .align_mul = 1));
      nir_def *dx = nir_isub(&b, x, c);
      nir_def *dy = nir_isub(&b, y, c);
      nir_def *m = nir_imin(&b, dx, dy);
      nir_store_global(&b, nir_iadd(&b, m, nir_iadd(&b, dx, dy)), base,
                       .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_offset_minmax(b.shader));
      ralloc_free(b.shader);
   }
}

/* Every implementation numbers its SSA defs from zero and the range cache is
 * keyed by index, so a bound proven in the main shader must not answer for the
 * def with the same index in the preamble: imin(255, x - c) is redundant only
 * if x itself is known to be at most 255. */
TEST(FactorOffsetMinMax, RangesStayInTheirImpl)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "factor_offset_two_impls");
   nir_builder p =
      nir_builder_at(nir_after_impl(nir_shader_get_preamble(b.shader)));

   struct clamp_shader {
      nir_def *raw[3];
      nir_intrinsic_instr *store;
   };

   /* imax(imin(255, x - c), y - c) */
   auto build = [](nir_builder *n, uint32_t mask) {
      clamp_shader s;
      nir_def *base = nir_load_preamble(n, 1, 64, .base = 0);
      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i) {
         s.raw[i] = nir_load_global(n, 1, 32, nir_iadd_imm(n, base, 4 * i),
                                    .align_mul = 4);
         v[i] = nir_iand_imm(n, s.raw[i], mask);
      }
      nir_def *clamped =
         nir_imin(n, nir_imm_int(n, 255), nir_isub(n, v[0], v[2]));
      nir_def *res = nir_imax(n, clamped, nir_isub(n, v[1], v[2]));
      s.store = nir_store_global(n, res, base, .write_mask = 1, .align_mul = 4);
      return s;
   };
   clamp_shader main = build(&b, 0xff);
   clamp_shader preamble = build(&p, INT32_MAX);
   ASSERT_EQ(main.store->src[0].ssa->index, preamble.store->src[0].ssa->index);

   auto eval = [](const clamp_shader &s, uint32_t x, uint32_t y, uint32_t c) {
      std::unordered_map<const nir_def *, uint64_t> vals = {{s.raw[0], x},
                                                            {s.raw[1], y},
                                                            {s.raw[2], c}};
      return (int32_t)eval_nir_def(s.store->src[0].ssa, vals);
   };
   ASSERT_EQ(eval(main, 200, 0, 0), 200);
   ASSERT_EQ(eval(preamble, 1000, 0, 0), 255);

   EXPECT_TRUE(agx_nir_opt_factor_offset_minmax(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after factor_offset_minmax two impls");

   /* The main shader's clamp is redundant, the preamble's is not. */
   EXPECT_EQ(nir_def_as_alu(main.store->src[0].ssa)->op, nir_op_isub);
   EXPECT_EQ(eval(main, 200, 0, 0), 200);
   EXPECT_EQ(eval(preamble, 1000, 0, 0), 255);
   ralloc_free(b.shader);
}

} // namespace
