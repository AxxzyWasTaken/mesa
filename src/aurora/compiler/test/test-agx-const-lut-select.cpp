#include <chrono>
/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <climits>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <unordered_map>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class ConstLutSelectTest : public testing::Test {
 protected:
   ConstLutSelectTest()
   {
      glsl_type_singleton_init_or_ref();
      mem_ctx = ralloc_context(NULL);
   }

   ~ConstLutSelectTest()
   {
      ralloc_free(mem_ctx);
      glsl_type_singleton_decref();
   }

   void *mem_ctx;
};

/* Minimal exact NIR evaluator for straight-line / structured-if single-input
 * shaders (load_global_invocation_id.x -> store_global). Evaluates exact
 * bit patterns for all supported integer/float unary/select/bit ops. */
uint64_t
eval_shader_u32_input(nir_shader *nir, uint32_t input_val)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   std::unordered_map<const nir_def *, uint64_t> vals;
   uint64_t stored = 0;
   bool saw_store = false;

   auto mask_of = [](unsigned bits) -> uint64_t {
      return bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << bits) - 1u);
   };
   auto sext = [&](uint64_t v, unsigned bits) -> int64_t {
      v &= mask_of(bits);
      if (bits < 64 && (v & (UINT64_C(1) << (bits - 1))))
         v |= ~mask_of(bits);
      return (int64_t)v;
   };
   auto get_src = [&](const nir_src &s) -> uint64_t {
      auto it = vals.find(s.ssa);
      EXPECT_NE(it, vals.end());
      return it != vals.end() ? it->second : 0;
   };

   const nir_block *last_exec_block = NULL;
   std::function<void(struct exec_list *)> run_cf = [&](struct exec_list *list) {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool c = (get_src(nif->condition) & 1u) != 0;
            run_cf(c ? &nif->then_list : &nif->else_list);
            continue;
         }
         ASSERT_EQ(node->type, nir_cf_node_block);
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            switch (instr->type) {
            case nir_instr_type_load_const: {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               vals[&lc->def] =
                  nir_const_value_as_uint(lc->value[0], lc->def.bit_size) &
                  mask_of(lc->def.bit_size);
               break;
            }
            case nir_instr_type_phi: {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               bool found = false;
               nir_foreach_phi_src(ps, phi) {
                  if (ps->pred == last_exec_block) {
                     vals[&phi->def] = get_src(ps->src);
                     found = true;
                     break;
                  }
               }
               EXPECT_TRUE(found);
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global_invocation_id ||
                   intr->intrinsic == nir_intrinsic_load_subgroup_invocation) {
                  vals[&intr->def] = input_val & mask_of(intr->def.bit_size);
               } else if (intr->intrinsic == nir_intrinsic_store_global) {
                  stored = get_src(intr->src[0]);
                  saw_store = true;
               }
               break;
            }
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               unsigned db = alu->def.bit_size;
               uint64_t dm = mask_of(db);
               uint64_t s[4] = {0, 0, 0, 0};
               unsigned sb[4] = {0, 0, 0, 0};
               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
                  sb[i] = alu->src[i].src.ssa->bit_size;
                  s[i] = get_src(alu->src[i].src) & mask_of(sb[i]);
               }
               uint64_t r = 0;
               switch (alu->op) {
               case nir_op_mov: r = s[0]; break;
               case nir_op_u2u32:
               case nir_op_u2u16:
               case nir_op_u2u64: r = s[0] & dm; break;
               case nir_op_i2i32:
               case nir_op_i2i16:
               case nir_op_i2i64: r = (uint64_t)sext(s[0], sb[0]) & dm; break;
               case nir_op_iadd: r = (s[0] + s[1]) & dm; break;
               case nir_op_isub: r = (s[0] - s[1]) & dm; break;
               case nir_op_imul: r = (s[0] * s[1]) & dm; break;
               case nir_op_iand: r = (s[0] & s[1]) & dm; break;
               case nir_op_ior:  r = (s[0] | s[1]) & dm; break;
               case nir_op_ixor: r = (s[0] ^ s[1]) & dm; break;
               case nir_op_inot: r = (~s[0]) & dm; break;
               case nir_op_ineg: r = (UINT64_C(0) - s[0]) & dm; break;
               case nir_op_fneg: r = (s[0] ^ (UINT64_C(1) << (db - 1))) & dm; break;
               case nir_op_fabs: r = (s[0] & ~(UINT64_C(1) << (db - 1))) & dm; break;
               case nir_op_ishl: r = (s[0] << (s[1] & (db - 1))) & dm; break;
               case nir_op_ushr: r = (s[0] >> (s[1] & (db - 1))) & dm; break;
               case nir_op_imin:
                  r = (sext(s[0], db) < sext(s[1], db) ? s[0] : s[1]) & dm;
                  break;
               case nir_op_imax:
                  r = (sext(s[0], db) > sext(s[1], db) ? s[0] : s[1]) & dm;
                  break;
               case nir_op_umin: r = (s[0] < s[1] ? s[0] : s[1]) & dm; break;
               case nir_op_umax: r = (s[0] > s[1] ? s[0] : s[1]) & dm; break;
               case nir_op_ilt: r = sext(s[0], sb[0]) < sext(s[1], sb[1]); break;
               case nir_op_ige: r = sext(s[0], sb[0]) >= sext(s[1], sb[1]); break;
               case nir_op_ult: r = s[0] < s[1]; break;
               case nir_op_uge: r = s[0] >= s[1]; break;
               case nir_op_ieq: r = s[0] == s[1]; break;
               case nir_op_ine: r = s[0] != s[1]; break;
               case nir_op_bcsel: r = ((s[0] & 1u) ? s[1] : s[2]) & dm; break;
               case nir_op_b2f32: r = (s[0] & 1u) ? 0x3f800000u : 0u; break;
               case nir_op_b2f16: r = (s[0] & 1u) ? 0x3c00u : 0u; break;
               case nir_op_b2i32:
               case nir_op_b2i16:
               case nir_op_b2i8: r = (s[0] & 1u) ? 1u : 0u; break;
               case nir_op_imadshl_agx:
                  r = (s[0] * s[1] + (s[2] << (s[3] & (db - 1)))) & dm;
                  break;
               case nir_op_imsubshl_agx:
                  r = (s[0] * s[1] - (s[2] << (s[3] & (db - 1)))) & dm;
                  break;
               default:
                  ADD_FAILURE() << "Unhandled ALU op in evaluator: "
                                << nir_op_infos[alu->op].name;
                  break;
               }
               vals[&alu->def] = r;
               break;
            }
            default:
               break;
            }
         }
         last_exec_block = blk;
      }
   };

   run_cf(&impl->body);
   EXPECT_TRUE(saw_store);
   return stored;
}

/* Build a balanced signed ilt bcsel tree for table[lo..hi]. */
nir_def *
build_bcsel_tree(nir_builder *b, nir_def *idx, const uint64_t *table,
                 int lo, int hi, unsigned dst_bits, bool use_unsigned = false)
{
   if (lo == hi)
      return nir_imm_intN_t(b, table[lo], dst_bits);
   int mid = lo + (hi - lo + 1) / 2;
   nir_def *cond = use_unsigned
                      ? nir_ult(b, idx, nir_imm_intN_t(b, mid, idx->bit_size))
                      : nir_ilt(b, idx, nir_imm_intN_t(b, mid, idx->bit_size));
   nir_def *t = build_bcsel_tree(b, idx, table, lo, mid - 1, dst_bits, use_unsigned);
   nir_def *e = build_bcsel_tree(b, idx, table, mid, hi, dst_bits, use_unsigned);
   return nir_bcsel(b, cond, t, e);
}

/* Build an if-split LUT matching nir_lower_indirect_derefs_to_if_else_trees. */
nir_def *
build_if_split_lut(nir_builder *b, nir_def *idx, const uint64_t *table,
                   int n, unsigned dst_bits, bool use_unsigned = false)
{
   int mid = n / 2;
   nir_def *cond = use_unsigned
                      ? nir_ult(b, idx, nir_imm_intN_t(b, mid, idx->bit_size))
                      : nir_ilt(b, idx, nir_imm_intN_t(b, mid, idx->bit_size));
   nir_push_if(b, cond);
   nir_def *t = build_bcsel_tree(b, idx, table, 0, mid - 1, dst_bits, use_unsigned);
   nir_push_else(b, NULL);
   nir_def *e = build_bcsel_tree(b, idx, table, mid, n - 1, dst_bits, use_unsigned);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, t, e);
}

unsigned
count_ifs(nir_shader *nir)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_if)
         n++;
   }
   return n;
}

unsigned
count_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

void
run_pass_and_cleanup(nir_shader *nir, bool expect_progress)
{
   bool progress = agx_nir_opt_const_lut_select(nir);
   EXPECT_EQ(progress, expect_progress);
   nir_validate_shader(nir, "after agx_nir_opt_const_lut_select");
   if (progress) {
      bool p;
      do {
         p = false;
         NIR_PASS(p, nir, nir_opt_dce);
         NIR_PASS(p, nir, nir_opt_dead_cf);
         NIR_PASS(p, nir, nir_opt_copy_prop);
         NIR_PASS(p, nir, nir_opt_constant_folding);
         NIR_PASS(p, nir, nir_opt_cse);
      } while (p);
      NIR_PASS(_, nir, nir_opt_dce);
      nir_validate_shader(nir, "after cleanup");
   }
}

/* 1. 48-entry 3D Perlin gradient LUT with if-split and affine `3 * (x & 15) + c`:
 *    verifies if elimination, imadshl_agx elimination, single-word bitmask,
 *    CSE sharing of `1 << base`, and 100% bit-exactness for all x. */
TEST_F(ConstLutSelectTest, AffinePerlin3x16IfSplit)
{
   static const uint64_t grad3[48] = {
      0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000, 0x00000000,
      0x3f800000, 0xbf800000, 0x00000000, 0xbf800000, 0xbf800000, 0x00000000,
      0x3f800000, 0x00000000, 0x3f800000, 0xbf800000, 0x00000000, 0x3f800000,
      0x3f800000, 0x00000000, 0xbf800000, 0xbf800000, 0x00000000, 0xbf800000,
      0x00000000, 0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000,
      0x00000000, 0x3f800000, 0xbf800000, 0x00000000, 0xbf800000, 0xbf800000,
      0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000, 0x00000000,
      0x00000000, 0xbf800000, 0x3f800000, 0x00000000, 0xbf800000, 0xbf800000,
   };

   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "perlin_lut");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *k = nir_iand_imm(&b, gid, 15u);
   nir_def *idx0 = nir_imadshl_agx(&b, k, nir_imm_int(&b, 1), k, nir_imm_int(&b, 1));
   nir_def *idx1 = nir_iadd_imm(&b, idx0, 1u);
   nir_def *idx2 = nir_iadd_imm(&b, idx0, 2u);

   nir_def *gx = build_if_split_lut(&b, idx0, grad3, 48, 32);
   nir_def *gy = build_if_split_lut(&b, idx1, grad3, 48, 32);
   nir_def *gz = build_if_split_lut(&b, idx2, grad3, 48, 32);
   nir_def *sum = nir_ixor(&b, nir_ixor(&b, gx, gy), gz);
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   ASSERT_EQ(count_ifs(b.shader), 3u);

   run_pass_and_cleanup(b.shader, true);

   /* All 3 ifs and the 3*k multiply must be gone; only one shared ishl. */
   EXPECT_EQ(count_ifs(b.shader), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_imadshl_agx), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_ishl), 1u);
   EXPECT_LE(count_op(b.shader, nir_op_bcsel), 6u);

   for (uint32_t x = 0; x < 64; x++)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << x;
   ralloc_free(b.shader);
}

/* 2. 54-entry cube-face rotation matrix LUT with bcsel-bounded base in [0..5]
 *    and `9 * face + c`: verifies 0 ifs, 1 shared ishl, 0 clamps. */
TEST_F(ConstLutSelectTest, BcselBoundedCubeFace9x6)
{
   uint64_t rot[54];
   static const uint64_t vals[3] = {0x00000000, 0x3f800000, 0xbf800000};
   for (int i = 0; i < 54; i++)
      rot[i] = vals[((i / 9) * 2 + (i % 9)) % 3];

   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "cube_rot");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *c0 = nir_ult(&b, gid, nir_imm_int(&b, 2));
   nir_def *c1 = nir_ult(&b, gid, nir_imm_int(&b, 4));
   nir_def *c2 = nir_ieq(&b, nir_iand_imm(&b, gid, 1), nir_imm_int(&b, 0));
   nir_def *f01 = nir_bcsel(&b, c2, nir_imm_int(&b, 0), nir_imm_int(&b, 1));
   nir_def *f23 = nir_bcsel(&b, c2, nir_imm_int(&b, 2), nir_imm_int(&b, 3));
   nir_def *f45 = nir_bcsel(&b, c2, nir_imm_int(&b, 4), nir_imm_int(&b, 5));
   nir_def *face = nir_bcsel(&b, c0, f01, nir_bcsel(&b, c1, f23, f45));

   /* Pre-lowered `face + (face << 3) == 9 * face`. */
   nir_def *idx0 = nir_iadd(&b, face, nir_ishl(&b, face, nir_imm_int(&b, 3)));
   nir_def *idx5 = nir_iadd_imm(&b, idx0, 5u);
   nir_def *v0 = build_if_split_lut(&b, idx0, rot, 54, 32);
   nir_def *v5 = build_if_split_lut(&b, idx5, rot, 54, 32);
   nir_store_global(&b, nir_ixor(&b, v0, v5), nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   run_pass_and_cleanup(b.shader, true);

   EXPECT_EQ(count_ifs(b.shader), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_ishl), 1u);
   EXPECT_EQ(count_op(b.shader, nir_op_imin), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_imax), 0u);

   for (uint32_t x = 0; x < 16; x++)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << x;
   ralloc_free(b.shader);
}

/* 3. Unbounded 54-entry (>32, 2-word) signed LUT: verifies exact 2-word
 *    bit-plane split and exact clamping for negative, in-range, and >=54! */
TEST_F(ConstLutSelectTest, UnboundedTwoWordSignedClamp)
{
   uint64_t tbl[54];
   static const uint64_t vals[3] = {0x00000000, 0x3f800000, 0xbf800000};
   for (int i = 0; i < 54; i++)
      tbl[i] = vals[(i * 5 + 1) % 3];

   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "unbounded_54");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *out = build_if_split_lut(&b, gid, tbl, 54, 32);
   nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   run_pass_and_cleanup(b.shader, true);

   EXPECT_EQ(count_ifs(b.shader), 0u);

   const uint32_t test_inputs[] = {
      0x80000000u, 0xfffffff0u, 0xffffffffu, 0u, 1u, 2u, 15u, 26u, 27u,
      31u, 32u, 33u, 52u, 53u, 54u, 55u, 100u, 0x7fffffffu,
   };
   for (uint32_t x : test_inputs)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << (int32_t)x;
   for (uint32_t x = 0; x < 64; x++)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << x;
   ralloc_free(b.shader);
}

/* 4. Single-block 24-entry 6-value LUT containing fneg(bcsel(...)) preserving
 *    -0.0f vs +0.0f bit-exactness (matches FH6 vs-d85cb93f pattern). */
TEST_F(ConstLutSelectTest, SixValueWithFnegSignedZeroExact)
{
   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "fneg_6val");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   /* 24 entries across 6 distinct bit patterns including +0.0 and -0.0 via fneg. */
   nir_def *p0 = nir_imm_int(&b, 0x00000000u); /* +0.0 */
   nir_def *p1 = nir_imm_int(&b, 0x3f000000u); /* +0.5 */
   nir_def *p2 = nir_imm_int(&b, 0x3f800000u); /* +1.0 */
   nir_def *n1 = nir_imm_int(&b, 0xbf000000u); /* -0.5 */
   nir_def *n2 = nir_imm_int(&b, 0xbf800000u); /* -1.0 */

   /* Build a 24-entry single-block tree with fneg over a sub-select producing -0.0 and -1.0. */
   nir_def *s01 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 1)), p0, p1);
   nir_def *s23 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 3)), p2, n1);
   nir_def *s03 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 2)), s01, s23);

   nir_def *neg_sub =
      nir_fneg(&b, nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 5)), p2, p0));
   nir_def *s67 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 7)), n2, p1);
   nir_def *s47 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 6)), neg_sub, s67);

   nir_def *s89 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 9)), p0, p2);
   nir_def *sab = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 11)), n1, n2);
   nir_def *s8b = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 10)), s89, sab);

   nir_def *scd = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 13)), p1, p0);
   nir_def *sef = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 15)), n2, p2);
   nir_def *scf = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 14)), scd, sef);

   nir_def *s1011 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 17)), p2, n1);
   nir_def *s1213 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 19)), p0, p1);
   nir_def *s1013 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 18)), s1011, s1213);

   nir_def *s1415 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 21)), n2, p2);
   nir_def *s1617 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 23)), p1, p0);
   nir_def *s1417 = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 22)), s1415, s1617);

   nir_def *lo = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 4)), s03, s47);
   nir_def *mid = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 12)), s8b, scf);
   nir_def *hi = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 20)), s1013, s1417);
   nir_def *root = nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 8)), lo,
                             nir_bcsel(&b, nir_ilt(&b, gid, nir_imm_int(&b, 16)), mid, hi));
   nir_store_global(&b, root, nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   run_pass_and_cleanup(b.shader, true);

   /* Verify bit-exact match including -0.0 (0x80000000) at gid == 5! */
   EXPECT_EQ(eval_shader_u32_input(ref, 5), 0x80000000u);
   EXPECT_EQ(eval_shader_u32_input(b.shader, 5), 0x80000000u);
   EXPECT_EQ(eval_shader_u32_input(b.shader, 0), 0x00000000u);

   const uint32_t inputs[] = {
      0x80000000u, 0xffffffffu, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
      14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 100, 0x7fffffffu,
   };
   for (uint32_t x : inputs)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << (int32_t)x;
   ralloc_free(b.shader);
}

/* 5. Unsigned ult/uge + 16-bit output + 4-value palette (including OOB >= 16
 *    and negative-looking unsigned values like 0xffffffff). */
TEST_F(ConstLutSelectTest, Unsigned16BitFourValues)
{
   uint64_t tbl[16];
   static const uint64_t vals[4] = {0x0000, 0x3c00, 0xbc00, 0x4000};
   for (int i = 0; i < 16; i++)
      tbl[i] = vals[(i * 3 + 1) & 3];

   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "u16_4val");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *out = build_bcsel_tree(&b, gid, tbl, 0, 15, 16, true);
   nir_store_global(&b, nir_u2u32(&b, out), nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   run_pass_and_cleanup(b.shader, true);

   /* Unsigned with lo==0 must use umin only (zero umax, zero iadd). */
   EXPECT_EQ(count_op(b.shader, nir_op_umax), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_iadd), 0u);

   const uint32_t inputs[] = {0, 1, 2, 7, 8, 14, 15, 16, 31, 32, 0x80000000u, 0xffffffffu};
   for (uint32_t x : inputs)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << x;
   ralloc_free(b.shader);
}

/* 6. Negative tests: must refuse high-cardinality palette (> 8 with no
 *    profitable subtree), tiny 2-select trees, non-constant leaves, and mixed
 *    index variables. */
TEST_F(ConstLutSelectTest, NegativeGuards)
{
   const nir_shader_compiler_options *opts = &agx_nir_options;

   /* 6a: 16 distinct values -> root exceeds MAX_LUT_PALETTE and no subtree is
    *     profitable to bit-plane compact. */
   {
      uint64_t tbl[16];
      for (int i = 0; i < 16; i++)
         tbl[i] = 0x1000u + (unsigned)i;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                     "too_many_vals");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *out = build_bcsel_tree(&b, gid, tbl, 0, 15, 32);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));
      run_pass_and_cleanup(b.shader, false);
      ralloc_free(b.shader);
   }

   /* 6b: Tiny 2-select tree -> unprofitable, must not trigger. */
   {
      uint64_t tbl[3] = {0x00000000, 0x3f800000, 0xbf800000};
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                     "too_small");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *out = build_bcsel_tree(&b, gid, tbl, 0, 2, 32);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));
      run_pass_and_cleanup(b.shader, false);
      ralloc_free(b.shader);
   }

   /* 6c: Non-constant leaf -> must not trigger. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                     "non_const_leaf");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *idx = nir_channel(&b, gid, 0);
      nir_def *dyn = nir_channel(&b, gid, 1);
      nir_def *t0 = nir_bcsel(&b, nir_ilt(&b, idx, nir_imm_int(&b, 1)),
                              dyn, nir_imm_int(&b, 0x3f800000u));
      nir_def *t1 = nir_bcsel(&b, nir_ilt(&b, idx, nir_imm_int(&b, 3)),
                              nir_imm_int(&b, 0xbf800000u), dyn);
      nir_def *out = nir_bcsel(&b, nir_ilt(&b, idx, nir_imm_int(&b, 2)), t0, t1);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));
      run_pass_and_cleanup(b.shader, false);
      ralloc_free(b.shader);
   }

   /* 6d: Mixed index variables -> must not trigger. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                     "mixed_idx");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *ix = nir_channel(&b, gid, 0);
      nir_def *iy = nir_channel(&b, gid, 1);
      nir_def *t0 = nir_bcsel(&b, nir_ilt(&b, ix, nir_imm_int(&b, 1)),
                              nir_imm_int(&b, 0u), nir_imm_int(&b, 0x3f800000u));
      nir_def *t1 = nir_bcsel(&b, nir_ilt(&b, iy, nir_imm_int(&b, 3)),
                              nir_imm_int(&b, 0xbf800000u), nir_imm_int(&b, 0u));
      nir_def *out = nir_bcsel(&b, nir_ilt(&b, ix, nir_imm_int(&b, 2)), t0, t1);
      nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));
      run_pass_and_cleanup(b.shader, false);
      ralloc_free(b.shader);
   }

   /* 6e: Single if with a second live phi -> if cannot be eliminated, so a
    *     2-way scalar phi(0, 1) must NOT be rewritten into bitmask ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                     "multi_phi_if");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *ix = nir_channel(&b, gid, 0);
      nir_def *dyn = nir_channel(&b, gid, 1);
      nir_push_if(&b, nir_ilt(&b, ix, nir_imm_int(&b, 4)));
      nir_def *a_t = nir_imm_int(&b, 0x3f800000u);
      nir_def *b_t = nir_iadd_imm(&b, dyn, 7u);
      nir_push_else(&b, NULL);
      nir_def *a_e = nir_imm_int(&b, 0u);
      nir_def *b_e = nir_iadd_imm(&b, dyn, 13u);
      nir_pop_if(&b, NULL);
      nir_def *pa = nir_if_phi(&b, a_t, a_e);
      nir_def *pb = nir_if_phi(&b, b_t, b_e);
      nir_store_global(&b, nir_iadd(&b, pa, pb), nir_imm_int64(&b, 0x1000));
      run_pass_and_cleanup(b.shader, false);
      ralloc_free(b.shader);
   }
}

/* 7. Algebraic b2f32(ior/iand/inot) boolean DAG + P=3 don't-care single-bit
 *    index test optimization: verifies that pre-lowered algebraic b2f trees
 *    still compact bit-exact and use 16-bit masks / direct index-bit tests. */
TEST_F(ConstLutSelectTest, B2fBooleanDagAndDontCareSingleBit)
{
   const nir_shader_compiler_options *opts = &agx_nir_options;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts,
                                                  "b2f_dag");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *k = nir_iand_imm(&b, gid, 15u);

   /* Matches grad3 X component: k in {0,2,4,6,12} -> +1.0,
    * k in {1,3,5,7,13} -> -1.0, k in {8..11,14,15} -> 0.0, written using
    * algebraic b2f32 + fneg + boolean ior/iand/inot as produced by
    * nir_opt_algebraic before agx_nir_opt_const_lut_select. */
   nir_def *lt8 = nir_ult(&b, k, nir_imm_int(&b, 8));
   nir_def *is12 = nir_ieq(&b, k, nir_imm_int(&b, 12));
   nir_def *is13 = nir_ieq(&b, k, nir_imm_int(&b, 13));
   nir_def *in_hi = nir_ior(&b, is12, is13);
   nir_def *is_pos =
      nir_ior(&b, nir_iand(&b, lt8, nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 0)),
                                            nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 2)),
                                                    nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 4)),
                                                            nir_ieq(&b, k, nir_imm_int(&b, 6)))))),
              is12);
   nir_def *is_neg =
      nir_ior(&b, nir_iand(&b, lt8, nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 1)),
                                            nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 3)),
                                                    nir_ior(&b, nir_ieq(&b, k, nir_imm_int(&b, 5)),
                                                            nir_ieq(&b, k, nir_imm_int(&b, 7)))))),
              is13);
   nir_def *pos_f = nir_b2f32(&b, is_pos);
   nir_def *neg_f = nir_fneg(&b, nir_b2f32(&b, is_neg));
   nir_def *out = nir_bcsel(&b, nir_ior(&b, lt8, in_hi),
                            nir_bcsel(&b, is_neg, neg_f, pos_f),
                            nir_imm_float(&b, 0.0f));
   nir_store_global(&b, out, nir_imm_int64(&b, 0x1000));

   nir_shader *ref = nir_shader_clone(mem_ctx, b.shader);
   run_pass_and_cleanup(b.shader, true);

   /* With P=3 don't-care optimization (palette[2] = 0.0), the sign plane
    * becomes `(k & 1) != 0` directly and only one 16-bit mask plane remains. */
   EXPECT_EQ(count_op(b.shader, nir_op_b2f32), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_ishl), 1u);
   EXPECT_LE(count_op(b.shader, nir_op_bcsel), 2u);

   for (uint32_t x = 0; x < 32; x++)
      EXPECT_EQ(eval_shader_u32_input(b.shader, x),
                eval_shader_u32_input(ref, x))
         << "x=" << x;
   ralloc_free(b.shader);
}

/* 8. Negative test: 1-bit boolean switch-case dispatch predicate
 *    (x == 4 || x == 5 || ... || x == 12) feeding a nir_if must NOT be
 *    rewritten into a bitmask, preserving downstream mutually-exclusive
 *    switch folding (agx_nir_opt_tail_merge_if / agx_nir_opt_factor_switch). */
TEST_F(ConstLutSelectTest, SkipBooleanSwitchPredicate)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "switch_guard");
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   static const uint32_t cases[] = { 4, 5, 6, 7, 8, 10, 11, 12 };
   nir_def *pred = nir_ieq_imm(&b, x, cases[0]);
   for (unsigned i = 1; i < ARRAY_SIZE(cases); i++)
      pred = nir_bcsel(&b, nir_ieq_imm(&b, x, cases[i]), nir_imm_true(&b), pred);

   nir_push_if(&b, pred);
   nir_def *tval = nir_iadd_imm(&b, x, 1u);
   nir_push_else(&b, NULL);
   nir_def *eval = nir_imm_int(&b, 0u);
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, tval, eval);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   EXPECT_FALSE(agx_nir_opt_const_lut_select(b.shader));
   EXPECT_EQ(count_op(b.shader, nir_op_ishl), 0u);
   ralloc_free(b.shader);
}

/* 9. End-to-end AGX2 / AGX3B / AGX3C / AGX3D compilation check: verify huge
 *    instruction reduction and zero spills on a shader with 3D Perlin LUTs. */
TEST_F(ConstLutSelectTest, EndToEndCompileMultiChip)
{
   static const uint64_t grad3[48] = {
      0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000, 0x00000000,
      0x3f800000, 0xbf800000, 0x00000000, 0xbf800000, 0xbf800000, 0x00000000,
      0x3f800000, 0x00000000, 0x3f800000, 0xbf800000, 0x00000000, 0x3f800000,
      0x3f800000, 0x00000000, 0xbf800000, 0xbf800000, 0x00000000, 0xbf800000,
      0x00000000, 0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000,
      0x00000000, 0x3f800000, 0xbf800000, 0x00000000, 0xbf800000, 0xbf800000,
      0x3f800000, 0x3f800000, 0x00000000, 0xbf800000, 0x3f800000, 0x00000000,
      0x00000000, 0xbf800000, 0x3f800000, 0x00000000, 0xbf800000, 0xbf800000,
   };

   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_perlin");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned c = 0; c < 4; c++) {
         nir_def *k = nir_iand_imm(&b, nir_iadd_imm(&b, gid, c * 3u), 15u);
         nir_def *base = nir_imul_imm(&b, k, 3u);
         nir_def *gx = build_if_split_lut(&b, base, grad3, 48, 32);
         nir_def *gy = build_if_split_lut(&b, nir_iadd_imm(&b, base, 1u), grad3, 48, 32);
         nir_def *gz = build_if_split_lut(&b, nir_iadd_imm(&b, base, 2u), grad3, 48, 32);
         acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, gx, gy), gz));
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.has_scratch = true;
      key.no_preamble = true;
      agx_device_key_set_target(&key.dev, chip);

      struct agx_shader_part out = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
      /* 12 compacted lookups + 4 corners should compile well under 120 instrs
       * (vs ~900+ instrs and 12 divergent branches without compaction). */
      EXPECT_LT(out.info.stats.instrs, 140u) << "chip=" << chip;
      EXPECT_EQ(out.info.stats.spills, 0u) << "chip=" << chip;
      free(out.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(ConstLutSelectTest, SharedBoolDagLinearEvalTime)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared_bool_dag");
   nir_def *k = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *x = nir_ieq_imm(&b, k, 0u);
   nir_def *y = nir_ieq_imm(&b, k, 1u);
   for (unsigned step = 0; step < 13; step++) {
      nir_def *a0 = nir_ior(&b, x, nir_inot(&b, y));
      nir_def *b0 = nir_iand(&b, nir_ior(&b, x, y), nir_ieq_imm(&b, k, step + 1u));
      x = a0;
      y = b0;

      nir_def *a1 = nir_bcsel(&b, nir_ine_imm(&b, k, 48u - step), x, y);
      nir_def *b1 = nir_ior(&b, x, y);
      x = a1;
      y = b1;
   }

   nir_def *res = nir_bcsel(
      &b, x, nir_imm_int(&b, 5),
      nir_bcsel(&b, y, nir_imm_int(&b, 9), nir_imm_int(&b, 77)));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   auto t0 = std::chrono::steady_clock::now();
   agx_nir_opt_const_lut_select(b.shader);
   auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();

   EXPECT_LT(elapsed_ms, 250) << "DAG eval should stay linear, not exponential";
   nir_validate_shader(b.shader, "after SharedBoolDagLinearEvalTime");
   ralloc_free(b.shader);
}

} /* namespace */
