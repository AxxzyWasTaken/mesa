/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <set>
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* Expected truth tables from the four Boolean input combinations, independent
 * of util_lut2_invert_source used by the optimizer. Columns complement neither,
 * source zero, source one, or both sources. */
static const unsigned tables[3][4] = {
   {0x8, 0x4, 0x2, 0x1},
   {0xe, 0xd, 0xb, 0x7},
   {0x6, 0x9, 0x9, 0x6},
};

TEST(AGX3IntegerFusion, FuseWordUniformSourceComplements)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (unsigned op = 0; op < 3; ++op) {
      for (unsigned mask = 1; mask < 4; ++mask) {
         agx_builder *actual = agx_test_builder(mem);
         agx_builder *expected = agx_test_builder(mem);
         actual->shader->key = expected->shader->key = &key;
         const agx_index x = agx_register(0, AGX_SIZE_32);
         const agx_index y = agx_uniform(12, AGX_SIZE_32);
         agx_index out = agx_temp(actual->shader, AGX_SIZE_32);
         agx_index wanted = agx_temp(expected->shader, AGX_SIZE_32);
         agx_index a = (mask & 1) ? agx_not(actual, x) : x;
         agx_index b = (mask & 2) ? agx_not(actual, y) : y;
         agx_bitop_to(actual, out, a, b, tables[op][0]);
         agx_unit_test(actual, out);
         agx_bitop_to(expected, wanted, x, y, tables[op][mask]);
         agx_unit_test(expected, wanted);
         agx_optimizer_backward(actual->shader);
         agx_optimizer_forward(actual->shader);
         agx_dce(actual->shader, true);
         ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
      }
   }
   ralloc_free(mem);
}

TEST(AGX3IntegerFusion, PreserveRegisterSourceComplements)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned op = 0; op < 3; ++op) {
         for (unsigned mask = 1; mask < 4; ++mask) {
            agx_builder *actual = agx_test_builder(mem);
            agx_builder *expected = agx_test_builder(mem);
            for (agx_builder *builder : {actual, expected}) {
               builder->shader->key = &key;
               agx_index x = agx_register(0, size);
               agx_index y = agx_register(2, size);
               if (mask & 1)
                  x = agx_not(builder, x);
               if (mask & 2)
                  y = agx_not(builder, y);
               agx_unit_test(builder, agx_bitop(builder, x, y, tables[op][0]));
            }
            agx_optimizer_backward(actual->shader);
            agx_optimizer_forward(actual->shader);
            agx_dce(actual->shader, true);
            ASSERT_SHADER_EQUAL(actual->shader, expected->shader);
         }
      }
   }
   ralloc_free(mem);
}

TEST(AGX3IntegerFusion, HighContiguousBitmaskToUbfeAndUshr)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bitmask to ubfe");

   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *dst = agx_test_load_preamble(&b, 1, 64, 0);

   /* Multi-use shifted mask zero-test -> ubfe(x, 13, 1) */
   nir_def *m_hi = nir_iand_imm(&b, x, 0x2000u);
   nir_def *c0 = nir_ieq_imm(&b, m_hi, 0u);
   nir_def *c1 = nir_ine_imm(&b, m_hi, 0u);

   /* Top-bit contiguous mask zero-test -> ushr(x, 16) */
   nir_def *m_top = nir_iand_imm(&b, x, 0xffff0000u);
   nir_def *c2 = nir_ine_imm(&b, m_top, 0u);

   /* Low contiguous mask > 255 with single-use constant -> ubfe(x, 0, 12) */
   nir_def *m_lo = nir_iand_imm(&b, x, 0xfffu);

   /* Shared low mask across multiple ANDs stays as iand to avoid IC pipe
    * contention and ILP live-range stretching. */
   nir_def *shared_mask = nir_imm_int(&b, 0xffffffu);
   nir_def *keep_shared0 = nir_iand(&b, x, shared_mask);
   nir_def *keep_shared1 = nir_iand(&b, nir_iadd_imm(&b, x, 1), shared_mask);

   /* Negative cases: non-zero-test shifted mask, non-contiguous mask, <= 255 */
   nir_def *keep_val = nir_iand_imm(&b, x, 0x2000u);
   nir_def *keep_noncontig = nir_ine_imm(&b, nir_iand_imm(&b, x, 0x2100u), 0u);
   nir_def *keep_small = nir_ine_imm(&b, nir_iand_imm(&b, x, 0xffu), 0u);

   nir_def *res = nir_iadd(
      &b, nir_iadd(&b, m_lo, nir_iadd(&b, keep_shared0, keep_shared1)),
      nir_iadd(&b, keep_val,
               nir_b2i32(&b, nir_ior(&b, nir_ior(&b, c0, c1),
                                     nir_ior(&b, c2,
                                             nir_ior(&b, keep_noncontig,
                                                     keep_small))))));
   nir_store_global(&b, res, dst);

   ASSERT_TRUE(agx_nir_opt_bitmask_to_ubfe(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after bitmask to ubfe");

   unsigned ubfe_13_1 = 0, ubfe_0_12 = 0, ushr_16 = 0, iands = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ubfe) {
            unsigned off = (unsigned)nir_src_as_uint(alu->src[1].src);
            unsigned w = (unsigned)nir_src_as_uint(alu->src[2].src);
            if (off == 13 && w == 1)
               ubfe_13_1++;
            else if (off == 0 && w == 12)
               ubfe_0_12++;
         } else if (alu->op == nir_op_ushr &&
                    nir_src_as_uint(alu->src[1].src) == 16) {
            ushr_16++;
         } else if (alu->op == nir_op_iand) {
            iands++;
         }
      }
   }

   EXPECT_EQ(ubfe_13_1, 1u);
   EXPECT_EQ(ubfe_0_12, 1u);
   EXPECT_EQ(ushr_16, 1u);
   EXPECT_EQ(iands, 5u);

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, DistributeSharedBaseShiftInLateAlgebraic)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared shift base");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *base = nir_channel(&b, gid, 0);
   nir_def *off0 = nir_channel(&b, gid, 1);
   nir_def *off1 = nir_channel(&b, gid, 2);
   nir_def *off2 = nir_channel(&b, lid, 0);
   nir_def *dst = agx_test_load_preamble(&b, 1, 64, 0);

   /* Positive: 3 shifted adds sharing `base` distribute into one shared
    * (base << 2) plus three iaddshl taps after CSE. */
   nir_def *t0 = nir_ishl_imm(&b, nir_iadd(&b, base, off0), 2);
   nir_def *t1 = nir_ishl_imm(&b, nir_iadd(&b, base, off1), 2);
   nir_def *t2 = nir_ishl_imm(&b, nir_iadd(&b, off2, base), 2);

   /* Negative: unshared pair (u + v) << 2 stays as iadd + shift. */
   nir_def *u = nir_channel(&b, lid, 1);
   nir_def *v = nir_channel(&b, lid, 2);
   nir_def *unshared = nir_ishl_imm(&b, nir_iadd(&b, u, v), 2);

   nir_def *res = nir_ixor(&b, nir_ixor(&b, t0, t1), nir_ixor(&b, t2, unshared));
   nir_store_global(&b, res, dst);

   bool progress = false;
   while (agx_nir_fuse_algebraic_late(b.shader))
      progress = true;
   ASSERT_TRUE(progress);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after shared shift base");

   unsigned iadd_cnt = 0;
   unsigned ishl_cnt = 0;
   unsigned pure_shl_cnt = 0;
   unsigned fused_addshl_cnt = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_iadd) {
            iadd_cnt++;
         } else if (alu->op == nir_op_ishl) {
            ishl_cnt++;
         } else if (alu->op == nir_op_imadshl_agx &&
                    nir_src_is_const(alu->src[1].src) &&
                    nir_alu_src_as_uint(alu->src[1]) == 1 &&
                    nir_src_is_const(alu->src[3].src) &&
                    nir_alu_src_as_uint(alu->src[3]) == 2) {
            if (nir_src_is_const(alu->src[0].src) &&
                nir_alu_src_as_uint(alu->src[0]) == 0)
               pure_shl_cnt++;
            else
               fused_addshl_cnt++;
         }
      }
   }

   /* Only the unshared (u + v) iadd survives; 3 shared taps become
    * imadshl_agx(base<<2, 1, off_i, 2) sharing 1 pure shift (plus 1 for
    * unshared). */
   EXPECT_EQ(iadd_cnt, 1u);
   EXPECT_EQ(ishl_cnt, 0u);
   EXPECT_EQ(pure_shl_cnt, 2u);
   EXPECT_EQ(fused_addshl_cnt, 3u);

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

static void
compile_compute_for_chip(nir_shader *nir, enum agx_chip chip,
                         struct agx_shader_part *out)
{
   nir->info.workgroup_size[0] = 32;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 32;

   if (key.dev.encoding == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5(nir);
   else
      agx_preprocess_nir(nir);

   *out = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, out)) << "chip=" << chip;
   ASSERT_NE(out->binary, nullptr) << "chip=" << chip;
}

TEST(AGX3IntegerFusion, SharedImadshlStrideAndMultiUseShiftBaseOnAGX3)
{
   glsl_type_singleton_init_or_ref();

   /* 4 taps `(base + y_i * stride) << 2` with a vector-component uniform
    * stride (matching load_preamble). On AGX3, keeping `(base << 2)` and
    * `(stride << 2)` shared emits 1 imad per tap instead of splitting shifted
    * imadshl_agx back into 2 instructions per tap. */
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G16G,
                              AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared_stride_shift");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *params = agx_test_load_preamble(&b, 2, 32, 4);
      nir_def *stride = nir_channel(&b, params, 0);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_channel(&b, gid, 0);
      nir_def *y0 = nir_channel(&b, gid, 1);
      nir_def *y1 = nir_iadd_imm(&b, y0, 1);
      nir_def *y2 = nir_iadd_imm(&b, y0, 2);
      nir_def *y3 = nir_iadd_imm(&b, y0, 3);

      nir_def *o0 = nir_ishl_imm(&b, nir_iadd(&b, base, nir_imul(&b, y0, stride)), 2);
      nir_def *o1 = nir_ishl_imm(&b, nir_iadd(&b, base, nir_imul(&b, y1, stride)), 2);
      nir_def *o2 = nir_ishl_imm(&b, nir_iadd(&b, base, nir_imul(&b, y2, stride)), 2);
      nir_def *o3 = nir_ishl_imm(&b, nir_iadd(&b, base, nir_imul(&b, y3, stride)), 2);

      nir_def *v0 = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, o0)));
      nir_def *v1 = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, o1)));
      nir_def *v2 = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, o2)));
      nir_def *v3 = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, o3)));
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, v2, v3));
      nir_store_global(&b, sum, addr);

      struct agx_shader_part part;
      compile_compute_for_chip(b.shader, chip, &part);
      if (chip == AGX_CHIP_G18G)
         EXPECT_LE(part.info.stats.instrs, 26u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, FuseNegImulSubsAndSharedIshl5)
{
   glsl_type_singleton_init_or_ref();

   /* Multiple `base - x * #k` and shared `base +/- (x << 5)` taps on AGX3C
    * negate `x` once and fuse every tap into a single imad, eliminating the
    * standalone shift-by-5 and imad+isub pairs. */
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse_neg_imul_subs");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *params = agx_test_load_preamble(&b, 2, 32, 4);
      nir_def *stride = nir_channel(&b, params, 0);
      nir_def *base = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      nir_def *sh5 = nir_ishl_imm(&b, stride, 5);
      nir_def *t0 = nir_isub(&b, base, nir_imul_imm(&b, stride, 12));
      nir_def *t1 = nir_isub(&b, base, nir_imul_imm(&b, stride, 20));
      nir_def *t2 = nir_isub(&b, base, nir_imul_imm(&b, stride, 28));
      nir_def *t3 = nir_isub(&b, base, sh5);
      nir_def *t4 = nir_iadd(&b, base, sh5);

      nir_def *res = nir_ixor(&b, nir_ixor(&b, nir_ixor(&b, t0, t1),
                                           nir_ixor(&b, t2, t3)),
                              t4);
      nir_store_global(&b, res, addr);

      struct agx_shader_part part;
      compile_compute_for_chip(b.shader, chip, &part);
      /* 1 preload/get_sr + 1 neg + 5 imads + 4 xors + 1 store + stop.
       * Without fusion this needs 18+ instructions (bfi + 3 imad+isub pairs). */
      EXPECT_LE(part.info.stats.instrs, 14u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, G18GNativeImmediateAndShiftedIsub32)
{
   glsl_type_singleton_init_or_ref();

   auto build = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g18g_native_isub32");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *uval = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);

      /* #0 - u32, #31 - r32, r32 - (r32 << 2), r32 - (u32 << 3) */
      nir_def *a = nir_ineg(&b, uval);
      nir_def *c = nir_isub(&b, nir_imm_int(&b, 31), x);
      nir_def *d = nir_isub(&b, x, nir_ishl_imm(&b, y, 2));
      nir_def *e = nir_isub(&b, y, nir_ishl_imm(&b, uval, 3));
      nir_def *res = nir_ixor(&b, nir_ixor(&b, a, c), nir_ixor(&b, d, e));
      nir_store_global(&b, res, addr);
      return b.shader;
   };

   struct agx_shader_part g16g, g17s, g18g;
   nir_shader *s_g16g = build();
   nir_shader *s_g17s = build();
   nir_shader *s_g18g = build();

   compile_compute_for_chip(s_g16g, AGX_CHIP_G16G, &g16g);
   compile_compute_for_chip(s_g17s, AGX_CHIP_G17S, &g17s);
   compile_compute_for_chip(s_g18g, AGX_CHIP_G18G, &g18g);

   /* G18G encodes #0 - u32, #31 - r32, and shifted 32-bit isub32 directly
    * without materializing #0/#31 or splitting shifts into bfi. */
   EXPECT_LT(g18g.info.stats.instrs, g17s.info.stats.instrs);
   EXPECT_EQ(g18g.info.stats.native_ldimm, 0u);

   free(g16g.binary);
   free(g17s.binary);
   free(g18g.binary);
   ralloc_free(s_g16g);
   ralloc_free(s_g17s);
   ralloc_free(s_g18g);
   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, ElideRedundantU8MaskInBytePackAndU2u8)
{
   glsl_type_singleton_init_or_ref();

   auto build_store = [](bool clamped) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         clamped ? "u8_pack_clamped" : "u8_pack_unclamped");

      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *vals = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
      nir_def *bytes[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *ch = nir_channel(&b, vals, i);
         /* Both paths run 1 ALU op per lane (umin vs iadd), isolating only the
          * 2 redundant `and #0xff` masks elided when the low lanes fit in u8. */
         nir_def *v = clamped ? nir_umin(&b, ch, nir_imm_int(&b, 255))
                              : nir_iadd_imm(&b, ch, 1);
         bytes[i] = nir_u2u8(&b, v);
      }
      nir_def *packed = nir_vec(&b, bytes, 4);
      nir_store_global(&b, packed, nir_iadd_imm(&b, addr, 16), .align_mul = 4);
      return b.shader;
   };

   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_shader *s_clamped = build_store(true);
      nir_shader *s_unclamped = build_store(false);
      struct agx_shader_part p_clamped, p_unclamped;

      compile_compute_for_chip(s_clamped, chip, &p_clamped);
      compile_compute_for_chip(s_unclamped, chip, &p_unclamped);

      /* Eliding the 2 low-lane `and #0xff` masks saves 2 instructions. */
      EXPECT_EQ(p_clamped.info.stats.instrs + 2u, p_unclamped.info.stats.instrs);

      free(p_clamped.binary);
      free(p_unclamped.binary);
      ralloc_free(s_clamped);
      ralloc_free(s_unclamped);
   }

   /* Also verify direct nir_op_u2u8 elides `and #0xff` on ushr(x, 24) and
    * preserves it on shifted 32-bit inputs that still carry upper bits. */
   auto build_u2u8 = [](bool shift24) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         shift24 ? "u2u8_shr24" : "u2u8_shr12");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *shifted = nir_ushr_imm(&b, x, shift24 ? 24 : 12);
      nir_def *res = nir_u2u16(&b, nir_u2u8(&b, shifted));
      nir_store_global(&b, res, nir_iadd_imm(&b, addr, 16), .align_mul = 2);
      return b.shader;
   };

   nir_shader *s_shr24 = build_u2u8(true);
   nir_shader *s_shr16 = build_u2u8(false);
   struct agx_shader_part p_shr24, p_shr16;
   compile_compute_for_chip(s_shr24, AGX_CHIP_G18G, &p_shr24);
   compile_compute_for_chip(s_shr16, AGX_CHIP_G18G, &p_shr16);
   EXPECT_LT(p_shr24.info.stats.instrs, p_shr16.info.stats.instrs);

   free(p_shr24.binary);
   free(p_shr16.binary);
   ralloc_free(s_shr24);
   ralloc_free(s_shr16);
   glsl_type_singleton_decref();
}

/* Exercise the late pass directly: preceding algebraic passes can otherwise
 * hide dependent taps or scalarize vector operands before this regression. */
TEST(AGX3IntegerFusion, NegatedSubTapsUseLiveDominatingSources)
{
   for (unsigned mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dependent sub taps");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *x = agx_test_load_preamble(&b, mode == 2 ? 2 : 1, 32, 6);
      auto submul = [&](nir_def *lhs, nir_def *rhs, unsigned k) {
         return nir_isub(&b, lhs, nir_imul_imm(&b, rhs, k));
      };
      /* Build scalar ALU directly with a raw vector component source. */
      auto vec_alu = [&](nir_op op, unsigned k) {
         nir_def *imm = nir_imm_int(&b, k);
         nir_alu_instr *alu = nir_alu_instr_create(b.shader, op);
         nir_def_init(&alu->instr, &alu->def, 1, 32);
         alu->src[0].src = nir_src_for_ssa(x);
         alu->src[0].swizzle[0] = 1;
         alu->src[1].src = nir_src_for_ssa(imm);
         nir_builder_instr_insert(&b, &alu->instr);
         return &alu->def;
      };
      nir_def *out;
      switch (mode) {
      case 0: { /* a prior tap is the base of a later tap */
         nir_def *a = submul(base, x, 12);
         out = submul(a, x, 20);
         break;
      }
      case 1: { /* a prior tap is the x of a second group */
         nir_def *a = submul(base, x, 12);
         nir_def *c = submul(base, x, 20);
         nir_store_global(&b, c, addr, .align_mul = 4);
         out = submul(submul(base, a, 9), a, 7);
         break;
      }
      case 2: { /* earlier sibling must not use the later channel mov */
         nir_def *sh = vec_alu(nir_op_ishl, 5);
         nir_store_global(&b, nir_iadd(&b, base, sh), addr, .align_mul = 4);
         nir_def *a = nir_isub(&b, base, sh);
         out = nir_isub(&b, a, vec_alu(nir_op_imul, 20));
         break;
      }
      case 3: { /* independent taps: positive control */
         nir_store_global(&b, submul(base, x, 12), addr, .align_mul = 4);
         out = submul(base, x, 20);
         break;
      }
      case 4: /* lone tap: no transform */
         out = submul(base, x, 12);
         break;
      default: { /* direct imsubshl sources disappear when each tap is removed */
         nir_def *a = nir_imsubshl_agx(&b, base, nir_imm_int(&b, 1), x,
                                       nir_imm_int(&b, 2));
         out = nir_imsubshl_agx(&b, a, nir_imm_int(&b, 1), x,
                                nir_imm_int(&b, 3));
         break;
      }
      }
      nir_store_global(&b, out, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      /* Direct imsubshl fusion requires a uniform shifted operand. NIR
       * definitions default to divergent until divergence is analyzed. */
      if (mode == 5) {
         nir_divergence_analysis(b.shader);
         ASSERT_FALSE(x->divergent);
      }
      EXPECT_EQ(agx_nir_fuse_neg_imul_subs(b.shader), mode != 4);
      /* Check same-block definitions even in a build with validation off. */
      std::set<nir_def *> seen;
      unsigned fused = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            switch (instr->type) {
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
                  EXPECT_EQ(seen.count(alu->src[s].src.ssa), 1u);
               seen.insert(&alu->def);
               fused += alu->op == nir_op_imadshl_agx;
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (nir_intrinsic_infos[intr->intrinsic].has_dest)
                  seen.insert(&intr->def);
               break;
            }
            case nir_instr_type_load_const:
               seen.insert(&nir_instr_as_load_const(instr)->def);
               break;
            default:
               break;
            }
         }
      }
      EXPECT_EQ(fused, mode == 4 ? 0u : mode == 1 ? 4u : mode == 2 ? 3u : 2u);
      nir_validate_shader(b.shader, "negated sub taps dominating SSA");
      ralloc_free(b.shader);
   }
}

TEST(AGX3IntegerFusion, DirectShiftPairForConstIbfe32)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "const_ibfe32");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *dyn_off = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4),
                                      .align_mul = 4);

   /* In-range middle bits: ishr(ishl(x, 22), 30), no ubitfield_extract. */
   nir_def *mid = nir_ibitfield_extract(&b, x, nir_imm_int(&b, 8),
                                        nir_imm_int(&b, 2));
   /* Top bits (off + bits == 32): single ishr(x, 30). */
   nir_def *top = nir_ibitfield_extract(&b, x, nir_imm_int(&b, 30),
                                        nir_imm_int(&b, 2));
   /* Full width (0, 32): folds directly to x. */
   nir_def *full = nir_ibitfield_extract(&b, x, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 32));
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, mid, top), full);
   nir_store_global(&b, sum, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

   ASSERT_TRUE(agx_nir_lower_algebraic_late(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   unsigned ubfe_cnt = 0, ishl_cnt = 0, ishr_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            switch (nir_instr_as_alu(instr)->op) {
            case nir_op_ubitfield_extract: ubfe_cnt++; break;
            case nir_op_ishl: ishl_cnt++; break;
            case nir_op_ishr: ishr_cnt++; break;
            default: break;
            }
         }
      }
   }
   EXPECT_EQ(ubfe_cnt, 0u);
   EXPECT_EQ(ishl_cnt, 1u);
   EXPECT_EQ(ishr_cnt, 2u);

   /* Fallback cases: dynamic offset and out-of-range offset+bits > 32 stay on
    * the ubitfield_extract lowering and compile cleanly on G18G. */
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "const_ibfe32_fallback");
   nir_def *faddr = agx_test_load_preamble(&fb, 1, 64, 0);
   nir_def *fx = nir_load_global(&fb, 1, 32, faddr, .align_mul = 4);
   nir_def *foff = nir_load_global(&fb, 1, 32, nir_iadd_imm(&fb, faddr, 4),
                                   .align_mul = 4);
   nir_def *fdyn = nir_ibitfield_extract(&fb, fx, foff, nir_imm_int(&fb, 4));
   nir_def *foor = nir_ibitfield_extract(&fb, fx, nir_imm_int(&fb, 28),
                                         nir_imm_int(&fb, 8));
   nir_store_global(&fb, nir_iadd(&fb, fdyn, foor),
                    nir_iadd_imm(&fb, faddr, 16), .align_mul = 4);
   ASSERT_TRUE(agx_nir_lower_algebraic_late(fb.shader));
   unsigned fb_ubfe = 0;
   nir_foreach_function_impl(impl, fb.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_ubitfield_extract)
               fb_ubfe++;
         }
      }
   }
   EXPECT_EQ(fb_ubfe, 2u);

   /* End-to-end compile on G18G. */
   (void)dyn_off;
   struct agx_shader_part part = {};
   compile_compute_for_chip(b.shader, AGX_CHIP_G18G, &part);
   EXPECT_EQ(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);
   ralloc_free(fb.shader);
   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, Narrow16BitByteExtractAndTruncatedOr)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_byte_lut");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *mask32 = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *hi_mask32 = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *word = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *hi_bits = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4),
                                      .align_mul = 4);
   nir_def *half = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 8),
                                   .align_mul = 2);

   nir_def *masked = nir_iand(&b, word, mask32);
   nir_def *b0 = nir_u2u16(&b, nir_u2u8(&b, masked));
   nir_def *b1 = nir_u2u16(&b, nir_u2u8(&b, nir_ushr_imm(&b, masked, 8)));
   nir_def *b2 = nir_u2u16(&b, nir_u2u8(&b, nir_ushr_imm(&b, masked, 16)));
   /* Truncated 32-bit OR with a widened 16-bit byte extract. */
   nir_def *hi_byte = nir_iand_imm(&b, nir_ushr_imm(&b, half, 8), 0xff);
   nir_def *lut_idx = nir_u2u16(&b, nir_ior(&b, nir_u2u32(&b, hi_byte),
                                            nir_iand(&b, hi_bits, hi_mask32)));

   nir_def *res = nir_iadd(&b, nir_iadd(&b, b0, b1), nir_iadd(&b, b2, lut_idx));
   nir_store_global(&b, res, nir_iadd_imm(&b, addr, 16), .align_mul = 2);

   struct agx_shader_part part = {};
   compile_compute_for_chip(b.shader, AGX_CHIP_G18G, &part);
   /* Pure 16-bit masking keeps #0xff inline instead of materializing ldimm. */
   EXPECT_EQ(part.info.stats.native_ldimm, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, NarrowG18gU8ComparesAndMinMax)
{
   glsl_type_singleton_init_or_ref();

   /* Positive case: 4 shared ilt(x, u2u32(u8)) + 4 ilt(u2u32(u8), x) feeding
    * 16-bit bcsels plus an imin/imax tree over the same 4 bytes. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_u8_cmp");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *thresh = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *u32s[4];
   nir_def *mask_hi = nir_imm_intN_t(&b, 0, 16);
   nir_def *mask_lo = nir_imm_intN_t(&b, 0, 16);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *byte = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 8 + i),
                                      .align_mul = 1);
      u32s[i] = nir_u2u32(&b, byte);
      nir_def *c_hi = nir_ilt(&b, thresh, u32s[i]);
      nir_def *c_lo = nir_ilt(&b, u32s[i], thresh);
      mask_hi = nir_ior(&b, mask_hi,
                        nir_bcsel(&b, c_hi, nir_imm_intN_t(&b, 1u << i, 16),
                                  nir_imm_intN_t(&b, 0, 16)));
      mask_lo = nir_ior(&b, mask_lo,
                        nir_bcsel(&b, c_lo, nir_imm_intN_t(&b, 1u << i, 16),
                                  nir_imm_intN_t(&b, 0, 16)));
   }
   nir_def *mn = nir_imin(&b, nir_imin(&b, u32s[0], u32s[1]),
                          nir_imin(&b, u32s[2], u32s[3]));
   nir_def *mx = nir_imax(&b, nir_imax(&b, u32s[0], u32s[1]),
                          nir_imax(&b, u32s[2], u32s[3]));
   nir_def *out = nir_iadd(&b, nir_iadd(&b, mn, mx),
                           nir_u2u32(&b, nir_ior(&b, mask_hi, mask_lo)));
   nir_store_global(&b, out, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

   ASSERT_TRUE(agx_nir_opt_narrow_u8_cmp(b.shader));
   nir_opt_dce(b.shader);

   unsigned ult16_cnt = 0, umin16_cnt = 0, umax16_cnt = 0, ilt_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_ult && alu->src[0].src.ssa->bit_size == 16)
               ult16_cnt++;
            else if (alu->op == nir_op_umin && alu->def.bit_size == 16)
               umin16_cnt++;
            else if (alu->op == nir_op_umax && alu->def.bit_size == 16)
               umax16_cnt++;
            else if (alu->op == nir_op_ilt)
               ilt_cnt++;
         }
      }
   }
   EXPECT_EQ(ult16_cnt, 8u);
   EXPECT_EQ(umin16_cnt, 3u);
   EXPECT_EQ(umax16_cnt, 3u);
   EXPECT_EQ(ilt_cnt, 0u);

   /* End-to-end compile on G18G (exercises native 16-bit ULT & UGT->ULT). */
   struct agx_shader_part part = {};
   compile_compute_for_chip(b.shader, AGX_CHIP_G18G, &part);
   EXPECT_EQ(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);

   /* Negative case: fewer than 4 compares and 32-bit bcsel must not rewrite. */
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_u8_cmp_neg");
   nir_def *naddr = agx_test_load_preamble(&nb, 1, 64, 0);
   nir_def *nthresh = nir_load_global(&nb, 1, 32, naddr, .align_mul = 4);
   nir_def *nacc = nir_imm_int(&nb, 0);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *byte = nir_load_global(&nb, 1, 8, nir_iadd_imm(&nb, naddr, 8 + i),
                                      .align_mul = 1);
      nir_def *c = nir_ilt(&nb, nthresh, nir_u2u32(&nb, byte));
      nacc = nir_iadd(&nb, nacc,
                      nir_bcsel(&nb, c, nir_imm_int(&nb, 1), nir_imm_int(&nb, 0)));
   }
   nir_store_global(&nb, nacc, nir_iadd_imm(&nb, naddr, 16), .align_mul = 4);
   EXPECT_FALSE(agx_nir_opt_narrow_u8_cmp(nb.shader));
   ralloc_free(nb.shader);

   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, NarrowG18gU8CmpHiAdjacentBcselInPlaceSwap)
{
   glsl_type_singleton_init_or_ref();

   /* Regression test for forward-iterator UAF in Pass 1 (u1 && bound_hi):
    * every bcsel immediately follows its ilt in the same block so &sel->instr
    * is the cached `next` of nir_foreach_instr_safe. Also exercises raw
    * vector-component swizzles on both bcsel arms and multi-use ilt. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_u8_cmp_hi_adjacent");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *thresh = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *t_vec = nir_load_global(&b, 4, 16, nir_iadd_imm(&b, addr, 16),
                                    .align_mul = 8);
   nir_def *f_vec = nir_load_global(&b, 4, 16, nir_iadd_imm(&b, addr, 24),
                                    .align_mul = 8);
   nir_def *u32s[5];
   for (unsigned i = 0; i < 5; ++i) {
      nir_def *byte = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 8 + i),
                                      .align_mul = 1);
      u32s[i] = nir_u2u32(&b, byte);
   }

   auto emit_swizzled_bcsel = [&](nir_def *cond, nir_def *t_src, uint8_t t_swiz,
                                  nir_def *f_src, uint8_t f_swiz) {
      nir_alu_instr *sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
      nir_def_init(&sel->instr, &sel->def, 1, 16);
      sel->src[0].src = nir_src_for_ssa(cond);
      sel->src[0].swizzle[0] = 0;
      sel->src[1].src = nir_src_for_ssa(t_src);
      sel->src[1].swizzle[0] = t_swiz;
      sel->src[2].src = nir_src_for_ssa(f_src);
      sel->src[2].swizzle[0] = f_swiz;
      nir_builder_instr_insert(&b, &sel->instr);
      return sel;
   };

   nir_alu_instr *sels[6];
   nir_def *c4 = NULL;
   for (unsigned i = 0; i < 5; ++i) {
      /* Emit bcsel immediately after ilt with zero intervening instructions. */
      nir_def *c = nir_ilt(&b, thresh, u32s[i]);
      if (i == 4)
         c4 = c;
      sels[i] = emit_swizzled_bcsel(c, t_vec, i & 3, f_vec, (i + 1) & 3);
   }
   /* Second bcsel use of c4 (non-adjacent) exercises nir_foreach_use_safe. */
   sels[5] = emit_swizzled_bcsel(c4, f_vec, 2, t_vec, 3);

   nir_def *acc = &sels[0]->def;
   for (unsigned i = 1; i < 6; ++i)
      acc = nir_ixor(&b, acc, &sels[i]->def);
   nir_store_global(&b, acc, nir_iadd_imm(&b, addr, 32), .align_mul = 2);

   ASSERT_TRUE(agx_nir_opt_narrow_u8_cmp(b.shader));
   nir_validate_shader(b.shader, "after narrow_u8_cmp adjacent hi bcsels");

   for (unsigned i = 0; i < 5; ++i) {
      ASSERT_EQ(nir_def_instr(sels[i]->src[0].src.ssa)->type,
                nir_instr_type_alu);
      nir_alu_instr *cmp = nir_def_as_alu(sels[i]->src[0].src.ssa);
      EXPECT_EQ(cmp->op, nir_op_ult);
      EXPECT_EQ(cmp->src[0].src.ssa->bit_size, 16u);
      EXPECT_EQ(sels[i]->src[0].swizzle[0], 0u);
      /* True/false arms (and their swizzles) must be swapped in place. */
      EXPECT_EQ(sels[i]->src[1].src.ssa, f_vec);
      EXPECT_EQ(sels[i]->src[1].swizzle[0], (i + 1) & 3);
      EXPECT_EQ(sels[i]->src[2].src.ssa, t_vec);
      EXPECT_EQ(sels[i]->src[2].swizzle[0], i & 3);
   }
   EXPECT_EQ(sels[5]->src[0].src.ssa, sels[4]->src[0].src.ssa);
   EXPECT_EQ(sels[5]->src[1].src.ssa, t_vec);
   EXPECT_EQ(sels[5]->src[1].swizzle[0], 3u);
   EXPECT_EQ(sels[5]->src[2].src.ssa, f_vec);
   EXPECT_EQ(sels[5]->src[2].swizzle[0], 2u);

   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after dce narrow_u8_cmp adjacent hi bcsels");

   unsigned ilt_cnt = 0, ult16_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_ilt)
               ilt_cnt++;
            else if (alu->op == nir_op_ult && alu->src[0].src.ssa->bit_size == 16)
               ult16_cnt++;
         }
      }
   }
   EXPECT_EQ(ilt_cnt, 0u);
   EXPECT_EQ(ult16_cnt, 5u);

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(AGX3IntegerFusion, NarrowG18gMinMaxTreeVectorU2u32)
{
   glsl_type_singleton_init_or_ref();

   /* Pass 2 minmax tree over scalar u2u32s reading vector u8/u16 components. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_minmax_vec_u2u32");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *v16 = nir_load_global(&b, 4, 16, addr, .align_mul = 8);
   nir_def *v8 = nir_load_global(&b, 4, 8, nir_iadd_imm(&b, addr, 8),
                                 .align_mul = 4);

   auto emit_vec_u2u32 = [&](nir_def *vec, uint8_t comp) {
      nir_alu_instr *alu = nir_alu_instr_create(b.shader, nir_op_u2u32);
      nir_def_init(&alu->instr, &alu->def, 1, 32);
      alu->src[0].src = nir_src_for_ssa(vec);
      alu->src[0].swizzle[0] = comp;
      nir_builder_instr_insert(&b, &alu->instr);
      return &alu->def;
   };

   nir_def *a0 = emit_vec_u2u32(v16, 0);
   nir_def *a1 = emit_vec_u2u32(v16, 1);
   nir_def *a2 = emit_vec_u2u32(v8, 2);
   nir_def *a3 = emit_vec_u2u32(v8, 3);

   nir_def *mn = nir_umin(&b, nir_imin(&b, a0, a1), nir_imin(&b, a2, a3));
   nir_def *mx = nir_umax(&b, nir_imax(&b, a0, a1), nir_imax(&b, a2, a3));
   nir_store_global(&b, nir_iadd(&b, mn, mx), nir_iadd_imm(&b, addr, 16),
                    .align_mul = 4);

   ASSERT_TRUE(agx_nir_opt_narrow_u8_cmp(b.shader));
   nir_validate_shader(b.shader, "after narrow minmax vec u2u32");
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after dce narrow minmax vec u2u32");

   unsigned umin16_cnt = 0, umax16_cnt = 0, minmax32_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size == 16 && alu->op == nir_op_umin)
               umin16_cnt++;
            else if (alu->def.bit_size == 16 && alu->op == nir_op_umax)
               umax16_cnt++;
            else if (alu->def.bit_size == 32 &&
                     (alu->op == nir_op_imin || alu->op == nir_op_imax ||
                      alu->op == nir_op_umin || alu->op == nir_op_umax))
               minmax32_cnt++;
         }
      }
   }
   EXPECT_EQ(umin16_cnt, 3u);
   EXPECT_EQ(umax16_cnt, 3u);
   EXPECT_EQ(minmax32_cnt, 0u);

   struct agx_shader_part part = {};
   compile_compute_for_chip(b.shader, AGX_CHIP_G18G, &part);
   EXPECT_EQ(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);

   /* Negative profitability case: both u2u32 inputs have outside uses
    * (dead_u2u32 == 0 <= root_u2u32 == 1), so Pass 2 must not rewrite. */
   nir_builder nb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow_minmax_unprofitable");
   nir_def *naddr = agx_test_load_preamble(&nb, 1, 64, 0);
   nir_def *n0 = nir_u2u32(&nb, nir_load_global(&nb, 1, 16, naddr, .align_mul = 2));
   nir_def *n1 = nir_u2u32(&nb, nir_load_global(&nb, 1, 16,
                                                nir_iadd_imm(&nb, naddr, 2),
                                                .align_mul = 2));
   nir_def *nmin = nir_imin(&nb, n0, n1);
   nir_store_global(&nb, nir_iadd(&nb, nmin, nir_iadd(&nb, n0, n1)),
                    nir_iadd_imm(&nb, naddr, 16), .align_mul = 4);
   EXPECT_FALSE(agx_nir_opt_narrow_u8_cmp(nb.shader));
   ralloc_free(nb.shader);

   glsl_type_singleton_decref();
}
