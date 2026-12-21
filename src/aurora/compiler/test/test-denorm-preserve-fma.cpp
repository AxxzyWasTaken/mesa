/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <cfenv>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "aurora/layout/layout.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

static float
as_float(uint32_t x)
{
   float f;
   memcpy(&f, &x, sizeof(f));
   return f;
}

static uint32_t
as_bits(float f)
{
   uint32_t x;
   memcpy(&x, &f, sizeof(x));
   return x;
}

/* Lower one constant fp32 ffma for DenormPreserve and fold it. The native ffma
 * folds to the host's fused result, so the exact path is what is checked
 * wherever an operand, the product or the result is tiny. */
static uint32_t
fold_fma(uint32_t x, uint32_t y, uint32_t z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm preserve fma");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
      FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32;
   nir_def *r = nir_ffma(&b, nir_imm_int(&b, x), nir_imm_int(&b, y),
                         nir_imm_int(&b, z));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, r, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   EXPECT_TRUE(agx_nir_lower_denorm_preserve(b.shader));

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "denorm preserve fma");

   uint32_t result = 0;
   EXPECT_TRUE(nir_src_is_const(store->src[0]));
   if (nir_src_is_const(store->src[0]))
      result = nir_src_as_uint(store->src[0]);
   ralloc_free(b.shader);
   return result;
}

static void
check(uint32_t x, uint32_t y, uint32_t z)
{
   const uint32_t expected =
      as_bits(std::fma(as_float(x), as_float(y), as_float(z)));
   const uint32_t got = fold_fma(x, y, z);
   if (std::isnan(as_float(expected)))
      EXPECT_TRUE(std::isnan(as_float(got)))
         << std::hex << x << " " << y << " " << z << " -> " << got;
   else
      EXPECT_EQ(got, expected) << std::hex << x << " " << y << " " << z;
}

TEST(DenormPreserveFMA, SpecialValues)
{
   static const uint32_t values[] = {
      0x00000000, /* 0 */
      0x00000001, /* smallest denormal */
      0x000ffe00, /* denormal */
      0x007fffff, /* largest denormal */
      0x00800000, /* smallest normal */
      0x00800001, /* smallest normal + 1 ulp */
      0x0c000000, /* 2^-103: products below 2^-126 */
      0x34000000, /* 2^-23 */
      0x3f7fffff, /* 1 - 1 ulp */
      0x3f800000, /* 1 */
      0x3f800001, /* 1 + 1 ulp */
      0x7f7fffff, /* largest normal */
      0x7f800000, /* infinity */
   };
   for (uint32_t x : values) {
      for (uint32_t y : values) {
         for (uint32_t z : values) {
            /* The sign of y only reaches the product through x's. */
            for (uint32_t signs = 0; signs < 4; signs++) {
               check(x ^ (signs & 1 ? 0x80000000u : 0), y,
                     z ^ (signs & 2 ? 0x80000000u : 0));
            }
         }
      }
   }
}

/* x * y - round(x * y) is the rounding error of the product, which only a
 * single rounding returns; separate multiply and add rounding returns zero.
 * These keep the native fma, so they check that ffma is not split. */
TEST(DenormPreserveFMA, StaysFused)
{
   static const float pairs[][2] = {
      {0x1.000002p0f, 0x1.000002p0f},
      {1.25f, 0x1.000004p0f},
      {3.0f, 0x1.555556p-2f},
   };
   for (const auto &p : pairs) {
      const float product = p[0] * p[1];
      check(as_bits(p[0]), as_bits(p[1]), as_bits(-product));
   }
   /* Correctly rounded with one rounding, but not with two. */
   check(as_bits(1.25f), as_bits(0x1.000004p0f), as_bits(0x1.000002p-126f));
}

/* A denormal operand takes the exact path. Each result differs from a
 * separately rounded product plus z. */
TEST(DenormPreserveFMA, ExactPathStaysFused)
{
   static const uint32_t cases[][3] = {
      {0x0075fbdeu, 0x4357ae2cu, 0x8446cd98u},
      {0x00704277u, 0x46e9c561u, 0x87cd061bu},
      {0x001c82cau, 0x4c357993u, 0x8c21b01bu},
      {0x000a022bu, 0x4e8fffbau, 0x8db426acu},
      {0x001364d9u, 0x48dbdf8bu, 0x888541a8u},
   };
   for (const auto &c : cases) {
      /* volatile: no contraction into an fma */
      volatile float product = as_float(c[0]) * as_float(c[1]);
      const float split = product + as_float(c[2]);
      EXPECT_NE(as_bits(split), as_bits(std::fma(as_float(c[0]), as_float(c[1]),
                                                 as_float(c[2]))));
      check(c[0], c[1], c[2]);
   }
}

/* Lower one constant fp32 fadd, fmul or ffma for DenormPreserve(32) and
 * RoundingModeRTZ(32) and fold it. The native operation folds to the host's
 * result rounded toward zero, as agx_nir_lower_fp32_rtz() makes it later, so
 * the exact path is what is checked wherever an operand, the product or the
 * result is tiny. */
static uint32_t
fold_rtz(nir_op op, uint32_t x, uint32_t y, uint32_t z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm preserve rtz");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *r = op == nir_op_ffma
                   ? nir_ffma(&b, nir_imm_int(&b, x), nir_imm_int(&b, y),
                              nir_imm_int(&b, z))
                   : nir_build_alu2(&b, op, nir_imm_int(&b, x),
                                    nir_imm_int(&b, y));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, r, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   EXPECT_TRUE(agx_nir_lower_denorm_preserve(b.shader));

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "denorm preserve rtz");

   uint32_t result = 0;
   EXPECT_TRUE(nir_src_is_const(store->src[0]));
   if (nir_src_is_const(store->src[0]))
      result = nir_src_as_uint(store->src[0]);
   ralloc_free(b.shader);
   return result;
}

static uint32_t
host_rtz(nir_op op, uint32_t x, uint32_t y, uint32_t z)
{
   const int saved = std::fegetround();
   std::fesetround(FE_TOWARDZERO);
   asm volatile("" ::: "memory");
   volatile float a = as_float(x), c = as_float(y), d = as_float(z);
   volatile float r = op == nir_op_ffma   ? std::fma(a, c, d)
                      : op == nir_op_fmul ? a * c
                                          : a + c;
   const uint32_t out = as_bits(r);
   asm volatile("" ::: "memory");
   std::fesetround(saved);
   return out;
}

static bool
is_denorm_bits(uint32_t x)
{
   return (x & 0x7f800000u) == 0 && (x & 0x007fffffu) != 0;
}

static void
check_rtz(nir_op op, uint32_t x, uint32_t y, uint32_t z)
{
   const uint32_t expected = host_rtz(op, x, y, z);
   const uint32_t got = fold_rtz(op, x, y, z);
   if (std::isnan(as_float(expected)))
      EXPECT_TRUE(std::isnan(as_float(got)))
         << nir_op_infos[op].name << std::hex << " " << x << " " << y << " "
         << z << " -> " << got;
   else
      EXPECT_EQ(got, expected)
         << nir_op_infos[op].name << std::hex << " " << x << " " << y << " "
         << z;
}

/* dEQP-VK.spirv_assembly.instruction.compute.opfma.fp32.*.rtz.denorm_preserve
 * failed fma(FLT_MAX, FLT_MAX, denormal) with infinity: the exact path rounded
 * to nearest even, and agx_nir_lower_fp32_rtz() only lowers the native path. */
TEST(DenormPreserveFMA, RoundTowardZero)
{
   static const uint32_t values[] = {
      0x00000000, /* 0 */
      0x00000001, /* smallest denormal */
      0x000ffe00, /* denormal */
      0x007fffff, /* largest denormal */
      0x00800000, /* smallest normal */
      0x00800001, /* smallest normal + 1 ulp */
      0x0c000000, /* 2^-103: products below 2^-126 */
      0x34000000, /* 2^-23 */
      0x3f7fffff, /* 1 - 1 ulp */
      0x3f800000, /* 1 */
      0x3f800001, /* 1 + 1 ulp */
      0x3f800002, /* 1 + 2 ulp */
      0x3fa00000, /* 1.25 */
      0x5f800000, /* 2^64 */
      0x7f7fffff, /* largest normal */
      0x7f800000, /* infinity */
   };
   for (uint32_t x : values) {
      for (uint32_t y : values) {
         for (uint32_t signs = 0; signs < 4; signs++) {
            const uint32_t sx = x ^ (signs & 1 ? 0x80000000u : 0);
            const uint32_t sy = y ^ (signs & 2 ? 0x80000000u : 0);
            check_rtz(nir_op_fmul, sx, sy, 0);
            /* The native fadd folds through double precision, which is not
             * exact far apart, so only check the inputs that take the exact
             * path: a denormal operand or a tiny result. */
            const uint32_t rte = as_bits(as_float(sx) + as_float(sy));
            if (is_denorm_bits(sx) || is_denorm_bits(sy) ||
                ((rte & 0x7f800000u) == 0 && ((sx | sy) & 0x7fffffffu)))
               check_rtz(nir_op_fadd, sx, sy, 0);
         }
         for (uint32_t z : values) {
            /* A zero product plus a zero keeps the native ffma, whose
             * folding (_mesa_float_fma_rtz()) returns z for a zero product,
             * -0 for +0 plus -0. */
            if ((x == 0 || y == 0) && z == 0)
               continue;
            /* The sign of y only reaches the product through x's. */
            for (uint32_t signs = 0; signs < 4; signs++) {
               check_rtz(nir_op_ffma, x ^ (signs & 1 ? 0x80000000u : 0), y,
                         z ^ (signs & 2 ? 0x80000000u : 0));
            }
         }
      }
   }

   /* The failing CTS inputs, and a far-apart opposite-sign sum. */
   check_rtz(nir_op_ffma, 0x7f7fffff, 0x7f7fffff, 0x007ffffe);
   check_rtz(nir_op_ffma, 0x7f7fffff, 0x7f7fffff, 0x807ffffe);
   check_rtz(nir_op_fadd, 0x3f800000, 0x80000001, 0);
   check_rtz(nir_op_fadd, 0xbf800000, 0x00000001, 0);
}

static uint32_t
fold_alu_denorm(nir_op op, uint32_t x, uint32_t y)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm preserve minmax");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
      FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32;
   nir_def *r;
   if (op == nir_op_fsat)
      r = nir_fsat(&b, nir_imm_int(&b, x));
   else
      r = nir_build_alu2(&b, op, nir_imm_int(&b, x), nir_imm_int(&b, y));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, r, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   EXPECT_TRUE(agx_nir_lower_denorm_preserve(b.shader));

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "denorm preserve minmax");

   uint32_t result = 0;
   EXPECT_TRUE(nir_src_is_const(store->src[0]));
   if (nir_src_is_const(store->src[0]))
      result = nir_src_as_uint(store->src[0]);
   ralloc_free(b.shader);
   return result;
}

static uint32_t
ref_minmax_bits(uint32_t x, uint32_t y, bool is_max)
{
   const bool nan_x = (x & 0x7fffffffu) > 0x7f800000u;
   const bool nan_y = (y & 0x7fffffffu) > 0x7f800000u;
   if (nan_x)
      return y;
   if (nan_y)
      return x;
   const uint32_t kx = (x & 0x80000000u) ? ~x : (x ^ 0x80000000u);
   const uint32_t ky = (y & 0x80000000u) ? ~y : (y ^ 0x80000000u);
   return (is_max ? (kx >= ky) : (kx <= ky)) ? x : y;
}

TEST(DenormPreserveMinMax, DirectMinMaxClampAndSat)
{
   static const uint32_t vals[] = {
      0x00000000u, /* +0 */
      0x80000000u, /* -0 */
      0x00000001u, /* +min denorm */
      0x80000001u, /* -min denorm */
      0x000ffe00u, /* +mid denorm */
      0x800ffe00u, /* -mid denorm */
      0x007fffffu, /* +max denorm */
      0x807fffffu, /* -max denorm */
      0x00800000u, /* +min normal */
      0x80800000u, /* -min normal */
      0x3f800000u, /* +1.0 */
      0xbf800000u, /* -1.0 */
      0x7f800000u, /* +inf */
      0xff800000u, /* -inf */
      0x7fc00000u, /* qNaN */
   };
   for (uint32_t x : vals) {
      for (uint32_t y : vals) {
         const bool has_denorm =
            ((x & 0x7f800000u) == 0 && (x & 0x007fffffu) != 0) ||
            ((y & 0x7f800000u) == 0 && (y & 0x007fffffu) != 0);
         if (!has_denorm)
            continue;
         for (nir_op op : {nir_op_fmin, nir_op_fmax, nir_op_fmin_agx, nir_op_fmax_agx}) {
            const bool is_max = op == nir_op_fmax || op == nir_op_fmax_agx;
            const uint32_t got = fold_alu_denorm(op, x, y);
            const uint32_t exp = ref_minmax_bits(x, y, is_max);
            EXPECT_EQ(got, exp) << std::hex << x << " " << y << " op=" << op;
         }
      }
      if ((x & 0x7f800000u) == 0 && (x & 0x007fffffu) != 0) {
         const uint32_t got = fold_alu_denorm(nir_op_fsat, x, 0);
         const uint32_t exp = (x & 0x80000000u) ? 0x00000000u : x;
         EXPECT_EQ(got, exp) << std::hex << x;
      }
   }

   /* Verify clamp(denorm, lo, hi) via fmin(fmax(x, lo), hi) preserves denormals. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm preserve clamp");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
   nir_def *x = nir_imm_int(&b, 0x00000007u);
   nir_def *lo = nir_imm_int(&b, 0x00000003u);
   nir_def *hi = nir_imm_int(&b, 0x00000010u);
   nir_def *clamped = nir_fmin(&b, nir_fmax(&b, x, lo), hi);
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, clamped, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   EXPECT_TRUE(agx_nir_lower_denorm_preserve(b.shader));
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
   } while (progress);
   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   EXPECT_EQ(nir_src_as_uint(store->src[0]), 0x00000007u);
   ralloc_free(b.shader);
}

TEST(DenormPreserveLowering, CapabilityStagesAndEncodings)
{
   EXPECT_FALSE(agx_chip_has_fp32_denorm_preserve(AGX_CHIP_G15P));
   EXPECT_FALSE(agx_chip_has_fp32_denorm_preserve(AGX_CHIP_UNKNOWN));

   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      bool m5;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G13X, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G14G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G14X, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G15G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C, true},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, true},
      {AGX_CHIP_G17C, AGX_ISA_ENCODING_AGX3C, true},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3D, false},
   };
   for (const auto &t : targets) {
      EXPECT_TRUE(agx_chip_has_fp32_denorm_preserve(t.chip));
   }

   /* Compile runtime denormal-input and denormal-result operations (fmin,
    * fmax, fclamp, fsat, fadd, fmul) across VS, FS, and CS on both AGX3B
    * (G15G, G16G, G17P) and AGX3C (G17S). */
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      bool m5;
   } compile_targets[] = {
      {AGX_CHIP_G15G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, true},
   };
   const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_FRAGMENT,
      MESA_SHADER_COMPUTE,
   };
   for (const auto &t : compile_targets) {
      for (mesa_shader_stage stage : stages) {
         SCOPED_TRACE(::testing::Message()
                      << agx_chip_name(t.chip) << ":" << mesa_shader_stage_name(stage));
         nir_builder b = nir_builder_init_simple_shader(
            stage, &agx_nir_options, "denorm preserve stage");
         b.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
            FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32;
         nir_def *a = agx_test_load_preamble(&b, 1, 32, 4);
         nir_def *bv = agx_test_load_preamble(&b, 1, 32, 6);
         nir_def *cv = agx_test_load_preamble(&b, 1, 32, 8);
         nir_def *mn = nir_fmin(&b, a, bv);
         nir_def *mx = nir_fmax(&b, mn, cv);
         nir_def *sat = nir_fsat(&b, mx);
         nir_def *prod = nir_fmul(&b, sat, nir_imm_float(&b, 0x1p-120f));
         nir_def *res = nir_fadd(&b, prod, a);
         if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_VERTEX) {
            if (stage == MESA_SHADER_COMPUTE) {
               b.shader->info.workgroup_size[0] = 1;
               b.shader->info.workgroup_size[1] = 1;
               b.shader->info.workgroup_size[2] = 1;
            }
            nir_def *addr = agx_test_load_preamble(&b, 1, 64, 10);
            nir_store_global(&b, res, addr, .write_mask = 1, .align_mul = 4);
         } else {
            agx_test_store_local_pixel_agx(
               &b, nir_vec4(&b, res, res, res, res), nir_imm_intN_t(&b, 0xff, 16),
               nir_undef(&b, 2, 16), 0, 0xf,
               (enum pipe_format)AIL_ISA_FORMAT_I32);
            b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
         }
         if (t.m5)
            agx_preprocess_nir_m5(b.shader);
         else
            agx_preprocess_nir_native(b.shader, t.chip);
         agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.enc;
         key.no_preamble = true;
         key.reserved_preamble = 16;
         if (stage == MESA_SHADER_FRAGMENT)
            key.fs.nr_samples = 1;
         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_GT(part.info.main_size, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* On AGX2, agx_nir_lower_denorm_preserve() can split a fragment block after
 * color export_agx intrinsics (e.g. Borealis's dynamic depth-bias fadd emitted
 * after color outputs). AGX_OPCODE_EXPORT is a zero-byte pseudo-op whose live
 * range ends at the instruction itself, so every export_agx must be sunk to
 * one contiguous trailing group in the reconverged exit block before RA. */
TEST(DenormPreserveFMA, Agx2FragmentExportsSurviveControlFlow)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2 denorm preserve exports");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
      FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32;
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *col = agx_test_load_preamble(&b, 1, 32, 4 + 2 * c);
      nir_export_agx(&b, col, .base = (int)(8 + 2 * c));
   }
   nir_def *z = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *bias = agx_test_load_preamble(&b, 1, 32, 14);
   nir_def *biased = nir_fadd(&b, z, bias);
   nir_export_agx(&b, biased, .base = 4);
   b.shader->info.outputs_written =
      BITFIELD64_BIT(FRAG_RESULT_DATA0) | BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = 1;
   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *exit_block = nir_impl_last_block(impl);
   unsigned export_count = 0;
   bool seen_export = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         bool is_export = instr->type == nir_instr_type_intrinsic &&
            nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_export_agx;
         if (is_export) {
            EXPECT_EQ(block, exit_block)
               << "export_agx left outside reconverged exit block";
            seen_export = true;
            export_count++;
         } else {
            EXPECT_FALSE(seen_export)
               << "non-export instruction emitted after export_agx";
         }
      }
   }
   EXPECT_EQ(export_count, 5u);

   free(part.binary);
   ralloc_free(b.shader);
}

namespace {

static uint32_t
ftz32_bits(uint32_t x)
{
   return (x & 0x7f800000u) == 0 ? (x & 0x80000000u) : x;
}

static float
ftz32_val(uint32_t x)
{
   return as_float(ftz32_bits(x));
}

static uint32_t
ftz32_res(float f)
{
   return ftz32_bits(as_bits(f));
}

struct Ftz32Eval {
   std::unordered_map<const nir_def *, uint64_t> vals;
   uint32_t input_bits = 0;
   uint32_t output_bits = 0;
   bool has_output = false;

   uint64_t read_src(const nir_src &src) const
   {
      auto it = vals.find(src.ssa);
      if (it == vals.end()) {
         ADD_FAILURE() << "missing SSA value in FTZ32 evaluator";
         return 0;
      }
      return it->second;
   }

   void eval_block(nir_block *block, const nir_block *prev_block)
   {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            vals[&lc->def] = lc->def.bit_size == 64 ? lc->value[0].u64
                           : lc->def.bit_size == 32 ? lc->value[0].u32
                           : lc->def.bit_size == 1  ? (uint64_t)lc->value[0].b
                                                    : lc->value[0].u16;
            break;
         }
         case nir_instr_type_phi: {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            bool matched = false;
            nir_foreach_phi_src(psrc, phi) {
               if (psrc->pred == prev_block) {
                  vals[&phi->def] = read_src(psrc->src);
                  matched = true;
                  break;
               }
            }
            EXPECT_TRUE(matched) << "unmatched phi predecessor";
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               vals[&intr->def] = input_bits;
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               output_bits = (uint32_t)read_src(intr->src[0]);
               has_output = true;
            } else {
               ADD_FAILURE() << "unexpected intrinsic " << intr->intrinsic;
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const unsigned bs = alu->def.bit_size;
            uint64_t s[3] = {0, 0, 0};
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
               s[i] = read_src(alu->src[i].src);
            uint32_t a = (uint32_t)s[0];
            uint32_t b = (uint32_t)s[1];
            uint32_t c = (uint32_t)s[2];
            uint64_t out = 0;
            switch (alu->op) {
            case nir_op_mov:
               out = s[0];
               break;
            case nir_op_iadd:
               out = bs == 64 ? (s[0] + s[1]) : (uint32_t)(a + b);
               break;
            case nir_op_isub:
               out = bs == 64 ? (s[0] - s[1]) : (uint32_t)(a - b);
               break;
            case nir_op_ineg:
               out = bs == 64 ? (0ull - s[0]) : (uint32_t)(0u - a);
               break;
            case nir_op_imul:
               out = bs == 64 ? (s[0] * s[1]) : (uint32_t)(a * b);
               break;
            case nir_op_iand:
               out = bs == 64 ? (s[0] & s[1])
                   : bs == 1  ? ((s[0] & 1u) & (s[1] & 1u))
                              : (a & b);
               break;
            case nir_op_ior:
               out = bs == 64 ? (s[0] | s[1])
                   : bs == 1  ? ((s[0] & 1u) | (s[1] & 1u))
                              : (a | b);
               break;
            case nir_op_ixor:
               out = bs == 64 ? (s[0] ^ s[1])
                   : bs == 1  ? ((s[0] & 1u) ^ (s[1] & 1u))
                              : (a ^ b);
               break;
            case nir_op_inot:
               out = bs == 1 ? ((~s[0]) & 1u)
                   : bs == 64 ? ~s[0]
                              : (uint32_t)(~a);
               break;
            case nir_op_ishl:
               out = bs == 64 ? (s[0] << (b & 63u))
                              : (uint32_t)(a << (b & 31u));
               break;
            case nir_op_ushr:
               out = bs == 64 ? (s[0] >> (b & 63u)) : (a >> (b & 31u));
               break;
            case nir_op_ieq:
               out = nir_src_bit_size(alu->src[0].src) == 64 ? (s[0] == s[1])
                                                             : (a == b);
               break;
            case nir_op_ine:
               out = nir_src_bit_size(alu->src[0].src) == 64 ? (s[0] != s[1])
                                                             : (a != b);
               break;
            case nir_op_ilt:
               out = (int32_t)a < (int32_t)b;
               break;
            case nir_op_ige:
               out = (int32_t)a >= (int32_t)b;
               break;
            case nir_op_ult:
               out = nir_src_bit_size(alu->src[0].src) == 64 ? (s[0] < s[1])
                                                             : (a < b);
               break;
            case nir_op_uge:
               out = nir_src_bit_size(alu->src[0].src) == 64 ? (s[0] >= s[1])
                                                             : (a >= b);
               break;
            case nir_op_umin:
               out = a < b ? a : b;
               break;
            case nir_op_umax:
               out = a > b ? a : b;
               break;
            case nir_op_bcsel:
               out = (s[0] & 1u) ? s[1] : s[2];
               break;
            case nir_op_b2i32:
            case nir_op_b2i64:
               out = (s[0] & 1u) ? 1u : 0u;
               break;
            case nir_op_u2u32:
               out = (uint32_t)s[0];
               break;
            case nir_op_u2u64:
               out = (uint64_t)a;
               break;
            case nir_op_u2f32:
               out = ftz32_res((float)a);
               break;
            case nir_op_ufind_msb:
               out = a ? (uint32_t)(31 - __builtin_clz(a)) : 0xffffffffu;
               break;
            case nir_op_unpack_64_2x32_split_x:
               out = (uint32_t)s[0];
               break;
            case nir_op_unpack_64_2x32_split_y:
               out = (uint32_t)(s[0] >> 32);
               break;
            case nir_op_ffloor:
               out = ftz32_res(std::floor(ftz32_val(a)));
               break;
            case nir_op_fceil:
               out = ftz32_res(std::ceil(ftz32_val(a)));
               break;
            case nir_op_fsqrt: {
               float fa = ftz32_val(a);
               out = ftz32_res(std::sqrt(fa));
               break;
            }
            case nir_op_frsq: {
               float fa = ftz32_val(a);
               out = ftz32_res(1.0f / std::sqrt(fa));
               break;
            }
            case nir_op_frcp: {
               float fa = ftz32_val(a);
               out = ftz32_res(1.0f / fa);
               break;
            }
            case nir_op_flog2: {
               float fa = ftz32_val(a);
               out = ftz32_res(std::log2(fa));
               break;
            }
            case nir_op_fexp2: {
               float fa = ftz32_val(a);
               out = ftz32_res(std::exp2(fa));
               break;
            }
            case nir_op_fadd:
               out = ftz32_res(ftz32_val(a) + ftz32_val(b));
               break;
            case nir_op_fmul:
               out = ftz32_res(ftz32_val(a) * ftz32_val(b));
               break;
            case nir_op_ffma:
               out = ftz32_res(std::fma(ftz32_val(a), ftz32_val(b),
                                        ftz32_val(c)));
               break;
            case nir_op_flt:
               out = ftz32_val(a) < ftz32_val(b);
               break;
            case nir_op_fge:
               out = ftz32_val(a) >= ftz32_val(b);
               break;
            case nir_op_feq:
               out = ftz32_val(a) == ftz32_val(b);
               break;
            case nir_op_fneu:
               out = ftz32_val(a) != ftz32_val(b);
               break;
            default:
               ADD_FAILURE() << "unexpected alu op "
                             << nir_op_infos[alu->op].name;
               break;
            }
            vals[&alu->def] = out;
            break;
         }
         default:
            ADD_FAILURE() << "unexpected nir_instr_type " << instr->type;
            break;
         }
      }
   }

   const nir_block *eval_cf_list(struct exec_list *cf_list,
                                 const nir_block *prev)
   {
      foreach_list_typed(nir_cf_node, node, node, cf_list) {
         if (node->type == nir_cf_node_block) {
            nir_block *blk = nir_cf_node_as_block(node);
            eval_block(blk, prev);
            prev = blk;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool cond = (read_src(nif->condition) & 1u) != 0;
            prev = eval_cf_list(cond ? &nif->then_list : &nif->else_list, prev);
         } else {
            ADD_FAILURE() << "unexpected cf node type " << node->type;
         }
      }
      return prev;
   }
};

static uint32_t
eval_denorm_preserve_unop_ftz32(nir_op op, uint32_t input_bits, bool rtz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "denorm preserve math");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
      (rtz ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32
           : FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32);
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *r = nir_build_alu1(&b, op, x);
   agx_test_store_output(&b, r, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_denorm_preserve(b.shader))
      << nir_op_infos[op].name;
   nir_validate_shader(b.shader, "denorm preserve math");

   Ftz32Eval ev;
   ev.input_bits = input_bits;
   ev.eval_cf_list(&nir_shader_get_entrypoint(b.shader)->body, nullptr);
   EXPECT_TRUE(ev.has_output);
   ralloc_free(b.shader);
   return ev.output_bits;
}

static uint32_t
ulp_dist(uint32_t a, uint32_t b)
{
   int32_t oa = (a & 0x80000000u) ? -(int32_t)(a & 0x7fffffffu) : (int32_t)a;
   int32_t ob = (b & 0x80000000u) ? -(int32_t)(b & 0x7fffffffu) : (int32_t)b;
   int64_t diff = (int64_t)oa - (int64_t)ob;
   return (uint32_t)(diff < 0 ? -diff : diff);
}

/* Exact IEEE-754 binary64 -> binary32 rounding in pure integer arithmetic
 * (RTE or RTZ). Avoids std::fesetround(), which is not honored under Mesa's
 * default -fno-rounding-math and lets GCC/Clang with LTO hoist narrowing
 * conversions across fesetround(). */
static uint32_t
round_double_to_fp32(double d, bool rtz)
{
   uint64_t bits;
   memcpy(&bits, &d, sizeof(bits));
   const uint32_t sign = (uint32_t)(bits >> 32) & 0x80000000u;
   const int exp64 = (int)((bits >> 52) & 0x7ffu);
   const uint64_t frac64 = bits & 0x000fffffffffffffull;

   if (exp64 == 0x7ff)
      return frac64 ? 0x7fc00000u : (sign | 0x7f800000u);
   if (exp64 == 0)
      return sign;

   const uint64_t sig64 = (1ull << 52) | frac64;
   const int e = exp64 - 1023;

   if (e > 127)
      return sign | (rtz ? 0x7f7fffffu : 0x7f800000u);

   if (e >= -126) {
      uint32_t q = (uint32_t)(sig64 >> 29);
      const uint64_t rem = sig64 & ((1ull << 29) - 1);
      const uint64_t half = 1ull << 28;
      if (!rtz && (rem > half || (rem == half && (q & 1u))))
         q++;
      return sign | (((uint32_t)(e + 126) << 23) + q);
   }

   const int shift = -97 - e; /* 30 for e=-127 .. 53 for e=-150 */
   if (shift > 53)
      return sign;

   uint32_t q = (uint32_t)(sig64 >> shift);
   const uint64_t rem = sig64 & ((1ull << shift) - 1);
   const uint64_t half = 1ull << (shift - 1);
   if (!rtz && (rem > half || (rem == half && (q & 1u))))
      q++;
   return sign | q;
}

} /* namespace */

/* Pre-G18G AGX FP32 ALUs flush denormal operands and results to zero. Verify
 * that ffloor, fceil, fsqrt, frsq, frcp, flog2, and fexp2 lower to sequences
 * that preserve FP32 denormal inputs and results under FTZ32 execution. */
TEST(DenormPreserveMath, UnaryAndExp2UnderFtz32Hardware)
{
   static const uint32_t common_vals[] = {
      0x00000000u, /* +0 */
      0x80000000u, /* -0 */
      0x00000001u, /* +2^-149 (min denorm) */
      0x80000001u, /* -2^-149 */
      0x00000002u, /* +2^-148 */
      0x80000002u, /* -2^-148 */
      0x00000200u, /* +2^-140 */
      0x80000200u, /* -2^-140 */
      0x000ffe00u, /* +mid denorm */
      0x800ffe00u, /* -mid denorm */
      0x00400000u, /* +2^-127 */
      0x80400000u, /* -2^-127 */
      0x007fffffu, /* +max denorm */
      0x807fffffu, /* -max denorm */
      0x00800000u, /* +min normal */
      0x80800000u, /* -min normal */
      0x3fc00000u, /* +1.5 */
      0xbfc00000u, /* -1.5 */
      0x7f800000u, /* +inf */
      0xff800000u, /* -inf */
      0x7fc00000u, /* qNaN */
   };

   for (uint32_t x : common_vals) {
      float fx = as_float(x);

      /* ffloor: -denorm must be -1.0, +denorm must be +0.0. */
      uint32_t got_floor = eval_denorm_preserve_unop_ftz32(nir_op_ffloor, x, false);
      uint32_t exp_floor = as_bits(std::floor(fx));
      if (std::isnan(fx))
         EXPECT_TRUE(std::isnan(as_float(got_floor))) << std::hex << x;
      else
         EXPECT_EQ(got_floor, exp_floor) << "ffloor " << std::hex << x;

      /* fceil: +denorm must be +1.0, -denorm must be -0.0. */
      uint32_t got_ceil = eval_denorm_preserve_unop_ftz32(nir_op_fceil, x, false);
      uint32_t exp_ceil = as_bits(std::ceil(fx));
      if (std::isnan(fx))
         EXPECT_TRUE(std::isnan(as_float(got_ceil))) << std::hex << x;
      else
         EXPECT_EQ(got_ceil, exp_ceil) << "fceil " << std::hex << x;

      /* fsqrt: +denorm returns normal sqrt, -denorm returns NaN. */
      uint32_t got_sqrt = eval_denorm_preserve_unop_ftz32(nir_op_fsqrt, x, false);
      float exp_sqrt_f = std::sqrt(fx);
      if (std::isnan(exp_sqrt_f))
         EXPECT_TRUE(std::isnan(as_float(got_sqrt))) << "fsqrt " << std::hex << x;
      else
         EXPECT_EQ(got_sqrt, as_bits(exp_sqrt_f)) << "fsqrt " << std::hex << x;

      /* frsq: +denorm returns normal rsqrt, -denorm returns NaN. */
      uint32_t got_rsq = eval_denorm_preserve_unop_ftz32(nir_op_frsq, x, false);
      double exp_rsq_d = 1.0 / std::sqrt((double)fx);
      if (std::isnan(exp_rsq_d)) {
         EXPECT_TRUE(std::isnan(as_float(got_rsq))) << "frsq " << std::hex << x;
      } else {
         uint32_t exp_rsq = as_bits((float)exp_rsq_d);
         EXPECT_LE(ulp_dist(got_rsq, exp_rsq), 1u)
            << "frsq " << std::hex << x << " got=" << got_rsq
            << " exp=" << exp_rsq;
      }

      /* flog2: +denorm returns finite [-149, -126), -denorm returns NaN. */
      uint32_t got_log2 = eval_denorm_preserve_unop_ftz32(nir_op_flog2, x, false);
      double exp_log2_d = std::log2((double)fx);
      if (std::isnan(exp_log2_d)) {
         EXPECT_TRUE(std::isnan(as_float(got_log2))) << "flog2 " << std::hex << x;
      } else {
         uint32_t exp_log2 = as_bits((float)exp_log2_d);
         EXPECT_LE(ulp_dist(got_log2, exp_log2), 1u)
            << "flog2 " << std::hex << x << " got=" << got_log2
            << " exp=" << exp_log2;
      }
   }

   /* frcp: denormal inputs (finite for |x| > 2^-128, overflow at |x| <= 2^-128)
    * AND large normal inputs (|x| > 2^126) whose reciprocals are denormal. */
   static const uint32_t rcp_vals[] = {
      0x00000000u, 0x80000000u,
      0x00000001u, 0x80000001u,
      0x001fffffu, 0x801fffffu,
      0x00200000u, 0x80200000u, /* +-2^-128: exact overflow boundary */
      0x00200001u, 0x80200001u, /* smallest finite reciprocal */
      0x00400000u, 0x80400000u, /* +-2^-127 -> +-2^127 */
      0x007fffffu, 0x807fffffu, /* +-max denorm */
      0x00800000u, 0x80800000u, /* +-2^-126 */
      0x3f800000u, 0xbf800000u, /* +-1.0 */
      0x7e800000u, 0xfe800000u, /* +-2^126 -> +-2^-126 */
      0x7e800001u, 0xfe800001u, /* -> +-max denorm */
      0x7f000000u, 0xff000000u, /* +-2^127 -> +-2^-127 (denorm!) */
      0x7f7fffffu, 0xff7fffffu, /* +-FLT_MAX -> +-2^-128 (denorm!) */
      0x7f800000u, 0xff800000u, /* +-inf */
      0x7fc00000u,              /* qNaN */
   };
   for (bool rtz : {false, true}) {
      for (uint32_t x : rcp_vals) {
         uint32_t got = eval_denorm_preserve_unop_ftz32(nir_op_frcp, x, rtz);
         uint32_t exp = round_double_to_fp32(1.0 / (double)as_float(x), rtz);
         if (std::isnan(as_float(exp))) {
            EXPECT_TRUE(std::isnan(as_float(got)))
               << "frcp rtz=" << rtz << " " << std::hex << x;
         } else {
            EXPECT_EQ(std::isinf(as_float(got)), std::isinf(as_float(exp)))
               << "frcp rtz=" << rtz << " " << std::hex << x
               << " got=" << got << " exp=" << exp;
            EXPECT_EQ(got & 0x80000000u, exp & 0x80000000u)
               << "frcp sign rtz=" << rtz << " " << std::hex << x;
            EXPECT_LE(ulp_dist(got, exp), 1u)
               << "frcp rtz=" << rtz << " " << std::hex << x
               << " got=" << got << " exp=" << exp;
         }
      }
   }

   /* fexp2: denormal output range (-150, -126) in both RTE and RTZ. */
   static const uint32_t exp2_vals[] = {
      0xff800000u,               /* -inf */
      as_bits(-200.0f),
      as_bits(-150.0f),          /* 2^-150 -> 0 in RTE and RTZ */
      as_bits(-149.5f),          /* 2^-149.5 -> 0x00000001 RTE, 0 RTZ */
      as_bits(-149.0f),          /* 2^-149 -> 0x00000001 */
      as_bits(-140.0f),          /* 2^-140 -> 0x00000200 */
      as_bits(-127.0f),          /* 2^-127 -> 0x00400000 */
      as_bits(-126.5f),          /* denorm */
      as_bits(-126.0f),          /* min normal 0x00800000 */
      0x00000001u, 0x80000001u,  /* +-min denorm -> 1.0 */
      0x00000000u, 0x80000000u,  /* +-0 -> 1.0 */
      as_bits(1.0f),
      0x7f800000u,               /* +inf */
      0x7fc00000u,               /* qNaN */
   };
   for (bool rtz : {false, true}) {
      for (uint32_t x : exp2_vals) {
         uint32_t got = eval_denorm_preserve_unop_ftz32(nir_op_fexp2, x, rtz);
         uint32_t exp =
            round_double_to_fp32(std::exp2((double)as_float(x)), rtz);
         if (std::isnan(as_float(exp))) {
            EXPECT_TRUE(std::isnan(as_float(got)))
               << "fexp2 rtz=" << rtz << " " << std::hex << x;
         } else {
            EXPECT_EQ(got, exp)
               << "fexp2 rtz=" << rtz << " " << std::hex << x
               << " got=" << got << " exp=" << exp;
         }
      }
   }
}

/* Compile all lowered math opcodes through the full AGX backend across AGX2,
 * AGX3B (G17P), and AGX3C (M5). */
TEST(DenormPreserveMath, FullCompileAgx2Agx3bAgx3c)
{
   const struct {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
      bool m5;
   } targets[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, true},
   };
   for (const auto &t : targets) {
      SCOPED_TRACE(agx_chip_name(t.chip));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "denorm preserve math compile");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP32 |
         FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP32;
      b.shader->info.workgroup_size[0] = 1;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *x = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *acc = nir_fadd(&b, nir_ffloor(&b, x), nir_fceil(&b, x));
      acc = nir_fadd(&b, acc, nir_fsqrt(&b, x));
      acc = nir_fadd(&b, acc, nir_frsq(&b, x));
      acc = nir_fadd(&b, acc, nir_frcp(&b, x));
      acc = nir_fadd(&b, acc, nir_flog2(&b, x));
      acc = nir_fadd(&b, acc, nir_fexp2(&b, x));
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 8);
      nir_store_global(&b, acc, addr, .write_mask = 1, .align_mul = 4);

      if (t.m5)
         agx_preprocess_nir_m5(b.shader);
      else
         agx_preprocess_nir_native(b.shader, t.chip);

      agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.enc;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}
