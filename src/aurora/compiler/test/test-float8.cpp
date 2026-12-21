/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "util/float8.h"
#include "util/half_float.h"
#include "util/u_math.h"
}

namespace {

static uint32_t
eval_fp8_unop(nir_op op, uint32_t input, unsigned src_bits, unsigned dst_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_eval");
   nir_def *src = nir_imm_intN_t(&b, input, src_bits);
   nir_def *res = nir_build_alu1(&b, op, src);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out,
      dst_bits == 8 ? glsl_uint8_t_type() : glsl_uint_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8");
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint32_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = dst_bits == 8 ? cv[0].u8 : cv[0].u32;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f16_nan(uint16_t bits)
{
   return (bits & 0x7fffu) > 0x7c00u;
}

/* With ftz16 the shader requests DenormFlushToZero(16), and the FP16 flush
 * the compiler runs after agx_nir_lower_float8 is applied too. */
static uint16_t
eval_fp8_to_f16(nir_op fp8_op, nir_op f16_op, uint8_t input,
                bool ftz16 = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_to_f16_eval");
   if (ftz16) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   }
   nir_def *src = nir_imm_intN_t(&b, input, 8);
   nir_def *f32 = nir_build_alu1(&b, fp8_op, src);
   nir_def *res = nir_build_alu1(&b, f16_op, f32);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_uint16_t_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp16");

   /* Ensure direct FP8->FP16 lowering fused away both f2f16 and 32-bit widening. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         EXPECT_NE(op, nir_op_f2f16);
         EXPECT_NE(op, nir_op_f2f16_rtne);
         EXPECT_NE(op, nir_op_f2f16_rtz);
         EXPECT_NE(op, nir_op_u2u32);
      }
   }

   if (ftz16)
      agx_nir_lower_fp16_ftz(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint16_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = cv[0].u16;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f32_nan(uint32_t bits)
{
   return (bits & 0x7fffffffu) > 0x7f800000u;
}

static bool
is_e4m3_nan(uint8_t bits)
{
   return (bits & 0x7fu) == 0x7fu;
}

static bool
is_e5m2_nan(uint8_t bits)
{
   return (bits & 0x7fu) > 0x7cu;
}

static const struct glsl_type *
make_cmat(unsigned size, enum glsl_base_type base, enum glsl_cmat_use use)
{
   struct glsl_cmat_description desc = {};
   desc.rows = size;
   desc.cols = size;
   desc.element_type = base;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;
   return glsl_cmat_type(&desc);
}

} /* namespace */

TEST(AGXFloat8, E4M3ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e4m3fn2f, i, 8, 32);
      uint32_t exp = fui(_mesa_e4m3fn_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e5m22f, i, 8, 32);
      uint32_t exp = fui(_mesa_e5m2_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

/* Every E4M3FN value, its subnormals included, converts exactly whether the
 * shader preserves FP16 denorms or flushes them. */
TEST(AGXFloat8, E4M3ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (bool ftz16 : {false, true}) {
      for (nir_op f16_op : ops) {
         for (unsigned i = 0; i < 256; ++i) {
            uint16_t got = eval_fp8_to_f16(nir_op_e4m3fn2f, f16_op, i, ftz16);
            uint16_t exp = _mesa_float_to_half(_mesa_e4m3fn_to_float(i));
            if (is_f16_nan(exp))
               EXPECT_TRUE(is_f16_nan(got))
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
            else
               EXPECT_EQ(got, exp)
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
         }
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (bool ftz16 : {false, true}) {
      for (nir_op f16_op : ops) {
         for (unsigned i = 0; i < 256; ++i) {
            uint16_t got = eval_fp8_to_f16(nir_op_e5m22f, f16_op, i, ftz16);
            uint16_t exp = _mesa_float_to_half(_mesa_e5m2_to_float(i));
            if (ftz16 && (exp & 0x7c00u) == 0)
               exp &= 0x8000u;
            if (is_f16_nan(exp))
               EXPECT_TRUE(is_f16_nan(got))
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
            else
               EXPECT_EQ(got, exp)
                  << "ftz16=" << ftz16 << " op=" << f16_op << " i=" << i;
         }
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE4M3RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e4m3fn_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(fbits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x3a800000, 0x3a800001, 0xba800000, 0xba800001,
      0x3b3fffff, 0x3b400000, 0x3ba00000, 0x3ba00001,
      0x3c700000, 0xbc700000, 0x4017ffff, 0x40180000,
      0x40080000, 0x40080001, 0x43e00000, 0xc3e00000,
      0x43e80000, 0x43e80001, 0xc3e80000, 0xc3e80001,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(bits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e4m3fn_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e4m3fn_sat(uif(bits));
      if (is_e4m3_nan(exp_sat))
         EXPECT_TRUE(is_e4m3_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

/* e4m3fn2f(op(x)) through agx_nir_lower_float8; *fused is whether the FP8
 * encoding of x is gone from the lowered shader. With rtz32 the shader
 * requests RoundingModeRTZ(32), and the f32 RTZ lowering the compiler runs
 * after agx_nir_lower_float8 is applied too. With inf_fixup, x goes through
 * isinf(x) ? NaN : x first, as vkd3d-proton emits it, and nir_opt_algebraic
 * runs before the lowering; the fix-up must be gone too. */
static uint32_t
eval_e4m3fn_round_trip(nir_op op, uint32_t input, bool *fused,
                       bool rtz32 = false, bool inf_fixup = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_round_trip_eval");
   if (rtz32) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   }
   nir_variable *in = nir_local_variable_create(b.impl, glsl_uint_type(), "in");
   nir_store_var(&b, in, nir_imm_int(&b, input), 1);
   nir_def *x = nir_load_var(&b, in);
   if (inf_fixup) {
      nir_def *inf = nir_feq_imm(&b, nir_fabs(&b, x), INFINITY);
      x = nir_bcsel(&b, inf, nir_imm_int(&b, 0x7fc00000), x);
   }
   nir_def *res = nir_e4m3fn2f(&b, nir_build_alu1(&b, op, x));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_uint_type(), "out");
   nir_store_var(&b, out, res, 1);

   if (inf_fixup)
      nir_opt_algebraic(b.shader);
   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8");
   nir_opt_dce(b.shader);
   *fused = true;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             (nir_instr_as_alu(instr)->def.bit_size == 8 ||
              nir_instr_as_alu(instr)->op == nir_op_feq))
            *fused = false;
      }
   }
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_copy_prop(b.shader);
   if (rtz32)
      agx_nir_lower_fp32_rtz(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint32_t folded = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv =
            nir_src_as_const_value(nir_instr_as_intrinsic(instr)->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv)
            folded = cv[0].u32;
      }
   }
   ralloc_free(b.shader);
   return folded;
}

/* A value converted to E4M3FN only to be read back as f32 (a quantized
 * activation that the next layer multiplies) is rounded without the FP8
 * encoding, to the same bits as the two conversions. Under
 * RoundingModeRTZ(32) the conversions still round to nearest even. */
TEST(AGXFloat8, E4M3RoundTripFused)
{
   glsl_type_singleton_init_or_ref();
   std::vector<uint32_t> inputs = {
      0x00000000, 0x00000001, 0x007fffff, 0x00800000, 0x3a7fffff,
      0x3a800000, 0x3a800001, 0x3b3fffff, 0x3b400000, 0x3b400001,
      0x3ba00000, 0x3ba00001, 0x3c6fffff, 0x3c700000, 0x3c7fffff,
      0x3c800000, 0x3c87ffff, 0x3c880000, 0x3c980000, 0x3fffffff,
      0x40080000, 0x40180000, 0x43dfffff, 0x43e00000, 0x43e7ffff,
      0x43e80000, 0x43e80001, 0x43f00000, 0x47000000, 0x7f7fffff,
      0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff,
   };
   /* Every rounding region from below half the smallest subnormal to past
    * the largest normal: each mantissa step of the FP8 grid, its halfway
    * point and both neighbours of it. */
   for (uint32_t e = 114; e <= 136; ++e) {
      for (uint32_t m = 0; m < 16; ++m) {
         uint32_t base = (e << 23) | (m << 19);
         for (int32_t d : {-1, 0, 1})
            inputs.push_back(base + d);
         for (int32_t d : {-1, 0, 1})
            inputs.push_back(base + 0x40000 + d);
      }
   }
   const nir_op ops[] = {nir_op_f2e4m3fn, nir_op_f2e4m3fn_sat,
                         nir_op_f2e4m3fn_satfn};
   for (uint32_t mag : inputs) {
      for (uint32_t sign : {0u, 0x80000000u}) {
         uint32_t bits = mag | sign;
         float f = uif(bits);
         for (nir_op op : ops) {
            for (bool rtz32 : {false, true}) {
               uint8_t fp8 = op == nir_op_f2e4m3fn       ? _mesa_float_to_e4m3fn(f)
                             : op == nir_op_f2e4m3fn_sat ? _mesa_float_to_e4m3fn_sat(f)
                             : std::isinf(f)             ? 0x7f | (sign >> 24)
                                                         : _mesa_float_to_e4m3fn_sat(f);
               uint32_t exp = fui(_mesa_e4m3fn_to_float(fp8));
               bool fused;
               uint32_t got = eval_e4m3fn_round_trip(op, bits, &fused, rtz32);
               EXPECT_EQ(fused, !rtz32)
                  << nir_op_infos[op].name << std::hex << " " << bits;
               if (is_f32_nan(exp))
                  EXPECT_TRUE(is_f32_nan(got)) << nir_op_infos[op].name
                                               << " rtz32=" << rtz32 << std::hex
                                               << " " << bits;
               else
                  EXPECT_EQ(got, exp) << nir_op_infos[op].name << " rtz32=" << rtz32
                                      << std::hex << " " << bits;
            }
         }

         /* f2e4m3fn_sat behind the infinity fix-up rounds as _satfn. */
         uint8_t fp8 = std::isinf(f) ? 0x7f : _mesa_float_to_e4m3fn_sat(f);
         uint32_t exp = fui(_mesa_e4m3fn_to_float(fp8));
         bool fused;
         uint32_t got =
            eval_e4m3fn_round_trip(nir_op_f2e4m3fn_sat, bits, &fused, false,
                                   true);
         EXPECT_TRUE(fused) << "inf fix-up " << std::hex << bits;
         if (is_f32_nan(exp))
            EXPECT_TRUE(is_f32_nan(got)) << "inf fix-up " << std::hex << bits;
         else
            EXPECT_EQ(got, exp) << "inf fix-up " << std::hex << bits;
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE5M2RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e5m2_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(fbits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x37000000, 0x37000001, 0xb7000000, 0xb7000001,
      0x37bfffff, 0x37c00000, 0x38200000, 0x38200001,
      0x38600000, 0xb8600000, 0x402fffff, 0x40300000,
      0x40100000, 0x40100001, 0x47600000, 0xc7600000,
      0x476fffff, 0x47700000, 0xc76fffff, 0xc7700000,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(bits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e5m2_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e5m2_sat(uif(bits));
      if (is_e5m2_nan(exp_sat))
         EXPECT_TRUE(is_e5m2_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, CmatLoweringValidates)
{
   glsl_type_singleton_init_or_ref();
   const struct {
      unsigned size;
      enum glsl_base_type a, b, c;
   } cases[] = {
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_test");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *va = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.a, GLSL_CMAT_USE_A), "a");
      nir_variable *vb = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.b, GLSL_CMAT_USE_B), "b");
      nir_variable *vc = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "c");
      nir_variable *vd = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "d");
      nir_deref_instr *da = nir_build_deref_var(&b, va);
      nir_deref_instr *db = nir_build_deref_var(&b, vb);
      nir_deref_instr *dc = nir_build_deref_var(&b, vc);
      nir_deref_instr *dd = nir_build_deref_var(&b, vd);

      nir_cmat_construct(&b, &da->def, nir_imm_intN_t(&b, 0x38, 8));
      nir_cmat_construct(&b, &db->def, nir_imm_intN_t(&b, 0x38, 8));
      nir_cmat_construct(&b, &dc->def,
                         tc.c == GLSL_TYPE_FLOAT ? nir_imm_float(&b, 0.0f)
                                                 : nir_imm_intN_t(&b, 0, 8));
      nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
      nir_cmat_convert(&b, &da->def, &dd->def, .saturate = true);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, false, false, true, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat fp8");
      /* Match agx_compile_shader_nir_internal: scalarize vector ALU before
       * agx_nir_lower_float8 (leaving vecN wrappers around e4m3fn2f/e5m22f). */
      nir_lower_alu_to_scalar(b.shader, NULL, NULL);
      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp8 cmat");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            EXPECT_NE(op, nir_op_f2f16);
            EXPECT_NE(op, nir_op_f2f16_rtne);
            EXPECT_NE(op, nir_op_f2f16_rtz);
            if (tc.c == GLSL_TYPE_FLOAT) {
               EXPECT_NE(op, nir_op_u2f32);
            }
         }
      }
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}
