/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>

#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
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

namespace {

static uint8_t
eval_lowered_f16_to_fp8_shader(nir_shader *shader, uint16_t input)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   std::vector<nir_const_value> vals(impl->ssa_alloc);
   uint8_t result = 0;
   bool stored = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            vals[lc->def.index] = lc->value[0];
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               vals[intr->def.index] = nir_const_value_for_uint(input, 16);
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               result = vals[intr->src[1].ssa->index].u8;
               stored = true;
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info *info = &nir_op_infos[alu->op];
            nir_const_value src[NIR_ALU_MAX_INPUTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            unsigned bit_size =
               nir_alu_type_get_type_size(info->output_type) ? 0
                                                             : alu->def.bit_size;

            for (unsigned i = 0; i < info->num_inputs; ++i) {
               nir_def *def = alu->src[i].src.ssa;
               src[i] = vals[def->index];
               srcs[i] = &src[i];
               if (!bit_size &&
                   !nir_alu_type_get_type_size(info->input_types[i]))
                  bit_size = def->bit_size;
            }

            uint16_t poison = 0;
            /* AGX hardware executes float ops in RTNE + denorm-preserve once
             * agx_nir_lower_fp16_rtz/ftz have lowered shader modes. */
            nir_eval_const_opcode(alu->op, &vals[alu->def.index], &poison, 1,
                                  bit_size ? bit_size : 32, srcs, 0);
            break;
         }
         case nir_instr_type_deref:
            break;
         default:
            ADD_FAILURE() << "unexpected instr type " << instr->type;
            break;
         }
      }
   }
   EXPECT_TRUE(stored);
   return result;
}

static uint8_t
ref_f16_to_fp8(nir_op op, uint16_t h, bool ftz16)
{
   if (ftz16 && (h & 0x7c00u) == 0)
      h &= 0x8000u;
   float f = _mesa_half_to_float(h);
   switch (op) {
   case nir_op_f2e5m2:
      return _mesa_float_to_e5m2(f);
   case nir_op_f2e5m2_sat:
      return _mesa_float_to_e5m2_sat(f);
   case nir_op_f2e4m3fn:
      return _mesa_float_to_e4m3fn(f);
   case nir_op_f2e4m3fn_sat:
      return _mesa_float_to_e4m3fn_sat(f);
   case nir_op_f2e4m3fn_satfn:
      return std::isinf(f) ? (uint8_t)(0x7fu | ((h >> 8) & 0x80u))
                           : _mesa_float_to_e4m3fn_sat(f);
   default:
      UNREACHABLE("unexpected fp8 op");
   }
}

} /* namespace */

/* Every one of the 65,536 FP16 bit patterns converts bit-exactly through the
 * direct 16-bit FP16->FP8 fast path across FTZ(16) and RTZ(16) modes. */
TEST(AGXFloat8, Float16ToFP8All65536)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {
      nir_op_f2e5m2,
      nir_op_f2e5m2_sat,
      nir_op_f2e4m3fn,
      nir_op_f2e4m3fn_sat,
      nir_op_f2e4m3fn_satfn,
   };

   for (nir_op op : ops) {
      const bool is_e5m2 = (op == nir_op_f2e5m2 || op == nir_op_f2e5m2_sat);
      for (bool ftz16 : {false, true}) {
         for (bool rtz16 : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "f16_to_fp8_all65536");
            unsigned mode = 0;
            if (ftz16)
               mode |= FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
            if (rtz16)
               mode |= FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
            b.shader->info.float_controls_execution_mode = mode;

            nir_def *h = nir_load_preamble(&b, 1, 16, .base = 0);
            nir_def *f32 = nir_f2f32(&b, h);
            nir_def *res = nir_build_alu1(&b, op, f32);
            nir_variable *out = nir_variable_create(
               b.shader, nir_var_shader_out, glsl_uint8_t_type(), "out");
            nir_store_var(&b, out, res, 1);

            ASSERT_TRUE(agx_nir_lower_float8(b.shader));
            nir_validate_shader(b.shader, "after agx_nir_lower_float8 f16->fp8");

            const bool expect_fused = is_e5m2 || !rtz16;
            bool has_f2f32 = false;
            bool has_32bit_alu = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_f2f32)
                     has_f2f32 = true;
                  if (alu->def.bit_size == 32)
                     has_32bit_alu = true;
               }
            }
            EXPECT_EQ(has_f2f32, !expect_fused)
               << nir_op_infos[op].name << " ftz16=" << ftz16
               << " rtz16=" << rtz16;
            EXPECT_EQ(has_32bit_alu, !expect_fused)
               << nir_op_infos[op].name << " ftz16=" << ftz16
               << " rtz16=" << rtz16;

            if (rtz16)
               agx_nir_lower_fp16_rtz(b.shader);
            if (ftz16)
               agx_nir_lower_fp16_ftz(b.shader);
            nir_validate_shader(b.shader, "after fp16 rtz/ftz");
            nir_index_ssa_defs(b.impl);

            for (unsigned h_bits = 0; h_bits < 65536; ++h_bits) {
               uint8_t got =
                  eval_lowered_f16_to_fp8_shader(b.shader, (uint16_t)h_bits);
               uint8_t exp = ref_f16_to_fp8(op, (uint16_t)h_bits, ftz16);
               if (is_e5m2 ? is_e5m2_nan(exp) : is_e4m3_nan(exp)) {
                  ASSERT_TRUE(is_e5m2 ? is_e5m2_nan(got) : is_e4m3_nan(got))
                     << nir_op_infos[op].name << " ftz16=" << ftz16
                     << " rtz16=" << rtz16 << " h=0x" << std::hex << h_bits;
               } else {
                  ASSERT_EQ(got, exp)
                     << nir_op_infos[op].name << " ftz16=" << ftz16
                     << " rtz16=" << rtz16 << " h=0x" << std::hex << h_bits;
               }
            }

            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}

/* f2f32(f64) must not match the 16-bit FP16->FP8 fast path, and vector
 * FP16->FP8 conversions fuse cleanly across all lanes. */
TEST(AGXFloat8, Float16ToFP8GuardsAndVector)
{
   glsl_type_singleton_init_or_ref();

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_fp8_guard");
      nir_def *d = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *res = nir_f2e5m2(&b, nir_f2f32(&b, d));
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_uint8_t_type(), "out");
      nir_store_var(&b, out, res, 1);

      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after f64->fp8 guard");
      bool has_f2f32 = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_f2f32)
               has_f2f32 = true;
         }
      }
      EXPECT_TRUE(has_f2f32);
      ralloc_free(b.shader);
   }

   for (nir_op op : {nir_op_f2e4m3fn_sat, nir_op_f2e5m2_sat}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "f16vec4_to_fp8");
      nir_def *h = nir_load_preamble(&b, 4, 16, .base = 0);
      nir_def *res = nir_build_alu1(&b, op, nir_f2f32(&b, h));
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_vector_type(GLSL_TYPE_UINT8, 4), "out");
      nir_store_var(&b, out, res, 0xf);

      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after f16vec4->fp8");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            EXPECT_NE(alu->op, nir_op_f2f32);
            EXPECT_NE(alu->def.bit_size, 32u);
         }
      }
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

namespace {

static uint16_t
eval_lowered_u16_to_f16_shader(nir_shader *shader, uint16_t input)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   std::vector<nir_const_value> vals(impl->ssa_alloc);
   uint16_t result = 0;
   bool stored = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            vals[lc->def.index] = lc->value[0];
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               vals[intr->def.index] = nir_const_value_for_uint(input, 16);
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               result = vals[intr->src[1].ssa->index].u16;
               stored = true;
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info *info = &nir_op_infos[alu->op];
            nir_const_value src[NIR_ALU_MAX_INPUTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            unsigned bit_size =
               nir_alu_type_get_type_size(info->output_type) ? 0
                                                             : alu->def.bit_size;

            for (unsigned i = 0; i < info->num_inputs; ++i) {
               nir_def *def = alu->src[i].src.ssa;
               src[i] = vals[def->index];
               srcs[i] = &src[i];
               if (!bit_size &&
                   !nir_alu_type_get_type_size(info->input_types[i]))
                  bit_size = def->bit_size;
            }

            uint16_t poison = 0;
            nir_eval_const_opcode(alu->op, &vals[alu->def.index], &poison, 1,
                                  bit_size ? bit_size : 32, srcs, 0);
            break;
         }
         case nir_instr_type_deref:
            break;
         default:
            ADD_FAILURE() << "unexpected instr type " << instr->type;
            break;
         }
      }
   }
   EXPECT_TRUE(stored);
   return result;
}

static unsigned
count_agx3c_mnemonic(const agx_shader_part &part, const char *target,
                     unsigned *total_instrs = nullptr)
{
   const uint8_t *code =
      static_cast<const uint8_t *>(part.binary) + part.info.main_offset;
   unsigned count = 0, total = 0;
   for (unsigned off = 0; off < part.info.main_size;) {
      const char *name = nullptr;
      signed step = agx3c_instr_length(code + off, part.info.main_size - off,
                                       &name);
      EXPECT_GT(step, 0) << "decode failed at offset " << off;
      if (step <= 0)
         break;
      ++total;
      if (name && strcmp(name, target) == 0)
         ++count;
      off += (unsigned)step;
   }
   if (total_instrs)
      *total_instrs = total;
   return count;
}

} /* namespace */

/* Every one of the 65,536 packed 16-bit half patterns [lo | hi << 8] converts
 * bit-exactly for both bytes through the packed FP8->FP16 fast paths, without
 * leaking bits from the adjacent byte or retaining u2u8/ushr-by-8 ops. */
TEST(AGXFloat8, Packed16FP8ToFloat16All65536)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_e4m3fn2f, nir_op_e5m22f};

   for (nir_op fp8_op : ops) {
      const bool is_e5m2 = fp8_op == nir_op_e5m22f;
      for (bool hi_byte : {false, true}) {
         for (bool ftz16 : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "packed16_fp8_to_f16");
            if (ftz16) {
               b.shader->info.float_controls_execution_mode =
                  FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
            }

            nir_def *h = nir_load_preamble(&b, 1, 16, .base = 0);
            nir_def *byte = hi_byte ? nir_u2u8(&b, nir_ushr_imm(&b, h, 8))
                                    : nir_u2u8(&b, h);
            nir_def *res = nir_f2f16(&b, nir_build_alu1(&b, fp8_op, byte));
            nir_variable *out = nir_variable_create(
               b.shader, nir_var_shader_out, glsl_uint16_t_type(), "out");
            nir_store_var(&b, out, res, 1);

            ASSERT_TRUE(agx_nir_lower_float8(b.shader));
            nir_validate_shader(b.shader, "after packed16 agx_nir_lower_float8");

            const bool expect_packed = is_e5m2 || !ftz16;
            bool has_u2u8 = false;
            bool has_ushr = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_op op = nir_instr_as_alu(instr)->op;
                  EXPECT_NE(op, nir_op_f2f16);
                  EXPECT_NE(op, nir_op_u2u32);
                  if (op == nir_op_u2u8)
                     has_u2u8 = true;
                  if (op == nir_op_ushr)
                     has_ushr = true;
               }
            }
            if (expect_packed) {
               EXPECT_FALSE(has_u2u8);
               EXPECT_FALSE(has_ushr);
            }

            if (ftz16)
               agx_nir_lower_fp16_ftz(b.shader);
            nir_validate_shader(b.shader, "after packed16 fp16 ftz");
            nir_index_ssa_defs(b.impl);

            for (unsigned h_bits = 0; h_bits < 65536; ++h_bits) {
               uint16_t got =
                  eval_lowered_u16_to_f16_shader(b.shader, (uint16_t)h_bits);
               uint8_t lane = hi_byte ? (uint8_t)(h_bits >> 8)
                                      : (uint8_t)(h_bits & 0xffu);
               uint16_t exp = _mesa_float_to_half(
                  is_e5m2 ? _mesa_e5m2_to_float(lane)
                          : _mesa_e4m3fn_to_float(lane));
               if (ftz16 && (exp & 0x7c00u) == 0)
                  exp &= 0x8000u;
               if (is_f16_nan(exp)) {
                  ASSERT_TRUE(is_f16_nan(got))
                     << nir_op_infos[fp8_op].name << " hi=" << hi_byte
                     << " ftz16=" << ftz16 << " h=0x" << std::hex << h_bits;
               } else {
                  ASSERT_EQ(got, exp)
                     << nir_op_infos[fp8_op].name << " hi=" << hi_byte
                     << " ftz16=" << ftz16 << " h=0x" << std::hex << h_bits;
               }
            }

            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Packed 32-bit word FP8 extractions (unpack_32_4x8, ushr + u2u8, and
 * ubitfield_extract + u2u8) all fuse directly into 16-bit packed-half ops. */
TEST(AGXFloat8, Packed32WordFP8ToFloat16)
{
   glsl_type_singleton_init_or_ref();
   const uint32_t words[] = {
      0x00387e7fu, /* E4M3: 0.0, 1.0, 448.0, NaN */
      0x80b8feffu, /* E4M3: -0.0, -1.0, -448.0, -NaN */
      0x01040708u, /* E4M3: subnormals + min normal */
      0x3c7b7c7fu, /* E5M2: 1.0, max normal, Inf, NaN */
      0xbc818380u, /* E5M2: -1.0, neg subnormals, -0.0 */
   };

   for (nir_op fp8_op : {nir_op_e4m3fn2f, nir_op_e5m22f}) {
      const bool is_e5m2 = fp8_op == nir_op_e5m22f;
      for (unsigned form = 0; form < 3; ++form) {
         for (uint32_t w : words) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "packed32_fp8_to_f16");
            nir_def *src_w = nir_imm_int(&b, w);
            nir_def *bytes[4];
            if (form == 0) {
               nir_def *u = nir_unpack_32_4x8(&b, src_w);
               for (unsigned i = 0; i < 4; ++i)
                  bytes[i] = nir_channel(&b, u, i);
            } else if (form == 1) {
               for (unsigned i = 0; i < 4; ++i)
                  bytes[i] = nir_u2u8(
                     &b, i ? nir_ushr_imm(&b, src_w, 8 * i) : src_w);
            } else {
               for (unsigned i = 0; i < 4; ++i)
                  bytes[i] = nir_u2u8(&b, nir_ubitfield_extract_imm(&b, src_w,
                                                                    8 * i, 8));
            }
            nir_def *out_comps[4];
            for (unsigned i = 0; i < 4; ++i)
               out_comps[i] = nir_f2f16(&b, nir_build_alu1(&b, fp8_op, bytes[i]));
            nir_variable *out = nir_variable_create(
               b.shader, nir_var_shader_out,
               glsl_vector_type(GLSL_TYPE_UINT16, 4), "out");
            nir_store_var(&b, out, nir_vec(&b, out_comps, 4), 0xf);

            ASSERT_TRUE(agx_nir_lower_float8(b.shader));
            nir_validate_shader(b.shader, "after packed32 agx_nir_lower_float8");
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_op op = nir_instr_as_alu(instr)->op;
                  EXPECT_NE(op, nir_op_u2u8);
                  EXPECT_NE(op, nir_op_unpack_32_4x8);
                  EXPECT_NE(op, nir_op_ushr);
                  EXPECT_NE(op, nir_op_ubitfield_extract);
               }
            }

            nir_opt_constant_folding(b.shader);
            nir_opt_dce(b.shader);
            bool found = false;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_store_deref)
                     continue;
                  nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
                  ASSERT_NE(cv, nullptr);
                  for (unsigned i = 0; i < 4; ++i) {
                     uint8_t byte = (w >> (8 * i)) & 0xffu;
                     uint16_t exp = _mesa_float_to_half(
                        is_e5m2 ? _mesa_e5m2_to_float(byte)
                                : _mesa_e4m3fn_to_float(byte));
                     if (is_f16_nan(exp))
                        EXPECT_TRUE(is_f16_nan(cv[i].u16));
                     else
                        EXPECT_EQ(cv[i].u16, exp);
                  }
                  found = true;
               }
            }
            EXPECT_TRUE(found);
            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}

/* Double-buffered 16x16 FP8 cooperative-matrix GEMM (the aurora-hip E5M2xE4M3
 * pattern with RM=4, RN=2) keeps A/B fragments packed as u16vec4 across loads
 * and loop phis, emits 32-bit loads, and compiles cleanly to AGX3C (G17C)
 * fGeMM16x16x16 without spills. */
TEST(AGXFloat8, CmatFp8PackedDoubleBufferedGemm16Agx3c)
{
   glsl_type_singleton_init_or_ref();

   const struct {
      enum glsl_base_type ta, tb;
      enum glsl_matrix_layout lay_a, lay_b;
      unsigned min_threads;
   } cases[] = {
      {GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, GLSL_MATRIX_LAYOUT_ROW_MAJOR, 512u},
      {GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN,
       GLSL_MATRIX_LAYOUT_ROW_MAJOR, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR, 512u},
      {GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN,
       GLSL_MATRIX_LAYOUT_COLUMN_MAJOR, GLSL_MATRIX_LAYOUT_ROW_MAJOR, 448u},
   };

   for (const auto &tc : cases) {
      constexpr unsigned RM = 4;
      constexpr unsigned RN = 2;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_double_buf");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *addr_a = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *addr_b = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *addr_c = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *k_end = nir_load_preamble(&b, 1, 32, .base = 12);
      nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 14);

      nir_variable *x[RM], *nx[RM], *y[RN], *ny[RN], *acc[RM * RN];
      for (unsigned i = 0; i < RM; ++i) {
         x[i] = nir_local_variable_create(b.impl, make_cmat(16, tc.ta, GLSL_CMAT_USE_A), "x");
         nx[i] = nir_local_variable_create(b.impl, make_cmat(16, tc.ta, GLSL_CMAT_USE_A), "nx");
      }
      for (unsigned j = 0; j < RN; ++j) {
         y[j] = nir_local_variable_create(b.impl, make_cmat(16, tc.tb, GLSL_CMAT_USE_B), "y");
         ny[j] = nir_local_variable_create(b.impl, make_cmat(16, tc.tb, GLSL_CMAT_USE_B), "ny");
      }
      for (unsigned idx = 0; idx < RM * RN; ++idx) {
         acc[idx] = nir_local_variable_create(
            b.impl, make_cmat(16, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR), "acc");
         nir_cmat_construct(&b, &nir_build_deref_var(&b, acc[idx])->def,
                            nir_imm_float(&b, 0.0f));
      }

      auto emit_load = [&](nir_variable *dst, nir_def *base, nir_def *off,
                           enum glsl_matrix_layout lay) {
         nir_def *p = nir_iadd(&b, base, nir_u2u64(&b, off));
         nir_deref_instr *cast = nir_build_deref_cast(
            &b, p, nir_var_mem_global, glsl_uint8_t_type(), 1);
         nir_cmat_load(&b, &nir_build_deref_var(&b, dst)->def, &cast->def,
                       stride, .matrix_layout = lay);
      };

      for (unsigned i = 0; i < RM; ++i)
         emit_load(x[i], addr_a, nir_imul_imm(&b, stride, i * 16), tc.lay_a);
      for (unsigned j = 0; j < RN; ++j)
         emit_load(y[j], addr_b, nir_imul_imm(&b, stride, j * 16), tc.lay_b);

      nir_variable *p_var = nir_local_variable_create(b.impl, glsl_uint_type(), "p");
      nir_store_var(&b, p_var, nir_imm_int(&b, 16), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *p = nir_load_var(&b, p_var);
      nir_push_if(&b, nir_uge(&b, p, k_end));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      for (unsigned i = 0; i < RM; ++i)
         emit_load(nx[i], addr_a, nir_iadd(&b, nir_imul_imm(&b, stride, i * 16), p), tc.lay_a);
      for (unsigned j = 0; j < RN; ++j)
         emit_load(ny[j], addr_b, nir_iadd(&b, nir_imul_imm(&b, stride, j * 16), p), tc.lay_b);

      for (unsigned i = 0; i < RM; ++i) {
         for (unsigned j = 0; j < RN; ++j) {
            nir_deref_instr *da = nir_build_deref_var(&b, acc[i * RN + j]);
            nir_cmat_muladd(&b, &da->def, &nir_build_deref_var(&b, x[i])->def,
                            &nir_build_deref_var(&b, y[j])->def, &da->def);
         }
      }

      for (unsigned i = 0; i < RM; ++i)
         nir_copy_var(&b, x[i], nx[i]);
      for (unsigned j = 0; j < RN; ++j)
         nir_copy_var(&b, y[j], ny[j]);
      nir_store_var(&b, p_var, nir_iadd_imm(&b, p, 16), 1);
      nir_pop_loop(&b, loop);

      for (unsigned i = 0; i < RM; ++i) {
         for (unsigned j = 0; j < RN; ++j) {
            nir_deref_instr *da = nir_build_deref_var(&b, acc[i * RN + j]);
            nir_cmat_muladd(&b, &da->def, &nir_build_deref_var(&b, x[i])->def,
                            &nir_build_deref_var(&b, y[j])->def, &da->def);
         }
      }

      for (unsigned idx = 0; idx < RM * RN; ++idx) {
         nir_def *cp = nir_iadd_imm(&b, addr_c, idx * 1024);
         nir_deref_instr *cast = nir_build_deref_cast(
            &b, cp, nir_var_mem_global, glsl_float_type(), 4);
         nir_cmat_store(&b, &cast->def,
                        &nir_build_deref_var(&b, acc[idx])->def, stride,
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, false));
      nir_validate_shader(b.shader, "after packed fp8 cmat lower");

      /* All FP8 A/B local variables must be remapped to packed u16vec4 and
       * loaded as 32-bit words (zero 8-bit global loads). */
      for (unsigned i = 0; i < RM; ++i) {
         EXPECT_EQ(x[i]->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));
         EXPECT_EQ(nx[i]->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));
      }
      for (unsigned j = 0; j < RN; ++j) {
         EXPECT_EQ(y[j]->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));
         EXPECT_EQ(ny[j]->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));
      }

      unsigned global_u32_loads = 0, global_u8_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (nir_deref_mode_is(d, nir_var_mem_global)) {
               if (intr->def.bit_size == 32)
                  ++global_u32_loads;
               else if (intr->def.bit_size == 8)
                  ++global_u8_loads;
            }
         }
      }
      EXPECT_EQ(global_u8_loads, 0u);
      EXPECT_EQ(global_u32_loads, 2u * 2u * (RM + RN));

      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17C);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17C);
      key.no_preamble = true;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_GT(part.info.main_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_GE(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
                tc.min_threads)
         << "case=" << (&tc - cases) << " nr_gprs=" << part.info.nr_gprs;
      EXPECT_EQ(count_agx3c_mnemonic(part, "fGeMM16x16x16"), 2u * RM * RN);
      /* Packed FP8 lowering eliminates per-byte srl #8 unpacks (only lane
       * coordinate shifts remain). */
      EXPECT_LE(count_agx3c_mnemonic(part, "srl"), 8u);

      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Packed FP8 lowering also handles 16-bit halfword runs (tiled16 on AGX3B /
 * M4 where layout_16_tiled has width=2) and cmat_construct on packed A/B. */
TEST(AGXFloat8, CmatFp8PackedTiled16AndConstruct)
{
   glsl_type_singleton_init_or_ref();

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_packed_tiled16");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *addr_a = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *addr_c = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *stride = nir_imm_int(&b, 16);

   nir_variable *va = nir_local_variable_create(
      b.impl, make_cmat(16, GLSL_TYPE_FLOAT_E5M2, GLSL_CMAT_USE_A), "a");
   nir_variable *vb = nir_local_variable_create(
      b.impl, make_cmat(16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_CMAT_USE_B), "b");
   nir_variable *vc = nir_local_variable_create(
      b.impl, make_cmat(16, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR), "c");

   nir_deref_instr *ptr_a =
      nir_build_deref_cast(&b, addr_a, nir_var_mem_global, glsl_uint8_t_type(), 1);
   nir_deref_instr *ptr_c =
      nir_build_deref_cast(&b, addr_c, nir_var_mem_global, glsl_float_type(), 4);

   nir_cmat_load(&b, &nir_build_deref_var(&b, va)->def, &ptr_a->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_construct(&b, &nir_build_deref_var(&b, vb)->def,
                      nir_imm_intN_t(&b, 0x38, 8));
   nir_cmat_construct(&b, &nir_build_deref_var(&b, vc)->def,
                      nir_imm_float(&b, 0.0f));
   nir_cmat_muladd(&b, &nir_build_deref_var(&b, vc)->def,
                   &nir_build_deref_var(&b, va)->def,
                   &nir_build_deref_var(&b, vb)->def,
                   &nir_build_deref_var(&b, vc)->def);
   nir_cmat_store(&b, &ptr_c->def, &nir_build_deref_var(&b, vc)->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   /* tiled16 = true (gemm16 = false): layout_16_tiled has width=2 on row-major A. */
   ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, false, false));
   nir_validate_shader(b.shader, "after tiled16 packed fp8 cmat lower");
   EXPECT_EQ(va->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));
   EXPECT_EQ(vb->type, glsl_vector_type(GLSL_TYPE_UINT16, 4));

   unsigned global_u16_loads = 0, global_u8_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (nir_deref_mode_is(d, nir_var_mem_global)) {
            if (intr->def.bit_size == 16)
               ++global_u16_loads;
            else if (intr->def.bit_size == 8)
               ++global_u8_loads;
         }
      }
   }
   EXPECT_EQ(global_u8_loads, 0u);
   EXPECT_EQ(global_u16_loads, 4u);

   NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_GT(part.info.main_size, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

/* Extracting an element from an FP8 A/B operand or loading from a robust SSBO
 * conservatively disables packed u16vec4 storage while still lowering cleanly. */
TEST(AGXFloat8, CmatFp8PackGuards)
{
   glsl_type_singleton_init_or_ref();

   for (bool use_extract : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_pack_guard");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *va = nir_local_variable_create(
         b.impl, make_cmat(16, GLSL_TYPE_FLOAT_E5M2, GLSL_CMAT_USE_A), "a");
      nir_variable *vb = nir_local_variable_create(
         b.impl, make_cmat(16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_CMAT_USE_B), "b");
      nir_variable *vc = nir_local_variable_create(
         b.impl, make_cmat(16, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR), "c");

      nir_deref_instr *da = nir_build_deref_var(&b, va);
      nir_deref_instr *db = nir_build_deref_var(&b, vb);
      nir_deref_instr *dc = nir_build_deref_var(&b, vc);

      if (use_extract) {
         nir_cmat_construct(&b, &da->def, nir_imm_intN_t(&b, 0x3c, 8));
         nir_cmat_construct(&b, &db->def, nir_imm_intN_t(&b, 0x38, 8));
         nir_def *elem = nir_cmat_extract(&b, 8, &da->def, nir_imm_int(&b, 0));
         nir_variable *out = nir_variable_create(
            b.shader, nir_var_shader_out, glsl_uint8_t_type(), "out");
         nir_store_var(&b, out, elem, 1);
      } else {
         nir_def *res = nir_vulkan_resource_index(&b, 1, 32, nir_imm_int(&b, 0),
                                                  .desc_set = 0, .binding = 0);
         nir_deref_instr *ptr = nir_build_deref_cast(
            &b, res, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
         nir_cmat_load(&b, &da->def, &ptr->def, nir_imm_int(&b, 16),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         nir_cmat_construct(&b, &db->def, nir_imm_intN_t(&b, 0x38, 8));
      }

      nir_cmat_construct(&b, &dc->def, nir_imm_float(&b, 0.0f));
      nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, true, false, true, !use_extract));
      nir_validate_shader(b.shader, "after guarded fp8 cmat lower");
      EXPECT_EQ(va->type, glsl_vector_type(GLSL_TYPE_FLOAT_E5M2, 8));
      EXPECT_EQ(vb->type, glsl_vector_type(GLSL_TYPE_FLOAT_E4M3FN, 8));
      if (!use_extract) {
         unsigned ssbo_u8_loads = 0, ssbo_wide_loads = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_deref)
                  continue;
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (nir_deref_mode_is(d, nir_var_mem_ssbo)) {
                  if (intr->def.bit_size == 8 && intr->def.num_components == 1)
                     ++ssbo_u8_loads;
                  else
                     ++ssbo_wide_loads;
               }
            }
         }
         EXPECT_EQ(ssbo_u8_loads, 8u);
         EXPECT_EQ(ssbo_wide_loads, 0u);
      }
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Cover additional matcher forms and conservative rejections: signed extracts
 * (i2i8, ishr, extract_i8, ibitfield_extract), non-identity vector swizzles,
 * shared producers, partial vs full byte masks, dynamic offsets, and bitfield
 * widths below 8. */
TEST(AGXFloat8, PackedMatcherEdgeCases)
{
   glsl_type_singleton_init_or_ref();
   const uint32_t w0 = 0xbc7e8038u; /* bytes: 0x38, 0x80, 0x7e, 0xbc */
   const uint32_t w1 = 0xfe3c017fu; /* bytes: 0x7f, 0x01, 0x3c, 0xfe */

   auto check_f16 = [](uint16_t got, uint8_t byte, bool is_e5m2) {
      uint16_t exp = _mesa_float_to_half(
         is_e5m2 ? _mesa_e5m2_to_float(byte) : _mesa_e4m3fn_to_float(byte));
      if (is_f16_nan(exp))
         EXPECT_TRUE(is_f16_nan(got));
      else
         EXPECT_EQ(got, exp);
   };

   for (nir_op fp8_op : {nir_op_e4m3fn2f, nir_op_e5m22f}) {
      const bool is_e5m2 = fp8_op == nir_op_e5m22f;

      /* 1. Signed extractions + non-identity swizzle + shared producer (32-bit
       * and 16-bit packed sources) all fuse cleanly and match exact bits. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "packed_signed_swizzle");
         nir_def *vec_w = nir_imm_ivec2(&b, w0, w1);
         nir_def *swz_w = nir_channel(&b, vec_w, 1); /* w1 */
         nir_const_value hv[2];
         hv[0] = nir_const_value_for_uint(uint16_t(w0 & 0xffffu), 16);
         hv[1] = nir_const_value_for_uint(uint16_t(w1 >> 16), 16);
         nir_def *vec_h = nir_build_imm(&b, 2, 16, hv);
         nir_def *swz_h = nir_channel(&b, vec_h, 1); /* 0xfe3c */

         /* Shared producer feeding two consumers: ishr(w1, 24) -> 0xfe */
         nir_def *shared_sh = nir_ishr_imm(&b, swz_w, 24);
         nir_def *b0 = nir_i2i8(&b, nir_iand_imm(&b, shared_sh, 0xffu));
         nir_def *b1 = nir_i2i8(&b, nir_extract_i8(&b, swz_w, nir_imm_int(&b, 2))); /* 0x3c */
         nir_def *b2 = nir_i2i8(&b, nir_ibitfield_extract_imm(&b, swz_w, 8, 8));    /* 0x01 */
         nir_def *b3 = nir_i2i8(&b, nir_ishr_imm(&b, swz_h, 8));                    /* 0xfe */
         nir_def *b4 = nir_i2i8(&b, nir_extract_i8(&b, swz_h, nir_imm_int(&b, 0))); /* 0x3c */
         nir_def *b5 = nir_i2i8(&b, nir_ibitfield_extract_imm(&b, swz_h, 8, 8));    /* 0xfe */
         nir_def *b6 = nir_i2i8(&b, shared_sh);                                     /* 0xfe */

         nir_def *bytes[7] = {b0, b1, b2, b3, b4, b5, b6};
         const uint8_t exp_bytes[7] = {0xfeu, 0x3cu, 0x01u, 0xfeu, 0x3cu, 0xfeu, 0xfeu};
         for (unsigned i = 0; i < 7; ++i) {
            nir_variable *out = nir_variable_create(
               b.shader, nir_var_shader_out, glsl_uint16_t_type(), "out");
            out->data.location = i;
            nir_store_var(&b, out, nir_f2f16(&b, nir_build_alu1(&b, fp8_op, bytes[i])), 1);
         }

         ASSERT_TRUE(agx_nir_lower_float8(b.shader));
         nir_validate_shader(b.shader, "after signed/swizzle float8 lower");
         nir_opt_constant_folding(b.shader);
         nir_opt_dce(b.shader);

         unsigned checked = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_deref)
                  continue;
               nir_variable *v = nir_deref_instr_get_variable(
                  nir_src_as_deref(intr->src[0]));
               nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
               ASSERT_NE(cv, nullptr);
               check_f16(cv[0].u16, exp_bytes[v->data.location], is_e5m2);
               ++checked;
            }
         }
         EXPECT_EQ(checked, 7u);
         ralloc_free(b.shader);
      }

      /* 2. Partial mask (0x7f), bitfield width < 8 (7 bits), and dynamic shift
       * must preserve exact semantics without mis-stripping or mis-fusing. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "packed_conservative_cases");
         nir_def *src_w = nir_imm_int(&b, 0xbc81feffu);
         /* Partial mask clears bit 7: (0xbc & 0x7f) == 0x3c */
         nir_def *b_mask = nir_u2u8(&b, nir_iand_imm(&b, nir_ushr_imm(&b, src_w, 24), 0x7fu));
         /* Width < 8 clears bit 7: ubitfield_extract(0xbc81feff, 16, 7) == 0x01 */
         nir_def *b_narrow = nir_u2u8(&b, nir_ubitfield_extract_imm(&b, src_w, 16, 7));
         /* Dynamic shift (preamble load, non-constant offset) lowers cleanly */
         nir_def *dyn_sh = nir_load_preamble(&b, 1, 32, .base = 0);
         nir_def *b_dyn = nir_u2u8(&b, nir_ushr(&b, src_w, dyn_sh));

         nir_variable *o0 = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint16_t_type(), "o0");
         o0->data.location = 0;
         nir_store_var(&b, o0, nir_f2f16(&b, nir_build_alu1(&b, fp8_op, b_mask)), 1);
         nir_variable *o1 = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint16_t_type(), "o1");
         o1->data.location = 1;
         nir_store_var(&b, o1, nir_f2f16(&b, nir_build_alu1(&b, fp8_op, b_narrow)), 1);
         nir_variable *o2 = nir_variable_create(b.shader, nir_var_shader_out, glsl_uint16_t_type(), "o2");
         o2->data.location = 2;
         nir_store_var(&b, o2, nir_f2f16(&b, nir_build_alu1(&b, fp8_op, b_dyn)), 1);

         ASSERT_TRUE(agx_nir_lower_float8(b.shader));
         nir_validate_shader(b.shader, "after conservative matcher cases");
         nir_opt_constant_folding(b.shader);
         nir_opt_dce(b.shader);

         unsigned checked_const = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_deref)
                  continue;
               nir_variable *v = nir_deref_instr_get_variable(
                  nir_src_as_deref(intr->src[0]));
               if (v->data.location == 2)
                  continue;
               nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
               ASSERT_NE(cv, nullptr);
               const uint8_t exp_b = v->data.location == 0 ? 0x3cu : 0x01u;
               check_f16(cv[0].u16, exp_b, is_e5m2);
               ++checked_const;
            }
         }
         EXPECT_EQ(checked_const, 2u);
         ralloc_free(b.shader);
      }
   }

   glsl_type_singleton_decref();
}
