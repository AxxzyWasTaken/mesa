/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_softfloat64.h"

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_agx3c_mesh.h"
#include "aurora/lib/agx_uvs.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/os_time.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static uint64_t
double_to_bits(double d)
{
   uint64_t bits;
   memcpy(&bits, &d, sizeof(bits));
   return bits;
}

static unsigned
count_nir_instrs(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            (void)instr;
            n++;
         }
      }
   }
   return n;
}

static uint16_t
eval_f64_to_f16(const nir_shader *lib, uint64_t bits, bool rtz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f16_const");
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *h = rtz ? nir_f2f16_rtz(&b, x) : nir_f2f16_rtne(&b, x);
   nir_store_global(&b, h, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "f64_to_f16_const");

   bool found = false;
   uint16_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint16_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
test_f64_to_f16_single_rounding(const nir_shader *lib)
{
   /* Exact values and signs. */
   CHECK(eval_f64_to_f16(lib, double_to_bits(0.0), false) == 0x0000);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-0.0), false) == 0x8000);
   CHECK(eval_f64_to_f16(lib, double_to_bits(1.5), false) == 0x3e00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-1.5), false) == 0xbe00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(INFINITY), false) == 0x7c00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-INFINITY), false) == 0xfc00);
   CHECK((eval_f64_to_f16(lib, 0x7ff8000000000001ull, false) & 0x7e00) == 0x7e00);

   /* Overflow: 65504 stays finite, 65520 -> Inf under RTE, max finite under RTZ. */
   CHECK(eval_f64_to_f16(lib, double_to_bits(65504.0), false) == 0x7bff);
   CHECK(eval_f64_to_f16(lib, double_to_bits(65520.0), false) == 0x7c00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(65520.0), true) == 0x7bff);
   CHECK(eval_f64_to_f16(lib, double_to_bits(1e100), true) == 0x7bff);

   /* Subnormal midpoint: 2^-25 ties to even (0), 2^-25 + 1 ulp64 rounds to
    * smallest subnormal (0x0001) with zero double-rounding. */
   uint64_t half_min_sub = double_to_bits(ldexp(1.0, -25));
   CHECK(eval_f64_to_f16(lib, half_min_sub, false) == 0x0000);
   CHECK(eval_f64_to_f16(lib, half_min_sub + 1, false) == 0x0001);
   CHECK(eval_f64_to_f16(lib, half_min_sub + 1, true) == 0x0000);

   /* Double-rounding canary: 1.0 + 2^-11 + 2^-40 in f64 rounds to 1.0 + 2^-10
    * (0x3c01) in single-rounding RTE, whereas f64->f32->f16 would lose the
    * 2^-40 sticky bit and round to even (0x3c00). */
   uint64_t dr_canary = 0x3ff0020000000001ull;
   CHECK(eval_f64_to_f16(lib, dr_canary, false) == 0x3c01);

   /* Subnormal-to-normal carry: (1 - 2^-12) * 2^-14 rounds up to 2^-14 (0x0400). */
   double sub_to_norm = ldexp(1.0 - ldexp(1.0, -12), -14);
   CHECK(eval_f64_to_f16(lib, double_to_bits(sub_to_norm), false) == 0x0400);
}

static uint32_t
eval_f64_to_f32_rtz(const nir_shader *lib, uint64_t bits, bool ftz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f32_rtz_const");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 |
      (ftz ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32
           : FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *f = nir_f2f32(&b, x);
   nir_store_global(&b, f, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "f64_to_f32_rtz_const");

   bool found = false;
   uint32_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint32_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
test_f64_to_f32_rtz(const nir_shader *lib)
{
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(0.0), false) == 0x00000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-0.0), false) == 0x80000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(INFINITY), false) == 0x7f800000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-INFINITY), false) == 0xff800000u);
   CHECK((eval_f64_to_f32_rtz(lib, 0x7ff8000000000001ull, false) & 0x7fc00000u) == 0x7fc00000u);

   /* Values that would round up under RTE must truncate toward zero under RTZ. */
   double up = 1.0 + ldexp(1.0, -24) + ldexp(1.0, -50);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(up), false) == 0x3f800000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-up), false) == 0xbf800000u);

   /* Overflow clamps to max finite fp32 under RTZ. */
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, 128)), false) == 0x7f7fffffu);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-ldexp(1.0, 128)), false) == 0xff7fffffu);

   /* Subnormals preserved vs flushed to zero. */
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -127)), false) == 0x00400000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -149)), false) == 0x00000001u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -150)), false) == 0x00000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-ldexp(1.0, -127)), true) == 0x80000000u);
}

static uint16_t
eval_f64_to_f16_mode(const nir_shader *lib, uint64_t bits, nir_op op,
                     unsigned mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f16_mode");
   b.shader->info.float_controls_execution_mode = mode;
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *h = nir_build_alu1(&b, op, x);
   nir_store_global(&b, h, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "f64_to_f16_mode");

   bool found = false;
   uint16_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint16_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
fold_const_shader(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

static uint32_t
eval_f64_to_f32_mode(const nir_shader *lib, uint64_t bits, unsigned mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f32_mode");
   b.shader->info.float_controls_execution_mode = mode;
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *f = nir_f2f32(&b, x);
   nir_store_global(&b, f, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   fold_const_shader(b.shader);
   nir_validate_shader(b.shader, "f64_to_f32_mode");

   bool found = false;
   uint32_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint32_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static uint64_t
eval_fN_to_f64_mode(const nir_shader *lib, uint32_t bits, unsigned src_bits,
                    unsigned mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fN_to_f64_mode");
   b.shader->info.float_controls_execution_mode = mode;
   nir_def *x = nir_imm_intN_t(&b, bits, src_bits);
   nir_def *d = nir_f2f64(&b, x);
   nir_store_global(&b, d, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   fold_const_shader(b.shader);
   nir_validate_shader(b.shader, "fN_to_f64_mode");

   bool found = false;
   uint64_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
test_f64_ftz_conversions(const nir_shader *lib)
{
   const unsigned ftz16 = FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   const unsigned pres16 = FLOAT_CONTROLS_DENORM_PRESERVE_FP16;
   const unsigned ftz32 = FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   const unsigned pres32 = FLOAT_CONTROLS_DENORM_PRESERVE_FP32;

   /* 1. f64 -> f16 under DenormFlushToZero(16): subnormal results flush to
    *    signed zero across f2f16, f2f16_rtne, and f2f16_rtz, while subnormals
    *    that round up to normal 2^-14 (0x0400) under RTNE stay normal. */
   const nir_op f16_ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   const uint64_t pos_sub16 = double_to_bits(ldexp(1.0, -20));
   const uint64_t neg_sub16 = double_to_bits(-ldexp(1.0, -20));
   const uint64_t min_sub16 = double_to_bits(ldexp(1.0, -25)) + 1;
   const uint64_t neg_min_sub16 = double_to_bits(-ldexp(1.0, -25)) + 1;
   const uint64_t carry_norm16 =
      double_to_bits(ldexp(1.0 - ldexp(1.0, -12), -14));

   for (unsigned i = 0; i < ARRAY_SIZE(f16_ops); ++i) {
      CHECK(eval_f64_to_f16_mode(lib, pos_sub16, f16_ops[i], ftz16) == 0x0000);
      CHECK(eval_f64_to_f16_mode(lib, neg_sub16, f16_ops[i], ftz16) == 0x8000);
      CHECK(eval_f64_to_f16_mode(lib, min_sub16, f16_ops[i], ftz16) == 0x0000);
      CHECK(eval_f64_to_f16_mode(lib, neg_min_sub16, f16_ops[i], ftz16) == 0x8000);
      CHECK(eval_f64_to_f16_mode(lib, double_to_bits(ldexp(1.0, -14)),
                                 f16_ops[i], ftz16) == 0x0400);
      CHECK(eval_f64_to_f16_mode(lib, double_to_bits(-1.5),
                                 f16_ops[i], ftz16) == 0xbe00);
      CHECK(eval_f64_to_f16_mode(lib, double_to_bits(INFINITY),
                                 f16_ops[i], ftz16) == 0x7c00);
      CHECK((eval_f64_to_f16_mode(lib, 0x7ff8000000000001ull,
                                  f16_ops[i], ftz16) & 0x7e00) == 0x7e00);
   }
   CHECK(eval_f64_to_f16_mode(lib, carry_norm16, nir_op_f2f16, ftz16) == 0x0400);
   CHECK(eval_f64_to_f16_mode(lib, carry_norm16, nir_op_f2f16_rtne, ftz16) == 0x0400);
   CHECK(eval_f64_to_f16_mode(lib, carry_norm16, nir_op_f2f16_rtz, ftz16) == 0x0000);
   CHECK(eval_f64_to_f16_mode(lib, carry_norm16, nir_op_f2f16,
                              ftz16 | FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16) == 0x0000);
   /* Preserved when DenormFlushToZero(16) is not set. */
   CHECK(eval_f64_to_f16_mode(lib, pos_sub16, nir_op_f2f16, pres16) == 0x0010);
   CHECK(eval_f64_to_f16_mode(lib, neg_sub16, nir_op_f2f16, pres16) == 0x8010);

   /* 2. f64 -> f32 under DenormFlushToZero(32) without RTZ(32) (RTNE mode). */
   const uint64_t pos_sub32 = double_to_bits(ldexp(1.0, -127));
   const uint64_t neg_sub32 = double_to_bits(-ldexp(1.0, -127));
   const uint64_t min_sub32 = double_to_bits(ldexp(1.0, -149));
   const uint64_t carry_norm32 =
      double_to_bits(ldexp(1.0 - ldexp(1.0, -25), -126));
   CHECK(eval_f64_to_f32_mode(lib, pos_sub32, ftz32) == 0x00000000u);
   CHECK(eval_f64_to_f32_mode(lib, neg_sub32, ftz32) == 0x80000000u);
   CHECK(eval_f64_to_f32_mode(lib, min_sub32, ftz32) == 0x00000000u);
   CHECK(eval_f64_to_f32_mode(lib, carry_norm32, ftz32) == 0x00800000u);
   CHECK(eval_f64_to_f32_mode(lib, double_to_bits(ldexp(1.0, -126)), ftz32) == 0x00800000u);
   CHECK(eval_f64_to_f32_mode(lib, double_to_bits(-1.5), ftz32) == 0xbfc00000u);
   CHECK(eval_f64_to_f32_mode(lib, double_to_bits(INFINITY), ftz32) == 0x7f800000u);
   CHECK(eval_f64_to_f32_mode(lib, pos_sub32, pres32) == 0x00400000u);
   CHECK(eval_f64_to_f32_mode(lib, neg_sub32, pres32) == 0x80400000u);

   /* 3. f32 -> f64 under DenormFlushToZero(32): FP32 subnormal inputs must
    *    flush to signed zero instead of normalizing in __fp32_to_fp64(). */
   CHECK(eval_fN_to_f64_mode(lib, 0x00400000u, 32, ftz32) == 0x0000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x80400000u, 32, ftz32) == 0x8000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x00000001u, 32, ftz32) == 0x0000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x80000001u, 32, ftz32) == 0x8000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x00800000u, 32, ftz32) ==
         double_to_bits(ldexp(1.0, -126)));
   CHECK(eval_fN_to_f64_mode(lib, 0xbfc00000u, 32, ftz32) ==
         double_to_bits(-1.5));
   CHECK(eval_fN_to_f64_mode(lib, 0x00400000u, 32, pres32) == pos_sub32);
   CHECK(eval_fN_to_f64_mode(lib, 0x80400000u, 32, pres32) == neg_sub32);

   /* 4. f16 -> f64 under DenormFlushToZero(16): FP16 subnormal inputs must
    *    flush to signed zero before widening. */
   CHECK(eval_fN_to_f64_mode(lib, 0x0001u, 16, ftz16) == 0x0000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x8001u, 16, ftz16) == 0x8000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x0200u, 16, ftz16) == 0x0000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x8200u, 16, ftz16) == 0x8000000000000000ull);
   CHECK(eval_fN_to_f64_mode(lib, 0x0400u, 16, ftz16) ==
         double_to_bits(ldexp(1.0, -14)));
   CHECK(eval_fN_to_f64_mode(lib, 0xbe00u, 16, ftz16) ==
         double_to_bits(-1.5));
   CHECK(eval_fN_to_f64_mode(lib, 0x0001u, 16, pres16) ==
         double_to_bits(ldexp(1.0, -24)));
   CHECK(eval_fN_to_f64_mode(lib, 0x8200u, 16, pres16) ==
         double_to_bits(-ldexp(1.0, -15)));
}

static void
test_non_fp64_fast_path(const nir_shader *lib)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "no_fp64");
   nir_def *addr = nir_imm_int64(&b, 0x10000);
   nir_def *v = nir_load_global(&b, 1, 64, addr);
   nir_def *s = nir_iadd_imm(&b, v, 1);
   nir_store_global(&b, s, addr, .write_mask = 1);

   CHECK(!hk_nir_uses_float64(b.shader));
   CHECK(!hk_nir_lower_fp64_subgroups(b.shader));
   CHECK(!hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   ralloc_free(b.shader);
}

struct target_spec {
   const char *name;
   enum agx_chip chip;
   enum agx_isa_encoding enc;
};

static void
preprocess_for_target(nir_shader *nir, const struct target_spec *t)
{
   if (t->enc == AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir_for_encoding(nir, AGX_ISA_ENCODING_AGX2);
   else if (t->enc == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5_chip(nir, t->chip);
   else
      agx_preprocess_nir_native(nir, t->chip);
}

/* Follow the exact driver order:
 *   hk_nir_lower_fp64_subgroups() -> agx_preprocess_nir*()
 *   -> hk_nir_lower_softfloat64_with_lib() -> agx_compile_shader_nir(). */
static void
lower_and_compile_target(const nir_shader *lib, nir_shader *nir,
                         const struct target_spec *t, const char *label,
                         bool print_stats)
{
   CHECK(hk_nir_uses_float64(nir));

   int64_t t0 = os_time_get_nano();
   hk_nir_lower_fp64_subgroups(nir);
   preprocess_for_target(nir, t);

   bool lowered = hk_nir_lower_softfloat64_with_lib(nir, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(nir));
   nir_validate_shader(nir, label);

   unsigned nir_instrs = count_nir_instrs(nir);

   struct agx_shader_key key = {0};
   key.dev.chip = t->chip;
   key.dev.encoding = t->enc;
   struct agx_shader_part out = {0};
   bool ok = agx_compile_shader_nir(nir, &key, &out);
   if (!ok) {
      fprintf(stderr, "agx_compile_shader_nir FAILED for %s (%s)\n",
              label, t->name);
      nir_print_shader(nir, stderr);
      abort();
   }
   int64_t elapsed_us = (os_time_get_nano() - t0) / 1000;
   CHECK(out.info.binary_size > 0);
   if (print_stats) {
      fprintf(stderr, "hk_softfloat64 stats [%s/%s]: %u NIR instrs, %u B binary, %.2f ms\n",
              label, t->name, nir_instrs, out.info.binary_size,
              (double)elapsed_us / 1000.0);
   }
   free(out.binary);
   ralloc_free(nir);
}

/* Verify that hk_nir_lower_fp64_subgroups() runs before agx_preprocess_nir*()
 * and keeps a 64-bit float subgroup reduce inside a single dont_unroll loop
 * with one fadd@64 rather than letting agx_nir_lower_subgroups unroll it. */
static void
test_subgroup_loop_preserved_before_preprocess(const nir_shader *lib)
{
   static const struct target_spec g17p = {
      "G17P", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_reduce_loop_check");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
   nir_def *r = nir_reduce(&b, a, .reduction_op = nir_op_fadd, .cluster_size = 32);
   nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);

   bool sg_lowered = hk_nir_lower_fp64_subgroups(b.shader);
   CHECK(sg_lowered);
   preprocess_for_target(b.shader, &g17p);
   nir_validate_shader(b.shader, "fp64_reduce_after_preprocess");

   unsigned fadd64_count = 0;
   unsigned dont_unroll_loops = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control == nir_loop_control_dont_unroll)
            dont_unroll_loops++;
      }
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd && alu->def.bit_size == 64)
               fadd64_count++;
         }
      }
   }
   CHECK(dont_unroll_loops == 1);
   CHECK(fadd64_count == 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "fp64_reduce_after_softfloat64");

   struct agx_shader_key key = {0};
   key.dev.chip = g17p.chip;
   key.dev.encoding = g17p.enc;
   struct agx_shader_part out = {0};
   bool ok = agx_compile_shader_nir(b.shader, &key, &out);
   CHECK(ok && out.info.binary_size > 0);
   free(out.binary);
   ralloc_free(b.shader);
}

/* Exercise the compute kernel produced by RT lowering. Keep all components
 * live across traversal and bound expansion by shader size, independent of
 * the speed or load of the test host.
 */
static void
test_clustered_rt_compile(const nir_shader *lib, nir_op op, unsigned width)
{
   const struct target_spec target = {
      "G17P", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "clustered_fp64_rt");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *addr = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, lane, 5)));
   nir_def *v = nir_load_global(&b, width, 64, addr, .align_mul = 8);
   nir_def *result = nir_reduce(&b, v, .reduction_op = op, .cluster_size = 32);
   nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 1),
                              nir_load_preamble(&b, 1, 64, .base = 12),
                              lane, nir_imm_int(&b, 0), .base = 123);
   nir_store_global(&b, result, addr, .write_mask = BITFIELD_MASK(width),
                    .align_mul = 8);

   CHECK(hk_nir_lower_fp64_subgroups(b.shader));
   preprocess_for_target(b.shader, &target);
   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "clustered_fp64_rt");

   struct agx_shader_key key = {0};
   key.dev.chip = target.chip;
   key.dev.encoding = target.enc;
   key.has_scratch = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.uses_ray_traversal);
   CHECK(out.info.binary_size > 0);
   CHECK(out.info.stats.instrs > 0 && out.info.stats.instrs < 1024 * width);
   free(out.binary);
   ralloc_free(b.shader);
}

/* Verify that clustered vector FP64 subgroup reductions share a single
 * dont_unroll loop across all vector components, fold gl_SubgroupSize to 32
 * to drop dead cluster_size > 32 branches, and compile compactly via the
 * soft-FP64 outliner across AGX2 / AGX3B / AGX3C. */
static void
test_clustered_vector_shared_loop(const nir_shader *lib)
{
   static const struct target_spec targets[] = {
      {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };
   static const unsigned cluster_sizes[] = { 2, 4, 8, 16, 32, 64, 128 };

   for (unsigned ti = 0; ti < ARRAY_SIZE(targets); ++ti) {
      const struct target_spec *t = &targets[ti];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_clustered_dvec4");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *sg_size = nir_load_subgroup_size(&b);
      nir_def *addr = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 0),
                               nir_u2u64(&b, nir_ishl_imm(&b, lane, 5)));
      nir_def *v = nir_load_global(&b, 4, 64, addr, .align_mul = 8);
      nir_variable *acc = nir_local_variable_create(
         b.impl, glsl_vector_type(GLSL_TYPE_UINT64, 4), "acc");
      nir_store_var(&b, acc, v, 0xf);

      for (unsigned ci = 0; ci < ARRAY_SIZE(cluster_sizes); ++ci) {
         unsigned cs = cluster_sizes[ci];
         nir_push_if(&b, nir_uge_imm(&b, sg_size, cs));
         {
            nir_def *cur = nir_load_var(&b, acc);
            nir_def *red = nir_reduce(&b, cur, .reduction_op = nir_op_fadd,
                                      .cluster_size = cs);
            nir_store_var(&b, acc, nir_fadd(&b, cur, red), 0xf);
         }
         nir_pop_if(&b, NULL);
      }

      nir_store_global(&b, nir_load_var(&b, acc), addr, .write_mask = 0xf,
                       .align_mul = 8);

      CHECK(hk_nir_lower_fp64_subgroups(b.shader));

      /* Dead k=64, 128 branches must be gone, leaving 5 shared loops (one per
       * live cluster size 2..32), NOT 4 * 5 = 20 per-component loops. */
      unsigned dont_unroll_loops = 0;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop &&
             nir_cf_node_as_loop(node)->control == nir_loop_control_dont_unroll)
            dont_unroll_loops++;
      }
      CHECK(dont_unroll_loops == 5);

      preprocess_for_target(b.shader, t);
      CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
      CHECK(!hk_nir_uses_float64(b.shader));
      nir_validate_shader(b.shader, "fp64_clustered_dvec4");

      struct agx_shader_key key = {0};
      key.dev.chip = t->chip;
      key.dev.encoding = t->enc;
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.info.binary_size > 0);
      CHECK(out.info.stats.instrs > 0 && out.info.stats.instrs < 3500);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* Exercise tricky structured control flow through the soft-FP64 outliner:
 * nested ifs, loop with parallel phi swap + divergent continue + early break,
 * cold if whose condition was computed before an outlined FP64 call, cold loop
 * with exit phis, and mixed fadd/fmul/fmad64 outlining. */
static void
test_outline_control_flow_edges(const nir_shader *lib)
{
   static const struct target_spec targets[] = {
      {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   for (unsigned ti = 0; ti < ARRAY_SIZE(targets); ++ti) {
      const struct target_spec *t = &targets[ti];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_outline_cf_edges");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, lane, 4)));
      nir_def *a0 = nir_load_global(&b, 1, 64, addr, .align_mul = 8);
      nir_def *b0 = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 8), .align_mul = 8);
      nir_def *cold_cond = nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0);

      nir_variable *va = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "a");
      nir_variable *vb = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "b");
      nir_variable *vi = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *vtag = nir_local_variable_create(b.impl, glsl_uint_type(), "tag");
      nir_store_var(&b, va, a0, 1);
      nir_store_var(&b, vb, b0, 1);
      nir_store_var(&b, vi, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, vtag, lane, 1);

      /* Hot loop with divergent continue, early break, parallel swap, and
       * repeated fadd/fmul/fmad64. */
      nir_loop *loop = nir_push_loop(&b);
      nir_loop_add_continue_construct(loop);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *i = nir_load_var(&b, vi);
         nir_break_if(&b, nir_uge_imm(&b, i, 8));
         nir_store_var(&b, vi, nir_iadd_imm(&b, i, 1), 1);

         nir_def *a = nir_load_var(&b, va);
         nir_def *bv = nir_load_var(&b, vb);

         nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_ixor(&b, i, lane), 3), 0));
         {
            /* Parallel swap on continue path. */
            nir_store_var(&b, va, bv, 1);
            nir_store_var(&b, vb, a, 1);
            nir_jump(&b, nir_jump_continue);
         }
         nir_pop_if(&b, NULL);

         nir_def *s1 = nir_fadd(&b, a, bv);
         nir_def *p1 = nir_fmul(&b, s1, a);
         nir_def *m1 = nir_fmad(&b, p1, bv, s1);
         nir_def *s2 = nir_fadd(&b, m1, p1);
         nir_def *p2 = nir_fmul(&b, s2, m1);

         /* Cold if whose condition was computed before the FP64 calls. */
         nir_push_if(&b, cold_cond);
         {
            nir_store_var(&b, vtag, nir_iadd_imm(&b, nir_load_var(&b, vtag), 3), 1);
         }
         nir_push_else(&b, NULL);
         {
            nir_store_var(&b, vtag, nir_iadd_imm(&b, nir_load_var(&b, vtag), 7), 1);
         }
         nir_pop_if(&b, NULL);

         /* Cold loop with exit phi inside a hot state. */
         nir_variable *ck = nir_local_variable_create(b.impl, glsl_uint_type(), "ck");
         nir_store_var(&b, ck, nir_imm_int(&b, 0), 1);
         nir_loop *cloop = nir_push_loop(&b);
         cloop->control = nir_loop_control_dont_unroll;
         {
            nir_def *k = nir_load_var(&b, ck);
            nir_break_if(&b, nir_uge_imm(&b, k, 4));
            nir_store_var(&b, vtag, nir_ixor(&b, nir_load_var(&b, vtag), k), 1);
            nir_store_var(&b, ck, nir_iadd_imm(&b, k, 1), 1);
         }
         nir_pop_loop(&b, cloop);

         nir_store_var(&b, va, nir_fadd(&b, p2, s2), 1);
         nir_store_var(&b, vb, nir_fmul(&b, p2, s1), 1);
      }
      nir_pop_loop(&b, loop);

      /* Post-loop FP64 chain + cold-cond use. */
      nir_def *fa = nir_load_var(&b, va);
      nir_def *fb = nir_load_var(&b, vb);
      nir_def *out_v = nir_fadd(&b, nir_fmul(&b, fa, fb),
                                nir_fmad(&b, fa, fa, fb));
      nir_store_global(&b, out_v, addr, .write_mask = 1, .align_mul = 8);
      nir_store_global(&b, nir_load_var(&b, vtag), nir_iadd_imm(&b, addr, 8),
                       .write_mask = 1, .align_mul = 4);

      nir_lower_vars_to_ssa(b.shader);
      nir_lower_continue_constructs(b.shader);
      hk_nir_lower_fp64_subgroups(b.shader);
      preprocess_for_target(b.shader, t);
      CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
      CHECK(!hk_nir_uses_float64(b.shader));
      nir_validate_shader(b.shader, "fp64_outline_cf_edges");

      struct agx_shader_key key = {0};
      key.dev.chip = t->chip;
      key.dev.encoding = t->enc;
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.info.binary_size > 0);
      CHECK(out.info.stats.instrs > 0 && out.info.stats.instrs < 3500);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* Exercise region-scoped outlining on a multi-stage continuation dispatcher
 * loop (modeled on RT megakernels with 6 stages, external live state,
 * exported stage-transition phis, and clustered dvec4 FP64 ops per stage). */
static void
test_outline_multistage_dispatcher(const nir_shader *lib)
{
   const struct target_spec target = {
      "G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B
   };
   static const unsigned cluster_sizes[] = { 2, 4, 8, 16, 32 };

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_multistage_rt_dispatcher");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, lane, 5)));
   nir_def *init_v = nir_load_global(&b, 4, 64, addr, .align_mul = 8);

   nir_variable *pc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "rt_pc");
   nir_variable *payload = nir_local_variable_create(
      b.impl, glsl_vector_type(GLSL_TYPE_UINT64, 4), "rt_payload");
   nir_store_var(&b, pc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, payload, init_v, 0xf);

   nir_loop *sched = nir_push_loop(&b);
   sched->control = nir_loop_control_dont_unroll;
   {
      nir_def *pc = nir_load_var(&b, pc_var);
      nir_break_if(&b, nir_uge_imm(&b, pc, 6));

      for (unsigned stage = 0; stage < 6; ++stage) {
         nir_push_if(&b, nir_ieq_imm(&b, pc, stage));
         {
            nir_def *v = nir_load_var(&b, payload);
            for (unsigned ci = 0; ci < ARRAY_SIZE(cluster_sizes); ++ci) {
               nir_def *red = nir_reduce(&b, v, .reduction_op = nir_op_fadd,
                                         .cluster_size = cluster_sizes[ci]);
               v = nir_fadd(&b, v, red);
            }
            if (stage == 0) {
               nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 1),
                                          nir_load_preamble(&b, 1, 64, .base = 12),
                                          lane, nir_imm_int(&b, 0), .base = 123);
            }
            nir_store_var(&b, payload, v, 0xf);
            nir_store_var(&b, pc_var, nir_imm_int(&b, stage + 1), 1);
         }
         nir_push_else(&b, NULL);
      }
      for (unsigned stage = 0; stage < 6; ++stage)
         nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, sched);

   nir_store_global(&b, nir_load_var(&b, payload), addr, .write_mask = 0xf,
                    .align_mul = 8);

   nir_lower_vars_to_ssa(b.shader);
   CHECK(hk_nir_lower_fp64_subgroups(b.shader));
   preprocess_for_target(b.shader, &target);
   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "fp64_multistage_rt_dispatcher");

   struct agx_shader_key key = {0};
   key.dev.chip = target.chip;
   key.dev.encoding = target.enc;
   key.has_scratch = true;
   key.max_scratch_B = 8192;
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.uses_ray_traversal);
   CHECK(out.info.binary_size > 0);
   CHECK(out.info.stats.instrs > 0 && out.info.stats.instrs < 25000);
   free(out.binary);
   ralloc_free(b.shader);
}

static void
test_full_ops_and_compile(const nir_shader *lib, const struct target_spec *t,
                          bool print_stats)
{
   /* 1. Basic arithmetic + rounding + comparisons + conversions. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_arith");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *d = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 16), .align_mul = 8);
      nir_def *h_in = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 24), .align_mul = 2);
      nir_def *i16_in = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 26), .align_mul = 2);

      nir_def *r = nir_fadd(&b, a, c);
      r = nir_fsub(&b, r, d);
      r = nir_fmul(&b, r, c);
      r = nir_fmad(&b, r, a, nir_fneg(&b, c));
      r = nir_fmin(&b, r, nir_fmax(&b, a, d));
      r = nir_fadd(&b, r, nir_ftrunc(&b, a));
      r = nir_fadd(&b, r, nir_ffloor(&b, c));
      r = nir_fadd(&b, r, nir_fceil(&b, d));
      r = nir_fadd(&b, r, nir_fround_even(&b, a));
      r = nir_fadd(&b, r, nir_f2f64(&b, h_in));
      r = nir_fadd(&b, r, nir_i2f64(&b, i16_in));
      r = nir_fadd(&b, r, nir_ldexp(&b, a, nir_imm_int(&b, 2)));
      r = nir_fadd(&b, r, nir_frexp_sig(&b, c));

      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      nir_store_global(&b, nir_f2f32(&b, r), nir_iadd_imm(&b, base, 40), .write_mask = 1, .align_mul = 4);
      nir_store_global(&b, nir_f2f16(&b, r), nir_iadd_imm(&b, base, 44), .write_mask = 1, .align_mul = 2);
      nir_store_global(&b, nir_f2i64(&b, r), nir_iadd_imm(&b, base, 48), .write_mask = 1, .align_mul = 8);
      nir_store_global(&b, nir_f2u16(&b, r), nir_iadd_imm(&b, base, 56), .write_mask = 1, .align_mul = 2);
      lower_and_compile_target(lib, b.shader, t, "fp64_arith", print_stats);
   }

   /* 2a. Division. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_div");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_store_global(&b, nir_fdiv(&b, a, c), nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_div", print_stats);
   }

   /* 2b. Sqrt + rsq. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_sqrt_rsq");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *r = nir_fadd(&b, nir_fsqrt(&b, nir_fabs(&b, a)), nir_frsq(&b, nir_fabs(&b, c)));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_sqrt_rsq", print_stats);
   }

   /* 2c. Mod + flrp. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_mod_flrp");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *d = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 16), .align_mul = 8);
      nir_def *r = nir_fadd(&b, nir_fmod(&b, a, c), nir_flrp(&b, a, c, d));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_mod_flrp", print_stats);
   }

   /* 3. Subgroup FP64 reduction + clustered + scan + partitioned + vote_feq. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_subgroups");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *r = nir_reduce(&b, a, .reduction_op = nir_op_fadd, .cluster_size = 4);
      nir_def *inc = nir_inclusive_scan(&b, a, .reduction_op = nir_op_fmin);
      nir_def *exc = nir_exclusive_scan(&b, a, .reduction_op = nir_op_fmax);
      nir_def *part = nir_subgroup_partition_nv(&b, a, .src_type = nir_type_float64);
      nir_def *pr = nir_partitioned_reduce_nv(&b, a, part, .reduction_op = nir_op_fmul);
      nir_def *all_eq = nir_vote_feq(&b, 1, r);
      r = nir_fadd(&b, r, inc);
      r = nir_fadd(&b, r, exc);
      r = nir_fadd(&b, r, pr);
      r = nir_fadd(&b, r, nir_b2f64(&b, all_eq));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_subgroups", print_stats);
   }
}

/* Verify that hk_nir_outline_softfloat64() actually wrapped the region in
 * its dont_unroll state-machine loop dispatched via subgroup-minimum PC. */
static nir_loop *
find_outlined_sm_loop(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_reduce &&
             nir_intrinsic_reduction_op(intr) == nir_op_umin &&
             nir_intrinsic_cluster_size(intr) == 0) {
            for (const nir_cf_node *n = &block->cf_node; n; n = n->parent) {
               if (n->type == nir_cf_node_loop &&
                   nir_cf_node_as_loop(n)->control == nir_loop_control_dont_unroll)
                  return nir_cf_node_as_loop(n);
            }
         }
      }
   }
   return NULL;
}

static bool
has_outlined_sm_loop(nir_shader *nir)
{
   return find_outlined_sm_loop(nir) != NULL;
}

static nir_def *
emit_outlined_fadd64_chain(nir_builder *b, nir_def *base, nir_def *acc,
                           unsigned count)
{
   unsigned saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   for (unsigned i = 0; i < count; ++i) {
      nir_def *rhs = nir_load_global(b, 1, 64,
                                     nir_iadd_imm(b, base, 64 + 8 * i),
                                     .align_mul = 8);
      acc = nir_fadd(b, acc, rhs);
   }
   b->fp_math_ctrl = saved_fp;
   return acc;
}

static bool
lower_desc_set_and_root_to_preamble(nir_builder *b, nir_intrinsic_instr *intr,
                                    UNUSED void *data)
{
   unsigned base;
   if (intr->intrinsic == nir_intrinsic_load_descriptor_set_agx) {
      base = 16 + 4 * nir_intrinsic_desc_set(intr);
   } else if (intr->intrinsic == nir_intrinsic_load_root_agx) {
      base = 8;
   } else {
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = base));
   return true;
}

static void
lower_bindless_for_target_compile(nir_shader *nir, const struct target_spec *t)
{
   agx_nir_lower_texture(nir);
   if (t->enc != AGX_ISA_ENCODING_AGX2) {
      CHECK(agx_nir_lower_g17p_indexed_samplers(nir, true));
      nir_shader_intrinsics_pass(nir, lower_desc_set_and_root_to_preamble,
                                 nir_metadata_control_flow, NULL);
   }
   nir_validate_shader(nir, "post_bindless_lower");
}

static nir_def *
emit_tex_txl_2d(nir_builder *b, nir_def *tex_handle, nir_def *smp_handle,
                nir_def *coord, nir_def *lod)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

/* Regression test: a single bindless_image_agx handle shared across image ops
 * separated by >= 4 outlined 64-bit fadd ops must be rematerialized directly
 * in each state (with its dynamic offset carried across states), never spilled
 * into a slot variable / phi that crashes agx_translate_bindless_handle().
 * Also tests a second handle defined in a middle state (after an outlined op)
 * and reused in a later state and inside a cold if, exercising orig_srcs
 * preservation across in-place rewrites. */
static void
test_outline_bindless_image_handle(const nir_shader *lib,
                                   const struct target_spec *targets,
                                   unsigned num_targets)
{
   for (unsigned ti = 0; ti < num_targets; ++ti) {
      const struct target_spec *t = &targets[ti];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_outline_bindless_image");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *dyn_off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 5);
      nir_def *dyn_off2 = nir_iadd_imm(&b, dyn_off, 32);
      nir_def *img_h = nir_bindless_image_agx(&b, dyn_off, .desc_set = 0);

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lod0 = nir_imm_intN_t(&b, 0, 16);
      nir_def *coord = nir_vec4(&b, lane, zero, zero, zero);
      nir_def *loaded = nir_bindless_image_load(
         &b, 4, 32, img_h, coord, zero, lod0,
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .dest_type = nir_type_float32);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *acc = nir_fadd(&b, a, c);
      b.fp_math_ctrl = nir_fp_fast_math;
      /* Define a second bindless_image_agx in state 1 (using state-0 dyn_off2)
       * and reuse it in a later state after further outlined ops. */
      nir_def *img_h2 = nir_bindless_image_agx(&b, dyn_off2, .desc_set = 0);
      nir_def *loaded2 = nir_bindless_image_load(
         &b, 4, 32, img_h2, coord, zero, lod0,
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .dest_type = nir_type_float32);

      acc = emit_outlined_fadd64_chain(&b, base, acc, 4);

      nir_def *f = nir_f2f32(&b, acc);
      nir_def *out_val = nir_fadd(&b, nir_fadd(&b, loaded, loaded2),
                                  nir_vec4(&b, f, f, f, f));
      nir_bindless_image_store(
         &b, img_h, coord, zero, out_val, lod0,
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .src_type = nir_type_float32);

      /* Also reuse img_h2 inside a cold if subtree in the same late state. */
      nir_push_if(&b, nir_ine_imm(&b, lane, 0));
      {
         nir_bindless_image_store(
            &b, img_h2, coord, zero, out_val, lod0,
            .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
            .src_type = nir_type_float32);
      }
      nir_pop_if(&b, NULL);

      preprocess_for_target(b.shader, t);
      CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
      CHECK(!hk_nir_uses_float64(b.shader));
      nir_validate_shader(b.shader, "fp64_outline_bindless_image");
      CHECK(has_outlined_sm_loop(b.shader));

      /* Every image op must directly consume bindless_image_agx (no phi). */
      unsigned img_ops = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load &&
                intr->intrinsic != nir_intrinsic_bindless_image_store)
               continue;
            nir_intrinsic_instr *h = nir_src_as_intrinsic(intr->src[0]);
            CHECK(h != NULL && h->intrinsic == nir_intrinsic_bindless_image_agx);
            img_ops++;
         }
      }
      CHECK(img_ops == 4);

      lower_bindless_for_target_compile(b.shader, t);

      struct agx_shader_key key = {0};
      key.dev.chip = t->chip;
      key.dev.encoding = t->enc;
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.info.binary_size > 0);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* Regression test: a single bindless_image_agx texture handle and a single
 * bindless_sampler_agx sampler handle shared across texture reads separated by
 * >= 4 outlined 64-bit fadd ops must stay direct intrinsics (never phis) and
 * compile cleanly across AGX2, AGX3B, and AGX3C. */
static void
test_outline_bindless_sampler_handle(const nir_shader *lib,
                                     const struct target_spec *targets,
                                     unsigned num_targets)
{
   for (unsigned ti = 0; ti < num_targets; ++ti) {
      const struct target_spec *t = &targets[ti];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_outline_bindless_sampler");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);

      nir_def *tex_off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 5);
      nir_def *smp_off = nir_iadd_imm(&b, tex_off, 64);
      nir_def *smp_idx = nir_u2u16(&b, nir_iand_imm(&b, lane, 7));

      nir_def *tex_h = nir_bindless_image_agx(&b, tex_off, .desc_set = 0);
      nir_def *smp_h = nir_bindless_sampler_agx(&b, smp_off, smp_idx, .desc_set = 0);

      nir_def *coord0 = nir_vec2(&b, nir_u2f32(&b, lane), nir_imm_float(&b, 0.25f));
      nir_def *t0 = emit_tex_txl_2d(&b, tex_h, smp_h, coord0, nir_imm_float(&b, 0.0f));

      nir_def *acc = emit_outlined_fadd64_chain(&b, base, nir_fadd(&b, a, c), 4);

      nir_def *coord1 = nir_vec2(&b, nir_f2f32(&b, acc), nir_imm_float(&b, 0.75f));
      nir_def *t1 = emit_tex_txl_2d(&b, tex_h, smp_h, coord1, nir_imm_float(&b, 0.0f));

      nir_def *sum = nir_fadd(&b, t0, t1);
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 32), .write_mask = 0xf,
                       .align_mul = 16);

      preprocess_for_target(b.shader, t);
      CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
      CHECK(!hk_nir_uses_float64(b.shader));
      nir_validate_shader(b.shader, "fp64_outline_bindless_sampler");
      CHECK(has_outlined_sm_loop(b.shader));

      unsigned tex_ops = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
            CHECK(th >= 0 && sh >= 0);
            nir_intrinsic_instr *ti_intr = nir_src_as_intrinsic(tex->src[th].src);
            nir_intrinsic_instr *si_intr = nir_src_as_intrinsic(tex->src[sh].src);
            CHECK(ti_intr != NULL &&
                  ti_intr->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(si_intr != NULL &&
                  si_intr->intrinsic == nir_intrinsic_bindless_sampler_agx);
            tex_ops++;
         }
      }
      CHECK(tex_ops == 2);

      lower_bindless_for_target_compile(b.shader, t);

      struct agx_shader_key key = {0};
      key.dev.chip = t->chip;
      key.dev.encoding = t->enc;
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.info.binary_size > 0);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* Regression test: nested remat-with-sources intrinsics
 * (hk_border_sampler_agx inside bindless_sampler_agx, and
 * load_from_texture_handle_agx consuming bindless_image_agx) stay directly
 * chased across >= 4 outlined 64-bit fadd ops. */
static void
test_outline_nested_border_sampler_and_handle_addr(const nir_shader *lib)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_outline_nested_border");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
   nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);

   nir_def *tex_off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 3), 5);
   nir_def *smp_off = nir_iadd_imm(&b, tex_off, 64);
   nir_def *native_idx = nir_u2u16(&b, nir_iand_imm(&b, lane, 7));
   nir_def *clamp_field = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16), .align_mul = 4);
   nir_def *alt_white = nir_iadd_imm(&b, native_idx, 1);

   nir_def *border = nir_hk_border_sampler_agx(&b, native_idx, clamp_field, alt_white);
   nir_def *tex_h = nir_bindless_image_agx(&b, tex_off, .desc_set = 0);
   nir_def *smp_h = nir_bindless_sampler_agx(&b, smp_off, border, .desc_set = 0);
   nir_def *desc_addr = nir_load_from_texture_handle_agx(&b, tex_h);

   nir_def *coord0 = nir_vec2(&b, nir_u2f32(&b, lane), nir_imm_float(&b, 0.25f));
   nir_def *t0 = emit_tex_txl_2d(&b, tex_h, smp_h, coord0, nir_imm_float(&b, 0.0f));
   nir_def *w0 = nir_load_global_constant(&b, 1, 32, desc_addr, .align_mul = 4);

   nir_def *acc = emit_outlined_fadd64_chain(&b, base, nir_fadd(&b, a, c), 4);

   nir_def *coord1 = nir_vec2(&b, nir_f2f32(&b, acc), nir_imm_float(&b, 0.75f));
   nir_def *t1 = emit_tex_txl_2d(&b, tex_h, smp_h, coord1, nir_imm_float(&b, 0.0f));
   nir_def *w1 = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, desc_addr, 4),
                                          .align_mul = 4);

   nir_def *sum = nir_fadd(&b, t0, t1);
   nir_store_global(&b, sum, nir_iadd_imm(&b, base, 32), .write_mask = 0xf,
                    .align_mul = 16);
   nir_store_global(&b, nir_iadd(&b, w0, w1), nir_iadd_imm(&b, base, 48),
                    .write_mask = 1, .align_mul = 4);

   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "fp64_outline_nested_border");
   CHECK(has_outlined_sm_loop(b.shader));

   unsigned tex_ops = 0;
   unsigned handle_addr_ops = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int th = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            int sh = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
            CHECK(th >= 0 && sh >= 0);
            nir_intrinsic_instr *ti = nir_src_as_intrinsic(tex->src[th].src);
            nir_intrinsic_instr *si = nir_src_as_intrinsic(tex->src[sh].src);
            CHECK(ti != NULL && ti->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(si != NULL && si->intrinsic == nir_intrinsic_bindless_sampler_agx);
            nir_intrinsic_instr *bi = nir_src_as_intrinsic(si->src[1]);
            CHECK(bi != NULL && bi->intrinsic == nir_intrinsic_hk_border_sampler_agx);
            tex_ops++;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
               nir_intrinsic_instr *hi = nir_src_as_intrinsic(intr->src[0]);
               CHECK(hi != NULL &&
                     hi->intrinsic == nir_intrinsic_bindless_image_agx);
               handle_addr_ops++;
            }
         }
      }
   }
   CHECK(tex_ops == 2);
   CHECK(handle_addr_ops == 2);
   ralloc_free(b.shader);
}

/* Regression test: fragment shader load_barycentric_pixel and
 * load_barycentric_at_offset (with a dynamic offset source) shared across
 * load_interpolated_input ops separated by >= 4 outlined 64-bit fadd ops
 * remain direct barycentric intrinsics and compile across AGX2/AGX3B/AGX3C. */
static void
test_outline_fragment_barycentric_handles(const nir_shader *lib,
                                          const struct target_spec *targets,
                                          unsigned num_targets)
{
   for (unsigned ti = 0; ti < num_targets; ++ti) {
      const struct target_spec *t = &targets[ti];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fp64_outline_barycentric");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *off = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, base, 16), .align_mul = 8);

      nir_def *bary_px = nir_load_barycentric_pixel(
         &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *bary_off = nir_load_barycentric_at_offset(
         &b, 32, off, .interp_mode = INTERP_MODE_SMOOTH);

      nir_def *v0 = nir_load_interpolated_input(
         &b, 4, 32, bary_px, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .io_semantics.location = VARYING_SLOT_VAR0, .io_semantics.num_slots = 1);
      nir_def *v1 = nir_load_interpolated_input(
         &b, 4, 32, bary_off, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .io_semantics.location = VARYING_SLOT_VAR1, .io_semantics.num_slots = 1);

      nir_def *acc = emit_outlined_fadd64_chain(&b, base, nir_fadd(&b, a, c), 4);

      nir_def *v2 = nir_load_interpolated_input(
         &b, 4, 32, bary_px, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .io_semantics.location = VARYING_SLOT_VAR2, .io_semantics.num_slots = 1);
      nir_def *v3 = nir_load_interpolated_input(
         &b, 4, 32, bary_off, nir_imm_int(&b, 0), .base = 0, .component = 0,
         .io_semantics.location = VARYING_SLOT_VAR3, .io_semantics.num_slots = 1);

      nir_def *f = nir_f2f32(&b, acc);
      nir_def *colour = nir_fadd(&b, nir_fadd(&b, v0, v1),
                                 nir_fadd(&b, nir_fadd(&b, v2, v3),
                                          nir_vec4(&b, f, f, f, f)));
      nir_store_local_pixel_agx(&b, colour, nir_imm_intN_t(&b, 0xFF, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf, .format = PIPE_FORMAT_R32_UINT);
      b.shader->info.inputs_read =
         BITFIELD64_BIT(VARYING_SLOT_VAR0) | BITFIELD64_BIT(VARYING_SLOT_VAR1) |
         BITFIELD64_BIT(VARYING_SLOT_VAR2) | BITFIELD64_BIT(VARYING_SLOT_VAR3);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      preprocess_for_target(b.shader, t);
      CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
      CHECK(!hk_nir_uses_float64(b.shader));
      nir_validate_shader(b.shader, "fp64_outline_barycentric");
      CHECK(has_outlined_sm_loop(b.shader));

      unsigned interp_ops = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
               continue;
            nir_intrinsic_instr *bi = nir_src_as_intrinsic(intr->src[0]);
            CHECK(bi != NULL && nir_intrinsic_is_load_barycentric(bi->intrinsic));
            interp_ops++;
         }
      }
      CHECK(interp_ops == 4);

      agx_nir_lower_interpolation(b.shader, false);
      nir_validate_shader(b.shader, "fp64_outline_barycentric_post_interp");

      struct agx_shader_key key = {0};
      key.dev.chip = t->chip;
      key.dev.encoding = t->enc;
      struct agx_shader_part out = {0};
      CHECK(agx_compile_shader_nir(b.shader, &key, &out));
      CHECK(out.info.binary_size > 0);
      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* Regression test: a deref chain defined in a middle state (after an outlined
 * op) with a cross-state dynamic index from state 0 and reused in a later state
 * must not read mutated in-place sources during Pass 3 rematerialization. */
static void
test_outline_midstate_deref(const nir_shader *lib)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_outline_midstate_deref");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_variable *shared_arr = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 32, 4),
      "sarr");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *idx = nir_iand_imm(&b, nir_iadd_imm(&b, lane, 1), 31);
   nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
   nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);

   b.fp_math_ctrl = nir_fp_exact;
   nir_def *acc = nir_fadd(&b, a, c);
   b.fp_math_ctrl = nir_fp_fast_math;

   /* Defined in state 1 using state-0 idx, then reused in state 5. */
   nir_deref_instr *d = nir_build_deref_array(
      &b, nir_build_deref_var(&b, shared_arr), idx);
   nir_def *v0 = nir_load_deref(&b, d);

   acc = emit_outlined_fadd64_chain(&b, base, acc, 4);

   nir_store_deref(&b, d, nir_iadd(&b, v0, nir_f2u32(&b, acc)), 1);

   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "fp64_outline_midstate_deref");
   CHECK(has_outlined_sm_loop(b.shader));
   ralloc_free(b.shader);
}

/* Whether the shader's only @op is at the top level of main. The outliner moves
 * the whole body into its state-machine loop. */
static bool
intrinsic_at_top_level(nir_function_impl *impl, nir_intrinsic_op op)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return block->cf_node.parent->type == nir_cf_node_function;
      }
   }
   CHECK(!"intrinsic not found");
   return false;
}

/* Barriers inside control flow that wait for the whole workgroup. Lanes that
 * pad a small workgroup never reach them. */
static unsigned
count_nested_workgroup_waits(nir_function_impl *impl)
{
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      if (block->cf_node.parent->type == nir_cf_node_function)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr)) >=
                SCOPE_WORKGROUP)
            n++;
      }
   }
   return n;
}

/* Every chip that a driver runs on. */
#define foreach_driven_chip(chip)                                              \
   for (enum agx_chip chip = 0; chip < AGX_CHIP_UNKNOWN; ++chip)               \
      if (agx_chip_info(chip)->path != AGX_CHIP_PATH_NONE)

static void
compile_for_chip(nir_shader *nir, enum agx_chip chip)
{
   struct agx_shader_key key = {0};
   agx_device_key_set_target(&key.dev, chip);
   const struct target_spec t = {
      agx_chip_info(chip)->name, chip, key.dev.encoding
   };
   preprocess_for_target(nir, &t);

   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(nir, &key, &out)) {
      fprintf(stderr, "%s does not compile for %s\n", nir->info.name, t.name);
      abort();
   }
   CHECK(out.info.binary_size > 0);
   free(out.binary);
}

/* The M5 mesh lowering reads the shape of the API body, so a mesh shader with
 * enough FP64 math to outline must still lower. */

/* An empty point mesh, which is what dEQP-VK.subgroups.*.mesh.*double* draws. */
static void
test_outline_m5_empty_mesh(const nir_shader *lib)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "outline_m5_empty_mesh");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_POINTS;
   b.shader->info.mesh.max_vertices_out = 1;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.io_lowered = true;

   nir_def *base = nir_imm_int64(&b, 0x2000000);
   nir_def *x = nir_load_global(&b, 1, 64, base);
   for (unsigned i = 1; i < 7; ++i)
      x = nir_fadd(&b, x, nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8 * i)));
   nir_store_global(&b, x, nir_iadd_imm(&b, base, 64), .write_mask = 1);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0), nir_undef(&b, 1, 32));

   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!intrinsic_at_top_level(
      b.impl, nir_intrinsic_set_vertex_and_primitive_count));
   CHECK(agx_nir_m5_canonicalize_empty_mesh(b.shader));
   CHECK(agx_nir_lower_m5_mesh_triangle_probe(b.shader));
   nir_validate_shader(b.shader, "outline_m5_empty_mesh lowered");
   ralloc_free(b.shader);
}

static void
store_m5_test_triangle(nir_builder *b, nir_def *lane, nir_def *depth)
{
   nir_def *pos = nir_vec4(b, nir_u2f32(b, lane), nir_imm_float(b, 1), depth,
                           nir_imm_float(b, 1));
   nir_store_per_vertex_output(b, pos, lane, nir_imm_int(b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_primitive_output(b, nir_imm_ivec3(b, 0, 1, 2),
      nir_imm_int(b, 0), nir_imm_int(b, 0), .write_mask = 0x7,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
}

/* A triangle written on both sides of a top-level barrier. The outliner moves
 * the barrier into its loop whatever the workgroup size. Both mesh lowerings
 * pad a workgroup smaller than its vertex count, at most 32, with lanes that
 * skip the loop, so there the barrier must not wait for them. */
static void
test_outline_mesh_barrier(const nir_shader *lib, unsigned threads,
                          unsigned vertices)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "outline_mesh_barrier %u/%u", threads,
      vertices);
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.mesh.max_vertices_out = vertices;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES;
   b.shader->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;
   b.shader->info.io_lowered = true;

   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *vertex = nir_umod_imm(&b, lane, 3);
   nir_def *base = nir_imm_int64(&b, 0x2000000);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_undef(&b, 1, 32));
   nir_def *x = nir_load_global(&b, 1, 64, base);
   for (unsigned i = 1; i < 7; ++i) {
      x = nir_fadd(&b, x, nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8 * i)));
      if (i == 3) {
         store_m5_test_triangle(&b, vertex, nir_f2f32(&b, x));
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }
   }
   store_m5_test_triangle(&b, vertex, nir_f2f32(&b, x));

   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(has_outlined_sm_loop(b.shader));
   CHECK(count_nested_workgroup_waits(b.impl) == 1);

   foreach_driven_chip(chip) {
      const bool m5 = agx_chip_info(chip)->path == AGX_CHIP_PATH_HAL300;
      if (!m5 && !agx_chip_gen1_mesh(chip))
         continue;

      nir_shader *nir = nir_shader_clone(NULL, b.shader);
      if (m5) {
         CHECK(agx_nir_lower_m5_mesh_triangle_probe(nir));
      } else {
         struct agx_m5_mesh_varyings varyings;
         CHECK(agx_gen1_mesh_gather_varyings(nir, &varyings, 0));
         CHECK(agx_nir_lower_gen1_mesh(nir, &varyings));
      }
      CHECK(count_nested_workgroup_waits(nir_shader_get_entrypoint(nir)) ==
            (threads < vertices ? 0 : 1));
      nir_validate_shader(nir, "outline_mesh_barrier lowered");
      compile_for_chip(nir, chip);
      ralloc_free(nir);
   }
   ralloc_free(b.shader);
}

/* Turn a task into a compute kernel, as chips without a native task stage run
 * it (hk_g17p_lower_task_kernel()). */
static bool
lower_task_to_kernel(nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   const uint64_t entry = 0x3000000;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      nir_intrinsic_set_memory_modes(intr, nir_var_mem_global);
      return true;
   case nir_intrinsic_store_task_payload:
      nir_store_global(b, intr->src[0].ssa,
                       nir_iadd_imm(b, nir_u2u64(b, intr->src[1].ssa), entry),
                       .write_mask = 1, .align_mul = 4);
      break;
   case nir_intrinsic_launch_mesh_workgroups:
      nir_store_global(b, intr->src[0].ssa, nir_imm_int64(b, entry + 16),
                       .write_mask = 0x7, .align_mul = 16);
      break;
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/* A task that writes its payload on both sides of a top-level barrier. The
 * outliner moves the barrier into its loop whatever the workgroup size. The M5
 * object lowering pads a workgroup smaller than three lanes with lanes that
 * skip the loop, so there the barrier must not wait for them. */
static void
test_outline_task_barrier(const nir_shader *lib, unsigned threads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "outline_task_barrier %u", threads);
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = 16;
   b.shader->info.io_lowered = true;

   nir_def *base = nir_imm_int64(&b, 0x2000000);
   nir_def *x = nir_load_global(&b, 1, 64, base);
   for (unsigned i = 1; i < 7; ++i) {
      x = nir_fadd(&b, x, nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8 * i)));
      if (i == 3) {
         nir_store_task_payload(&b, nir_f2f32(&b, x), nir_imm_int(&b, 0),
                                .base = 0, .write_mask = 1, .align_mul = 4);
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_task_payload);
      }
   }
   nir_store_task_payload(&b, nir_f2f32(&b, x), nir_imm_int(&b, 4),
                          .base = 0, .write_mask = 1, .align_mul = 4);
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1),
                              .base = 0, .range = 16);

   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(has_outlined_sm_loop(b.shader));
   CHECK(count_nested_workgroup_waits(b.impl) == 1);

   foreach_driven_chip(chip) {
      nir_shader *nir = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      if (agx_chip_info(chip)->path == AGX_CHIP_PATH_HAL300) {
         CHECK(agx_nir_lower_m5_task(nir, 16384, false));
         CHECK(count_nested_workgroup_waits(impl) == (threads < 3 ? 0 : 1));
      } else {
         nir_shader_intrinsics_pass(nir, lower_task_to_kernel,
                                    nir_metadata_control_flow, NULL);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      }
      nir_validate_shader(nir, "outline_task_barrier lowered");
      compile_for_chip(nir, chip);
      ralloc_free(nir);
   }
   ralloc_free(b.shader);
}

static unsigned
count_output_stores(nir_block *block)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      n += instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output;
   }
   return n;
}

static bool
drop_user_output(UNUSED nir_builder *b, nir_intrinsic_instr *intr,
                 UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_uvs_index_to_preamble(nir_builder *b, nir_intrinsic_instr *intr,
                            UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_uvs_index_agx)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 16,
      .base = 32 + nir_intrinsic_io_semantics(intr).location));
   return true;
}

/* Each output value of build_vertex_outputs() depends on a preamble word of its
 * own, its tag. A value that both sides of a branch compute has two. The four
 * inputs of that branch have tags as well, and so has the word that the write
 * mask of a store leaves out. */
enum output_tag {
   TAG_POS = 0,
   TAG_WORD = 3,
   TAG_THEN = 5,
   TAG_ELSE = 6,
   TAG_DOUBLE = 7,
   TAG_INPUT = 15,
   TAG_UNWRITTEN = 19,
   TAG_COUNT = 20,
};
#define TAG_PREAMBLE_BASE 16
#define NUM_USER_OUTPUTS 6

static nir_def *
add_tag(nir_builder *b, nir_def *value, unsigned tag)
{
   nir_def *word =
      nir_load_preamble(b, 1, 32, .base = TAG_PREAMBLE_BASE + 2 * tag);
   return nir_iadd(b, value, nir_u2u64(b, word));
}

static nir_def *
load_tagged(nir_builder *b, nir_def *addr, unsigned bit_size, unsigned tag)
{
   return nir_load_global(b, 1, bit_size, add_tag(b, addr, tag),
                          .align_mul = bit_size / 8);
}

/* The BITFIELD_BIT()s of the tags of a component, with the numbers of
 * build_vertex_outputs(). The last one of the position is a constant. */
static unsigned
output_tags(unsigned slot, unsigned c)
{
   switch (slot) {
   case VARYING_SLOT_POS:
      return c < 3 ? BITFIELD_BIT(TAG_POS + c) : 0;
   case VARYING_SLOT_VAR0:
      return BITFIELD_BIT(TAG_WORD + c / 2);
   case VARYING_SLOT_VAR1:
      return BITFIELD_BIT(TAG_THEN) | BITFIELD_BIT(TAG_ELSE);
   default:
      return BITFIELD_BIT(TAG_DOUBLE + 2 * (slot - VARYING_SLOT_VAR2) + c / 2);
   }
}

/* Store value as nir_lower_io() does, which splits a double at the store. Every
 * second slot has the other two instructions that split one. */
static nir_intrinsic_instr *
store_vertex_output(nir_builder *b, unsigned slot, nir_def *value)
{
   const bool is_pos = slot == VARYING_SLOT_POS;
   if (value->bit_size == 64 && (slot & 1)) {
      const unsigned num_halves = 2 * value->num_components;
      nir_def *halves[4];
      for (unsigned c = 0; c < num_halves; ++c) {
         nir_def *whole = nir_channel(b, value, c / 2);
         halves[c] = c & 1 ? nir_unpack_64_2x32_split_y(b, whole)
                           : nir_unpack_64_2x32_split_x(b, whole);
      }
      value = nir_vec(b, halves, num_halves);
   } else {
      value = nir_bitcast_vector(b, value, 32);
   }
   return nir_store_output(b, value,
      nir_imm_int(b, is_pos ? 0 : slot - VARYING_SLOT_VAR0),
      .write_mask = nir_component_mask(value->num_components),
      .src_type = is_pos ? nir_type_float32 : nir_type_uint32,
      .io_semantics = {.location = is_pos ? slot : VARYING_SLOT_VAR0,
                       .num_slots = is_pos ? 1 : NUM_USER_OUTPUTS});
}

/* A shader that writes its position, two words that it loads before the 64-bit
 * math, a double that both sides of a branch compute, and two dvec4. The math
 * reads every double but the last one again. */
static nir_shader *
build_vertex_outputs(mesa_shader_stage stage, bool nested_store)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "outline_vertex_outputs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, NUM_USER_OUTPUTS);

   nir_def *vertex = nir_load_vertex_id(&b);
   nir_def *addr = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 8),
                            nir_u2u64(&b, nir_ishl_imm(&b, vertex, 6)));
   nir_def *words[TAG_THEN];
   for (unsigned tag = 0; tag < ARRAY_SIZE(words); ++tag)
      words[tag] = load_tagged(&b, addr, 32, tag);
   nir_def *unwritten = load_tagged(&b, addr, 32, TAG_UNWRITTEN);
   nir_def *in = nir_load_global(&b, 1, 64, addr, .align_mul = 8);

   b.fp_math_ctrl = nir_fp_exact;
   nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, vertex, 1));
   nir_def *lhs = load_tagged(&b, addr, 64, TAG_INPUT);
   nir_def *rhs = load_tagged(&b, addr, 64, TAG_INPUT + 1);
   nir_def *sum = add_tag(&b, nir_fadd(&b, lhs, rhs), TAG_THEN);
   nir_push_else(&b, nif);
   lhs = load_tagged(&b, addr, 64, TAG_INPUT + 2);
   rhs = load_tagged(&b, addr, 64, TAG_INPUT + 3);
   nir_def *product = add_tag(&b, nir_fmul(&b, lhs, rhs), TAG_ELSE);
   nir_pop_if(&b, nif);
   nir_def *branch = nir_if_phi(&b, sum, product);

   nir_def *doubles[8];
   for (unsigned i = 0; i < ARRAY_SIZE(doubles); ++i) {
      nir_def *prev = i ? doubles[i - 1] : branch;
      doubles[i] = add_tag(&b, nir_fadd(&b, prev, nir_fmul(&b, prev, in)),
                           TAG_DOUBLE + i);
   }

   store_vertex_output(&b, VARYING_SLOT_POS,
      nir_vec4(&b, words[TAG_POS], words[TAG_POS + 1], words[TAG_POS + 2],
               nir_imm_float(&b, 1.0f)));
   nir_intrinsic_instr *store = store_vertex_output(&b, VARYING_SLOT_VAR0,
      nir_vec3(&b, words[TAG_WORD], unwritten, words[TAG_WORD + 1]));
   nir_intrinsic_set_write_mask(store, 0x5);
   store_vertex_output(&b, VARYING_SLOT_VAR1, branch);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *pair = nir_vec(&b, &doubles[2 * i], 2);
      nif = NULL;
      if (nested_store && i == 3)
         nif = nir_push_if(&b, nir_ieq_imm(&b, vertex, 0));
      store_vertex_output(&b, VARYING_SLOT_VAR2 + i, pair);
      if (nif)
         nir_pop_if(&b, nif);
   }
   return b.shader;
}

/* The tags that src is made from, up to the next phi. */
static bool
gather_src_tags(nir_src *src, void *data)
{
   unsigned *tags = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->type == nir_instr_type_phi)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble) {
         const int offset = nir_intrinsic_base(intr) - TAG_PREAMBLE_BASE;
         if (offset >= 0)
            *tags |= BITFIELD_BIT(offset / 2);
      }
   }
   return nir_foreach_src(instr, gather_src_tags, tags);
}

static void
gather_tags(nir_scalar s, unsigned *tags)
{
   s = nir_scalar_chase_movs(s);
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_phi) {
      nir_foreach_src(instr, gather_src_tags, tags);
      return;
   }
   if (instr->pass_flags & BITFIELD_BIT(s.comp))
      return;
   instr->pass_flags |= BITFIELD_BIT(s.comp);
   nir_foreach_phi_src(src, nir_instr_as_phi(instr))
      gather_tags(nir_get_scalar(src->src.ssa, s.comp), tags);
}

/* The tags of the values that s can have. Look through the phis that take a
 * value out of the loop, but not into the 64-bit math, which all the values
 * share. */
static unsigned
value_tags(nir_shader *nir, nir_scalar s)
{
   unsigned tags = 0;
   nir_shader_clear_pass_flags(nir);
   gather_tags(s, &tags);
   return tags;
}

/* Each output of build_vertex_outputs() is stored once, with its own value. */
static void
check_output_values(nir_shader *nir)
{
   unsigned seen = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;

         CHECK(nir_src_is_const(intr->src[1]));
         const unsigned slot = nir_intrinsic_io_semantics(intr).location +
                               nir_src_as_uint(intr->src[1]);
         const bool is_pos = slot == VARYING_SLOT_POS;
         const unsigned n =
            is_pos ? NUM_USER_OUTPUTS : slot - VARYING_SLOT_VAR0;
         CHECK(is_pos || n < NUM_USER_OUTPUTS);
         u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
            const unsigned c = nir_intrinsic_component(intr) + i;
            nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, i);
            CHECK(!(seen & BITFIELD_BIT(4 * n + c)));
            seen |= BITFIELD_BIT(4 * n + c);
            CHECK(!is_pos || c != 3 ||
                  (nir_scalar_is_const(s) && nir_scalar_as_float(s) == 1.0));
            /* Only a double is an ALU result: it is split at its store. */
            const bool is_double = !is_pos && n > 0;
            CHECK(nir_scalar_is_alu(s) == is_double);
            if (is_double) {
               const nir_op op = nir_scalar_alu_op(s);
               CHECK(op == (c & 1 ? nir_op_unpack_64_2x32_split_y
                                  : nir_op_unpack_64_2x32_split_x) ||
                     (op == nir_op_unpack_64_2x32 && s.comp == (c & 1)));
               s = nir_scalar_chase_alu_src(s, 0);
            }
            CHECK(value_tags(nir, s) == output_tags(slot, c));
         }
      }
   }
   CHECK(seen == 0xfffff35);
}

/* A register of the loop is a phi of its first block. Each output value has to
 * be in one word of them, or in two if it is a double: not a second time for
 * the halves that are stored, nor for the place where main stored it. The word
 * that is not written has to be in none. */
static void
check_held_outputs(nir_shader *nir, nir_loop *loop)
{
   unsigned held[TAG_COUNT] = {0};
   nir_foreach_phi(phi, nir_loop_first_block(loop)) {
      for (unsigned c = 0; c < phi->def.num_components; ++c) {
         const unsigned tags = value_tags(nir, nir_get_scalar(&phi->def, c));
         /* The two operands of the 64-bit math are such phis too. Each has the
          * tag of an input from both sides of the branch, whatever else it
          * can be, so it never counts as an output. */
         if (util_is_power_of_two_nonzero(tags) ||
             tags == output_tags(VARYING_SLOT_VAR1, 0))
            held[ffs(tags) - 1] += phi->def.bit_size / 32;
      }
   }
   for (unsigned tag = 0; tag < TAG_COUNT; ++tag) {
      const bool is_double = tag == TAG_THEN ||
                             (tag >= TAG_DOUBLE && tag < TAG_INPUT);
      CHECK(held[tag] == (tag < TAG_THEN ? 1 : is_double ? 2 : 0));
   }
}

/* Compile what test_outline_vertex_outputs() lowered as hk_lower_hw_vs() does,
 * with the interpolation of the fragment shader known (linked) or not. Without
 * user_outputs only the position is left, as in front of a geometry shader. */
static void
compile_vertex_outputs(const nir_shader *lowered, enum agx_chip chip,
                       bool linked, bool user_outputs)
{
   struct agx_shader_key key = {.has_scratch = true, .max_scratch_B = 8192};
   agx_device_key_set_target(&key.dev, chip);
   nir_shader *nir = nir_shader_clone(NULL, lowered);

   if (!user_outputs) {
      nir_shader_intrinsics_pass(nir, drop_user_output,
                                 nir_metadata_control_flow, NULL);
      nir->info.outputs_written = VARYING_BIT_POS;
   }
   nir->info.stage = MESA_SHADER_VERTEX;
   memset(&nir->info.vs, 0, sizeof(nir->info.vs));
   nir->info.known_interpolation_qualifiers = linked;
   agx_nir_lower_default_layer(nir);
   struct agx_unlinked_uvs_layout uvs = {0};
   agx_nir_lower_uvs(nir, &uvs, true, agx_chip_relocatable_uvs(chip), -1);
   nir_shader_intrinsics_pass(nir, lower_uvs_index_to_preamble,
                              nir_metadata_control_flow, NULL);
   nir_validate_shader(nir, "outline_vertex_outputs lowered");

   if (uvs.relocatable) {
      key.g17p_uvs_reloc_base = uvs.group_offs[UVS_VARYINGS];
      key.g17p_uvs_reloc_size = uvs.user_size;
   }
   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(nir, &key, &out)) {
      fprintf(stderr, "%s linked=%u user=%u does not compile for %s\n",
              nir->info.name, linked, user_outputs, agx_chip_info(chip)->name);
      abort();
   }
   CHECK(out.info.binary_size > 0);
   free(out.binary);
   ralloc_free(nir);
}

/* The outliner moves main into its loop, but the outputs have to stay behind
 * it: chips with the AGX3B encoding refuse a vertex program that writes them
 * anywhere else (mesa#3829). */
static void
test_outline_vertex_outputs(const nir_shader *lib, enum agx_chip chip,
                            mesa_shader_stage stage)
{
   const struct target_spec t = {
      agx_chip_info(chip)->name, chip, AGX_ISA_ENCODING_AGX3B
   };
   nir_shader *nir = build_vertex_outputs(stage, false);
   preprocess_for_target(nir, &t);
   CHECK(hk_nir_lower_softfloat64_with_lib(nir, lib));
   nir_validate_shader(nir, "outline_vertex_outputs");
   nir_loop *loop = find_outlined_sm_loop(nir);
   CHECK(loop != NULL);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      CHECK(block == nir_impl_last_block(impl) ||
            count_output_stores(block) == 0);
   }
   check_output_values(nir);
   check_held_outputs(nir, loop);

   /* Both stages are the same vertex program from here on. */
   if (stage == MESA_SHADER_TESS_EVAL) {
      compile_vertex_outputs(nir, chip, false, true);
      compile_vertex_outputs(nir, chip, true, true);
      compile_vertex_outputs(nir, chip, false, false);
   }
   ralloc_free(nir);
}

/* A store inside a branch cannot go behind the loop. Then all of them stay in
 * main, in their order. */
static void
test_outline_nested_output(const nir_shader *lib)
{
   nir_shader *nir = build_vertex_outputs(MESA_SHADER_VERTEX, true);
   CHECK(hk_nir_lower_softfloat64_with_lib(nir, lib));
   nir_validate_shader(nir, "outline_nested_output");
   CHECK(has_outlined_sm_loop(nir));
   CHECK(count_output_stores(
            nir_impl_last_block(nir_shader_get_entrypoint(nir))) == 0);
   check_output_values(nir);
   ralloc_free(nir);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   nir_shader *lib = hk_create_softfloat64_shader();
   CHECK(lib != NULL);

   static const struct target_spec targets[] = {
      {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };

   test_non_fp64_fast_path(lib);
   test_f64_to_f16_single_rounding(lib);
   test_f64_to_f32_rtz(lib);
   test_f64_ftz_conversions(lib);
   test_subgroup_loop_preserved_before_preprocess(lib);
   test_clustered_rt_compile(lib, nir_op_fadd, 4);
   test_clustered_rt_compile(lib, nir_op_fmul, 3);
   test_clustered_vector_shared_loop(lib);
   test_outline_control_flow_edges(lib);
   test_outline_multistage_dispatcher(lib);
   test_outline_bindless_image_handle(lib, targets, ARRAY_SIZE(targets));
   test_outline_bindless_sampler_handle(lib, targets, ARRAY_SIZE(targets));
   test_outline_nested_border_sampler_and_handle_addr(lib);
   test_outline_fragment_barycentric_handles(lib, targets, ARRAY_SIZE(targets));
   test_outline_midstate_deref(lib);
   test_outline_m5_empty_mesh(lib);
   test_outline_mesh_barrier(lib, 1, 3);
   test_outline_mesh_barrier(lib, 2, 3);
   test_outline_mesh_barrier(lib, 4, 3);
   test_outline_mesh_barrier(lib, 16, 32);
   test_outline_mesh_barrier(lib, 31, 32);
   test_outline_mesh_barrier(lib, 32, 32);
   test_outline_task_barrier(lib, 1);
   test_outline_task_barrier(lib, 2);
   test_outline_task_barrier(lib, 3);
   test_outline_task_barrier(lib, 16);
   /* Unlinked, M3 and M4 look up the place of an output at run time. A18 Pro,
    * M4 Pro and M4 Max have a constant that linking changes. */
   static const enum agx_chip agx3b_chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P};
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_chips); ++i) {
      test_outline_vertex_outputs(lib, agx3b_chips[i], MESA_SHADER_TESS_EVAL);
      test_outline_vertex_outputs(lib, agx3b_chips[i], MESA_SHADER_VERTEX);
   }
   test_outline_nested_output(lib);

   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i)
      test_full_ops_and_compile(lib, &targets[i], targets[i].chip == AGX_CHIP_G17P);

   ralloc_free(lib);
   glsl_type_singleton_decref();
   return 0;
}
