/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <gtest/gtest.h>
#include "agx3_compose/agx3_decode.h"
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_nir.h"
}

namespace {

const uint32_t values[] = {
   0x00000000, 0x80000000, /* +0, -0 */
   0x00000001, 0x80000001, /* smallest denormals */
   0x00000002, 0x80000002, /* distinct denormals of the same signs */
   0x3f800000, 0xbf800000, /* +1, -1 */
   0x7f800000, 0xff800000, /* infinities */
   0x7fc00000,             /* NaN */
};

bool
is_nan(uint32_t x)
{
   return (x & 0x7f800000u) == 0x7f800000u && (x & 0x007fffffu);
}

float
as_float(uint32_t x)
{
   float f;
   memcpy(&f, &x, 4);
   return f;
}

/* IEEE 754-2019 minimumNumber/maximumNumber: -0 < +0, a NaN loses. */
uint32_t
reference(uint32_t x, uint32_t y, bool is_max, bool ftz)
{
   if (ftz) {
      x = (x & 0x7f800000u) ? x : (x & 0x80000000u);
      y = (y & 0x7f800000u) ? y : (y & 0x80000000u);
   }
   if (is_nan(x))
      return y;
   if (is_nan(y))
      return x;
   if (as_float(x) == as_float(y)) {
      bool neg = is_max ? (x & y & 0x80000000u) : ((x | y) & 0x80000000u);
      return neg ? (x | 0x80000000u) : (x & 0x7fffffffu);
   }
   return (as_float(x) < as_float(y)) != is_max ? x : y;
}

unsigned
count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
      }
   }
   return n;
}

/* Lower fmin/fmax(x, y), or (y, x) if swap, with signed zeros preserved, then
 * fold it for x, y. */
uint32_t
lowered(uint32_t x, uint32_t y, bool is_max, bool ftz, bool constant_y,
        bool swap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "signed zero minmax");
   if (ftz) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   }
   nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *c = constant_y ? nir_imm_int(&b, y)
                           : agx_test_load_preamble(&b, 1, 32, 2);
   b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
   nir_def *s0 = swap ? c : a, *s1 = swap ? a : c;
   nir_def *out = is_max ? nir_fmax(&b, s0, s1) : nir_fmin(&b, s0, s1);
   agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
   EXPECT_EQ(count(b.shader, nir_op_fmin) + count(b.shader, nir_op_fmax), 0u);
   if (!constant_y) {
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 1u);
   } else if ((y & 0x7fffffffu) == 0) {
      EXPECT_EQ(count(b.shader, nir_op_bcsel) +
                   count(b.shader, nir_op_fmin_agx) +
                   count(b.shader, nir_op_fmax_agx),
                1u);
   }
   nir_validate_shader(b.shader, "signed zero minmax");

   b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
   nir_def_rewrite_uses(a, nir_imm_int(&b, x));
   if (!constant_y)
      nir_def_rewrite_uses(c, nir_imm_int(&b, y));
   nir_opt_constant_folding(b.shader);

   uint32_t result = ~0u;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_output) {
            nir_src *src = &nir_instr_as_intrinsic(instr)->src[0];
            EXPECT_TRUE(nir_src_is_const(*src));
            result = nir_src_as_uint(*src);
         }
      }
   }
   ralloc_free(b.shader);
   return result;
}

} // namespace

TEST(FminmaxSignedZero, MatchesIEEE)
{
   for (bool swap : {false, true}) {
   for (bool constant_y : {false, true}) {
   for (bool ftz : {false, true}) {
      for (bool is_max : {false, true}) {
         for (uint32_t x : values) {
            for (uint32_t y : values) {
               SCOPED_TRACE(testing::Message()
                            << std::hex << x << " " << y << " max " << is_max
                            << " ftz " << ftz << " const " << constant_y
                            << " swap " << swap);
               uint32_t expected = reference(x, y, is_max, ftz);
               uint32_t got = lowered(x, y, is_max, ftz, constant_y, swap);
               if (is_nan(expected))
                  EXPECT_TRUE(is_nan(got));
               else
                  EXPECT_EQ(got, expected);
            }
         }
      }
   }
   }
   }
}

namespace {

/* Source shapes whose classes the analysis knows. */
enum shape {
   SHAPE_ANY,     /* x */
   SHAPE_SAT,     /* fsat(x): [+0, 1], never NaN */
   SHAPE_NEG_SAT, /* -fsat(x): [-1, -0], never NaN */
   SHAPE_ABS,     /* |x|: no -0, but maybe NaN */
   SHAPE_COUNT,
};

nir_def *
build_shape(nir_builder *b, nir_def *x, enum shape shape)
{
   switch (shape) {
   case SHAPE_SAT:
      return nir_fsat(b, x);
   case SHAPE_NEG_SAT:
      return nir_fneg(b, nir_fsat(b, x));
   case SHAPE_ABS:
      return nir_fabs(b, x);
   default:
      return x;
   }
}

uint32_t
apply_shape(uint32_t x, enum shape shape)
{
   if (shape == SHAPE_ABS)
      return x & 0x7fffffffu;
   if (shape == SHAPE_ANY)
      return x;
   /* fsat keeps a positive denormal here: the folder does not flush. */
   uint32_t sat = is_nan(x) || (x >> 31) ? 0u
                  : x > 0x3f800000u      ? 0x3f800000u
                                         : x;
   return shape == SHAPE_NEG_SAT ? (sat | 0x80000000u) : sat;
}

/* Opposite-signed zeros cannot tie when neither operand can be +0 while the
 * other can be -0, so a bare commutative fmin_agx/fmax_agx is exact. */
bool
bare_op(enum shape a, enum shape b)
{
   const bool a_nonneg = a == SHAPE_SAT || a == SHAPE_ABS;
   const bool b_nonneg = b == SHAPE_SAT || b == SHAPE_ABS;
   return (a_nonneg && b_nonneg) || (a == SHAPE_NEG_SAT && b == SHAPE_NEG_SAT);
}

/* One select suffices if either source can be the one a tie returns. */
bool
one_select(enum shape a, enum shape b, bool is_max)
{
   if (is_max) {
      /* sat holds the +0 a tie needs. Two -sat have no +0 to miss. */
      return a == SHAPE_SAT || b == SHAPE_SAT ||
             (a == SHAPE_NEG_SAT && b == SHAPE_NEG_SAT);
   }
   /* -sat holds the -0 a tie needs. sat has no -0 to miss against a source
    * without one. |x| may be NaN, so sat must be the one returned. */
   return a == SHAPE_NEG_SAT || b == SHAPE_NEG_SAT ||
          (a == SHAPE_SAT && (b == SHAPE_SAT || b == SHAPE_ABS)) ||
          (a == SHAPE_ABS && b == SHAPE_SAT);
}

} // namespace

/* Where the classes of the sources order the zeros, one compare and select is
 * exact, whichever source has the known class. */
TEST(FminmaxSignedZero, KnownClassesNeedOneSelect)
{
   for (unsigned sa = 0; sa < SHAPE_COUNT; ++sa) {
      for (unsigned sb = 0; sb < SHAPE_COUNT; ++sb) {
         for (bool is_max : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "classed minmax");
            nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
            nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
            b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
            nir_def *s0 = build_shape(&b, x, (enum shape)sa);
            nir_def *s1 = build_shape(&b, y, (enum shape)sb);
            nir_def *out = is_max ? nir_fmax(&b, s0, s1) : nir_fmin(&b, s0, s1);
            agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                                  FRAG_RESULT_DATA0);

            SCOPED_TRACE(testing::Message()
                         << "shapes " << sa << " " << sb << " max " << is_max);
            ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
            nir_validate_shader(b.shader, "classed minmax");

            const bool bare = bare_op((enum shape)sa, (enum shape)sb);
            const bool one = !bare && one_select((enum shape)sa, (enum shape)sb, is_max);
            EXPECT_EQ(count(b.shader, nir_op_bcsel), bare ? 0u : 1u);
            EXPECT_EQ(count(b.shader, nir_op_flt), one ? 1u : 0u);
            EXPECT_EQ(count(b.shader, nir_op_feq), (bare || one) ? 0u : 1u);
            EXPECT_EQ(count(b.shader, nir_op_imax) +
                         count(b.shader, nir_op_imin),
                      (bare || one) ? 0u : 1u);
            EXPECT_EQ(count(b.shader, nir_op_fmax_agx) +
                         count(b.shader, nir_op_fmin_agx),
                      one ? 0u : 1u);

            for (uint32_t xv : values) {
               for (uint32_t yv : values) {
                  nir_shader *clone = nir_shader_clone(NULL, b.shader);
                  nir_function_impl *impl = nir_shader_get_entrypoint(clone);
                  nir_builder cb = nir_builder_at(nir_before_impl(impl));
                  uint32_t got = ~0u;
                  nir_foreach_block(block, impl) {
                     nir_foreach_instr_safe(instr, block) {
                        if (instr->type != nir_instr_type_intrinsic)
                           continue;
                        nir_intrinsic_instr *intr =
                           nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic == nir_intrinsic_load_preamble) {
                           nir_def_rewrite_uses(
                              &intr->def,
                              nir_imm_int(&cb,
                                          nir_intrinsic_base(intr) ? yv : xv));
                        }
                     }
                  }
                  nir_opt_constant_folding(clone);
                  nir_foreach_block(block, impl) {
                     nir_foreach_instr(instr, block) {
                        if (instr->type == nir_instr_type_intrinsic &&
                            nir_instr_as_intrinsic(instr)->intrinsic ==
                               nir_intrinsic_store_output) {
                           nir_src *src =
                              &nir_instr_as_intrinsic(instr)->src[0];
                           ASSERT_TRUE(nir_src_is_const(*src));
                           got = nir_src_as_uint(*src);
                        }
                     }
                  }
                  ralloc_free(clone);

                  const uint32_t expected =
                     reference(apply_shape(xv, (enum shape)sa),
                               apply_shape(yv, (enum shape)sb), is_max, false);
                  if (is_nan(expected))
                     EXPECT_TRUE(is_nan(got)) << std::hex << xv << " " << yv;
                  else
                     EXPECT_EQ(got, expected) << std::hex << xv << " " << yv;
               }
            }
            ralloc_free(b.shader);
         }
      }
   }
}

/* A tie with a nonzero constant is between identical bits: no tie select. */
TEST(FminmaxSignedZero, NonzeroConstantIsBare)
{
   for (bool is_max : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "constant minmax");
      nir_def *a = nir_fadd_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 1.0);
      b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
      nir_def *k = nir_imm_float(&b, is_max ? -1.0 : 1.0);
      nir_def *out = is_max ? nir_fmax(&b, a, k) : nir_fmin(&b, a, k);
      agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
      EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
      nir_validate_shader(b.shader, "constant minmax");
      ralloc_free(b.shader);
   }
}

/* Without signed-zero preservation the generic path is kept. */
TEST(FminmaxSignedZero, IgnoresNoSignedZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nsz minmax");
   b.fp_math_ctrl = 0;
   nir_def *out = nir_fmin(&b, agx_test_load_preamble(&b, 1, 32, 0),
                           agx_test_load_preamble(&b, 1, 32, 2));
   agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);
   EXPECT_FALSE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
   ralloc_free(b.shader);
}

/* When fp-class analysis proves opposite-signed zeros cannot tie (e.g.
 * |x| + 1.0 vs arbitrary y, or x*x vs y*y), lower_signed_zero emits a single
 * bare fmin_agx/fmax_agx. Opposite-signed non-zero-free operands (|x| vs -|y|)
 * can tie +0/-0 and must keep a tiebreak select. */
TEST(FminmaxSignedZero, OppositeZeroTieFreeIsBare)
{
   for (bool is_max : {false, true}) {
      /* Positive 1: (|x| + 1.0) cannot be any zero or subnormal. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "non-zero class bare");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
         nir_def *ge1 = nir_fadd_imm(&b, nir_fabs(&b, x), 1.0);
         nir_def *out = is_max ? nir_fmax(&b, ge1, y) : nir_fmin(&b, ge1, y);
         agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                               FRAG_RESULT_DATA0);
         ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx),
                   1u);
         EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
         nir_validate_shader(b.shader, "non-zero class bare");
         ralloc_free(b.shader);
      }

      /* Positive 2: x*x vs y*y can only produce +0, never -0. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "squares bare");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
         nir_def *xx = nir_fmul(&b, x, x);
         nir_def *yy = nir_fmul(&b, y, y);
         nir_def *out = is_max ? nir_fmax(&b, xx, yy) : nir_fmin(&b, xx, yy);
         agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                               FRAG_RESULT_DATA0);
         ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx),
                   1u);
         EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
         nir_validate_shader(b.shader, "squares bare");
         ralloc_free(b.shader);
      }

      /* Negative: |x| (+0 possible) vs -|y| (-0 possible) can tie +0/-0. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "opposite zero tie");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
         nir_def *pos = nir_fabs(&b, x);
         nir_def *neg = nir_fneg(&b, nir_fabs(&b, y));
         nir_def *out = is_max ? nir_fmax(&b, pos, neg) : nir_fmin(&b, pos, neg);
         agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                               FRAG_RESULT_DATA0);
         ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
         EXPECT_EQ(count(b.shader, nir_op_bcsel), 1u);
         nir_validate_shader(b.shader, "opposite zero tie");
         ralloc_free(b.shader);
      }
   }
}

static uint32_t
eval_fminmax_agx(uint32_t a, uint32_t b, bool is_max)
{
   if (is_nan(a))
      return b;
   if (is_nan(b))
      return a;
   float fa = as_float(a), fb = as_float(b);
   if (fa == fb)
      return b;
   return (is_max ? (fa > fb) : (fa < fb)) ? a : b;
}

TEST(FminmaxSignedZero, PushOutNegBitExactAndSquaring)
{
   /* Verify bit-exact equivalence of fmax_agx(-x, c) vs -fmin_agx(x, -c)
    * (and fmin_agx(-x, c) vs -fmax_agx(x, -c)) across all IEEE-754 special
    * values including ±0, denormals, ±inf, and NaN, in both operand orders. */
   for (bool is_max : {false, true}) {
      for (bool swap : {false, true}) {
         for (uint32_t x : values) {
            for (uint32_t c : values) {
               if (is_nan(c))
                  continue;
               uint32_t nx = x ^ 0x80000000u;
               uint32_t nc = c ^ 0x80000000u;
               uint32_t orig = swap ? eval_fminmax_agx(c, nx, is_max)
                                    : eval_fminmax_agx(nx, c, is_max);
               uint32_t flipped =
                  (swap ? eval_fminmax_agx(nc, x, !is_max)
                        : eval_fminmax_agx(x, nc, !is_max)) ^
                  0x80000000u;
               EXPECT_EQ(flipped, orig);
               /* When c == +0.0 and result is squared, keeping +0.0 directly
                * produces identical squared bits for every input. */
               if (c == 0x00000000u) {
                  uint32_t keep_z = swap ? eval_fminmax_agx(0, x, !is_max)
                                         : eval_fminmax_agx(x, 0, !is_max);
                  float sq_orig = as_float(orig) * as_float(orig);
                  float sq_new = as_float(keep_z) * as_float(keep_z);
                  uint32_t bo, bn;
                  memcpy(&bo, &sq_orig, 4);
                  memcpy(&bn, &sq_new, 4);
                  EXPECT_EQ(bn, bo);
               }
            }
         }
      }
   }

   /* Squaring fmax_agx(fneg(x), 0.0) cancels both negations and keeps +0.0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg square");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmax_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 0.0f));
      nir_def *sq = nir_fmul(&b, m, m);
      agx_test_store_output(&b, sq, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 0u);
      nir_validate_shader(b.shader, "fminmax neg square");
      ralloc_free(b.shader);
   }

   /* Every free-.neg consumer on AGX3C rewrites fmin_agx/fmax_agx and flips
    * the constant's sign bit (+0.0 -> -0.0, 1.0 -> -1.0). */
   const nir_op ops[] = {nir_op_fmul,        nir_op_ffma,   nir_op_fadd,
                         nir_op_frcp,        nir_op_fexp2,  nir_op_ffloor,
                         nir_op_fround_even, nir_op_ftrunc};
   for (nir_op op : ops) {
      for (bool is_max : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg fold");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         nir_def *c = nir_imm_float(&b, 0.0f);
         nir_def *m = is_max ? nir_fmax_agx(&b, nir_fneg(&b, x), c)
                             : nir_fmin_agx(&b, nir_fneg(&b, x), c);
         nir_def *out = nullptr;
         switch (op) {
         case nir_op_fmul: out = nir_fmul(&b, m, y); break;
         case nir_op_ffma: out = nir_ffma(&b, m, y, y); break;
         case nir_op_fadd: out = nir_fadd(&b, m, y); break;
         case nir_op_frcp: out = nir_frcp(&b, m); break;
         case nir_op_fexp2: out = nir_fexp2(&b, m); break;
         case nir_op_ffloor: out = nir_ffloor(&b, m); break;
         case nir_op_fround_even: out = nir_fround_even(&b, m); break;
         case nir_op_ftrunc: out = nir_ftrunc(&b, m); break;
         default: UNREACHABLE("unexpected");
         }
         agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                               FRAG_RESULT_DATA0);
         ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
         nir_opt_dce(b.shader);
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmin_agx : nir_op_fmax_agx),
                   1u);
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx),
                   0u);
         /* Check constant sign bit: fexp2 keeps +0.0; all others get -0.0. */
         uint32_t got_const = 0xdeadbeefu;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *a = nir_instr_as_alu(instr);
               if (a->op == nir_op_fmin_agx || a->op == nir_op_fmax_agx) {
                  nir_scalar sc =
                     nir_scalar_chase_alu_src(nir_get_scalar(&a->def, 0), 1);
                  ASSERT_TRUE(nir_scalar_is_const(sc));
                  got_const = nir_scalar_as_uint(sc);
               }
            }
         }
         EXPECT_EQ(got_const, op == nir_op_fexp2 ? 0x00000000u : 0x80000000u);
         nir_validate_shader(b.shader, "fminmax neg fold");
         ralloc_free(b.shader);
      }
   }

   /* Non-foldable consumer (e.g. direct store_output) must not rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg nofold");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmax_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 1.0f));
      agx_test_store_output(&b, m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      ralloc_free(b.shader);
   }

   /* In FP32 flush-to-zero mode, canceling fneg on -fmin_agx(-x, 1.0) would
    * return unflushed 0x00000001 instead of 0x00000000 for subnormal x. */
   {
      auto ftz = [](uint32_t bits) -> uint32_t {
         return ((bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0)
                   ? (bits & 0x80000000u)
                   : bits;
      };
      const uint32_t sub = 0x00000001u;
      const uint32_t one = 0x3f800000u;
      const uint32_t neg_one = 0xbf800000u;
      const uint32_t orig_bits =
         ftz(eval_fminmax_agx(ftz(sub) ^ 0x80000000u, one, false)) ^
         0x80000000u;
      const uint32_t bad_bits = eval_fminmax_agx(sub, neg_one, true);
      EXPECT_EQ(orig_bits, 0x00000000u);
      EXPECT_EQ(bad_bits, 0x00000001u);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg ftz");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmin_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 1.0f));
      nir_def *neg_m = nir_fneg(&b, m);
      nir_def *sq = nir_fmul(&b, m, m);
      agx_test_store_output(&b, neg_m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      agx_test_store_output(&b, sq, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA1);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 2u);
      ralloc_free(b.shader);
   }

   /* Two back-to-back fneg(fmin_agx(fneg(x), c)) candidates in the same block
    * must both rewrite in a single pass (leaving the dead fneg linked until
    * DCE so nir_shader_alu_pass does not stop early). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg consecutive");
      nir_def *x0 = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *x1 = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *m0 = nir_fmin_agx(&b, nir_fneg(&b, x0), nir_imm_float(&b, 1.0f));
      nir_def *n0 = nir_fneg(&b, m0);
      nir_def *m1 = nir_fmin_agx(&b, nir_fneg(&b, x1), nir_imm_float(&b, 2.0f));
      nir_def *n1 = nir_fneg(&b, m1);
      agx_test_store_output(&b, nir_fadd(&b, n0, n1), nir_imm_int(&b, 0),
                            nir_type_float32, FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 2u);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 0u);
      nir_validate_shader(b.shader, "fminmax neg consecutive");
      ralloc_free(b.shader);
   }
}

TEST(FminmaxSignedZero, PushOutNegTwoNegatedOperands)
{
   /* Bit-exact equivalence of fmax_agx(-x, -y) vs -fmin_agx(x, y) and
    * fmin_agx(-x, -y) vs -fmax_agx(x, y) across all IEEE-754 special values
    * including ±0, denormals, ±inf, and NaNs. */
   for (bool is_max : {false, true}) {
      for (uint32_t x : values) {
         for (uint32_t y : values) {
            uint32_t orig =
               eval_fminmax_agx(x ^ 0x80000000u, y ^ 0x80000000u, is_max);
            uint32_t flipped = eval_fminmax_agx(x, y, !is_max) ^ 0x80000000u;
            EXPECT_EQ(flipped, orig) << std::hex << x << " " << y;
         }
      }
   }

   /* Canceling fneg consumer folds even when both negated inputs have other
    * uses: fneg(fmin_agx(-x, -y)) -> fmax_agx(x, y). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "both neg cancel");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *nx = nir_fneg(&b, x);
      nir_def *ny = nir_fneg(&b, y);
      nir_def *m = nir_fmin_agx(&b, nx, ny);
      agx_test_store_output(&b, nir_fneg(&b, m), nir_imm_int(&b, 0),
                            nir_type_float32, FRAG_RESULT_DATA0);
      agx_test_store_output(&b, nx, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA1);
      agx_test_store_output(&b, ny, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA2);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 2u);
      nir_validate_shader(b.shader, "both neg cancel");
      ralloc_free(b.shader);
   }

   /* Non-foldable consumer (store_output) still rewrites when both distinct
    * fnegs are single-use, chaining a 3-way max(-a, max(-b, -c)) down to a
    * single fneg in one pass. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "both neg chain");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *z = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *m1 = nir_fmax_agx(&b, nir_fneg(&b, y), nir_fneg(&b, z));
      nir_def *m2 = nir_fmax_agx(&b, nir_fneg(&b, x), m1);
      agx_test_store_output(&b, m2, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 2u);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 1u);
      nir_validate_shader(b.shader, "both neg chain");
      ralloc_free(b.shader);
   }

   /* Negative 1: non-foldable consumer with a multi-use fneg input must not
    * rewrite (would keep 2 fnegs). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "both neg multiuse");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *nx = nir_fneg(&b, x);
      nir_def *ny = nir_fneg(&b, y);
      nir_def *m = nir_fmax_agx(&b, nx, ny);
      agx_test_store_output(&b, m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      agx_test_store_output(&b, nx, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA1);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative 2: duplicate fneg input fmax_agx(-x, -x) feeding a non-foldable
    * consumer only has 1 fneg instruction and must not rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "both neg same def");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *nx = nir_fneg(&b, x);
      nir_def *m = nir_fmax_agx(&b, nx, nx);
      agx_test_store_output(&b, m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(FminmaxSignedZero, DeferredLoweringUsesOutputNoSignedZero)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (enum agx_chip chip : chips) {
      for (bool nsz_out : {false, true}) {
         /* Vertex stage: store_output reaches agx_run_nir_prelude() directly. */
         {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_VERTEX, &agx_nir_options, "deferred nsz vs");
            b.shader->info.io_lowered = true;
            nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
            nir_def *c0 = nir_fmax(&b, x, nir_imm_float(&b, 0.0f));
            nir_def_as_alu(c0)->fp_math_ctrl = nir_fp_preserve_signed_zero;
            nir_def *c1 = nir_fmin(&b, c0, nir_imm_float(&b, 1.0f));
            nir_def_as_alu(c1)->fp_math_ctrl = nir_fp_preserve_signed_zero;

            nir_intrinsic_instr *st = agx_test_store_output(
               &b, nir_vec4(&b, c1, c1, c1, c1), nir_imm_int(&b, 0),
               nir_type_float32, VARYING_SLOT_POS);
            nir_io_semantics sem = nir_intrinsic_io_semantics(st);
            sem.no_signed_zero = nsz_out;
            nir_intrinsic_set_io_semantics(st, sem);

            if (chip == AGX_CHIP_G17S)
               agx_preprocess_nir_m5_chip(b.shader, chip);
            else
               agx_preprocess_nir_native(b.shader, chip);
            EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);

            /* Match Borealis VS lowering: run nir_opt_fp_math_ctrl while
             * store_output carries no_signed_zero, then lower store_output. */
            nir_opt_fp_math_ctrl(b.shader);
            nir_function_impl *vimpl = nir_shader_get_entrypoint(b.shader);
            nir_builder vb = nir_builder_create(vimpl);
            nir_foreach_block(block, vimpl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_store_output) {
                     vb.cursor = nir_before_instr(instr);
                     nir_store_global(&vb, intr->src[0].ssa,
                                      agx_test_load_preamble(&vb, 1, 64, 2));
                     nir_instr_remove(instr);
                  }
               }
            }

            struct agx_shader_key key = {};
            key.dev.encoding = chip == AGX_CHIP_G17S
                                  ? AGX_ISA_ENCODING_AGX3C
                                  : AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = chip;
            key.no_preamble = true;
            key.reserved_preamble = 8;
            struct agx_shader_part out = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
            free(out.binary);

            EXPECT_GT(count(b.shader, nir_op_fsat), 0u);
            EXPECT_EQ(count(b.shader, nir_op_flt), 0u);
            bool saw_sz_fsat = false;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu &&
                      nir_instr_as_alu(instr)->op == nir_op_fsat &&
                      nir_alu_instr_is_signed_zero_preserve(
                         nir_instr_as_alu(instr)))
                     saw_sz_fsat = true;
               }
            }
            EXPECT_EQ(saw_sz_fsat, !nsz_out);
            ralloc_free(b.shader);
         }

         /* Fragment stage: mark store_output no_signed_zero, run
          * nir_opt_fp_math_ctrl, then lower store_output -> export_agx as
          * Borealis does before agx_compile_shader_nir(). */
         {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "deferred nsz fs");
            b.shader->info.io_lowered = true;
            nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
            nir_def *c0 = nir_fmax(&b, x, nir_imm_float(&b, 0.0f));
            nir_def_as_alu(c0)->fp_math_ctrl = nir_fp_preserve_signed_zero;
            nir_def *c1 = nir_fmin(&b, c0, nir_imm_float(&b, 1.0f));
            nir_def_as_alu(c1)->fp_math_ctrl = nir_fp_preserve_signed_zero;

            nir_intrinsic_instr *st = agx_test_store_output(
               &b, c1, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
            nir_io_semantics sem = nir_intrinsic_io_semantics(st);
            sem.no_signed_zero = nsz_out;
            nir_intrinsic_set_io_semantics(st, sem);

            if (chip == AGX_CHIP_G17S)
               agx_preprocess_nir_m5_chip(b.shader, chip);
            else
               agx_preprocess_nir_native(b.shader, chip);
            EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);

            nir_opt_fp_math_ctrl(b.shader);
            nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
            nir_builder eb = nir_builder_create(impl);
            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_store_output) {
                     eb.cursor = nir_before_instr(instr);
                     nir_export_agx(&eb, intr->src[0].ssa, .base = 0);
                     nir_instr_remove(instr);
                  }
               }
            }

            struct agx_shader_key key = {};
            key.dev.encoding = chip == AGX_CHIP_G17S
                                  ? AGX_ISA_ENCODING_AGX3C
                                  : AGX_ISA_ENCODING_AGX3B;
            key.dev.chip = chip;
            key.no_preamble = true;
            key.reserved_preamble = 8;
            struct agx_shader_part out = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
            free(out.binary);

            EXPECT_GT(count(b.shader, nir_op_fsat), 0u);
            EXPECT_EQ(count(b.shader, nir_op_flt), 0u);
            bool saw_sz_fsat = false;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu &&
                      nir_instr_as_alu(instr)->op == nir_op_fsat &&
                      nir_alu_instr_is_signed_zero_preserve(
                         nir_instr_as_alu(instr)))
                     saw_sz_fsat = true;
               }
            }
            EXPECT_EQ(saw_sz_fsat, !nsz_out);
            ralloc_free(b.shader);
         }
      }
   }
}

static bool
binary_has_fadd_sat_zero(const struct agx_shader_part *part,
                         const struct agx_device_key *dev, bool neg_zero)
{
   if (!part->binary || !part->info.binary_size)
      return false;

   if (dev->encoding == AGX_ISA_ENCODING_AGX2) {
      char *disasm = nullptr;
      size_t disasm_len = 0;
      FILE *fp = open_memstream(&disasm, &disasm_len);
      if (!fp)
         return false;
      bool err = agx2_disassemble((uint8_t *)part->binary, part->info.binary_size, fp);
      fclose(fp);
      bool found = false;
      if (!err && disasm) {
         const char *needle = neg_zero ? ", -0.0, sat" : ", 0.0, sat";
         const char *cur = disasm;
         while ((cur = strstr(cur, "fadd")) != nullptr) {
            const char *eol = strchr(cur, '\n');
            std::string line =
               eol ? std::string(cur, eol - cur) : std::string(cur);
            if (line.find(needle) != std::string::npos) {
               found = true;
               break;
            }
            cur = eol ? eol + 1 : cur + 4;
         }
      }
      free(disasm);
      return found;
   }

   const bool is_3d = dev->emit_agx3d;
   const bool is_3c = dev->encoding == AGX_ISA_ENCODING_AGX3C && !is_3d;
   const agx3_table *tbl =
      is_3d ? &agx3d_table : (is_3c ? &agx3c_table : &agx3b_table);
   const auto instr_len_fn =
      is_3d ? agx3d_instr_length
            : (is_3c ? agx3c_instr_length : agx3b_instr_length);

   const uint8_t *code = (const uint8_t *)part->binary;
   const size_t size = part->info.binary_size;
   const uint64_t want_imm = neg_zero ? 0x80u : 0x00u;

   for (size_t off = 0; off < size;) {
      int len = instr_len_fn(code + off, size - off, nullptr);
      if (len <= 0 || off + (size_t)len > size)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(tbl, code + off, (size_t)len, AGX3_MN_f32add, f) >= 0 &&
          f[14] == 1u) {
         if ((f[25] == 1u && f[17] == want_imm) ||
             (f[42] == 1u && f[34] == want_imm)) {
            return true;
         }
      }
      off += (size_t)len;
   }
   return false;
}

static bool
binary_has_fmul_sat(const struct agx_shader_part *part,
                    const struct agx_device_key *dev)
{
   if (!part->binary || !part->info.binary_size)
      return false;

   if (dev->encoding == AGX_ISA_ENCODING_AGX2) {
      char *disasm = nullptr;
      size_t disasm_len = 0;
      FILE *fp = open_memstream(&disasm, &disasm_len);
      if (!fp)
         return false;
      bool err = agx2_disassemble((uint8_t *)part->binary, part->info.binary_size, fp);
      fclose(fp);
      bool found = false;
      if (!err && disasm) {
         const char *cur = disasm;
         while ((cur = strstr(cur, "fmul")) != nullptr) {
            const char *eol = strchr(cur, '\n');
            std::string line =
               eol ? std::string(cur, eol - cur) : std::string(cur);
            if (line.find(", sat") != std::string::npos) {
               found = true;
               break;
            }
            cur = eol ? eol + 1 : cur + 4;
         }
      }
      free(disasm);
      return found;
   }

   const bool is_3d = dev->emit_agx3d;
   const bool is_3c = dev->encoding == AGX_ISA_ENCODING_AGX3C && !is_3d;
   const agx3_table *tbl =
      is_3d ? &agx3d_table : (is_3c ? &agx3c_table : &agx3b_table);
   const auto instr_len_fn =
      is_3d ? agx3d_instr_length
            : (is_3c ? agx3c_instr_length : agx3b_instr_length);

   const uint8_t *code = (const uint8_t *)part->binary;
   const size_t size = part->info.binary_size;

   for (size_t off = 0; off < size;) {
      int len = instr_len_fn(code + off, size - off, nullptr);
      if (len <= 0 || off + (size_t)len > size)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      if (agx3_decode(tbl, code + off, (size_t)len, AGX3_MN_f32mul, f) >= 0 &&
          f[14] == 1u) {
         return true;
      }
      off += (size_t)len;
   }
   return false;
}

/* Compute shaders keep 32-bit preserve_signed_zero fsat intact so the backend
 * emits plain fadd.sat(x, -0.0) (and folds .sat into producers like fmul.sat)
 * across AGX2, AGX3B, AGX3C, and AGX3D, while 16-bit preserve_signed_zero fsat
 * still lowers via fmin/fmax. */
TEST(FminmaxSignedZero, ComputeDefersAndPreservesSignedZero)
{
   struct cfg {
      enum agx_chip chip;
      enum agx_isa_encoding enc;
   };
   const cfg cfgs[] = {
      {AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
      {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C},
   };

   for (const cfg &c : cfgs) {
      for (bool denorm_preserve : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "deferred compute sz");
         if (denorm_preserve) {
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
         }
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *c0 = nir_fmax(&b, x, nir_imm_float(&b, 0.0f));
         nir_def_as_alu(c0)->fp_math_ctrl = nir_fp_preserve_signed_zero;
         nir_def *c1 = nir_fmin(&b, c0, nir_imm_float(&b, 1.0f));
         nir_def_as_alu(c1)->fp_math_ctrl = nir_fp_preserve_signed_zero;
         nir_store_global(&b, c1, agx_test_load_preamble(&b, 1, 64, 2));

         if (c.chip == AGX_CHIP_G18G)
            agx_preprocess_nir_g18g(b.shader);
         else if (c.enc == AGX_ISA_ENCODING_AGX3C)
            agx_preprocess_nir_m5_chip(b.shader, c.chip);
         else if (c.enc == AGX_ISA_ENCODING_AGX3B)
            agx_preprocess_nir_native(b.shader, c.chip);
         else
            agx_preprocess_nir(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, c.chip);
         key.no_preamble = true;
         key.reserved_preamble = 8;
         struct agx_shader_part out = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));

         /* AGX3B, AGX3C, and AGX3D (G18G) defer signed-zero fmin/fmax past
          * preprocess so nir_opt_algebraic folds fmin(fmax(x, 0.0), 1.0) into
          * fsat(x), which the backend emits as plain fadd.sat(x, -0.0). */
         if (agx_chip_agx3_path(c.chip)) {
            EXPECT_GT(count(b.shader, nir_op_fsat), 0u);
            EXPECT_EQ(count(b.shader, nir_op_flt), 0u);
            EXPECT_TRUE(binary_has_fadd_sat_zero(&out, &key.dev, true));
            EXPECT_FALSE(binary_has_fadd_sat_zero(&out, &key.dev, false));
         }
         free(out.binary);
         ralloc_free(b.shader);
      }
   }

   /* Direct 32-bit fsat stays nir_op_fsat across all targets and uses plain
    * fadd.sat(x, -0.0) whether or not preserve_signed_zero is set, and folds
    * .sat into producer fmul instructions. */
   for (const cfg &c : cfgs) {
      for (bool preserve_sz : {true, false}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "fp32 fsat");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *sat = nir_fsat(&b, x);
         if (preserve_sz)
            nir_def_as_alu(sat)->fp_math_ctrl = nir_fp_preserve_signed_zero;
         nir_store_global(&b, sat, agx_test_load_preamble(&b, 1, 64, 2));

         EXPECT_FALSE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
         EXPECT_EQ(count(b.shader, nir_op_fsat), 1u);
         EXPECT_EQ(count(b.shader, nir_op_flt), 0u);

         if (c.chip == AGX_CHIP_G18G)
            agx_preprocess_nir_g18g(b.shader);
         else if (c.enc == AGX_ISA_ENCODING_AGX3C)
            agx_preprocess_nir_m5_chip(b.shader, c.chip);
         else if (c.enc == AGX_ISA_ENCODING_AGX3B)
            agx_preprocess_nir_native(b.shader, c.chip);
         else
            agx_preprocess_nir(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, c.chip);
         key.no_preamble = true;
         key.reserved_preamble = 8;
         struct agx_shader_part out = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
         EXPECT_EQ(count(b.shader, nir_op_fsat), 1u);
         EXPECT_TRUE(binary_has_fadd_sat_zero(&out, &key.dev, true));
         EXPECT_FALSE(binary_has_fadd_sat_zero(&out, &key.dev, false));
         free(out.binary);
         ralloc_free(b.shader);
      }

      /* Producer folding: preserve_signed_zero fsat(fmul(x, y)) folds .sat
       * directly onto fmul.sat without emitting a separate fadd.sat. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "fp32 sz fmul fsat");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         nir_def *prod = nir_fmul(&b, x, y);
         nir_def_as_alu(prod)->fp_math_ctrl = nir_fp_preserve_signed_zero;
         nir_def *sat = nir_fsat(&b, prod);
         nir_def_as_alu(sat)->fp_math_ctrl = nir_fp_preserve_signed_zero;
         nir_store_global(&b, sat, agx_test_load_preamble(&b, 1, 64, 4));

         EXPECT_FALSE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
         if (c.chip == AGX_CHIP_G18G)
            agx_preprocess_nir_g18g(b.shader);
         else if (c.enc == AGX_ISA_ENCODING_AGX3C)
            agx_preprocess_nir_m5_chip(b.shader, c.chip);
         else if (c.enc == AGX_ISA_ENCODING_AGX3B)
            agx_preprocess_nir_native(b.shader, c.chip);
         else
            agx_preprocess_nir(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, c.chip);
         key.no_preamble = true;
         key.reserved_preamble = 8;
         struct agx_shader_part out = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
         EXPECT_TRUE(binary_has_fmul_sat(&out, &key.dev));
         EXPECT_FALSE(binary_has_fadd_sat_zero(&out, &key.dev, true));
         EXPECT_FALSE(binary_has_fadd_sat_zero(&out, &key.dev, false));
         free(out.binary);
         ralloc_free(b.shader);
      }
   }

   /* 16-bit preserve_signed_zero fsat still lowers to fmin(fmax(x, 0.0), 1.0). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp16 sz fsat");
      nir_def *x = agx_test_load_preamble(&b, 1, 16, 0);
      nir_def *sat = nir_fsat(&b, x);
      nir_def_as_alu(sat)->fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_store_global(&b, sat, agx_test_load_preamble(&b, 1, 64, 2));

      EXPECT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
      EXPECT_EQ(count(b.shader, nir_op_fsat), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fmax), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmin), 1u);
      ralloc_free(b.shader);
   }
}

TEST(AgxSignedZeroFminmax, OpenCodedCanonicalizationAndFpClassTieElision)
{
   /* Open-coded 2-var fmax/fmin, 1-var vs +-0.0, and self fmax(x, x)
    * canonicalize to nir_op_fmax/fmin/fcanonicalize with preserve_signed_zero. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "open coded sz fminmax");
      nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *c = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *mask = nir_imm_int(&b, 0x7fffffffu);
      nir_def *z = nir_imm_int(&b, 0);

      /* 2-var fmax */
      nir_def *eq2 = nir_ieq(&b, nir_iand(&b, nir_ior(&b, a, c), mask), z);
      nir_def *r2 = nir_bcsel(&b, eq2, nir_iand(&b, a, c), nir_fmax(&b, a, c));

      /* 1-var vs +0.0 fmax */
      nir_def *eq1 = nir_ieq(&b, nir_iand(&b, a, mask), z);
      nir_def *r1 = nir_bcsel(&b, eq1, nir_imm_float(&b, 0.0f),
                              nir_fmax(&b, nir_imm_float(&b, 0.0f), a));

      /* self canonicalize */
      nir_def *eqs = nir_ieq(&b, nir_iand(&b, c, mask), z);
      nir_def *rs = nir_bcsel(&b, eqs, c, nir_fmax(&b, c, c));

      nir_store_global(&b, nir_fadd(&b, nir_fadd(&b, r2, r1), rs),
                       nir_imm_int64(&b, 0));
      ASSERT_TRUE(agx_nir_opt_open_coded_fminmax_sz(b.shader));
      nir_validate_shader(b.shader, "open coded sz fminmax");
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
      EXPECT_EQ(count(b.shader, nir_op_iand), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fmax), 2u);
      EXPECT_EQ(count(b.shader, nir_op_fcanonicalize), 1u);
      ralloc_free(b.shader);
   }

   /* Non-zero proven via nir_analyze_fp_class (fsqrt(fmax(x, 0.0001))) elides
    * the 3-op signed-zero tiebreaker in agx_nir_lower_fminmax_signed_zero. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp class nonzero tie elide");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *nz = nir_fsqrt(&b, nir_fmax(&b, x, nir_imm_float(&b, 0.0001f)));
      b.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *mm = nir_fmin(&b, nz, y);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_store_global(&b, mm, nir_imm_int64(&b, 0));

      ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
      nir_validate_shader(b.shader, "fp class nonzero tie elide");
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_feq), 0u);
      EXPECT_EQ(count(b.shader, nir_op_imin), 0u);
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
      ralloc_free(b.shader);
   }

   /* Negative subnormal (0x80000001) and fmax_agx(x, +0.0) can both yield
    * -0.0 under FTZ / tie-ordering, so lower_signed_zero must keep a select
    * rather than eliding to bare fmax_agx. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ftz neg denorm tie keep");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *neg_sub = nir_fmin(&b, nir_fabs(&b, x), nir_imm_int(&b, 0x80000001u));
      b.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *agx_mx = nir_fmax_agx(&b, y, nir_imm_float(&b, 0.0f));
      nir_def *mm = nir_fmax(&b, neg_sub, agx_mx);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_store_global(&b, mm, nir_imm_int64(&b, 0));

      ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
      nir_validate_shader(b.shader, "ftz neg denorm tie keep");
      EXPECT_GT(count(b.shader, nir_op_bcsel), 0u);
      ralloc_free(b.shader);
   }
}
