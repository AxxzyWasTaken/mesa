/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cmath>
#include <vector>

#include "nir_builder.h"
#include "nir_constant_expressions.h"

extern "C" {
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/*
 * Behavioral pins for the float-control keying in agx_nir_lower_math.c.
 *
 * The default path (no execution modes declared) pins the op histogram of
 * the exact division and reciprocal emissions, so an accidental change to
 * the sequences shows up here before it reaches hardware.
 *
 * The DenormFlushToZero sin test pins the one keyed change: a zero-comparing
 * subnormal argument must produce a sign-preserving flushed zero instead of
 * leaking the unflushed argument through the select.
 */

class LowerMathTest : public ::testing::Test {
 protected:
   LowerMathTest()
   {
      mem_ctx = ralloc_context(NULL);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                         "lower math test");
      /* Driver-internal shaders take the exact forms on every op. */
      b.shader->info.internal = true;
   }

   ~LowerMathTest() override { ralloc_free(mem_ctx); }

   void *mem_ctx;
   nir_builder b;
   static const nir_shader_compiler_options options;

   void set_mode(unsigned mode)
   {
      b.shader->info.float_controls_execution_mode = mode;
   }

   unsigned count_alu(nir_op op)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, b.shader) {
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

   unsigned count_iand_imm(uint32_t mask)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;

               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_iand &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) == mask)
                  n++;
            }
         }
      }
      return n;
   }
};

const nir_shader_compiler_options LowerMathTest::options = {};

TEST_F(LowerMathTest, DivDefaultFastSequencePinned)
{
   set_mode(0);
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, a, d);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   EXPECT_EQ(count_alu(nir_op_fdiv), 0u);
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
   EXPECT_EQ(count_alu(nir_op_ffma), 4u);
   EXPECT_EQ(count_alu(nir_op_fmul), 1u);
   EXPECT_EQ(count_alu(nir_op_fneg), 2u);
   EXPECT_EQ(count_alu(nir_op_bcsel), 2u);
   EXPECT_EQ(count_alu(nir_op_fneu), 2u);
   EXPECT_EQ(count_alu(nir_op_feq), 1u);
   EXPECT_EQ(count_alu(nir_op_ior), 1u);
   /* The mantissa-normalizing exact sequence is integer arithmetic; its
    * absence is the marker that the default emission is untouched. */
   EXPECT_EQ(count_alu(nir_op_iand), 0u);
   EXPECT_EQ(count_alu(nir_op_ushr), 0u);
   EXPECT_EQ(count_alu(nir_op_ishl), 0u);
}

TEST_F(LowerMathTest, DivFtzModeUnchanged)
{
   set_mode(FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32);
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, a, d);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   /* Hardware flushes arithmetic outputs, so the refined form already
    * satisfies DenormFlushToZero; no keyed emission is warranted. */
   EXPECT_EQ(count_alu(nir_op_iand), 0u);
   EXPECT_EQ(count_alu(nir_op_ushr), 0u);
   EXPECT_EQ(count_alu(nir_op_ishl), 0u);
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
}

TEST_F(LowerMathTest, FrcpDefaultSequencePinned)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_frcp(&b, x);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
   EXPECT_EQ(count_alu(nir_op_ffma), 2u);
   EXPECT_EQ(count_alu(nir_op_bcsel), 1u);
   EXPECT_EQ(count_alu(nir_op_fneu), 1u);
}

TEST_F(LowerMathTest, SinDefaultKeepsSelect)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fsin(&b, x);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_feq), 1u);
   EXPECT_EQ(count_iand_imm(0x80000000), 0u);
}

TEST_F(LowerMathTest, SinFtzReturnsSignedZero)
{
   set_mode(FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fsin(&b, x);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_feq), 1u);
   EXPECT_EQ(count_iand_imm(0x80000000), 1u);
}

TEST_F(LowerMathTest, SinPreserveKeepsSelect)
{
   set_mode(FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fsin(&b, x);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_feq), 1u);
   EXPECT_EQ(count_iand_imm(0x80000000), 0u);
}

TEST_F(LowerMathTest, SinCosPairSharesReduction)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fsin(&b, x);
   nir_fcos(&b, x);

   agx_nir_lower_sincos(b.shader);

   /* The pair runs one argument reduction and one polynomial set; the
    * Cody-Waite branch's fround_even is the counter for it.
    */
   EXPECT_EQ(count_alu(nir_op_fsin), 0u);
   EXPECT_EQ(count_alu(nir_op_fcos), 0u);
   EXPECT_EQ(count_alu(nir_op_fround_even), 1u);
   EXPECT_EQ(count_alu(nir_op_feq), 1u);
}

TEST_F(LowerMathTest, SinCosDistinctArgsReduceSeparately)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_def *y = nir_fadd(&b, x, nir_imm_float(&b, 1.0f));
   nir_fsin(&b, x);
   nir_fcos(&b, y);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_fround_even), 2u);
}

TEST_F(LowerMathTest, DivByOneUsesRcp)
{
   set_mode(0);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, nir_imm_float(&b, 1.0f), d);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   /* 1.0f/d degenerates to the reciprocal refinement: same histogram as
    * FrcpDefaultSequencePinned, not the four-fma Markstein tail. */
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
   EXPECT_EQ(count_alu(nir_op_ffma), 2u);
   EXPECT_EQ(count_alu(nir_op_bcsel), 1u);
   EXPECT_EQ(count_alu(nir_op_fneu), 1u);
   EXPECT_EQ(count_alu(nir_op_fmul), 0u);
}

TEST_F(LowerMathTest, DivVecPartialOneKeepsMarkstein)
{
   set_mode(0);
   nir_def *v = nir_undef(&b, 2, 32);
   nir_def *num = nir_imm_vec2(&b, 1.0f, 2.0f);
   nir_fdiv(&b, num, v);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   /* Only lane 0's numerator is 1.0: the rcp shortcut must not fire, or
    * lane 1 would compute rcp(d) instead of 2.0/d. A vec ALU op feeding
    * the divide (nir_vec2) would not exercise the check at all, so this
    * must be a real constant. */
   EXPECT_EQ(count_alu(nir_op_ffma), 4u);
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
}

TEST_F(LowerMathTest, CosThenSinPairSharesReduction)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fcos(&b, x);
   nir_fsin(&b, x);

   agx_nir_lower_sincos(b.shader);

   /* Same one shared reduction with the order flipped; the fsin partner's
    * zero fixup is the one feq. */
   EXPECT_EQ(count_alu(nir_op_fround_even), 1u);
   EXPECT_EQ(count_alu(nir_op_feq), 1u);
}

TEST_F(LowerMathTest, SinCosSiblingIfSharesReduction)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_def *c = nir_undef(&b, 1, 32);

   /* The trig-wrapper shape: each op under its own range check. The shared
    * sequence must hoist above the first branch to dominate both. */
   nir_push_if(&b, nir_flt(&b, c, nir_imm_float(&b, 1.0f)));
   nir_fcos(&b, x);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_flt(&b, c, nir_imm_float(&b, 1.0f)));
   nir_fsin(&b, x);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_fsin), 0u);
   EXPECT_EQ(count_alu(nir_op_fcos), 0u);
   EXPECT_EQ(count_alu(nir_op_fround_even), 1u);
   nir_validate_shader(b.shader, "after agx_nir_lower_sincos");
}

TEST_F(LowerMathTest, SinCosThenElseArmsShareAboveIf)
{
   set_mode(0);
   nir_def *x = nir_undef(&b, 1, 32);
   nir_def *c = nir_undef(&b, 1, 32);

   /* Opposite arms of one branch have no program order between them, but
    * the point above the if dominates both, so sharing is legal as long as
    * the sequence hoists. */
   nir_push_if(&b, nir_flt(&b, c, nir_imm_float(&b, 1.0f)));
   nir_fcos(&b, x);
   nir_push_else(&b, NULL);
   nir_fsin(&b, x);
   nir_pop_if(&b, NULL);

   agx_nir_lower_sincos(b.shader);

   EXPECT_EQ(count_alu(nir_op_fround_even), 1u);
   nir_validate_shader(b.shader, "after agx_nir_lower_sincos");
}

/* The switch is shader-level: driver-internal shaders take the exact
 * forms and nothing the app declares or sets per-op can reach them.
 * These tests build on the fixture's compute shader with internal
 * cleared. */

TEST_F(LowerMathTest, AppShaderMarkedOpsStayFast)
{
   /* SPIR-V maps NoContraction to the full nir_fp_exact mask and DXVK
    * stamps it on every op, so op marks must not open the gate. */
   b.shader->info.internal = false;
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, a, d);
   nir_def *e = nir_fdiv(&b, a, d);
   nir_instr_as_alu(nir_def_instr(e))->fp_math_ctrl |= nir_fp_exact;

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   EXPECT_EQ(count_alu(nir_op_fdiv), 0u);
   EXPECT_EQ(count_alu(nir_op_frcp), 2u);
   EXPECT_EQ(count_alu(nir_op_fmul), 2u);
   EXPECT_EQ(count_alu(nir_op_ffma), 0u);
}

TEST_F(LowerMathTest, AppShaderUnmarkedTrigStaysStock)
{
   b.shader->info.internal = false;
   nir_def *x = nir_undef(&b, 1, 32);
   nir_fsin(&b, x);

   /* The pass owns nothing here: no copy-prop/cse, no lowering. */
   EXPECT_FALSE(agx_nir_lower_sincos(b.shader));
   EXPECT_EQ(count_alu(nir_op_fsin), 1u);
}

TEST_F(LowerMathTest, InternalAppMathUsesAppLowering)
{
   /* Driver-synthesized shaders around application code (info.internal = true,
    * info.app_math_agx = true) must take the application FP32 math path
    * instead of software IEEE div_rn / soft_log2 / Payne-Hanek trig. */
   b.shader->info.internal = true;
   b.shader->info.app_math_agx = true;
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, a, d);
   nir_flog2(&b, a);
   nir_fsin(&b, a);

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));
   EXPECT_EQ(count_alu(nir_op_fdiv), 0u);
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
   EXPECT_EQ(count_alu(nir_op_fmul), 1u);
   EXPECT_EQ(count_alu(nir_op_flog2), 1u);
   EXPECT_FALSE(agx_nir_lower_sincos(b.shader));
   EXPECT_EQ(count_alu(nir_op_fsin), 1u);
}

TEST_F(LowerMathTest, DivPreserveModeLowersEmittedMul)
{
   /* The a * frcp(d) rewrite runs before denorm-preserve lowering, the
    * ordering .lower_fdiv had inside nir_opt_algebraic, so the emitted
    * multiply gets the preserve expansion under DenormPreserve fp32. */
   b.shader->info.internal = false;
   set_mode(FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_fdiv(&b, a, d);

   ASSERT_TRUE(agx_nir_lower_fdiv_late(b.shader));
   ASSERT_TRUE(agx_nir_lower_denorm_preserve(b.shader));

   EXPECT_EQ(count_alu(nir_op_fdiv), 0u);
   EXPECT_EQ(count_alu(nir_op_frcp), 1u);
   /* The preserve expansion computes denormal products in integer; the
    * msb hunt in exact_mul marks it ran on the emitted fmul. */
   EXPECT_GT(count_alu(nir_op_ufind_msb), 0u);
   nir_validate_shader(b.shader, "after fdiv denorm preserve");
}

TEST_F(LowerMathTest, DivFallbackKeepsFpMathCtrl)
{
   /* The stock rewrite keeps the source op's float controls: a divide the
    * app marked NoContraction (which SPIR-V maps to full nir_fp_exact)
    * must not come back as a contractible fmul * frcp pair. */
   b.shader->info.internal = false;
   nir_def *a = nir_undef(&b, 1, 32);
   nir_def *d = nir_undef(&b, 1, 32);
   nir_def *e = nir_fdiv(&b, a, d);
   nir_instr_as_alu(nir_def_instr(e))->fp_math_ctrl |= nir_fp_exact;

   ASSERT_TRUE(agx_nir_lower_fdiv(b.shader));

   unsigned marked = 0, total = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fmul || alu->op == nir_op_frcp) {
               total++;
               if ((alu->fp_math_ctrl & nir_fp_exact) == nir_fp_exact)
                  marked++;
            }
         }
      }
   }
   EXPECT_EQ(total, 2u);
   EXPECT_EQ(marked, 2u);
}

/* The unrestricted pair shares the quadrant reduction and its four FMAs.
 * Only the compensated cosine subtraction needs FMAs on the shorter path.
 */
static void
check_first_quadrant_with(void (*preprocess)(nir_shader *), float factor,
                          float cap, bool shortened, bool swap = false,
                          bool sqrt_input = true, unsigned mode = 0)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "first quadrant");
   b.shader->info.float_controls_execution_mode = mode;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_u2u64(&b, nir_imul_imm(&b, lane, 4));
   nir_def *input = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *v = sqrt_input ? nir_fsqrt(&b, input) : input;
   nir_def *k = nir_imm_float(&b, factor);
   nir_def *limit = nir_imm_float(&b, cap);
   nir_def *scaled = swap ? nir_fmul(&b, k, v) : nir_fmul(&b, v, k);
   nir_def *x = swap ? nir_fmin(&b, limit, scaled) : nir_fmin(&b, scaled, limit);
   nir_def *s = nir_fsin(&b, x), *c = nir_fcos(&b, x);
   nir_store_global(&b, nir_vec2(&b, s, c), nir_imm_int64(&b, 0x1000),
                    .align_mul = 4);
   preprocess(b.shader);

   unsigned fmas = 0, sincs = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            auto *alu = nir_instr_as_alu(instr);
            fmas += alu->op == nir_op_ffma;
            sincs += alu->op == nir_op_fsinc_agx3;
         }
      }
   }

   EXPECT_EQ(sincs, 2u);
   if (shortened)
      EXPECT_EQ(fmas, 2u);
   else
      EXPECT_GE(fmas, 4u);
   ralloc_free(b.shader);
}

static void
check_first_quadrant(float factor, float cap, bool shortened, bool swap = false,
                     bool sqrt_input = true, bool g18g = false, unsigned mode = 0)
{
   if (g18g) {
      check_first_quadrant_with(agx_preprocess_nir_g18g, factor, cap,
                                shortened, swap, sqrt_input, mode);
      return;
   }
   check_first_quadrant_with(agx_preprocess_nir_g17p, factor, cap, shortened,
                             swap, sqrt_input, mode);
   check_first_quadrant_with(agx_preprocess_nir_m5, factor, cap, shortened,
                             swap, sqrt_input, mode);
}

TEST(LowerMath, FirstQuadrantCappedRoot)
{
   check_first_quadrant(2, 1.4f, true);
   check_first_quadrant(2, 1.4f, true, true);
   check_first_quadrant(2, 0x1.921fb4p+0f, true);
   check_first_quadrant(2, 1.4f, true, false, true, false,
                        FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   check_first_quadrant(2, 1.4f, true, false, true, false,
                        FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32);
}

TEST(LowerMath, FirstQuadrantFallback)
{
   /* Next float above pi/2, negative scale, unknown sign and AGX3D. */
   check_first_quadrant(2, 0x1.921fb6p+0f, false);
   check_first_quadrant(-2, 1.4f, false);
   check_first_quadrant(2, 1.4f, false, false, false);
   check_first_quadrant(2, 1.4f, false, false, true, true);
}

/* Sine and cosine of an angle whose range the shader establishes. */
enum turns_kind {
   TURNS_RAW,
   TURNS_NEAREST,
   TURNS_TRUNC_NEAREST,
   TURNS_EXACT_TRUNC_NEAREST,
   TURNS_FMA_TRUNC_NEAREST,
   TURNS_SAT,
};

static nir_builder
build_turns(nir_op op, enum turns_kind kind, void (*preprocess)(nir_shader *))
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bounded turns");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_u2u64(&b, nir_imul_imm(&b, lane, 4));
   nir_def *z = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *t = z;

   if (kind == TURNS_TRUNC_NEAREST) {
      t = nir_fsub(&b, z, nir_ftrunc(&b, z));
   } else if (kind == TURNS_EXACT_TRUNC_NEAREST) {
      const unsigned saved = b.fp_math_ctrl;
      b.fp_math_ctrl = nir_fp_no_fast_math;
      t = nir_fsub(&b, z, nir_ftrunc(&b, z));
      b.fp_math_ctrl = saved;
   } else if (kind == TURNS_FMA_TRUNC_NEAREST) {
      nir_def *k = nir_imm_float(&b, 0.75f);
      nir_def *whole = nir_ftrunc(&b, nir_fmul(&b, z, k));
      t = nir_ffma(&b, k, z, nir_fneg(&b, whole));
   } else if (kind == TURNS_SAT) {
      t = nir_fsat(&b, z);
   }

   if (kind != TURNS_RAW && kind != TURNS_SAT)
      t = nir_fsub(&b, t, nir_fround_even(&b, t));

   nir_def *x = nir_fmul(&b, t, nir_imm_float(&b, 0x1.921fb6p+2f));
   nir_def *res = op == nir_op_fsin ? nir_fsin(&b, x) : nir_fcos(&b, x);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   preprocess(b.shader);
   nir_opt_dce(b.shader);
   return b;
}

static unsigned
count_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
         }
      }
   }
   return n;
}

/* Run the straight-line shader on one loaded word. Every sinc must see a
 * quadrant in the range the hardware takes.
 */
static float
run_turns(nir_shader *s, float input)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> values(
      impl->ssa_alloc);
   float result = NAN;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               values[lc->def.index][c] = lc->value[c];
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_infos[intr->intrinsic].has_dest)
               result = values[intr->src[0].ssa->index][0].f32;
            else if (intr->intrinsic !=
                     nir_intrinsic_load_local_invocation_index)
               values[intr->def.index][0].f32 = input;
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info *info = &nir_op_infos[alu->op];
            nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
            nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
            unsigned bit_size = nir_alu_type_get_type_size(info->output_type)
                                   ? 0
                                   : alu->def.bit_size;
            for (unsigned i = 0; i < info->num_inputs; ++i) {
               nir_def *def = alu->src[i].src.ssa;
               for (unsigned c = 0;
                    c < nir_ssa_alu_instr_src_components(alu, i); ++c)
                  src[i][c] = values[def->index][alu->src[i].swizzle[c]];
               srcs[i] = src[i];
               if (!bit_size &&
                   !nir_alu_type_get_type_size(info->input_types[i]))
                  bit_size = def->bit_size;
            }
            if (alu->op == nir_op_fsinc_agx3 && !std::isnan(src[0][0].f32))
               EXPECT_LE(fabsf(src[0][0].f32), 1.0f) << "input " << input;
            uint16_t poison = 0;
            nir_eval_const_opcode(alu->op, values[alu->def.index].data(),
                                  &poison, alu->def.num_components,
                                  bit_size ? bit_size : 32, srcs, 0);
         }
      }
   }

   return result;
}

static void (*const native_trig_preprocess[])(nir_shader *) = {
   agx_preprocess_nir_g17p,
   agx_preprocess_nir_m5,
   agx_preprocess_nir_g18g,
};

TEST(LowerMath, NearestTurnTrigDropsQuarterReduction)
{
   for (auto preprocess : native_trig_preprocess) {
      nir_builder s = build_turns(nir_op_fsin, TURNS_NEAREST, preprocess);
      EXPECT_EQ(count_op(s.shader, nir_op_ffma), 3u);
      EXPECT_EQ(count_op(s.shader, nir_op_bcsel), 1u);
      EXPECT_EQ(count_op(s.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_op(s.shader, nir_op_bittest_select_agx3), 0u);
      ralloc_free(s.shader);

      nir_builder c = build_turns(nir_op_fcos, TURNS_NEAREST, preprocess);
      EXPECT_EQ(count_op(c.shader, nir_op_ffma), 2u);
      EXPECT_EQ(count_op(c.shader, nir_op_bcsel), 1u);
      EXPECT_EQ(count_op(c.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_op(c.shader, nir_op_bittest_select_agx3), 0u);
      ralloc_free(c.shader);
   }
}

TEST(LowerMath, UnboundedTrigKeepsRangeChecks)
{
   for (nir_op op : {nir_op_fsin, nir_op_fcos}) {
      /* An unknown argument can be large or infinite. */
      nir_builder raw = build_turns(op, TURNS_RAW, agx_preprocess_nir_m5);
      EXPECT_EQ(count_op(raw.shader, nir_op_ffma), 4u);
      EXPECT_EQ(count_op(raw.shader, nir_op_feq), 1u);
      ralloc_free(raw.shader);

      /* A whole turn needs the quarter reduction, but no range check. */
      nir_builder sat = build_turns(op, TURNS_SAT, agx_preprocess_nir_m5);
      EXPECT_EQ(count_op(sat.shader, nir_op_ffma), 4u);
      EXPECT_EQ(count_op(sat.shader, nir_op_feq), 0u);
      ralloc_free(sat.shader);
   }
}

TEST(LowerMath, NearestTurnTrigSkipsRedundantFraction)
{
   for (nir_op op : {nir_op_fsin, nir_op_fcos}) {
      for (auto kind : {TURNS_TRUNC_NEAREST, TURNS_FMA_TRUNC_NEAREST}) {
         nir_builder b = build_turns(op, kind, agx_preprocess_nir_m5);
         EXPECT_EQ(count_op(b.shader, nir_op_ftrunc), 0u);
         EXPECT_EQ(count_op(b.shader, nir_op_fround_even), 1u);
         ralloc_free(b.shader);
      }

      nir_builder b =
         build_turns(op, TURNS_EXACT_TRUNC_NEAREST, agx_preprocess_nir_m5);
      EXPECT_EQ(count_op(b.shader, nir_op_ftrunc), 1u);
      ralloc_free(b.shader);
   }
}

TEST(LowerMath, NearestTurnTrigValues)
{
   for (nir_op op : {nir_op_fsin, nir_op_fcos}) {
      nir_builder b =
         build_turns(op, TURNS_TRUNC_NEAREST, agx_preprocess_nir_m5);
      auto check = [&](float z) {
         const double turns = (double)z - nearbyint((double)z);
         const double angle = turns * 6.283185307179586;
         const double want = op == nir_op_fsin ? sin(angle) : cos(angle);
         EXPECT_NEAR(run_turns(b.shader, z), want, 4e-7) << "turns " << z;
      };

      /* Every eighth of a turn and its neighbours, over several turns. */
      for (int i = -40; i <= 40; ++i) {
         float lo = i / 8.0f, hi = lo;
         check(lo);
         for (unsigned n = 0; n < 40; ++n) {
            check(lo = nextafterf(lo, -INFINITY));
            check(hi = nextafterf(hi, INFINITY));
         }
      }
      for (unsigned i = 0; i < 20000; ++i)
         check((i * 0.61803398875f) / 5000.0f - 1.2f);

      EXPECT_EQ(run_turns(b.shader, 0.0f), op == nir_op_fsin ? 0.0f : 1.0f);
      EXPECT_TRUE(std::isnan(run_turns(b.shader, INFINITY)));
      EXPECT_TRUE(std::isnan(run_turns(b.shader, NAN)));
      ralloc_free(b.shader);
   }
}

TEST(LowerMath, TrigCappedMagnitude)
{
   for (auto preprocess : native_trig_preprocess) {
      for (unsigned bits : {16u, 32u}) {
         for (bool half : {false, true}) {
            const float scale = half ? 0x1.921fb6p+0f : 0x1.921fb6p+1f;
            for (bool absolute : {false, true}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "capped magnitude");
               b.fp_math_ctrl = nir_fp_no_fast_math;
               nir_def *addr = nir_imm_int64(&b, 0x1000);
               nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
               nir_def *x = nir_f2fN(&b, v, bits);
               nir_def *cap = nir_imm_floatN_t(&b, 2.0f, bits);
               if (absolute)
                  x = nir_fabs(&b, x);
               x = bits == 16 ? nir_fmin(&b, x, cap) : nir_fmin(&b, cap, x);
               x = nir_fmul_imm(&b, nir_f2f32(&b, x), scale);
               nir_store_global(&b, nir_fsin(&b, x), addr, .align_mul = 4);
               preprocess(b.shader);
               nir_opt_dce(b.shader);

               /* An upper bound by itself still admits negative infinity. */
               EXPECT_EQ(count_op(b.shader, nir_op_ffma),
                         absolute && half ? 3u : 4u);
               EXPECT_EQ(count_op(b.shader, nir_op_feq), absolute ? 0u : 1u);
               if (absolute) {
                  for (float z : {-INFINITY, -2.0f, -1.5f, -0.0f, 0.0f, 0.5f,
                                  1.0f, 2.0f, INFINITY, NAN}) {
                     float angle = fminf(fabsf(z), 2.0f) * scale;
                     EXPECT_NEAR(run_turns(b.shader, z), sinf(angle), 4e-7);
                  }
               }
               ralloc_free(b.shader);
            }
         }
      }
   }
}

TEST(LowerMath, GuardedOrderedSign)
{
   for (bool reversed : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ordered sign");
      b.fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *addr = nir_imm_int64(&b, 0x1000);
      nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *pos = nir_flt(&b, zero, x);
      nir_def *neg = nir_flt(&b, x, reversed ? zero : nir_imm_float(&b, 1.0f));
      nir_def *one = nir_imm_int(&b, 1);
      nir_def *diff = nir_isub(&b, nir_bcsel(&b, pos, one, zero),
                               nir_bcsel(&b, neg, one, zero));
      nir_def *sign = nir_i2f32(&b, diff);
      sign = nir_bcsel(&b, nir_fneu(&b, x, zero), sign, zero);
      nir_store_global(&b, sign, addr, .align_mul = 4);

      EXPECT_EQ(agx_nir_fuse_selects(b.shader), reversed);
      nir_opt_dce(b.shader);
      nir_opt_cse(b.shader);
      agx_nir_opt_bcsel_guard(b.shader);
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_op(b.shader, nir_op_isub), reversed ? 0u : 1u);
      EXPECT_EQ(count_op(b.shader, nir_op_i2f32), reversed ? 0u : 1u);
      for (float v : {-INFINITY, -1.0f, -0.0f, 0.0f, 0.5f, 1.0f,
                      INFINITY, NAN}) {
         const float want =
            v == 0 ? 0 : int(v > 0) - int(v < (reversed ? 0.0f : 1.0f));
         EXPECT_EQ(fui(run_turns(b.shader, v)), fui(want));
      }
      ralloc_free(b.shader);
   }
}
