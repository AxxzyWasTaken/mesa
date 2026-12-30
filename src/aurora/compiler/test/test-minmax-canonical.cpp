#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_constant_expressions.h"
extern "C" {
#include "agx_nir.h"
}

static unsigned count_alu_op(nir_shader *shader, nir_op op);

static nir_const_value
evaluate_minmax(nir_scalar value, nir_def *a, nir_def *b, uint64_t x,
                uint64_t y, unsigned mode)
{
   if (value.def == a || value.def == b)
      return nir_const_value_for_uint(value.def == a ? x : y,
                                      value.def->bit_size);
   if (nir_scalar_is_const(value))
      return nir_const_value_for_uint(nir_scalar_as_uint(value),
                                      value.def->bit_size);
   if (!nir_scalar_is_alu(value)) {
      ADD_FAILURE() << "Unexpected instruction";
      return {};
   }
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(value.def));
   const nir_op_info *info = &nir_op_infos[alu->op];
   nir_const_value sources[NIR_ALU_MAX_INPUTS] = {};
   nir_const_value *pointers[NIR_ALU_MAX_INPUTS] = {};
   unsigned bits = nir_alu_type_get_type_size(info->output_type) == 0
                   ? alu->def.bit_size : 0;
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      nir_scalar src = nir_scalar_chase_alu_src(value, i);
      sources[i] = evaluate_minmax(src, a, b, x, y, mode);
      pointers[i] = &sources[i];
      if (!bits && nir_alu_type_get_type_size(info->input_types[i]) == 0)
         bits = src.def->bit_size;
   }
   nir_const_value result = {};
   nir_eval_const_opcode(alu->op, &result, nullptr, 1, bits ? bits : 32,
                         pointers, mode);
   return result;
}

TEST(MinmaxCanonical, PreservesSpecialValuesAcrossWidthsAndFlushModes)
{
   for (unsigned bits : {16u, 32u, 64u}) {
      const unsigned fraction = bits == 16 ? 10 : bits == 32 ? 23 : 52;
      const uint64_t sign = uint64_t(1) << (bits - 1);
      const uint64_t mask = sign | (sign - 1);
      const uint64_t mantissa = (uint64_t(1) << fraction) - 1;
      const uint64_t exponent = (sign - 1) & ~mantissa;
      const unsigned ftz = bits == 16
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 : bits == 32
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32
         : FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64;
      for (bool flush : {false, true}) {
         for (bool maximum : {false, true}) {
            nir_builder nb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "selected minmax result");
            nb.shader->info.float_controls_execution_mode = flush ? ftz : 0;
            nb.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
            nir_def *a = agx_test_load_preamble(&nb, 1, bits, 0);
            nir_def *b = agx_test_load_preamble(&nb, 1, bits, 4);
            nir_def *out = maximum ? nir_fmax(&nb, a, b) : nir_fmin(&nb, a, b);
            nir_def *keep = nir_mov(&nb, out);
            ASSERT_TRUE(nir_lower_alu(nb.shader));
            nir_scalar result = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
            auto canonical = [&](uint64_t word) {
               return flush && !(word & exponent) ? word & sign : word;
            };
            auto nan = [&](uint64_t word) {
               return (word & exponent) == exponent && (word & mantissa);
            };
            auto check = [&](uint64_t x, uint64_t y) {
               x &= mask; y &= mask;
               const uint64_t quiet = uint64_t(1) << (fraction - 1);
               if (bits == 64 && ((nan(x) && !(x & quiet)) ||
                                  (nan(y) && !(y & quiet))))
                  return;
               uint64_t cx = canonical(x), cy = canonical(y);
               nir_const_value actual = evaluate_minmax(
                  result, a, b, x, y, flush ? ftz : 0);
               uint64_t got = nir_const_value_as_uint(actual, bits);
               if (nan(cx) && nan(cy)) {
                  EXPECT_TRUE(nan(got));
                  return;
               }
               uint64_t expected;
               if (nan(cx)) expected = cy;
               else if (nan(cy)) expected = cx;
               else if (!(cx & ~sign) && !(cy & ~sign))
                  expected = maximum ? cx & cy : cx | cy;
               else {
                  uint64_t ox = cx & sign ? (~cx & mask) : cx | sign;
                  uint64_t oy = cy & sign ? (~cy & mask) : cy | sign;
                  expected = (maximum ? ox > oy : ox < oy) ? cx : cy;
               }
               EXPECT_EQ(got, expected) << bits << " " << flush << " "
                  << maximum << " " << x << " " << y;
            };
            const uint64_t edges[] = {0, sign, 1, sign | 1, mantissa,
               sign | mantissa, mantissa + 1, sign | (mantissa + 1),
               exponent - 1, sign | (exponent - 1), exponent, sign | exponent,
               exponent | 1, sign | exponent | 1, exponent | mantissa,
               sign | exponent | mantissa};
            for (uint64_t x : edges)
               for (uint64_t y : edges) check(x, y);
            uint64_t random = 0x987654321fedcbaULL;
            for (unsigned i = 0; i < 10000; ++i) {
               random ^= random << 13; random ^= random >> 7;
               random ^= random << 17;
               uint64_t x = random;
               random ^= random << 13; random ^= random >> 7;
               random ^= random << 17;
               check(x, random);
            }
            nir_validate_shader(nb.shader, "selected minmax result");
            ralloc_free(nb.shader);
         }
      }
   }
}

TEST(MinmaxCanonical, FmulzAbsMinRewriteIsBitExactAcrossSpecialValues)
{
   for (unsigned bits : {16u, 32u}) {
      const unsigned fraction = bits == 16 ? 10 : 23;
      const uint64_t sign = uint64_t(1) << (bits - 1);
      const uint64_t mask = sign | (sign - 1);
      const uint64_t mantissa = (uint64_t(1) << fraction) - 1;
      const uint64_t exponent = (sign - 1) & ~mantissa;
      const unsigned ftz = bits == 16
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16
         : FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      for (bool flush : {false, true}) {
         for (bool use_fneu : {false, true}) {
            nir_builder nb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz abs min");
            nb.shader->info.float_controls_execution_mode = flush ? ftz : 0;
            nb.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
            nir_def *a = agx_test_load_preamble(&nb, 1, bits, 0);
            nir_def *b = agx_test_load_preamble(&nb, 1, bits, 4);
            nir_def *z = nir_imm_floatN_t(&nb, 0.0, bits);
            nir_def *aa = nir_fabs(&nb, a);
            nir_def *ab = nir_fabs(&nb, b);
            nir_def *mn = bits == 32 ? nir_fmin_agx(&nb, aa, ab)
                                     : nir_fmin(&nb, aa, ab);
            nir_def *prod = nir_fmul(&nb, a, b);
            nir_def *sel = use_fneu
               ? nir_bcsel(&nb, nir_fneu(&nb, mn, z), prod, z)
               : nir_bcsel(&nb, nir_feq(&nb, mn, z), z, prod);
            nir_def *keep = nir_mov(&nb, sel);
            nir_store_global(&nb, keep, nir_imm_int64(&nb, 0));

            nir_shader *ref = nir_shader_clone(NULL, nb.shader);
            ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
            NIR_PASS(_, nb.shader, nir_opt_dce);
            nir_validate_shader(nb.shader, "fmulz abs min");

            /* Confirm fabs and fmin[_agx] were eliminated while the 2-bcsel
             * cascade remains live. */
            unsigned fabs_cnt = 0, fmin_cnt = 0, bcsel_cnt = 0;
            nir_foreach_function_impl(impl, nb.shader) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_alu)
                        continue;
                     nir_op op = nir_instr_as_alu(instr)->op;
                     if (op == nir_op_fabs)
                        fabs_cnt++;
                     if (op == nir_op_fmin || op == nir_op_fmin_agx)
                        fmin_cnt++;
                     if (op == nir_op_bcsel)
                        bcsel_cnt++;
                  }
               }
            }
            EXPECT_EQ(fabs_cnt, 0u);
            EXPECT_EQ(fmin_cnt, 0u);
            EXPECT_EQ(bcsel_cnt, 2u);

            nir_def *ref_a = NULL, *ref_b = NULL, *ref_keep = NULL;
            nir_foreach_function_impl(impl, ref) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic == nir_intrinsic_load_preamble) {
                           if (nir_intrinsic_base(intr) == 0)
                              ref_a = &intr->def;
                           else
                              ref_b = &intr->def;
                        }
                     } else if (instr->type == nir_instr_type_alu &&
                                nir_instr_as_alu(instr)->op == nir_op_mov) {
                        ref_keep = &nir_instr_as_alu(instr)->def;
                     }
                  }
               }
            }
            ASSERT_NE(ref_a, nullptr);
            ASSERT_NE(ref_b, nullptr);
            ASSERT_NE(ref_keep, nullptr);

            nir_scalar opt_s = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
            nir_scalar ref_s = nir_scalar_chase_alu_src(nir_get_scalar(ref_keep, 0), 0);
            const uint64_t edges[] = {0, sign, 1, sign | 1, mantissa,
               sign | mantissa, mantissa + 1, sign | (mantissa + 1),
               exponent - 1, sign | (exponent - 1), exponent, sign | exponent,
               exponent | 1, sign | exponent | 1, exponent | mantissa,
               sign | exponent | mantissa};
            for (uint64_t x : edges) {
               for (uint64_t y : edges) {
                  uint64_t got = nir_const_value_as_uint(
                     evaluate_minmax(opt_s, a, b, x & mask, y & mask, flush ? ftz : 0), bits);
                  uint64_t exp_val = nir_const_value_as_uint(
                     evaluate_minmax(ref_s, ref_a, ref_b, x & mask, y & mask, flush ? ftz : 0), bits);
                  const bool got_nan = (got & exponent) == exponent && (got & mantissa);
                  const bool exp_nan = (exp_val & exponent) == exponent && (exp_val & mantissa);
                  if (got_nan && exp_nan)
                     continue;
                  EXPECT_EQ(got, exp_val) << bits << " " << flush << " " << use_fneu
                                          << " " << x << " " << y;
               }
            }
            ralloc_free(ref);
            ralloc_free(nb.shader);
         }
      }
   }
}

TEST(MinmaxCanonical, FmulzAbsMinEdgeCasesAndGuards)
{
   /* Negative non-zero constant must NOT be rewritten to a == 0.0:
    * min(|a|, -1.0) == 0.0 is always false, whereas a == 0.0 would be true
    * when a == 0. With fp_class analysis, feq(min(|a|, -1.0), 0.0) folds
    * directly to false (never to feq(a, 0.0)). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz neg const fold");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), nir_imm_float(&nb, -1.0f));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      EXPECT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      NIR_PASS(_, nb.shader, nir_opt_algebraic);
      NIR_PASS(_, nb.shader, nir_opt_dce);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 0u);
      ralloc_free(nb.shader);
   }

   /* Unknown possibly-negative operand must NOT be rewritten: when a == 0.0
    * and b == -1.0, min(|a|, b) == -1.0 != 0.0 whereas a == 0.0 is true. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz signed var guard");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *b = agx_test_load_preamble(&nb, 1, 32, 2);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), b);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_FALSE(agx_nir_opt_fmulz_abs_min(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Negative non-subnormal constant (-0.5f): fmin_agx(|a|, -0.5f) is always
    * -0.5f != 0.0f, so feq(mn, 0.0f) folds to false and sel simplifies to a
    * (never mis-rewritten to feq(a, 0.0f)). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz neg half guard");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), nir_imm_float(&nb, -0.5f));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_opt_dce(nb.shader);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), 0u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 0u);
      ralloc_free(nb.shader);
   }

   /* Positive subnormal lower bound via fmax_agx must NOT be treated as
    * non-zero under FTZ because the subnormal flushes to 0. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz fmax subnorm guard");
      nb.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mx = nir_fmax_agx(&nb, nir_fabs(&nb, a), nir_imm_int(&nb, 1u));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mx, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_FALSE(agx_nir_opt_fmulz_abs_min(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Positive subnormal constant must NOT be treated as positive non-zero
    * because under FTZ min(|a|, subnorm) flushes to 0 even when a != 0. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz subnorm const guard");
      nb.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), nir_imm_int(&nb, 1u));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_FALSE(agx_nir_opt_fmulz_abs_min(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Same operand (a == b) and positive constant collapse to a single bcsel. */
   for (bool use_pos_const : {false, true}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz single select");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *aa = nir_fabs(&nb, a);
      nir_def *rhs = use_pos_const ? nir_imm_float(&nb, 2.5f) : aa;
      nir_def *mn = nir_fmin_agx(&nb, aa, rhs);
      nir_def *other = nir_fadd(&nb, a, nir_imm_float(&nb, 1.0f));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), other);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      NIR_PASS(_, nb.shader, nir_opt_dce);
      nir_validate_shader(nb.shader, "fmulz single select");
      unsigned bcsels = 0, fabs_cnt = 0;
      nir_foreach_function_impl(impl, nb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               bcsels += (op == nir_op_bcsel);
               fabs_cnt += (op == nir_op_fabs);
            }
         }
      }
      EXPECT_EQ(bcsels, 1u);
      EXPECT_EQ(fabs_cnt, 0u);
      ralloc_free(nb.shader);
   }

   /* Direct feq(fabs(x), 0.0) and fneu(fneg(x), 0.0) strip redundant modifiers. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zero cmp strip");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *eq = nir_feq(&nb, nir_fabs(&nb, a), nir_imm_float(&nb, 0.0f));
      nir_def *ne = nir_fneu(&nb, nir_fneg(&nb, a), nir_imm_float(&nb, 0.0f));
      nir_store_global(&nb, nir_b2i32(&nb, nir_ior(&nb, eq, ne)),
                       nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      NIR_PASS(_, nb.shader, nir_opt_dce);
      nir_validate_shader(nb.shader, "zero cmp strip");
      unsigned mods = 0, cmps = 0;
      nir_foreach_function_impl(impl, nb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               mods += (op == nir_op_fabs || op == nir_op_fneg);
               cmps += (op == nir_op_feq || op == nir_op_fneu);
            }
         }
      }
      EXPECT_EQ(mods, 0u);
      EXPECT_EQ(cmps, 2u);
      ralloc_free(nb.shader);
   }

   /* Redundant zero guard around fmul(a, a) folds away completely, even when
    * preserve_signed_zero is set, because (+0)*(+0) == (-0)*(-0) == +0.0. */
   for (bool sz_pres : {false, true}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmul self zero guard");
      if (sz_pres)
         nb.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *sq = nir_fmul(&nb, a, a);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, a, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), sq);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "fmul self zero guard");
      unsigned bcsels = 0;
      nir_foreach_function_impl(impl, nb.shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_bcsel)
                  bcsels++;
      EXPECT_EQ(bcsels, 0u);
      ralloc_free(nb.shader);
   }

   /* Zero guard around fmul(a, finite_const) folds under nsz, but stays when
    * preserve_signed_zero is requested (since (-0.0)*c == -0.0 != +0.0). */
   for (bool sz_pres : {false, true}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmul finite partner");
      if (sz_pres)
         nb.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *prod = nir_fmul(&nb, a, nir_imm_float(&nb, 64.0f));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, a, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), prod);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      bool progress = agx_nir_opt_fmulz_abs_min(nb.shader);
      nir_validate_shader(nb.shader, "fmul finite partner");
      EXPECT_EQ(progress, !sz_pres);
      unsigned bcsels = 0;
      nir_foreach_function_impl(impl, nb.shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_bcsel)
                  bcsels++;
      EXPECT_EQ(bcsels, sz_pres ? 1u : 0u);
      ralloc_free(nb.shader);
   }

   /* Non-negative fmin_agx operand without explicit fabs (e.g. fsat) splits. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz nonneg operand");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *b = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *sb = nir_fsat(&nb, b);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), sb);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), nir_fmul(&nb, a, sb));
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "fmulz nonneg operand");
      unsigned fmins = 0, bcsels = 0;
      nir_foreach_function_impl(impl, nb.shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               if (instr->type == nir_instr_type_alu) {
                  nir_op op = nir_instr_as_alu(instr)->op;
                  fmins += (op == nir_op_fmin_agx);
                  bcsels += (op == nir_op_bcsel);
               }
      EXPECT_EQ(fmins, 0u);
      /* sb is finite (fsat), so feq(a, 0.0) also folds away leaving only feq(sb, 0.0). */
      EXPECT_EQ(bcsels, 1u);
      ralloc_free(nb.shader);
   }

   /* Open-coded signed-zero fmax tiebreaker:
    * - non-zero constant folds away completely via (c & 0x7fffffff) != 0;
    * - two fabs() operands fold away completely (neither can be -0.0);
    * - two general operands simplify to feq(a, b) unless FP32 denorms are preserved. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "open-coded sz fmax const");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *c = nir_imm_float(&nb, 0.0001f);
      nir_def *mm = nir_fmax_agx(&nb, a, c);
      nir_def *cond = nir_ieq_imm(&nb, nir_iand_imm(&nb, nir_ior(&nb, a, c), 0x7fffffffu), 0);
      nir_def *sel = nir_bcsel(&nb, cond, nir_iand(&nb, a, c), mm);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "open-coded sz fmax const");
      unsigned bcsels = 0, fmaxs = 0;
      nir_foreach_function_impl(impl, nb.shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               if (instr->type == nir_instr_type_alu) {
                  nir_op op = nir_instr_as_alu(instr)->op;
                  bcsels += (op == nir_op_bcsel);
                  fmaxs += (op == nir_op_fmax_agx);
               }
      EXPECT_EQ(bcsels, 0u);
      EXPECT_EQ(fmaxs, 1u);
      ralloc_free(nb.shader);
   }

   for (bool denorm_pres : {false, true}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "open-coded sz fmax general");
      if (denorm_pres)
         nb.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *b = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *mm = nir_fmax_agx(&nb, a, b);
      nir_def *cond = nir_ieq_imm(&nb, nir_iand_imm(&nb, nir_ior(&nb, a, b), 0x7fffffffu), 0);
      nir_def *sel = nir_bcsel(&nb, cond, nir_iand(&nb, a, b), mm);
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      bool progress = agx_nir_opt_fmulz_abs_min(nb.shader);
      nir_validate_shader(nb.shader, "open-coded sz fmax general");
      EXPECT_EQ(progress, !denorm_pres);
      unsigned feqs = 0, ieqs = 0;
      nir_foreach_function_impl(impl, nb.shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               if (instr->type == nir_instr_type_alu) {
                  nir_op op = nir_instr_as_alu(instr)->op;
                  feqs += (op == nir_op_feq);
                  ieqs += (op == nir_op_ieq);
               }
      EXPECT_EQ(feqs, denorm_pres ? 0u : 1u);
      EXPECT_EQ(ieqs, denorm_pres ? 1u : 0u);
      ralloc_free(nb.shader);
   }
}

static unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
   return n;
}

static unsigned
count_vector_load_const(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_load_const &&
                 nir_instr_as_load_const(instr)->def.num_components > 1;
   return n;
}

/* bcsel(ieq(iand(ior(a, b), 0x7fffffff), 0), iand(a, b), fmax_agx(a, b)) */
static nir_def *
open_coded_sz_fmax(nir_builder *nb, nir_def *a, nir_def *b)
{
   nir_def *cond = nir_ieq_imm(
      nb, nir_iand_imm(nb, nir_ior(nb, a, b), 0x7fffffffu), 0);
   return nir_bcsel(nb, cond, nir_iand(nb, a, b), nir_fmax_agx(nb, a, b));
}

TEST(MinmaxCanonical, OpenCodedSignedZeroTiebreakProofs)
{
   /* The tiebreak compares raw bits. An operand bounded by a subnormal
    * constant can flush to +-0 (fadd(u2f32(0), 0x1) or fmax_agx(-1.0, 0x1)
    * under FP32 FTZ), so it does not prove the tie dead: the select must stay
    * (in its 3-op feq form). A normal bound still removes it. */
   for (unsigned mode : {0u, (unsigned)FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32}) {
      for (bool use_fadd : {false, true}) {
         for (bool subnormal : {true, false}) {
            nir_builder nb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "sz tiebreak bound");
            nb.shader->info.float_controls_execution_mode = mode;
            nir_def *x = agx_test_load_preamble(&nb, 1, 32, 0);
            nir_def *b = agx_test_load_preamble(&nb, 1, 32, 4);
            nir_def *bound = subnormal ? nir_imm_int(&nb, 1)
                                       : nir_imm_float(&nb, 1.0f);
            nir_def *a = use_fadd ? nir_fadd(&nb, nir_u2f32(&nb, x), bound)
                                  : nir_fmax_agx(&nb, x, bound);
            nir_store_global(&nb, open_coded_sz_fmax(&nb, a, b),
                             nir_imm_int64(&nb, 0));
            ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
            nir_validate_shader(nb.shader, "sz tiebreak bound");
            EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), subnormal ? 1u : 0u)
               << "mode " << mode << " fadd " << use_fadd;
            EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), subnormal ? 1u : 0u);
            EXPECT_EQ(count_alu_op(nb.shader, nir_op_ieq), 0u);
            ralloc_free(nb.shader);
         }
      }
   }

   /* fsat(-0.0) may be -0.0 (NIR leaves the zero of fmax(-0.0, 0.0) open), so
    * two fsat operands keep the tiebreak; two fabs operands cannot be -0.0
    * and drop it. */
   for (bool use_fsat : {true, false}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sz tiebreak fsat");
      nir_def *x = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *a = use_fsat ? nir_fsat(&nb, x) : nir_fabs(&nb, x);
      nir_def *b = use_fsat ? nir_fsat(&nb, y) : nir_fabs(&nb, y);
      nir_store_global(&nb, open_coded_sz_fmax(&nb, a, b),
                       nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "sz tiebreak fsat");
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), use_fsat ? 1u : 0u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), use_fsat ? 1u : 0u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_fmax_agx), 1u);
      ralloc_free(nb.shader);
   }
}

TEST(MinmaxCanonical, FmulzAbsMinRescalarizesOnlyFoldedConstants)
{
   /* A fold that creates no constant leaves an existing vector constant
    * alone. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fold keeps vec const");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, a, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), nir_fmul(&nb, a, a));
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      nir_store_global(&nb, nir_imm_vec2(&nb, 1.0f, 2.0f), nir_imm_int64(&nb, 16));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "fold keeps vec const");
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 0u);
      EXPECT_EQ(count_vector_load_const(nb.shader), 1u);
      ralloc_free(nb.shader);
   }

   /* A folded compare that reaches a vector through constant folding, with no
    * constant-condition bcsel, still leaves only scalar constants. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "folded cmp to vec");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *cond = nir_ieq_imm(
         &nb, nir_iand_imm(&nb, nir_ior(&nb, a, nir_imm_float(&nb, 1.0f)),
                           0x7fffffffu), 0);
      nir_def *v = nir_vec2(&nb, nir_b2i32(&nb, cond),
                            nir_b2i32(&nb, nir_inot(&nb, cond)));
      nir_store_global(&nb, v, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "folded cmp to vec");
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_ieq), 0u);
      EXPECT_EQ(count_vector_load_const(nb.shader), 0u);
      ralloc_free(nb.shader);
   }
}

TEST(MinmaxCanonical, G18GFminmaxNegAndFmulzAbsMinCompile)
{
   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   key.reserved_preamble = 16;

   /* fneg(fmin_agx(fneg(a), fneg(b))) should fold via agx_nir_opt_fminmax_neg
    * on G18G so the redundant negation is eliminated compared to FTZ mode
    * where the pass is disabled. */
   auto compile_fminmax_neg = [&](bool ftz) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g18g fminmax neg");
      nb.shader->info.workgroup_size[0] = 64;
      nb.shader->info.workgroup_size[1] = 1;
      nb.shader->info.workgroup_size[2] = 1;
      if (ftz) {
         nb.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      }
      nir_def *base = agx_test_load_preamble(&nb, 1, 64, 0);
      nir_def *a = nir_load_global(&nb, 1, 32, base);
      nir_def *b = nir_load_global(&nb, 1, 32, nir_iadd_imm(&nb, base, 4));
      nir_def *m = nir_fmin_agx(&nb, nir_fneg(&nb, a), nir_fneg(&nb, b));
      nir_def *n = nir_fneg(&nb, m);
      nir_store_global(&nb, n, nir_iadd_imm(&nb, base, 8));

      agx_preprocess_nir(nb.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
      unsigned size = part.info.main_size;
      free(part.binary);
      ralloc_free(nb.shader);
      return size;
   };

   unsigned opt_size = compile_fminmax_neg(false);
   unsigned ftz_size = compile_fminmax_neg(true);
   EXPECT_GT(opt_size, 0u);
   EXPECT_LT(opt_size, ftz_size);

   /* fmulz(|a|, |b|) == 0 pattern compiles cleanly on G18G via
    * agx_nir_opt_fmulz_abs_min. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g18g fmulz abs min");
      nb.shader->info.workgroup_size[0] = 64;
      nb.shader->info.workgroup_size[1] = 1;
      nb.shader->info.workgroup_size[2] = 1;
      nir_def *base = agx_test_load_preamble(&nb, 1, 64, 0);
      nir_def *a = nir_load_global(&nb, 1, 32, base);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, a, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), nir_fmul(&nb, a, a));
      nir_store_global(&nb, sel, nir_iadd_imm(&nb, base, 4));

      agx_preprocess_nir(nb.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(nb.shader);
   }
}

TEST(MinmaxCanonical, AGX2FminmaxNegAndFmulzAbsMinCompile)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.reserved_preamble = 16;

   /* max(-a, -0.5) * max(-a, -0.5) folds via agx_nir_opt_fminmax_neg on AGX2
    * so the negation is eliminated compared to FTZ mode where the pass is
    * disabled. */
   auto compile_fminmax_neg = [&](bool ftz) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2 fminmax neg");
      nb.shader->info.workgroup_size[0] = 64;
      nb.shader->info.workgroup_size[1] = 1;
      nb.shader->info.workgroup_size[2] = 1;
      if (ftz) {
         nb.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      }
      nir_def *base = agx_test_load_preamble(&nb, 1, 64, 0);
      nir_def *a = nir_load_global(&nb, 1, 32, base);
      nir_def *m = nir_fmax_agx(&nb, nir_fneg(&nb, a), nir_imm_float(&nb, -0.5f));
      nir_def *sq = nir_fmul(&nb, m, m);
      nir_store_global(&nb, sq, nir_iadd_imm(&nb, base, 4));

      agx_preprocess_nir(nb.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
      unsigned instrs = part.info.stats.instrs;
      free(part.binary);
      ralloc_free(nb.shader);
      return instrs;
   };

   unsigned opt_instrs = compile_fminmax_neg(false);
   unsigned ftz_instrs = compile_fminmax_neg(true);
   EXPECT_GT(opt_instrs, 0u);
   EXPECT_LT(opt_instrs, ftz_instrs);

   /* fmin_agx(fabs(nz1), fabs(nz2)) == 0.0 ? 0.0 : nz1 * nz2 folds away the
    * dead zero guard via agx_nir_opt_fmulz_abs_min on AGX2. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2 fmulz abs min");
      nb.shader->info.workgroup_size[0] = 64;
      nb.shader->info.workgroup_size[1] = 1;
      nb.shader->info.workgroup_size[2] = 1;
      nir_def *base = agx_test_load_preamble(&nb, 1, 64, 0);
      nir_def *a = nir_load_global(&nb, 1, 32, base);
      nir_def *b = nir_load_global(&nb, 1, 32, nir_iadd_imm(&nb, base, 4));
      nir_def *nz1 = nir_fadd_imm(&nb, nir_fmul(&nb, a, a), 1.0f);
      nir_def *nz2 = nir_fadd_imm(&nb, nir_fmul(&nb, b, b), 2.0f);
      nir_def *m = nir_fmin_agx(&nb, nir_fabs(&nb, nz1), nir_fabs(&nb, nz2));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, m, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f),
                               nir_fmul(&nb, nz1, nz2));
      nir_store_global(&nb, sel, nir_iadd_imm(&nb, base, 8));

      agx_preprocess_nir(nb.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(nb.shader);
   }

   /* ior(feq(a, 0.0), feq(b, 0.0)) zero guards around fmul(a, b) drop any
    * guard whose partner is provably finite via nir_analyze_fp_class, and
    * feq(fsqrt(fmax_agx(x, 0.0001)), 0.0) folds away via fp_class. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ior mulz fp class");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *b = agx_test_load_preamble(&nb, 1, 32, 2);
      nir_def *fa = nir_fsat(&nb, a);
      nir_def *fb = nir_fsat(&nb, b);
      nir_def *z = nir_imm_float(&nb, 0.0f);
      nir_def *cond_both = nir_ior(&nb, nir_feq(&nb, fa, z), nir_feq(&nb, fb, z));
      nir_def *both = nir_bcsel(&nb, cond_both, z, nir_fmul(&nb, fa, fb));

      nir_def *nz = nir_fsqrt(&nb, nir_fmax_agx(&nb, a, nir_imm_float(&nb, 0.0001f)));
      nir_def *nz_sel = nir_bcsel(&nb, nir_feq(&nb, nz, z), z, nir_fmul(&nb, nz, b));

      nir_store_global(&nb, nir_fadd(&nb, both, nz_sel), nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "ior mulz fp class");
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 0u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), 0u);
      ralloc_free(nb.shader);
   }

   /* Preamble-hoisted fabs(u) is recognized across store_preamble/load_preamble
    * so post-preamble agx_nir_opt_fmulz_abs_min splits fmin_agx(u_abs, |x|)
    * and drops the u_abs zero guard when x is provably finite. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "preamble fmulz abs min");
      nir_function *pre_fn = nir_function_create(nb.shader, "preamble");
      pre_fn->is_preamble = true;
      nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
      nb.impl->preamble = pre_fn;
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_def *u_raw = nir_load_global(&pb, 1, 32, nir_imm_int64(&pb, 0x1000));
      agx_test_store_preamble(&pb, u_raw, 0);
      agx_test_store_preamble(&pb, nir_fabs(&pb, u_raw), 2);

      nir_def *u = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *u_abs = agx_test_load_preamble(&nb, 1, 32, 2);
      nir_def *x = nir_fsat(&nb, nir_load_global(&nb, 1, 32, nir_imm_int64(&nb, 0x2000)));
      nir_def *z = nir_imm_float(&nb, 0.0f);
      nir_def *mn = nir_fmin_agx(&nb, u_abs, nir_fabs(&nb, x));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, z), z, nir_fmul(&nb, u, x));
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0x3000));

      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_validate_shader(nb.shader, "preamble fmulz abs min");
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_fmin_agx), 0u);
      /* Only feq(x, 0.0) remains because u is unknown (may be inf) while x is finite. */
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 1u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), 1u);
      ralloc_free(nb.shader);
   }
}

namespace {

/* loop { c = <compare>(a, b, t); if (c) break; } */
struct AbsMinmaxLoop {
   nir_builder b;
   nir_def *x, *y, *t, *ax, *ay, *before, *keep;
   nir_loop *loop;
   nir_block *exits[2];
};

template <typename F>
AbsMinmaxLoop
abs_minmax_loop(unsigned bits, F compare)
{
   AbsMinmaxLoop l;
   l.b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                        "compare of absolute minimum");
   nir_builder *b = &l.b;
   b->fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
   l.x = agx_test_load_preamble(b, 1, bits, 0);
   l.y = agx_test_load_preamble(b, 1, bits, 4);
   l.before = nir_fmin(b, nir_fabs(b, l.x), nir_fabs(b, l.y));
   l.loop = nir_push_loop(b);
   l.ax = nir_fabs(b, l.x);
   l.ay = nir_fabs(b, l.y);
   l.keep = nir_mov(b, compare(l));
   nir_store_preamble(b, nir_b2i32(b, l.keep), .base = 100);
   for (unsigned i = 0; i < 2; ++i) {
      nir_push_if(b, i ? nir_ult_imm(b, nir_u2u32(b, l.x), 7) : l.keep);
      l.exits[i] = nir_cursor_current_block(b->cursor);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, l.loop);
   return l;
}

unsigned
count_minmax(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            n += op == nir_op_fmin || op == nir_op_fmin_agx ||
                 op == nir_op_fmax || op == nir_op_fmax_agx;
         }
      }
   }
   return n;
}

} // namespace

TEST(MinmaxCanonical, AbsMinmaxCompareIsExactForAllValues)
{
   for (unsigned bits : {16u, 32u}) {
      const unsigned fraction = bits == 16 ? 10 : 23;
      const uint64_t sign = uint64_t(1) << (bits - 1);
      const uint64_t one = bits == 16 ? 0x3c00 : 0x3f800000;
      const uint64_t mantissa = (uint64_t(1) << fraction) - 1;
      const uint64_t exponent = (sign - 1) & ~mantissa;
      const std::vector<uint64_t> edges = {
         0, sign, 1, sign | 1, mantissa, mantissa + 1, one, one + 1, sign | one,
         sign | (one + 1), exponent - 1, sign | (exponent - 1), exponent,
         sign | exponent, exponent | 1, sign | exponent | mantissa};

      for (unsigned form = 0; form < 32; ++form) {
         const bool max = form & 1, less = form & 2, swap = form & 4;
         const bool third = form & 8, agx = form & 16;
         if (agx && bits != 32)
            continue;

         for (uint64_t limit : edges) {
            auto l = abs_minmax_loop(bits, [&](AbsMinmaxLoop &l) {
               nir_builder *b = &l.b;
               auto pick = [&](nir_def *p, nir_def *q) {
                  if (agx)
                     return max ? nir_fmax_agx(b, p, q) : nir_fmin_agx(b, p, q);
                  return max ? nir_fmax(b, p, q) : nir_fmin(b, p, q);
               };
               nir_def *m = pick(l.ax, l.ay);
               if (third)
                  m = pick(l.x, m);
               l.t = nir_imm_intN_t(b, limit, bits);
               nir_def *p = swap ? l.t : m, *q = swap ? m : l.t;
               return less ? nir_flt(b, p, q) : nir_fge(b, p, q);
            });

            auto evaluate = [&] {
               std::vector<bool> r;
               nir_scalar s =
                  nir_scalar_chase_alu_src(nir_get_scalar(l.keep, 0), 0);
               for (uint64_t x : edges)
                  for (uint64_t y : edges)
                     r.push_back(evaluate_minmax(s, l.x, l.y, x, y, 0).b);
               return r;
            };

            /* True if one of the values passes: min < t, t >= min, t < max and
             * max >= t. The others need all of them to pass. */
            const bool any = max ? less == swap : less != swap;
            const std::vector<bool> before = evaluate();
            nir_validate_shader(l.b.shader, "before");
            ASSERT_EQ(agx_nir_opt_abs_minmax_compare(l.b.shader), any) << form;
            nir_validate_shader(l.b.shader, "after");
            NIR_PASS(_, l.b.shader, nir_opt_dce);
            EXPECT_EQ(count_minmax(l.b.shader) == 0, any) << form;
            EXPECT_EQ(before, evaluate()) << bits << " " << form << " " << limit;
            ralloc_free(l.b.shader);
         }
      }
   }
}

TEST(MinmaxCanonical, AbsMinmaxCompareGuards)
{
   auto less = [](AbsMinmaxLoop &l, nir_def *a, nir_def *b) {
      return nir_flt_imm(&l.b, nir_fmin(&l.b, a, b), 2.0);
   };
   auto progress = [](AbsMinmaxLoop l) {
      bool p = agx_nir_opt_abs_minmax_compare(l.b.shader);
      nir_validate_shader(l.b.shader, "guards");
      ralloc_free(l.b.shader);
      return p;
   };

   EXPECT_TRUE(progress(abs_minmax_loop(
      32, [&](AbsMinmaxLoop &l) { return less(l, l.ax, l.ay); })));

   /* A single absolute value */
   EXPECT_FALSE(progress(abs_minmax_loop(
      32, [&](AbsMinmaxLoop &l) { return less(l, l.ax, l.y); })));

   /* The minimum is needed anyway */
   EXPECT_FALSE(progress(abs_minmax_loop(32, [&](AbsMinmaxLoop &l) {
      nir_def *m = nir_fmin(&l.b, l.ax, l.ay);
      nir_store_preamble(&l.b, m, .base = 102);
      return nir_flt_imm(&l.b, m, 2.0);
   })));

   /* So is an absolute value */
   EXPECT_FALSE(progress(abs_minmax_loop(32, [&](AbsMinmaxLoop &l) {
      nir_store_preamble(&l.b, l.ax, .base = 102);
      return less(l, l.ax, l.ay);
   })));

   /* The minimum is computed before the loop */
   EXPECT_FALSE(progress(abs_minmax_loop(32, [&](AbsMinmaxLoop &l) {
      return nir_flt(&l.b, l.before, nir_load_global(&l.b, 1, 32,
                                                     nir_imm_int64(&l.b, 64)));
   })));

   /* Not in a loop */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "no loop");
   nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *y = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *m = nir_fmin(&b, nir_fabs(&b, x), nir_fabs(&b, y));
   nir_store_preamble(&b, nir_b2i32(&b, nir_flt_imm(&b, m, 2.0)), .base = 100);
   EXPECT_FALSE(agx_nir_opt_abs_minmax_compare(b.shader));
   ralloc_free(b.shader);
}

/* The absolute values that a phi after the loop reads are computed there. One phi
 * can read the same value from two exits. */
TEST(MinmaxCanonical, AbsMinmaxCompareMovesAbsAfterTheLoop)
{
   for (bool same : {false, true}) {
      auto l = abs_minmax_loop(32, [&](AbsMinmaxLoop &l) {
         return nir_flt_imm(&l.b, nir_fmin(&l.b, l.ax, l.ay), 2.0);
      });
      nir_block *after = nir_cursor_current_block(l.b.cursor);
      nir_phi_instr *phi = nir_phi_instr_create(l.b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, l.exits[0], l.ax);
      nir_phi_instr_add_src(phi, l.exits[1], same ? l.ax : l.ay);
      nir_instr_insert(nir_before_block(after), &phi->instr);
      l.b.cursor = nir_after_phis(after);
      nir_intrinsic_instr *store =
         nir_store_preamble(&l.b, &phi->def, .base = 102);
      nir_validate_shader(l.b.shader, "before");

      EXPECT_TRUE(agx_nir_opt_abs_minmax_compare(l.b.shader));
      nir_validate_shader(l.b.shader, "after");

      nir_alu_instr *abs = nir_src_as_alu(store->src[0]);
      ASSERT_NE(abs, nullptr);
      EXPECT_EQ(abs->op, nir_op_fabs);
      EXPECT_EQ(abs->instr.block, after);
      nir_phi_instr *inner = nir_src_as_phi(abs->src[0].src);
      ASSERT_NE(inner, nullptr);
      EXPECT_EQ(nir_phi_get_src_from_block(inner, l.exits[0])->src.ssa, l.x);
      EXPECT_EQ(nir_phi_get_src_from_block(inner, l.exits[1])->src.ssa,
                same ? l.x : l.y);
      ralloc_free(l.b.shader);
   }
}

TEST(MinmaxCanonical, CanonicalValueAndFmulzProofs)
{
   /* 1. agx_nir_opt_canonical_minmax: normal-bounded fmax_agx/fmin_agx, fsat,
    * and b2f32 are canonical and drop their explicit -0.0 flush, whereas a
    * wrong-sign or subnormal bound keeps its flush. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "canonical bounds");
      nir_def *x = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *c = nir_ine_imm(&nb, agx_test_load_preamble(&nb, 1, 32, 4), 0);
      nir_def *m_pos = nir_fmax_agx(&nb, x, nir_imm_float(&nb, 1.0f));
      nir_def *m_neg = nir_fmin_agx(&nb, x, nir_imm_float(&nb, -1.0f));
      nir_def *m_sat = nir_fmax_agx(&nb, nir_fsat(&nb, x), nir_b2f32(&nb, c));
      nir_def *m_wrong = nir_fmax_agx(&nb, x, nir_imm_float(&nb, -1.0f));
      nir_def *m_sub = nir_fmax_agx(&nb, x, nir_imm_int(&nb, 1));
      nir_def *nz = nir_imm_int(&nb, 0x80000000u);
      nir_store_global(&nb, nir_fadd(&nb, m_pos, nz), nir_imm_int64(&nb, 0));
      nir_store_global(&nb, nir_fadd(&nb, m_neg, nz), nir_imm_int64(&nb, 4));
      nir_store_global(&nb, nir_fadd(&nb, m_sat, nz), nir_imm_int64(&nb, 8));
      nir_store_global(&nb, nir_fadd(&nb, m_wrong, nz), nir_imm_int64(&nb, 12));
      nir_store_global(&nb, nir_fadd(&nb, m_sub, nz), nir_imm_int64(&nb, 16));

      ASSERT_TRUE(agx_nir_opt_canonical_minmax(nb.shader));
      nir_validate_shader(nb.shader, "canonical bounds");
      /* 3 canonical flushes removed; m_wrong and m_sub keep theirs. */
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_fadd), 2u);
      ralloc_free(nb.shader);
   }

   /* 2. agx_nir_opt_fmulz_abs_min: negative-bounded fmin_agx and finite
    * ffma(u, u, 1.0) prove non-zero; f2f32(fsat(h)) proves finite for nsz
    * zero-guard elision; ffma(x, x, |y|) proves non-negative for fmin split. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz extended proofs");
      nb.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *x = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *y = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *h = agx_test_load_preamble(&nb, 1, 16, 8);
      nir_def *u = nir_u2f32(&nb, agx_test_load_preamble(&nb, 1, 32, 12));
      nir_def *z = nir_imm_float(&nb, 0.0f);

      /* Positive: fmin_agx(x, -1.0) != 0.0 */
      nir_def *cmp_min = nir_feq(&nb, nir_fmin_agx(&nb, x, nir_imm_float(&nb, -1.0f)), z);
      /* Positive: ffma(u, u, 1.0) != 0.0 (u is finite u2f32) */
      nir_def *cmp_fma = nir_feq(&nb, nir_ffma(&nb, u, u, nir_imm_float(&nb, 1.0f)), z);
      /* Negative (FTZ): fmin_agx(x, -subnorm) can flush to -0.0 */
      nir_def *cmp_sub = nir_feq(&nb, nir_fmin_agx(&nb, x, nir_imm_int(&nb, 0x80000001u)), z);
      /* Negative (NaN): ffma(x, x, 1.0) with non-finite unknown x */
      nir_def *cmp_unk = nir_feq(&nb, nir_ffma(&nb, x, x, nir_imm_float(&nb, 1.0f)), z);
      /* Positive (nsz): zero-guard with finite partner f2f32(fsat(h)) */
      nir_def *fh = nir_f2f32(&nb, nir_fsat(&nb, h));
      nir_def *guard = nir_bcsel(&nb, nir_feq(&nb, x, z), z, nir_fmul(&nb, x, fh));
      /* Positive: fmin_agx(|x|, ffma(x, x, |y|)) == 0 splits */
      nir_def *nn = nir_ffma(&nb, x, x, nir_fabs(&nb, y));
      nir_def *split = nir_bcsel(&nb, nir_feq(&nb, nir_fmin_agx(&nb, nir_fabs(&nb, x), nn), z),
                                 z, nir_fmul(&nb, x, nn));

      nir_store_global(&nb, nir_b2i32(&nb, cmp_min), nir_imm_int64(&nb, 0));
      nir_store_global(&nb, nir_b2i32(&nb, cmp_fma), nir_imm_int64(&nb, 4));
      nir_store_global(&nb, nir_b2i32(&nb, cmp_sub), nir_imm_int64(&nb, 8));
      nir_store_global(&nb, nir_b2i32(&nb, cmp_unk), nir_imm_int64(&nb, 12));
      nir_store_global(&nb, guard, nir_imm_int64(&nb, 16));
      nir_store_global(&nb, split, nir_imm_int64(&nb, 20));

      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      nir_opt_dce(nb.shader);
      nir_validate_shader(nb.shader, "fmulz extended proofs");

      /* cmp_min and cmp_fma folded; cmp_sub, cmp_unk remain; split produces 2
       * cascaded feq(x, 0) / feq(nn, 0) bcsels and drops its fmin_agx. */
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_feq), 4u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_bcsel), 2u);
      EXPECT_EQ(count_alu_op(nb.shader, nir_op_fmin_agx), 1u);
      ralloc_free(nb.shader);
   }
}
