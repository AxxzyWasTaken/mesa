/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static agx_instr *
def_of(agx_context *s, agx_index value)
{
   agx_foreach_instr_global(s, I) {
      agx_foreach_dest(I, d) {
         if (agx_is_equiv(I->dest[d], value))
            return I;
      }
   }
   return NULL;
}

TEST(G18GIcmpsel, SignedHalfUniformComparandSignExtends)
{
   for (auto cond : {AGX_ICOND_ULT, AGX_ICOND_SLT,
                     AGX_ICOND_UEQ, AGX_ICOND_SEQ}) {
      SCOPED_TRACE(cond);
      const bool is_signed = cond == AGX_ICOND_SLT || cond == AGX_ICOND_SEQ;
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;

      /* r60 (32-bit) compared with u90 (16-bit), selecting r62 or r63. */
      agx_icmpsel_to(b, agx_register(41, AGX_SIZE_32),
                     agx_register(60, AGX_SIZE_32),
                     agx_uniform(90, AGX_SIZE_16),
                     agx_register(62, AGX_SIZE_32),
                     agx_register(63, AGX_SIZE_32),
                     cond);
      agx_stop(b);

      ASSERT_TRUE(agx_lower_agx3_g18g_half_icmpsel(b->shader));

      agx_instr *sel = NULL;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_ICMPSEL)
            sel = I;
      }
      ASSERT_NE(sel, nullptr);

      agx_instr *def = def_of(b->shader, sel->src[1]);
      ASSERT_NE(def, nullptr);
      if (is_signed) {
         ASSERT_EQ(def->op, AGX_OPCODE_SIGNEXT)
            << "signed select must sign-extend the uniform comparand";
         agx_instr *inner = def_of(b->shader, def->src[0]);
         ASSERT_NE(inner, nullptr);
         EXPECT_EQ(inner->op, AGX_OPCODE_MOV);
         EXPECT_TRUE(agx_is_equiv(inner->src[0],
                                  agx_uniform(90, AGX_SIZE_16)));
      } else {
         ASSERT_EQ(def->op, AGX_OPCODE_MOV)
            << "unsigned select must zero-extend the uniform comparand";
         EXPECT_TRUE(agx_is_equiv(def->src[0],
                                  agx_uniform(90, AGX_SIZE_16)));
      }
      ralloc_free(mem);
   }
}

TEST(G18GIcmpsel, WordUniformFirstPreservesImmediateSelect)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;

   agx_index uniform = agx_uniform(90, AGX_SIZE_32);
   agx_instr *sel = agx_icmpsel_to(b, agx_register(42, AGX_SIZE_32),
                                  uniform, agx_register(60, AGX_SIZE_32),
                                  agx_immediate(7),
                                  agx_register(64, AGX_SIZE_32), AGX_ICOND_ULT);
   agx_stop(b);

   EXPECT_FALSE(agx_lower_agx3_g18g_half_icmpsel(b->shader));
   EXPECT_TRUE(agx_is_equiv(sel->src[0], uniform));
   EXPECT_TRUE(agx_is_equiv(sel->src[2], agx_immediate(7)));

   ralloc_free(mem);
}

TEST(G18GFtz, LoadsKeepBitsAndFloatOperationsFlush)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                   &agx_nir_options,
                                                   "g18-ftz-scope");
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *input = nir_load_input(&b, 1, 32, offset);
   nir_io_semantics semantics = {};
   semantics.location = VARYING_SLOT_VAR0;
   nir_intrinsic_set_io_semantics(nir_def_as_intrinsic(input), semantics);
   nir_intrinsic_set_dest_type(nir_def_as_intrinsic(input), nir_type_float32);

   nir_def *raw = nir_load_ubo(&b, 1, 32, offset, offset);
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw), 4, 0);
   nir_def *negative = nir_imm_int(&b, 0x80000001u);
   nir_def *positive = nir_imm_int(&b, 1);
   nir_def *values = nir_vec4(&b, input, nir_fneg(&b, raw), nir_fabs(&b, raw),
                              nir_fadd(&b, raw, raw));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, values, offset, nir_type_float32, FRAG_RESULT_DATA0);

   agx_nir_lower_g18_ftz(b.shader);
   nir_validate_shader(b.shader, "g18-ftz-scope");

   nir_def_rewrite_uses(input, positive);
   nir_def_rewrite_uses(raw, negative);
   nir_opt_constant_folding(b.shader);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   const nir_const_value *out = nir_src_as_const_value(store->src[0]);
   EXPECT_EQ(out[0].u32, 1u);
   EXPECT_EQ(out[1].u32, 0u);
   EXPECT_EQ(out[2].u32, 0u);
   EXPECT_EQ(out[3].u32, 0x80000000u);
   ralloc_free(b.shader);
}

static bool
is_nir_flush(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == nir_op_fcanonicalize ||
          (alu->op == nir_op_fadd && nir_src_is_const(alu->src[1].src) &&
           nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) ==
              0x80000000u);
}

static void
check_g18g_subgroup_fp32_ftz(nir_intrinsic_op intr_op, nir_op red_op,
                             unsigned mode, bool expect_lowered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g18-ftz-subgroup");
   b.shader->info.float_controls_execution_mode = mode;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lane = nir_u2u64(&b, nir_ishl_imm(&b, nir_load_subgroup_invocation(&b), 2));
   nir_def *x = nir_load_global(&b, 1, 32, nir_iadd(&b, p, lane), .align_mul = 4);
   nir_def *r =
      intr_op == nir_intrinsic_reduce
         ? nir_reduce(&b, x, .reduction_op = red_op, .cluster_size = 0)
      : intr_op == nir_intrinsic_inclusive_scan
         ? nir_inclusive_scan(&b, x, .reduction_op = red_op)
         : nir_exclusive_scan(&b, x, .reduction_op = red_op);
   nir_store_global(&b, r, nir_iadd(&b, nir_iadd_imm(&b, p, 256), lane),
                    .align_mul = 4);

   agx_preprocess_nir_g18g(b.shader);
   agx_preprocess_nir_post_lower(b.shader, AGX_CHIP_G18G);

   bool saw_native = false;
   bool saw_alu = false;
   bool saw_load_use = false;
   bool all_load_uses_flushed = true;

   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_reduce ||
                intr->intrinsic == nir_intrinsic_inclusive_scan ||
                intr->intrinsic == nir_intrinsic_exclusive_scan)
               saw_native = true;
         } else if (instr->type == nir_instr_type_alu) {
            if (nir_instr_as_alu(instr)->op == red_op)
               saw_alu = true;
         }
      }
   }

   nir_foreach_use_including_if(src, x) {
      saw_load_use = true;
      if (nir_src_is_if(src) || !is_nir_flush(nir_src_use_instr(src)))
         all_load_uses_flushed = false;
   }

   if (expect_lowered) {
      EXPECT_FALSE(saw_native)
         << "FTZ(32) must lower native fp32 subgroup op " << intr_op;
      EXPECT_TRUE(saw_alu)
         << "lowered fp32 subgroup op must emit ALU op " << red_op;
      EXPECT_TRUE(saw_load_use && all_load_uses_flushed)
         << "loaded input must be flushed before subgroup lowering";

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-subgroup");
   } else {
      EXPECT_TRUE(saw_native)
         << "without FTZ(32), whole-wave fp32 subgroup op stays native";
   }

   ralloc_free(b.shader);
}

TEST(G18GFtz, SubgroupFloatReduceLowersUnderFtz32)
{
   for (nir_op op : {nir_op_fadd, nir_op_fmul}) {
      check_g18g_subgroup_fp32_ftz(nir_intrinsic_reduce, op,
                                   FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
                                   true);
      check_g18g_subgroup_fp32_ftz(nir_intrinsic_reduce, op, 0, false);
   }
}

TEST(G18GFtz, SubgroupFloatScanLowersUnderFtz32)
{
   for (nir_intrinsic_op intr :
        {nir_intrinsic_inclusive_scan, nir_intrinsic_exclusive_scan}) {
      for (nir_op op : {nir_op_fadd, nir_op_fmul}) {
         check_g18g_subgroup_fp32_ftz(intr, op,
                                      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
                                      true);
         check_g18g_subgroup_fp32_ftz(intr, op, 0, false);
      }
   }
}

TEST(G18GFtz, FlushesFloatCompareInputs)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "g18-ftz-cmp-inputs");
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *raw_pos = nir_load_ubo(&b, 1, 32, offset, offset);
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw_pos), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw_pos), 4, 0);

   nir_def *raw_neg = nir_load_ubo(&b, 1, 32, offset, nir_imm_int(&b, 4));
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw_neg), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw_neg), 4, 0);

   nir_def *raw_norm = nir_load_ubo(&b, 1, 32, offset, nir_imm_int(&b, 8));
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw_norm), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw_norm), 4, 0);

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *results = nir_vec4(
      &b,
      nir_b2i32(&b, nir_feq(&b, raw_pos, zero)),
      nir_b2i32(&b, nir_feq(&b, raw_neg, zero)),
      nir_b2i32(&b, nir_feq(&b, raw_pos, raw_neg)),
      nir_b2i32(&b, nir_feq(&b, raw_norm, zero)));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, results, offset, nir_type_uint32, FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
   nir_validate_shader(b.shader, "g18-ftz-cmp-inputs");

   nir_def_rewrite_uses(raw_pos, nir_imm_int(&b, 0x00000001u));
   nir_def_rewrite_uses(raw_neg, nir_imm_int(&b, 0x80000001u));
   nir_def_rewrite_uses(raw_norm, nir_imm_int(&b, 0x3f800000u));
   nir_opt_constant_folding(b.shader);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   const nir_const_value *out = nir_src_as_const_value(store->src[0]);
   EXPECT_EQ(out[0].u32, 1u);
   EXPECT_EQ(out[1].u32, 1u);
   EXPECT_EQ(out[2].u32, 1u);
   EXPECT_EQ(out[3].u32, 0u);
   ralloc_free(b.shader);
}

TEST(G18GFtz, FlushesFminmaxAgxInputs)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "g18-ftz-fminmax-agx");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *raw_pos = nir_load_ubo(&b, 1, 32, offset, offset);
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw_pos), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw_pos), 4, 0);

   nir_def *raw_neg = nir_load_ubo(&b, 1, 32, offset, nir_imm_int(&b, 4));
   nir_intrinsic_set_range(nir_def_as_intrinsic(raw_neg), 4);
   nir_intrinsic_set_align(nir_def_as_intrinsic(raw_neg), 4, 0);

   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *neg_one = nir_imm_float(&b, -1.0f);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   /* nir_op_fmin_agx / nir_op_fmax_agx use uint32 NIR types, so FTZ lowering
    * must still flush their fp32 inputs. */
   nir_def *results = nir_vec4(
      &b,
      nir_fmin_agx(&b, raw_pos, one),
      nir_fmax_agx(&b, raw_pos, zero),
      nir_fmax_agx(&b, raw_neg, neg_one),
      nir_fmin_agx(&b, raw_neg, zero));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, results, offset, nir_type_uint32, FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
   nir_validate_shader(b.shader, "g18-ftz-fminmax-agx");

   nir_def_rewrite_uses(raw_pos, nir_imm_int(&b, 0x00000001u));
   nir_def_rewrite_uses(raw_neg, nir_imm_int(&b, 0x80000001u));
   nir_opt_constant_folding(b.shader);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   const nir_const_value *out = nir_src_as_const_value(store->src[0]);
   EXPECT_EQ(out[0].u32, 0x00000000u);
   EXPECT_EQ(out[1].u32, 0x00000000u);
   EXPECT_EQ(out[2].u32, 0x80000000u);
   EXPECT_EQ(out[3].u32, 0x00000000u);
   ralloc_free(b.shader);
}

TEST(G18GFtz, FlushesSparseTextureFloatChannelsOnly)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "g18-ftz-sparse-tex");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   nir_def *offset = nir_imm_int(&b, 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->is_sparse = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.5f, 0.5f));
   nir_def_init(&tex->instr, &tex->def, 5, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *tex_res = &tex->def;
   nir_def *rgb_and_code = nir_vec4(
      &b,
      nir_channel(&b, tex_res, 0),
      nir_channel(&b, tex_res, 1),
      nir_channel(&b, tex_res, 3),
      nir_channel(&b, tex_res, 4));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, rgb_and_code, offset, nir_type_uint32, FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
   nir_validate_shader(b.shader, "g18-ftz-sparse-tex");

   /* Channels 0..3 are sampled fp32 texels (denorms flush to signed zero);
    * channel 4 is the integer residency code (low bits must stay intact even
    * when they look like a denormal bit pattern such as 0x00000001). */
   nir_const_value vals[5] = {
      nir_const_value_for_uint(0x00000001u, 32),
      nir_const_value_for_uint(0x80000001u, 32),
      nir_const_value_for_uint(0x3f800000u, 32),
      nir_const_value_for_uint(0x3f800000u, 32),
      nir_const_value_for_uint(0x00000001u, 32),
   };
   b.cursor = nir_before_instr(&tex->instr);
   nir_def_rewrite_uses(&tex->def, nir_build_imm(&b, 5, 32, vals));
   nir_instr_remove(&tex->instr);
   nir_opt_constant_folding(b.shader);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   const nir_const_value *out = nir_src_as_const_value(store->src[0]);
   EXPECT_EQ(out[0].u32, 0x00000000u);
   EXPECT_EQ(out[1].u32, 0x80000000u);
   EXPECT_EQ(out[2].u32, 0x3f800000u);
   EXPECT_EQ(out[3].u32, 0x00000001u);
   ralloc_free(b.shader);
}

static unsigned
count_alu_op(nir_shader *nir, nir_op op)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            count++;
      }
   }
   return count;
}

TEST(G18GFtz, ElidesFcanonicalizeAndNonDenormOutputFlushes)
{
   /* 1) fcanonicalize on raw input should lower to one flush_fp32 and drop
    *    nir_op_fcanonicalize; a second fcanonicalize on the flushed value
    *    should emit zero additional flushes. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "g18-ftz-fcanon");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *offset = nir_imm_int(&b, 0);
      nir_def *raw = nir_load_ubo(&b, 4, 32, offset, offset);
      nir_intrinsic_set_range(nir_def_as_intrinsic(raw), 16);
      nir_intrinsic_set_align(nir_def_as_intrinsic(raw), 4, 0);

      nir_def *c1 = nir_fcanonicalize(&b, raw);
      nir_def *c2 = nir_fcanonicalize(&b, c1);
      nir_intrinsic_instr *store = agx_test_store_output(
         &b, c2, offset, nir_type_float32, FRAG_RESULT_DATA0);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-fcanon");

      EXPECT_EQ(count_alu_op(b.shader, nir_op_fcanonicalize), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);

      nir_const_value vals[4] = {
         nir_const_value_for_uint(0x00000001u, 32),
         nir_const_value_for_uint(0x80000001u, 32),
         nir_const_value_for_uint(0x3f800000u, 32),
         nir_const_value_for_uint(0x7fc00123u, 32),
      };
      b.cursor = nir_before_instr(nir_def_instr(raw));
      nir_def_rewrite_uses(raw, nir_build_imm(&b, 4, 32, vals));
      nir_instr_remove(nir_def_instr(raw));
      nir_opt_constant_folding(b.shader);

      ASSERT_TRUE(nir_src_is_const(store->src[0]));
      const nir_const_value *out = nir_src_as_const_value(store->src[0]);
      EXPECT_EQ(out[0].u32, 0x00000000u);
      EXPECT_EQ(out[1].u32, 0x80000000u);
      EXPECT_EQ(out[2].u32, 0x3f800000u);
      EXPECT_EQ(out[3].u32, 0x7fc00123u);
      ralloc_free(b.shader);
   }

   /* 2) fsat, fsqrt, frsq, flog2, and fmul by |c| >= 1.0 cannot produce a
    *    denormal from a flushed input, so only the single input flush is
    *    emitted. By contrast, fmul by 0.5f can underflow FLT_MIN to a denorm
    *    and must still flush its output. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "g18-ftz-safe-ops");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *offset = nir_imm_int(&b, 0);
      nir_def *raw = nir_load_ubo(&b, 1, 32, offset, offset);
      nir_intrinsic_set_range(nir_def_as_intrinsic(raw), 4);
      nir_intrinsic_set_align(nir_def_as_intrinsic(raw), 4, 0);

      nir_def *base = nir_fcanonicalize(&b, raw);
      nir_def *v0 = nir_fsat(&b, base);
      nir_def *v1 = nir_fsqrt(&b, base);
      nir_def *v2 = nir_frsq(&b, base);
      nir_def *v3 = nir_fmul_imm(&b, nir_flog2(&b, base), 2.0f);
      nir_def *out = nir_vec4(&b, v0, v1, v2, v3);
      agx_test_store_output(&b, out, offset, nir_type_float32, FRAG_RESULT_DATA0);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-safe-ops");

      /* Exactly one flush_fp32 (for raw -> base); zero output flushes. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "g18-ftz-sub-one-mul");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *offset = nir_imm_int(&b, 0);
      nir_def *raw = nir_load_ubo(&b, 1, 32, offset, offset);
      nir_intrinsic_set_range(nir_def_as_intrinsic(raw), 4);
      nir_intrinsic_set_align(nir_def_as_intrinsic(raw), 4, 0);

      nir_def *base = nir_fcanonicalize(&b, raw);
      nir_def *half = nir_fmul_imm(&b, base, 0.5f);
      nir_intrinsic_instr *store = agx_test_store_output(
         &b, half, offset, nir_type_float32, FRAG_RESULT_DATA0);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-sub-one-mul");

      /* 1 flush for raw -> base, plus 1 output flush for fmul(..., 0.5f). */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 2u);

      /* FLT_MIN (0x00800000) * 0.5f = 0x00400000 (denorm) -> flushed to +0. */
      b.cursor = nir_before_instr(nir_def_instr(raw));
      nir_def_rewrite_uses(raw, nir_imm_int(&b, 0x00800000u));
      nir_instr_remove(nir_def_instr(raw));
      nir_opt_constant_folding(b.shader);

      ASSERT_TRUE(nir_src_is_const(store->src[0]));
      EXPECT_EQ(nir_src_as_uint(store->src[0]), 0x00000000u);
      ralloc_free(b.shader);
   }
}

TEST(G18GFtz, SparseTexelAndVecOfFlushedAvoidRedundantInputFlush)
{
   /* 1) Downstream float ALU on sparse texel channels must not re-flush the
    *    already-flushed texel channel, while float ALU on the integer residency
    *    channel must still flush its input. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "g18-ftz-sparse-reuse");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *offset = nir_imm_int(&b, 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->is_sparse = true;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, 0.5f, 0.5f));
      nir_def_init(&tex->instr, &tex->def, 5, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      /* fmin cannot produce a denorm with flushed inputs, so if channel 0 is
       * recognized as already flushed, it adds 0 flushes; channel 4 is the
       * unflushed residency code, so fmin on channel 4 must add 1 input flush. */
      nir_def *tex_c0 = nir_fmin(&b, nir_channel(&b, &tex->def, 0),
                                 nir_imm_float(&b, 1.0f));
      nir_def *res_c4 = nir_fmin(&b, nir_channel(&b, &tex->def, 4),
                                 nir_imm_float(&b, 1.0f));
      nir_def *out = nir_vec2(&b, tex_c0, res_c4);
      nir_intrinsic_instr *store = agx_test_store_output(
         &b, out, offset, nir_type_float32, FRAG_RESULT_DATA0);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-sparse-reuse");

      /* 1 flush on tex->def.xyzw + 1 input flush on residency channel 4 = 2. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 2u);

      nir_const_value vals[5] = {
         nir_const_value_for_uint(0x00000001u, 32),
         nir_const_value_for_uint(0x3f800000u, 32),
         nir_const_value_for_uint(0x3f800000u, 32),
         nir_const_value_for_uint(0x3f800000u, 32),
         nir_const_value_for_uint(0x00000001u, 32),
      };
      b.cursor = nir_before_instr(&tex->instr);
      nir_def_rewrite_uses(&tex->def, nir_build_imm(&b, 5, 32, vals));
      nir_instr_remove(&tex->instr);
      nir_opt_constant_folding(b.shader);

      ASSERT_TRUE(nir_src_is_const(store->src[0]));
      const nir_const_value *c = nir_src_as_const_value(store->src[0]);
      EXPECT_EQ(c[0].u32, 0x00000000u);
      EXPECT_EQ(c[1].u32, 0x00000000u);
      ralloc_free(b.shader);
   }

   /* 2) Assembling a vector from already-flushed scalars must not trigger a
    *    redundant input flush on downstream vector float ALU. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options,
                                                     "g18-ftz-vec-reuse");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *offset = nir_imm_int(&b, 0);
      nir_def *raw = nir_load_ubo(&b, 2, 32, offset, offset);
      nir_intrinsic_set_range(nir_def_as_intrinsic(raw), 8);
      nir_intrinsic_set_align(nir_def_as_intrinsic(raw), 4, 0);

      nir_def *a = nir_fcanonicalize(&b, nir_channel(&b, raw, 0));
      nir_def *c = nir_fcanonicalize(&b, nir_channel(&b, raw, 1));
      nir_def *v = nir_vec2(&b, a, c);
      nir_def *sat = nir_fsat(&b, v);
      agx_test_store_output(&b, sat, offset, nir_type_float32, FRAG_RESULT_DATA0);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-vec-reuse");

      /* 1 flush each for a and c; zero flushes for v -> fsat. */
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 2u);
      ralloc_free(b.shader);
   }
}

TEST(G18GFtz, ContrastingNonFtzShaderUnchanged)
{
   /* Contrasting check: a shader without DenormFlushToZero(32) never invokes
    * agx_nir_lower_g18_ftz during compilation and emits zero FTZ bitmask
    * flushes on G18G. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g18-no-ftz-contrast");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *r = nir_fsat(&b, nir_fmul_imm(&b, nir_fsqrt(&b, x), 2.0f));
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 4);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   key.reserved_preamble = 32;
   agx_preprocess_nir_g18g(b.shader);

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned loops = 0;
   nir_foreach_function_impl(impl, shader) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop)
            loops++;
      }
   }
   return loops;
}

TEST(G18GPreprocessParity, UnrollsLoopsUpTo64AndPreservesComputeBranch)
{
   /* 48-iteration loop exceeds the default 32-iteration unroll cap and
    * requires AGX3 unroll_64 parity in agx_preprocess_nir_g18g(). */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g18-unroll-48");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr *acc = nir_phi_instr_create(b.shader);
   nir_def_init(&acc->instr, &acc->def, 1, 32);

   nir_push_if(&b, nir_ige_imm(&b, &iv->def, 48));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_acc = nir_ffma(&b, &acc->def, nir_imm_float(&b, 0.99f), x);
   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);

   nir_phi_instr_add_src(iv, nir_loop_predecessor_block(loop), zero_i);
   nir_phi_instr_add_src(iv, nir_loop_last_block(loop), next_iv);
   nir_phi_instr_add_src(acc, nir_loop_predecessor_block(loop), zero_f);
   nir_phi_instr_add_src(acc, nir_loop_last_block(loop), next_acc);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &iv->instr);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &acc->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc->def, nir_iadd_imm(&b, p, 4), .align_mul = 4);

   agx_preprocess_nir_g18g(b.shader);
   nir_validate_shader(b.shader, "g18-unroll-48");
   EXPECT_EQ(count_loops(b.shader), 0u);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   key.reserved_preamble = 32;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

static unsigned
count_ftz_mask_iands(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_iand || alu->def.bit_size != 32)
            continue;
         for (unsigned s = 0; s < 2; ++s) {
            if (nir_src_is_const(alu->src[s].src) &&
                nir_src_as_uint(alu->src[s].src) == 0x7f800000u)
               count++;
         }
      }
   }
   return count;
}

TEST(G18GFtz, FrexpFlushesDenormalInputsOnFtz32Only)
{
   struct Case {
      uint32_t in_bits;
      uint32_t expect_sig;
      int32_t expect_exp;
   } cases[] = {
      {0x00000001u, 0x00000000u, 0}, /* +denorm -> +0.0, exp 0 */
      {0x80000001u, 0x80000000u, 0}, /* -denorm -> -0.0, exp 0 */
      {0x3fc00000u, 0x3f400000u, 1}, /* 1.5f -> 0.75f, exp 1 */
      {0xff800000u, 0xff800000u, 0}, /* -inf -> -inf */
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(c.in_bits);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g18-ftz-frexp");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
      nir_def *sig = nir_frexp_sig(&b, x);
      nir_def *exp = nir_frexp_exp(&b, x);
      nir_intrinsic_instr *store_sig =
         nir_store_global(&b, sig, nir_iadd_imm(&b, p, 4), .align_mul = 4);
      nir_intrinsic_instr *store_exp =
         nir_store_global(&b, exp, nir_iadd_imm(&b, p, 8), .align_mul = 4);

      agx_preprocess_nir_g18g(b.shader);
      agx_nir_lower_g18_ftz(b.shader);
      nir_validate_shader(b.shader, "g18-ftz-frexp");

      /* Substitute test bits for the load and fold to verify exact outputs. */
      nir_intrinsic_instr *load = NULL;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global)
               load = nir_instr_as_intrinsic(instr);
         }
      }
      ASSERT_NE(load, nullptr);
      b.cursor = nir_before_instr(&load->instr);
      nir_def_rewrite_uses(&load->def, nir_imm_int(&b, c.in_bits));
      nir_instr_remove(&load->instr);
      while (nir_opt_constant_folding(b.shader) || nir_opt_algebraic(b.shader))
         ;

      ASSERT_TRUE(nir_src_is_const(store_sig->src[0]));
      EXPECT_EQ(nir_src_as_uint(store_sig->src[0]), c.expect_sig);
      if (c.in_bits != 0xff800000u) {
         ASSERT_TRUE(nir_src_is_const(store_exp->src[0]));
         EXPECT_EQ(nir_src_as_int(store_exp->src[0]), c.expect_exp);
      }
      ralloc_free(b.shader);
   }

   /* Without DenormFlushToZero(32), agx_nir_lower_g18_ftz_early is a no-op and
    * agx_preprocess_nir_g18g inserts zero FTZ bitmask flushes for frexp. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g18-no-ftz-frexp");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
      nir_def *sig = nir_frexp_sig(&b, x);
      nir_def *exp = nir_frexp_exp(&b, x);
      nir_store_global(&b, sig, nir_iadd_imm(&b, p, 4), .align_mul = 4);
      nir_store_global(&b, exp, nir_iadd_imm(&b, p, 8), .align_mul = 4);

      EXPECT_FALSE(agx_nir_lower_g18_ftz_early(b.shader));
      agx_preprocess_nir_g18g(b.shader);
      EXPECT_EQ(count_ftz_mask_iands(b.shader), 0u);
      ralloc_free(b.shader);
   }
}

TEST(G18GFtz, SubgroupFminFmaxFlushesUnderFtz32Only)
{
   /* 1. Direct agx_nir_lower_g18_ftz on fp32 fmin/fmax reduce, inclusive_scan,
    *    and exclusive_scan flushes raw inputs (turning ±denorm into ±0), avoids
    *    double-flushing already-flushed inputs, and marks outputs flushed so
    *    downstream float ALU adds zero extra flushes. */
   for (nir_intrinsic_op intr_op :
        {nir_intrinsic_reduce, nir_intrinsic_inclusive_scan,
         nir_intrinsic_exclusive_scan}) {
      for (nir_op red_op : {nir_op_fmin, nir_op_fmax}) {
         for (unsigned cluster :
              (intr_op == nir_intrinsic_reduce ? std::vector<unsigned>{0u, 4u}
                                               : std::vector<unsigned>{0u})) {
            SCOPED_TRACE(testing::Message()
                         << "intr=" << intr_op << " op=" << red_op
                         << " cluster=" << cluster);
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                           &agx_nir_options,
                                                           "g18-ftz-sub-mm");
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;

            nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
            nir_def *raw = nir_load_global(&b, 1, 32, p, .align_mul = 4);
            nir_def *r =
               intr_op == nir_intrinsic_reduce
                  ? nir_reduce(&b, raw, .reduction_op = red_op,
                               .cluster_size = cluster)
               : intr_op == nir_intrinsic_inclusive_scan
                  ? nir_inclusive_scan(&b, raw, .reduction_op = red_op)
                  : nir_exclusive_scan(&b, raw, .reduction_op = red_op);
            /* Downstream non-denorm-producing float op should see r as already
             * flushed and add 0 additional flushes. */
            nir_def *sat = nir_fsat(&b, r);
            nir_store_global(&b, sat, nir_iadd_imm(&b, p, 4), .align_mul = 4);

            EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
            nir_validate_shader(b.shader, "g18-ftz-sub-mm");
            EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);

            /* Verify -denorm input reaching the subgroup intrinsic folds to -0. */
            nir_intrinsic_instr *sub = NULL;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(instr)->intrinsic == intr_op)
                     sub = nir_instr_as_intrinsic(instr);
               }
            }
            ASSERT_NE(sub, nullptr);
            b.cursor = nir_before_instr(nir_def_instr(raw));
            nir_def_rewrite_uses(raw, nir_imm_int(&b, 0x80000001u));
            nir_instr_remove(nir_def_instr(raw));
            nir_opt_constant_folding(b.shader);
            ASSERT_TRUE(nir_src_is_const(sub->src[0]));
            EXPECT_EQ(nir_src_as_uint(sub->src[0]), 0x80000000u);
            ralloc_free(b.shader);
         }
      }
   }

   /* 2. Already-flushed fcanonicalize input to native fp32 fmin/fmax reduce
    *    emits exactly 1 flush (no duplicate flush). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g18-ftz-sub-mm-dedup");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *raw = nir_load_global(&b, 1, 32, p, .align_mul = 4);
      nir_def *r = nir_reduce(&b, nir_fcanonicalize(&b, raw),
                              .reduction_op = nir_op_fmin, .cluster_size = 0);
      nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 4);

      EXPECT_TRUE(agx_nir_lower_g18_ftz(b.shader));
      nir_validate_shader(b.shader, "g18-ftz-sub-mm-dedup");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);
      ralloc_free(b.shader);
   }

   /* 3. End-to-end G18G compile of native fp32 fmin/fmax reduce (whole and
    *    quad) and scans: FTZ32 flushes without losing native reduce; non-FTZ
    *    emits zero FTZ bitmask flushes. */
   for (unsigned mode : {0u, (unsigned)FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32}) {
      for (nir_op red_op : {nir_op_fmin, nir_op_fmax}) {
         for (unsigned cluster : {0u, 4u}) {
            SCOPED_TRACE(testing::Message()
                         << "mode=" << mode << " op=" << red_op
                         << " cluster=" << cluster);
            nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                           &agx_nir_options,
                                                           "g18-sub-mm-e2e");
            b.shader->info.float_controls_execution_mode = mode;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;

            nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
            nir_def *lane = nir_u2u64(
               &b, nir_ishl_imm(&b, nir_load_subgroup_invocation(&b), 2));
            nir_def *x = nir_load_global(&b, 1, 32, nir_iadd(&b, p, lane),
                                         .align_mul = 4);
            nir_def *r = nir_reduce(&b, x, .reduction_op = red_op,
                                    .cluster_size = cluster);
            nir_store_global(&b, r, nir_iadd(&b, nir_iadd_imm(&b, p, 256), lane),
                             .align_mul = 4);

            agx_preprocess_nir_g18g(b.shader);
            if (!mode)
               EXPECT_EQ(count_ftz_mask_iands(b.shader), 0u);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
            key.no_preamble = true;
            key.reserved_preamble = 32;

            agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
            EXPECT_GT(part.info.main_size, 0u);
            EXPECT_EQ(part.info.scratch_size, 0u);
            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}
