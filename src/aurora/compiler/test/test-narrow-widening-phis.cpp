/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_math.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

namespace {

static nir_shader *
create_cs_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b.shader;
}

static unsigned
count_phis_with_bitsize(nir_shader *s, unsigned bitsize)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (phi->def.bit_size == bitsize)
               count++;
         }
      }
   }
   return count;
}

static unsigned
count_alu_op(nir_shader *s, nir_op op, unsigned dst_bits = 0)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == op && (dst_bits == 0 || alu->def.bit_size == dst_bits))
               count++;
         }
      }
   }
   return count;
}

TEST(AgxNarrowWideningPhis, F2F32MultiUseFoldableArmPhi)
{
   nir_shader *s = create_cs_shader("f2f32_multi_use_phi");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x1000));
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
   nir_def *packed_a = nir_load_global(&b, 1, 32, addr);
   nir_def *packed_b = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
   nir_def *scale = nir_u2f32(&b, gid);
   nir_def *bias = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8));

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *a16 = nir_unpack_32_2x16_split_x(&b, packed_a);
   nir_def *a32 = nir_f2f32(&b, a16);
   nir_def *then_acc = nir_fmul(&b, scale, a32);

   nir_push_else(&b, nif);
   nir_def *b16 = nir_unpack_32_2x16_split_y(&b, packed_b);
   nir_def *b32 = nir_f2f32(&b, b16);
   nir_def *else_acc = nir_ffma(&b, scale, b32, bias);
   nir_pop_if(&b, nif);

   nir_def *phi_val = nir_if_phi(&b, a32, b32);
   nir_def *phi_acc = nir_if_phi(&b, then_acc, else_acc);
   nir_def *out = nir_ffma(&b, phi_val, scale, phi_acc);
   nir_store_global(&b, out, addr);

   nir_validate_shader(s, "before");
   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_validate_shader(s, "after");

   EXPECT_EQ(count_phis_with_bitsize(s, 16), 1u);
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 1u);

   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, F2F32UndefPreservesExact)
{
   nir_shader *s = create_cs_shader("f2f32_undef_exact");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x2000));
   nir_def *cond = nir_ine_imm(&b, gid, 0);
   nir_def *packed = nir_load_global(&b, 1, 32, addr);
   nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *h = nir_unpack_32_2x16_split_x(&b, packed);
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *w = nir_f2f32(&b, h);
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_else(&b, nif);
   nir_def *u = nir_undef(&b, 1, 32);
   nir_pop_if(&b, nif);

   nir_def *p = nir_if_phi(&b, w, u);
   nir_store_global(&b, nir_fmul(&b, p, scale), addr);

   nir_validate_shader(s, "before");
   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_opt_dce(s);
   nir_validate_shader(s, "after");

   EXPECT_EQ(count_phis_with_bitsize(s, 16), 1u);
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 0u);
   EXPECT_EQ(count_alu_op(s, nir_op_f2f32, 32), 1u);

   bool found_exact = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_f2f32) {
               EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl & nir_fp_exact,
                         nir_fp_exact);
               found_exact = true;
            }
         }
      }
   }
   EXPECT_TRUE(found_exact);

   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, RejectsSubnormalNanAndNonExactFloatConsts)
{
   const uint32_t bad_consts[] = {
      fui(_mesa_half_to_float(0x0001u)), /* FP16 smallest positive subnormal */
      0x7fc00001u,                       /* quiet NaN with payload */
      fui(0.3f),                         /* not exactly representable in FP16 */
   };

   for (uint32_t bits : bad_consts) {
      nir_shader *s = create_cs_shader("bad_const");
      s->info.float_controls_execution_mode |= FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x3000));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *w = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_push_else(&b, nif);
      nir_def *c = nir_imm_int(&b, bits);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, w, c);
      nir_store_global(&b, nir_fmul(&b, p, scale), addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true))
         << "should reject constant 0x" << std::hex << bits;
      EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
      ralloc_free(s);
   }

   /* -0.0f MUST be accepted (even under FTZ16) and preserve sign bit 0x8000. */
   nir_shader *s = create_cs_shader("neg_zero");
   s->info.float_controls_execution_mode |= FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x3000));
   nir_def *packed = nir_load_global(&b, 1, 32, addr);
   nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
   nir_def *w = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_push_else(&b, nif);
   nir_def *nz = nir_imm_float(&b, -0.0f);
   nir_pop_if(&b, nif);

   nir_def *p = nir_if_phi(&b, w, nz);
   nir_store_global(&b, nir_fmul(&b, p, scale), addr);

   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_validate_shader(s, "after_neg_zero");
   EXPECT_EQ(count_phis_with_bitsize(s, 16), 1u);

   bool found_neg_zero_16 = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 16 && lc->value[0].u16 == 0x8000u)
                  found_neg_zero_16 = true;
            }
         }
      }
   }
   EXPECT_TRUE(found_neg_zero_16);
   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, RejectsUnfoldableExternalArmAndMixedHalfFaluUses)
{
   /* Case 1: arm f2f32 feeds unfoldable store_global + phi -> must reject. */
   {
      nir_shader *s = create_cs_shader("unfoldable_arm_use");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4000));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *a32 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_store_global(&b, a32, addr);
      nir_push_else(&b, nif);
      nir_def *b32 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, a32, b32);
      nir_store_global(&b, p, nir_iadd_imm(&b, addr, 4));

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
      ralloc_free(s);
   }

   /* Case 2: fmul(a32, a32) (two half operands) is not foldable on AGX3B. */
   {
      nir_shader *s = create_cs_shader("unfoldable_fmul_hh");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4100));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *a32 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_def *sq = nir_fmul(&b, a32, a32);
      nir_push_else(&b, nif);
      nir_def *b32 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
      nir_def *z = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, a32, b32);
      nir_def *psq = nir_if_phi(&b, sq, z);
      nir_store_global(&b, nir_fadd(&b, p, psq), addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      ralloc_free(s);
   }

   /* Case 3: ffma(a32, fneg(y), z) is not foldable on AGX3B/G18G. */
   {
      nir_shader *s = create_cs_shader("unfoldable_ffma_neg");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4200));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      nir_def *z = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8));

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *a32 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_def *m = nir_ffma(&b, a32, nir_fneg(&b, y), z);
      nir_push_else(&b, nif);
      nir_def *b32 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, a32, b32);
      nir_def *pm = nir_if_phi(&b, m, z);
      nir_store_global(&b, nir_fadd(&b, p, pm), addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      ralloc_free(s);
   }

   /* Case 4: RoundingModeRTZ(32) disables FALU foldability assumption. */
   {
      nir_shader *s = create_cs_shader("rtz32_no_fold");
      s->info.float_controls_execution_mode |= FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4300));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *w = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_push_else(&b, nif);
      nir_def *c = nir_imm_float(&b, 1.0f);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, w, c);
      nir_store_global(&b, nir_fmul(&b, p, scale), addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      ralloc_free(s);
   }
}

TEST(AgxNarrowWideningPhis, RejectsLoopDeepeningPhiAndBcsel)
{
   /* Phi case (B1): loop-header phi with preheader widening arm + rare latch
    * widening arm feeding an unfoldable store_global inside the loop must NOT
    * move the conversion into the loop header. */
   {
      nir_shader *s = create_cs_shader("loop_deepen_phi_unfoldable");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4400));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *init = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));

      nir_phi_instr *iter_phi = nir_phi_instr_create(s);
      nir_def_init(&iter_phi->instr, &iter_phi->def, 1, 32);
      nir_phi_instr *val_phi = nir_phi_instr_create(s);
      nir_def_init(&val_phi->instr, &val_phi->def, 1, 32);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);
      b.cursor = nir_after_phis(hdr);

      nir_push_if(&b, nir_uge_imm(&b, &iter_phi->def, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_store_global(&b, &val_phi->def, addr); /* unfoldable in-loop use */
      nir_if *rare = nir_push_if(&b, nir_ieq_imm(&b, &iter_phi->def, 7));
      nir_def *y = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
      nir_pop_if(&b, rare);
      nir_def *next_v = nir_if_phi(&b, y, &val_phi->def);
      nir_def *next_i = nir_iadd_imm(&b, &iter_phi->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_pop_loop(&b, loop);

      nir_phi_instr_add_src(iter_phi, pre, zero);
      nir_phi_instr_add_src(iter_phi, latch, next_i);
      nir_phi_instr_add_src(val_phi, pre, init);
      nir_phi_instr_add_src(val_phi, latch, next_v);

      b.cursor = nir_before_block(hdr);
      nir_builder_instr_insert(&b, &iter_phi->instr);
      nir_builder_instr_insert(&b, &val_phi->instr);

      nir_validate_shader(s, "before");
      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
      ralloc_free(s);
   }

   /* bcsel case (B1): bcsel inside loop selecting between two preheader
    * widenings and feeding an unfoldable store must NOT sink conversion into
    * the loop. */
   {
      nir_shader *s = create_cs_shader("loop_deepen_bcsel_unfoldable");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4500));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *a = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_def *c = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));

      nir_phi_instr *iter_phi = nir_phi_instr_create(s);
      nir_def_init(&iter_phi->instr, &iter_phi->def, 1, 32);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);
      b.cursor = nir_after_phis(hdr);

      nir_push_if(&b, nir_uge_imm(&b, &iter_phi->def, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sel =
         nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, &iter_phi->def, 1), 0),
                   a, c);
      nir_store_global(&b, sel, addr);
      nir_def *next_i = nir_iadd_imm(&b, &iter_phi->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_pop_loop(&b, loop);

      nir_phi_instr_add_src(iter_phi, pre, zero);
      nir_phi_instr_add_src(iter_phi, latch, next_i);
      b.cursor = nir_before_block(hdr);
      nir_builder_instr_insert(&b, &iter_phi->instr);

      nir_validate_shader(s, "before");
      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      EXPECT_EQ(count_alu_op(s, nir_op_bcsel, 16), 0u);
      ralloc_free(s);
   }

   /* Chained header-phi case (B1 follow-up):
    *   init = f2f32(h0)  (preheader)
    *   loop {
    *     val = phi(init, next)  (header)
    *     if (c) z = f2f32(h1)
    *     out = phi(z, val)      (same depth as val, chained from header)
    *     store(out)             (unfoldable -> must reject out!)
    *     if (rare) y = f2f32(h2)
    *     next = phi(y, val)
    *   }
    * Plus a foldable consumer version (ffma(scale, out, acc)) that MUST narrow. */
   for (bool foldable : {false, true}) {
      nir_shader *s = create_cs_shader(
         foldable ? "chained_hdr_phi_foldable" : "chained_hdr_phi_unfoldable");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4580));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      nir_def *init = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));

      nir_phi_instr *iter_phi = nir_phi_instr_create(s);
      nir_def_init(&iter_phi->instr, &iter_phi->def, 1, 32);
      nir_phi_instr *val_phi = nir_phi_instr_create(s);
      nir_def_init(&val_phi->instr, &val_phi->def, 1, 32);
      nir_phi_instr *acc_phi = nir_phi_instr_create(s);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *fzero = nir_imm_float(&b, 0.0f);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_loop_first_block(loop);
      b.cursor = nir_after_phis(hdr);

      nir_push_if(&b, nir_uge_imm(&b, &iter_phi->def, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_if *c_if = nir_push_if(&b, nir_ieq_imm(&b, &iter_phi->def, 3));
      nir_def *z = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
      nir_pop_if(&b, c_if);
      nir_def *out_phi = nir_if_phi(&b, z, &val_phi->def);

      nir_def *next_acc = &acc_phi->def;
      if (foldable) {
         next_acc = nir_ffma(&b, scale, out_phi, &acc_phi->def);
      } else {
         nir_store_global(&b, out_phi, addr);
      }

      nir_if *rare_if = nir_push_if(&b, nir_ieq_imm(&b, &iter_phi->def, 7));
      nir_def *y = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_pop_if(&b, rare_if);
      nir_def *next_v = nir_if_phi(&b, y, &val_phi->def);
      nir_def *next_i = nir_iadd_imm(&b, &iter_phi->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_pop_loop(&b, loop);

      nir_phi_instr_add_src(iter_phi, pre, zero);
      nir_phi_instr_add_src(iter_phi, latch, next_i);
      nir_phi_instr_add_src(val_phi, pre, init);
      nir_phi_instr_add_src(val_phi, latch, next_v);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_phi_instr_add_src(acc_phi, latch, next_acc);

      b.cursor = nir_before_block(hdr);
      nir_builder_instr_insert(&b, &iter_phi->instr);
      nir_builder_instr_insert(&b, &val_phi->instr);
      nir_builder_instr_insert(&b, &acc_phi->instr);
      b.cursor = nir_after_cf_node(&loop->cf_node);
      nir_store_global(&b, &acc_phi->def, nir_iadd_imm(&b, addr, 8));

      nir_validate_shader(s, "before");
      if (foldable) {
         EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
         nir_opt_dce(s);
         nir_validate_shader(s, "after");
         EXPECT_EQ(count_phis_with_bitsize(s, 16), 3u); /* val, out, next */
      } else {
         /* out_phi is chained off header phi val_phi with unfoldable store, so
          * out_phi must NOT narrow (no standalone f2f32 on every iteration). */
         EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
         EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
      }
      ralloc_free(s);
   }
}

TEST(AgxNarrowWideningPhis, ChainedPhiWithUnfoldableIntermediateUse)
{
   /* R2: v1 = phi(a, b) has an unfoldable store_global use AND feeds
    * v2 = phi(v1, d). Narrowing v2 through v1 would duplicate conversions and
    * keep both 16-bit and 32-bit v1 live; v2 must stay 32-bit. */
   nir_shader *s = create_cs_shader("chained_phi_unfoldable_mid");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4600));
   nir_def *packed = nir_load_global(&b, 1, 32, addr);

   nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
   nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 2), 0));
   nir_def *a = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_push_else(&b, inner);
   nir_def *c = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
   nir_pop_if(&b, inner);
   nir_def *v1 = nir_if_phi(&b, a, c);
   nir_store_global(&b, v1, addr); /* unfoldable external use of intermediate phi */
   nir_push_else(&b, outer);
   nir_def *d = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_pop_if(&b, outer);

   nir_def *v2 = nir_if_phi(&b, v1, d);
   nir_store_global(&b, v2, nir_iadd_imm(&b, addr, 4));

   nir_validate_shader(s, "before");
   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_opt_dce(s);
   nir_validate_shader(s, "after");

   /* v1 narrowed cleanly (1 narrow phi); v2 stayed 32-bit (1 wide phi) so
    * there is no conversion duplication along a/c -> v2. */
   EXPECT_EQ(count_phis_with_bitsize(s, 16), 1u);
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 1u);
   EXPECT_EQ(count_alu_op(s, nir_op_f2f32, 32), 2u); /* post-v1 + d */

   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, RejectsTransitiveConstUndefAnd8BitI2I32ConstArm)
{
   /* R3a: inner = phi(f2f32(a), const 1.0), outer = phi(inner, undef) ->
    * store_global(outer). Transitive const/undef with unfoldable use and only
    * 1 widening arm must be rejected. */
   {
      nir_shader *s = create_cs_shader("transitive_const_undef");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4700));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);

      nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
      nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 2), 0));
      nir_def *w = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_push_else(&b, inner);
      nir_def *c = nir_imm_float(&b, 1.0f);
      nir_pop_if(&b, inner);
      nir_def *inner_phi = nir_if_phi(&b, w, c);
      nir_push_else(&b, outer);
      nir_def *u = nir_undef(&b, 1, 32);
      nir_pop_if(&b, outer);

      nir_def *outer_phi = nir_if_phi(&b, inner_phi, u);
      nir_store_global(&b, outer_phi, addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
      ralloc_free(s);
   }

   /* R3b: 8-bit i2i32 + constant arm with unfoldable use must NOT bypass the
    * constant-arm check. */
   {
      nir_shader *s = create_cs_shader("i2i32_8bit_const_arm");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4800));
      nir_def *raw = nir_load_global(&b, 1, 8, addr);

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
      nir_def *w = nir_i2i32(&b, raw);
      nir_push_else(&b, nif);
      nir_def *c = nir_imm_int(&b, -5);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, w, c);
      nir_store_global(&b, p, addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, false));
      EXPECT_EQ(count_phis_with_bitsize(s, 8), 0u);
      ralloc_free(s);
   }
}

TEST(AgxNarrowWideningPhis, I2I32And8BitBoundsAndLoadPixelCoord)
{
   /* Two 8-bit i2i32 arms + in-range constant (-128) -> narrows to 8-bit. */
   {
      nir_shader *s = create_cs_shader("i2i32_8bit_valid");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4900));
      nir_def *a = nir_load_global(&b, 1, 8, addr);
      nir_def *c = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 1));

      nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
      nir_def *wa = nir_i2i32(&b, a);
      nir_push_else(&b, outer);
      nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 2), 0));
      nir_def *wc = nir_i2i32(&b, c);
      nir_push_else(&b, inner);
      nir_def *k = nir_imm_int(&b, -128);
      nir_pop_if(&b, inner);
      nir_def *ip = nir_if_phi(&b, wc, k);
      nir_pop_if(&b, outer);

      nir_def *op = nir_if_phi(&b, wa, ip);
      nir_store_global(&b, op, addr);

      EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, false));
      nir_opt_dce(s);
      nir_validate_shader(s, "after_i8_valid");
      EXPECT_EQ(count_phis_with_bitsize(s, 8), 2u);
      EXPECT_EQ(count_alu_op(s, nir_op_i2i32, 32), 1u);
      ralloc_free(s);
   }

   /* Out-of-range 8-bit signed constant (128) -> rejected. */
   {
      nir_shader *s = create_cs_shader("i2i32_8bit_oob");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x4a00));
      nir_def *a = nir_load_global(&b, 1, 8, addr);
      nir_def *c = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 1));

      nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
      nir_def *wa = nir_i2i32(&b, a);
      nir_push_else(&b, outer);
      nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 2), 0));
      nir_def *wc = nir_i2i32(&b, c);
      nir_push_else(&b, inner);
      nir_def *k = nir_imm_int(&b, 128); /* overflows int8_t */
      nir_pop_if(&b, inner);
      nir_def *ip = nir_if_phi(&b, wc, k);
      nir_pop_if(&b, outer);

      nir_def *op = nir_if_phi(&b, wa, ip);
      nir_store_global(&b, op, addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, false));
      EXPECT_EQ(count_phis_with_bitsize(s, 8), 0u);
      ralloc_free(s);
   }

   /* u2u32(load_pixel_coord) must be rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "pixel_coord_reject");
      nir_def *pc = nir_load_pixel_coord(&b);
      nir_def *px = nir_channel(&b, pc, 0);
      nir_def *py = nir_channel(&b, pc, 1);

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, px, 0));
      nir_def *wx = nir_u2u32(&b, px);
      nir_push_else(&b, nif);
      nir_def *wy = nir_u2u32(&b, py);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, wx, wy);
      nir_store_output(&b, p, nir_imm_int(&b, 0));

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(b.shader, false));
      EXPECT_EQ(count_phis_with_bitsize(b.shader, 16), 0u);
      ralloc_free(b.shader);
   }
}

TEST(AgxNarrowWideningPhis, NestedU2U32PhiChainAndAllowFloatFalse)
{
   nir_shader *s = create_cs_shader("nested_u2u32_chain");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x5000));
   nir_def *packed = nir_load_global(&b, 1, 32, addr);

   nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0));
   nir_def *u0 = nir_u2u32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_def *f0 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_push_else(&b, outer);
   nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 2), 0));
   nir_def *u1 = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, packed));
   nir_push_else(&b, inner);
   nir_def *u2 = nir_imm_int(&b, 7);
   nir_pop_if(&b, inner);
   nir_def *inner_phi = nir_if_phi(&b, u1, u2);
   nir_def *f1 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));
   nir_pop_if(&b, outer);

   nir_def *outer_u_phi = nir_if_phi(&b, u0, inner_phi);
   nir_def *outer_f_phi = nir_if_phi(&b, f0, f1);
   nir_store_global(&b, outer_u_phi, addr);
   nir_store_global(&b, outer_f_phi, nir_iadd_imm(&b, addr, 4));

   nir_validate_shader(s, "before");
   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, false));
   nir_opt_dce(s);
   nir_validate_shader(s, "after_int_only");

   EXPECT_EQ(count_phis_with_bitsize(s, 16), 2u);
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 1u);
   EXPECT_EQ(count_alu_op(s, nir_op_u2u32, 32), 1u);

   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_opt_dce(s);
   nir_validate_shader(s, "after_float");
   EXPECT_EQ(count_phis_with_bitsize(s, 16), 3u);
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 0u);

   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, BcselNarrowingAndConstArmRejection)
{
   /* Two widening arms (with vector swizzle): narrows to 16-bit bcsel. */
   {
      nir_shader *s = create_cs_shader("bcsel_f2f32_swiz");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x6000));
      nir_def *v16 = nir_load_global(&b, 2, 16, addr);
      nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);

      nir_def *w = nir_f2f32(&b, v16);
      nir_def *sel = nir_bcsel(&b, cond, nir_channel(&b, w, 1),
                               nir_channel(&b, w, 0));
      nir_store_global(&b, nir_fmul(&b, sel, scale), addr);
      nir_opt_copy_prop(s);
      nir_opt_dce(s);

      nir_validate_shader(s, "before");
      EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
      nir_opt_dce(s);
      nir_validate_shader(s, "after");

      EXPECT_EQ(count_alu_op(s, nir_op_bcsel, 16), 1u);
      EXPECT_EQ(count_alu_op(s, nir_op_bcsel, 32), 0u);
      EXPECT_EQ(count_alu_op(s, nir_op_f2f32, 32), 1u);
      ralloc_free(s);
   }

   /* R4: constant-arm bcsel must be rejected (preserves 32-bit inline
    * minifloat/immediate on AGX3B/AGX3C). */
   {
      nir_shader *s = create_cs_shader("bcsel_const_arm_reject");
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x6100));
      nir_def *packed = nir_load_global(&b, 1, 32, addr);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);

      nir_def *a = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
      nir_def *sel = nir_bcsel(&b, cond, a, nir_imm_float(&b, 1.0f));
      nir_store_global(&b, sel, addr);

      EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
      EXPECT_EQ(count_alu_op(s, nir_op_bcsel, 16), 0u);
      ralloc_free(s);
   }
}

TEST(AgxNarrowWideningPhis, TrueTwoPhiCycleSCCWithFoldableUse)
{
   /* Two mutually-recursive loop-carried phis swapping each iteration, with
    * strictly foldable FALU use inside the loop -> both narrow cleanly. */
   nir_shader *s = create_cs_shader("two_phi_swap_scc");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x7000));
   nir_def *packed = nir_load_global(&b, 1, 32, addr);
   nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
   nir_def *init_a = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_def *init_b = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, packed));

   nir_phi_instr *iter_phi = nir_phi_instr_create(s);
   nir_def_init(&iter_phi->instr, &iter_phi->def, 1, 32);
   nir_phi_instr *acc_phi = nir_phi_instr_create(s);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr *pa = nir_phi_instr_create(s);
   nir_def_init(&pa->instr, &pa->def, 1, 32);
   nir_phi_instr *pb = nir_phi_instr_create(s);
   nir_def_init(&pb->instr, &pb->def, 1, 32);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *fzero = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);
   b.cursor = nir_after_phis(hdr);

   nir_push_if(&b, nir_uge_imm(&b, &iter_phi->def, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_acc = nir_ffma(&b, scale, &pa->def, &acc_phi->def);
   nir_def *next_i = nir_iadd_imm(&b, &iter_phi->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_pop_loop(&b, loop);

   nir_phi_instr_add_src(iter_phi, pre, zero);
   nir_phi_instr_add_src(iter_phi, latch, next_i);
   nir_phi_instr_add_src(acc_phi, pre, fzero);
   nir_phi_instr_add_src(acc_phi, latch, next_acc);
   nir_phi_instr_add_src(pa, pre, init_a);
   nir_phi_instr_add_src(pa, latch, &pb->def);
   nir_phi_instr_add_src(pb, pre, init_b);
   nir_phi_instr_add_src(pb, latch, &pa->def);

   b.cursor = nir_before_block(hdr);
   nir_builder_instr_insert(&b, &iter_phi->instr);
   nir_builder_instr_insert(&b, &acc_phi->instr);
   nir_builder_instr_insert(&b, &pa->instr);
   nir_builder_instr_insert(&b, &pb->instr);
   b.cursor = nir_after_cf_node(&loop->cf_node);

   nir_store_global(&b, &acc_phi->def, addr);

   nir_validate_shader(s, "before");
   EXPECT_TRUE(agx_nir_opt_narrow_widening_phis(s, true));
   nir_opt_dce(s);
   nir_validate_shader(s, "after");

   EXPECT_EQ(count_phis_with_bitsize(s, 16), 2u); /* pa, pb swapped SCC */
   EXPECT_EQ(count_phis_with_bitsize(s, 32), 2u); /* iter_phi, acc_phi */

   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, RejectsSingleArmFloatConstWithUnfoldableUse)
{
   nir_shader *s = create_cs_shader("single_arm_const_unfoldable");
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_pack_64_2x32_split(&b, gid, nir_imm_int(&b, 0x8000));
   nir_def *packed = nir_load_global(&b, 1, 32, addr);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, gid, 0));
   nir_def *w = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, packed));
   nir_push_else(&b, nif);
   nir_def *c = nir_imm_float(&b, 1.0f);
   nir_pop_if(&b, nif);

   nir_def *p = nir_if_phi(&b, w, c);
   nir_store_global(&b, p, addr);

   EXPECT_FALSE(agx_nir_opt_narrow_widening_phis(s, true));
   EXPECT_EQ(count_phis_with_bitsize(s, 16), 0u);
   ralloc_free(s);
}

TEST(AgxNarrowWideningPhis, EndToEndAgx3CompileReducesGprs)
{
   /* High-pressure end-to-end compile across AGX3B (G16G/G16C), AGX3C (G17C),
    * and AGX3D (G18G): 16 live f32 values + 32 undef-arm unpacked FP16 values
    * + 8 packed u16 values across nested branches. Compare directly against a
    * control variant carrying the same 32 f32 + 8 u32 phis without widening
    * narrowing to prove >= 24 half-register savings on every AGX3 generation. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G16G,
      AGX_CHIP_G16C,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };

   auto build_shader = [](bool wide_control) -> nir_shader * {
      nir_shader *s = create_cs_shader(
         wide_control ? "e2e_agx3_wide_ctrl" : "e2e_agx3_narrow_phis");
      nir_builder b =
         nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_ishl_imm(&b, gid, 8),
                                             nir_imm_int(&b, 0x10000));
      nir_def *flag = nir_load_global(&b, 1, 32, base);
      nir_def *cond1 = nir_ine_imm(&b, nir_iand_imm(&b, flag, 1), 0);
      nir_def *cond2 = nir_ine_imm(&b, nir_iand_imm(&b, flag, 2), 0);

      nir_def *live[16];
      nir_def *pre_acc = nir_imm_float(&b, 0.0f);
      for (unsigned i = 0; i < 16; ++i) {
         live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, (i + 1) * 4));
         pre_acc = nir_fadd(&b, pre_acc, live[i]);
      }

      nir_def *arm1_f[32], *arm2_f[32], *undef_f[32];
      nir_def *arm1_u[8], *arm2_u[8], *undef_u[8];

      nir_if *outer = nir_push_if(&b, cond1);
      for (unsigned i = 0; i < 16; ++i) {
         nir_def *p =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, (28 + i) * 4));
         nir_def *f0 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, p));
         nir_def *f1 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, p));
         if (wide_control) {
            f0 = nir_fadd_imm(&b, f0, 0.3f);
            f1 = nir_fadd_imm(&b, f1, 0.3f);
         }
         arm1_f[2 * i] = f0;
         arm1_f[2 * i + 1] = f1;
         if (i < 8) {
            nir_def *u = nir_u2u32(&b, nir_unpack_32_2x16_split_x(&b, p));
            arm1_u[i] = wide_control ? nir_iadd_imm(&b, u, 1) : u;
         }
      }
      nir_push_else(&b, outer);
      nir_if *inner = nir_push_if(&b, cond2);
      for (unsigned i = 0; i < 16; ++i) {
         nir_def *p =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, (44 + i) * 4));
         nir_def *f0 = nir_f2f32(&b, nir_unpack_32_2x16_split_x(&b, p));
         nir_def *f1 = nir_f2f32(&b, nir_unpack_32_2x16_split_y(&b, p));
         if (wide_control) {
            f0 = nir_fadd_imm(&b, f0, 0.7f);
            f1 = nir_fadd_imm(&b, f1, 0.7f);
         }
         arm2_f[2 * i] = f0;
         arm2_f[2 * i + 1] = f1;
         if (i < 8) {
            nir_def *u = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, p));
            arm2_u[i] = wide_control ? nir_iadd_imm(&b, u, 1) : u;
         }
      }
      nir_push_else(&b, inner);
      for (unsigned i = 0; i < 32; ++i)
         undef_f[i] = nir_undef(&b, 1, 32);
      for (unsigned i = 0; i < 8; ++i)
         undef_u[i] = nir_undef(&b, 1, 32);
      nir_pop_if(&b, inner);

      nir_def *mid_f[32], *mid_u[8];
      for (unsigned i = 0; i < 32; ++i)
         mid_f[i] = nir_if_phi(&b, arm2_f[i], undef_f[i]);
      for (unsigned i = 0; i < 8; ++i)
         mid_u[i] = nir_if_phi(&b, arm2_u[i], undef_u[i]);
      nir_pop_if(&b, outer);

      nir_def *phi_f[32], *phi_u[8];
      for (unsigned i = 0; i < 32; ++i)
         phi_f[i] = nir_if_phi(&b, arm1_f[i], mid_f[i]);
      for (unsigned i = 0; i < 8; ++i)
         phi_u[i] = nir_if_phi(&b, arm1_u[i], mid_u[i]);

      /* Workgroup barrier keeps live[], phi_f[], and phi_u[] simultaneously
       * live across the merge so register pressure reflects the narrowed phi
       * footprints without loads sinking across the merge. */
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_def *acc = pre_acc;
      for (unsigned i = 0; i < 32; ++i)
         acc = nir_ffma(&b, live[i % 16], phi_f[i], acc);

      nir_def *usum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 8; ++i)
         usum = nir_iadd(&b, usum, phi_u[i]);
      acc = nir_fadd(&b, acc, nir_u2f32(&b, usum));
      nir_store_global(&b, acc, base);
      return s;
   };

   for (enum agx_chip chip : chips) {
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      nir_shader *s_opt = build_shader(false);
      nir_shader *s_ctrl = build_shader(true);
      agx_preprocess_nir(s_opt);
      agx_preprocess_nir(s_ctrl);

      struct agx_shader_part part_opt = {}, part_ctrl = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_opt, &key, &part_opt));
      ASSERT_TRUE(agx_compile_shader_nir(s_ctrl, &key, &part_ctrl));

      EXPECT_GT(part_opt.info.binary_size, 0u);
      EXPECT_EQ(part_opt.info.scratch_size, 0u);
      EXPECT_LE(part_opt.info.nr_gprs, 120u) << "chip=" << (int)chip;
      EXPECT_LE(part_opt.info.nr_gprs + 24u, part_ctrl.info.nr_gprs)
         << "chip=" << (int)chip << " opt=" << part_opt.info.nr_gprs
         << " ctrl=" << part_ctrl.info.nr_gprs;

      free(part_opt.binary);
      free(part_ctrl.binary);
      ralloc_free(s_opt);
      ralloc_free(s_ctrl);
   }
}

} /* namespace */
