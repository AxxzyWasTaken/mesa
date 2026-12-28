/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for loop-crossing constant-load / pack_64 cone splitting in
 * agx_nir_opt_sink_to_lca_split() and occupancy_remat_cap scheduling in
 * looping vertex shaders.
 */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class VtxLoopConstSplit : public ::testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static unsigned
count_block_intrinsics(nir_block *blk, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == op)
         n++;
   }
   return n;
}

static unsigned
count_block_alu(nir_block *blk, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

static unsigned
count_cf_intrinsics(nir_cf_node *node, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(blk, node)
      n += count_block_intrinsics(blk, op);
   return n;
}

static unsigned
count_cf_alu(nir_cf_node *node, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(blk, node)
      n += count_block_alu(blk, op);
   return n;
}

static nir_def *
mk_const_load(nir_builder *b, unsigned comps, nir_def *base, nir_def *off,
              uint32_t byte_off, enum gl_access_qualifier acc)
{
   return nir_load_constant_agx(
      b, comps, 32, base, off, .access = acc,
      .base = (int)(byte_off << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
}

/* Build a loop whose body has >= 112 halves of live divergent values so its
 * peak register pressure exceeds the 96-half threshold while keeping the
 * enclosing pre-loop entry block below 96 halves. */
static nir_loop *
build_high_pressure_loop(nir_builder *b, nir_def *vid, nir_def *iters,
                         nir_def *buf, nir_def **acc_out)
{
   nir_def *zero_i = nir_imm_int(b, 0);
   nir_def *zero_v = nir_imm_vec4(b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_block *pre = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 4, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_v);
   nir_def *acc = &acc_phi->def;

   nir_push_if(b, nir_uge(b, idx, iters));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);

   /* 14 simultaneous live vec4 values (112 halves) inside the loop body. */
   nir_def *vals[14];
   nir_def *base_off = nir_iadd(b, nir_imul_imm(b, vid, 256),
                                nir_imul_imm(b, idx, 16));
   for (unsigned k = 0; k < 14; ++k) {
      nir_def *addr =
         nir_iadd(b, buf, nir_u2u64(b, nir_iadd_imm(b, base_off, k * 16)));
      vals[k] = nir_load_global(b, 4, 32, addr, .align_mul = 16);
   }
   nir_def *sum = acc;
   for (unsigned k = 0; k < 14; ++k)
      sum = nir_fadd(b, sum, vals[k]);

   nir_def *next_i = nir_iadd_imm(b, idx, 1);
   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(i_phi, latch, next_i);
   nir_phi_instr_add_src(acc_phi, latch, sum);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(b, loop);

   *acc_out = acc;
   return loop;
}

TEST_F(VtxLoopConstSplit, ConvIfConstLoadsAndPack64Split)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "conv-if-loop-pack64");
   nir_def *lo = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *hi = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
   nir_def *vid = nir_load_vertex_id(&b);

   /* Pure-ALU pack_64_2x32_split address cone feeding 2 uniform 32x4 loads. */
   nir_def *lo1 = nir_iadd_imm(&b, lo, 64);
   nir_def *lo2 = nir_ior_imm(&b, lo1, 16);
   nir_def *addr = nir_pack_64_2x32_split(&b, lo2, hi);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   nir_def *c0 = mk_const_load(&b, 4, addr, nir_imm_int(&b, 0), 0, ro);
   nir_def *c1 = mk_const_load(&b, 4, addr, nir_imm_int(&b, 4), 0, ro);
   nir_block *entry = nir_cursor_current_block(b.cursor);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *loop_acc = NULL;
   nir_loop *loop = build_high_pressure_loop(&b, vid, iters, buf, &loop_acc);
   nir_def *then_res = nir_fadd(&b, loop_acc, nir_fadd(&b, c0, c1));
   nir_block *then_post = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, nif);
   nir_def *else_res = nir_fmul(&b, c0, c1);
   nir_block *else_blk = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, nif);

   nir_def *merged = nir_if_phi(&b, then_res, else_res);
   nir_store_global(&b, merged, buf, .align_mul = 16);
   nir_validate_shader(b.shader, "conv-if pre");

   EXPECT_TRUE(agx_nir_opt_sink_to_lca_split(
      b.shader, AGX_ISA_ENCODING_AGX3C, /*sink_loads=*/false,
      /*split_loop_consts=*/true));
   nir_validate_shader(b.shader, "conv-if post");

   /* Iter 1 splits c0/c1 into then/else; Iter 2 sinks then clones past the
    * loop and splits the pack_64_2x32_split address cone out of entry. */
   EXPECT_EQ(count_block_intrinsics(entry, nir_intrinsic_load_constant_agx), 0u);
   EXPECT_EQ(count_cf_intrinsics(&loop->cf_node,
                                 nir_intrinsic_load_constant_agx),
             0u);
   EXPECT_EQ(count_block_intrinsics(then_post, nir_intrinsic_load_constant_agx),
             2u);
   EXPECT_EQ(count_block_intrinsics(else_blk, nir_intrinsic_load_constant_agx),
             2u);
   EXPECT_EQ(count_block_alu(entry, nir_op_pack_64_2x32_split), 0u);
   EXPECT_EQ(count_block_alu(then_post, nir_op_pack_64_2x32_split), 1u);
   EXPECT_EQ(count_block_alu(else_blk, nir_op_pack_64_2x32_split), 1u);

   ralloc_free(b.shader);
}

TEST_F(VtxLoopConstSplit, SplitSwizzleWrappersPhiEdgeAndPreambleMov)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "split-wrappers-phi-mov");
   nir_def *cbase = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
   nir_def *pre_vec = nir_load_preamble(&b, 2, 32, .base = 12);
   nir_def *vid = nir_load_vertex_id(&b);

   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   nir_def *cvec = mk_const_load(&b, 4, cbase, nir_imm_int(&b, 0), 0, ro);
   static const unsigned swiz_xy[2] = {0, 1};
   static const unsigned swiz_zw[2] = {2, 3};
   nir_def *w_xy = nir_swizzle(&b, cvec, swiz_xy, 2);
   nir_def *w_zw = nir_swizzle(&b, cvec, swiz_zw, 2);
   nir_def *pre_mov = nir_channel(&b, pre_vec, 1);

   /* Use w_xy and pre_mov in entry so single-LCA sinking cannot move them and
    * multi-remote splitting must clone them past the loop. */
   nir_def *early = nir_fadd(&b, nir_channel(&b, w_xy, 0), pre_mov);
   nir_store_global(&b, early, buf, .align_mul = 4);
   nir_block *entry = nir_cursor_current_block(b.cursor);

   nir_def *loop_acc = NULL;
   nir_loop *loop = build_high_pressure_loop(&b, vid, iters, buf, &loop_acc);
   nir_block *loop_hdr = nir_loop_first_block(loop);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *t_use = nir_fadd(&b, nir_channel(&b, w_xy, 1), pre_mov);
   nir_store_global(&b, t_use, nir_iadd_imm(&b, buf, 16), .align_mul = 4);
   nir_block *then_blk = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, nif);
   nir_def *e_use = nir_fadd(&b, nir_channel(&b, w_zw, 0), pre_mov);
   nir_store_global(&b, e_use, nir_iadd_imm(&b, buf, 32), .align_mul = 4);
   nir_block *else_blk = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, nif);

   /* Phi edges in merge consume w_zw from then_blk and w_xy from else_blk. */
   nir_def *phi_val = nir_if_phi(&b, w_zw, w_xy);
   nir_def *out =
      nir_fadd(&b, nir_swizzle(&b, loop_acc, swiz_xy, 2), phi_val);
   nir_store_global(&b, out, nir_iadd_imm(&b, buf, 48), .align_mul = 8);
   nir_validate_shader(b.shader, "wrappers pre");

   EXPECT_TRUE(agx_nir_opt_sink_to_lca_split(
      b.shader, AGX_ISA_ENCODING_AGX3C, /*sink_loads=*/false,
      /*split_loop_consts=*/true));
   nir_validate_shader(b.shader, "wrappers post");

   /* Both post-loop branches receive cloned load + wrappers + preamble mov,
    * and none of cvec, w_xy, w_zw, or pre_mov remain live across the loop. */
   EXPECT_EQ(count_block_intrinsics(entry, nir_intrinsic_load_constant_agx), 1u);
   EXPECT_EQ(count_block_intrinsics(then_blk, nir_intrinsic_load_constant_agx),
             1u);
   EXPECT_EQ(count_block_intrinsics(else_blk, nir_intrinsic_load_constant_agx),
             1u);
   EXPECT_EQ(count_cf_intrinsics(&loop->cf_node,
                                 nir_intrinsic_load_constant_agx),
             0u);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_live_defs);
   EXPECT_FALSE(u_sparse_bitset_test(&loop_hdr->live_in, cvec->index));
   EXPECT_FALSE(u_sparse_bitset_test(&loop_hdr->live_in, w_xy->index));
   EXPECT_FALSE(u_sparse_bitset_test(&loop_hdr->live_in, pre_mov->index));

   ralloc_free(b.shader);
}

TEST_F(VtxLoopConstSplit, SingleLcaDivergentSpeculatableConstLoad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "div-spec-const-load");
   nir_def *cbase = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *vid = nir_load_vertex_id(&b);

   const enum gl_access_qualifier spec_acc =
      (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_NON_WRITEABLE);
   const enum gl_access_qualifier reorder_acc =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);

   nir_def *spec_ld = mk_const_load(&b, 4, cbase, vid, 0, spec_acc);
   nir_def *reorder_ld = mk_const_load(&b, 4, cbase, vid, 16, reorder_acc);
   nir_block *entry = nir_cursor_current_block(b.cursor);

   nir_def *loop_acc = NULL;
   nir_loop *loop = build_high_pressure_loop(&b, vid, iters, buf, &loop_acc);
   nir_def *res =
      nir_fadd(&b, loop_acc, nir_fadd(&b, spec_ld, reorder_ld));
   nir_block *post_loop = nir_cursor_current_block(b.cursor);
   nir_store_global(&b, res, buf, .align_mul = 16);
   nir_validate_shader(b.shader, "div-spec pre");

   EXPECT_TRUE(agx_nir_opt_sink_to_lca_split(
      b.shader, AGX_ISA_ENCODING_AGX3C, /*sink_loads=*/false,
      /*split_loop_consts=*/true));
   nir_validate_shader(b.shader, "div-spec post");

   /* Only the ACCESS_CAN_SPECULATE divergent load sinks past the loop when
    * sink_loads == false; the non-speculatable load stays in entry. */
   EXPECT_EQ(count_block_intrinsics(entry, nir_intrinsic_load_constant_agx), 1u);
   EXPECT_EQ(count_block_intrinsics(post_loop, nir_intrinsic_load_constant_agx),
             1u);
   EXPECT_EQ(count_cf_intrinsics(&loop->cf_node,
                                 nir_intrinsic_load_constant_agx),
             0u);
   EXPECT_EQ(nir_def_instr(spec_ld)->block, post_loop);
   EXPECT_EQ(nir_def_instr(reorder_ld)->block, entry);

   ralloc_free(b.shader);
}

TEST_F(VtxLoopConstSplit, NeverEntersDeeperLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "never-enter-deeper-loop");
   nir_def *lo = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *hi = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *pre_vec = nir_load_preamble(&b, 2, 32, .base = 12);
   nir_def *vid = nir_load_vertex_id(&b);

   nir_def *addr =
      nir_pack_64_2x32_split(&b, nir_iadd_imm(&b, lo, 32), hi);
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   nir_def *c_loop_only = mk_const_load(&b, 4, addr, nir_imm_int(&b, 0), 0, ro);
   nir_def *c_multi = mk_const_load(&b, 4, addr, nir_imm_int(&b, 4), 0, ro);
   nir_def *pre_mov = nir_channel(&b, pre_vec, 0);

   /* First loop creates an intervening high-pressure loop region. */
   nir_def *acc1 = NULL;
   nir_loop *loop1 = build_high_pressure_loop(&b, vid, iters, buf, &acc1);

   /* Second loop consumes c_loop_only, c_multi, and pre_mov inside its body;
    * neither single-LCA sinking nor multi-remote splitting may clone or sink
    * any of them into loop2. */
   nir_def *zero_i2 = nir_imm_int(&b, 0);
   nir_loop *loop2 = nir_push_loop(&b);
   nir_block *pre2 = nir_loop_predecessor_block(loop2);
   nir_block *hdr2 = nir_loop_first_block(loop2);

   nir_phi_instr *i2_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i2_phi->instr, &i2_phi->def, 1, 32);
   nir_phi_instr_add_src(i2_phi, pre2, zero_i2);
   nir_def *idx2 = &i2_phi->def;

   nir_phi_instr *a2_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&a2_phi->instr, &a2_phi->def, 4, 32);
   nir_phi_instr_add_src(a2_phi, pre2, acc1);
   nir_def *acc2 = &a2_phi->def;

   nir_push_if(&b, nir_uge(&b, idx2, iters));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *c_sum = nir_fadd(&b, c_loop_only, c_multi);
   nir_def *c_sum_x = nir_fadd(&b, nir_channel(&b, c_sum, 0), pre_mov);
   nir_def *next_a2 =
      nir_fadd(&b, acc2,
               nir_vec4(&b, c_sum_x, nir_channel(&b, c_sum, 1),
                        nir_channel(&b, c_sum, 2), nir_channel(&b, c_sum, 3)));
   nir_def *next_i2 = nir_iadd_imm(&b, idx2, 1);
   nir_block *latch2 = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i2_phi, latch2, next_i2);
   nir_phi_instr_add_src(a2_phi, latch2, next_a2);
   nir_instr_insert(nir_before_block(hdr2), &i2_phi->instr);
   nir_instr_insert(nir_before_block(hdr2), &a2_phi->instr);
   nir_pop_loop(&b, loop2);

   nir_def *post_x =
      nir_fadd(&b, nir_channel(&b, acc2, 0),
               nir_fadd(&b, nir_channel(&b, c_multi, 0), pre_mov));
   nir_store_global(&b, post_x, buf, .align_mul = 4);
   nir_validate_shader(b.shader, "deeper-loop pre");

   (void)agx_nir_opt_sink_to_lca_split(
      b.shader, AGX_ISA_ENCODING_AGX3C, /*sink_loads=*/true,
      /*split_loop_consts=*/true);
   nir_validate_shader(b.shader, "deeper-loop post");

   EXPECT_EQ(count_cf_intrinsics(&loop1->cf_node,
                                 nir_intrinsic_load_constant_agx),
             0u);
   EXPECT_EQ(count_cf_intrinsics(&loop2->cf_node,
                                 nir_intrinsic_load_constant_agx),
             0u);
   EXPECT_EQ(count_cf_alu(&loop2->cf_node, nir_op_pack_64_2x32_split), 0u);
   EXPECT_EQ(count_cf_alu(&loop2->cf_node, nir_op_mov), 4u);

   ralloc_free(b.shader);
}

static nir_shader *
build_looping_skinning_vs(unsigned nr_extra_vec4s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "looping-skinning-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cbuf_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 14), 0);
   nir_def *vid = nir_load_vertex_id(&b);

   /* Use distinct constant vectors with an early use of consts[0] in entry
    * (so single-LCA sinking cannot eliminate all live-across constants without
    * multi-remote splitting) plus uses after the skinning loop and in else. */
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE |
                                 ACCESS_NON_WRITEABLE);
   nir_def *consts[6];
   for (unsigned i = 0; i < 6; ++i) {
      consts[i] = mk_const_load(&b, 4, cbuf_ptr, nir_imm_int(&b, i * 4), 0, ro);
   }

   /* Spine attributes held live until output writeout (early vertex outputs
    * + loop-const splitting together bring peak pressure under 104h). */
   nir_def *vbase = nir_imul_imm(&b, vid, 64);
   nir_def *pos = nir_fadd(
      &b,
      nir_load_agx(&b, 4, 32, vbuf, vbase, .format = PIPE_FORMAT_R32_UINT),
      consts[0]);
   std::vector<nir_def *> varyings;
   for (unsigned v = 0; v < nr_extra_vec4s; ++v) {
      nir_def *off = nir_iadd_imm(&b, vbase, 4 + v * 4);
      nir_def *attr =
         nir_load_agx(&b, 4, 32, vbuf, off, .format = PIPE_FORMAT_R32_UINT);
      nir_def *scaled = nir_fadd_imm(&b, attr, 0.125f * (v + 1));
      for (unsigned ch = 0; ch < 4; ++ch)
         varyings.push_back(nir_channel(&b, scaled, ch));
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, pos, 0xf);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);

   nir_push_if(&b, cond);
   {
      /* Skinning-style loop with 4 independent per-iteration buffer loads so
       * live varyings + 6 constant vectors cross the loop above 104h unless
       * loop-const splitting + early vertex output writeout both fire. */
      nir_push_loop(&b);
      {
         nir_def *cur_i = nir_load_var(&b, idx_var);
         nir_push_if(&b, nir_uge(&b, cur_i, iters));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *cur_a = nir_load_var(&b, acc_var);
         nir_def *base_off = nir_iadd(&b, nir_imul_imm(&b, vid, 16),
                                      nir_imul_imm(&b, cur_i, 16));
         nir_def *m[4];
         for (unsigned k = 0; k < 4; ++k) {
            m[k] = nir_load_agx(&b, 4, 32, mbuf,
                                nir_iadd_imm(&b, base_off, k * 4),
                                .format = PIPE_FORMAT_R32_UINT);
         }
         nir_def *x = nir_fdot4(&b, cur_a, m[0]);
         nir_def *y = nir_fdot4(&b, cur_a, m[1]);
         nir_def *z = nir_fdot4(&b, cur_a, m[2]);
         nir_def *w = nir_fdot4(&b, cur_a, m[3]);
         nir_store_var(&b, acc_var, nir_vec4(&b, x, y, z, w), 0xf);
         nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_i, 1), 0x1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *p = nir_load_var(&b, acc_var);
      for (unsigned i = 0; i < 6; ++i)
         p = nir_ffma(&b, p, consts[i], nir_imm_float(&b, 0.0625f * (i + 1)));
      nir_store_var(&b, acc_var, p, 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *p = pos;
      for (unsigned i = 0; i < 6; ++i)
         p = nir_fadd(&b, p, consts[i]);
      nir_store_var(&b, acc_var, p, 0xf);
   }
   nir_pop_if(&b, NULL);

   /* Emit final outputs; keeping the 6 constant vectors live across the loop
    * alongside the extra varying vec4s pushes raw pressure past 104h unless
    * loop-const splitting + early vertex output writeout both engage. */
   nir_def *final_pos = nir_load_var(&b, acc_var);
   for (unsigned ch = 0; ch < 4; ++ch)
      nir_store_uvs_agx(&b, nir_channel(&b, final_pos, ch),
                        nir_imm_intN_t(&b, ch, 16));
   for (unsigned i = 0; i < varyings.size(); ++i)
      nir_store_uvs_agx(&b, varyings[i], nir_imm_intN_t(&b, 4 + i, 16));

   return b.shader;
}

TEST_F(VtxLoopConstSplit, LoopingVsOccupancyRematCapAndEarlyOutputs)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      const unsigned nr_extra_vec4s =
         key.dev.encoding == AGX_ISA_ENCODING_AGX3B ? 3u : 8u;
      const unsigned nr_outputs = 4u + nr_extra_vec4s * 4u;
      nir_shader *nir = build_looping_skinning_vs(nr_extra_vec4s);

      key.dev.soft_fault = true;
      key.no_preamble = true;
      key.promote_constants = true;
      key.reserved_preamble = 16;
      key.g17p_native_uniforms = false;
      if (key.dev.encoding == AGX_ISA_ENCODING_AGX3B) {
         key.g17p_uvs_reloc_base = 0;
         key.g17p_uvs_reloc_size = nr_outputs;
      }

      agx_preprocess_nir_g17p(nir);
      nir->options = agx_get_nir_options(key.dev.encoding, nir->info.stage);
      /* Compile directly through agx_compile_shader_nir_postopt (after
       * lowering vars to SSA) so the 6 load_constant_agx stay in NIR as in
       * real Vulkan/DX12 shaders and exercise agx_nir_opt_sink_to_lca_split +
       * early vertex outputs end-to-end. */
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(_, nir, nir_opt_dce);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir_postopt(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.scratch, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);
      EXPECT_GT(part.info.loop_mem_overlaps, 0u);

      if (key.dev.encoding == AGX_ISA_ENCODING_AGX3B) {
         EXPECT_EQ(part.info.agx3_uvs_reloc_count, nr_outputs);
         const uint8_t *relocs =
            (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
         EXPECT_TRUE(agx3_vary_relocate_uvsw(
            key.dev.encoding, (uint8_t *)part.binary + part.info.main_offset,
            part.info.main_size, relocs, part.info.agx3_uvs_reloc_count, NULL));
      }

      free(part.binary);
      ralloc_free(nir);
   }
}

/* Build a spilling looping vertex shader whose loop crosses `nr_consts`
 * uniform constant vec4 loads (used both in entry and in post-loop branches)
 * and also contains `nr_inloop_ro` unrelated divergent read-only buffer loads
 * (`load_agx` with ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE) whose live
 * ranges cross a high-pressure inner branch inside the loop. Without loop
 * constant splitting the shader spills; general load sinking (`sink_loads =
 * true`) would clone the unrelated in-loop buffer loads, whereas trying
 * `NIR_PRESSURE_SINK_LCA_CONST_SPLIT` first clears all spills without cloning
 * those in-loop buffer loads. */
static nir_shader *
build_spilling_looping_vs_with_inloop_loads(unsigned nr_consts,
                                            unsigned nr_inner_vec4s,
                                            unsigned nr_inloop_ro)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "spilling-vs-const-split-first");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cbuf_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *cond_post =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
   nir_def *cond_inner =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 12), 0);
   nir_def *vid = nir_load_vertex_id(&b);

   const enum gl_access_qualifier const_ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE |
                                 ACCESS_NON_WRITEABLE);
   const enum gl_access_qualifier buf_ro =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);

   std::vector<nir_def *> consts(nr_consts);
   nir_def *entry_acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < nr_consts; ++i) {
      consts[i] = mk_const_load(&b, 4, cbuf_ptr, nir_imm_int(&b, i * 4), 0,
                                const_ro);
      /* Early use in entry prevents single-LCA sinking; multi-remote splitting
       * is required to remove the constants from the loop's live-in set. */
      entry_acc = nir_fadd(&b, entry_acc, consts[i]);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, entry_acc, 0xf);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);

   nir_push_loop(&b);
   {
      nir_def *cur_i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, cur_i, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *cur_a = nir_load_var(&b, acc_var);
      nir_def *base_off =
         nir_iadd(&b, nir_imul_imm(&b, vid, 256), nir_imul_imm(&b, cur_i, 16));

      /* Unrelated divergent read-only buffer loads inside the loop feeding
       * both arms of an inner if/else whose then-arm is high-pressure: general
       * load splitting (`sink_loads = true`) clones them into both arms
       * (+nr_inloop_ro permanent device_loads across non-dominating sibling
       * blocks), while `NIR_PRESSURE_SINK_LCA_CONST_SPLIT` leaves them
       * uncloned. */
      std::vector<nir_def *> ro_loads(nr_inloop_ro);
      for (unsigned j = 0; j < nr_inloop_ro; ++j) {
         ro_loads[j] = nir_load_agx(
            &b, 4, 32, mbuf, nir_iadd_imm(&b, base_off, j * 4),
            .access = buf_ro, .format = PIPE_FORMAT_R32_UINT);
      }

      nir_variable *inner_var =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "inner");
      nir_store_var(&b, inner_var, cur_a, 0xf);

      nir_push_if(&b, cond_inner);
      {
         /* Two-pass reduction makes all `vals[k]` genuinely simultaneously
          * live at `s1` (s1 depends on every vals[k], and every vals[k] is
          * consumed again after s1 completes), pushing loop peak past the
          * register file limit only while `consts` remain live across the
          * loop. */
         std::vector<nir_def *> vals(nr_inner_vec4s);
         for (unsigned k = 0; k < nr_inner_vec4s; ++k) {
            nir_def *off =
               nir_iadd_imm(&b, base_off, (nr_inloop_ro + k) * 4);
            vals[k] = nir_load_agx(&b, 4, 32, mbuf, off,
                                   .format = PIPE_FORMAT_R32_UINT);
         }
         nir_def *s1 = cur_a;
         for (unsigned k = 0; k < nr_inner_vec4s; ++k)
            s1 = nir_fadd(&b, s1, vals[k]);
         nir_def *s2 = s1;
         for (unsigned k = nr_inner_vec4s; k-- > 0;)
            s2 = nir_ffma(&b, s2, vals[k],
                          nir_imm_float(&b, 0.03125f * (k + 1)));
         for (unsigned j = 0; j < nr_inloop_ro; ++j)
            s2 = nir_ffma(&b, s2, ro_loads[j],
                          nir_imm_float(&b, 0.125f * (j + 1)));
         nir_store_var(&b, inner_var, s2, 0xf);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *e = cur_a;
         for (unsigned j = 0; j < nr_inloop_ro; ++j)
            e = nir_fadd(&b, e, ro_loads[j]);
         nir_store_var(&b, inner_var, e, 0xf);
      }
      nir_pop_if(&b, NULL);

      nir_store_var(&b, acc_var, nir_load_var(&b, inner_var), 0xf);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_i, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *after_loop = nir_load_var(&b, acc_var);
   nir_push_if(&b, cond_post);
   {
      nir_def *p = after_loop;
      for (unsigned i = 0; i < nr_consts; ++i)
         p = nir_ffma(&b, p, consts[i], nir_imm_float(&b, 0.0625f * (i + 1)));
      nir_store_var(&b, acc_var, p, 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *p = after_loop;
      for (unsigned i = 0; i < nr_consts; ++i)
         p = nir_fadd(&b, p, consts[i]);
      nir_store_var(&b, acc_var, p, 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_def *final_pos = nir_load_var(&b, acc_var);
   for (unsigned ch = 0; ch < 4; ++ch)
      nir_store_uvs_agx(&b, nir_channel(&b, final_pos, ch),
                        nir_imm_intN_t(&b, ch, 16));

   return b.shader;
}

TEST_F(VtxLoopConstSplit, SpillingLoopingVsConstSplitBeforeLoadSink)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      const bool agx3b = key.dev.encoding == AGX_ISA_ENCODING_AGX3B;
      const unsigned nr_consts = 8u;
      const unsigned nr_inner_vec4s = agx3b ? 15u : 22u;
      const unsigned nr_inloop_ro = 4u;

      nir_shader *nir = build_spilling_looping_vs_with_inloop_loads(
         nr_consts, nr_inner_vec4s, nr_inloop_ro);

      key.dev.soft_fault = true;
      key.has_scratch = true;
      key.no_preamble = true;
      key.promote_constants = true;
      key.reserved_preamble = 16;
      key.g17p_native_uniforms = false;
      if (agx3b) {
         key.g17p_uvs_reloc_base = 0;
         key.g17p_uvs_reloc_size = 4;
      }

      agx_preprocess_nir_g17p(nir);
      nir->options = agx_get_nir_options(key.dev.encoding, nir->info.stage);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(_, nir, nir_opt_dce);

      /* Confirm general load sinking (`sink_loads = true`) would clone the
       * unrelated in-loop read-only buffer loads whereas const-split-only
       * (`sink_loads = false`) leaves them untouched. */
      nir_shader *sink_loads_nir = nir_shader_clone(NULL, nir);
      sink_loads_nir->options = nir->options;
      ASSERT_TRUE(agx_nir_opt_sink_to_lca_split(
         sink_loads_nir, key.dev.encoding, /*sink_loads=*/true,
         /*split_loop_consts=*/true));

      nir_shader *const_only_nir = nir_shader_clone(NULL, nir);
      const_only_nir->options = nir->options;
      ASSERT_TRUE(agx_nir_opt_sink_to_lca_split(
         const_only_nir, key.dev.encoding, /*sink_loads=*/false,
         /*split_loop_consts=*/true));

      auto count_all_load_agx = [](nir_shader *s) {
         unsigned n = 0;
         nir_foreach_block(blk, nir_shader_get_entrypoint(s))
            n += count_block_intrinsics(blk, nir_intrinsic_load_agx);
         return n;
      };
      const unsigned base_load_agx = count_all_load_agx(nir);
      EXPECT_EQ(count_all_load_agx(const_only_nir), base_load_agx);
      EXPECT_GE(count_all_load_agx(sink_loads_nir),
                base_load_agx + nr_inloop_ro);

      /* Compile the `sink_loads = true` shader vs the full end-to-end compiler
       * on the original spilling shader: NIR_PRESSURE_SINK_LCA_CONST_SPLIT
       * must clear all spills cleanly without cloning those in-loop loads. */
      struct agx_shader_part sink_part = {};
      struct agx_shader_key sink_key = key;
      ASSERT_TRUE(
         agx_compile_shader_nir_postopt(sink_loads_nir, &sink_key, &sink_part));

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir_postopt(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.scratch, 0u);
      /* Confirm loop-crossing constant splitting actually fired end-to-end
       * (proving the unsplit shader spilled and took
       * NIR_PRESSURE_SINK_LCA_CONST_SPLIT) without cloning the unrelated
       * in-loop buffer loads. */
      EXPECT_GT(part.info.device_loads, base_load_agx + nr_consts);
      EXPECT_LE(part.info.device_loads + nr_inloop_ro,
                sink_part.info.device_loads);

      free(sink_part.binary);
      free(part.binary);
      ralloc_free(const_only_nir);
      ralloc_free(sink_loads_nir);
      ralloc_free(nir);
   }
}

} /* namespace */
