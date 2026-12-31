/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

class CoarseDynamicBounds : public testing::Test {
 protected:
   CoarseDynamicBounds() { glsl_type_singleton_init_or_ref(); }
   ~CoarseDynamicBounds() { glsl_type_singleton_decref(); }
};

namespace {

struct check_counts {
   unsigned bounds_agx;
   unsigned bounds_lt_agx;
   unsigned ult;
   unsigned bcsel_zero;
   unsigned usub_sat;
   unsigned folded_loads;
   unsigned unfolded_loads;
   unsigned can_speculate_loads;
};

static void
count_in_cf_list(struct exec_list *cf_list, struct check_counts *c)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bounds_agx)
                  c->bounds_agx++;
               else if (alu->op == nir_op_bounds_lt_agx)
                  c->bounds_lt_agx++;
               else if (alu->op == nir_op_ult)
                  c->ult++;
               else if (alu->op == nir_op_usub_sat)
                  c->usub_sat++;
               else if (alu->op == nir_op_bcsel &&
                        nir_src_is_const(alu->src[2].src) &&
                        nir_alu_src_as_uint(alu->src[2]) == 0)
                  c->bcsel_zero++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_agx) {
                  int16_t boff =
                     (int16_t)(nir_intrinsic_base(intr) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                  if (boff != 0)
                     c->folded_loads++;
                  else
                     c->unfolded_loads++;
                  if (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)
                     c->can_speculate_loads++;
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         count_in_cf_list(&nif->then_list, c);
         count_in_cf_list(&nif->else_list, c);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count_in_cf_list(&loop->body, c);
         break;
      }
      default:
         break;
      }
   }
}

static nir_if *
find_if_in_cf_list(struct exec_list *cf_list, nir_op cond_op)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_alu_instr *alu = nir_def_as_alu_or_null(nif->condition.ssa);
         if (alu && alu->op == cond_op)
            return nif;
         nir_if *inner = find_if_in_cf_list(&nif->then_list, cond_op);
         if (inner)
            return inner;
         inner = find_if_in_cf_list(&nif->else_list, cond_op);
         if (inner)
            return inner;
      } else if (node->type == nir_cf_node_loop) {
         nir_if *inner =
            find_if_in_cf_list(&nir_cf_node_as_loop(node)->body, cond_op);
         if (inner)
            return inner;
      }
   }
   return NULL;
}

static void
add_latch_phi_src(nir_phi_instr *phi, nir_block *pred, nir_def *val)
{
   nir_phi_src *ps = nir_phi_instr_add_src(phi, pred, val);
   list_addtail(&ps->src.use_link, &val->uses);
}

static nir_def *
emit_load_agx(nir_builder *b, nir_def *ptr, nir_def *off, unsigned comps,
              int16_t byte_off = 0)
{
   uint32_t base = AGX_NIR_MEMORY_INDEX_BYTES |
                   ((uint32_t)(uint16_t)byte_off
                    << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   return nir_load_agx(
      b, comps, 32, ptr, off,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE |
                                           ACCESS_ROBUST_PER_ELEMENT),
      .base = (int)base, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
}

static uint32_t
extract_guard_sub_imm(nir_if *nif)
{
   nir_alu_instr *cmp = nir_def_as_alu(nif->condition.ssa);
   EXPECT_EQ(cmp->op, nir_op_ult);
   nir_alu_instr *sub = nir_def_as_alu(cmp->src[1].src.ssa);
   EXPECT_EQ(sub->op, nir_op_usub_sat);
   return (uint32_t)nir_alu_src_as_uint(sub->src[1]);
}

TEST_F(CoarseDynamicBounds, UniformLoopMixedAllThreeFormsAndByteOffsetFold)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "mixed dynamic loop");
   b.shader->info.internal = false;

   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *frag_x = nir_channel(&b, nir_load_frag_coord(&b), 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);
   nir_builder_instr_insert(&b, &iv_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *x = nir_imul_imm(&b, &iv_phi->def, 144);
   nir_def *lim11 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 11));
   nir_def *lim7 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 7));
   nir_def *lim3 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));

   /* vec3 at +0x50 */
   nir_def *off50 = nir_iadd_imm(&b, x, 0x50);
   nir_def *v50 = emit_load_agx(&b, buf_ptr, off50, 3);
   nir_def *c50 = nir_ult(&b, off50, lim11);
   nir_def *s50x = nir_bcsel(&b, c50, nir_channel(&b, v50, 0), zero);
   nir_def *s50y = nir_bcsel(&b, c50, nir_channel(&b, v50, 1), zero);
   nir_def *s50z = nir_bcsel(&b, c50, nir_channel(&b, v50, 2), zero);

   /* vec3 at +0x00 */
   nir_def *v00 = emit_load_agx(&b, buf_ptr, x, 3);
   nir_def *c00 = nir_ult(&b, x, lim11);
   nir_def *s00x = nir_bcsel(&b, c00, nir_channel(&b, v00, 0), zero);
   nir_def *s00y = nir_bcsel(&b, c00, nir_channel(&b, v00, 1), zero);
   nir_def *s00z = nir_bcsel(&b, c00, nir_channel(&b, v00, 2), zero);

   /* vec2 at +0x40 */
   nir_def *off40 = nir_iadd_imm(&b, x, 0x40);
   nir_def *v40 = emit_load_agx(&b, buf_ptr, off40, 2);
   nir_def *c40 = nir_ult(&b, off40, lim7);
   nir_def *s40x = nir_bcsel(&b, c40, nir_channel(&b, v40, 0), zero);
   nir_def *s40y = nir_bcsel(&b, c40, nir_channel(&b, v40, 1), zero);

   /* scalar bounds_lt_agx at +0x70 and +0x80 */
   nir_def *off70 = nir_iadd_imm(&b, x, 0x70);
   nir_def *v70 = emit_load_agx(&b, buf_ptr, off70, 1);
   nir_def *b70 = nir_bounds_lt_agx(&b, v70, off70, lim3);

   nir_def *off80 = nir_iadd_imm(&b, x, 0x80);
   nir_def *v80 = emit_load_agx(&b, buf_ptr, off80, 1);
   nir_def *b80 = nir_bounds_lt_agx(&b, v80, off80, lim3);

   nir_def *sum = nir_iadd(&b, &acc_phi->def, s50x);
   sum = nir_iadd(&b, sum, s50y);
   sum = nir_iadd(&b, sum, s50z);
   sum = nir_iadd(&b, sum, s00x);
   sum = nir_iadd(&b, sum, s00y);
   sum = nir_iadd(&b, sum, s00z);
   sum = nir_iadd(&b, sum, s40x);
   sum = nir_iadd(&b, sum, s40y);
   sum = nir_iadd(&b, sum, b70);
   sum = nir_iadd(&b, sum, b80);

   /* Divergent early break after checks (with live-out `sum`). */
   nir_def *early = nir_flt(&b, frag_x, nir_u2f32(&b, b80));
   nir_push_if(&b, early);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv_phi, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, sum);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, sum, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before");
   ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after");
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after dce");

   nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   /* Max need is 0x80 + 3 = 131 (132 bytes). */
   EXPECT_EQ(extract_guard_sub_imm(guard), 131u);

   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);

   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.bounds_lt_agx, 0u);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.usub_sat, 0u);
   /* 4 non-zero-offset loads (+0x50, +0x40, +0x70, +0x80) folded into base! */
   EXPECT_EQ(fast.folded_loads, 4u);
   EXPECT_EQ(fast.unfolded_loads, 1u);

   /* Slow path preserves every exact robustBufferAccess2 check. */
   EXPECT_EQ(slow.bounds_lt_agx, 2u);
   EXPECT_EQ(slow.ult, 3u);
   EXPECT_EQ(slow.bcsel_zero, 8u);
   EXPECT_EQ(slow.folded_loads, 0u);

   /* Idempotent: second run must not re-version slow path. */
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   (void)hdr;
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, UniformCrossNestedIfAndPreambleSizeUnification)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "preamble cross-if");
   b.shader->info.internal = false;

   /* Build @preamble storing desc.z (base=92), usub_sat(desc.z, 3) (base=130),
    * usub_sat(desc.z, 7) (base=150), and usub_sat(desc.z, 11) (base=152). */
   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   b.impl->preamble = pre_fn;
   {
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_def *tbl = nir_load_preamble(&pb, 1, 64, .base = 8);
      nir_def *desc = nir_load_constant_agx(
         &pb, 4, 32, tbl, nir_imm_int(&pb, 3),
         .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                              ACCESS_BUFFER_DESCRIPTOR_AGX),
         .base = 8, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      nir_def *sz = nir_channel(&pb, desc, 2);
      nir_store_preamble(&pb, sz, .base = 92,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_usub_sat(&pb, sz, nir_imm_int(&pb, 3)),
                         .base = 130,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_usub_sat(&pb, sz, nir_imm_int(&pb, 7)),
                         .base = 150,
                         .preamble_class = nir_preamble_class_general);
      nir_store_preamble(&pb, nir_usub_sat(&pb, sz, nir_imm_int(&pb, 11)),
                         .base = 152,
                         .preamble_class = nir_preamble_class_general);
   }

   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 112);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *sz0 = nir_load_preamble(&b, 1, 32, .base = 92);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 30);
   nir_def *frag_x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);
   nir_builder_instr_insert(&b, &iv_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *x = nir_ishl_imm(&b, &iv_phi->def, 7);
   nir_def *rem0 = nir_usub_sat(&b, sz0, x);

   /* Block 1: bounds_agx on base=92 and ult+bcsel on base=150 */
   nir_def *v1 = emit_load_agx(&b, buf_ptr, x, 2, 0x40);
   nir_def *b1x = nir_bounds_agx(&b, nir_channel(&b, v1, 0),
                                 nir_imm_int(&b, 0x44), rem0);
   nir_def *b1y = nir_bounds_agx(&b, nir_channel(&b, v1, 1),
                                 nir_imm_int(&b, 0x48), rem0);

   nir_def *sz7 = nir_load_preamble(&b, 1, 32, .base = 150);
   nir_def *off58 = nir_iadd_imm(&b, x, 0x58);
   nir_def *v2 = emit_load_agx(&b, buf_ptr, x, 2, 0x58);
   nir_def *c2 = nir_ult(&b, off58, sz7);
   nir_def *s2x = nir_bcsel(&b, c2, nir_channel(&b, v2, 0), zero);
   nir_def *s2y = nir_bcsel(&b, c2, nir_channel(&b, v2, 1), zero);

   nir_def *sum1 = nir_iadd(&b, &acc_phi->def, nir_iadd(&b, b1x, b1y));
   sum1 = nir_iadd(&b, sum1, nir_iadd(&b, s2x, s2y));

   /* Nested divergent if containing base=130 bounds_agx and base=152 ult+bcsel. */
   nir_def *div_cond = nir_flt(&b, frag_x, nir_imm_float(&b, 100.0f));
   nir_if *inner_if = nir_push_if(&b, div_cond);
   nir_def *sz3 = nir_load_preamble(&b, 1, 32, .base = 130);
   nir_def *rem3 = nir_usub_sat(&b, sz3, x);
   nir_def *v3 = emit_load_agx(&b, buf_ptr, x, 1, 0x6c);
   nir_def *b3 = nir_bounds_agx(&b, v3, nir_imm_int(&b, 0x6d), rem3);

   nir_def *sz11 = nir_load_preamble(&b, 1, 32, .base = 152);
   nir_def *v4 = emit_load_agx(&b, buf_ptr, x, 3, 0);
   nir_def *c4 = nir_ult(&b, x, sz11);
   nir_def *s4x = nir_bcsel(&b, c4, nir_channel(&b, v4, 0), zero);
   nir_def *s4y = nir_bcsel(&b, c4, nir_channel(&b, v4, 1), zero);
   nir_def *s4z = nir_bcsel(&b, c4, nir_channel(&b, v4, 2), zero);

   nir_def *sum_then = nir_iadd(&b, sum1, b3);
   sum_then = nir_iadd(&b, sum_then, nir_iadd(&b, s4x, nir_iadd(&b, s4y, s4z)));
   nir_pop_if(&b, inner_if);

   nir_def *sum_merged = nir_if_phi(&b, sum_then, sum1);

   nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv_phi, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, sum_merged);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, sum_merged, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before");
   ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after");
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after dce");

   nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   /* Max need is 3 + 0x6d - 1 = 111 (112 bytes), using rep_k = 0 (base=92). */
   EXPECT_EQ(extract_guard_sub_imm(guard), 111u);

   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);

   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.usub_sat, 0u);

   EXPECT_EQ(slow.bounds_agx, 3u);
   EXPECT_EQ(slow.ult, 2u);
   EXPECT_EQ(slow.bcsel_zero, 5u);

   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, DivergentLoopClusterAndSafetyRejection)
{
   for (int with_barrier = 0; with_barrier < 2; with_barrier++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         with_barrier ? "div barrier reject" : "div loop accept");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *mask_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&mask_phi->instr, &mask_phi->def, 1, 32);
      nir_phi_instr_add_src(mask_phi, pre, tid);
      nir_builder_instr_insert(&b, &mask_phi->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_def *x = nir_ishl_imm(&b, nir_ufind_msb(&b, &mask_phi->def), 6);
      nir_def *rem = nir_usub_sat(&b, buf_sz, x);
      nir_def *lim11 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 11));

      nir_def *off10 = nir_iadd_imm(&b, x, 0x10);
      nir_def *v1 = emit_load_agx(&b, buf_ptr, x, 3, 0x10);
      nir_def *c1 = nir_ult(&b, off10, lim11);
      nir_def *s1 = nir_iadd(&b, nir_bcsel(&b, c1, nir_channel(&b, v1, 0), zero),
                             nir_bcsel(&b, c1, nir_channel(&b, v1, 1), zero));
      s1 = nir_iadd(&b, s1, nir_bcsel(&b, c1, nir_channel(&b, v1, 2), zero));

      nir_def *v2 = emit_load_agx(&b, buf_ptr, x, 4, 0x28);
      nir_def *s2 = nir_bounds_agx(&b, nir_channel(&b, v2, 0),
                                   nir_imm_int(&b, 0x2c), rem);
      s2 = nir_iadd(&b, s2,
                    nir_bounds_agx(&b, nir_channel(&b, v2, 1),
                                   nir_imm_int(&b, 0x30), rem));
      s2 = nir_iadd(&b, s2,
                    nir_bounds_agx(&b, nir_channel(&b, v2, 2),
                                   nir_imm_int(&b, 0x34), rem));
      s2 = nir_iadd(&b, s2,
                    nir_bounds_agx(&b, nir_channel(&b, v2, 3),
                                   nir_imm_int(&b, 0x38), rem));

      if (with_barrier) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }

      nir_def *v3 = emit_load_agx(&b, buf_ptr, x, 2, 0x38);
      nir_def *s3 = nir_bounds_agx(&b, nir_channel(&b, v3, 0),
                                   nir_imm_int(&b, 0x3c), rem);
      s3 = nir_iadd(&b, s3,
                    nir_bounds_agx(&b, nir_channel(&b, v3, 1),
                                   nir_imm_int(&b, 0x40), rem));

      nir_def *sum = nir_iadd(&b, &acc_phi->def, nir_iadd(&b, s1, nir_iadd(&b, s2, s3)));

      nir_def *next_mask =
         nir_iand(&b, &mask_phi->def, nir_iadd_imm(&b, &mask_phi->def, -1));
      nir_push_if(&b, nir_ieq_imm(&b, next_mask, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(mask_phi, latch, next_mask);
      add_latch_phi_src(acc_phi, latch, sum);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before");
      bool changed = agx_nir_opt_coarse_dynamic_bounds(b.shader, true);
      nir_validate_shader(b.shader, "after");

      if (with_barrier) {
         EXPECT_FALSE(changed);
      } else {
         ASSERT_TRUE(changed);
         NIR_PASS(_, b.shader, nir_opt_copy_prop);
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
         ASSERT_NE(guard, nullptr);
         EXPECT_EQ(extract_guard_sub_imm(guard), 63u);

         struct check_counts fast = {}, slow = {};
         count_in_cf_list(&guard->then_list, &fast);
         count_in_cf_list(&guard->else_list, &slow);
         EXPECT_EQ(fast.bounds_agx, 0u);
         EXPECT_EQ(fast.ult, 0u);
         EXPECT_EQ(fast.bcsel_zero, 0u);
         EXPECT_EQ(slow.bounds_agx, 6u);
         EXPECT_EQ(slow.ult, 1u);
         EXPECT_EQ(slow.bcsel_zero, 3u);
      }
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, SingleLoadVectorIgnoredAndIorNeverFoldsAddress)
{
   /* Part 1: Single load_agx 32x4 with 1 ult + 4 bcsels must be ignored. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "single vec4");
      b.shader->info.internal = false;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *x = nir_ishl_imm(&b, idx, 4);
      nir_def *v = emit_load_agx(&b, buf_ptr, x, 4);
      nir_def *c = nir_ult(&b, x, nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 15)));
      nir_def *sum = nir_iadd(
         &b,
         nir_iadd(&b, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero),
                  nir_bcsel(&b, c, nir_channel(&b, v, 1), zero)),
         nir_iadd(&b, nir_bcsel(&b, c, nir_channel(&b, v, 2), zero),
                  nir_bcsel(&b, c, nir_channel(&b, v, 3), zero)));
      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Part 2: ior(x, c) may eliminate bounds check (since x|c <= x+c) but MUST
    * NOT fold into load_agx immediate byte offset (since x|c != x+c in general). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ior no addr fold");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));

      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *off = nir_ior_imm(&b, x, (i + 1) * 4);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after ior");

      nir_if *guard = find_if_in_cf_list(&b.impl->body, nir_op_ult);
      ASSERT_NE(guard, nullptr);
      /* Max ior offset is 16, plus k = 3 => need_minus_1 = 19. */
      EXPECT_EQ(extract_guard_sub_imm(guard), 19u);

      struct check_counts fast = {};
      count_in_cf_list(&guard->then_list, &fast);
      EXPECT_EQ(fast.ult, 0u);
      EXPECT_EQ(fast.bcsel_zero, 0u);
      /* NONE of the ior offsets may be folded into load_agx base! */
      EXPECT_EQ(fast.folded_loads, 0u);
      EXPECT_EQ(fast.unfolded_loads, 4u);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, PerBlockFallbackAcrossEscapingBreak)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "per-block fallback");
   b.shader->info.internal = false;

   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *frag_x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);
   nir_builder_instr_insert(&b, &iv_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *x = nir_imul_imm(&b, &iv_phi->def, 96);
   nir_def *lim3 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));

   /* Cluster 1 before an escaping early break. */
   nir_def *sum = &acc_phi->def;
   for (unsigned f = 0; f < 3; f++) {
      nir_def *off = nir_iadd_imm(&b, x, f * 16);
      nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
      nir_def *c = nir_ult(&b, off, lim3);
      sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
      sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
   }

   /* Escaping break prevents spanning cluster 1 and cluster 2 together. */
   nir_def *sum_before_break = sum;
   nir_push_if(&b, nir_flt(&b, frag_x, nir_u2f32(&b, sum)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Cluster 2 after the escaping break, still in the same loop. */
   for (unsigned f = 3; f < 6; f++) {
      nir_def *off = nir_iadd_imm(&b, x, f * 16);
      nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
      nir_def *c = nir_ult(&b, off, lim3);
      sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
      sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
   }

   nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv_phi, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, sum);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, sum_before_break, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before");
   ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after");
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);

   /* Both per-block clusters should be versioned independently. */
   unsigned guard_ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_alu_instr *alu = nir_def_as_alu_or_null(nif->condition.ssa);
         if (alu && alu->op == nir_op_ult)
            guard_ifs++;
      }
   }
   EXPECT_EQ(guard_ifs, 2u);
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, EndToEndAGX2AndAGX3Compile)
{
   enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17S,
   };

   for (unsigned e = 0; e < ARRAY_SIZE(chips); e++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "e2e coarse dyn");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_def *x = nir_imul_imm(&b, &iv_phi->def, 64);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 11));
      nir_def *sum = &acc_phi->def;

      for (unsigned f = 0; f < 4; f++) {
         nir_def *off = nir_iadd_imm(&b, x, f * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 3);
         nir_def *c = nir_ult(&b, off, lim);
         sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
         sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 2), zero));
      }

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, sum);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      agx_preprocess_nir_native(b.shader, chips[e]);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chips[e]);
      key.reserved_preamble = 32;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, InLoopRemainderPhiBoundsImmAndSkipsCoarseUboGuard)
{
   /* Part 1: Loop-carried remainder phi feeding 6 constant-offset bounds_agx
    * checks must be versioned with ult(max_need_minus_1, rem_phi). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop rem phi imm");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_phi_instr *rem_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&rem_phi->instr, &rem_phi->def, 1, 32);
      nir_phi_instr_add_src(rem_phi, pre, buf_sz);
      nir_builder_instr_insert(&b, &rem_phi->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_def *off = nir_imul_imm(&b, &iv_phi->def, 32);
      nir_def *v0 = emit_load_agx(&b, buf_ptr, off, 4);
      nir_def *v1 = emit_load_agx(&b, buf_ptr, nir_iadd_imm(&b, off, 16), 2);
      nir_def *sum = &acc_phi->def;
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v0, 0),
                                    nir_imm_int(&b, 4), &rem_phi->def));
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v0, 1),
                                    nir_imm_int(&b, 8), &rem_phi->def));
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v0, 2),
                                    nir_imm_int(&b, 12), &rem_phi->def));
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v0, 3),
                                    nir_imm_int(&b, 16), &rem_phi->def));
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v1, 0),
                                    nir_imm_int(&b, 20), &rem_phi->def));
      sum = nir_iadd(&b, sum,
                     nir_bounds_agx(&b, nir_channel(&b, v1, 1),
                                    nir_imm_int(&b, 24), &rem_phi->def));

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_def *next_rem = nir_usub_sat(&b, &rem_phi->def, nir_imm_int(&b, 32));
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, latch, next_iv);
      add_latch_phi_src(rem_phi, latch, next_rem);
      add_latch_phi_src(acc_phi, latch, sum);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before rem phi");
      ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after rem phi");
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);

      nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
      ASSERT_NE(guard, nullptr);
      nir_alu_instr *cmp = nir_def_as_alu(guard->condition.ssa);
      EXPECT_TRUE(nir_src_is_const(cmp->src[0].src));
      EXPECT_EQ(nir_alu_src_as_uint(cmp->src[0]), 23u);
      EXPECT_EQ(cmp->src[1].src.ssa, &rem_phi->def);

      struct check_counts fast = {}, slow = {};
      count_in_cf_list(&guard->then_list, &fast);
      count_in_cf_list(&guard->else_list, &slow);
      EXPECT_EQ(fast.bounds_agx, 0u);
      EXPECT_EQ(fast.can_speculate_loads, 0u);
      EXPECT_EQ(slow.bounds_agx, 6u);

      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Part 2: An enclosing iand(uge(sz0, 128), uge(sz1, 64)) coarse-UBO guard
    * (from agx_nir_opt_coarse_ubo_bounds) must NOT be re-versioned in its else
    * slow path. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip coarse ubo else");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr0 = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *sz0 = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *ptr1 = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *sz1 = nir_load_preamble(&b, 1, 32, .base = 20);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 22);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_def *cond = nir_iand(&b, nir_uge_imm(&b, sz0, 32),
                               nir_uge_imm(&b, sz1, 32));
      nir_push_if(&b, cond);
      nir_def *f0 = emit_load_agx(&b, ptr0, zero, 4);
      nir_def *f1 = emit_load_agx(&b, ptr1, zero, 4);
      nir_def *fast_sum = nir_iadd(&b, nir_channel(&b, f0, 0),
                                   nir_channel(&b, f1, 0));
      nir_push_else(&b, NULL);
      nir_def *s0 = emit_load_agx(&b, ptr0, zero, 4);
      nir_def *s1 = emit_load_agx(&b, ptr1, zero, 4);
      nir_def *slow_sum = zero;
      for (unsigned c = 0; c < 4; c++) {
         slow_sum = nir_iadd(&b, slow_sum,
                             nir_bounds_agx(&b, nir_channel(&b, s0, c),
                                            nir_imm_int(&b, (c + 1) * 4), sz0));
         slow_sum = nir_iadd(&b, slow_sum,
                             nir_bounds_agx(&b, nir_channel(&b, s1, c),
                                            nir_imm_int(&b, (c + 1) * 4), sz1));
      }
      nir_pop_if(&b, NULL);
      nir_def *sum = nir_iadd(&b, &acc_phi->def,
                              nir_if_phi(&b, fast_sum, slow_sum));

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, sum);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before ubo guard skip");
      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after ubo guard skip");
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, UltBcselConsumerLoadExtensionAndClearsCanSpeculate)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "ult bcsel consumer load");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *desc = nir_load_preamble(&b, 3, 32, .base = 10);
   nir_def *base_lo = nir_channel(&b, desc, 0);
   nir_def *base_hi = nir_channel(&b, desc, 1);
   nir_def *buf_sz = nir_channel(&b, desc, 2);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);
   nir_builder_instr_insert(&b, &iv_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *x = nir_imul_imm(&b, &iv_phi->def, 64);
   nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));

   nir_def *sum = &acc_phi->def;
   nir_def *span_const = NULL;
   for (unsigned f = 0; f < 4; f++) {
      nir_def *off = nir_iadd_imm(&b, x, f * 16);
      nir_def *c = nir_ult(&b, off, lim);
      nir_def *lo = nir_bcsel(&b, c, base_lo, zero);
      nir_def *hi = nir_bcsel(&b, c, base_hi, one);
      nir_def *ptr = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *eff_off = nir_bcsel(&b, c, off, zero);
      nir_def *val = emit_load_agx(&b, ptr, eff_off, 1);
      if (f == 1)
         span_const = nir_imm_int(&b, 8);
      sum = nir_iadd(&b, sum, val);
   }
   /* Use a load_const defined inside the guarded span as a constant-required
    * operand outside the span; it must be hoisted rather than phi-merged. */
   nir_def *masked = nir_ubfe(&b, sum, zero, span_const);
   sum = nir_iadd(&b, sum, masked);

   nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv_phi, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, sum);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, sum, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before consumer load");
   ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after consumer load");
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);

   nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   EXPECT_EQ(extract_guard_sub_imm(guard), 51u);

   /* Fast path must include all 4 consumer loads, eliminate all ult/bcsel,
    * fold byte offsets for f = 1..3, and clear ACCESS_CAN_SPECULATE. */
   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.folded_loads + fast.unfolded_loads, 4u);
   EXPECT_EQ(fast.folded_loads, 3u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(slow.ult, 4u);

   /* Merge block after the guard must NOT leak any 64-bit pointer phis, and
    * the trailing ubfe width must remain a constant (not a phi). */
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&guard->cf_node));
   nir_foreach_phi(phi, after) {
      EXPECT_NE(phi->def.bit_size, 64u);
   }
   bool found_ubfe = false;
   nir_foreach_instr(instr, after) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_ubfe) {
         found_ubfe = true;
         EXPECT_TRUE(nir_src_is_const(nir_instr_as_alu(instr)->src[2].src));
      }
   }
   EXPECT_TRUE(found_ubfe);

   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, CollapsesImpliedInnerZeroPageGuardAndSkipsFlatDiv)
{
   /* Part 1: An inner zero-page cluster guard ult(x, usub_sat(sz, 0x10))
    * whose else arm uses bcsel(ult_cond, ..., 0) is implied by an outer guard
    * ult(x, usub_sat(sz, 0x20)); the fast path must collapse the inner guard
    * completely so no redundant branch or join phis remain. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "implied inner zp guard");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *desc = nir_load_preamble(&b, 3, 32, .base = 10);
      nir_def *base_lo = nir_channel(&b, desc, 0);
      nir_def *base_hi = nir_channel(&b, desc, 1);
      nir_def *buf_sz = nir_channel(&b, desc, 2);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_def *x = nir_imul_imm(&b, &iv_phi->def, 64);

      /* Outer check at +0x20 (need_minus_1 = 0x20). */
      nir_def *off20 = nir_iadd_imm(&b, x, 0x20);
      nir_def *c20 = nir_ult(&b, off20, buf_sz);
      nir_def *p20 = nir_pack_64_2x32_split(
         &b, nir_bcsel(&b, c20, base_lo, zero),
         nir_bcsel(&b, c20, base_hi, one));
      nir_def *v20 = emit_load_agx(&b, p20, nir_bcsel(&b, c20, off20, zero), 1);

      /* Nested divergent branch containing pre-computed ult + bcsel feeding an
       * inner zero-page cluster guard at +0x00, +0x08, +0x10 (0x10 <= 0x20). */
      nir_if *div_if = nir_push_if(&b, nir_ine_imm(&b, nir_iand(&b, v20, tid), 0));
      nir_def *offs[3];
      nir_def *conds[3];
      for (unsigned i = 0; i < 3; i++) {
         nir_def *oi = nir_iadd_imm(&b, x, i * 8);
         conds[i] = nir_ult(&b, oi, buf_sz);
         offs[i] = nir_bcsel(&b, conds[i], oi, zero);
      }

      nir_def *inner_cond =
         nir_ult(&b, x, nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 0x10)));
      nir_if *inner_if = nir_push_if(&b, inner_cond);
      nir_def *fast_ptr = nir_pack_64_2x32_split(&b, base_lo, base_hi);
      nir_def *ft = nir_iadd(&b, emit_load_agx(&b, fast_ptr, offs[0], 1),
                             nir_iadd(&b, emit_load_agx(&b, fast_ptr, offs[1], 1),
                                      emit_load_agx(&b, fast_ptr, offs[2], 1)));
      nir_push_else(&b, inner_if);
      nir_def *st = zero;
      for (unsigned i = 0; i < 3; i++) {
         nir_def *sp = nir_pack_64_2x32_split(
            &b, nir_bcsel(&b, conds[i], base_lo, zero),
            nir_bcsel(&b, conds[i], base_hi, one));
         st = nir_iadd(&b, st, emit_load_agx(&b, sp, offs[i], 1));
      }
      nir_pop_if(&b, inner_if);
      nir_def *inner_val = nir_if_phi(&b, ft, st);
      nir_pop_if(&b, div_if);
      nir_def *sum = nir_iadd(
         &b, &acc_phi->def,
         nir_iadd(&b, v20, nir_if_phi(&b, inner_val, zero)));

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, sum);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, sum, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before inner zp");
      ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after inner zp");
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);

      nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
      ASSERT_NE(guard, nullptr);
      EXPECT_EQ(extract_guard_sub_imm(guard), 0x20u);

      /* Fast path must have ZERO nested ifs, ZERO ult, and ZERO bcsel. */
      EXPECT_EQ(find_if_in_cf_list(&guard->then_list, nir_op_ult), nullptr);
      struct check_counts fast = {};
      count_in_cf_list(&guard->then_list, &fast);
      EXPECT_EQ(fast.ult, 0u);
      EXPECT_EQ(fast.bcsel_zero, 0u);
      EXPECT_EQ(fast.folded_loads + fast.unfolded_loads, 4u);

      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Part 2: Divergent checks outside any loop must NOT be versioned. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip flat divergent");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *x = nir_ishl_imm(&b, tid, 6);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *acc = zero;
      for (unsigned i = 0; i < 6; i++) {
         nir_def *off = nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Part 3: Uniform-condition checks outside loops inside divergent control
    * flow (`entry_block->divergent`) must also be skipped. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip flat divergent cf");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
      nir_def *zero = nir_imm_int(&b, 0);

      nir_push_if(&b, nir_ine_imm(&b, tid, 0));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *off = nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, NeverClonesTextureOps)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "never clone tex");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *acc = zero;
   for (unsigned i = 0; i < 2; i++) {
      nir_def *off = nir_iadd_imm(&b, x, i * 16);
      nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
      nir_def *c = nir_ult(&b, off, lim);
      acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
      acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
   }

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_vec2(&b, acc, acc));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   acc = nir_iadd(&b, acc, nir_channel(&b, &tex->def, 0));

   for (unsigned i = 2; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, x, i * 16);
      nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
      nir_def *c = nir_ult(&b, off, lim);
      acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
      acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
   }
   nir_store_global(&b, acc, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before tex skip");
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after tex skip");

   unsigned tex_count = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_tex)
            tex_count++;
      }
   }
   EXPECT_EQ(tex_count, 1u);
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, RejectsPostDivergentBreakLoopCounterSubgroupCluster)
{
   /* Part 1: Loop-header counter X exiting a loop via a divergent break has
    * def->divergent == false, yet diverges at the reconverged post-loop block.
    * A post-loop bounds cluster containing a subgroup op (ballot) must NOT be
    * treated as cond_uniform and must be rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "post div-break ballot");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_def *x = nir_ishl_imm(&b, &iv_phi->def, 6);

      /* Divergent break causes loop->divergent_break = true while keeping
       * iv_phi and x uniform at their definition site in the loop header. */
      nir_push_if(&b, nir_ieq(&b, tid, &iv_phi->def));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, latch, next_iv);
      nir_pop_loop(&b, loop);

      nir_block *after_loop = nir_cursor_current_block(b.cursor);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++) {
         if (i == 2) {
            nir_def *mask = nir_ballot(&b, 1, 32, nir_ine_imm(&b, acc, 0));
            acc = nir_iadd(&b, acc, mask);
         }
         nir_def *off = nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before post div-break ballot");
      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after post div-break ballot");

      EXPECT_FALSE(x->divergent);
      EXPECT_FALSE(after_loop->divergent);
      EXPECT_TRUE(nir_def_is_divergent_at_use_block(x, after_loop));

      unsigned ballots = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_ballot)
               ballots++;
         }
      }
      EXPECT_EQ(ballots, 1u);
      ralloc_free(b.shader);
   }

   /* Part 2: Inside an outer loop (so in_loop == true does not reject on its
    * own), an inner loop-header counter exiting via a divergent break feeds a
    * post-inner-loop bounds cluster containing a quad derivative (ddx).
    * Must be rejected because cond_uniform is false at entry_block. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "outer-loop post div-break ddx");
      b.shader->info.internal = false;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *outer_cnt = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *inner_cnt = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *frag_x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *outer_pre = nir_cursor_current_block(b.cursor);
      nir_loop *outer_loop = nir_push_loop(&b);

      nir_phi_instr *outer_iv = nir_phi_instr_create(b.shader);
      nir_def_init(&outer_iv->instr, &outer_iv->def, 1, 32);
      nir_phi_instr_add_src(outer_iv, outer_pre, zero);
      nir_builder_instr_insert(&b, &outer_iv->instr);

      nir_phi_instr *outer_acc = nir_phi_instr_create(b.shader);
      nir_def_init(&outer_acc->instr, &outer_acc->def, 1, 32);
      nir_phi_instr_add_src(outer_acc, outer_pre, zero);
      nir_builder_instr_insert(&b, &outer_acc->instr);

      nir_block *inner_pre = nir_cursor_current_block(b.cursor);
      nir_loop *inner_loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, inner_pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_def *x = nir_ishl_imm(&b, &iv_phi->def, 6);

      nir_push_if(&b, nir_flt(&b, frag_x, nir_u2f32(&b, &iv_phi->def)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, inner_cnt));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *inner_latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, inner_latch, next_iv);
      nir_pop_loop(&b, inner_loop);

      nir_block *after_inner = nir_cursor_current_block(b.cursor);
      nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
      nir_def *acc = &outer_acc->def;
      for (unsigned i = 0; i < 4; i++) {
         if (i == 2) {
            nir_def *dx = nir_ddx(&b, nir_u2f32(&b, acc));
            acc = nir_iadd(&b, acc, nir_f2u32(&b, dx));
         }
         nir_def *off = nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }

      nir_def *next_outer = nir_iadd_imm(&b, &outer_iv->def, 1);
      nir_push_if(&b, nir_uge(&b, next_outer, outer_cnt));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *outer_latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(outer_iv, outer_latch, next_outer);
      add_latch_phi_src(outer_acc, outer_latch, acc);
      nir_pop_loop(&b, outer_loop);

      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before outer-loop post div-break ddx");
      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after outer-loop post div-break ddx");

      EXPECT_FALSE(x->divergent);
      EXPECT_FALSE(after_inner->divergent);
      EXPECT_TRUE(nir_def_is_divergent_at_use_block(x, after_inner));

      unsigned ddx_count = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_ddx)
               ddx_count++;
         }
      }
      EXPECT_EQ(ddx_count, 1u);
      ralloc_free(b.shader);
   }

   /* Part 3: Same scenario for best_rep (a non-preamble loop-header remainder
    * exiting a divergent-break inner loop inside an outer loop) with a uniform
    * X and a subgroup op (ballot) in the post-inner-loop cluster. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "outer-loop post div-break rep ballot");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *outer_cnt = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *inner_cnt = nir_load_preamble(&b, 1, 32, .base = 18);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 20);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 22);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *outer_pre = nir_cursor_current_block(b.cursor);
      nir_loop *outer_loop = nir_push_loop(&b);

      nir_phi_instr *outer_iv = nir_phi_instr_create(b.shader);
      nir_def_init(&outer_iv->instr, &outer_iv->def, 1, 32);
      nir_phi_instr_add_src(outer_iv, outer_pre, zero);
      nir_builder_instr_insert(&b, &outer_iv->instr);

      nir_phi_instr *outer_acc = nir_phi_instr_create(b.shader);
      nir_def_init(&outer_acc->instr, &outer_acc->def, 1, 32);
      nir_phi_instr_add_src(outer_acc, outer_pre, zero);
      nir_builder_instr_insert(&b, &outer_acc->instr);

      nir_block *inner_pre = nir_cursor_current_block(b.cursor);
      nir_loop *inner_loop = nir_push_loop(&b);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, inner_pre, zero);
      nir_builder_instr_insert(&b, &iv_phi->instr);

      nir_phi_instr *rem_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&rem_phi->instr, &rem_phi->def, 1, 32);
      nir_phi_instr_add_src(rem_phi, inner_pre, buf_sz);
      nir_builder_instr_insert(&b, &rem_phi->instr);

      nir_push_if(&b, nir_ieq(&b, tid, &iv_phi->def));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
      nir_def *next_rem = nir_usub_sat(&b, &rem_phi->def, nir_imm_int(&b, 32));
      nir_push_if(&b, nir_uge(&b, next_iv, inner_cnt));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *inner_latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv_phi, inner_latch, next_iv);
      add_latch_phi_src(rem_phi, inner_latch, next_rem);
      nir_pop_loop(&b, inner_loop);

      nir_block *after_inner = nir_cursor_current_block(b.cursor);
      nir_def *lim = nir_usub_sat(&b, &rem_phi->def, nir_imm_int(&b, 3));
      nir_def *acc = &outer_acc->def;
      for (unsigned i = 0; i < 4; i++) {
         if (i == 2) {
            nir_def *mask = nir_ballot(&b, 1, 32, nir_ine_imm(&b, acc, 0));
            acc = nir_iadd(&b, acc, mask);
         }
         nir_def *off = nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim);
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         acc = nir_iadd(&b, acc, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }

      nir_def *next_outer = nir_iadd_imm(&b, &outer_iv->def, 1);
      nir_push_if(&b, nir_uge(&b, next_outer, outer_cnt));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *outer_latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(outer_iv, outer_latch, next_outer);
      add_latch_phi_src(outer_acc, outer_latch, acc);
      nir_pop_loop(&b, outer_loop);

      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before outer-loop post div-break rep");
      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after outer-loop post div-break rep");

      EXPECT_FALSE(rem_phi->def.divergent);
      EXPECT_FALSE(after_inner->divergent);
      EXPECT_TRUE(nir_def_is_divergent_at_use_block(&rem_phi->def, after_inner));

      unsigned ballots = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_ballot)
               ballots++;
         }
      }
      EXPECT_EQ(ballots, 1u);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, VertexShaderUniformAndDivergentLoopClusters)
{
   /* Part 1: Straight-line uniform multi-field struct cluster in a vertex
    * shader (mixed bounds_agx remainder, bounds_lt_agx, and ult+bcsel) must
    * version into a single coarse guard with folded AGX3 byte offsets while
    * keeping epilogue store_uvs_agx outside the diamond. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs uniform flat cluster");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *rem0 = nir_usub_sat(&b, buf_sz, x);
      nir_def *v0 = emit_load_agx(&b, buf_ptr, x, 4);
      nir_def *r0x = nir_bounds_agx(&b, nir_channel(&b, v0, 0),
                                    nir_imm_int(&b, 4), rem0);
      nir_def *r0y = nir_bounds_agx(&b, nir_channel(&b, v0, 1),
                                    nir_imm_int(&b, 8), rem0);
      nir_def *r0z = nir_bounds_agx(&b, nir_channel(&b, v0, 2),
                                    nir_imm_int(&b, 12), rem0);
      nir_def *r0w = nir_bounds_agx(&b, nir_channel(&b, v0, 3),
                                    nir_imm_int(&b, 16), rem0);

      nir_def *lim3 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
      nir_def *off16 = nir_iadd_imm(&b, x, 16);
      nir_def *v16 = emit_load_agx(&b, buf_ptr, off16, 1);
      nir_def *b16 = nir_bounds_lt_agx(&b, v16, off16, lim3);

      nir_def *off20 = nir_iadd_imm(&b, x, 20);
      nir_def *v20 = emit_load_agx(&b, buf_ptr, off20, 2);
      nir_def *c20 = nir_ult(&b, off20, nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 7)));
      nir_def *s20x = nir_bcsel(&b, c20, nir_channel(&b, v20, 0), zero);
      nir_def *s20y = nir_bcsel(&b, c20, nir_channel(&b, v20, 1), zero);

      nir_def *sum = nir_iadd(&b, nir_iadd(&b, r0x, r0y), nir_iadd(&b, r0z, r0w));
      sum = nir_iadd(&b, sum, nir_iadd(&b, b16, nir_iadd(&b, s20x, s20y)));
      for (unsigned c = 0; c < 4; c++)
         nir_store_uvs_agx(&b, c == 0 ? sum : nir_imm_float(&b, c == 3 ? 1.0f : 0.0f),
                           nir_imm_intN_t(&b, c, 16));

      nir_validate_shader(b.shader, "before vs uniform flat");
      ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after vs uniform flat");

      nir_if *guard = find_if_in_cf_list(&b.impl->body, nir_op_ult);
      ASSERT_NE(guard, nullptr);

      struct check_counts fast = {}, slow = {};
      count_in_cf_list(&guard->then_list, &fast);
      count_in_cf_list(&guard->else_list, &slow);
      EXPECT_EQ(fast.bounds_agx, 0u);
      EXPECT_EQ(fast.bounds_lt_agx, 0u);
      EXPECT_EQ(fast.ult, 0u);
      EXPECT_EQ(fast.bcsel_zero, 0u);
      EXPECT_GE(fast.folded_loads, 2u);
      EXPECT_EQ(slow.bounds_agx, 4u);
      EXPECT_EQ(slow.bounds_lt_agx, 1u);
      EXPECT_EQ(slow.ult, 1u);

      unsigned uvs_stores = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_uvs_agx)
               uvs_stores++;
         }
      }
      EXPECT_EQ(uvs_stores, 4u);
      ralloc_free(b.shader);
   }

   /* Part 2: Divergent loop pulling multi-field records in a vertex shader
    * must version the loop-body cluster with folded AGX3 byte offsets. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs divergent loop cluster");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

      nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc = nir_phi_instr_create(b.shader);
      nir_def_init(&acc->instr, &acc->def, 1, 32);
      nir_phi_instr_add_src(acc, pre, zero);
      nir_builder_instr_insert(&b, &acc->instr);

      nir_def *x = nir_ishl_imm(&b, nir_iadd(&b, vid, &iv->def), 6);
      nir_def *lim7 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 7));
      nir_def *sum = &acc->def;
      for (unsigned i = 0; i < 4; i++) {
         nir_def *off = i == 0 ? x : nir_iadd_imm(&b, x, i * 16);
         nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
         nir_def *c = nir_ult(&b, off, lim7);
         sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
         sum = nir_iadd(&b, sum, nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
      }

      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_push_if(&b, nir_uge(&b, next_iv, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc, latch, sum);
      nir_pop_loop(&b, loop);

      for (unsigned c = 0; c < 4; c++)
         nir_store_uvs_agx(&b, c == 0 ? sum : nir_imm_float(&b, c == 3 ? 1.0f : 0.0f),
                           nir_imm_intN_t(&b, c, 16));

      nir_validate_shader(b.shader, "before vs div loop");
      ASSERT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
      nir_validate_shader(b.shader, "after vs div loop");

      nir_if *guard = NULL;
      foreach_list_typed(nir_cf_node, n, node, &loop->body) {
         if (n->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(n);
            if (!nir_cf_list_is_empty_block(&nif->else_list)) {
               guard = nif;
               break;
            }
         }
      }
      ASSERT_NE(guard, nullptr);

      struct check_counts fast = {}, slow = {};
      count_in_cf_list(&guard->then_list, &fast);
      count_in_cf_list(&guard->else_list, &slow);
      EXPECT_EQ(fast.ult, 0u);
      EXPECT_EQ(fast.bcsel_zero, 0u);
      EXPECT_EQ(fast.folded_loads, 3u);
      EXPECT_EQ(slow.ult, 4u);
      EXPECT_EQ(slow.bcsel_zero, 8u);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, VertexShaderNeverClonesStoreUvsAgx)
{
   /* A store_uvs_agx interleaved inside a uniform bounds cluster must never be
    * duplicated across a versioned if/else (required by AGX3 static vertex
    * output protocols). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs store_uvs reject");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 14);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *lim = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 7));
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *v0 = emit_load_agx(&b, buf_ptr, x, 2);
   nir_def *c0 = nir_ult(&b, x, lim);
   nir_def *s0 = nir_iadd(&b, nir_bcsel(&b, c0, nir_channel(&b, v0, 0), zero),
                          nir_bcsel(&b, c0, nir_channel(&b, v0, 1), zero));

   /* Interleaved UVS write splits the cluster; neither side alone meets
    * COARSE_DYN_UNIFORM_FLAT_MIN_SAV. */
   nir_store_uvs_agx(&b, s0, nir_imm_intN_t(&b, 0, 16));

   nir_def *off16 = nir_iadd_imm(&b, x, 16);
   nir_def *v1 = emit_load_agx(&b, buf_ptr, off16, 2);
   nir_def *c1 = nir_ult(&b, off16, lim);
   nir_def *s1 = nir_iadd(&b, nir_bcsel(&b, c1, nir_channel(&b, v1, 0), zero),
                          nir_bcsel(&b, c1, nir_channel(&b, v1, 1), zero));
   nir_store_uvs_agx(&b, s1, nir_imm_intN_t(&b, 1, 16));
   nir_store_uvs_agx(&b, nir_imm_float(&b, 0.0f), nir_imm_intN_t(&b, 2, 16));
   nir_store_uvs_agx(&b, nir_imm_float(&b, 1.0f), nir_imm_intN_t(&b, 3, 16));

   nir_validate_shader(b.shader, "before vs store_uvs reject");
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after vs store_uvs reject");

   unsigned uvs_stores = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_uvs_agx)
            uvs_stores++;
      }
   }
   EXPECT_EQ(uvs_stores, 4u);
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, EndToEndNoPreambleVertexBoundsShareAndCoarse)
{
   /* Verify that !form_preamble (no_preamble + g17p_uniform_dma) AGX3 vertex
    * shaders run both agx_nir_share_bounds() and
    * agx_nir_opt_coarse_dynamic_bounds() cleanly across AGX3B and AGX3C
    * targets (including M5 / G17S without emit_agx3d). */
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));

      /* Case A: Unshared constant-end (> 255) bounds_agx and shared-base
       * dynamic bounds_lt_agx in a !form_preamble vertex shader. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "e2e vs no_preamble share");
         b.shader->info.internal = false;
         b.shader->info.io_lowered = true;
         b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

         nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *vid = nir_load_vertex_id(&b);
         nir_def *base = nir_ishl_imm(&b, vid, 6);

         /* Large constant-end UBO-like bounds (> 255) within a 255-byte
          * anchor window sharing buf_sz. */
         nir_def *acc = nir_imm_int(&b, 0);
         const uint32_t const_ends[] = {0x8c1u, 0x901u, 0x941u, 0x981u};
         for (uint32_t end : const_ends) {
            nir_def *ld = nir_load_constant_agx(
               &b, 1, 32, buf_ptr, nir_imm_int(&b, end - 1),
               .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                    ACCESS_CAN_REORDER |
                                                    ACCESS_CAN_SPECULATE),
               .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
               .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
            acc = nir_iadd(&b, acc,
                           nir_bounds_agx(&b, ld, nir_imm_int(&b, end), buf_sz));
         }

         /* Dynamic bounds_lt_agx sharing (base, lim3). */
         nir_def *lim3 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 3));
         for (unsigned i = 0; i < 4; i++) {
            nir_def *off = nir_iadd_imm(&b, base, 0x20 + i * 4);
            nir_def *ld = emit_load_agx(&b, buf_ptr, off, 1);
            acc = nir_iadd(&b, acc, nir_bounds_lt_agx(&b, ld, off, lim3));
         }

         for (unsigned c = 0; c < 4; c++)
            nir_store_uvs_agx(&b, c == 0 ? acc : nir_imm_float(&b, c == 3 ? 1.0f : 0.0f),
                              nir_imm_intN_t(&b, c, 16));

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.dev.soft_fault = true;
         key.no_preamble = true;
         key.g17p_uniform_dma = true;
         key.reserved_preamble = 16;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_NE(part.binary, nullptr);
         EXPECT_GT(part.info.binary_size, 0u);
         EXPECT_EQ(part.info.ra_spill_ops, 0u);

         /* Verify agx_nir_share_bounds lowered the large (> 255) constant ends
          * into small immediate bounds_agx against a shared usub_sat remainder
          * even when !form_preamble and !emit_agx3d (e.g. G17S / M5). */
         unsigned large_const_bounds = 0;
         nir_foreach_block(blk, b.impl) {
            nir_foreach_instr(instr, blk) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bounds_agx &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_alu_src_as_uint(alu->src[1]) > 255u)
                  large_const_bounds++;
            }
         }
         EXPECT_EQ(large_const_bounds, 0u);

         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Case B: !form_preamble vertex shader with a divergent loop pulling
       * multi-field buffer records + epilogue UVS outputs. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "e2e vs no_preamble coarse");
         b.shader->info.internal = false;
         b.shader->info.io_lowered = true;
         b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

         nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *count = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *vid = nir_load_vertex_id(&b);
         nir_def *zero = nir_imm_int(&b, 0);

         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);

         nir_phi_instr *iv = nir_phi_instr_create(b.shader);
         nir_def_init(&iv->instr, &iv->def, 1, 32);
         nir_phi_instr_add_src(iv, pre, zero);
         nir_builder_instr_insert(&b, &iv->instr);

         nir_phi_instr *acc = nir_phi_instr_create(b.shader);
         nir_def_init(&acc->instr, &acc->def, 1, 32);
         nir_phi_instr_add_src(acc, pre, zero);
         nir_builder_instr_insert(&b, &acc->instr);

         nir_def *x = nir_ishl_imm(&b, nir_iadd(&b, vid, &iv->def), 6);
         nir_def *lim7 = nir_usub_sat(&b, buf_sz, nir_imm_int(&b, 7));
         nir_def *sum = &acc->def;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *off = i == 0 ? x : nir_iadd_imm(&b, x, i * 16);
            nir_def *v = emit_load_agx(&b, buf_ptr, off, 2);
            nir_def *c = nir_ult(&b, off, lim7);
            sum = nir_iadd(&b, sum,
                           nir_bcsel(&b, c, nir_channel(&b, v, 0), zero));
            sum = nir_iadd(&b, sum,
                           nir_bcsel(&b, c, nir_channel(&b, v, 1), zero));
         }

         nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
         nir_push_if(&b, nir_uge(&b, next_iv, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_block *latch = nir_cursor_current_block(b.cursor);
         add_latch_phi_src(iv, latch, next_iv);
         add_latch_phi_src(acc, latch, sum);
         nir_pop_loop(&b, loop);

         for (unsigned c = 0; c < 4; c++)
            nir_store_uvs_agx(&b, c == 0 ? sum : nir_imm_float(&b, c == 3 ? 1.0f : 0.0f),
                              nir_imm_intN_t(&b, c, 16));

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.dev.soft_fault = true;
         key.no_preamble = true;
         key.g17p_uniform_dma = true;
         key.reserved_preamble = 16;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_NE(part.binary, nullptr);
         EXPECT_GT(part.info.binary_size, 0u);
         EXPECT_EQ(part.info.ra_spill_ops, 0u);

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(CoarseDynamicBounds, UgeRemainder16BitBcsel)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "uge remainder 16bit");
   b.shader->info.internal = false;
   nir_def *buf_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf_sz = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *zero16 = nir_imm_intN_t(&b, 0, 16);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 10);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, pre, zero);
   nir_builder_instr_insert(&b, &iv->instr);

   nir_phi_instr *acc = nir_phi_instr_create(b.shader);
   nir_def_init(&acc->instr, &acc->def, 1, 32);
   nir_phi_instr_add_src(acc, pre, zero);
   nir_builder_instr_insert(&b, &acc->instr);

   nir_def *x = nir_ishl_imm(&b, nir_iadd(&b, lid, &iv->def), 5);
   nir_def *rem = nir_usub_sat(&b, buf_sz, x);
   nir_def *sum = &acc->def;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = i == 0 ? x : nir_iadd_imm(&b, x, i * 2);
      nir_def *v16 = nir_load_agx(
         &b, 1, 16, buf_ptr, off,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE |
                                              ACCESS_ROBUST_PER_ELEMENT),
         .base = AGX_NIR_MEMORY_INDEX_BYTES,
         .format = PIPE_FORMAT_R16_UINT);
      nir_def *c = nir_uge(&b, rem, nir_imm_int(&b, (i + 1) * 2));
      nir_def *m = nir_bcsel(&b, c, v16, zero16);
      sum = nir_iadd(&b, sum, nir_u2u32(&b, m));
   }
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, x, 8 + i * 4);
      nir_def *v32 = emit_load_agx(&b, buf_ptr, off, 1);
      nir_def *m = nir_bounds_agx(&b, v32, nir_imm_int(&b, 12 + i * 4), rem);
      sum = nir_iadd(&b, sum, m);
   }

   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv, latch, next_iv);
   add_latch_phi_src(acc, latch, sum);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, sum, out_ptr, .write_mask = 1);

   EXPECT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after UgeRemainder16BitBcsel");

   /* Every uge(rem, imm) and bounds_agx inside the fast path must vanish. */
   unsigned fast_uges = 0, fast_bounds = 0, fast_bcsels = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(blk, impl) {
      nir_cf_node *parent = blk->cf_node.parent;
      if (parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(parent);
      if (blk != nir_if_first_then_block(nif))
         continue;
      /* The coarse guard then-branch has no uge, bounds_agx, or bcsel. */
      if (nir_block_ends_in_jump(blk))
         continue;
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_uge)
            fast_uges++;
         if (alu->op == nir_op_bounds_agx)
            fast_bounds++;
         if (alu->op == nir_op_bcsel)
            fast_bcsels++;
      }
   }
   EXPECT_EQ(fast_uges, 0u);
   EXPECT_EQ(fast_bounds, 0u);
   EXPECT_EQ(fast_bcsels, 0u);

   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, SingleZeroPageVectorLoadInLoopIgnored)
{
   /* A single zero-page-guarded 32x4 load_agx with 1 ult + 3 pointer/offset
    * bcsels + 1 usub_sat + 4 bounds_agx has 9 saved_ops (>= loop min_saved 5),
    * but still guards only one load_agx and must not be split into an if/else
    * diamond inside a loop. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "single zp vec4 in loop");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *desc = nir_load_preamble(&b, 3, 32, .base = 10);
   nir_def *base_lo = nir_channel(&b, desc, 0);
   nir_def *base_hi = nir_channel(&b, desc, 1);
   nir_def *buf_sz = nir_channel(&b, desc, 2);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);
   nir_builder_instr_insert(&b, &iv_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *off = nir_ishl_imm(&b, &iv_phi->def, 4);
   nir_def *c = nir_ult(&b, off, buf_sz);
   nir_def *lo = nir_bcsel(&b, c, base_lo, zero);
   nir_def *hi = nir_bcsel(&b, c, base_hi, one);
   nir_def *ptr = nir_pack_64_2x32_split(&b, lo, hi);
   nir_def *eff_off = nir_bcsel(&b, c, off, zero);
   nir_def *v = emit_load_agx(&b, ptr, eff_off, 4);
   nir_def *rem = nir_usub_sat(&b, buf_sz, off);
   nir_def *s = &acc_phi->def;
   for (unsigned comp = 0; comp < 4; comp++) {
      nir_def *bnd =
         nir_bounds_agx(&b, nir_channel(&b, v, comp),
                        nir_imm_int(&b, (comp + 1) * 4), rem);
      s = nir_iadd(&b, s, bnd);
   }

   nir_def *next_iv = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next_iv, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv_phi, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, s);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, s, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before single zp vec4");
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, NeverClonesNestedLoopInSpan)
{
   /* Two loads sharing (x, buf_sz) that straddle an unrelated nested loop must
    * not duplicate that nested loop into both arms of a coarse guard. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "no nested loop clone");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *desc = nir_load_preamble(&b, 3, 32, .base = 10);
   nir_def *base_lo = nir_channel(&b, desc, 0);
   nir_def *base_hi = nir_channel(&b, desc, 1);
   nir_def *buf_sz = nir_channel(&b, desc, 2);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *count = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);

   auto emit_zp_load = [&](nir_def *off) {
      nir_def *c = nir_ult(&b, off, buf_sz);
      nir_def *lo = nir_bcsel(&b, c, base_lo, zero);
      nir_def *hi = nir_bcsel(&b, c, base_hi, one);
      nir_def *ptr = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *eff_off = nir_bcsel(&b, c, off, zero);
      return emit_load_agx(&b, ptr, eff_off, 1);
   };

   nir_def *v0 = emit_zp_load(nir_iadd_imm(&b, x, 4));
   nir_push_if(&b, nir_ine(&b, v0, zero));
   {
      nir_loop *inner = nir_push_loop(&b);
      nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&inner->cf_node));
      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);
      nir_def *next = nir_iadd_imm(&b, &iv->def, 1);
      nir_push_if(&b, nir_uge(&b, next, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      add_latch_phi_src(iv, nir_cursor_current_block(b.cursor), next);
      nir_pop_loop(&b, inner);
   }
   nir_pop_if(&b, NULL);
   nir_def *v1 = emit_zp_load(x);
   nir_store_global(&b, nir_iadd(&b, v0, v1), out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before nested loop");
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, ForwardWalkCollapsesMatrixLiveOuts)
{
   /* 6x vec3 matrix loads in a divergent loop have 15 live-out scalars right
    * after the last bcsel (> div loop cap 8), collapsing to 3 live-outs across
    * 9 immediately following ffma instructions before frcp. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fwd walk matrix 6x3");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *fzero = nir_imm_float(&b, 0.0f);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, pre, zero);
   nir_builder_instr_insert(&b, &iv->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, fzero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 7))));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x130);
   nir_def *r[6][3];
   const uint32_t offs[6] = { 0xd0, 0xe0, 0x40, 0x50, 0x60, 0x70 };
   for (unsigned k = 0; k < 6; k++) {
      nir_def *off = nir_iadd_imm(&b, x, offs[k]);
      nir_def *v = emit_load_agx(&b, ptr, off, 3);
      nir_def *c = nir_ult(&b, off, lim);
      for (unsigned comp = 0; comp < 3; comp++)
         r[k][comp] = nir_bcsel(&b, c, nir_channel(&b, v, comp), zero);
   }

   nir_def *p0 = nir_fadd(&b, r[0][0], r[1][0]);
   nir_def *p1 = nir_fadd(&b, r[0][1], r[1][1]);
   nir_def *p2 = nir_fadd(&b, r[0][2], r[1][2]);
   nir_def *o0 = nir_ffma(&b, p2, r[4][0],
                          nir_ffma(&b, p1, r[3][0],
                                   nir_ffma(&b, p0, r[2][0], r[5][0])));
   nir_def *o1 = nir_ffma(&b, p2, r[4][1],
                          nir_ffma(&b, p1, r[3][1],
                                   nir_ffma(&b, p0, r[2][1], r[5][1])));
   nir_def *o2 = nir_ffma(&b, p2, r[4][2],
                          nir_ffma(&b, p1, r[3][2],
                                   nir_ffma(&b, p0, r[2][2], r[5][2])));
   nir_def *inv = nir_frcp(&b, nir_fadd(&b, o2, nir_imm_float(&b, 1.0f)));
   nir_def *sum = nir_ffma(&b, o0, inv, nir_fmul(&b, o1, inv));

   nir_def *next_acc = nir_fadd(&b, &acc_phi->def, sum);
   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, next_acc);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before fwd walk");
   EXPECT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after fwd walk");

   nir_if *guard = find_if_in_cf_list(&b.impl->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   EXPECT_EQ(extract_guard_sub_imm(guard), 0xe0u);

   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(fast.folded_loads, 6u);
   EXPECT_EQ(slow.ult, 6u);
   EXPECT_EQ(slow.bcsel_zero, 18u);

   /* frcp must NOT be cloned into the versioned diamond. */
   unsigned frcp_count = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frcp)
            frcp_count++;
      }
   }
   EXPECT_EQ(frcp_count, 1u);

   /* Idempotent on a second pass. */
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, SubBlockContiguousWindowInsideLoop)
{
   /* 6x vec3 matrix cluster followed by frcp + 10 live shading values + 2 later
    * loads in the same divergent loop block: whole-block versioning fails, so
    * the contiguous sub-block window [0..5] versions cleanly without hoisting. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sub-block contiguous window");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *fzero = nir_imm_float(&b, 0.0f);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, pre, zero);
   nir_builder_instr_insert(&b, &iv->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, fzero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 7))));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x130);
   nir_def *r[6][3];
   const uint32_t offs[6] = { 0xd0, 0xe0, 0x80, 0x90, 0xa0, 0xb0 };
   for (unsigned k = 0; k < 6; k++) {
      nir_def *off = nir_iadd_imm(&b, x, offs[k]);
      nir_def *v = emit_load_agx(&b, ptr, off, 3);
      nir_def *c = nir_ult(&b, off, lim);
      for (unsigned comp = 0; comp < 3; comp++)
         r[k][comp] = nir_bcsel(&b, c, nir_channel(&b, v, comp), zero);
   }
   nir_def *p0 = nir_fadd(&b, r[0][0], r[1][0]);
   nir_def *p1 = nir_fadd(&b, r[0][1], r[1][1]);
   nir_def *p2 = nir_fadd(&b, r[0][2], r[1][2]);
   nir_def *o0 = nir_ffma(&b, p2, r[4][0],
                          nir_ffma(&b, p1, r[3][0],
                                   nir_ffma(&b, p0, r[2][0], r[5][0])));
   nir_def *o1 = nir_ffma(&b, p2, r[4][1],
                          nir_ffma(&b, p1, r[3][1],
                                   nir_ffma(&b, p0, r[2][1], r[5][1])));
   nir_def *o2 = nir_ffma(&b, p2, r[4][2],
                          nir_ffma(&b, p1, r[3][2],
                                   nir_ffma(&b, p0, r[2][2], r[5][2])));

   nir_def *inv = nir_frcp(&b, nir_fadd(&b, o2, nir_imm_float(&b, 1.0f)));
   nir_def *mid[10];
   mid[0] = nir_fmul(&b, o0, inv);
   mid[1] = nir_fmul(&b, o1, inv);
   for (unsigned t = 2; t < 10; t++)
      mid[t] = nir_ffma(&b, mid[t - 1], nir_imm_float(&b, 0.9f), mid[t - 2]);

   /* Two later loads separated by frcp in the same block. */
   nir_def *off6 = nir_iadd_imm(&b, x, 0x100);
   nir_def *v6 = emit_load_agx(&b, ptr, off6, 2);
   nir_def *c6 = nir_ult(&b, off6, lim);
   nir_def *l6x = nir_bcsel(&b, c6, nir_channel(&b, v6, 0), zero);
   nir_def *l6y = nir_bcsel(&b, c6, nir_channel(&b, v6, 1), zero);
   nir_def *inv2 = nir_frcp(&b, nir_fadd(&b, l6x, mid[9]));

   nir_def *off7 = nir_iadd_imm(&b, x, 0x110);
   nir_def *v7 = emit_load_agx(&b, ptr, off7, 2);
   nir_def *c7 = nir_ult(&b, off7, lim);
   nir_def *l7x = nir_bcsel(&b, c7, nir_channel(&b, v7, 0), zero);
   nir_def *l7y = nir_bcsel(&b, c7, nir_channel(&b, v7, 1), zero);

   nir_def *fin = nir_frcp(&b, nir_fadd(&b, l6y, l7x));
   for (unsigned t = 0; t < 10; t++)
      fin = nir_ffma(&b, mid[t], inv2, fin);
   fin = nir_fadd(&b, fin, l7y);

   nir_def *next_acc = nir_fadd(&b, &acc_phi->def, fin);
   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, next_acc);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before sub-window");
   EXPECT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after sub-window");

   nir_if *guard = find_if_in_cf_list(&b.impl->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   EXPECT_EQ(extract_guard_sub_imm(guard), 0xe0u);

   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.folded_loads, 6u);
   EXPECT_EQ(slow.ult, 6u);
   EXPECT_EQ(slow.bcsel_zero, 18u);

   unsigned frcp_count = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frcp)
            frcp_count++;
      }
   }
   EXPECT_EQ(frcp_count, 3u);
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, TightStructGatherAcrossShadingAlu)
{
   /* 3 divergent struct loads (+0x00 vec4, +0x30 vec3, +0x50 vec2 with base=+8B)
    * separated by shading ALU (frsq) with 11 intermediates staying live past the
    * last load. Tight gather hoists Loads 1 & 2 to Load 0 into one small span
    * with 9 direct checked live-out fields, folding +0x30 and +0x58 byte offsets
    * without cloning frsq. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tight struct gather");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *tf = nir_u2f32(&b, tid);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *fzero = nir_imm_float(&b, 0.0f);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, pre, zero);
   nir_builder_instr_insert(&b, &iv->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, fzero);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 7))));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x60);

   nir_def *v0 = emit_load_agx(&b, ptr, x, 4);
   nir_def *c0 = nir_ult(&b, x, lim);
   nir_def *f0[4];
   for (unsigned i = 0; i < 4; i++)
      f0[i] = nir_bcsel(&b, c0, nir_channel(&b, v0, i), zero);

   /* Intervening shading ALU with 11 intermediates kept live past Load 2. */
   nir_def *sh[11];
   sh[0] = nir_fsub(&b, f0[0], tf);
   sh[1] = nir_fsub(&b, f0[1], nir_fmul_imm(&b, tf, 0.5f));
   sh[2] = nir_fsub(&b, f0[2], nir_fmul_imm(&b, tf, 0.25f));
   sh[3] = nir_ffma(&b, sh[2], sh[2],
                    nir_ffma(&b, sh[1], sh[1], nir_fmul(&b, sh[0], sh[0])));
   sh[4] = nir_frsq(&b, sh[3]);
   sh[5] = nir_fmul(&b, sh[0], sh[4]);
   sh[6] = nir_fmul(&b, sh[1], sh[4]);
   sh[7] = nir_fmul(&b, sh[2], sh[4]);
   sh[8] = nir_ffma(&b, sh[7], f0[3], nir_ffma(&b, sh[6], tf, sh[5]));

   nir_def *o1 = nir_iadd_imm(&b, x, 0x30);
   nir_def *v1 = emit_load_agx(&b, ptr, o1, 3);
   nir_def *c1 = nir_ult(&b, o1, lim);
   nir_def *f1[3];
   for (unsigned i = 0; i < 3; i++)
      f1[i] = nir_bcsel(&b, c1, nir_channel(&b, v1, i), zero);

   sh[9] = nir_fmul(&b, f1[1], nir_fsub(&b, sh[8], f1[0]));
   sh[10] = nir_ffma(&b, f1[2], sh[4], sh[9]);

   nir_def *o2 = nir_iadd_imm(&b, x, 0x50);
   nir_def *v2 = emit_load_agx(&b, ptr, o2, 2, 8);
   nir_def *c2 = nir_ult(&b, o2, lim);
   nir_def *f2_0 = nir_bcsel(&b, c2, nir_channel(&b, v2, 0), zero);
   nir_def *f2_1 = nir_bcsel(&b, c2, nir_channel(&b, v2, 1), zero);

   nir_def *inv_c = nir_frcp(&b, nir_fadd(&b, f2_0, f2_1));
   nir_def *s = inv_c;
   for (unsigned k = 0; k < 11; k++)
      s = nir_ffma(&b, sh[k], nir_fadd_imm(&b, inv_c, (float)k * 0.25f), s);

   nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
   nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   add_latch_phi_src(iv, latch, next_iv);
   add_latch_phi_src(acc_phi, latch, next_acc);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out_ptr, .write_mask = 1);

   nir_validate_shader(b.shader, "before tight gather");
   EXPECT_TRUE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after tight gather");

   nir_if *guard = find_if_in_cf_list(&b.impl->body, nir_op_ult);
   ASSERT_NE(guard, nullptr);
   EXPECT_EQ(extract_guard_sub_imm(guard), 0x50u);

   struct check_counts fast = {}, slow = {};
   count_in_cf_list(&guard->then_list, &fast);
   count_in_cf_list(&guard->else_list, &slow);
   EXPECT_EQ(fast.ult, 0u);
   EXPECT_EQ(fast.bcsel_zero, 0u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(fast.folded_loads, 2u); /* +0x30 and +0x50+8=+0x58 */
   EXPECT_EQ(slow.ult, 3u);
   EXPECT_EQ(slow.bcsel_zero, 9u);

   /* Verify +0x50 + base(+8) merged cleanly to +0x58 on the fast path. */
   bool saw_off_30 = false, saw_off_58 = false;
   nir_foreach_block_in_cf_node(blk, &guard->cf_node) {
      if (blk->cf_node.parent == &guard->cf_node &&
          blk == nir_if_first_then_block(guard)) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_agx)
               continue;
            int16_t boff = (int16_t)(nir_intrinsic_base(intr) >>
                                     AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            if (boff == 0x30)
               saw_off_30 = true;
            if (boff == 0x58)
               saw_off_58 = true;
         }
      }
   }
   EXPECT_TRUE(saw_off_30);
   EXPECT_TRUE(saw_off_58);

   /* frsq must NOT have been cloned into the gathered fast/slow diamond. */
   unsigned frsq_count = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frsq)
            frsq_count++;
      }
   }
   EXPECT_EQ(frsq_count, 1u);

   /* Idempotent on a second run. */
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true));
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, GatherRespectsMemoryEpochsAndAccessFlags)
{
   enum blocker_kind {
      BLOCKER_STORE,
      BLOCKER_BARRIER,
      BLOCKER_TEX,
      BLOCKER_WRITABLE_LOAD,
      BLOCKER_VOLATILE_LOAD,
      BLOCKER_NON_SPECULATABLE_LOAD,
      BLOCKER_SHADING_DEP_ADDR,
   };

   for (int bk = BLOCKER_STORE; bk <= BLOCKER_SHADING_DEP_ADDR; bk++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "gather safety");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *fzero = nir_imm_float(&b, 0.0f);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 7))));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x60);

      nir_def *v0 = emit_load_agx(&b, ptr, x, 4);
      nir_def *c0 = nir_ult(&b, x, lim);
      nir_def *f0[4];
      for (unsigned i = 0; i < 4; i++)
         f0[i] = nir_bcsel(&b, c0, nir_channel(&b, v0, i), zero);

      /* 11 live shading intermediates so ungathered full-block span fails. */
      nir_def *sh[11];
      sh[0] = nir_fsub(&b, f0[0], tf);
      sh[1] = nir_fsub(&b, f0[1], nir_fmul_imm(&b, tf, 0.5f));
      sh[2] = nir_fsub(&b, f0[2], nir_fmul_imm(&b, tf, 0.25f));
      sh[3] = nir_ffma(&b, sh[2], sh[2],
                       nir_ffma(&b, sh[1], sh[1], nir_fmul(&b, sh[0], sh[0])));
      sh[4] = nir_frsq(&b, sh[3]);
      for (unsigned k = 5; k < 11; k++)
         sh[k] = nir_ffma(&b, sh[k - 1], f0[k & 3], sh[k - 2]);

      if (bk == BLOCKER_STORE) {
         nir_store_global(&b, sh[4], out_ptr, .write_mask = 1);
      } else if (bk == BLOCKER_BARRIER) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
      } else if (bk == BLOCKER_TEX) {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_uint32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_vec2(&b, tid, tid));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         sh[10] = nir_fadd(&b, sh[10], nir_channel(&b, &tex->def, 0));
      }

      enum gl_access_qualifier acc1 =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_CAN_SPECULATE |
                                    ACCESS_ROBUST_PER_ELEMENT);
      if (bk == BLOCKER_WRITABLE_LOAD)
         acc1 = (enum gl_access_qualifier)(acc1 & ~ACCESS_NON_WRITEABLE);
      else if (bk == BLOCKER_VOLATILE_LOAD)
         acc1 = (enum gl_access_qualifier)(acc1 | ACCESS_VOLATILE);
      else if (bk == BLOCKER_NON_SPECULATABLE_LOAD)
         acc1 = (enum gl_access_qualifier)(acc1 & ~ACCESS_CAN_SPECULATE);

      nir_def *o1 =
         (bk == BLOCKER_SHADING_DEP_ADDR)
            ? nir_iadd_imm(&b, nir_f2u32(&b, sh[4]), 0x30)
            : nir_iadd_imm(&b, x, 0x30);
      nir_def *v1 = nir_load_agx(&b, 4, 32, ptr, o1, .access = acc1,
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R32_UINT,
                                 .sign_extend = 0);
      nir_def *c1 = nir_ult(&b, o1, lim);
      nir_def *f1_sum = zero;
      for (unsigned i = 0; i < 4; i++)
         f1_sum = nir_fadd(&b, f1_sum,
                           nir_bcsel(&b, c1, nir_channel(&b, v1, i), zero));

      nir_def *inv_c = nir_frcp(&b, f1_sum);
      nir_def *s = inv_c;
      for (unsigned k = 0; k < 11; k++)
         s = nir_ffma(&b, sh[k], inv_c, s);

      nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, next_acc);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def, out_ptr, .write_mask = 1);

      nir_validate_shader(b.shader, "before safety check");
      EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds(b.shader, true))
         << "unexpected gather with blocker_kind=" << bk;
      nir_validate_shader(b.shader, "after safety check");
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, AdversarialDivergentPartialOobAndOccupancyCliffs)
{
   /* Adversarial Test 1: Divergent partial-OOB buffer bounds (mixed per-load
    * size limits usub_sat(S, 15) and usub_sat(S, 11) with offsets +0x00, +0x20,
    * +0x40). Verify exact slow-path robustBufferAccess2 checks and clean
    * zero-spill end-to-end compilation across AGX3B (G17P), AGX3C (G17C), and
    * AGX2 (G16G). */
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } targets[3] = {
      { AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P },
      { AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C },
      { AGX_ISA_ENCODING_AGX2,  AGX_CHIP_G16G },
   };

   for (unsigned ti = 0; ti < 3; ti++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv partial oob");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *sz = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *fzero = nir_imm_float(&b, 0.0f);
      nir_def *lim15 = nir_usub_sat(&b, sz, nir_imm_int(&b, 15));

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 3))));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x60);
      nir_def *v0 = emit_load_agx(&b, ptr, x, 4);
      nir_def *c0 = nir_ult(&b, x, lim15);
      nir_def *f0[4];
      for (unsigned i = 0; i < 4; i++)
         f0[i] = nir_bcsel(&b, c0, nir_channel(&b, v0, i), zero);

      nir_def *sh[11];
      sh[0] = nir_fadd(&b, f0[0], tf);
      sh[1] = nir_fadd(&b, f0[1], nir_fmul_imm(&b, tf, 0.5f));
      sh[2] = nir_fadd(&b, f0[2], nir_fmul_imm(&b, tf, 0.25f));
      sh[3] = nir_ffma(&b, sh[2], sh[2],
                       nir_ffma(&b, sh[1], sh[1], nir_fmul(&b, sh[0], sh[0])));
      sh[4] = nir_frsq(&b, sh[3]);
      for (unsigned k = 5; k < 11; k++)
         sh[k] = nir_ffma(&b, sh[k - 1], f0[k & 3], sh[k - 2]);

      nir_def *o1 = nir_iadd_imm(&b, x, 0x20);
      nir_def *v1 = emit_load_agx(&b, ptr, o1, 4);
      nir_def *c1 = nir_ult(&b, o1, lim15);
      nir_def *f1[4];
      for (unsigned i = 0; i < 4; i++)
         f1[i] = nir_bcsel(&b, c1, nir_channel(&b, v1, i), zero);

      nir_def *o2 = nir_iadd_imm(&b, x, 0x40);
      nir_def *lim11 = nir_usub_sat(&b, sz, nir_imm_int(&b, 11));
      nir_def *v2 = emit_load_agx(&b, ptr, o2, 3);
      nir_def *c2 = nir_ult(&b, o2, lim11);
      nir_def *f2[3];
      for (unsigned i = 0; i < 3; i++)
         f2[i] = nir_bcsel(&b, c2, nir_channel(&b, v2, i), zero);

      nir_def *inv_c = nir_frcp(&b, nir_fadd(&b, f2[0], nir_fadd(&b, f2[1], f2[2])));
      nir_def *s = nir_fadd(&b, inv_c, nir_fadd(&b, nir_fadd(&b, f1[0], f1[1]),
                                                nir_fadd(&b, f1[2], f1[3])));
      for (unsigned k = 0; k < 11; k++)
         s = nir_ffma(&b, sh[k], inv_c, s);

      nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, next_acc);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1);

      if (ti == 0) {
         nir_shader *copy = nir_shader_clone(NULL, b.shader);
         EXPECT_TRUE(agx_nir_opt_coarse_dynamic_bounds(copy, true));
         nir_validate_shader(copy, "after partial oob gather");
         nir_if *guard = find_if_in_cf_list(&nir_shader_get_entrypoint(copy)->body,
                                            nir_op_ult);
         ASSERT_NE(guard, nullptr);
         /* max_need_minus_1 = max(0x00+15, 0x20+15, 0x40+11) = 0x4b; rep_k=15 -> delta=0x3c
          * or rep_k=0 -> delta=0x4b. Either way fast path checks exact worst-case bound. */
         uint32_t sub_imm = extract_guard_sub_imm(guard);
         EXPECT_TRUE(sub_imm == 0x4bu || sub_imm == 0x3cu);
         struct check_counts fast = {}, slow = {};
         count_in_cf_list(&guard->then_list, &fast);
         count_in_cf_list(&guard->else_list, &slow);
         EXPECT_EQ(fast.ult, 0u);
         EXPECT_EQ(fast.bcsel_zero, 0u);
         EXPECT_EQ(slow.ult, 3u);
         EXPECT_EQ(slow.bcsel_zero, 11u);
         ralloc_free(copy);
      }

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, targets[ti].chip);
      key.no_preamble = false;
      key.reserved_preamble = 32;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Adversarial Test 2: High-pressure occupancy-cliff shaders at g~128h,
    * g~160h, and g~184h on AGX3B (G17P/t6041), contrasted against the low-
    * pressure side of the cutoff (n_live=4). Over 192 pure ALU ops separate
    * the three struct loads so plain span versioning rejects the whole block
    * and only build_gathered_block_candidate() can fire. Each load is reduced
    * before the next load so gathering raises peak live pressure by +14h:
    * it must fire below the occupancy cliff (n_live=4) and back off cleanly at
    * every cliff (n_live=46, 62, 72) without spilling or dropping occupancy. */
   const unsigned cliff_pressures[] = { 4u, 46u, 62u, 72u };
   for (unsigned n_live : cliff_pressures) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adv occ cliff");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ptr2 = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *sz = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *live[80];
      for (unsigned i = 0; i < n_live; i++) {
         nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 8), i * 4);
         live[i] = nir_load_agx(
            &b, 1, 32, ptr2, off,
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = AGX_NIR_MEMORY_INDEX_BYTES,
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      }

      nir_def *lim15 = nir_usub_sat(&b, sz, nir_imm_int(&b, 15));
      nir_def *fzero = nir_imm_float(&b, 0.0f);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 3))));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x60);
      nir_def *v0 = emit_load_agx(&b, ptr, x, 4);
      nir_def *c0 = nir_ult(&b, x, lim15);
      nir_def *f0[4];
      for (unsigned i = 0; i < 4; i++)
         f0[i] = nir_bcsel(&b, c0, nir_channel(&b, v0, i), zero);

      nir_def *s0 = nir_fadd(&b, nir_fadd(&b, f0[0], f0[1]),
                             nir_fadd(&b, f0[2], f0[3]));
      for (unsigned k = 0; k < 140; k++) {
         s0 = nir_ffma(&b, s0, tf, nir_imm_float(&b, (k & 1) ? 0.5f : 0.25f));
      }

      nir_def *o1 = nir_iadd_imm(&b, x, 0x20);
      nir_def *v1 = emit_load_agx(&b, ptr, o1, 4);
      nir_def *c1 = nir_ult(&b, o1, lim15);
      nir_def *f1[4];
      for (unsigned i = 0; i < 4; i++)
         f1[i] = nir_bcsel(&b, c1, nir_channel(&b, v1, i), zero);
      nir_def *s1 = nir_fadd(&b, nir_fadd(&b, f1[0], f1[1]),
                             nir_fadd(&b, f1[2], f1[3]));
      for (unsigned k = 0; k < 80; k++) {
         s1 = nir_ffma(&b, s1, s0, nir_imm_float(&b, (k & 1) ? 0.75f : 0.125f));
      }

      nir_def *o2 = nir_iadd_imm(&b, x, 0x40);
      nir_def *lim11 = nir_usub_sat(&b, sz, nir_imm_int(&b, 11));
      nir_def *v2 = emit_load_agx(&b, ptr, o2, 3);
      nir_def *c2 = nir_ult(&b, o2, lim11);
      nir_def *f2[3];
      for (unsigned i = 0; i < 3; i++)
         f2[i] = nir_bcsel(&b, c2, nir_channel(&b, v2, i), zero);

      nir_def *s = nir_ffma(&b, s1,
                            nir_frcp(&b, nir_fadd(&b, f2[0], nir_fadd(&b, f2[1], f2[2]))),
                            s0);
      nir_def *mix = s;
      for (unsigned i = 0; i < n_live; i++) {
         s = nir_ffma(&b, live[i], mix, s);
         mix = nir_fadd_imm(&b, mix, 0.125f);
      }

      nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, next_acc);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1);

      /* Low pressure gathers cleanly; peak-increasing cliffs back off. */
      nir_shader *copy = nir_shader_clone(NULL, b.shader);
      bool changed = agx_nir_opt_coarse_dynamic_bounds_ex(copy, true, 192u);
      if (n_live == 4u) {
         EXPECT_TRUE(changed) << "low-pressure gather should fire";
      } else {
         EXPECT_FALSE(changed)
            << "peak gather should back off at n_live=" << n_live;
      }
      ralloc_free(copy);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
      key.no_preamble = false;
      key.reserved_preamble = 32;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_LE(part.info.nr_gprs, 184u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, UniformIndexGatherRespectsConvergentOccupancyPressure)
{
   /* Uniform-index loop (x = i * 0x60) with 3 vec4 struct loads (+0, +0x20,
    * +0x40), each reduced before the next across > 384 shading ALU instructions
    * so whole-block versioning fails. Because AGX stores unpromoted convergent
    * main defs in the general GPR file, the occupancy guard must charge them
    * full halves: gather succeeds at low pressure (<= 104h) and backs off when
    * ~90h of convergent values are already live across the loop. */
   for (unsigned live_cnt : { 4u, 44u }) {
      SCOPED_TRACE(live_cnt);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "uniform gather pressure");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *uni_ptr = nir_load_preamble(&b, 1, 64, .base = 12);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *fzero = nir_imm_float(&b, 0.0f);

      /* Live convergent values computed in main (not preamble), carried across
       * the entire loop so they occupy live_cnt * 2 half-registers in GPRs. */
      nir_def *live[48];
      for (unsigned k = 0; k < live_cnt; k++) {
         nir_def *off = nir_iadd_imm(&b, cnt, k * 4u);
         live[k] = nir_load_global(&b, 1, 32,
                                   nir_iadd(&b, uni_ptr, nir_u2u64(&b, off)));
      }

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_push_if(&b, nir_uge(&b, &iv->def, cnt));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *x = nir_imul_imm(&b, &iv->def, 0x60);
      nir_def *acc = &acc_phi->def;
      const uint32_t offs[3] = { 0x0, 0x20, 0x40 };
      for (unsigned k = 0; k < 3; k++) {
         nir_def *off = k ? nir_iadd_imm(&b, x, offs[k]) : x;
         nir_def *v = emit_load_agx(&b, ptr, off, 4);
         nir_def *c = nir_ult(&b, off, lim);
         nir_def *s = nir_imm_float(&b, 0.0f);
         for (unsigned comp = 0; comp < 4; comp++) {
            nir_def *sel = nir_bcsel(&b, c, nir_channel(&b, v, comp), zero);
            s = nir_fadd(&b, s, sel);
         }
         /* > 200 pure shading ALU per field (> 400 between check 0 and check 2,
          * exceeding COARSE_DYN_UNIFORM_LOOP_MAX_INS = 384 so whole-block
          * versioning fails and build_gathered_block_candidate() is tested). */
         for (unsigned j = 0; j < 205; j++) {
            nir_def *lv = live[(k * 17 + j) % live_cnt];
            s = nir_ffma(&b, s, lv, nir_imm_float(&b, (j & 1) ? 0.5f : 0.25f));
         }
         acc = nir_fadd(&b, acc, s);
      }

      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, acc);
      nir_pop_loop(&b, loop);

      nir_def *fin = &acc_phi->def;
      for (unsigned k = 0; k < live_cnt; k++)
         fin = nir_fadd(&b, fin, live[k]);
      nir_store_global(&b, fin, out_ptr, .write_mask = 1);

      nir_divergence_analysis(b.shader);
      bool changed =
         agx_nir_opt_coarse_dynamic_bounds_ex(b.shader, true, 192u);
      nir_validate_shader(b.shader, "after uniform gather pressure");
      if (live_cnt == 4u) {
         EXPECT_TRUE(changed)
            << "low-pressure uniform-index struct loop should gather";
      } else {
         EXPECT_FALSE(changed)
            << "high convergent pressure must reject uniform-index gather";
      }
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, GatherMultiComponentBoundsLtAndRejectIncomplete)
{
   /* Multi-component read-only loads with per-component bounds_lt_agx must
    * gather cleanly for 2-, 3-, and 4-component loads across intervening pure
    * shading math (pending vector deferral), while an incomplete vector with an
    * unchecked escaping component must be rejected without leaking raw loads. */
   for (unsigned comps : { 2u, 3u, 4u }) {
      for (int incomplete : { 0, 1 }) {
         SCOPED_TRACE(comps * 10u + incomplete);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "gather vec bounds_lt");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *tf = nir_u2f32(&b, tid);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *fzero = nir_imm_float(&b, 0.0f);

         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);

         nir_phi_instr *iv = nir_phi_instr_create(b.shader);
         nir_def_init(&iv->instr, &iv->def, 1, 32);
         nir_phi_instr_add_src(iv, pre, zero);
         nir_builder_instr_insert(&b, &iv->instr);

         nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
         nir_phi_instr_add_src(acc_phi, pre, fzero);
         nir_builder_instr_insert(&b, &acc_phi->instr);

         nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 3))));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x100);
         nir_def *s = tf;
         const unsigned nloads = (comps == 2u) ? 4u : 3u;
         for (unsigned l = 0; l < nloads; l++) {
            nir_def *o = l ? nir_iadd_imm(&b, x, l * 16u) : x;
            nir_def *v = emit_load_agx(&b, ptr, o, comps);
            unsigned checked_lanes =
               (incomplete && l > 0) ? (comps - 1u) : comps;
            for (unsigned c = 0; c < checked_lanes; c++) {
               nir_def *chk = nir_bounds_lt_agx(&b, nir_channel(&b, v, c), o, lim);
               s = nir_fadd(&b, s, chk);
            }
            if (incomplete && l > 0) {
               /* Unchecked use of the remaining component outside run checks. */
               s = nir_fadd(&b, s, nir_channel(&b, v, comps - 1u));
            }
            /* Exceed COARSE_DYN_DIV_LOOP_MAX_INS (192) between adjacent loads
             * so only build_gathered_block_candidate() can version the cluster. */
            for (unsigned k = 0; k < 200; k++) {
               s = nir_ffma(&b, s, tf, nir_imm_float(&b, (k & 1) ? 0.5f : 0.25f));
            }
            s = nir_frcp(&b, s);
         }

         nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
         nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
         nir_block *latch = nir_cursor_current_block(b.cursor);
         add_latch_phi_src(iv, latch, next_iv);
         add_latch_phi_src(acc_phi, latch, next_acc);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, &acc_phi->def,
                          nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                          .write_mask = 1);

         nir_opt_copy_prop(b.shader);
         nir_opt_dce(b.shader);
         nir_divergence_analysis(b.shader);
         bool changed =
            agx_nir_opt_coarse_dynamic_bounds_ex(b.shader, true, 192u);
         nir_validate_shader(b.shader, "after gather vec bounds_lt");
         if (!incomplete) {
            EXPECT_TRUE(changed)
               << "complete " << comps << "-comp bounds_lt_agx should gather";
            nir_if *guard = find_if_in_cf_list(&loop->body, nir_op_ult);
            ASSERT_NE(guard, nullptr);
            struct check_counts fast = {}, slow = {};
            count_in_cf_list(&guard->then_list, &fast);
            count_in_cf_list(&guard->else_list, &slow);
            EXPECT_EQ(fast.bounds_lt_agx, 0u);
            EXPECT_EQ(slow.bounds_lt_agx, nloads * comps);
         } else {
            EXPECT_FALSE(changed)
               << "incomplete " << comps << "-comp vector must not gather";
         }
         ralloc_free(b.shader);
      }
   }
}

TEST_F(CoarseDynamicBounds, WindowAndForwardWalkRespectOccupancyPressure)
{
   /* Sub-block contiguous windows and forward-walk reduction collapse (both
    * uniform and divergent, including <= 4 live-outs) must fire below the 104h
    * occupancy cliff and back off cleanly at high register pressure (nlive=68,
    * near the 192h limit) so they neither drop tiers nor spill / fail
    * has_scratch = false compilation. */
   for (unsigned mode = 0; mode < 2; mode++) {
      /* mode 0: sub-block window (trailing check separated by > 192 ops)
       * mode 1: forward-walk reduction collapse (6 vec2 -> 1 live-out) */
      for (unsigned nlive : { 4u, 68u }) {
         SCOPED_TRACE(mode * 100u + nlive);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "win/walk pressure");
         b.shader->info.internal = false;
         b.shader->info.io_lowered = true;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *ptr2 = nir_load_preamble(&b, 1, 64, .base = 20);
         nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *tf = nir_u2f32(&b, tid);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *fzero = nir_imm_float(&b, 0.0f);

         nir_def *live[72];
         for (unsigned i = 0; i < nlive; i++) {
            nir_def *lo = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 9), i * 4u);
            live[i] = emit_load_agx(&b, ptr2, lo, 1);
         }

         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);

         nir_phi_instr *iv = nir_phi_instr_create(b.shader);
         nir_def_init(&iv->instr, &iv->def, 1, 32);
         nir_phi_instr_add_src(iv, pre, zero);
         nir_builder_instr_insert(&b, &iv->instr);

         nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
         nir_phi_instr_add_src(acc_phi, pre, fzero);
         nir_builder_instr_insert(&b, &acc_phi->instr);

         nir_push_if(&b, nir_uge(&b, &iv->def, nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 3))));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x100);
         nir_def *s = tf;
         if (mode == 0) {
            /* 3 compact vec4 loads + long shading gap + 4th load -> triggers
             * sub-block window on checks 0..2. */
            for (unsigned l = 0; l < 3; l++) {
               nir_def *o = l ? nir_iadd_imm(&b, x, l * 16u) : x;
               nir_def *v = emit_load_agx(&b, ptr, o, 4);
               nir_def *c = nir_ult(&b, o, lim);
               for (unsigned k = 0; k < 4; k++)
                  s = nir_fadd(&b, s, nir_bcsel(&b, c, nir_channel(&b, v, k), zero));
            }
            for (unsigned k = 0; k < 210; k++)
               s = nir_ffma(&b, s, tf, nir_imm_float(&b, (k & 1) ? 0.5f : 0.25f));
            nir_def *o3 = nir_iadd_imm(&b, x, 0x30);
            nir_def *v3 = emit_load_agx(&b, ptr, o3, 4);
            nir_def *c3 = nir_ult(&b, o3, lim);
            for (unsigned k = 0; k < 4; k++)
               s = nir_fadd(&b, s, nir_bcsel(&b, c3, nir_channel(&b, v3, k), zero));
         } else {
            /* 5 vec2 loads all checked before any reduction -> 10 raw live-outs
             * (> 8 cap), forward-walk collapses to 1 live-out (`<= 4`). */
            nir_def *vals[10];
            for (unsigned l = 0; l < 5; l++) {
               nir_def *o = l ? nir_iadd_imm(&b, x, l * 16u) : x;
               nir_def *v = emit_load_agx(&b, ptr, o, 2);
               nir_def *c = nir_ult(&b, o, lim);
               vals[l * 2] = nir_bcsel(&b, c, nir_channel(&b, v, 0), zero);
               vals[l * 2 + 1] = nir_bcsel(&b, c, nir_channel(&b, v, 1), zero);
            }
            for (unsigned i = 0; i < 10; i++)
               s = nir_fadd(&b, s, vals[i]);
         }

         nir_def *mix = s;
         for (unsigned i = 0; i < nlive; i++) {
            s = nir_ffma(&b, live[i], mix, s);
            mix = nir_fadd_imm(&b, mix, 0.125f);
         }

         nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
         nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
         nir_block *latch = nir_cursor_current_block(b.cursor);
         add_latch_phi_src(iv, latch, next_iv);
         add_latch_phi_src(acc_phi, latch, next_acc);
         nir_pop_loop(&b, loop);

         nir_store_global(&b, &acc_phi->def,
                          nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                          .write_mask = 1);

         nir_shader *copy = nir_shader_clone(NULL, b.shader);
         nir_divergence_analysis(copy);
         bool changed =
            agx_nir_opt_coarse_dynamic_bounds_ex(copy, true, 192u);
         nir_validate_shader(copy, "after win/walk pressure");
         if (nlive == 4u) {
            EXPECT_TRUE(changed) << "low pressure mode " << mode << " should fire";
         } else {
            EXPECT_FALSE(changed)
               << "high pressure mode " << mode << " must back off";
         }
         ralloc_free(copy);

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
         key.reserved_preamble = 32;
         key.has_scratch = false;
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_EQ(part.info.stats.spills, 0u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST_F(CoarseDynamicBounds, LargeBlockSubWindowFastBail)
{
   /* A loop block with <= 32 checks and > COARSE_DYN_GATHER_MAX_BLK_INS
    * instructions must skip the O(bn^2) sub-block window search cleanly. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "large block subwindow bail");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *tf = nir_u2f32(&b, tid);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, pre, zero);
   nir_builder_instr_insert(&b, &iv->instr);

   nir_push_if(&b, nir_uge_imm(&b, &iv->def, 9));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x400);
   nir_def *s = tf;
   for (unsigned k = 0; k < 4200; k++)
      s = nir_ffma(&b, s, tf, tf);

   nir_def *kept[128];
   unsigned n = 0;
   for (unsigned l = 0; l < 32; l++) {
      nir_def *o = l ? nir_iadd_imm(&b, x, l * 16u) : x;
      nir_def *v = emit_load_agx(&b, ptr, o, 4);
      nir_def *c = nir_ult(&b, o, lim);
      for (unsigned i = 0; i < 4; i++)
         kept[n++] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
      s = nir_ffma(&b, s, tf, tf);
   }
   for (unsigned k = 0; k < 60; k++)
      s = nir_ffma(&b, s, tf, tf);
   s = nir_frcp(&b, s);
   for (unsigned i = 0; i < n; i++)
      s = nir_ffma(&b, s, kept[i], tf);

   nir_store_global(&b, s, out_ptr, .write_mask = 1);
   add_latch_phi_src(iv, nir_cursor_current_block(b.cursor),
                     nir_iadd_imm(&b, &iv->def, 1));
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(agx_nir_opt_coarse_dynamic_bounds_ex(b.shader, true, 192u));
   nir_validate_shader(b.shader, "after large block subwindow bail");
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, GatherRejectsNirOrderDropInPeakBlockAllowsNonPeakBlock)
{
   /* Verify the gather occupancy gate against three targeted shapes:
    *   mode 0: peak block above 104h where gathering shortens raw vector load
    *           lifetimes in NIR order (`post_blk <= blk_peak_before`,
    *           `post_blk + 8 > shader_peak`) -> MUST back off so join phis
    *           cannot push a scheduler-packed peak block down an occupancy tier.
    *   mode 1: peak block above 104h where gathering drops NIR-order peak by
    *           >= 14h (`post_blk + 8 <= shader_peak` with
    *           `blk_peak_before == shader_peak`) -> MUST back off because
    *           `shader_peak` is this block's own pre-gather peak.
    *   mode 2: strictly non-peak loop block (`blk_peak_before < shader_peak`
    *           and `post_blk + 8 <= shader_peak`) in a high-pressure shader
    *           -> MUST still gather and version cleanly. */
   for (unsigned mode = 0; mode < 3; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "gather peak vs non-peak");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ptr2 = nir_load_preamble(&b, 1, 64, .base = 20);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *cnt = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *fzero = nir_imm_float(&b, 0.0f);

      const unsigned nlive = (mode == 2) ? 34u : 38u;
      nir_def *live[40];
      for (unsigned i = 0; i < nlive; i++) {
         nir_def *lo = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 9), i * 4u);
         live[i] = emit_load_agx(&b, ptr2, lo, 1);
      }

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, fzero);
      nir_builder_instr_insert(&b, &acc_phi->instr);

      nir_push_if(&b, nir_uge(&b, &iv->def,
                              nir_iadd(&b, cnt, nir_iand_imm(&b, tid, 3))));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *x = nir_imul_imm(&b, nir_iadd(&b, &iv->def, tid), 0x100);
      const unsigned ndelayed = (mode == 1) ? 4u : 3u;
      const unsigned dcomps = (mode == 1) ? 4u : 3u;
      nir_def *d_off[4], *d_vec[4];
      for (unsigned d = 0; d < ndelayed; d++) {
         d_off[d] = nir_iadd_imm(&b, x, (d + 1u) * 16u);
         d_vec[d] = emit_load_agx(&b, ptr, d_off[d], dcomps);
      }

      /* Anchor check c0 (vec4, 4 bcsels -> 5 saved ops). */
      nir_def *v0 = emit_load_agx(&b, ptr, x, 4);
      nir_def *c0 = nir_ult(&b, x, lim);
      nir_def *a0[4];
      for (unsigned k = 0; k < 4; k++)
         a0[k] = nir_bcsel(&b, c0, nir_channel(&b, v0, k), zero);

      /* Long shading gap (> 192 ops so direct span cannot fire) with a local
       * live spike of `nspike` scalars so raw delayed vector loads push the
       * pre-gather NIR peak above the post-gather peak. */
      const unsigned nspike = (mode == 1) ? 10u : ((mode == 0) ? 7u : 2u);
      nir_def *sp[12];
      nir_def *s = tf;
      for (unsigned k = 0; k < nspike; k++) {
         sp[k] = nir_ffma(&b, s, tf, nir_imm_float(&b, 0.25f + 0.0625f * k));
         s = sp[k];
      }
      for (unsigned k = 0; k < 210; k++)
         s = nir_ffma(&b, s, tf, nir_imm_float(&b, (k & 1) ? 0.5f : 0.25f));
      s = nir_frcp(&b, s);
      for (unsigned k = 0; k < nspike; k++)
         s = nir_fadd(&b, s, sp[k]);

      /* Delayed single-component checks on d_vec[0..ndelayed-1] (2 saved ops
       * each -> total 11..13 >= COARSE_DYN_GATHER_MIN_SAV). */
      nir_def *dsel[4];
      for (unsigned d = 0; d < ndelayed; d++) {
         nir_def *cd = nir_ult(&b, d_off[d], lim);
         dsel[d] = nir_bcsel(&b, cd, nir_channel(&b, d_vec[d], 0), zero);
      }

      for (unsigned k = 0; k < 4; k++)
         s = nir_fadd(&b, s, a0[k]);
      for (unsigned d = 0; d < ndelayed; d++)
         s = nir_fadd(&b, s, dsel[d]);

      nir_def *mix = s;
      for (unsigned i = 0; i < nlive; i++) {
         s = nir_ffma(&b, live[i], mix, s);
         mix = nir_fadd_imm(&b, mix, 0.125f);
      }

      nir_def *next_acc = nir_fadd(&b, &acc_phi->def, s);
      nir_def *next_iv = nir_iadd_imm(&b, &iv->def, 1);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      add_latch_phi_src(iv, latch, next_iv);
      add_latch_phi_src(acc_phi, latch, next_acc);
      nir_pop_loop(&b, loop);

      nir_def *res = &acc_phi->def;
      if (mode == 2) {
         /* Separate much higher-pressure block (`shader_peak` ~ 160h) so the
          * loop block above is strictly non-peak with >= 8h headroom. */
         nir_push_if(&b, nir_ine_imm(&b, tid, 0xffffffffu));
         nir_def *hi_live[76];
         for (unsigned i = 0; i < 76; i++) {
            nir_def *lo = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 10), i * 4u);
            hi_live[i] = emit_load_agx(&b, ptr2, lo, 1);
         }
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_def *hi = res;
         for (unsigned i = 0; i < 76; i++)
            hi = nir_ffma(&b, hi_live[i], hi, res);
         nir_store_global(&b, hi,
                          nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                          .write_mask = 1);
         nir_pop_if(&b, NULL);
      } else {
         nir_store_global(&b, res,
                          nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                          .write_mask = 1);
      }

      nir_shader *copy = nir_shader_clone(NULL, b.shader);
      nir_divergence_analysis(copy);
      bool changed = agx_nir_opt_coarse_dynamic_bounds_ex(copy, true, 192u);
      nir_validate_shader(copy, "after gather peak vs non-peak");
      if (mode == 2) {
         EXPECT_TRUE(changed) << "non-peak loop block with headroom must gather";
      } else {
         EXPECT_FALSE(changed)
            << "peak block mode " << mode
            << " must not gather on NIR-order peak drop";
      }
      ralloc_free(copy);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
      key.reserved_preamble = 32;
      key.has_scratch = false;
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, LargeMultiGroupSubWindowAndWalkBoundedTime)
{
   /* Loop blocks below the 4096-instruction cap with 4 groups x 32 checks and
    * 1500 padding ops must run in bounded time in both high-pressure (mode 0,
    * all 128 checks kept live -> bails cleanly) and low-pressure (mode 1,
    * 10-slot sliding ring -> versions cleanly across bounded probes). */
   for (unsigned mode = 0; mode < 2; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "multi group bounded");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);

      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, pre, zero);
      nir_builder_instr_insert(&b, &iv->instr);

      nir_push_if(&b, nir_uge_imm(&b, &iv->def, 9));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *xs[4];
      for (unsigned g = 0; g < 4; g++)
         xs[g] = nir_imul_imm(
            &b, nir_iadd(&b, &iv->def, nir_iadd_imm(&b, tid, g * 7u + 1u)),
            0x400);

      nir_def *s = tf;
      for (unsigned k = 0; k < 1500; k++)
         s = nir_ffma(&b, s, tf, tf);

      if (mode == 0) {
         nir_def *kept[512];
         unsigned n = 0;
         for (unsigned g = 0; g < 4; g++) {
            for (unsigned l = 0; l < 32; l++) {
               nir_def *o = nir_iadd_imm(&b, xs[g], l * 16u + 4u);
               nir_def *v = emit_load_agx(&b, ptr, o, 4);
               nir_def *c = nir_ult(&b, o, lim);
               for (unsigned i = 0; i < 4; i++)
                  kept[n++] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
            }
         }
         for (unsigned k = 0; k < 20; k++)
            s = nir_fadd(&b, s, nir_imm_float(&b, 1.0f + k));
         for (unsigned i = 0; i < n; i++)
            s = nir_ffma(&b, s, kept[i], tf);
      } else {
         nir_def *ring[10];
         for (unsigned i = 0; i < 10; i++)
            ring[i] = tf;
         unsigned rp = 0;
         for (unsigned g = 0; g < 4; g++) {
            for (unsigned l = 0; l < 32; l++) {
               nir_def *o = nir_iadd_imm(&b, xs[g], l * 16u + 4u);
               nir_def *v = emit_load_agx(&b, ptr, o, 4);
               nir_def *c = nir_ult(&b, o, lim);
               nir_def *f[4];
               for (unsigned i = 0; i < 4; i++)
                  f[i] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
               for (unsigned i = 0; i < 4; i++) {
                  s = nir_ffma(&b, s, ring[rp], tf);
                  ring[rp] = f[i];
                  rp = (rp + 1u) % 10u;
               }
               s = nir_ffma(&b, s, tf, nir_imm_float(&b, 0.25f));
            }
         }
         for (unsigned k = 0; k < 50; k++)
            s = nir_ffma(&b, s, tf, nir_imm_float(&b, 0.5f));
         for (unsigned i = 0; i < 10; i++)
            s = nir_ffma(&b, s, ring[i], tf);
      }

      nir_store_global(&b, s, out_ptr, .write_mask = 1);
      add_latch_phi_src(iv, nir_cursor_current_block(b.cursor),
                        nir_iadd_imm(&b, &iv->def, 1));
      nir_pop_loop(&b, loop);

      nir_divergence_analysis(b.shader);
      bool changed = agx_nir_opt_coarse_dynamic_bounds_ex(b.shader, true, 192u);
      nir_validate_shader(b.shader, "after multi group bounded");
      if (mode == 0)
         EXPECT_FALSE(changed);
      else
         EXPECT_TRUE(changed);
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, FoldVecBoundsLtPreambleOnlyAndRejectsDivergentLimit)
{
   /* Positive: 2-, 3-, and 4-component robust-per-element load_agx with a
    * uniform aligned general @load_preamble limit folds to N*bounds_lt_agx,
    * removes ult, is idempotent, and compiles cleanly across AGX2/AGX3B/AGX3C. */
   for (unsigned comps = 2; comps <= 4; comps++) {
      SCOPED_TRACE(comps);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fold vec bounds lt");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 4), 0x20);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *v = emit_load_agx(&b, ptr, off, comps);
      nir_def *c = nir_ult(&b, off, lim);
      nir_def *acc = zero;
      nir_def *sel[4];
      for (unsigned i = 0; i < comps; i++)
         sel[i] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
      for (unsigned i = 0; i < comps; i++)
         acc = nir_fadd(&b, acc, sel[i]);

      nir_store_global(&b, acc,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1);

      nir_shader *copy = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_fold_vec_bounds_lt(copy));
      nir_validate_shader(copy, "after fold vec bounds lt");
      EXPECT_FALSE(agx_nir_fold_vec_bounds_lt(copy)) << "pass must be idempotent";

      struct check_counts cnts = {};
      count_in_cf_list(&nir_shader_get_entrypoint(copy)->body, &cnts);
      EXPECT_EQ(cnts.bounds_lt_agx, comps);
      EXPECT_EQ(cnts.ult, 0u);
      EXPECT_EQ(cnts.bcsel_zero, 0u);
      ralloc_free(copy);

      const enum agx_chip chips[3] = { AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G16G };
      for (enum agx_chip chip : chips) {
         nir_shader *sc = nir_shader_clone(NULL, b.shader);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = false;
         key.reserved_preamble = 16;
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(sc, &key, &part));
         EXPECT_EQ(part.info.stats.spills, 0u);
         EXPECT_EQ(part.info.scratch_size, 0u);
         free(part.binary);
         ralloc_free(sc);
      }
      ralloc_free(b.shader);
   }

   /* Adversarial Test 3 & negative guards:
    *   0: divergent limit (loaded per-lane) -> MUST NOT fold
    *   1: non-preamble uniform limit (usub_sat in main) -> MUST NOT fold
    *   2: preamble slot >= 512 -> MUST NOT fold
    *   3: non-zero fallback bcsel -> MUST NOT fold
    *   4: extra non-bcsel use of ult -> MUST NOT fold
    *   5: cross-block bcsel use -> MUST NOT fold
    *   6: load missing ACCESS_ROBUST_PER_ELEMENT -> MUST NOT fold
    *   7: scalar load (single bcsel) -> MUST NOT fold
    *   8: intervening non-trivial ALU extending dead `off` -> MUST NOT fold
    *   9: two different vector loads sharing one ult -> MUST NOT fold
    *  10: `off` used in an earlier dominating block + intervening ALU -> MUST NOT fold */
   for (unsigned mode = 0; mode < 11; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fold vec neg");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim_pre = nir_load_preamble(&b, 1, 32, .base = (mode == 2) ? 512 : 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 4), 0x20);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *lim = lim_pre;
      if (mode == 0) {
         /* Divergent limit loaded from buffer per lane. */
         lim = emit_load_agx(&b, ptr, nir_ishl_imm(&b, tid, 2), 1);
      } else if (mode == 1) {
         lim = nir_usub_sat(&b, lim_pre, nir_imm_int(&b, 15));
      }

      nir_def *v;
      if (mode == 6) {
         v = nir_load_agx(
            &b, 4, 32, ptr, off,
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .base = AGX_NIR_MEMORY_INDEX_BYTES,
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      } else if (mode == 7) {
         v = emit_load_agx(&b, ptr, off, 1);
      } else {
         v = emit_load_agx(&b, ptr, off, 4);
      }
      nir_def *v_other = (mode == 9) ? emit_load_agx(&b, ptr, nir_iadd_imm(&b, off, 16), 4) : v;

      /* For mode 8/10, use a dedicated offset only consumed by ult inside this
       * block so extending its live range across intervening ALU would widen
       * register pressure; mode 10 also uses chk_off in an earlier block so a
       * naive `ui->block != blk` check would misclassify it as still live. */
      nir_def *chk_off =
         (mode == 8 || mode == 10)
            ? nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 4), 0x40)
            : off;
      nir_def *pre_use = zero;
      if (mode == 10) {
         pre_use = nir_iadd_imm(&b, chk_off, 1);
         nir_push_if(&b, nir_ine_imm(&b, tid, 0));
      }
      nir_def *c = nir_ult(&b, chk_off, lim);

      nir_def *acc = zero;
      if (mode == 5) {
         nir_def *s0 = nir_bcsel(&b, c, nir_channel(&b, v, 0), zero);
         nir_push_if(&b, nir_ine_imm(&b, tid, 0));
         nir_def *s1 = nir_bcsel(&b, c, nir_channel(&b, v, 1), zero);
         nir_store_global(&b, nir_fadd(&b, s0, s1), out_ptr, .write_mask = 1);
         nir_pop_if(&b, NULL);
         acc = s0;
      } else if (mode == 7) {
         acc = nir_bcsel(&b, c, v, zero);
      } else {
         nir_def *fallback = (mode == 3) ? nir_imm_int(&b, 1) : zero;
         nir_def *s0 = nir_bcsel(&b, c, nir_channel(&b, v, 0), fallback);
         nir_def *extra = (mode == 8 || mode == 10)
                             ? nir_frsq(&b, nir_u2f32(&b, tid))
                             : zero;
         nir_def *s1 = nir_bcsel(&b, c, nir_channel(&b, v_other, 1), zero);
         acc = nir_fadd(&b, nir_fadd(&b, s0, s1), extra);
         if (mode == 4)
            acc = nir_iadd(&b, acc, nir_b2i32(&b, c));
         if (mode == 10) {
            nir_store_global(&b, nir_iadd(&b, acc, pre_use), out_ptr,
                             .write_mask = 1);
            nir_pop_if(&b, NULL);
            acc = pre_use;
         }
      }

      nir_store_global(&b, acc,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1);

      EXPECT_FALSE(agx_nir_fold_vec_bounds_lt(b.shader))
         << "negative mode " << mode << " must not fold";
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, FoldVecBoundsLtSharesMultiLoadAndSkipsSingleOrSeparatedCliff)
{
   /* Case A (intended win, cs-c12ef32e b21 flat-divergent 4x vec2 pattern):
    * 4 compact robust-per-element vec2 loads with dedicated byte offsets
    * X+0x40, X+0x50, X+0x60, X+0x70 fold into bounds_lt_agx and then share
    * one usub_sat remainder in agx_nir_share_bounds() (-2 iadd ops). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "c12ef32e b21 share");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *idx = nir_iand_imm(&b, tid, 0xfff);
      nir_def *elem_base = nir_imul_imm(&b, idx, 0x13);
      nir_def *byte_base = nir_imul_imm(&b, idx, 0x130);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *acc0 = zero;
      nir_def *acc1 = zero;
      for (unsigned k = 0; k < 4; k++) {
         nir_def *eidx = nir_iand_imm(&b, nir_iadd_imm(&b, elem_base, 4 + k), 0xfffffff);
         nir_def *v = nir_load_agx(
            &b, 2, 32, ptr, eidx,
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE |
                                                 ACCESS_ROBUST_PER_ELEMENT),
            .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
         nir_def *boff = nir_iadd_imm(&b, byte_base, 0x40 + k * 0x10);
         nir_def *c = nir_ult(&b, boff, lim);
         nir_def *x = nir_bcsel(&b, c, nir_channel(&b, v, 0), zero);
         nir_def *y = nir_bcsel(&b, c, nir_channel(&b, v, 1), zero);
         acc0 = nir_fadd(&b, acc0, x);
         acc1 = nir_fadd(&b, acc1, y);
      }

      nir_store_global(&b, nir_fadd(&b, acc0, acc1),
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                       .write_mask = 1);

      EXPECT_TRUE(agx_nir_fold_vec_bounds_lt(b.shader));
      EXPECT_TRUE(agx_nir_share_bounds_ex(b.shader, false, true, 192u));
      nir_validate_shader(b.shader, "after c12ef32e b21 share");

      unsigned usubs = 0, bagx = 0, blt = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(ins, blk) {
            if (ins->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(ins)->op;
            usubs += (op == nir_op_usub_sat);
            bagx += (op == nir_op_bounds_agx);
            blt += (op == nir_op_bounds_lt_agx);
         }
      }
      EXPECT_EQ(usubs, 1u);
      EXPECT_EQ(bagx, 8u);
      EXPECT_EQ(blt, 0u);
      ralloc_free(b.shader);
   }

   /* Case B (contrasting workload 1): single aligned vec4 load at X+0x40.
    * agx_nir_fold_vec_bounds_lt() folds it, and agx_nir_share_bounds_ex(..., true) must
    * NOT emit a redundant usub_sat (+1 ALU op regression). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "single vec4 no extra usub");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_ishl_imm(&b, tid, 8);
      nir_def *off = nir_iadd_imm(&b, base, 0x40);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *v = emit_load_agx(&b, ptr, base, 4);
      nir_def *c = nir_ult(&b, off, lim);
      nir_def *sel[4];
      for (unsigned i = 0; i < 4; i++)
         sel[i] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
      nir_def *acc = zero;
      for (unsigned i = 0; i < 4; i++)
         acc = nir_fadd(&b, acc, sel[i]);
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_TRUE(agx_nir_fold_vec_bounds_lt(b.shader));
      EXPECT_FALSE(agx_nir_share_bounds_ex(b.shader, false, true, 192u))
         << "single vec4 must not emit redundant usub_sat";
      ralloc_free(b.shader);
   }

   /* Case C (contrasting workload 2): 4 vec4 loads separated by > 64 shading
    * ALU instructions. agx_nir_share_bounds() must NOT hold a live `rest`
    * remainder register across the long shading span. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "separated vec4 no stretch");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *base = nir_ishl_imm(&b, tid, 8);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *acc = nir_imm_float(&b, 1.0f);
      for (unsigned k = 0; k < 4; k++) {
         nir_def *off = nir_iadd_imm(&b, base, 0x40 + k * 0x10);
         nir_def *v = emit_load_agx(&b, ptr, base, 4);
         nir_def *c = nir_ult(&b, off, lim);
         nir_def *sel[4];
         for (unsigned i = 0; i < 4; i++)
            sel[i] = nir_bcsel(&b, c, nir_channel(&b, v, i), zero);
         nir_def *s = zero;
         for (unsigned i = 0; i < 4; i++)
            s = nir_fadd(&b, s, sel[i]);
         for (unsigned j = 0; j < 25; j++)
            s = nir_ffma(&b, s, tf, nir_imm_float(&b, (j & 1) ? 0.5f : 0.25f));
         acc = nir_fadd(&b, acc, s);
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_TRUE(agx_nir_fold_vec_bounds_lt(b.shader));
      EXPECT_FALSE(agx_nir_share_bounds_ex(b.shader, false, true, 192u))
         << "separated loads must not stretch shared remainder across long ALU";
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, InterleavedFourBoneSkinningShareAndDivergentRecordUnaffected)
{
   /* Four-bone skinning with interleaved rows (row 0 of bones 0..3, then row 1,
    * then row 2): each bone's 48-byte window spans > 64 NIR instructions.
    * Earlier agx_nir_share_bounds() callers (compact_strict_lt = false) must
    * still share all 4 bones so agx_nir_opt_divergent_record_bounds() versions
    * every bone identically to upstream. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "4-bone interleaved skinning");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *idx_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *bone_base[4];
   for (unsigned bn = 0; bn < 4; bn++) {
      nir_def *bi = nir_load_global(
         &b, 1, 32,
         nir_iadd(&b, idx_ptr,
                  nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 4), bn * 4))));
      bone_base[bn] = nir_imul_imm(&b, nir_iand_imm(&b, bi, 0xfff), 48);
   }

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned row = 0; row < 3; row++) {
      for (unsigned bn = 0; bn < 4; bn++) {
         nir_def *off =
            row ? nir_iadd_imm(&b, bone_base[bn], row * 16) : bone_base[bn];
         nir_def *v = emit_load_agx(&b, ptr, off, 4);
         for (unsigned c = 0; c < 4; c++) {
            nir_def *end = c ? nir_iadd_imm(&b, off, c * 4) : off;
            nir_def *chk = nir_bounds_lt_agx(&b, nir_channel(&b, v, c), end, lim);
            acc = nir_fadd(&b, acc, chk);
         }
      }
   }
   nir_store_global(&b, acc,
                    nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                    .write_mask = 1);

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_share_bounds(b.shader, false));
   nir_validate_shader(b.shader, "after 4-bone share_bounds");

   struct check_counts after_share = {};
   count_in_cf_list(&b.impl->body, &after_share);
   EXPECT_EQ(after_share.bounds_lt_agx, 0u)
      << "all 4 interleaved bones must share under default share_bounds";
   EXPECT_EQ(after_share.bounds_agx, 48u);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_divergent_record_bounds(b.shader, true))
      << "divergent record bounds must still fire on interleaved 4-bone skinning";
   nir_validate_shader(b.shader, "after 4-bone divergent_record_bounds");
   ralloc_free(b.shader);
}

TEST_F(CoarseDynamicBounds, CompactStrictLtWindowCutoff64Vs65AndDistantFieldPartition)
{
   /* Test exact 64 vs 65 NIR instruction span cutoff and position partitioning
    * in agx_nir_share_bounds_ex(..., compact_strict_lt = true):
    *   mode 0: 3 compact loads spanning <= 64 instructions -> shares
    *   mode 1: 3 loads spanning > 64 instructions -> skips
    *   mode 2: compact cluster {0, +16, +32} + distant field +48 -> cluster shares
    *   mode 3: distant field {0} + compact cluster {+16, +32, +48} -> cluster shares */
   for (unsigned mode = 0; mode < 4; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "compact strict lt cutoff");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_ishl_imm(&b, tid, 8);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *acc = nir_imm_float(&b, 1.0f);

      auto emit_vec2_blt = [&](uint32_t disp) {
         nir_def *off = disp ? nir_iadd_imm(&b, base, disp) : base;
         uint32_t ld_base =
            AGX_NIR_MEMORY_INDEX_BYTES | (disp << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         nir_def *v = nir_load_agx(
            &b, 2, 32, ptr, base,
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE |
                                                 ACCESS_ROBUST_PER_ELEMENT),
            .base = (int)ld_base,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *c0 = nir_bounds_lt_agx(&b, nir_channel(&b, v, 0), off, lim);
         nir_def *c1 = nir_bounds_lt_agx(&b, nir_channel(&b, v, 1), off, lim);
         acc = nir_fadd(&b, acc, nir_fadd(&b, c0, c1));
      };
      auto emit_pad = [&](unsigned n_ops) {
         for (unsigned p = 0; p < n_ops; p++)
            acc = nir_fadd(&b, acc, tf);
      };

      if (mode == 0 || mode == 1) {
         /* First load at +0, second at +16, pad, third at +32.
          * Tune pad so exact index delta between first and last bounds_lt_agx
          * is 64 (shares) vs 65 (skips). */
         emit_vec2_blt(0);
         emit_vec2_blt(16);
         emit_pad(mode == 0 ? 44u : 45u);
         emit_vec2_blt(32);
      } else if (mode == 2) {
         emit_vec2_blt(0);
         emit_vec2_blt(16);
         emit_vec2_blt(32);
         emit_pad(80u);
         emit_vec2_blt(48);
      } else {
         emit_vec2_blt(0);
         emit_pad(80u);
         emit_vec2_blt(16);
         emit_vec2_blt(32);
         emit_vec2_blt(48);
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      if (mode == 0 || mode == 1) {
         nir_index_instrs(b.impl);
         unsigned first_blt = UINT32_MAX, last_blt = 0;
         nir_foreach_instr(ins, nir_start_block(b.impl)) {
            if (ins->type == nir_instr_type_alu &&
                nir_instr_as_alu(ins)->op == nir_op_bounds_lt_agx) {
               first_blt = MIN2(first_blt, ins->index);
               last_blt = MAX2(last_blt, ins->index);
            }
         }
         EXPECT_EQ(last_blt - first_blt, mode == 0 ? 64u : 65u);
      }

      bool changed = agx_nir_share_bounds_ex(b.shader, false, true, 192u);
      nir_validate_shader(b.shader, "after compact strict lt cutoff");

      struct check_counts cnts = {};
      count_in_cf_list(&b.impl->body, &cnts);
      if (mode == 0) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(cnts.bounds_agx, 6u);
         EXPECT_EQ(cnts.bounds_lt_agx, 0u);
      } else if (mode == 1) {
         EXPECT_FALSE(changed);
         EXPECT_EQ(cnts.bounds_lt_agx, 6u);
      } else {
         EXPECT_TRUE(changed)
            << "distant field must not poison compact cluster sharing";
         EXPECT_EQ(cnts.bounds_agx, 6u);
         EXPECT_EQ(cnts.bounds_lt_agx, 2u);
      }
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, CompactStrictLtRespectsOccupancyPressure)
{
   /* Under compact_strict_lt = true, sharing must fire at low pressure (mode 0)
    * and in a non-peak block of a high-pressure shader (mode 2), but back off
    * in a peak block above the 104h occupancy cliff (mode 1) so keeping `rest`
    * live alongside X never drops an occupancy tier. */
   for (unsigned mode = 0; mode < 3; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "compact strict lt pressure");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *ptr2 = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_ishl_imm(&b, tid, 8);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *live[72];
      unsigned nlive = (mode == 0) ? 4u : ((mode == 1) ? 50u : 0u);
      for (unsigned i = 0; i < nlive; i++) {
         nir_def *lo = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 9), i * 4u);
         live[i] = emit_load_agx(&b, ptr2, lo, 1);
      }

      nir_def *acc = zero;
      for (unsigned k = 0; k < 4; k++) {
         nir_def *off = nir_iadd_imm(&b, base, 0x40 + k * 0x10);
         nir_def *v = emit_load_agx(&b, ptr, base, 2, (int16_t)(0x40 + k * 0x10));
         nir_def *c0 = nir_bounds_lt_agx(&b, nir_channel(&b, v, 0), off, lim);
         nir_def *c1 = nir_bounds_lt_agx(&b, nir_channel(&b, v, 1), off, lim);
         acc = nir_fadd(&b, acc, nir_fadd(&b, c0, c1));
      }

      if (mode == 2) {
         /* Separate high-pressure block after a branch so the sharing block
          * above stays well below the shader's global peak. */
         nir_push_if(&b, nir_ine_imm(&b, tid, 0xffffffffu));
         for (unsigned i = 0; i < 60; i++) {
            nir_def *lo = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 9), i * 4u);
            live[i] = emit_load_agx(&b, ptr2, lo, 1);
         }
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_def *hi = acc;
         for (unsigned i = 0; i < 60; i++)
            hi = nir_ffma(&b, live[i], hi, acc);
         nir_store_global(&b, hi, out_ptr, .write_mask = 1);
         nir_pop_if(&b, NULL);
      } else {
         nir_def *mix = acc;
         for (unsigned i = 0; i < nlive; i++) {
            acc = nir_ffma(&b, live[i], mix, acc);
            mix = nir_fadd_imm(&b, mix, 0.125f);
         }
         nir_store_global(&b, acc, out_ptr, .write_mask = 1);
      }

      bool changed = agx_nir_share_bounds_ex(b.shader, false, true, 192u);
      nir_validate_shader(b.shader, "after compact strict lt pressure");
      struct check_counts cnts = {};
      count_in_cf_list(&b.impl->body, &cnts);
      if (mode == 1) {
         EXPECT_FALSE(changed)
            << "high-pressure peak block must skip compact_strict_lt share";
         EXPECT_EQ(cnts.bounds_lt_agx, 8u);
         EXPECT_EQ(cnts.bounds_agx, 0u);
      } else {
         EXPECT_TRUE(changed) << "mode " << mode << " should share";
         EXPECT_EQ(cnts.bounds_agx, 8u);
         EXPECT_EQ(cnts.bounds_lt_agx, 0u);
      }
      ralloc_free(b.shader);
   }
}

TEST_F(CoarseDynamicBounds, CompactStrictLtIgnoresMixedBoundsAgxAndInterleavedEqualOffset)
{
   /* Part A: A pre-existing bounds_agx read in the same block must not be
    * collected in compact_strict_lt mode or bypass compact_strict_lt checks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mixed bounds_agx ignored");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_ishl_imm(&b, tid, 8);

      nir_def *v0 = emit_load_agx(&b, ptr, base, 1, 0x10);
      nir_def *end0 = nir_iadd_imm(&b, base, 0x14);
      nir_def *b0 = nir_bounds_agx(&b, v0, end0, lim);

      nir_def *v1 = emit_load_agx(&b, ptr, base, 4, 0x20);
      nir_def *off1 = nir_iadd_imm(&b, base, 0x20);
      nir_def *acc = b0;
      for (unsigned c = 0; c < 4; c++)
         acc = nir_fadd(&b, acc, nir_bounds_lt_agx(&b, nir_channel(&b, v1, c), off1, lim));
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_FALSE(agx_nir_share_bounds_ex(b.shader, false, true, 192u));
      struct check_counts cnts = {};
      count_in_cf_list(&b.impl->body, &cnts);
      EXPECT_EQ(cnts.bounds_agx, 1u);
      EXPECT_EQ(cnts.bounds_lt_agx, 4u);
      ralloc_free(b.shader);
   }

   /* Part B: Two distinct offset-add defs at the same constant offset c=0x10
    * with interleaved bounds_lt_agx uses stay grouped by (c, end_def): the
    * compact vector e1 shares with +0x20/+0x30 while the over-span vector e2
    * stays intact without splitting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "interleaved equal offset");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *base = nir_ishl_imm(&b, tid, 8);

      nir_def *e1 = nir_iadd_imm(&b, base, 0x10);
      nir_def *e2 = nir_iadd_imm(&b, base, 0x10);
      nir_def *e3 = nir_iadd_imm(&b, base, 0x20);
      nir_def *e4 = nir_iadd_imm(&b, base, 0x30);
      nir_def *v1 = emit_load_agx(&b, ptr, base, 2, 0x10);
      nir_def *v2 = emit_load_agx(&b, ptr, base, 2, 0x10);
      nir_def *v3 = emit_load_agx(&b, ptr, base, 2, 0x20);
      nir_def *v4 = emit_load_agx(&b, ptr, base, 2, 0x30);

      /* Interleave e1.x, e2.x, e1.y, then compact e3, e4, then >64 pad, then e2.y. */
      nir_def *a1x = nir_bounds_lt_agx(&b, nir_channel(&b, v1, 0), e1, lim);
      nir_def *a2x = nir_bounds_lt_agx(&b, nir_channel(&b, v2, 0), e2, lim);
      nir_def *a1y = nir_bounds_lt_agx(&b, nir_channel(&b, v1, 1), e1, lim);
      nir_def *a3x = nir_bounds_lt_agx(&b, nir_channel(&b, v3, 0), e3, lim);
      nir_def *a3y = nir_bounds_lt_agx(&b, nir_channel(&b, v3, 1), e3, lim);
      nir_def *a4x = nir_bounds_lt_agx(&b, nir_channel(&b, v4, 0), e4, lim);
      nir_def *a4y = nir_bounds_lt_agx(&b, nir_channel(&b, v4, 1), e4, lim);

      nir_def *acc = nir_fadd(&b, nir_fadd(&b, a1x, a1y), nir_fadd(&b, a3x, a3y));
      acc = nir_fadd(&b, acc, nir_fadd(&b, a4x, a4y));
      for (unsigned p = 0; p < 70; p++)
         acc = nir_fadd(&b, acc, tf);
      nir_def *a2y = nir_bounds_lt_agx(&b, nir_channel(&b, v2, 1), e2, lim);
      acc = nir_fadd(&b, acc, nir_fadd(&b, a2x, a2y));
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_TRUE(agx_nir_share_bounds_ex(b.shader, false, true, 192u));
      nir_validate_shader(b.shader, "after interleaved equal offset");

      struct check_counts cnts = {};
      count_in_cf_list(&b.impl->body, &cnts);
      /* All 6 lanes of {e1, e3, e4} share; both lanes of e2 stay bounds_lt_agx. */
      EXPECT_EQ(cnts.bounds_agx, 6u);
      EXPECT_EQ(cnts.bounds_lt_agx, 2u);
      ralloc_free(b.shader);
   }

   /* Part C: A leading c=0x10 vector whose own lanes span > 64 instructions
    * must abort its window rather than leaking stale c_min=0x10 into the
    * subsequent compact {+0x20, +0x30, +0x40} cluster. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "no stale c_min");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lim = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *tf = nir_u2f32(&b, tid);
      nir_def *base = nir_ishl_imm(&b, tid, 8);

      nir_def *e1 = nir_iadd_imm(&b, base, 0x10);
      nir_def *v1 = emit_load_agx(&b, ptr, base, 2, 0x10);
      nir_def *a1x = nir_bounds_lt_agx(&b, nir_channel(&b, v1, 0), e1, lim);
      nir_def *acc = a1x;
      for (unsigned p = 0; p < 70; p++)
         acc = nir_fadd(&b, acc, tf);
      nir_def *a1y = nir_bounds_lt_agx(&b, nir_channel(&b, v1, 1), e1, lim);
      acc = nir_fadd(&b, acc, a1y);

      for (unsigned k = 0; k < 3; k++) {
         uint32_t disp = 0x20 + k * 0x10;
         nir_def *off = nir_iadd_imm(&b, base, disp);
         nir_def *vk = emit_load_agx(&b, ptr, base, 2, (int16_t)disp);
         nir_def *cx = nir_bounds_lt_agx(&b, nir_channel(&b, vk, 0), off, lim);
         nir_def *cy = nir_bounds_lt_agx(&b, nir_channel(&b, vk, 1), off, lim);
         acc = nir_fadd(&b, acc, nir_fadd(&b, cx, cy));
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1);

      EXPECT_TRUE(agx_nir_share_bounds_ex(b.shader, false, true, 192u));
      nir_validate_shader(b.shader, "after no stale c_min");

      unsigned min_imm = UINT32_MAX, bagx = 0, blt = 0;
      nir_foreach_instr(ins, nir_start_block(b.impl)) {
         if (ins->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(ins);
         if (alu->op == nir_op_bounds_agx) {
            bagx++;
            min_imm = MIN2(min_imm, (unsigned)nir_alu_src_as_uint(alu->src[1]));
         } else if (alu->op == nir_op_bounds_lt_agx) {
            blt++;
         }
      }
      EXPECT_EQ(bagx, 6u);
      EXPECT_EQ(blt, 2u);
      /* Compact cluster {0x20, 0x30, 0x40} must use c_min=0x20 -> min imm 1. */
      EXPECT_EQ(min_imm, 1u);
      ralloc_free(b.shader);
   }
}

} // namespace
