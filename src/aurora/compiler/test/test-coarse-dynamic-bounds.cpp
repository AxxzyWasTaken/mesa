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

} // namespace
