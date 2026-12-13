/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_tail_merge_if:
 *  - simple block tail merge with boundary phi insertion and after-if phi collapse
 *  - nested nir_if and nir_loop (with break and loop phis) tail merge
 *  - differing external defs and multi-pair boundary inputs (u_t paired with two u_e)
 *  - load_const placement asymmetry across arms
 *  - negative: mismatched fp_math_ctrl
 *  - negative: mismatched memory access flags
 *  - negative: divergent break / jump exiting arm
 *  - negative: subgroup op under divergent if (vs allowed under uniform if)
 *  - negative: execution barrier in suffix
 *  - negative: unmatched trailing side-effecting store blocks sinking
 *  - negative: tiny tail below threshold
 */

#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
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

static unsigned
count_loops(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop)
            n++;
         else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            foreach_list_typed(nir_cf_node, c, node, &nif->then_list)
               if (c->type == nir_cf_node_loop)
                  n++;
            foreach_list_typed(nir_cf_node, c, node, &nif->else_list)
               if (c->type == nir_cf_node_loop)
                  n++;
         }
      }
   }
   return n;
}

static unsigned
count_phis(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block)
            n++;
      }
   }
   return n;
}

static nir_def *
emit_alu_chain(nir_builder *b, nir_def *v, unsigned steps,
               unsigned fp_math_ctrl)
{
   for (unsigned i = 0; i < steps; i++) {
      unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = fp_math_ctrl;
      v = nir_ffma(b, v, nir_imm_float(b, 1.001f + 0.001f * i),
                   nir_imm_float(b, 0.5f));
      b->fp_math_ctrl = saved;
   }
   return v;
}

static void
test_simple_block_tail_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_simple");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *p = nir_fmul_imm(&b, x, 2.0f);
      t_res = emit_alu_chain(&b, p, 28, nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *p = nir_fadd_imm(&b, x, 3.0f);
      p = nir_fsub(&b, p, nir_imm_float(&b, 0.5f));
      e_res = emit_alu_chain(&b, p, 28, nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *merged = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, merged, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before simple");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after simple");

   /* Suffix merged: 56 -> 28 ffmas, old after-if phi collapsed, 1 boundary phi inserted. */
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
   CHECK(count_phis(b.shader) == 1);

   ralloc_free(b.shader);
}

static void
test_nested_if_and_loop_tail_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_nested_cf");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *ucond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *ext_a = nir_fadd_imm(&b, x, 1.0f);
   nir_def *ext_b = nir_fadd_imm(&b, x, 2.0f);
   nir_def *t_out, *e_out;

   nir_push_if(&b, ucond);
   {
      /* Short prefix in then arm. */
      nir_def *p = nir_fmul_imm(&b, x, 2.0f);
      /* Tail starts mid-block here: */
      nir_def *acc_init = nir_fadd(&b, p, ext_a);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc_t");
      nir_variable *i_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i_t");
      nir_store_var(&b, acc_var, acc_init, 1);
      nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, limit));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, acc_var);
         av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
         nir_store_var(&b, acc_var, av, 1);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *after_loop = nir_load_var(&b, acc_var);
      nir_def *nt, *ne;
      nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
      nt = nir_fmul(&b, after_loop, ext_a);
      nir_push_else(&b, NULL);
      ne = nir_fadd(&b, after_loop, ext_a);
      nir_pop_if(&b, NULL);
      t_out = nir_if_phi(&b, nt, ne);
   }
   nir_push_else(&b, NULL);
   {
      /* Different prefix with its own nested if in else arm (like CompositeFS). */
      nir_def *p1, *p2;
      nir_push_if(&b, ucond2);
      p1 = nir_fadd_imm(&b, x, 5.0f);
      nir_push_else(&b, NULL);
      p2 = nir_fadd_imm(&b, x, 7.0f);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, p1, p2);

      /* Identical tail starts mid-block after the else prefix phi! */
      nir_def *acc_init = nir_fadd(&b, p, ext_b);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc_e");
      nir_variable *i_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i_e");
      nir_store_var(&b, acc_var, acc_init, 1);
      nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, limit));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, acc_var);
         av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
         nir_store_var(&b, acc_var, av, 1);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *after_loop = nir_load_var(&b, acc_var);
      nir_def *nt, *ne;
      nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
      nt = nir_fmul(&b, after_loop, ext_b);
      nir_push_else(&b, NULL);
      ne = nir_fadd(&b, after_loop, ext_b);
      nir_pop_if(&b, NULL);
      e_out = nir_if_phi(&b, nt, ne);
   }
   nir_pop_if(&b, NULL);

   nir_def *out = nir_if_phi(&b, t_out, e_out);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before nested cf");
   CHECK(count_loops(b.shader) == 2);

   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after nested cf");

   /* Both loops merged into 1 loop outside the outer if! */
   CHECK(count_loops(b.shader) == 1);
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 12);

   ralloc_free(b.shader);
}

static void
test_const_asymmetry_and_multi_pair_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_const_asym");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *y = nir_fadd_imm(&b, x, 11.0f);
   nir_def *z = nir_fadd_imm(&b, x, 13.0f);
   nir_def *outer_k = nir_imm_float(&b, 42.0f);
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      /* Use x twice in then arm, while else uses y and z (same u_t paired with two u_e).
       * Also use local load_const(42.0) in then vs outer_k in else. */
      nir_def *local_k = nir_imm_float(&b, 42.0f);
      nir_def *v = nir_ffma(&b, x, local_k, x);
      t_res = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = nir_ffma(&b, y, outer_k, z);
      e_res = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before const asym");
   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after const asym");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 27);
   /* Two distinct boundary phis: (x, y) and (x, z); equal const 42.0 needs no phi. */
   CHECK(count_phis(b.shader) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_fp_math_ctrl(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_fp_mismatch");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   t_res = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                          nir_fp_preserve_nan);
   nir_push_else(&b, NULL);
   e_res = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28, nir_fp_fast_math);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before fp mismatch");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after fp mismatch");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_memory_access(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_mem_access_mismatch");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                  nir_fp_fast_math);
      nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4,
                       .access = ACCESS_COHERENT);
      t_res = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                  nir_fp_fast_math);
      nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4,
                       .access = 0);
      e_res = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, nir_iadd_imm(&b, base, 4), .write_mask = 0x1,
                    .align_mul = 4);

   nir_validate_shader(b.shader, "before mem access mismatch");
   /* Mismatched trailing store blocks sinking the 28 ALU ops before it! */
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after mem access mismatch");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_divergent_break(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_div_break");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));

   nir_push_loop(&b);
   {
      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4);
         nir_jump(&b, nir_jump_break);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, NULL);

   nir_validate_shader(b.shader, "before div break");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after div break");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_subgroup_divergent_vs_uniform_if(void)
{
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL,
         uniform ? "tail_merge_sub_uniform" : "tail_merge_sub_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
         nir_def *bal = nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         t_res = emit_alu_chain(&b, bal, 28, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p = nir_fadd_imm(&b, x, 3.0f);
         nir_def *bal = nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         e_res = emit_alu_chain(&b, bal, 28, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before subgroup test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after subgroup test");

      if (uniform) {
         /* Uniform if: subgroup op preserves exact active mask, full tail merges. */
         CHECK(merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
      } else {
         /* Divergent if: ballot cannot merge, only pure ALU after ballot may merge,
          * so ballot itself MUST remain duplicated (2 ballots). */
         unsigned ballots = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_ballot)
                  ballots++;
            }
         }
         CHECK(ballots == 2);
      }

      ralloc_free(b.shader);
   }
}

static void
test_reject_execution_barrier(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_barrier");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                  nir_fp_fast_math);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      t_res = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                  nir_fp_fast_math);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      e_res = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before barrier");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after barrier");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_small_tail(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_small");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   t_res = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 4, nir_fp_fast_math);
   nir_push_else(&b, NULL);
   e_res = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 4, nir_fp_fast_math);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before small");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after small");

   ralloc_free(b.shader);
}

static void
test_split_block_phis_and_nested_speculatable_hoist(void)
{
   for (int speculatable = 0; speculatable <= 1; speculatable++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL,
         speculatable ? "tail_merge_hoist_spec" : "tail_merge_no_hoist_nonspec");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *ucond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
      nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
      nir_def *pre_val = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 64), .align_mul = 4,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *t_res, *e_res;

      nir_push_if(&b, ucond);
      {
         /* Prefix ends with a nested if producing phis in split_t_block. */
         nir_def *a1, *a2;
         nir_push_if(&b, ucond2);
         a1 = nir_fadd_imm(&b, x, 1.0f);
         nir_push_else(&b, NULL);
         a2 = nir_fadd_imm(&b, x, 2.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, a1, a2);

         /* Nested if whose then-block has 1 extra load at the start. */
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *extra = nir_load_global_constant(
               &b, 1, 32, nir_iadd_imm(&b, base, 128), .align_mul = 4,
               .access = ACCESS_CAN_REORDER |
                         (speculatable ? ACCESS_CAN_SPECULATE : 0));
            nt = emit_alu_chain(&b, nir_fadd(&b, p, extra), 26, nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         t_res = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *b1, *b2;
         nir_push_if(&b, ucond2);
         b1 = nir_fmul_imm(&b, x, 3.0f);
         nir_push_else(&b, NULL);
         b2 = nir_fmul_imm(&b, x, 4.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, b1, b2);

         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         nt = emit_alu_chain(&b, nir_fadd(&b, p, pre_val), 26, nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         e_res = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before hoist test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after hoist test");

      if (speculatable) {
         CHECK(merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 26);
      } else {
         CHECK(!merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 52);
      }

      ralloc_free(b.shader);
   }
}

static unsigned
count_all_instrs(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            n++;
      }
   }
   return n;
}

static int
run_spv_check(const char *stage_str, const char *path)
{
   mesa_shader_stage stage =
      strcmp(stage_str, "cs") == 0 ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT;
   FILE *f = fopen(path, "rb");
   if (!f) {
      perror(path);
      return EXIT_FAILURE;
   }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *words = malloc((size_t)sz);
   if (fread(words, 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f);
      free(words);
      return EXIT_FAILURE;
   }
   fclose(f);

   struct spirv_capabilities caps = {0};
   memset(&caps, 1, sizeof(caps));
   struct spirv_to_nir_options spirv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_64bit_bounded_global,
      .ssbo_addr_format = nir_address_format_64bit_bounded_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .skip_os_break_in_debug_build = true,
   };

   nir_shader *nir =
      spirv_to_nir(words, (size_t)sz / 4, NULL, stage, "main", &spirv_opts,
                   &agx_nir_options);
   free(words);
   if (!nir) {
      fprintf(stderr, "spirv_to_nir failed for %s\n", path);
      return EXIT_FAILURE;
   }

   nir_inline_functions(nir);
   nir_remove_non_entrypoints(nir);
   nir_lower_returns(nir);
   nir_lower_vars_to_ssa(nir);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_deref &&
                   nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                                     nir_var_mem_ubo)) {
                  nir_intrinsic_set_access(
                     intr, nir_intrinsic_access(intr) | ACCESS_CAN_REORDER |
                              ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE);
               }
            }
         }
      }
   }
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
   nir_opt_cse(nir);
   nir_validate_shader(nir, "spv before tail_merge");

   unsigned before = count_all_instrs(nir);
   bool progress = agx_nir_opt_tail_merge_if(nir);
   nir_validate_shader(nir, "spv after tail_merge");
   nir_opt_dead_cf(nir);
   nir_opt_copy_prop(nir);
   nir_opt_dce(nir);
   unsigned after = count_all_instrs(nir);
   printf("%s: progress=%d instrs %u -> %u (delta %d)\n", path, progress, before,
          after, (int)after - (int)before);

   ralloc_free(nir);
   return EXIT_SUCCESS;
}

static bool
shader_has_opaque_phi_src(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(ps, phi) {
               nir_instr *src_instr = nir_def_instr(ps->src.ssa);
               if (src_instr->type == nir_instr_type_deref)
                  return true;
               if (src_instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_op op =
                     nir_instr_as_intrinsic(src_instr)->intrinsic;
                  if (op == nir_intrinsic_bindless_image_agx ||
                      op == nir_intrinsic_bindless_sampler_agx)
                     return true;
               }
            }
         }
      }
   }
   return false;
}

static unsigned
count_tex_instrs(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
      }
   }
   return n;
}

static void
emit_tex_alu_tail(nir_builder *b, nir_def *tex_handle, nir_def *smp_handle,
                  nir_def *coord, nir_def **out)
{
   nir_tex_instr *tex =
      nir_tex_instr_create(b->shader, smp_handle ? 4 : 3);
   tex->op = smp_handle ? nir_texop_txl : nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, smp_handle ? nir_imm_float(b, 0.0f) : nir_imm_int(b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   if (smp_handle)
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);

   nir_def *v = nir_channel(b, &tex->def, 0);
   for (unsigned i = 0; i < 10; i++)
      v = nir_ffma(b, v, nir_imm_float(b, 1.0f + (float)i * 0.1f),
                   nir_imm_float(b, 0.25f));
   *out = v;
}

/* Regression test for lower_preamble handling of opaque handle tokens:
 * tail-merging an if/else whose arms create bindless_image_agx with the same
 * desc_set must phi the integer payload and recreate bindless_image_agx in
 * after_if (never phi the opaque handle token itself), so agx_nir_opt_preamble_ex
 * lowers it cleanly without hitting new_ == NULL. */
static void
test_bindless_image_same_desc_set_and_preamble(void)
{
   for (unsigned uniform_if = 0; uniform_if < 2; uniform_if++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_img_same");
      b.shader->info.num_textures = 2;

      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond_val = uniform_if
                             ? nir_load_preamble(&b, 1, 32, .base = 4)
                             : lid;
      nir_def *cond = nir_ine_imm(&b, cond_val, 0);
      nir_def *coord = nir_vec2(&b, lid, nir_imm_int(&b, 0));

      nir_def *then_out = NULL, *else_out = NULL;
      nir_push_if(&b, cond);
      {
         /* 64-bit payload forces def_size_agx3 to use nir_preamble_class_general,
          * exercising lower_store_preamble -> lower_preamble (the exact crash path). */
         nir_def *lo = nir_load_constant_agx(
            &b, 1, 32, table, nir_imm_int(&b, 0),
            .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
         nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, coord, &then_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *lo = nir_load_constant_agx(
            &b, 1, 32, table, nir_imm_int(&b, 1),
            .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
         nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, coord, &else_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, then_out, else_out);
      nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before bindless same desc_set");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after bindless same desc_set");
      CHECK(!shader_has_opaque_phi_src(b.shader));
      CHECK(count_tex_instrs(b.shader) == 1);

      /* Verify tex->texture_handle is still a bindless_image_agx intrinsic. */
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int hi = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            CHECK(hi >= 0);
            nir_intrinsic_instr *h = nir_src_as_intrinsic(tex->src[hi].src);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx &&
                  nir_intrinsic_desc_set(h) == 0);
         }
      }

      unsigned sizes[] = {8, 1000, 1000};
      agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after preamble bindless same desc_set");

      ralloc_free(b.shader);
   }
}

/* Mismatched desc_set across arms cannot share a reconstructed
 * bindless_image_agx; the tex must stay in each arm (never phi the handle). */
static void
test_bindless_image_diff_desc_set_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_img_diff");
   b.shader->info.num_textures = 2;

   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *coord = nir_vec2(&b, lid, nir_imm_int(&b, 0));

   nir_def *then_out = NULL, *else_out = NULL;
   nir_push_if(&b, cond);
   {
      nir_def *lo = nir_load_constant_agx(
         &b, 1, 32, table, nir_imm_int(&b, 0),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
      nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
      emit_tex_alu_tail(&b, h, NULL, coord, &then_out);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *lo = nir_load_constant_agx(
         &b, 1, 32, table, nir_imm_int(&b, 1),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
      nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 4);
      emit_tex_alu_tail(&b, h, NULL, coord, &else_out);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, then_out, else_out);
   nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "before bindless diff desc_set");

   agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after bindless diff desc_set");
   CHECK(!shader_has_opaque_phi_src(b.shader));
   CHECK(count_tex_instrs(b.shader) == 2);

   unsigned sizes[] = {8, 1000, 1000};
   agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after preamble bindless diff desc_set");

   ralloc_free(b.shader);
}

/* bindless_sampler_agx: same desc_set reconstructs token in after_if;
 * different desc_set refuses to phi the opaque sampler handle. */
static void
test_bindless_sampler_same_and_diff_desc_set(void)
{
   for (unsigned same_set = 0; same_set < 2; same_set++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_sampler");
      b.shader->info.num_textures = 2;

      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *coord = nir_vec2(&b, nir_u2f32(&b, lid), nir_imm_float(&b, 0.5f));
      nir_def *shared_img =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_def *then_out = NULL, *else_out = NULL;
      nir_push_if(&b, cond);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, coord, &then_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 32), nir_imm_intN_t(&b, 2, 16),
            .desc_set = same_set ? 0 : 4);
         emit_tex_alu_tail(&b, shared_img, s, coord, &else_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, then_out, else_out);
      nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before bindless sampler");

      agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after bindless sampler");
      CHECK(!shader_has_opaque_phi_src(b.shader));
      CHECK(count_tex_instrs(b.shader) == (same_set ? 1u : 2u));

      unsigned sizes[] = {8, 1000, 1000};
      agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after preamble bindless sampler");

      ralloc_free(b.shader);
   }
}

/* nir_deref_instr is never legal as a phi input; verify tail-merge refuses
 * to create a boundary phi of derefs across arms. */
static void
test_deref_boundary_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_deref_reject");

   nir_variable *var_a = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_uint_type(), "shared_a");
   nir_variable *var_b = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_uint_type(), "shared_b");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_local_invocation_index(&b), 0);

   nir_def *then_out = NULL, *else_out = NULL;
   nir_push_if(&b, cond);
   {
      nir_deref_instr *da = nir_build_deref_var(&b, var_a);
      nir_def *v = nir_load_deref(&b, da);
      for (unsigned i = 0; i < 26; i++)
         v = nir_iadd_imm(&b, v, 3 + i);
      then_out = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_deref_instr *db = nir_build_deref_var(&b, var_b);
      nir_def *v = nir_load_deref(&b, db);
      for (unsigned i = 0; i < 26; i++)
         v = nir_iadd_imm(&b, v, 3 + i);
      else_out = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, then_out, else_out);
   nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "before deref reject");

   /* The ALU tail after load_deref may merge (phi on the loaded uint),
    * while the derefs themselves must NEVER become phi sources. */
   agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after deref reject");
   CHECK(!shader_has_opaque_phi_src(b.shader));

   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();

   if (argc == 4 && strcmp(argv[1], "--spv") == 0) {
      int rc = run_spv_check(argv[2], argv[3]);
      glsl_type_singleton_decref();
      return rc;
   }

   test_simple_block_tail_merge();
   test_nested_if_and_loop_tail_merge();
   test_const_asymmetry_and_multi_pair_boundary();
   test_reject_mismatched_fp_math_ctrl();
   test_reject_mismatched_memory_access();
   test_reject_divergent_break();
   test_subgroup_divergent_vs_uniform_if();
   test_reject_execution_barrier();
   test_reject_small_tail();
   test_split_block_phis_and_nested_speculatable_hoist();
   test_bindless_image_same_desc_set_and_preamble();
   test_bindless_image_diff_desc_set_rejected();
   test_bindless_sampler_same_and_diff_desc_set();
   test_deref_boundary_rejected();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "agx_nir_opt_tail_merge_if: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   printf("agx_nir_opt_tail_merge_if: all tests passed\n");
   return EXIT_SUCCESS;
}
