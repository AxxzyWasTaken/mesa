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
      nir_foreach_loop(loop, impl)
         n++;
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

static unsigned
count_intrinsic(const nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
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
test_nested_if_and_loop_tail_merge(unsigned work, unsigned uniforms,
                                   bool guarded, bool third_loop,
                                   bool expect_merge)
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

      if (guarded)
         nir_push_if(&b, ucond2);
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
      if (guarded)
         nir_pop_if(&b, NULL);

      nir_def *after_loop = nir_load_var(&b, acc_var);
      nir_def *nt, *ne;
      nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
      /* A chain of ALU and preamble loads independent of the loop feeds
       * the common multiply. Count the uniform uses in the ALU budget.
       */
      nir_def *factor = ext_a;
      for (unsigned i = 0; i < work; ++i) {
         nir_def *src = i < uniforms
                           ? nir_load_preamble(&b, 1, 32, .base = 10 + 2 * i)
                           : ext_a;
         factor = nir_fadd(&b, factor, src);
      }
      nt = nir_fmul(&b, after_loop, factor);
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

      if (guarded)
         nir_push_if(&b, ucond2);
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
      if (guarded)
         nir_pop_if(&b, NULL);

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

   if (third_loop) {
      nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }

   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before nested cf");
   CHECK(count_loops(b.shader) == 2u + third_loop);

   if (work) {
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      /* A late pass must account for metadata in the preamble too. */
      nir_shader_get_preamble(b.shader);
      bool merged = false;
      NIR_PASS(merged, b.shader, agx_nir_opt_tail_merge_loop_pair);
      CHECK(merged == expect_merge);
   } else {
      CHECK(agx_nir_opt_tail_merge_if(b.shader));
   }
   nir_validate_shader(b.shader, "after nested cf");
   CHECK(count_loops(b.shader) == 2u + third_loop - expect_merge);
   CHECK(count_alu_op(b.shader, nir_op_ffma) == (expect_merge ? 12 : 24));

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

/* Multi-merge in a single function:
 *  (A) Consecutive merges where merge #1 (divergent if) replaces an after-if
 *      phi with a formerly-uniform then-side boolean whose input is now a
 *      divergent boundary phi, followed by sibling if #2 using that boolean as
 *      its condition around a subgroup ballot, followed by sibling if #3.
 *      Divergence must be refreshed immediately after merge #1 so if #2 is
 *      still recognized as divergent and ballot is never sunk across it.
 *  (B) Nested merges where inner merges create/split blocks inside an outer
 *      if's arms, and the outer if then inspects a trailing nested if whose
 *      block has a speculatable load depending on a nested-if phi. Dominance
 *      must be refreshed immediately after each inner merge so the load is
 *      never illegally hoisted above the phi it reads. */
static void
test_multi_merge_dominance_and_divergence_refresh(void)
{
   /* Part A: consecutive merges + stale-uniform divergence trap. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_multi_div");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u_a = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *u_b = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *ucond3 =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond1 = nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);

      /* If #1 (divergent): each arm computes a boolean purely from a uniform
       * input, so before merge #1 t_cond2->divergent is false. */
      nir_def *t_cond2, *e_cond2;
      nir_push_if(&b, div_cond1);
      {
         nir_def *v = emit_alu_chain(&b, u_a, 26, nir_fp_fast_math);
         t_cond2 = nir_flt_imm(&b, v, 5.0f);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, u_b, 26, nir_fp_fast_math);
         e_cond2 = nir_flt_imm(&b, v, 5.0f);
      }
      nir_pop_if(&b, NULL);
      nir_def *cond2 = nir_if_phi(&b, t_cond2, e_cond2);

      /* If #2: condition is cond2 (which merge #1 replaces with t_cond2!).
       * Because t_cond2 now reads the divergent boundary phi of if #1, if #2
       * is STILL divergent and must NOT merge ballot. */
      nir_def *t2, *e2;
      nir_push_if(&b, cond2);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
         nir_def *bal =
            nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         t2 = emit_alu_chain(&b, bal, 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p = nir_fadd_imm(&b, x, 3.0f);
         nir_def *bal =
            nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         e2 = emit_alu_chain(&b, bal, 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);
      nir_def *res2 = nir_if_phi(&b, t2, e2);

      /* If #3 (uniform): third consecutive tail merge in the same function. */
      nir_def *t3, *e3;
      nir_push_if(&b, ucond3);
      t3 = emit_alu_chain(&b, nir_fmul_imm(&b, res2, 1.5f), 26,
                          nir_fp_fast_math);
      nir_push_else(&b, NULL);
      e3 = emit_alu_chain(&b, nir_fadd_imm(&b, res2, 2.5f), 26,
                          nir_fp_fast_math);
      nir_pop_if(&b, NULL);
      nir_def *res3 = nir_if_phi(&b, t3, e3);

      nir_store_global(&b, res3, base, .write_mask = 0x1, .align_mul = 4);

      /* Pre-populate divergence metadata (matching real pipeline state). */
      nir_metadata_require(b.impl, nir_metadata_divergence);
      nir_validate_shader(b.shader, "before multi-merge part A");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 156);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 2);

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after multi-merge part A");

      /* All 3 ALU tails merged (156 -> 78), while ballot stayed duplicated. */
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 78);

      ralloc_free(b.shader);
   }

   /* Part B: nested multi-merge + stale-dominance non-hoist above phi. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_multi_dom");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u_outer =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *u_inner =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
      nir_def *u_c =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *pre_val = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 64), .align_mul = 4,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

      nir_def *outer_t, *outer_e;
      nir_push_if(&b, u_outer);
      {
         /* Inner merge #1 inside outer then_list (creates/splits blocks). */
         nir_def *ia, *ib;
         nir_push_if(&b, u_inner);
         ia = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 26,
                             nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ib = emit_alu_chain(&b, nir_fadd_imm(&b, x, 1.0f), 26,
                             nir_fp_fast_math);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, ia, ib);

         /* Trailing nested if whose merge block has a phi_c and an extra
          * speculatable load chain reading phi_c. It must NEVER be hoisted
          * above phi_c into split_t_block! */
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *c1, *c2;
            nir_push_if(&b, u_c);
            c1 = nir_imm_int(&b, 16);
            nir_push_else(&b, NULL);
            c2 = nir_imm_int(&b, 32);
            nir_pop_if(&b, NULL);
            nir_def *phi_c = nir_if_phi(&b, c1, c2);

            nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, phi_c));
            nir_def *extra = nir_load_global_constant(
               &b, 1, 32, addr, .align_mul = 4,
               .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
            nt = emit_alu_chain(&b, nir_fadd(&b, p, extra), 26,
                                nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         outer_t = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         /* Inner merge #2 inside outer else_list (different prefix). */
         nir_def *ia, *ib;
         nir_push_if(&b, u_inner);
         ia = emit_alu_chain(&b, nir_fmul_imm(&b, x, 3.0f), 26,
                             nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ib = emit_alu_chain(&b, nir_fadd_imm(&b, x, 4.0f), 26,
                             nir_fp_fast_math);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, ia, ib);

         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *c1, *c2;
            nir_push_if(&b, u_c);
            c1 = nir_imm_int(&b, 16);
            nir_push_else(&b, NULL);
            c2 = nir_imm_int(&b, 32);
            nir_pop_if(&b, NULL);
            nir_def *phi_c = nir_if_phi(&b, c1, c2);
            (void)phi_c;

            nt = emit_alu_chain(&b, nir_fadd(&b, p, pre_val), 26,
                                nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         outer_e = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, outer_t, outer_e);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_metadata_require(b.impl,
                           nir_metadata_dominance | nir_metadata_divergence);
      nir_validate_shader(b.shader, "before multi-merge part B");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 156);

      /* Inner merges #1 and #2 succeed (104 -> 52 ffmas); outer merge must NOT
       * hoist extra load above phi_c (stays 52 + 52 = 104 ffmas) and must pass
       * nir_validate_shader with valid dominance throughout. */
      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after multi-merge part B");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 104);

      /* Explicit dominance check: every def must dominate all its uses. */
      nir_metadata_require(b.impl,
                           nir_metadata_block_index | nir_metadata_dominance);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;
            nir_foreach_use_including_if(use, def) {
               if (nir_src_is_if(use)) {
                  nir_block *if_pred = nir_cf_node_as_block(
                     nir_cf_node_prev(&nir_src_use_if(use)->cf_node));
                  CHECK(nir_block_dominates(block, if_pred));
               } else {
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->type != nir_instr_type_phi)
                     CHECK(nir_block_dominates(block, user->block));
               }
            }
         }
      }

      ralloc_free(b.shader);
   }
}

/* quad_ballot_agx must be rejected across divergent ifs while remaining legal
 * across subgroup-uniform ifs. */
static void
test_reject_quad_ballot_agx_divergent_if(void)
{
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         uniform ? "tail_merge_qbal_uniform" : "tail_merge_qbal_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *fc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_flt_imm(&b, fc, 10.0f);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, fc, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_def *qb = nir_quad_ballot_agx(&b, 16, nir_flt_imm(&b, v, 1.0f));
         t_res = nir_u2f32(&b, nir_u2u32(&b, qb));
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, fc, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_def *qb = nir_quad_ballot_agx(&b, 16, nir_flt_imm(&b, v, 1.0f));
         e_res = nir_u2f32(&b, nir_u2u32(&b, qb));
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before quad_ballot_agx test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after quad_ballot_agx test");

      if (uniform) {
         CHECK(merged);
         CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_ballot_agx) == 1);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
      } else {
         CHECK(!merged);
         CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_ballot_agx) == 2);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);
      }

      ralloc_free(b.shader);
   }
}

/* demote_samples (across divergent if) and rt_scs_barrier_agx (across both
 * divergent and uniform ifs) must never be tail-merged. */
static void
test_reject_demote_samples_and_rt_scs_barrier_agx(void)
{
   /* Subtest 1: demote_samples across a divergent if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "tail_merge_demote_samples");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *fc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *div_cond = nir_flt_imm(&b, fc, 10.0f);
      nir_def *t_res, *e_res;

      nir_push_if(&b, div_cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, fc, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_demote_samples(&b, nir_f2u32(&b, v));
         t_res = v;
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, fc, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_demote_samples(&b, nir_f2u32(&b, v));
         e_res = v;
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before demote_samples test");
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after demote_samples test");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_demote_samples) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

      ralloc_free(b.shader);
   }

   /* Subtest 2: rt_scs_barrier_agx across both divergent and uniform ifs. */
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         uniform ? "tail_merge_rt_scs_uniform" : "tail_merge_rt_scs_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_rt_scs_barrier_agx(&b);
         t_res = v;
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_rt_scs_barrier_agx(&b);
         e_res = v;
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before rt_scs_barrier_agx test");
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after rt_scs_barrier_agx test");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_rt_scs_barrier_agx) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

      ralloc_free(b.shader);
   }
}

/* Sinking across a divergent if must propagate *_non_uniform on nir_tex_instr
 * and ACCESS_NON_UNIFORM on resource intrinsics whenever a descriptor/handle
 * source becomes divergent across the arms, so nir_divergence_analysis sees
 * the merged load/sample result as divergent even with uniform coordinates. */
static void
test_divergent_if_propagates_non_uniform_flags(void)
{
   /* Subtest 1: tex with uniform coord & per-arm different texture handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_tex_non_unif");
      b.shader->info.num_textures = 2;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);
      nir_def *ucoord = nir_vec2(&b, nir_load_preamble(&b, 1, 32, .base = 4),
                                 nir_imm_int(&b, 0));

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, ucoord, &t_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, ucoord, &e_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div tex non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div tex non_uniform");
      CHECK(count_tex_instrs(b.shader) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_tex = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            CHECK(tex->texture_non_uniform);
            CHECK(!tex->sampler_non_uniform);
            CHECK(tex->def.divergent);
            found_tex++;
         }
      }
      CHECK(found_tex == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 2: tex with uniform coord & shared texture, per-arm different sampler handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_smp_non_unif");
      b.shader->info.num_textures = 2;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);
      nir_def *ucoord = nir_vec2(
         &b, nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4)),
         nir_imm_float(&b, 0.5f));
      nir_def *shared_img =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, ucoord, &t_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 32), nir_imm_intN_t(&b, 2, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, ucoord, &e_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div sampler non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div sampler non_uniform");
      CHECK(count_tex_instrs(b.shader) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_tex = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            CHECK(!tex->texture_non_uniform);
            CHECK(tex->sampler_non_uniform);
            CHECK(tex->def.divergent);
            found_tex++;
         }
      }
      CHECK(found_tex == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 3: load_ubo with uniform offset & per-arm different buffer index. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_ubo_non_unif");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uoff = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), uoff,
                                   .align_mul = 4, .range_base = 0, .range = 64);
         t_out = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 1), uoff,
                                   .align_mul = 4, .range_base = 0, .range = 64);
         e_out = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div ubo non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div ubo non_uniform");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_ubo) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_ubo = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo)
               continue;
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM);
            CHECK(intr->def.divergent);
            found_ubo++;
         }
      }
      CHECK(found_ubo == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 4: bindless_image_load with uniform coord & per-arm different
    * reconstructed bindless_image_agx handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_img_non_unif");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucoord = nir_vec4(&b, nir_load_preamble(&b, 1, 32, .base = 4),
                                 nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0));
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
         nir_def *v = nir_bindless_image_load(
            &b, 4, 32, h, ucoord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         t_out = emit_alu_chain(&b, nir_channel(&b, v, 0), 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
         nir_def *v = nir_bindless_image_load(
            &b, 4, 32, h, ucoord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         e_out = emit_alu_chain(&b, nir_channel(&b, v, 0), 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div bindless_image_load non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div bindless_image_load non_uniform");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_bindless_image_load) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_img = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM);
            CHECK(intr->def.divergent);
            found_img++;
         }
      }
      CHECK(found_img == 1);
      ralloc_free(b.shader);
   }
}

/* as_uniform asserts uniformity of its source inside the active arm; sinking
 * it across a divergent if can feed it a divergent boundary phi, so it must be
 * disallowed under a divergent if. */
static void
test_reject_as_uniform_divergent_if(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_reject_as_uniform");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_a = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4));
   nir_def *u_b = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 6));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *div_cond = nir_ine_imm(&b, lid, 0);

   nir_def *t_out = NULL, *e_out = NULL;
   nir_push_if(&b, div_cond);
   {
      nir_def *v = emit_alu_chain(&b, u_a, 28, nir_fp_fast_math);
      t_out = nir_as_uniform(&b, v);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, u_b, 28, nir_fp_fast_math);
      e_out = nir_as_uniform(&b, v);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_out, e_out);
   nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

   nir_validate_shader(b.shader, "before as_uniform test");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after as_uniform test");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_as_uniform) == 2);
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_hoist_if_common_alu_and_pressure_guard(void)
{
   /* Positive: common 6-op chain including frcp preceded by an unmatched op in
    * the then arm, dying 2 inputs (4h) and exporting 1 output (2h). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "hoist_if_common_alu_pos");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
      nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
      nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 4.0f), x);

      nir_def *a = nir_fadd(&b, x, nir_imm_float(&b, 1.0f));
      nir_def *bb = nir_fadd(&b, y, nir_imm_float(&b, 2.0f));

      nir_def *t_res, *e_res;
      nir_push_if(&b, cond);
      {
         nir_def *extra = nir_fmul(&b, x, nir_imm_float(&b, 3.0f));
         nir_def *k = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_def *s1 = nir_ffma(&b, a, bb, k);
         nir_def *s2 = nir_fabs(&b, s1);
         nir_def *s3 = nir_fadd(&b, s2, nir_imm_float(&b, 1.0f));
         nir_def *s4 = nir_frcp(&b, s3);
         nir_def *s5 = nir_fmul(&b, s4, k);
         t_res = nir_fadd(&b, s5, extra);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *k = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_def *s1 = nir_ffma(&b, a, bb, k);
         nir_def *s2 = nir_fabs(&b, s1);
         nir_def *s3 = nir_fadd(&b, s2, nir_imm_float(&b, 1.0f));
         nir_def *s4 = nir_frcp(&b, s3);
         nir_def *s5 = nir_fmul(&b, s4, k);
         e_res = nir_fmul(&b, s5, nir_imm_float(&b, 0.5f));
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

      nir_validate_shader(b.shader, "before hoist_if_common_alu pos");
      CHECK(agx_nir_opt_hoist_if_common_alu(b.shader));
      nir_validate_shader(b.shader, "after hoist_if_common_alu pos");
      CHECK(count_alu_op(b.shader, nir_op_frcp) == 1);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 1);
      CHECK(!agx_nir_opt_hoist_if_common_alu(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative: small 4-op chain whose inputs remain live in both arms
    * (freed_input_halves == 0 < exported_halves == 2) must not hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "hoist_if_common_alu_neg");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
      nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
      nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 4.0f), x);

      nir_def *t_res, *e_res;
      nir_push_if(&b, cond);
      {
         nir_def *s1 = nir_fadd(&b, x, y);
         nir_def *s2 = nir_fmul(&b, s1, s1);
         nir_def *s3 = nir_fadd(&b, s2, x);
         nir_def *s4 = nir_fmul(&b, s3, y);
         t_res = nir_fadd(&b, s4, x);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s1 = nir_fadd(&b, x, y);
         nir_def *s2 = nir_fmul(&b, s1, s1);
         nir_def *s3 = nir_fadd(&b, s2, x);
         nir_def *s4 = nir_fmul(&b, s3, y);
         e_res = nir_fadd(&b, s4, y);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

      nir_validate_shader(b.shader, "before hoist_if_common_alu neg");
      CHECK(!agx_nir_opt_hoist_if_common_alu(b.shader));
      nir_validate_shader(b.shader, "after hoist_if_common_alu neg");
      ralloc_free(b.shader);
   }
}

static void
test_sink_phi_bcsel_nested_swapped(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "sink_phi_bcsel_nested");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
   nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
   nir_def *center = nir_fadd(&b, x, y);
   nir_def *in0 = nir_fadd(&b, x, nir_imm_float(&b, 1.0f));
   nir_def *in1 = nir_fadd(&b, y, nir_imm_float(&b, 2.0f));
   nir_def *in2 = nir_fmul(&b, x, nir_imm_float(&b, 3.0f));
   nir_def *outer_c = nir_flt(&b, nir_imm_float(&b, 0.0f), x);
   nir_def *inner_c = nir_flt(&b, nir_imm_float(&b, 0.0f), y);

   nir_def *o0, *o1, *o2;
   nir_push_if(&b, outer_c);
   {
      nir_def *t0, *t1, *t2, *e0, *e1, *e2;
      nir_push_if(&b, inner_c);
      {
         nir_def *c1 = nir_flt(&b, x, y);
         t0 = nir_bcsel(&b, c1, center, in0);
         t1 = nir_bcsel(&b, c1, center, in1);
         t2 = nir_bcsel(&b, c1, center, in2);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *c2 = nir_fge(&b, x, nir_imm_float(&b, 1.0f));
         /* Swapped (in_k, center) matching TAA checkerboard arms. */
         e0 = nir_bcsel(&b, c2, in0, center);
         e1 = nir_bcsel(&b, c2, in1, center);
         e2 = nir_bcsel(&b, c2, in2, center);
      }
      nir_pop_if(&b, NULL);
      o0 = nir_if_phi(&b, t0, e0);
      o1 = nir_if_phi(&b, t1, e1);
      o2 = nir_if_phi(&b, t2, e2);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_def *m0 = nir_if_phi(&b, o0, in0);
   nir_def *m1 = nir_if_phi(&b, o1, in1);
   nir_def *m2 = nir_if_phi(&b, o2, in2);
   nir_def *sum = nir_fadd(&b, m0, nir_fadd(&b, m1, m2));
   nir_store_global(&b, sum, base, .align_mul = 4, .write_mask = 1);

   nir_validate_shader(b.shader, "before sink_phi_bcsel");
   CHECK(agx_nir_opt_sink_phi_bcsel(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after sink_phi_bcsel");

   /* 6 arm bcsels + 6 32-bit phis collapse to 3 merge bcsels + 2 1-bit phis. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 3);
   unsigned wide_phis = 0, bool_phis = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_phi(phi, blk) {
         if (phi->def.bit_size == 1)
            bool_phis++;
         else
            wide_phis++;
      }
   }
   CHECK(wide_phis == 0);
   CHECK(bool_phis == 2);

   ralloc_free(b.shader);
}

static void
test_sink_phi_bcsel_in_loop_one_arm_skipped(void)
{
   /* Inside a loop, sinking one-arm bcsels out of a guarded branch moves
    * conditional selects onto every loop iteration (the pass-through arm's
    * hot path) and breaks loop-phi coalescing. Two-arm bcsels still sink
    * because both arms already evaluate selects. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "sink_phi_bcsel_in_loop_one_arm");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *alt0 = nir_iadd_imm(&b, gid, 10);
   nir_def *alt1 = nir_iadd_imm(&b, gid, 20);
   nir_def *alt2 = nir_iadd_imm(&b, gid, 30);

   nir_variable *v0 = nir_local_variable_create(b.impl, glsl_uint_type(), "v0");
   nir_variable *v1 = nir_local_variable_create(b.impl, glsl_uint_type(), "v1");
   nir_variable *v2 = nir_local_variable_create(b.impl, glsl_uint_type(), "v2");
   nir_variable *cnt = nir_local_variable_create(b.impl, glsl_uint_type(), "cnt");
   nir_store_var(&b, v0, gid, 1);
   nir_store_var(&b, v1, gid, 1);
   nir_store_var(&b, v2, gid, 1);
   nir_store_var(&b, cnt, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, cnt);
      nir_push_if(&b, nir_ige_imm(&b, i, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, i, 3), 0));
      {
         nir_def *c = nir_ieq_imm(&b, i, 4);
         nir_store_var(&b, v0, nir_bcsel(&b, c, alt0, nir_load_var(&b, v0)), 1);
         nir_store_var(&b, v1, nir_bcsel(&b, c, alt1, nir_load_var(&b, v1)), 1);
         nir_store_var(&b, v2, nir_bcsel(&b, c, alt2, nir_load_var(&b, v2)), 1);
      }
      nir_pop_if(&b, NULL);

      nir_store_var(&b, cnt, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_iadd(&b, nir_load_var(&b, v0),
                           nir_iadd(&b, nir_load_var(&b, v1), nir_load_var(&b, v2)));
   nir_store_global(&b, sum, base, .align_mul = 4, .write_mask = 1);

   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "before loop one-arm sink_phi_bcsel");
   CHECK(!agx_nir_opt_sink_phi_bcsel(b.shader));
   nir_validate_shader(b.shader, "after loop one-arm sink_phi_bcsel");

   ralloc_free(b.shader);
}

static void
test_agx3b_post_preamble_fragment_loop_pair_merge(void)
{
   /* Verify that AGX3B runs agx_nir_opt_tail_merge_loop_pair after preamble
    * formation on fragment shaders identically to AGX3C: the uniform-driven
    * post-loop ALU prefix in the then-arm exceeds the pre-preamble tail-merge
    * ALU cap until preamble formation lifts the uniform work, so merging the
    * dual-branch lighting loops depends on the post-preamble pass. */
   const enum agx_isa_encoding encs[2] = {
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
   };
   const enum agx_chip chips[2] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned e = 0; e < 2; ++e) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_post_preamble_loop_pair");
      b.shader->info.internal = false;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *ucond2 =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 12);

      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, fc, 0);
      nir_def *y = nir_channel(&b, fc, 1);
      nir_def *u_bias = nir_load_global_constant(&b, 1, 32, root, .align_mul = 4);
      nir_def *ext_a = nir_fadd(&b, x, u_bias);
      nir_def *ext_b = nir_fadd(&b, y, u_bias);
      nir_def *t_out, *e_out;

      nir_push_if(&b, ucond);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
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
         /* 8 ALU ops + 4 preamble loads = 12 prefix instrs: exceeds
          * pre-preamble TAIL_MERGE_MAX_HOIST_PREFIX (8) and merges only via
          * post-preamble agx_nir_opt_tail_merge_loop_pair (budget 8 + 4).
          * A memory load keeps the inner if intact across peephole_select. */
         nir_def *factor = ext_a;
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *p_k = nir_load_preamble(&b, 1, 32, .base = 14 + 2 * k);
            factor = nir_fmax(&b, factor, p_k);
            factor = nir_fmin(&b, factor, y);
         }
         nir_def *t_ld = nir_load_global(&b, 1, 32, base, .align_mul = 4);
         nt = nir_fmul(&b, nir_fadd(&b, after_loop, t_ld), factor);
         nir_push_else(&b, NULL);
         ne = nir_fadd(&b, after_loop, ext_a);
         nir_pop_if(&b, NULL);
         t_out = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p1, *p2;
         nir_push_if(&b, ucond2);
         p1 = nir_fadd_imm(&b, x, 5.0f);
         nir_push_else(&b, NULL);
         p2 = nir_fadd_imm(&b, x, 7.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, p1, p2);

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
         nir_def *e_ld = nir_load_global(&b, 1, 32, base, .align_mul = 4);
         nt = nir_fmul(&b, nir_fadd(&b, after_loop, e_ld), ext_b);
         nir_push_else(&b, NULL);
         ne = nir_fadd(&b, after_loop, ext_b);
         nir_pop_if(&b, NULL);
         e_out = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *out = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      if (encs[e] == AGX_ISA_ENCODING_AGX3B)
         agx_preprocess_nir_g17p(b.shader);
      else
         agx_preprocess_nir_m5_chip(b.shader, chips[e]);

      nir_shader *nopre_clone = nir_shader_clone(NULL, b.shader);

      struct agx_shader_key key = {0};
      key.dev.encoding = encs[e];
      key.dev.chip = chips[e];
      key.reserved_preamble = 24;
      key.has_scratch = true;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(part.info.has_preamble);
      CHECK(part.info.stats.loops == 1);

      /* Without a preamble, post-preamble agx_nir_opt_tail_merge_loop_pair is
       * skipped and the two loops remain separate. */
      struct agx_shader_key nopre_key = key;
      nopre_key.no_preamble = true;
      struct agx_shader_part nopre_part = {0};
      bool nopre_ok = agx_compile_shader_nir(nopre_clone, &nopre_key, &nopre_part);
      CHECK(nopre_ok);
      CHECK(nopre_part.binary != NULL);
      CHECK(nopre_part.info.stats.loops == 2);

      free(nopre_part.binary);
      ralloc_free(nopre_clone);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

static bool
all_tex_src_are_const(const nir_shader *s, nir_tex_src_type st)
{
   unsigned seen = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int idx = nir_tex_instr_src_index(tex, st);
            if (idx < 0 || !nir_src_is_const(tex->src[idx].src))
               return false;
            seen++;
         }
      }
   }
   return seen > 0;
}

enum tm_b2_case {
   TM_B2_DIFF_CONST,
   TM_B2_CONST_AND_RUNTIME,
   TM_B2_RUNTIME_DIFF_CONST_LOD,
   TM_B2_DIFF_CONST_OFFSET,
   TM_B2_SAME_CONST,
};

static void
test_tex_backend2_const_preservation(enum tm_b2_case tc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_tex_backend2");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *dyn_b2_1c = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *dyn_b2_2c = nir_load_preamble(&b, 2, 32, .base = 10);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *coord = nir_vec2(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)),
                             nir_u2f32(&b, nir_channel(&b, gid, 1)));

   nir_def *t_res, *e_res;
   nir_push_if(&b, ucond);
   {
      nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
      t->op = nir_texop_txl;
      t->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t->dest_type = nir_type_float32;
      t->coord_components = 2;
      t->src[0] = nir_tex_src_for_ssa(
         tc == TM_B2_DIFF_CONST_OFFSET ? nir_tex_src_coord : nir_tex_src_backend1,
         coord);
      t->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(&b, 0.0f));
      t->src[2] = nir_tex_src_for_ssa(
         tc == TM_B2_DIFF_CONST_OFFSET ? nir_tex_src_offset : nir_tex_src_backend2,
         tc == TM_B2_RUNTIME_DIFF_CONST_LOD ? dyn_b2_2c :
         tc == TM_B2_DIFF_CONST_OFFSET      ? nir_imm_ivec2(&b, -1, 0)
                                            : nir_imm_int(&b, 0x0f));
      t->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
      nir_def_init(&t->instr, &t->def, 4, 32);
      nir_builder_instr_insert(&b, &t->instr);
      t_res = emit_alu_chain(&b, nir_channel(&b, &t->def, 0), 12,
                             nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
      t->op = nir_texop_txl;
      t->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t->dest_type = nir_type_float32;
      t->coord_components = 2;
      t->src[0] = nir_tex_src_for_ssa(
         tc == TM_B2_DIFF_CONST_OFFSET ? nir_tex_src_coord : nir_tex_src_backend1,
         coord);
      t->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_lod,
         nir_imm_float16(&b, tc == TM_B2_RUNTIME_DIFF_CONST_LOD ? 1.0f : 0.0f));
      t->src[2] = nir_tex_src_for_ssa(
         tc == TM_B2_DIFF_CONST_OFFSET ? nir_tex_src_offset : nir_tex_src_backend2,
         tc == TM_B2_DIFF_CONST             ? nir_imm_int(&b, 0x01) :
         tc == TM_B2_CONST_AND_RUNTIME      ? dyn_b2_1c :
         tc == TM_B2_RUNTIME_DIFF_CONST_LOD ? dyn_b2_2c :
         tc == TM_B2_DIFF_CONST_OFFSET      ? nir_imm_ivec2(&b, 1, 0)
                                            : nir_imm_int(&b, 0x0f));
      t->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
      nir_def_init(&t->instr, &t->def, 4, 32);
      nir_builder_instr_insert(&b, &t->instr);
      e_res = emit_alu_chain(&b, nir_channel(&b, &t->def, 0), 12,
                             nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *out = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "before tex_backend2 tail merge");
   bool progress = agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after tex_backend2 tail merge");

   /* With 12 trailing ALU ops (< TAIL_MERGE_MIN_INSTRS=24), the suffix is
    * only eligible to tail-merge when the texture itself can be merged. */
   if (tc == TM_B2_SAME_CONST) {
      CHECK(progress);
      CHECK(count_tex_instrs(b.shader) == 1);
      CHECK(all_tex_src_are_const(b.shader, nir_tex_src_backend2));
   } else {
      CHECK(!progress);
      CHECK(count_tex_instrs(b.shader) == 2);
      if (tc == TM_B2_DIFF_CONST)
         CHECK(all_tex_src_are_const(b.shader, nir_tex_src_backend2));
      else if (tc == TM_B2_DIFF_CONST_OFFSET)
         CHECK(all_tex_src_are_const(b.shader, nir_tex_src_offset));
      else if (tc == TM_B2_RUNTIME_DIFF_CONST_LOD)
         CHECK(all_tex_src_are_const(b.shader, nir_tex_src_lod));
   }

   ralloc_free(b.shader);
}

static void
test_const_only_alu_slot_not_merged_with_phi(void)
{
   for (unsigned same = 0; same < 2; ++same) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_const_alu_slot");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *off = nir_iand_imm(&b, nir_channel(&b, gid, 1), 15);

      nir_def *t_res, *e_res;
      nir_push_if(&b, ucond);
      {
         nir_def *v = nir_ubitfield_extract(&b, x, off, nir_imm_int(&b, 8));
         t_res = emit_alu_chain(&b, nir_u2f32(&b, v), 24, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = nir_ubitfield_extract(
            &b, x, off, nir_imm_int(&b, same ? 8 : 16));
         e_res = emit_alu_chain(&b, nir_u2f32(&b, v), 24, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *out = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "before const alu tail merge");
      bool progress = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after const alu tail merge");

      CHECK(progress);
      CHECK(count_alu_op(b.shader, nir_op_ubitfield_extract) == (same ? 1u : 2u));
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_ubitfield_extract) {
                  CHECK(nir_src_is_const(nir_instr_as_alu(instr)->src[2].src));
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

/* Exercise the shared verify_instr_pair() matcher through
 * agx_nir_opt_tail_merge_loop_pair(): an equal-width ubitfield_extract
 * preceding an otherwise identical loop in each arm merges both the extract
 * and the loop (1 extract, 1 loop), while an unequal-width ubitfield_extract
 * keeps both extracts with immediate widths and feeds a boundary phi into 1
 * merged loop. Both cases must keep width immediate through AGX3B packing. */
static void
test_loop_pair_ubitfield_extract_const_width(void)
{
   for (unsigned same = 0; same < 2; ++same) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         same ? "loop_pair_ubfe_same_w" : "loop_pair_ubfe_diff_w");
      b.shader->info.internal = false;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *off = nir_iand_imm(&b, nir_channel(&b, gid, 1), 15);

      nir_def *t_out, *e_out;
      nir_push_if(&b, ucond);
      {
         nir_def *v = nir_ubitfield_extract(&b, x, off, nir_imm_int(&b, 8));
         nir_variable *acc_var =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc_t");
         nir_variable *i_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i_t");
         nir_store_var(&b, acc_var, nir_u2f32(&b, v), 1);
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
         t_out = nir_load_var(&b, acc_var);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = nir_ubitfield_extract(
            &b, x, off, nir_imm_int(&b, same ? 8 : 16));
         nir_variable *acc_var =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc_e");
         nir_variable *i_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i_e");
         nir_store_var(&b, acc_var, nir_u2f32(&b, v), 1);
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
         e_out = nir_load_var(&b, acc_var);
      }
      nir_pop_if(&b, NULL);

      nir_def *out = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);

      nir_shader *e2e = nir_shader_clone(NULL, b.shader);

      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "before loop pair ubfe merge");
      CHECK(count_loops(b.shader) == 2u);
      CHECK(count_alu_op(b.shader, nir_op_ubitfield_extract) == 2u);
      bool progress = agx_nir_opt_tail_merge_loop_pair(b.shader);
      nir_validate_shader(b.shader, "after loop pair ubfe merge");

      CHECK(progress);
      CHECK(count_loops(b.shader) == 1u);
      CHECK(count_alu_op(b.shader, nir_op_ubitfield_extract) ==
            (same ? 1u : 2u));
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_ubitfield_extract) {
                  CHECK(nir_src_is_const(nir_instr_as_alu(instr)->src[2].src));
               }
            }
         }
      }
      ralloc_free(b.shader);

      /* Full AGX3B compile/pack verifies widths stay immediate through packing
       * and the loop pair remains merged in the final binary. */
      agx_preprocess_nir_g17p(e2e);
      struct agx_shader_key key = {0};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 24;
      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(e2e, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(part.info.stats.loops == 1u);
      free(part.binary);
      ralloc_free(e2e);
   }
}

/* End-to-end AGX3B compile/pack of an if/else with differing constant txd
 * offsets lowered into nir_tex_src_backend2: without preserving constant
 * backend2 in tail_merge_if, the merged txd receives a boundary phi and
 * agx3_pack_binary declines the resulting non-constant 1-component offset. */
static void
test_e2e_agx3b_tail_merge_differing_const_offset_txd_compiles(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_e2e_txd_offset");
   b.shader->info.internal = false;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *coord = nir_vec2(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)),
                             nir_u2f32(&b, nir_channel(&b, gid, 1)));
   nir_def *ddx = nir_vec2(&b, nir_imm_float(&b, 0.01f), nir_imm_float(&b, 0.0f));
   nir_def *ddy = nir_vec2(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.01f));

   nir_def *t_res, *e_res;
   nir_push_if(&b, ucond);
   {
      nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
      t->op = nir_texop_txd;
      t->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t->dest_type = nir_type_float32;
      t->coord_components = 2;
      t->texture_index = 0;
      t->sampler_index = 0;
      t->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      t->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx);
      t->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy);
      t->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, -1, 0));
      nir_def_init(&t->instr, &t->def, 4, 32);
      nir_builder_instr_insert(&b, &t->instr);
      t_res = emit_alu_chain(&b, nir_channel(&b, &t->def, 0), 12,
                             nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
      t->op = nir_texop_txd;
      t->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t->dest_type = nir_type_float32;
      t->coord_components = 2;
      t->texture_index = 0;
      t->sampler_index = 0;
      t->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      t->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx);
      t->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy);
      t->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, 1, 0));
      nir_def_init(&t->instr, &t->def, 4, 32);
      nir_builder_instr_insert(&b, &t->instr);
      e_res = emit_alu_chain(&b, nir_channel(&b, &t->def, 0), 12,
                             nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *out = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   agx_nir_lower_texture_for_generation(b.shader, 9);
   agx_preprocess_nir_g17p(b.shader);

   struct agx_shader_key key = {0};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.reserved_preamble = 24;

   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(ok);
   CHECK(part.binary != NULL);
   free(part.binary);
   ralloc_free(b.shader);
}

static unsigned
count_ifs_in_cf_list(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         n += count_ifs_in_cf_list(&nif->then_list);
         n += count_ifs_in_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_cf_list(&loop->body);
         if (nir_loop_has_continue_construct(loop))
            n += count_ifs_in_cf_list(&loop->continue_list);
      }
   }
   return n;
}

static unsigned
count_top_level_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         n++;
   }
   return n;
}

/* Sequential empty-else ifs testing disjoint constant sets of the same scalar
 * fold right-to-left into a nested if/else tree when either >= 3 arms or
 * covered by an enclosing guard, unwrap the final guaranteed-true arm inside
 * an enclosing OR-set guard, handle all 3 mid-block buckets (sink to else_a,
 * sink after chain, hoist before chain), and unlock shared load hoisting
 * across all reconstructed switch arms. Also verify agx_nir_opt_tail_merge_if_ex
 * with normalize_switches=false leaves switch CF untouched until
 * agx_nir_opt_normalize_switch_cf runs. */
static void
test_nest_mutually_exclusive_ifs_and_enclosing_guard_unwrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nest_disjoint_ifs_guard");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *mat = nir_iand_imm(&b, lid, 0x1f);
   nir_def *idx = nir_ishl_imm(&b, lid, 2);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   /* Outer case 0: if (mat == 0) */
   nir_def *c0 = nir_ieq_imm(&b, mat, 0);
   nir_def *v0;
   nir_push_if(&b, c0);
   {
      nir_def *ld = nir_load_agx(
         &b, 1, 32, buf, idx, .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      v0 = nir_fadd_imm(&b, nir_u2f32(&b, ld), 0.5f);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *acc0 = nir_if_phi(&b, v0, zero);

   /* Outer case 1: if (mat == 1) */
   nir_def *c1 = nir_ieq_imm(&b, mat, 1);
   nir_def *v1;
   nir_push_if(&b, c1);
   {
      nir_def *ld = nir_load_agx(
         &b, 1, 32, buf, idx, .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      v1 = nir_fadd_imm(&b, nir_u2f32(&b, ld), 1.0f);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *acc = nir_if_phi(&b, v1, acc0);

   /* Mid block between outer ifs:
    * - mid_else_only (Bucket A): used only inside outer group 2
    * - mid_hoist (Bucket B-hoist): pure ALU used both in group 2 and after
    * - mid_sink (Bucket B-sink): pure ALU used only after outer group 2 */
   nir_def *mid_else_only = nir_iadd_imm(&b, idx, 16);
   nir_def *mid_hoist = nir_iadd_imm(&b, lid, 7);
   nir_def *mid_sink = nir_imul_imm(&b, lid, 3);

   nir_def *c2 = nir_ieq_imm(&b, mat, 2);
   nir_def *c3 = nir_ieq_imm(&b, mat, 3);
   nir_def *c9 = nir_ieq_imm(&b, mat, 9);
   nir_def *c23 = nir_bcsel(&b, c2, nir_imm_true(&b), c3);
   nir_def *c239 = nir_bcsel(&b, c9, nir_imm_true(&b), c23);

   /* Outer case 2: if (mat in {2, 3, 9}) containing 3 sequential empty-else
    * ifs covering the full guard set {2, 3, 9}. */
   nir_def *g2_out;
   nir_push_if(&b, c239);
   {
      nir_def *a2;
      nir_push_if(&b, c2);
      {
         nir_def *ld = nir_load_agx(
            &b, 1, 32, buf, mid_else_only, .format = PIPE_FORMAT_R32_UINT,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a2 = nir_fadd_imm(&b, nir_u2f32(&b, nir_iadd(&b, ld, mid_hoist)), 2.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, a2, acc);

      nir_def *a3;
      nir_push_if(&b, c3);
      {
         nir_def *ld = nir_load_agx(
            &b, 1, 32, buf, mid_else_only, .format = PIPE_FORMAT_R32_UINT,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a3 = nir_fmul_imm(&b, nir_u2f32(&b, nir_iadd(&b, ld, mid_hoist)), 3.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p3 = nir_if_phi(&b, a3, p2);

      nir_def *a9;
      nir_push_if(&b, c9);
      {
         nir_def *ld = nir_load_agx(
            &b, 1, 32, buf, mid_else_only, .format = PIPE_FORMAT_R32_UINT,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a9 = nir_fadd_imm(&b, nir_u2f32(&b, nir_iadd(&b, ld, mid_hoist)), 9.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      g2_out = nir_if_phi(&b, a9, p3);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *final_acc = nir_if_phi(&b, g2_out, acc);

   nir_def *res = nir_fadd(
      &b, final_acc, nir_u2f32(&b, nir_iadd(&b, mid_hoist, mid_sink)));
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before nest disjoint ifs");
   CHECK(count_top_level_ifs(b.shader) == 3);
   CHECK(count_ifs_in_cf_list(&b.impl->body) == 6);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 5);

   /* With normalize_switches=false, sequential switches remain untouched. */
   CHECK(!agx_nir_opt_tail_merge_if_ex(b.shader, false));
   CHECK(count_top_level_ifs(b.shader) == 3);
   CHECK(count_ifs_in_cf_list(&b.impl->body) == 6);

   CHECK(agx_nir_opt_normalize_switch_cf(b.shader));
   nir_validate_shader(b.shader, "after nest disjoint ifs");

   /* Outer 3 sequential ifs fold into 1 top-level if; inner 3rd if (mat == 9)
    * is unwrapped because {2, 3, 9} covers the enclosing guard -> 5 ifs total. */
   CHECK(count_top_level_ifs(b.shader) == 1);
   CHECK(count_ifs_in_cf_list(&b.impl->body) == 5);

   /* With the 3 inner arms now a real if/else tree, load hoisting collapses
    * all 3 duplicate inner loads into 1 (total 5 -> 3 loads). */
   nir_divergence_analysis(b.shader);
   CHECK(agx_nir_opt_hoist_if_loads(b.shader));
   nir_validate_shader(b.shader, "after hoist_if_loads on nested switch");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 3);

   ralloc_free(b.shader);
}

/* Negative tests for mutually-exclusive if nesting:
 *  - mode 0: overlapping constant sets inside covering guard
 *  - mode 1: differing switch variables inside covering guard
 *  - mode 2: execution barrier in arm inside covering guard
 *  - mode 3: side-effecting store in mid block inside covering guard
 *  - mode 4: uncovered 2-if disjoint pair (saves 0 branches, unlocks no hoist)
 *  - mode 5 (positive control): covered 2-if disjoint pair folds and unwraps */
static void
test_nest_mutually_exclusive_ifs_negatives(void)
{
   for (unsigned mode = 0; mode < 6; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "nest_disjoint_neg");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *mat1 = nir_iand_imm(&b, lid, 0xf);
      nir_def *mat2 = nir_ishr_imm(&b, lid, 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c1 = nir_ieq_imm(&b, mat1, 1);
      nir_def *c2 = nir_ieq_imm(&b, mat1, 2);
      nir_def *c3 = nir_ieq_imm(&b, mat1, 3);
      nir_def *ca = (mode == 0) ? nir_ior(&b, c1, c2) : c1;
      nir_def *cb;
      if (mode == 0) {
         /* Overlapping set {2, 3} with {1, 2}. */
         cb = nir_ior(&b, c2, c3);
      } else if (mode == 1) {
         /* Differing switch variable mat2 != mat1. */
         cb = nir_ieq_imm(&b, mat2, 2);
      } else {
         cb = c2;
      }

      bool wrap_guard = (mode != 4);
      nir_def *guard = (mode == 0) ? nir_ior(&b, nir_ior(&b, c1, c2), c3)
                                   : nir_ior(&b, c1, c2);

      nir_def *inner_out = NULL;
      if (wrap_guard)
         nir_push_if(&b, guard);

      nir_def *t1;
      nir_push_if(&b, ca);
      {
         if (mode == 2)
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP);
         t1 = nir_fadd_imm(&b, nir_u2f32(&b, lid), 1.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, t1, zero);

      if (mode == 3) {
         /* Non-movable side-effecting store in mid block. */
         nir_store_global(&b, p1, base, .write_mask = 0x1, .align_mul = 4);
      }

      nir_def *t2;
      nir_push_if(&b, cb);
      {
         t2 = nir_fadd_imm(&b, nir_u2f32(&b, lid), 2.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, t2, p1);

      if (wrap_guard) {
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         inner_out = nir_if_phi(&b, p2, zero);
      } else {
         inner_out = p2;
      }

      nir_store_global(&b, inner_out, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before nest negative");
      if (mode == 5) {
         CHECK(count_ifs_in_cf_list(&b.impl->body) == 3);
         CHECK(agx_nir_opt_tail_merge_if(b.shader));
         CHECK(count_ifs_in_cf_list(&b.impl->body) == 2);
      } else {
         unsigned ifs_before = count_ifs_in_cf_list(&b.impl->body);
         CHECK(!agx_nir_opt_tail_merge_if(b.shader));
         CHECK(count_ifs_in_cf_list(&b.impl->body) == ifs_before);
      }
      nir_validate_shader(b.shader, "after nest negative");
      ralloc_free(b.shader);
   }
}

static nir_def *
emit_large_arm_with_common_load(nir_builder *b, nir_def *buf, nir_def *idx,
                                nir_def *x, float scale)
{
   nir_def *ld = nir_load_agx(
      b, 1, 32, buf, idx, .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);
   nir_def *v = nir_fmul_imm(b, nir_fadd(b, nir_u2f32(b, ld), x), scale);
   /* Emit >= 130 distinct non-const instructions (unique per-arm scale so
    * tail-merge doesn't collapse arms before rotation check). */
   for (unsigned i = 0; i < 130; i++)
      v = nir_fadd_imm(b, v, scale + 0.001f * (float)i);
   return v;
}

/* Multi-level binary switch tree (ult 23 -> ult 18 -> ult 16 -> ieq 14) with a
 * tiny outlier leaf (14) and large sibling arms: the tiny leaf bubbles all 3
 * levels to the root, sinks single-use outer compares out of the small arm,
 * and allows load hoisting across all remaining large arms (3 -> 1 load). */
static void
test_hoist_trivial_switch_arm_bubbles_to_root(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hoist_trivial_switch_arm");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *key = nir_iand_imm(&b, lid, 0x1f);
   nir_def *idx = nir_ishl_imm(&b, lid, 2);
   nir_def *x = nir_u2f32(&b, lid);

   nir_def *a_lt23, *a_ge23;
   nir_push_if(&b, nir_ult_imm(&b, key, 23));
   {
      nir_def *a_lt18, *a_ge18;
      nir_push_if(&b, nir_ult_imm(&b, key, 18));
      {
         nir_def *a_lt16, *a_ge16;
         nir_push_if(&b, nir_ult_imm(&b, key, 16));
         {
            nir_def *a_14, *a_15;
            nir_push_if(&b, nir_ieq_imm(&b, key, 14));
            {
               a_14 = nir_fadd_imm(&b, nir_fmul_imm(&b, x, 0.5f), 1.0f);
            }
            nir_push_else(&b, NULL);
            {
               a_15 = emit_large_arm_with_common_load(&b, buf, idx, x, 1.1f);
            }
            nir_pop_if(&b, NULL);
            a_lt16 = nir_if_phi(&b, a_14, a_15);
         }
         nir_push_else(&b, NULL);
         {
            a_ge16 = emit_large_arm_with_common_load(&b, buf, idx, x, 2.2f);
         }
         nir_pop_if(&b, NULL);
         a_lt18 = nir_if_phi(&b, a_lt16, a_ge16);
      }
      nir_push_else(&b, NULL);
      {
         a_ge18 = emit_large_arm_with_common_load(&b, buf, idx, x, 3.3f);
      }
      nir_pop_if(&b, NULL);
      a_lt23 = nir_if_phi(&b, a_lt18, a_ge18);
   }
   nir_push_else(&b, NULL);
   {
      a_ge23 = emit_large_arm_with_common_load(&b, buf, idx, x, 4.4f);
   }
   nir_pop_if(&b, NULL);
   nir_def *out = nir_if_phi(&b, a_lt23, a_ge23);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before hoist trivial switch arm");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 4);

   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after hoist trivial switch arm");

   /* Root if must now be ieq(key, 14), with all 3 ult branches inside else. */
   nir_if *root_if = NULL;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if) {
         root_if = nir_cf_node_as_if(node);
         break;
      }
   }
   CHECK(root_if != NULL);
   nir_instr *rc = nir_def_instr(root_if->condition.ssa);
   CHECK(rc->type == nir_instr_type_alu &&
         nir_instr_as_alu(rc)->op == nir_op_ieq);
   CHECK(count_ifs_in_cf_list(&root_if->then_list) == 0);
   CHECK(count_ifs_in_cf_list(&root_if->else_list) == 3);

   /* Now all 4 large arms (15, 16..17, 18..22, >=23) form a clean switch tree
    * so agx_nir_opt_hoist_if_loads collapses all 4 duplicate loads into 1! */
   nir_divergence_analysis(b.shader);
   CHECK(agx_nir_opt_hoist_if_loads(b.shader));
   nir_validate_shader(b.shader, "after hoist_if_loads post-rotation");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 1);

   ralloc_free(b.shader);
}

/* Reversed polarities: inner inside outer->else_list (uge domain) with SMALL
 * on inner->else_list (ine condition, so !ine == ieq(20) => uge(10)). Also
 * verify negative cases (non-implied imm, different var, non-phi post_inner)
 * are rejected. */
static void
test_hoist_trivial_switch_arm_symmetric_and_negatives(void)
{
   for (unsigned mode = 0; mode < 4; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "hoist_trivial_sym_neg");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *key = nir_iand_imm(&b, lid, 0x1f);
      nir_def *other_key = nir_ishr_imm(&b, lid, 5);
      nir_def *idx = nir_ishl_imm(&b, lid, 2);
      nir_def *x = nir_u2f32(&b, lid);

      nir_def *v_then, *v_else;
      nir_push_if(&b, nir_ult_imm(&b, key, 10));
      {
         v_then = emit_large_arm_with_common_load(&b, buf, idx, x, 1.5f);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *inner_cond;
         if (mode == 0 || mode == 3)
            inner_cond = nir_ine_imm(&b, key, 20); /* !cond => key==20 >= 10 */
         else if (mode == 1)
            inner_cond = nir_ine_imm(&b, key, 5);  /* !cond => key==5 < 10 (NOT implied!) */
         else
            inner_cond = nir_ine_imm(&b, other_key, 20); /* wrong var */

         nir_def *v_big1, *v_small;
         nir_push_if(&b, inner_cond);
         {
            v_big1 = emit_large_arm_with_common_load(&b, buf, idx, x, 2.5f);
         }
         nir_push_else(&b, NULL);
         {
            v_small = nir_fadd_imm(&b, x, 4.0f);
         }
         nir_pop_if(&b, NULL);
         v_else = nir_if_phi(&b, v_big1, v_small);
         if (mode == 3) {
            /* Non-phi instruction in post_inner blocks rotation. */
            v_else = nir_fadd_imm(&b, v_else, 7.0f);
         }
      }
      nir_pop_if(&b, NULL);
      nir_def *out = nir_if_phi(&b, v_then, v_else);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before sym/neg rotate");
      bool changed = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after sym/neg rotate");

      if (mode == 0) {
         CHECK(changed);
         nir_if *root_if = NULL;
         foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
            if (node->type == nir_cf_node_if) {
               root_if = nir_cf_node_as_if(node);
               break;
            }
         }
         CHECK(root_if != NULL);
         CHECK(nir_instr_as_alu(nir_def_instr(root_if->condition.ssa))->op ==
               nir_op_ine);
         CHECK(count_ifs_in_cf_list(&root_if->then_list) == 1);
         CHECK(count_ifs_in_cf_list(&root_if->else_list) == 0);
      } else {
         CHECK(!changed);
      }

      ralloc_free(b.shader);
   }
}

/* Bottom-up hoist_if_common_in_cf_list lets common pure ALU climb a 2-level
 * nested switch tree in a single agx_nir_opt_hoist_if_common_alu pass. */
static void
test_bottom_up_hoist_if_common_alu_climbs_switch_tree(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "hoist_common_alu_bottom_up");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, lid, 1), 0);
   nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, lid, 2), 0);
   nir_def *x = nir_u2f32(&b, lid);

   nir_def *v_t, *v_e;
   nir_push_if(&b, c1);
   {
      nir_def *h = emit_alu_chain(&b, x, 20, nir_fp_fast_math);
      v_t = nir_fadd_imm(&b, h, 1.0f);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v_et, *v_ee;
      nir_push_if(&b, c2);
      {
         nir_def *h = emit_alu_chain(&b, x, 20, nir_fp_fast_math);
         v_et = nir_fadd_imm(&b, h, 2.0f);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *h = emit_alu_chain(&b, x, 20, nir_fp_fast_math);
         v_ee = nir_fadd_imm(&b, h, 3.0f);
      }
      nir_pop_if(&b, NULL);
      v_e = nir_if_phi(&b, v_et, v_ee);
   }
   nir_pop_if(&b, NULL);
   nir_def *out = nir_if_phi(&b, v_t, v_e);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before bottom-up hoist common alu");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 60);

   CHECK(agx_nir_opt_hoist_if_common_alu(b.shader));
   nir_validate_shader(b.shader, "after bottom-up hoist common alu");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 20);

   ralloc_free(b.shader);
}

/* End-to-end AGX3B (G15S) compile of a sequential mutually-exclusive switch
 * under an enclosing OR-set guard, ensuring valid binary packing. */
static void
test_e2e_agx3b_g15s_switch_nesting_compiles(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_g15s_switch_nesting");
   b.shader->info.internal = false;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *mat = nir_iand_imm(&b, gid, 0xf);
   nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, gid, 2));
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *c2 = nir_ieq_imm(&b, mat, 2);
   nir_def *c3 = nir_ieq_imm(&b, mat, 3);
   nir_def *c4 = nir_ieq_imm(&b, mat, 4);
   nir_def *c234 = nir_bcsel(&b, c4, nir_imm_true(&b),
                             nir_bcsel(&b, c2, nir_imm_true(&b), c3));

   nir_def *g_out;
   nir_push_if(&b, c234);
   {
      nir_def *a2;
      nir_push_if(&b, c2);
      {
         nir_def *ld = nir_load_global(
            &b, 1, 32, nir_iadd(&b, buf, off),
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a2 = emit_alu_chain(&b, nir_u2f32(&b, ld), 8, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, a2, zero);

      nir_def *a3;
      nir_push_if(&b, c3);
      {
         nir_def *ld = nir_load_global(
            &b, 1, 32, nir_iadd(&b, buf, off),
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a3 = nir_fmul_imm(&b,
                           emit_alu_chain(&b, nir_u2f32(&b, ld), 8,
                                          nir_fp_fast_math),
                           2.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p3 = nir_if_phi(&b, a3, p2);

      nir_def *a4;
      nir_push_if(&b, c4);
      {
         nir_def *ld = nir_load_global(
            &b, 1, 32, nir_iadd(&b, buf, off),
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         a4 = nir_fadd_imm(&b,
                           emit_alu_chain(&b, nir_u2f32(&b, ld), 8,
                                          nir_fp_fast_math),
                           3.0f);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      g_out = nir_if_phi(&b, a4, p3);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *out = nir_if_phi(&b, g_out, zero);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G15S);

   struct agx_shader_key key = {0};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   key.dev.soft_fault = true;
   key.reserved_preamble = 24;

   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(ok);
   CHECK(part.binary != NULL);
   free(part.binary);
   ralloc_free(b.shader);
}

static nir_def *
emit_oct_pack_half(nir_builder *b, nir_def *v)
{
   nir_def *n = nir_fmul_imm(b, v, 0.25f);
   nir_def *b0 = nir_fadd_imm(b, n, 0.125f);
   nir_def *a = nir_fmul_imm(b, b0, 0.5f);
   nir_def *c = nir_fadd_imm(b, a, 0.5f);
   nir_def *cl = nir_fsat(b, c);
   nir_def *sc = nir_fmul_imm(b, cl, 4095.0f);
   nir_def *rd = nir_fadd_imm(b, sc, 0.5f);
   nir_def *u = nir_f2u32(b, rd);
   return nir_iand_imm(b, u, 0xfffu);
}

/* Interleaved / out-of-order pure-ALU DAG cones with 3-way associative `ior`
 * packing (`ior(x, ior(const, y<<12))` vs `ior(y<<12, ior(x, r<<24))`) must
 * canonicalize and tail-merge into after_if, without cross-subsidizing a 1-op
 * unrelated phi in the same if. */
static void
test_tail_merge_alu_dag_interleaved_and_3way_reassoc(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "tail_merge_alu_dag_3way");
   nir_def *inv = nir_load_local_invocation_index(&b);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, inv, 1), 0);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                          nir_imm_int(&b, 0));

   nir_def *t_pack, *e_pack, *t_alb, *e_alb;
   nir_push_if(&b, cond);
   {
      nir_def *fx = nir_u2f32(&b, nir_iadd_imm(&b, inv, 1));
      nir_def *fy = nir_u2f32(&b, nir_iadd_imm(&b, inv, 2));
      nir_def *px = emit_oct_pack_half(&b, fx);
      nir_def *py = nir_ishl_imm(&b, emit_oct_pack_half(&b, fy), 12);
      /* Interleaved unrelated albedo ALU + asymmetric store separating it from
       * the canonicalized tail cone so textual suffix walk stops before it. */
      nir_def *a0 = nir_iadd_imm(&b, inv, 7);
      nir_def *inner = nir_ior(&b, nir_imm_int(&b, 0x7f000000u), py);
      t_alb = nir_ior_imm(&b, a0, 0x100u);
      nir_store_global(&b, a0, nir_iadd_imm(&b, base, 16), .write_mask = 0x1,
                       .align_mul = 4);
      t_pack = nir_ior(&b, px, inner);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *fx = nir_u2f32(&b, nir_iadd_imm(&b, inv, 11));
      nir_def *fy = nir_u2f32(&b, nir_iadd_imm(&b, inv, 12));
      nir_def *r = nir_ishl_imm(&b, nir_iand_imm(&b, inv, 0xffu), 24);
      /* Compute fy branch first (reversed schedule vs then arm). */
      nir_def *py = nir_ishl_imm(&b, emit_oct_pack_half(&b, fy), 12);
      nir_def *px = emit_oct_pack_half(&b, fx);
      nir_def *a1 = nir_imul_imm(&b, inv, 3);
      /* Different associative parenthesization: ior(py, ior(px, r)). */
      nir_def *inner = nir_ior(&b, px, r);
      e_pack = nir_ior(&b, py, inner);
      /* Placed AFTER e_pack so textual suffix walk cannot see e_pack. */
      e_alb = nir_ior_imm(&b, a1, 0x200u);
   }
   nir_pop_if(&b, NULL);

   nir_def *p_pack = nir_if_phi(&b, t_pack, e_pack);
   nir_def *p_alb = nir_if_phi(&b, t_alb, e_alb);
   nir_store_global(&b, nir_ixor(&b, p_pack, p_alb), base, .write_mask = 0x1,
                    .align_mul = 4);

   unsigned f2u_before = count_alu_op(b.shader, nir_op_f2u32);
   CHECK(f2u_before == 4);

   bool progress = agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after tail_merge_alu_dag_3way");
   CHECK(progress);

   /* Both oct-pack halves (2x f2u32 per arm) collapse from 4 -> 2. */
   unsigned f2u_after = count_alu_op(b.shader, nir_op_f2u32);
   CHECK(f2u_after == 2);

   /* Unrelated 1-op albedo ior_imm must NOT be cross-subsidized/merged. */
   nir_if *nif = NULL;
   foreach_list_typed(nir_cf_node, cf, node,
                      &nir_shader_get_entrypoint(b.shader)->body) {
      if (cf->type == nir_cf_node_if) {
         nif = nir_cf_node_as_if(cf);
         break;
      }
   }
   CHECK(nif != NULL);
   unsigned alb_ior_in_arms = 0;
   nir_foreach_instr(instr, nir_if_last_then_block(nif)) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_ior)
         alb_ior_in_arms++;
   }
   nir_foreach_instr(instr, nir_if_last_else_block(nif)) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_ior)
         alb_ior_in_arms++;
   }
   CHECK(alb_ior_in_arms == 2);

   ralloc_free(b.shader);
}

/* Negative tests for DAG tail canonicalization:
 * 1) A matched node with an external use inside the arm is safely excluded.
 * 2) A cone that would add > 3 net extra boundary phis is rejected. */
static void
test_tail_merge_alu_dag_negatives(void)
{
   /* Case 1: external side-effect use inside then_last prevents sinking. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "tail_merge_alu_dag_ext_use");
      nir_def *inv = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, inv, 1), 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                             nir_imm_int(&b, 0));

      nir_def *t_v, *e_v;
      nir_push_if(&b, cond);
      {
         nir_def *x = nir_u2f32(&b, nir_iadd_imm(&b, inv, 1));
         nir_def *p = emit_oct_pack_half(&b, x);
         /* External use inside then_last stops p from being sunk. */
         nir_store_global(&b, p, base, .write_mask = 0x1, .align_mul = 4);
         t_v = nir_iadd_imm(&b, p, 1);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *x = nir_u2f32(&b, nir_iadd_imm(&b, inv, 9));
         nir_def *p = emit_oct_pack_half(&b, x);
         e_v = nir_iadd_imm(&b, p, 1);
      }
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, t_v, e_v);
      nir_store_global(&b, phi, nir_iadd_imm(&b, base, 4), .write_mask = 0x1,
                       .align_mul = 4);

      unsigned f2u_before = count_alu_op(b.shader, nir_op_f2u32);
      agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after tail_merge_alu_dag_ext_use");
      CHECK(count_alu_op(b.shader, nir_op_f2u32) == f2u_before);
      ralloc_free(b.shader);
   }

   /* Case 2: 5 distinct boundary inputs feeding 1 phi (+4 net phis > 3) is
    * rejected to avoid inflating live register pressure across the if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "tail_merge_alu_dag_too_many_bounds");
      nir_def *inv = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, inv, 1), 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                             nir_imm_int(&b, 0));

      nir_def *t_v, *e_v;
      nir_push_if(&b, cond);
      {
         nir_def *in[5];
         for (int i = 0; i < 5; i++)
            in[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4));
         nir_def *acc = nir_iadd(&b, nir_imul_imm(&b, in[0], 3),
                                 nir_imul_imm(&b, in[1], 5));
         acc = nir_iadd(&b, acc, nir_imul_imm(&b, in[2], 7));
         acc = nir_iadd(&b, acc, nir_imul_imm(&b, in[3], 11));
         t_v = nir_iadd(&b, acc, nir_imul_imm(&b, in[4], 13));
         nir_store_global(&b, in[0], nir_iadd_imm(&b, base, 64),
                          .write_mask = 0x1, .align_mul = 4);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *in[5];
         for (int i = 0; i < 5; i++)
            in[i] =
               nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 32 + i * 4));
         nir_def *acc = nir_iadd(&b, nir_imul_imm(&b, in[0], 3),
                                 nir_imul_imm(&b, in[1], 5));
         acc = nir_iadd(&b, acc, nir_imul_imm(&b, in[2], 7));
         acc = nir_iadd(&b, acc, nir_imul_imm(&b, in[3], 11));
         e_v = nir_iadd(&b, acc, nir_imul_imm(&b, in[4], 13));
      }
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, t_v, e_v);
      nir_store_global(&b, phi, nir_iadd_imm(&b, base, 80), .write_mask = 0x1,
                       .align_mul = 4);

      unsigned imul_before = count_alu_op(b.shader, nir_op_imul);
      CHECK(imul_before == 10);
      bool progress = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after tail_merge_alu_dag_too_many_bounds");
      CHECK(!progress);
      CHECK(count_alu_op(b.shader, nir_op_imul) == imul_before);
      ralloc_free(b.shader);
   }

   /* Case 3: uniform if saves zero dynamic ALU from pure-ALU DAG sinking while
    * risking extra boundary wait carriers and CF drains, so it is rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "tail_merge_alu_dag_uniform_if");
      nir_def *inv = nir_load_local_invocation_index(&b);
      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                             nir_imm_int(&b, 0));

      nir_def *t0, *t1, *e0, *e1;
      nir_push_if(&b, ucond);
      {
         nir_def *x0 = nir_u2f32(&b, nir_iadd_imm(&b, inv, 1));
         nir_def *x1 = nir_u2f32(&b, nir_iadd_imm(&b, inv, 2));
         t0 = emit_oct_pack_half(&b, x0);
         t1 = emit_oct_pack_half(&b, x1);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *x0 = nir_u2f32(&b, nir_iadd_imm(&b, inv, 10));
         nir_def *x1 = nir_u2f32(&b, nir_iadd_imm(&b, inv, 20));
         /* Reversed order so straight-line suffix match stops and only
          * try_tail_merge_alu_dags could sink the cones. */
         e1 = emit_oct_pack_half(&b, x1);
         e0 = emit_oct_pack_half(&b, x0);
      }
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, t0, e0);
      nir_def *p1 = nir_if_phi(&b, t1, e1);
      nir_store_global(&b, nir_iadd(&b, p0, p1), base, .write_mask = 0x1,
                       .align_mul = 4);

      unsigned f2u_before = count_alu_op(b.shader, nir_op_f2u32);
      CHECK(f2u_before == 4);
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after tail_merge_alu_dag_uniform_if");
      CHECK(count_alu_op(b.shader, nir_op_f2u32) == f2u_before);
      ralloc_free(b.shader);
   }
}

static unsigned
count_undefs(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_undef)
               n++;
         }
      }
   }
   return n;
}

/* Regression test for multi-merge resume_block handling in
 * try_tail_merge_alu_dags / tail_merge_cf_list:
 *  - Mode 0: two independent pure-ALU cones merged across iter=0 and iter=1
 *            on the same if/else (iter=1 unlinks iter=0's after_if block).
 *  - Mode 1: straight-line try_tail_merge_if suffix followed by a DAG cone
 *            merge on the same if/else (DAG merge unlinks suffix's after_if).
 *  - Mode 2: nested-CF try_tail_merge_if suffix (resume_block != after_if)
 *            followed by a DAG cone merge on the same if/else (must preserve
 *            the live post-nested-CF resume_block).
 * Every mode places a second mergeable if/else immediately after if1 so we
 * verify tail_merge_cf_list resumes cleanly without crashing or skipping it. */
static void
test_tail_merge_alu_dag_multi_merge_resume_block(void)
{
   for (unsigned mode = 0; mode < 3; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "tail_merge_multi_resume");
      nir_def *inv = nir_load_local_invocation_index(&b);
      nir_def *cond1 = nir_ine_imm(&b, nir_iand_imm(&b, inv, 1), 0);
      nir_def *cond2 = nir_ine_imm(&b, nir_iand_imm(&b, inv, 2), 0);
      nir_def *cond_in = nir_ine_imm(&b, nir_iand_imm(&b, inv, 4), 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                             nir_imm_int(&b, 0));
      nir_def *x = nir_u2f32(&b, inv);

      nir_def *t1, *e1, *t2, *e2, *td, *ed;
      nir_push_if(&b, cond1);
      {
         nir_def *a = nir_fadd_imm(&b, x, 1.0f);
         nir_def *c = nir_fadd_imm(&b, x, 2.0f);
         t1 = emit_alu_chain(&b, a, 26, nir_fp_fast_math);
         if (mode == 0) {
            t2 = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
            td = nir_iadd_imm(&b, inv, 11);
         } else if (mode == 1) {
            td = nir_iadd_imm(&b, inv, 11);
            t2 = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
         } else {
            td = nir_iadd_imm(&b, inv, 11);
            nir_def *nt, *ne;
            nir_push_if(&b, cond_in);
            {
               nt = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
            }
            nir_push_else(&b, NULL);
            {
               ne = nir_fadd_imm(&b, c, 5.0f);
            }
            nir_pop_if(&b, NULL);
            t2 = nir_fadd_imm(&b, nir_if_phi(&b, nt, ne), 3.0f);
         }
      }
      nir_push_else(&b, NULL);
      {
         nir_def *a = nir_fmul_imm(&b, x, 3.0f);
         nir_def *c = nir_fmul_imm(&b, x, 4.0f);
         if (mode == 0) {
            /* Reverse cone order vs then arm so straight-line match stops. */
            e2 = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
            e1 = emit_alu_chain(&b, a, 26, nir_fp_fast_math);
            ed = nir_imul_imm(&b, inv, 7);
         } else if (mode == 1) {
            e1 = emit_alu_chain(&b, a, 26, nir_fp_fast_math);
            ed = nir_imul_imm(&b, inv, 7);
            e2 = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
         } else {
            e1 = emit_alu_chain(&b, a, 26, nir_fp_fast_math);
            ed = nir_imul_imm(&b, inv, 7);
            nir_def *nt, *ne;
            nir_push_if(&b, cond_in);
            {
               nt = emit_alu_chain(&b, c, 26, nir_fp_fast_math);
            }
            nir_push_else(&b, NULL);
            {
               ne = nir_fadd_imm(&b, c, 5.0f);
            }
            nir_pop_if(&b, NULL);
            e2 = nir_fadd_imm(&b, nir_if_phi(&b, nt, ne), 3.0f);
         }
      }
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, t1, e1);
      nir_def *p2 = nir_if_phi(&b, t2, e2);
      nir_def *pd = nir_if_phi(&b, td, ed);

      /* Second top-level if immediately following if1: must be visited and
       * merged via the live resume_block returned for if1. */
      nir_def *t3, *e3;
      nir_push_if(&b, cond2);
      {
         t3 = emit_alu_chain(&b, nir_fadd_imm(&b, p1, 0.25f), 28,
                             nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         e3 = emit_alu_chain(&b, nir_fmul_imm(&b, p2, 0.75f), 28,
                             nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);
      nir_def *p3 = nir_if_phi(&b, t3, e3);

      nir_def *out = nir_fadd(&b, p3, nir_u2f32(&b, pd));
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before multi_merge_resume_block");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 160u);

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after multi_merge_resume_block");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 80u);

      ralloc_free(b.shader);
   }
}

/* Regression test: legal 1-src phis in the first block of a CF arm (which can
 * exist before nir_opt_remove_phis) must not be orphaned and turned into undef
 * by unwrap_always_true_empty_else_if or try_hoist_trivial_switch_arm. */
static void
test_switch_transforms_preserve_first_block_one_src_phi(void)
{
   /* Case 1: 1-src phi in first block of unwrap_always_true_empty_else_if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "unwrap_first_block_phi");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *mat = nir_iand_imm(&b, lid, 0xf);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c2 = nir_ieq_imm(&b, mat, 2);
      nir_def *c3 = nir_ieq_imm(&b, mat, 3);
      nir_def *c23 = nir_ior(&b, c2, c3);

      nir_def *g_out;
      nir_push_if(&b, c23);
      {
         nir_def *a2;
         nir_push_if(&b, c2);
         {
            a2 = nir_fadd_imm(&b, x, 2.0f);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p2 = nir_if_phi(&b, a2, zero);

         nir_def *a3;
         nir_if *if3 = nir_push_if(&b, c3);
         {
            nir_block *b_then = nir_if_first_then_block(if3);
            nir_block *pred =
               nir_cf_node_as_block(nir_cf_node_prev(&if3->cf_node));
            nir_phi_instr *one_phi = nir_phi_instr_create(b.shader);
            nir_def_init(&one_phi->instr, &one_phi->def, 1, 32);
            nir_phi_instr_add_src(one_phi, pred, x);
            nir_instr_insert(nir_before_block(b_then), &one_phi->instr);
            b.cursor = nir_after_instr(&one_phi->instr);
            a3 = nir_fadd_imm(&b, &one_phi->def, 3.0f);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         g_out = nir_if_phi(&b, a3, p2);
      }
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *out = nir_if_phi(&b, g_out, zero);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before unwrap 1-src phi");
      agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after unwrap 1-src phi");
      CHECK(count_undefs(b.shader) == 0u);
      ralloc_free(b.shader);
   }

   /* Case 2: 1-src phi in first block of small_list, big1_list, or big2_list
    * in try_hoist_trivial_switch_arm must decline rotation and emit 0 undefs. */
   for (unsigned arm = 0; arm < 3; arm++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "rotate_first_block_phi");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *key = nir_iand_imm(&b, lid, 0x1f);
      nir_def *idx = nir_ishl_imm(&b, lid, 2);
      nir_def *x = nir_u2f32(&b, lid);

      nir_def *v_then, *v_else;
      nir_if *outer = nir_push_if(&b, nir_ult_imm(&b, key, 16));
      {
         nir_def *v_small, *v_big1;
         nir_if *inner = nir_push_if(&b, nir_ieq_imm(&b, key, 14));
         {
            nir_def *in_x = x;
            if (arm == 0) {
               nir_block *blk = nir_if_first_then_block(inner);
               nir_block *pred =
                  nir_cf_node_as_block(nir_cf_node_prev(&inner->cf_node));
               nir_phi_instr *p = nir_phi_instr_create(b.shader);
               nir_def_init(&p->instr, &p->def, 1, 32);
               nir_phi_instr_add_src(p, pred, x);
               nir_instr_insert(nir_before_block(blk), &p->instr);
               b.cursor = nir_after_instr(&p->instr);
               in_x = &p->def;
            }
            v_small = nir_fadd_imm(&b, in_x, 1.0f);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *in_x = x;
            if (arm == 1) {
               nir_block *blk = nir_if_first_else_block(inner);
               nir_block *pred =
                  nir_cf_node_as_block(nir_cf_node_prev(&inner->cf_node));
               nir_phi_instr *p = nir_phi_instr_create(b.shader);
               nir_def_init(&p->instr, &p->def, 1, 32);
               nir_phi_instr_add_src(p, pred, x);
               nir_instr_insert(nir_before_block(blk), &p->instr);
               b.cursor = nir_after_instr(&p->instr);
               in_x = &p->def;
            }
            v_big1 = emit_large_arm_with_common_load(&b, buf, idx, in_x, 1.1f);
         }
         nir_pop_if(&b, NULL);
         v_then = nir_if_phi(&b, v_small, v_big1);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *in_x = x;
         if (arm == 2) {
            nir_block *blk = nir_if_first_else_block(outer);
            nir_block *pred =
               nir_cf_node_as_block(nir_cf_node_prev(&outer->cf_node));
            nir_phi_instr *p = nir_phi_instr_create(b.shader);
            nir_def_init(&p->instr, &p->def, 1, 32);
            nir_phi_instr_add_src(p, pred, x);
            nir_instr_insert(nir_before_block(blk), &p->instr);
            b.cursor = nir_after_instr(&p->instr);
            in_x = &p->def;
         }
         v_else = emit_large_arm_with_common_load(&b, buf, idx, in_x, 2.2f);
      }
      nir_pop_if(&b, NULL);
      nir_def *out = nir_if_phi(&b, v_then, v_else);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before rotate 1-src phi");
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after rotate 1-src phi");
      CHECK(count_undefs(b.shader) == 0u);
      ralloc_free(b.shader);
   }
}

/* Regression test: when pure-ALU DAG canonicalization (including 3-way root
 * reassociation and commutative operand swaps) fails to reach try_tail_merge_if
 * profitability across two below-threshold cones, all temporary IR mutations
 * must roll back cleanly so nir_metadata_all stays valid and rerunning is
 * idempotent. */
static void
test_tail_merge_alu_dag_failed_cone_rollback_and_idempotency(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_dag_rollback");
   nir_def *inv = nir_load_local_invocation_index(&b);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, inv, 1), 0);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_imm_int(&b, 0x10000),
                                          nir_imm_int(&b, 0));

   nir_def *t1, *e1, *t2, *e2, *td, *ed;
   nir_if *nif = nir_push_if(&b, cond);
   {
      /* Cone 1: 10 ops with 3-way associative ior root. */
      nir_def *px = nir_iand_imm(&b, nir_ishr_imm(&b, nir_iadd_imm(&b, inv, 1), 1), 0xffu);
      nir_def *py = nir_ishl_imm(&b, nir_iand_imm(&b, nir_iadd_imm(&b, inv, 2), 0xffu), 8);
      nir_def *inner = nir_ior(&b, nir_imm_int(&b, 0x7f000000u), py);
      t1 = nir_ior(&b, px, inner);
      /* Cone 2: 8 ops, combined with cone 1 still < TAIL_MERGE_MIN_INSTRS (24). */
      nir_def *v = nir_u2f32(&b, nir_iadd_imm(&b, inv, 3));
      t2 = emit_alu_chain(&b, v, 6, nir_fp_fast_math);
      td = nir_iadd_imm(&b, inv, 5);
   }
   nir_push_else(&b, NULL);
   {
      /* Reversed cone order + different 3-way ior parenthesization. */
      nir_def *v = nir_u2f32(&b, nir_imul_imm(&b, inv, 3));
      e2 = emit_alu_chain(&b, v, 6, nir_fp_fast_math);
      nir_def *py = nir_ishl_imm(&b, nir_iand_imm(&b, nir_iadd_imm(&b, inv, 12), 0xffu), 8);
      nir_def *px = nir_iand_imm(&b, nir_ishr_imm(&b, nir_iadd_imm(&b, inv, 11), 1), 0xffu);
      nir_def *r = nir_ishl_imm(&b, nir_iand_imm(&b, inv, 0xffu), 16);
      nir_def *inner = nir_ior(&b, px, r);
      e1 = nir_ior(&b, py, inner);
      ed = nir_imul_imm(&b, inv, 9);
   }
   nir_pop_if(&b, NULL);

   nir_def *p1 = nir_if_phi(&b, t1, e1);
   nir_def *p2 = nir_if_phi(&b, t2, e2);
   nir_def *pd = nir_if_phi(&b, td, ed);
   nir_store_global(&b, nir_iadd(&b, nir_ixor(&b, p1, pd), nir_f2u32(&b, p2)),
                    base, .write_mask = 0x1, .align_mul = 4);

   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   nir_instr *snap_t[128], *snap_e[128];
   unsigned nt = 0, ne = 0;
   nir_foreach_instr(instr, then_last) {
      CHECK(nt < ARRAY_SIZE(snap_t));
      snap_t[nt++] = instr;
   }
   nir_foreach_instr(instr, else_last) {
      CHECK(ne < ARRAY_SIZE(snap_e));
      snap_e[ne++] = instr;
   }
   nir_alu_instr *root_e = nir_instr_as_alu(nir_def_instr(e1));
   nir_def *root_e_s0 = root_e->src[0].src.ssa;
   nir_def *root_e_s1 = root_e->src[1].src.ssa;

   nir_metadata_require(b.impl, nir_metadata_block_index |
                                   nir_metadata_instr_index |
                                   nir_metadata_live_defs);
   nir_validate_shader(b.shader, "before failed cone rollback");

   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after failed cone rollback");

   /* Exact instruction order and root operands must be preserved. */
   unsigned idx = 0;
   nir_foreach_instr(instr, then_last) {
      CHECK(idx < nt && snap_t[idx] == instr);
      idx++;
   }
   CHECK(idx == nt);
   idx = 0;
   nir_foreach_instr(instr, else_last) {
      CHECK(idx < ne && snap_e[idx] == instr);
      idx++;
   }
   CHECK(idx == ne);
   CHECK(root_e->src[0].src.ssa == root_e_s0);
   CHECK(root_e->src[1].src.ssa == root_e_s1);

   /* Second run must also cleanly return false. */
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after second run rollback");
   ralloc_free(b.shader);
}

/* Regression test: small sequential material checks (like CP2077 deferred
 * lighting FS `if (mat == 1); if (mat == 5); if (mat == 0)` with preamble
 * loads + frcp, individually <= AGX_EXPENSIVE_FLATTEN_LIMIT=24 but combined
 * > 24, as well as uniform switches with <= 4 loads per arm) must flatten
 * cleanly via peephole_select / flatten_loads before
 * agx_nir_opt_normalize_switch_cf runs. */
static void
test_e2e_agx3b_g15s_small_switch_flattens_before_nesting(void)
{
   /* Subcase 1: divergent 3-arm switch with 30 ops per arm (individually
    * <= peephole_select limit=64, combined > 90 > 64). Premature switch
    * nesting would block peephole_select from flattening the outer arms. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "e2e_g15s_small_switch_peephole");
      b.shader->info.internal = false;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *mat = nir_iand_imm(&b, gid, 0x7);
      nir_def *x = nir_u2f32(&b, gid);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *p = zero;
      const unsigned cases[3] = {1, 5, 0};
      for (unsigned i = 0; i < 3; i++) {
         nir_def *arm_v;
         nir_push_if(&b, nir_ieq_imm(&b, mat, cases[i]));
         {
            nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 4 + i * 4);
            nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 6 + i * 4);
            nir_def *r = nir_fmul(&b, nir_fadd(&b, x, u0), nir_frcp(&b, u1));
            arm_v = emit_alu_chain(&b, r, 30, nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         p = nir_if_phi(&b, arm_v, p);
      }

      nir_store_global(&b, p, base, .write_mask = 0x1, .align_mul = 4);

      agx_preprocess_nir_native(b.shader, AGX_CHIP_G15S);

      struct agx_shader_key key = {0};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15S;
      key.dev.soft_fault = true;
      key.reserved_preamble = 24;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(count_ifs_in_cf_list(&nir_shader_get_entrypoint(b.shader)->body) ==
            0);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Subcase 2: uniform 3-arm switch with 3 loads per arm (individually <= 4
    * loads for agx_nir_opt_flatten_loads, combined 9 > 4). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "e2e_g15s_small_uniform_switch_flatten");
      b.shader->info.internal = false;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ubo = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *umode = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *x = nir_u2f32(&b, gid);
      nir_def *p = nir_imm_float(&b, 0.0f);

      for (unsigned i = 0; i < 3; i++) {
         nir_def *arm_v;
         nir_push_if(&b, nir_ieq_imm(&b, umode, i));
         {
            /* Non-contiguous offsets (stride 16) so loads do not vectorize. */
            nir_def *l0 = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, ubo, i * 64 + 0),
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                         ACCESS_CAN_SPECULATE);
            nir_def *l1 = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, ubo, i * 64 + 16),
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                         ACCESS_CAN_SPECULATE);
            nir_def *l2 = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, ubo, i * 64 + 32),
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                         ACCESS_CAN_SPECULATE);
            arm_v = nir_fadd(&b, nir_fmul(&b, x, l0), nir_fadd(&b, l1, l2));
         }
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         p = nir_if_phi(&b, arm_v, p);
      }

      nir_store_global(&b, p, base, .write_mask = 0x1, .align_mul = 4);

      agx_preprocess_nir_native(b.shader, AGX_CHIP_G15S);

      struct agx_shader_key key = {0};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15S;
      key.dev.soft_fault = true;
      key.reserved_preamble = 24;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(count_ifs_in_cf_list(&nir_shader_get_entrypoint(b.shader)->body) ==
            0);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Regression test: deferring agx_nir_opt_normalize_switch_cf until after
 * agx_nir_opt_guard_chains preserves guard_chains's combined fast-path OR
 * guard (`if (mat in {4, 3, 1})`) AND lets switch normalization unwrap the
 * final guaranteed-true arm inside that guard. */
static void
test_e2e_agx3b_g15s_switch_norm_preserves_guard_chains(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "e2e_g15s_switch_guard_chains");
   b.shader->info.internal = false;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *mat = nir_iand_imm(&b, gid, 0xf);
   nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, gid, 2));
   nir_def *x = nir_u2f32(&b, gid);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   /* 3 sequential expensive divergent empty-else material checks (2 divergent
    * loads + ALU per arm so peephole_select and flatten_loads keep them,
    * <= 64 ops each so guard_chains coalesces them under a combined fast-path
    * guard and hoists the trailing independent load). */
   nir_def *v4;
   nir_push_if(&b, nir_ieq_imm(&b, mat, 4));
   {
      nir_def *l0 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 16),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      nir_def *l1 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 48),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      v4 = emit_alu_chain(
         &b, nir_fadd(&b, x, nir_u2f32(&b, nir_iadd(&b, l0, l1))), 14,
         nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p4 = nir_if_phi(&b, v4, zero);

   nir_def *v3;
   nir_push_if(&b, nir_ieq_imm(&b, mat, 3));
   {
      nir_def *l0 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 80),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      nir_def *l1 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 112),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      v3 = emit_alu_chain(
         &b, nir_fmul(&b, x, nir_u2f32(&b, nir_iadd(&b, l0, l1))), 14,
         nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p3 = nir_if_phi(&b, v3, p4);

   nir_def *v1;
   nir_push_if(&b, nir_ieq_imm(&b, mat, 1));
   {
      nir_def *l0 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 144),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      nir_def *l1 = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, buf, off), 176),
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                   ACCESS_CAN_SPECULATE);
      v1 = emit_alu_chain(
         &b, nir_fadd(&b, nir_fadd_imm(&b, x, 2.5f),
                      nir_u2f32(&b, nir_iadd(&b, l0, l1))),
         14, nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, v1, p3);

   /* Independent post-dominating load after the material switch. */
   nir_def *post_ld = nir_load_global(
      &b, 1, 32, nir_iadd(&b, buf, off),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);
   nir_def *out = nir_fadd(&b, p1, nir_u2f32(&b, post_ld));
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G15S);

   struct agx_shader_key key = {0};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   key.dev.soft_fault = true;
   key.reserved_preamble = 24;

   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   CHECK(ok);
   CHECK(part.binary != NULL);

   /* Deferring switch normalization until after guard_chains lets guard_chains
    * coalesce {mat == 3, mat == 1} under an empty-else fast-path OR guard,
    * lets post-guard_chains switch normalization unwrap mat == 1 inside that
    * guard into a non-empty else arm, and leaves the outer uncovered 2-if pair
    * (`if (mat == 4); if (mat in {3, 1})`) flat (2 top-level ifs, 3 total ifs,
    * zero nested else ifs on either top-level if). Before the fix, premature
    * switch nesting folded all 3 into 1 top-level if with 2 ifs in else_list
    * and blocked guard_chains entirely. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *top_ifs[4] = {NULL};
   unsigned n_top = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if && n_top < ARRAY_SIZE(top_ifs))
         top_ifs[n_top++] = nir_cf_node_as_if(node);
   }
   CHECK(n_top == 2);
   CHECK(count_top_level_ifs(b.shader) == 2);
   CHECK(count_ifs_in_cf_list(&impl->body) == 3);
   if (n_top == 2) {
      CHECK(count_ifs_in_cf_list(&top_ifs[0]->then_list) == 0);
      CHECK(count_ifs_in_cf_list(&top_ifs[0]->else_list) == 0);
      CHECK(count_ifs_in_cf_list(&top_ifs[1]->else_list) == 0);
      CHECK(count_ifs_in_cf_list(&top_ifs[1]->then_list) == 1);
      /* Inner if inside guard_chains's OR guard must have a non-empty
       * unwrapped else arm (mat == 1). */
      nir_if *inner_if = NULL;
      foreach_list_typed(nir_cf_node, node, node, &top_ifs[1]->then_list) {
         if (node->type == nir_cf_node_if) {
            inner_if = nir_cf_node_as_if(node);
            break;
         }
      }
      CHECK(inner_if != NULL);
      if (inner_if) {
         nir_block *e_first = nir_if_first_else_block(inner_if);
         CHECK(!exec_list_is_empty(&e_first->instr_list));
      }
   }

   free(part.binary);
   ralloc_free(b.shader);
}

static void
test_const_var_array_index_preserved(bool same_index)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, NULL,
      same_index ? "tail_merge_same_const_arr_idx"
                 : "tail_merge_diff_const_arr_idx");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 64;
   b.shader->info.mesh.max_primitives_out = 32;

   nir_variable *out_var = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 64, 0),
      "out_pos");
   out_var->data.location = VARYING_SLOT_POS;

   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 1.0f), 26,
                                  nir_fp_fast_math);
      nir_deref_instr *d = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, out_var), 0);
      nir_store_deref(&b, d, nir_replicate(&b, v, 4), 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 2.0f), 26,
                                  nir_fp_fast_math);
      nir_deref_instr *d = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, out_var), same_index ? 0 : 1);
      nir_store_deref(&b, d, nir_replicate(&b, v, 4), 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before const var array index test");
   bool merged = agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after const var array index test");
   CHECK(merged == same_index);

   /* When indices differ, every array deref on out_var must stay direct. */
   if (!same_index) {
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_array)
               CHECK(nir_src_is_const(d->arr.index));
         }
      }
   }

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
   test_nested_if_and_loop_tail_merge(0, 0, false, false, true);
   test_nested_if_and_loop_tail_merge(7, 3, true, false, true);
   test_nested_if_and_loop_tail_merge(8, 4, false, false, true);
   test_nested_if_and_loop_tail_merge(9, 3, false, false, false);
   test_nested_if_and_loop_tail_merge(8, 5, false, false, false);
   test_nested_if_and_loop_tail_merge(8, 4, false, true, false);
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
   test_multi_merge_dominance_and_divergence_refresh();
   test_reject_quad_ballot_agx_divergent_if();
   test_reject_demote_samples_and_rt_scs_barrier_agx();
   test_divergent_if_propagates_non_uniform_flags();
   test_reject_as_uniform_divergent_if();
   test_hoist_if_common_alu_and_pressure_guard();
   test_sink_phi_bcsel_nested_swapped();
   test_sink_phi_bcsel_in_loop_one_arm_skipped();
   test_agx3b_post_preamble_fragment_loop_pair_merge();
   test_tex_backend2_const_preservation(TM_B2_DIFF_CONST);
   test_tex_backend2_const_preservation(TM_B2_CONST_AND_RUNTIME);
   test_tex_backend2_const_preservation(TM_B2_RUNTIME_DIFF_CONST_LOD);
   test_tex_backend2_const_preservation(TM_B2_DIFF_CONST_OFFSET);
   test_tex_backend2_const_preservation(TM_B2_SAME_CONST);
   test_const_only_alu_slot_not_merged_with_phi();
   test_loop_pair_ubitfield_extract_const_width();
   test_e2e_agx3b_tail_merge_differing_const_offset_txd_compiles();
   test_nest_mutually_exclusive_ifs_and_enclosing_guard_unwrap();
   test_nest_mutually_exclusive_ifs_negatives();
   test_hoist_trivial_switch_arm_bubbles_to_root();
   test_hoist_trivial_switch_arm_symmetric_and_negatives();
   test_bottom_up_hoist_if_common_alu_climbs_switch_tree();
   test_e2e_agx3b_g15s_switch_nesting_compiles();
   test_tail_merge_alu_dag_interleaved_and_3way_reassoc();
   test_tail_merge_alu_dag_negatives();
   test_tail_merge_alu_dag_multi_merge_resume_block();
   test_switch_transforms_preserve_first_block_one_src_phi();
   test_tail_merge_alu_dag_failed_cone_rollback_and_idempotency();
   test_e2e_agx3b_g15s_small_switch_flattens_before_nesting();
   test_e2e_agx3b_g15s_switch_norm_preserves_guard_chains();
   test_const_var_array_index_preserved(false);
   test_const_var_array_index_preserved(true);

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "agx_nir_opt_tail_merge_if: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   printf("agx_nir_opt_tail_merge_if: all tests passed\n");
   return EXIT_SUCCESS;
}
