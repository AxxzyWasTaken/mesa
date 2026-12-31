/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned
count_loops_in_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         n++;
      else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_loops_in_list(&nif->then_list);
         n += count_loops_in_list(&nif->else_list);
      }
   }
   return n;
}

static unsigned
count_op_in_cf(nir_cf_node *root, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, root) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static nir_if *
find_first_top_if(nir_function_impl *impl)
{
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static nir_loop *
find_first_loop_in_list(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

enum traversal { NO_TRAVERSAL, INTERSECT_RAY_GEN1, CONTINUE_RAY_GEN1 };

/* Sum the taps of a window that are in bounds, and maybe trace rays, too. */
static nir_builder
basic_shader(const char *name, enum traversal traversal)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "%s", name);
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *kw_bound = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *in_w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *pad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, kw_bound));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ix = nir_isub(&b, nir_iadd(&b, ox, k), pad);
      nir_def *in_bounds = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                                    nir_ilt(&b, ix, in_w));
      nir_push_if(&b, in_bounds);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), val), 1);
         if (traversal == INTERSECT_RAY_GEN1)
            nir_intersect_ray_gen1_agx(&b, base_ptr, base_ptr, ox,
                                       nir_imm_int(&b, 0));
         else if (traversal == CONTINUE_RAY_GEN1)
            nir_continue_ray_gen1_agx(&b, ox);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, name);
   return b;
}

/* Positive test: fast copy drops ix compares, border copy keeps them. */
static void
test_basic_unswitch(void)
{
   nir_builder b = basic_shader("unswitch_basic", NO_TRAVERSAL);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_opt_dead_cf(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after basic unswitch");

   if (!progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL basic: expected 2 loops (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }

   nir_if *unswitch = find_first_top_if(b.impl);
   nir_loop *fast_loop = unswitch ? find_first_loop_in_list(&unswitch->then_list) : NULL;
   nir_loop *border_loop = unswitch ? find_first_loop_in_list(&unswitch->else_list) : NULL;
   if (!fast_loop || !border_loop) {
      fprintf(stderr, "FAIL basic: missing fast/border loop\n");
      exit(1);
   }
   if (count_op_in_cf(&fast_loop->cf_node, nir_op_ilt) != 0 ||
       count_op_in_cf(&border_loop->cf_node, nir_op_ilt) == 0) {
      fprintf(stderr, "FAIL basic: fast ilt=%u (want 0), border ilt=%u (want >0)\n",
              count_op_in_cf(&fast_loop->cf_node, nir_op_ilt),
              count_op_in_cf(&border_loop->cf_node, nir_op_ilt));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* The two copies of the loop run at different times, and a ray traversal acts
 * for the whole SIMD-group. */
static void
test_traversal(enum traversal traversal)
{
   nir_builder b = basic_shader("unswitch_traversal", traversal);
   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after traversal");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL traversal %u: must not transform (loops=%u)\n",
              traversal, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Folded check that is also live-out must produce valid IR and fold the phi src. */
static void
test_live_out_folded_check(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_live_out_check");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *ok_var = nir_local_variable_create(b.impl, glsl_bool_type(), "ok");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, ok_var, nir_imm_false(&b), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_def *ix = nir_iadd(&b, ox, k);
      nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                             nir_ilt(&b, ix, w));
      nir_store_var(&b, ok_var, ok, 1);
      nir_push_if(&b, ok);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), val), 1);
      }
      nir_pop_if(&b, NULL);
      nir_def *k_next = nir_iadd_imm(&b, k, 1);
      nir_store_var(&b, k_var, k_next, 1);
      nir_push_if(&b, nir_ige(&b, k_next, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, NULL);

   nir_def *out = nir_bcsel(&b, nir_load_var(&b, ok_var),
                            nir_load_var(&b, acc_var), nir_imm_float(&b, 0.0f));
   nir_store_global(&b, out, base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before live_out check");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after live_out check");
   if (!progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL live_out_check: expected valid unswitch (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Two sibling loops in the same CF list must both be unswitched. */
static void
test_sibling_loops(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_siblings");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);

   for (int s = 0; s < 2; ++s) {
      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
      nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, k_var);
         nir_push_if(&b, nir_ige(&b, k, n));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *ix = nir_iadd(&b, ox, k);
         nir_push_if(&b, nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)), nir_ilt(&b, ix, w)));
         {
            nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
            nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                          nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
         }
         nir_pop_if(&b, NULL);
         nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, NULL);
   }

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after sibling loops");
   if (!progress || count_loops_in_list(&b.impl->body) != 4) {
      fprintf(stderr, "FAIL siblings: expected 4 loops (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Negative cases that must NOT transform: init != 0, step != 1, top-exit header check. */
static void
test_negative_shape(const char *name, int init_val, int step_val, bool check_in_header)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "%s", name);
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, init_val), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_def *hdr_ok = NULL;
      nir_def *hdr_ix = NULL;
      if (check_in_header) {
         hdr_ix = nir_iadd(&b, ox, k);
         hdr_ok = nir_iand(&b, nir_ige(&b, hdr_ix, nir_imm_int(&b, 0)),
                           nir_ilt(&b, hdr_ix, w));
         nir_store_global(&b, nir_bcsel(&b, hdr_ok, nir_imm_float(&b, 1.0f),
                                        nir_imm_float(&b, 0.0f)), base_ptr);
      }

      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ix = check_in_header ? hdr_ix : nir_iadd(&b, ox, k);
      nir_def *ok = check_in_header
         ? hdr_ok
         : nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)), nir_ilt(&b, ix, w));
      nir_push_if(&b, ok);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, step_val), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, name);
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL %s: must not transform (progress=%d loops=%u)\n",
              name, progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Verify emitted guard rejects (n-1)*step overflow and unsigned limit >= 2^31. */
static void
test_guard_overflow_and_unsigned_limit(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_guard_edge");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *ix = nir_iadd(&b, ox, nir_ishl_imm(&b, k, 2));
      nir_push_if(&b, nir_ult(&b, ix, lim));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after guard edge unswitch");
   if (!progress) {
      fprintf(stderr, "FAIL guard_edge: expected transform\n");
      exit(1);
   }

   const struct { uint32_t ox_v, n_v, lim_v; bool expect; const char *desc; } cases[] = {
      { 0u, 4u, 100u, true, "safe_interior" },
      { 0u, 0x20000001u, 0x7fffffffu, false, "span_overflow" },
      { 0u, 4u, 0x80000000u, false, "unsigned_lim_ge_2p31" },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_shader *cl = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(cl);
      nir_builder cb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_ivec3(&cb, (int)cases[c].ox_v, 0, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant &&
                       intr->def.bit_size == 32) {
               uint32_t off = nir_src_as_uint(intr->src[0]);
               cb.cursor = nir_before_instr(ins);
               uint32_t val = off == 0 ? cases[c].n_v : cases[c].lim_v;
               nir_def_replace(&intr->def, nir_imm_int(&cb, (int)val));
            }
         }
      }
      bool p2;
      do {
         p2 = false;
         p2 |= nir_opt_constant_folding(cl);
         p2 |= nir_opt_copy_prop(cl);
         p2 |= nir_opt_dce(cl);
      } while (p2);
      nir_if *unsw = find_first_top_if(impl);
      if (!unsw || !nir_src_is_const(unsw->condition) ||
          nir_src_as_bool(unsw->condition) != cases[c].expect) {
         fprintf(stderr, "FAIL guard_edge %s: cond did not fold to %d\n",
                 cases[c].desc, cases[c].expect);
         exit(1);
      }
      ralloc_free(cl);
   }
   ralloc_free(b.shader);
}

/* Regression: depth-11 uniform invariant chain multiplying the IV (`inv11 * k`)
 * must not cause analyze_affine_cached() and emit_affine() to disagree and
 * rematerialize the loop header phi `k` into the preheader. */
static void
test_deep_invariant_imul_factor(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_deep_imul");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Build a depth-11 pure uniform invariant chain inside the loop body. */
      nir_def *inv = stride;
      for (unsigned i = 0; i < 11; ++i)
         inv = nir_iadd(&b, inv, stride);

      nir_def *ix = nir_iadd(&b, ox, nir_imul(&b, inv, k));
      nir_push_if(&b, nir_ult(&b, ix, w));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before deep_imul");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after deep_imul");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL deep_imul: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a depth-10 invariant node cached in `inv_cache` must not allow a
 * depth-11 non-affine consumer (`iand(inv10, stride)`) to pass analysis and
 * then fail fresh `safe_invariant(..., 10)` in `emit_affine()`, hitting
 * UNREACHABLE("unexpected affine op"). */
static void
test_cached_invariant_depth_mismatch(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_cache_depth");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Depth-9 invariant chain inside the loop body, visited at remaining
       * depth 9 (succeeds and is cached as invariant in inv_cache), then fed
       * into a 2-level non-affine `iand` chain (true depth 11 > 10). */
      nir_def *inv9 = stride;
      for (unsigned i = 0; i < 9; ++i)
         inv9 = nir_iadd(&b, inv9, stride);
      nir_def *deep_and = nir_iand(&b, nir_iand(&b, inv9, stride), stride);

      nir_def *ix = nir_iadd(&b, inv9, nir_iadd(&b, ox, nir_iadd(&b, deep_and, k)));
      nir_push_if(&b, nir_ult(&b, ix, w));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before cache_depth");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after cache_depth");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL cache_depth: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a loop whose predecessor block is unreachable (e.g. after a
 * no-exit loop) must not be unswitched. */
static void
test_unreachable_preheader(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_preheader");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   /* No-exit loop makes the following preheader block unreachable while
    * remaining a valid CFG predecessor of the second loop's header. */
   nir_push_loop(&b);
   nir_pop_loop(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
   nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                          nir_ilt(&b, ix, w));
   nir_if *body_if = nir_push_if(&b, ok);
   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
   nir_def *acc_hit = nir_fadd(&b, &acc_phi->def,
                               nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   nir_pop_if(&b, body_if);
   nir_def *acc_next = nir_if_phi(&b, acc_hit, &acc_phi->def);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   nir_validate_shader(b.shader, "before unreach_preheader");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_preheader");
   if (progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL unreach_preheader: expected no transform (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: an unreachable block inside a reachable loop may validly cite an
 * outside def that does not dominate the loop preheader; def_outside_loop()
 * must not treat it as preheader-available and hoist it before the loop. */
static void
test_unreachable_check_non_dom_def(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_nondom");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *flag = nir_ine_imm(&b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4)), 0);
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   /* Uniform def living solely inside a sibling if-then block (does NOT
    * dominate the loop preheader). */
   nir_push_if(&b, flag);
   nir_def *non_dom_lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16));
   nir_pop_if(&b, NULL);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Inside a branch whose arm enters a no-exit inner loop, the block after
    * the inner loop is unreachable inside outer_loop. */
   nir_if *dead_guard = nir_push_if(&b, flag);
   {
      nir_loop *inf = nir_push_loop(&b);
      (void)inf;
      nir_pop_loop(&b, NULL);

      nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
      nir_push_if(&b, nir_ult(&b, ix, non_dom_lim));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_global(&b, nir_load_global(&b, 1, 32, addr, .align_mul = 4), base_ptr);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, dead_guard);

   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, &acc_phi->def);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   nir_validate_shader(b.shader, "before unreach_nondom");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_nondom");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL unreach_nondom: expected no transform (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a conditional in-loop def that does not dominate the loop exit
 * may still be referenced by an unreachable block after the loop; building a
 * reachable live-out merge phi for it violates SSA dominance on else_end. */
static void
test_unreachable_outside_use_liveout(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_liveout");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
   nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                          nir_ilt(&b, ix, w));
   nir_if *body_if = nir_push_if(&b, ok);
   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
   nir_def *cond_val = nir_fadd(&b, &acc_phi->def,
                                nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   nir_pop_if(&b, body_if);
   nir_def *acc_next = nir_if_phi(&b, cond_val, &acc_phi->def);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   /* Unreachable block after a no-exit loop uses conditional in-loop `cond_val`. */
   nir_push_loop(&b);
   nir_pop_loop(&b, NULL);
   nir_store_global(&b, cond_val, base_ptr);

   nir_validate_shader(b.shader, "before unreach_liveout");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_liveout");
   if (progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL unreach_liveout: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: safe_invariant_height() must not speculatively hoist trapping
 * integer division (`idiv`/`udiv`/`imod`/`umod`/`irem`) or dynamically-indexed
 * `load_push_constant` out of a loop body / conditional guard before the loop. */
static void
test_no_speculative_div_or_dyn_pc(bool use_dyn_pc)
{
   const nir_shader_compiler_options opts = {0};
   const char *name = use_dyn_pc ? "unswitch_spec_dyn_pc" : "unswitch_spec_div";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "%s", name);
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Guarded inside the loop body (never runs if n <= 0 or guard is false). */
      nir_push_if(&b, nir_ine_imm(&b, d, 0));
      {
         nir_def *lim = use_dyn_pc
            ? nir_load_push_constant(&b, 1, 32, nir_ishl_imm(&b, d, 2))
            : nir_idiv(&b, a, d);
         nir_def *ix = nir_iadd(&b, ox, k);
         nir_push_if(&b, nir_ult(&b, ix, lim));
         {
            nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
            nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                          nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, name);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, name);
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL %s: must not speculatively hoist (progress=%d loops=%u)\n",
              name, progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

static unsigned
count_load_agx_in_cf(nir_cf_node *root, unsigned *vec4_out)
{
   unsigned total = 0, vec4 = 0;
   nir_foreach_block_in_cf_node(block, root) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_agx) {
            total++;
            if (intr->def.num_components == 4)
               vec4++;
         }
      }
   }
   if (vec4_out)
      *vec4_out = vec4;
   return total;
}

/* 2D clamped stencil (stereo pattern): outer d += 4, inner single-block
 * bottom-tested dy = -5..5, clamped sy/lx/rx, consecutive R8_UINT load_agx. */
static void
test_clamp_unswitch_2d_and_r8_merge(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_clamps_2d");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *w_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *h_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *disp = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12));
   nir_def *left_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));
   nir_def *right_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24));
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 32));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *d_var = nir_local_variable_create(b.impl, glsl_int_type(), "d");
   nir_variable *dy_var = nir_local_variable_create(b.impl, glsl_int_type(), "dy");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, d_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *d = nir_load_var(&b, d_var);
      nir_push_if(&b, nir_ige(&b, d, disp));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_store_var(&b, dy_var, nir_imm_int(&b, -5), 1);
      nir_push_loop(&b);
      {
         nir_def *dy = nir_load_var(&b, dy_var);
         nir_def *sy = nir_imin(&b, nir_imax(&b, nir_iadd(&b, y, dy), nir_imm_int(&b, 0)), h_m1);
         nir_def *row = nir_imul(&b, sy, pitch);
         nir_def *sum = nir_load_var(&b, acc_var);
         for (int dx = -2; dx <= 1; ++dx) {
            nir_def *lx = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, x, dx), nir_imm_int(&b, 0)), w_m1);
            nir_def *rx = nir_imin(&b, nir_imax(&b, nir_isub(&b, nir_iadd_imm(&b, x, dx), d), nir_imm_int(&b, 0)), w_m1);
            nir_def *lv = nir_load_agx(&b, 1, 16, left_ptr, nir_iadd(&b, row, lx),
                                       .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS,
                                       .base = 0, .format = PIPE_FORMAT_R8_UINT, .sign_extend = false);
            nir_def *rv = nir_load_agx(&b, 1, 16, right_ptr, nir_iadd(&b, row, rx),
                                       .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS,
                                       .base = 0, .format = PIPE_FORMAT_R8_UINT, .sign_extend = false);
            sum = nir_iadd(&b, sum, nir_iadd(&b, nir_u2u32(&b, lv), nir_u2u32(&b, rv)));
         }
         nir_store_var(&b, acc_var, sum, 1);

         nir_def *dy_next = nir_iadd_imm(&b, dy, 1);
         nir_store_var(&b, dy_var, dy_next, 1);
         nir_push_if(&b, nir_ilt(&b, nir_imm_int(&b, 5), dy_next));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, NULL);

      nir_store_var(&b, d_var, nir_iadd_imm(&b, d, 4), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), out_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before clamp_2d");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after clamp_2d");
   if (!progress) {
      fprintf(stderr, "FAIL clamp_2d: expected transform\n");
      exit(1);
   }

   nir_if *unsw = find_first_top_if(b.impl);
   nir_loop *fast = unsw ? find_first_loop_in_list(&unsw->then_list) : NULL;
   nir_loop *slow = unsw ? find_first_loop_in_list(&unsw->else_list) : NULL;
   if (!fast || !slow) {
      fprintf(stderr, "FAIL clamp_2d: missing fast/slow loop\n");
      exit(1);
   }
   if (count_op_in_cf(&fast->cf_node, nir_op_imin) != 0 ||
       count_op_in_cf(&fast->cf_node, nir_op_imax) != 0) {
      fprintf(stderr, "FAIL clamp_2d: fast loop still has clamps\n");
      exit(1);
   }
   unsigned fast_vec4 = 0;
   unsigned fast_loads = count_load_agx_in_cf(&fast->cf_node, &fast_vec4);
   if (fast_loads != 2 || fast_vec4 != 2) {
      fprintf(stderr, "FAIL clamp_2d: expected 2 vec4 loads in fast loop, got %u (%u vec4)\n",
              fast_loads, fast_vec4);
      exit(1);
   }
   if (slow->control != nir_loop_control_dont_unroll || !slow->partially_unrolled) {
      fprintf(stderr, "FAIL clamp_2d: slow loop must be dont_unroll + partially_unrolled\n");
      exit(1);
   }

   /* Evaluate guard across interior, border, negative, and overflow edge cases. */
   const struct {
      uint32_t x_v, y_v, wm1_v, hm1_v, disp_v;
      bool expect;
      const char *desc;
   } cases[] = {
      { 33u, 5u, 449u, 374u, 32u, true, "interior_min_edge" },
      { 448u, 369u, 449u, 374u, 32u, true, "interior_max_edge" },
      { 32u, 5u, 449u, 374u, 32u, false, "left_border_rx_neg" },
      { 449u, 5u, 449u, 374u, 32u, false, "right_border_x_plus_1" },
      { 100u, 4u, 449u, 374u, 32u, false, "top_border_y_minus_5" },
      { 100u, 370u, 449u, 374u, 32u, false, "bottom_border_y_plus_5" },
      { 100u, 100u, 0xffffffffu, 374u, 32u, false, "negative_w_m1" },
      { 100u, 100u, 449u, 374u, 0u, false, "zero_disp" },
      { 100u, 100u, 0x7fffffffu, 374u, 0x7ffffffeu, false, "disp_inc_overflow" },
      { 0x80000000u, 100u, 0x7fffffffu, 374u, 32u, false, "x_int32_min" },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_shader *cl = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(cl);
      nir_builder cb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def,
                               nir_imm_ivec3(&cb, (int)cases[c].x_v, (int)cases[c].y_v, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant &&
                       intr->def.bit_size == 32) {
               uint32_t off = nir_src_as_uint(intr->src[0]);
               uint32_t val = 512u;
               if (off == 0) val = cases[c].wm1_v;
               else if (off == 4) val = cases[c].hm1_v;
               else if (off == 12) val = cases[c].disp_v;
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_int(&cb, (int)val));
            }
         }
      }
      bool p2;
      do {
         p2 = false;
         p2 |= nir_opt_constant_folding(cl);
         p2 |= nir_opt_copy_prop(cl);
         p2 |= nir_opt_dce(cl);
      } while (p2);
      nir_if *u = find_first_top_if(impl);
      if (!u || !nir_src_is_const(u->condition) ||
          nir_src_as_bool(u->condition) != cases[c].expect) {
         fprintf(stderr, "FAIL clamp_2d guard %s: expected %d\n",
                 cases[c].desc, cases[c].expect);
         exit(1);
      }
      ralloc_free(cl);
   }
   ralloc_free(b.shader);
}

/* Negative tests for clamp unswitching and R8 load merging:
 *  - mode 0: invariant-only clamps (varying_clamps == 0) must not unswitch.
 *  - mode 1: barrier between consecutive R8_UINT loads prevents merging.
 *  - mode 2: missing ACCESS_IN_BOUNDS on R8_UINT loads prevents merging. */
static void
test_clamp_negatives(unsigned mode)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_clamps_neg");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *w_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   enum gl_access_qualifier acc =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
      (mode == 2 ? 0 : ACCESS_IN_BOUNDS);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *base = mode == 0 ? x : nir_iadd(&b, x, k);
      nir_def *c0 = nir_imin(&b, nir_imax(&b, base, nir_imm_int(&b, 0)), w_m1);
      nir_def *c1 = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, base, 1), nir_imm_int(&b, 0)), w_m1);
      nir_def *v0 = nir_load_agx(&b, 1, 16, ptr, c0, .access = acc,
                                 .base = 0, .format = PIPE_FORMAT_R8_UINT, .sign_extend = false);
      if (mode == 1)
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_ssbo);
      nir_def *v1 = nir_load_agx(&b, 1, 16, ptr, c1, .access = acc,
                                 .base = 0, .format = PIPE_FORMAT_R8_UINT, .sign_extend = false);
      nir_store_var(&b, acc_var,
                    nir_iadd(&b, nir_load_var(&b, acc_var),
                             nir_iadd(&b, nir_u2u32(&b, v0), nir_u2u32(&b, v1))), 1);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before clamp_neg");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_validate_shader(b.shader, "after clamp_neg");
   if (mode == 0) {
      if (progress) {
         fprintf(stderr, "FAIL clamp_neg mode 0: invariant-only clamps should not unswitch\n");
         exit(1);
      }
   } else {
      if (mode == 1 && progress) {
         fprintf(stderr, "FAIL clamp_neg mode 1: barrier in loop should block unswitch\n");
         exit(1);
      }
      if (mode == 2 && progress) {
         fprintf(stderr, "FAIL clamp_neg mode 2: non-in-bounds loads must not unswitch or merge\n");
         exit(1);
      }
   }
   ralloc_free(b.shader);
}

/* Regression: duplicate offsets in the same R8_UINT load group (e.g. unrolled
 * stereo stencil (x + dx) - d across d = 0..1 producing offsets [1, 0, 1, 0]
 * with immediate per-load uses) must preserve SSA dominance when merged. */
static void
test_clamp_duplicate_offset_dominance(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_clamps_dup_off");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *w_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *disp = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *d_var = nir_local_variable_create(b.impl, glsl_int_type(), "d");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, d_var, nir_imm_int(&b, 0), 1);

   enum gl_access_qualifier acc =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS;

   nir_push_loop(&b);
   {
      nir_def *d = nir_load_var(&b, d_var);
      nir_push_if(&b, nir_ige(&b, d, disp));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Offsets [1, 0, 1, 0] in program order, each immediately consumed by an
       * ALU use before the next load (minimal reproducer for unstable sort). */
      const int32_t offs[4] = { 1, 0, 1, 0 };
      nir_def *sum = nir_load_var(&b, acc_var);
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *coord = nir_isub(&b, nir_iadd_imm(&b, x, offs[k]), d);
         nir_def *cl = nir_imin(&b, nir_imax(&b, coord, nir_imm_int(&b, 0)), w_m1);
         nir_def *v = nir_load_agx(&b, 1, 16, ptr, cl, .access = acc,
                                   .base = 0, .format = PIPE_FORMAT_R8_UINT,
                                   .sign_extend = false);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, v));
      }
      nir_store_var(&b, acc_var, sum, 1);
      nir_store_var(&b, d_var, nir_iadd_imm(&b, d, 2), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), out_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before clamp_dup_off");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_validate_shader(b.shader, "after clamp_dup_off");
   if (!progress) {
      fprintf(stderr, "FAIL clamp_dup_off: expected transform\n");
      exit(1);
   }
   nir_if *unsw = find_first_top_if(b.impl);
   nir_loop *fast = unsw ? find_first_loop_in_list(&unsw->then_list) : NULL;
   unsigned fast_vec4 = 0;
   unsigned fast_loads = fast ? count_load_agx_in_cf(&fast->cf_node, &fast_vec4) : 0;
   if (fast_loads != 1) {
      fprintf(stderr, "FAIL clamp_dup_off: expected 1 merged vec2 load in fast loop, got %u\n",
              fast_loads);
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Positive test: straight-line unrolled horizontal blur clamps inside an if
 * with a trailing if consumer fold to unswitched base_ptr + const_off loads
 * with an overflow-free interior and no-wrap guard. */
static void
test_block_clamps_horiz(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "block_clamps_horiz");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *hi = nir_iadd_imm(&b, w, -1);
   nir_def *buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *out_buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_if *outer = nir_push_if(&b, nir_ilt(&b, gx, w));
   {
      nir_def *row = nir_imul(&b, gy, w);
      nir_def *sum = nir_imm_float(&b, 0.0f);
      for (int k = -3; k <= 3; ++k) {
         nir_def *x = k == 0 ? gx : nir_iadd_imm(&b, gx, k);
         nir_def *c = nir_imin(&b, nir_imax(&b, x, nir_imm_int(&b, 0)), hi);
         nir_def *idx = nir_iadd(&b, row, c);
         nir_def *addr =
            nir_iadd(&b, buf, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2)));
         nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         sum = nir_fadd(&b, sum, v);
      }
      nir_store_global(&b, sum, out_buf);
      nir_push_if(&b, nir_ilt(&b, nir_iadd_imm(&b, gx, 1), w));
      nir_store_global(&b, nir_fadd(&b, sum, sum),
                       nir_iadd_imm(&b, out_buf, 4));
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, outer);

   nir_validate_shader(b.shader, "block_clamps_horiz_before");
   bool prog = agx_nir_opt_unswitch_block_clamps(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "block_clamps_horiz_after");

   if (!prog) {
      fprintf(stderr, "FAIL blk_clamps_horiz: expected progress\n");
      exit(1);
   }
   nir_if *unsw = NULL;
   foreach_list_typed(nir_cf_node, n, node, &outer->then_list) {
      if (n->type == nir_cf_node_if) {
         unsw = nir_cf_node_as_if(n);
         break;
      }
   }
   if (!unsw) {
      fprintf(stderr, "FAIL blk_clamps_horiz: expected unswitch if\n");
      exit(1);
   }
   unsigned fast_imin = 0, slow_imin = 0;
   foreach_list_typed(nir_cf_node, n, node, &unsw->then_list)
      fast_imin += count_op_in_cf(n, nir_op_imin);
   foreach_list_typed(nir_cf_node, n, node, &unsw->else_list)
      slow_imin += count_op_in_cf(n, nir_op_imin);
   if (fast_imin != 0 || slow_imin != 7) {
      fprintf(stderr, "FAIL blk_clamps_horiz: fast_imin=%u slow_imin=%u\n",
              fast_imin, slow_imin);
      exit(1);
   }
   unsigned guard_uge = count_op_in_cf(&outer->cf_node, nir_op_uge);
   if (guard_uge == 0) {
      fprintf(stderr, "FAIL blk_clamps_horiz: expected no-wrap uge guard\n");
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Positive test: straight-line vertical strided clamps drop imin/imax on the
 * fast path without adding a horizontal wrap guard. */
static void
test_block_clamps_vert(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "block_clamps_vert");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *h = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *hi = nir_iadd_imm(&b, h, -1);
   nir_def *buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *out_buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (int k = -3; k <= 3; ++k) {
      nir_def *y = k == 0 ? gy : nir_iadd_imm(&b, gy, k);
      nir_def *c = nir_imax(&b, nir_imin(&b, y, hi), nir_imm_int(&b, 0));
      nir_def *idx = nir_iadd(&b, nir_imul(&b, c, w), gx);
      nir_def *addr =
         nir_iadd(&b, buf, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2)));
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      sum = nir_fadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_buf);

   nir_validate_shader(b.shader, "block_clamps_vert_before");
   bool prog = agx_nir_opt_unswitch_block_clamps(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "block_clamps_vert_after");

   if (!prog) {
      fprintf(stderr, "FAIL blk_clamps_vert: expected progress\n");
      exit(1);
   }
   nir_if *unsw = find_first_top_if(b.impl);
   if (!unsw) {
      fprintf(stderr, "FAIL blk_clamps_vert: expected top-level unswitch if\n");
      exit(1);
   }
   unsigned fast_imax = 0, slow_imax = 0;
   foreach_list_typed(nir_cf_node, n, node, &unsw->then_list)
      fast_imax += count_op_in_cf(n, nir_op_imax);
   foreach_list_typed(nir_cf_node, n, node, &unsw->else_list)
      slow_imax += count_op_in_cf(n, nir_op_imax);
   if (fast_imax != 0 || slow_imax != 7) {
      fprintf(stderr, "FAIL blk_clamps_vert: fast_imax=%u slow_imax=%u\n",
              fast_imax, slow_imax);
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Negative tests: barrier in tail (mode=0), live-out escaping if (mode=1),
 * all-negative offset span c_max < 0 (mode=2), block inside loop (mode=3),
 * subgroup op in tail (mode=4), and explicit derivative in tail (mode=5). */
static void
test_block_clamps_negatives(unsigned mode)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      mode == 5 ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE, &opts,
      "block_clamps_neg_%u", mode);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *hi = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *out_buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *esc =
      nir_local_variable_create(b.impl, glsl_float_type(), "esc");
   nir_store_var(&b, esc, nir_imm_float(&b, 0.0f), 1);

   if (mode == 3)
      nir_push_loop(&b);
   if (mode == 1)
      nir_push_if(&b, nir_ilt(&b, gx, hi));

   nir_def *sum = nir_imm_float(&b, 0.0f);
   int lo = mode == 2 ? -8 : -3;
   int hi_k = mode == 2 ? -2 : 3;
   for (int k = lo; k <= hi_k; ++k) {
      nir_def *x = k == 0 ? gx : nir_iadd_imm(&b, gx, k);
      nir_def *c = nir_imin(&b, nir_imax(&b, x, nir_imm_int(&b, 0)), hi);
      nir_def *addr =
         nir_iadd(&b, buf, nir_u2u64(&b, nir_ishl_imm(&b, c, 2)));
      sum = nir_fadd(&b, sum, nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   }
   if (mode == 0)
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP);
   if (mode == 4)
      sum = nir_reduce(&b, sum, .reduction_op = nir_op_fadd);
   if (mode == 5)
      sum = nir_ddx(&b, sum);
   if (mode == 1) {
      nir_store_var(&b, esc, sum, 1);
      nir_pop_if(&b, NULL);
      nir_store_global(&b, nir_load_var(&b, esc), out_buf);
   } else {
      nir_store_global(&b, sum, out_buf);
   }
   if (mode == 3) {
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }

   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "block_clamps_neg_before");
   bool prog = agx_nir_opt_unswitch_block_clamps(b.shader);
   nir_validate_shader(b.shader, "block_clamps_neg_after");
   if (prog) {
      fprintf(stderr, "FAIL blk_clamps_neg mode=%u: unexpected progress\n",
              mode);
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression test: if h_row is itself first_dep (grp[0].val_def), hoisting
 * must decline horizontal base-ptr rewriting without removing first_dep. */
static void
test_block_clamps_row_is_first_dep(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "block_clamps_row_is_first_dep");

   nir_def *gx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *hi = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *out_buf = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_def *first_x = nir_iadd_imm(&b, gx, -3);
   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (int k = -3; k <= 3; ++k) {
      nir_def *x = k == -3 ? first_x : (k == 0 ? gx : nir_iadd_imm(&b, gx, k));
      nir_def *c = nir_imin(&b, nir_imax(&b, x, nir_imm_int(&b, 0)), hi);
      nir_def *idx = nir_iadd(&b, first_x, c);
      nir_def *addr =
         nir_iadd(&b, buf, nir_u2u64(&b, nir_ishl_imm(&b, idx, 2)));
      sum = nir_fadd(&b, sum, nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   }
   nir_store_global(&b, sum, out_buf);

   nir_validate_shader(b.shader, "block_clamps_row_first_dep_before");
   bool prog = agx_nir_opt_unswitch_block_clamps(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "block_clamps_row_first_dep_after");
   if (!prog) {
      fprintf(stderr, "FAIL blk_clamps_row_first_dep: expected pure unswitch progress\n");
      exit(1);
   }
   nir_if *unsw = find_first_top_if(b.impl);
   if (!unsw) {
      fprintf(stderr, "FAIL blk_clamps_row_first_dep: expected top-level if\n");
      exit(1);
   }
   unsigned fast_imin = 0;
   foreach_list_typed(nir_cf_node, n, node, &unsw->then_list)
      fast_imin += count_op_in_cf(n, nir_op_imin);
   if (fast_imin != 0) {
      fprintf(stderr, "FAIL blk_clamps_row_first_dep: fast_imin=%u\n", fast_imin);
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Positive test: bounded loop-varying clamps (r = (flags & 3) - 1 in [-1, 2])
 * inside an early-break loop unswitch on the exact overflow-free interior guard
 * and factor (py +/- r) * stride + px into hoisted (py * stride + px) +/- (r * stride). */
static void
test_clamp_bounded_varying_early_break(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "unswitch_clamps_bounded_varying");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *px = nir_channel(&b, gid, 0);
   nir_def *py = nir_channel(&b, gid, 1);
   nir_def *size = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *nlights = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *light_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));
   nir_def *shadow_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24));
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 32));

   nir_def *hi = nir_iadd_imm(&b, size, -1);
   nir_def *py_c = nir_imin(&b, nir_imax(&b, py, nir_imm_int(&b, 0)), hi);
   nir_def *py_row = nir_imul(&b, py_c, size);
   nir_def *px_c = nir_imin(&b, nir_imax(&b, px, nir_imm_int(&b, 0)), hi);

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

   enum gl_access_qualifier acc =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS;

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_ige(&b, i, nlights));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *flags = nir_load_agx(&b, 1, 32, light_ptr, i, .access = acc,
                                    .base = 0, .format = PIPE_FORMAT_R32_UINT,
                                    .sign_extend = false);
      nir_push_if(&b, nir_ieq_imm(&b, flags, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *r = nir_iadd_imm(&b, nir_iand_imm(&b, flags, 3), -1);
      nir_def *x0 = nir_imin(&b, nir_imax(&b, nir_iadd(&b, px, r), nir_imm_int(&b, 0)), hi);
      nir_def *x1 = nir_imin(&b, nir_imax(&b, nir_isub(&b, px, r), nir_imm_int(&b, 0)), hi);
      nir_def *y0 = nir_imin(&b, nir_imax(&b, nir_iadd(&b, py, r), nir_imm_int(&b, 0)), hi);
      nir_def *y1 = nir_imin(&b, nir_imax(&b, nir_isub(&b, py, r), nir_imm_int(&b, 0)), hi);

      nir_def *v0 = nir_load_agx(&b, 1, 32, shadow_ptr, nir_iadd(&b, py_row, x0),
                                 .access = acc, .base = 0,
                                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *v1 = nir_load_agx(&b, 1, 32, shadow_ptr, nir_iadd(&b, py_row, x1),
                                 .access = acc, .base = 0,
                                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *v2 = nir_load_agx(&b, 1, 32, shadow_ptr,
                                 nir_iadd(&b, nir_imul(&b, y0, size), px_c),
                                 .access = acc, .base = 0,
                                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *v3 = nir_load_agx(&b, 1, 32, shadow_ptr,
                                 nir_iadd(&b, nir_imul(&b, y1, size), px_c),
                                 .access = acc, .base = 0,
                                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);

      nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, v2, v3));
      nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), sum), 1);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), out_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before bounded_varying");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_algebraic(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after bounded_varying");
   if (!progress) {
      fprintf(stderr, "FAIL bounded_varying: expected transform\n");
      exit(1);
   }

   nir_if *unsw = find_first_top_if(b.impl);
   nir_loop *fast = unsw ? find_first_loop_in_list(&unsw->then_list) : NULL;
   nir_loop *slow = unsw ? find_first_loop_in_list(&unsw->else_list) : NULL;
   if (!fast || !slow) {
      fprintf(stderr, "FAIL bounded_varying: missing fast/slow loop\n");
      exit(1);
   }
   if (count_op_in_cf(&fast->cf_node, nir_op_imin) != 0 ||
       count_op_in_cf(&fast->cf_node, nir_op_imax) != 0) {
      fprintf(stderr, "FAIL bounded_varying: fast loop still has clamps\n");
      exit(1);
   }
   if (count_op_in_cf(&fast->cf_node, nir_op_imul) != 1) {
      fprintf(stderr, "FAIL bounded_varying: expected 1 factored imul in fast loop, got %u\n",
              count_op_in_cf(&fast->cf_node, nir_op_imul));
      exit(1);
   }

   const struct {
      uint32_t px_v, py_v, size_v;
      bool expect;
      const char *desc;
   } cases[] = {
      { 2u, 2u, 64u, true, "interior_min" },
      { 61u, 61u, 64u, true, "interior_max" },
      { 1u, 10u, 64u, false, "left_border" },
      { 62u, 10u, 64u, false, "right_border" },
      { 10u, 1u, 64u, false, "top_border" },
      { 10u, 62u, 64u, false, "bottom_border" },
      { 2u, 2u, 4u, false, "size_too_small" },
      { 2u, 2u, 5u, true, "size_exact_min" },
      { 10u, 10u, 0u, false, "zero_size" },
      { 0x7ffffffeu, 10u, 0x80000000u, false, "signed_hi_overflow" },
      { 0x80000000u, 10u, 0x80000000u, false, "px_int32_min" },
      { 0xffffffffu, 10u, 0x80000000u, false, "px_neg1" },
      { 0x7ffffffdu, 10u, 0x80000000u, true, "signed_hi_exact_max" },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_shader *cl = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(cl);
      nir_builder cb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def,
                               nir_imm_ivec3(&cb, (int)cases[c].px_v,
                                             (int)cases[c].py_v, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant &&
                       intr->def.bit_size == 32) {
               uint32_t off = nir_src_as_uint(intr->src[0]);
               uint32_t val = off == 0 ? cases[c].size_v : 16u;
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_int(&cb, (int)val));
            }
         }
      }
      bool p2;
      do {
         p2 = false;
         p2 |= nir_opt_constant_folding(cl);
         p2 |= nir_opt_copy_prop(cl);
         p2 |= nir_opt_dce(cl);
      } while (p2);
      nir_if *u = find_first_top_if(impl);
      if (!u || !nir_src_is_const(u->condition) ||
          nir_src_as_bool(u->condition) != cases[c].expect) {
         fprintf(stderr, "FAIL bounded_varying guard %s: expected %d\n",
                 cases[c].desc, cases[c].expect);
         exit(1);
      }
      ralloc_free(cl);
   }
   ralloc_free(b.shader);
}

/* Positive test: 2D clamped R8_UINT stencil loop adds the uniform 32-bit
 * no-wrap guard and tags consecutive merged chunk offsets no_unsigned_wrap so
 * agx_nir_fold_agx_byte_offsets folds +4B directly into load_agx. */
static void
test_clamp_2d_r8_byte_offset_fold(void)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "unswitch_clamps_2d_r8_boff");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *w_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *h_m1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *n_iter = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12));
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *dy_var = nir_local_variable_create(b.impl, glsl_int_type(), "dy");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, dy_var, nir_imm_int(&b, 0), 1);

   enum gl_access_qualifier acc =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS;

   nir_push_loop(&b);
   {
      nir_def *dy = nir_load_var(&b, dy_var);
      nir_push_if(&b, nir_ige(&b, dy, n_iter));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sy = nir_imin(&b, nir_imax(&b, nir_iadd(&b, y, dy), nir_imm_int(&b, 0)), h_m1);
      nir_def *row = nir_imul(&b, sy, pitch);
      nir_def *sum = nir_load_var(&b, acc_var);
      /* Deliberately emit offset 0 before -3..-1 to exercise pure-offset hoisting
       * of chunk 0's run[0] address before the anchor load. */
      const int offs[8] = { 0, 1, 2, 3, -3, -2, -1, 4 };
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *cx = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, x, offs[k]), nir_imm_int(&b, 0)), w_m1);
         nir_def *v = nir_load_agx(&b, 1, 16, ptr, nir_iadd(&b, row, cx),
                                   .access = acc, .base = 0,
                                   .format = PIPE_FORMAT_R8_UINT, .sign_extend = false);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, v));
      }
      nir_store_var(&b, acc_var, sum, 1);
      nir_store_var(&b, dy_var, nir_iadd_imm(&b, dy, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), out_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before r8_boff");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_algebraic(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   agx_nir_fold_agx_byte_offsets(b.shader, true, true);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after r8_boff");
   if (!progress) {
      fprintf(stderr, "FAIL r8_boff: expected transform\n");
      exit(1);
   }

   nir_if *unsw = find_first_top_if(b.impl);
   nir_loop *fast = unsw ? find_first_loop_in_list(&unsw->then_list) : NULL;
   if (!fast) {
      fprintf(stderr, "FAIL r8_boff: missing fast loop\n");
      exit(1);
   }
   unsigned vec4_cnt = 0, boff4_cnt = 0;
   nir_foreach_block_in_cf_node(blk, &fast->cf_node) {
      nir_foreach_instr(ins, blk) {
         if (ins->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
         if (intr->intrinsic == nir_intrinsic_load_agx) {
            if (intr->def.num_components == 4)
               vec4_cnt++;
            int16_t boff = (int16_t)(nir_intrinsic_base(intr) >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            if (boff == 4)
               boff4_cnt++;
         }
      }
   }
   if (vec4_cnt != 2 || boff4_cnt != 1) {
      fprintf(stderr, "FAIL r8_boff: expected 2 vec4 loads with 1 +4B offset, got vec4=%u boff4=%u\n",
              vec4_cnt, boff4_cnt);
      exit(1);
   }

   /* Verify 32-bit no-wrap guard rejects overflowing 2D stride products and negative stride. */
   const struct {
      uint32_t wm1, hm1, pitch;
      bool expect;
      const char *desc;
   } wrap_cases[] = {
      { 1023u, 1023u, 1024u, true, "normal_1k" },
      { 1023u, 0x1000000u, 512u, false, "umul_high_overflow" },
      { 1023u, 0x7fffffffu, 2u, false, "add_hi_x_carry_overflow" },
      { 1023u, 1023u, 0xfffffc00u, false, "negative_stride" },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(wrap_cases); ++c) {
      nir_shader *cl = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(cl);
      nir_builder cb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_ivec3(&cb, 16, 16, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant &&
                       intr->def.bit_size == 32) {
               uint32_t off = nir_src_as_uint(intr->src[0]);
               uint32_t val = 4u;
               if (off == 0) val = wrap_cases[c].wm1;
               else if (off == 4) val = wrap_cases[c].hm1;
               else if (off == 8) val = wrap_cases[c].pitch;
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_int(&cb, (int)val));
            }
         }
      }
      bool p2;
      do {
         p2 = false;
         p2 |= nir_opt_constant_folding(cl);
         p2 |= nir_opt_copy_prop(cl);
         p2 |= nir_opt_dce(cl);
      } while (p2);
      nir_if *u = find_first_top_if(impl);
      if (!u || !nir_src_is_const(u->condition) ||
          nir_src_as_bool(u->condition) != wrap_cases[c].expect) {
         fprintf(stderr, "FAIL r8_boff wrap guard %s: expected %d\n",
                 wrap_cases[c].desc, wrap_cases[c].expect);
         exit(1);
      }
      ralloc_free(cl);
   }
   ralloc_free(b.shader);
}

/* Negative tests for bounded loop-varying clamp unswitching:
 *  - mode 0: fewer than 4 varying clamps (3 clamps, no R8 loads) must not unswitch.
 *  - mode 1: mask > 1024 exceeds bounded range limit and must not unswitch.
 *  - mode 2: workgroup barrier inside early-break loop must block unswitching. */
static void
test_clamp_bounded_varying_negatives(unsigned mode)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "unswitch_clamps_bv_neg_%u", mode);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *px = nir_channel(&b, gid, 0);
   nir_def *py = nir_channel(&b, gid, 1);
   nir_def *hi = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *nlights = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

   enum gl_access_qualifier acc =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_IN_BOUNDS;

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_ige(&b, i, nlights));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *flags = nir_load_agx(&b, 1, 32, ptr, i, .access = acc,
                                    .base = 0, .format = PIPE_FORMAT_R32_UINT,
                                    .sign_extend = false);
      nir_push_if(&b, nir_ieq_imm(&b, flags, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      if (mode == 2)
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);

      uint32_t mask = mode == 1 ? 0x1000u : 3u;
      nir_def *r = nir_iadd_imm(&b, nir_iand_imm(&b, flags, mask), -1);
      nir_def *c0 = nir_imin(&b, nir_imax(&b, nir_iadd(&b, px, r), nir_imm_int(&b, 0)), hi);
      nir_def *c1 = nir_imin(&b, nir_imax(&b, nir_isub(&b, px, r), nir_imm_int(&b, 0)), hi);
      nir_def *c2 = nir_imin(&b, nir_imax(&b, nir_iadd(&b, py, r), nir_imm_int(&b, 0)), hi);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, c0, c1), c2);
      if (mode != 0) {
         nir_def *c3 = nir_imin(&b, nir_imax(&b, nir_isub(&b, py, r), nir_imm_int(&b, 0)), hi);
         sum = nir_iadd(&b, sum, c3);
      }
      nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), sum), 1);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), out_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before bv_neg");

   bool progress = agx_nir_opt_unswitch_affine_clamps(b.shader);
   nir_validate_shader(b.shader, "after bv_neg");
   if (progress) {
      fprintf(stderr, "FAIL bv_neg mode=%u: unexpected progress\n", mode);
      exit(1);
   }
   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   glsl_type_singleton_init_or_ref();
   if (!only || strcmp(only, "basic") == 0)
      test_basic_unswitch();
   if (!only || strcmp(only, "traversal") == 0) {
      test_traversal(INTERSECT_RAY_GEN1);
      test_traversal(CONTINUE_RAY_GEN1);
   }
   if (!only || strcmp(only, "live_out") == 0)
      test_live_out_folded_check();
   if (!only || strcmp(only, "siblings") == 0)
      test_sibling_loops();
   if (!only || strcmp(only, "neg_init_nonzero") == 0)
      test_negative_shape("neg_init_nonzero", 1, 1, false);
   if (!only || strcmp(only, "neg_step_ne1") == 0)
      test_negative_shape("neg_step_ne1", 0, 2, false);
   if (!only || strcmp(only, "neg_header_check") == 0)
      test_negative_shape("neg_header_check", 0, 1, true);
   if (!only || strcmp(only, "guard_edge") == 0)
      test_guard_overflow_and_unsigned_limit();
   if (!only || strcmp(only, "deep_imul") == 0)
      test_deep_invariant_imul_factor();
   if (!only || strcmp(only, "cache_depth") == 0)
      test_cached_invariant_depth_mismatch();
   if (!only || strcmp(only, "unreach_preheader") == 0)
      test_unreachable_preheader();
   if (!only || strcmp(only, "unreach_nondom") == 0)
      test_unreachable_check_non_dom_def();
   if (!only || strcmp(only, "unreach_liveout") == 0)
      test_unreachable_outside_use_liveout();
   if (!only || strcmp(only, "spec_div") == 0)
      test_no_speculative_div_or_dyn_pc(false);
   if (!only || strcmp(only, "spec_dyn_pc") == 0)
      test_no_speculative_div_or_dyn_pc(true);
   if (!only || strcmp(only, "clamp_2d") == 0)
      test_clamp_unswitch_2d_and_r8_merge();
   if (!only || strcmp(only, "clamp_dup_off") == 0)
      test_clamp_duplicate_offset_dominance();
   if (!only || strcmp(only, "clamp_neg") == 0) {
      test_clamp_negatives(0);
      test_clamp_negatives(1);
      test_clamp_negatives(2);
   }
   if (!only || strcmp(only, "clamp_bounded") == 0) {
      test_clamp_bounded_varying_early_break();
      test_clamp_2d_r8_byte_offset_fold();
      for (unsigned m = 0; m < 3; ++m)
         test_clamp_bounded_varying_negatives(m);
   }
   if (!only || strcmp(only, "blk_clamps") == 0) {
      test_block_clamps_horiz();
      test_block_clamps_vert();
      for (unsigned m = 0; m < 6; ++m)
         test_block_clamps_negatives(m);
      test_block_clamps_row_is_first_dep();
   }
   glsl_type_singleton_decref();
   return 0;
}
