/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%d: %s\n", __LINE__, #x);                            \
         abort();                                                              \
      }                                                                        \
   } while (0)

static nir_def *
chain(nir_builder *b, nir_def *x, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      x = nir_fadd_imm(b, x, i + 1);
   return x;
}

static void
run(nir_builder *b, bool expected)
{
   nir_validate_shader(b->shader, "before sinking");
   CHECK(agx_nir_opt_sink_branch_alu(b->shader) == expected);
   nir_validate_shader(b->shader, "after sinking");
}

static void
branches(unsigned length, unsigned trees, unsigned expected)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "split");
   nir_def *roots[4], *left[4], *right[4];
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   for (unsigned i = 0; i < trees; i++) {
      roots[i] = chain(&b, x, length);
      nir_def_as_alu(roots[i])->fp_math_ctrl = nir_fp_preserve_inf;
   }

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_if *inner = nir_push_if(&b, nir_imm_true(&b));
   for (unsigned i = 0; i < trees; i++)
      left[i] = nir_fneg(&b, roots[i]);
   nir_pop_if(&b, inner);
   nir_push_else(&b, outer);
   nir_loop *loop = nir_push_loop(&b);
   for (unsigned i = 0; i < trees; i++)
      right[i] = nir_fneg(&b, roots[i]);
   nir_push_if(&b, nir_imm_true(&b));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   nir_pop_if(&b, outer);

   run(&b, expected != 0);
   unsigned moved = 0;
   for (unsigned i = 0; i < trees; i++) {
      nir_def *a = nir_def_as_alu(left[i])->src[0].src.ssa;
      nir_def *d = nir_def_as_alu(right[i])->src[0].src.ssa;
      if (a == d) {
         CHECK(nir_def_block(a) == nir_start_block(b.impl));
         continue;
      }

      moved++;
      CHECK(nir_def_block(a) == nir_if_first_then_block(inner));
      CHECK(nir_def_block(d) == nir_loop_predecessor_block(loop));
      CHECK(nir_def_as_alu(a)->fp_math_ctrl == nir_fp_preserve_inf);
      CHECK(nir_def_as_alu(d)->fp_math_ctrl == nir_fp_preserve_inf);
      for (unsigned j = length; j > 0; j--) {
         CHECK(nir_def_block(a) != nir_def_block(d));
         CHECK(nir_src_as_float(nir_def_as_alu(a)->src[1].src) == j);
         CHECK(nir_src_as_float(nir_def_as_alu(d)->src[1].src) == j);
         a = nir_def_as_alu(a)->src[0].src.ssa;
         d = nir_def_as_alu(d)->src[0].src.ssa;
      }
      CHECK(a == x && d == x);
   }
   CHECK(moved == expected);
   ralloc_free(b.shader);
}

static void
shared_outputs(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "shared");
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 3);
   nir_def *s = nir_frsq(&b, x);
   nir_def *a = nir_fmul_imm(&b, s, 2.0);
   nir_def *d = nir_fmul_imm(&b, s, 3.0);
   nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_fneg(&b, x);
   nir_pop_if(&b, NULL);
   nir_def *use = nir_fadd(&b, a, d);
   nir_fabs(&b, x); /* Already live after the intervening control flow. */
   run(&b, true);
   CHECK(nir_def_block(s) == nir_def_block(use));
   CHECK(nir_def_block(a) == nir_def_block(use));
   CHECK(nir_def_block(d) == nir_def_block(use));
   CHECK(nir_def_block(x) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* Phi uses belong to predecessor edges, never to the join block. */
static void
phi_edge(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "phi");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = chain(&b, x, 3);
   nir_if *nif = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_pop_if(&b, nif);
   nir_if_phi(&b, y, x);
   run(&b, true);
   CHECK(nir_def_block(y) == nir_if_first_then_block(nif));
   ralloc_free(b.shader);
}

static const nir_shader_compiler_options options;

enum reject {
   DERIVATIVE,
   DERIVATIVE_USE,
   SUBGROUP_USE,
   EXACT,
   LOOP,
   SERIAL,
   PRESSURE,
   ESCAPE
};

static void
reject(enum reject why)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "reject");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   if (why == DERIVATIVE)
      x = nir_ddx(&b, x);
   nir_def *y = chain(&b, x, 8);
   if (why == EXACT)
      nir_def_as_alu(y)->fp_math_ctrl = nir_fp_exact;
   if (why == PRESSURE)
      y = nir_fadd(&b, y, chain(&b, x, 8));
   if (why == ESCAPE)
      nir_fabs(&b, y);

   if (why == LOOP) {
      nir_loop *loop = nir_push_loop(&b);
      nir_fneg(&b, y);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
   } else {
      nir_push_if(&b, nir_load_front_face(&b, 1));
      if (why == DERIVATIVE_USE)
         nir_ddx(&b, y);
      else if (why == SUBGROUP_USE)
         nir_read_first_invocation(&b, y);
      else
         nir_fneg(&b, y);
      nir_pop_if(&b, NULL);
      if (why == SERIAL)
         nir_fneg(&b, y);
   }

   run(&b, false);
   CHECK(nir_def_block(y) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* A dominating ALU leaf with an external use can stay in place as an input
 * when it does not exceed the sunk root's register width (0 net live growth).
 */
static void
shared_leaf(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "shared_leaf");
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *px = nir_u2f32(&b, nir_channel(&b, coord, 0));
   nir_def *live_x = nir_fadd_imm(&b, px, 0.5);
   nir_def *root = chain(&b, nir_fadd(&b, px, live_x), 12);

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_def *left = nir_fneg(&b, root);
   nir_push_else(&b, outer);
   nir_def *right = nir_fabs(&b, root);
   nir_pop_if(&b, outer);
   nir_fadd(&b, live_x, nir_if_phi(&b, left, right));

   run(&b, true);
   CHECK(nir_def_block(px) == nir_start_block(b.impl));
   CHECK(nir_def_block(nir_def_as_alu(left)->src[0].src.ssa) ==
         nir_if_first_then_block(outer));
   CHECK(nir_def_block(nir_def_as_alu(right)->src[0].src.ssa) ==
         nir_if_first_else_block(outer));
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   branches(71, 1, 1);
   branches(7, 1, 0);
   branches(129, 1, 0);
   branches(128, 3, 2);
   shared_outputs();
   phi_edge();
   shared_leaf();
   for (enum reject why = DERIVATIVE; why <= ESCAPE; why++)
      reject(why);
   glsl_type_singleton_decref();
   return 0;
}
