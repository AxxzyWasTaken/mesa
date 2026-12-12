/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>

#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

struct inputs {
   nir_def *x, *y, *cond;
   nir_block *before;
};

static nir_builder
start(const char *name, struct inputs *in)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   in->x = nir_channel(&b, gid, 0);
   in->y = nir_channel(&b, gid, 1);
   in->cond = NULL;
   in->before = NULL;
   return b;
}

/* The condition is the last thing in the block before the conditional. */
static void
push_if(nir_builder *b, struct inputs *in)
{
   in->cond = nir_ine_imm(b, nir_channel(b, nir_load_global_invocation_id(b, 32), 2), 0);
   in->before = nir_def_instr(in->cond)->block;
   nir_push_if(b, in->cond);
}

/* A continue needs a continue construct to jump to. */
static nir_loop *
push_loop(nir_builder *b, nir_jump_type jump)
{
   nir_loop *loop = nir_push_loop(b);
   if (jump == nir_jump_continue)
      nir_loop_add_continue_construct(loop);
   return loop;
}

static nir_block *
block_of(nir_def *def)
{
   return nir_def_instr(def)->block;
}

static nir_instr *
const_src(nir_def *def)
{
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_instr *src = nir_def_instr(alu->src[i].src.ssa);
      if (src->type == nir_instr_type_load_const)
         return src;
   }
   return NULL;
}

static unsigned
run(nir_shader *s, const char *when)
{
   unsigned moved = 0;
   agx_nir_opt_hoist_repeated(s, &moved);
   nir_validate_shader(s, when);
   return moved;
}

/* One branch jumps (it continues, or leaves the loop), so the other dominates
 * the code after the conditional and that code uses a constant defined in it.
 * The constant is neither shared with the conditional nor a reason to move its
 * users. */
static void
test_const_in_dominating_branch(nir_jump_type jump)
{
   struct inputs in;
   nir_builder b = start("const_in_dominating_branch", &in);

   nir_loop *loop = push_loop(&b, jump);
   push_if(&b, &in);
   nir_jump(&b, jump);
   nir_push_else(&b, NULL);
   nir_def *k = nir_imm_int(&b, 13);
   nir_def *inside = nir_iadd(&b, in.x, k);
   nir_pop_if(&b, NULL);
   nir_def *after_add = nir_iadd(&b, in.y, k);
   nir_def *after_mul = nir_imul(&b, in.y, k);
   nir_block *following = block_of(after_add);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_block *else_block = block_of(k);
   CHECK(run(b.shader, "constant in the dominating branch") == 0);
   CHECK(block_of(k) == else_block);
   CHECK(block_of(inside) == else_block);
   CHECK(block_of(after_add) == following);
   CHECK(block_of(after_mul) == following);
   CHECK(const_src(after_add) == nir_def_instr(k));
   CHECK(const_src(after_mul) == nir_def_instr(k));
   ralloc_free(b.shader);
}

/* As above, with an equal constant in the branch that jumps. The code after
 * the conditional repeats what the dominating branch computes, from the
 * dominating branch's constant: nothing moves, and the jumping branch keeps a
 * constant of its own. */
static void
test_equal_const_in_other_branch(nir_jump_type jump)
{
   struct inputs in;
   nir_builder b = start("equal_const_in_other_branch", &in);

   nir_loop *loop = push_loop(&b, jump);
   push_if(&b, &in);
   nir_def *then_add = nir_iadd(&b, in.x, nir_imm_int(&b, 13));
   nir_block *then_block = block_of(then_add);
   nir_jump(&b, jump);
   nir_push_else(&b, NULL);
   nir_def *k = nir_imm_int(&b, 13);
   nir_def *else_add = nir_iadd(&b, in.x, k);
   nir_pop_if(&b, NULL);
   nir_def *after_add = nir_iadd(&b, in.x, k);
   nir_def *after_mul = nir_imul(&b, in.y, k);
   nir_block *following = block_of(after_add);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   CHECK(run(b.shader, "equal constant in the other branch") == 0);
   CHECK(block_of(then_add) == then_block);
   CHECK(const_src(then_add) && const_src(then_add)->block == then_block);
   CHECK(const_src(else_add) == nir_def_instr(k));
   CHECK(block_of(after_add) == following);
   CHECK(block_of(after_mul) == following);
   CHECK(const_src(after_add) == nir_def_instr(k));
   ralloc_free(b.shader);
}

/* A branch that jumps computes what the code after the conditional computes
 * from values defined before it: that one moves, with its constant. */
static void
test_hoist_past_jump(nir_jump_type jump)
{
   struct inputs in;
   nir_builder b = start("hoist_past_jump", &in);

   nir_loop *loop = push_loop(&b, jump);
   push_if(&b, &in);
   nir_iadd(&b, in.x, nir_imm_int(&b, 13));
   nir_jump(&b, jump);
   nir_push_else(&b, NULL);
   nir_def *else_mul = nir_imul(&b, in.y, nir_imm_int(&b, 5));
   nir_block *else_block = block_of(else_mul);
   nir_pop_if(&b, NULL);
   nir_def *after_add = nir_iadd(&b, in.x, nir_imm_int(&b, 13));
   nir_def *after_sub = nir_isub(&b, in.y, else_mul);
   nir_block *following = block_of(after_add);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   CHECK(run(b.shader, "hoist past a jump") == 1);
   CHECK(block_of(after_add) == in.before);
   CHECK(const_src(after_add) && const_src(after_add)->block == in.before);
   CHECK(block_of(else_mul) == else_block);
   CHECK(block_of(after_sub) == following);
   ralloc_free(b.shader);
}

/* A two-step chain, repeated after a plain conditional: both steps move, the
 * second once the first has. One constant sits before the conditional and one
 * after it. */
static void
test_hoist_chain(void)
{
   struct inputs in;
   nir_builder b = start("hoist_chain", &in);

   nir_def *five = nir_imm_int(&b, 5);
   push_if(&b, &in);
   nir_iadd(&b, nir_imul(&b, in.x, nir_imm_int(&b, 3)), five);
   nir_pop_if(&b, NULL);
   nir_def *after_mul = nir_imul(&b, in.x, nir_imm_int(&b, 3));
   nir_def *after_add = nir_iadd(&b, after_mul, five);
   nir_def *after_xor = nir_ixor(&b, after_add, in.y);
   nir_block *following = block_of(after_xor);

   CHECK(run(b.shader, "hoist a chain") == 2);
   CHECK(block_of(after_mul) == in.before);
   CHECK(block_of(after_add) == in.before);
   CHECK(block_of(after_xor) == following);
   CHECK(const_src(after_add) == nir_def_instr(five));
   ralloc_free(b.shader);
}

/* Only a speculatable load can run before the branch. Give the two
 * copies the same dominating address so the access flag decides. */
static void
test_load_speculation(bool speculate)
{
   struct inputs in;
   nir_builder b = start("load_speculation", &in);
   nir_def *addr = nir_u2u64(&b, in.x);
   unsigned access = speculate ? ACCESS_CAN_SPECULATE : 0;

   push_if(&b, &in);
   nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4, .access = access);
   nir_pop_if(&b, NULL);
   nir_def *after =
      nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4, .access = access);
   nir_block *following = block_of(after);

   CHECK(run(b.shader, "load speculation") == (unsigned)speculate);
   CHECK(block_of(after) == (speculate ? in.before : following));
   ralloc_free(b.shader);
}

/* Equal constants, different expressions: nothing moves, and the user inside
 * the conditional has a constant of its own again afterwards. */
static void
test_nothing_repeated(void)
{
   struct inputs in;
   nir_builder b = start("nothing_repeated", &in);

   push_if(&b, &in);
   nir_def *inside = nir_imul(&b, in.x, nir_imm_int(&b, 3));
   nir_block *then_block = block_of(inside);
   nir_pop_if(&b, NULL);
   nir_def *after = nir_iadd(&b, in.y, nir_imm_int(&b, 3));
   nir_block *following = block_of(after);

   CHECK(run(b.shader, "nothing repeated") == 0);
   CHECK(block_of(inside) == then_block);
   CHECK(const_src(inside) && const_src(inside)->block == then_block);
   CHECK(block_of(after) == following);
   CHECK(const_src(after) && const_src(after) != const_src(inside));
   ralloc_free(b.shader);
}

/* A failed probe must not share constants in the original. A successful
 * one must return the optimized shader, leaving the plain input available. */
static void
test_hoist_trial(unsigned repeats)
{
   struct inputs in;
   nir_builder b = start("hoist_trial", &in);
   push_if(&b, &in);
   nir_def *v = in.x;
   for (unsigned i = 0; i < repeats; ++i)
      v = nir_iadd_imm(&b, v, 3 + i);
   nir_pop_if(&b, NULL);
   v = in.x;
   for (unsigned i = 0; i < 4; ++i)
      v = nir_iadd_imm(&b, v, 3 + i);

   nir_shader *trial = agx_nir_try_hoist_repeated(b.shader);
   CHECK((trial != NULL) == (repeats >= 2));
   if (trial) {
      nir_validate_shader(trial, "hoisted trial");
      CHECK(run(trial, "no repeated moves left") == 0);
      ralloc_free(trial);
   }
   CHECK(run(b.shader, "original still has every move") == repeats);
   ralloc_free(b.shader);
}

static void
test_hoist_budget(void)
{
   struct inputs in;
   nir_builder b = start("hoist_budget", &in);
   nir_def *constant = nir_imm_int(&b, 5);
   push_if(&b, &in);
   nir_iadd(&b, in.x, constant);
   nir_iadd(&b, in.y, constant);
   nir_pop_if(&b, NULL);

   /* Two live 32-bit channels and one constant across the branch. */
   CHECK(agx_nir_hoist_live_halves(b.shader) == 4);
   ralloc_free(b.shader);

   /* Pixel coordinates are implicit even across control flow. */
   b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                      "hoist_barycentrics");
   nir_def *bary = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_load_interpolated_input(
      &b, 4, 32, bary, nir_imm_int(&b, 0), .base = 0,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_pop_if(&b, NULL);
   CHECK(agx_nir_hoist_live_halves(b.shader) == 0);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_const_in_dominating_branch(nir_jump_continue);
   test_const_in_dominating_branch(nir_jump_break);
   test_equal_const_in_other_branch(nir_jump_continue);
   test_equal_const_in_other_branch(nir_jump_break);
   test_hoist_past_jump(nir_jump_continue);
   test_hoist_past_jump(nir_jump_break);
   test_hoist_chain();
   test_hoist_budget();
   test_hoist_trial(1);
   test_hoist_trial(2);
   test_hoist_trial(4);
   test_load_speculation(false);
   test_load_speculation(true);
   test_nothing_repeated();

   if (failures) {
      fprintf(stderr, "%u check(s) failed\n", failures);
      return 1;
   }
   printf("hoist_repeated: all checks passed\n");
   return 0;
}
