/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_hoist_if_loads: what must move, how far, and what must
 * stay because some lane would then run a load that it did not run before.
 */

#include <stdio.h>
#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: %s: CHECK(%s) failed\n", __FILE__, __LINE__,  \
                 b->shader->info.name, #cond);                                 \
         failures++;                                                           \
      }                                                                        \
   } while (0)

/* Loads at control flow depth `depth`, or all of them with depth < 0. */
static unsigned
count_loads(nir_builder *b, int depth)
{
   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      int d = 0;
      for (nir_cf_node *node = block->cf_node.parent;
           node->type != nir_cf_node_function; node = node->parent)
         d++;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if ((op == nir_intrinsic_load_agx ||
              op == nir_intrinsic_load_constant_agx) &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static bool
run(nir_builder *b)
{
   nir_opt_cse(b->shader);
   nir_validate_shader(b->shader, "before the pass");
   const bool progress = agx_nir_opt_hoist_if_loads(b->shader);
   nir_validate_shader(b->shader, "after the pass");
   return progress;
}

static nir_def *
load(nir_builder *b, nir_def *base, nir_def *index, unsigned comps)
{
   return nir_load_constant_agx(b, comps, 32, base, index,
                                .format = PIPE_FORMAT_R32_UINT);
}

/* What all arms share, from in front of all control flow: a number that differs
 * between lanes, so that conditions on it diverge, and an address. */
static nir_def *lane, *address;

static nir_builder
begin(mesa_shader_stage stage, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(stage, NULL, "%s", name);
   lane = stage == MESA_SHADER_FRAGMENT
             ? nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
             : nir_load_local_invocation_index(&b);
   address = nir_load_preamble(&b, 1, 64, .base = 0);
   return b;
}

static void
store(nir_builder *b, nir_def *value)
{
   nir_store_agx(b, value, nir_load_preamble(b, 1, 64, .base = 8), lane,
                 .format = PIPE_FORMAT_R32_UINT);
}

/* What the shaders behind a switch have in common: a pointer from the record,
 * then data behind it. `own` tells them apart. */
static nir_def *
shader_body(nir_builder *b, unsigned own)
{
   nir_def *record = load(b, address, nir_ishl_imm(b, lane, 2), 1);
   nir_def *index = nir_iadd_imm(b, nir_imul_imm(b, record, 12), 7);
   nir_def *data = load(b, address, index, 1);
   return nir_iadd_imm(b, nir_imul_imm(b, data, 3 + own), own);
}

/* Like the driver's switch: halves of [0, n), then one shader each. */
static nir_def *
emit_switch(nir_builder *b, nir_def *key, unsigned lo, unsigned n,
            bool null_last)
{
   if (n == 1)
      return null_last ? nir_imm_int(b, 0) : shader_body(b, lo);

   nir_push_if(b, nir_ult_imm(b, key, lo + n / 2));
   nir_def *x = emit_switch(b, key, lo, n / 2, false);
   nir_push_else(b, NULL);
   nir_def *y = emit_switch(b, key, lo + n / 2, n - n / 2, null_last);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, x, y);
}

static void
test_switch(bool null_last)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, null_last ? "null shader" : "switch");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 7);
   store(b, emit_switch(b, key, 0, 8, null_last));

   CHECK(count_loads(b, -1) == (null_last ? 14 : 16));
   CHECK(run(b));
   if (null_last) {
      /* The loads stay clear of the lanes that have no shader: they climb to
       * the top of [0, 4), of [4, 6), and not beyond the shader of 6. */
      CHECK(count_loads(b, 0) == 0);
      CHECK(count_loads(b, 1) == 2);
      CHECK(count_loads(b, 2) == 2);
      CHECK(count_loads(b, 3) == 2);
      CHECK(count_loads(b, -1) == 6);
   } else {
      CHECK(count_loads(b, 0) == 2);
      CHECK(count_loads(b, -1) == 2);
   }
   CHECK(!run(b));
   ralloc_free(b->shader);
}

enum arm {
   ARM_PLAIN,
   ARM_LATER_BLOCK,     /* behind an if that all lanes get past */
   ARM_AFTER_BREAK,     /* only for lanes that did not leave the loop */
   ARM_AFTER_LOOP,      /* behind a loop, which need not end */
   ARM_AFTER_TERMINATE, /* only for lanes that are still there */
   ARM_CONDITIONAL,     /* in an if of the arm */
   ARM_WRITABLE,        /* from memory that may change */
   ARM_OTHER_BASE,
   ARM_OTHER_ADDRESS,
   ARM_LOCAL_INPUT, /* from an address that differs behind a phi */
};

static nir_def *
emit_arm(nir_builder *b, enum arm kind, nir_def *x)
{
   switch (kind) {
   case ARM_LATER_BLOCK:
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      store(b, x);
      nir_pop_if(b, NULL);
      break;
   case ARM_AFTER_BREAK:
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      break;
   case ARM_AFTER_LOOP:
      nir_push_loop(b);
      nir_break_if(b,
                   nir_ieq_imm(b, load(b, address, nir_imm_int(b, 5), 1), 77));
      nir_pop_loop(b, NULL);
      break;
   case ARM_AFTER_TERMINATE:
      nir_terminate_if(b, nir_ieq_imm(b, x, 77));
      break;
   case ARM_CONDITIONAL: {
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_def *value = load(b, address, x, 1);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, value, x);
   }
   case ARM_WRITABLE:
      return nir_load_agx(b, 1, 32, address, x, .format = PIPE_FORMAT_R32_UINT);
   case ARM_OTHER_BASE:
      return nir_load_constant_agx(b, 1, 32, address, x, .base = 1,
                                   .format = PIPE_FORMAT_R32_UINT);
   case ARM_OTHER_ADDRESS:
      x = nir_iadd_imm(b, x, 1);
      break;
   case ARM_LOCAL_INPUT: {
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_def *other = nir_iadd_imm(b, x, 5);
      nir_pop_if(b, NULL);
      x = nir_if_phi(b, other, x);
      break;
   }
   default:
      break;
   }

   return load(b, address, x, 1);
}

static void
test_arms(const char *name, enum arm t, enum arm e, bool divergent, bool expect)
{
   nir_builder builder = begin(
      t == ARM_AFTER_TERMINATE ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE,
      name);
   nir_builder *b = &builder;
   nir_def *key = divergent ? lane : nir_load_preamble(b, 1, 32, .base = 16);

   nir_push_loop(b);
   nir_push_if(b, nir_ult_imm(b, key, 4));
   nir_def *vt = nir_iadd_imm(b, emit_arm(b, t, lane), 1);
   nir_push_else(b, NULL);
   nir_def *ve = nir_imul_imm(b, emit_arm(b, e, lane), 5);
   nir_pop_if(b, NULL);
   nir_def *value = nir_if_phi(b, vt, ve);
   store(b, value);
   nir_jump(b, nir_jump_break);
   nir_pop_loop(b, NULL);

   const unsigned before = count_loads(b, -1);
   CHECK(run(b) == expect);
   CHECK(count_loads(b, -1) == before - expect);
   CHECK(count_loads(b, 1) == expect);
   ralloc_free(b->shader);
}

/* Lanes that all take the same arm run only that one: nothing is gained, and
 * the results would be live for longer. Also next to an if that does gain. */
static void
test_uniform_beside_divergent(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "uniform beside divergent");
   nir_builder *b = &builder;
   nir_def *key[] = {lane, nir_load_preamble(b, 1, 32, .base = 16)};

   for (unsigned i = 0; i < 2; ++i) {
      nir_def *index = nir_iadd_imm(b, lane, 100 * i);
      nir_push_if(b, nir_ult_imm(b, key[i], 4));
      nir_def *x = nir_iadd_imm(b, load(b, address, index, 1), 1);
      nir_push_else(b, NULL);
      nir_def *y = nir_imul_imm(b, load(b, address, index, 1), 5);
      nir_pop_if(b, NULL);
      store(b, nir_if_phi(b, x, y));
   }

   CHECK(run(b));
   CHECK(count_loads(b, 0) == 1);
   CHECK(count_loads(b, 1) == 2);
   ralloc_free(b->shader);
}

/* Far more in common than there are registers for. */
static void
test_budget(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "budget");
   nir_builder *b = &builder;
   enum { LOADS = 24 };
   nir_def *sum[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      /* All are live at once: they are read last to first. */
      nir_def *value[LOADS];
      for (unsigned i = 0; i < LOADS; ++i)
         value[i] = load(b, address, nir_iadd_imm(b, lane, 16 * i), 4);
      sum[arm] = nir_imm_ivec4(b, arm, 0, 0, 0);
      for (unsigned i = LOADS; i-- > 0;)
         sum[arm] = arm ? nir_ixor(b, sum[arm], value[i])
                        : nir_iadd(b, sum[arm], value[i]);
   }
   nir_pop_if(b, NULL);
   store(b, nir_channel(b, nir_if_phi(b, sum[0], sum[1]), 0));

   /* Eight vectors of eight halves. */
   CHECK(run(b));
   CHECK(count_loads(b, 0) == 8);
   CHECK(count_loads(b, 1) == 2 * (LOADS - 8));
   ralloc_free(b->shader);
}

/* The arm needs most of the registers before it loads: a result that is live
 * from the start would come on top. */
static void
test_pressure(bool crowded)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, crowded ? "crowded" : "roomy");
   nir_builder *b = &builder;
   nir_def *x = lane, *result[2];
   const unsigned count = crowded ? 56 : 8;

   nir_push_if(b, nir_ult_imm(b, x, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *value[56];
      for (unsigned i = 0; i < count; ++i)
         value[i] = nir_imul_imm(b, x, 3 + 2 * i + 1000 * arm);
      nir_def *sum = x;
      for (unsigned i = count; i-- > 0;)
         sum = nir_ixor(b, nir_ishl_imm(b, sum, 1), value[i]);
      nir_push_if(b, nir_ieq_imm(b, sum, 77));
      store(b, sum);
      nir_pop_if(b, NULL);
      result[arm] = nir_iadd(b, sum, load(b, address, x, 1));
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, result[0], result[1]));

   CHECK(run(b) == !crowded);
   CHECK(count_loads(b, 0) == !crowded);
   ralloc_free(b->shader);
}

static unsigned
count_scs_loads(nir_builder *b, int depth)
{
   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      int d = 0;
      for (nir_cf_node *node = block->cf_node.parent;
           node->type != nir_cf_node_function; node = node->parent)
         d++;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if ((op == nir_intrinsic_load_scs_agx ||
              op == nir_intrinsic_load_scs_indexed_agx ||
              op == nir_intrinsic_load_scs_base_agx ||
              op == nir_intrinsic_load_scs_register_agx ||
              op == nir_intrinsic_load_scs_uniform_agx) &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static void
test_scs_switch_hoist(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "scs_switch_hoist");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *vals[4];

   for (unsigned i = 0; i < 4; ++i) {
      if (i < 3)
         nir_push_if(b, nir_ieq_imm(b, key, i));

      nir_def *tid = nir_load_scs_thread_index_agx(b);
      nir_def *hit = nir_load_scs_indexed_agx(
         b, 1, 32, tid, nir_imm_int(b, 0), .base = 64, .component = 4,
         .flags = 0);
      nir_def *idx = nir_iadd_imm(b, nir_imul_imm(b, hit, 12), 7);
      nir_def *data = load(b, address, idx, 1);
      vals[i] = nir_iadd_imm(b, nir_imul_imm(b, data, 3 + i), i);

      if (i < 3)
         nir_push_else(b, NULL);
   }

   nir_def *acc = vals[3];
   for (unsigned i = 3; i-- > 0;) {
      nir_pop_if(b, NULL);
      acc = nir_if_phi(b, vals[i], acc);
   }
   store(b, acc);

   CHECK(count_scs_loads(b, -1) == 4);
   CHECK(count_loads(b, -1) == 4);
   CHECK(run(b));
   CHECK(count_scs_loads(b, 0) == 1);
   CHECK(count_scs_loads(b, -1) == 1);
   CHECK(count_loads(b, 0) == 1);
   CHECK(count_loads(b, -1) == 1);
   ralloc_free(b->shader);
}

enum scs_hoist_neg_mode {
   SCS_HOIST_NEG_STORE = 0,
   SCS_HOIST_NEG_BARRIER,
   SCS_HOIST_NEG_NESTED_IF_STORE,
   SCS_HOIST_NEG_NONZERO_FLAGS,
   SCS_HOIST_NEG_UNIFORM_LOAD,
   SCS_HOIST_NEG_POSTDOM_WRITE,
};

static void
test_scs_negative_safety(enum scs_hoist_neg_mode mode)
{
   static const char *names[] = {
      "scs_hoist_neg_store",
      "scs_hoist_neg_barrier",
      "scs_hoist_neg_nested_if_store",
      "scs_hoist_neg_nonzero_flags",
      "scs_hoist_neg_uniform_load",
      "scs_hoist_neg_postdom_write",
   };
   nir_builder builder = begin(MESA_SHADER_COMPUTE, names[mode]);
   nir_builder *b = &builder;
   nir_def *res[2];

   if (mode == SCS_HOIST_NEG_POSTDOM_WRITE) {
      /* Arm 0 writes SCS, arm 1 reads SCS, and the post-dominating merge block
       * reads SCS: try_hoist_postdom must not hoist across arm 0's SCS write. */
      nir_push_if(b, nir_ult_imm(b, lane, 4));
      nir_def *tid0 = nir_load_scs_thread_index_agx(b);
      nir_store_scs_indexed_agx(b, lane, tid0, nir_imm_int(b, 0), .base = 64,
                                .component = 4);
      nir_def *a0 = nir_iadd_imm(b, lane, 1);
      nir_push_else(b, NULL);
      nir_def *tid1 = nir_load_scs_thread_index_agx(b);
      nir_def *v1 = nir_load_scs_indexed_agx(b, 1, 32, tid1, nir_imm_int(b, 0),
                                             .base = 64, .component = 4,
                                             .flags = 0);
      nir_def *a1 = nir_iadd_imm(b, v1, 2);
      nir_pop_if(b, NULL);
      nir_def *p = nir_if_phi(b, a0, a1);
      nir_def *tid2 = nir_load_scs_thread_index_agx(b);
      nir_def *post = nir_load_scs_indexed_agx(
         b, 1, 32, tid2, nir_imm_int(b, 0), .base = 64, .component = 4,
         .flags = 0);
      store(b, nir_iadd(b, p, post));

      CHECK(count_scs_loads(b, -1) == 2);
      CHECK(!run(b));
      CHECK(count_scs_loads(b, 0) == 1);
      CHECK(count_scs_loads(b, -1) == 2);
      ralloc_free(b->shader);
      return;
   }

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      nir_def *tid = nir_load_scs_thread_index_agx(b);
      if (mode == SCS_HOIST_NEG_STORE && arm == 0) {
         nir_store_scs_indexed_agx(b, lane, tid, nir_imm_int(b, 0),
                                   .base = 64, .component = 4);
      } else if (mode == SCS_HOIST_NEG_BARRIER && arm == 0) {
         nir_rt_scs_barrier_agx(b);
      } else if (mode == SCS_HOIST_NEG_NESTED_IF_STORE && arm == 0) {
         nir_push_if(b, nir_ieq_imm(b, lane, 1));
         nir_store_scs_indexed_agx(b, lane, tid, nir_imm_int(b, 0),
                                   .base = 64, .component = 4);
         nir_pop_if(b, NULL);
      }

      nir_def *v;
      if (mode == SCS_HOIST_NEG_NONZERO_FLAGS) {
         v = nir_load_scs_indexed_agx(
            b, 1, 32, tid, nir_imm_int(b, 0), .base = 64, .component = 4,
            .flags = AGX_NIR_SCS_TOUCH);
      } else if (mode == SCS_HOIST_NEG_UNIFORM_LOAD) {
         v = nir_load_scs_uniform_agx(
            b, 1, 32, tid, nir_imm_int(b, 0), .base = 24,
            .format = PIPE_FORMAT_R32_UINT, .component = 0, .flags = 0);
      } else {
         v = nir_load_scs_indexed_agx(b, 1, 32, tid, nir_imm_int(b, 0),
                                      .base = 64, .component = 4, .flags = 0);
      }
      res[arm] = nir_iadd_imm(b, v, arm + 1);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, res[0], res[1]));

   CHECK(count_scs_loads(b, -1) == 2);
   CHECK(!run(b));
   CHECK(count_scs_loads(b, 0) == 0);
   CHECK(count_scs_loads(b, -1) == 2);
   ralloc_free(b->shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_switch(false);
   test_switch(true);

   test_arms("plain", ARM_PLAIN, ARM_PLAIN, true, true);
   test_arms("later block", ARM_LATER_BLOCK, ARM_PLAIN, true, true);
   test_arms("later blocks", ARM_LATER_BLOCK, ARM_LATER_BLOCK, true, true);
   test_arms("uniform", ARM_PLAIN, ARM_PLAIN, false, false);
   test_arms("break, then", ARM_AFTER_BREAK, ARM_PLAIN, true, false);
   test_arms("break, else", ARM_PLAIN, ARM_AFTER_BREAK, true, false);
   test_arms("loop", ARM_AFTER_LOOP, ARM_PLAIN, true, false);
   test_arms("terminate", ARM_AFTER_TERMINATE, ARM_PLAIN, true, false);
   test_arms("conditional", ARM_CONDITIONAL, ARM_PLAIN, true, false);
   test_arms("writable", ARM_WRITABLE, ARM_WRITABLE, true, false);
   test_arms("other base", ARM_OTHER_BASE, ARM_PLAIN, true, false);
   test_arms("other address", ARM_OTHER_ADDRESS, ARM_PLAIN, true, false);
   test_arms("local input", ARM_LOCAL_INPUT, ARM_LOCAL_INPUT, true, false);

   test_uniform_beside_divergent();
   test_budget();
   test_pressure(false);
   test_pressure(true);
   test_scs_switch_hoist();
   test_scs_negative_safety(SCS_HOIST_NEG_STORE);
   test_scs_negative_safety(SCS_HOIST_NEG_BARRIER);
   test_scs_negative_safety(SCS_HOIST_NEG_NESTED_IF_STORE);
   test_scs_negative_safety(SCS_HOIST_NEG_NONZERO_FLAGS);
   test_scs_negative_safety(SCS_HOIST_NEG_UNIFORM_LOAD);
   test_scs_negative_safety(SCS_HOIST_NEG_POSTDOM_WRITE);

   glsl_type_singleton_decref();

   if (failures)
      fprintf(stderr, "%u checks failed\n", failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
