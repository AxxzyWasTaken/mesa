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
#include "util/u_math.h"
#include "agx_compiler.h"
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

static bool
run_no_cse(nir_builder *b)
{
   nir_validate_shader(b->shader, "before the pass");
   const bool progress = agx_nir_opt_hoist_if_loads(b->shader);
   nir_validate_shader(b->shader, "after the pass");
   return progress;
}

static unsigned
test_def_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return 0;

   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16));
}

struct test_live_walk {
   BITSET_WORD *live;
   unsigned halves;
};

static bool
test_walk_src(nir_src *src, void *data)
{
   struct test_live_walk *w = data;
   if (!BITSET_TEST(w->live, src->ssa->index)) {
      BITSET_SET(w->live, src->ssa->index);
      w->halves += test_def_halves(src->ssa);
   }
   return true;
}

/* Recompute exact peak live halves from fresh NIR liveness metadata. */
static unsigned
peak_live_halves(nir_function_impl *impl)
{
   nir_progress(true, impl, nir_metadata_none);
   nir_index_ssa_defs(impl);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_live_defs);

   void *mem = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem, nir_def *, impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   const unsigned words = BITSET_WORDS(impl->ssa_alloc);
   struct test_live_walk w = {
      .live = ralloc_array(mem, BITSET_WORD, words),
   };
   unsigned peak = 0;

   nir_foreach_block(block, impl) {
      memset(w.live, 0, words * sizeof(BITSET_WORD));
      w.halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (defs[i]) {
            BITSET_SET(w.live, i);
            w.halves += test_def_halves(defs[i]);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         test_walk_src(&nif->condition, &w);
      peak = MAX2(peak, w.halves);

      nir_foreach_instr_reverse(instr, block) {
         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, test_walk_src, &w);
         peak = MAX2(peak, w.halves);

         nir_def *def = nir_instr_def(instr);
         if (def && BITSET_TEST(w.live, def->index)) {
            BITSET_CLEAR(w.live, def->index);
            w.halves -= test_def_halves(def);
         }
      }
   }

   ralloc_free(mem);
   return peak;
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

static void
test_aliased_ro_and_barrier_hazards(void)
{
   /* 0: store_agx before aliased RO load_agx (no ACCESS_RESTRICT) -> blocked
    * 1: barrier before restrict RO load_agx -> blocked
    * 2: store_agx before restrict RO load_agx -> hoists (perf control)
    * 3: aliased RO load_agx before store_agx (no preceding write) -> hoists */
   static const char *names[] = {
      "hoist_neg_aliased_ro_after_store",
      "hoist_neg_restrict_ro_after_barrier",
      "hoist_pos_restrict_ro_after_store",
      "hoist_pos_aliased_ro_before_store",
   };

   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder builder = begin(MESA_SHADER_COMPUTE, names[mode]);
      nir_builder *b = &builder;
      nir_def *other_base = nir_load_preamble(b, 1, 64, .base = 16);
      enum gl_access_qualifier acc =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ((mode == 1 || mode == 2) ? ACCESS_RESTRICT
                                                              : 0));
      nir_def *res[2];

      nir_push_if(b, nir_ult_imm(b, lane, 4));
      for (unsigned arm = 0; arm < 2; ++arm) {
         if (arm)
            nir_push_else(b, NULL);

         if (arm == 0) {
            if (mode == 0 || mode == 2) {
               nir_store_agx(b, lane, other_base, lane,
                             .format = PIPE_FORMAT_R32_UINT);
            } else if (mode == 1) {
               nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_global);
            }
         }

         nir_def *v = nir_load_agx(b, 1, 32, address, lane, .access = acc,
                                   .format = PIPE_FORMAT_R32_UINT);

         if (arm == 0 && mode == 3) {
            nir_store_agx(b, lane, other_base, lane,
                          .format = PIPE_FORMAT_R32_UINT);
         }

         res[arm] = nir_iadd_imm(b, v, arm + 1);
      }
      nir_pop_if(b, NULL);
      store(b, nir_if_phi(b, res[0], res[1]));

      const bool expect_hoist = mode >= 2;
      CHECK(run(b) == expect_hoist);
      CHECK(count_loads(b, 0) == (expect_hoist ? 1u : 0u));
      CHECK(count_loads(b, -1) == (expect_hoist ? 1u : 2u));
      ralloc_free(b->shader);
   }
}

static void
test_disjoint_stores_and_unknown_side_effects(void)
{
   /* 0: store_shared before non-restrict RO load_agx -> hoists
    * 1: store_scratch before non-restrict RO load_agx -> hoists
    * 2: store_output before non-restrict RO load_agx (FS) -> hoists
    * 3: store_scs_indexed_agx before non-restrict RO load_agx -> hoists
    * 4: sample_mask_agx before restrict RO load_agx (FS) -> blocked
    * 5: intersect_ray_agx before restrict RO load_agx -> blocked */
   static const char *names[] = {
      "hoist_pos_disjoint_store_shared",
      "hoist_pos_disjoint_store_scratch",
      "hoist_pos_disjoint_store_output",
      "hoist_pos_disjoint_store_scs",
      "hoist_neg_restrict_after_sample_mask",
      "hoist_neg_restrict_after_intersect_ray",
   };

   static const nir_shader_compiler_options opts = {0};

   for (unsigned mode = 0; mode < 6; ++mode) {
      const bool is_fs = mode == 2 || mode == 4;
      nir_builder builder =
         begin(is_fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE, names[mode]);
      nir_builder *b = &builder;
      b->shader->options = &opts;
      if (mode == 0)
         b->shader->info.shared_size = 256;
      else if (mode == 1)
         b->shader->scratch_size = 256;

      enum gl_access_qualifier acc = (enum gl_access_qualifier)(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         (mode >= 4 ? ACCESS_RESTRICT : 0));
      nir_def *res[2];

      nir_push_if(b, nir_ult_imm(b, lane, 4));
      for (unsigned arm = 0; arm < 2; ++arm) {
         if (arm)
            nir_push_else(b, NULL);

         if (arm == 0) {
            if (mode == 0) {
               nir_store_shared(b, lane,
                                nir_u2u16(b, nir_ishl_imm(b, lane, 2)),
                                .align_mul = 4, .write_mask = 1);
            } else if (mode == 1) {
               nir_store_scratch(b, lane, nir_imm_int(b, 0), .align_mul = 4,
                                 .write_mask = 1);
            } else if (mode == 2) {
               nir_store_output(b, lane, nir_imm_int(b, 0), .write_mask = 1);
            } else if (mode == 3) {
               nir_def *tid = nir_load_scs_thread_index_agx(b);
               nir_store_scs_indexed_agx(b, lane, tid, nir_imm_int(b, 0),
                                         .base = 64, .component = 4);
            } else if (mode == 4) {
               nir_sample_mask_agx(b, nir_imm_intN_t(b, 0xff, 16),
                                   nir_imm_intN_t(b, 0, 16));
            } else {
               nir_intersect_ray_agx(b, nir_imm_int64(b, 0x100),
                                     nir_imm_int64(b, 0x200),
                                     nir_imm_int(b, 0), nir_imm_int(b, 1),
                                     lane);
            }
         }

         nir_def *v = nir_load_agx(b, 1, 32, address, lane, .access = acc,
                                   .format = PIPE_FORMAT_R32_UINT);
         res[arm] = nir_iadd_imm(b, v, arm + 1);
      }
      nir_pop_if(b, NULL);
      store(b, nir_if_phi(b, res[0], res[1]));

      const bool expect_hoist = mode < 4;
      CHECK(run(b) == expect_hoist);
      CHECK(count_loads(b, 0) == (expect_hoist ? 1u : 0u));
      CHECK(count_loads(b, -1) == (expect_hoist ? 1u : 2u));
      ralloc_free(b->shader);
   }
}

/* Pre-dominating defs whose last uses inside both arms move to `pre` free
 * their registers before the if instead of inside it. If a surviving use (such
 * as after the if) keeps them alive, hoisting must not exceed the budget. */
static void
test_killed_pre_def(bool used_after)
{
   nir_builder builder = begin(
      MESA_SHADER_COMPUTE,
      used_after ? "killed pre-def kept alive" : "killed pre-def freed");
   nir_builder *b = &builder;

   enum { KEEP = 50, DEAD = 8 };
   nir_def *keep[KEEP], *dead[DEAD];
   for (unsigned i = 0; i < KEEP; ++i)
      keep[i] = nir_imul_imm(b, lane, 3 + 2 * i);
   for (unsigned i = 0; i < DEAD; ++i)
      dead[i] = nir_imul_imm(b, lane, 501 + 2 * i);

   /* Raise shader peak so headroom at pre is strictly < 8 halves (the size of
    * the vec4 load), while freeing the 16 halves of dead[0..7] yields negative
    * net pressure. */
   nir_def *tmp0 = nir_iadd_imm(b, lane, 11);
   nir_def *tmp1 = nir_iadd_imm(b, lane, 13);
   nir_def *tmp2 = nir_iadd_imm(b, lane, 17);
   nir_def *extra = nir_ixor(b, nir_iadd(b, tmp0, tmp1), tmp2);

   nir_def *arm_res[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      /* Arm-specific work before the common load sets arm_peak above
       * s->out[pre] so a positive net live delta (+8) exceeds then_limit/
       * else_limit, whereas killing dead[0..7] (-16 + 8 = -8) fits. */
      nir_def *t0 = nir_imul_imm(b, extra, 3 + arm);
      nir_def *t1 = nir_imul_imm(b, extra, 5 + arm);
      nir_def *t2 = nir_imul_imm(b, extra, 7 + arm);
      nir_def *t3 = nir_imul_imm(b, extra, 11 + arm);
      nir_def *t4 = nir_imul_imm(b, extra, 13 + arm);
      nir_def *t5 = nir_imul_imm(b, extra, 17 + arm);
      nir_def *arm_pre = nir_ixor(b, nir_ixor(b, nir_iadd(b, t0, t1),
                                              nir_iadd(b, t2, t3)),
                                  nir_iadd(b, t4, t5));

      nir_def *a0 = nir_iadd(b, dead[0], dead[1]);
      nir_def *a1 = nir_iadd(b, dead[2], dead[3]);
      nir_def *a2 = nir_iadd(b, dead[4], dead[5]);
      nir_def *a3 = nir_iadd(b, dead[6], dead[7]);
      nir_def *idx = nir_iadd(b, nir_iadd(b, a0, a1), nir_iadd(b, a2, a3));
      nir_def *v = load(b, address, idx, 4);
      nir_def *s = nir_iadd(b, nir_channel(b, v, 0), nir_channel(b, v, 1));
      s = nir_iadd(b, s, nir_iadd(b, nir_channel(b, v, 2), nir_channel(b, v, 3)));
      arm_res[arm] = arm ? nir_ixor(b, s, arm_pre) : nir_iadd(b, s, arm_pre);
   }
   nir_pop_if(b, NULL);

   nir_def *out = nir_if_phi(b, arm_res[0], arm_res[1]);
   for (unsigned i = KEEP; i-- > 0;)
      out = nir_ixor(b, out, keep[i]);
   if (used_after) {
      for (unsigned i = DEAD; i-- > 0;)
         out = nir_ixor(b, out, dead[i]);
   }
   store(b, out);

   CHECK(run(b) == !used_after);
   CHECK(count_loads(b, 0) == !used_after);
   ralloc_free(b->shader);
}

/* More than MAX_TRIES (32) higher-live candidate prefixes must not starve a
 * lower-live prefix earlier in the arm. */
static void
test_smart_tries(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "smart tries");
   nir_builder *b = &builder;

   enum { EXTRA = 40, CROWD = 56 };
   nir_def *arm_res[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      /* First load: only 2 halves live — fits within arm headroom. */
      nir_def *v0 = load(b, address, lane, 1);

      /* Second load: 8 halves live across the crowded section — exceeds
       * headroom. Followed by 40 scalar loads folded into one accumulator so
       * every trailing prefix stays within MAX_LIVE_HALVES (64) at >= 10
       * halves live, creating > 32 failing prefixes ahead of v0. */
      nir_def *big = load(b, address, nir_iadd_imm(b, lane, 100), 4);
      nir_def *acc = nir_channel(b, big, 0);
      for (unsigned i = 0; i < EXTRA; ++i) {
         nir_def *li = load(b, address, nir_iadd_imm(b, lane, 200 + i), 1);
         acc = nir_ixor(b, acc, li);
      }

      /* Crowded section before the loads are consumed: leaves headroom for v0
       * (2 halves) but not for big + acc (10 halves). */
      nir_def *crowd[CROWD];
      for (unsigned i = 0; i < CROWD; ++i)
         crowd[i] = nir_imul_imm(b, lane, 3 + 2 * i + 1000 * arm);
      nir_def *csum = lane;
      for (unsigned i = CROWD; i-- > 0;)
         csum = nir_ixor(b, nir_ishl_imm(b, csum, 1), crowd[i]);

      nir_def *bsum = nir_iadd(
         b, nir_iadd(b, nir_channel(b, big, 0), nir_channel(b, big, 1)),
         nir_iadd(b, nir_channel(b, big, 2), nir_channel(b, big, 3)));
      nir_def *tot = nir_iadd(b, nir_iadd(b, v0, acc), nir_iadd(b, bsum, csum));
      arm_res[arm] = arm ? nir_ixor(b, tot, lane) : nir_iadd(b, tot, lane);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(run(b));
   CHECK(count_loads(b, 0) == 1);
   ralloc_free(b->shader);
}

static unsigned
count_atomics(nir_builder *b, int depth)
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
         if (nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_global_atomic_agx &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static nir_def *
emit_guarded_switch(nir_builder *b, nir_def *key, nir_def *flag,
                    unsigned lo, unsigned n)
{
   if (n == 1) {
      nir_push_if(b, flag);
      nir_def *v = load(b, address, nir_ishl_imm(b, lane, 2), 1);
      nir_pop_if(b, NULL);
      nir_def *gv = nir_if_phi(b, v, nir_imm_int(b, 0));

      nir_push_if(b, flag);
      nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);

      return nir_iadd_imm(b, nir_imul_imm(b, gv, 3 + lo), lo);
   }

   nir_push_if(b, nir_ult_imm(b, key, lo + n / 2));
   nir_def *x = emit_guarded_switch(b, key, flag, lo, n / 2);
   nir_push_else(b, NULL);
   nir_def *y = emit_guarded_switch(b, key, flag, lo + n / 2, n - n / 2);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, x, y);
}

/* Identical leading single-block if diamonds containing guarded loads and
 * fire-and-forget commutative atomics climb a divergent switch tree. */
static void
test_leading_if_hoist(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "leading if hoist");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   store(b, emit_guarded_switch(b, key, flag, 0, 4));

   CHECK(count_loads(b, -1) == 4);
   CHECK(count_atomics(b, -1) == 4);
   CHECK(run(b));
   /* Both guarded diamonds climb to depth 1 (inside their hoisted if at top). */
   CHECK(count_loads(b, -1) == 1);
   CHECK(count_loads(b, 1) == 1);
   CHECK(count_atomics(b, -1) == 1);
   CHECK(count_atomics(b, 1) == 1);
   CHECK(!run(b));
   ralloc_free(b->shader);
}

enum cf_neg_kind {
   CF_NEG_ATOMIC_USED,
   CF_NEG_ATOMIC_XCHG,
   CF_NEG_ATOMIC_VOLATILE,
   CF_NEG_WRITABLE_LOAD,
   CF_NEG_BARRIER,
   CF_NEG_DIFF_COND,
};

static void
test_leading_if_safety(const char *name, enum cf_neg_kind kind)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, name);
   nir_builder *b = &builder;
   nir_def *flag0 = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *flag1 = nir_ine_imm(b, nir_iand_imm(b, lane, 16), 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      nir_def *cond = (kind == CF_NEG_DIFF_COND && arm) ? flag1 : flag0;
      nir_push_if(b, cond);
      nir_def *inner = nir_imm_int(b, 0);
      switch (kind) {
      case CF_NEG_ATOMIC_USED:
         inner = nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
         break;
      case CF_NEG_ATOMIC_XCHG:
         nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                               .atomic_op = nir_atomic_op_xchg);
         break;
      case CF_NEG_ATOMIC_VOLATILE:
         nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                               .atomic_op = nir_atomic_op_iadd,
                               .access = ACCESS_VOLATILE);
         break;
      case CF_NEG_WRITABLE_LOAD:
         inner = nir_load_agx(b, 1, 32, address, lane,
                              .format = PIPE_FORMAT_R32_UINT);
         break;
      case CF_NEG_BARRIER:
         inner = load(b, address, lane, 1);
         nir_barrier(b, .execution_scope = SCOPE_SUBGROUP);
         break;
      case CF_NEG_DIFF_COND:
         inner = load(b, address, lane, 1);
         break;
      }
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, inner, nir_imm_int(b, 0));
      arm_res[arm] = arm ? nir_imul_imm(b, phi, 5) : nir_iadd_imm(b, phi, 1);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   const unsigned atomics_before = count_atomics(b, -1);
   CHECK(!run(b));
   CHECK(count_loads(b, -1) == loads_before);
   CHECK(count_atomics(b, -1) == atomics_before);
   ralloc_free(b->shader);
}

/* Trigger 1: two distinct load_consts in ift_t / ift_e matching a single
 * shared load_const in be_lead must not pair the shared instruction twice or
 * double-remove it. */
static void
test_leading_if_no_double_remove(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if no double remove");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_def *sit1 = nir_imm_int(b, 42);
      nir_def *vt = nir_load_constant_agx(b, 1, 32, address, sit1, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(b, NULL);
      nir_def *sit2 = nir_imm_int(b, 42);
      nir_def *ve = nir_load_constant_agx(b, 1, 32, address, sit2, .base = 1,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, vt, ve);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *sie = nir_imm_int(b, 42);
      nir_push_if(b, flag);
      nir_def *vt = nir_load_constant_agx(b, 1, 32, address, sie, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(b, NULL);
      nir_def *ve = nir_load_constant_agx(b, 1, 32, address, sie, .base = 1,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, vt, ve);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_loads(b, -1) == loads_before);
   ralloc_free(b->shader);
}

/* Trigger 2: arm-local %a matched against pre-dominating %a_pre must not
 * poison the pre-available map and allow %b = ineg %a (in ift_t) to hoist to
 * pre when matching %b_lead = ineg %a_pre (in be_lead). */
static void
test_leading_if_no_dom_violation(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if no dom violation");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *a_pre = nir_imm_int(b, 1);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_def *a = nir_imm_int(b, 1);
      nir_def *b_local = nir_ineg(b, a);
      nir_def *x1 = load(b, address, a, 1);
      nir_def *x2 = load(b, address, b_local, 1);
      nir_def *sum = nir_iadd(b, x1, x2);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, sum, zero);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *b_lead = nir_ineg(b, a_pre);
      nir_push_if(b, flag);
      nir_def *a_e = nir_imm_int(b, 1);
      nir_def *b_e = nir_ineg(b, a_e);
      (void)b_e;
      nir_def *x1 = load(b, address, a_pre, 1);
      nir_def *x2 = load(b, address, b_lead, 1);
      nir_def *sum = nir_iadd(b, x1, x2);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, sum, zero);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_loads(b, -1) == loads_before);
   ralloc_free(b->shader);
}

/* Defensive guard: if the then-side atomic is unused but the else-side atomic
 * has a use, cf_hoist_intr_ok(ae) must reject hoisting. */
static void
test_leading_if_asymmetric_atomic_used(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if asymmetric atomic used");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, zero, zero);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, flag);
      nir_def *ret = nir_global_atomic_agx(b, 32, address, lane,
                                           nir_imm_int(b, 1),
                                           .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, ret, zero);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned atomics_before = count_atomics(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_atomics(b, -1) == atomics_before);
   ralloc_free(b->shader);
}

/* Cumulative live halves across consecutive hoisted leading diamonds at an if
 * are bounded by MAX_CF_HOIST_CUMULATIVE_HALVES (32 = four vec4 diamonds). */
static void
test_leading_if_cumulative_budget(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if cumulative budget");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *zero = nir_imm_ivec4(b, 0, 0, 0, 0);
   enum { DIAMONDS = 6 };
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *vals[DIAMONDS];
      for (unsigned i = 0; i < DIAMONDS; ++i) {
         nir_push_if(b, flag);
         nir_def *v = load(b, address, nir_iadd_imm(b, lane, 16 * (i + 1)), 4);
         nir_pop_if(b, NULL);
         vals[i] = nir_if_phi(b, v, zero);
      }
      nir_def *acc = vals[0];
      for (unsigned i = 1; i < DIAMONDS; ++i)
         acc = arm ? nir_ixor(b, acc, vals[i]) : nir_iadd(b, acc, vals[i]);
      arm_res[arm] = nir_channel(b, acc, 0);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(count_loads(b, -1) == 2 * DIAMONDS);
   CHECK(run(b));
   CHECK(count_loads(b, 1) == 4);
   CHECK(count_loads(b, 2) == 2 * (DIAMONDS - 4));
   CHECK(count_loads(b, -1) == 4 + 2 * (DIAMONDS - 4));
   ralloc_free(b->shader);
}

/* Regression test: try_hoist_postdom_arm() must clear s->killed before calling
 * find_prefixes() so stale killed pre-defs from an earlier try_hoist() cannot
 * mask the live-register peak of a subsequent postdom hoist. */
static void
test_postdom_ignores_stale_killed_pre(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "postdom ignores stale killed pre");
   nir_builder *b = &builder;
   nir_def *ucond = nir_ult_imm(b, nir_load_preamble(b, 1, 32, .base = 16), 4);

   enum { KEEP = 55, DEAD = 2, ELSE_ONLY = 8 };
   nir_def *keep[KEEP], *dead[DEAD], *else_only[ELSE_ONLY];
   for (unsigned i = 0; i < KEEP; ++i)
      keep[i] = nir_imul_imm(b, lane, 3 + 2 * i);
   for (unsigned i = 0; i < DEAD; ++i)
      dead[i] = nir_imul_imm(b, lane, 501 + 2 * i);

   /* First if (divergent): try_hoist() populates s->killed with dead[0..1]
    * (4 halves freed at pair 0) and hoists the common load. */
   nir_def *r1[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *idx1 = nir_iadd(b, dead[0], dead[1]);
      nir_def *v1 = load(b, address, idx1, 1);
      r1[arm] = arm ? nir_imul_imm(b, v1, 3) : nir_iadd_imm(b, v1, 1);
   }
   nir_pop_if(b, NULL);
   nir_def *p1 = nir_if_phi(b, r1[0], r1[1]);

   /* Live here: keep[56] (112) + lane (2) + ucond (1) + p1 (2) = 117 halves.
    * Add else_only[8] (16 halves) live out of pre2 into if2->else -> 133h. */
   for (unsigned i = 0; i < ELSE_ONLY; ++i)
      else_only[i] = nir_imul_imm(b, p1, 701 + 2 * i);

   /* Raise shader peak to ~143h (<= 144h RT budget) before if2 via short-lived
    * temps that die before pre2's end. */
   nir_def *pk[5];
   for (unsigned i = 0; i < 5; ++i)
      pk[i] = nir_imul_imm(b, lane, 901 + 2 * i);
   nir_def *pksum = pk[0];
   for (unsigned i = 1; i < 5; ++i)
      pksum = nir_ixor(b, pksum, pk[i]);
   p1 = nir_ixor(b, p1, pksum);

   /* Second if (uniform): try_hoist() returns early without touching s->killed,
    * then try_hoist_postdom_arm() compares if2->then against merge2.
    * The common chain computes:
    *   pair 0: a0 = lane + 1 (2h)
    *   pair 1: v2 = load(a0, 4) (8h; peak +10h while a0 is read)
    *   pair 2: s2 = vec2(v2.x + v2.z, v2.y + v2.w) (4h; peak +12h while v2 is
    *           read, net +4h).
    * In if2->else, a pair of arm-local temps push else_peak to ~139h so the
    * shorter prefix [a0, v2] (+8h -> 147h > 144h) fails check_other_arm_postdom
    * while [a0, v2, s2] (+4h -> 143h <= 144h) passes check_other_arm_postdom.
    * With out[pre2] = 133h and pre_limit = 143h, [a0, v2, s2] needs
    * prefix->most = 12h (133 + 12 = 145h > 143h -> rejected). Stale s->killed
    * (-4h at pair 0) would falsely cut prefix->most to 8h (133 + 8 = 141h <=
    * 143h) and prefix->live to 0h, letting if2 hoist and blow past budget. */
   nir_push_if(b, ucond);
   nir_def *ta0 = nir_iadd_imm(b, lane, 1);
   nir_def *tv2 = load(b, address, ta0, 4);
   nir_def *ts2 = nir_iadd(b, nir_channels(b, tv2, 0x3),
                           nir_channels(b, tv2, 0xc));
   nir_def *tres = nir_iadd(b, nir_channel(b, ts2, 0), nir_channel(b, ts2, 1));
   nir_push_else(b, NULL);
   nir_def *et0 = nir_imul_imm(b, p1, 19);
   nir_def *et1 = nir_imul_imm(b, p1, 23);
   nir_def *et2 = nir_imul_imm(b, p1, 29);
   nir_def *eres = nir_ixor(b, nir_iadd(b, et0, et1), et2);
   for (unsigned i = 0; i < ELSE_ONLY; ++i)
      eres = nir_ixor(b, eres, else_only[i]);
   nir_pop_if(b, NULL);

   nir_def *p2 = nir_if_phi(b, tres, eres);
   nir_def *ma0 = nir_iadd_imm(b, lane, 1);
   nir_def *mv2 = load(b, address, ma0, 4);
   nir_def *ms2 = nir_iadd(b, nir_channels(b, mv2, 0x3),
                           nir_channels(b, mv2, 0xc));
   nir_def *mres = nir_iadd(b, nir_channel(b, ms2, 0), nir_channel(b, ms2, 1));

   nir_def *out = nir_ixor(b, p2, mres);
   for (unsigned i = KEEP; i-- > 0;)
      out = nir_ixor(b, out, keep[i]);
   store(b, out);

   const unsigned peak_before = peak_live_halves(b->impl);
   CHECK(peak_before <= AGX_AGX3B_RT_REGISTER_BUDGET);
   /* Only if1's single load should hoist; if2's postdom load must stay. */
   CHECK(run(b));
   CHECK(count_loads(b, 1) == 1);
   CHECK(count_loads(b, 0) == 2);
   CHECK(peak_live_halves(b->impl) <= peak_before);
   ralloc_free(b->shader);
}

/* Helper to fold all 8 channels of two vec4 defs into one scalar. */
static nir_def *
fold_two_vec4(nir_builder *b, nir_def *a, nir_def *c)
{
   nir_def *s = nir_iadd(b, a, c);
   return nir_iadd(b, nir_iadd(b, nir_channel(b, s, 0), nir_channel(b, s, 1)),
                   nir_iadd(b, nir_channel(b, s, 2), nir_channel(b, s, 3)));
}

/* Regression test: when try_hoist_postdom_arm() rewrites merge defs `e0, e1`
 * to hoisted arm defs `t0, t1`, liveness bits must be copied onto `t0, t1` so
 * a subsequent if reading `t0, t1` does not treat them as killed when they
 * remain live after that if (either directly in `after2` or across an
 * enclosing loop back-edge). */
static void
test_postdom_rewrite_liveness(bool loop_backedge)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE,
                               loop_backedge
                                  ? "postdom rewrite liveness loop backedge"
                                  : "postdom rewrite liveness after if");
   nir_builder *b = &builder;
   nir_def *ucond = nir_ult_imm(b, nir_load_preamble(b, 1, 32, .base = 16), 4);

   enum { KEEP = 48 };
   nir_def *keep[KEEP];
   for (unsigned i = 0; i < KEEP; ++i)
      keep[i] = nir_imul_imm(b, lane, 3 + 2 * i);

   nir_def *init0 = nir_imm_ivec4(b, 1, 2, 3, 4);
   nir_def *init1 = nir_imm_ivec4(b, 5, 6, 7, 8);
   nir_block *pre_loop = NULL, *hdr = NULL;
   nir_phi_instr *lp0 = NULL, *lp1 = NULL;
   nir_def *seed = lane;

   if (loop_backedge) {
      pre_loop = nir_cursor_current_block(b->cursor);
      nir_push_loop(b);
      hdr = nir_cursor_current_block(b->cursor);
      lp0 = nir_phi_instr_create(b->shader);
      nir_def_init(&lp0->instr, &lp0->def, 4, 32);
      nir_phi_instr_add_src(lp0, pre_loop, init0);

      lp1 = nir_phi_instr_create(b->shader);
      nir_def_init(&lp1->instr, &lp1->def, 4, 32);
      nir_phi_instr_add_src(lp1, pre_loop, init1);

      /* Consume loop phis immediately at header so they do not add pressure
       * inside if2; only the back-edge keeps e0/e1 live leaving if2. */
      seed = nir_ixor(b, lane, fold_two_vec4(b, &lp0->def, &lp1->def));
   }

   /* if1 (uniform, empty else): try_hoist_postdom_arm() hoists (t0, e0) and
    * (t1, e1) (16 halves) from (if1->then, merge1) to pre1, rewriting e -> t. */
   nir_push_if(b, ucond);
   nir_def *t0 = load(b, address, lane, 4);
   nir_def *t1 = load(b, address, nir_iadd_imm(b, lane, 4), 4);
   nir_def *tfold = nir_ixor(b, seed, fold_two_vec4(b, t0, t1));
   nir_pop_if(b, NULL);
   nir_def *p1 = nir_if_phi(b, tfold, seed);

   nir_def *e0 = load(b, address, lane, 4);
   nir_def *e1 = load(b, address, nir_iadd_imm(b, lane, 4), 4);

   /* Live entering if2: keep[48] (96) + lane (2) + ucond (1) + p1 (2) +
    * e0 (8) + e1 (8) = 117 halves. Inside each arm of if2, arm-local temps
    * add +20h -> ~137h (<= 144h RT budget). Hoisting v2 (+8h) across those
    * temps would push peak to ~145h > 144h UNLESS e0/e1 (rewritten to t0/t1,
    * 16h) were falsely treated as killed by if2 (-16h + 8h = -8h). */
   nir_def *r2[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *w[10];
      for (unsigned i = 0; i < 10; ++i)
         w[i] = nir_imul_imm(b, p1, 3 + 2 * i + 100 * arm);
      nir_def *arm_pre = w[0];
      for (unsigned i = 10; i-- > 1;)
         arm_pre = nir_ixor(b, arm_pre, w[i]);

      nir_def *idx2 = fold_two_vec4(b, e0, e1);
      nir_def *v2 = load(b, address, idx2, 4);
      nir_def *s2 =
         nir_iadd(b, nir_iadd(b, nir_channel(b, v2, 0), nir_channel(b, v2, 1)),
                  nir_iadd(b, nir_channel(b, v2, 2), nir_channel(b, v2, 3)));
      r2[arm] = arm ? nir_ixor(b, s2, arm_pre) : nir_iadd(b, s2, arm_pre);
   }
   nir_pop_if(b, NULL);
   nir_def *p2 = nir_if_phi(b, r2[0], r2[1]);

   nir_def *out;
   if (loop_backedge) {
      /* In the loop-backedge case, e0/e1 have NO instruction use in after2;
       * they are kept live leaving if2 solely by the loop-header phis whose
       * block index is strictly less than pre2->index. */
      nir_push_if(b, nir_ieq_imm(b, p2, 77));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_block *latch = nir_cursor_current_block(b->cursor);
      nir_phi_instr_add_src(lp0, latch, e0);
      nir_phi_instr_add_src(lp1, latch, e1);
      nir_instr_insert(nir_before_block(hdr), &lp0->instr);
      nir_instr_insert(nir_before_block(hdr), &lp1->instr);
      nir_pop_loop(b, NULL);

      out = p2;
   } else {
      out = nir_ixor(b, p2, fold_two_vec4(b, e0, e1));
   }

   for (unsigned i = KEEP; i-- > 0;)
      out = nir_ixor(b, out, keep[i]);
   store(b, out);

   const unsigned peak_before = peak_live_halves(b->impl);
   CHECK(peak_before <= AGX_AGX3B_RT_REGISTER_BUDGET);
   /* if1's two postdom loads hoist to pre1 (depth 0 or 1); if2's common vec4
    * load must NOT hoist because t0/t1 remain live leaving if2. */
   const int if1_pre_depth = loop_backedge ? 1 : 0;
   const int if2_arm_depth = loop_backedge ? 2 : 1;
   CHECK(run(b));
   CHECK(count_loads(b, if1_pre_depth) == 2);
   CHECK(count_loads(b, if2_arm_depth) == 2);
   CHECK(count_loads(b, -1) == 4);
   CHECK(peak_live_halves(b->impl) <= peak_before);
   ralloc_free(b->shader);
}

static void
test_narrow_into_wide_const_slices(bool then_wide, bool full_cover)
{
   nir_builder builder = begin(
      MESA_SHADER_COMPUTE,
      full_cover ? (then_wide ? "slice const full then_wide"
                              : "slice const full else_wide")
                 : (then_wide ? "slice const partial then_wide"
                              : "slice const partial else_wide"));
   nir_builder *b = &builder;
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      const bool is_wide = (arm == 0) == then_wide;
      nir_def *x, *z, *extra;
      if (is_wide) {
         /* Single wide load covering bytes +16, +20, +24 (or +16, +20). */
         nir_def *idx_wide = nir_imm_int(b, 1);
         nir_def *w = nir_load_constant_agx(b, full_cover ? 2 : 3, 32, address,
                                            idx_wide, .base = 2,
                                            .format = PIPE_FORMAT_R32_UINT);
         x = nir_channel(b, w, 0);
         z = nir_channel(b, w, full_cover ? 1 : 2);
         extra = full_cover ? nir_imm_int(b, 7) : nir_channel(b, w, 1);
      } else {
         /* Two disjoint scalar loads with differing index/shift encodings:
          * +16 = (1 << (2 + 2)) and +24 = (3 << (2 + 1)) (or +20 = (5 << 2)). */
         nir_def *idx_x = nir_imm_int(b, 1);
         x = nir_load_constant_agx(b, 1, 32, address, idx_x, .base = 2,
                                   .format = PIPE_FORMAT_R32_UINT);
         nir_def *idx_z = nir_imm_int(b, full_cover ? 5 : 3);
         z = nir_load_constant_agx(b, 1, 32, address, idx_z,
                                   .base = full_cover ? 0 : 1,
                                   .format = PIPE_FORMAT_R32_UINT);
         extra = nir_imm_int(b, 11);
      }

      /* Downstream ALU + dependent load consuming both sliced channels. */
      nir_def *a = nir_ubfe_imm(b, x, 0, 16);
      nir_def *c = nir_ushr_imm(b, z, 16);
      nir_def *dep_idx = nir_iadd(b, nir_iadd(b, a, c), lane);
      nir_def *dep = load(b, address, dep_idx, 1);
      arm_res[arm] = nir_iadd(b, nir_imul_imm(b, dep, 3 + arm), extra);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned peak_before = peak_live_halves(b->impl);
   CHECK(count_loads(b, -1) == 5);
   CHECK(run(b));
   /* Both narrow scalar slices + dependent load hoist to depth 0. */
   CHECK(count_loads(b, 0) == 3);
   /* Wide load stays in its arm if partially used, or is removed if dead. */
   CHECK(count_loads(b, 1) == (full_cover ? 0u : 1u));
   CHECK(count_loads(b, -1) == (full_cover ? 3u : 4u));
   CHECK(peak_live_halves(b->impl) <= peak_before + 4);
   CHECK(!run(b));
   ralloc_free(b->shader);
}

static void
test_narrow_into_wide_dynamic_slice(bool then_wide)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE,
                               then_wide ? "slice dyn then_wide"
                                         : "slice dyn else_wide");
   nir_builder *b = &builder;
   nir_def *dyn_off = nir_ishl_imm(b, lane, 6);
   const unsigned base_off32 =
      (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) | AGX_NIR_MEMORY_INDEX_BYTES;
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_RESTRICT);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      const bool is_wide = (arm == 0) == then_wide;
      nir_def *x, *extra;
      if (is_wide) {
         nir_def *w = nir_load_agx(b, 4, 32, address, dyn_off, .access = ro,
                                   .base = base_off32,
                                   .format = PIPE_FORMAT_R32_UINT);
         x = nir_channel(b, w, 0);
         extra = nir_fadd(b, nir_channel(b, w, 1),
                          nir_fadd(b, nir_channel(b, w, 2),
                                   nir_channel(b, w, 3)));
      } else {
         x = nir_load_agx(b, 1, 32, address, dyn_off, .access = ro,
                          .base = base_off32, .format = PIPE_FORMAT_R32_UINT);
         extra = nir_imm_float(b, 2.0f);
      }

      nir_def *n = nir_frsq(b, nir_ffma(b, x, x, nir_imm_float(b, 1.0f)));
      arm_res[arm] = nir_fadd(b, nir_fmul_imm(b, n, (float)(arm + 1)), extra);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(count_loads(b, -1) == 2);
   CHECK(run(b));
   CHECK(count_loads(b, 0) == 1);
   CHECK(count_loads(b, 1) == 1);
   CHECK(!run(b));
   ralloc_free(b->shader);
}

static nir_def *
emit_slice_switch(nir_builder *b, nir_def *key, nir_def *dyn_off,
                  unsigned lo, unsigned n)
{
   if (n == 1) {
      const unsigned base_off32 =
         (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) | AGX_NIR_MEMORY_INDEX_BYTES;
      const enum gl_access_qualifier ro =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_RESTRICT);
      const bool narrow_hdr = (lo == 2 || lo == 7);
      const bool wide_o2w = (lo == 7);

      nir_def *hx, *hz, *hy;
      if (narrow_hdr) {
         hx = nir_load_constant_agx(b, 1, 32, address, nir_imm_int(b, 1),
                                    .base = 2, .format = PIPE_FORMAT_R32_UINT);
         hz = nir_load_constant_agx(b, 1, 32, address, nir_imm_int(b, 3),
                                    .base = 1, .format = PIPE_FORMAT_R32_UINT);
         hy = nir_imm_int(b, 13 + lo);
      } else {
         nir_def *hdr =
            nir_load_constant_agx(b, 3, 32, address, nir_imm_int(b, 1),
                                  .base = 2, .format = PIPE_FORMAT_R32_UINT);
         hx = nir_channel(b, hdr, 0);
         hy = nir_channel(b, hdr, 1);
         hz = nir_channel(b, hdr, 2);
      }

      nir_def *dep_idx = nir_iadd(b, nir_ubfe_imm(b, hx, 0, 16),
                                  nir_ushr_imm(b, hz, 16));
      nir_def *dep = load(b, address, dep_idx, 1);

      nir_def *ox, *oextra;
      if (wide_o2w) {
         nir_def *row = nir_load_agx(b, 4, 32, address, dyn_off, .access = ro,
                                     .base = base_off32,
                                     .format = PIPE_FORMAT_R32_UINT);
         ox = nir_channel(b, row, 0);
         oextra = nir_iadd(b, nir_channel(b, row, 1), nir_channel(b, row, 2));
      } else {
         ox = nir_load_agx(b, 1, 32, address, dyn_off, .access = ro,
                           .base = base_off32, .format = PIPE_FORMAT_R32_UINT);
         oextra = nir_imm_int(b, 100 + lo);
      }

      return nir_iadd(b, nir_imul_imm(b, nir_iadd(b, dep, ox), 3 + lo),
                      nir_iadd(b, hy, oextra));
   }

   nir_push_if(b, nir_ult_imm(b, key, lo + n / 2));
   nir_def *x = emit_slice_switch(b, key, dyn_off, lo, n / 2);
   nir_push_else(b, NULL);
   nir_def *y = emit_slice_switch(b, key, dyn_off, lo + n / 2, n - n / 2);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, x, y);
}

static void
test_narrow_into_wide_switch_tree(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "slice switch tree 8arm");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 7);
   nir_def *dyn_off = nir_ishl_imm(b, lane, 6);
   store(b, emit_slice_switch(b, key, dyn_off, 0, 8));

   CHECK(run(b));
   /* Depth 0 gets: hdr+16 (1), hdr+24 (1), dep (1), o2w+32 (1) = 4 loads! */
   CHECK(count_loads(b, 0) == 4);
   /* Surviving wide loads: sibling wide pairs (0+1, 4+5) merge hdr 32x3 at
    * depth 2 (2 loads); leaves 3, 6 keep hdr 32x3 and leaf 7 keeps o2w 32x4
    * at depth 3 (3 loads), down from 26 loads total to 9. */
   CHECK(count_loads(b, 2) == 2);
   CHECK(count_loads(b, 3) == 3);
   CHECK(count_loads(b, -1) == 9);
   CHECK(!run(b));
   ralloc_free(b->shader);
}

static void
test_narrow_into_wide_negative_guards(void)
{
   static const char *names[] = {
      "slice_neg_access_in_bounds",
      "slice_neg_access_robust_per_comp",
      "slice_neg_format_mismatch",
      "slice_neg_buffer_descriptor",
      "slice_neg_coherent",
      "slice_neg_unaligned_offset",
      "slice_neg_oob_offset",
      "slice_neg_mixed_vec_alu_use",
      "slice_neg_non_alu_use",
      "slice_neg_dyn_sign_extend",
   };

   for (unsigned mode = 0; mode < ARRAY_SIZE(names); ++mode) {
      nir_builder builder = begin(MESA_SHADER_COMPUTE, names[mode]);
      nir_builder *b = &builder;
      nir_def *dyn_off = nir_ishl_imm(b, lane, 6);
      const enum gl_access_qualifier ro =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_RESTRICT);
      nir_def *arm_res[2];

      nir_push_if(b, nir_ult_imm(b, lane, 4));
      for (unsigned arm = 0; arm < 2; ++arm) {
         if (arm)
            nir_push_else(b, NULL);

         if (mode == 0 || mode == 1) {
            enum gl_access_qualifier extra =
               mode == 0 ? ACCESS_IN_BOUNDS : ACCESS_ROBUST_PER_COMPONENT;
            nir_def *v = nir_load_constant_agx(
               b, arm ? 3 : 1, 32, address, nir_imm_int(b, 1), .base = 2,
               .access = arm ? extra : 0, .format = PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 2) {
            nir_def *v = nir_load_constant_agx(
               b, arm ? 3 : 1, 32, address, nir_imm_int(b, 1), .base = 2,
               .format = arm ? PIPE_FORMAT_R32_SINT : PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 3) {
            nir_def *v = nir_load_constant_agx(
               b, arm ? 3 : 1, 32, address, nir_imm_int(b, 1), .base = 2,
               .access = ACCESS_BUFFER_DESCRIPTOR_AGX,
               .format = PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 4) {
            nir_def *v = nir_load_agx(
               b, arm ? 3 : 1, 32, address, nir_imm_int(b, 1), .base = 2,
               .access = (enum gl_access_qualifier)(ro | ACCESS_COHERENT),
               .format = PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 5) {
            /* Unaligned +18 byte offset inside +16..+28 32x3 load. */
            const unsigned base_unaligned =
               (18u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) |
               AGX_NIR_MEMORY_INDEX_BYTES;
            nir_def *v =
               arm ? nir_load_constant_agx(b, 3, 32, address, nir_imm_int(b, 1),
                                           .base = 2,
                                           .format = PIPE_FORMAT_R32_UINT)
                   : nir_load_constant_agx(b, 1, 32, address, nir_imm_int(b, 0),
                                           .base = base_unaligned,
                                           .format = PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 6) {
            /* +28 is outside 32x3 at +16 (+16, +20, +24). */
            nir_def *v =
               arm ? nir_load_constant_agx(b, 3, 32, address, nir_imm_int(b, 1),
                                           .base = 2,
                                           .format = PIPE_FORMAT_R32_UINT)
                   : nir_load_constant_agx(b, 1, 32, address, nir_imm_int(b, 7),
                                           .base = 0,
                                           .format = PIPE_FORMAT_R32_UINT);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         } else if (mode == 7) {
            /* Wide arm has vector ALU reading .xy together when slicing .x. */
            if (arm) {
               nir_def *w = nir_load_constant_agx(b, 3, 32, address,
                                                  nir_imm_int(b, 1), .base = 2,
                                                  .format = PIPE_FORMAT_R32_UINT);
               nir_def *v2 = nir_iadd(b, nir_channels(b, w, 0x3),
                                      nir_imm_ivec2(b, 1, 2));
               arm_res[arm] = nir_iadd(b, nir_channel(b, v2, 0),
                                       nir_channel(b, v2, 1));
            } else {
               nir_def *s = nir_load_constant_agx(b, 1, 32, address,
                                                  nir_imm_int(b, 1), .base = 2,
                                                  .format = PIPE_FORMAT_R32_UINT);
               arm_res[arm] = nir_iadd_imm(b, s, 1);
            }
         } else if (mode == 8) {
            /* Wide arm passes vector directly to store_agx (non-ALU use). */
            if (arm) {
               nir_def *w = nir_load_constant_agx(b, 3, 32, address,
                                                  nir_imm_int(b, 1), .base = 2,
                                                  .format = PIPE_FORMAT_R32_UINT);
               nir_store_agx(b, w, nir_load_preamble(b, 1, 64, .base = 8), lane,
                             .format = PIPE_FORMAT_R32_UINT);
               arm_res[arm] = nir_channel(b, w, 0);
            } else {
               nir_def *s = nir_load_constant_agx(b, 1, 32, address,
                                                  nir_imm_int(b, 1), .base = 2,
                                                  .format = PIPE_FORMAT_R32_UINT);
               arm_res[arm] = nir_iadd_imm(b, s, 1);
            }
         } else {
            /* Dynamic src[1] with mismatched sign_extend. */
            const unsigned base_off32 =
               (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) |
               AGX_NIR_MEMORY_INDEX_BYTES;
            nir_def *v = nir_load_agx(b, arm ? 4 : 1, 32, address, dyn_off,
                                      .access = ro, .base = base_off32,
                                      .format = PIPE_FORMAT_R32_UINT,
                                      .sign_extend = arm != 0);
            arm_res[arm] =
               nir_iadd_imm(b, arm ? nir_channel(b, v, 0) : v, arm + 1);
         }
      }
      nir_pop_if(b, NULL);
      store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

      CHECK(!run(b));
      CHECK(count_loads(b, 0) == 0);
      CHECK(count_loads(b, -1) == 2);
      ralloc_free(b->shader);
   }
}

/* When a width-mismatched header load feeds a guarded fire-and-forget atomic
 * diamond that in turn precedes shared post-atomic loads, a single pass of
 * agx_nir_opt_hoist_if_loads() hoists the narrow header slice, then factors
 * the guarded atomic diamond, then hoists the newly unblocked post-atomic
 * loads (including a second narrow-into-wide slice). */
static void
test_slice_unblocks_guarded_atomic_and_post_loads(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "slice unblocks atomic and post loads");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *dyn_off = nir_ishl_imm(b, lane, 6);
   const unsigned base_off32 =
      (32u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) | AGX_NIR_MEMORY_INDEX_BYTES;
   const enum gl_access_qualifier ro =
      (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                 ACCESS_RESTRICT);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      nir_def *hx, *hy;
      if (arm == 0) {
         nir_def *hdr = nir_load_constant_agx(
            b, 3, 32, address, nir_imm_int(b, 1), .base = 2,
            .format = PIPE_FORMAT_R32_UINT);
         hx = nir_channel(b, hdr, 0);
         hy = nir_channel(b, hdr, 1);
      } else {
         hx = nir_load_constant_agx(b, 1, 32, address, nir_imm_int(b, 1),
                                    .base = 2, .format = PIPE_FORMAT_R32_UINT);
         hy = nir_imm_int(b, 19);
      }

      nir_push_if(b, flag);
      nir_global_atomic_agx(b, 32, address, hx, nir_imm_int(b, 1),
                            .access = ACCESS_COHERENT,
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);

      nir_def *ox, *oextra;
      if (arm == 1) {
         nir_def *row = nir_load_agx(b, 4, 32, address, dyn_off, .access = ro,
                                     .base = base_off32,
                                     .format = PIPE_FORMAT_R32_UINT);
         ox = nir_channel(b, row, 0);
         oextra = nir_iadd(b, nir_channel(b, row, 1), nir_channel(b, row, 2));
      } else {
         ox = nir_load_agx(b, 1, 32, address, dyn_off, .access = ro,
                           .base = base_off32, .format = PIPE_FORMAT_R32_UINT);
         oextra = nir_imm_int(b, 7);
      }

      arm_res[arm] = nir_iadd(b, nir_imul_imm(b, ox, 3 + arm),
                              nir_iadd(b, hy, oextra));
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(count_loads(b, -1) == 4);
   CHECK(count_atomics(b, -1) == 2);
   CHECK(run(b));
   /* Both narrow slices hoist to depth 0, guarded atomic climbs to depth 1,
    * and each arm keeps only its unhoisted wide load at depth 1. */
   CHECK(count_loads(b, 0) == 2);
   CHECK(count_loads(b, 1) == 2);
   CHECK(count_atomics(b, -1) == 1);
   CHECK(count_atomics(b, 1) == 1);
   CHECK(!run(b));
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
   test_aliased_ro_and_barrier_hazards();
   test_disjoint_stores_and_unknown_side_effects();
   test_killed_pre_def(false);
   test_killed_pre_def(true);
   test_smart_tries();
   test_leading_if_hoist();
   test_leading_if_safety("leading if atomic used", CF_NEG_ATOMIC_USED);
   test_leading_if_safety("leading if atomic xchg", CF_NEG_ATOMIC_XCHG);
   test_leading_if_safety("leading if atomic volatile", CF_NEG_ATOMIC_VOLATILE);
   test_leading_if_safety("leading if writable load", CF_NEG_WRITABLE_LOAD);
   test_leading_if_safety("leading if barrier", CF_NEG_BARRIER);
   test_leading_if_safety("leading if diff cond", CF_NEG_DIFF_COND);
   test_leading_if_no_double_remove();
   test_leading_if_no_dom_violation();
   test_leading_if_asymmetric_atomic_used();
   test_leading_if_cumulative_budget();
   test_postdom_ignores_stale_killed_pre();
   test_postdom_rewrite_liveness(false);
   test_postdom_rewrite_liveness(true);
   test_narrow_into_wide_const_slices(false, false);
   test_narrow_into_wide_const_slices(true, false);
   test_narrow_into_wide_const_slices(false, true);
   test_narrow_into_wide_const_slices(true, true);
   test_narrow_into_wide_dynamic_slice(false);
   test_narrow_into_wide_dynamic_slice(true);
   test_narrow_into_wide_switch_tree();
   test_narrow_into_wide_negative_guards();
   test_slice_unblocks_guarded_atomic_and_post_loads();

   glsl_type_singleton_decref();

   if (failures)
      fprintf(stderr, "%u checks failed\n", failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
