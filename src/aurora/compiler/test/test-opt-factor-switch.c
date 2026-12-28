/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_factor_switch: leading structured CF diamond factoring
 * across multi-arm divergent switch trees, partial wide-load matching, nested
 * subtree switch recursion, access-qualifier combining, and fail-closed safety.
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

static nir_def *lane, *addr1, *out_addr;

static nir_builder
begin(const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "%s", name);
   lane = nir_load_local_invocation_index(&b);
   addr1 = nir_load_preamble(&b, 1, 64, .base = 8);
   out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   return b;
}

static void
store_out(nir_builder *b, nir_def *val, unsigned idx_off)
{
   nir_store_agx(b, val, out_addr, nir_iadd_imm(b, lane, idx_off),
                 .format = PIPE_FORMAT_R32_UINT);
}

static nir_def *
load_ro(nir_builder *b, nir_def *base, nir_def *idx, unsigned comps,
        unsigned base_imm, enum gl_access_qualifier access)
{
   return nir_load_constant_agx(
      b, comps, 32, base, idx, .base = base_imm,
      .format = PIPE_FORMAT_R32_UINT,
      .access = access | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

static unsigned
count_intr(nir_builder *b, nir_intrinsic_op op, int depth)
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
         if (nir_instr_as_intrinsic(instr)->intrinsic == op &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static unsigned
count_loads(nir_builder *b, int depth)
{
   return count_intr(b, nir_intrinsic_load_constant_agx, depth) +
          count_intr(b, nir_intrinsic_load_agx, depth);
}

static nir_intrinsic_instr *
find_first_intr(nir_builder *b, nir_intrinsic_op op)
{
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return nir_instr_as_intrinsic(instr);
      }
   }
   return NULL;
}

static bool
run_pass(nir_builder *b)
{
   nir_validate_shader(b->shader, "before agx_nir_opt_factor_switch");
   const bool p = agx_nir_opt_factor_switch(b->shader);
   nir_validate_shader(b->shader, "after agx_nir_opt_factor_switch");
   return p;
}

/* --------------------------------------------------------------------------
 * Test 1: Leading structured CF diamonds (guarded load + phi, then guarded
 * global atomic with intervening readonly vs writable load in one arm).
 * -------------------------------------------------------------------------- */
static nir_def *
emit_lead_cf_arm(nir_builder *b, nir_def *ptr, nir_def *vis_cond, unsigned id,
                 bool intervening_ro, bool intervening_rw)
{
   nir_push_if(b, nir_ine_imm(b, ptr, 0));
   nir_def *hdr = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
   nir_def *masked = nir_ubfe_imm(b, hdr, 0, 24);
   nir_push_else(b, NULL);
   nir_def *zero = nir_imm_int(b, 0);
   nir_pop_if(b, NULL);
   nir_def *tag = nir_if_phi(b, masked, zero);

   nir_def *extra = nir_imm_int(b, 0);
   if (intervening_ro) {
      extra = load_ro(b, addr1, nir_iadd_imm(b, lane, id + 3), 1, 0,
                      ACCESS_CAN_SPECULATE);
   } else if (intervening_rw) {
      extra = nir_load_agx(b, 1, 32, addr1, nir_iadd_imm(b, lane, id + 3),
                           .format = PIPE_FORMAT_R32_UINT,
                           .access = ACCESS_CAN_REORDER);
   }

   nir_push_if(b, nir_iand(b, vis_cond, nir_ine_imm(b, tag, 0)));
   nir_global_atomic_agx(b, 32, out_addr, lane, tag,
                         .atomic_op = nir_atomic_op_umax);
   nir_pop_if(b, NULL);

   return nir_iadd(b, nir_iadd_imm(b, tag, id * 7 + 1), extra);
}

static void
test_leading_cf_diamonds(bool writable_intervening)
{
   nir_builder builder = begin(writable_intervening ? "lead_cf_writable_blocks"
                                                    : "lead_cf_diamonds");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));
   nir_def *vis = nir_ult_imm(b, lane, 1024);

   nir_push_if(b, nir_ult_imm(b, key, 2));
   nir_push_if(b, nir_ieq_imm(b, key, 0));
   nir_def *a0 = emit_lead_cf_arm(b, ptr, vis, 0, false, false);
   nir_push_else(b, NULL);
   nir_def *a1 = emit_lead_cf_arm(b, ptr, vis, 1, !writable_intervening,
                                  writable_intervening);
   nir_pop_if(b, NULL);
   nir_def *p01 = nir_if_phi(b, a0, a1);
   nir_push_else(b, NULL);
   nir_push_if(b, nir_ieq_imm(b, key, 2));
   nir_def *a2 = emit_lead_cf_arm(b, ptr, vis, 2, false, false);
   nir_push_else(b, NULL);
   nir_def *a3 = emit_lead_cf_arm(b, ptr, vis, 3, false, false);
   nir_pop_if(b, NULL);
   nir_def *p23 = nir_if_phi(b, a2, a3);
   nir_pop_if(b, NULL);
   nir_def *res = nir_if_phi(b, p01, p23);
   store_out(b, res, 0);

   CHECK(run_pass(b));
   if (!writable_intervening) {
      /* Both guarded load diamond AND guarded atomic diamond hoist out. */
      CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);
      CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, 1) == 1);
      /* 1 hoisted guarded load + 1 arm-specific extra readonly load. */
      CHECK(count_loads(b, -1) == 2);
   } else {
      /* Guarded load diamond hoists, but atomic diamond must NOT cross the
       * intervening writable load in arm 1. */
      CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 4);
   }
   /* Idempotent on second run. */
   CHECK(!run_pass(b));
   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 2: Partial wide-load matching (minority arm loads 32x2 for an extra
 * attribute while the majority loads 32x1) + skipping the remaining pure
 * readonly diamond to hoist the following guarded atomic across all 5 arms.
 * -------------------------------------------------------------------------- */
static nir_def *
emit_wide_minority_arm(nir_builder *b, nir_def *ptr, nir_def *vis, unsigned id,
                       bool wide_arm, bool direct_mov, bool ro_before_atomic)
{
   nir_def *tag = NULL;
   nir_def *extra = nir_imm_int(b, 0);

   nir_push_if(b, nir_ine_imm(b, ptr, 0));
   if (wide_arm) {
      nir_def *w = load_ro(b, ptr, nir_imm_int(b, 0), 2, 0, 0);
      nir_def *wx = nir_channel(b, w, 0);
      nir_def *wy = nir_channel(b, w, 1);
      nir_def *t = direct_mov ? wx : nir_iand_imm(b, wx, 0xffffff);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_def *z1 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      tag = nir_if_phi(b, t, z0);
      extra = nir_if_phi(b, wy, z1);
   } else {
      nir_def *h = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_def *t = direct_mov ? h : nir_iand_imm(b, h, 0xffffff);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      tag = nir_if_phi(b, t, z0);
   }

   if (ro_before_atomic) {
      extra = nir_iadd(b, extra,
                       load_ro(b, addr1, nir_iadd_imm(b, lane, id + 5), 1, 0,
                               ACCESS_CAN_SPECULATE));
   }

   nir_push_if(b, nir_iand(b, vis, nir_ine_imm(b, tag, 0)));
   nir_global_atomic_agx(b, 32, out_addr, lane, tag,
                         .atomic_op = nir_atomic_op_umax);
   nir_pop_if(b, NULL);

   return nir_iadd(b, nir_iadd_imm(b, tag, id * 13 + 1), extra);
}

static void
test_partial_wide_load_and_skip_readonly(bool direct_mov)
{
   nir_builder builder = begin(direct_mov ? "partial_wide_direct_mov"
                                          : "partial_wide_and_skip_ro");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 7);
   nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 32));
   nir_def *vis = nir_ult_imm(b, lane, 512);

   nir_push_if(b, nir_ult_imm(b, key, 2));
   {
      nir_push_if(b, nir_ieq_imm(b, key, 0));
      nir_def *a0 = emit_wide_minority_arm(b, ptr, vis, 0, false, direct_mov,
                                           false);
      nir_push_else(b, NULL);
      nir_def *a1 = emit_wide_minority_arm(b, ptr, vis, 1, false, direct_mov,
                                           false);
      nir_pop_if(b, NULL);
      nir_def *p01 = nir_if_phi(b, a0, a1);

      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 2));
      nir_def *a2 = emit_wide_minority_arm(b, ptr, vis, 2, false, direct_mov,
                                           false);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 3));
      nir_def *a3 = emit_wide_minority_arm(b, ptr, vis, 3, true, direct_mov,
                                           false);
      nir_push_else(b, NULL);
      nir_def *a4 = emit_wide_minority_arm(b, ptr, vis, 4, false, direct_mov,
                                           true);
      nir_pop_if(b, NULL);
      nir_def *p34 = nir_if_phi(b, a3, a4);
      nir_pop_if(b, NULL);
      nir_def *p234 = nir_if_phi(b, a2, p34);

      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, p01, p234), 0);
   }

   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 5);
   CHECK(count_loads(b, -1) == 6);
   CHECK(run_pass(b));
   /* Both guarded 32x1 load AND guarded atomic hoist before root switch;
    * minority arm 3 retains its wide diamond for `extra`, arm 4 retains its
    * intervening readonly load. */
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, 1) == 1);
   CHECK(count_loads(b, -1) == 3);
   CHECK(count_loads(b, 1) == 1);
   CHECK(!run_pass(b));
   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 3: Nested subtree switch recursion (mirrors subtree hit-field hoisting
 * where an outer switch branch has a leading hoisted diamond followed by an
 * inner 3-arm switch sharing a leading guarded atomic).
 * -------------------------------------------------------------------------- */
static nir_def *
emit_inner_atomic_arm(nir_builder *b, nir_def *ptr, nir_def *tag, nir_def *vis,
                      unsigned id, bool extra_ro_diamond, bool ro_load)
{
   nir_def *extra = nir_imm_int(b, 0);
   if (extra_ro_diamond) {
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *inst_id = load_ro(b, ptr, nir_imm_int(b, 1), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      extra = nir_if_phi(b, inst_id, z);
   }
   if (ro_load) {
      extra = nir_iadd(b, extra,
                       load_ro(b, addr1, nir_iadd_imm(b, lane, id), 1, 0,
                               ACCESS_CAN_SPECULATE));
   }

   nir_push_if(b, nir_iand(b, vis, nir_ine_imm(b, tag, 0)));
   nir_global_atomic_agx(b, 32, out_addr, lane, tag,
                         .atomic_op = nir_atomic_op_umax);
   nir_pop_if(b, NULL);

   return nir_iadd(b, nir_iadd_imm(b, tag, id * 5 + 3), extra);
}

static void
test_nested_subtree_switch_recursion(void)
{
   nir_builder builder = begin("nested_subtree_switch");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 7);
   nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 64));
   nir_def *vis = nir_ult_imm(b, lane, 256);

   /* Outer switch has 3 arms: arms 0 and 1 in then_list (leaf stubs), and
    * else_list containing a subtree-hoisted hit-field diamond followed by an
    * inner 3-arm switch (arms 2, 3, 4). Because then_list expands to 2 arms
    * and else_list has exec_list_length == 5 (a single outer leaf arm), the
    * outer switch has 3 arms and MUST recurse into else_list to factor the
    * inner 3-arm switch! */
   nir_push_if(b, nir_ult_imm(b, key, 2));
   {
      nir_push_if(b, nir_ieq_imm(b, key, 0));
      nir_def *s0 = nir_imm_int(b, 11);
      nir_push_else(b, NULL);
      nir_def *s1 = nir_imm_int(b, 22);
      nir_pop_if(b, NULL);
      nir_def *p01 = nir_if_phi(b, s0, s1);

      nir_push_else(b, NULL);
      /* Subtree-hoisted diamond before the inner 3-arm switch. */
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *hdr = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      nir_def *tag = nir_if_phi(b, hdr, z);

      /* Inner 3-arm switch on the same key. */
      nir_push_if(b, nir_ieq_imm(b, key, 2));
      nir_def *a2 = emit_inner_atomic_arm(b, ptr, tag, vis, 2, false, false);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 3));
      nir_def *a3 = emit_inner_atomic_arm(b, ptr, tag, vis, 3, true, false);
      nir_push_else(b, NULL);
      nir_def *a4 = emit_inner_atomic_arm(b, ptr, tag, vis, 4, false, true);
      nir_pop_if(b, NULL);
      nir_def *p34 = nir_if_phi(b, a3, a4);
      nir_pop_if(b, NULL);
      nir_def *p234 = nir_if_phi(b, a2, p34);

      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, p01, p234), 0);
   }

   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 3);
   CHECK(run_pass(b));
   /* All 3 inner atomics collapse to 1 diamond inside the outer else (depth 2:
    * outer-else=1, hoisted-atomic-if=2). */
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, 2) == 1);
   CHECK(!run_pass(b));
   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 4: Conservative access-qualifier combining (union coherent/restrictive
 * flags on atomics, intersect optimization assumptions like IN_BOUNDS on loads).
 * -------------------------------------------------------------------------- */
static void
test_access_flag_combining(void)
{
   nir_builder builder = begin("access_flag_combining");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

   nir_def *res[3];
   nir_push_if(b, nir_ieq_imm(b, key, 0));
   {
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l0 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, ACCESS_IN_BOUNDS);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      nir_def *t0 = nir_if_phi(b, l0, z0);
      nir_push_if(b, nir_ine_imm(b, t0, 0));
      nir_global_atomic_agx(b, 32, out_addr, lane, t0,
                            .atomic_op = nir_atomic_op_umax,
                            .access = ACCESS_COHERENT);
      nir_pop_if(b, NULL);
      res[0] = nir_iadd_imm(b, t0, 1);

      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 1));
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l1 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z1 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      nir_def *t1 = nir_if_phi(b, l1, z1);
      nir_push_if(b, nir_ine_imm(b, t1, 0));
      nir_global_atomic_agx(b, 32, out_addr, lane, t1,
                            .atomic_op = nir_atomic_op_umax, .access = 0);
      nir_pop_if(b, NULL);
      res[1] = nir_iadd_imm(b, t1, 2);

      nir_push_else(b, NULL);
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l2 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, ACCESS_IN_BOUNDS);
      nir_push_else(b, NULL);
      nir_def *z2 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      nir_def *t2 = nir_if_phi(b, l2, z2);
      nir_push_if(b, nir_ine_imm(b, t2, 0));
      nir_global_atomic_agx(b, 32, out_addr, lane, t2,
                            .atomic_op = nir_atomic_op_umax, .access = 0);
      nir_pop_if(b, NULL);
      res[2] = nir_iadd_imm(b, t2, 3);
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, res[1], res[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, res[0], p12), 0);
   }

   CHECK(run_pass(b));
   CHECK(count_loads(b, -1) == 1);
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);

   nir_intrinsic_instr *ld = find_first_intr(b, nir_intrinsic_load_constant_agx);
   nir_intrinsic_instr *at = find_first_intr(b, nir_intrinsic_global_atomic_agx);
   CHECK(ld != NULL && at != NULL);
   if (ld) {
      CHECK(!(nir_intrinsic_access(ld) & ACCESS_IN_BOUNDS));
      CHECK(nir_intrinsic_access(ld) & ACCESS_NON_WRITEABLE);
      CHECK(nir_intrinsic_access(ld) & ACCESS_CAN_REORDER);
   }
   if (at)
      CHECK(nir_intrinsic_access(at) & ACCESS_COHERENT);

   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 5: Fail-closed negative safety cases.
 * -------------------------------------------------------------------------- */
static void
test_negative_safety(void)
{
   /* 5a: Uniform switch key -> pass must do nothing. */
   {
      nir_builder builder = begin("neg_uniform_switch");
      nir_builder *b = &builder;
      nir_def *ukey = nir_load_preamble(b, 1, 32, .base = 24);
      nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

      nir_def *v[3];
      nir_push_if(b, nir_ieq_imm(b, ukey, 0));
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l0 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[0] = nir_if_phi(b, l0, z0);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, ukey, 1));
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l1 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z1 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[1] = nir_if_phi(b, l1, z1);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l2 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z2 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[2] = nir_if_phi(b, l2, z2);
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_loads(b, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5b: Store before leading diamond -> must NOT hoist past store. */
   {
      nir_builder builder = begin("neg_store_before_diamond");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

      nir_def *v[3];
      nir_push_if(b, nir_ieq_imm(b, key, 0));
      store_out(b, nir_imm_int(b, 1), 0);
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l0 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[0] = nir_if_phi(b, l0, z0);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 1));
      store_out(b, nir_imm_int(b, 2), 0);
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l1 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z1 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[1] = nir_if_phi(b, l1, z1);
      nir_push_else(b, NULL);
      store_out(b, nir_imm_int(b, 3), 0);
      nir_push_if(b, nir_ine_imm(b, ptr, 0));
      nir_def *l2 = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
      nir_push_else(b, NULL);
      nir_def *z2 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[2] = nir_if_phi(b, l2, z2);
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 1);

      CHECK(!run_pass(b));
      CHECK(count_loads(b, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5c: Lane-dependent intrinsic (ballot) in leading diamond -> must NOT hoist. */
   {
      nir_builder builder = begin("neg_lane_dependent_lead_cf");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *cond = nir_ult_imm(b, lane, 16);

      nir_def *v[3];
      nir_push_if(b, nir_ieq_imm(b, key, 0));
      nir_push_if(b, cond);
      nir_def *b0 = nir_ballot(b, 1, 32, cond);
      nir_push_else(b, NULL);
      nir_def *z0 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[0] = nir_if_phi(b, b0, z0);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, 1));
      nir_push_if(b, cond);
      nir_def *b1 = nir_ballot(b, 1, 32, cond);
      nir_push_else(b, NULL);
      nir_def *z1 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[1] = nir_if_phi(b, b1, z1);
      nir_push_else(b, NULL);
      nir_push_if(b, cond);
      nir_def *b2 = nir_ballot(b, 1, 32, cond);
      nir_push_else(b, NULL);
      nir_def *z2 = nir_imm_int(b, 0);
      nir_pop_if(b, NULL);
      v[2] = nir_if_phi(b, b2, z2);
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_intr(b, nir_intrinsic_ballot, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5d: Atomic with used return value -> must NOT hoist. */
   {
      nir_builder builder = begin("neg_atomic_used_return");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *cond = nir_ult_imm(b, lane, 16);

      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i) {
         if (i == 0)
            nir_push_if(b, nir_ieq_imm(b, key, 0));
         else if (i == 1) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, key, 1));
         } else {
            nir_push_else(b, NULL);
         }
         nir_push_if(b, cond);
         nir_def *r = nir_global_atomic_agx(b, 32, out_addr, lane,
                                            nir_imm_int(b, 1),
                                            .atomic_op = nir_atomic_op_iadd);
         nir_push_else(b, NULL);
         nir_def *z = nir_imm_int(b, 0);
         nir_pop_if(b, NULL);
         v[i] = nir_if_phi(b, r, z);
      }
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5e: Majority partial wide-load arms (2 of 3) -> must NOT hoist. */
   {
      nir_builder builder = begin("neg_majority_partial_wide");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i) {
         if (i == 0)
            nir_push_if(b, nir_ieq_imm(b, key, 0));
         else if (i == 1) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, key, 1));
         } else {
            nir_push_else(b, NULL);
         }
         nir_push_if(b, nir_ine_imm(b, ptr, 0));
         if (i >= 1) {
            nir_def *w = load_ro(b, ptr, nir_imm_int(b, 0), 2, 0, 0);
            nir_def *wx = nir_channel(b, w, 0);
            nir_def *wy = nir_channel(b, w, 1);
            nir_push_else(b, NULL);
            nir_def *z0 = nir_imm_int(b, 0);
            nir_def *z1 = nir_imm_int(b, 0);
            nir_pop_if(b, NULL);
            v[i] = nir_iadd(b, nir_if_phi(b, wx, z0), nir_if_phi(b, wy, z1));
         } else {
            nir_def *h = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
            nir_push_else(b, NULL);
            nir_def *z0 = nir_imm_int(b, 0);
            nir_pop_if(b, NULL);
            v[i] = nir_if_phi(b, h, z0);
         }
      }
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_loads(b, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5f: Volatile atomic -> must NOT hoist. */
   {
      nir_builder builder = begin("neg_volatile_atomic");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *cond = nir_ult_imm(b, lane, 16);

      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i) {
         if (i == 0)
            nir_push_if(b, nir_ieq_imm(b, key, 0));
         else if (i == 1) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, key, 1));
         } else {
            nir_push_else(b, NULL);
         }
         nir_push_if(b, cond);
         nir_global_atomic_agx(b, 32, out_addr, lane, nir_imm_int(b, 1),
                               .atomic_op = nir_atomic_op_umax,
                               .access = ACCESS_VOLATILE);
         nir_pop_if(b, NULL);
         v[i] = nir_imm_int(b, i);
      }
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5g: Mismatched helper-lane access flags -> must NOT hoist. */
   {
      nir_builder builder = begin("neg_helper_flag_mismatch");
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

      nir_def *v[3];
      for (unsigned i = 0; i < 3; ++i) {
         if (i == 0)
            nir_push_if(b, nir_ieq_imm(b, key, 0));
         else if (i == 1) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, key, 1));
         } else {
            nir_push_else(b, NULL);
         }
         nir_push_if(b, nir_ine_imm(b, ptr, 0));
         nir_def *l = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0,
                              i == 0 ? ACCESS_INCLUDE_HELPERS : 0);
         nir_push_else(b, NULL);
         nir_def *z = nir_imm_int(b, 0);
         nir_pop_if(b, NULL);
         v[i] = nir_if_phi(b, l, z);
      }
      nir_pop_if(b, NULL);
      nir_def *p12 = nir_if_phi(b, v[1], v[2]);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, v[0], p12), 0);

      CHECK(!run_pass(b));
      CHECK(count_loads(b, -1) == 3);
      ralloc_free(b->shader);
   }

   /* 5h: Narrow format (R8_UINT) loaded into wider (16-bit) registers must NOT
    * be matched by load_covers_ref_load(): in memory each component is 1 byte,
    * not bit_size/8 (2 bytes), so a wide R8_UINT load at byte offset 0 does
    * not map byte offset 2 to component 1 (and narrow-format-into-wider-reg
    * partial wide-load matching is refused). */
   const struct {
      const char *name;
      unsigned wide_comps;
      unsigned wide_chan;
      unsigned extra_chan;
   } narrow_cases[] = {
      {"neg_r8_into_16b_wrong_comp", 4, 1, 3},
      {"neg_r8_into_16b_oob_range", 2, 1, 0},
      {"neg_r8_into_16b_refused", 4, 2, 3},
   };
   for (unsigned tc = 0; tc < ARRAY_SIZE(narrow_cases); ++tc) {
      nir_builder builder = begin(narrow_cases[tc].name);
      nir_builder *b = &builder;
      nir_def *key = nir_iand_imm(b, lane, 3);
      nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));

      nir_def *v[4];
      for (unsigned i = 0; i < 4; ++i) {
         if (i == 0)
            nir_push_if(b, nir_ieq_imm(b, key, 0));
         else if (i < 3) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, key, i));
         } else {
            nir_push_else(b, NULL);
         }

         nir_push_if(b, nir_ine_imm(b, ptr, 0));
         if (i == 3) {
            nir_def *w = nir_load_constant_agx(
               b, narrow_cases[tc].wide_comps, 16, ptr, nir_imm_int(b, 0),
               .base = 0, .format = PIPE_FORMAT_R8_UINT,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            nir_def *c_match = nir_channel(b, w, narrow_cases[tc].wide_chan);
            nir_def *c_extra = nir_channel(b, w, narrow_cases[tc].extra_chan);
            nir_push_else(b, NULL);
            nir_def *z0 = nir_imm_intN_t(b, 0, 16);
            nir_def *z1 = nir_imm_intN_t(b, 0, 16);
            nir_pop_if(b, NULL);
            nir_def *p0 = nir_if_phi(b, c_match, z0);
            nir_def *p1 = nir_if_phi(b, c_extra, z1);
            v[i] = nir_iadd(b, p0, p1);
         } else {
            nir_def *h = nir_load_constant_agx(
               b, 1, 16, ptr, nir_imm_int(b, 2), .base = 0,
               .format = PIPE_FORMAT_R8_UINT,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            nir_push_else(b, NULL);
            nir_def *z0 = nir_imm_intN_t(b, 0, 16);
            nir_pop_if(b, NULL);
            v[i] = nir_if_phi(b, h, z0);
         }
      }
      nir_def *acc = v[3];
      for (unsigned i = 3; i-- > 0;) {
         nir_pop_if(b, NULL);
         acc = nir_if_phi(b, v[i], acc);
      }
      store_out(b, nir_u2u32(b, acc), 0);

      CHECK(!run_pass(b));
      CHECK(count_loads(b, -1) == 4);
      ralloc_free(b->shader);
   }
}

/* --------------------------------------------------------------------------
 * Test 6: Deep 200-case nested else-if chain on a divergent key to verify
 * walk_cf_list() stack frames stay tiny (safe on 512 KB / 1 MB stacks).
 * -------------------------------------------------------------------------- */
static void
test_deep_elseif_chain_stack(bool tail_hoist)
{
   enum { NUM_CASES = 200 };
   nir_builder builder = begin(tail_hoist ? "deep_200_elseif_tail_hoist"
                                          : "deep_200_elseif_no_hoist");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 255);
   nir_def *ptr = tail_hoist ? nir_u2u64(b, nir_iadd_imm(b, lane, 16)) : NULL;

   nir_def *arm_vals[NUM_CASES];
   for (unsigned i = 0; i < NUM_CASES; ++i) {
      if (i > 0)
         nir_push_else(b, NULL);
      if (i + 1 < NUM_CASES)
         nir_push_if(b, nir_ieq_imm(b, key, i));

      if (tail_hoist && i >= NUM_CASES - 4) {
         nir_push_if(b, nir_ine_imm(b, ptr, 0));
         nir_def *hdr = load_ro(b, ptr, nir_imm_int(b, 0), 1, 0, 0);
         nir_push_else(b, NULL);
         nir_def *z = nir_imm_int(b, 0);
         nir_pop_if(b, NULL);
         arm_vals[i] = nir_iadd_imm(b, nir_if_phi(b, hdr, z), i + 1);
      } else {
         arm_vals[i] = nir_iadd_imm(b, lane, i + 1);
      }
   }

   nir_def *acc = arm_vals[NUM_CASES - 1];
   for (unsigned i = NUM_CASES - 1; i-- > 0;) {
      nir_pop_if(b, NULL);
      acc = nir_if_phi(b, arm_vals[i], acc);
   }
   store_out(b, acc, 0);

   if (tail_hoist) {
      CHECK(count_loads(b, -1) == 4);
      CHECK(run_pass(b));
      CHECK(count_loads(b, -1) == 1);
      CHECK(!run_pass(b));
   } else {
      CHECK(!run_pass(b));
   }
   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 3b: Enclosing range guard (`ult(iadd(key, -14), 4)` or `ult(key, 4)`)
 * with empty else, AND peeled stub arm (`ieq(key, 0)` with stub then-arm and
 * 3-arm child switch in else-arm): top-down recursion must descend into the
 * guarded/remaining switch and factor it cleanly without speculating onto the
 * empty else or stub arm.
 * -------------------------------------------------------------------------- */
static void
test_guarded_and_peeled_switches(bool zero_based_guard)
{
   nir_builder builder = begin(zero_based_guard ? "zero_based_range_guard"
                                                : "offset_range_guard_and_peel");
   nir_builder *b = &builder;
   nir_def *key = nir_iadd_imm(b, nir_iand_imm(b, lane, 15),
                               zero_based_guard ? 0 : 14);
   nir_def *ptr = nir_u2u64(b, nir_iadd_imm(b, lane, 16));
   nir_def *vis = nir_ult_imm(b, lane, 512);
   const unsigned base = zero_based_guard ? 0 : 14;

   /* Enclosing range guard with empty else. */
   nir_def *guard_cond = zero_based_guard
                            ? nir_ult_imm(b, key, 4)
                            : nir_ult_imm(b, nir_iadd_imm(b, key, (uint32_t)-14), 4);
   nir_push_if(b, guard_cond);
   {
      /* Peel stub arm `key == base` with no diamonds; remaining 3 arms share
       * both leading diamonds. */
      nir_push_if(b, nir_ieq_imm(b, key, base));
      nir_def *stub = nir_imm_int(b, 0xff7ff7ff);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, base + 1));
      nir_def *a1 = emit_lead_cf_arm(b, ptr, vis, 1, false, false);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, key, base + 2));
      nir_def *a2 = emit_lead_cf_arm(b, ptr, vis, 2, true, false);
      nir_push_else(b, NULL);
      nir_def *a3 = emit_lead_cf_arm(b, ptr, vis, 3, false, false);
      nir_pop_if(b, NULL);
      nir_def *p23 = nir_if_phi(b, a2, a3);
      nir_pop_if(b, NULL);
      nir_def *p123 = nir_if_phi(b, a1, p23);
      nir_pop_if(b, NULL);
      store_out(b, nir_if_phi(b, stub, p123), 0);
   }
   nir_pop_if(b, NULL);

   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 3);
   CHECK(run_pass(b));
   /* Hoisted inside guard (depth 1) AND inside peeled else (depth 2), so
    * hoisted diamond body sits at depth 3 — NEVER speculated onto empty else
    * or stub arm! */
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, 3) == 1);
   CHECK(count_loads(b, 3) == 1);
   CHECK(!run_pass(b));
   ralloc_free(b->shader);
}

/* --------------------------------------------------------------------------
 * Test 7: Pure SCS loads & SCS sysvals before guarded atomic diamonds in RT
 * switch arms (positive), plus fail-closed negative checks for SCS writes,
 * barriers, non-zero SCS flags, lane-dependent uniform SCS loads, and
 * non-speculative missing SCS loads.
 * -------------------------------------------------------------------------- */
static void
test_scs_leading_loads_and_guard(bool depend_on_scs)
{
   nir_builder builder = begin(depend_on_scs ? "scs_dependent_diamond"
                                             : "scs_leading_before_atomic");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *vis = nir_ult_imm(b, lane, 256);

   nir_def *vals[4];
   for (unsigned i = 0; i < 4; ++i) {
      if (i < 3)
         nir_push_if(b, nir_ieq_imm(b, key, i));

      nir_def *tid = nir_load_scs_thread_index_agx(b);
      nir_def *scs = nir_load_scs_indexed_agx(
         b, 1, 32, tid, nir_imm_int(b, 0), .base = 64, .component = 4,
         .flags = 0);

      nir_def *guard = depend_on_scs ? nir_ine_imm(b, scs, 0) : vis;
      nir_push_if(b, guard);
      nir_global_atomic_agx(b, 32, addr1, nir_imm_int(b, 0), nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd,
                            .access = ACCESS_COHERENT);
      nir_pop_if(b, NULL);
      vals[i] = nir_iadd_imm(b, scs, i + 1);

      if (i < 3)
         nir_push_else(b, NULL);
   }

   nir_def *acc = vals[3];
   for (unsigned i = 3; i-- > 0;) {
      nir_pop_if(b, NULL);
      acc = nir_if_phi(b, vals[i], acc);
   }
   store_out(b, acc, 0);

   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 4);
   CHECK(run_pass(b));
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 1);
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, 1) == 1);
   if (depend_on_scs)
      CHECK(count_intr(b, nir_intrinsic_load_scs_indexed_agx, 0) == 1);
   CHECK(!run_pass(b));
   ralloc_free(b->shader);
}

enum scs_neg_mode {
   SCS_NEG_STORE = 0,
   SCS_NEG_BARRIER,
   SCS_NEG_NONZERO_FLAGS,
   SCS_NEG_UNIFORM_LOAD,
   SCS_NEG_MISSING_IN_ONE_ARM,
};

static void
test_scs_negative_safety(enum scs_neg_mode mode)
{
   static const char *names[] = {
      "scs_neg_store",
      "scs_neg_barrier",
      "scs_neg_nonzero_flags",
      "scs_neg_uniform_load",
      "scs_neg_missing_in_one_arm",
   };
   nir_builder builder = begin(names[mode]);
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *vis = nir_ult_imm(b, lane, 256);

   nir_def *vals[4];
   for (unsigned i = 0; i < 4; ++i) {
      if (i < 3)
         nir_push_if(b, nir_ieq_imm(b, key, i));

      nir_def *tid = nir_load_scs_thread_index_agx(b);
      nir_def *scs = NULL;
      if (mode == SCS_NEG_STORE) {
         if (i == 2)
            nir_store_scs_indexed_agx(b, lane, tid, nir_imm_int(b, 0),
                                      .base = 64, .component = 4);
         scs = nir_load_scs_indexed_agx(b, 1, 32, tid, nir_imm_int(b, 0),
                                        .base = 64, .component = 4, .flags = 0);
      } else if (mode == SCS_NEG_BARRIER) {
         if (i == 2)
            nir_rt_scs_barrier_agx(b);
         scs = nir_load_scs_indexed_agx(b, 1, 32, tid, nir_imm_int(b, 0),
                                        .base = 64, .component = 4, .flags = 0);
      } else if (mode == SCS_NEG_NONZERO_FLAGS) {
         scs = nir_load_scs_indexed_agx(
            b, 1, 32, tid, nir_imm_int(b, 0), .base = 64, .component = 4,
            .flags = (i == 2) ? AGX_NIR_SCS_TOUCH : 0);
      } else if (mode == SCS_NEG_UNIFORM_LOAD) {
         scs = nir_load_scs_uniform_agx(
            b, 1, 32, tid, nir_imm_int(b, 0), .base = 24,
            .format = PIPE_FORMAT_R32_UINT, .component = 0, .flags = 0);
      } else {
         if (i < 3)
            scs = nir_load_scs_indexed_agx(b, 1, 32, tid, nir_imm_int(b, 0),
                                           .base = 64, .component = 4,
                                           .flags = 0);
         else
            scs = lane;
      }

      nir_def *guard = (mode == SCS_NEG_MISSING_IN_ONE_ARM ||
                        mode == SCS_NEG_UNIFORM_LOAD)
                          ? nir_ine_imm(b, scs, 0)
                          : vis;
      nir_push_if(b, guard);
      nir_global_atomic_agx(b, 32, addr1, nir_imm_int(b, 0), nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd,
                            .access = ACCESS_COHERENT);
      nir_pop_if(b, NULL);
      vals[i] = nir_iadd_imm(b, scs, i + 1);

      if (i < 3)
         nir_push_else(b, NULL);
   }

   nir_def *acc = vals[3];
   for (unsigned i = 3; i-- > 0;) {
      nir_pop_if(b, NULL);
      acc = nir_if_phi(b, vals[i], acc);
   }
   store_out(b, acc, 0);

   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 4);
   CHECK(!run_pass(b));
   CHECK(count_intr(b, nir_intrinsic_global_atomic_agx, -1) == 4);
   ralloc_free(b->shader);
}

int
main(void)
{
   test_leading_cf_diamonds(false);
   test_leading_cf_diamonds(true);
   test_partial_wide_load_and_skip_readonly(false);
   test_partial_wide_load_and_skip_readonly(true);
   test_nested_subtree_switch_recursion();
   test_guarded_and_peeled_switches(false);
   test_guarded_and_peeled_switches(true);
   test_access_flag_combining();
   test_negative_safety();
   test_deep_elseif_chain_stack(false);
   test_deep_elseif_chain_stack(true);
   test_scs_leading_loads_and_guard(false);
   test_scs_leading_loads_and_guard(true);
   test_scs_negative_safety(SCS_NEG_STORE);
   test_scs_negative_safety(SCS_NEG_BARRIER);
   test_scs_negative_safety(SCS_NEG_NONZERO_FLAGS);
   test_scs_negative_safety(SCS_NEG_UNIFORM_LOAD);
   test_scs_negative_safety(SCS_NEG_MISSING_IN_ONE_ARM);

   if (failures) {
      fprintf(stderr, "%u test failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
