/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Strength-reduce 8/16/32-bit signed integer division and modulo (idiv, imod,
 * irem) when the dividend, divisor, or both are provably nonnegative.
 *
 * Generic nir_lower_idiv lowers signed division by taking iabs of both
 * operands and applying sign fixups on the result. When an operand is known
 * to be nonnegative (via nir_unsigned_upper_bound <= SMAX, bounded global
 * invocation ID + base, nonnegative ALU expressions, bounded monotone loop
 * IVs, enclosing if guards, or preceding early-exit guards), we can drop its
 * iabs and simplify or eliminate the sign fixup:
 *
 * - nonneg_a && nonneg_b:
 *     idiv(a, b) -> udiv(a, b)
 *     imod(a, b) -> umod(a, b)
 *     irem(a, b) -> umod(a, b)
 * - nonneg_a && !nonneg_b:
 *     irem(a, b) -> umod(a, iabs(b))
 *     idiv(a, b) -> q = udiv(a, iabs(b)); bcsel(ilt(b, 0), ineg(q), q)
 *     imod(a, b) -> r = umod(a, iabs(b));
 *                   bcsel(ieq(r, 0), 0, iadd(r, bcsel(ilt(b, 0), b, 0)))
 * - !nonneg_a && nonneg_b (non-constant b, so nir_opt_idiv_const keeps consts):
 *     idiv(a, b) -> q = udiv(iabs(a), b); bcsel(ilt(a, 0), ineg(q), q)
 *     irem(a, b) -> r = umod(iabs(a), b); bcsel(ilt(a, 0), ineg(r), r)
 *     imod(a, b) -> r = umod(iabs(a), b);
 *                   bcsel(ilt(a, 0), bcsel(ieq(r, 0), 0, isub(b, r)), r)
 *
 * Every identity above is bit-exact over all 8/16/32-bit signed inputs with
 * b != 0, including INT_MIN (where two's-complement iabs(INT_MIN) == 2^(N-1)).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/bitscan.h"
#include "util/hash_table.h"

struct nonneg_ctx {
   nir_shader *shader;
   struct hash_table *range_ht;
   unsigned iv_depth;
};

static bool
supported_bit_size(unsigned bit_size)
{
   return bit_size == 8 || bit_size == 16 || bit_size == 32;
}

static int64_t
signed_max_for_bits(unsigned bit_size)
{
   return (1ll << (bit_size - 1)) - 1;
}

static uint64_t
sign_bit_for_bits(unsigned bit_size)
{
   return 1ull << (bit_size - 1);
}

static bool
scalar_equal(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   return a.def == b.def && a.comp == b.comp;
}

static bool
bounded_global_id_plus_base_ub(const nir_shader *shader, nir_scalar s,
                               uint64_t *ub_out)
{
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_iadd)
      return false;

   const nir_shader_compiler_options *opt = shader->options;
   if (!opt)
      return false;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (!nir_scalar_is_intrinsic(a) || !nir_scalar_is_intrinsic(b))
      return false;

   nir_intrinsic_op opa = nir_scalar_intrinsic_op(a);
   nir_intrinsic_op opb = nir_scalar_intrinsic_op(b);
   if (opa == nir_intrinsic_load_base_global_invocation_id &&
       opb == nir_intrinsic_load_global_invocation_id) {
      nir_scalar tmp = a;
      a = b;
      b = tmp;
      opa = nir_scalar_intrinsic_op(a);
      opb = nir_scalar_intrinsic_op(b);
   }
   if (opa != nir_intrinsic_load_global_invocation_id ||
       opb != nir_intrinsic_load_base_global_invocation_id ||
       a.comp != b.comp || a.comp >= 3)
      return false;

   /* Vulkan guarantees baseGroup[c] + groupCount[c] <= maxComputeWorkGroupCount[c],
    * so the sum of local-relative global ID and base global ID stays within
    * max_workgroup_count[c] * max_wg_size[c] - 1. */
   const uint64_t max_groups = opt->max_workgroup_count[a.comp];
   if (!max_groups)
      return false;
   const uint64_t max_local =
      shader->info.workgroup_size_variable
         ? (opt->max_workgroup_invocations ? opt->max_workgroup_invocations
                                           : UINT16_MAX)
         : shader->info.workgroup_size[a.comp];
   if (max_local == 0 || max_groups > (uint64_t)INT32_MAX / max_local + 1)
      return false;
   const uint64_t ub = max_groups * max_local - 1;
   if (ub > INT32_MAX)
      return false;
   if (ub_out)
      *ub_out = ub;
   return true;
}

static bool is_nonneg_at_block(struct nonneg_ctx *ctx, nir_scalar target,
                               nir_block *block);
static bool scalar_is_nonneg_expr(struct nonneg_ctx *ctx, nir_scalar s,
                                  unsigned depth);
static bool scalar_nonneg_upper_bound(struct nonneg_ctx *ctx, nir_scalar s,
                                      nir_block *block, unsigned depth,
                                      uint64_t *ub_out);
static bool is_nonneg_loop_iv_bounded(struct nonneg_ctx *ctx, nir_scalar s,
                                      uint64_t *ub_out);
static bool cond_implies_nonneg(struct nonneg_ctx *ctx, nir_scalar cond,
                                nir_scalar target, bool truth, unsigned depth);

typedef bool (*cond_predicate_fn)(struct nonneg_ctx *ctx, nir_scalar cond,
                                  nir_scalar target, bool truth,
                                  unsigned depth);

static bool
cf_list_unconditionally_jumps(struct exec_list *list, unsigned depth)
{
   if (exec_list_is_empty(list) || depth >= 8)
      return false;

   nir_cf_node *last =
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (last->type != nir_cf_node_block)
      return false;

   nir_block *blk = nir_cf_node_as_block(last);
   if (nir_block_ends_in_jump(blk))
      return true;

   if (!exec_list_is_empty(&blk->instr_list))
      return false;

   nir_cf_node *prev = nir_cf_node_prev(last);
   if (prev && prev->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(prev);
      return cf_list_unconditionally_jumps(&nif->then_list, depth + 1) &&
             cf_list_unconditionally_jumps(&nif->else_list, depth + 1);
   }

   return false;
}

typedef bool (*guard_visitor_fn)(struct nonneg_ctx *ctx, nir_scalar cond,
                                 bool truth, void *state);

static bool
walk_dominating_guards(struct nonneg_ctx *ctx, nir_block *block,
                       guard_visitor_fn visit, void *state)
{
   for (nir_cf_node *node = &block->cf_node; node->parent; node = node->parent) {
      /* Preceding sibling early-exit ifs in the same CF list dominate node. */
      unsigned sibling_steps = 0;
      for (nir_cf_node *prev = nir_cf_node_prev(node);
           prev && sibling_steps < 32;
           prev = nir_cf_node_prev(prev), ++sibling_steps) {
         if (prev->type != nir_cf_node_if)
            continue;

         nir_if *prev_if = nir_cf_node_as_if(prev);
         bool then_exits = cf_list_unconditionally_jumps(&prev_if->then_list, 0);
         bool else_exits = cf_list_unconditionally_jumps(&prev_if->else_list, 0);
         if (then_exits == else_exits)
            continue;

         if (visit(ctx, nir_scalar_resolved(prev_if->condition.ssa, 0),
                   else_exits, state))
            return true;
      }

      if (node->parent->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node->parent);
      bool in_then = false;
      bool in_else = false;
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (child == node) {
            in_then = true;
            break;
         }
      }
      if (!in_then) {
         foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
            if (child == node) {
               in_else = true;
               break;
            }
         }
      }
      if ((in_then || in_else) &&
          visit(ctx, nir_scalar_resolved(nif->condition.ssa, 0), in_then,
                state))
         return true;
   }

   return false;
}

struct implies_guard_state {
   nir_scalar target;
   cond_predicate_fn pred;
};

static bool
visit_guard_implies(struct nonneg_ctx *ctx, nir_scalar cond, bool truth,
                    void *data)
{
   struct implies_guard_state *st = data;
   return st->pred(ctx, cond, st->target, truth, 0);
}

static bool
dominating_guard_implies(struct nonneg_ctx *ctx, nir_scalar target,
                         nir_block *block, cond_predicate_fn pred)
{
   struct implies_guard_state st = {.target = target, .pred = pred};
   return walk_dominating_guards(ctx, block, visit_guard_implies, &st);
}

static bool
extract_isign_src(nir_scalar s, nir_scalar *x_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_isign) {
      *x_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      return true;
   }

   /* nir_opt_algebraic lowers isign(x) to imin(imax(x, -1), 1) or
    * imax(imin(x, 1), -1). */
   if (op != nir_op_imin && op != nir_op_imax)
      return false;

   const int64_t outer_c = (op == nir_op_imin) ? 1 : -1;
   const nir_op inner_op = (op == nir_op_imin) ? nir_op_imax : nir_op_imin;
   const int64_t inner_c = -outer_c;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   nir_scalar inner;
   if (nir_scalar_is_const(s1) && nir_scalar_as_int(s1) == outer_c)
      inner = s0;
   else if (nir_scalar_is_const(s0) && nir_scalar_as_int(s0) == outer_c)
      inner = s1;
   else
      return false;

   if (!nir_scalar_is_alu(inner) || nir_scalar_alu_op(inner) != inner_op)
      return false;

   nir_scalar i0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
   nir_scalar i1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
   if (nir_scalar_is_const(i1) && nir_scalar_as_int(i1) == inner_c) {
      *x_out = i0;
      return true;
   }
   if (nir_scalar_is_const(i0) && nir_scalar_as_int(i0) == inner_c) {
      *x_out = i1;
      return true;
   }
   return false;
}

static int64_t
signed_upper_bound(struct nonneg_ctx *ctx, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bit_size = s.def->bit_size;
   if (!supported_bit_size(bit_size))
      return INT64_MAX;

   if (nir_scalar_is_const(s))
      return nir_scalar_as_int(s);

   const int64_t smax = signed_max_for_bits(bit_size);
   int64_t best = smax;

   uint64_t uub = nir_unsigned_upper_bound(ctx->shader, ctx->range_ht, s);
   if (uub <= (uint64_t)smax)
      best = (int64_t)uub;

   if (depth >= 6)
      return best;

   if (nir_def_is_phi(s.def)) {
      uint64_t iv_ub = 0;
      if (is_nonneg_loop_iv_bounded(ctx, s, &iv_ub))
         best = MIN2(best, (int64_t)iv_ub);
      return best;
   }

   if (!nir_scalar_is_alu(s))
      return best;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_idiv: {
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_const(b)) {
         int64_t c = nir_scalar_as_int(b);
         if (c >= 1) {
            int64_t ub_a =
               signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0), depth + 1);
            best = MIN2(best, ub_a / c);
         }
      }
      break;
   }
   case nir_op_ishr: {
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_const(b)) {
         uint64_t shift = nir_scalar_as_uint(b) & (bit_size - 1);
         if (shift > 0) {
            int64_t ub_a =
               signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0), depth + 1);
            best = MIN2(best, ub_a >= 0 ? (int64_t)((uint64_t)ub_a >> shift) : -1);
         }
      }
      break;
   }
   case nir_op_imin: {
      int64_t u0 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0), depth + 1);
      int64_t u1 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1), depth + 1);
      best = MIN2(best, MIN2(u0, u1));
      break;
   }
   case nir_op_imax: {
      int64_t u0 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0), depth + 1);
      int64_t u1 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1), depth + 1);
      best = MIN2(best, MAX2(u0, u1));
      break;
   }
   case nir_op_bcsel: {
      int64_t u1 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1), depth + 1);
      int64_t u2 =
         signed_upper_bound(ctx, nir_scalar_chase_alu_src(s, 2), depth + 1);
      best = MIN2(best, MAX2(u1, u2));
      break;
   }
   case nir_op_imul: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar sign_x, mag;
      if (extract_isign_src(s0, &sign_x)) {
         mag = s1;
      } else if (extract_isign_src(s1, &sign_x)) {
         mag = s0;
      } else {
         break;
      }

      /* nir_opt_algebraic lowers idiv(x, 2^k) to isign(x) * (iabs(x) >> k).
       * For x == SMIN, isign(x) == -1 so the product is negative; otherwise
       * |x| <= SMAX so |x| >> k <= SMAX >> k. */
      if (nir_scalar_is_alu(mag) && nir_scalar_alu_op(mag) == nir_op_ushr) {
         nir_scalar m0 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(mag, 0));
         nir_scalar m1 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(mag, 1));
         if (nir_scalar_is_const(m1) && nir_scalar_is_alu(m0) &&
             nir_scalar_alu_op(m0) == nir_op_iabs &&
             scalar_equal(nir_scalar_chase_alu_src(m0, 0), sign_x)) {
            uint64_t shift = nir_scalar_as_uint(m1) & (bit_size - 1);
            if (shift > 0) {
               best = MIN2(best, (int64_t)((uint64_t)smax >> shift));
               break;
            }
         }
      }

      uint64_t mag_ub = 0;
      if (scalar_nonneg_upper_bound(ctx, mag, NULL, depth + 1, &mag_ub))
         best = MIN2(best, (int64_t)mag_ub);
      break;
   }
   default:
      break;
   }

   return best;
}

/* Returns true iff `cond == truth` proves `target <= *ub_out` with
 * `*ub_out < signed_max_for_bits(target.bit_size)`. */
static bool
cond_implies_signed_upper_bound(struct nonneg_ctx *ctx, nir_scalar cond,
                                nir_scalar target, bool truth, unsigned depth,
                                int64_t *ub_out)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth >= 8 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_signed_upper_bound(
         ctx, nir_scalar_chase_alu_src(cond, 0), target, !truth, depth + 1,
         ub_out);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      int64_t u0 = 0, u1 = 0;
      bool h0 = cond_implies_signed_upper_bound(
         ctx, nir_scalar_chase_alu_src(cond, 0), target, truth, depth + 1, &u0);
      bool h1 = cond_implies_signed_upper_bound(
         ctx, nir_scalar_chase_alu_src(cond, 1), target, truth, depth + 1, &u1);
      if (h0 && h1) {
         *ub_out = MIN2(u0, u1);
         return true;
      }
      if (h0) {
         *ub_out = u0;
         return true;
      }
      if (h1) {
         *ub_out = u1;
         return true;
      }
      return false;
   }

   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   const unsigned bit_size = target.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != bit_size || s1.def->bit_size != bit_size)
      return false;

   const int64_t smax = signed_max_for_bits(bit_size);

   switch (op) {
   case nir_op_ilt:
      if (truth) {
         if (scalar_equal(s0, target)) {
            *ub_out = signed_upper_bound(ctx, s1, 0) - 1;
            return true;
         }
      } else {
         if (scalar_equal(s1, target)) {
            int64_t ub = signed_upper_bound(ctx, s0, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
      }
      return false;

   case nir_op_ige:
      if (!truth) {
         if (scalar_equal(s0, target)) {
            *ub_out = signed_upper_bound(ctx, s1, 0) - 1;
            return true;
         }
      } else {
         if (scalar_equal(s1, target)) {
            int64_t ub = signed_upper_bound(ctx, s0, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
      }
      return false;

   case nir_op_ult:
      if (truth) {
         uint64_t u1 = 0;
         if (scalar_equal(s0, target) &&
             scalar_nonneg_upper_bound(ctx, s1, NULL, 0, &u1)) {
            *ub_out = (int64_t)u1 - 1;
            return true;
         }
      } else {
         uint64_t u0 = 0;
         if (scalar_equal(s1, target) &&
             scalar_nonneg_upper_bound(ctx, s0, NULL, 0, &u0) &&
             u0 < (uint64_t)smax) {
            *ub_out = (int64_t)u0;
            return true;
         }
      }
      return false;

   case nir_op_uge:
      if (!truth) {
         uint64_t u1 = 0;
         if (scalar_equal(s0, target) &&
             scalar_nonneg_upper_bound(ctx, s1, NULL, 0, &u1)) {
            *ub_out = (int64_t)u1 - 1;
            return true;
         }
      } else {
         uint64_t u0 = 0;
         if (scalar_equal(s1, target) &&
             scalar_nonneg_upper_bound(ctx, s0, NULL, 0, &u0) &&
             u0 < (uint64_t)smax) {
            *ub_out = (int64_t)u0;
            return true;
         }
      }
      return false;

   case nir_op_ieq:
      if (truth) {
         if (scalar_equal(s0, target)) {
            int64_t ub = signed_upper_bound(ctx, s1, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
         if (scalar_equal(s1, target)) {
            int64_t ub = signed_upper_bound(ctx, s0, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
         return false;
      } else {
         if ((scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
              nir_scalar_as_int(s1) == smax) ||
             (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
              nir_scalar_as_int(s0) == smax)) {
            *ub_out = smax - 1;
            return true;
         }
         return false;
      }

   case nir_op_ine:
      if (!truth) {
         if (scalar_equal(s0, target)) {
            int64_t ub = signed_upper_bound(ctx, s1, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
         if (scalar_equal(s1, target)) {
            int64_t ub = signed_upper_bound(ctx, s0, 0);
            if (ub < smax) {
               *ub_out = ub;
               return true;
            }
         }
         return false;
      } else {
         if ((scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
              nir_scalar_as_int(s1) == smax) ||
             (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
              nir_scalar_as_int(s0) == smax)) {
            *ub_out = smax - 1;
            return true;
         }
         return false;
      }

   default:
      return false;
   }
}

struct bound_guard_state {
   nir_scalar target;
   int64_t min_c;
   bool found;
   int64_t best;
};

static bool
visit_guard_signed_ub(struct nonneg_ctx *ctx, nir_scalar cond, bool truth,
                      void *data)
{
   struct bound_guard_state *st = data;
   int64_t ub = 0;
   if (cond_implies_signed_upper_bound(ctx, cond, st->target, truth, 0, &ub)) {
      st->best = st->found ? MIN2(st->best, ub) : ub;
      st->found = true;
   }
   return false;
}

static bool
dominating_guard_signed_upper_bound(struct nonneg_ctx *ctx, nir_scalar target,
                                    nir_block *block, int64_t *ub_out)
{
   struct bound_guard_state st = {
      .target = target,
      .found = false,
      .best = signed_max_for_bits(target.def->bit_size),
   };
   walk_dominating_guards(ctx, block, visit_guard_signed_ub, &st);
   if (st.found)
      *ub_out = st.best;
   return st.found;
}

static bool
cond_implies_ne_const(nir_scalar cond, nir_scalar target, bool truth,
                      unsigned depth, int64_t min_c, int64_t *c_out)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth >= 8 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_ne_const(nir_scalar_chase_alu_src(cond, 0), target,
                                   !truth, depth + 1, min_c, c_out);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      int64_t c0 = 0, c1 = 0;
      bool h0 = cond_implies_ne_const(nir_scalar_chase_alu_src(cond, 0), target,
                                      truth, depth + 1, min_c, &c0);
      bool h1 = cond_implies_ne_const(nir_scalar_chase_alu_src(cond, 1), target,
                                      truth, depth + 1, min_c, &c1);
      if (h0 && h1) {
         *c_out = MIN2(c0, c1);
         return true;
      }
      if (h0) {
         *c_out = c0;
         return true;
      }
      if (h1) {
         *c_out = c1;
         return true;
      }
      return false;
   }

   if ((op != nir_op_ine || !truth) && (op != nir_op_ieq || truth))
      return false;
   if (nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   const unsigned bit_size = target.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != bit_size || s1.def->bit_size != bit_size)
      return false;

   int64_t c;
   if (scalar_equal(s0, target) && nir_scalar_is_const(s1))
      c = nir_scalar_as_int(s1);
   else if (scalar_equal(s1, target) && nir_scalar_is_const(s0))
      c = nir_scalar_as_int(s0);
   else
      return false;

   if (c >= min_c && c <= signed_max_for_bits(bit_size)) {
      *c_out = c;
      return true;
   }
   return false;
}

static bool
visit_guard_ne_const(struct nonneg_ctx *ctx, nir_scalar cond, bool truth,
                     void *data)
{
   struct bound_guard_state *st = data;
   int64_t c = 0;
   if (cond_implies_ne_const(cond, st->target, truth, 0, st->min_c, &c)) {
      st->best = st->found ? MIN2(st->best, c) : c;
      st->found = true;
   }
   return false;
}

static bool
dominating_guard_ne_const(struct nonneg_ctx *ctx, nir_scalar target,
                          nir_block *block, int64_t min_c, int64_t *c_out)
{
   struct bound_guard_state st = {
      .target = target,
      .min_c = min_c,
      .found = false,
      .best = signed_max_for_bits(target.def->bit_size),
   };
   walk_dominating_guards(ctx, block, visit_guard_ne_const, &st);
   if (st.found)
      *c_out = st.best;
   return st.found;
}

static bool
is_nonneg_loop_iv_bounded(struct nonneg_ctx *ctx, nir_scalar s,
                          uint64_t *ub_out)
{
   if (ctx->iv_depth >= 4 || !nir_def_is_phi(s.def) ||
       s.def->num_components != 1)
      return false;

   nir_phi_instr *phi = nir_def_as_phi(s.def);
   nir_block *header = phi->instr.block;
   if (header->cf_node.parent->type != nir_cf_node_loop)
      return false;

   nir_loop *loop = nir_cf_node_as_loop(header->cf_node.parent);
   if (header != nir_loop_first_block(loop) || nir_block_num_preds(header) != 2)
      return false;

   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_def *init = NULL;
   nir_def *next = NULL;
   nir_block *latch = NULL;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == preheader) {
         init = src->src.ssa;
      } else {
         next = src->src.ssa;
         latch = src->pred;
      }
   }

   if (!init || !next || !latch)
      return false;

   nir_scalar next_s = nir_scalar_resolved(next, 0);
   if (!nir_scalar_is_alu(next_s) || nir_scalar_alu_op(next_s) != nir_op_iadd)
      return false;

   nir_alu_instr *add = nir_scalar_as_alu(next_s);
   nir_scalar a0 = nir_scalar_chase_alu_src(next_s, 0);
   nir_scalar a1 = nir_scalar_chase_alu_src(next_s, 1);
   nir_scalar step;
   if (scalar_equal(a0, s))
      step = nir_scalar_chase_movs(a1);
   else if (scalar_equal(a1, s))
      step = nir_scalar_chase_movs(a0);
   else
      return false;

   const int64_t smax = signed_max_for_bits(s.def->bit_size);

   ctx->iv_depth++;
   bool ok = false;
   uint64_t ub = (uint64_t)smax;
   nir_scalar init_s = nir_scalar_resolved(init, 0);
   uint64_t init_ub = (uint64_t)smax;

   if (scalar_nonneg_upper_bound(ctx, init_s, preheader, 0, &init_ub)) {
      if (add->no_signed_wrap && is_nonneg_at_block(ctx, step, latch)) {
         ok = true;
         int64_t next_ub = 0;
         if (dominating_guard_signed_upper_bound(ctx, next_s, latch, &next_ub)) {
            uint64_t back_ub = next_ub < 0 ? 0 : (uint64_t)next_ub;
            ub = MIN2(ub, MAX2(init_ub, back_ub));
         }
         int64_t guard_ub = 0;
         if (nir_scalar_is_const(step) && nir_scalar_as_int(step) >= 0 &&
             dominating_guard_signed_upper_bound(ctx, s, latch, &guard_ub)) {
            if (guard_ub < 0) {
               ub = MIN2(ub, init_ub);
            } else {
               int64_t back_ub =
                  MIN2(smax, guard_ub + nir_scalar_as_int(step));
               ub = MIN2(ub, MAX2(init_ub, (uint64_t)back_ub));
            }
         }
      } else if (nir_scalar_is_const(step) && nir_scalar_as_int(step) == 1) {
         int64_t guard_ub = 0;
         if (dominating_guard_signed_upper_bound(ctx, s, latch, &guard_ub)) {
            /* Top-tested unit-step loop: starting >= 0 and stepping by +1 only
             * when phi <= guard_ub < SMAX keeps phi within
             * [0, max(init_ub, guard_ub + 1)] without signed wrap. */
            ok = true;
            uint64_t back_ub = guard_ub < 0 ? 0 : (uint64_t)(guard_ub + 1);
            ub = MIN2(ub, MAX2(init_ub, back_ub));
         }

         int64_t next_ub = 0;
         if (init_ub < (uint64_t)smax &&
             dominating_guard_signed_upper_bound(ctx, next_s, latch, &next_ub)) {
            /* Bottom-tested unit-step loop (do { ... j++; } while (j < N)):
             * starting in [0, SMAX - 1] ensures iteration 0's j + 1 does not
             * wrap to SMIN, and branching back only when next <= next_ub < SMAX
             * preserves 0 <= phi <= max(init_ub, next_ub) <= SMAX - 1 on every
             * iteration by induction. */
            ok = true;
            uint64_t back_ub = next_ub < 1 ? 0 : (uint64_t)next_ub;
            ub = MIN2(ub, MAX2(init_ub, back_ub));
         }

         int64_t ne_c = 0;
         if (dominating_guard_ne_const(ctx, s, latch, (int64_t)init_ub, &ne_c)) {
            ok = true;
            ub = MIN2(ub, (uint64_t)ne_c);
         }
         if (init_ub < (uint64_t)smax &&
             dominating_guard_ne_const(ctx, next_s, latch, (int64_t)init_ub + 1,
                                       &ne_c)) {
            ok = true;
            ub = MIN2(ub, (uint64_t)(ne_c - 1));
         }
      }
   }
   ctx->iv_depth--;

   if (ok && ub_out)
      *ub_out = ub;
   return ok;
}

static bool
scalar_nonneg_upper_bound(struct nonneg_ctx *ctx, nir_scalar s,
                          nir_block *block, unsigned depth, uint64_t *ub_out)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bit_size = s.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   const uint64_t smax = (uint64_t)signed_max_for_bits(bit_size);
   bool found = false;
   uint64_t ub = smax;

   uint64_t uub = nir_unsigned_upper_bound(ctx->shader, ctx->range_ht, s);
   if (uub <= smax) {
      found = true;
      ub = uub;
   }

   uint64_t gid_ub = 0;
   if (bounded_global_id_plus_base_ub(ctx->shader, s, &gid_ub)) {
      found = true;
      ub = MIN2(ub, gid_ub);
   }

   if (depth < 6) {
      if (nir_def_is_phi(s.def)) {
         uint64_t iv_ub = 0;
         if (is_nonneg_loop_iv_bounded(ctx, s, &iv_ub)) {
            found = true;
            ub = MIN2(ub, iv_ub);
         }
      } else if (nir_scalar_is_alu(s)) {
         switch (nir_scalar_alu_op(s)) {
         case nir_op_imax: {
            uint64_t u0 = 0, u1 = 0;
            bool h0 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 0), block, depth + 1, &u0);
            bool h1 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 1), block, depth + 1, &u1);
            if (h0 && h1) {
               found = true;
               ub = MIN2(ub, MAX2(u0, u1));
            } else if (h0 || h1) {
               found = true;
            }
            break;
         }
         case nir_op_iand: {
            uint64_t u0 = 0, u1 = 0;
            bool h0 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 0), block, depth + 1, &u0);
            bool h1 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 1), block, depth + 1, &u1);
            if (h0) {
               found = true;
               ub = MIN2(ub, u0);
            }
            if (h1) {
               found = true;
               ub = MIN2(ub, u1);
            }
            break;
         }
         case nir_op_umod: {
            uint64_t u0 = 0, u1 = 0;
            bool h0 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 0), block, depth + 1, &u0);
            bool h1 = scalar_nonneg_upper_bound(
               ctx, nir_scalar_chase_alu_src(s, 1), block, depth + 1, &u1);
            if (h0) {
               found = true;
               ub = MIN2(ub, u0);
            }
            if (h1) {
               found = true;
               ub = MIN2(ub, u1 > 0 ? u1 - 1 : 0);
            }
            break;
         }
         case nir_op_imin: {
            uint64_t u0 = 0, u1 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1)) {
               found = true;
               ub = MIN2(ub, MIN2(u0, u1));
            }
            break;
         }
         case nir_op_ior:
         case nir_op_ixor: {
            uint64_t u0 = 0, u1 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1)) {
               uint64_t combined = u0 | u1;
               uint64_t mask_ub =
                  combined ? ((1ull << util_last_bit64(combined)) - 1) : 0;
               found = true;
               ub = MIN2(ub, MIN2(smax, mask_ub));
            }
            break;
         }
         case nir_op_idiv: {
            uint64_t u0 = 0, u1 = 0;
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0) &&
                scalar_nonneg_upper_bound(ctx, b, block, depth + 1, &u1)) {
               found = true;
               if (nir_scalar_is_const(b) && nir_scalar_as_int(b) >= 1)
                  ub = MIN2(ub, u0 / (uint64_t)nir_scalar_as_int(b));
               else
                  ub = MIN2(ub, u0);
            }
            break;
         }
         case nir_op_ishr:
         case nir_op_ushr: {
            uint64_t u0 = 0;
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0)) {
               found = true;
               if (nir_scalar_is_const(b)) {
                  uint64_t shift = nir_scalar_as_uint(b) & (bit_size - 1);
                  ub = MIN2(ub, u0 >> shift);
               } else {
                  ub = MIN2(ub, u0);
               }
            }
            break;
         }
         case nir_op_udiv: {
            uint64_t u0 = 0;
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0)) {
               found = true;
               if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) >= 1)
                  ub = MIN2(ub, u0 / nir_scalar_as_uint(b));
               else
                  ub = MIN2(ub, u0);
            }
            break;
         }
         case nir_op_irem: {
            uint64_t u0 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0)) {
               found = true;
               ub = MIN2(ub, u0);
            }
            break;
         }
         case nir_op_imod: {
            uint64_t u1 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1)) {
               found = true;
               ub = MIN2(ub, u1 > 0 ? u1 - 1 : 0);
            }
            break;
         }
         case nir_op_iadd: {
            uint64_t u0 = 0, u1 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1)) {
               if (u0 <= smax - u1) {
                  found = true;
                  ub = MIN2(ub, u0 + u1);
               } else if (nir_scalar_as_alu(s)->no_signed_wrap) {
                  found = true;
               }
            }
            break;
         }
         case nir_op_imul: {
            uint64_t u0 = 0, u1 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1)) {
               if (u0 * u1 <= smax) {
                  found = true;
                  ub = MIN2(ub, u0 * u1);
               } else if (nir_scalar_as_alu(s)->no_signed_wrap) {
                  found = true;
               }
            }
            break;
         }
         case nir_op_ishl: {
            uint64_t u0 = 0;
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (nir_scalar_is_const(b) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 0),
                                          block, depth + 1, &u0)) {
               uint64_t shift = nir_scalar_as_uint(b) & (bit_size - 1);
               if (u0 == 0) {
                  found = true;
                  ub = 0;
               } else if (shift < bit_size - 1 && u0 <= (smax >> shift)) {
                  found = true;
                  ub = MIN2(ub, u0 << shift);
               }
            }
            break;
         }
         case nir_op_i2i16:
         case nir_op_i2i32: {
            nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
            uint64_t u0 = 0;
            if (s0.def->bit_size < bit_size &&
                scalar_nonneg_upper_bound(ctx, s0, block, depth + 1, &u0)) {
               found = true;
               ub = MIN2(ub, u0);
            }
            break;
         }
         case nir_op_bcsel: {
            uint64_t u1 = 0, u2 = 0;
            if (scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 1),
                                          block, depth + 1, &u1) &&
                scalar_nonneg_upper_bound(ctx, nir_scalar_chase_alu_src(s, 2),
                                          block, depth + 1, &u2)) {
               found = true;
               ub = MIN2(ub, MAX2(u1, u2));
            }
            break;
         }
         default:
            break;
         }
      }
   }

   if (block) {
      if (!found && dominating_guard_implies(ctx, s, block, cond_implies_nonneg))
         found = true;

      if (found) {
         int64_t guard_ub = 0;
         if (dominating_guard_signed_upper_bound(ctx, s, block, &guard_ub))
            ub = guard_ub < 0 ? 0 : MIN2(ub, (uint64_t)guard_ub);
      }
   }

   if (found && ub_out)
      *ub_out = ub;
   return found;
}

static bool
scalar_is_nonneg_expr(struct nonneg_ctx *ctx, nir_scalar s, unsigned depth)
{
   return scalar_nonneg_upper_bound(ctx, s, NULL, depth, NULL);
}

static bool
cond_implies_nonneg(struct nonneg_ctx *ctx, nir_scalar cond, nir_scalar target,
                    bool truth, unsigned depth)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth >= 8 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 0), target,
                                 !truth, depth + 1);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      return cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 0), target,
                                 truth, depth + 1) ||
             cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 1), target,
                                 truth, depth + 1);
   }

   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   const unsigned bit_size = target.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != bit_size || s1.def->bit_size != bit_size)
      return false;

   const uint64_t sign_bit = sign_bit_for_bits(bit_size);

   switch (op) {
   case nir_op_ige:
      if (truth) {
         if (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0))
            return true;
      } else {
         if (scalar_equal(s1, target) &&
             ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
              scalar_is_nonneg_expr(ctx, s0, 0)))
            return true;
      }
      return false;

   case nir_op_ilt:
      if (!truth) {
         if (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0))
            return true;
      } else {
         if (scalar_equal(s1, target) &&
             ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
              scalar_is_nonneg_expr(ctx, s0, 0)))
            return true;
      }
      return false;

   case nir_op_ult:
      if (truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= sign_bit) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0))
            return true;
      }
      return false;

   case nir_op_uge:
      if (!truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= sign_bit) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0))
            return true;
      }
      return false;

   case nir_op_ieq:
      if (!truth)
         return false;
      return (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0)) ||
             (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0));

   case nir_op_ine:
      if (truth)
         return false;
      return (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0)) ||
             (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0));

   default:
      return false;
   }
}

static bool
is_nonneg_at_block(struct nonneg_ctx *ctx, nir_scalar target, nir_block *block)
{
   return scalar_nonneg_upper_bound(ctx, target, block, 0, NULL);
}

static bool
opt_nonneg_idiv_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct nonneg_ctx *ctx = data;
   const unsigned bit_size = alu->def.bit_size;

   if (!supported_bit_size(bit_size) || alu->def.num_components != 1)
      return false;

   const nir_op op = alu->op;
   if (op != nir_op_idiv && op != nir_op_imod && op != nir_op_irem)
      return false;

   if (!ctx->range_ht)
      ctx->range_ht = _mesa_pointer_hash_table_create(NULL);

   nir_scalar sa = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar sb = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_block *block = alu->instr.block;

   const bool nonneg_a = is_nonneg_at_block(ctx, sa, block);
   const bool nonneg_b = is_nonneg_at_block(ctx, sb, block);
   if (!nonneg_a && !nonneg_b)
      return false;

   /* For 8/16-bit, nir_lower_idiv's convert_instr_small() lowers signed
    * idiv/irem directly via float with no iabs or sign fixup; only both-nonneg
    * rewrites (which drop imod's epilogue and unlock unsigned constant/uniform
    * lowering) are profitable. */
   if (bit_size < 32 && !(nonneg_a && nonneg_b))
      return false;

   /* Keep constant-divisor signed division with unknown-sign dividend for
    * nir_opt_idiv_const, which emits tighter signed magic-multiply sequences. */
   if (!nonneg_a && nir_scalar_is_const(sb))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *d = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *res = NULL;

   if (nonneg_a && nonneg_b) {
      res = (op == nir_op_idiv) ? nir_udiv(b, a, d) : nir_umod(b, a, d);
   } else if (nonneg_a) {
      nir_def *abs_d = nir_iabs(b, d);
      if (op == nir_op_irem) {
         res = nir_umod(b, a, abs_d);
      } else {
         nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
         if (op == nir_op_idiv) {
            nir_def *q = nir_udiv(b, a, abs_d);
            res = nir_bcsel(b, nir_ilt(b, d, zero), nir_ineg(b, q), q);
         } else {
            nir_def *r = nir_umod(b, a, abs_d);
            nir_def *neg_adj = nir_bcsel(b, nir_ilt(b, d, zero), d, zero);
            res =
               nir_bcsel(b, nir_ieq(b, r, zero), zero, nir_iadd(b, r, neg_adj));
         }
      }
   } else {
      nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
      nir_def *abs_a = nir_iabs(b, a);
      nir_def *neg_a = nir_ilt(b, a, zero);
      if (op == nir_op_idiv) {
         nir_def *q = nir_udiv(b, abs_a, d);
         res = nir_bcsel(b, neg_a, nir_ineg(b, q), q);
      } else if (op == nir_op_irem) {
         nir_def *r = nir_umod(b, abs_a, d);
         res = nir_bcsel(b, neg_a, nir_ineg(b, r), r);
      } else {
         nir_def *r = nir_umod(b, abs_a, d);
         nir_def *neg_r =
            nir_bcsel(b, nir_ieq(b, r, zero), zero, nir_isub(b, d, r));
         res = nir_bcsel(b, neg_a, neg_r, r);
      }
   }

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_opt_nonneg_idiv(nir_shader *shader)
{
   bool progress = false;

   /* Range analysis caches SSA indices, which are local to each impl. */
   nir_foreach_function_impl(impl, shader) {
      struct nonneg_ctx ctx = {
         .shader = shader,
      };
      bool func_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu)
               func_progress |= opt_nonneg_idiv_instr(
                  &b, nir_instr_as_alu(instr), &ctx);
         }
      }

      if (ctx.range_ht)
         _mesa_hash_table_destroy(ctx.range_ht, NULL);
      progress |= nir_progress(func_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
