/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Unswitch counted 1D/2D loops on overflow-safe affine range predicates.
 *
 * Convolution, stencil, and image-filter kernels commonly loop over a runtime
 * window (e.g. kh in [0, kh_bound), kw in [0, kw_bound)) and guard every tap
 * with an affine bounds check such as:
 *
 *    iy = oy * stride_y + kh * dil_y - pad_y;
 *    if (iy >= 0 && iy < in_h) {
 *       for (kw = 0; kw < kernel_w; kw++) {
 *          ix = ox * stride_w + kw * dil_w - pad_w;
 *          if (ix >= 0 && ix < in_w) { ... }
 *       }
 *    }
 *
 * Keeping the bounds check inside the inner loop forces per-tap control flow
 * (barriers to load/ALU overlap) or costly OOB address redirection. For the
 * interior of the domain (typically >90% of invocations), all iterations stay
 * in bounds. This pass computes an exact, overflow-free uniform-assisted guard
 * before the loop:
 *
 *    if (all_in_bounds) {
 *       // Cloned loop with matched bounds checks folded to constants;
 *       // eligible for straight-line runtime unrolling below.
 *    } else {
 *       // Original border loop (marked dont_unroll to keep code compact).
 *    }
 */

#include "agx_nir.h"
#include "agx_nir_lanes.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#define MAX_NEST 2
#define MAX_CHECKS 8
#define MAX_CLAMPS 64
#define MAX_CLAMP_GROUPS 8
#define MAX_LOOP_INSTRS 160
#define MAX_CLAMP_LOOP_INSTRS 600
#define MAX_INV_DEPTH 10

struct simple_loop {
   nir_loop *loop;
   nir_if *terminator;
   nir_phi_instr *iv;
   nir_scalar bound;
   int32_t init;
   int32_t inc;
   bool bound_inclusive;
   bool bottom_exit;
};

struct bounds_check {
   nir_def *def;
   nir_scalar val;
   nir_scalar limit;
   unsigned loop_idx;
   bool replacement;
};

static bool
block_is_lone_break(nir_block *block)
{
   nir_instr *last = nir_block_last_instr(block);
   return last && last == nir_block_first_instr(block) &&
          last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}

static bool
branch_is_lone_break(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   return node->type == nir_cf_node_block &&
          block_is_lone_break(nir_cf_node_as_block(node));
}

static bool
branch_is_empty(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   return node->type == nir_cf_node_block &&
          exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
}

static bool
node_inside_cf(const nir_cf_node *node, const nir_cf_node *ancestor)
{
   for (const nir_cf_node *cur = node; cur; cur = cur->parent) {
      if (cur == ancestor)
         return true;
   }
   return false;
}

static bool
def_outside_loop(nir_def *def, nir_loop *loop)
{
   return !node_inside_cf(&nir_def_block(def)->cf_node, &loop->cf_node);
}

static bool
def_dominates_preheader(nir_def *def, nir_loop *outer)
{
   nir_block *pre = nir_loop_predecessor_block(outer);
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre))
      return false;
   return nir_block_dominates(nir_def_block(def), pre);
}

static bool
alu_is_speculatable(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static nir_loop *
enclosing_loop(nir_block *block)
{
   for (nir_cf_node *cur = block->cf_node.parent; cur; cur = cur->parent) {
      if (cur->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(cur);
   }
   return NULL;
}

/* Return the exact height (0..rem) of a safe loop-invariant expression DAG
 * inside `outer`, or -1 if non-invariant or deeper than `rem`.
 *
 * Cache entries are order-independent:
 *   - 1: permanently non-invariant (or height > MAX_INV_DEPTH)
 *   - 2 + h: exact invariant height `h` (0 <= h <= MAX_INV_DEPTH)
 * Truncations due to `rem < MAX_INV_DEPTH` are not cached as permanent
 * failures, and cached heights are checked against `rem` so cached and fresh
 * queries always agree. */
static int
safe_invariant_height(nir_def *def, nir_loop *outer, unsigned rem,
                      struct hash_table *cache, bool *truncated_out)
{
   if (def_outside_loop(def, outer))
      return def_dominates_preheader(def, outer) ? 0 : -1;
   if (cache) {
      struct hash_entry *he = _mesa_hash_table_search(cache, def);
      if (he) {
         uintptr_t tag = (uintptr_t)he->data;
         if (tag == 1)
            return -1;
         unsigned h = (unsigned)(tag - 2);
         if (h <= rem)
            return (int)h;
         if (truncated_out)
            *truncated_out = true;
         return -1;
      }
   }
   if (rem == 0) {
      if (truncated_out)
         *truncated_out = true;
      return -1;
   }
   if (cache)
      _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)1);

   bool ok = false;
   bool truncated = false;
   int max_child = 0;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      ok = true;
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!alu_is_speculatable(alu))
         break;
      ok = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         bool child_trunc = false;
         int ch = safe_invariant_height(alu->src[i].src.ssa, outer, rem - 1,
                                        cache, &child_trunc);
         if (ch < 0) {
            ok = false;
            truncated |= child_trunc;
            if (!child_trunc)
               break;
         } else if (ch > max_child) {
            max_child = ch;
         }
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      if (!info->has_dest)
         break;
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
         break;
      const bool speculatable_read =
         nir_intrinsic_can_reorder(intr) && nir_intrinsic_has_access(intr) &&
         (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE);
      const bool const_push_const =
         intr->intrinsic == nir_intrinsic_load_push_constant &&
         nir_src_is_const(intr->src[0]);
      const bool always_safe =
         intr->intrinsic == nir_intrinsic_load_preamble ||
         const_push_const ||
         (info->num_srcs == 0 && nir_intrinsic_can_reorder(intr)) ||
         speculatable_read;
      const bool header_safe =
         instr->block == nir_loop_first_block(outer) &&
         nir_intrinsic_can_reorder(intr);
      if (!always_safe && !header_safe)
         break;
      ok = true;
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         bool child_trunc = false;
         int ch = safe_invariant_height(intr->src[i].ssa, outer, rem - 1,
                                        cache, &child_trunc);
         if (ch < 0) {
            ok = false;
            truncated |= child_trunc;
            if (!child_trunc)
               break;
         } else if (ch > max_child) {
            max_child = ch;
         }
      }
      break;
   }
   default:
      ok = false;
      break;
   }

   if (ok) {
      int h = max_child + 1;
      if (cache)
         _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)(2 + h));
      return h;
   }

   if (truncated && rem < MAX_INV_DEPTH) {
      if (cache)
         _mesa_hash_table_remove_key(cache, def);
      if (truncated_out)
         *truncated_out = true;
   }
   return -1;
}

static bool
safe_invariant_def_cached(nir_def *def, nir_loop *outer, unsigned depth,
                          struct hash_table *cache)
{
   return safe_invariant_height(def, outer, depth, cache, NULL) >= 0;
}

static bool
safe_invariant_def(nir_def *def, nir_loop *outer, unsigned depth)
{
   struct hash_table *cache = _mesa_pointer_hash_table_create(NULL);
   bool ok = safe_invariant_def_cached(def, outer, depth, cache);
   _mesa_hash_table_destroy(cache, NULL);
   return ok;
}

static bool
safe_invariant(nir_scalar s, nir_loop *outer, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   return safe_invariant_def(s.def, outer, depth);
}

static nir_def *
rematerialize_def(nir_builder *b, nir_def *def, nir_loop *outer,
                  struct hash_table *remap)
{
   if (def_outside_loop(def, outer)) {
      assert(def_dominates_preheader(def, outer));
      return def;
   }
   struct hash_entry *he = _mesa_hash_table_search(remap, def);
   if (he)
      return he->data;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         rematerialize_def(b, alu->src[i].src.ssa, outer, remap);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i)
         rematerialize_def(b, intr->src[i].ssa, outer, remap);
   }
   nir_instr *clone = nir_instr_clone_deep(b->shader, instr, remap);
   nir_builder_instr_insert(b, clone);
   nir_def *res = nir_instr_def(clone);
   _mesa_hash_table_insert(remap, def, res);
   return res;
}

static nir_def *
rematerialize_scalar(nir_builder *b, nir_scalar s, nir_loop *outer,
                     struct hash_table *remap)
{
   s = nir_scalar_chase_movs(s);
   nir_def *d = rematerialize_def(b, s.def, outer, remap);
   return d->num_components == 1 ? d : nir_channel(b, d, s.comp);
}

static bool
is_const_scalar(nir_scalar s, int64_t val)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) && nir_scalar_as_int(s) == val;
}

/* Match iv = phi(preheader: init, latch: iv + 1) and single top or bottom exit
 * breaking when test_val >= bound (or bound < test_val when
 * allow_general_bounds is set), with uniform 32-bit bound. */
static bool
match_simple_loop(nir_loop *loop, nir_loop *outer, struct simple_loop *out,
                  bool allow_general_bounds)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop) ||
       loop->control == nir_loop_control_dont_unroll ||
       (!allow_general_bounds && loop->partially_unrolled))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre) ||
       nir_block_is_unreachable(header) || nir_block_is_unreachable(latch))
      return false;

   nir_if *term = NULL;
   bool break_in_then = false;
   bool can_be_top = false;
   bool can_be_bottom = false;

   nir_cf_node *after_header = nir_cf_node_next(&header->cf_node);
   nir_cf_node *before_latch = nir_cf_node_prev(&latch->cf_node);
   if (after_header && after_header->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(after_header);
      if (branch_is_lone_break(&nif->then_list) && branch_is_empty(&nif->else_list)) {
         term = nif;
         break_in_then = true;
         can_be_top = true;
         if (after_header == before_latch && exec_list_is_empty(&latch->instr_list))
            can_be_bottom = true;
      } else if (branch_is_lone_break(&nif->else_list) && branch_is_empty(&nif->then_list)) {
         term = nif;
         break_in_then = false;
         can_be_top = true;
         if (after_header == before_latch && exec_list_is_empty(&latch->instr_list))
            can_be_bottom = true;
      }
   }

   if (!term) {
      if (before_latch && before_latch->type == nir_cf_node_if &&
          exec_list_is_empty(&latch->instr_list)) {
         nir_if *nif = nir_cf_node_as_if(before_latch);
         if (branch_is_lone_break(&nif->then_list) && branch_is_empty(&nif->else_list)) {
            term = nif;
            break_in_then = true;
            can_be_bottom = true;
         } else if (branch_is_lone_break(&nif->else_list) && branch_is_empty(&nif->then_list)) {
            term = nif;
            break_in_then = false;
            can_be_bottom = true;
         }
      }
   }

   if (!term)
      return false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_jump)
            continue;
         if (nir_instr_as_jump(instr)->type == nir_jump_return)
            return false;
         if (enclosing_loop(block) == loop &&
             block->cf_node.parent != &term->cf_node)
            return false;
      }
   }

   nir_scalar cond = nir_scalar_resolved(term->condition.ssa, 0);
   bool want_true = break_in_then;
   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      want_true = !want_true;
   }
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op eff = nir_scalar_alu_op(cond);
   if (!want_true) {
      switch (eff) {
      case nir_op_ilt: eff = nir_op_ige; break;
      case nir_op_ige: eff = nir_op_ilt; break;
      default: return false;
      }
   }

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return false;

   nir_scalar test_scalar, bound_scalar;
   bool bound_inclusive = false;
   if (eff == nir_op_ige) {
      test_scalar = s0;
      bound_scalar = s1;
      bound_inclusive = false;
   } else if (allow_general_bounds && eff == nir_op_ilt) {
      /* Breaks when bound < test_val, i.e. test_val > bound (inclusive). */
      test_scalar = s1;
      bound_scalar = s0;
      bound_inclusive = true;
   } else {
      return false;
   }

   if (bound_scalar.def->divergent || !safe_invariant(bound_scalar, outer, 10))
      return false;

   nir_phi_instr *iv = NULL;
   int32_t init_const = 0;
   int32_t inc_const = 1;
   bool bottom_exit = false;
   nir_foreach_phi(phi, header) {
      if (phi->def.num_components != 1 || phi->def.bit_size != 32 ||
          phi->def.divergent)
         continue;
      if (exec_list_length(&phi->srcs) != 2)
         continue;
      nir_def *init_val = NULL, *latch_val = NULL;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == latch)
            latch_val = psrc->src.ssa;
         else if (!node_inside_cf(&psrc->pred->cf_node, &loop->cf_node))
            init_val = psrc->src.ssa;
      }
      if (!init_val || !latch_val)
         continue;
      nir_scalar init_s = nir_scalar_chase_movs(nir_get_scalar(init_val, 0));
      if (!nir_scalar_is_const(init_s))
         continue;
      int64_t init_i64 = nir_scalar_as_int(init_s);
      if (allow_general_bounds) {
         if (init_i64 < -1024 || init_i64 > 1024)
            continue;
      } else if (init_i64 != 0) {
         continue;
      }
      nir_scalar ls = nir_scalar_resolved(latch_val, 0);
      if (!nir_scalar_is_alu(ls) || nir_scalar_alu_op(ls) != nir_op_iadd)
         continue;
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(ls, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(ls, 1));
      nir_scalar iv_s = nir_get_scalar(&phi->def, 0);
      bool matches_inc = false;
      int64_t inc = 0;
      if (nir_scalar_equal(a, iv_s) && nir_scalar_is_const(b)) {
         inc = nir_scalar_as_int(b);
         matches_inc = allow_general_bounds ? (inc >= 1 && inc <= 16) : (inc == 1);
      } else if (nir_scalar_equal(b, iv_s) && nir_scalar_is_const(a)) {
         inc = nir_scalar_as_int(a);
         matches_inc = allow_general_bounds ? (inc >= 1 && inc <= 16) : (inc == 1);
      }
      if (!matches_inc)
         continue;

      if (can_be_top && nir_scalar_equal(test_scalar, iv_s)) {
         iv = phi;
         init_const = (int32_t)init_i64;
         inc_const = (int32_t)inc;
         bottom_exit = false;
         break;
      }
      if (can_be_bottom && nir_scalar_equal(test_scalar, ls)) {
         iv = phi;
         init_const = (int32_t)init_i64;
         inc_const = (int32_t)inc;
         bottom_exit = true;
         break;
      }
   }

   if (!iv)
      return false;

   *out = (struct simple_loop){
      .loop = loop,
      .terminator = term,
      .iv = iv,
      .bound = bound_scalar,
      .init = init_const,
      .inc = inc_const,
      .bound_inclusive = bound_inclusive,
      .bottom_exit = bottom_exit,
   };
   return true;
}

static bool
has_outside_use(nir_def *def, nir_loop *loop)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) {
         if (!node_inside_cf(&nir_src_use_if(src)->cf_node, &loop->cf_node))
            return true;
      } else {
         if (!node_inside_cf(&nir_src_use_instr(src)->block->cf_node, &loop->cf_node))
            return true;
      }
   }
   return false;
}

static bool
loop_tree_safe(nir_loop *outer, unsigned max_instrs)
{
   unsigned count = 0;
   nir_foreach_block_in_cf_node(block, &outer->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            if (agx_nir_lane_dependent(nir_instr_as_intrinsic(instr)))
               return false;
         } else if (instr->type == nir_instr_type_tex) {
            if (nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr)))
               return false;
         } else if (instr->type == nir_instr_type_call ||
                    instr->type == nir_instr_type_deref) {
            return false;
         }

         /* Keep live-outs limited to ALU/const/undef/phi (handles/barycentrics
          * must not pass through new phis). */
         nir_def *def = nir_instr_def(instr);
         if (def && instr->type != nir_instr_type_alu &&
             instr->type != nir_instr_type_load_const &&
             instr->type != nir_instr_type_undef &&
             instr->type != nir_instr_type_phi &&
             has_outside_use(def, outer))
            return false;

         if (instr->type != nir_instr_type_phi) {
            if (++count > max_instrs)
               return false;
         }
      }
   }
   return true;
}

static int
analyze_affine_cached(nir_scalar s, const struct simple_loop *loops, unsigned nloops,
                      nir_loop *outer, unsigned depth,
                      struct hash_table *aff_cache, struct hash_table *inv_cache)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || depth == 0)
      return -2;

   if (s.comp == 0) {
      struct hash_entry *he = _mesa_hash_table_search(aff_cache, s.def);
      if (he)
         return (int)((intptr_t)he->data) - 4;
   }

   for (unsigned i = 0; i < nloops; ++i) {
      if (s.def == &loops[i].iv->def && s.comp == 0) {
         _mesa_hash_table_insert(aff_cache, s.def, (void *)(intptr_t)((int)i + 4));
         return (int)i;
      }
   }

   if (safe_invariant_def_cached(s.def, outer, MAX_INV_DEPTH, inv_cache)) {
      if (s.comp == 0)
         _mesa_hash_table_insert(aff_cache, s.def, (void *)(intptr_t)(-1 + 4));
      return -1;
   }

   if (!nir_scalar_is_alu(s)) {
      if (s.comp == 0)
         _mesa_hash_table_insert(aff_cache, s.def, (void *)(intptr_t)(-2 + 4));
      return -2;
   }

   if (s.comp == 0)
      _mesa_hash_table_insert(aff_cache, s.def, (void *)(intptr_t)(-2 + 4));

   /* Because safe_invariant_def_cached(s.def, outer, MAX_INV_DEPTH) returned
    * false above, never synthesize `-1` here: emit_affine() relies on `-1`
    * matching safe_invariant(..., MAX_INV_DEPTH) exactly. */
   int res = -2;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_iadd:
   case nir_op_isub: {
      int l0 = analyze_affine_cached(nir_scalar_chase_alu_src(s, 0), loops, nloops,
                                     outer, depth - 1, aff_cache, inv_cache);
      int l1 = analyze_affine_cached(nir_scalar_chase_alu_src(s, 1), loops, nloops,
                                     outer, depth - 1, aff_cache, inv_cache);
      if (l0 == -2 || l1 == -2 || (l0 == -1 && l1 == -1))
         res = -2;
      else if (l0 == -1)
         res = l1;
      else if (l1 == -1 || l0 == l1)
         res = l0;
      break;
   }
   case nir_op_ineg: {
      int l0 = analyze_affine_cached(nir_scalar_chase_alu_src(s, 0), loops, nloops,
                                     outer, depth - 1, aff_cache, inv_cache);
      res = l0 >= 0 ? l0 : -2;
      break;
   }
   case nir_op_imul: {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      int l0 = analyze_affine_cached(a, loops, nloops, outer, depth - 1,
                                     aff_cache, inv_cache);
      int l1 = analyze_affine_cached(b, loops, nloops, outer, depth - 1,
                                     aff_cache, inv_cache);
      if (l0 == -2 || l1 == -2 || (l0 == -1 && l1 == -1))
         res = -2;
      else if (l0 == -1 && !a.def->divergent)
         res = l1;
      else if (l1 == -1 && !b.def->divergent)
         res = l0;
      break;
   }
   case nir_op_ishl: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh) || nir_scalar_as_uint(sh) >= 31) {
         res = -2;
      } else {
         int l0 = analyze_affine_cached(a, loops, nloops, outer, depth - 1,
                                        aff_cache, inv_cache);
         res = l0 >= 0 ? l0 : -2;
      }
      break;
   }
   default:
      res = -2;
      break;
   }

   if (s.comp == 0)
      _mesa_hash_table_insert(aff_cache, s.def, (void *)(intptr_t)(res + 4));
   return res;
}

static int
analyze_affine(nir_scalar s, const struct simple_loop *loops, unsigned nloops,
               nir_loop *outer, unsigned depth)
{
   struct hash_table *aff_cache = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *inv_cache = _mesa_pointer_hash_table_create(NULL);
   int res = analyze_affine_cached(s, loops, nloops, outer, depth, aff_cache, inv_cache);
   _mesa_hash_table_destroy(aff_cache, NULL);
   _mesa_hash_table_destroy(inv_cache, NULL);
   return res;
}

static void
emit_affine(nir_builder *b, nir_scalar s, const struct simple_loop *loops,
            unsigned loop_idx, nir_loop *outer, struct hash_table *remap,
            nir_def **out_base, nir_def **out_step)
{
   s = nir_scalar_chase_movs(s);
   if (s.def == &loops[loop_idx].iv->def && s.comp == 0) {
      *out_base = nir_imm_int(b, loops[loop_idx].init);
      *out_step = nir_imm_int(b, 1);
      return;
   }
   if (safe_invariant(s, outer, MAX_INV_DEPTH)) {
      *out_base = rematerialize_scalar(b, s, outer, remap);
      *out_step = nir_imm_int(b, 0);
      return;
   }
   switch (nir_scalar_alu_op(s)) {
   case nir_op_iadd: {
      nir_def *b0, *s0, *b1, *s1;
      emit_affine(b, nir_scalar_chase_alu_src(s, 0), loops, loop_idx, outer, remap, &b0, &s0);
      emit_affine(b, nir_scalar_chase_alu_src(s, 1), loops, loop_idx, outer, remap, &b1, &s1);
      *out_base = nir_iadd(b, b0, b1);
      *out_step = nir_iadd(b, s0, s1);
      return;
   }
   case nir_op_isub: {
      nir_def *b0, *s0, *b1, *s1;
      emit_affine(b, nir_scalar_chase_alu_src(s, 0), loops, loop_idx, outer, remap, &b0, &s0);
      emit_affine(b, nir_scalar_chase_alu_src(s, 1), loops, loop_idx, outer, remap, &b1, &s1);
      *out_base = nir_isub(b, b0, b1);
      *out_step = nir_isub(b, s0, s1);
      return;
   }
   case nir_op_ineg: {
      nir_def *b0, *s0;
      emit_affine(b, nir_scalar_chase_alu_src(s, 0), loops, loop_idx, outer, remap, &b0, &s0);
      *out_base = nir_ineg(b, b0);
      *out_step = nir_ineg(b, s0);
      return;
   }
   case nir_op_imul: {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (safe_invariant(a, outer, MAX_INV_DEPTH) && !a.def->divergent) {
         nir_def *k = rematerialize_scalar(b, a, outer, remap);
         nir_def *b1, *s1;
         emit_affine(b, c, loops, loop_idx, outer, remap, &b1, &s1);
         *out_base = nir_imul(b, k, b1);
         *out_step = nir_imul(b, k, s1);
      } else {
         nir_def *k = rematerialize_scalar(b, c, outer, remap);
         nir_def *b0, *s0;
         emit_affine(b, a, loops, loop_idx, outer, remap, &b0, &s0);
         *out_base = nir_imul(b, b0, k);
         *out_step = nir_imul(b, s0, k);
      }
      return;
   }
   case nir_op_ishl: {
      uint32_t sh = nir_scalar_as_uint(nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1)));
      nir_def *b0, *s0;
      emit_affine(b, nir_scalar_chase_alu_src(s, 0), loops, loop_idx, outer, remap, &b0, &s0);
      *out_base = nir_ishl_imm(b, b0, sh);
      *out_step = nir_ishl_imm(b, s0, sh);
      return;
   }
   default:
      UNREACHABLE("unexpected affine op");
   }
}

enum cmp_kind {
   CMP_NONE,
   CMP_LT0,
   CMP_GE0,
   CMP_LT_LIM,
   CMP_GE_LIM,
};

struct parsed_cmp {
   enum cmp_kind kind;
   nir_scalar val;
   nir_scalar limit;
};

static struct parsed_cmp
parse_cmp(nir_scalar d, nir_loop *outer)
{
   d = nir_scalar_chase_movs(d);
   bool neg = false;
   while (nir_scalar_is_alu(d) && nir_scalar_alu_op(d) == nir_op_inot) {
      d = nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
      neg = !neg;
   }
   if (!nir_scalar_is_alu(d))
      return (struct parsed_cmp){ .kind = CMP_NONE };

   nir_op op = nir_scalar_alu_op(d);
   if (neg) {
      if (op == nir_op_ilt) op = nir_op_ige;
      else if (op == nir_op_ige) op = nir_op_ilt;
      else return (struct parsed_cmp){ .kind = CMP_NONE };
   }
   if (op != nir_op_ilt && op != nir_op_ige)
      return (struct parsed_cmp){ .kind = CMP_NONE };

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return (struct parsed_cmp){ .kind = CMP_NONE };

   if (op == nir_op_ilt && is_const_scalar(s1, 0))
      return (struct parsed_cmp){ .kind = CMP_LT0, .val = s0 };
   if (op == nir_op_ige && is_const_scalar(s1, 0))
      return (struct parsed_cmp){ .kind = CMP_GE0, .val = s0 };
   if (op == nir_op_ilt && is_const_scalar(s0, -1))
      return (struct parsed_cmp){ .kind = CMP_GE0, .val = s1 };
   if (op == nir_op_ige && is_const_scalar(s0, -1))
      return (struct parsed_cmp){ .kind = CMP_LT0, .val = s1 };

   if (op == nir_op_ilt && !s1.def->divergent && safe_invariant(s1, outer, 10))
      return (struct parsed_cmp){ .kind = CMP_LT_LIM, .val = s0, .limit = s1 };
   if (op == nir_op_ige && !s1.def->divergent && safe_invariant(s1, outer, 10))
      return (struct parsed_cmp){ .kind = CMP_GE_LIM, .val = s0, .limit = s1 };

   return (struct parsed_cmp){ .kind = CMP_NONE };
}

static bool
feeds_if_cond(nir_def *def, unsigned depth)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return true;
      if (depth == 0)
         continue;
      nir_instr *parent = nir_src_use_instr(src);
      if (parent->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->def.bit_size != 1)
         continue;
      switch (alu->op) {
      case nir_op_inot:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_bcsel:
         if (feeds_if_cond(&alu->def, depth - 1))
            return true;
         break;
      default:
         break;
      }
   }
   return false;
}

static bool
match_bcsel_range(nir_scalar s0, nir_scalar s1, nir_scalar s2, nir_loop *outer,
                  nir_scalar *val_out, nir_scalar *limit_out,
                  bool *replacement_out)
{
   s0 = nir_scalar_chase_movs(s0);
   s1 = nir_scalar_chase_movs(s1);
   s2 = nir_scalar_chase_movs(s2);
   bool s1_true = nir_scalar_is_const(s1) && nir_scalar_as_bool(s1);
   bool s1_false = nir_scalar_is_const(s1) && !nir_scalar_as_bool(s1);
   bool s2_true = nir_scalar_is_const(s2) && nir_scalar_as_bool(s2);
   bool s2_false = nir_scalar_is_const(s2) && !nir_scalar_as_bool(s2);

   struct parsed_cmp c0 = parse_cmp(s0, outer);
   if (s1_true) {
      struct parsed_cmp c2 = parse_cmp(s2, outer);
      if (c0.kind == CMP_LT0 && c2.kind == CMP_GE_LIM && nir_scalar_equal(c0.val, c2.val)) {
         *val_out = c0.val; *limit_out = c2.limit; *replacement_out = false; return true;
      } else if (c2.kind == CMP_LT0 && c0.kind == CMP_GE_LIM && nir_scalar_equal(c0.val, c2.val)) {
         *val_out = c2.val; *limit_out = c0.limit; *replacement_out = false; return true;
      }
   } else if (s2_true) {
      struct parsed_cmp c1 = parse_cmp(s1, outer);
      if (c0.kind == CMP_GE0 && c1.kind == CMP_GE_LIM && nir_scalar_equal(c0.val, c1.val)) {
         *val_out = c0.val; *limit_out = c1.limit; *replacement_out = false; return true;
      } else if (c0.kind == CMP_LT_LIM && c1.kind == CMP_LT0 && nir_scalar_equal(c0.val, c1.val)) {
         *val_out = c1.val; *limit_out = c0.limit; *replacement_out = false; return true;
      }
   } else if (s2_false) {
      struct parsed_cmp c1 = parse_cmp(s1, outer);
      if (c0.kind == CMP_GE0 && c1.kind == CMP_LT_LIM && nir_scalar_equal(c0.val, c1.val)) {
         *val_out = c0.val; *limit_out = c1.limit; *replacement_out = true; return true;
      } else if (c1.kind == CMP_GE0 && c0.kind == CMP_LT_LIM && nir_scalar_equal(c0.val, c1.val)) {
         *val_out = c1.val; *limit_out = c0.limit; *replacement_out = true; return true;
      }
   } else if (s1_false) {
      struct parsed_cmp c2 = parse_cmp(s2, outer);
      if (c0.kind == CMP_LT0 && c2.kind == CMP_LT_LIM && nir_scalar_equal(c0.val, c2.val)) {
         *val_out = c0.val; *limit_out = c2.limit; *replacement_out = true; return true;
      } else if (c0.kind == CMP_GE_LIM && c2.kind == CMP_GE0 && nir_scalar_equal(c0.val, c2.val)) {
         *val_out = c2.val; *limit_out = c0.limit; *replacement_out = true; return true;
      }
   }
   return false;
}

static bool
in_top_exit_header(nir_block *block, const struct simple_loop *loops,
                   unsigned nloops)
{
   for (unsigned i = 0; i < nloops; ++i) {
      if (!loops[i].bottom_exit &&
          block == nir_loop_first_block(loops[i].loop))
         return true;
   }
   return false;
}

static bool
match_range_check_alu(nir_alu_instr *alu, const struct simple_loop *loops,
                      unsigned nloops, nir_loop *outer,
                      struct bounds_check *out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1 || !alu->def.divergent)
      return false;
   if (!feeds_if_cond(&alu->def, 3))
      return false;

   nir_scalar val = {0};
   nir_scalar limit = {0};
   bool found = false;
   bool replacement = false;
   nir_scalar self = nir_get_scalar(&alu->def, 0);

   if (alu->op == nir_op_ult || alu->op == nir_op_uge) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(self, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(self, 1));
      if (s0.def->bit_size == 32 && s1.def->bit_size == 32 &&
          !s1.def->divergent && safe_invariant(s1, outer, 10)) {
         val = s0;
         limit = s1;
         replacement = (alu->op == nir_op_ult);
         found = true;
      }
   } else if (alu->op == nir_op_ior || alu->op == nir_op_iand) {
      struct parsed_cmp c0 = parse_cmp(nir_scalar_chase_alu_src(self, 0), outer);
      struct parsed_cmp c1 = parse_cmp(nir_scalar_chase_alu_src(self, 1), outer);
      if (alu->op == nir_op_ior) {
         if (c0.kind == CMP_LT0 && c1.kind == CMP_GE_LIM && nir_scalar_equal(c0.val, c1.val)) {
            val = c0.val; limit = c1.limit; replacement = false; found = true;
         } else if (c1.kind == CMP_LT0 && c0.kind == CMP_GE_LIM && nir_scalar_equal(c0.val, c1.val)) {
            val = c1.val; limit = c0.limit; replacement = false; found = true;
         }
      } else {
         if (c0.kind == CMP_GE0 && c1.kind == CMP_LT_LIM && nir_scalar_equal(c0.val, c1.val)) {
            val = c0.val; limit = c1.limit; replacement = true; found = true;
         } else if (c1.kind == CMP_GE0 && c0.kind == CMP_LT_LIM && nir_scalar_equal(c0.val, c1.val)) {
            val = c1.val; limit = c0.limit; replacement = true; found = true;
         }
      }
   } else if (alu->op == nir_op_bcsel) {
      found = match_bcsel_range(nir_scalar_chase_alu_src(self, 0),
                                nir_scalar_chase_alu_src(self, 1),
                                nir_scalar_chase_alu_src(self, 2),
                                outer, &val, &limit, &replacement);
   }

   if (!found)
      return false;

   int lidx = analyze_affine(val, loops, nloops, outer, 12);
   if (lidx < 0)
      return false;

   if (!node_inside_cf(&alu->instr.block->cf_node, &loops[lidx].loop->cf_node) ||
       in_top_exit_header(alu->instr.block, loops, nloops))
      return false;

   *out = (struct bounds_check){
      .def = &alu->def,
      .val = val,
      .limit = limit,
      .loop_idx = (unsigned)lidx,
      .replacement = replacement,
   };
   return true;
}

static bool
match_range_check_phi(nir_phi_instr *phi, const struct simple_loop *loops,
                      unsigned nloops, nir_loop *outer,
                      struct bounds_check *out)
{
   if (phi->def.num_components != 1 || phi->def.bit_size != 1 || !phi->def.divergent)
      return false;
   if (exec_list_length(&phi->srcs) != 2)
      return false;
   if (!feeds_if_cond(&phi->def, 3))
      return false;

   nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
   if (!prev || prev->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(prev);
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_def *then_val = NULL, *else_val = NULL;
   nir_foreach_phi_src(psrc, phi) {
      if (psrc->pred == then_blk)
         then_val = psrc->src.ssa;
      else if (psrc->pred == else_blk)
         else_val = psrc->src.ssa;
   }
   if (!then_val || !else_val)
      return false;

   nir_scalar val = {0};
   nir_scalar limit = {0};
   bool replacement = false;
   if (!match_bcsel_range(nir_scalar_resolved(nif->condition.ssa, 0),
                          nir_scalar_resolved(then_val, 0),
                          nir_scalar_resolved(else_val, 0),
                          outer, &val, &limit, &replacement))
      return false;

   int lidx = analyze_affine(val, loops, nloops, outer, 12);
   if (lidx < 0)
      return false;

   if (!node_inside_cf(&phi->instr.block->cf_node, &loops[lidx].loop->cf_node) ||
       in_top_exit_header(phi->instr.block, loops, nloops))
      return false;

   *out = (struct bounds_check){
      .def = &phi->def,
      .val = val,
      .limit = limit,
      .loop_idx = (unsigned)lidx,
      .replacement = replacement,
   };
   return true;
}

static void
mark_loops_dont_unroll(nir_cf_node *node, bool mark_partially_unrolled)
{
   switch (node->type) {
   case nir_cf_node_loop: {
      nir_loop *l = nir_cf_node_as_loop(node);
      l->control = nir_loop_control_dont_unroll;
      if (mark_partially_unrolled)
         l->partially_unrolled = true;
      foreach_list_typed(nir_cf_node, child, node, &l->body)
         mark_loops_dont_unroll(child, mark_partially_unrolled);
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         mark_loops_dont_unroll(child, mark_partially_unrolled);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         mark_loops_dont_unroll(child, mark_partially_unrolled);
      break;
   }
   default:
      break;
   }
}

static nir_if *
try_unswitch_loop(nir_function_impl *impl, nir_loop *outer_loop)
{
   struct simple_loop loops[MAX_NEST];
   unsigned nloops = 0;

   if (!match_simple_loop(outer_loop, outer_loop, &loops[0], false))
      return NULL;
   nloops = 1;

   unsigned inner_count = 0;
   nir_loop *inner_loop = NULL;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_loop) {
         inner_count++;
         inner_loop = nir_cf_node_as_loop(next);
      }
   }
   if (inner_count == 1 && inner_loop &&
       match_simple_loop(inner_loop, outer_loop, &loops[1], false)) {
      nloops = 2;
   }

   if (!loop_tree_safe(outer_loop, MAX_LOOP_INSTRS))
      return NULL;

   nir_block *orig_after =
      nir_cf_node_as_block(nir_cf_node_next(&outer_loop->cf_node));
   if (nir_block_is_unreachable(orig_after) ||
       (!exec_list_is_empty(&orig_after->instr_list) &&
        nir_block_first_instr(orig_after)->type == nir_instr_type_phi))
      return NULL;

   struct bounds_check checks[MAX_CHECKS];
   unsigned nchecks = 0;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      if (nir_block_is_unreachable(block))
         continue;
      nir_foreach_instr(instr, block) {
         struct bounds_check bc;
         bool matched = false;
         if (instr->type == nir_instr_type_alu) {
            matched = match_range_check_alu(nir_instr_as_alu(instr), loops,
                                            nloops, outer_loop, &bc);
         } else if (instr->type == nir_instr_type_phi) {
            matched = match_range_check_phi(nir_instr_as_phi(instr), loops,
                                            nloops, outer_loop, &bc);
         }
         if (matched && nchecks < MAX_CHECKS)
            checks[nchecks++] = bc;
      }
   }

   if (nchecks == 0)
      return NULL;

   struct util_dynarray live_outs = UTIL_DYNARRAY_INIT;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !has_outside_use(def, outer_loop))
            continue;
         if (nir_block_is_unreachable(block) ||
             !nir_block_dominates(block, orig_after)) {
            util_dynarray_fini(&live_outs);
            return NULL;
         }
         util_dynarray_append(&live_outs, def);
      }
   }

   nir_builder b = nir_builder_at(nir_before_cf_node(&outer_loop->cf_node));
   struct hash_table *inv_remap = _mesa_pointer_hash_table_create(NULL);
   nir_def *all_in_bounds = nir_imm_true(&b);

   for (unsigned i = 0; i < nchecks; ++i) {
      bool dup = false;
      for (unsigned j = 0; j < i; ++j) {
         if (checks[j].loop_idx == checks[i].loop_idx &&
             nir_scalar_equal(checks[j].val, checks[i].val) &&
             nir_scalar_equal(checks[j].limit, checks[i].limit)) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      nir_def *bound =
         rematerialize_scalar(&b, loops[checks[i].loop_idx].bound, outer_loop, inv_remap);
      nir_def *limit =
         rematerialize_scalar(&b, checks[i].limit, outer_loop, inv_remap);
      nir_def *base = NULL, *step = NULL;
      emit_affine(&b, checks[i].val, loops, checks[i].loop_idx, outer_loop,
                  inv_remap, &base, &step);

      nir_def *last = nir_iadd_imm(&b, bound, -1);
      nir_def *span = nir_imul(&b, last, step);
      nir_def *span_hi = nir_imul_high(&b, last, step);
      nir_def *span_sign = nir_ishr_imm(&b, span, 31);
      nir_def *no_mul_ov = nir_ieq(&b, span_hi, span_sign);
      nir_def *valid = nir_iand(
         &b,
         nir_iand(&b, nir_igt_imm(&b, bound, 0), nir_igt_imm(&b, limit, 0)),
         nir_iand(&b, no_mul_ov, nir_ine_imm(&b, span, (int32_t)0x80000000)));
      nir_def *step_ge0 = nir_ige_imm(&b, step, 0);
      nir_def *lo_req = nir_bcsel(&b, step_ge0, nir_imm_int(&b, 0), nir_ineg(&b, span));
      nir_def *hi_exc = nir_bcsel(&b, step_ge0, nir_isub(&b, limit, span), limit);
      nir_def *has_range = nir_iand(&b, valid, nir_ilt(&b, lo_req, hi_exc));
      nir_def *width = nir_bcsel(&b, has_range, nir_isub(&b, hi_exc, lo_req),
                                 nir_imm_int(&b, 0));
      nir_def *ok = nir_ult(&b, nir_isub(&b, base, lo_req), width);
      all_in_bounds = nir_iand(&b, all_in_bounds, ok);
   }
   _mesa_hash_table_destroy(inv_remap, NULL);

   nir_if *unswitch = nir_push_if(&b, all_in_bounds);
   nir_pop_if(&b, unswitch);

   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_before_cf_node(&outer_loop->cf_node),
                  nir_after_cf_node(&outer_loop->cf_node));

   struct hash_table *clone_remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&extracted, &unswitch->cf_node,
                                  nir_before_block(nir_if_first_then_block(unswitch)),
                                  clone_remap);
   nir_cf_reinsert(&extracted, nir_before_block(nir_if_first_else_block(unswitch)));

   mark_loops_dont_unroll(&outer_loop->cf_node, false);

   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&unswitch->cf_node));
   nir_block *then_end = nir_if_last_then_block(unswitch);
   nir_block *else_end = nir_if_last_else_block(unswitch);

   /* Build live-out phis BEFORE folding checks so that if a folded check is
    * itself live-out, nir_def_replace() below cleanly rewrites the phi's
    * then_end source to the replacement constant instead of a deleted def. */
   util_dynarray_foreach(&live_outs, nir_def *, orig_ptr) {
      nir_def *orig_def = *orig_ptr;
      struct hash_entry *he = _mesa_hash_table_search(clone_remap, orig_def);
      assert(he);
      nir_def *fast_def = he->data;

      nir_phi_instr *phi = nir_phi_instr_create(impl->function->shader);
      nir_def_init(&phi->instr, &phi->def, orig_def->num_components, orig_def->bit_size);
      nir_phi_instr_add_src(phi, then_end, fast_def);
      nir_phi_instr_add_src(phi, else_end, orig_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);

      nir_foreach_use_including_if_safe(src, orig_def) {
         if (nir_src_is_if(src)) {
            if (node_inside_cf(&nir_src_use_if(src)->cf_node, &unswitch->cf_node))
               continue;
         } else {
            nir_instr *parent = nir_src_use_instr(src);
            if (parent == &phi->instr ||
                node_inside_cf(&parent->block->cf_node, &unswitch->cf_node))
               continue;
         }
         nir_src_rewrite(src, &phi->def);
      }
   }

   /* Place replacement constants at the entry of the then branch so they
    * dominate both in-loop uses and any live-out merge phis. */
   nir_builder fb = nir_builder_at(nir_before_block(nir_if_first_then_block(unswitch)));
   for (unsigned i = 0; i < nchecks; ++i) {
      struct hash_entry *he = _mesa_hash_table_search(clone_remap, checks[i].def);
      assert(he);
      nir_def *fast_def = he->data;
      nir_def_replace(fast_def, nir_imm_bool(&fb, checks[i].replacement));
   }

   util_dynarray_fini(&live_outs);
   _mesa_hash_table_destroy(clone_remap, NULL);
   return unswitch;
}

struct clamp_term {
   nir_scalar base[2]; /* up to 2 invariant additive terms, canonical order */
   unsigned nbases;
   int loop_idx;    /* -1 if not IV-affine */
   int32_t step;    /* constant IV coefficient (0 when loop_idx < 0) */
   int32_t min_off; /* minimum signed offset (includes loop init * step) */
   int32_t max_off; /* maximum signed offset (includes loop init * step) */
   bool bounded_varying; /* true if offset interval has a loop-varying term */
};

struct clamp_match {
   nir_def *def;
   nir_scalar val;
   nir_scalar hi;
   struct clamp_term term;
};

struct clamp_group {
   nir_scalar base[2];
   unsigned nbases;
   nir_scalar hi;
   int loop_idx;
   int32_t step;
   int32_t min_off;
   int32_t max_off;
};

static void
canonicalize_clamp_bases(struct clamp_term *t)
{
   if (t->nbases == 2 &&
       ((uintptr_t)t->base[0].def > (uintptr_t)t->base[1].def ||
        (t->base[0].def == t->base[1].def && t->base[0].comp > t->base[1].comp))) {
      nir_scalar tmp = t->base[0];
      t->base[0] = t->base[1];
      t->base[1] = tmp;
   }
}

/* Parse a 32-bit scalar as `base[0] + base[1] + off + step * (iv - init)`
 * where `base[...]` are up to 2 loop-invariant scalars, `step` is a small
 * constant, and `off` lies in the exact signed interval `[min_off, max_off]`
 * (either a constant or a bounded loop-varying expression such as
 * `(flags & 3) - 1`). Used to coalesce groups of clamped stencil coordinates
 * across unrolled or dynamic-radius taps regardless of reassociation. */
static bool
parse_clamp_term(nir_scalar s, const struct simple_loop *loops, unsigned nloops,
                 nir_loop *outer, unsigned depth, struct clamp_term *out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || depth == 0)
      return false;

   if (nir_scalar_is_const(s)) {
      int64_t v = nir_scalar_as_int(s);
      if (v < INT32_MIN || v > INT32_MAX)
         return false;
      *out = (struct clamp_term){
         .nbases = 0,
         .loop_idx = -1,
         .step = 0,
         .min_off = (int32_t)v,
         .max_off = (int32_t)v,
         .bounded_varying = false,
      };
      return true;
   }

   for (unsigned i = 0; i < nloops; ++i) {
      if (s.def == &loops[i].iv->def && s.comp == 0) {
         *out = (struct clamp_term){
            .nbases = 0,
            .loop_idx = (int)i,
            .step = 1,
            .min_off = loops[i].init,
            .max_off = loops[i].init,
            .bounded_varying = false,
         };
         return true;
      }
   }

   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd || op == nir_op_isub) {
         struct clamp_term t0, t1;
         if (parse_clamp_term(nir_scalar_chase_alu_src(s, 0), loops, nloops,
                              outer, depth - 1, &t0) &&
             parse_clamp_term(nir_scalar_chase_alu_src(s, 1), loops, nloops,
                              outer, depth - 1, &t1)) {
            if (op == nir_op_isub) {
               if (t1.nbases > 0)
                  goto fallback_inv;
               if (t1.step == INT32_MIN || t1.min_off == INT32_MIN ||
                   t1.max_off == INT32_MIN)
                  goto fallback_inv;
               t1.step = -t1.step;
               int32_t orig_min = t1.min_off;
               t1.min_off = -t1.max_off;
               t1.max_off = -orig_min;
            }
            if (t0.nbases + t1.nbases > 2)
               goto fallback_inv;
            if (t0.loop_idx >= 0 && t1.loop_idx >= 0 && t0.loop_idx != t1.loop_idx)
               goto fallback_inv;
            int64_t step = (int64_t)t0.step + (int64_t)t1.step;
            int64_t min_off = (int64_t)t0.min_off + (int64_t)t1.min_off;
            int64_t max_off = (int64_t)t0.max_off + (int64_t)t1.max_off;
            if (step < -64 || step > 64 || min_off < -4096 || max_off > 4096 ||
                max_off - min_off > 1024)
               goto fallback_inv;
            *out = (struct clamp_term){
               .nbases = 0,
               .loop_idx = t0.loop_idx >= 0 ? t0.loop_idx : t1.loop_idx,
               .step = (int32_t)step,
               .min_off = (int32_t)min_off,
               .max_off = (int32_t)max_off,
               .bounded_varying = t0.bounded_varying || t1.bounded_varying,
            };
            for (unsigned b = 0; b < t0.nbases; ++b)
               out->base[out->nbases++] = t0.base[b];
            for (unsigned b = 0; b < t1.nbases; ++b)
               out->base[out->nbases++] = t1.base[b];
            canonicalize_clamp_bases(out);
            if (out->step == 0)
               out->loop_idx = -1;
            return true;
         }
      } else if (op == nir_op_ineg) {
         struct clamp_term t0;
         if (parse_clamp_term(nir_scalar_chase_alu_src(s, 0), loops, nloops,
                              outer, depth - 1, &t0) &&
             t0.nbases == 0 && t0.step != INT32_MIN &&
             t0.min_off != INT32_MIN && t0.max_off != INT32_MIN) {
            *out = (struct clamp_term){
               .nbases = 0,
               .loop_idx = t0.loop_idx,
               .step = -t0.step,
               .min_off = -t0.max_off,
               .max_off = -t0.min_off,
               .bounded_varying = t0.bounded_varying,
            };
            return true;
         }
      } else if (op == nir_op_imul) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         nir_scalar var = {NULL, 0};
         int64_t k = 0;
         if (nir_scalar_is_const(a)) {
            k = nir_scalar_as_int(a);
            var = b;
         } else if (nir_scalar_is_const(b)) {
            k = nir_scalar_as_int(b);
            var = a;
         }
         struct clamp_term t0;
         if (var.def && k >= -64 && k <= 64 &&
             parse_clamp_term(var, loops, nloops, outer, depth - 1, &t0) &&
             t0.nbases == 0) {
            int64_t step = (int64_t)t0.step * k;
            int64_t lo =
               k >= 0 ? (int64_t)t0.min_off * k : (int64_t)t0.max_off * k;
            int64_t hi =
               k >= 0 ? (int64_t)t0.max_off * k : (int64_t)t0.min_off * k;
            if (step >= -64 && step <= 64 && lo >= -4096 && hi <= 4096 &&
                hi - lo <= 1024) {
               *out = (struct clamp_term){
                  .nbases = 0,
                  .loop_idx = step == 0 ? -1 : t0.loop_idx,
                  .step = (int32_t)step,
                  .min_off = (int32_t)lo,
                  .max_off = (int32_t)hi,
                  .bounded_varying = k != 0 && t0.bounded_varying,
               };
               return true;
            }
         }
      } else if (op == nir_op_iand &&
                 !safe_invariant(s, outer, MAX_INV_DEPTH)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         uint64_t mask = UINT64_MAX;
         if (nir_scalar_is_const(a))
            mask = nir_scalar_as_uint(a);
         else if (nir_scalar_is_const(b))
            mask = nir_scalar_as_uint(b);
         if (mask >= 1 && mask <= 1024) {
            *out = (struct clamp_term){
               .nbases = 0,
               .loop_idx = -1,
               .step = 0,
               .min_off = 0,
               .max_off = (int32_t)mask,
               .bounded_varying = true,
            };
            return true;
         }
      } else if (op == nir_op_u2u32 &&
                 !safe_invariant(s, outer, MAX_INV_DEPTH)) {
         nir_scalar src0 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         if (src0.def->bit_size == 8) {
            *out = (struct clamp_term){
               .nbases = 0,
               .loop_idx = -1,
               .step = 0,
               .min_off = 0,
               .max_off = 255,
               .bounded_varying = true,
            };
            return true;
         }
      }
   }

fallback_inv:
   if (safe_invariant(s, outer, MAX_INV_DEPTH)) {
      *out = (struct clamp_term){
         .base = {s, {NULL, 0}},
         .nbases = 1,
         .loop_idx = -1,
         .step = 0,
         .min_off = 0,
         .max_off = 0,
         .bounded_varying = false,
      };
      return true;
   }

   return false;
}

/* Match 32-bit `imin(imax(val, 0), hi)` or `imax(imin(val, hi), 0)` with
 * divergent `val` and uniform loop-invariant `hi`. */
static bool
match_clamp_alu(nir_alu_instr *alu, const struct simple_loop *loops,
                unsigned nloops, nir_loop *outer, struct clamp_match *out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       !alu->def.divergent)
      return false;
   if (alu->op != nir_op_imin && alu->op != nir_op_imax)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(self, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(self, 1));

   nir_scalar val = {NULL, 0};
   nir_scalar hi = {NULL, 0};
   bool found = false;

   if (alu->op == nir_op_imin) {
      /* imin(imax(val, 0), hi) */
      for (unsigned side = 0; side < 2 && !found; ++side) {
         nir_scalar inner = side == 0 ? s0 : s1;
         nir_scalar cand_hi = side == 0 ? s1 : s0;
         if (cand_hi.def->divergent || !safe_invariant(cand_hi, outer, MAX_INV_DEPTH))
            continue;
         if (!nir_scalar_is_alu(inner) || nir_scalar_alu_op(inner) != nir_op_imax)
            continue;
         nir_scalar i0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
         nir_scalar i1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
         if (is_const_scalar(i0, 0) && i1.def->divergent) {
            val = i1;
            hi = cand_hi;
            found = true;
         } else if (is_const_scalar(i1, 0) && i0.def->divergent) {
            val = i0;
            hi = cand_hi;
            found = true;
         }
      }
   } else {
      /* imax(imin(val, hi), 0) */
      for (unsigned side = 0; side < 2 && !found; ++side) {
         nir_scalar inner = side == 0 ? s0 : s1;
         nir_scalar zero = side == 0 ? s1 : s0;
         if (!is_const_scalar(zero, 0))
            continue;
         if (!nir_scalar_is_alu(inner) || nir_scalar_alu_op(inner) != nir_op_imin)
            continue;
         nir_scalar i0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
         nir_scalar i1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
         if (!i0.def->divergent && safe_invariant(i0, outer, MAX_INV_DEPTH) &&
             i1.def->divergent) {
            val = i1;
            hi = i0;
            found = true;
         } else if (!i1.def->divergent && safe_invariant(i1, outer, MAX_INV_DEPTH) &&
                    i0.def->divergent) {
            val = i0;
            hi = i1;
            found = true;
         }
      }
   }

   if (!found)
      return false;

   /* Do not match nested clamps as `val`. */
   if (nir_scalar_is_alu(val) &&
       (nir_scalar_alu_op(val) == nir_op_imin ||
        nir_scalar_alu_op(val) == nir_op_imax))
      return false;

   struct clamp_term term;
   if (!parse_clamp_term(val, loops, nloops, outer, 8, &term))
      return false;

   if (term.loop_idx >= 0) {
      if (!node_inside_cf(&alu->instr.block->cf_node,
                          &loops[term.loop_idx].loop->cf_node) ||
          in_top_exit_header(alu->instr.block, loops, nloops))
         return false;
   }

   *out = (struct clamp_match){
      .def = &alu->def,
      .val = val,
      .hi = hi,
      .term = term,
   };
   return true;
}

static bool
blk_instr_is_before(nir_block *block, nir_instr *a, nir_instr *b);
static bool
can_hoist_pure_before(nir_instr *inst, nir_block *block, nir_instr *limit,
                      unsigned depth);
static void
hoist_pure_before(nir_instr *inst, nir_block *block, nir_instr *limit);
static bool
merge_consecutive_r8_load_agx_in_cf(nir_function_impl *impl,
                                    struct exec_list *cf_list,
                                    bool no_u32_wrap);

static bool
match_preloop_zero_clamp(nir_scalar s, nir_scalar base, nir_scalar hi)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 ||
       s.def->num_components != 1)
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_imin && op != nir_op_imax)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (op == nir_op_imin) {
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar inner = side == 0 ? s0 : s1;
         nir_scalar cand_hi = side == 0 ? s1 : s0;
         if (!nir_scalar_equal(cand_hi, hi) || !nir_scalar_is_alu(inner) ||
             nir_scalar_alu_op(inner) != nir_op_imax)
            continue;
         nir_scalar i0 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
         nir_scalar i1 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
         if ((is_const_scalar(i0, 0) && nir_scalar_equal(i1, base)) ||
             (is_const_scalar(i1, 0) && nir_scalar_equal(i0, base)))
            return true;
      }
   } else {
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar inner = side == 0 ? s0 : s1;
         nir_scalar zero = side == 0 ? s1 : s0;
         if (!is_const_scalar(zero, 0) || !nir_scalar_is_alu(inner) ||
             nir_scalar_alu_op(inner) != nir_op_imin)
            continue;
         nir_scalar i0 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
         nir_scalar i1 =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
         if ((nir_scalar_equal(i0, hi) && nir_scalar_equal(i1, base)) ||
             (nir_scalar_equal(i1, hi) && nir_scalar_equal(i0, base)))
            return true;
      }
   }
   return false;
}

/* On the unswitched fast path, simplify loop-invariant base + varying delta
 * 2D stencil addresses exposed by removing clamps:
 *   - iadd(inv_row, iadd/isub(inv_x, delta)) -> iadd/isub(inv_row + inv_x, delta)
 *   - iadd(imul(iadd/isub(inv_y, delta), inv_stride), inv_x)
 *       -> iadd/isub(inv_y * inv_stride + inv_x, delta * inv_stride)
 * where `inv_y * inv_stride` reuses an existing pre-loop `clamp(inv_y, 0, hi) * inv_stride`
 * when `0 <= inv_y <= hi` is proven by the fast-path guard. */
static void
factor_fast_loop_stencil_addrs(nir_function_impl *impl, nir_if *unswitch,
                               const struct clamp_group *groups,
                               unsigned ngroups)
{
   nir_loop *fast_loop = NULL;
   foreach_list_typed(nir_cf_node, node, node, &unswitch->then_list) {
      if (node->type == nir_cf_node_loop) {
         fast_loop = nir_cf_node_as_loop(node);
         break;
      }
   }
   if (!fast_loop)
      return;

   nir_progress(true, impl, nir_metadata_none);
   nir_metadata_require(impl, nir_metadata_dominance |
                              nir_metadata_divergence);

   nir_block *pre = nir_if_first_then_block(unswitch);
   nir_builder pb = nir_builder_at(nir_after_block(pre));
   struct hash_table *inv_remap = _mesa_pointer_hash_table_create(NULL);

   /* Replace inside-fast-loop uses of pre-loop clamp(base, 0, hi) with base
    * when a fast-path group proves 0 <= base <= hi. */
   nir_foreach_block_in_cf_node(block, &fast_loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            if (sd->bit_size != 32 || sd->num_components != 1 ||
                !def_outside_loop(sd, fast_loop))
               continue;
            nir_scalar sc = nir_get_scalar(sd, alu->src[s].swizzle[0]);
            for (unsigned g = 0; g < ngroups; ++g) {
               const struct clamp_group *cg = &groups[g];
               if (cg->nbases != 1 || cg->loop_idx >= 0 ||
                   cg->min_off > 0 || cg->max_off < 0 ||
                   !def_dominates_preheader(cg->base[0].def, fast_loop) ||
                   !def_dominates_preheader(cg->hi.def, fast_loop))
                  continue;
               if (match_preloop_zero_clamp(sc, cg->base[0], cg->hi)) {
                  nir_def *base_d =
                     rematerialize_scalar(&pb, cg->base[0], fast_loop, inv_remap);
                  nir_src_rewrite(&alu->src[s].src, base_d);
                  break;
               }
            }
         }
      }
   }

   /* Distribute imul/amul(iadd/isub(inv_y, delta), inv_stride) and reassociate
    * iadd(inv_a, iadd/isub(inv_b, delta)) so (inv_y * inv_stride + inv_x)
    * hoists cleanly into the fast preheader. */
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_in_cf_node(block, &fast_loop->cf_node) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;

         if (alu->op == nir_op_imul || alu->op == nir_op_amul) {
            nir_scalar s0 = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
            nir_scalar s1 = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
            for (unsigned side = 0; side < 2; ++side) {
               nir_scalar sum = side == 0 ? s0 : s1;
               nir_scalar stride = side == 0 ? s1 : s0;
               if (stride.def->divergent ||
                   !safe_invariant(stride, fast_loop, MAX_INV_DEPTH))
                  continue;
               if (safe_invariant(sum, fast_loop, MAX_INV_DEPTH) ||
                   !nir_scalar_is_alu(sum))
                  continue;
               nir_op sop = nir_scalar_alu_op(sum);
               if (sop != nir_op_iadd && sop != nir_op_isub)
                  continue;
               nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 0));
               nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 1));
               nir_scalar inv_term, var_term;
               bool sub = false;
               if (safe_invariant(a, fast_loop, MAX_INV_DEPTH) &&
                   !safe_invariant(c, fast_loop, MAX_INV_DEPTH)) {
                  inv_term = a;
                  var_term = c;
                  sub = (sop == nir_op_isub);
               } else if (sop == nir_op_iadd &&
                          safe_invariant(c, fast_loop, MAX_INV_DEPTH) &&
                          !safe_invariant(a, fast_loop, MAX_INV_DEPTH)) {
                  inv_term = c;
                  var_term = a;
               } else {
                  continue;
               }
               nir_def *inv_d =
                  rematerialize_scalar(&pb, inv_term, fast_loop, inv_remap);
               nir_def *str_d =
                  rematerialize_scalar(&pb, stride, fast_loop, inv_remap);
               nir_def *base_mul = nir_imul(&pb, inv_d, str_d);
               b.cursor = nir_before_instr(&alu->instr);
               nir_def *var_d = nir_mov_scalar(&b, var_term);
               nir_def *var_mul = nir_imul(&b, var_d, str_d);
               nir_def *rep =
                  sub ? nir_isub(&b, base_mul, var_mul)
                      : nir_iadd(&b, base_mul, var_mul);
               nir_def_replace(&alu->def, rep);
               break;
            }
         }
      }
   }

   nir_foreach_block_in_cf_node(block, &fast_loop->cf_node) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_iadd || alu->def.num_components != 1 ||
             alu->def.bit_size != 32)
            continue;
         nir_scalar s0 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar s1 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         for (unsigned side = 0; side < 2; ++side) {
            nir_scalar inv = side == 0 ? s0 : s1;
            nir_scalar inner = side == 0 ? s1 : s0;
            if (!safe_invariant(inv, fast_loop, MAX_INV_DEPTH) ||
                safe_invariant(inner, fast_loop, MAX_INV_DEPTH) ||
                !nir_scalar_is_alu(inner))
               continue;
            nir_op iop = nir_scalar_alu_op(inner);
            if (iop != nir_op_iadd && iop != nir_op_isub)
               continue;
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
            nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
            nir_scalar inv2, var;
            bool sub = false;
            if (safe_invariant(a, fast_loop, MAX_INV_DEPTH) &&
                !safe_invariant(c, fast_loop, MAX_INV_DEPTH)) {
               inv2 = a;
               var = c;
               sub = (iop == nir_op_isub);
            } else if (iop == nir_op_iadd &&
                       safe_invariant(c, fast_loop, MAX_INV_DEPTH) &&
                       !safe_invariant(a, fast_loop, MAX_INV_DEPTH)) {
               inv2 = c;
               var = a;
            } else {
               continue;
            }
            /* Also look through pre-loop imul/amul(clamp(base, 0, hi), stride) so
             * pre-loop row*stride + x matches the newly hoisted base_mul + x. */
            nir_def *inv_d = NULL;
            if (nir_scalar_is_alu(inv) &&
                (nir_scalar_alu_op(inv) == nir_op_imul ||
                 nir_scalar_alu_op(inv) == nir_op_amul)) {
               nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inv, 0));
               nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inv, 1));
               for (unsigned ms = 0; ms < 2 && !inv_d; ++ms) {
                  nir_scalar mc = ms == 0 ? m0 : m1;
                  nir_scalar mo = ms == 0 ? m1 : m0;
                  for (unsigned g = 0; g < ngroups; ++g) {
                     const struct clamp_group *cg = &groups[g];
                     if (cg->nbases != 1 || cg->loop_idx >= 0 ||
                         cg->min_off > 0 || cg->max_off < 0 ||
                         !def_dominates_preheader(cg->base[0].def, fast_loop) ||
                         !def_dominates_preheader(cg->hi.def, fast_loop))
                        continue;
                     if (match_preloop_zero_clamp(mc, cg->base[0], cg->hi)) {
                        inv_d = nir_imul(
                           &pb,
                           rematerialize_scalar(&pb, cg->base[0], fast_loop,
                                                inv_remap),
                           rematerialize_scalar(&pb, mo, fast_loop, inv_remap));
                        break;
                     }
                  }
               }
            }
            if (!inv_d)
               inv_d = rematerialize_scalar(&pb, inv, fast_loop, inv_remap);
            nir_def *inv_sum =
               nir_iadd(&pb, inv_d,
                        rematerialize_scalar(&pb, inv2, fast_loop, inv_remap));
            b.cursor = nir_before_instr(&alu->instr);
            nir_def *var_d = nir_mov_scalar(&b, var);
            nir_def *rep =
               sub ? nir_isub(&b, inv_sum, var_d)
                   : nir_iadd(&b, inv_sum, var_d);
            nir_def_replace(&alu->def, rep);
            break;
         }
      }
   }

   _mesa_hash_table_destroy(inv_remap, NULL);
}

struct r8_2d_bound {
   nir_scalar hi_y;
   nir_scalar stride;
   nir_scalar hi_x;
};

static bool
match_clamped_2d_r8_index(nir_scalar idx, const struct clamp_match *clamps,
                          unsigned nclamps, nir_loop *outer,
                          struct r8_2d_bound *out)
{
   idx = nir_scalar_chase_movs(idx);
   if (idx.def->bit_size != 32 || !nir_scalar_is_alu(idx) ||
       nir_scalar_alu_op(idx) != nir_op_iadd)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(idx, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(idx, 1));
   for (unsigned side = 0; side < 2; ++side) {
      nir_scalar mul = side == 0 ? s0 : s1;
      nir_scalar x = side == 0 ? s1 : s0;
      if (!nir_scalar_is_alu(mul))
         continue;
      nir_op mop = nir_scalar_alu_op(mul);
      if (mop != nir_op_imul && mop != nir_op_amul)
         continue;

      const struct clamp_match *cx = NULL;
      for (unsigned i = 0; i < nclamps; ++i) {
         if (x.def == clamps[i].def && x.comp == 0) {
            cx = &clamps[i];
            break;
         }
      }
      if (!cx)
         continue;

      nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul, 0));
      nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mul, 1));
      for (unsigned mside = 0; mside < 2; ++mside) {
         nir_scalar y = mside == 0 ? m0 : m1;
         nir_scalar stride = mside == 0 ? m1 : m0;
         if (stride.def->divergent || !safe_invariant(stride, outer, MAX_INV_DEPTH))
            continue;
         for (unsigned i = 0; i < nclamps; ++i) {
            if (y.def == clamps[i].def && y.comp == 0) {
               *out = (struct r8_2d_bound){
                  .hi_y = clamps[i].hi,
                  .stride = stride,
                  .hi_x = cx->hi,
               };
               return true;
            }
         }
      }
   }
   return false;
}

static nir_if *
try_unswitch_clamp_loop(nir_function_impl *impl, nir_loop *outer_loop)
{
   struct simple_loop loops[MAX_NEST];
   unsigned nloops = 0;

   if (match_simple_loop(outer_loop, outer_loop, &loops[0], true)) {
      nloops = 1;
      unsigned inner_count = 0;
      nir_loop *inner_loop = NULL;
      nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_loop) {
            inner_count++;
            inner_loop = nir_cf_node_as_loop(next);
         }
      }
      if (inner_count == 1 && inner_loop &&
          match_simple_loop(inner_loop, outer_loop, &loops[1], true)) {
         nloops = 2;
      }
   } else {
      if (!nir_loop_has_back_edge(outer_loop) ||
          nir_loop_has_continue_construct(outer_loop) ||
          outer_loop->control == nir_loop_control_dont_unroll)
         return NULL;
      nir_block *pre = nir_loop_predecessor_block(outer_loop);
      if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre))
         return NULL;
      nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump) {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt != nir_jump_break && jt != nir_jump_continue)
                  return NULL;
            }
         }
      }
   }

   if (!loop_tree_safe(outer_loop, MAX_CLAMP_LOOP_INSTRS))
      return NULL;

   nir_block *orig_after =
      nir_cf_node_as_block(nir_cf_node_next(&outer_loop->cf_node));
   if (nir_block_is_unreachable(orig_after) ||
       (!exec_list_is_empty(&orig_after->instr_list) &&
        nir_block_first_instr(orig_after)->type == nir_instr_type_phi))
      return NULL;

   struct clamp_match clamps[MAX_CLAMPS];
   unsigned nclamps = 0;
   unsigned varying_clamps = 0;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      if (nir_block_is_unreachable(block))
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         struct clamp_match cm;
         if (match_clamp_alu(nir_instr_as_alu(instr), loops, nloops,
                             outer_loop, &cm)) {
            if (nclamps >= MAX_CLAMPS)
               return NULL;
            if (cm.term.loop_idx >= 0 || cm.term.bounded_varying)
               ++varying_clamps;
            clamps[nclamps++] = cm;
         }
      }
   }

   /* Require at least 2 clamps including at least 1 loop-varying clamp so
    * single-clamp scalar loops do not duplicate code for marginal gain. */
   if (nclamps < 2 || varying_clamps == 0)
      return NULL;

   /* Unswitching clamped loops duplicates loop code and can cause border
    * subgroup divergence; fire when the loop either contains >= 4 eligible
    * scalar R8_UINT loads (unlocking vector load merging) or >= 4 loop-varying
    * clamps (saving >= 8 clamp ops per iteration and unlocking 2D address
    * factoring). */
   unsigned eligible_r8_loads = 0;
   struct r8_2d_bound r8_bounds[4];
   unsigned nr8_bounds = 0;
   bool r8_all_2d_bounded = true;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic == nir_intrinsic_load_agx ||
              intr->intrinsic == nir_intrinsic_load_constant_agx) &&
             intr->def.num_components == 1 &&
             (intr->def.bit_size == 16 || intr->def.bit_size == 8) &&
             nir_intrinsic_format(intr) == PIPE_FORMAT_R8_UINT &&
             !nir_intrinsic_sign_extend(intr) &&
             !(nir_intrinsic_base(intr) & ~AGX_NIR_MEMORY_INDEX_BYTES) &&
             !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
             (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) &&
             (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)) {
            ++eligible_r8_loads;
            if (r8_all_2d_bounded) {
               struct r8_2d_bound bnd;
               if (match_clamped_2d_r8_index(nir_get_scalar(intr->src[1].ssa, 0),
                                             clamps, nclamps, outer_loop, &bnd)) {
                  bool dup = false;
                  for (unsigned bi = 0; bi < nr8_bounds; ++bi) {
                     if (nir_scalar_equal(r8_bounds[bi].hi_y, bnd.hi_y) &&
                         nir_scalar_equal(r8_bounds[bi].stride, bnd.stride) &&
                         nir_scalar_equal(r8_bounds[bi].hi_x, bnd.hi_x)) {
                        dup = true;
                        break;
                     }
                  }
                  if (!dup) {
                     if (nr8_bounds < ARRAY_SIZE(r8_bounds))
                        r8_bounds[nr8_bounds++] = bnd;
                     else
                        r8_all_2d_bounded = false;
                  }
               } else {
                  r8_all_2d_bounded = false;
               }
            }
         }
      }
   }
   if (eligible_r8_loads < 4 && varying_clamps < 4)
      return NULL;
   const bool r8_no_u32_wrap =
      eligible_r8_loads >= 4 && r8_all_2d_bounded && nr8_bounds > 0;

   /* Coalesce clamps sharing (base, hi, loop_idx, step) into [min_off, max_off]
    * intervals so an unrolled stencil window produces only O(axes) guards. */
   struct clamp_group groups[MAX_CLAMP_GROUPS];
   unsigned ngroups = 0;
   for (unsigned i = 0; i < nclamps; ++i) {
      const struct clamp_term *t = &clamps[i].term;
      unsigned g = 0;
      for (; g < ngroups; ++g) {
         bool same_base = groups[g].nbases == t->nbases;
         for (unsigned bi = 0; bi < t->nbases && same_base; ++bi)
            same_base = nir_scalar_equal(groups[g].base[bi], t->base[bi]);
         if (same_base && nir_scalar_equal(groups[g].hi, clamps[i].hi) &&
             groups[g].loop_idx == t->loop_idx && groups[g].step == t->step)
            break;
      }
      if (g < ngroups) {
         int32_t new_min = MIN2(groups[g].min_off, t->min_off);
         int32_t new_max = MAX2(groups[g].max_off, t->max_off);
         if ((int64_t)new_max - (int64_t)new_min > 1024)
            return NULL;
         groups[g].min_off = new_min;
         groups[g].max_off = new_max;
      } else {
         if (ngroups >= MAX_CLAMP_GROUPS)
            return NULL;
         groups[ngroups++] = (struct clamp_group){
            .base = {t->base[0], t->base[1]},
            .nbases = t->nbases,
            .hi = clamps[i].hi,
            .loop_idx = t->loop_idx,
            .step = t->step,
            .min_off = t->min_off,
            .max_off = t->max_off,
         };
      }
   }

   struct util_dynarray live_outs = UTIL_DYNARRAY_INIT;
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !has_outside_use(def, outer_loop))
            continue;
         if (nir_block_is_unreachable(block) ||
             !nir_block_dominates(block, orig_after)) {
            util_dynarray_fini(&live_outs);
            return NULL;
         }
         util_dynarray_append(&live_outs, def);
      }
   }

   nir_builder b = nir_builder_at(nir_before_cf_node(&outer_loop->cf_node));
   struct hash_table *inv_remap = _mesa_pointer_hash_table_create(NULL);
   nir_def *all_in_bounds = nir_imm_true(&b);

   for (unsigned g = 0; g < ngroups; ++g) {
      const struct clamp_group *cg = &groups[g];
      nir_def *hi = rematerialize_scalar(&b, cg->hi, outer_loop, inv_remap);
      nir_def *base = nir_imm_int(&b, 0);
      if (cg->nbases == 1) {
         base = rematerialize_scalar(&b, cg->base[0], outer_loop, inv_remap);
      } else if (cg->nbases == 2) {
         nir_def *b0 = rematerialize_scalar(&b, cg->base[0], outer_loop, inv_remap);
         nir_def *b1 = rematerialize_scalar(&b, cg->base[1], outer_loop, inv_remap);
         base = nir_iadd(&b, b0, b1);
      }
      nir_def *valid = nir_ige_imm(&b, hi, 0);
      nir_def *abs_span = nir_imm_int(&b, 0);

      if (cg->loop_idx >= 0) {
         const struct simple_loop *sl = &loops[cg->loop_idx];
         nir_def *bound =
            rematerialize_scalar(&b, sl->bound, outer_loop, inv_remap);
         nir_def *loop_ok = sl->bound_inclusive
                               ? nir_ige(&b, bound, nir_imm_int(&b, sl->init))
                               : nir_ilt(&b, nir_imm_int(&b, sl->init), bound);
         int32_t max_safe_bound = INT32_MAX;
         if (sl->init < 0)
            max_safe_bound = INT32_MAX + sl->init;
         if (sl->inc > 1 || sl->bound_inclusive) {
            int32_t inc_lim = INT32_MAX - sl->inc;
            if (inc_lim < max_safe_bound)
               max_safe_bound = inc_lim;
         }
         if (max_safe_bound < INT32_MAX) {
            loop_ok = nir_iand(
               &b, loop_ok,
               nir_ige(&b, nir_imm_int(&b, max_safe_bound), bound));
         }
         nir_def *diff = nir_isub(&b, bound, nir_imm_int(&b, sl->init));
         nir_def *last = sl->bound_inclusive ? diff : nir_iadd_imm(&b, diff, -1);

         uint32_t abs_step =
            (uint32_t)(cg->step < 0 ? -(int64_t)cg->step : (int64_t)cg->step);
         if (abs_step == 1) {
            abs_span = last;
         } else {
            abs_span = nir_imul_imm(&b, last, abs_step);
            nir_def *hi_mul = nir_umul_high(&b, last, nir_imm_int(&b, abs_step));
            nir_def *no_ov =
               nir_iand(&b, nir_ieq_imm(&b, hi_mul, 0), nir_ige_imm(&b, abs_span, 0));
            loop_ok = nir_iand(&b, loop_ok, no_ov);
         }
         valid = nir_iand(&b, valid, nir_iand(&b, loop_ok, nir_ige(&b, hi, abs_span)));
      }

      nir_def *rem = nir_isub(&b, hi, abs_span);
      int32_t offs[2] = {cg->min_off, cg->max_off};
      unsigned noffs = cg->min_off == cg->max_off ? 1 : 2;
      nir_def *group_ok = valid;
      for (unsigned k = 0; k < noffs; ++k) {
         nir_def *bc = offs[k] == 0 ? base : nir_iadd_imm(&b, base, offs[k]);
         nir_def *shifted = cg->step < 0 ? nir_isub(&b, bc, abs_span) : bc;
         group_ok = nir_iand(&b, group_ok, nir_uge(&b, rem, shifted));
      }
      all_in_bounds = nir_iand(&b, all_in_bounds, group_ok);
   }

   /* When all eligible R8_UINT loads in the loop are clamped 2D indices
    * `y * stride + x` with `0 <= y <= hi_y` and `0 <= x <= hi_x`, also guard
    * against 32-bit unsigned index wrap with a purely uniform (preamble-
    * hoistable) check so merged consecutive chunk offsets (+4/+8/+12) are
    * provably no-unsigned-wrap and fold into AGX3 immediate byte offsets. */
   if (r8_no_u32_wrap) {
      for (unsigned bi = 0; bi < nr8_bounds; ++bi) {
         nir_def *hi_y_d =
            rematerialize_scalar(&b, r8_bounds[bi].hi_y, outer_loop, inv_remap);
         nir_def *str_d =
            rematerialize_scalar(&b, r8_bounds[bi].stride, outer_loop, inv_remap);
         nir_def *hi_x_d =
            rematerialize_scalar(&b, r8_bounds[bi].hi_x, outer_loop, inv_remap);
         nir_def *row_hi = nir_umul_high(&b, hi_y_d, str_d);
         nir_def *row_lo = nir_imul(&b, hi_y_d, str_d);
         nir_def *no_wrap = nir_iand(
            &b,
            nir_iand(&b, nir_ige_imm(&b, str_d, 0), nir_ieq_imm(&b, row_hi, 0)),
            nir_uge(&b, nir_isub(&b, nir_imm_int(&b, UINT32_MAX), hi_x_d),
                    row_lo));
         all_in_bounds = nir_iand(&b, all_in_bounds, no_wrap);
      }
   }
   _mesa_hash_table_destroy(inv_remap, NULL);

   nir_if *unswitch = nir_push_if(&b, all_in_bounds);
   nir_pop_if(&b, unswitch);

   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_before_cf_node(&outer_loop->cf_node),
                  nir_after_cf_node(&outer_loop->cf_node));

   struct hash_table *clone_remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&extracted, &unswitch->cf_node,
                                  nir_before_block(nir_if_first_then_block(unswitch)),
                                  clone_remap);
   nir_cf_reinsert(&extracted, nir_before_block(nir_if_first_else_block(unswitch)));

   mark_loops_dont_unroll(&outer_loop->cf_node, true);

   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&unswitch->cf_node));
   nir_block *then_end = nir_if_last_then_block(unswitch);
   nir_block *else_end = nir_if_last_else_block(unswitch);

   util_dynarray_foreach(&live_outs, nir_def *, orig_ptr) {
      nir_def *orig_def = *orig_ptr;
      struct hash_entry *he = _mesa_hash_table_search(clone_remap, orig_def);
      assert(he);
      nir_def *fast_def = he->data;

      nir_phi_instr *phi = nir_phi_instr_create(impl->function->shader);
      nir_def_init(&phi->instr, &phi->def, orig_def->num_components, orig_def->bit_size);
      nir_phi_instr_add_src(phi, then_end, fast_def);
      nir_phi_instr_add_src(phi, else_end, orig_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);

      nir_foreach_use_including_if_safe(src, orig_def) {
         if (nir_src_is_if(src)) {
            if (node_inside_cf(&nir_src_use_if(src)->cf_node, &unswitch->cf_node))
               continue;
         } else {
            nir_instr *parent = nir_src_use_instr(src);
            if (parent == &phi->instr ||
                node_inside_cf(&parent->block->cf_node, &unswitch->cf_node))
               continue;
         }
         nir_src_rewrite(src, &phi->def);
      }
   }

   for (unsigned i = 0; i < nclamps; ++i) {
      struct hash_entry *he = _mesa_hash_table_search(clone_remap, clamps[i].def);
      assert(he);
      nir_def *fast_clamp = he->data;

      nir_def *fast_val = clamps[i].val.def;
      struct hash_entry *vhe = _mesa_hash_table_search(clone_remap, fast_val);
      if (vhe)
         fast_val = vhe->data;

      if (fast_val->num_components != 1) {
         nir_builder fb = nir_builder_at(nir_before_instr(nir_def_instr(fast_clamp)));
         fast_val = nir_channel(&fb, fast_val, clamps[i].val.comp);
      }
      nir_def_replace(fast_clamp, fast_val);
   }

   if (varying_clamps >= 4 && eligible_r8_loads < 4)
      factor_fast_loop_stencil_addrs(impl, unswitch, groups, ngroups);
   if (r8_no_u32_wrap)
      merge_consecutive_r8_load_agx_in_cf(impl, &unswitch->then_list, true);

   util_dynarray_fini(&live_outs);
   _mesa_hash_table_destroy(clone_remap, NULL);
   return unswitch;
}

static bool
process_cf_list(nir_function_impl *impl, struct exec_list *cf_list, bool clamps)
{
   bool progress = false;
   struct exec_node *cur = exec_list_get_head(cf_list);
   while (!exec_node_is_tail_sentinel(cur)) {
      nir_cf_node *node = exec_node_data(nir_cf_node, cur, node);
      struct exec_node *next = cur->next;
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(impl, &nif->then_list, clamps);
         progress |= process_cf_list(impl, &nif->else_list, clamps);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_if *unswitch = clamps ? try_unswitch_clamp_loop(impl, loop)
                                   : try_unswitch_loop(impl, loop);
         if (unswitch) {
            progress = true;
            /* Refresh dominance and divergence before visiting later sibling
             * loops in the same CF list. */
            nir_progress(true, impl, nir_metadata_none);
            nir_metadata_require(impl, nir_metadata_dominance |
                                       nir_metadata_divergence);
            /* nir_cf_extract stitches the block after loop into the block
             * after unswitch; continue from after unswitch so later sibling
             * loops in cf_list are still visited. */
            next = unswitch->cf_node.node.next;
         } else {
            progress |= process_cf_list(impl, &loop->body, clamps);
         }
         break;
      }
      default:
         break;
      }
      cur = next;
   }
   return progress;
}

static bool
cf_list_has_loop(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop(&nif->then_list) ||
             cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
run_unswitch_pass(nir_shader *shader, bool clamps)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }
      nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_divergence);
      if (process_cf_list(impl, &impl->body, clamps)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return progress;
}

bool
agx_nir_opt_unswitch_affine_bounds(nir_shader *shader)
{
   return run_unswitch_pass(shader, false);
}

struct load_lin_key {
   nir_scalar terms[4];
   int8_t signs[4];
   unsigned nterms;
   int32_t offset;
};

static bool
parse_load_lin_key(nir_scalar s, unsigned depth, struct load_lin_key *out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || depth == 0)
      return false;

   if (nir_scalar_is_const(s)) {
      int64_t v = nir_scalar_as_int(s);
      if (v < INT32_MIN || v > INT32_MAX)
         return false;
      *out = (struct load_lin_key){ .nterms = 0, .offset = (int32_t)v };
      return true;
   }

   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd || op == nir_op_isub) {
         struct load_lin_key a, b;
         if (parse_load_lin_key(nir_scalar_chase_alu_src(s, 0), depth - 1, &a) &&
             parse_load_lin_key(nir_scalar_chase_alu_src(s, 1), depth - 1, &b)) {
            if (op == nir_op_isub) {
               if (b.offset == INT32_MIN)
                  goto leaf;
               b.offset = -b.offset;
               for (unsigned i = 0; i < b.nterms; ++i)
                  b.signs[i] = -b.signs[i];
            }
            if (a.nterms + b.nterms <= 4) {
               int64_t off = (int64_t)a.offset + (int64_t)b.offset;
               if (off >= INT32_MIN && off <= INT32_MAX) {
                  *out = a;
                  out->offset = (int32_t)off;
                  for (unsigned i = 0; i < b.nterms; ++i) {
                     out->terms[out->nterms] = b.terms[i];
                     out->signs[out->nterms] = b.signs[i];
                     out->nterms++;
                  }
                  /* Sort terms canonically by (def, comp, sign). */
                  for (unsigned i = 0; i < out->nterms; ++i) {
                     for (unsigned j = i + 1; j < out->nterms; ++j) {
                        bool swap =
                           (uintptr_t)out->terms[i].def > (uintptr_t)out->terms[j].def ||
                           (out->terms[i].def == out->terms[j].def &&
                            (out->terms[i].comp > out->terms[j].comp ||
                             (out->terms[i].comp == out->terms[j].comp &&
                              out->signs[i] > out->signs[j])));
                        if (swap) {
                           nir_scalar ts = out->terms[i];
                           int8_t sg = out->signs[i];
                           out->terms[i] = out->terms[j];
                           out->signs[i] = out->signs[j];
                           out->terms[j] = ts;
                           out->signs[j] = sg;
                        }
                     }
                  }
                  return true;
               }
            }
         }
      }
   }

leaf:
   *out = (struct load_lin_key){
      .terms = {s},
      .signs = {1},
      .nterms = 1,
      .offset = 0,
   };
   return true;
}

static bool
same_load_lin_base(const struct load_lin_key *a, const struct load_lin_key *b)
{
   if (a->nterms != b->nterms)
      return false;
   for (unsigned i = 0; i < a->nterms; ++i) {
      if (!nir_scalar_equal(a->terms[i], b->terms[i]) ||
          a->signs[i] != b->signs[i])
         return false;
   }
   return true;
}

struct agx_r8_load_entry {
   nir_intrinsic_instr *intr;
   struct load_lin_key key;
   unsigned order;
   unsigned epoch;
   bool merged;
};

static bool
instr_breaks_r8_load_merge(nir_instr *instr)
{
   if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_agx ||
       intr->intrinsic == nir_intrinsic_load_constant_agx)
      return false;
   return !nir_intrinsic_can_reorder(intr);
}

static bool
merge_consecutive_r8_load_agx_block(nir_builder *b, nir_block *block,
                                    bool no_u32_wrap)
{
   bool progress = false;
   struct agx_r8_load_entry entries[128];
   unsigned n = 0;
   unsigned ord = 0;
   unsigned epoch = 0;

   nir_foreach_instr(instr, block) {
      ord++;
      if (instr_breaks_r8_load_merge(instr)) {
         epoch++;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_agx &&
          intr->intrinsic != nir_intrinsic_load_constant_agx)
         continue;
      if (intr->def.num_components != 1 ||
          (intr->def.bit_size != 16 && intr->def.bit_size != 8))
         continue;
      if (nir_intrinsic_format(intr) != PIPE_FORMAT_R8_UINT ||
          nir_intrinsic_sign_extend(intr))
         continue;
      unsigned base_flags = nir_intrinsic_base(intr);
      if (base_flags & ~AGX_NIR_MEMORY_INDEX_BYTES)
         continue;
      enum gl_access_qualifier acc = nir_intrinsic_access(intr);
      if ((acc & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
          !(acc & ACCESS_CAN_REORDER) ||
          !(acc & ACCESS_IN_BOUNDS))
         continue;
      if (n >= ARRAY_SIZE(entries))
         break;
      struct load_lin_key key;
      if (!parse_load_lin_key(nir_get_scalar(intr->src[1].ssa, 0), 6, &key))
         continue;
      entries[n++] = (struct agx_r8_load_entry){
         .intr = intr,
         .key = key,
         .order = ord,
         .epoch = epoch,
         .merged = false,
      };
   }

   if (n < 2)
      return false;

   for (unsigned i = 0; i < n; ++i) {
      if (entries[i].merged)
         continue;

      unsigned grp[64];
      unsigned gn = 0;
      for (unsigned j = i; j < n && gn < ARRAY_SIZE(grp); ++j) {
         if (entries[j].merged)
            continue;
         nir_intrinsic_instr *a = entries[i].intr;
         nir_intrinsic_instr *c = entries[j].intr;
         if (entries[i].epoch == entries[j].epoch &&
             a->intrinsic == c->intrinsic &&
             a->def.bit_size == c->def.bit_size &&
             nir_intrinsic_base(a) == nir_intrinsic_base(c) &&
             nir_srcs_equal(a->src[0], c->src[0]) &&
             same_load_lin_base(&entries[i].key, &entries[j].key))
            grp[gn++] = j;
      }
      if (gn < 2)
         continue;

      /* Sort group indices by (offset, order) ascending so duplicates
       * stay in program order and never break SSA dominance. */
      for (unsigned p = 0; p < gn; ++p) {
         for (unsigned q = p + 1; q < gn; ++q) {
            int32_t off_p = entries[grp[p]].key.offset;
            int32_t off_q = entries[grp[q]].key.offset;
            if (off_p > off_q ||
                (off_p == off_q &&
                 entries[grp[p]].order > entries[grp[q]].order)) {
               unsigned tmp = grp[p];
               grp[p] = grp[q];
               grp[q] = tmp;
            }
         }
      }

      /* Deduplicate identical offsets and chunk contiguous runs into 4/3/2.
       * Anchor subsequent chunks in the same group relative to the first
       * chunk's start offset when it dominates them, so downstream
       * agx_nir_fold_agx_byte_offsets can fold +4/+8/+12 into immediate
       * byte offsets and drop separate loop-invariant offset registers. */
      nir_def *group_base_off = NULL;
      int32_t group_base_const = 0;
      unsigned group_base_order = UINT_MAX;
      unsigned p = 0;
      while (p < gn) {
         unsigned run[4];
         unsigned rn = 0;
         int32_t expected_off = entries[grp[p]].key.offset;
         unsigned q = p;
         while (q < gn && rn < 4) {
            int32_t off = entries[grp[q]].key.offset;
            if (off == expected_off) {
               run[rn++] = grp[q];
               q++;
               while (q < gn && entries[grp[q]].key.offset == off)
                  q++;
               if (off == INT32_MAX)
                  break;
               expected_off = off + 1;
            } else {
               break;
            }
         }
         if (rn < 2) {
            p = q > p ? q : p + 1;
            continue;
         }

         /* Find earliest instruction in program order across all entries
          * in [p, q) (including duplicate offsets) to anchor the merged
          * load so every rewritten use is dominated. */
         unsigned earliest_idx = grp[p];
         for (unsigned u = p + 1; u < q; ++u) {
            if (entries[grp[u]].order < entries[earliest_idx].order)
               earliest_idx = grp[u];
         }

         nir_intrinsic_instr *anchor = entries[earliest_idx].intr;
         int32_t chunk_off = entries[run[0]].key.offset;
         b->cursor = nir_before_instr(&anchor->instr);
         nir_def *start_off;
         if (group_base_off && group_base_order <= entries[earliest_idx].order) {
            int32_t rel =
               (int32_t)((uint32_t)chunk_off - (uint32_t)group_base_const);
            start_off = rel == 0 ? group_base_off
                                 : nir_iadd_imm(b, group_base_off, rel);
            if (no_u32_wrap && rel > 0 && rel <= 1024 &&
                nir_def_instr(start_off)->type == nir_instr_type_alu)
               nir_def_as_alu(start_off)->no_unsigned_wrap = true;
         } else {
            int32_t delta =
               (int32_t)((uint32_t)chunk_off -
                         (uint32_t)entries[earliest_idx].key.offset);
            nir_def *run0_off = entries[run[0]].intr->src[1].ssa;
            if (delta == 0) {
               start_off = anchor->src[1].ssa;
            } else if (can_hoist_pure_before(nir_def_instr(run0_off), block,
                                             &anchor->instr, 6)) {
               hoist_pure_before(nir_def_instr(run0_off), block,
                                 &anchor->instr);
               b->cursor = nir_before_instr(&anchor->instr);
               start_off = run0_off;
            } else {
               start_off = nir_iadd_imm(b, anchor->src[1].ssa, delta);
            }
            if (!group_base_off) {
               group_base_off = start_off;
               group_base_const = chunk_off;
               group_base_order = entries[earliest_idx].order;
            }
         }

         enum gl_access_qualifier merged_acc = nir_intrinsic_access(anchor);
         for (unsigned u = p; u < q; ++u)
            merged_acc &= nir_intrinsic_access(entries[grp[u]].intr);

         nir_def *vec =
            anchor->intrinsic == nir_intrinsic_load_constant_agx
               ? nir_load_constant_agx(b, rn, anchor->def.bit_size,
                                       anchor->src[0].ssa, start_off,
                                       .access = merged_acc,
                                       .base = nir_intrinsic_base(anchor),
                                       .format = PIPE_FORMAT_R8_UINT,
                                       .sign_extend = false)
               : nir_load_agx(b, rn, anchor->def.bit_size,
                              anchor->src[0].ssa, start_off,
                              .access = merged_acc,
                              .base = nir_intrinsic_base(anchor),
                              .format = PIPE_FORMAT_R8_UINT,
                              .sign_extend = false);

         for (unsigned r = 0; r < rn; ++r) {
            int32_t lane_off = entries[run[r]].key.offset;
            nir_def *ch = nir_channel(b, vec, r);
            /* Rewrite every entry in this group matching lane_off. */
            for (unsigned u = p; u < q; ++u) {
               if (!entries[grp[u]].merged &&
                   entries[grp[u]].key.offset == lane_off) {
                  nir_def_replace(&entries[grp[u]].intr->def, ch);
                  entries[grp[u]].merged = true;
               }
            }
         }
         progress = true;
         p = q;
      }
   }

   return progress;
}

static bool
merge_consecutive_r8_load_agx_in_cf(nir_function_impl *impl,
                                    struct exec_list *cf_list,
                                    bool no_u32_wrap)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block:
         progress |= merge_consecutive_r8_load_agx_block(
            &b, nir_cf_node_as_block(node), no_u32_wrap);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= merge_consecutive_r8_load_agx_in_cf(
            impl, &nif->then_list, no_u32_wrap);
         progress |= merge_consecutive_r8_load_agx_in_cf(
            impl, &nif->else_list, no_u32_wrap);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= merge_consecutive_r8_load_agx_in_cf(
            impl, &loop->body, no_u32_wrap);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/* Merge consecutive scalar R8_UINT load_agx / load_constant_agx reads within
 * a basic block into vec4/vec3/vec2 loads. Run after clamp unswitching exposes
 * contiguous byte stencils like `left[row + x + dx]`. */
static bool
merge_consecutive_r8_load_agx(nir_shader *shader)
{
   bool any = false;
   nir_foreach_function_impl(impl, shader) {
      bool impl_progress =
         merge_consecutive_r8_load_agx_in_cf(impl, &impl->body, false);
      any |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return any;
}

bool
agx_nir_opt_unswitch_affine_clamps(nir_shader *shader)
{
   bool progress = run_unswitch_pass(shader, true);
   if (progress)
      merge_consecutive_r8_load_agx(shader);
   return progress;
}

/* Straight-line block affine-clamp unswitching.
 *
 * When a small stencil or separable blur loop was fully unrolled before AGX
 * NIR optimization, a single non-loop block can contain N >= 6 clamped taps
 * of the form imin(imax(base + c_i, 0), hi) (or imax(imin(base + c_i, hi), 0))
 * sharing (base, hi) over a compact offset span [c_min, c_max] containing 0.
 *
 * Unswitching the enclosing CF tail on the exact overflow-free interior guard
 *
 *    base >= -c_min && hi >= c_max && hi - c_max >= base
 *
 * drops all N clamps on the interior fast path (>99% of invocations) while
 * leaving border invocations on the exact original clamped path. When every
 * clamp in the group feeds a unit-stride global load off a uniform 64-bit
 * base pointer:
 *
 *    buf + u2u64((row + clamp_i) << shift)
 *
 * adding the exact no-32-bit-wrap guard
 *
 *    (row + (base + c_min)) <= ((1 << (32 - shift)) - 1) - (c_max - c_min)
 *
 * folds each fast-path address to (buf + ((c_i - c_min) << shift)) +
 * u2u64((row + (base + c_min)) << shift), hoisting the constant tap base
 * pointers into the preamble and sharing a single masked element index.
 */

struct blk_clamp_entry {
   nir_alu_instr *outer_alu;
   nir_def *def;
   nir_scalar base;
   nir_scalar hi;
   int32_t offset;
   nir_def *val_def;
   bool is_outer_imax;
   nir_scalar raw_a0;
   nir_scalar raw_a1;
};

static void
decompose_blk_affine(nir_scalar s, nir_scalar *base_out, int32_t *off_out)
{
   *base_out = s;
   *off_out = 0;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd) {
      nir_scalar x0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar x1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_const(x0) && !nir_scalar_is_const(x1)) {
         int64_t v = nir_scalar_as_int(x0);
         if (v >= -1024 && v <= 1024) {
            *base_out = x1;
            *off_out = (int32_t)v;
         }
      } else if (nir_scalar_is_const(x1) && !nir_scalar_is_const(x0)) {
         int64_t v = nir_scalar_as_int(x1);
         if (v >= -1024 && v <= 1024) {
            *base_out = x0;
            *off_out = (int32_t)v;
         }
      }
   }
}

static bool
match_blk_zero_clamp(nir_alu_instr *alu, struct blk_clamp_entry *out)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   if (alu->op != nir_op_imin && alu->op != nir_op_imax)
      return false;

   nir_op inner_op = alu->op == nir_op_imin ? nir_op_imax : nir_op_imin;
   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));

   nir_scalar inner_s, outer_bound;
   if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == inner_op &&
       s0.def->num_components == 1) {
      inner_s = s0;
      outer_bound = s1;
   } else if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == inner_op &&
              s1.def->num_components == 1) {
      inner_s = s1;
      outer_bound = s0;
   } else {
      return false;
   }

   nir_scalar a0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner_s, 0));
   nir_scalar a1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner_s, 1));

   nir_scalar val_s, hi_s;
   bool is_outer_imax = (alu->op == nir_op_imax);
   if (!is_outer_imax) {
      if (nir_scalar_is_const(a0) && nir_scalar_as_int(a0) == 0)
         val_s = a1;
      else if (nir_scalar_is_const(a1) && nir_scalar_as_int(a1) == 0)
         val_s = a0;
      else
         return false;
      hi_s = outer_bound;
   } else {
      if (!nir_scalar_is_const(outer_bound) ||
          nir_scalar_as_int(outer_bound) != 0)
         return false;
      if (nir_scalar_is_const(a0) || nir_scalar_is_const(a1))
         return false;
      val_s = a0;
      hi_s = a1;
   }

   nir_scalar base;
   int32_t offset;
   decompose_blk_affine(val_s, &base, &offset);
   if (!is_outer_imax && (nir_scalar_is_const(base) || nir_scalar_is_const(hi_s)))
      return false;

   *out = (struct blk_clamp_entry){
      .outer_alu = alu,
      .def = &alu->def,
      .base = base,
      .hi = hi_s,
      .offset = offset,
      .val_def = val_s.def,
      .is_outer_imax = is_outer_imax,
      .raw_a0 = a0,
      .raw_a1 = a1,
   };
   return true;
}

static bool
blk_clamp_matches_pair(const struct blk_clamp_entry *e, nir_scalar base,
                       nir_scalar hi, int32_t *off_out, nir_def **val_def_out)
{
   if (!e->is_outer_imax) {
      if (nir_scalar_equal(e->base, base) && nir_scalar_equal(e->hi, hi)) {
         if (off_out)
            *off_out = e->offset;
         if (val_def_out)
            *val_def_out = e->val_def;
         return true;
      }
      return false;
   }

   /* For imax(imin(raw_a0, raw_a1), 0), either side may be (base + c) while
    * the other is hi (including when hi itself is an iadd such as w - 1). */
   if (nir_scalar_equal(e->raw_a1, hi)) {
      nir_scalar b0;
      int32_t o0;
      decompose_blk_affine(e->raw_a0, &b0, &o0);
      if (nir_scalar_equal(b0, base)) {
         if (off_out)
            *off_out = o0;
         if (val_def_out)
            *val_def_out = e->raw_a0.def;
         return true;
      }
      if (nir_scalar_equal(e->raw_a0, base)) {
         if (off_out)
            *off_out = 0;
         if (val_def_out)
            *val_def_out = e->raw_a0.def;
         return true;
      }
   }
   if (nir_scalar_equal(e->raw_a0, hi)) {
      nir_scalar b1;
      int32_t o1;
      decompose_blk_affine(e->raw_a1, &b1, &o1);
      if (nir_scalar_equal(b1, base)) {
         if (off_out)
            *off_out = o1;
         if (val_def_out)
            *val_def_out = e->raw_a1.def;
         return true;
      }
      if (nir_scalar_equal(e->raw_a1, base)) {
         if (off_out)
            *off_out = 0;
         if (val_def_out)
            *val_def_out = e->raw_a1.def;
         return true;
      }
   }
   return false;
}

static bool
blk_instr_is_before(nir_block *block, nir_instr *a, nir_instr *b)
{
   if (a->block != block)
      return true;
   if (a == b)
      return false;
   nir_foreach_instr(i, block) {
      if (i == a)
         return true;
      if (i == b)
         return false;
   }
   return false;
}

static bool
can_hoist_pure_before(nir_instr *inst, nir_block *block, nir_instr *limit,
                      unsigned depth)
{
   if (inst == limit)
      return false;
   if (inst->block != block)
      return true;
   if (blk_instr_is_before(block, inst, limit))
      return true;
   if (depth == 0)
      return false;
   switch (inst->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(inst);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!can_hoist_pure_before(nir_def_instr(alu->src[i].src.ssa), block,
                                    limit, depth - 1))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(inst);
      if (intr->intrinsic != nir_intrinsic_load_preamble &&
          intr->intrinsic != nir_intrinsic_load_global_constant &&
          intr->intrinsic != nir_intrinsic_load_ubo &&
          intr->intrinsic != nir_intrinsic_load_push_constant &&
          intr->intrinsic != nir_intrinsic_vulkan_resource_index)
         return false;
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++i) {
         if (!can_hoist_pure_before(nir_def_instr(intr->src[i].ssa), block,
                                    limit, depth - 1))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static void
hoist_pure_before(nir_instr *inst, nir_block *block, nir_instr *limit)
{
   if (inst->block != block || blk_instr_is_before(block, inst, limit))
      return;
   if (inst->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(inst);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         hoist_pure_before(nir_def_instr(alu->src[i].src.ssa), block, limit);
   } else if (inst->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(inst);
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++i)
         hoist_pure_before(nir_def_instr(intr->src[i].ssa), block, limit);
   }
   nir_instr_remove(inst);
   nir_instr_insert(nir_before_instr(limit), inst);
}

static bool
blk_tail_instr_forbidden(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic:
      /* Covers barriers, subgroup/quad ops, explicit ddx/ddy intrinsics
       * (flagged NIR_INTRINSIC_QUADGROUP), demote/terminate, and AGX
       * wave/workgroup ops. */
      return agx_nir_lane_dependent(nir_instr_as_intrinsic(instr));
   case nir_instr_type_tex:
      return nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr));
   default:
      return false;
   }
}

static void
collect_cf_tail_blocks(nir_cf_node *node, struct set *blk_set,
                       struct set *if_set, unsigned *instr_cnt,
                       bool *has_forbidden)
{
   if (node->type == nir_cf_node_block) {
      nir_block *b = nir_cf_node_as_block(node);
      _mesa_set_add(blk_set, b);
      nir_foreach_instr(instr, b) {
         (*instr_cnt)++;
         if (blk_tail_instr_forbidden(instr))
            *has_forbidden = true;
      }
   } else if (node->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(node);
      _mesa_set_add(if_set, nif);
      foreach_list_typed(nir_cf_node, c, node, &nif->then_list)
         collect_cf_tail_blocks(c, blk_set, if_set, instr_cnt, has_forbidden);
      foreach_list_typed(nir_cf_node, c, node, &nif->else_list)
         collect_cf_tail_blocks(c, blk_set, if_set, instr_cnt, has_forbidden);
   } else if (node->type == nir_cf_node_loop) {
      *has_forbidden = true;
   }
}

static bool
tail_has_no_live_outs(nir_block *block, nir_instr *split_at)
{
   struct set *blk_set = _mesa_pointer_set_create(NULL);
   struct set *if_set = _mesa_pointer_set_create(NULL);
   unsigned instr_cnt = 0;
   bool has_forbidden = false;

   _mesa_set_add(blk_set, block);
   bool after = false;
   nir_foreach_instr(instr, block) {
      if (instr == split_at)
         after = true;
      if (!after)
         continue;
      instr_cnt++;
      if (blk_tail_instr_forbidden(instr))
         has_forbidden = true;
   }
   for (struct exec_node *n = block->cf_node.node.next;
        !exec_node_is_tail_sentinel(n); n = n->next) {
      nir_cf_node *cn = exec_node_data(nir_cf_node, n, node);
      collect_cf_tail_blocks(cn, blk_set, if_set, &instr_cnt, &has_forbidden);
   }

   bool ok = !has_forbidden && instr_cnt <= 1024;
   if (ok) {
      after = false;
      nir_foreach_instr(instr, block) {
         if (instr == split_at)
            after = true;
         if (!after)
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         nir_foreach_use_including_if(u, def) {
            if (nir_src_is_if(u)) {
               if (!_mesa_set_search(if_set, nir_src_use_if(u)))
                  ok = false;
            } else if (!_mesa_set_search(blk_set,
                                         nir_src_use_instr(u)->block)) {
               ok = false;
            }
         }
      }
      set_foreach(blk_set, entry) {
         nir_block *b = (nir_block *)entry->key;
         if (b == block)
            continue;
         nir_foreach_instr(instr, b) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;
            nir_foreach_use_including_if(u, def) {
               if (nir_src_is_if(u)) {
                  if (!_mesa_set_search(if_set, nir_src_use_if(u)))
                     ok = false;
               } else if (!_mesa_set_search(blk_set,
                                            nir_src_use_instr(u)->block)) {
                  ok = false;
               }
            }
         }
      }
   }

   _mesa_set_destroy(blk_set, NULL);
   _mesa_set_destroy(if_set, NULL);
   return ok;
}

static bool
match_horiz_addr_chain(nir_def *clamp_def, nir_scalar *row_out,
                       nir_def **buf_out, unsigned *shift_out,
                       nir_alu_instr **padd_out)
{
   if (!list_is_singular(&clamp_def->uses))
      return false;
   nir_src *u1 = list_first_entry(&clamp_def->uses, nir_src, use_link);
   if (nir_src_is_if(u1))
      return false;
   nir_instr *add_i = nir_src_use_instr(u1);
   if (add_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *add_alu = nir_instr_as_alu(add_i);
   if (add_alu->op != nir_op_iadd || add_alu->def.bit_size != 32 ||
       add_alu->def.num_components != 1)
      return false;

   nir_scalar r0 = nir_scalar_chase_movs(
      nir_get_scalar(add_alu->src[0].src.ssa, add_alu->src[0].swizzle[0]));
   nir_scalar r1 = nir_scalar_chase_movs(
      nir_get_scalar(add_alu->src[1].src.ssa, add_alu->src[1].swizzle[0]));
   if (r0.def == clamp_def && r1.def == clamp_def)
      return false;
   nir_scalar row = (r0.def == clamp_def) ? r1 : r0;

   if (!list_is_singular(&add_alu->def.uses))
      return false;
   nir_src *u2 = list_first_entry(&add_alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(u2))
      return false;
   nir_instr *next_i = nir_src_use_instr(u2);
   if (next_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *next_alu = nir_instr_as_alu(next_i);

   unsigned shift = 0;
   if (next_alu->op == nir_op_ishl && next_alu->def.bit_size == 32 &&
       next_alu->def.num_components == 1) {
      if (next_alu->src[0].src.ssa != &add_alu->def)
         return false;
      nir_scalar sh = nir_scalar_chase_movs(
         nir_get_scalar(next_alu->src[1].src.ssa, next_alu->src[1].swizzle[0]));
      if (!nir_scalar_is_const(sh) || nir_scalar_as_uint(sh) > 4)
         return false;
      shift = nir_scalar_as_uint(sh);
      if (!list_is_singular(&next_alu->def.uses))
         return false;
      nir_src *u3 = list_first_entry(&next_alu->def.uses, nir_src, use_link);
      if (nir_src_is_if(u3))
         return false;
      next_i = nir_src_use_instr(u3);
      if (next_i->type != nir_instr_type_alu)
         return false;
      next_alu = nir_instr_as_alu(next_i);
   }

   if (next_alu->op != nir_op_u2u64 || next_alu->def.num_components != 1)
      return false;
   if (!list_is_singular(&next_alu->def.uses))
      return false;
   nir_src *u4 = list_first_entry(&next_alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(u4))
      return false;
   nir_instr *padd_i = nir_src_use_instr(u4);
   if (padd_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *padd_alu = nir_instr_as_alu(padd_i);
   if (padd_alu->op != nir_op_iadd || padd_alu->def.bit_size != 64 ||
       padd_alu->def.num_components != 1)
      return false;

   nir_def *p0 = padd_alu->src[0].src.ssa;
   nir_def *p1 = padd_alu->src[1].src.ssa;
   if (p0 == &next_alu->def && p1 == &next_alu->def)
      return false;
   nir_def *buf = (p0 == &next_alu->def) ? p1 : p0;
   if (buf->divergent)
      return false;

   *row_out = row;
   *buf_out = buf;
   *shift_out = shift;
   *padd_out = padd_alu;
   return true;
}

static ATTRIBUTE_NOINLINE bool
try_unswitch_block_clamps(nir_function_impl *impl, struct exec_list *list,
                          nir_block *block)
{
   struct blk_clamp_entry cands[MAX_CLAMPS];
   unsigned ncands = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu && ncands < ARRAY_SIZE(cands)) {
         struct blk_clamp_entry e;
         if (match_blk_zero_clamp(nir_instr_as_alu(instr), &e))
            cands[ncands++] = e;
      }
   }
   if (ncands < 6)
      return false;

   unsigned best_cnt = 0;
   nir_scalar best_base = {0}, best_hi = {0};
   for (unsigned i = 0; i < ncands; ++i) {
      nir_scalar cand_bases[2] = {cands[i].base};
      nir_scalar cand_his[2] = {cands[i].hi};
      unsigned npairs = 1;
      if (cands[i].is_outer_imax) {
         nir_scalar b1;
         int32_t o1;
         decompose_blk_affine(cands[i].raw_a1, &b1, &o1);
         if (!nir_scalar_is_const(b1)) {
            cand_bases[1] = b1;
            cand_his[1] = cands[i].raw_a0;
            npairs = 2;
         }
      }
      for (unsigned p = 0; p < npairs; ++p) {
         if (nir_scalar_is_const(cand_bases[p]) ||
             nir_scalar_is_const(cand_his[p]))
            continue;
         unsigned cnt = 0;
         for (unsigned j = 0; j < ncands; ++j) {
            if (blk_clamp_matches_pair(&cands[j], cand_bases[p], cand_his[p],
                                       NULL, NULL))
               cnt++;
         }
         if (cnt > best_cnt) {
            best_cnt = cnt;
            best_base = cand_bases[p];
            best_hi = cand_his[p];
         }
      }
   }
   if (best_cnt < 6)
      return false;

   struct blk_clamp_entry grp[MAX_CLAMPS];
   unsigned ngrp = 0;
   int32_t c_min = INT32_MAX, c_max = INT32_MIN;
   for (unsigned i = 0; i < ncands; ++i) {
      int32_t matched_off = 0;
      nir_def *matched_val = NULL;
      if (blk_clamp_matches_pair(&cands[i], best_base, best_hi, &matched_off,
                                 &matched_val)) {
         grp[ngrp] = cands[i];
         grp[ngrp].offset = matched_off;
         grp[ngrp].val_def = matched_val;
         ngrp++;
         if (matched_off < c_min)
            c_min = matched_off;
         if (matched_off > c_max)
            c_max = matched_off;
      }
   }
   if (c_min > 0 || c_max < 0 || c_min >= c_max ||
       (int64_t)c_max - (int64_t)c_min > 128)
      return false;

   nir_instr *split_at = &grp[0].outer_alu->instr;
   nir_instr *first_dep = split_at;
   if (grp[0].offset != 0 && nir_def_instr(grp[0].val_def)->block == block &&
       blk_instr_is_before(block, nir_def_instr(grp[0].val_def), split_at))
      first_dep = nir_def_instr(grp[0].val_def);

   if (!blk_instr_is_before(block, nir_def_instr(best_base.def), first_dep) ||
       !blk_instr_is_before(block, nir_def_instr(best_hi.def), first_dep)) {
      first_dep = split_at;
      if (!blk_instr_is_before(block, nir_def_instr(best_base.def),
                               first_dep) ||
          !blk_instr_is_before(block, nir_def_instr(best_hi.def), first_dep))
         return false;
   }

   if (!tail_has_no_live_outs(block, first_dep))
      return false;

   nir_scalar h_row = {0};
   nir_def *h_buf = NULL;
   unsigned h_shift = 0;
   bool is_horiz = true;
   for (unsigned i = 0; i < ngrp; ++i) {
      nir_scalar row;
      nir_def *buf;
      unsigned shift;
      nir_alu_instr *padd;
      if (!match_horiz_addr_chain(grp[i].def, &row, &buf, &shift, &padd)) {
         is_horiz = false;
         break;
      }
      if (i == 0) {
         h_row = row;
         h_buf = buf;
         h_shift = shift;
      } else if (!nir_scalar_equal(h_row, row) || h_buf != buf ||
                 h_shift != shift) {
         is_horiz = false;
         break;
      }
   }
   if (is_horiz) {
      if (!can_hoist_pure_before(nir_def_instr(h_row.def), block, first_dep,
                                 4) ||
          !can_hoist_pure_before(nir_def_instr(h_buf), block, first_dep, 4))
         is_horiz = false;
   }
   if (is_horiz) {
      hoist_pure_before(nir_def_instr(h_row.def), block, first_dep);
      hoist_pure_before(nir_def_instr(h_buf), block, first_dep);
   }

   nir_builder b = nir_builder_at(nir_before_instr(first_dep));
   nir_def *base_d = best_base.def->num_components == 1
                        ? best_base.def
                        : nir_channel(&b, best_base.def, best_base.comp);
   nir_def *hi_d = best_hi.def->num_components == 1
                      ? best_hi.def
                      : nir_channel(&b, best_hi.def, best_hi.comp);

   nir_def *cond = nir_ige_imm(&b, base_d, -c_min);
   cond = nir_iand(&b, cond, nir_ige_imm(&b, hi_d, c_max));
   cond =
      nir_iand(&b, cond, nir_ige(&b, nir_iadd_imm(&b, hi_d, -c_max), base_d));

   nir_def *idx_min_scaled64 = NULL;
   if (is_horiz) {
      uint32_t span = (uint32_t)(c_max - c_min);
      nir_def *row_d = h_row.def->num_components == 1
                          ? h_row.def
                          : nir_channel(&b, h_row.def, h_row.comp);
      nir_def *min_coord =
         c_min == 0 ? base_d : nir_iadd_imm(&b, base_d, c_min);
      nir_def *idx_min = nir_iadd(&b, row_d, min_coord);
      uint32_t max_elem =
         h_shift == 0 ? UINT32_MAX : ((1u << (32 - h_shift)) - 1u);
      cond = nir_iand(&b, cond,
                      nir_uge(&b, nir_imm_int(&b, max_elem - span), idx_min));
      nir_def *idx_min_bytes =
         h_shift == 0 ? idx_min : nir_ishl_imm(&b, idx_min, h_shift);
      idx_min_scaled64 = nir_u2u64(&b, idx_min_bytes);
   }

   nir_if *unswitch = nir_push_if(&b, cond);
   nir_pop_if(&b, unswitch);

   nir_cf_list extracted, cloned;
   nir_cf_extract(&extracted, nir_after_cf_node(&unswitch->cf_node),
                  nir_after_cf_list(list));
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone(&cloned, &extracted, &unswitch->cf_node, remap);
   nir_cf_reinsert(&cloned, nir_before_cf_list(&unswitch->then_list));
   nir_cf_reinsert(&extracted, nir_before_cf_list(&unswitch->else_list));

   nir_builder tb = nir_builder_create(impl);
   for (unsigned i = 0; i < ngrp; ++i) {
      struct hash_entry *he = _mesa_hash_table_search(remap, grp[i].def);
      assert(he);
      nir_def *fast_clamp = he->data;
      if (is_horiz) {
         nir_scalar row;
         nir_def *buf;
         unsigned shift;
         nir_alu_instr *padd_alu;
         bool matched =
            match_horiz_addr_chain(fast_clamp, &row, &buf, &shift, &padd_alu);
         assert(matched);
         (void)matched;
         tb.cursor = nir_before_instr(&padd_alu->instr);
         uint64_t boff = ((uint64_t)(uint32_t)(grp[i].offset - c_min)) << h_shift;
         nir_def *tap_base = boff == 0 ? h_buf : nir_iadd_imm(&tb, h_buf, boff);
         nir_def *ptr = nir_iadd(&tb, tap_base, idx_min_scaled64);
         nir_def_replace(&padd_alu->def, ptr);
      } else {
         tb.cursor = nir_before_instr(nir_def_instr(fast_clamp));
         nir_def *unclamped = grp[i].offset == 0
                                 ? base_d
                                 : nir_iadd_imm(&tb, base_d, grp[i].offset);
         nir_def_replace(fast_clamp, unclamped);
      }
   }

   _mesa_hash_table_destroy(remap, NULL);
   return true;
}

static bool
unswitch_block_clamps_in_cf_list(nir_function_impl *impl,
                                 struct exec_list *list, bool in_loop)
{
   bool progress = false;
   struct exec_node *cur = exec_list_get_head(list);
   while (!exec_node_is_tail_sentinel(cur)) {
      nir_cf_node *node = exec_node_data(nir_cf_node, cur, node);
      struct exec_node *next = cur->next;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            unswitch_block_clamps_in_cf_list(impl, &nif->then_list, in_loop);
         progress |=
            unswitch_block_clamps_in_cf_list(impl, &nif->else_list, in_loop);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            unswitch_block_clamps_in_cf_list(impl, &loop->body, true);
      } else if (node->type == nir_cf_node_block && !in_loop) {
         if (try_unswitch_block_clamps(impl, list, nir_cf_node_as_block(node)))
            return true;
      }
      cur = next;
   }
   return progress;
}

bool
agx_nir_opt_unswitch_block_clamps(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_divergence);
      if (unswitch_block_clamps_in_cf_list(impl, &impl->body, false)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return progress;
}
