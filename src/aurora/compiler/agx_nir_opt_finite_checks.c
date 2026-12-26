/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Temporal filters guard their history against bad values, for each channel:
 *
 *    x == x && abs(x) != inf && 0.0 < x
 *
 * The first comparison is redundant next to any ordered comparison with x, and
 * next to the second one it only turns that into an ordered comparison:
 *
 *    abs(x) < inf && 0.0 < x
 *
 * HLSL has isnan() and isinf() for vectors, so the two tests of a value are
 * typically far apart, any(isnan(v)) || any(isinf(v)), where the patterns of
 * nir_opt_algebraic do not see them together. Collect all the conditions of a
 * conjunction instead. A disjunction is the conjunction of the negated
 * conditions.
 *
 * A conjunction of finite checks can be further reduced via exact IEEE-754
 * zero-product FMA chains:
 *
 *    t_0 = x_0,  t_i = ffma(x_i, +0.0, t_{i-1})
 *
 * Because finite * +0.0 = +/-0.0 and (+/-inf | NaN) * +0.0 = NaN, t_{k-1} is
 * finite if and only if every x_0..x_{k-1} is finite, with zero overflow risk
 * and invariance to both rounding mode and denormal flushing. Starting with
 * d_0 = fmul(x_0, +0.0) maps all finite inputs to +/-0.0 and any non-finite
 * input to NaN, so feq(d_{k-1}, d_{k-1}) tests finiteness without fabs or +inf
 * on targets whose compare-select lacks an abs modifier.
 *
 * This is exact. It does not rely on any float controls. A comparison that takes
 * over a test for NaN gets the float controls of that test.
 */

#define MAX_CONDITIONS  48
#define MAX_INTERIOR    (4 * MAX_CONDITIONS)
#define MAX_FINITE_SPAN 24

enum condition_type {
   CONDITION_OTHER,
   CONDITION_NOT_NAN, /* x[0] is not NaN. */
   CONDITION_NOT_INF, /* x[0] is not an infinity, but may be NaN. */
   CONDITION_ORDERED, /* Implies that x[0] and x[1] are not NaN. */
   CONDITION_FINITE,  /* Exact |x[0]| < +inf (ordered and finite). */
};

struct condition {
   /* The source that reads the condition, negated if set. */
   nir_alu_instr *user;
   unsigned src;
   bool neg;

   enum condition_type type;
   nir_scalar x[2];
   nir_alu_instr *cmp;
};

struct conjunction {
   struct condition c[MAX_CONDITIONS];
   unsigned n;
   nir_alu_instr *interior[MAX_INTERIOR];
   unsigned nr_interior;
   bool interior_overflow;
};

struct finite_leaf {
   struct condition *cond;
   nir_scalar x;
   nir_alu_instr *cmp;
   nir_block *block;
   unsigned index;
};

static nir_scalar
strip_sign(nir_scalar s)
{
   while (nir_scalar_is_alu(s) && (nir_scalar_alu_op(s) == nir_op_fabs ||
                                   nir_scalar_alu_op(s) == nir_op_fneg))
      s = nir_scalar_chase_alu_src(s, 0);
   return s;
}

static bool
is_positive_inf(nir_scalar s)
{
   return nir_scalar_is_const(s) && nir_scalar_as_float(s) == INFINITY;
}

static bool
is_fabs(nir_scalar s)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fabs;
}

static bool
match_finite_flt(nir_scalar s, nir_scalar *x_out)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_flt)
      return false;

   const nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   const nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (!is_fabs(a) || !is_positive_inf(b))
      return false;

   *x_out = strip_sign(a);
   return true;
}

static void
classify(struct condition *c, nir_scalar s)
{
   if (!nir_scalar_is_alu(s))
      return;

   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_feq && op != nir_op_fneu && op != nir_op_flt &&
       op != nir_op_fge)
      return;

   const nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   const nir_scalar b = nir_scalar_chase_alu_src(s, 1);

   c->x[0] = strip_sign(a);
   c->x[1] = strip_sign(b);
   c->cmp = nir_def_as_alu(s.def);

   if (op == (c->neg ? nir_op_feq : nir_op_fneu)) {
      if (is_fabs(a) && is_positive_inf(b)) {
         c->type = CONDITION_NOT_INF;
      } else if (is_fabs(b) && is_positive_inf(a)) {
         c->type = CONDITION_NOT_INF;
         c->x[0] = c->x[1];
      }
   } else if (op == (c->neg ? nir_op_fneu : nir_op_feq)) {
      c->type = nir_scalar_equal(a, b) ? CONDITION_NOT_NAN : CONDITION_ORDERED;
   } else if (op == nir_op_flt && !c->neg && is_fabs(a) && is_positive_inf(b)) {
      c->type = CONDITION_FINITE;
      c->x[1] = c->x[0];
   } else if (op == nir_op_fge && c->neg && is_fabs(a) && is_positive_inf(b)) {
      c->type = CONDITION_NOT_INF;
   } else if (!c->neg) {
      c->type = CONDITION_ORDERED;
   }
}

static bool
match_bool_op(const nir_alu_instr *alu, bool allow_bcsel, bool *is_or,
              unsigned *src_a, bool *neg_a, unsigned *src_b, bool *neg_b)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1)
      return false;

   if (alu->op == nir_op_iand || alu->op == nir_op_ior) {
      *is_or = alu->op == nir_op_ior;
      *src_a = 0;
      *neg_a = false;
      *src_b = 1;
      *neg_b = false;
      return true;
   }

   if (!allow_bcsel || alu->op != nir_op_bcsel)
      return false;

   const bool c1 = nir_src_is_const(alu->src[1].src);
   const bool c2 = nir_src_is_const(alu->src[2].src);
   if (c1 == c2)
      return false;

   if (c2) {
      const bool v2 =
         nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0]);
      /* bcsel(c, a, false) = c && a; bcsel(c, a, true) = !c || a */
      *is_or = v2;
      *src_a = 0;
      *neg_a = v2;
      *src_b = 1;
      *neg_b = false;
      return true;
   } else {
      const bool v1 =
         nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0]);
      /* bcsel(c, true, a) = c || a; bcsel(c, false, a) = !c && a */
      *is_or = v1;
      *src_a = 0;
      *neg_a = !v1;
      *src_b = 2;
      *neg_b = false;
      return true;
   }
}

/* reserve is the number of conditions that the callers still have to add. */
static void
add_conditions(struct conjunction *conj, nir_alu_instr *user, unsigned src,
               bool neg, unsigned reserve, bool allow_bcsel)
{
   nir_scalar s =
      nir_get_scalar(user->src[src].src.ssa, user->src[src].swizzle[0]);
   nir_alu_instr *alu = nir_def_as_alu_or_null(s.def);

   if (alu && s.def->num_components == 1 && list_is_singular(&s.def->uses) &&
       conj->nr_interior < MAX_INTERIOR) {
      if (alu->op == nir_op_inot) {
         add_conditions(conj, alu, 0, !neg, reserve, allow_bcsel);
         if (conj->nr_interior < MAX_INTERIOR)
            conj->interior[conj->nr_interior++] = alu;
         else
            conj->interior_overflow = true;
         return;
      }

      bool is_or = false, neg_a = false, neg_b = false;
      unsigned src_a = 0, src_b = 0;
      if (match_bool_op(alu, allow_bcsel, &is_or, &src_a, &neg_a, &src_b,
                        &neg_b) &&
          is_or == neg && conj->n + reserve + 2 <= MAX_CONDITIONS) {
         add_conditions(conj, alu, src_a, neg ^ neg_a, reserve + 1,
                        allow_bcsel);
         add_conditions(conj, alu, src_b, neg ^ neg_b, reserve, allow_bcsel);
         if (conj->nr_interior < MAX_INTERIOR)
            conj->interior[conj->nr_interior++] = alu;
         else
            conj->interior_overflow = true;
         return;
      }
   }

   struct condition *c = &conj->c[conj->n++];
   *c = (struct condition){.user = user, .src = src, .neg = neg};
   classify(c, s);
}

/* Whether another user of the value of this one would see it in the same tree,
 * looking through inversions.
 */
static bool
is_interior(nir_alu_instr *alu, bool allow_bcsel)
{
   bool is_or = false, neg_a = false, neg_b = false;
   unsigned src_a = 0, src_b = 0;
   if (!match_bool_op(alu, allow_bcsel, &is_or, &src_a, &neg_a, &src_b, &neg_b))
      return false;

   bool neg = is_or;
   nir_def *def = &alu->def;

   while (list_is_singular(&def->uses)) {
      nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));
      if (user->def.num_components != 1)
         return false;

      bool user_or = false, ua_neg = false, ub_neg = false;
      unsigned ua = 0, ub = 0;
      if (match_bool_op(user, allow_bcsel, &user_or, &ua, &ua_neg, &ub,
                        &ub_neg)) {
         bool local_neg = false;
         if (use == &user->src[ua].src)
            local_neg = ua_neg;
         else if (use == &user->src[ub].src)
            local_neg = ub_neg;
         else
            return false;

         return (neg ^ local_neg) == user_or;
      }

      if (user->op != nir_op_inot)
         return false;

      neg = !neg;
      def = &user->def;
   }

   return false;
}

static void
replace_condition(nir_builder *b, struct condition *c, nir_def *def)
{
   if (c->neg) {
      nir_scalar s = nir_get_scalar(def, 0);
      if (nir_scalar_is_const(s))
         def = nir_imm_bool(b, !nir_scalar_as_bool(s));
      else
         def = nir_inot(b, def);
   }
   nir_src_rewrite(&c->user->src[c->src].src, def);
   c->user->src[c->src].swizzle[0] = 0;
}

static bool
is_ordered_type(enum condition_type t)
{
   return t == CONDITION_ORDERED || t == CONDITION_FINITE;
}

static bool
opt_conjunction(nir_builder *b, struct conjunction *conj)
{
   bool progress = false;

   for (unsigned i = 0; i < conj->n; ++i) {
      struct condition *nan = &conj->c[i], *inf = NULL;
      if (nan->type != CONDITION_NOT_NAN)
         continue;

      bool ordered = false;
      for (unsigned j = 0; j < conj->n; ++j) {
         struct condition *c = &conj->c[j];
         if (c->type == CONDITION_NOT_INF &&
             nir_scalar_equal(c->x[0], nan->x[0]))
            inf = c;
         if (j != i &&
             (is_ordered_type(c->type) || c->type == CONDITION_NOT_NAN) &&
             (nir_scalar_equal(c->x[0], nan->x[0]) ||
              nir_scalar_equal(c->x[1], nan->x[0]))) {
            /* This comparison is the test for NaN now. Without the flags,
             * later passes may assume that there is none.
             */
            c->cmp->fp_math_ctrl |= nan->cmp->fp_math_ctrl;
            ordered = true;
         }
      }

      if (!ordered) {
         if (!inf)
            continue;

         b->cursor = nir_before_instr(&inf->user->instr);
         b->fp_math_ctrl = nan->cmp->fp_math_ctrl | inf->cmp->fp_math_ctrl |
                           nir_fp_preserve_inf | nir_fp_preserve_nan;
         nir_def *x = nir_mov_scalar(b, inf->x[0]);
         nir_def *finite =
            nir_flt(b, nir_fabs(b, x),
                    nir_imm_floatN_t(b, INFINITY, x->bit_size));
         replace_condition(b, inf, finite);
         inf->cmp = nir_def_as_alu(finite);
         inf->type = CONDITION_FINITE;
         inf->x[1] = inf->x[0];
      }

      b->cursor = nir_before_instr(&nan->user->instr);
      replace_condition(b, nan, nir_imm_true(b));
      nan->type = CONDITION_OTHER;
      progress = true;
   }

   /* Canonicalize any single-use NOT_INF(x) paired with an ordered comparison
    * on x to exact |x| < +inf. Since the ordered comparison already rejects
    * NaN, the conjunction is identical and late reduction can fold it with
    * sibling finite checks.
    */
   for (unsigned i = 0; i < conj->n; ++i) {
      struct condition *inf = &conj->c[i];
      if (inf->type != CONDITION_NOT_INF ||
          !list_is_singular(&inf->cmp->def.uses))
         continue;

      bool has_ordered = false;
      for (unsigned j = 0; j < conj->n; ++j) {
         struct condition *c = &conj->c[j];
         if (j != i && is_ordered_type(c->type) &&
             (nir_scalar_equal(c->x[0], inf->x[0]) ||
              nir_scalar_equal(c->x[1], inf->x[0]))) {
            c->cmp->fp_math_ctrl |= nir_fp_preserve_nan;
            has_ordered = true;
         }
      }

      if (!has_ordered)
         continue;

      b->cursor = nir_before_instr(&inf->user->instr);
      b->fp_math_ctrl =
         inf->cmp->fp_math_ctrl | nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *x = nir_mov_scalar(b, inf->x[0]);
      nir_def *finite =
         nir_flt(b, nir_fabs(b, x),
                 nir_imm_floatN_t(b, INFINITY, x->bit_size));
      replace_condition(b, inf, finite);
      inf->cmp = nir_def_as_alu(finite);
      inf->type = CONDITION_FINITE;
      inf->x[1] = inf->x[0];
      progress = true;
   }

   return progress;
}

static bool
opt_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_iand && alu->op != nir_op_ior) ||
       alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       is_interior(alu, false))
      return false;

   struct conjunction conj = {0};
   add_conditions(&conj, alu, 0, alu->op == nir_op_ior, 1, false);
   add_conditions(&conj, alu, 1, alu->op == nir_op_ior, 0, false);
   return opt_conjunction(b, &conj);
}

bool
agx_nir_opt_finite_checks(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, opt_instr, nir_metadata_control_flow,
                              NULL);
}

static bool
scalar_live_after(nir_scalar x, const nir_instr *point, unsigned live_ssa_alloc)
{
   if (x.def->index < live_ssa_alloc &&
       u_sparse_bitset_test(&point->block->live_out, x.def->index))
      return true;

   nir_foreach_use_including_if(use, x.def) {
      if (nir_src_is_if(use)) {
         /* Only live at the end of point->block if this if follows it. */
         nir_cf_node *prev = nir_cf_node_prev(&nir_src_use_if(use)->cf_node);
         if (prev == &point->block->cf_node)
            return true;
         continue;
      }

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->block != point->block || use_instr->index <= point->index)
         continue;

      if (use_instr->type != nir_instr_type_alu)
         return true;

      nir_alu_instr *alu = nir_instr_as_alu(use_instr);
      unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nr_srcs; ++s) {
         if (&alu->src[s].src == use &&
             nir_alu_instr_channel_used(alu, s, x.comp))
            return true;
      }
   }

   return false;
}

static nir_def *
alu_src_as_scalar_def(nir_builder *b, const nir_alu_src *src)
{
   if (src->src.ssa->num_components == 1 && src->swizzle[0] == 0)
      return src->src.ssa;
   return nir_mov_scalar(b, nir_get_scalar(src->src.ssa, src->swizzle[0]));
}

static void
simplify_interior_nodes(nir_builder *b, struct conjunction *conj,
                        nir_alu_instr *root)
{
   nir_def *root_rep = &root->def;

   for (unsigned i = 0; i < conj->nr_interior; ++i) {
      nir_alu_instr *n = conj->interior[i];
      b->cursor = nir_before_instr(&n->instr);
      nir_def *rep = NULL;

      if (n->op == nir_op_inot) {
         if (nir_src_is_const(n->src[0].src)) {
            bool v = nir_src_comp_as_bool(n->src[0].src, n->src[0].swizzle[0]);
            rep = nir_imm_bool(b, !v);
         } else {
            nir_scalar inner =
               nir_get_scalar(n->src[0].src.ssa, n->src[0].swizzle[0]);
            if (nir_scalar_is_alu(inner) &&
                nir_scalar_alu_op(inner) == nir_op_inot) {
               rep = nir_mov_scalar(b, nir_scalar_chase_alu_src(inner, 0));
            }
         }
      } else if (n->op == nir_op_iand || n->op == nir_op_ior) {
         const bool is_or = n->op == nir_op_ior;
         for (unsigned s = 0; s < 2; ++s) {
            if (!nir_src_is_const(n->src[s].src))
               continue;
            bool v = nir_src_comp_as_bool(n->src[s].src, n->src[s].swizzle[0]);
            if (v == is_or)
               rep = nir_imm_bool(b, is_or);
            else
               rep = alu_src_as_scalar_def(b, &n->src[1 - s]);
            break;
         }
      } else if (n->op == nir_op_bcsel) {
         if (nir_src_is_const(n->src[0].src)) {
            bool c = nir_src_comp_as_bool(n->src[0].src, n->src[0].swizzle[0]);
            rep = alu_src_as_scalar_def(b, &n->src[c ? 1 : 2]);
         } else if (nir_src_is_const(n->src[1].src) &&
                    nir_src_is_const(n->src[2].src)) {
            bool t = nir_src_comp_as_bool(n->src[1].src, n->src[1].swizzle[0]);
            bool f = nir_src_comp_as_bool(n->src[2].src, n->src[2].swizzle[0]);
            if (t == f)
               rep = nir_imm_bool(b, t);
            else if (t)
               rep = alu_src_as_scalar_def(b, &n->src[0]);
            else
               rep = nir_inot(b, alu_src_as_scalar_def(b, &n->src[0]));
         }
      }

      if (rep) {
         nir_def_rewrite_uses(&n->def, rep);
         if (n == root)
            root_rep = rep;
      }
   }

   /* Cancel inot(inot(x)) when a disjunction collapsed to inot(ok) and its
    * consumer negates it.
    */
   nir_alu_instr *rep_alu = nir_def_as_alu_or_null(root_rep);
   if (rep_alu && rep_alu->op == nir_op_inot &&
       rep_alu->def.num_components == 1 && rep_alu->def.bit_size == 1) {
      nir_foreach_use_safe(use, root_rep) {
         nir_instr *u_instr = nir_src_use_instr(use);
         if (u_instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *u = nir_instr_as_alu(u_instr);
         if (u->op != nir_op_inot || u->def.num_components != 1 ||
             u->def.bit_size != 1)
            continue;
         b->cursor = nir_before_instr(&u->instr);
         nir_def *inner = alu_src_as_scalar_def(b, &rep_alu->src[0]);
         nir_def_rewrite_uses(&u->def, inner);
      }
   }
}

static nir_def *
emit_finite_chain(nir_builder *b, const nir_scalar *vals, unsigned nr_vals,
                  bool has_fcmpsel_abs)
{
   assert(nr_vals >= 1);
   b->fp_math_ctrl = nir_fp_no_fast_math;

   if (has_fcmpsel_abs) {
      nir_def *acc = nir_mov_scalar(b, vals[0]);
      for (unsigned i = 1; i < nr_vals; ++i)
         acc = nir_ffma(b, nir_mov_scalar(b, vals[i]), nir_imm_float(b, 0.0f),
                        acc);
      return nir_flt(b, nir_fabs(b, acc), nir_imm_float(b, INFINITY));
   }

   nir_def *acc = nir_fmul_imm(b, nir_mov_scalar(b, vals[0]), 0.0);
   for (unsigned i = 1; i < nr_vals; ++i)
      acc = nir_ffma(b, nir_mov_scalar(b, vals[i]), nir_imm_float(b, 0.0f),
                     acc);
   return nir_feq(b, acc, acc);
}

static bool
reduce_conjunction(nir_builder *b, struct conjunction *conj,
                   nir_alu_instr *root, bool has_fcmpsel_abs,
                   unsigned live_ssa_alloc)
{
   struct finite_leaf leaves[MAX_CONDITIONS];
   unsigned nr_leaves = 0;

   for (unsigned i = 0; i < conj->n; ++i) {
      struct condition *c = &conj->c[i];
      if (c->type != CONDITION_FINITE || c->x[0].def->bit_size != 32 ||
          nir_scalar_is_const(c->x[0]) || !list_is_singular(&c->cmp->def.uses))
         continue;

      if (!nir_block_dominates(c->cmp->instr.block, root->instr.block))
         continue;

      leaves[nr_leaves++] = (struct finite_leaf){
         .cond = c,
         .x = c->x[0],
         .cmp = c->cmp,
         .block = c->cmp->instr.block,
         .index = c->cmp->instr.index,
      };
   }

   if (nr_leaves < 2)
      return false;

   /* Group by block, then ascending instruction index within each block. */
   for (unsigned i = 1; i < nr_leaves; ++i) {
      struct finite_leaf key = leaves[i];
      unsigned j = i;
      while (j > 0 &&
             (leaves[j - 1].block->index > key.block->index ||
              (leaves[j - 1].block == key.block &&
               leaves[j - 1].index > key.index))) {
         leaves[j] = leaves[j - 1];
         --j;
      }
      leaves[j] = key;
   }

   bool progress = false;
   unsigned pos = 0;
   while (pos < nr_leaves) {
      nir_block *blk = leaves[pos].block;
      unsigned blk_end = pos + 1;
      while (blk_end < nr_leaves && leaves[blk_end].block == blk)
         ++blk_end;

      unsigned start = pos;
      while (start < blk_end) {
         unsigned end = start + 1;
         while (end < blk_end) {
            bool ok = true;
            for (unsigned k = start; k < end; ++k) {
               if (leaves[end].index - leaves[k].index > MAX_FINITE_SPAN &&
                   !scalar_live_after(leaves[k].x, &leaves[end].cmp->instr,
                                      live_ssa_alloc)) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               break;
            ++end;
         }

         if (end - start >= 2) {
            nir_scalar uniq[MAX_CONDITIONS];
            unsigned nr_uniq = 0;
            for (unsigned k = start; k < end; ++k) {
               bool dup = false;
               for (unsigned u = 0; u < nr_uniq; ++u) {
                  if (nir_scalar_equal(uniq[u], leaves[k].x)) {
                     dup = true;
                     break;
                  }
               }
               if (!dup)
                  uniq[nr_uniq++] = leaves[k].x;
            }

            /* On targets without compare-select abs modifiers, emitting
             * fmul + (nr_uniq - 1)*ffma + feq costs nr_uniq + 1 ALU ops.
             * Original checks cost (end - start) compares plus any single-use
             * fabs ops that die. Skip clusters that would increase ALU count
             * (for example, K distinct leaves whose fabs(x) are all shared).
             */
            if (!has_fcmpsel_abs) {
               unsigned nr_private_fabs = 0;
               for (unsigned k = start; k < end; ++k) {
                  nir_alu_instr *u = leaves[k].cond->user;
                  unsigned s = leaves[k].cond->src;
                  nir_scalar cmp_s =
                     nir_get_scalar(u->src[s].src.ssa, u->src[s].swizzle[0]);
                  nir_scalar abs_src = nir_scalar_chase_alu_src(cmp_s, 0);
                  if (list_is_singular(&abs_src.def->uses))
                     ++nr_private_fabs;
               }
               if (nr_uniq + 1 > (end - start) + nr_private_fabs) {
                  start = end;
                  continue;
               }
            }

            /* Replace the latest leaf in the cluster with the combined check
             * emitted at its comparison (which every x in the cluster
             * dominates) and fold earlier leaves to true.
             */
            struct finite_leaf *keep = &leaves[end - 1];
            b->cursor = nir_before_instr(&keep->cmp->instr);
            nir_def *combined =
               emit_finite_chain(b, uniq, nr_uniq, has_fcmpsel_abs);

            b->cursor = nir_before_instr(&keep->cond->user->instr);
            replace_condition(b, keep->cond, combined);

            for (unsigned k = start; k < end - 1; ++k) {
               b->cursor = nir_before_instr(&leaves[k].cond->user->instr);
               replace_condition(b, leaves[k].cond, nir_imm_true(b));
            }
            progress = true;
         }

         start = end;
      }

      pos = blk_end;
   }

   if (progress)
      simplify_interior_nodes(b, conj, root);

   return progress;
}

static bool
reduce_finite_checks_impl(nir_function_impl *impl, bool has_fcmpsel_abs)
{
   /* Preambles run once per dispatch and have narrower encoding rules. */
   if (impl->function->is_preamble)
      return nir_no_progress(impl);

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index |
                                 nir_metadata_live_defs);
   const unsigned live_ssa_alloc = impl->ssa_alloc;
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   /* First pass: combine multi-channel finite checks within conjunctions and
    * disjunctions using zero-product FMA chains.
    */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         bool is_or = false, neg_a = false, neg_b = false;
         unsigned src_a = 0, src_b = 0;
         if (!match_bool_op(alu, true, &is_or, &src_a, &neg_a, &src_b, &neg_b) ||
             is_interior(alu, true))
            continue;

         struct conjunction conj = {0};
         add_conditions(&conj, alu, src_a, is_or ^ neg_a, 1, true);
         add_conditions(&conj, alu, src_b, is_or ^ neg_b, 0, true);
         if (conj.nr_interior < MAX_INTERIOR)
            conj.interior[conj.nr_interior++] = alu;
         else
            conj.interior_overflow = true;

         if (!conj.interior_overflow &&
             reduce_conjunction(&b, &conj, alu, has_fcmpsel_abs,
                                live_ssa_alloc))
            progress = true;
      }
   }

   /* Second pass: on targets without compare-select abs modifiers, lower any
    * remaining standalone 32-bit |x| < +inf with a single-use fabs(x) to exact
    * feq(x * 0.0, x * 0.0) so it avoids bitwise abs masking and a live +inf
    * constant register without adding ALU ops when fabs(x) stays live anyway.
    */
   if (!has_fcmpsel_abs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_flt || alu->def.num_components != 1 ||
                list_is_empty(&alu->def.uses))
               continue;

            nir_scalar x;
            if (!match_finite_flt(nir_get_scalar(&alu->def, 0), &x) ||
                x.def->bit_size != 32 || nir_scalar_is_const(x))
               continue;

            nir_scalar abs_src =
               nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
            if (!list_is_singular(&abs_src.def->uses))
               continue;

            b.cursor = nir_before_instr(&alu->instr);
            nir_def *ok = emit_finite_chain(&b, &x, 1, false);
            nir_def_rewrite_uses(&alu->def, ok);
            progress = true;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_reduce_finite_checks(nir_shader *shader, bool has_fcmpsel_abs)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      progress |= reduce_finite_checks_impl(impl, has_fcmpsel_abs);
   }
   return progress;
}
