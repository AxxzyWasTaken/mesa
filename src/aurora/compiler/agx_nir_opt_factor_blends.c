/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"

/*
 * Factor and collapse fast-math 32-bit floating-point linear blends and
 * self-linear affine expressions:
 *
 * Phase 1 (self-linear & partial-factor collapse):
 *   Expands small closed fast-math fadd/fsub/fneg/fmul/ffma DAGs into a
 *   symbolic sum of products, simplifies 1 - a cancellations, and pulls out
 *   shared factors:
 *
 *     w * (1 - a) - w                            ->  w * (-a)
 *     w - w * (1 - a)                            ->  w * a
 *     mix(w * (1 - a), w, t)                     ->  w * ((1 - a) + t * a)
 *     mix(w, w * (1 - a), t)                     ->  w * (1 - t * a)
 *     t1 * (w1 * (-a1)) + (w1 - v0)              ->  w1 * (1 - t1 * a1) - v0
 *     mix(a * s, b * s, t)                       ->  mix(a, b, t) * s
 *
 *   Running CSE/DCE after Phase 1 shares the per-blend coefficients (such as
 *   C0 = (1 - a0) + t0 * a0 and C1 = 1 - t1 * a1) across every channel that
 *   blends with the same distance/fade parameters.
 *
 * Phase 2 (shared-weight linear blend collapse):
 *   Groups canonical fast-math linear blends mix(v0, v1, t) whose endpoints
 *   peel to products of a channel-specific data leaf and shared weight factors
 *   (e.g. mix(x0 * s * C0, x1 * s * C1, t)):
 *
 *     K0 = (s - s * t) * C0      (computed once at the common dominator)
 *     K1 = (s * t) * C1
 *     mix(x0 * s * C0, x1 * s * C1, t)  ->  x0 * K0 + x1 * K1
 *
 *   When N >= 2 channels share the weight signature and precomputing (K0, K1)
 *   strictly reduces total fused ALU operations, this collapses multi-stage
 *   material/layer blends into a single fmul + ffma per channel and shrinks
 *   cross-block live weight registers from {1-a0, t0, 1-a1, t1, t2, s} down
 *   to {K0, K1}.
 *
 * Only rewrites scalar 32-bit float operations with nir_fp_fast_math (no
 * exact, no_reassoc, no_contract, no_transform, or preserve_sz/inf/nan flags),
 * matching agx_nir_opt_factor_sums. Half floats are left alone so intermediate
 * scales stay in range.
 */

#define MAX_DAG_NODES   32
#define MAX_LIN_FACTORS 8
#define MAX_LIN_TERMS   24
#define MAX_ARM_FACTORS 6

struct lin_term {
   float coeff;
   nir_scalar f[MAX_LIN_FACTORS];
   unsigned n;
};

struct lin_expr {
   struct lin_term t[MAX_LIN_TERMS];
   unsigned n;
};

static inline nir_alu_instr *
fast_f32_alu(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu || def->num_components != 1 || def->bit_size != 32 ||
       alu->fp_math_ctrl != nir_fp_fast_math)
      return NULL;
   return alu;
}

static inline bool
is_lin_op(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_fsub || op == nir_op_fneg ||
          op == nir_op_fmul || op == nir_op_ffma;
}

static inline bool
is_sum_op(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_fsub || op == nir_op_ffma;
}

static inline nir_scalar
alu_src_scalar(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
}

static int
scalar_cmp(nir_scalar a, nir_scalar b)
{
   const bool ac = nir_scalar_is_const(a);
   const bool bc = nir_scalar_is_const(b);
   if (ac != bc)
      return ac ? -1 : 1;
   if (ac) {
      const uint32_t au = nir_scalar_as_uint(a);
      const uint32_t bu = nir_scalar_as_uint(b);
      return (au > bu) - (au < bu);
   }
   if (a.def->index != b.def->index)
      return (a.def->index > b.def->index) - (a.def->index < b.def->index);
   if (a.def != b.def)
      return ((uintptr_t)a.def > (uintptr_t)b.def) -
             ((uintptr_t)a.def < (uintptr_t)b.def);
   return (a.comp > b.comp) - (a.comp < b.comp);
}

static void
sort_scalars(nir_scalar *arr, unsigned n)
{
   for (unsigned i = 1; i < n; ++i) {
      nir_scalar key = arr[i];
      unsigned j = i;
      while (j > 0 && scalar_cmp(arr[j - 1], key) > 0) {
         arr[j] = arr[j - 1];
         j--;
      }
      arr[j] = key;
   }
}

static bool
term_same_factors(const struct lin_term *a, const struct lin_term *b)
{
   if (a->n != b->n)
      return false;
   for (unsigned i = 0; i < a->n; ++i) {
      if (!nir_scalar_equal(a->f[i], b->f[i]))
         return false;
   }
   return true;
}

static bool
is_small_exact_int(float v)
{
   return isfinite(v) && truncf(v) == v && fabsf(v) <= 16.0f;
}

static bool
lin_expr_add_term(struct lin_expr *e, struct lin_term term)
{
   if (!isfinite(term.coeff))
      return false;
   if (term.coeff == 0.0f)
      return true;

   sort_scalars(term.f, term.n);

   for (unsigned i = 0; i < e->n; ++i) {
      if (!term_same_factors(&e->t[i], &term))
         continue;

      /* Allow exact cancellation (c + (-c) == 0) and exact small integer
       * sums so non-integer constants are never perturbed by rounding. */
      if (e->t[i].coeff == -term.coeff) {
         e->t[i] = e->t[--e->n];
         return true;
      }
      if (is_small_exact_int(e->t[i].coeff) && is_small_exact_int(term.coeff)) {
         const float sum = e->t[i].coeff + term.coeff;
         if (!is_small_exact_int(sum))
            return false;
         if (sum == 0.0f) {
            e->t[i] = e->t[--e->n];
         } else {
            e->t[i].coeff = sum;
         }
         return true;
      }
      return false;
   }

   if (e->n >= MAX_LIN_TERMS)
      return false;
   e->t[e->n++] = term;
   return true;
}

static bool
lin_expr_add(struct lin_expr *dst, const struct lin_expr *src, float scale)
{
   for (unsigned i = 0; i < src->n; ++i) {
      struct lin_term t = src->t[i];
      t.coeff *= scale;
      if (!lin_expr_add_term(dst, t))
         return false;
   }
   return true;
}

static bool
lin_expr_mul(const struct lin_expr *a, const struct lin_expr *b,
             struct lin_expr *out)
{
   out->n = 0;
   for (unsigned i = 0; i < a->n; ++i) {
      for (unsigned j = 0; j < b->n; ++j) {
         if (a->t[i].n + b->t[j].n > MAX_LIN_FACTORS)
            return false;
         struct lin_term t;
         t.coeff = a->t[i].coeff * b->t[j].coeff;
         if (!isfinite(t.coeff))
            return false;
         t.n = a->t[i].n + b->t[j].n;
         for (unsigned k = 0; k < a->t[i].n; ++k)
            t.f[k] = a->t[i].f[k];
         for (unsigned k = 0; k < b->t[j].n; ++k)
            t.f[a->t[i].n + k] = b->t[j].f[k];
         if (!lin_expr_add_term(out, t))
            return false;
      }
   }
   return true;
}

static void
lin_expr_from_scalar(struct lin_expr *out, nir_scalar s)
{
   out->n = 0;
   if (nir_scalar_is_const(s)) {
      const float v = nir_scalar_as_float(s);
      if (isfinite(v) && v != 0.0f) {
         out->t[0] = (struct lin_term){.coeff = v, .n = 0};
         out->n = 1;
      }
      return;
   }
   out->t[0] = (struct lin_term){.coeff = 1.0f, .f = {s}, .n = 1};
   out->n = 1;
}

/* Match s == sgn * (1.0 - a) for a scalar 32-bit fast-math op. */
static bool
match_one_minus(nir_scalar s, nir_scalar *out_a, float *out_sgn)
{
   float sgn = 1.0f;
   nir_alu_instr *alu;

   while ((alu = fast_f32_alu(s.def)) && alu->op == nir_op_fneg) {
      sgn = -sgn;
      s = alu_src_scalar(alu, 0);
   }

   alu = fast_f32_alu(s.def);
   if (!alu)
      return false;

   if (alu->op == nir_op_fsub) {
      nir_scalar s0 = alu_src_scalar(alu, 0);
      nir_scalar s1 = alu_src_scalar(alu, 1);
      if (nir_scalar_is_const(s0) && nir_scalar_as_float(s0) == 1.0f &&
          !nir_scalar_is_const(s1)) {
         *out_a = s1;
         *out_sgn = sgn;
         return true;
      }
      if (nir_scalar_is_const(s1) && nir_scalar_as_float(s1) == 1.0f &&
          !nir_scalar_is_const(s0)) {
         *out_a = s0;
         *out_sgn = -sgn;
         return true;
      }
      return false;
   }

   if (alu->op != nir_op_fadd)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = alu_src_scalar(alu, i);
      nir_scalar o = alu_src_scalar(alu, 1 - i);
      if (!nir_scalar_is_const(c))
         continue;
      const float cv = nir_scalar_as_float(c);
      if (cv == 1.0f) {
         nir_alu_instr *neg = fast_f32_alu(o.def);
         if (neg && neg->op == nir_op_fneg) {
            nir_scalar base = alu_src_scalar(neg, 0);
            if (!nir_scalar_is_const(base)) {
               *out_a = base;
               *out_sgn = sgn;
               return true;
            }
         }
      } else if (cv == -1.0f && !nir_scalar_is_const(o)) {
         nir_alu_instr *neg = fast_f32_alu(o.def);
         if (neg && neg->op == nir_op_fneg)
            continue;
         *out_a = o;
         *out_sgn = -sgn;
         return true;
      }
   }

   return false;
}

/* Closed single-block DAG rooted at `root`. Every non-fneg node in `nodes`
 * has all of its uses inside `nodes` (except `root` itself), so replacing
 * `root` makes all of them dead. */
struct closed_dag {
   nir_alu_instr *nodes[MAX_DAG_NODES];
   unsigned n;
   nir_block *block;
};

static int
dag_find(const struct closed_dag *dag, const nir_instr *instr)
{
   for (unsigned i = 0; i < dag->n; ++i) {
      if (&dag->nodes[i]->instr == instr)
         return (int)i;
   }
   return -1;
}

static bool
collect_closed_dag(nir_alu_instr *root, struct closed_dag *dag)
{
   dag->n = 0;
   dag->block = root->instr.block;
   dag->nodes[dag->n++] = root;

   /* Collect backward linear fast-math ALU ops within root's block. */
   for (unsigned idx = 0; idx < dag->n; ++idx) {
      nir_alu_instr *cur = dag->nodes[idx];
      const unsigned nsrcs = nir_op_infos[cur->op].num_inputs;
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *src_def = cur->src[s].src.ssa;
         nir_alu_instr *src_alu = fast_f32_alu(src_def);
         if (!src_alu || !is_lin_op(src_alu->op) ||
             src_alu->instr.block != dag->block)
            continue;
         if (dag_find(dag, &src_alu->instr) >= 0)
            continue;
         if (dag->n >= MAX_DAG_NODES)
            continue;
         dag->nodes[dag->n++] = src_alu;
      }
   }

   /* Prune any non-root, non-fneg node that has a use outside the DAG. */
   bool changed;
   do {
      changed = false;
      for (unsigned i = 1; i < dag->n; ) {
         nir_alu_instr *u = dag->nodes[i];
         if (u->op == nir_op_fneg) {
            i++;
            continue;
         }
         bool has_ext = false;
         nir_foreach_use_including_if(use, &u->def) {
            if (nir_src_is_if(use) ||
                dag_find(dag, nir_src_use_instr(use)) < 0) {
               has_ext = true;
               break;
            }
         }
         if (has_ext) {
            dag->nodes[i] = dag->nodes[--dag->n];
            changed = true;
         } else {
            i++;
         }
      }
   } while (changed);

   /* Remove any node no longer reachable from root after pruning. */
   bool reach[MAX_DAG_NODES] = {false};
   reach[0] = true;
   do {
      changed = false;
      for (unsigned i = 0; i < dag->n; ++i) {
         if (!reach[i])
            continue;
         nir_alu_instr *cur = dag->nodes[i];
         const unsigned nsrcs = nir_op_infos[cur->op].num_inputs;
         for (unsigned s = 0; s < nsrcs; ++s) {
            int j = dag_find(dag, nir_def_instr(cur->src[s].src.ssa));
            if (j >= 0 && !reach[j]) {
               reach[j] = true;
               changed = true;
            }
         }
      }
   } while (changed);

   unsigned out = 0;
   for (unsigned i = 0; i < dag->n; ++i) {
      if (reach[i])
         dag->nodes[out++] = dag->nodes[i];
   }
   dag->n = out;

   return dag->n >= 1;
}

/* Estimate fused ALU instruction count of dead ops in the closed DAG.
 * Counts each ffma/fadd/fsub as 1, and each fmul as 1 unless it can fuse
 * into its sole consumer fadd/fsub (at most one fused fmul per add). */
static unsigned
dag_fused_cost(const struct closed_dag *dag)
{
   bool add_consumed_mul[MAX_DAG_NODES] = {false};
   unsigned cost = 0;

   for (unsigned i = 0; i < dag->n; ++i) {
      nir_alu_instr *u = dag->nodes[i];
      if (u->op == nir_op_fneg)
         continue;
      if (u->op == nir_op_fadd || u->op == nir_op_fsub || u->op == nir_op_ffma) {
         cost++;
         continue;
      }
      if (u->op == nir_op_fmul) {
         bool fused = false;
         if (list_is_singular(&u->def.uses)) {
            nir_src *use = list_first_entry(&u->def.uses, nir_src, use_link);
            if (!nir_src_is_if(use)) {
               nir_instr *parent = nir_src_use_instr(use);
               /* Look through single-use fneg between fmul and fadd. */
               if (parent->type == nir_instr_type_alu &&
                   nir_instr_as_alu(parent)->op == nir_op_fneg &&
                   list_is_singular(&nir_instr_as_alu(parent)->def.uses)) {
                  nir_src *nuse = list_first_entry(
                     &nir_instr_as_alu(parent)->def.uses, nir_src, use_link);
                  if (!nir_src_is_if(nuse))
                     parent = nir_src_use_instr(nuse);
               }
               int p = dag_find(dag, parent);
               if (p >= 0 &&
                   (dag->nodes[p]->op == nir_op_fadd ||
                    dag->nodes[p]->op == nir_op_fsub) &&
                   !add_consumed_mul[p]) {
                  add_consumed_mul[p] = true;
                  fused = true;
               }
            }
         }
         if (!fused)
            cost++;
      }
   }
   return cost;
}

struct factor_blend_scratch {
   struct lin_expr e;
   struct lin_expr best_inner;
   struct lin_expr best_outer;
   struct lin_expr inner;
   struct lin_expr outer;
   struct lin_expr unit;
   struct lin_expr expand_tmp[13][2];
   struct lin_expr simp_expanded;
   struct lin_expr simp_folded;
   struct lin_expr sub_repl;
   struct lin_expr sub_cur;
   struct lin_expr sub_prod;
   nir_scalar cands[MAX_LIN_TERMS * MAX_LIN_FACTORS];
   nir_scalar simp_seen[MAX_LIN_TERMS * MAX_LIN_FACTORS];
};

static bool
expand_dag_scalar(const struct closed_dag *dag, nir_scalar s,
                  struct lin_expr *out, unsigned depth,
                  struct factor_blend_scratch *sc)
{
   if (depth > 12)
      return false;

   if (nir_scalar_is_const(s)) {
      lin_expr_from_scalar(out, s);
      return true;
   }

   /* Always look through fast-math fneg (free operand modifier). */
   nir_alu_instr *alu = fast_f32_alu(s.def);
   if (alu && alu->op == nir_op_fneg) {
      if (!expand_dag_scalar(dag, alu_src_scalar(alu, 0), out, depth + 1, sc))
         return false;
      for (unsigned i = 0; i < out->n; ++i)
         out->t[i].coeff = -out->t[i].coeff;
      return true;
   }

   if (!alu || dag_find(dag, &alu->instr) < 0) {
      lin_expr_from_scalar(out, s);
      return true;
   }

   struct lin_expr *a = &sc->expand_tmp[depth][0];
   struct lin_expr *b = &sc->expand_tmp[depth][1];

   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
      if (!expand_dag_scalar(dag, alu_src_scalar(alu, 0), out, depth + 1, sc) ||
          !expand_dag_scalar(dag, alu_src_scalar(alu, 1), a, depth + 1, sc))
         return false;
      return lin_expr_add(out, a, alu->op == nir_op_fsub ? -1.0f : 1.0f);
   case nir_op_fmul:
      if (!expand_dag_scalar(dag, alu_src_scalar(alu, 0), a, depth + 1, sc) ||
          !expand_dag_scalar(dag, alu_src_scalar(alu, 1), b, depth + 1, sc))
         return false;
      return lin_expr_mul(a, b, out);
   case nir_op_ffma:
      if (!expand_dag_scalar(dag, alu_src_scalar(alu, 0), a, depth + 1, sc) ||
          !expand_dag_scalar(dag, alu_src_scalar(alu, 1), b, depth + 1, sc))
         return false;
      if (!lin_expr_mul(a, b, out))
         return false;
      if (!expand_dag_scalar(dag, alu_src_scalar(alu, 2), a, depth + 1, sc))
         return false;
      return lin_expr_add(out, a, 1.0f);
   default:
      lin_expr_from_scalar(out, s);
      return true;
   }
}

/* Substitute f -> sgn * (1.0 - a) in `in` -> `out`. */
static bool
substitute_one_minus(const struct lin_expr *in, nir_scalar f, nir_scalar a,
                     float sgn, struct lin_expr *out,
                     struct factor_blend_scratch *sc)
{
   struct lin_expr *repl = &sc->sub_repl;
   repl->n = 2;
   repl->t[0] = (struct lin_term){.coeff = sgn, .n = 0};
   repl->t[1] = (struct lin_term){.coeff = -sgn, .f = {a}, .n = 1};

   out->n = 0;
   for (unsigned i = 0; i < in->n; ++i) {
      unsigned count = 0;
      struct lin_term base = {.coeff = in->t[i].coeff, .n = 0};
      for (unsigned j = 0; j < in->t[i].n; ++j) {
         if (nir_scalar_equal(in->t[i].f[j], f))
            count++;
         else
            base.f[base.n++] = in->t[i].f[j];
      }
      if (count == 0) {
         if (!lin_expr_add_term(out, in->t[i]))
            return false;
         continue;
      }
      if (count > 1)
         return false;

      struct lin_expr *cur = &sc->sub_cur;
      cur->n = 1;
      cur->t[0] = base;
      struct lin_expr *prod = &sc->sub_prod;
      if (!lin_expr_mul(cur, repl, prod))
         return false;
      if (!lin_expr_add(out, prod, 1.0f))
         return false;
   }
   return true;
}

/* Simplify 1 - a cancellations inside a coefficient expression `c`.
 * Returns true if any 1 - a cancellation reduced the expression. */
static bool
simplify_coeff_expr(struct lin_expr *c, struct factor_blend_scratch *sc)
{
   bool simplified = false;

   for (unsigned pass = 0; pass < 2; ++pass) {
      bool changed = false;
      nir_scalar *seen = sc->simp_seen;
      unsigned n_seen = 0;

      for (unsigned i = 0; i < c->n && !changed; ++i) {
         for (unsigned j = 0; j < c->t[i].n && !changed; ++j) {
            nir_scalar f = c->t[i].f[j];
            bool dup = false;
            for (unsigned k = 0; k < n_seen; ++k) {
               if (nir_scalar_equal(seen[k], f)) {
                  dup = true;
                  break;
               }
            }
            if (dup)
               continue;
            seen[n_seen++] = f;

            nir_scalar a;
            float sgn;
            if (!match_one_minus(f, &a, &sgn))
               continue;

            struct lin_expr *expanded = &sc->simp_expanded;
            if (!substitute_one_minus(c, f, a, sgn, expanded, sc))
               continue;

            /* Re-collapse bare (+c - c*a) back to (+c * f) when it shrinks the
             * term count (e.g. c*(1 - a) + c*t - c*t*(1 - a) -> c - c*a + c*t*a
             * -> c*f + c*t*a). */
            int idx_const = -1, idx_a = -1;
            for (unsigned t = 0; t < expanded->n; ++t) {
               if (expanded->t[t].n == 0)
                  idx_const = (int)t;
               else if (expanded->t[t].n == 1 &&
                        nir_scalar_equal(expanded->t[t].f[0], a))
                  idx_a = (int)t;
            }
            if (idx_const >= 0 && idx_a >= 0 &&
                expanded->t[idx_const].coeff == -expanded->t[idx_a].coeff) {
               const float f_coeff = expanded->t[idx_const].coeff * sgn;
               struct lin_expr *folded = &sc->simp_folded;
               folded->n = 0;
               for (unsigned t = 0; t < expanded->n; ++t) {
                  if ((int)t == idx_const || (int)t == idx_a)
                     continue;
                  lin_expr_add_term(folded, expanded->t[t]);
               }
               struct lin_term ft = {.coeff = f_coeff, .f = {f}, .n = 1};
               if (lin_expr_add_term(folded, ft) && folded->n < expanded->n)
                  *expanded = *folded;
            }

            if (expanded->n < c->n) {
               *c = *expanded;
               simplified = true;
               changed = true;
            }
         }
      }
      if (!changed)
         break;
   }

   return simplified;
}

static bool
term_has_factor(const struct lin_term *t, nir_scalar s, unsigned *out_idx)
{
   for (unsigned i = 0; i < t->n; ++i) {
      if (nir_scalar_equal(t->f[i], s)) {
         if (out_idx)
            *out_idx = i;
         return true;
      }
   }
   return false;
}

static void
split_expr_by_factor(const struct lin_expr *e, nir_scalar x,
                     struct lin_expr *inner, struct lin_expr *outer)
{
   inner->n = 0;
   outer->n = 0;
   for (unsigned i = 0; i < e->n; ++i) {
      unsigned pos;
      if (term_has_factor(&e->t[i], x, &pos)) {
         struct lin_term t = e->t[i];
         for (unsigned j = pos + 1; j < t.n; ++j)
            t.f[j - 1] = t.f[j];
         t.n--;
         lin_expr_add_term(inner, t);
      } else {
         lin_expr_add_term(outer, e->t[i]);
      }
   }
}

static unsigned
term_mul_ops(const struct lin_term *t)
{
   const bool need_coeff = (t->n == 0) ? false : (fabsf(t->coeff) != 1.0f);
   const unsigned factors = t->n + (need_coeff ? 1 : 0);
   return factors > 1 ? factors - 1 : 0;
}

/* Pick the non-constant factor appearing in the most terms (>= 2) of `e`. */
static bool
pick_best_shared_factor(const struct lin_expr *e, nir_scalar *out_f)
{
   nir_scalar best = {0};
   unsigned best_cnt = 1;
   unsigned best_cost = UINT32_MAX;

   for (unsigned i = 0; i < e->n; ++i) {
      for (unsigned j = 0; j < e->t[i].n; ++j) {
         nir_scalar cand = e->t[i].f[j];
         unsigned cnt = 0;
         for (unsigned k = 0; k < e->n; ++k) {
            if (term_has_factor(&e->t[k], cand, NULL))
               cnt++;
         }
         if (cnt < 2)
            continue;
         /* Tie-break equal-count factors by preferring a split whose `inner`
          * and `outer` have strictly fewer terms/multiplies (e.g. for
          * `a + t*c - t*a`, splitting by `t` gives `a + t*(c - a)` = 2 ops,
          * whereas splitting by `a` gives `t*c + a*(1 - t)` = 3 ops). */
         struct lin_expr inner, outer;
         split_expr_by_factor(e, cand, &inner, &outer);
         unsigned split_muls = 0;
         for (unsigned k = 0; k < inner.n; ++k)
            split_muls += term_mul_ops(&inner.t[k]);
         for (unsigned k = 0; k < outer.n; ++k)
            split_muls += term_mul_ops(&outer.t[k]);
         if (cnt > best_cnt ||
             (cnt == best_cnt && split_muls < best_cost) ||
             (cnt == best_cnt && split_muls == best_cost &&
              scalar_cmp(cand, best) < 0)) {
            best_cnt = cnt;
            best_cost = split_muls;
            best = cand;
         }
      }
   }

   if (best_cnt >= 2) {
      *out_f = best;
      return true;
   }
   return false;
}

/* Fused ALU cost of emitting `e` with recursive common-factor splitting. */
static unsigned
lin_expr_fused_cost(const struct lin_expr *e, unsigned depth)
{
   if (e->n == 0)
      return 0;
   if (e->n == 1)
      return term_mul_ops(&e->t[0]);

   nir_scalar f;
   if (depth < 6 && pick_best_shared_factor(e, &f)) {
      struct lin_expr inner, outer;
      split_expr_by_factor(e, f, &inner, &outer);
      const unsigned ci = lin_expr_fused_cost(&inner, depth + 1);
      const unsigned co = lin_expr_fused_cost(&outer, depth + 1);
      if (outer.n == 0)
         return ci + 1; /* f * inner */
      /* outer + f * inner fuses into one ffma. */
      return ci + co + 1;
   }

   /* Sum of unfactored terms: each product fuses into its fadd except the
    * first term (which pays its own mul cost). Put the cheapest-mul term
    * first so the heaviest product fuses. */
   unsigned total = 0;
   unsigned min_mul = UINT32_MAX;
   for (unsigned i = 0; i < e->n; ++i) {
      const unsigned m = term_mul_ops(&e->t[i]);
      if (m < min_mul)
         min_mul = m;
      total += (m > 0 ? m - 1 : 0);
   }
   /* First term cannot fuse its last multiply; remaining (n - 1) terms add. */
   if (min_mul > 0)
      total += 1;
   total += e->n - 1;
   return total;
}

static nir_def *
emit_term(nir_builder *b, const struct lin_term *t)
{
   if (t->n == 0)
      return nir_imm_float(b, t->coeff);

   nir_def *acc = nir_channel(b, t->f[0].def, t->f[0].comp);
   for (unsigned i = 1; i < t->n; ++i)
      acc = nir_fmul(b, acc, nir_channel(b, t->f[i].def, t->f[i].comp));

   if (fabsf(t->coeff) != 1.0f)
      acc = nir_fmul_imm(b, acc, t->coeff);
   else if (t->coeff < 0.0f)
      acc = nir_fneg(b, acc);

   return acc;
}

static nir_def *
emit_lin_expr(nir_builder *b, const struct lin_expr *e, unsigned depth)
{
   if (e->n == 0)
      return nir_imm_float(b, 0.0f);
   if (e->n == 1)
      return emit_term(b, &e->t[0]);

   nir_scalar f;
   if (depth < 6 && pick_best_shared_factor(e, &f)) {
      struct lin_expr inner, outer;
      split_expr_by_factor(e, f, &inner, &outer);
      nir_def *f_val = nir_channel(b, f.def, f.comp);
      nir_def *in_val = emit_lin_expr(b, &inner, depth + 1);
      if (outer.n == 0)
         return nir_fmul(b, f_val, in_val);
      nir_def *out_val = emit_lin_expr(b, &outer, depth + 1);
      return nir_ffma(b, f_val, in_val, out_val);
   }

   /* Emit lowest-multiply term first so subsequent products fuse into ffma. */
   unsigned first = 0;
   unsigned min_mul = term_mul_ops(&e->t[0]);
   for (unsigned i = 1; i < e->n; ++i) {
      const unsigned m = term_mul_ops(&e->t[i]);
      if (m < min_mul) {
         min_mul = m;
         first = i;
      }
   }

   nir_def *acc = emit_term(b, &e->t[first]);
   for (unsigned i = 0; i < e->n; ++i) {
      if (i == first)
         continue;
      const struct lin_term *t = &e->t[i];
      if (t->n >= 2) {
         nir_def *p = nir_channel(b, t->f[0].def, t->f[0].comp);
         for (unsigned k = 1; k + 1 < t->n; ++k)
            p = nir_fmul(b, p, nir_channel(b, t->f[k].def, t->f[k].comp));
         nir_def *last =
            nir_channel(b, t->f[t->n - 1].def, t->f[t->n - 1].comp);
         if (fabsf(t->coeff) != 1.0f)
            p = nir_fmul_imm(b, p, t->coeff);
         else if (t->coeff < 0.0f)
            p = nir_fneg(b, p);
         acc = nir_ffma(b, p, last, acc);
      } else if (t->n == 1 && fabsf(t->coeff) != 1.0f) {
         nir_def *v = nir_channel(b, t->f[0].def, t->f[0].comp);
         acc = nir_ffma(b, v, nir_imm_float(b, t->coeff), acc);
      } else {
         acc = nir_fadd(b, acc, emit_term(b, t));
      }
   }
   return acc;
}

/* If every term of `e` (for n >= 2) shares the exact same non-unit constant
 * magnitude `scale`, factor it out without any floating-point rounding so
 * `e` becomes `scale * e_unit` (e.g. pulling 1/255 out of a blend coefficient
 * once instead of multiplying every term by 1/255). */
static bool
extract_uniform_scale(struct lin_expr *e, float *out_scale)
{
   if (e->n < 2)
      return false;

   const float scale = fabsf(e->t[0].coeff);
   if (scale == 1.0f || scale == 0.0f || !isfinite(scale))
      return false;

   for (unsigned i = 1; i < e->n; ++i) {
      if (fabsf(e->t[i].coeff) != scale)
         return false;
   }

   for (unsigned i = 0; i < e->n; ++i)
      e->t[i].coeff = e->t[i].coeff < 0.0f ? -1.0f : 1.0f;

   *out_scale = scale;
   return true;
}

static bool
expr_has_bare_const_term(const struct lin_expr *e)
{
   for (unsigned i = 0; i < e->n; ++i) {
      if (e->t[i].n == 0)
         return true;
   }
   return false;
}

/* Phase 1: Try to factor a self-linear or partially self-linear expression
 * rooted at `root`. */
static bool
try_factor_self_linear(nir_builder *b, nir_alu_instr *root,
                       struct factor_blend_scratch **sc_slot)
{
   struct closed_dag dag;
   if (!collect_closed_dag(root, &dag))
      return false;

   if (!*sc_slot) {
      *sc_slot = malloc(sizeof(**sc_slot));
      if (!*sc_slot)
         return false;
   }
   struct factor_blend_scratch *sc = *sc_slot;

   if (!expand_dag_scalar(&dag, nir_get_scalar(&root->def, 0), &sc->e, 0, sc))
      return false;

   if (sc->e.n < 2) {
      /* Expansion alone collapsed the entire sum (e.g. a + b - a -> b). */
      b->cursor = nir_before_instr(&root->instr);
      nir_def *repl = emit_lin_expr(b, &sc->e, 0);
      nir_def_rewrite_uses(&root->def, repl);
      return true;
   }

   const unsigned orig_cost = dag_fused_cost(&dag);

   /* Collect unique non-constant factors appearing in >= 2 terms. */
   nir_scalar *cands = sc->cands;
   unsigned n_cands = 0;
   for (unsigned i = 0; i < sc->e.n; ++i) {
      for (unsigned j = 0; j < sc->e.t[i].n; ++j) {
         nir_scalar s = sc->e.t[i].f[j];
         bool dup = false;
         for (unsigned k = 0; k < n_cands; ++k) {
            if (nir_scalar_equal(cands[k], s)) {
               dup = true;
               break;
            }
         }
         if (!dup)
            cands[n_cands++] = s;
      }
   }

   bool found = false;
   nir_scalar best_x = {0};
   sc->best_inner.n = 0;
   sc->best_outer.n = 0;
   float best_scale = 1.0f;
   unsigned best_cost = UINT32_MAX;
   bool best_full = false;
   bool best_simp = false;

   for (unsigned i = 0; i < n_cands; ++i) {
      nir_scalar x = cands[i];
      unsigned cnt = 0;
      for (unsigned k = 0; k < sc->e.n; ++k) {
         if (term_has_factor(&sc->e.t[k], x, NULL))
            cnt++;
      }
      if (cnt < 2)
         continue;

      struct lin_expr *inner = &sc->inner;
      struct lin_expr *outer = &sc->outer;
      split_expr_by_factor(&sc->e, x, inner, outer);
      const bool full = (outer->n == 0);
      const bool has_unit = expr_has_bare_const_term(inner);
      const bool simp = simplify_coeff_expr(inner, sc);
      float scale = 1.0f;
      const bool has_scale = extract_uniform_scale(inner, &scale);

      /* Compute fused op cost of emitting x * (scale * inner) + outer. */
      unsigned new_cost;
      if (inner->n == 0) {
         new_cost = lin_expr_fused_cost(outer, 0);
      } else if (inner->n == 1 && inner->t[0].n == 0 &&
                 fabsf(inner->t[0].coeff) == 1.0f) {
         /* x * (+/-1) + outer */
         new_cost = full ? 0 : lin_expr_fused_cost(outer, 0) + 1;
      } else if (full) {
         new_cost = lin_expr_fused_cost(inner, 0) + (has_scale ? 1 : 0) + 1;
      } else {
         /* x * inner + outer: the product fuses into the outer fadd. */
         new_cost = lin_expr_fused_cost(inner, 0) + (has_scale ? 1 : 0) +
                    lin_expr_fused_cost(outer, 0) + 1;
      }

      bool accept = false;
      if (full) {
         /* Always accept strictly fewer fused ops, or equal ops when 1 - a
          * simplified or when lifting a unit-term blend variable out of a
          * multi-op tree so its coefficient can CSE across channels. */
         if (new_cost < orig_cost)
            accept = true;
         else if (new_cost == orig_cost && (simp || (has_unit && orig_cost >= 2)))
            accept = true;
      } else {
         /* Partial subset factoring (e.g. t1*(w1*(-a1)) + (w1 - v0) ->
          * w1*(1 - t1*a1) - v0): require unit term or simplification AND
          * strictly fewer ops (or equal ops with 1 - a simplification). */
         if (has_unit || simp) {
            if (new_cost < orig_cost || (new_cost == orig_cost && simp))
               accept = true;
         }
      }

      if (!accept)
         continue;

      bool better = !found;
      if (!better) {
         if (new_cost != best_cost)
            better = new_cost < best_cost;
         else if (full != best_full)
            better = full;
         else if (simp != best_simp)
            better = simp;
         else
            better = scalar_cmp(x, best_x) < 0;
      }

      if (better) {
         found = true;
         best_x = x;
         sc->best_inner = *inner;
         sc->best_outer = *outer;
         best_scale = scale;
         best_cost = new_cost;
         best_full = full;
         best_simp = simp;
      }
   }

   /* Also consider factoring a uniform non-unit constant scale out of the
    * entire sum (e.g. mix(a * 2^-24, b * 2^-24, t) -> (a + t * (b - a)) *
    * 2^-24, which drops 4 fused ops down to 3). */
   {
      struct lin_expr *unit = &sc->unit;
      *unit = sc->e;
      float scale = 1.0f;
      if (extract_uniform_scale(unit, &scale)) {
         simplify_coeff_expr(unit, sc);
         const unsigned unit_cost = lin_expr_fused_cost(unit, 0) + 1;
         if (unit_cost < orig_cost && (!found || unit_cost < best_cost)) {
            b->cursor = nir_before_instr(&root->instr);
            nir_def *u_val = emit_lin_expr(b, unit, 0);
            nir_def *repl = nir_fmul_imm(b, u_val, scale);
            nir_def_rewrite_uses(&root->def, repl);
            return true;
         }
      }
   }

   if (!found)
      return false;

   b->cursor = nir_before_instr(&root->instr);

   /* Also check nir_op_ffma for product-plus-outer emission: when outer is
    * present, keep x * c_val as a separate fmul so Phase 2 can still peel
    * x * c_val if `root` feeds a canonical mix; if outer is absent, emit
    * x * c_val directly. */
   nir_def *x_val = nir_channel(b, best_x.def, best_x.comp);
   nir_def *prod = NULL;
   if (sc->best_inner.n == 0) {
      prod = NULL;
   } else if (sc->best_inner.n == 1 && sc->best_inner.t[0].n == 0 &&
              fabsf(sc->best_inner.t[0].coeff) == 1.0f) {
      prod = sc->best_inner.t[0].coeff < 0.0f ? nir_fneg(b, x_val) : x_val;
   } else {
      nir_def *c_val = emit_lin_expr(b, &sc->best_inner, 0);
      if (best_scale != 1.0f)
         c_val = nir_fmul_imm(b, c_val, best_scale);
      prod = nir_fmul(b, x_val, c_val);
   }

   nir_def *repl;
   if (sc->best_outer.n == 0) {
      repl = prod ? prod : nir_imm_float(b, 0.0f);
   } else {
      nir_def *out_val = emit_lin_expr(b, &sc->best_outer, 0);
      repl = prod ? nir_fadd(b, prod, out_val) : out_val;
   }

   nir_def_rewrite_uses(&root->def, repl);
   return true;
}

static bool
opt_self_linear_impl(nir_function_impl *impl)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   struct factor_blend_scratch *sc = NULL;

   nir_index_ssa_defs(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = fast_f32_alu(&nir_instr_as_alu(instr)->def);
         if (!alu || !is_sum_op(alu->op))
            continue;
         if (list_is_empty(&alu->def.uses))
            continue;
         if (try_factor_self_linear(&b, alu, &sc))
            progress = true;
      }
   }

   free(sc);
   return progress;
}

/* =========================================================================
 * Phase 2: Shared-Weight Linear Blend Collapse
 * ========================================================================= */

struct mix_arm {
   nir_scalar data;
   nir_scalar weights[MAX_ARM_FACTORS];
   unsigned n_weights;
   unsigned peeled_muls;
   bool neg;
};

struct mix_cand {
   nir_alu_instr *root;
   nir_scalar t;
   struct mix_arm a0;
   struct mix_arm a1;
};

static nir_scalar
strip_fneg(nir_scalar s, bool *neg)
{
   nir_alu_instr *alu;
   while ((alu = fast_f32_alu(s.def)) && alu->op == nir_op_fneg) {
      *neg = !(*neg);
      s = alu_src_scalar(alu, 0);
   }
   return s;
}

static bool
def_used_only_by_pair(nir_def *def, const nir_instr *u0, const nir_instr *u1)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      const nir_instr *ui = nir_src_use_instr(use);
      if (ui == u0 || ui == u1)
         continue;
      /* Allow an fneg whose sole use is u0 or u1. */
      if (ui->type == nir_instr_type_alu &&
          nir_instr_as_alu(ui)->op == nir_op_fneg) {
         const nir_alu_instr *neg = nir_instr_as_alu(ui);
         bool ok = true;
         nir_foreach_use_including_if(nuse, &neg->def) {
            if (nir_src_is_if(nuse) ||
                (nir_src_use_instr(nuse) != u0 &&
                 nir_src_use_instr(nuse) != u1)) {
               ok = false;
               break;
            }
         }
         if (ok)
            continue;
      }
      return false;
   }
   return true;
}

static unsigned
scalar_use_count(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return UINT32_MAX;
   unsigned cnt = 0;
   nir_foreach_use_including_if(use, s.def) {
      (void)use;
      cnt++;
   }
   return cnt;
}

/* Peel a closed chain of fast-math fmul instructions feeding a mix arm into
 * a list of leaf factors, plus a sign and peeled-multiply count. Returns false
 * if the list is too short for all of them. */
static bool
peel_arm_factors(nir_scalar v, bool v_dead, nir_block *block,
                 nir_scalar *factors, unsigned *n_factors,
                 unsigned *peeled_muls, bool *neg)
{
   v = strip_fneg(v, neg);

   nir_alu_instr *alu = fast_f32_alu(v.def);
   if (v_dead && alu && alu->op == nir_op_fmul && alu->instr.block == block &&
       *n_factors + 2 <= MAX_ARM_FACTORS) {
      (*peeled_muls)++;
      nir_scalar s0 = alu_src_scalar(alu, 0);
      nir_scalar s1 = alu_src_scalar(alu, 1);
      bool d0 = !nir_scalar_is_const(s0) &&
                def_used_only_by_pair(s0.def, &alu->instr, NULL);
      bool d1 = !nir_scalar_is_const(s1) &&
                def_used_only_by_pair(s1.def, &alu->instr, NULL);
      return peel_arm_factors(s0, d0, block, factors, n_factors, peeled_muls,
                              neg) &&
             peel_arm_factors(s1, d1, block, factors, n_factors, peeled_muls,
                              neg);
   }

   if (*n_factors >= MAX_ARM_FACTORS)
      return false;

   factors[(*n_factors)++] = v;
   return true;
}

/* Split peeled factors of one arm into a single data leaf and sorted weight
 * factors (constants and multi-use values). */
static bool
classify_arm(nir_scalar v, bool v_dead, nir_block *block, struct mix_arm *arm)
{
   nir_scalar factors[MAX_ARM_FACTORS];
   unsigned n = 0;
   arm->peeled_muls = 0;
   arm->neg = false;
   if (!peel_arm_factors(v, v_dead, block, factors, &n, &arm->peeled_muls,
                         &arm->neg))
      return false;

   if (n == 0)
      return false;

   if (n == 1) {
      if (nir_scalar_is_const(factors[0]))
         return false;
      arm->data = factors[0];
      arm->n_weights = 0;
      return true;
   }

   /* Pick the non-constant factor with the fewest uses as the channel data
    * leaf (preferring a unique single-use value like u2f32(byte)). */
   int data_idx = -1;
   unsigned min_uses = UINT32_MAX;
   for (unsigned i = 0; i < n; ++i) {
      if (nir_scalar_is_const(factors[i])) {
         const float cv = nir_scalar_as_float(factors[i]);
         if (!isfinite(cv) || cv == 0.0f)
            return false;
         continue;
      }
      const unsigned u = scalar_use_count(factors[i]);
      if (data_idx < 0 || u < min_uses ||
          (u == min_uses && factors[i].def->index > factors[data_idx].def->index)) {
         min_uses = u;
         data_idx = (int)i;
      }
   }

   if (data_idx < 0)
      return false;

   arm->data = factors[data_idx];
   arm->n_weights = 0;
   for (unsigned i = 0; i < n; ++i) {
      if ((int)i == data_idx)
         continue;
      arm->weights[arm->n_weights++] = factors[i];
   }
   sort_scalars(arm->weights, arm->n_weights);
   return true;
}

/* Match canonical mix(v0, v1, t) = v0 + t * (v1 - v0) (fadd/fmul or ffma). */
static bool
match_canonical_mix(nir_alu_instr *root, nir_scalar *out_v0, nir_scalar *out_v1,
                    nir_scalar *out_t, const nir_instr **out_diff,
                    const nir_instr **out_mul)
{
   nir_scalar base;
   nir_scalar prod_a, prod_b;
   bool prod_neg = false;
   const nir_instr *mul_instr = NULL;

   if (root->op == nir_op_ffma) {
      prod_a = alu_src_scalar(root, 0);
      prod_b = alu_src_scalar(root, 1);
      base = alu_src_scalar(root, 2);
   } else if (root->op == nir_op_fadd || root->op == nir_op_fsub) {
      bool found = false;
      for (unsigned side = 0; side < 2 && !found; ++side) {
         nir_scalar p = alu_src_scalar(root, side);
         bool pneg = (root->op == nir_op_fsub && side == 1);
         p = strip_fneg(p, &pneg);
         nir_alu_instr *pmul = fast_f32_alu(p.def);
         if (!pmul || pmul->op != nir_op_fmul ||
             pmul->instr.block != root->instr.block ||
             !def_used_only_by_pair(&pmul->def, &root->instr, NULL))
            continue;
         nir_scalar cand_base = alu_src_scalar(root, 1 - side);
         if (root->op == nir_op_fsub && side == 0)
            continue; /* would be prod - base, not base + prod */
         base = cand_base;
         prod_a = alu_src_scalar(pmul, 0);
         prod_b = alu_src_scalar(pmul, 1);
         prod_neg = pneg;
         mul_instr = &pmul->instr;
         found = true;
      }
      if (!found)
         return false;
   } else {
      return false;
   }

   bool base_neg = false;
   nir_scalar base_stripped = strip_fneg(base, &base_neg);
   if (nir_scalar_is_const(base_stripped))
      return false;

   /* One of (prod_a, prod_b) must be diff = +/- (v1 - base), used only here. */
   const nir_instr *diff_user = mul_instr ? mul_instr : &root->instr;
   for (unsigned side = 0; side < 2; ++side) {
      nir_scalar cand_d = side == 0 ? prod_a : prod_b;
      nir_scalar cand_t = side == 0 ? prod_b : prod_a;
      bool dneg = prod_neg;
      cand_d = strip_fneg(cand_d, &dneg);

      nir_alu_instr *dalu = fast_f32_alu(cand_d.def);
      if (!dalu || (dalu->op != nir_op_fadd && dalu->op != nir_op_fsub) ||
          dalu->instr.block != root->instr.block ||
          !def_used_only_by_pair(&dalu->def, diff_user, NULL))
         continue;

      /* diff = s0 (+/-) s1. If !dneg we need diff == v1 - base; if dneg we
       * need diff == base - v1. */
      for (unsigned k = 0; k < 2; ++k) {
         nir_scalar sb = alu_src_scalar(dalu, k);
         nir_scalar sv = alu_src_scalar(dalu, 1 - k);
         bool sb_neg = (dalu->op == nir_op_fsub && k == 1);
         bool sv_neg = (dalu->op == nir_op_fsub && k == 0);
         sb = strip_fneg(sb, &sb_neg);
         if (!nir_scalar_equal(sb, base_stripped))
            continue;
         /* Required sign of base inside diff:
          * !dneg => base must appear negated relative to `base` (sb_neg != base_neg)
          *  dneg => base must appear with same sign as `base` (sb_neg == base_neg) */
         const bool want_sb_neg = dneg ? base_neg : !base_neg;
         if (sb_neg != want_sb_neg)
            continue;
         /* v1's effective sign is sv_neg XOR dneg. Reject if v1 ends up negated
          * relative to raw sv when sv is fsub operand? strip_fneg handles signs
          * cleanly if we only accept !sv_neg || !dneg: wait, handle any sign via
          * neg flag on v1! For simplicity and exactness, require sv_neg == dneg
          * so v1 == +sv (standard mix(v0, v1, t)). */
         if (sv_neg != dneg)
            continue;
         if (nir_scalar_is_const(cand_t))
            continue;

         *out_v0 = base;
         *out_v1 = sv;
         *out_t = cand_t;
         *out_diff = &dalu->instr;
         *out_mul = mul_instr;
         return true;
      }
   }

   return false;
}

static bool
mix_sig_equal(const struct mix_cand *a, const struct mix_cand *b)
{
   if (!nir_scalar_equal(a->t, b->t) || a->a0.neg != b->a0.neg ||
       a->a1.neg != b->a1.neg || a->a0.n_weights != b->a0.n_weights ||
       a->a1.n_weights != b->a1.n_weights)
      return false;
   for (unsigned i = 0; i < a->a0.n_weights; ++i) {
      if (!nir_scalar_equal(a->a0.weights[i], b->a0.weights[i]))
         return false;
   }
   for (unsigned i = 0; i < a->a1.n_weights; ++i) {
      if (!nir_scalar_equal(a->a1.weights[i], b->a1.weights[i]))
         return false;
   }
   return true;
}

static nir_def *
emit_scalar_val(nir_builder *b, nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return nir_imm_float(b, nir_scalar_as_float(s));
   return nir_channel(b, s.def, s.comp);
}

static bool
emit_shared_mix_group(nir_builder *b, struct mix_cand *const *grp, unsigned n)
{
   if (n < 2)
      return false;

   /* Find nearest common dominator of all mixes in the group and check whether
    * at least one mix executes directly in `ncd` (zero speculation). Skip
    * groups containing unreachable blocks (nir_dominance_lca ignores them). */
   for (unsigned i = 0; i < n; ++i) {
      if (!nir_block_is_reachable(grp[i]->root->instr.block))
         return false;
   }

   nir_block *ncd = grp[0]->root->instr.block;
   for (unsigned i = 1; i < n; ++i)
      ncd = nir_dominance_lca(ncd, grp[i]->root->instr.block);
   if (!ncd)
      return false;

   const struct mix_cand *rep = NULL;
   for (unsigned i = 0; i < n; ++i) {
      if (grp[i]->root->instr.block == ncd) {
         if (!rep || grp[i]->root->instr.index < rep->root->instr.index)
            rep = grp[i];
      }
   }
   if (!rep)
      return false;

   /* Verify no candidate's data leaf or weight is another candidate's root
    * inside this group (disjoint parallel channels). */
   for (unsigned i = 0; i < n; ++i) {
      for (unsigned j = 0; j < n; ++j) {
         nir_def *rj = &grp[j]->root->def;
         if (grp[i]->a0.data.def == rj || grp[i]->a1.data.def == rj ||
             grp[i]->t.def == rj)
            return false;
         for (unsigned k = 0; k < grp[i]->a0.n_weights; ++k) {
            if (grp[i]->a0.weights[k].def == rj)
               return false;
         }
         for (unsigned k = 0; k < grp[i]->a1.n_weights; ++k) {
            if (grp[i]->a1.weights[k].def == rj)
               return false;
         }
      }
   }

   /* Verify every non-constant SSA weight (and t) dominates `rep->root`
    * (strictly earlier instruction if in `ncd`). */
   {
      nir_scalar inputs[2 * MAX_ARM_FACTORS + 1];
      unsigned n_in = 0;
      inputs[n_in++] = rep->t;
      for (unsigned k = 0; k < rep->a0.n_weights; ++k)
         inputs[n_in++] = rep->a0.weights[k];
      for (unsigned k = 0; k < rep->a1.n_weights; ++k)
         inputs[n_in++] = rep->a1.weights[k];
      for (unsigned k = 0; k < n_in; ++k) {
         if (nir_scalar_is_const(inputs[k]))
            continue;
         nir_instr *def_i = nir_def_instr(inputs[k].def);
         if (!nir_block_dominates(def_i->block, ncd))
            return false;
         if (def_i->block == ncd && def_i->index >= rep->root->instr.index)
            return false;
      }
   }

   /* Partition weights into common factors (shared by both arms, e.g. 1/255)
    * and arm-specific factors. Use `rep` (the earliest mix in `ncd`) so every
    * non-constant SSA weight is guaranteed to dominate `rep->root`. */
   nir_scalar common[MAX_ARM_FACTORS];
   unsigned n_common = 0;
   bool used1[MAX_ARM_FACTORS] = {false};
   nir_scalar rem0[MAX_ARM_FACTORS];
   unsigned n_rem0 = 0;
   nir_scalar rem1[MAX_ARM_FACTORS];
   unsigned n_rem1 = 0;

   for (unsigned i = 0; i < rep->a0.n_weights; ++i) {
      bool matched = false;
      for (unsigned j = 0; j < rep->a1.n_weights; ++j) {
         if (!used1[j] &&
             nir_scalar_equal(rep->a0.weights[i], rep->a1.weights[j])) {
            used1[j] = true;
            common[n_common++] = rep->a0.weights[i];
            matched = true;
            break;
         }
      }
      if (!matched)
         rem0[n_rem0++] = rep->a0.weights[i];
   }
   for (unsigned j = 0; j < rep->a1.n_weights; ++j) {
      if (!used1[j])
         rem1[n_rem1++] = rep->a1.weights[j];
   }

   /* Exact fused op cost comparison:
    * Before: each mix costs 2 (fsub + ffma) + peeled_muls_0 + peeled_muls_1.
    * After:
    *   - With common factor(s) S:
    *       S = product(common)          (n_common - 1 muls)
    *       base1 = S * t                (1 fmul)
    *       base0 = S - base1            (1 fadd)
    *     Total base = n_common + 1 ops.
    *   - Without common factors:
    *       base1 = t                    (0 ops)
    *       base0 = 1.0 - t              (1 fadd)
    *     Total base = 1 op.
    *   - K0 = base0 * prod(rem0)        (n_rem0 muls)
    *   - K1 = base1 * prod(rem1)        (n_rem1 muls)
    *   - Per channel: x0 * K0 + x1 * K1 (2 fused ops: fmul + ffma)
    */
   unsigned before_ops = 0;
   for (unsigned i = 0; i < n; ++i)
      before_ops += 2 + grp[i]->a0.peeled_muls + grp[i]->a1.peeled_muls;

   const unsigned base_ops = n_common > 0 ? (n_common + 1) : 1;
   const unsigned setup_ops = base_ops + n_rem0 + n_rem1;
   const unsigned after_ops = setup_ops + 2 * n;

   if (after_ops >= before_ops)
      return false;

   /* Emit K0, K1 once before the earliest mix in ncd. */
   b->cursor = nir_before_instr(&rep->root->instr);

   nir_def *t_val = emit_scalar_val(b, rep->t);
   nir_def *base0, *base1;

   if (n_common > 0) {
      nir_def *s_val = emit_scalar_val(b, common[0]);
      for (unsigned i = 1; i < n_common; ++i)
         s_val = nir_fmul(b, s_val, emit_scalar_val(b, common[i]));
      base1 = nir_fmul(b, s_val, t_val);
      base0 = nir_fadd(b, s_val, nir_fneg(b, base1));
   } else {
      base1 = t_val;
      base0 = nir_fadd(b, nir_imm_float(b, 1.0f), nir_fneg(b, t_val));
   }

   nir_def *k0 = base0;
   for (unsigned i = 0; i < n_rem0; ++i)
      k0 = nir_fmul(b, k0, emit_scalar_val(b, rem0[i]));
   if (rep->a0.neg)
      k0 = nir_fneg(b, k0);

   nir_def *k1 = base1;
   for (unsigned i = 0; i < n_rem1; ++i)
      k1 = nir_fmul(b, k1, emit_scalar_val(b, rem1[i]));
   if (rep->a1.neg)
      k1 = nir_fneg(b, k1);

   for (unsigned i = 0; i < n; ++i) {
      b->cursor = nir_before_instr(&grp[i]->root->instr);
      nir_def *x0 = emit_scalar_val(b, grp[i]->a0.data);
      nir_def *x1 = emit_scalar_val(b, grp[i]->a1.data);
      nir_def *p0 = nir_fmul(b, x0, k0);
      nir_def *res = nir_ffma(b, x1, k1, p0);
      nir_def_rewrite_uses(&grp[i]->root->def, res);
   }

   return true;
}

static bool
opt_shared_mix_impl(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_dominance_lca |
                                 nir_metadata_instr_index);
   nir_index_ssa_defs(impl);

   struct util_dynarray cands;
   util_dynarray_init(&cands, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = fast_f32_alu(&nir_instr_as_alu(instr)->def);
         if (!alu || !is_sum_op(alu->op) || list_is_empty(&alu->def.uses))
            continue;

         nir_scalar v0, v1, t;
         const nir_instr *diff_instr = NULL, *mul_instr = NULL;
         if (!match_canonical_mix(alu, &v0, &v1, &t, &diff_instr, &mul_instr))
            continue;

         bool v0_neg = false, v1_neg = false;
         nir_scalar v0_s = strip_fneg(v0, &v0_neg);
         nir_scalar v1_s = strip_fneg(v1, &v1_neg);

         bool v0_dead = !nir_scalar_is_const(v0_s) &&
                        def_used_only_by_pair(v0_s.def, &alu->instr, diff_instr);
         bool v1_dead = !nir_scalar_is_const(v1_s) &&
                        def_used_only_by_pair(v1_s.def, diff_instr, NULL);

         struct mix_cand c = {.root = alu, .t = t};
         if (!classify_arm(v0, v0_dead, block, &c.a0) ||
             !classify_arm(v1, v1_dead, block, &c.a1))
            continue;

         if (c.a0.peeled_muls == 0 && c.a1.peeled_muls == 0)
            continue;

         util_dynarray_append(&cands, c);
      }
   }

   const unsigned n_cands = util_dynarray_num_elements(&cands, struct mix_cand);
   if (n_cands < 2) {
      util_dynarray_fini(&cands);
      return false;
   }

   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   struct mix_cand *arr = cands.data;
   bool *visited = calloc(n_cands, sizeof(bool));
   struct mix_cand **grp = malloc(n_cands * sizeof(*grp));

   for (unsigned i = 0; i < n_cands; ++i) {
      if (visited[i])
         continue;
      visited[i] = true;

      unsigned g_len = 0;
      grp[g_len++] = &arr[i];
      for (unsigned j = i + 1; j < n_cands; ++j) {
         if (!visited[j] && mix_sig_equal(&arr[i], &arr[j])) {
            visited[j] = true;
            grp[g_len++] = &arr[j];
         }
      }

      if (g_len < 2)
         continue;

      if (emit_shared_mix_group(&b, grp, g_len)) {
         progress = true;
      } else {
         /* Fall back to per-block subgroups so we never speculate across
          * disjoint branches when ncd has no mix of its own. */
         bool *bvis = calloc(g_len, sizeof(bool));
         struct mix_cand **sub = malloc(g_len * sizeof(*sub));
         for (unsigned x = 0; x < g_len; ++x) {
            if (bvis[x])
               continue;
            bvis[x] = true;
            unsigned s_len = 0;
            sub[s_len++] = grp[x];
            for (unsigned y = x + 1; y < g_len; ++y) {
               if (!bvis[y] &&
                   grp[y]->root->instr.block == grp[x]->root->instr.block) {
                  bvis[y] = true;
                  sub[s_len++] = grp[y];
               }
            }
            if (s_len >= 2 && emit_shared_mix_group(&b, sub, s_len))
               progress = true;
         }
         free(sub);
         free(bvis);
      }
   }

   free(grp);
   free(visited);
   util_dynarray_fini(&cands);
   return progress;
}

bool
agx_nir_opt_factor_blends(nir_shader *shader)
{
   bool phase1 = false;
   nir_foreach_function_impl(impl, shader) {
      if (opt_self_linear_impl(impl)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         phase1 = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   if (phase1) {
      /* CSE/DCE merges identical per-blend coefficients across blocks so
       * Phase 2 recognizes shared weight signatures across channels. */
      nir_opt_constant_folding(shader);
      nir_opt_copy_prop(shader);
      nir_opt_cse(shader);
      nir_opt_dce(shader);
   }

   bool phase2 = false;
   nir_foreach_function_impl(impl, shader) {
      if (opt_shared_mix_impl(impl)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         phase2 = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return phase1 || phase2;
}
