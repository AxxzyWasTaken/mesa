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
 * This is exact. It does not rely on any float controls. A comparison that takes
 * over a test for NaN gets the float controls of that test.
 */

#define MAX_CONDITIONS 48

enum condition_type {
   CONDITION_OTHER,
   CONDITION_NOT_NAN, /* x[0] is not NaN. */
   CONDITION_NOT_INF, /* x[0] is not an infinity, but may be NaN. */
   CONDITION_ORDERED, /* Implies that x[0] and x[1] are not NaN. */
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
   } else if (!c->neg) {
      c->type = CONDITION_ORDERED;
   }
}

static nir_op
tree_op(bool neg)
{
   return neg ? nir_op_ior : nir_op_iand;
}

/* reserve is the number of conditions that the callers still have to add. */
static void
add_conditions(struct conjunction *conj, nir_alu_instr *user, unsigned src,
               bool neg, unsigned reserve)
{
   nir_scalar s =
      nir_get_scalar(user->src[src].src.ssa, user->src[src].swizzle[0]);
   nir_alu_instr *alu = nir_def_as_alu_or_null(s.def);

   if (alu && s.def->num_components == 1 && list_is_singular(&s.def->uses)) {
      if (alu->op == nir_op_inot) {
         add_conditions(conj, alu, 0, !neg, reserve);
         return;
      } else if (alu->op == tree_op(neg) &&
                 conj->n + reserve + 2 <= MAX_CONDITIONS) {
         add_conditions(conj, alu, 0, neg, reserve + 1);
         add_conditions(conj, alu, 1, neg, reserve);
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
is_interior(nir_alu_instr *alu)
{
   bool neg = alu->op == nir_op_ior;
   nir_def *def = &alu->def;

   while (list_is_singular(&def->uses)) {
      nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));
      if (user->def.num_components != 1)
         return false;
      if (user->op == tree_op(neg))
         return true;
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
   if (c->neg)
      def = nir_inot(b, def);
   nir_src_rewrite(&c->user->src[c->src].src, def);
   c->user->src[c->src].swizzle[0] = 0;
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
             (c->type == CONDITION_ORDERED || c->type == CONDITION_NOT_NAN) &&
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
         inf->type = CONDITION_ORDERED;
         inf->x[1] = inf->x[0];
      }

      b->cursor = nir_before_instr(&nan->user->instr);
      replace_condition(b, nan, nir_imm_true(b));
      nan->type = CONDITION_OTHER;
      progress = true;
   }

   return progress;
}

static bool
opt_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_iand && alu->op != nir_op_ior) ||
       alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       is_interior(alu))
      return false;

   struct conjunction conj;
   conj.n = 0;
   add_conditions(&conj, alu, 0, alu->op == nir_op_ior, 1);
   add_conditions(&conj, alu, 1, alu->op == nir_op_ior, 0);
   return opt_conjunction(b, &conj);
}

bool
agx_nir_opt_finite_checks(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, opt_instr, nir_metadata_control_flow,
                              NULL);
}
