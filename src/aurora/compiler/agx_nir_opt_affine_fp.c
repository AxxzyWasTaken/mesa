/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

static inline bool
is_fast_f32_alu(const nir_alu_instr *alu)
{
   return alu->def.num_components == 1 && alu->def.bit_size == 32 &&
          alu->fp_math_ctrl == nir_fp_fast_math;
}

static bool
scalar_lt(nir_scalar a, nir_scalar b)
{
   if (a.def->index != b.def->index)
      return a.def->index < b.def->index;
   return a.comp < b.comp;
}

static void
sort_scalars(nir_scalar *arr, unsigned n)
{
   for (unsigned i = 1; i < n; i++) {
      nir_scalar key = arr[i];
      unsigned j = i;
      while (j > 0 && scalar_lt(key, arr[j - 1])) {
         arr[j] = arr[j - 1];
         j--;
      }
      arr[j] = key;
   }
}

/* --------------------------------------------------------------------------
 * 1. Reciprocal of product reuse: frcp(a * b) -> frcp(a) * frcp(b) when both
 *    frcp(a) and frcp(b) already exist and dominate the instruction.
 * -------------------------------------------------------------------------- */

struct rcp_record {
   nir_scalar src;
   nir_def *rcp_def;
};

static nir_def *
find_dominating_rcp(const struct rcp_record *recs, unsigned count,
                    nir_scalar target_src, const nir_instr *user_instr)
{
   for (unsigned i = 0; i < count; i++) {
      if (nir_scalar_equal(recs[i].src, target_src) &&
          nir_block_dominates(nir_def_instr(recs[i].rcp_def)->block,
                              user_instr->block))
         return recs[i].rcp_def;
   }
   return NULL;
}

static bool
opt_rcp_product(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   unsigned cap = 32, count = 0;
   struct rcp_record *recs = malloc(cap * sizeof(*recs));
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_frcp || !is_fast_f32_alu(alu))
            continue;

         nir_scalar s = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_def *rcp_def = &alu->def;

         if (count >= 2 && nir_scalar_is_alu(s) &&
             nir_scalar_alu_op(s) == nir_op_fmul) {
            nir_alu_instr *mul = nir_def_as_alu(s.def);
            if (is_fast_f32_alu(mul)) {
               nir_scalar a =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               nir_scalar b_s =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));

               /* recs[0..count-1] strictly precede instr in NIR forward order. */
               nir_def *ra = find_dominating_rcp(recs, count, a, instr);
               nir_def *rb = find_dominating_rcp(recs, count, b_s, instr);
               if (ra && rb) {
                  b.cursor = nir_before_instr(instr);
                  b.fp_math_ctrl = nir_fp_fast_math;
                  rcp_def = nir_fmul(&b, ra, rb);
                  nir_def_replace(&alu->def, rcp_def);
                  progress = true;
               }
            }
         }

         if (count == cap) {
            cap *= 2;
            recs = realloc(recs, cap * sizeof(*recs));
         }
         recs[count++] = (struct rcp_record){
            .src = s,
            .rcp_def = rcp_def,
         };
      }
   }

   free(recs);
   return progress;
}

/* --------------------------------------------------------------------------
 * 2. Linear combination cancellation: expand bounded fast-math fadd/fsub/fneg/
 *    fmul/ffma trees into sum_k (coeff_k * prod(vars_k)), cancel exact zeros
 *    in double precision, and replace when strictly simpler (<= 1-2 ops).
 * -------------------------------------------------------------------------- */

#define LIN_MAX_VARS   3
#define LIN_MAX_TERMS  16
#define LIN_MAX_DEPTH  8
#define LIN_MAX_VISITS 48

struct lin_term {
   nir_scalar vars[LIN_MAX_VARS];
   unsigned nvars;
   double coeff;
};

struct lin_poly {
   struct lin_term terms[LIN_MAX_TERMS];
   unsigned nterms;
   unsigned visits;
   unsigned cancelled;
   unsigned single_use_ops;
   bool overflow;
};

static bool
lin_add_term(struct lin_poly *p, const nir_scalar *vars, unsigned nvars,
             double coeff)
{
   if (coeff == 0.0)
      return true;
   if (nvars > LIN_MAX_VARS) {
      p->overflow = true;
      return false;
   }

   nir_scalar sorted[LIN_MAX_VARS];
   for (unsigned i = 0; i < nvars; i++)
      sorted[i] = vars[i];
   sort_scalars(sorted, nvars);

   for (unsigned i = 0; i < p->nterms; i++) {
      if (p->terms[i].nvars != nvars)
         continue;
      bool match = true;
      for (unsigned k = 0; k < nvars; k++) {
         if (!nir_scalar_equal(p->terms[i].vars[k], sorted[k])) {
            match = false;
            break;
         }
      }
      if (match) {
         double prev = p->terms[i].coeff;
         double next = prev + coeff;
         p->terms[i].coeff = next;
         if (prev != 0.0 && next == 0.0)
            p->cancelled++;
         return true;
      }
   }

   if (p->nterms >= LIN_MAX_TERMS) {
      p->overflow = true;
      return false;
   }

   struct lin_term *t = &p->terms[p->nterms++];
   t->nvars = nvars;
   for (unsigned i = 0; i < nvars; i++)
      t->vars[i] = sorted[i];
   t->coeff = coeff;
   return true;
}

/* True when `s` is (or wraps via fneg/fmul) a fast-math additive tree. */
static bool
scalar_is_additive_tree(nir_scalar s, unsigned depth,
                        const nir_block *block_limit)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   if (block_limit && nir_def_instr(s.def)->block != block_limit)
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (!is_fast_f32_alu(alu))
      return false;
   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_ffma:
      return true;
   case nir_op_fneg:
      return depth > 0 &&
             scalar_is_additive_tree(nir_scalar_chase_alu_src(s, 0), depth - 1,
                                     block_limit);
   case nir_op_fmul:
      if (depth == 0)
         return false;
      return scalar_is_additive_tree(nir_scalar_chase_alu_src(s, 0), depth - 1,
                                     block_limit) ||
             scalar_is_additive_tree(nir_scalar_chase_alu_src(s, 1), depth - 1,
                                     block_limit);
   default:
      return false;
   }
}

static bool
lin_expand(struct lin_poly *p, nir_scalar s, double scale,
           const nir_scalar *extra, unsigned nextra, unsigned depth,
           bool is_root, const nir_block *block_limit)
{
   if (p->overflow)
      return false;
   if (++p->visits > LIN_MAX_VISITS) {
      p->overflow = true;
      return false;
   }

   s = nir_scalar_chase_movs(s);

   if (nir_scalar_is_const(s)) {
      double c = nir_scalar_as_float(s);
      if (!isfinite(c)) {
         p->overflow = true;
         return false;
      }
      return lin_add_term(p, extra, nextra, scale * c);
   }

   if (depth > 0 && nir_scalar_is_alu(s) &&
       (!block_limit || nir_def_instr(s.def)->block == block_limit)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      if (is_fast_f32_alu(alu)) {
         bool count_single = is_root || list_is_singular(&alu->def.uses);
         switch (alu->op) {
         case nir_op_fneg:
            return lin_expand(p, nir_scalar_chase_alu_src(s, 0), -scale, extra,
                              nextra, depth, false, block_limit);

         case nir_op_fadd:
            if (count_single)
               p->single_use_ops++;
            return lin_expand(p, nir_scalar_chase_alu_src(s, 0), scale, extra,
                              nextra, depth - 1, false, block_limit) &&
                   lin_expand(p, nir_scalar_chase_alu_src(s, 1), scale, extra,
                              nextra, depth - 1, false, block_limit);

         case nir_op_fsub:
            if (count_single)
               p->single_use_ops++;
            return lin_expand(p, nir_scalar_chase_alu_src(s, 0), scale, extra,
                              nextra, depth - 1, false, block_limit) &&
                   lin_expand(p, nir_scalar_chase_alu_src(s, 1), -scale, extra,
                              nextra, depth - 1, false, block_limit);

         case nir_op_fmul: {
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (nir_scalar_is_const(a)) {
               double c = nir_scalar_as_float(a);
               if (!isfinite(c)) {
                  p->overflow = true;
                  return false;
               }
               if (count_single)
                  p->single_use_ops++;
               return lin_expand(p, b, scale * c, extra, nextra, depth - 1,
                                 false, block_limit);
            }
            if (nir_scalar_is_const(b)) {
               double c = nir_scalar_as_float(b);
               if (!isfinite(c)) {
                  p->overflow = true;
                  return false;
               }
               if (count_single)
                  p->single_use_ops++;
               return lin_expand(p, a, scale * c, extra, nextra, depth - 1,
                                 false, block_limit);
            }
            /* Distribute symbolic factor when one side is an additive tree,
             * keeping total symbolic factors per term <= LIN_MAX_VARS. */
            if (nextra < LIN_MAX_VARS) {
               bool a_lin = scalar_is_additive_tree(a, 3, block_limit);
               bool b_lin = scalar_is_additive_tree(b, 3, block_limit);
               if (a_lin || b_lin) {
                  nir_scalar push = (a_lin && !b_lin) ? b :
                                    (b_lin && !a_lin) ? a : b;
                  nir_scalar exp_side = (a_lin && !b_lin) ? a :
                                        (b_lin && !a_lin) ? b : a;
                  /* If push itself is fmul(c, y) or fneg(y), peel it cleanly. */
                  double pscale = scale;
                  while (nir_scalar_is_alu(push) &&
                         nir_scalar_alu_op(push) == nir_op_fneg &&
                         is_fast_f32_alu(nir_def_as_alu(push.def))) {
                     pscale = -pscale;
                     push = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(push, 0));
                  }
                  nir_scalar new_extra[LIN_MAX_VARS];
                  unsigned new_n = nextra;
                  for (unsigned i = 0; i < nextra; i++)
                     new_extra[i] = extra[i];
                  if (nir_scalar_is_alu(push) &&
                      nir_scalar_alu_op(push) == nir_op_fmul &&
                      is_fast_f32_alu(nir_def_as_alu(push.def))) {
                     nir_scalar p0 = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(push, 0));
                     nir_scalar p1 = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(push, 1));
                     if (nir_scalar_is_const(p0) &&
                         isfinite(nir_scalar_as_float(p0))) {
                        pscale *= nir_scalar_as_float(p0);
                        new_extra[new_n++] = p1;
                     } else if (nir_scalar_is_const(p1) &&
                                isfinite(nir_scalar_as_float(p1))) {
                        pscale *= nir_scalar_as_float(p1);
                        new_extra[new_n++] = p0;
                     } else if (new_n + 2 <= LIN_MAX_VARS) {
                        new_extra[new_n++] = p0;
                        new_extra[new_n++] = p1;
                     } else {
                        new_extra[new_n++] = push;
                     }
                  } else {
                     new_extra[new_n++] = push;
                  }
                  if (count_single)
                     p->single_use_ops++;
                  return lin_expand(p, exp_side, pscale, new_extra, new_n,
                                    depth - 1, false, block_limit);
               }
            }
            /* Split non-additive variable products `a * b` into their factors
             * when they fit in LIN_MAX_VARS so products like `(x * s) * invD`
             * cancel against expanded `((x + y) * s) * invD` terms. */
            if (nextra + 2 <= LIN_MAX_VARS) {
               double pscale = scale;
               nir_scalar push = a;
               while (nir_scalar_is_alu(push) &&
                      nir_scalar_alu_op(push) == nir_op_fneg &&
                      is_fast_f32_alu(nir_def_as_alu(push.def))) {
                  pscale = -pscale;
                  push = nir_scalar_chase_movs(
                     nir_scalar_chase_alu_src(push, 0));
               }
               nir_scalar new_extra[LIN_MAX_VARS];
               unsigned new_n = nextra;
               for (unsigned i = 0; i < nextra; i++)
                  new_extra[i] = extra[i];
               if (nir_scalar_is_alu(push) &&
                   nir_scalar_alu_op(push) == nir_op_fmul &&
                   is_fast_f32_alu(nir_def_as_alu(push.def))) {
                  nir_scalar p0 = nir_scalar_chase_movs(
                     nir_scalar_chase_alu_src(push, 0));
                  nir_scalar p1 = nir_scalar_chase_movs(
                     nir_scalar_chase_alu_src(push, 1));
                  if (nir_scalar_is_const(p0) &&
                      isfinite(nir_scalar_as_float(p0))) {
                     pscale *= nir_scalar_as_float(p0);
                     new_extra[new_n++] = p1;
                  } else if (nir_scalar_is_const(p1) &&
                             isfinite(nir_scalar_as_float(p1))) {
                     pscale *= nir_scalar_as_float(p1);
                     new_extra[new_n++] = p0;
                  } else {
                     new_extra[new_n++] = push;
                  }
               } else {
                  new_extra[new_n++] = push;
               }
               if (count_single)
                  p->single_use_ops++;
               return lin_expand(p, b, pscale, new_extra, new_n, depth - 1,
                                 false, block_limit);
            }
            break;
         }

         case nir_op_ffma: {
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
            if (count_single)
               p->single_use_ops++;
            if (!lin_expand(p, c, scale, extra, nextra, depth - 1, false,
                            block_limit))
               return false;
            if (nir_scalar_is_const(a)) {
               double ca = nir_scalar_as_float(a);
               if (!isfinite(ca)) {
                  p->overflow = true;
                  return false;
               }
               return lin_expand(p, b, scale * ca, extra, nextra, depth - 1,
                                 false, block_limit);
            }
            if (nir_scalar_is_const(b)) {
               double cb = nir_scalar_as_float(b);
               if (!isfinite(cb)) {
                  p->overflow = true;
                  return false;
               }
               return lin_expand(p, a, scale * cb, extra, nextra, depth - 1,
                                 false, block_limit);
            }
            if (nextra < LIN_MAX_VARS) {
               /* Expand the additive side of product a * b with the other as a
                * symbolic factor. */
               bool a_add = scalar_is_additive_tree(a, 3, block_limit);
               bool b_add = scalar_is_additive_tree(b, 3, block_limit);
               nir_scalar push = (a_add && !b_add) ? b :
                                 (b_add && !a_add) ? a : a;
               nir_scalar exp_side = (a_add && !b_add) ? a :
                                     (b_add && !a_add) ? b : b;
               double pscale = scale;
               while (nir_scalar_is_alu(push) &&
                      nir_scalar_alu_op(push) == nir_op_fneg &&
                      is_fast_f32_alu(nir_def_as_alu(push.def))) {
                  pscale = -pscale;
                  push = nir_scalar_chase_movs(
                     nir_scalar_chase_alu_src(push, 0));
               }
               nir_scalar new_extra[LIN_MAX_VARS];
               unsigned new_n = nextra;
               for (unsigned i = 0; i < nextra; i++)
                  new_extra[i] = extra[i];
               if (nir_scalar_is_alu(push) &&
                   nir_scalar_alu_op(push) == nir_op_fmul &&
                   is_fast_f32_alu(nir_def_as_alu(push.def))) {
                  nir_scalar p0 =
                     nir_scalar_chase_movs(nir_scalar_chase_alu_src(push, 0));
                  nir_scalar p1 =
                     nir_scalar_chase_movs(nir_scalar_chase_alu_src(push, 1));
                  if (nir_scalar_is_const(p0) &&
                      isfinite(nir_scalar_as_float(p0))) {
                     pscale *= nir_scalar_as_float(p0);
                     new_extra[new_n++] = p1;
                  } else if (nir_scalar_is_const(p1) &&
                             isfinite(nir_scalar_as_float(p1))) {
                     pscale *= nir_scalar_as_float(p1);
                     new_extra[new_n++] = p0;
                  } else if (new_n + 2 <= LIN_MAX_VARS) {
                     new_extra[new_n++] = p0;
                     new_extra[new_n++] = p1;
                  } else {
                     new_extra[new_n++] = push;
                  }
               } else {
                  new_extra[new_n++] = push;
               }
               return lin_expand(p, exp_side, pscale, new_extra, new_n,
                                 depth - 1, false, block_limit);
            }
            p->overflow = true;
            return false;
         }

         default:
            break;
         }
      }
   }

   nir_scalar vars[LIN_MAX_VARS];
   if (nextra + 1 > LIN_MAX_VARS) {
      p->overflow = true;
      return false;
   }
   for (unsigned i = 0; i < nextra; i++)
      vars[i] = extra[i];
   vars[nextra] = s;
   return lin_add_term(p, vars, nextra + 1, scale);
}

struct mul_record {
   nir_scalar a;
   nir_scalar b;
   nir_def *def;
};

static nir_def *
find_dominating_mul(const struct mul_record *muls, unsigned count,
                    nir_scalar a, nir_scalar b, const nir_instr *user)
{
   if (scalar_lt(b, a)) {
      nir_scalar t = a;
      a = b;
      b = t;
   }
   for (unsigned i = 0; i < count; i++) {
      if (nir_scalar_equal(muls[i].a, a) && nir_scalar_equal(muls[i].b, b) &&
          nir_block_dominates(nir_def_instr(muls[i].def)->block, user->block))
         return muls[i].def;
   }
   return NULL;
}

static nir_def *
emit_signed(nir_builder *b, nir_def *v, double coeff)
{
   return coeff < 0.0 ? nir_fneg(b, v) : v;
}

static nir_def *
try_emit_lin_term(nir_builder *b, const struct lin_term *t,
                  const struct mul_record *muls, unsigned nmuls,
                  const nir_instr *root, unsigned *ops_out)
{
   float cf = (float)t->coeff;
   if (!isfinite(cf))
      return NULL;

   const bool unit = (t->coeff == 1.0 || t->coeff == -1.0);

   if (t->nvars == 0) {
      *ops_out = 0;
      return nir_imm_float(b, cf);
   }

   if (t->nvars == 1) {
      nir_def *v0 = nir_mov_scalar(b, t->vars[0]);
      if (unit) {
         *ops_out = 0;
         return emit_signed(b, v0, t->coeff);
      }
      *ops_out = 1;
      return nir_fmul_imm(b, v0, cf);
   }

   if (t->nvars == 2) {
      nir_def *existing =
         find_dominating_mul(muls, nmuls, t->vars[0], t->vars[1], root);
      if (existing) {
         if (unit) {
            *ops_out = 0;
            return emit_signed(b, existing, t->coeff);
         }
         *ops_out = 1;
         return nir_fmul_imm(b, existing, cf);
      }
      nir_def *v0 = nir_mov_scalar(b, t->vars[0]);
      nir_def *v1 = nir_mov_scalar(b, t->vars[1]);
      nir_def *prod = nir_fmul(b, v0, v1);
      if (unit) {
         *ops_out = 1;
         return emit_signed(b, prod, t->coeff);
      }
      *ops_out = 2;
      return nir_fmul_imm(b, prod, cf);
   }

   if (t->nvars == 3 && unit) {
      /* Check all 3 pairs for an already-dominating product. */
      static const unsigned pairs[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
      for (unsigned k = 0; k < 3; k++) {
         nir_def *pair = find_dominating_mul(
            muls, nmuls, t->vars[pairs[k][0]], t->vars[pairs[k][1]], root);
         if (pair) {
            nir_def *third = nir_mov_scalar(b, t->vars[pairs[k][2]]);
            *ops_out = 1;
            return emit_signed(b, nir_fmul(b, pair, third), t->coeff);
         }
      }
      nir_def *v0 = nir_mov_scalar(b, t->vars[0]);
      nir_def *v1 = nir_mov_scalar(b, t->vars[1]);
      nir_def *v2 = nir_mov_scalar(b, t->vars[2]);
      *ops_out = 2;
      return emit_signed(b, nir_fmul(b, nir_fmul(b, v0, v1), v2), t->coeff);
   }

   return NULL;
}

static bool
all_uses_const_scale(const nir_def *def)
{
   if (list_is_empty(&def->uses))
      return false;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ua = nir_instr_as_alu(ui);
      if (!is_fast_f32_alu(ua))
         return false;
      if (ua->op != nir_op_fmul && ua->op != nir_op_ffma)
         return false;
      unsigned idx = (ua->src[0].src.ssa == def)   ? 0
                     : (ua->src[1].src.ssa == def) ? 1
                                                   : 2;
      if (idx >= 2)
         return false;
      nir_scalar other = nir_scalar_chase_movs(
         nir_scalar_chase_alu_src(nir_get_scalar(&ua->def, 0), 1 - idx));
      if (!nir_scalar_is_const(other))
         return false;
   }
   return true;
}

static bool
try_linear_cancel(nir_builder *b, nir_alu_instr *alu,
                  const struct mul_record *muls, unsigned nmuls,
                  const nir_block *block_limit)
{
   nir_instr *instr = &alu->instr;
   struct lin_poly p = {0};
   if (!lin_expand(&p, nir_get_scalar(&alu->def, 0), 1.0, NULL, 0,
                   LIN_MAX_DEPTH, true, block_limit) ||
       p.overflow || p.cancelled == 0)
      return false;

   /* Collect remaining non-zero terms. */
   struct lin_term nz[3];
   unsigned nnz = 0;
   for (unsigned i = 0; i < p.nterms; i++) {
      if (p.terms[i].coeff == 0.0)
         continue;
      if (nnz >= 2)
         return false;
      nz[nnz++] = p.terms[i];
   }

   b->cursor = nir_before_instr(instr);
   b->fp_math_ctrl = nir_fp_fast_math;

   if (nnz == 0) {
      nir_def_replace(&alu->def, nir_imm_float(b, 0.0f));
      return true;
   }

   if (nnz == 1) {
      /* Dry-run cost check before emitting. */
      const struct lin_term *t = &nz[0];
      bool unit = (t->coeff == 1.0 || t->coeff == -1.0);
      unsigned est_ops = 99;
      if (t->nvars == 0)
         est_ops = 0;
      else if (t->nvars == 1)
         est_ops = unit ? 0 : 1;
      else if (t->nvars == 2) {
         bool has_p =
            find_dominating_mul(muls, nmuls, t->vars[0], t->vars[1], instr) !=
            NULL;
         est_ops = (has_p ? 0 : 1) + (unit ? 0 : 1);
      } else if (t->nvars == 3 && unit) {
         bool has_p =
            find_dominating_mul(muls, nmuls, t->vars[0], t->vars[1], instr) ||
            find_dominating_mul(muls, nmuls, t->vars[0], t->vars[2], instr) ||
            find_dominating_mul(muls, nmuls, t->vars[1], t->vars[2], instr);
         est_ops = has_p ? 1 : 2;
      }

      /* Avoid 1-op -> 1-op cross-block or fmul rewrites that extend live
       * ranges across control flow without removing an instruction. Permit
       * local 2-op -> 2-op `c * (a * b)` when every consumer immediately
       * multiplies by a constant so nir_opt_algebraic collapses the scale. */
      bool allow_const_fold_2op =
         block_limit != NULL && t->nvars == 2 && !unit && est_ops == 2 &&
         p.single_use_ops == 2 && all_uses_const_scale(&alu->def);
      if ((alu->op == nir_op_fmul || block_limit == NULL) &&
          est_ops >= p.single_use_ops)
         return false;
      if (est_ops > 1 && est_ops >= p.single_use_ops && !allow_const_fold_2op)
         return false;
      if (est_ops > 2)
         return false;

      unsigned ops = 0;
      nir_def *res = try_emit_lin_term(b, t, muls, nmuls, instr, &ops);
      if (res) {
         nir_def_replace(&alu->def, res);
         return true;
      }
      return false;
   }

   /* nnz == 2: only emit when collapsible into a single fadd or ffma. */
   struct lin_term *t0 = &nz[0];
   struct lin_term *t1 = &nz[1];
   bool u0 = (t0->coeff == 1.0 || t0->coeff == -1.0);
   bool u1 = (t1->coeff == 1.0 || t1->coeff == -1.0);

   /* Ensure t1 is the simpler unit/constant addend if possible. */
   if (t0->nvars <= 1 && u0 && !(t1->nvars <= 1 && u1)) {
      struct lin_term *tmp = t0;
      t0 = t1;
      t1 = tmp;
      bool tu = u0;
      u0 = u1;
      u1 = tu;
   }

   /* Case 1: (+/-1) * a * b + (+/-1) * c -> ffma(a, +/-b, +/-c) (1 op). */
   if (t0->nvars == 2 && u0 &&
       ((t1->nvars == 1 && u1) || t1->nvars == 0) &&
       p.single_use_ops >= 2) {
      nir_def *v0 = nir_mov_scalar(b, t0->vars[0]);
      nir_def *v1 = emit_signed(b, nir_mov_scalar(b, t0->vars[1]), t0->coeff);
      nir_def *addend =
         t1->nvars == 0
            ? nir_imm_float(b, (float)t1->coeff)
            : emit_signed(b, nir_mov_scalar(b, t1->vars[0]), t1->coeff);
      nir_def_replace(&alu->def, nir_ffma(b, v0, v1, addend));
      return true;
   }

   /* Case 1b: (+/-1) * a * b + (+/-1) * existing_prod -> ffma (1 op). */
   if (t0->nvars == 2 && u0 && t1->nvars == 2 && u1 &&
       p.single_use_ops >= 2) {
      nir_def *p1 = find_dominating_mul(muls, nmuls, t1->vars[0], t1->vars[1],
                                        instr);
      const struct lin_term *mul_t = t0;
      double add_coeff = t1->coeff;
      if (!p1) {
         p1 = find_dominating_mul(muls, nmuls, t0->vars[0], t0->vars[1], instr);
         mul_t = t1;
         add_coeff = t0->coeff;
      }
      if (p1) {
         nir_def *v0 = nir_mov_scalar(b, mul_t->vars[0]);
         nir_def *v1 =
            emit_signed(b, nir_mov_scalar(b, mul_t->vars[1]), mul_t->coeff);
         nir_def_replace(&alu->def,
                         nir_ffma(b, v0, v1, emit_signed(b, p1, add_coeff)));
         return true;
      }
   }

   /* Case 2: c * a + (+/-1) * b -> ffma(c, a, +/-b) (1 op). */
   if (t0->nvars == 1 && isfinite((float)t0->coeff) &&
       ((t1->nvars == 1 && u1) || t1->nvars == 0) &&
       p.single_use_ops >= 2) {
      nir_def *v0 = nir_mov_scalar(b, t0->vars[0]);
      nir_def *addend =
         t1->nvars == 0
            ? nir_imm_float(b, (float)t1->coeff)
            : emit_signed(b, nir_mov_scalar(b, t1->vars[0]), t1->coeff);
      nir_def *res =
         u0 ? nir_fadd(b, emit_signed(b, v0, t0->coeff), addend)
            : nir_ffma(b, v0, nir_imm_float(b, (float)t0->coeff), addend);
      nir_def_replace(&alu->def, res);
      return true;
   }

   /* Case 3: c * existing_prod + (+/-1) * b -> ffma(c, prod, +/-b) (1 op). */
   if (t0->nvars == 2 && isfinite((float)t0->coeff) &&
       ((t1->nvars == 1 && u1) || t1->nvars == 0) &&
       p.single_use_ops >= 2) {
      nir_def *pair = find_dominating_mul(muls, nmuls, t0->vars[0],
                                          t0->vars[1], instr);
      if (pair) {
         nir_def *addend =
            t1->nvars == 0
               ? nir_imm_float(b, (float)t1->coeff)
               : emit_signed(b, nir_mov_scalar(b, t1->vars[0]), t1->coeff);
         nir_def_replace(
            &alu->def,
            nir_ffma(b, pair, nir_imm_float(b, (float)t0->coeff), addend));
         return true;
      }
   }

   return false;
}

static bool
opt_linear_cancellation(nir_function_impl *impl, bool cross_block)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   /* Record fast-math f32 variable*variable products on the fly in NIR forward
    * order so every recorded entry strictly precedes subsequent instructions. */
   unsigned mcap = 64, nmuls = 0;
   struct mul_record *muls = malloc(mcap * sizeof(*muls));

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      const nir_block *limit = cross_block ? NULL : block;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_fast_f32_alu(alu))
            continue;
         if (alu->op == nir_op_fmul) {
            nir_scalar s = nir_get_scalar(&alu->def, 0);
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            nir_scalar b_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (!nir_scalar_is_const(a) && !nir_scalar_is_const(b_s)) {
               if (scalar_lt(b_s, a)) {
                  nir_scalar t = a;
                  a = b_s;
                  b_s = t;
               }
               if (nmuls == mcap) {
                  mcap *= 2;
                  muls = realloc(muls, mcap * sizeof(*muls));
               }
               muls[nmuls++] = (struct mul_record){
                  .a = a,
                  .b = b_s,
                  .def = &alu->def,
               };
               continue;
            }
            /* Visit `const * additive_tree` roots (e.g. `0.5 * (R - B)` after
             * tonemap) so cancellation + scale reduction folds directly. */
            nir_scalar other = nir_scalar_is_const(a) ? b_s : a;
            if (!nir_scalar_is_const(other) &&
                scalar_is_additive_tree(other, 3, limit) &&
                try_linear_cancel(&b, alu, muls, nmuls, limit))
               progress = true;
            continue;
         }
         if (alu->op != nir_op_fadd && alu->op != nir_op_fsub &&
             alu->op != nir_op_ffma)
            continue;

         if (try_linear_cancel(&b, alu, muls, nmuls, limit))
            progress = true;
      }
   }

   free(muls);
   return progress;
}

/* --------------------------------------------------------------------------
 * 3. Shared-sum FMA factoring within a block:
 *    ffma(s, B, ffma(cg, G, s*A)) -> ffma(s, existing(A+B), existing(cg*G))
 *    ffma(s, B, ffma(s, A, T0))   -> ffma(s, existing(A+B), T0)
 *    Handles both constant and arbitrary SSA factors `s` and `cg` (including
 *    fast-math `fneg` parity).
 * -------------------------------------------------------------------------- */

struct sum_record {
   nir_scalar a;
   nir_scalar b;
   nir_def *def;
};

struct signed_scalar {
   nir_scalar base;
   bool neg;
   bool is_const;
   uint32_t abs_bits;
};

static struct signed_scalar
peel_signed_scalar(nir_scalar s)
{
   bool neg = false;
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg &&
          is_fast_f32_alu(nir_def_as_alu(s.def))) {
      neg = !neg;
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   }
   if (nir_scalar_is_const(s)) {
      float c = (float)nir_scalar_as_float(s);
      if (isfinite(c)) {
         if (c < 0.0f) {
            neg = !neg;
            c = -c;
         }
         return (struct signed_scalar){
            .base = s,
            .neg = neg,
            .is_const = true,
            .abs_bits = fui(c),
         };
      }
   }
   return (struct signed_scalar){
      .base = s,
      .neg = neg,
      .is_const = false,
      .abs_bits = 0,
   };
}

static bool
signed_scalar_equal(struct signed_scalar a, struct signed_scalar b)
{
   if (a.neg != b.neg || a.is_const != b.is_const)
      return false;
   if (a.is_const)
      return a.abs_bits == b.abs_bits;
   return nir_scalar_equal(a.base, b.base);
}

static nir_def *
find_block_sum(const struct sum_record *sums, unsigned nsums,
               nir_scalar a, nir_scalar b)
{
   if (scalar_lt(b, a)) {
      nir_scalar t = a;
      a = b;
      b = t;
   }
   for (unsigned k = 0; k < nsums; k++) {
      if (nir_scalar_equal(sums[k].a, a) && nir_scalar_equal(sums[k].b, b))
         return sums[k].def;
   }
   return NULL;
}

static nir_def *
find_block_mul_pair(const struct mul_record *muls, unsigned nmuls,
                    nir_scalar a, nir_scalar b)
{
   struct signed_scalar sa = peel_signed_scalar(a);
   struct signed_scalar sb = peel_signed_scalar(b);
   bool want_neg = sa.neg ^ sb.neg;
   sa.neg = false;
   sb.neg = false;

   for (unsigned k = 0; k < nmuls; k++) {
      struct signed_scalar ma = peel_signed_scalar(muls[k].a);
      struct signed_scalar mb = peel_signed_scalar(muls[k].b);
      if ((ma.neg ^ mb.neg) != want_neg)
         continue;
      ma.neg = false;
      mb.neg = false;
      if ((signed_scalar_equal(sa, ma) && signed_scalar_equal(sb, mb)) ||
          (signed_scalar_equal(sa, mb) && signed_scalar_equal(sb, ma)))
         return muls[k].def;
   }
   return NULL;
}

struct fma_pair_cand {
   nir_alu_instr *outer;
   nir_alu_instr *inner;
   nir_scalar a; /* canonicalized a <= b */
   nir_scalar b;
   unsigned outer_s_idx;
   bool used;
};

static bool
opt_shared_sum_fma(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      unsigned scap = 32, nsums = 0;
      struct sum_record *sums = malloc(scap * sizeof(*sums));
      unsigned mcap = 32, nmuls = 0;
      struct mul_record *muls = malloc(mcap * sizeof(*muls));
      unsigned ccap = 32, ncands = 0;
      struct fma_pair_cand *cands = malloc(ccap * sizeof(*cands));

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_fast_f32_alu(alu))
            continue;

         if (alu->op == nir_op_fadd) {
            nir_scalar s = nir_get_scalar(&alu->def, 0);
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            nir_scalar b_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (!nir_scalar_is_const(a) && !nir_scalar_is_const(b_s)) {
               if (scalar_lt(b_s, a)) {
                  nir_scalar t = a;
                  a = b_s;
                  b_s = t;
               }
               if (nsums == scap) {
                  scap *= 2;
                  sums = realloc(sums, scap * sizeof(*sums));
               }
               sums[nsums++] = (struct sum_record){.a = a, .b = b_s, .def = &alu->def};
            }
            continue;
         }

         if (alu->op == nir_op_fmul) {
            nir_scalar s = nir_get_scalar(&alu->def, 0);
            nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            nir_scalar b_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
            if (nmuls == mcap) {
               mcap *= 2;
               muls = realloc(muls, mcap * sizeof(*muls));
            }
            muls[nmuls++] = (struct mul_record){.a = a, .b = b_s, .def = &alu->def};
            continue;
         }

         if (alu->op != nir_op_ffma)
            continue;

         nir_scalar s = nir_get_scalar(&alu->def, 0);
         nir_scalar m[2] = {
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0)),
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1)),
         };
         nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));

         if (!nir_scalar_is_alu(inner))
            continue;
         nir_alu_instr *ia = nir_def_as_alu(inner.def);
         if (ia->op != nir_op_ffma || !is_fast_f32_alu(ia) ||
             ia->instr.block != block || !list_is_singular(&ia->def.uses))
            continue;

         nir_scalar im[2] = {
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0)),
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1)),
         };
         nir_scalar im2 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 2));

         bool rewrote = false;
         bool recorded_pair = false;

         for (unsigned oi = 0; oi < 2 && !rewrote; oi++) {
            nir_scalar s_raw = m[oi];
            nir_scalar var_b = m[1 - oi];
            if (nir_scalar_is_const(var_b))
               continue;
            struct signed_scalar s_key = peel_signed_scalar(s_raw);
            if (s_key.is_const && s_key.abs_bits == 0)
               continue;

            /* Case A: inner == ffma(s, A, T0). */
            for (unsigned ii = 0; ii < 2 && !rewrote; ii++) {
               struct signed_scalar ik = peel_signed_scalar(im[ii]);
               if (!signed_scalar_equal(s_key, ik))
                  continue;
               nir_scalar var_a = im[1 - ii];
               if (nir_scalar_is_const(var_a))
                  continue;
               nir_def *sum_def = find_block_sum(sums, nsums, var_a, var_b);
               if (sum_def) {
                  b.cursor = nir_before_instr(instr);
                  b.fp_math_ctrl = nir_fp_fast_math;
                  nir_def_replace(
                     &alu->def,
                     nir_ffma(&b, nir_mov_scalar(&b, s_raw), sum_def,
                              nir_mov_scalar(&b, im2)));
                  progress = true;
                  rewrote = true;
               } else if (!recorded_pair && !nir_scalar_equal(var_a, var_b)) {
                  nir_scalar pa = var_a, pb = var_b;
                  if (scalar_lt(pb, pa)) {
                     nir_scalar t = pa;
                     pa = pb;
                     pb = t;
                  }
                  if (ncands == ccap) {
                     ccap *= 2;
                     cands = realloc(cands, ccap * sizeof(*cands));
                  }
                  cands[ncands++] = (struct fma_pair_cand){
                     .outer = alu,
                     .inner = ia,
                     .a = pa,
                     .b = pb,
                     .outer_s_idx = oi,
                     .used = false,
                  };
                  recorded_pair = true;
               }
            }

            if (rewrote || nsums == 0)
               break;

            /* Case B: inner == ffma(cg, G, (+/-) s * A) where (A + B) exists
             * and either (cg * G) exists or the inner product is single-use. */
            bool im2_neg = false;
            bool term_a_su = true;
            nir_scalar pm = im2;
            while (nir_scalar_is_alu(pm) &&
                   nir_scalar_alu_op(pm) == nir_op_fneg &&
                   is_fast_f32_alu(nir_def_as_alu(pm.def))) {
               term_a_su &= list_is_singular(&pm.def->uses);
               im2_neg = !im2_neg;
               pm = nir_scalar_chase_movs(nir_scalar_chase_alu_src(pm, 0));
            }
            if (!nir_scalar_is_alu(pm) ||
                nir_scalar_alu_op(pm) != nir_op_fmul ||
                !is_fast_f32_alu(nir_def_as_alu(pm.def)))
               continue;
            term_a_su &= list_is_singular(&pm.def->uses);

            nir_scalar p[2] = {
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(pm, 0)),
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(pm, 1)),
            };
            for (unsigned pi = 0; pi < 2 && !rewrote; pi++) {
               struct signed_scalar pk = peel_signed_scalar(p[pi]);
               pk.neg ^= im2_neg;
               if (!signed_scalar_equal(s_key, pk))
                  continue;
               nir_scalar var_a = p[1 - pi];
               nir_def *sum_def = find_block_sum(sums, nsums, var_a, var_b);
               if (!sum_def)
                  continue;

               nir_def *prod_g = find_block_mul_pair(muls, nmuls, im[0], im[1]);
               if (!prod_g && !term_a_su)
                  continue;

               b.cursor = nir_before_instr(instr);
               b.fp_math_ctrl = nir_fp_fast_math;
               if (!prod_g) {
                  prod_g = nir_fmul(&b, nir_mov_scalar(&b, im[0]),
                                    nir_mov_scalar(&b, im[1]));
               }
               nir_def_replace(
                  &alu->def,
                  nir_ffma(&b, nir_mov_scalar(&b, s_raw), sum_def, prod_g));
               progress = true;
               rewrote = true;
            }
         }
      }

      /* Materialize `sum = fadd(A, B)` when the same symmetric pair `{A, B}`
       * appears in >= 2 same-block `ffma(s_k, B, ffma(s_k, A, T_k))` chains
       * (turns 2*m FMAs into 1 FADD + m FMAs, saving m - 1 ops). */
      for (unsigned i = 0; i < ncands; i++) {
         if (cands[i].used)
            continue;
         unsigned group[16];
         unsigned gcnt = 0;
         for (unsigned j = i; j < ncands && gcnt < ARRAY_SIZE(group); j++) {
            if (cands[j].used)
               continue;
            if (!nir_scalar_equal(cands[j].a, cands[i].a) ||
                !nir_scalar_equal(cands[j].b, cands[i].b))
               continue;
            /* Ensure this candidate's inner/outer are not already nested with
             * another candidate in the group. */
            bool conflict = false;
            for (unsigned k = 0; k < gcnt; k++) {
               if (cands[group[k]].outer == cands[j].inner ||
                   cands[group[k]].inner == cands[j].outer) {
                  conflict = true;
                  break;
               }
            }
            if (!conflict)
               group[gcnt++] = j;
         }
         if (gcnt < 2)
            continue;

         b.cursor = nir_before_instr(&cands[group[0]].outer->instr);
         b.fp_math_ctrl = nir_fp_fast_math;
         nir_def *sum_def = nir_fadd(&b, nir_mov_scalar(&b, cands[i].a),
                                     nir_mov_scalar(&b, cands[i].b));
         for (unsigned k = 0; k < gcnt; k++) {
            struct fma_pair_cand *c = &cands[group[k]];
            c->used = true;
            /* Re-read factor and accumulator live from outer/inner in case an
             * earlier group rewrote the accumulator def. */
            nir_scalar s_raw = nir_scalar_chase_movs(nir_scalar_chase_alu_src(
               nir_get_scalar(&c->outer->def, 0), c->outer_s_idx));
            nir_scalar acc = nir_scalar_chase_movs(
               nir_scalar_chase_alu_src(nir_get_scalar(&c->inner->def, 0), 2));
            b.cursor = nir_before_instr(&c->outer->instr);
            b.fp_math_ctrl = nir_fp_fast_math;
            nir_alu_instr *old_outer = c->outer;
            nir_alu_instr *old_inner = c->inner;
            nir_def_replace(&old_outer->def,
                            nir_ffma(&b, nir_mov_scalar(&b, s_raw), sum_def,
                                     nir_mov_scalar(&b, acc)));
            /* Invalidate any remaining candidate that references the replaced
             * outer or orphaned inner instruction so no stale pointer is read. */
            for (unsigned m = i + 1; m < ncands; m++) {
               if (cands[m].used)
                  continue;
               if (cands[m].outer == old_outer || cands[m].inner == old_outer ||
                   cands[m].outer == old_inner || cands[m].inner == old_inner ||
                   cands[m].a.def == &old_outer->def ||
                   cands[m].b.def == &old_outer->def ||
                   cands[m].a.def == &old_inner->def ||
                   cands[m].b.def == &old_inner->def)
                  cands[m].used = true;
            }
         }
         progress = true;
      }

      free(cands);
      free(sums);
      free(muls);
   }

   return progress;
}

/* --------------------------------------------------------------------------
 * 4. Conjugate pair folding in fmin/fmax reduction trees:
 *    fmax(a + b, a - b)             -> a + fabs(b)
 *    fmin(a + b, a - b)             -> a - fabs(b)
 *    fmax(s*(a + b), s*(a - b))     -> ffma(s, a, fabs(s * b))
 *    fmin(s*(a + b), s*(a - b))     -> ffma(s, a, -fabs(s * b))
 * -------------------------------------------------------------------------- */

static bool
is_minmax_op(nir_op op, bool *is_max_out)
{
   switch (op) {
   case nir_op_fmax:
   case nir_op_fmax_agx:
      *is_max_out = true;
      return true;
   case nir_op_fmin:
   case nir_op_fmin_agx:
      *is_max_out = false;
      return true;
   default:
      return false;
   }
}

static bool
can_flatten_minmax(const nir_alu_instr *alu, bool want_max)
{
   bool is_max = false;
   if (!is_minmax_op(alu->op, &is_max) || is_max != want_max)
      return false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   if (alu->src[0].src.ssa->num_components != 1 ||
       alu->src[1].src.ssa->num_components != 1)
      return false;
   if (alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_signed_zero))
      return false;
   return true;
}

static void
collect_minmax_leaves(nir_def *def, bool want_max, nir_def **leaves,
                      unsigned *nleaves, unsigned max_leaves,
                      uint32_t *ctrl_union, bool is_root, bool *overflow)
{
   if (*overflow)
      return;
   if (nir_def_instr(def)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_def_as_alu(def);
      if (can_flatten_minmax(alu, want_max) &&
          (is_root || list_is_singular(&alu->def.uses)) &&
          *nleaves + 1 < max_leaves) {
         *ctrl_union |= alu->fp_math_ctrl;
         collect_minmax_leaves(alu->src[0].src.ssa, want_max, leaves, nleaves,
                               max_leaves, ctrl_union, false, overflow);
         collect_minmax_leaves(alu->src[1].src.ssa, want_max, leaves, nleaves,
                               max_leaves, ctrl_union, false, overflow);
         return;
      }
   }
   if (*nleaves < max_leaves)
      leaves[(*nleaves)++] = def;
   else
      *overflow = true;
}

/* Match fast-math `a + b` or `a - b` returning (a, b, sign_b). */
static bool
match_add_pair(nir_scalar s, nir_scalar *x0, nir_scalar *x1, bool *sub_x1)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (!is_fast_f32_alu(alu))
      return false;

   if (alu->op == nir_op_fsub) {
      *x0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      *x1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      *sub_x1 = true;
      return true;
   }
   if (alu->op == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_is_alu(b) && nir_scalar_alu_op(b) == nir_op_fneg &&
          is_fast_f32_alu(nir_def_as_alu(b.def))) {
         *x0 = a;
         *x1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(b, 0));
         *sub_x1 = true;
         return true;
      }
      if (nir_scalar_is_alu(a) && nir_scalar_alu_op(a) == nir_op_fneg &&
          is_fast_f32_alu(nir_def_as_alu(a.def))) {
         *x0 = b;
         *x1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(a, 0));
         *sub_x1 = true;
         return true;
      }
      *x0 = a;
      *x1 = b;
      *sub_x1 = false;
      return true;
   }
   return false;
}

static bool
check_direct_conjugate(nir_def *d1, nir_def *d2, nir_scalar *a_out,
                       nir_scalar *b_out)
{
   nir_scalar s1 = nir_get_scalar(d1, 0);
   nir_scalar s2 = nir_get_scalar(d2, 0);
   nir_scalar x0, x1, y0, y1;
   bool sub1 = false, sub2 = false;
   if (!match_add_pair(s1, &x0, &x1, &sub1) ||
       !match_add_pair(s2, &y0, &y1, &sub2))
      return false;
   if (sub1 == sub2)
      return false;

   /* Normalize so (p0, p1) is the sum and (m0, m1) is the difference m0 - m1. */
   nir_scalar p0 = sub1 ? y0 : x0;
   nir_scalar p1 = sub1 ? y1 : x1;
   nir_scalar m0 = sub1 ? x0 : y0;
   nir_scalar m1 = sub1 ? x1 : y1;

   if ((nir_scalar_equal(p0, m0) && nir_scalar_equal(p1, m1)) ||
       (nir_scalar_equal(p1, m0) && nir_scalar_equal(p0, m1))) {
      *a_out = m0;
      *b_out = m1;
      return true;
   }
   return false;
}

static bool
check_scaled_conjugate(nir_def *d1, nir_def *d2, nir_scalar *s_out,
                       nir_scalar *a_out, nir_scalar *b_out)
{
   if (nir_def_instr(d1)->type != nir_instr_type_alu ||
       nir_def_instr(d2)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *m1 = nir_def_as_alu(d1);
   nir_alu_instr *m2 = nir_def_as_alu(d2);
   if (m1->op != nir_op_fmul || m2->op != nir_op_fmul ||
       !is_fast_f32_alu(m1) || !is_fast_f32_alu(m2))
      return false;
   if (!list_is_singular(&m1->def.uses) || !list_is_singular(&m2->def.uses))
      return false;

   nir_scalar u0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(d1, 0), 0));
   nir_scalar u1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(d1, 0), 1));
   nir_scalar v0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(d2, 0), 0));
   nir_scalar v1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(d2, 0), 1));

   nir_scalar shared, o1, o2;
   if (nir_scalar_equal(u0, v0)) {
      shared = u0; o1 = u1; o2 = v1;
   } else if (nir_scalar_equal(u0, v1)) {
      shared = u0; o1 = u1; o2 = v0;
   } else if (nir_scalar_equal(u1, v0)) {
      shared = u1; o1 = u0; o2 = v1;
   } else if (nir_scalar_equal(u1, v1)) {
      shared = u1; o1 = u0; o2 = v0;
   } else {
      return false;
   }

   if (o1.def->num_components != 1 || o2.def->num_components != 1 ||
       !list_is_singular(&o1.def->uses) || !list_is_singular(&o2.def->uses))
      return false;

   if (check_direct_conjugate(o1.def, o2.def, a_out, b_out)) {
      *s_out = shared;
      return true;
   }
   return false;
}

static bool
opt_conjugate_minmax(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         bool want_max = false;
         if (!is_minmax_op(alu->op, &want_max) ||
             !can_flatten_minmax(alu, want_max))
            continue;

         /* Only start from the top of a reduction tree. */
         bool parent_same = false;
         nir_foreach_use(use, &alu->def) {
            if (nir_src_is_if(use))
               continue;
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_alu &&
                can_flatten_minmax(nir_instr_as_alu(ui), want_max)) {
               parent_same = true;
               break;
            }
         }
         if (parent_same)
            continue;

         nir_def *leaves[16];
         unsigned nleaves = 0;
         uint32_t ctrl_union = alu->fp_math_ctrl;
         bool overflow = false;
         collect_minmax_leaves(&alu->def, want_max, leaves, &nleaves,
                               ARRAY_SIZE(leaves), &ctrl_union, true,
                               &overflow);
         if (overflow || nleaves < 2)
            continue;

         bool folded_any = false;
         b.cursor = nir_before_instr(instr);

         for (unsigned i = 0; i < nleaves; i++) {
            if (!leaves[i])
               continue;
            for (unsigned j = i + 1; j < nleaves; j++) {
               if (!leaves[j])
                  continue;

               nir_scalar a, b_s, s_s;
               if (check_direct_conjugate(leaves[i], leaves[j], &a, &b_s) &&
                   (list_is_singular(&leaves[i]->uses) ||
                    list_is_singular(&leaves[j]->uses))) {
                  b.fp_math_ctrl = nir_fp_fast_math;
                  nir_def *abs_b = nir_fabs(&b, nir_mov_scalar(&b, b_s));
                  nir_def *va = nir_mov_scalar(&b, a);
                  /* Emit fadd + fneg rather than fsub: fsub lowering has
                   * already run before agx_optimize_nir(). */
                  leaves[i] =
                     nir_fadd(&b, va, want_max ? abs_b : nir_fneg(&b, abs_b));
                  leaves[j] = NULL;
                  folded_any = true;
                  break;
               }
               if (check_scaled_conjugate(leaves[i], leaves[j], &s_s, &a, &b_s)) {
                  b.fp_math_ctrl = nir_fp_fast_math;
                  nir_def *vs = nir_mov_scalar(&b, s_s);
                  nir_def *va = nir_mov_scalar(&b, a);
                  nir_def *vb = nir_mov_scalar(&b, b_s);
                  nir_def *sb = nir_fabs(&b, nir_fmul(&b, vs, vb));
                  leaves[i] =
                     nir_ffma(&b, vs, va, want_max ? sb : nir_fneg(&b, sb));
                  leaves[j] = NULL;
                  folded_any = true;
                  break;
               }
            }
         }

         if (!folded_any)
            continue;

         /* Rebuild the reduction tree with the original opcode and math ctrl. */
         nir_def *compact[16];
         unsigned ncomp = 0;
         for (unsigned i = 0; i < nleaves; i++) {
            if (leaves[i])
               compact[ncomp++] = leaves[i];
         }
         if (ncomp == 0)
            continue;

         b.fp_math_ctrl = ctrl_union;
         nir_def *acc = compact[0];
         for (unsigned i = 1; i < ncomp; i++) {
            acc = nir_build_alu2(&b, alu->op, acc, compact[i]);
         }
         nir_def_replace(&alu->def, acc);
         progress = true;
      }
   }

   return progress;
}

/* --------------------------------------------------------------------------
 * 5. Factored quadratic -> Horner form:
 *    (a*x + b) * (c*x + e) + f -> ffma(x, ffma(x, a*c, a*e+b*c), b*e+f)
 * -------------------------------------------------------------------------- */

static bool
match_const_mul_scalar(nir_scalar s, float *c_out, nir_scalar *v_out,
                       bool *single_use_out)
{
   float sign = 1.0f;
   bool su = true;
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg &&
          is_fast_f32_alu(nir_def_as_alu(s.def))) {
      su &= list_is_singular(&s.def->uses);
      sign = -sign;
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   }
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul ||
       !is_fast_f32_alu(nir_def_as_alu(s.def)))
      return false;
   su &= list_is_singular(&s.def->uses);
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar sc = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      if (nir_scalar_is_const(sc)) {
         float c = (float)nir_scalar_as_float(sc);
         if (isfinite(c) && c != 0.0f) {
            *c_out = sign * c;
            *v_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
            *single_use_out = su;
            return true;
         }
      }
   }
   return false;
}

static bool
uses_only_in(const nir_def *def, const nir_instr *u0, const nir_instr *u1)
{
   if (list_is_empty(&def->uses))
      return false;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      const nir_instr *ui = nir_src_use_instr(use);
      if (ui != u0 && ui != u1)
         return false;
   }
   return true;
}

static bool
match_affine_for_users(nir_def *def, const nir_instr *u0, const nir_instr *u1,
                       nir_scalar *x_out, double *a_out, double *b_out)
{
   if (def->num_components != 1 || def->bit_size != 32 ||
       !uses_only_in(def, u0, u1) ||
       nir_def_instr(def)->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_def_as_alu(def);
   if (!is_fast_f32_alu(alu))
      return false;

   nir_scalar s = nir_get_scalar(def, 0);
   if (alu->op == nir_op_ffma) {
      nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (!nir_scalar_is_const(c))
         return false;
      double bv = nir_scalar_as_float(c);
      if (!isfinite(bv) || bv == 0.0)
         return false;
      if (nir_scalar_is_const(m0) && !nir_scalar_is_const(m1)) {
         double av = nir_scalar_as_float(m0);
         if (!isfinite(av) || av == 0.0)
            return false;
         *x_out = m1;
         *a_out = av;
         *b_out = bv;
         return true;
      }
      if (nir_scalar_is_const(m1) && !nir_scalar_is_const(m0)) {
         double av = nir_scalar_as_float(m1);
         if (!isfinite(av) || av == 0.0)
            return false;
         *x_out = m0;
         *a_out = av;
         *b_out = bv;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_fadd || alu->op == nir_op_fsub) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      double bv = 0.0;
      nir_scalar term;
      double tsign = 1.0;
      if (nir_scalar_is_const(s1)) {
         bv = nir_scalar_as_float(s1) * (alu->op == nir_op_fsub ? -1.0 : 1.0);
         term = s0;
      } else if (nir_scalar_is_const(s0)) {
         bv = nir_scalar_as_float(s0);
         term = s1;
         tsign = (alu->op == nir_op_fsub) ? -1.0 : 1.0;
      } else {
         return false;
      }
      if (!isfinite(bv) || bv == 0.0)
         return false;
      float av_f = 0.0f;
      nir_scalar x;
      bool su = false;
      if (match_const_mul_scalar(term, &av_f, &x, &su) && su) {
         *x_out = x;
         *a_out = tsign * (double)av_f;
         *b_out = bv;
         return true;
      }
   }

   return false;
}

static bool
opt_horner_quadratic(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_fast_f32_alu(alu))
            continue;
         if (alu->op != nir_op_ffma && alu->op != nir_op_fmul)
            continue;

         double f = 0.0;
         if (alu->op == nir_op_ffma) {
            nir_scalar fc = nir_scalar_chase_movs(
               nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 2));
            if (!nir_scalar_is_const(fc))
               continue;
            f = nir_scalar_as_float(fc);
            if (!isfinite(f))
               continue;
         }

         nir_def *p_def = alu->src[0].src.ssa;
         nir_def *q_def = alu->src[1].src.ssa;

         nir_scalar x0, x1;
         double a = 0.0, b0 = 0.0, c = 0.0, e = 0.0;
         bool matched = false;

         if (p_def == q_def) {
            /* (a*x + b)^2 + f (with f != 0 -> 2 ops -> 2 ops, no win unless
             * f != 0 or fmul+ffma folds; skip f == 0 so (a*x + b)^2 stays 2 ops). */
            if (alu->op == nir_op_ffma && f != 0.0 &&
                match_affine_for_users(p_def, instr, NULL, &x0, &a, &b0)) {
               c = a;
               e = b0;
               matched = true;
            }
         } else {
            /* Check scaled square: (k * p) * p + f (3 ops -> 2 ops). */
            for (unsigned side = 0; side < 2 && !matched; side++) {
               nir_def *scaled = side == 0 ? p_def : q_def;
               nir_def *base = side == 0 ? q_def : p_def;
               float kf = 0.0f;
               nir_scalar inner;
               bool su = false;
               if (scaled->num_components == 1 &&
                   match_const_mul_scalar(nir_get_scalar(scaled, 0), &kf,
                                          &inner, &su) &&
                   su && inner.def == base &&
                   match_affine_for_users(base, instr, nir_def_instr(scaled),
                                          &x0, &a, &b0)) {
                  c = (double)kf * a;
                  e = (double)kf * b0;
                  matched = true;
               }
            }

            if (!matched &&
                match_affine_for_users(p_def, instr, NULL, &x0, &a, &b0) &&
                match_affine_for_users(q_def, instr, NULL, &x1, &c, &e) &&
                nir_scalar_equal(x0, x1)) {
               matched = true;
            }
         }

         if (!matched)
            continue;

         double c2 = a * c;
         double c1 = a * e + b0 * c;
         double c0 = b0 * e + f;

         /* Guard against catastrophic cancellation in expanded coefficients. */
         if (c1 != 0.0 && fabs(c1) < 0.25 * (fabs(a * e) + fabs(b0 * c)))
            continue;
         if (c0 != 0.0 && fabs(c0) < 0.25 * (fabs(b0 * e) + fabs(f)))
            continue;

         float fc2 = (float)c2;
         float fc1 = (float)c1;
         float fc0 = (float)c0;
         if (!isfinite(fc2) || !isfinite(fc1) || !isfinite(fc0) || fc2 == 0.0f)
            continue;

         b.cursor = nir_before_instr(instr);
         b.fp_math_ctrl = nir_fp_fast_math;
         nir_def *vx = nir_mov_scalar(&b, x0);
         nir_def *inner =
            nir_ffma(&b, vx, nir_imm_float(&b, fc2), nir_imm_float(&b, fc1));
         nir_def *res =
            (fc0 == 0.0f) ? nir_fmul(&b, vx, inner)
                          : nir_ffma(&b, vx, inner, nir_imm_float(&b, fc0));
         nir_def_replace(&alu->def, res);
         progress = true;
      }
   }

   return progress;
}

/* --------------------------------------------------------------------------
 * 6. Separable 2D outer-sum fexp2:
 *    fexp2(c * (a_i + b_j)) -> fexp2(c * a_i) * fexp2(c * b_j)
 *    Strictly for finite c < 0 and provably non-negative a_i, b_j (squares,
 *    fabs, fsqrt, fsat, or >= 0 constants), guaranteeing zero overflow and
 *    zero premature underflow.
 * -------------------------------------------------------------------------- */

struct exp_term {
   nir_scalar base;
   bool is_square;
   nir_def *existing_sq; /* non-NULL if already materialized as fmul(base, base) */
};

static bool
exp_term_equal(struct exp_term a, struct exp_term b)
{
   return a.is_square == b.is_square && nir_scalar_equal(a.base, b.base);
}

static bool
match_nonneg_term(nir_scalar s, struct exp_term *out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      if (isfinite(v) && v >= 0.0) {
         *out = (struct exp_term){.base = s, .is_square = false, .existing_sq = NULL};
         return true;
      }
      return false;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   if (alu->op == nir_op_fmul && is_fast_f32_alu(alu)) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (nir_scalar_equal(a, b)) {
         *out = (struct exp_term){
            .base = a,
            .is_square = true,
            .existing_sq = &alu->def,
         };
         return true;
      }
   }

   if (alu->op == nir_op_fabs || alu->op == nir_op_fsqrt || alu->op == nir_op_fsat) {
      *out = (struct exp_term){.base = s, .is_square = false, .existing_sq = NULL};
      return true;
   }

   return false;
}

struct exp2_entry {
   nir_alu_instr *exp2_alu;
   uint32_t c_bits;
   bool grouped;
};

static bool
match_exp2_entry(nir_alu_instr *alu, float *c_out, struct exp_term *t0_out,
                 struct exp_term *t1_out)
{
   nir_scalar arg = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
   if (!nir_scalar_is_alu(arg) || nir_scalar_alu_op(arg) != nir_op_fmul ||
       !is_fast_f32_alu(nir_def_as_alu(arg.def)))
      return false;

   nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(arg, 0));
   nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(arg, 1));
   float c = 0.0f;
   nir_scalar sum;
   if (nir_scalar_is_const(m0)) {
      c = (float)nir_scalar_as_float(m0);
      sum = m1;
   } else if (nir_scalar_is_const(m1)) {
      c = (float)nir_scalar_as_float(m1);
      sum = m0;
   } else {
      return false;
   }

   /* Strictly require negative finite c so every 1D exponent is <= 0. */
   if (!isfinite(c) || c >= 0.0f)
      return false;
   if (!nir_scalar_is_alu(sum) || !is_fast_f32_alu(nir_def_as_alu(sum.def)))
      return false;

   nir_alu_instr *sa = nir_def_as_alu(sum.def);
   struct exp_term t0, t1;
   bool matched = false;
   if (sa->op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 0));
      nir_scalar b_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 1));
      nir_scalar add = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 2));
      if (nir_scalar_equal(a, b_s) && match_nonneg_term(add, &t1)) {
         t0 = (struct exp_term){
            .base = a,
            .is_square = true,
            .existing_sq = NULL,
         };
         matched = true;
      }
   } else if (sa->op == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 0));
      nir_scalar b_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sum, 1));
      if (match_nonneg_term(a, &t0) && match_nonneg_term(b_s, &t1))
         matched = true;
   }

   if (!matched || exp_term_equal(t0, t1))
      return false;

   *c_out = c;
   *t0_out = t0;
   *t1_out = t1;
   return true;
}

static bool
opt_separable_exp2(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      struct exp2_entry entries[32];
      unsigned count = 0;

      nir_foreach_instr(instr, block) {
         if (count >= ARRAY_SIZE(entries))
            break;
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_fexp2 || !is_fast_f32_alu(alu))
            continue;

         float c = 0.0f;
         struct exp_term t0, t1;
         if (!match_exp2_entry(alu, &c, &t0, &t1))
            continue;

         entries[count++] = (struct exp2_entry){
            .exp2_alu = alu,
            .c_bits = fui(c),
            .grouped = false,
         };
      }

      if (count < 4)
         continue;

      for (unsigned i = 0; i < count; i++) {
         if (entries[i].grouped)
            continue;

         unsigned group[32];
         struct exp_term group_t0[32], group_t1[32];
         float c = 0.0f;
         unsigned gcnt = 0;
         for (unsigned j = i; j < count; j++) {
            if (!entries[j].grouped && entries[j].c_bits == entries[i].c_bits) {
               entries[j].grouped = true;
               /* Re-read operands live from the still-live fexp2 so replacements
                * from earlier groups never leave stale base nir_def pointers. */
               float cj = 0.0f;
               struct exp_term t0, t1;
               if (match_exp2_entry(entries[j].exp2_alu, &cj, &t0, &t1) &&
                   fui(cj) == entries[i].c_bits) {
                  group[gcnt] = j;
                  group_t0[gcnt] = t0;
                  group_t1[gcnt] = t1;
                  c = cj;
                  gcnt++;
               }
            }
         }

         if (gcnt < 4)
            continue;

         /* Collect unique 1D terms across the group. */
         struct exp_term uniq[24];
         unsigned ucnt = 0;
         unsigned edge_u[32], edge_v[32];
         bool too_many_terms = false;

         for (unsigned k = 0; k < gcnt; k++) {
            struct exp_term ts[2] = {group_t0[k], group_t1[k]};
            unsigned idxs[2];
            for (unsigned side = 0; side < 2; side++) {
               unsigned found = ucnt;
               for (unsigned u = 0; u < ucnt; u++) {
                  if (exp_term_equal(uniq[u], ts[side])) {
                     found = u;
                     if (!uniq[u].existing_sq && ts[side].existing_sq)
                        uniq[u].existing_sq = ts[side].existing_sq;
                     break;
                  }
               }
               if (found == ucnt) {
                  if (ucnt >= 12) {
                     too_many_terms = true;
                     break;
                  }
                  uniq[ucnt++] = ts[side];
               }
               idxs[side] = found;
            }
            if (too_many_terms)
               break;
            edge_u[k] = idxs[0];
            edge_v[k] = idxs[1];
         }

         if (too_many_terms || ucnt + 2 > gcnt)
            continue;

         /* Cost check: require net FP32 ALU delta <= 0 and >= 2 SFUs saved. */
         unsigned alu_before = 2 * gcnt; /* sum + mul(*c) per 2D exp2 */
         unsigned alu_after = gcnt;      /* 1 fmul(eu, ev) per 2D exp2 */
         for (unsigned u = 0; u < ucnt; u++) {
            if (uniq[u].is_square) {
               if (uniq[u].existing_sq) {
                  /* Existing sq stays dead after rewrite -> counts in both. */
                  alu_before += 1;
                  alu_after += 2; /* sq + mul(*c) */
               } else {
                  alu_after += 2; /* sq + mul(*c) */
               }
            } else {
               alu_after += 1; /* mul(*c) */
            }
         }
         if (alu_after > alu_before)
            continue;

         /* Materialize each 1D fexp2(c * term) right after its base def (or at
          * block entry after phis when the base strictly dominates `block`). */
         nir_def *exp1d[12] = {NULL};
         for (unsigned u = 0; u < ucnt; u++) {
            nir_instr *base_i = nir_def_instr(uniq[u].base.def);
            if (base_i->block == block && base_i->type != nir_instr_type_phi)
               b.cursor = nir_after_instr(base_i);
            else
               b.cursor = nir_before_block_after_phis(block);
            b.fp_math_ctrl = nir_fp_fast_math;

            nir_def *val = nir_mov_scalar(&b, uniq[u].base);
            if (uniq[u].is_square)
               val = nir_fmul(&b, val, val);
            exp1d[u] = nir_fexp2(&b, nir_fmul_imm(&b, val, c));
         }

         for (unsigned k = 0; k < gcnt; k++) {
            struct exp2_entry *e = &entries[group[k]];
            b.cursor = nir_before_instr(&e->exp2_alu->instr);
            b.fp_math_ctrl = nir_fp_fast_math;
            nir_def_replace(&e->exp2_alu->def,
                            nir_fmul(&b, exp1d[edge_u[k]], exp1d[edge_v[k]]));
         }
         progress = true;
      }
   }

   return progress;
}

bool
agx_nir_opt_affine_fp(nir_shader *shader)
{
   /* Phase 1: Same-block cancellations & shared-sum FMA factoring so local
    * round-trips simplify before conjugate min/max and cross-block passes. */
   bool phase1 = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;
      bool impl_progress = false;

      if (opt_rcp_product(impl)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (opt_linear_cancellation(impl, false)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (opt_shared_sum_fma(impl)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (impl_progress)
         phase1 = true;
   }

   if (phase1)
      NIR_PASS(_, shader, nir_opt_dce);

   /* Phase 2: Conjugate min/max folding before cross-block linear cancellation
    * so local conjugates like max(Y+Cg, Y-Cg) fold cleanly without pulling
    * cross-block intermediates. */
   bool phase2 = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;
      if (opt_conjugate_minmax(impl)) {
         phase2 = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }
   }

   if (phase2)
      NIR_PASS(_, shader, nir_opt_dce);

   /* Phase 3: Cross-block linear cancellation, follow-up conjugate min/max,
    * Horner quadratic folding, and separable 2D fexp2. */
   bool phase3 = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;
      bool impl_progress = false;

      if (opt_linear_cancellation(impl, true)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (opt_conjugate_minmax(impl)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (opt_horner_quadratic(impl)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (opt_separable_exp2(impl)) {
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }

      if (impl_progress)
         phase3 = true;
   }

   return phase1 || phase2 || phase3;
}
