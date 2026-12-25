/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * A sum of n products needs n operations, and its first multiplication has
 * room for one more addend. Move a lone addition there:
 *
 *    x - (a * b + (c * d + e * f))  ->  -a * b + (-c * d + (-e * f + x))
 *
 * This is 1 - dot(n, m), for example, or the sum of two dot products.
 * nir_opt_algebraic_late does the same for some depths and signs, but never
 * for a constant x. AGX encodes the constant in the multiply-add.
 *
 * Runs after multiply-add fusion. Only touches operations that allow any
 * reassociation and contraction.
 *
 * AGX3B reads a 16-bit register as an operand of an FP32 multiply-add, but not
 * negated and not next to a constant addend. A product of such a value would
 * need a conversion after the change, so leave those sums alone there.
 */

/* Longer chains are accumulations, not dot products. */
#define MAX_PRODUCTS 4

static nir_alu_instr *
fast_fp32(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && def->num_components == 1 && def->bit_size == 32 &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

struct chain {
   nir_alu_instr *mul[MAX_PRODUCTS]; /* outermost first, last is the fmul */
   bool neg[MAX_PRODUCTS];
   unsigned n;
};

static bool
multiplies_half(const nir_alu_instr *mul)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *src = nir_def_as_alu_or_null(mul->src[i].src.ssa);
      while (src && src->op == nir_op_fneg)
         src = nir_def_as_alu_or_null(src->src[0].src.ssa);
      if (src && src->op == nir_op_f2f32 && src->src[0].src.ssa->bit_size == 16)
         return true;
   }
   return false;
}

static bool
get_chain(nir_alu_instr *add, unsigned s, bool agx3b, struct chain *c)
{
   nir_def *def = add->src[s].src.ssa;
   bool neg = false;
   c->n = 0;

   while (true) {
      nir_alu_instr *alu = fast_fp32(def);
      if (!alu || !list_is_singular(&def->uses) ||
          alu->instr.block != add->instr.block)
         return false;

      if (alu->op == nir_op_fneg) {
         neg = !neg;
         def = alu->src[0].src.ssa;
         continue;
      }

      if ((alu->op != nir_op_ffma && alu->op != nir_op_fmul) ||
          c->n == MAX_PRODUCTS || (agx3b && multiplies_half(alu)))
         return false;

      c->mul[c->n] = alu;
      c->neg[c->n++] = neg;
      if (alu->op == nir_op_fmul)
         return true;
      def = alu->src[2].src.ssa;
   }
}

static bool
fuse(nir_builder *b, nir_alu_instr *add, void *data)
{
   if (add->op != nir_op_fadd || !fast_fp32(&add->def))
      return false;

   const bool agx3b = *(const bool *)data;
   struct chain c[2];
   bool ok[2] = {
      get_chain(add, 0, agx3b, &c[0]),
      get_chain(add, 1, agx3b, &c[1]),
   };
   if (!ok[0] && !ok[1])
      return false;

   /* The addend delays the whole chain, so extend the shorter one. */
   unsigned s = ok[0] && ok[1] ? c[1].n < c[0].n : ok[1];
   nir_scalar x = nir_get_scalar(add->src[!s].src.ssa, add->src[!s].swizzle[0]);

   /* Leave the operations where they are if the addend is available there, so
    * that their other operands do not live longer.
    */
   nir_instr *leaf = &c[s].mul[c[s].n - 1]->instr;
   nir_instr *def = nir_def_instr(x.def);
   const bool in_place =
      nir_src_is_const(add->src[!s].src) ||
      (def->block == leaf->block ? def->index < leaf->index
                                 : nir_block_dominates(def->block, leaf->block));

   nir_def *sum = NULL;
   for (unsigned i = c[s].n; i-- > 0;) {
      nir_alu_instr *mul = c[s].mul[i];
      b->cursor = nir_before_instr(in_place ? &mul->instr : &add->instr);
      b->fp_math_ctrl = nir_fp_fast_math;
      if (!sum)
         sum = nir_src_is_const(add->src[!s].src)
                  ? nir_imm_intN_t(b, nir_scalar_as_uint(x), 32)
                  : nir_channel(b, x.def, x.comp);

      nir_def *f0 = nir_ssa_for_alu_src(b, mul, 0);
      nir_def *f1 = nir_ssa_for_alu_src(b, mul, 1);
      if (c[s].neg[i])
         f0 = nir_fneg(b, f0);
      sum = nir_ffma(b, f0, f1, sum);
      nir_def_instr(sum)->index = in_place ? mul->instr.index : add->instr.index;
   }

   nir_def_replace(&add->def, sum);
   return true;
}

struct factor_term {
   nir_scalar a;
   nir_scalar b;
   bool neg;
   nir_alu_instr *fma;
   nir_alu_instr *mul;
};

static bool
same_fp32_scalar(nir_scalar a, nir_scalar b)
{
   return nir_scalar_equal(a, b) ||
          (nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
           nir_scalar_as_uint(a) == nir_scalar_as_uint(b));
}

static nir_scalar
strip_fp32_fneg(nir_scalar s, bool *neg, nir_block *block, bool require_single)
{
   while (true) {
      nir_alu_instr *alu = fast_fp32(s.def);
      if (!alu || alu->op != nir_op_fneg || alu->instr.block != block)
         break;
      if (require_single && !list_is_singular(&s.def->uses))
         break;
      *neg = !*neg;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   return s;
}

static nir_scalar
fp32_alu_src(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
}

/* Match a product K * a * b in a fast FP32 fma/fmul whose inner fmul is
 * single-use and in the same block. If `want_k` is non-NULL, match that exact
 * common factor K; otherwise populate `candidates` (up to 6).
 */
static unsigned
match_factor_product(nir_alu_instr *op, nir_block *block, bool agx3b,
                     const nir_scalar *want_k, nir_scalar candidates[6],
                     struct factor_term *out)
{
   if (agx3b && multiplies_half(op))
      return 0;

   unsigned n_cand = 0;
   for (unsigned side = 0; side < 2; ++side) {
      bool neg_outer = false;
      nir_scalar s_mul =
         strip_fp32_fneg(fp32_alu_src(op, side), &neg_outer, block, true);
      nir_scalar s_other =
         strip_fp32_fneg(fp32_alu_src(op, 1 - side), &neg_outer, block, true);

      nir_alu_instr *mul = fast_fp32(s_mul.def);
      if (!mul || mul->op != nir_op_fmul || mul->instr.block != block ||
          !list_is_singular(&mul->def.uses) ||
          (agx3b && multiplies_half(mul)))
         continue;

      bool neg_inner = neg_outer;
      nir_scalar m0 =
         strip_fp32_fneg(fp32_alu_src(mul, 0), &neg_inner, block, true);
      nir_scalar m1 =
         strip_fp32_fneg(fp32_alu_src(mul, 1), &neg_inner, block, true);

      /* Form 1: s_other * (m0 * m1) -> K = s_other, term = (m0, m1) */
      if (want_k) {
         if (same_fp32_scalar(s_other, *want_k)) {
            *out = (struct factor_term){
               .a = m0, .b = m1, .neg = neg_inner, .fma = op, .mul = mul,
            };
            return 1;
         }
      } else if (n_cand < 6) {
         candidates[n_cand++] = s_other;
      }

      /* Form 2: (m0 * m1) * s_other -> K = m0 (term m1, s_other) or K = m1 */
      for (unsigned mi = 0; mi < 2; ++mi) {
         nir_scalar k = mi == 0 ? m0 : m1;
         nir_scalar partner = mi == 0 ? m1 : m0;
         if (want_k) {
            if (same_fp32_scalar(k, *want_k)) {
               *out = (struct factor_term){
                  .a = partner,
                  .b = s_other,
                  .neg = neg_inner,
                  .fma = op,
                  .mul = mul,
               };
               return 1;
            }
         } else if (n_cand < 6) {
            candidates[n_cand++] = k;
         }
      }
   }
   return n_cand;
}

/*
 * Factor a common multiplier K out of a chain of fast-math multiply-adds
 * whose multiplied operands are single-use products:
 *
 *    fma(K, a2*b2, fma(K, a1*b1, fma(K, a0*b0, c)))
 *       -> fma(K, fma(a2, b2, fma(a1, b1, a0*b0)), c)
 *
 * and likewise when K is folded into each inner product:
 *
 *    fma(K*a2, b2, fma(K*a1, b1, fma(K*a0, b0, c)))
 *       -> fma(K, fma(a2, b2, fma(a1, b1, a0*b0)), c)
 *
 * Each chain of n >= 2 terms drops from 2n FP32 operations to n + 1.
 */
static bool
factor_common_fma(nir_builder *b, nir_alu_instr *root, void *data)
{
   if (root->op != nir_op_ffma || !fast_fp32(&root->def))
      return false;

   const bool agx3b = *(const bool *)data;
   nir_block *block = root->instr.block;

   nir_scalar candidates[6];
   unsigned n_cand =
      match_factor_product(root, block, agx3b, NULL, candidates, NULL);
   if (!n_cand)
      return false;

   /* Only start at the outermost FMA of a common-factor chain so sub-chains
    * are not prematurely broken, while still factoring a chain whose result
    * feeds an unrelated outer FMA addend. */
   if (list_is_singular(&root->def.uses)) {
      nir_src *use = list_first_entry(&root->def.uses, nir_src, use_link);
      if (!nir_src_is_if(use)) {
         nir_instr *user = nir_src_use_instr(use);
         if (user->block == block && user->type == nir_instr_type_alu) {
            nir_alu_instr *ualu = nir_instr_as_alu(user);
            if (fast_fp32(&ualu->def) && ualu->op == nir_op_ffma &&
                fp32_alu_src(ualu, 2).def == &root->def) {
               struct factor_term dummy;
               for (unsigned ci = 0; ci < n_cand; ++ci) {
                  if (match_factor_product(ualu, block, agx3b, &candidates[ci],
                                           NULL, &dummy))
                     return false;
               }
            }
         }
      }
   }

   struct factor_term best_terms[MAX_PRODUCTS];
   unsigned best_n = 0;
   nir_scalar best_k = {0};
   nir_scalar best_addend = {0};
   bool best_has_addend = false;

   for (unsigned ci = 0; ci < n_cand; ++ci) {
      nir_scalar k = candidates[ci];
      struct factor_term terms[MAX_PRODUCTS];
      unsigned n = 0;
      nir_alu_instr *cur = root;
      nir_scalar addend = {0};
      bool has_addend = false;

      while (n < MAX_PRODUCTS) {
         if (!match_factor_product(cur, block, agx3b, &k, NULL, &terms[n]))
            break;
         n++;

         if (cur->op == nir_op_fmul) {
            has_addend = false;
            break;
         }

         nir_scalar acc = fp32_alu_src(cur, 2);
         addend = acc;
         has_addend = true;

         nir_alu_instr *next = fast_fp32(acc.def);
         if (!next || next->instr.block != block ||
             !list_is_singular(&next->def.uses) ||
             (next->op != nir_op_ffma && next->op != nir_op_fmul))
            break;
         cur = next;
      }

      if (n >= 2 && n > best_n) {
         best_n = n;
         best_k = k;
         best_addend = addend;
         best_has_addend = has_addend;
         memcpy(best_terms, terms, n * sizeof(terms[0]));
      }
   }

   if (best_n < 2)
      return false;

   /* Avoid breaking AGX3B half-float FMA rules if we need to negate a term. */
   if (agx3b) {
      for (unsigned i = 0; i < best_n; ++i) {
         if (best_terms[i].neg) {
            for (unsigned s = 0; s < 2; ++s) {
               nir_scalar sc = s == 0 ? best_terms[i].a : best_terms[i].b;
               nir_alu_instr *src = nir_def_as_alu_or_null(sc.def);
               if (src && src->op == nir_op_f2f32 &&
                   src->src[0].src.ssa->bit_size == 16)
                  return false;
            }
         }
      }
   }

   b->cursor = nir_before_instr(&root->instr);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_def *dot = NULL;
   for (unsigned i = best_n; i-- > 0;) {
      nir_def *a = nir_mov_scalar(b, best_terms[i].a);
      nir_def *bb = nir_mov_scalar(b, best_terms[i].b);
      if (best_terms[i].neg)
         a = nir_fneg(b, a);
      dot = dot ? nir_ffma(b, a, bb, dot) : nir_fmul(b, a, bb);
   }

   nir_def *k_def = nir_mov_scalar(b, best_k);
   nir_def *res = best_has_addend
                     ? nir_ffma(b, k_def, dot, nir_mov_scalar(b, best_addend))
                     : nir_fmul(b, k_def, dot);
   nir_def_replace(&root->def, res);
   return true;
}

bool
agx_nir_fuse_sum_addend(nir_shader *nir, bool agx3b)
{
   /* Two shaders that compute one position must agree on its rounding, and
    * not all of them say so.
    */
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_instr_index);
   }
   bool progress =
      nir_shader_alu_pass(nir, fuse, nir_metadata_control_flow, &agx3b);
   progress |= nir_shader_alu_pass(nir, factor_common_fma,
                                   nir_metadata_control_flow, &agx3b);
   return progress;
}
