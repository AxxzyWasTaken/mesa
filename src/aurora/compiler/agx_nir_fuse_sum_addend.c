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
   return nir_shader_alu_pass(nir, fuse, nir_metadata_control_flow, &agx3b);
}
