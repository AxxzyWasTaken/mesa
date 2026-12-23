/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * Temporal and spatial filters accumulate the moments of a neighbourhood and
 * skip some of the texels:
 *
 *    if (valid) { m1 += x; m2 += x * x; }
 *
 * This becomes a sum and a select for each accumulator. Skip the texel once
 * instead, by accumulating zero:
 *
 *    x = valid ? x : 0; m1 += x; m2 += x * x;
 *
 * This only considers sums where nothing but the texel and constants contribute
 * to the addend. Any other factor could be infinite or NaN when the texel is
 * not valid, and its product with zero would be NaN.
 *
 * Runs before multiply-add fusion, on operations that allow any transformation.
 */

/* select = add_if_true == condition ? sum + addend(x) : sum */
struct conditional_sum {
   nir_alu_instr *select;
   nir_scalar condition;
   nir_scalar x;
   nir_scalar factor; /* The other factor of the addend, if it is a product. */
   bool add_if_true;
   bool negate;
   bool done;
};

static nir_alu_instr *
fast_alu(nir_scalar s, nir_op op)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(s.def);
   return alu && alu->op == op && alu->def.num_components == 1 &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

static nir_scalar
strip_neg(nir_scalar s, bool *negate)
{
   while (fast_alu(s, nir_op_fneg)) {
      s = nir_scalar_chase_alu_src(s, 0);
      *negate = !*negate;
   }
   return s;
}

static bool
match_addend(struct conditional_sum *c, nir_scalar s)
{
   s = strip_neg(s, &c->negate);
   c->factor = (nir_scalar){0};

   if (!fast_alu(s, nir_op_fmul) || !list_is_singular(&s.def->uses)) {
      c->x = s;
      return !nir_scalar_is_const(s);
   }

   nir_scalar a = strip_neg(nir_scalar_chase_alu_src(s, 0), &c->negate);
   nir_scalar b = strip_neg(nir_scalar_chase_alu_src(s, 1), &c->negate);
   if (nir_scalar_is_const(a))
      SWAP(a, b);

   c->x = a;
   c->factor = b;
   return !nir_scalar_is_const(a) &&
          (nir_scalar_equal(a, b) ||
           (nir_scalar_is_const(b) && isfinite(nir_scalar_as_float(b))));
}

static bool
match(struct conditional_sum *c, nir_alu_instr *select)
{
   if (select->op != nir_op_bcsel || select->def.num_components != 1)
      return false;

   const nir_scalar s = nir_get_scalar(&select->def, 0);
   for (unsigned arm = 1; arm <= 2; ++arm) {
      const nir_scalar add = nir_scalar_chase_alu_src(s, arm);
      const nir_scalar sum = nir_scalar_chase_alu_src(s, 3 - arm);

      if (!fast_alu(add, nir_op_fadd) || !list_is_singular(&add.def->uses))
         continue;

      for (unsigned i = 0; i < 2; ++i) {
         if (!nir_scalar_equal(nir_scalar_chase_alu_src(add, i), sum))
            continue;

         *c = (struct conditional_sum){
            .select = select,
            .condition = nir_scalar_chase_alu_src(s, 0),
            .add_if_true = arm == 1,
         };
         if (match_addend(c, nir_scalar_chase_alu_src(add, 1 - i)))
            return true;
      }
   }

   return false;
}

static bool
same_texel(const struct conditional_sum *a, const struct conditional_sum *b)
{
   return nir_scalar_equal(a->x, b->x) &&
          nir_scalar_equal(a->condition, b->condition) &&
          a->add_if_true == b->add_if_true;
}

static void
rewrite(nir_builder *b, const struct conditional_sum *c, nir_def *x)
{
   b->cursor = nir_before_instr(&c->select->instr);

   nir_def *addend = x;
   if (c->factor.def) {
      addend = nir_fmul(b, x,
                        nir_scalar_equal(c->x, c->factor)
                           ? x
                           : nir_mov_scalar(b, c->factor));
   }
   if (c->negate)
      addend = nir_fneg(b, addend);

   /* The sum may be the result of a select that was already rewritten. Leave
    * the old select to dead code elimination, because later matches may use it.
    */
   nir_scalar sum = nir_scalar_chase_alu_src(nir_get_scalar(&c->select->def, 0),
                                             c->add_if_true ? 2 : 1);
   nir_def_rewrite_uses(&c->select->def,
                        nir_fadd(b, nir_mov_scalar(b, sum), addend));
}

bool
agx_nir_opt_conditional_sums(nir_shader *shader)
{
   bool progress = false;
   struct util_dynarray sums = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_foreach_block(block, impl) {
         util_dynarray_clear(&sums);

         nir_foreach_instr(instr, block) {
            struct conditional_sum c;
            if (instr->type == nir_instr_type_alu &&
                match(&c, nir_instr_as_alu(instr)))
               util_dynarray_append(&sums, c);
         }

         util_dynarray_foreach(&sums, struct conditional_sum, first) {
            nir_def *x = NULL;
            if (first->done)
               continue;

            /* The sums of a texel are close to each other. */
            struct conditional_sum *end =
               MIN2(first + 64, util_dynarray_end(&sums));
            for (struct conditional_sum *c = first + 1; c < end; ++c) {
               if (c->done || !same_texel(first, c))
                  continue;

               if (!x) {
                  b.cursor = nir_before_instr(&first->select->instr);
                  nir_def *value = nir_mov_scalar(&b, first->x);
                  nir_def *zero = nir_imm_floatN_t(&b, 0.0, value->bit_size);
                  nir_def *condition = nir_mov_scalar(&b, first->condition);
                  x = first->add_if_true
                         ? nir_bcsel(&b, condition, value, zero)
                         : nir_bcsel(&b, condition, zero, value);
               }

               rewrite(&b, c, x);
               c->done = true;
            }

            if (x) {
               rewrite(&b, first, x);
               impl_progress = true;
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&sums);
   return progress;
}
