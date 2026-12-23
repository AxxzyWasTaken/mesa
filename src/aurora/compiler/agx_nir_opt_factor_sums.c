/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/*
 * Pull a factor shared by the products of a sum out of the sum:
 *
 *    n.x * (v.x * s) + n.y * (v.y * s) + n.z * (v.z * s)
 *       ->  s * (n.x * v.x + n.y * v.y + n.z * v.z)
 *
 * This is the dot product of a vector with a normalized one, or a weighted sum
 * of the channels of a scaled colour. nir_opt_algebraic only knows
 * a * b + a * c with the factor directly in both products, so a negation or a
 * third factor hides it.
 *
 * Runs on fmul and fadd, before multiply-add fusion and after reassociation. A
 * product that reassociation has shared with another expression has several
 * uses and is left alone. Only touches operations that allow any reassociation,
 * contraction and transformation. Leaves half floats alone, because a scale
 * often is what keeps their products in range.
 *
 * The count of operations decides. It assumes that every addition of a product
 * fuses, that operations on uniforms move to the preamble, and that operations
 * on values from outside of a loop move out of the loop.
 */

#define MAX_TERMS   12
#define MAX_FACTORS 6

enum rank {
   RANK_UNIFORM,
   RANK_INVARIANT,
   RANK_VARYING,
   NUM_RANKS,
};

static const unsigned rank_cost[NUM_RANKS] = {0, 1, 16};

struct factor {
   nir_scalar s;
   enum rank rank;
};

/* A product. The empty product is one. */
struct term {
   struct factor f[MAX_FACTORS];
   unsigned n;
   bool neg;
};

struct sum {
   struct term t[MAX_TERMS];
   unsigned n;
};

struct context {
   nir_builder b;
   nir_block *block;
   nir_loop *loop;
};

static nir_alu_instr *
fast_alu(nir_def *def, nir_op op)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && alu->op == op && def->num_components == 1 &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

/* An operation that goes away with its only use, in the block of that use. */
static nir_alu_instr *
interior_alu(const struct context *ctx, nir_scalar s, nir_op op)
{
   nir_alu_instr *alu = fast_alu(s.def, op);
   return alu && alu->instr.block == ctx->block &&
                list_is_singular(&s.def->uses)
             ? alu
             : NULL;
}

static enum rank
get_rank(const struct context *ctx, nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return RANK_UNIFORM;

   if (ctx->loop) {
      const unsigned block = nir_def_block(s.def)->index;
      nir_block *first = nir_loop_first_block(ctx->loop);
      nir_block *last = nir_loop_last_block(ctx->loop);
      if (block >= first->index && block <= last->index)
         return RANK_VARYING;
   }

   if (!s.def->divergent)
      return RANK_UNIFORM;

   return ctx->loop ? RANK_INVARIANT : RANK_VARYING;
}

static nir_scalar
alu_src(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
}

/* reserve is the number of factors that the caller still has to add. */
static void
add_factors(const struct context *ctx, struct term *t, nir_scalar s,
            unsigned reserve)
{
   nir_alu_instr *alu;

   while ((alu = fast_alu(s.def, nir_op_fneg))) {
      t->neg = !t->neg;
      s = alu_src(alu, 0);
   }

   alu = interior_alu(ctx, s, nir_op_fmul);
   if (alu && t->n + reserve + 2 <= MAX_FACTORS) {
      add_factors(ctx, t, alu_src(alu, 0), reserve + 1);
      add_factors(ctx, t, alu_src(alu, 1), reserve);
   } else {
      t->f[t->n++] = (struct factor){s, get_rank(ctx, s)};
   }
}

static void
add_terms(const struct context *ctx, struct sum *sum, nir_scalar s, bool neg,
          unsigned reserve)
{
   nir_scalar x = s;
   bool x_neg = neg;
   nir_alu_instr *alu;

   while ((alu = interior_alu(ctx, x, nir_op_fneg))) {
      x_neg = !x_neg;
      x = alu_src(alu, 0);
   }

   alu = interior_alu(ctx, x, nir_op_fadd);
   if (alu && sum->n + reserve + 2 <= MAX_TERMS) {
      add_terms(ctx, sum, alu_src(alu, 0), x_neg, reserve + 1);
      add_terms(ctx, sum, alu_src(alu, 1), x_neg, reserve);
   } else {
      struct term *t = &sum->t[sum->n++];
      *t = (struct term){.neg = neg};
      add_factors(ctx, t, s, 0);
   }
}

static enum rank
term_rank(const struct term *t)
{
   enum rank rank = RANK_UNIFORM;
   for (unsigned i = 0; i < t->n; ++i)
      rank = MAX2(rank, t->f[i].rank);
   return rank;
}

static enum rank
sum_rank(const struct sum *sum)
{
   enum rank rank = RANK_UNIFORM;
   for (unsigned i = 0; i < sum->n; ++i)
      rank = MAX2(rank, term_rank(&sum->t[i]));
   return rank;
}

/* Operations of a rank to combine nr values of it and those below it. */
static unsigned
nr_ops(const unsigned nr[NUM_RANKS], enum rank rank)
{
   bool below = false;
   for (unsigned r = 0; r < rank; ++r)
      below |= nr[r] > 0;

   return nr[rank] ? nr[rank] - 1 + below : 0;
}

static unsigned
sum_cost(const struct sum *sum)
{
   unsigned cost = 0, nr_terms[NUM_RANKS] = {0}, nr_products[NUM_RANKS] = {0};

   for (unsigned i = 0; i < sum->n; ++i) {
      const struct term *t = &sum->t[i];
      const enum rank rank = term_rank(t);
      unsigned nr[NUM_RANKS] = {0};

      for (unsigned j = 0; j < t->n; ++j)
         nr[t->f[j].rank]++;
      for (unsigned r = 0; r < NUM_RANKS; ++r)
         cost += nr_ops(nr, r) * rank_cost[r];

      nr_terms[rank]++;
      nr_products[rank] += nr_ops(nr, rank) > 0;
   }

   for (unsigned r = 0; r < NUM_RANKS; ++r) {
      const unsigned adds = nr_ops(nr_terms, r);
      cost += (adds - MIN2(adds, nr_products[r])) * rank_cost[r];
   }

   return cost;
}

static int
find_factor(const struct term *t, nir_scalar s)
{
   for (unsigned i = 0; i < t->n; ++i) {
      if (nir_scalar_equal(t->f[i].s, s))
         return i;
   }
   return -1;
}

/* Split the sum into factor * inner + outer. The product is the last term of
 * outer, with room for inner as its second factor.
 */
static unsigned
split_sum(const struct sum *sum, struct factor factor, struct sum *inner,
          struct sum *outer)
{
   unsigned nr_neg = 0;
   inner->n = outer->n = 0;

   for (unsigned i = 0; i < sum->n; ++i) {
      const int f = find_factor(&sum->t[i], factor.s);
      if (f < 0) {
         outer->t[outer->n++] = sum->t[i];
      } else {
         struct term *t = &inner->t[inner->n++];
         *t = sum->t[i];
         t->f[f] = t->f[--t->n];
         nr_neg += t->neg;
      }
   }

   /* Negate the shared factor rather than every term. */
   const bool neg = nr_neg == inner->n;
   for (unsigned i = 0; neg && i < inner->n; ++i)
      inner->t[i].neg = false;

   struct term *product = &outer->t[outer->n++];
   *product = (struct term){.neg = neg, .n = 2, .f = {factor}};
   product->f[1].rank = sum_rank(inner);

   return inner->n;
}

static bool
find_split(const struct sum *sum, struct sum *inner, struct sum *outer)
{
   unsigned best_cost = sum_cost(sum);
   struct factor best;
   bool found = false;

   /* The last term has no other to share a factor with that was not seen. */
   for (unsigned i = 0; i + 1 < sum->n; ++i) {
      for (unsigned j = 0; j < sum->t[i].n; ++j) {
         const struct factor factor = sum->t[i].f[j];
         if (split_sum(sum, factor, inner, outer) < 2)
            continue;

         const unsigned cost = sum_cost(inner) + sum_cost(outer);
         if (cost < best_cost) {
            best_cost = cost;
            best = factor;
            found = true;
         }
      }
   }

   if (found)
      split_sum(sum, best, inner, outer);
   return found;
}

/* Combine the lower ranks first, so that they can move. */
static nir_def *
build_product(nir_builder *b, const struct term *t, unsigned bit_size)
{
   nir_def *def = NULL;

   for (unsigned r = 0; r < NUM_RANKS; ++r) {
      for (unsigned i = 0; i < t->n; ++i) {
         if (t->f[i].rank == r) {
            nir_def *x = nir_mov_scalar(b, t->f[i].s);
            def = def ? nir_fmul(b, def, x) : x;
         }
      }
   }

   return def ? def : nir_imm_floatN_t(b, 1.0, bit_size);
}

static nir_def *
build_sum(nir_builder *b, struct sum *sum, unsigned bit_size)
{
   struct sum inner, outer;

   while (find_split(sum, &inner, &outer)) {
      nir_def *def = build_sum(b, &inner, bit_size);
      outer.t[outer.n - 1].f[1].s = nir_get_scalar(def, 0);
      *sum = outer;
   }

   /* Of each rank, start with a value that is not a product, to add all
    * products to something.
    */
   nir_def *def = NULL;
   for (unsigned r = 0; r < NUM_RANKS; ++r) {
      for (unsigned products = 0; products < 2; ++products) {
         for (unsigned i = 0; i < sum->n; ++i) {
            const struct term *t = &sum->t[i];
            if (term_rank(t) != r || (t->n > 1) != products)
               continue;

            nir_def *x = build_product(b, t, bit_size);
            if (t->neg)
               x = nir_fneg(b, x);
            def = def ? nir_fadd(b, def, x) : x;
         }
      }
   }

   return def;
}

static bool
is_interior(const struct context *ctx, nir_def *def)
{
   while (list_is_singular(&def->uses)) {
      nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
      if (alu->instr.block != ctx->block)
         return false;
      if (fast_alu(&alu->def, nir_op_fadd))
         return true;
      if (!fast_alu(&alu->def, nir_op_fneg))
         return false;
      def = &alu->def;
   }

   return false;
}

static nir_loop *
get_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

bool
agx_nir_opt_factor_sums(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      struct context ctx = {.b = nir_builder_create(impl)};

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_divergence);

      nir_foreach_block(block, impl) {
         ctx.block = block;
         ctx.loop = get_loop(block);

         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_def *def = &nir_instr_as_alu(instr)->def;
            if (def->bit_size < 32 || !fast_alu(def, nir_op_fadd) ||
                is_interior(&ctx, def))
               continue;

            nir_alu_instr *add = nir_instr_as_alu(instr);
            struct sum sum = {.n = 0}, inner, outer;
            add_terms(&ctx, &sum, alu_src(add, 0), false, 1);
            add_terms(&ctx, &sum, alu_src(add, 1), false, 0);
            if (!find_split(&sum, &inner, &outer))
               continue;

            ctx.b.cursor = nir_before_instr(instr);
            ctx.b.fp_math_ctrl = nir_fp_fast_math;
            nir_def_replace(def, build_sum(&ctx.b, &sum, def->bit_size));
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
