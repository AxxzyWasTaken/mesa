/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <string.h>
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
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

#define MAX_TERMS   16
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
   bool allow_ffma;
   unsigned max_terms;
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

   if ((alu = interior_alu(ctx, x, nir_op_fadd)) &&
       sum->n + reserve + 2 <= ctx->max_terms) {
      add_terms(ctx, sum, alu_src(alu, 0), x_neg, reserve + 1);
      add_terms(ctx, sum, alu_src(alu, 1), x_neg, reserve);
   } else if (ctx->allow_ffma && (alu = interior_alu(ctx, x, nir_op_ffma)) &&
              sum->n + reserve + 2 <= ctx->max_terms) {
      add_terms(ctx, sum, alu_src(alu, 2), x_neg, reserve + 1);
      struct term *t = &sum->t[sum->n++];
      *t = (struct term){.neg = x_neg};
      add_factors(ctx, t, alu_src(alu, 0), 1);
      add_factors(ctx, t, alu_src(alu, 1), 0);
   } else {
      struct term *t = &sum->t[sum->n++];
      *t = (struct term){.neg = neg};
      add_factors(ctx, t, s, 0);
   }
}

static void
collect_sum(const struct context *ctx, nir_alu_instr *root, struct sum *sum)
{
   sum->n = 0;
   if (root->op == nir_op_fadd) {
      add_terms(ctx, sum, alu_src(root, 0), false, 1);
      add_terms(ctx, sum, alu_src(root, 1), false, 0);
   } else {
      assert(root->op == nir_op_ffma);
      add_terms(ctx, sum, alu_src(root, 2), false, 1);
      struct term *t = &sum->t[sum->n++];
      *t = (struct term){.neg = false};
      add_factors(ctx, t, alu_src(root, 0), 1);
      add_factors(ctx, t, alu_src(root, 1), 0);
   }
}

static int
cmp_scalar(nir_scalar a, nir_scalar b)
{
   if (a.def->index != b.def->index)
      return a.def->index < b.def->index ? -1 : 1;
   if (a.comp != b.comp)
      return a.comp < b.comp ? -1 : 1;
   return 0;
}

static void
sort_scalars(nir_scalar *s, unsigned n)
{
   for (unsigned i = 1; i < n; ++i) {
      nir_scalar key = s[i];
      unsigned j = i;
      while (j > 0 && cmp_scalar(s[j - 1], key) > 0) {
         s[j] = s[j - 1];
         j--;
      }
      s[j] = key;
   }
}

struct inner_sum_entry {
   unsigned n;
   unsigned count;
   unsigned last_sum_id;
   nir_scalar s[MAX_TERMS];
};

static uint32_t
hash_inner_sum_entry(const void *key)
{
   const struct inner_sum_entry *e = key;
   uint32_t h = 2166136261u ^ e->n;
   for (unsigned i = 0; i < e->n; ++i) {
      h = (h ^ e->s[i].def->index) * 16777619u;
      h = (h ^ e->s[i].comp) * 16777619u;
   }
   return h;
}

static bool
equal_inner_sum_entry(const void *a, const void *b)
{
   const struct inner_sum_entry *ea = a;
   const struct inner_sum_entry *eb = b;
   if (ea->n != eb->n)
      return false;
   for (unsigned i = 0; i < ea->n; ++i) {
      if (!nir_scalar_equal(ea->s[i], eb->s[i]))
         return false;
   }
   return true;
}

static bool
extract_pure_inner_key(const struct sum *inner, struct inner_sum_entry *key)
{
   if (inner->n < 2)
      return false;

   const bool neg = inner->t[0].neg;
   for (unsigned i = 0; i < inner->n; ++i) {
      if (inner->t[i].n != 1 || inner->t[i].neg != neg)
         return false;
      key->s[i] = inner->t[i].f[0].s;
   }
   key->n = inner->n;
   key->count = 0;
   key->last_sum_id = 0;
   sort_scalars(key->s, key->n);
   return true;
}

static void
record_shared_inner_sums(struct hash_table *shared, void *memctx,
                         const struct sum *sum, unsigned sum_id)
{
   if (sum->n < 4)
      return;

   for (unsigned i = 0; i + 1 < sum->n; ++i) {
      if (sum->t[i].n != 2)
         continue;
      for (unsigned j = 0; j < 2; ++j) {
         const nir_scalar factor = sum->t[i].f[j].s;
         bool seen_earlier = false;
         for (unsigned p = 0; p < i && !seen_earlier; ++p) {
            if (sum->t[p].n != 2)
               continue;
            for (unsigned q = 0; q < 2; ++q) {
               if (nir_scalar_equal(sum->t[p].f[q].s, factor)) {
                  seen_earlier = true;
                  break;
               }
            }
         }
         if (seen_earlier)
            continue;

         struct inner_sum_entry key = {.n = 0};
         bool valid = true;
         bool neg = false;
         for (unsigned k = 0; k < sum->n; ++k) {
            int fidx = -1;
            for (unsigned q = 0; q < sum->t[k].n; ++q) {
               if (nir_scalar_equal(sum->t[k].f[q].s, factor)) {
                  fidx = (int)q;
                  break;
               }
            }
            if (fidx < 0)
               continue;
            if (sum->t[k].n != 2) {
               valid = false;
               break;
            }
            if (key.n == 0)
               neg = sum->t[k].neg;
            else if (sum->t[k].neg != neg) {
               valid = false;
               break;
            }
            key.s[key.n++] = sum->t[k].f[1 - fidx].s;
         }

         if (!valid || key.n < 2)
            continue;

         sort_scalars(key.s, key.n);
         uint32_t h = hash_inner_sum_entry(&key);
         struct hash_entry *he =
            _mesa_hash_table_search_pre_hashed(shared, h, &key);
         if (he) {
            struct inner_sum_entry *e = he->data;
            if (e->last_sum_id != sum_id) {
               e->last_sum_id = sum_id;
               e->count++;
            }
         } else {
            struct inner_sum_entry *e =
               rzalloc(memctx, struct inner_sum_entry);
            *e = key;
            e->count = 1;
            e->last_sum_id = sum_id;
            _mesa_hash_table_insert_pre_hashed(shared, h, e, e);
         }
      }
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
find_split(const struct sum *sum, struct hash_table *shared, struct sum *inner,
           struct sum *outer)
{
   unsigned best_cost = sum_cost(sum);
   struct factor best;
   bool found = false;
   bool best_is_shared = false;
   unsigned best_shared_n = 0;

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
            best_is_shared = false;
         } else if (cost == best_cost && (!found || best_is_shared) &&
                    shared != NULL && inner->n > best_shared_n) {
            struct inner_sum_entry key;
            if (extract_pure_inner_key(inner, &key)) {
               uint32_t h = hash_inner_sum_entry(&key);
               struct hash_entry *he =
                  _mesa_hash_table_search_pre_hashed(shared, h, &key);
               if (he && ((struct inner_sum_entry *)he->data)->count >= 2) {
                  best = factor;
                  found = true;
                  best_is_shared = true;
                  best_shared_n = inner->n;
               }
            }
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
build_balanced_scalar_sum(nir_builder *b, const nir_scalar *s, unsigned n)
{
   nir_def *cur[MAX_TERMS];
   for (unsigned i = 0; i < n; ++i)
      cur[i] = nir_mov_scalar(b, s[i]);

   while (n > 1) {
      unsigned out = 0;
      for (unsigned i = 0; i + 1 < n; i += 2)
         cur[out++] = nir_fadd(b, cur[i], cur[i + 1]);
      if (n & 1)
         cur[out++] = cur[n - 1];
      n = out;
   }
   return cur[0];
}

static nir_def *
build_sum(nir_builder *b, struct sum *sum, struct hash_table *shared,
          unsigned bit_size)
{
   struct sum inner, outer;

   while (find_split(sum, shared, &inner, &outer)) {
      nir_def *def = build_sum(b, &inner, shared, bit_size);
      outer.t[outer.n - 1].f[1].s = nir_get_scalar(def, 0);
      *sum = outer;
   }

   /* Emit pure single-factor sums in canonical operand order as a balanced tree
    * when cross-sum sharing is active so CSE deduplicates identical sub-sums
    * across sibling rows regardless of their original FMA interleaving. */
   if (shared != NULL && sum->n >= 2) {
      struct inner_sum_entry key;
      if (extract_pure_inner_key(sum, &key)) {
         nir_def *def = build_balanced_scalar_sum(b, key.s, key.n);
         return sum->t[0].neg ? nir_fneg(b, def) : def;
      }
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
      if (ctx->allow_ffma && fast_alu(&alu->def, nir_op_ffma) &&
          use == &alu->src[2].src)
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

#define MAX_CSCALE_TERMS 32u

struct cscale_term {
   nir_alu_instr *prod;
   uint8_t slot;
   nir_alu_instr *w_mul;
   nir_scalar v_src;
};

struct cscale_root {
   nir_alu_instr *outer;
   uint8_t scale_slot;
   nir_scalar scale;
   uint32_t cbits;
   float cval;
   unsigned nterms;
   struct cscale_term terms[MAX_CSCALE_TERMS];
};

static bool
match_const_fmul_in_block(nir_scalar s, nir_block *block,
                          nir_alu_instr **mul_out, nir_scalar *var_out,
                          uint32_t *cbits_out, float *cval_out)
{
   nir_alu_instr *mul = fast_alu(s.def, nir_op_fmul);
   if (!mul || mul->instr.block != block || mul->def.bit_size != 32)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
   const bool c0 = nir_scalar_is_const(s0);
   const bool c1 = nir_scalar_is_const(s1);
   if (c0 == c1)
      return false;

   nir_scalar cs = c0 ? s0 : s1;
   nir_scalar vs = c0 ? s1 : s0;
   float c = (float)nir_scalar_as_float(cs);
   if (!isnormal(c) || fabsf(c) < 0x1p-64f || fabsf(c) > 0x1p+64f ||
       c == 1.0f || c == -1.0f)
      return false;

   uint32_t bits;
   memcpy(&bits, &c, sizeof(bits));

   *mul_out = mul;
   *var_out = vs;
   *cbits_out = bits;
   *cval_out = c;
   return true;
}

static bool
record_cscale_product(nir_block *block, nir_alu_instr *prod,
                      struct cscale_root *out, bool *has_const)
{
   if (out->nterms >= MAX_CSCALE_TERMS)
      return false;

   nir_scalar ps = nir_get_scalar(&prod->def, 0);
   nir_scalar s0 = nir_scalar_chase_alu_src(ps, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(ps, 1);
   if (nir_scalar_equal(s0, s1))
      return false;

   for (unsigned slot = 0; slot < 2; ++slot) {
      nir_scalar cand = slot == 0 ? s0 : s1;
      nir_alu_instr *w_mul = NULL;
      nir_scalar v_src = {0};
      uint32_t bits = 0;
      float cval = 0.0f;
      if (!match_const_fmul_in_block(cand, block, &w_mul, &v_src, &bits, &cval))
         continue;
      if (prod->src[slot].src.ssa != &w_mul->def)
         continue;
      if (*has_const && bits != out->cbits)
         continue;
      *has_const = true;
      out->cbits = bits;
      out->cval = cval;
      out->terms[out->nterms++] = (struct cscale_term){
         .prod = prod,
         .slot = (uint8_t)slot,
         .w_mul = w_mul,
         .v_src = v_src,
      };
      return true;
   }

   return false;
}

static bool
collect_cscale_chain(nir_block *block, nir_scalar s, struct cscale_root *out,
                     bool *has_const, unsigned depth)
{
   if (depth > MAX_CSCALE_TERMS * 2)
      return false;

   nir_alu_instr *alu = fast_alu(s.def, nir_op_fneg);
   while (alu && alu->instr.block == block && list_is_singular(&s.def->uses)) {
      s = alu_src(alu, 0);
      alu = fast_alu(s.def, nir_op_fneg);
   }

   if (nir_scalar_is_const(s))
      return nir_scalar_as_float(s) == 0.0;

   if (!list_is_singular(&s.def->uses) || nir_def_block(s.def) != block)
      return false;

   if ((alu = fast_alu(s.def, nir_op_fadd))) {
      return collect_cscale_chain(block, alu_src(alu, 0), out, has_const,
                                  depth + 1) &&
             collect_cscale_chain(block, alu_src(alu, 1), out, has_const,
                                  depth + 1);
   }

   if ((alu = fast_alu(s.def, nir_op_ffma))) {
      return record_cscale_product(block, alu, out, has_const) &&
             collect_cscale_chain(block, alu_src(alu, 2), out, has_const,
                                  depth + 1);
   }

   if ((alu = fast_alu(s.def, nir_op_fmul)))
      return record_cscale_product(block, alu, out, has_const);

   return false;
}

static bool
match_cscale_root(nir_block *block, nir_alu_instr *root,
                  struct cscale_root *out)
{
   if (root->def.bit_size != 32 ||
       (!fast_alu(&root->def, nir_op_fadd) &&
        !fast_alu(&root->def, nir_op_ffma)))
      return false;

   if (!list_is_singular(&root->def.uses))
      return false;

   nir_src *use = list_first_entry(&root->def.uses, nir_src, use_link);
   if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *outer = nir_instr_as_alu(nir_src_use_instr(use));
   if (outer->instr.block != block || outer->def.bit_size != 32 ||
       (!fast_alu(&outer->def, nir_op_ffma) &&
        !fast_alu(&outer->def, nir_op_fmul)))
      return false;

   unsigned root_slot;
   if (use == &outer->src[0].src)
      root_slot = 0;
   else if (use == &outer->src[1].src)
      root_slot = 1;
   else
      return false;

   /* Reject root * root (quadratic in C). */
   if (outer->src[0].src.ssa == outer->src[1].src.ssa)
      return false;

   const unsigned scale_slot = 1u - root_slot;
   nir_scalar scale =
      nir_scalar_chase_alu_src(nir_get_scalar(&outer->def, 0), scale_slot);

   *out = (struct cscale_root){
      .outer = outer,
      .scale_slot = (uint8_t)scale_slot,
      .scale = scale,
   };

   bool has_const = false;
   bool ok;
   if (root->op == nir_op_fadd) {
      ok = collect_cscale_chain(block, alu_src(root, 0), out, &has_const, 0) &&
           collect_cscale_chain(block, alu_src(root, 1), out, &has_const, 0);
   } else {
      ok = record_cscale_product(block, root, out, &has_const) &&
           collect_cscale_chain(block, alu_src(root, 2), out, &has_const, 0);
   }

   if (!ok || !has_const || out->nterms < 2)
      return false;

   /* Ensure scale itself is not one of the constant-scaled weights. */
   for (unsigned i = 0; i < out->nterms; ++i) {
      if (&out->terms[i].w_mul->def == scale.def)
         return false;
   }

   return true;
}

struct cscale_w_entry {
   nir_alu_instr *w_mul;
   nir_scalar v_src;
   nir_def *v_def;
   unsigned covered_uses;
};

struct cscale_s_entry {
   nir_scalar scale;
   nir_def *scaled_def;
};

/* Pull a shared finite non-zero float constant factor `C` out of one or more
 * in-block fast-math 32-bit dot-product chains whose sole uses are outer
 * fast-math `ffma(dot, scale, acc)` or `fmul(dot, scale)` multiplies. Rewrites
 * in place to preserve existing FMA chains without introducing live sub-sums,
 * and only fires when the killed `w_i = v_i * C` multiplies strictly exceed
 * the distinct outer `scale * C` multiplies introduced. */
static bool
factor_shared_const_scales(nir_builder *b, nir_block *block)
{
   bool progress = false;
   struct util_dynarray roots, w_entries, s_entries;
   bool arrays_init = false;

   while (true) {
      unsigned const_fmuls = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fmul && alu->def.num_components == 1 &&
             alu->def.bit_size == 32 &&
             alu->fp_math_ctrl == nir_fp_fast_math &&
             !list_is_empty(&alu->def.uses) &&
             (nir_src_is_const(alu->src[0].src) !=
              nir_src_is_const(alu->src[1].src))) {
            if (++const_fmuls >= 2)
               break;
         }
      }
      if (const_fmuls < 2)
         break;

      if (!arrays_init) {
         util_dynarray_init(&roots, NULL);
         util_dynarray_init(&w_entries, NULL);
         util_dynarray_init(&s_entries, NULL);
         arrays_init = true;
      } else {
         util_dynarray_clear(&roots);
      }

      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         struct cscale_root r;
         if (match_cscale_root(block, nir_instr_as_alu(instr), &r))
            util_dynarray_append(&roots, r);
      }

      const unsigned nroots =
         util_dynarray_num_elements(&roots, struct cscale_root);
      if (!nroots)
         break;

      bool mutated = false;
      struct cscale_root *rarr = roots.data;

      for (unsigned i = 0; i < nroots; ++i) {
         const uint32_t cbits = rarr[i].cbits;
         bool seen = false;
         for (unsigned j = 0; j < i; ++j) {
            if (rarr[j].cbits == cbits) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;

         util_dynarray_clear(&w_entries);
         util_dynarray_clear(&s_entries);

         /* Tally covered uses of each w_mul and distinct outer scales for cbits. */
         for (unsigned r = i; r < nroots; ++r) {
            if (rarr[r].cbits != cbits)
               continue;
            for (unsigned t = 0; t < rarr[r].nterms; ++t) {
               nir_alu_instr *wm = rarr[r].terms[t].w_mul;
               bool found = false;
               util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
                  if (we->w_mul == wm) {
                     we->covered_uses++;
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  struct cscale_w_entry ne = {
                     .w_mul = wm,
                     .v_src = rarr[r].terms[t].v_src,
                     .covered_uses = 1,
                  };
                  util_dynarray_append(&w_entries, ne);
               }
            }
            bool sfound = false;
            util_dynarray_foreach(&s_entries, struct cscale_s_entry, se) {
               if (nir_scalar_equal(se->scale, rarr[r].scale)) {
                  sfound = true;
                  break;
               }
            }
            if (!sfound) {
               struct cscale_s_entry nse = {.scale = rarr[r].scale};
               util_dynarray_append(&s_entries, nse);
            }
         }

         /* Reject if any outer scale or outer instr conflicts with a w_mul or
          * another root's outer instr in this group. */
         bool scale_conflicts = false;
         for (unsigned r = i; r < nroots && !scale_conflicts; ++r) {
            if (rarr[r].cbits != cbits)
               continue;
            for (unsigned r2 = r + 1; r2 < nroots; ++r2) {
               if (rarr[r2].cbits == cbits && rarr[r2].outer == rarr[r].outer) {
                  scale_conflicts = true;
                  break;
               }
            }
            util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
               if (rarr[r].outer == we->w_mul) {
                  scale_conflicts = true;
                  break;
               }
            }
         }
         util_dynarray_foreach(&s_entries, struct cscale_s_entry, se) {
            util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
               if (se->scale.def == &we->w_mul->def) {
                  scale_conflicts = true;
                  break;
               }
            }
            if (scale_conflicts)
               break;
         }
         if (scale_conflicts)
            continue;

         unsigned killed_muls = 0;
         util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
            if (we->covered_uses == list_length(&we->w_mul->def.uses))
               killed_muls++;
         }

         unsigned added_muls = 0;
         util_dynarray_foreach(&s_entries, struct cscale_s_entry, se) {
            if (!nir_scalar_is_const(se->scale))
               added_muls++;
         }

         if (killed_muls <= added_muls)
            continue;

         /* Materialize scalar unscaled weights once at each w_mul site. */
         util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
            b->cursor = nir_before_instr(&we->w_mul->instr);
            we->v_def = nir_mov_scalar(b, we->v_src);
            we->v_def->divergent = we->v_src.def->divergent;
         }

         /* Rewrite each root's terms and scale its outer multiplier by C. */
         const float cval = rarr[i].cval;
         for (unsigned r = i; r < nroots; ++r) {
            if (rarr[r].cbits != cbits)
               continue;
            for (unsigned t = 0; t < rarr[r].nterms; ++t) {
               nir_def *v_def = NULL;
               util_dynarray_foreach(&w_entries, struct cscale_w_entry, we) {
                  if (we->w_mul == rarr[r].terms[t].w_mul) {
                     v_def = we->v_def;
                     break;
                  }
               }
               assert(v_def != NULL);
               const unsigned slot = rarr[r].terms[t].slot;
               nir_src_rewrite(&rarr[r].terms[t].prod->src[slot].src, v_def);
               rarr[r].terms[t].prod->src[slot].swizzle[0] = 0;
            }

            nir_def *scaled = NULL;
            util_dynarray_foreach(&s_entries, struct cscale_s_entry, se) {
               if (nir_scalar_equal(se->scale, rarr[r].scale)) {
                  if (!se->scaled_def) {
                     if (nir_scalar_is_const(se->scale)) {
                        b->cursor = nir_after_phis(block);
                        se->scaled_def = nir_imm_float(
                           b, (float)(nir_scalar_as_float(se->scale) *
                                      (double)cval));
                     } else {
                        nir_instr *si = nir_def_instr(se->scale.def);
                        if (si->block == block &&
                            si->type != nir_instr_type_phi)
                           b->cursor = nir_after_instr(si);
                        else
                           b->cursor = nir_after_phis(block);
                        unsigned saved_fp_math = b->fp_math_ctrl;
                        b->fp_math_ctrl = nir_fp_fast_math;
                        nir_def *scale_scalar = nir_mov_scalar(b, se->scale);
                        scale_scalar->divergent = se->scale.def->divergent;
                        se->scaled_def =
                           nir_fmul_imm(b, scale_scalar, cval);
                        se->scaled_def->divergent = se->scale.def->divergent;
                        b->fp_math_ctrl = saved_fp_math;
                     }
                  }
                  scaled = se->scaled_def;
                  break;
               }
            }
            assert(scaled != NULL);
            const unsigned sslot = rarr[r].scale_slot;
            nir_src_rewrite(&rarr[r].outer->src[sslot].src, scaled);
            rarr[r].outer->src[sslot].swizzle[0] = 0;
         }

         /* Recompute candidates after mutating so subsequent cbits groups never
          * observe stale cached w_mul factors or outer sources. Each mutation
          * strictly reduces the number of live const-scaled fmuls in block. */
         progress = true;
         mutated = true;
         break;
      }

      if (!mutated)
         break;
   }

   if (arrays_init) {
      util_dynarray_fini(&s_entries);
      util_dynarray_fini(&w_entries);
      util_dynarray_fini(&roots);
   }
   return progress;
}

bool
agx_nir_opt_factor_sums(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      bool ssa_indexed = false;
      struct context ctx = {.b = nir_builder_create(impl)};

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_divergence);

      nir_foreach_block(block, impl) {
         if (factor_shared_const_scales(&ctx.b, block))
            impl_progress = true;
         ctx.block = block;
         ctx.loop = get_loop(block);

         /* Breaking open existing nir_op_ffma chains and expanding term limits
          * to 16 introduces factored sub-sums that stay live until the outer
          * multiply; only enable it in ALU-heavy loop bodies (>= 256 fast-math
          * f32 fadd/fmul/ffma ops) so small memory/LDS-latency-bound n=1/n=2
          * GEMV loops keep their full load-hoisting register headroom. */
         unsigned block_fp_ops = 0;
         if (ctx.loop != NULL) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_def *def = &nir_instr_as_alu(instr)->def;
               if (def->bit_size >= 32 &&
                   (fast_alu(def, nir_op_fadd) || fast_alu(def, nir_op_fmul) ||
                    fast_alu(def, nir_op_ffma)))
                  block_fp_ops++;
            }
         }
         ctx.allow_ffma = ctx.loop != NULL && block_fp_ops >= 256;
         ctx.max_terms = ctx.allow_ffma ? MAX_TERMS : 12;

         unsigned candidate_roots = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_def *def = &nir_instr_as_alu(instr)->def;
            if (def->bit_size < 32 ||
                (!fast_alu(def, nir_op_fadd) &&
                 !(ctx.allow_ffma && fast_alu(def, nir_op_ffma))) ||
                is_interior(&ctx, def))
               continue;
            candidate_roots++;
            if (candidate_roots >= 2)
               break;
         }

         void *memctx = NULL;
         struct hash_table *shared = NULL;
         if (ctx.loop != NULL && candidate_roots >= 2) {
            if (!ssa_indexed) {
               nir_index_ssa_defs(impl);
               ssa_indexed = true;
            }
            memctx = ralloc_context(NULL);
            shared = _mesa_hash_table_create(memctx, hash_inner_sum_entry,
                                             equal_inner_sum_entry);
            unsigned sum_id = 0;
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_def *def = &nir_instr_as_alu(instr)->def;
               if (def->bit_size < 32 ||
                   (!fast_alu(def, nir_op_fadd) &&
                    !(ctx.allow_ffma && fast_alu(def, nir_op_ffma))) ||
                   is_interior(&ctx, def))
                  continue;
               struct sum sum;
               collect_sum(&ctx, nir_instr_as_alu(instr), &sum);
               record_shared_inner_sums(shared, memctx, &sum, ++sum_id);
            }

            /* Zero-local-cost cross-sum factoring trades extra live sub-sums
             * spanning sibling rows for CSE'd fadds. Only enable it in loops
             * where the total eliminated fadds across the block outweigh the
             * live-range pressure cost (avoiding load-hoisting regressions in
             * small memory-bound n=1/n=2 GEMV loops). */
            unsigned total_shared_saved = 0;
            hash_table_foreach(shared, he) {
               const struct inner_sum_entry *e = he->data;
               if (e->count >= 2)
                  total_shared_saved += (e->count - 1) * (e->n - 1);
            }
            if (total_shared_saved < 36) {
               ralloc_free(memctx);
               memctx = NULL;
               shared = NULL;
            }
         }

         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_def *def = &nir_instr_as_alu(instr)->def;
            if (def->bit_size < 32 ||
                (!fast_alu(def, nir_op_fadd) &&
                 !(ctx.allow_ffma && fast_alu(def, nir_op_ffma))) ||
                is_interior(&ctx, def))
               continue;

            nir_alu_instr *root = nir_instr_as_alu(instr);
            struct sum sum, inner, outer;
            collect_sum(&ctx, root, &sum);
            if (!find_split(&sum, shared, &inner, &outer))
               continue;

            ctx.b.cursor = nir_before_instr(instr);
            ctx.b.fp_math_ctrl = nir_fp_fast_math;
            nir_def_replace(def, build_sum(&ctx.b, &sum, shared, def->bit_size));
            impl_progress = true;
         }

         ralloc_free(memctx);
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
