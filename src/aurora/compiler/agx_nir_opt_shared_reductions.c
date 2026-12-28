/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Factor shared sub-reductions across overlapping associative, commutative,
 * idempotent scalar integer reductions (imin, imax, umin, umax, iand, ior)
 * within a basic block.
 *
 * Unrolled sliding-window reductions (e.g. FAST-9/12 corner scoring,
 * morphological min/max filters, overlapping predicate masks) often repeat
 * long chains of identical binary ops over adjacent windows:
 *   w0 = min(d0, d1, d2, d3, d4, d5, d6, d7, d8)
 *   w1 = min(d1, d2, d3, d4, d5, d6, d7, d8, d9)
 *   ...
 * Greedily extracting the highest-frequency shared operand pairs across the
 * roots in the block cuts O(W * K) reduction ops down to O(W * log K) while
 * building balanced trees for shorter dependency chains and preserving
 * bit-exact results for all inputs.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

#define MAX_ROOTS  64u
#define MAX_LEAVES 96u
#define MAX_SYMS   128u
#define MAX_PAIRS  32u

struct sym_set {
   uint64_t w[2];
};

static inline void
sym_set_add(struct sym_set *s, unsigned bit)
{
   s->w[bit >> 6] |= UINT64_C(1) << (bit & 63u);
}

static inline void
sym_set_del(struct sym_set *s, unsigned bit)
{
   s->w[bit >> 6] &= ~(UINT64_C(1) << (bit & 63u));
}

static inline bool
sym_set_has(const struct sym_set *s, unsigned bit)
{
   return (s->w[bit >> 6] & (UINT64_C(1) << (bit & 63u))) != 0;
}

static inline unsigned
sym_set_count(const struct sym_set *s)
{
   return util_bitcount64(s->w[0]) + util_bitcount64(s->w[1]);
}

static const nir_op supported_ops[] = {
   nir_op_imin,
   nir_op_imax,
   nir_op_umin,
   nir_op_umax,
   nir_op_iand,
   nir_op_ior,
};

static int
op_slot(nir_op op)
{
   for (unsigned i = 0; i < ARRAY_SIZE(supported_ops); ++i) {
      if (supported_ops[i] == op)
         return (int)i;
   }
   return -1;
}

static int
bs_slot(unsigned bit_size)
{
   switch (bit_size) {
   case 16: return 0;
   case 32: return 1;
   case 64: return 2;
   default: return -1;
   }
}

static uint64_t
eval_const_op(nir_op op, unsigned bit_size, uint64_t a, uint64_t b)
{
   const uint64_t mask =
      bit_size == 64 ? ~UINT64_C(0) : ((UINT64_C(1) << bit_size) - 1u);
   a &= mask;
   b &= mask;

   switch (op) {
   case nir_op_iand:
      return a & b;
   case nir_op_ior:
      return a | b;
   case nir_op_umin:
      return MIN2(a, b);
   case nir_op_umax:
      return MAX2(a, b);
   case nir_op_imin: {
      int64_t sa = util_sign_extend(a, bit_size);
      int64_t sb = util_sign_extend(b, bit_size);
      return (uint64_t)MIN2(sa, sb) & mask;
   }
   case nir_op_imax: {
      int64_t sa = util_sign_extend(a, bit_size);
      int64_t sb = util_sign_extend(b, bit_size);
      return (uint64_t)MAX2(sa, sb) & mask;
   }
   default:
      UNREACHABLE("unsupported op");
   }
}

static bool
is_matching_alu(const nir_instr *instr, nir_op op, unsigned bit_size)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == op && alu->def.num_components == 1 &&
          alu->def.bit_size == bit_size;
}

/* True if `alu` is strictly an interior node of another matching op in the
 * same block (single use, and that sole use is a matching op in `block`). */
static bool
is_interior_node(const nir_alu_instr *alu, nir_block *block, nir_op op,
                 unsigned bit_size)
{
   if (!list_is_singular(&alu->def.uses))
      return false;
   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;
   nir_instr *user = nir_src_use_instr(use);
   return user->block == block && is_matching_alu(user, op, bit_size);
}

struct leaf_entry {
   bool is_const;
   uint64_t const_val;
   nir_scalar scalar;
};

static int
find_or_add_leaf(struct leaf_entry *leaves, unsigned *num_leaves,
                 bool is_const, uint64_t const_val, nir_scalar scalar)
{
   for (unsigned i = 0; i < *num_leaves; ++i) {
      if (leaves[i].is_const != is_const)
         continue;
      if (is_const) {
         if (leaves[i].const_val == const_val)
            return (int)i;
      } else {
         if (leaves[i].scalar.def == scalar.def &&
             leaves[i].scalar.comp == scalar.comp)
            return (int)i;
      }
   }
   if (*num_leaves >= MAX_LEAVES)
      return -1;
   unsigned idx = (*num_leaves)++;
   leaves[idx].is_const = is_const;
   leaves[idx].const_val = const_val;
   leaves[idx].scalar = scalar;
   return (int)idx;
}

static nir_def *
materialize_leaf(nir_builder *b, const struct leaf_entry *e, unsigned bit_size)
{
   if (e->is_const)
      return nir_imm_intN_t(b, e->const_val, bit_size);
   if (e->scalar.def->num_components == 1)
      return e->scalar.def;
   return nir_channel(b, e->scalar.def, e->scalar.comp);
}

struct shared_pair {
   uint8_t u;
   uint8_t v;
   uint8_t first_root;
};

static bool
optimize_block_op(nir_block *block, nir_op op, unsigned bit_size)
{
   nir_alu_instr *roots[MAX_ROOTS];
   unsigned num_roots = 0;

   nir_foreach_instr(instr, block) {
      if (!is_matching_alu(instr, op, bit_size))
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (is_interior_node(alu, block, op, bit_size))
         continue;
      if (num_roots >= MAX_ROOTS)
         return false;
      roots[num_roots++] = alu;
   }

   if (num_roots < 2)
      return false;

   struct leaf_entry leaves[MAX_LEAVES];
   unsigned num_leaves = 0;
   struct sym_set root_sets[MAX_ROOTS] = {0};
   unsigned total_orig_ops = 0;

   /* Flatten each root's maximal same-block single-use `op` subtree. */
   for (unsigned r = 0; r < num_roots; ++r) {
      nir_alu_instr *stack[256];
      unsigned sp = 0;
      stack[sp++] = roots[r];

      bool has_const = false;
      uint64_t const_acc = 0;
      unsigned root_ops = 0;

      while (sp > 0) {
         nir_alu_instr *cur = stack[--sp];
         root_ops++;

         for (unsigned s = 0; s < 2; ++s) {
            nir_scalar sc = nir_scalar_chase_movs(
               nir_get_scalar(cur->src[s].src.ssa, cur->src[s].swizzle[0]));
            if (nir_scalar_is_const(sc)) {
               uint64_t val = nir_scalar_as_uint(sc);
               const_acc =
                  has_const ? eval_const_op(op, bit_size, const_acc, val) : val;
               has_const = true;
               continue;
            }

            nir_instr *def_instr = nir_def_instr(sc.def);
            if (def_instr->block == block &&
                is_matching_alu(def_instr, op, bit_size) &&
                is_interior_node(nir_instr_as_alu(def_instr), block, op,
                                 bit_size)) {
               if (sp >= ARRAY_SIZE(stack))
                  return false;
               stack[sp++] = nir_instr_as_alu(def_instr);
            } else {
               int lid = find_or_add_leaf(leaves, &num_leaves, false, 0, sc);
               if (lid < 0)
                  return false;
               sym_set_add(&root_sets[r], (unsigned)lid);
            }
         }
      }

      if (has_const) {
         int lid = find_or_add_leaf(leaves, &num_leaves, true, const_acc,
                                    (nir_scalar){0});
         if (lid < 0)
            return false;
         sym_set_add(&root_sets[r], (unsigned)lid);
      }

      total_orig_ops += root_ops;
   }

   if (total_orig_ops < 6)
      return false;

   /* Greedily extract the highest-frequency unordered pair across roots. */
   struct shared_pair pairs[MAX_PAIRS];
   unsigned num_pairs = 0;
   unsigned num_syms = num_leaves;

   while (num_pairs < MAX_PAIRS && num_syms < MAX_SYMS) {
      unsigned best_freq = 1;
      unsigned best_u = 0, best_v = 0;
      unsigned best_first = num_roots;

      for (unsigned u = 0; u < num_syms; ++u) {
         /* Gather roots containing u. */
         uint64_t u_mask = 0;
         for (unsigned r = 0; r < num_roots; ++r) {
            if (sym_set_has(&root_sets[r], u))
               u_mask |= UINT64_C(1) << r;
         }
         if (util_bitcount64(u_mask) <= best_freq)
            continue;

         for (unsigned v = u + 1; v < num_syms; ++v) {
            unsigned freq = 0;
            unsigned first = num_roots;
            uint64_t m = u_mask;
            while (m) {
               unsigned r = u_bit_scan64(&m);
               if (sym_set_has(&root_sets[r], v)) {
                  if (first == num_roots)
                     first = r;
                  freq++;
               }
            }
            if (freq > best_freq || (freq == best_freq && first < best_first)) {
               best_freq = freq;
               best_u = u;
               best_v = v;
               best_first = first;
            }
         }
      }

      if (best_freq < 2)
         break;

      unsigned sym = num_syms++;
      pairs[num_pairs++] = (struct shared_pair){
         .u = (uint8_t)best_u,
         .v = (uint8_t)best_v,
         .first_root = (uint8_t)best_first,
      };

      for (unsigned r = 0; r < num_roots; ++r) {
         if (sym_set_has(&root_sets[r], best_u) &&
             sym_set_has(&root_sets[r], best_v)) {
            sym_set_del(&root_sets[r], best_u);
            sym_set_del(&root_sets[r], best_v);
            sym_set_add(&root_sets[r], sym);
         }
      }
   }

   if (num_pairs == 0)
      return false;

   unsigned new_ops = num_pairs;
   for (unsigned r = 0; r < num_roots; ++r) {
      unsigned cnt = sym_set_count(&root_sets[r]);
      if (cnt > 1)
         new_ops += cnt - 1;
   }

   /* Require a clear net reduction in instructions. */
   if (new_ops + 2 > total_orig_ops)
      return false;

   /* Emit shared pairs right before the earliest root that needs each pair.
    * Since roots(p) is a subset of roots(p2) for any earlier pair p2 feeding p,
    * pairs[p].first_root >= pairs[p2].first_root and creation order preserves
    * SSA dominance while keeping live ranges minimal. */
   nir_def *pair_defs[MAX_PAIRS] = {NULL};
   for (unsigned p = 0; p < num_pairs; ++p) {
      nir_builder b = nir_builder_at(nir_before_instr(&roots[pairs[p].first_root]->instr));
      nir_def *du = pairs[p].u < num_leaves
                       ? materialize_leaf(&b, &leaves[pairs[p].u], bit_size)
                       : pair_defs[pairs[p].u - num_leaves];
      nir_def *dv = pairs[p].v < num_leaves
                       ? materialize_leaf(&b, &leaves[pairs[p].v], bit_size)
                       : pair_defs[pairs[p].v - num_leaves];
      pair_defs[p] = nir_build_alu2(&b, op, du, dv);
   }

   /* Rebuild each root as a balanced binary tree right before the old root. */
   nir_def *new_roots[MAX_ROOTS] = {NULL};
   for (unsigned r = 0; r < num_roots; ++r) {
      nir_builder b = nir_builder_at(nir_before_instr(&roots[r]->instr));
      nir_def *vals[MAX_SYMS];
      unsigned n = 0;
      for (unsigned s = 0; s < num_syms; ++s) {
         if (!sym_set_has(&root_sets[r], s))
            continue;
         vals[n++] = s < num_leaves
                        ? materialize_leaf(&b, &leaves[s], bit_size)
                        : pair_defs[s - num_leaves];
      }
      assert(n >= 1);
      while (n > 1) {
         unsigned out = 0;
         for (unsigned i = 0; i + 1 < n; i += 2)
            vals[out++] = nir_build_alu2(&b, op, vals[i], vals[i + 1]);
         if (n & 1)
            vals[out++] = vals[n - 1];
         n = out;
      }
      new_roots[r] = vals[0];
   }

   /* Rewrite all root uses after emission so a root that also appeared as a
    * leaf of a later root is cleanly redirected without dangling defs. */
   for (unsigned r = 0; r < num_roots; ++r) {
      if (new_roots[r] != &roots[r]->def)
         nir_def_rewrite_uses(&roots[r]->def, new_roots[r]);
   }

   return true;
}

bool
agx_nir_opt_shared_reductions(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         uint16_t counts[ARRAY_SIZE(supported_ops)][3] = {0};
         bool any_cand = false;

         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1)
               continue;
            int os = op_slot(alu->op);
            int bs = bs_slot(alu->def.bit_size);
            if (os >= 0 && bs >= 0) {
               if (++counts[os][bs] == 6)
                  any_cand = true;
            }
         }

         if (!any_cand)
            continue;

         static const unsigned bit_sizes[3] = {16, 32, 64};
         for (unsigned os = 0; os < ARRAY_SIZE(supported_ops); ++os) {
            for (unsigned bs = 0; bs < 3; ++bs) {
               if (counts[os][bs] >= 6) {
                  impl_progress |= optimize_block_op(block, supported_ops[os],
                                                     bit_sizes[bs]);
               }
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
