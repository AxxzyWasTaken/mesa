/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold redundant bcsel instructions and guarded boolean/comparison operations
 * whose condition or value is already known at all uses, either from enclosing
 * nir_if branches (including dominating inner nir_if guards over strictly
 * lane-local cross-block uses), from disjunctive guard partitions, or because
 * every intra-block use flows exclusively into the corresponding arm of an
 * outer bcsel on an implying condition.
 *
 * Predicated / if-converted shaders frequently emit chains of selects such as
 *   s1 = bcsel(c, old_a, new_a)
 *   s2 = bcsel(c, old_b, alu(..., s1))
 * or disjunctively guarded selects such as
 *   s1 = bcsel(b, u, 0)
 *   s2 = bcsel(a, u, s1)
 *   if (a || b) { use(s2); }
 * where s1/s2 are only ever observed when the guard holds. Eliminating
 * redundant selects and redundant 1-bit boolean chains (or bypassing a
 * surviving bcsel arm when the proven arm is zero-pressure) removes dead
 * select chains, enables subsequent constant folding and DCE, and lowers
 * register pressure and scratch spilling without duplicating live ranges of
 * surviving selects.
 */

#include <math.h>
#include <string.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/* Bound the fact set, disjunctive case-splits, cross-block CF walk, and the
 * work spent expanding boolean expression trees. Stopping early only loses
 * opportunities to fold.
 */
#define AGX_BCSEL_GUARD_MAX       64
#define AGX_BCSEL_GUARD_MAX_DEPTH 4
#define AGX_BCSEL_DISJ_FACTS_MAX  4
#define AGX_BCSEL_DISJ_TERMS_MAX  4
#define AGX_BCSEL_EXTRA_IF_MAX    16

/* Each fact packs (cond->index << 1) | (uint32_t)val. */
struct agx_bcsel_guard_set {
   uint32_t facts[AGX_BCSEL_GUARD_MAX];
   uint8_t count;
   bool conflicting;
};

struct agx_bcsel_ssa_cache {
   nir_function_impl *impl;
   nir_def **defs;
   unsigned count;
   bool initialized;
   nir_def *stack_defs[1024];
};

static inline void
agx_bcsel_guard_copy(struct agx_bcsel_guard_set *dst,
                     const struct agx_bcsel_guard_set *src)
{
   dst->conflicting = src->conflicting;
   if (src->conflicting) {
      dst->count = 0;
      return;
   }
   dst->count = src->count;
   if (src->count)
      memcpy(dst->facts, src->facts, src->count * sizeof(uint32_t));
}

static nir_def *const *
agx_bcsel_ensure_ssa_defs(struct agx_bcsel_ssa_cache *cache)
{
   if (cache->initialized)
      return cache->defs;

   cache->initialized = true;
   if (!cache->count)
      return NULL;

   if (cache->count <= ARRAY_SIZE(cache->stack_defs)) {
      memset(cache->stack_defs, 0, cache->count * sizeof(*cache->stack_defs));
      cache->defs = cache->stack_defs;
   } else {
      cache->defs = calloc(cache->count, sizeof(*cache->defs));
      if (!cache->defs)
         return NULL;
   }

   nir_foreach_block(b2, cache->impl) {
      nir_foreach_instr(i2, b2) {
         if (i2->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *a2 = nir_instr_as_alu(i2);
         if (a2->def.bit_size == 1 && a2->def.num_components == 1 &&
             a2->def.index < cache->count)
            cache->defs[a2->def.index] = &a2->def;
      }
   }

   return cache->defs;
}

static uint32_t
agx_bcsel_pool_push(struct agx_bcsel_guard_set **pool, unsigned *pool_count,
                    unsigned *pool_cap,
                    struct agx_bcsel_guard_set *stack_pool,
                    const struct agx_bcsel_guard_set *g)
{
   if (*pool_count == *pool_cap) {
      unsigned new_cap = (*pool_cap) * 2;
      struct agx_bcsel_guard_set *new_pool;
      if (*pool == stack_pool) {
         new_pool = malloc(new_cap * sizeof(*new_pool));
         if (!new_pool)
            return 0;
         memcpy(new_pool, stack_pool, (*pool_count) * sizeof(*new_pool));
      } else {
         new_pool = realloc(*pool, new_cap * sizeof(*new_pool));
         if (!new_pool)
            return 0;
      }
      *pool = new_pool;
      *pool_cap = new_cap;
   }

   struct agx_bcsel_guard_set *dst = &(*pool)[(*pool_count)++];
   agx_bcsel_guard_copy(dst, g);
   return *pool_count;
}

static inline bool
agx_bcsel_guard_lookup_raw(const struct agx_bcsel_guard_set *set,
                           const nir_def *cond, bool *val)
{
   const uint32_t idx = cond->index;
   for (unsigned i = 0; i < set->count; ++i) {
      if ((set->facts[i] >> 1) == idx) {
         *val = (set->facts[i] & 1u) != 0;
         return true;
      }
   }
   return false;
}

enum agx_cmp_domain {
   AGX_CMP_NONE = 0,
   AGX_CMP_INT_EQ, /* ieq / ine: compatible with signed and unsigned */
   AGX_CMP_SINT,   /* ilt / ige */
   AGX_CMP_UINT,   /* ult / uge */
   AGX_CMP_FLOAT,  /* feq / fneu / flt / fge (IEEE-754 with UNORDERED bit) */
};

static inline uint8_t
agx_swap_cmp_mask(uint8_t m)
{
   return (m & 0xau) | ((m & 0x1u) << 2) | ((m & 0x4u) >> 2);
}

/* Classify a scalar comparison into its domain and 4-bit truth mask over
 * {bit 0: LT, bit 1: EQ, bit 2: GT, bit 3: UNORDERED (float only)}. */
static bool
agx_classify_cmp(const nir_alu_instr *alu, enum agx_cmp_domain *dom,
                 uint8_t *true_mask, uint8_t *all_mask,
                 nir_scalar *lhs, nir_scalar *rhs)
{
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_ieq:
      *dom = AGX_CMP_INT_EQ;
      *true_mask = 0x2;
      *all_mask = 0x7;
      break;
   case nir_op_ine:
      *dom = AGX_CMP_INT_EQ;
      *true_mask = 0x5;
      *all_mask = 0x7;
      break;
   case nir_op_ilt:
      *dom = AGX_CMP_SINT;
      *true_mask = 0x1;
      *all_mask = 0x7;
      break;
   case nir_op_ige:
      *dom = AGX_CMP_SINT;
      *true_mask = 0x6;
      *all_mask = 0x7;
      break;
   case nir_op_ult:
      *dom = AGX_CMP_UINT;
      *true_mask = 0x1;
      *all_mask = 0x7;
      break;
   case nir_op_uge:
      *dom = AGX_CMP_UINT;
      *true_mask = 0x6;
      *all_mask = 0x7;
      break;
   case nir_op_feq:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x2;
      *all_mask = 0xf;
      break;
   case nir_op_fneu:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0xd;
      *all_mask = 0xf;
      break;
   case nir_op_flt:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x1;
      *all_mask = 0xf;
      break;
   case nir_op_fge:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x6;
      *all_mask = 0xf;
      break;
   default:
      return false;
   }

   *lhs = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                               alu->src[0].swizzle[0]));
   *rhs = nir_scalar_chase_movs(nir_get_scalar(alu->src[1].src.ssa,
                                               alu->src[1].swizzle[0]));
   return true;
}

static bool
agx_split_var_const(nir_scalar lhs, nir_scalar rhs, nir_scalar *var_out,
                    nir_scalar *const_out, bool *swapped_out)
{
   const bool lc = nir_scalar_is_const(lhs);
   const bool rc = nir_scalar_is_const(rhs);
   if (lc == rc)
      return false;

   if (rc) {
      *var_out = lhs;
      *const_out = rhs;
      *swapped_out = false;
   } else {
      *var_out = rhs;
      *const_out = lhs;
      *swapped_out = true;
   }
   return true;
}

/* Project a 3-bit relation mask for (x vs cf) onto (x vs cq) in unsigned
 * bits-wide integer arithmetic. */
static uint8_t
agx_project_uint_const_cmp(uint8_t fmask, uint64_t cf, uint64_t cq,
                           unsigned bits)
{
   const uint64_t max_u = BITFIELD64_MASK(bits);
   if (cf == 0)
      fmask &= ~0x1u;
   if (cf == max_u)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = 0;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u) {
         qmask |= 0x2u;
         if (cq < max_u)
            qmask |= 0x4u;
         if (cq - cf > 1u)
            qmask |= 0x1u;
      }
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u) {
         qmask |= 0x2u;
         if (cq > 0)
            qmask |= 0x1u;
         if (cf - cq > 1u)
            qmask |= 0x4u;
      }
   }
   return qmask;
}

/* Project a 3-bit relation mask for (x vs cf) onto (x vs cq) in signed
 * bits-wide integer arithmetic. */
static uint8_t
agx_project_sint_const_cmp(uint8_t fmask, int64_t cf, int64_t cq, unsigned bits)
{
   const int64_t max_s = (int64_t)((UINT64_C(1) << (bits - 1)) - 1u);
   const int64_t min_s = -max_s - 1;
   if (cf == min_s)
      fmask &= ~0x1u;
   if (cf == max_s)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = 0;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u) {
         qmask |= 0x2u;
         if (cq < max_s)
            qmask |= 0x4u;
         if ((uint64_t)cq - (uint64_t)cf > 1u)
            qmask |= 0x1u;
      }
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u) {
         qmask |= 0x2u;
         if (cq > min_s)
            qmask |= 0x1u;
         if ((uint64_t)cf - (uint64_t)cq > 1u)
            qmask |= 0x4u;
      }
   }
   return qmask;
}

static bool
agx_float_const_is_subnormal(nir_scalar c)
{
   const uint64_t raw = nir_scalar_as_uint(c);
   switch (c.def->bit_size) {
   case 16:
      return (raw & 0x7c00u) == 0 && (raw & 0x03ffu) != 0;
   case 32:
      return (raw & 0x7f800000u) == 0 && (raw & 0x007fffffu) != 0;
   case 64:
      return (raw & UINT64_C(0x7ff0000000000000)) == 0 &&
             (raw & UINT64_C(0x000fffffffffffff)) != 0;
   default:
      return true;
   }
}

static void
agx_canon_float_neg(nir_scalar *var, double *c, uint8_t *mask, bool *swapped)
{
   while (nir_scalar_is_alu(*var) && nir_scalar_alu_op(*var) == nir_op_fneg) {
      *var = nir_scalar_chase_movs(nir_scalar_chase_alu_src(*var, 0));
      *c = -(*c);
      if (mask)
         *mask = agx_swap_cmp_mask(*mask);
      if (swapped)
         *swapped = !*swapped;
   }
}

static uint8_t
agx_compare_float_interval(double lo, bool lo_inc, double hi, bool hi_inc,
                           double cq)
{
   uint8_t m = 0;
   if (lo < cq)
      m |= 0x1u;
   if ((lo < cq || (lo_inc && lo == cq)) && (cq < hi || (hi_inc && cq == hi)))
      m |= 0x2u;
   if (hi > cq)
      m |= 0x4u;
   return m;
}

/* Project a 4-bit IEEE-754 relation mask for (|x| vs cf) onto (x vs cq). */
static uint8_t
agx_project_abs_to_var_float(uint8_t fmask, double cf, double cq)
{
   if (cf < 0.0)
      fmask &= (0x4u | 0x8u);
   else if (cf == 0.0)
      fmask &= ~0x1u;
   if (cf == INFINITY)
      fmask &= ~0x4u;

   uint8_t qmask = fmask & 0x8u;
   if (fmask & 0x1u) {
      /* |x| < cf (cf > 0): x in (-cf, +cf). */
      qmask |= agx_compare_float_interval(-cf, false, cf, false, cq);
   }
   if (fmask & 0x2u) {
      /* |x| == cf (cf >= 0): x in {-cf, +cf}. */
      qmask |= agx_compare_float_interval(cf, true, cf, true, cq);
      qmask |= agx_compare_float_interval(-cf, true, -cf, true, cq);
   }
   if (fmask & 0x4u) {
      /* |x| > cf (cf < +Inf). */
      if (cf < 0.0) {
         qmask |= agx_compare_float_interval(-INFINITY, true, INFINITY, true,
                                             cq);
      } else {
         qmask |= agx_compare_float_interval(-INFINITY, true, -cf, false, cq);
         qmask |= agx_compare_float_interval(cf, false, INFINITY, true, cq);
      }
   }
   return qmask;
}

/* Project a 4-bit IEEE-754 relation mask for (x vs cf) onto (|x| vs cq). */
static uint8_t
agx_project_var_to_abs_float(uint8_t fmask, double cf, double cq)
{
   if (cf == -INFINITY)
      fmask &= ~0x1u;
   if (cf == INFINITY)
      fmask &= ~0x4u;

   uint8_t qmask = fmask & 0x8u;
   if (fmask & 0x1u) {
      /* x < cf: |x| in (-cf, +Inf] if cf <= 0, else [0, +Inf]. */
      if (cf <= 0.0)
         qmask |= agx_compare_float_interval(-cf, false, INFINITY, true, cq);
      else
         qmask |= agx_compare_float_interval(0.0, true, INFINITY, true, cq);
   }
   if (fmask & 0x2u) {
      /* x == cf: |x| == fabs(cf). */
      const double acf = fabs(cf);
      qmask |= agx_compare_float_interval(acf, true, acf, true, cq);
   }
   if (fmask & 0x4u) {
      /* x > cf: |x| in (cf, +Inf] if cf >= 0, else [0, +Inf]. */
      if (cf >= 0.0)
         qmask |= agx_compare_float_interval(cf, false, INFINITY, true, cq);
      else
         qmask |= agx_compare_float_interval(0.0, true, INFINITY, true, cq);
   }
   return qmask;
}

/* Project a 4-bit IEEE-754 relation mask (preserving UNORDERED/NaN bit 0x8)
 * for (x vs cf) onto (x vs cq) for non-NaN constants cf and cq. */
static uint8_t
agx_project_float_const_cmp(uint8_t fmask, double cf, double cq)
{
   if (cf == -INFINITY)
      fmask &= ~0x1u;
   if (cf == INFINITY)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = fmask & 0x8u;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u)
         qmask |= (cq == INFINITY ? 0x3u : 0x7u);
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u)
         qmask |= (cq == -INFINITY ? 0x6u : 0x7u);
   }
   return qmask;
}

/* Split an integer scalar into (base & mask), falling back to (s, full_mask). */
static void
agx_split_bitmask(nir_scalar s, unsigned bits, nir_scalar *base_out,
                  uint64_t *mask_out)
{
   const uint64_t full = BITFIELD64_MASK(bits);
   *base_out = s;
   *mask_out = full;
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand)
      return;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   nir_scalar v, c;
   bool sw;
   if (!agx_split_var_const(s0, s1, &v, &c, &sw))
      return;

   *base_out = v;
   *mask_out = nir_scalar_as_uint(c) & full;
}

/* Split an integer scalar of the form (v + K) or (v - K) into (v, offset mod
 * 2^bits). Rejects (K - v), which negates v.
 */
static bool
agx_split_add_const(nir_scalar s, unsigned bits, nir_scalar *base_out,
                    uint64_t *offset_out)
{
   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_isub)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   const uint64_t umax = BITFIELD64_MASK(bits);
   if (op == nir_op_iadd) {
      nir_scalar v, c;
      bool sw;
      if (!agx_split_var_const(s0, s1, &v, &c, &sw))
         return false;
      *base_out = v;
      *offset_out = nir_scalar_as_uint(c) & umax;
      return true;
   }

   if (!nir_scalar_is_const(s1) || nir_scalar_is_const(s0))
      return false;
   *base_out = s0;
   *offset_out = (UINT64_C(0) - nir_scalar_as_uint(s1)) & umax;
   return true;
}

/* For any integer v in [lo, hi] (lo <= hi), every bit above the highest bit
 * where lo and hi differ is constant across the entire interval and equals
 * lo's bit.
 */
static inline uint64_t
agx_interval_fixed_mask(uint64_t lo, uint64_t hi, uint64_t umax)
{
   uint64_t diff = (lo ^ hi) & umax;
   if (!diff)
      return umax;
   unsigned msb = 63u - (unsigned)__builtin_clzll(diff);
   uint64_t var_bits =
      (msb == 63u) ? ~UINT64_C(0) : ((UINT64_C(1) << (msb + 1u)) - 1u);
   return (~var_bits) & umax;
}

/* Project an exact bit-pattern value `val` (masked to `bits` bits) onto the
 * integer comparison `(qvar vs qconst)` in domain `qdom`.
 */
static void
agx_merge_exact_int_value(enum agx_cmp_domain qdom, bool q_swapped,
                          uint64_t val, nir_scalar qconst, unsigned bits,
                          uint8_t *possible, bool *any_ordered_fact,
                          uint8_t *possible_uint, bool *any_uint,
                          uint8_t *possible_sint, bool *any_sint)
{
   const uint64_t umax = BITFIELD64_MASK(bits);
   const uint64_t uval = val & umax;
   const uint64_t cq_u = nir_scalar_as_uint(qconst) & umax;

   if (qdom == AGX_CMP_UINT) {
      uint8_t qmask = agx_project_uint_const_cmp(0x2u, uval, cq_u, bits);
      if (q_swapped)
         qmask = agx_swap_cmp_mask(qmask);
      *possible &= qmask;
      *any_ordered_fact = true;
   } else if (qdom == AGX_CMP_SINT) {
      int64_t sval = util_sign_extend(uval, bits);
      uint8_t qmask = agx_project_sint_const_cmp(
         0x2u, sval, nir_scalar_as_int(qconst), bits);
      if (q_swapped)
         qmask = agx_swap_cmp_mask(qmask);
      *possible &= qmask;
      *any_ordered_fact = true;
   } else {
      /* Exact equality/inequality holds identically in signed and unsigned. */
      uint8_t qmask = (uval == cq_u) ? 0x2u : 0x5u;
      *possible_uint &= qmask;
      *any_uint = true;
      *possible_sint &= qmask;
      *any_sint = true;
   }
}

/* Merge a known bitmask equality `(x & mf) == cf` (where `(cf & ~mf) == 0`)
 * against `(x & mq) vs qconst` in domain `qdom`.
 */
static void
agx_merge_bitmask_eq_fact(enum agx_cmp_domain qdom, bool q_swapped,
                          uint64_t mf, uint64_t cf_u, uint64_t mq,
                          nir_scalar qconst, uint64_t cq_u, unsigned bits,
                          uint8_t *possible, bool *any_ordered_fact,
                          uint8_t *possible_uint, bool *any_uint,
                          uint8_t *possible_sint, bool *any_sint)
{
   if ((cf_u & ~mf) != 0)
      return;
   if ((mq & ~mf) == 0) {
      agx_merge_exact_int_value(qdom, q_swapped, cf_u & mq, qconst, bits,
                                possible, any_ordered_fact, possible_uint,
                                any_uint, possible_sint, any_sint);
   } else if ((cq_u & ~mq) != 0 ||
              (cf_u & (mf & mq)) != (cq_u & (mf & mq))) {
      if (qdom == AGX_CMP_INT_EQ) {
         *possible_uint &= 0x5u;
         *any_uint = true;
         *possible_sint &= 0x5u;
         *any_sint = true;
      } else {
         *possible &= 0x5u;
         *any_ordered_fact = true;
      }
   }
}

/* Project a closed unsigned interval [lo, hi] (lo <= hi) onto (x vs cq). */
static inline uint8_t
agx_project_uint_interval_cmp(uint64_t lo, uint64_t hi, uint64_t cq)
{
   uint8_t m = 0;
   if (lo < cq)
      m |= 0x1u;
   if (lo <= cq && cq <= hi)
      m |= 0x2u;
   if (hi > cq)
      m |= 0x4u;
   return m;
}

static bool
agx_bcsel_guard_lookup_cmp(const struct agx_bcsel_guard_set *set,
                           struct agx_bcsel_ssa_cache *ssa_cache,
                           const nir_alu_instr *qalu, bool *val)
{
   if (set->count == 0)
      return false;

   enum agx_cmp_domain qdom;
   uint8_t qtrue, qall;
   nir_scalar qlhs, qrhs;
   if (!agx_classify_cmp(qalu, &qdom, &qtrue, &qall, &qlhs, &qrhs))
      return false;

   nir_def *const *ssa_defs = agx_bcsel_ensure_ssa_defs(ssa_cache);
   if (!ssa_defs)
      return false;
   const unsigned ssa_defs_count = ssa_cache->count;

   nir_scalar qvar = {0}, qconst = {0};
   bool q_swapped = false;
   const bool q_has_const =
      agx_split_var_const(qlhs, qrhs, &qvar, &qconst, &q_swapped);

   uint8_t possible = qall;
   bool any_ordered_fact = false;
   uint8_t possible_uint = 0x7, possible_sint = 0x7;
   bool any_uint = false, any_sint = false;

   for (unsigned i = 0; i < set->count; ++i) {
      const uint32_t fidx = set->facts[i] >> 1;
      if (fidx >= ssa_defs_count)
         continue;
      nir_def *fdef = ssa_defs[fidx];
      if (!fdef)
         continue;
      nir_instr *fi = nir_def_instr(fdef);
      if (fi->type != nir_instr_type_alu)
         continue;

      enum agx_cmp_domain fdom;
      uint8_t ftrue, fall;
      nir_scalar flhs, frhs;
      if (!agx_classify_cmp(nir_instr_as_alu(fi), &fdom, &ftrue, &fall,
                            &flhs, &frhs))
         continue;

      if (fdom != qdom &&
          !(fdom == AGX_CMP_INT_EQ &&
            (qdom == AGX_CMP_SINT || qdom == AGX_CMP_UINT)) &&
          !(qdom == AGX_CMP_INT_EQ &&
            (fdom == AGX_CMP_SINT || fdom == AGX_CMP_UINT)))
         continue;

      const bool fval = (set->facts[i] & 1u) != 0;
      uint8_t fmask = fval ? ftrue : (fall & ~ftrue);

      const bool direct =
         nir_scalar_equal(flhs, qlhs) && nir_scalar_equal(frhs, qrhs);
      const bool swapped =
         !direct &&
         nir_scalar_equal(flhs, qrhs) && nir_scalar_equal(frhs, qlhs);
      if (direct || swapped) {
         if (swapped)
            fmask = agx_swap_cmp_mask(fmask);

         if (qdom == AGX_CMP_INT_EQ) {
            /* Keep signed and unsigned facts separate so SLT/ULT bits never mix. */
            if (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) {
               possible_uint &= fmask;
               any_uint = true;
            }
            if (fdom == AGX_CMP_SINT || fdom == AGX_CMP_INT_EQ) {
               possible_sint &= fmask;
               any_sint = true;
            }
         } else {
            possible &= fmask;
            any_ordered_fact = true;
         }
         continue;
      }

      nir_scalar fvar = {0}, fconst = {0};
      bool f_swapped = false;
      const bool f_has_const =
         agx_split_var_const(flhs, frhs, &fvar, &fconst, &f_swapped);

      if (!q_has_const) {
         /* Two-variable unsigned query vs exact zero / UMAX fact:
          *   x == 0    => y >=_u x (ult(y, x) is false) and x <=_u y
          *   x == UMAX => x >=_u y (ult(x, y) is false) and y <=_u x
          */
         if (qdom == AGX_CMP_UINT && f_has_const &&
             (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) &&
             fconst.def->bit_size == qlhs.def->bit_size) {
            const unsigned bits = fconst.def->bit_size;
            if (bits < 1 || bits > 64)
               continue;
            if (f_swapped)
               fmask = agx_swap_cmp_mask(fmask);
            if (fmask != 0x2u)
               continue;
            const uint64_t umax = BITFIELD64_MASK(bits);
            const uint64_t cf = nir_scalar_as_uint(fconst) & umax;
            if (cf == 0) {
               if (nir_scalar_equal(qrhs, fvar)) {
                  possible &= 0x6u;
                  any_ordered_fact = true;
               } else if (nir_scalar_equal(qlhs, fvar)) {
                  possible &= 0x3u;
                  any_ordered_fact = true;
               }
            } else if (cf == umax) {
               if (nir_scalar_equal(qlhs, fvar)) {
                  possible &= 0x6u;
                  any_ordered_fact = true;
               } else if (nir_scalar_equal(qrhs, fvar)) {
                  possible &= 0x3u;
                  any_ordered_fact = true;
               }
            }
         }
         continue;
      }

      if (!f_has_const) {
         /* Strict unsigned ordering between two variables:
          *   lo <_u hi  =>  hi >_u 0  and  lo <_u UMAX.
          * Strictly unsigned only: signed ilt(a, b) does not imply b != 0.
          */
         if (fdom == AGX_CMP_UINT &&
             (qdom == AGX_CMP_UINT || qdom == AGX_CMP_INT_EQ) &&
             (fmask == 0x1u || fmask == 0x4u) &&
             flhs.def->bit_size == qconst.def->bit_size) {
            const unsigned bits = qconst.def->bit_size;
            if (bits < 1 || bits > 64)
               continue;
            const uint64_t umax = BITFIELD64_MASK(bits);
            const uint64_t cq = nir_scalar_as_uint(qconst) & umax;
            nir_scalar lo_var = (fmask == 0x1u) ? flhs : frhs;
            nir_scalar hi_var = (fmask == 0x1u) ? frhs : flhs;
            uint8_t qmask = 0;
            bool matched = false;
            if (nir_scalar_equal(qvar, hi_var)) {
               qmask = agx_project_uint_const_cmp(0x4u, 0, cq, bits);
               matched = true;
            } else if (nir_scalar_equal(qvar, lo_var)) {
               qmask = agx_project_uint_const_cmp(0x1u, umax, cq, bits);
               matched = true;
            }
            if (matched) {
               if (q_swapped)
                  qmask = agx_swap_cmp_mask(qmask);
               if (qdom == AGX_CMP_UINT) {
                  possible &= qmask;
                  any_ordered_fact = true;
               } else {
                  possible_uint &= qmask;
                  any_uint = true;
               }
            }
         }
         continue;
      }

      if (fconst.def->bit_size != qconst.def->bit_size)
         continue;

      if (f_swapped)
         fmask = agx_swap_cmp_mask(fmask);

      if (qdom == AGX_CMP_FLOAT) {
         if (agx_float_const_is_subnormal(fconst) ||
             agx_float_const_is_subnormal(qconst))
            continue;
         double cf = nir_scalar_as_float(fconst);
         double cq = nir_scalar_as_float(qconst);
         if (isnan(cf) || isnan(cq))
            continue;

         nir_scalar f_canon = fvar;
         nir_scalar q_canon = qvar;
         bool q_flip = q_swapped;
         agx_canon_float_neg(&f_canon, &cf, &fmask, NULL);
         agx_canon_float_neg(&q_canon, &cq, NULL, &q_flip);

         const bool f_abs = nir_scalar_is_alu(f_canon) &&
                            nir_scalar_alu_op(f_canon) == nir_op_fabs;
         const bool q_abs = nir_scalar_is_alu(q_canon) &&
                            nir_scalar_alu_op(q_canon) == nir_op_fabs;
         uint8_t qmask;
         if (nir_scalar_equal(f_canon, q_canon)) {
            if (f_abs) {
               if (cf < 0.0)
                  fmask &= (0x4u | 0x8u);
               else if (cf == 0.0)
                  fmask &= ~0x1u;
            }
            qmask = agx_project_float_const_cmp(fmask, cf, cq);
         } else if (f_abs && !q_abs &&
                    nir_scalar_equal(
                       nir_scalar_chase_movs(nir_scalar_chase_alu_src(f_canon, 0)),
                       q_canon)) {
            qmask = agx_project_abs_to_var_float(fmask, cf, cq);
         } else if (!f_abs && q_abs &&
                    nir_scalar_equal(
                       f_canon,
                       nir_scalar_chase_movs(nir_scalar_chase_alu_src(q_canon, 0)))) {
            qmask = agx_project_var_to_abs_float(fmask, cf, cq);
         } else {
            continue;
         }

         if (q_flip)
            qmask = agx_swap_cmp_mask(qmask);
         possible &= qmask;
         any_ordered_fact = true;
         continue;
      }

      const unsigned bits = qconst.def->bit_size;
      if (bits < 1 || bits > 64)
         continue;

      if (nir_scalar_equal(fvar, qvar)) {
         if (qdom == AGX_CMP_UINT) {
            uint8_t qmask = agx_project_uint_const_cmp(
               fmask, nir_scalar_as_uint(fconst), nir_scalar_as_uint(qconst),
               bits);
            if (q_swapped)
               qmask = agx_swap_cmp_mask(qmask);
            possible &= qmask;
            any_ordered_fact = true;
         } else if (qdom == AGX_CMP_SINT) {
            uint8_t qmask = agx_project_sint_const_cmp(
               fmask, nir_scalar_as_int(fconst), nir_scalar_as_int(qconst),
               bits);
            if (q_swapped)
               qmask = agx_swap_cmp_mask(qmask);
            possible &= qmask;
            any_ordered_fact = true;
         } else {
            if (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) {
               uint8_t um = agx_project_uint_const_cmp(
                  fmask, nir_scalar_as_uint(fconst),
                  nir_scalar_as_uint(qconst), bits);
               if (q_swapped)
                  um = agx_swap_cmp_mask(um);
               possible_uint &= um;
               any_uint = true;
            }
            if (fdom == AGX_CMP_SINT || fdom == AGX_CMP_INT_EQ) {
               uint8_t sm = agx_project_sint_const_cmp(
                  fmask, nir_scalar_as_int(fconst), nir_scalar_as_int(qconst),
                  bits);
               if (q_swapped)
                  sm = agx_swap_cmp_mask(sm);
               possible_sint &= sm;
               any_sint = true;
            }
         }
         continue;
      }

      const uint64_t umax = BITFIELD64_MASK(bits);
      const uint64_t cf_u = nir_scalar_as_uint(fconst) & umax;
      const uint64_t cq_u = nir_scalar_as_uint(qconst) & umax;

      /* Bitmask equality/inequality and known-prefix bits from unsigned
       * intervals: (x & mf) ==/!= cf or (x & mf) in [lo, hi] vs (x & mq) vs cq.
       */
      nir_scalar fbase = {0}, qbase = {0};
      uint64_t mf = 0, mq = 0;
      agx_split_bitmask(fvar, bits, &fbase, &mf);
      agx_split_bitmask(qvar, bits, &qbase, &mq);
      if (nir_scalar_equal(fbase, qbase) && (mf != umax || mq != umax)) {
         if (fmask == 0x2u) {
            agx_merge_bitmask_eq_fact(qdom, q_swapped, mf, cf_u, mq, qconst,
                                      cq_u, bits, &possible, &any_ordered_fact,
                                      &possible_uint, &any_uint, &possible_sint,
                                      &any_sint);
         } else if (fmask == 0x5u && (cf_u & ~mf) == 0 &&
                    (mf & ~mq) == 0 && (cq_u & mf) == cf_u) {
            if (qdom == AGX_CMP_INT_EQ) {
               possible_uint &= 0x5u;
               any_uint = true;
               possible_sint &= 0x5u;
               any_sint = true;
            } else {
               possible &= 0x5u;
               any_ordered_fact = true;
            }
         } else if (fdom == AGX_CMP_UINT &&
                    ((fmask == 0x1u && cf_u > 0) ||
                     (fmask == 0x3u) ||
                     (fmask == 0x6u) ||
                     (fmask == 0x4u && cf_u < umax))) {
            uint64_t lo = (fmask == 0x1u || fmask == 0x3u)
                             ? 0
                             : (fmask == 0x6u ? cf_u : cf_u + 1u);
            uint64_t hi = (fmask == 0x1u)
                             ? (cf_u - 1u)
                             : (fmask == 0x3u ? cf_u : umax);
            hi = MIN2(hi, mf);
            if (lo <= hi) {
               uint64_t fixed = agx_interval_fixed_mask(lo, hi, umax);
               if ((lo & fixed & ~mf) == 0) {
                  uint64_t eff_mf = mf & fixed;
                  if (eff_mf) {
                     agx_merge_bitmask_eq_fact(
                        qdom, q_swapped, eff_mf, lo & eff_mf, mq, qconst, cq_u,
                        bits, &possible, &any_ordered_fact, &possible_uint,
                        &any_uint, &possible_sint, &any_sint);
                  }
               }
            }
         }
         continue;
      }

      /* Shifted unsigned range & offset arithmetic: (v + K) vs C. */
      nir_scalar qadd_base = {0};
      uint64_t qoff = 0;
      if (agx_split_add_const(qvar, bits, &qadd_base, &qoff)) {
         /* Exact value (from v == cf or (x & mf) == cf covering qadd_base)
          * evaluates (qadd_base + qoff) mod 2^bits exactly.
          */
         if (fmask == 0x2u) {
            bool have_val = false;
            uint64_t base_val = 0;
            if (nir_scalar_equal(fvar, qadd_base)) {
               base_val = cf_u;
               have_val = true;
            } else if ((cf_u & ~mf) == 0) {
               nir_scalar qb_bm = {0};
               uint64_t qm_bm = 0;
               agx_split_bitmask(qadd_base, bits, &qb_bm, &qm_bm);
               if (nir_scalar_equal(fbase, qb_bm) && (qm_bm & ~mf) == 0) {
                  base_val = cf_u & qm_bm;
                  have_val = true;
               }
            }
            if (have_val) {
               agx_merge_exact_int_value(qdom, q_swapped,
                                         (base_val + qoff) & umax, qconst,
                                         bits, &possible, &any_ordered_fact,
                                         &possible_uint, &any_uint,
                                         &possible_sint, &any_sint);
               continue;
            }
         }

         /* Plain unsigned interval fact on v projected onto non-wrapping
          * shifted range query ult/uge(v + qoff, cq_u).
          */
         if (qdom == AGX_CMP_UINT &&
             (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) &&
             nir_scalar_equal(fvar, qadd_base) && cq_u > 0) {
            const uint64_t qlo = (UINT64_C(0) - qoff) & umax;
            if (cq_u - 1u <= umax - qlo) {
               const uint64_t qhi = qlo + (cq_u - 1u);
               uint8_t qmask = 0;
               if ((fmask & 0x1u) && cf_u > 0) {
                  uint64_t a = 0, b = cf_u - 1u;
                  if (a <= qhi && b >= qlo)
                     qmask |= 0x1u;
                  if (a < qlo || b > qhi)
                     qmask |= 0x6u;
               }
               if (fmask & 0x2u) {
                  if (cf_u >= qlo && cf_u <= qhi)
                     qmask |= 0x1u;
                  else
                     qmask |= 0x6u;
               }
               if ((fmask & 0x4u) && cf_u < umax) {
                  uint64_t a = cf_u + 1u, b = umax;
                  if (a <= qhi && b >= qlo)
                     qmask |= 0x1u;
                  if (a < qlo || b > qhi)
                     qmask |= 0x6u;
               }
               if (qmask) {
                  if (q_swapped)
                     qmask = agx_swap_cmp_mask(qmask);
                  possible &= qmask;
                  any_ordered_fact = true;
               }
            }
         }
         continue;
      }

      /* Non-wrapping shifted unsigned range fact ult/uge(v + foff, cf_u)
       * projected onto a plain comparison (v vs cq_u) or onto a masked
       * comparison on the same base via interval-invariant prefix bits.
       */
      nir_scalar fadd_base = {0};
      uint64_t foff = 0;
      if (fdom == AGX_CMP_UINT &&
          (fmask == 0x1u || fmask == 0x6u) && cf_u > 0 &&
          agx_split_add_const(fvar, bits, &fadd_base, &foff)) {
         const uint64_t lo = (UINT64_C(0) - foff) & umax;
         if (cf_u - 1u <= umax - lo) {
            const uint64_t hi = lo + (cf_u - 1u);
            if ((qdom == AGX_CMP_UINT || qdom == AGX_CMP_INT_EQ) &&
                nir_scalar_equal(fadd_base, qvar)) {
               uint8_t qmask = 0;
               if (fmask == 0x1u) {
                  qmask = agx_project_uint_interval_cmp(lo, hi, cq_u);
               } else {
                  if (lo > 0)
                     qmask |= agx_project_uint_interval_cmp(0, lo - 1u, cq_u);
                  if (hi < umax)
                     qmask |= agx_project_uint_interval_cmp(hi + 1u, umax, cq_u);
               }
               if (qmask) {
                  if (q_swapped)
                     qmask = agx_swap_cmp_mask(qmask);
                  if (qdom == AGX_CMP_UINT) {
                     possible &= qmask;
                     any_ordered_fact = true;
                  } else {
                     possible_uint &= qmask;
                     any_uint = true;
                  }
               }
            } else if (fmask == 0x1u) {
               nir_scalar fadd_bm = {0};
               uint64_t fadd_m = 0;
               agx_split_bitmask(fadd_base, bits, &fadd_bm, &fadd_m);
               if (nir_scalar_equal(fadd_bm, qbase)) {
                  uint64_t eff_hi = MIN2(hi, fadd_m);
                  if (lo <= eff_hi) {
                     uint64_t fixed = agx_interval_fixed_mask(lo, eff_hi, umax);
                     if ((lo & fixed & ~fadd_m) == 0) {
                        uint64_t eff_mf = fadd_m & fixed;
                        if (eff_mf) {
                           agx_merge_bitmask_eq_fact(
                              qdom, q_swapped, eff_mf, lo & eff_mf, mq, qconst,
                              cq_u, bits, &possible, &any_ordered_fact,
                              &possible_uint, &any_uint, &possible_sint,
                              &any_sint);
                        }
                     }
                  }
               }
            }
         }
      }
   }

   if (qdom == AGX_CMP_INT_EQ) {
      if ((any_uint && possible_uint == 0) ||
          (any_sint && possible_sint == 0))
         return false;
      bool proven_true = false, proven_false = false;
      if (any_uint) {
         if ((possible_uint & qtrue) == possible_uint)
            proven_true = true;
         else if ((possible_uint & qtrue) == 0)
            proven_false = true;
      }
      if (any_sint) {
         if ((possible_sint & qtrue) == possible_sint)
            proven_true = true;
         else if ((possible_sint & qtrue) == 0)
            proven_false = true;
      }
      if (proven_true == proven_false)
         return false;
      *val = proven_true;
      return true;
   }

   if (!any_ordered_fact || possible == 0)
      return false;
   if ((possible & qtrue) == possible) {
      *val = true;
      return true;
   }
   if ((possible & qtrue) == 0) {
      *val = false;
      return true;
   }
   return false;
}

static bool
agx_bcsel_guard_lookup_depth(const struct agx_bcsel_guard_set *set,
                             struct agx_bcsel_ssa_cache *ssa_cache,
                             const nir_def *cond, bool *val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
      return false;

   nir_instr *ci = nir_def_instr((nir_def *)cond);
   if (ci->type == nir_instr_type_load_const) {
      *val = nir_instr_as_load_const(ci)->value[0].b;
      return true;
   }

   if (agx_bcsel_guard_lookup_raw(set, cond, val))
      return true;

   if (ci->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (ssa_cache &&
       agx_bcsel_guard_lookup_cmp(set, ssa_cache, alu, val))
      return true;

   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH)
      return false;

   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1)
         return agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, val,
                                             depth + 1);
      return false;
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, val,
                                       depth + 1)) {
         *val = !*val;
         return true;
      }
      return false;
   case nir_op_iand: {
      bool v0, v1;
      bool k0 = alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && !v0) {
         *val = false;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[1].src.ssa, &v1,
                                             depth + 1);
      if (k1 && !v1) {
         *val = false;
         return true;
      }
      if (k0 && k1) {
         *val = true;
         return true;
      }
      return false;
   }
   case nir_op_ior: {
      bool v0, v1;
      bool k0 = alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && v0) {
         *val = true;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[1].src.ssa, &v1,
                                             depth + 1);
      if (k1 && v1) {
         *val = true;
         return true;
      }
      if (k0 && k1) {
         *val = false;
         return true;
      }
      return false;
   }
   case nir_op_ixor:
   case nir_op_ieq:
   case nir_op_ine: {
      bool v0, v1;
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          alu->src[1].src.ssa->bit_size == 1 &&
          alu->src[1].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, &v0,
                                       depth + 1) &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[1].src.ssa, &v1,
                                       depth + 1)) {
         *val = (alu->op == nir_op_ieq) ? (v0 == v1) : (v0 != v1);
         return true;
      }
      return false;
   }
   case nir_op_bcsel: {
      bool vc;
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, &vc,
                                       depth + 1)) {
         const nir_def *arm = alu->src[vc ? 1 : 2].src.ssa;
         if (arm->bit_size == 1 && arm->num_components == 1)
            return agx_bcsel_guard_lookup_depth(set, ssa_cache, arm, val,
                                                depth + 1);
         return false;
      }
      /* Even when the condition is unknown, a 1-bit bcsel whose two arms
       * evaluate to the same boolean constant under `set` has that constant
       * value (matching nir_op_iand / nir_op_ior short-circuit semantics).
       */
      const nir_def *a1 = alu->src[1].src.ssa;
      const nir_def *a2 = alu->src[2].src.ssa;
      bool v1, v2;
      if (a1->bit_size == 1 && a1->num_components == 1 &&
          a2->bit_size == 1 && a2->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, a1, &v1, depth + 1) &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, a2, &v2, depth + 1) &&
          v1 == v2) {
         *val = v1;
         return true;
      }
      return false;
   }
   default:
      return false;
   }
}

static inline bool
agx_bcsel_guard_lookup_direct(const struct agx_bcsel_guard_set *set,
                              struct agx_bcsel_ssa_cache *ssa_cache,
                              const nir_def *cond, bool *val)
{
   return agx_bcsel_guard_lookup_depth(set, ssa_cache, cond, val, 0);
}

static void
agx_bcsel_guard_add(struct agx_bcsel_guard_set *set, const nir_def *cond,
                    bool val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
      return;

   nir_instr *def_instr = nir_def_instr((nir_def *)cond);
   if (def_instr->type == nir_instr_type_load_const) {
      if (nir_instr_as_load_const(def_instr)->value[0].b != val)
         set->conflicting = true;
      return;
   }

   if (cond->index >= (1u << 31))
      return;

   bool known;
   if (agx_bcsel_guard_lookup_raw(set, cond, &known)) {
      /* A contradictory guard describes an unobservable use. Don't pick
       * an arm based on which fact we happened to visit first.
       */
      set->conflicting = known != val;
      return;
   }

   if (set->count == AGX_BCSEL_GUARD_MAX)
      return;

   set->facts[set->count++] = (cond->index << 1) | (uint32_t)val;

   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH ||
       def_instr->type != nir_instr_type_alu)
      return;

   const nir_alu_instr *alu = nir_instr_as_alu(def_instr);
   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1) {
         agx_bcsel_guard_add(set, alu->src[0].src.ssa, val, depth + 1);
      }
      break;
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1) {
         agx_bcsel_guard_add(set, alu->src[0].src.ssa, !val, depth + 1);
      }
      break;
   case nir_op_iand:
      if (val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, true, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
      }
      break;
   case nir_op_ior:
      if (!val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, false, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
      }
      break;
   case nir_op_bcsel: {
      if (alu->src[0].src.ssa->bit_size != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;
      const nir_def *c = alu->src[0].src.ssa;
      bool s1_const = nir_src_is_const(alu->src[1].src);
      bool s2_const = nir_src_is_const(alu->src[2].src);
      bool s1_sc = alu->src[1].src.ssa->bit_size == 1 &&
                   alu->src[1].src.ssa->num_components == 1;
      bool s2_sc = alu->src[2].src.ssa->bit_size == 1 &&
                   alu->src[2].src.ssa->num_components == 1;
      if (val) {
         if (s2_const &&
             !nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
         } else if (s1_const &&
                    !nir_src_comp_as_bool(alu->src[1].src,
                                          alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, true, depth + 1);
         }
      } else {
         if (s1_const &&
             nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, false, depth + 1);
         } else if (s2_const &&
                    nir_src_comp_as_bool(alu->src[2].src,
                                         alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
         }
      }
      break;
   }
   default:
      break;
   }
}

static inline void
agx_bcsel_guard_intersect(struct agx_bcsel_guard_set *dst,
                          const struct agx_bcsel_guard_set *src)
{
   /* An unobservable use can't constrain the other uses. If all uses
    * conflict, keep the marker so lookup cannot select either arm.
    */
   if (src->conflicting)
      return;
   if (dst->conflicting) {
      agx_bcsel_guard_copy(dst, src);
      return;
   }

   unsigned out = 0;
   for (unsigned i = 0; i < dst->count; ++i) {
      const uint32_t f = dst->facts[i];
      for (unsigned j = 0; j < src->count; ++j) {
         if (src->facts[j] == f) {
            dst->facts[out++] = f;
            break;
         }
      }
   }
   dst->count = out;
}

static inline bool
agx_has_scalar_guard(const nir_alu_instr *alu)
{
   return alu->op == nir_op_bcsel && alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1;
}

static bool
agx_alu_srcs_equal(const nir_alu_src *a, const nir_alu_src *b, unsigned comps)
{
   for (unsigned c = 0; c < comps; ++c) {
      nir_scalar sa = nir_scalar_resolved(a->src.ssa, a->swizzle[c]);
      nir_scalar sb = nir_scalar_resolved(b->src.ssa, b->swizzle[c]);
      if (!nir_scalar_equal(sa, sb))
         return false;
   }
   return true;
}

static bool
agx_bcsel_arms_equal(const nir_alu_instr *alu)
{
   if (alu->op != nir_op_bcsel)
      return false;
   return agx_alu_srcs_equal(&alu->src[1], &alu->src[2],
                             alu->def.num_components);
}

struct agx_bcsel_lit {
   const nir_def *def;
   bool val;
};

/* Split a single boolean fact `(def == val)` into a logically equivalent
 * 2-literal disjunction `a || b`, chasing scalar `mov` and `inot`.
 */
static bool
agx_bcsel_split_disj_step(const nir_def *def, bool val,
                          struct agx_bcsel_lit *a, struct agx_bcsel_lit *b)
{
   for (unsigned d = 0; d < AGX_BCSEL_GUARD_MAX_DEPTH; ++d) {
      if (!def || def->bit_size != 1 || def->num_components != 1)
         return false;
      nir_instr *di = nir_def_instr((nir_def *)def);
      if (di->type != nir_instr_type_alu)
         return false;
      const nir_alu_instr *alu = nir_instr_as_alu(di);
      if (alu->op == nir_op_mov) {
         def = alu->src[0].src.ssa;
         continue;
      }
      if (alu->op == nir_op_inot) {
         def = alu->src[0].src.ssa;
         val = !val;
         continue;
      }

      if (alu->op == nir_op_ior && val) {
         const nir_def *s0 = alu->src[0].src.ssa;
         const nir_def *s1 = alu->src[1].src.ssa;
         if (s0->bit_size == 1 && s0->num_components == 1 &&
             s1->bit_size == 1 && s1->num_components == 1) {
            *a = (struct agx_bcsel_lit){ s0, true };
            *b = (struct agx_bcsel_lit){ s1, true };
            return true;
         }
         return false;
      }

      if (alu->op == nir_op_iand && !val) {
         const nir_def *s0 = alu->src[0].src.ssa;
         const nir_def *s1 = alu->src[1].src.ssa;
         if (s0->bit_size == 1 && s0->num_components == 1 &&
             s1->bit_size == 1 && s1->num_components == 1) {
            *a = (struct agx_bcsel_lit){ s0, false };
            *b = (struct agx_bcsel_lit){ s1, false };
            return true;
         }
         return false;
      }

      if (alu->op == nir_op_bcsel &&
          alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1) {
         const nir_def *c = alu->src[0].src.ssa;
         bool s1_const = nir_src_is_const(alu->src[1].src);
         bool s2_const = nir_src_is_const(alu->src[2].src);
         bool s1_sc = alu->src[1].src.ssa->bit_size == 1 &&
                      alu->src[1].src.ssa->num_components == 1;
         bool s2_sc = alu->src[2].src.ssa->bit_size == 1 &&
                      alu->src[2].src.ssa->num_components == 1;
         if (val) {
            if (s1_const && !s2_const && s2_sc &&
                nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
               *a = (struct agx_bcsel_lit){ c, true };
               *b = (struct agx_bcsel_lit){ alu->src[2].src.ssa, true };
               return true;
            }
            if (s2_const && !s1_const && s1_sc &&
                nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0])) {
               *a = (struct agx_bcsel_lit){ c, false };
               *b = (struct agx_bcsel_lit){ alu->src[1].src.ssa, true };
               return true;
            }
         } else {
            if (s2_const && !s1_const && s1_sc &&
                !nir_src_comp_as_bool(alu->src[2].src,
                                      alu->src[2].swizzle[0])) {
               *a = (struct agx_bcsel_lit){ c, false };
               *b = (struct agx_bcsel_lit){ alu->src[1].src.ssa, false };
               return true;
            }
            if (s1_const && !s2_const && s2_sc &&
                !nir_src_comp_as_bool(alu->src[1].src,
                                      alu->src[1].swizzle[0])) {
               *a = (struct agx_bcsel_lit){ c, true };
               *b = (struct agx_bcsel_lit){ alu->src[2].src.ssa, false };
               return true;
            }
         }
      }
      return false;
   }
   return false;
}

/* Flatten a disjunctive fact into up to AGX_BCSEL_DISJ_TERMS_MAX literals.
 * Returns the number of literals (>= 2) on success, or 0 if not a useful
 * disjunction.
 */
static unsigned
agx_bcsel_extract_disj(const nir_def *def, bool val,
                       struct agx_bcsel_lit out[AGX_BCSEL_DISJ_TERMS_MAX])
{
   struct agx_bcsel_lit a, b;
   if (!agx_bcsel_split_disj_step(def, val, &a, &b))
      return 0;

   out[0] = a;
   out[1] = b;
   unsigned n = 2;

   for (unsigned i = 0; i < n && n < AGX_BCSEL_DISJ_TERMS_MAX;) {
      if (agx_bcsel_split_disj_step(out[i].def, out[i].val, &a, &b)) {
         for (unsigned k = n; k > i + 1; --k)
            out[k] = out[k - 1];
         out[i] = a;
         out[i + 1] = b;
         n++;
      } else {
         i++;
      }
   }

   for (unsigned i = 0; i < n; ++i) {
      nir_instr *li = nir_def_instr((nir_def *)out[i].def);
      if (li->type == nir_instr_type_load_const &&
          nir_instr_as_load_const(li)->value[0].b == out[i].val)
         return 0;
   }
   return n;
}

static bool
agx_bcsel_guard_lookup(const struct agx_bcsel_guard_set *set,
                       struct agx_bcsel_ssa_cache *ssa_cache,
                       const nir_def *cond, bool *val)
{
   if (agx_bcsel_guard_lookup_direct(set, ssa_cache, cond, val))
      return true;

   if (set->conflicting || set->count == 0 || !ssa_cache || !cond ||
       cond->bit_size != 1 || cond->num_components != 1)
      return false;

   nir_def *const *ssa_defs = agx_bcsel_ensure_ssa_defs(ssa_cache);
   if (!ssa_defs)
      return false;
   const unsigned ssa_defs_count = ssa_cache->count;

   unsigned disj_tried = 0;
   for (unsigned i = 0; i < set->count && disj_tried < AGX_BCSEL_DISJ_FACTS_MAX;
        ++i) {
      const uint32_t fidx = set->facts[i] >> 1;
      if (fidx >= ssa_defs_count)
         continue;
      nir_def *fdef = ssa_defs[fidx];
      if (!fdef)
         continue;
      const bool fval = (set->facts[i] & 1u) != 0;

      struct agx_bcsel_lit lits[AGX_BCSEL_DISJ_TERMS_MAX];
      unsigned n = agx_bcsel_extract_disj(fdef, fval, lits);
      if (n < 2)
         continue;
      disj_tried++;

      /* Exact mutually-exclusive, collectively-exhaustive partition:
       * branch j assumes set && !L_0 && ... && !L_{j-1} && L_j.
       * Never recurse case-splitting inside branches.
       */
      struct agx_bcsel_guard_set prefix;
      agx_bcsel_guard_copy(&prefix, set);
      bool all_agree = true;
      bool agreed = false;
      unsigned live = 0;

      for (unsigned j = 0; j < n; ++j) {
         bool known;
         if (agx_bcsel_guard_lookup_direct(&prefix, ssa_cache, lits[j].def,
                                           &known)) {
            if (known == lits[j].val) {
               if (j == 0) {
                  all_agree = false;
                  break;
               }
               bool bv;
               if (!agx_bcsel_guard_lookup_direct(&prefix, ssa_cache, cond,
                                                  &bv) ||
                   (live > 0 && bv != agreed)) {
                  all_agree = false;
                  break;
               }
               agreed = bv;
               live++;
               break;
            }
            agx_bcsel_guard_add(&prefix, lits[j].def, !lits[j].val, 0);
            if (prefix.conflicting)
               break;
            continue;
         }

         struct agx_bcsel_guard_set branch;
         agx_bcsel_guard_copy(&branch, &prefix);
         agx_bcsel_guard_add(&branch, lits[j].def, lits[j].val, 0);
         if (!branch.conflicting) {
            bool bv;
            if (!agx_bcsel_guard_lookup_direct(&branch, ssa_cache, cond, &bv) ||
                (live > 0 && bv != agreed)) {
               all_agree = false;
               break;
            }
            agreed = bv;
            live++;
         }

         agx_bcsel_guard_add(&prefix, lits[j].def, !lits[j].val, 0);
         if (prefix.conflicting)
            break;
      }

      if (all_agree && live > 0) {
         *val = agreed;
         return true;
      }
   }

   return false;
}

static void
agx_bcsel_resolve_arm(const struct agx_bcsel_guard_set *set,
                      struct agx_bcsel_ssa_cache *ssa_cache,
                      nir_alu_src *cur, unsigned comps, unsigned depth)
{
   while (depth < AGX_BCSEL_GUARD_MAX_DEPTH && nir_def_is_alu(cur->src.ssa)) {
      nir_alu_instr *sel = nir_def_as_alu(cur->src.ssa);
      if (!agx_has_scalar_guard(sel))
         break;
      bool cv;
      if (!agx_bcsel_guard_lookup_direct(set, ssa_cache, sel->src[0].src.ssa,
                                         &cv))
         break;
      const nir_alu_src *arm = &sel->src[cv ? 1 : 2];
      cur->src = nir_src_for_ssa(arm->src.ssa);
      for (unsigned c = 0; c < comps; ++c)
         cur->swizzle[c] = arm->swizzle[cur->swizzle[c]];
      depth++;
   }
}

static inline bool
agx_def_is_zero_pressure(const nir_def *d)
{
   const nir_instr *i = nir_def_instr((nir_def *)d);
   if (i->type == nir_instr_type_load_const || i->type == nir_instr_type_undef)
      return true;
   if (i->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_preamble)
      return true;
   return false;
}

/* Replacing `alu` with `res` cannot extend a divergent live range if `res` is
 * already a direct operand of `alu` or is a zero-pressure constant/preamble.
 */
static inline bool
agx_resolved_arm_safe(const nir_alu_instr *alu, const nir_alu_src *res)
{
   return res->src.ssa == alu->src[1].src.ssa ||
          res->src.ssa == alu->src[2].src.ssa ||
          agx_def_is_zero_pressure(res->src.ssa);
}

static bool
agx_bcsel_resolve_under_guards(const struct agx_bcsel_guard_set *set,
                               struct agx_bcsel_ssa_cache *ssa_cache,
                               const nir_alu_instr *alu, nir_alu_src *out)
{
   if (set->conflicting)
      return false;

   const unsigned comps = alu->def.num_components;
   bool cv;
   if (agx_bcsel_guard_lookup_direct(set, ssa_cache, alu->src[0].src.ssa,
                                     &cv)) {
      nir_alu_src res = { NIR_SRC_INIT };
      const nir_alu_src *arm = &alu->src[cv ? 1 : 2];
      res.src = nir_src_for_ssa(arm->src.ssa);
      for (unsigned c = 0; c < comps; ++c)
         res.swizzle[c] = arm->swizzle[c];
      agx_bcsel_resolve_arm(set, ssa_cache, &res, comps, 1);
      if (!agx_resolved_arm_safe(alu, &res))
         return false;
      *out = res;
      return true;
   }

   struct agx_bcsel_guard_set gt, gf;
   agx_bcsel_guard_copy(&gt, set);
   agx_bcsel_guard_add(&gt, alu->src[0].src.ssa, true, 0);
   agx_bcsel_guard_copy(&gf, set);
   agx_bcsel_guard_add(&gf, alu->src[0].src.ssa, false, 0);
   if (gt.conflicting || gf.conflicting)
      return false;

   nir_alu_src rt = { NIR_SRC_INIT }, rf = { NIR_SRC_INIT };
   rt.src = nir_src_for_ssa(alu->src[1].src.ssa);
   rf.src = nir_src_for_ssa(alu->src[2].src.ssa);
   for (unsigned c = 0; c < comps; ++c) {
      rt.swizzle[c] = alu->src[1].swizzle[c];
      rf.swizzle[c] = alu->src[2].swizzle[c];
   }
   agx_bcsel_resolve_arm(&gt, ssa_cache, &rt, comps, 1);
   agx_bcsel_resolve_arm(&gf, ssa_cache, &rf, comps, 1);
   if (agx_alu_srcs_equal(&rt, &rf, comps)) {
      if (!agx_resolved_arm_safe(alu, &rt))
         return false;
      *out = rt;
      return true;
   }

   /* Subsumed outer select: if under (set && cond) the false arm already
    * resolves to the true arm's value, then bcsel(cond, t, f) == f; and
    * symmetrically if under (set && !cond) the true arm resolves to the
    * false arm's value, then bcsel(cond, t, f) == t. Return the original
    * surviving arm so no live range is extended.
    */
   if (nir_def_is_alu(alu->src[2].src.ssa) &&
       agx_has_scalar_guard(nir_def_as_alu(alu->src[2].src.ssa))) {
      nir_alu_src rf_t = { NIR_SRC_INIT };
      rf_t.src = nir_src_for_ssa(alu->src[2].src.ssa);
      for (unsigned c = 0; c < comps; ++c)
         rf_t.swizzle[c] = alu->src[2].swizzle[c];
      agx_bcsel_resolve_arm(&gt, ssa_cache, &rf_t, comps, 1);
      if (agx_alu_srcs_equal(&rt, &rf_t, comps)) {
         nir_alu_src res = { NIR_SRC_INIT };
         res.src = nir_src_for_ssa(alu->src[2].src.ssa);
         for (unsigned c = 0; c < comps; ++c)
            res.swizzle[c] = alu->src[2].swizzle[c];
         *out = res;
         return true;
      }
   }

   if (nir_def_is_alu(alu->src[1].src.ssa) &&
       agx_has_scalar_guard(nir_def_as_alu(alu->src[1].src.ssa))) {
      nir_alu_src rt_f = { NIR_SRC_INIT };
      rt_f.src = nir_src_for_ssa(alu->src[1].src.ssa);
      for (unsigned c = 0; c < comps; ++c)
         rt_f.swizzle[c] = alu->src[1].swizzle[c];
      agx_bcsel_resolve_arm(&gf, ssa_cache, &rt_f, comps, 1);
      if (agx_alu_srcs_equal(&rt_f, &rf, comps)) {
         nir_alu_src res = { NIR_SRC_INIT };
         res.src = nir_src_for_ssa(alu->src[1].src.ssa);
         for (unsigned c = 0; c < comps; ++c)
            res.swizzle[c] = alu->src[1].swizzle[c];
         *out = res;
         return true;
      }
   }
   return false;
}

/* Resolve a nested bcsel `bcsel(a, x, bcsel(b, x, y))` to a single surviving
 * arm when either both arms agree directly or every live branch of a
 * disjunctive guard in `set` agrees on the same underlying value.
 */
static bool
agx_bcsel_resolve_nested(const struct agx_bcsel_guard_set *set,
                         struct agx_bcsel_ssa_cache *ssa_cache,
                         const nir_alu_instr *alu, nir_alu_src *out)
{
   if (set->conflicting)
      return false;

   bool has_nested =
      (nir_def_is_alu(alu->src[1].src.ssa) &&
       agx_has_scalar_guard(nir_def_as_alu(alu->src[1].src.ssa))) ||
      (nir_def_is_alu(alu->src[2].src.ssa) &&
       agx_has_scalar_guard(nir_def_as_alu(alu->src[2].src.ssa)));
   if (!has_nested)
      return false;

   if (agx_bcsel_resolve_under_guards(set, ssa_cache, alu, out))
      return true;

   if (set->count == 0 || !ssa_cache)
      return false;

   nir_def *const *ssa_defs = agx_bcsel_ensure_ssa_defs(ssa_cache);
   if (!ssa_defs)
      return false;
   const unsigned ssa_defs_count = ssa_cache->count;
   const unsigned comps = alu->def.num_components;

   unsigned disj_tried = 0;
   for (unsigned i = 0; i < set->count && disj_tried < AGX_BCSEL_DISJ_FACTS_MAX;
        ++i) {
      const uint32_t fidx = set->facts[i] >> 1;
      if (fidx >= ssa_defs_count)
         continue;
      nir_def *fdef = ssa_defs[fidx];
      if (!fdef)
         continue;
      const bool fval = (set->facts[i] & 1u) != 0;

      struct agx_bcsel_lit lits[AGX_BCSEL_DISJ_TERMS_MAX];
      unsigned n = agx_bcsel_extract_disj(fdef, fval, lits);
      if (n < 2)
         continue;
      disj_tried++;

      struct agx_bcsel_guard_set prefix;
      agx_bcsel_guard_copy(&prefix, set);
      bool all_agree = true;
      nir_alu_src agreed = { NIR_SRC_INIT };
      unsigned live = 0;

      for (unsigned j = 0; j < n; ++j) {
         bool known;
         if (agx_bcsel_guard_lookup_direct(&prefix, ssa_cache, lits[j].def,
                                           &known)) {
            if (known == lits[j].val) {
               if (j == 0) {
                  all_agree = false;
                  break;
               }
               nir_alu_src bres;
               if (!agx_bcsel_resolve_under_guards(&prefix, ssa_cache, alu,
                                                   &bres) ||
                   (live > 0 && !agx_alu_srcs_equal(&agreed, &bres, comps))) {
                  all_agree = false;
                  break;
               }
               agreed = bres;
               live++;
               break;
            }
            agx_bcsel_guard_add(&prefix, lits[j].def, !lits[j].val, 0);
            if (prefix.conflicting)
               break;
            continue;
         }

         struct agx_bcsel_guard_set branch;
         agx_bcsel_guard_copy(&branch, &prefix);
         agx_bcsel_guard_add(&branch, lits[j].def, lits[j].val, 0);
         if (!branch.conflicting) {
            nir_alu_src bres;
            if (!agx_bcsel_resolve_under_guards(&branch, ssa_cache, alu,
                                                &bres) ||
                (live > 0 && !agx_alu_srcs_equal(&agreed, &bres, comps))) {
               all_agree = false;
               break;
            }
            agreed = bres;
            live++;
         }

         agx_bcsel_guard_add(&prefix, lits[j].def, !lits[j].val, 0);
         if (prefix.conflicting)
            break;
      }

      if (all_agree && live > 0) {
         *out = agreed;
         return true;
      }
   }

   return false;
}

struct agx_cf_if_edge {
   nir_if *nif;
   int32_t parent;
   bool in_then;
};

struct agx_cf_if_map {
   int32_t *block_edge;
   struct agx_cf_if_edge *edges;
   unsigned num_blocks;
   unsigned num_edges;
   unsigned edge_cap;
   bool oom;
};

static int32_t
agx_cf_if_map_push(struct agx_cf_if_map *map, nir_if *nif, int32_t parent,
                   bool in_then)
{
   if (map->oom)
      return -1;
   if (map->num_edges == map->edge_cap) {
      unsigned new_cap = map->edge_cap ? map->edge_cap * 2 : 32;
      struct agx_cf_if_edge *new_edges =
         realloc(map->edges, new_cap * sizeof(*new_edges));
      if (!new_edges) {
         map->oom = true;
         return -1;
      }
      map->edges = new_edges;
      map->edge_cap = new_cap;
   }
   int32_t idx = (int32_t)map->num_edges++;
   map->edges[idx].nif = nif;
   map->edges[idx].parent = parent;
   map->edges[idx].in_then = in_then;
   return idx;
}

static void
agx_cf_if_map_walk(struct agx_cf_if_map *map, struct exec_list *cf_list,
                   int32_t cur_edge)
{
   if (map->oom)
      return;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *b = nir_cf_node_as_block(node);
         if (b->index < map->num_blocks)
            map->block_edge[b->index] = cur_edge;
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         int32_t te = agx_cf_if_map_push(map, nif, cur_edge, true);
         int32_t fe = agx_cf_if_map_push(map, nif, cur_edge, false);
         if (map->oom)
            return;
         agx_cf_if_map_walk(map, &nif->then_list, te);
         agx_cf_if_map_walk(map, &nif->else_list, fe);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         agx_cf_if_map_walk(map, &loop->body, cur_edge);
         if (nir_loop_has_continue_construct(loop))
            agx_cf_if_map_walk(map, &loop->continue_list, cur_edge);
         break;
      }
      default:
         break;
      }
   }
}

static void
agx_cf_if_map_init(nir_function_impl *impl, struct agx_cf_if_map *map)
{
   memset(map, 0, sizeof(*map));
   nir_index_blocks(impl);
   map->num_blocks = impl->num_blocks;
   if (!map->num_blocks)
      return;
   map->block_edge = malloc(map->num_blocks * sizeof(*map->block_edge));
   if (!map->block_edge) {
      map->oom = true;
      return;
   }
   for (unsigned i = 0; i < map->num_blocks; ++i)
      map->block_edge[i] = -1;
   agx_cf_if_map_walk(map, &impl->body, -1);
}

static void
agx_cf_if_map_fini(struct agx_cf_if_map *map)
{
   free(map->block_edge);
   free(map->edges);
}

static void
agx_collect_cf_guards(const struct agx_cf_if_map *cf_map, nir_block *block,
                      struct agx_bcsel_guard_set *out)
{
   out->count = 0;
   out->conflicting = false;
   if (cf_map && !cf_map->oom && cf_map->block_edge &&
       block->index < cf_map->num_blocks) {
      for (int32_t e = cf_map->block_edge[block->index]; e >= 0;
           e = cf_map->edges[e].parent) {
         agx_bcsel_guard_add(out, cf_map->edges[e].nif->condition.ssa,
                             cf_map->edges[e].in_then, 0);
      }
      return;
   }

   nir_cf_node *node = &block->cf_node;
   while (node->parent && node->parent->type != nir_cf_node_function) {
      if (node->parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node->parent);
         nir_cf_node *first = node;
         while (!nir_cf_node_is_first(first))
            first = nir_cf_node_prev(first);
         bool in_then = (&first->node == exec_list_get_head(&nif->then_list));
         agx_bcsel_guard_add(out, nif->condition.ssa, in_then, 0);
      }
      node = node->parent;
   }
}

static bool
agx_intrinsic_is_lane_local(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_agx:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_predicated_agx:
   case nir_intrinsic_store_global:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_store_uvs_agx:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_load_from_texture_handle_agx:
   case nir_intrinsic_load_texture_descriptor_word_agx:
   case nir_intrinsic_load_image_descriptor_word_agx:
   case nir_intrinsic_pack_format_agx:
   case nir_intrinsic_unpack_format_agx:
   case nir_intrinsic_sample_mask_agx:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_store_preamble:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_agx:
   case nir_intrinsic_global_atomic_swap_agx:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;
   default:
      return false;
   }
}

static bool
agx_instr_is_lane_local(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_phi:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_jump:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_tex:
      return !nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic:
      return agx_intrinsic_is_lane_local(
         nir_instr_as_intrinsic(instr)->intrinsic);
   default:
      return false;
   }
}

struct agx_cross_lane_taint {
   BITSET_WORD *tainted;
   nir_def **worklist;
   unsigned wl_count;
   unsigned wl_cap;
   unsigned ssa_alloc;
   bool initialized;
   bool all_tainted;
};

static bool
agx_taint_src_cb(nir_src *src, void *state)
{
   struct agx_cross_lane_taint *cl = state;
   if (cl->all_tainted)
      return false;

   nir_def *d = src->ssa;
   if (!d || d->index >= cl->ssa_alloc)
      return true;

   if (BITSET_TEST(cl->tainted, d->index))
      return true;

   BITSET_SET(cl->tainted, d->index);
   nir_instr *parent = nir_def_instr(d);
   if (parent->type == nir_instr_type_load_const ||
       parent->type == nir_instr_type_undef)
      return true;

   if (cl->wl_count == cl->wl_cap) {
      unsigned new_cap = cl->wl_cap ? cl->wl_cap * 2 : 64;
      nir_def **new_wl = realloc(cl->worklist, new_cap * sizeof(*new_wl));
      if (!new_wl) {
         cl->all_tainted = true;
         return false;
      }
      cl->worklist = new_wl;
      cl->wl_cap = new_cap;
   }
   cl->worklist[cl->wl_count++] = d;
   return true;
}

/* Lazily mark every SSA definition that can transitively reach any
 * cross-lane / derivative / subgroup / non-whitelisted instruction.
 * Pure lane-local shaders allocate nothing and take one linear scan.
 */
static void
agx_ensure_cross_lane_taint(nir_function_impl *impl,
                            struct agx_cross_lane_taint *cl)
{
   if (cl->initialized)
      return;
   cl->initialized = true;
   cl->ssa_alloc = impl->ssa_alloc;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (agx_instr_is_lane_local(instr))
            continue;
         if (!cl->tainted) {
            cl->tainted =
               calloc(BITSET_WORDS(cl->ssa_alloc), sizeof(*cl->tainted));
            if (!cl->tainted) {
               cl->all_tainted = true;
               return;
            }
         }
         nir_foreach_src(instr, agx_taint_src_cb, cl);
         if (cl->all_tainted)
            return;
      }
   }

   while (cl->wl_count > 0 && !cl->all_tainted) {
      nir_def *d = cl->worklist[--cl->wl_count];
      nir_foreach_src(nir_def_instr(d), agx_taint_src_cb, cl);
   }

   free(cl->worklist);
   cl->worklist = NULL;
   cl->wl_cap = 0;
}

static inline bool
agx_def_reaches_cross_lane(nir_function_impl *impl,
                           struct agx_cross_lane_taint *cl,
                           const nir_def *def)
{
   agx_ensure_cross_lane_taint(impl, cl);
   if (cl->all_tainted)
      return true;
   if (!cl->tainted)
      return false;
   if (def->index >= cl->ssa_alloc)
      return true;
   return BITSET_TEST(cl->tainted, def->index);
}

/* Output the block whose enclosing nir_if branches guard `use_src`, returning
 * false if `use_src` itself is not a lane-local observation.
 */
static bool
agx_use_is_lane_local(const nir_src *use_src, nir_block **use_block_out)
{
   if (nir_src_is_if(use_src)) {
      nir_if *nif = nir_src_use_if(use_src);
      *use_block_out = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
      return true;
   }

   nir_instr *use_instr = nir_src_use_instr(use_src);
   if (!agx_instr_is_lane_local(use_instr))
      return false;

   if (use_instr->type == nir_instr_type_phi) {
      nir_phi_src *phi_src = container_of(use_src, nir_phi_src, src);
      *use_block_out = phi_src->pred;
      return true;
   }

   *use_block_out = use_instr->block;
   return true;
}

/* Collapse 1-bit scalar bcsel(c, const1, const2) into const, c, or !c
 * (unwrapping an existing inot to avoid emitting a redundant negation).
 */
static bool
agx_fold_const_arms_bool_bcsel(nir_alu_instr *alu,
                               struct agx_bcsel_ssa_cache *ssa_cache)
{
   if (!agx_has_scalar_guard(alu) || alu->def.bit_size != 1 ||
       alu->def.num_components != 1)
      return false;
   if (!nir_src_is_const(alu->src[1].src) || !nir_src_is_const(alu->src[2].src))
      return false;

   bool v1 = nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0]);
   bool v2 = nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0]);
   nir_builder b = nir_builder_at(nir_before_instr(&alu->instr));
   if (v1 == v2) {
      nir_def_rewrite_uses(&alu->def, nir_imm_bool(&b, v1));
   } else if (v1) {
      nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[0]);
   } else {
      nir_def *cdef = alu->src[0].src.ssa;
      if (nir_def_is_alu(cdef) && nir_def_as_alu(cdef)->op == nir_op_inot) {
         nir_alu_instr *inv_alu = nir_def_as_alu(cdef);
         nir_alu_src unwrapped = inv_alu->src[0];
         unwrapped.swizzle[0] =
            inv_alu->src[0].swizzle[alu->src[0].swizzle[0]];
         nir_def_rewrite_uses_with_alu_src(&b, &alu->def, unwrapped);
      } else {
         nir_def *inv = nir_inot(&b, cdef);
         nir_def_rewrite_uses(&alu->def, inv);
      }
   }
   if (ssa_cache->defs && alu->def.index < ssa_cache->count)
      ssa_cache->defs[alu->def.index] = NULL;
   nir_instr_remove(&alu->instr);
   return true;
}

/* Collect any nir_if guards enclosing `use_edge` beyond `base_cf` (the guards
 * enclosing `def_edge`) using the precomputed O(depth) CF-if tree.
 */
static bool
agx_collect_extra_cf_guards(const struct agx_cf_if_map *cf_map,
                            int32_t def_edge, int32_t use_edge,
                            const struct agx_bcsel_guard_set *base_cf,
                            struct agx_bcsel_guard_set *out)
{
   if (use_edge < 0 || use_edge == def_edge)
      return false;

   agx_bcsel_guard_copy(out, base_cf);
   unsigned steps = 0;
   for (int32_t e = use_edge;
        e >= 0 && e != def_edge && steps < AGX_BCSEL_EXTRA_IF_MAX;
        e = cf_map->edges[e].parent, ++steps) {
      agx_bcsel_guard_add(out, cf_map->edges[e].nif->condition.ssa,
                          cf_map->edges[e].in_then, 0);
      if (out->conflicting)
         return true;
   }

   return out->count > base_cf->count;
}

static inline bool
agx_is_scalar_bool_binop(const nir_alu_instr *alu)
{
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;
   switch (alu->op) {
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ieq:
   case nir_op_ine:
      return alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1 &&
             alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1;
   default:
      return false;
   }
}

/* Decompose a 1-bit scalar iand, ior, or const-arm bcsel into a binary
 * OR/AND of two possibly-negated 1-bit scalar literals:
 *   is_or ? (L0 || L1) : (L0 && L1), where L_i = neg_i ? !s_i : s_i.
 */
static bool
agx_decompose_bool_or_and(const nir_alu_instr *alu, bool *is_or,
                          nir_alu_src *s0, bool *neg0,
                          nir_alu_src *s1, bool *neg1)
{
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;

   if (alu->op == nir_op_iand || alu->op == nir_op_ior) {
      if (alu->src[0].src.ssa->bit_size != 1 ||
          alu->src[0].src.ssa->num_components != 1 ||
          alu->src[1].src.ssa->bit_size != 1 ||
          alu->src[1].src.ssa->num_components != 1)
         return false;
      *is_or = (alu->op == nir_op_ior);
      *s0 = alu->src[0];
      *neg0 = false;
      *s1 = alu->src[1];
      *neg1 = false;
      return true;
   }

   if (alu->op == nir_op_bcsel &&
       alu->src[0].src.ssa->bit_size == 1 &&
       alu->src[0].src.ssa->num_components == 1) {
      bool s1_const = nir_src_is_const(alu->src[1].src);
      bool s2_const = nir_src_is_const(alu->src[2].src);
      if (s1_const == s2_const)
         return false;
      if (s1_const) {
         if (alu->src[2].src.ssa->bit_size != 1 ||
             alu->src[2].src.ssa->num_components != 1)
            return false;
         bool c1 =
            nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0]);
         *is_or = c1;
         *s0 = alu->src[0];
         *neg0 = !c1;
         *s1 = alu->src[2];
         *neg1 = false;
         return true;
      } else {
         if (alu->src[1].src.ssa->bit_size != 1 ||
             alu->src[1].src.ssa->num_components != 1)
            return false;
         bool c2 =
            nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0]);
         *is_or = c2;
         *s0 = alu->src[0];
         *neg0 = c2;
         *s1 = alu->src[1];
         *neg1 = false;
         return true;
      }
   }

   return false;
}

static inline bool
agx_is_pass2_bool_op(const nir_alu_instr *alu)
{
   if (agx_is_scalar_bool_binop(alu))
      return true;
   if (alu->op == nir_op_bcsel && alu->def.bit_size == 1 &&
       alu->def.num_components == 1 &&
       alu->src[0].src.ssa->bit_size == 1 &&
       alu->src[0].src.ssa->num_components == 1) {
      return nir_src_is_const(alu->src[1].src) ||
             nir_src_is_const(alu->src[2].src);
   }
   return false;
}

static bool
impl_has_candidate(nir_function_impl *impl, bool *has_if_out)
{
   bool has_if = false;
   bool has_cand = false;
   nir_foreach_block(block, impl) {
      if (block->cf_node.parent &&
          block->cf_node.parent->type == nir_cf_node_if) {
         has_if = true;
         has_cand = true;
         break;
      }
      if (!has_cand) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (agx_has_scalar_guard(alu) || agx_bcsel_arms_equal(alu)) {
               has_cand = true;
               break;
            }
         }
      }
   }
   *has_if_out = has_if;
   return has_cand;
}

bool
agx_nir_opt_bcsel_guard(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_has_if = false;
      if (!impl_has_candidate(impl, &impl_has_if)) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_index_ssa_defs(impl);
      if (impl->ssa_alloc >= (1u << 31)) {
         nir_no_progress(impl);
         continue;
      }

      uint32_t stack_guard_id[2048];
      uint32_t *guard_id = stack_guard_id;
      unsigned guard_id_cap = ARRAY_SIZE(stack_guard_id);

      struct agx_bcsel_guard_set stack_pool[32];
      struct agx_bcsel_guard_set *pool = stack_pool;
      unsigned pool_cap = ARRAY_SIZE(stack_pool);

      struct agx_bcsel_ssa_cache ssa_cache = {
         .impl = impl,
         .defs = NULL,
         .count = impl->ssa_alloc,
         .initialized = false,
      };
      struct agx_cross_lane_taint cross_lane = {0};
      struct agx_cf_if_map cf_map = {0};
      if (impl_has_if)
         agx_cf_if_map_init(impl, &cf_map);

      nir_foreach_block(block, impl) {
         struct agx_bcsel_guard_set cf_guards;
         if (impl_has_if)
            agx_collect_cf_guards(&cf_map, block, &cf_guards);
         else {
            cf_guards.count = 0;
            cf_guards.conflicting = false;
         }
         int32_t def_if_edge =
            (impl_has_if && !cf_map.oom && cf_map.block_edge &&
             block->index < cf_map.num_blocks)
               ? cf_map.block_edge[block->index]
               : -1;

         /* SSA indices are consecutive within each block. Only ALU uses
          * in this block consult the table, so reuse it across blocks.
          */
         unsigned first = UINT_MAX, last = 0;
         bool candidate = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            first = MIN2(first, alu->def.index);
            last = alu->def.index;
            candidate |= agx_has_scalar_guard(alu) ||
                         agx_bcsel_arms_equal(alu);
            if (!candidate && cf_guards.count > 0) {
               if (alu->def.bit_size == 1 && alu->def.num_components == 1) {
                  candidate = true;
               } else {
                  unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
                  for (unsigned s = 0; s < num_inputs; ++s) {
                     nir_def *sdef = alu->src[s].src.ssa;
                     if ((sdef->bit_size == 1 && sdef->num_components == 1 &&
                          !nir_src_is_const(alu->src[s].src)) ||
                         (nir_def_is_alu(sdef) &&
                          agx_has_scalar_guard(nir_def_as_alu(sdef)))) {
                        candidate = true;
                        break;
                     }
                  }
               }
            }
         }

         if (!candidate)
            continue;

         unsigned pool_count = 0;
         uint32_t conflicting_id = 0;
         bool pool_oom = false;

         if (!cf_guards.conflicting) {
            unsigned size = last - first + 1;
            if (size > guard_id_cap) {
               uint32_t *new_ids = malloc(size * sizeof(*new_ids));
               if (!new_ids)
                  break;
               if (guard_id != stack_guard_id)
                  free(guard_id);
               guard_id = new_ids;
               guard_id_cap = size;
            }

            /* Cache extra CF guards across instructions in this block (for
             * defs sharing the same def_if_edge / cf_guards) so a large entry
             * block feeding many sequential or interleaved ifs avoids repeated
             * CF-tree walks.
             */
            struct agx_extra_cf_slot {
               int32_t edge;
               bool had_extra;
               struct agx_bcsel_guard_set eg;
            } extra_cf_cache[4];
            for (unsigned c = 0; c < ARRAY_SIZE(extra_cf_cache); ++c)
               extra_cf_cache[c].edge = -2;

            /* Walk backwards so the guard ID for every local ALU use is
             * initialized before its sources. Sentinel ID 0 represents
             * cf_guards; k > 0 references immutable pool[k - 1].
             */
            nir_foreach_instr_reverse(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;

               nir_alu_instr *alu = nir_instr_as_alu(instr);
               struct agx_bcsel_guard_set g;
               uint32_t cur_id = 0;
               bool first_use = true;
               bool have_local = false;

               nir_foreach_use_including_if(use_src, &alu->def) {
                  bool local_alu = !nir_src_is_if(use_src) &&
                                   nir_src_use_instr(use_src)->block == block &&
                                   nir_src_use_instr(use_src)->type ==
                                      nir_instr_type_alu;
                  if (!local_alu) {
                     nir_block *use_block = NULL;
                     if (!impl_has_if || cf_map.oom || !cf_map.block_edge ||
                         !agx_use_is_lane_local(use_src, &use_block) ||
                         use_block->index >= cf_map.num_blocks) {
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     int32_t use_edge = cf_map.block_edge[use_block->index];
                     if (use_edge < 0 || use_edge == def_if_edge ||
                         agx_def_reaches_cross_lane(impl, &cross_lane,
                                                    &alu->def)) {
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     struct agx_extra_cf_slot *slot =
                        &extra_cf_cache[(unsigned)use_edge & 3u];
                     if (slot->edge != use_edge) {
                        slot->edge = use_edge;
                        slot->had_extra = agx_collect_extra_cf_guards(
                           &cf_map, def_if_edge, use_edge, &cf_guards,
                           &slot->eg);
                     }
                     if (!slot->had_extra) {
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     const struct agx_bcsel_guard_set *eg = &slot->eg;
                     if (eg->conflicting) {
                        if (first_use) {
                           g.count = 0;
                           g.conflicting = true;
                           have_local = true;
                           first_use = false;
                        }
                        continue;
                     }

                     if (first_use) {
                        agx_bcsel_guard_copy(&g, eg);
                        have_local = true;
                        first_use = false;
                     } else if (!have_local) {
                        assert(cur_id != 0);
                        if (pool[cur_id - 1].conflicting) {
                           agx_bcsel_guard_copy(&g, eg);
                           have_local = true;
                        } else {
                           agx_bcsel_guard_copy(&g, &pool[cur_id - 1]);
                           have_local = true;
                           agx_bcsel_guard_intersect(&g, eg);
                           if (!g.conflicting && g.count == cf_guards.count) {
                              cur_id = 0;
                              have_local = false;
                              break;
                           }
                        }
                     } else if (g.conflicting) {
                        agx_bcsel_guard_copy(&g, eg);
                     } else {
                        agx_bcsel_guard_intersect(&g, eg);
                        if (!g.conflicting && g.count == cf_guards.count) {
                           cur_id = 0;
                           have_local = false;
                           break;
                        }
                     }
                     continue;
                  }

                  nir_alu_instr *use_alu =
                     nir_instr_as_alu(nir_src_use_instr(use_src));
                  uint32_t use_id = guard_id[use_alu->def.index - first];

                  bool adds_guard = false;
                  bool guard_val = false;
                  if (agx_has_scalar_guard(use_alu)) {
                     nir_alu_src *asrc = container_of(use_src, nir_alu_src, src);
                     unsigned src_idx = asrc - use_alu->src;
                     if (src_idx == 1 || src_idx == 2) {
                        adds_guard = true;
                        guard_val = (src_idx == 1);
                     }
                  }

                  if (!adds_guard) {
                     if (use_id == 0) {
                        /* Every non-conflicting guard set in this block is a
                         * superset of cf_guards, and intersecting conflicting
                         * with cf_guards yields cf_guards.
                         */
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     const struct agx_bcsel_guard_set *src = &pool[use_id - 1];
                     if (first_use) {
                        cur_id = use_id;
                        first_use = false;
                     } else if (src->conflicting) {
                        /* Intersecting with an unobservable use is a no-op. */
                     } else if (!have_local) {
                        assert(cur_id != 0);
                        if (cur_id == use_id) {
                           /* Identical pool entry: S ∩ S = S. */
                        } else if (pool[cur_id - 1].conflicting) {
                           cur_id = use_id;
                        } else {
                           agx_bcsel_guard_copy(&g, &pool[cur_id - 1]);
                           have_local = true;
                           agx_bcsel_guard_intersect(&g, src);
                           if (!g.conflicting && g.count == cf_guards.count) {
                              cur_id = 0;
                              have_local = false;
                              break;
                           }
                        }
                     } else if (g.conflicting) {
                        cur_id = use_id;
                        have_local = false;
                     } else {
                        agx_bcsel_guard_intersect(&g, src);
                        if (!g.conflicting && g.count == cf_guards.count) {
                           cur_id = 0;
                           have_local = false;
                           break;
                        }
                     }
                  } else {
                     const struct agx_bcsel_guard_set *base =
                        use_id ? &pool[use_id - 1] : &cf_guards;
                     if (base->conflicting) {
                        if (first_use) {
                           cur_id = use_id;
                           first_use = false;
                        }
                        continue;
                     }

                     struct agx_bcsel_guard_set eg;
                     agx_bcsel_guard_copy(&eg, base);
                     agx_bcsel_guard_add(&eg, use_alu->src[0].src.ssa,
                                         guard_val, 0);

                     if (eg.conflicting) {
                        if (first_use) {
                           g.count = 0;
                           g.conflicting = true;
                           have_local = true;
                           first_use = false;
                        }
                        continue;
                     }

                     if (eg.count == cf_guards.count) {
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     if (first_use) {
                        if (use_id != 0 && eg.count == base->count) {
                           cur_id = use_id;
                        } else {
                           agx_bcsel_guard_copy(&g, &eg);
                           have_local = true;
                        }
                        first_use = false;
                     } else if (!have_local) {
                        assert(cur_id != 0);
                        if (cur_id == use_id && eg.count == base->count) {
                           /* Identical guard set: S ∩ S = S. */
                        } else if (pool[cur_id - 1].conflicting) {
                           if (use_id != 0 && eg.count == base->count) {
                              cur_id = use_id;
                           } else {
                              agx_bcsel_guard_copy(&g, &eg);
                              have_local = true;
                           }
                        } else {
                           agx_bcsel_guard_copy(&g, &pool[cur_id - 1]);
                           have_local = true;
                           agx_bcsel_guard_intersect(&g, &eg);
                           if (!g.conflicting && g.count == cf_guards.count) {
                              cur_id = 0;
                              have_local = false;
                              break;
                           }
                        }
                     } else if (g.conflicting) {
                        if (use_id != 0 && eg.count == base->count) {
                           cur_id = use_id;
                           have_local = false;
                        } else {
                           agx_bcsel_guard_copy(&g, &eg);
                        }
                     } else {
                        agx_bcsel_guard_intersect(&g, &eg);
                        if (!g.conflicting && g.count == cf_guards.count) {
                           cur_id = 0;
                           have_local = false;
                           break;
                        }
                     }
                  }
               }

               uint32_t final_id;
               if (first_use) {
                  final_id = 0;
               } else if (!have_local) {
                  final_id = cur_id;
               } else if (g.conflicting) {
                  if (!conflicting_id) {
                     conflicting_id =
                        agx_bcsel_pool_push(&pool, &pool_count, &pool_cap,
                                            stack_pool, &g);
                     if (!conflicting_id) {
                        pool_oom = true;
                        break;
                     }
                  }
                  final_id = conflicting_id;
               } else if (g.count == cf_guards.count) {
                  final_id = 0;
               } else {
                  final_id = agx_bcsel_pool_push(&pool, &pool_count, &pool_cap,
                                                 stack_pool, &g);
                  if (!final_id) {
                     pool_oom = true;
                     break;
                  }
               }

               guard_id[alu->def.index - first] = final_id;
            }

            if (pool_oom)
               break;
         }

         /* A forward walk eliminates proven selects and proven 1-bit scalar
          * comparisons/booleans before their users. Track surviving 1-bit
          * boolean binops and const-arm 1-bit selects for a second
          * partial-simplification pass so non-const rewrites never disturb
          * precomputed guard sets during Pass 1.
          */
         bool has_bool_binop = false;
         bool guard_ids_stale = false;
         struct agx_failed_lookup {
            uint32_t def_idx;
            uint32_t gid;
         } failed_lookups[16];
         memset(failed_lookups, 0xff, sizeof(failed_lookups));

         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            uint32_t cur_gid = 0;
            const struct agx_bcsel_guard_set *g;
            if (cf_guards.conflicting) {
               g = &cf_guards;
            } else {
               cur_gid = guard_id[alu->def.index - first];
               g = cur_gid ? &pool[cur_gid - 1] : &cf_guards;
            }

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                  ssa_cache.defs[alu->def.index] = NULL;
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            if (agx_has_scalar_guard(alu)) {
               bool val;
               nir_alu_src resolved;
               if (agx_bcsel_guard_lookup(g, &ssa_cache, alu->src[0].src.ssa,
                                          &val)) {
                  /* The proof covers every use. Compose the arm's swizzle
                   * into ALU consumers. Insert any move for other uses before
                   * the select so this walk skips the new definition, which
                   * has no entry in the guard table.
                   */
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                    alu->src[val ? 1 : 2]);
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  continue;
               }
               if (agx_bcsel_resolve_nested(g, &ssa_cache, alu, &resolved)) {
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses_with_alu_src(&b, &alu->def, resolved);
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  guard_ids_stale = true;
                  impl_progress = true;
                  continue;
               }
            } else if (!g->conflicting && alu->def.bit_size == 1 &&
                       alu->def.num_components == 1 &&
                       !nir_def_is_unused(&alu->def)) {
               bool val;
               if (agx_bcsel_guard_lookup(g, &ssa_cache, &alu->def, &val)) {
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses(&alu->def, nir_imm_bool(&b, val));
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  continue;
               }
            }

            if (g->conflicting)
               continue;

            unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
            bool alu_is_guard = agx_has_scalar_guard(alu);
            for (unsigned s = 0; s < num_inputs; ++s) {
               nir_alu_src *src = &alu->src[s];
               struct agx_bcsel_guard_set eg;
               const struct agx_bcsel_guard_set *use_g = g;
               if (alu_is_guard && (s == 1 || s == 2)) {
                  agx_bcsel_guard_copy(&eg, g);
                  agx_bcsel_guard_add(&eg, alu->src[0].src.ssa, s == 1, 0);
                  use_g = &eg;
               }

               if (nir_def_is_alu(src->src.ssa) &&
                   agx_has_scalar_guard(nir_def_as_alu(src->src.ssa))) {
                  nir_alu_instr *sel = nir_def_as_alu(src->src.ssa);
                  bool val;
                  if (agx_bcsel_guard_lookup(use_g, &ssa_cache,
                                             sel->src[0].src.ssa, &val)) {
                     /* Other uses keep this select live. Bypass only arms
                      * that cannot extend a live range.
                      */
                     nir_alu_src *arm = &sel->src[val ? 1 : 2];
                     if (agx_def_is_zero_pressure(arm->src.ssa)) {
                        unsigned comps =
                           nir_ssa_alu_instr_src_components(alu, s);
                        nir_src_rewrite(&src->src, arm->src.ssa);
                        for (unsigned c = 0; c < comps; ++c)
                           src->swizzle[c] = arm->swizzle[src->swizzle[c]];
                        impl_progress = true;
                        continue;
                     }
                  }
               }

               /* Substitute proven 1-bit scalar ALU inputs (e.g., outer
                * comparisons feeding b2i32/inot/bcsel inside an if) with
                * zero-pressure boolean constants. Memoize failed queries on
                * (def_idx, cur_gid) so repeated uses of an unproven boolean
                * def under the same guard set skip redundant tree lookups.
                */
               if (!(alu_is_guard && s == 0) && use_g->count > 0 &&
                   !use_g->conflicting && src->src.ssa->bit_size == 1 &&
                   src->src.ssa->num_components == 1 &&
                   !nir_src_is_const(src->src)) {
                  const uint32_t sidx = src->src.ssa->index;
                  bool memo_hit = false;
                  unsigned fslot = 0;
                  if (use_g == g) {
                     fslot = ((sidx * 2654435761u) ^ cur_gid) & 15u;
                     if (failed_lookups[fslot].def_idx == sidx &&
                         failed_lookups[fslot].gid == cur_gid) {
                        memo_hit = true;
                     } else if (!cf_guards.conflicting &&
                                nir_def_is_alu(src->src.ssa) &&
                                !agx_has_scalar_guard(
                                   nir_def_as_alu(src->src.ssa)) &&
                                sidx >= first && sidx <= last &&
                                guard_id[sidx - first] == cur_gid) {
                        memo_hit = true;
                     }
                  }
                  bool val;
                  if (!memo_hit) {
                     if (agx_bcsel_guard_lookup(use_g, &ssa_cache, src->src.ssa,
                                                &val)) {
                        nir_builder b = nir_builder_at(nir_before_instr(instr));
                        nir_src_rewrite(&src->src, nir_imm_bool(&b, val));
                        src->swizzle[0] = 0;
                        impl_progress = true;
                     } else if (use_g == g) {
                        failed_lookups[fslot].def_idx = sidx;
                        failed_lookups[fslot].gid = cur_gid;
                     }
                  }
               }
            }

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                  ssa_cache.defs[alu->def.index] = NULL;
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            if (agx_fold_const_arms_bool_bcsel(alu, &ssa_cache)) {
               impl_progress = true;
               continue;
            }

            if (agx_is_pass2_bool_op(alu))
               has_bool_binop = true;
         }

         if (has_bool_binop && !cf_guards.conflicting) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (nir_def_is_unused(&alu->def) ||
                   alu->def.index < first || alu->def.index > last)
                  continue;

               if (agx_bcsel_arms_equal(alu)) {
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  continue;
               }

               if (agx_fold_const_arms_bool_bcsel(alu, &ssa_cache)) {
                  impl_progress = true;
                  continue;
               }

               if (!agx_is_pass2_bool_op(alu))
                  continue;

               uint32_t gid = guard_id[alu->def.index - first];
               const struct agx_bcsel_guard_set *g =
                  (guard_ids_stale || !gid) ? &cf_guards : &pool[gid - 1];
               if (g->conflicting)
                  continue;

               bool is_or = false;
               nir_alu_src srcs[2];
               bool negs[2];
               if (agx_decompose_bool_or_and(alu, &is_or, &srcs[0], &negs[0],
                                             &srcs[1], &negs[1])) {
                  const bool absorb = is_or;
                  const bool neutral = !is_or;
                  bool rewrote = false;

                  /* 1. Simplify when either literal is already known under g. */
                  for (unsigned s = 0; s < 2; ++s) {
                     bool sv;
                     if (!agx_bcsel_guard_lookup(g, &ssa_cache,
                                                 srcs[s].src.ssa, &sv))
                        continue;

                     unsigned other = 1u - s;
                     nir_builder b = nir_builder_at(nir_before_instr(instr));
                     if ((sv ^ negs[s]) == absorb) {
                        nir_def_rewrite_uses(&alu->def,
                                             nir_imm_bool(&b, absorb));
                     } else if (negs[other]) {
                        nir_def *inv = nir_inot(&b, srcs[other].src.ssa);
                        nir_def_rewrite_uses(&alu->def, inv);
                     } else {
                        nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                          srcs[other]);
                     }
                     if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                        ssa_cache.defs[alu->def.index] = NULL;
                     nir_instr_remove(instr);
                     impl_progress = true;
                     rewrote = true;
                     break;
                  }
                  if (rewrote)
                     continue;

                  /* 2. Bidirectional implication on late 1-bit const-arm bcsel
                   * (AGX lowers boolean AND/OR to const-arm 1-bit bcsel): if
                   * assuming L_i == neutral proves L_other, then L0 OP L1
                   * reduces to L_i (when L_other == neutral) or to absorb
                   * (when L_other == absorb). Prefer non-negated literals
                   * first to avoid emitting inot.
                   */
                  if (alu->op != nir_op_bcsel)
                     continue;
                  const unsigned first_s = (negs[0] && !negs[1]) ? 1u : 0u;
                  for (unsigned step = 0; step < 2; ++step) {
                     unsigned s = first_s ^ step;
                     unsigned other = 1u - s;
                     struct agx_bcsel_guard_set eg;
                     agx_bcsel_guard_copy(&eg, g);
                     agx_bcsel_guard_add(&eg, srcs[s].src.ssa,
                                         neutral ^ negs[s], 0);
                     if (eg.conflicting)
                        continue;

                     bool ov;
                     if (!agx_bcsel_guard_lookup_direct(&eg, &ssa_cache,
                                                        srcs[other].src.ssa,
                                                        &ov))
                        continue;

                     nir_builder b = nir_builder_at(nir_before_instr(instr));
                     if ((ov ^ negs[other]) == absorb) {
                        nir_def_rewrite_uses(&alu->def,
                                             nir_imm_bool(&b, absorb));
                     } else if (negs[s]) {
                        nir_def *inv = nir_inot(&b, srcs[s].src.ssa);
                        nir_def_rewrite_uses(&alu->def, inv);
                     } else {
                        nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                          srcs[s]);
                     }
                     if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                        ssa_cache.defs[alu->def.index] = NULL;
                     nir_instr_remove(instr);
                     impl_progress = true;
                     break;
                  }
                  continue;
               }

               if (!agx_is_scalar_bool_binop(alu))
                  continue;

               for (unsigned s = 0; s < 2; ++s) {
                  bool sv;
                  if (!agx_bcsel_guard_lookup(g, &ssa_cache,
                                              alu->src[s].src.ssa, &sv))
                     continue;

                  unsigned other = 1u - s;
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  bool invert_other =
                     (alu->op == nir_op_ieq) ? !sv : sv;
                  if (invert_other) {
                     nir_def *inv = nir_inot(&b, alu->src[other].src.ssa);
                     nir_def_rewrite_uses(&alu->def, inv);
                  } else {
                     nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                       alu->src[other]);
                  }
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  break;
               }
            }
         }
      }

      agx_cf_if_map_fini(&cf_map);
      free(cross_lane.tainted);
      free(cross_lane.worklist);
      if (ssa_cache.defs && ssa_cache.defs != ssa_cache.stack_defs)
         free(ssa_cache.defs);
      if (pool != stack_pool)
         free(pool);
      if (guard_id != stack_guard_id)
         free(guard_id);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
agx_tex_srcs_convergent(const nir_tex_instr *tex, unsigned group)
{
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      bool match = false;
      switch (tex->src[i].src_type) {
      case nir_tex_src_texture_deref:
      case nir_tex_src_texture_handle:
      case nir_tex_src_texture_offset:
      case nir_tex_src_texture_heap_offset:
      case nir_tex_src_texture_deref_intrinsic:
         match = (group == 0);
         break;
      case nir_tex_src_sampler_deref:
      case nir_tex_src_sampler_handle:
      case nir_tex_src_sampler_offset:
      case nir_tex_src_sampler_heap_offset:
      case nir_tex_src_sampler_deref_intrinsic:
         match = (group == 1);
         break;
      case nir_tex_src_texture_2_deref:
      case nir_tex_src_texture_2_handle:
      case nir_tex_src_texture_2_heap_offset:
         match = (group == 2);
         break;
      case nir_tex_src_sampler_2_deref:
      case nir_tex_src_sampler_2_handle:
      case nir_tex_src_sampler_2_heap_offset:
         match = (group == 3);
         break;
      default:
         break;
      }
      if (match && tex->src[i].src.ssa->divergent)
         return false;
   }
   return true;
}

/*
 * Fold trivial bcsel instructions — identical arms bcsel(c, x, x) -> x and
 * constant scalar conditions bcsel(const, a, b) — and clear stale
 * texture_non_uniform / sampler_non_uniform flags when every resource handle
 * source is proved convergent by divergence analysis.
 *
 * Tail-merging (agx_nir_opt_tail_merge_if) and late nir_opt_peephole_select
 * can leave bcsel(div_cond, uniform_handle, uniform_handle) feeding texture
 * descriptor loads; folding those selects before preamble formation and after
 * late peephole select restores convergence, lets uniform descriptor loads
 * hoist into the preamble, and drops unnecessary non-uniform texture flags.
 */
bool
agx_nir_opt_trivial_bcsel_and_non_uniform(nir_shader *nir)
{
   bool progress = false;
   const nir_divergence_options div_opts =
      nir->options ? nir->options->divergence_analysis_options : 0;

   nir_foreach_function_impl(impl, nir) {
      bool bcsel_progress = false;
      bool any_non_uniform_tex = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->texture_non_uniform || tex->sampler_non_uniform ||
                   tex->texture_2_non_uniform || tex->sampler_2_non_uniform)
                  any_non_uniform_tex = true;
               continue;
            }
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel)
               continue;

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               nir_instr_remove(instr);
               bcsel_progress = true;
               continue;
            }

            if (agx_has_scalar_guard(alu) &&
                nir_src_is_const(alu->src[0].src)) {
               bool cond_val =
                  nir_src_comp_as_bool(alu->src[0].src, alu->src[0].swizzle[0]);
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                 alu->src[cond_val ? 1 : 2]);
               nir_instr_remove(instr);
               bcsel_progress = true;
               continue;
            }
         }
      }

      bool non_uniform_progress = false;
      if (any_non_uniform_tex) {
         if (bcsel_progress ||
             !(impl->valid_metadata & nir_metadata_divergence)) {
            nir_divergence_analysis_impl(impl, div_opts);
         }

         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->texture_non_uniform &&
                   agx_tex_srcs_convergent(tex, 0)) {
                  tex->texture_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->sampler_non_uniform &&
                   agx_tex_srcs_convergent(tex, 1)) {
                  tex->sampler_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->texture_2_non_uniform &&
                   agx_tex_srcs_convergent(tex, 2)) {
                  tex->texture_2_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->sampler_2_non_uniform &&
                   agx_tex_srcs_convergent(tex, 3)) {
                  tex->sampler_2_non_uniform = false;
                  non_uniform_progress = true;
               }
            }
         }
      }

      bool impl_progress = bcsel_progress || non_uniform_progress;
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static inline uint64_t
contiguous_low_mask(uint64_t known_bits)
{
   uint64_t inv = ~known_bits;
   if (!inv)
      return 0xffffu;
   unsigned k = MIN2((unsigned)__builtin_ctzll(inv), 16u);
   return k ? ((UINT64_C(1) << k) - 1u) : 0;
}

static bool
known_mod_combine_mul(uint64_t m0, uint64_t r0, uint64_t m1, uint64_t r1,
                      uint64_t *mask_out, uint64_t *rem_out)
{
   unsigned k0 = m0 ? (unsigned)__builtin_ctzll(~m0) : 0;
   unsigned k1 = m1 ? (unsigned)__builtin_ctzll(~m1) : 0;
   unsigned tz0 = m0 ? (r0 ? (unsigned)__builtin_ctzll(r0) : k0) : 0;
   unsigned tz1 = m1 ? (r1 ? (unsigned)__builtin_ctzll(r1) : k1) : 0;
   unsigned k = MIN2(MIN2(k0 + tz1, k1 + tz0), 16u);
   if (!k)
      return false;

   uint64_t m = (UINT64_C(1) << k) - 1u;
   *mask_out = m;
   *rem_out = (r0 * r1) & m;
   return true;
}

/*
 * Infer a contiguous power-of-two low-bit mask `mask = (1u << k) - 1` (k >= 1)
 * and residue `rem = val & mask` proved constant for 16-, 32-, or 64-bit `s`.
 */
static bool
agx_def_known_mod(nir_scalar s, unsigned depth, uint64_t *mask_out,
                  uint64_t *rem_out)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || depth > 4)
      return false;

   const unsigned bits = s.def->bit_size;
   if (bits != 16 && bits != 32 && bits != 64)
      return false;

   if (nir_scalar_is_const(s)) {
      *mask_out = 0xffffu;
      *rem_out = nir_scalar_as_uint(s) & 0xffffu;
      return true;
   }

   if (nir_def_instr(s.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_def_as_phi(s.def);
      unsigned num_srcs = 0;
      nir_scalar srcs[2] = {{0}, {0}};
      nir_foreach_phi_src(ps, phi) {
         if (num_srcs < 2)
            srcs[num_srcs] =
               nir_scalar_chase_movs(nir_get_scalar(ps->src.ssa, s.comp));
         num_srcs++;
      }
      if (num_srcs == 0)
         return false;

      /* Recognize 2-source loop-header IV phis: v = phi(init, v +/- step).
       * Since k <= 16 <= bits, 2^k divides 2^bits so modular wrap preserves
       * (v & m) == (init & m) whenever (step & m) == 0.
       */
      if (num_srcs == 2) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar upd = srcs[i];
            nir_scalar init = srcs[1u - i];
            if (!nir_scalar_is_alu(upd))
               continue;
            nir_op uop = nir_scalar_alu_op(upd);
            if (uop != nir_op_iadd && uop != nir_op_isub)
               continue;
            nir_scalar u0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(upd, 0));
            nir_scalar u1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(upd, 1));
            nir_scalar step = {0};
            bool is_iv = false;
            if (nir_scalar_equal(u0, s)) {
               step = u1;
               is_iv = true;
            } else if (uop == nir_op_iadd && nir_scalar_equal(u1, s)) {
               step = u0;
               is_iv = true;
            }
            if (!is_iv)
               continue;

            uint64_t m0 = 0, r0 = 0, ms = 0, rs = 0;
            if (!agx_def_known_mod(init, depth + 1, &m0, &r0) ||
                !agx_def_known_mod(step, depth + 1, &ms, &rs))
               return false;
            uint64_t nz = rs & ms;
            uint64_t m_step =
               nz ? ((UINT64_C(1) << __builtin_ctzll(nz)) - 1u) : ms;
            uint64_t m = m0 & m_step;
            if (!m)
               return false;
            *mask_out = m;
            *rem_out = r0 & m;
            return true;
         }
      }

      /* Acyclic merge phi: intersect known low-bit residues across all arms. */
      uint64_t m = 0, r = 0;
      bool have = false;
      nir_foreach_phi_src(ps, phi) {
         nir_scalar ps_sc =
            nir_scalar_chase_movs(nir_get_scalar(ps->src.ssa, s.comp));
         if (nir_scalar_equal(ps_sc, s))
            continue;
         uint64_t ms = 0, rs = 0;
         if (!agx_def_known_mod(ps_sc, depth + 1, &ms, &rs))
            return false;
         if (!have) {
            m = ms;
            r = rs;
            have = true;
         } else {
            m &= ms;
            uint64_t diff = (r ^ rs) & m;
            if (diff)
               m &= (UINT64_C(1) << __builtin_ctzll(diff)) - 1u;
            if (!m)
               return false;
            r &= m;
         }
      }
      if (!have || !m)
         return false;
      *mask_out = m;
      *rem_out = r;
      return true;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
      return agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1,
                               mask_out, rem_out);
   case nir_op_ishl: {
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m0 = 0, r0 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      unsigned k0 = m0 ? (unsigned)__builtin_ctzll(~m0) : 0;
      unsigned k = MIN2(k0 + sh, 16u);
      if (!k)
         return false;
      uint64_t m = (UINT64_C(1) << k) - 1u;
      *mask_out = m;
      *rem_out = (sh < 16u ? (r0 << sh) : 0u) & m;
      return true;
   }
   case nir_op_ushr:
   case nir_op_ishr: {
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m0 = 0, r0 = 0;
      if (sh >= 16u ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0))
         return false;
      uint64_t m = m0 >> sh;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 >> sh) & m;
      return true;
   }
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      /* (src0 * src1) +/- (src2 << src3) */
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 3));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m2 = 0, r2 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 2), depth + 1, &m2, &r2);
      unsigned k2 = m2 ? (unsigned)__builtin_ctzll(~m2) : 0;
      unsigned k_shl = MIN2(k2 + sh, 16u);
      if (!k_shl)
         return false;
      uint64_t m_shl = (UINT64_C(1) << k_shl) - 1u;
      uint64_t r_shl = (sh < 16u ? (r2 << sh) : 0u) & m_shl;

      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0, m01 = 0, r01 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      if (!known_mod_combine_mul(m0, r0, m1, r1, &m01, &r01))
         return false;

      uint64_t m = m01 & m_shl;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out =
         (op == nir_op_imadshl_agx ? (r01 + r_shl) : (r01 - r_shl)) & m;
      return true;
   }
   case nir_op_iand: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      uint64_t m = contiguous_low_mask((m0 & m1) | (m0 & ~r0) | (m1 & ~r1));
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 & r1) & m;
      return true;
   }
   case nir_op_ior: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      uint64_t m = contiguous_low_mask((m0 & m1) | (m0 & r0) | (m1 & r1));
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 | r1) & m;
      return true;
   }
   case nir_op_ixor: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1))
         return false;
      uint64_t m = m0 & m1;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 ^ r1) & m;
      return true;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      return known_mod_combine_mul(m0, r0, m1, r1, mask_out, rem_out);
   }
   case nir_op_ineg: {
      uint64_t m0 = 0, r0 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0))
         return false;
      *mask_out = m0;
      *rem_out = (-r0) & m0;
      return true;
   }
   case nir_op_iadd:
   case nir_op_isub: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1))
         return false;
      uint64_t m = m0 & m1;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (op == nir_op_iadd ? (r0 + r1) : (r0 - r1)) & m;
      return true;
   }
   case nir_op_bcsel: {
      uint64_t m1 = 0, r1 = 0, m2 = 0, r2 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 2), depth + 1, &m2, &r2))
         return false;
      uint64_t m = m1 & m2;
      uint64_t diff = (r1 ^ r2) & m;
      if (diff)
         m &= (UINT64_C(1) << __builtin_ctzll(diff)) - 1u;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = r1 & m;
      return true;
   }
   default:
      return false;
   }
}

/*
 * Canonicalize integer comparisons against misaligned constants when the other
 * operand has a proved power-of-two residue `(x & mask) == rem`.
 *
 * When a strided constant LUT (e.g. vec2[] indexed by 2*i and 2*i+1) is lowered
 * to a binary-search tree of `ilt(idx, C)` + `bcsel`, half (or 3/4 for vec4[])
 * of the comparison thresholds do not match the index's parity/alignment.
 * Rounding `C` to the next/previous aligned value makes redundant thresholds
 * CSE onto their neighbors so `agx_nir_opt_bcsel_guard` folds the dead leaves.
 */
bool
agx_nir_opt_aligned_cmp(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1 || alu->def.bit_size != 1)
               continue;

            bool is_signed = false;
            bool is_eq = false;
            switch (alu->op) {
            case nir_op_ilt:
            case nir_op_ige:
               is_signed = true;
               break;
            case nir_op_ult:
            case nir_op_uge:
               is_signed = false;
               break;
            case nir_op_ieq:
            case nir_op_ine:
               is_eq = true;
               break;
            default:
               continue;
            }

            const unsigned bits = alu->src[0].src.ssa->bit_size;
            if ((bits != 16 && bits != 32 && bits != 64) ||
                alu->src[1].src.ssa->bit_size != bits)
               continue;

            bool c0 = nir_src_is_const(alu->src[0].src);
            bool c1 = nir_src_is_const(alu->src[1].src);
            if (c0 == c1)
               continue;

            unsigned c_idx = c1 ? 1 : 0;
            unsigned x_idx = 1 - c_idx;
            nir_scalar x_sc = nir_get_scalar(alu->src[x_idx].src.ssa,
                                             alu->src[x_idx].swizzle[0]);

            uint64_t mask = 0, rem = 0;
            if (!agx_def_known_mod(x_sc, 0, &mask, &rem))
               continue;

            uint64_t c_u64 =
               nir_src_comp_as_uint(alu->src[c_idx].src,
                                    alu->src[c_idx].swizzle[0]);
            if ((c_u64 & mask) == rem)
               continue;

            if (is_eq) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def *k = nir_imm_bool(&b, alu->op == nir_op_ine);
               nir_def_rewrite_uses(&alu->def, k);
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            const uint64_t umax = BITFIELD64_MASK(bits);
            const int64_t smax = (int64_t)BITFIELD64_MASK(bits - 1);
            const int64_t smin =
               bits == 64 ? INT64_MIN : -(int64_t)(UINT64_C(1) << (bits - 1));
            const int64_t c_s64 =
               nir_src_comp_as_int(alu->src[c_idx].src,
                                   alu->src[c_idx].swizzle[0]);

            uint64_t new_c = 0;
            bool ok = false;
            if (c_idx == 1) {
               /* x < C  or  x >= C: round C up to smallest v >= C with (v & mask) == rem */
               uint64_t delta = (rem - c_u64) & mask;
               if (is_signed) {
                  if ((uint64_t)smax - (uint64_t)c_s64 >= delta) {
                     new_c = (uint64_t)c_s64 + delta;
                     ok = true;
                  }
               } else {
                  if (delta <= umax - c_u64) {
                     new_c = c_u64 + delta;
                     ok = true;
                  }
               }
            } else {
               /* C < x  or  C >= x: round C down to largest v <= C with (v & mask) == rem */
               uint64_t delta = (c_u64 - rem) & mask;
               if (is_signed) {
                  if ((uint64_t)c_s64 - (uint64_t)smin >= delta) {
                     new_c = (uint64_t)c_s64 - delta;
                     ok = true;
                  }
               } else {
                  if (c_u64 >= delta) {
                     new_c = c_u64 - delta;
                     ok = true;
                  }
               }
            }

            if (!ok)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *k = nir_imm_intN_t(&b, new_c, bits);
            nir_src_rewrite(&alu->src[c_idx].src, k);
            alu->src[c_idx].swizzle[0] = 0;
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
