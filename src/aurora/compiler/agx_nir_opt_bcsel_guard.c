/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold redundant bcsel instructions whose condition is already known at all
 * uses, either from an enclosing nir_if branch or because every intra-block
 * use flows exclusively into the corresponding arm of an outer bcsel on the
 * same (or implying) condition.
 *
 * Predicated / if-converted shaders frequently emit chains of selects such as
 *   s1 = bcsel(c, old_a, new_a)
 *   s2 = bcsel(c, old_b, alu(..., s1))
 * where s1 is only ever observed when c is false. Eliminating s1 (or
 * bypassing a surviving bcsel arm when the proven arm is zero-pressure)
 * removes dead select chains, enables subsequent constant folding and DCE,
 * and lowers register pressure and scratch spilling without duplicating live
 * ranges of surviving selects.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/* Bound the fact set and the work spent expanding boolean expression trees.
 * Stopping early only loses opportunities to fold.
 */
#define AGX_BCSEL_GUARD_MAX       64
#define AGX_BCSEL_GUARD_MAX_DEPTH 4

/* Each fact packs (cond->index << 1) | (uint32_t)val. */
struct agx_bcsel_guard_set {
   uint32_t facts[AGX_BCSEL_GUARD_MAX];
   uint8_t count;
   bool conflicting;
};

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
agx_bcsel_guard_lookup_cmp(const struct agx_bcsel_guard_set *set,
                           nir_def *const *ssa_defs,
                           unsigned ssa_defs_count,
                           const nir_alu_instr *qalu, bool *val)
{
   enum agx_cmp_domain qdom;
   uint8_t qtrue, qall;
   nir_scalar qlhs, qrhs;
   if (!agx_classify_cmp(qalu, &qdom, &qtrue, &qall, &qlhs, &qrhs))
      return false;

   uint8_t possible = qall;
   bool any_ordered_fact = false;
   bool proven_true = false, proven_false = false;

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

      const bool direct =
         nir_scalar_equal(flhs, qlhs) && nir_scalar_equal(frhs, qrhs);
      const bool swapped =
         !direct &&
         nir_scalar_equal(flhs, qrhs) && nir_scalar_equal(frhs, qlhs);
      if (!direct && !swapped)
         continue;

      const bool fval = (set->facts[i] & 1u) != 0;
      uint8_t fmask = fval ? ftrue : (fall & ~ftrue);
      if (swapped)
         fmask = agx_swap_cmp_mask(fmask);

      if (qdom == AGX_CMP_INT_EQ) {
         /* Keep signed and unsigned facts separate so SLT/ULT bits never mix. */
         if ((fmask & qtrue) == fmask)
            proven_true = true;
         else if ((fmask & qtrue) == 0)
            proven_false = true;
      } else {
         possible &= fmask;
         any_ordered_fact = true;
      }
   }

   if (qdom == AGX_CMP_INT_EQ) {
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
                             nir_def *const *ssa_defs,
                             unsigned ssa_defs_count,
                             const nir_def *cond, bool *val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
      return false;

   if (agx_bcsel_guard_lookup_raw(set, cond, val))
      return true;

   nir_instr *ci = nir_def_instr((nir_def *)cond);
   if (ci->type == nir_instr_type_load_const) {
      *val = nir_instr_as_load_const(ci)->value[0].b;
      return true;
   }

   if (ci->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (ssa_defs &&
       agx_bcsel_guard_lookup_cmp(set, ssa_defs, ssa_defs_count, alu, val))
      return true;

   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH)
      return false;

   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1)
         return agx_bcsel_guard_lookup_depth(
            set, ssa_defs, ssa_defs_count, alu->src[0].src.ssa, val, depth + 1);
      return false;
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                       alu->src[0].src.ssa, val, depth + 1)) {
         *val = !*val;
         return true;
      }
      return false;
   case nir_op_iand: {
      bool v0, v1;
      bool k0 = alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && !v0) {
         *val = false;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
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
                agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && v0) {
         *val = true;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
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
          agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                       alu->src[0].src.ssa, &v0, depth + 1) &&
          agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                       alu->src[1].src.ssa, &v1, depth + 1)) {
         *val = (alu->op == nir_op_ieq) ? (v0 == v1) : (v0 != v1);
         return true;
      }
      return false;
   }
   case nir_op_bcsel: {
      bool vc;
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                       alu->src[0].src.ssa, &vc, depth + 1)) {
         const nir_def *arm = alu->src[vc ? 1 : 2].src.ssa;
         if (arm->bit_size == 1 && arm->num_components == 1)
            return agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count,
                                                arm, val, depth + 1);
      }
      return false;
   }
   default:
      return false;
   }
}

static inline bool
agx_bcsel_guard_lookup(const struct agx_bcsel_guard_set *set,
                       nir_def *const *ssa_defs,
                       unsigned ssa_defs_count,
                       const nir_def *cond, bool *val)
{
   return agx_bcsel_guard_lookup_depth(set, ssa_defs, ssa_defs_count, cond, val,
                                       0);
}

static void
agx_bcsel_guard_add(struct agx_bcsel_guard_set *set, const nir_def *cond,
                    bool val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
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

   nir_instr *def_instr = nir_def_instr((nir_def *)cond);
   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH ||
       def_instr->type != nir_instr_type_alu)
      return;

   const nir_alu_instr *alu = nir_instr_as_alu(def_instr);
   switch (alu->op) {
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
      *dst = *src;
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
agx_bcsel_arms_equal(const nir_alu_instr *alu)
{
   if (alu->op != nir_op_bcsel)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                          alu->src[1].swizzle[c]);
      nir_scalar s2 = nir_scalar_resolved(alu->src[2].src.ssa,
                                          alu->src[2].swizzle[c]);
      if (!nir_scalar_equal(s1, s2))
         return false;
   }
   return true;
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

static void
agx_collect_cf_guards(nir_block *block, struct agx_bcsel_guard_set *out)
{
   *out = (struct agx_bcsel_guard_set){0};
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

bool
agx_nir_opt_bcsel_guard(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_index_ssa_defs(impl);
      if (impl->ssa_alloc >= (1u << 31)) {
         nir_no_progress(impl);
         continue;
      }

      struct agx_bcsel_guard_set *guards = NULL;
      unsigned capacity = 0;

      const unsigned ssa_defs_count = impl->ssa_alloc;
      nir_def **ssa_defs =
         ssa_defs_count ? calloc(ssa_defs_count, sizeof(*ssa_defs)) : NULL;
      if (ssa_defs) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.bit_size == 1 && alu->def.num_components == 1 &&
                   alu->def.index < ssa_defs_count)
                  ssa_defs[alu->def.index] = &alu->def;
            }
         }
      }

      nir_foreach_block(block, impl) {
         struct agx_bcsel_guard_set cf_guards;
         agx_collect_cf_guards(block, &cf_guards);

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
            candidate |= agx_has_scalar_guard(alu) || agx_bcsel_arms_equal(alu);
            if (!candidate && cf_guards.count > 0) {
               unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0; s < num_inputs; ++s) {
                  if (nir_def_is_alu(alu->src[s].src.ssa) &&
                      agx_has_scalar_guard(nir_def_as_alu(alu->src[s].src.ssa))) {
                     candidate = true;
                     break;
                  }
               }
            }
         }

         if (!candidate)
            continue;

         unsigned size = last - first + 1;
         if (size > capacity) {
            free(guards);
            guards = calloc(size, sizeof(*guards));
            if (!guards)
               break;
            capacity = size;
         }

         /* Walk backwards so the set for every local ALU use is initialized
          * before its sources. An escape retains only enclosing guards.
          */
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            struct agx_bcsel_guard_set g = {0};
            bool first_use = true;
            bool escaped = false;
            nir_foreach_use_including_if(use_src, &alu->def) {
               if (nir_src_is_if(use_src)) {
                  escaped = true;
                  break;
               }
               nir_instr *use_instr = nir_src_use_instr(use_src);
               if (use_instr->block != block ||
                   use_instr->type != nir_instr_type_alu) {
                  escaped = true;
                  break;
               }
               nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
               struct agx_bcsel_guard_set eg =
                  guards[use_alu->def.index - first];
               if (agx_has_scalar_guard(use_alu)) {
                  nir_alu_src *asrc = container_of(use_src, nir_alu_src, src);
                  unsigned src_idx = asrc - use_alu->src;
                  if (src_idx == 1 || src_idx == 2) {
                     agx_bcsel_guard_add(&eg, use_alu->src[0].src.ssa,
                                         src_idx == 1, 0);
                  }
               }
               if (first_use) {
                  g = eg;
                  first_use = false;
               } else {
                  agx_bcsel_guard_intersect(&g, &eg);
                  /* Every use starts with the enclosing facts and only
                   * adds to them. Once only those facts remain, another
                   * use (even an escape) cannot shrink the intersection.
                   */
                  if (!g.conflicting && g.count == cf_guards.count)
                     break;
               }
            }
            if (escaped || first_use)
               g = cf_guards;
            guards[alu->def.index - first] = g;
         }

         /* A forward walk eliminates proven selects before their users. */
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const struct agx_bcsel_guard_set *g =
               &guards[alu->def.index - first];

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               if (ssa_defs && alu->def.index < ssa_defs_count)
                  ssa_defs[alu->def.index] = NULL;
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            if (agx_has_scalar_guard(alu)) {
               bool val;
               if (agx_bcsel_guard_lookup(g, ssa_defs, ssa_defs_count,
                                          alu->src[0].src.ssa, &val)) {
                  /* The proof covers every use. Compose the arm's swizzle
                   * into ALU consumers. Insert any move for other uses before
                   * the select so this walk skips the new definition, which
                   * has no entry in the guard table.
                   */
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                    alu->src[val ? 1 : 2]);
                  if (ssa_defs && alu->def.index < ssa_defs_count)
                     ssa_defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  continue;
               }
            }

            unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < num_inputs; ++s) {
               nir_alu_src *src = &alu->src[s];
               if (!nir_def_is_alu(src->src.ssa))
                  continue;
               nir_alu_instr *sel = nir_def_as_alu(src->src.ssa);
               if (!agx_has_scalar_guard(sel))
                  continue;

               struct agx_bcsel_guard_set eg = *g;
               if (agx_has_scalar_guard(alu) && (s == 1 || s == 2))
                  agx_bcsel_guard_add(&eg, alu->src[0].src.ssa, s == 1, 0);

               bool val;
               if (!agx_bcsel_guard_lookup(&eg, ssa_defs, ssa_defs_count,
                                           sel->src[0].src.ssa, &val))
                  continue;

               /* Other uses keep this select live. Bypass only arms
                * that cannot extend a live range.
                */
               nir_alu_src *arm = &sel->src[val ? 1 : 2];
               if (!agx_def_is_zero_pressure(arm->src.ssa))
                  continue;

               unsigned comps = nir_ssa_alu_instr_src_components(alu, s);
               nir_src_rewrite(&src->src, arm->src.ssa);
               for (unsigned c = 0; c < comps; ++c)
                  src->swizzle[c] = arm->swizzle[src->swizzle[c]];
               impl_progress = true;
            }
         }
      }

      free(ssa_defs);
      free(guards);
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

/*
 * Infer a contiguous power-of-two low-bit mask `mask = (1u << k) - 1` (k >= 1)
 * and residue `rem = val & mask` proved constant for scalar 32-bit `def`.
 */
static bool
agx_def_known_mod(const nir_def *def, unsigned depth, uint32_t *mask_out,
                  uint32_t *rem_out)
{
   if (!def || def->bit_size != 32 || def->num_components != 1 || depth > 4)
      return false;

   const nir_instr *instr = nir_def_instr((nir_def *)def);
   if (instr->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      *mask_out = 0xffffu;
      *rem_out = lc->value[0].u32 & 0xffffu;
      return true;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].swizzle[0] != 0)
         return false;
      return agx_def_known_mod(alu->src[0].src.ssa, depth + 1, mask_out,
                               rem_out);
   case nir_op_ishl:
      if (nir_src_is_const(alu->src[1].src)) {
         uint32_t sh =
            nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) & 31u;
         if (sh >= 1) {
            *mask_out = (1u << MIN2(sh, 16u)) - 1u;
            *rem_out = 0;
            return true;
         }
      }
      return false;
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      /* (src0 * src1) +/- (src2 << src3) */
      if (!nir_src_is_const(alu->src[3].src))
         return false;
      uint32_t sh =
         nir_src_comp_as_uint(alu->src[3].src, alu->src[3].swizzle[0]) & 31u;
      if (sh < 1)
         return false;
      uint32_t m_shl = (1u << MIN2(sh, 16u)) - 1u;

      uint32_t m01 = 0, r01 = 0;
      bool c0 = nir_src_is_const(alu->src[0].src);
      bool c1 = nir_src_is_const(alu->src[1].src);
      uint32_t v0 = c0 ? nir_src_comp_as_uint(alu->src[0].src,
                                              alu->src[0].swizzle[0])
                       : 0;
      uint32_t v1 = c1 ? nir_src_comp_as_uint(alu->src[1].src,
                                              alu->src[1].swizzle[0])
                       : 0;
      if ((c0 && v0 == 0) || (c1 && v1 == 0)) {
         m01 = 0xffffu;
         r01 = 0;
      } else if (c0 && c1) {
         m01 = 0xffffu;
         r01 = (v0 * v1) & 0xffffu;
      } else if (c0 && v0 != 0) {
         unsigned tz = __builtin_ctz(v0);
         if (tz == 0)
            return false;
         m01 = (1u << MIN2(tz, 16u)) - 1u;
         r01 = 0;
      } else if (c1 && v1 != 0) {
         unsigned tz = __builtin_ctz(v1);
         if (tz == 0)
            return false;
         m01 = (1u << MIN2(tz, 16u)) - 1u;
         r01 = 0;
      } else {
         return false;
      }

      uint32_t m = m01 & m_shl;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = r01 & m;
      return true;
   }
   case nir_op_iand: {
      for (unsigned s = 0; s < 2; ++s) {
         if (!nir_src_is_const(alu->src[s].src))
            continue;
         uint32_t k = nir_src_comp_as_uint(alu->src[s].src, alu->src[s].swizzle[0]);
         if (k == 0) {
            *mask_out = 0xffffu;
            *rem_out = 0;
            return true;
         }
         unsigned tz = __builtin_ctz(k);
         if (tz >= 1) {
            *mask_out = (1u << MIN2(tz, 16u)) - 1u;
            *rem_out = 0;
            return true;
         }
      }
      return false;
   }
   case nir_op_ior: {
      for (unsigned s = 0; s < 2; ++s) {
         if (!nir_src_is_const(alu->src[s].src))
            continue;
         uint32_t k = nir_src_comp_as_uint(alu->src[s].src, alu->src[s].swizzle[0]);
         uint32_t m, r;
         if (alu->src[1 - s].swizzle[0] == 0 &&
             agx_def_known_mod(alu->src[1 - s].src.ssa, depth + 1, &m, &r)) {
            *mask_out = m;
            *rem_out = (r | k) & m;
            return true;
         }
      }
      return false;
   }
   case nir_op_imul: {
      for (unsigned s = 0; s < 2; ++s) {
         if (!nir_src_is_const(alu->src[s].src))
            continue;
         uint32_t k = nir_src_comp_as_uint(alu->src[s].src, alu->src[s].swizzle[0]);
         if (k == 0) {
            *mask_out = 0xffffu;
            *rem_out = 0;
            return true;
         }
         unsigned tz = __builtin_ctz(k);
         if (tz >= 1) {
            *mask_out = (1u << MIN2(tz, 16u)) - 1u;
            *rem_out = 0;
            return true;
         }
      }
      return false;
   }
   case nir_op_iadd:
   case nir_op_isub: {
      uint32_t m0, r0, m1, r1;
      bool ok0 = alu->src[0].swizzle[0] == 0 &&
                 agx_def_known_mod(alu->src[0].src.ssa, depth + 1, &m0, &r0);
      bool ok1 = alu->src[1].swizzle[0] == 0 &&
                 agx_def_known_mod(alu->src[1].src.ssa, depth + 1, &m1, &r1);
      if (!ok0 || !ok1)
         return false;
      uint32_t m = m0 & m1;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (alu->op == nir_op_iadd ? (r0 + r1) : (r0 - r1)) & m;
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

            if (alu->src[0].src.ssa->bit_size != 32 ||
                alu->src[1].src.ssa->bit_size != 32)
               continue;

            bool c0 = nir_src_is_const(alu->src[0].src);
            bool c1 = nir_src_is_const(alu->src[1].src);
            if (c0 == c1)
               continue;

            unsigned c_idx = c1 ? 1 : 0;
            unsigned x_idx = 1 - c_idx;
            if (alu->src[x_idx].swizzle[0] != 0)
               continue;

            uint32_t mask = 0, rem = 0;
            if (!agx_def_known_mod(alu->src[x_idx].src.ssa, 0, &mask, &rem))
               continue;

            uint32_t c_u32 =
               nir_src_comp_as_uint(alu->src[c_idx].src,
                                    alu->src[c_idx].swizzle[0]);
            if ((c_u32 & mask) == rem)
               continue;

            if (is_eq) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def *k = nir_imm_bool(&b, alu->op == nir_op_ine);
               nir_def_rewrite_uses(&alu->def, k);
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            uint32_t new_c = 0;
            bool ok = false;
            if (c_idx == 1) {
               /* x < C  or  x >= C: round C up to smallest v >= C with (v & mask) == rem */
               uint32_t delta = (rem - c_u32) & mask;
               if (is_signed) {
                  int64_t next = (int64_t)(int32_t)c_u32 + (int64_t)delta;
                  if (next <= INT32_MAX) {
                     new_c = (uint32_t)(int32_t)next;
                     ok = true;
                  }
               } else {
                  uint64_t next = (uint64_t)c_u32 + (uint64_t)delta;
                  if (next <= UINT32_MAX) {
                     new_c = (uint32_t)next;
                     ok = true;
                  }
               }
            } else {
               /* C < x  or  C >= x: round C down to largest v <= C with (v & mask) == rem */
               uint32_t delta = (c_u32 - rem) & mask;
               if (is_signed) {
                  int64_t prev = (int64_t)(int32_t)c_u32 - (int64_t)delta;
                  if (prev >= INT32_MIN) {
                     new_c = (uint32_t)(int32_t)prev;
                     ok = true;
                  }
               } else {
                  if (c_u32 >= delta) {
                     new_c = c_u32 - delta;
                     ok = true;
                  }
               }
            }

            if (!ok)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *k = nir_imm_int(&b, (int32_t)new_c);
            nir_src_rewrite(&alu->src[c_idx].src, k);
            alu->src[c_idx].swizzle[0] = 0;
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
