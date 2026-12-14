/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A 32-bit offset as a sum of up to four scaled terms plus a constant, for
 * grouping memory accesses that differ by constants. */

#pragma once

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_range_analysis.h"

#define MAX_TERMS 8

struct lin {
   unsigned n;
   nir_scalar term[MAX_TERMS];
   uint32_t scale[MAX_TERMS];
   uint32_t constant;
   bool valid;
};


/* The base address of a buffer binding: the 64-bit address packed from the
 * first two components of a buffer binding descriptor load
 * (ACCESS_BUFFER_BINDING_AGX, attached by hk_nir_lower_descriptors for storage
 * and uniform buffer descriptors: address low, high, size, ...). Such a
 * binding spans at most maxStorageBufferRange bytes (INT32_MAX on AGX3C/M5,
 * UINT32_MAX on AGX3B), so an in-bounds array index cannot wrap the binding
 * size, and a 32-bit offset into it that wraps 2^32 is past its end whenever
 * the wrapped step exceeds that bound. A physical storage buffer pointer --
 * even one packed from a loaded uvec4 -- lacks that marker and has no such
 * bound: there an offset that wraps may reach another allocation. */
static inline bool
agx_lin_binding_base(nir_def *base)
{
   nir_scalar s = nir_scalar_resolved(base, 0);
   if (base->bit_size != 64 || base->num_components != 1 ||
       !nir_scalar_is_alu(s))
      return false;
   nir_scalar lo, hi;
   if (nir_scalar_alu_op(s) == nir_op_pack_64_2x32_split) {
      lo = nir_scalar_chase_alu_src(s, 0);
      hi = nir_scalar_chase_alu_src(s, 1);
   } else if (nir_scalar_alu_op(s) == nir_op_pack_64_2x32) {
      nir_alu_instr *pack = nir_def_as_alu(s.def);
      lo = nir_scalar_chase_movs(nir_get_scalar(pack->src[0].src.ssa, pack->src[0].swizzle[0]));
      hi = nir_scalar_chase_movs(nir_get_scalar(pack->src[0].src.ssa, pack->src[0].swizzle[1]));
   } else {
      return false;
   }
   if (lo.def != hi.def || lo.comp != 0 || hi.comp != 1 ||
       lo.def->bit_size != 32 || lo.def->num_components < 3)
      return false;

   nir_intrinsic_instr *desc = nir_def_as_intrinsic_or_null(lo.def);
   if (!desc)
      return false;
   if (desc->intrinsic != nir_intrinsic_load_global_constant &&
       desc->intrinsic != nir_intrinsic_load_global)
      return false;
   return (nir_intrinsic_access(desc) & ACCESS_BUFFER_BINDING_AGX) != 0;
}

/* A 64-bit BDA root pointer (preamble, push constant, root descriptor table
 * load, or packed 2x32 uniform address). Unlike agx_lin_binding_base(), a BDA
 * pointer carries no binding-size upper bound, so callers MUST separately
 * prove zero 32-bit offset wraparound before merging or folding offsets. */
static inline bool
agx_lin_bda_base(nir_def *base)
{
   nir_scalar s = nir_scalar_resolved(base, 0);
   if (base->bit_size != 64 || base->num_components != 1 ||
       nir_scalar_is_const(s))
      return false;

   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   if (intr) {
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_input:
         return true;
      default:
         return false;
      }
   }

   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_pack_64_2x32 || op == nir_op_pack_64_2x32_split)
         return true;
   }
   return false;
}

/* Largest power-of-two alignment 2^k (up to 2^31) guaranteed for 32-bit
 * scalar s in Z / 2^32 Z, or 1 if unaligned. */
static inline uint32_t
agx_lin_scalar_pow2_align(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return 1;
   if (nir_scalar_is_const(s)) {
      uint32_t c = (uint32_t)nir_scalar_as_uint(s);
      return c == 0 ? (1u << 31) : (c & (~c + 1u));
   }
   if (!depth || !nir_scalar_is_alu(s))
      return 1;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_amul:
   case nir_op_imul: {
      uint32_t a0 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      uint64_t prod = (uint64_t)a0 * (uint64_t)a1;
      return prod >= (1ull << 31) ? (1u << 31) : (uint32_t)prod;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 1;
      unsigned k = nir_scalar_as_uint(sh) & 31;
      uint32_t a0 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t shifted = (uint64_t)a0 << k;
      return shifted >= (1ull << 31) ? (1u << 31) : (uint32_t)shifted;
   }
   case nir_op_iand: {
      uint32_t a0 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MAX2(a0, a1);
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior: {
      uint32_t a0 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 =
         agx_lin_scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MIN2(a0, a1);
   }
   default:
      return 1;
   }
}

/* Decompose additive 32-bit expression s (mod 2^32) into multiples of power-of-
 * two align plus an unsigned remainder bounded above by *rem_ub.
 * Since every multiple of align in Z / 2^32 Z is <= 2^32 - align, if the
 * accumulated remainder bound satisfies *rem_ub + span < align, then
 * (uint64_t)(uint32_t)(s) + span <= UINT32_MAX holds unconditionally for all
 * runtime inputs (zero carry across bit log2(align), hence zero 32-bit wrap). */
static inline bool
agx_lin_split_aligned_and_rem_ub(nir_shader *shader, struct hash_table *ranges,
                                 nir_scalar s, uint32_t align, unsigned depth,
                                 uint64_t *rem_ub)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s)) {
      uint32_t c = (uint32_t)nir_scalar_as_uint(s);
      *rem_ub += c & (align - 1);
      return true;
   }

   if (agx_lin_scalar_pow2_align(s, 8) >= align)
      return true;

   if (depth > 0 && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         return agx_lin_split_aligned_and_rem_ub(
                   shader, ranges, nir_scalar_chase_alu_src(s, 0), align,
                   depth - 1, rem_ub) &&
                agx_lin_split_aligned_and_rem_ub(
                   shader, ranges, nir_scalar_chase_alu_src(s, 1), align,
                   depth - 1, rem_ub);
      }
      if (op == nir_op_ior) {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (agx_lin_scalar_pow2_align(s0, 8) >= align) {
            uint32_t ub1 = nir_unsigned_upper_bound(shader, ranges, s1);
            if (ub1 < align) {
               *rem_ub += ub1;
               return true;
            }
         }
         if (agx_lin_scalar_pow2_align(s1, 8) >= align) {
            uint32_t ub0 = nir_unsigned_upper_bound(shader, ranges, s0);
            if (ub0 < align) {
               *rem_ub += ub0;
               return true;
            }
         }
      }
      if (op == nir_op_amul || op == nir_op_imul) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar sc = nir_scalar_chase_alu_src(s, i);
            nir_scalar idx = nir_scalar_chase_alu_src(s, 1 - i);
            if (!nir_scalar_is_const(sc))
               continue;
            uint64_t stride = nir_scalar_as_uint(sc);
            if (stride == 0)
               return true;
            uint32_t idx_ub = nir_unsigned_upper_bound(shader, ranges, idx);
            uint64_t prod = (uint64_t)idx_ub * stride;
            if (prod < align) {
               *rem_ub += prod;
               return true;
            }
            uint32_t s_align = (uint32_t)(stride & (~stride + 1ull));
            if (depth > 1 && s_align >= 2 && align >= s_align &&
                (align % s_align) == 0 && nir_scalar_is_alu(idx) &&
                nir_scalar_alu_op(idx) == nir_op_iadd) {
               uint32_t sub_align = align / s_align;
               if (sub_align == 1)
                  return true;
               uint64_t sub_rem = 0;
               if (agx_lin_split_aligned_and_rem_ub(shader, ranges, idx,
                                                    sub_align, depth - 1,
                                                    &sub_rem) &&
                   sub_rem <= UINT32_MAX / stride) {
                  uint64_t scaled = sub_rem * stride;
                  if (scaled < align) {
                     *rem_ub += scaled;
                     return true;
                  }
               }
            }
            return false;
         }
      }
   }

   uint32_t ub = nir_unsigned_upper_bound(shader, ranges, s);
   if (ub < align) {
      *rem_ub += ub;
      return true;
   }
   return false;
}

static inline uint64_t
agx_lin_scalar_u64_ub(nir_shader *shader, struct hash_table *ranges,
                      nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);
   uint64_t ub = nir_unsigned_upper_bound(shader, ranges, s);
   if (ub < UINT32_MAX || !depth || !nir_scalar_is_alu(s))
      return ub;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_amul || op == nir_op_imul) {
      uint64_t a = agx_lin_scalar_u64_ub(
         shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b = agx_lin_scalar_u64_ub(
         shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if (a == 0 || b == 0)
         return 0;
      if (a <= UINT32_MAX / b)
         return a * b;
   } else if (op == nir_op_iadd) {
      uint64_t a = agx_lin_scalar_u64_ub(
         shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b = agx_lin_scalar_u64_ub(
         shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if (a <= UINT32_MAX - b)
         return a + b;
   }
   return UINT32_MAX;
}

/* Prove unconditionally that (uint64_t)(uint32_t)(off_min) + span <= UINT32_MAX
 * for every possible runtime value of off_min (even on speculative lanes,
 * full 4 GiB bindings, and raw 64-bit BDA pointers). */
static inline bool
agx_lin_u32_offset_cannot_wrap(nir_shader *shader, struct hash_table *ranges,
                               nir_scalar off_min, uint64_t span)
{
   uint64_t ub = agx_lin_scalar_u64_ub(shader, ranges, off_min, 8);
   if (span <= UINT32_MAX && ub <= UINT32_MAX - span)
      return true;

   for (uint32_t align = 4; align <= 65536; align <<= 1) {
      if (span >= align)
         continue;
      uint64_t rem_ub = 0;
      if (agx_lin_split_aligned_and_rem_ub(shader, ranges, off_min, align, 8,
                                           &rem_ub) &&
          rem_ub + span < align)
         return true;
   }
   return false;
}

static inline bool
agx_lin_is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

static inline void
lin_add_term(struct lin *l, nir_scalar s, uint32_t scale)
{
   for (unsigned i = 0; i < l->n; ++i) {
      if (l->term[i].def == s.def && l->term[i].comp == s.comp) {
         l->scale[i] += scale;
         return;
      }
   }
   if (l->n == MAX_TERMS) {
      l->valid = false;
      return;
   }
   l->term[l->n] = s;
   l->scale[l->n++] = scale;
}

static inline void
lin_parse(struct lin *l, nir_scalar s, uint32_t mult, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (!l->valid)
      return;
   if (nir_scalar_is_const(s)) {
      l->constant += mult * (uint32_t)nir_scalar_as_uint(s);
      return;
   }
   if (depth) {
      /* Constant scales: a * #c, a << #c. */
      if (agx_lin_is_op(s, nir_op_amul) || agx_lin_is_op(s, nir_op_imul) ||
          agx_lin_is_op(s, nir_op_ishl)) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         const bool shl = agx_lin_is_op(s, nir_op_ishl);
         if (!shl && nir_scalar_is_const(a)) {
            nir_scalar t = a;
            a = b;
            b = t;
         }
         if (nir_scalar_is_const(b) && !nir_scalar_is_const(a)) {
            uint32_t k = nir_scalar_as_uint(b);
            if (shl)
               k = 1u << (k & 31);
            lin_parse(l, a, mult * k, depth - 1);
            return;
         }
      }
      if (agx_lin_is_op(s, nir_op_iadd)) {
         lin_parse(l, nir_scalar_chase_alu_src(s, 0), mult, depth - 1);
         lin_parse(l, nir_scalar_chase_alu_src(s, 1), mult, depth - 1);
         return;
      }
      if (agx_lin_is_op(s, nir_op_isub)) {
         lin_parse(l, nir_scalar_chase_alu_src(s, 0), mult, depth - 1);
         lin_parse(l, nir_scalar_chase_alu_src(s, 1), -mult, depth - 1);
         return;
      }
      if (agx_lin_is_op(s, nir_op_ineg)) {
         lin_parse(l, nir_scalar_chase_alu_src(s, 0), -mult, depth - 1);
         return;
      }
   }
   lin_add_term(l, s, mult);
}

static inline void
lin_normalize(struct lin *l)
{
   /* Drop cancelled terms and sort for comparison. */
   unsigned n = 0;
   for (unsigned i = 0; i < l->n; ++i) {
      if (l->scale[i]) {
         l->term[n] = l->term[i];
         l->scale[n++] = l->scale[i];
      }
   }
   l->n = n;
   for (unsigned i = 1; i < n; ++i) {
      for (unsigned j = i; j > 0; --j) {
         nir_scalar *a = &l->term[j - 1], *b = &l->term[j];
         if (a->def->index < b->def->index ||
             (a->def->index == b->def->index && a->comp <= b->comp))
            break;
         nir_scalar t = *a;
         *a = *b;
         *b = t;
         uint32_t u = l->scale[j - 1];
         l->scale[j - 1] = l->scale[j];
         l->scale[j] = u;
      }
   }
}

static inline bool
lin_same_terms(const struct lin *a, const struct lin *b)
{
   if (a->n != b->n)
      return false;
   for (unsigned i = 0; i < a->n; ++i) {
      if (a->term[i].def != b->term[i].def || a->term[i].comp != b->term[i].comp ||
          a->scale[i] != b->scale[i])
         return false;
   }
   return true;
}


static inline int
lin_cmp_terms(const struct lin *a, const struct lin *b)
{
   if (a->n != b->n)
      return a->n < b->n ? -1 : 1;
   for (unsigned i = 0; i < a->n; ++i) {
      if (a->term[i].def->index != b->term[i].def->index)
         return a->term[i].def->index < b->term[i].def->index ? -1 : 1;
      if (a->term[i].comp != b->term[i].comp)
         return a->term[i].comp < b->term[i].comp ? -1 : 1;
      if (a->scale[i] != b->scale[i])
         return a->scale[i] < b->scale[i] ? -1 : 1;
   }
   return 0;
}
