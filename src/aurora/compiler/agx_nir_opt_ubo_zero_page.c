/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Monotonic zero-page UBO validity implication and multi-granule cluster
 * collapse.
 *
 * Bounded aligned UBO loads lower out-of-bounds checks to zero-page pointer
 * muxes:
 *
 *    valid = ult(idx, usub_sat(limit, c))      (or ult(G, limit))
 *    ptr   = bcsel(valid, base, AGX_ZERO_PAGE_ADDRESS)
 *         or pack_64_2x32_split(bcsel(valid, base.x, 0),
 *                               bcsel(valid, base.y, 1))
 *
 * Because AGX_ZERO_PAGE_ADDRESS is backed by 64 KiB of guaranteed zeros, two
 * general optimizations apply without weakening Vulkan robustBufferAccess2
 * semantics:
 *
 * 1. Monotonic zero-page validity implication (agx_nir_opt_ubo_zero_page_implication):
 *    When a zero-page-guarded load with predicate `V` feeds a branch condition
 *    `cond` that deterministically evaluates to `!taken` whenever `V` selects
 *    the zero page (causing the load to return all-bits-zero), `V` must be in
 *    its in-bounds state throughout the taken arm. Any dominated check for the
 *    exact same predicate, or any monotonic weaker check
 *    `ult(idx, usub_sat(limit, c_lo))` / `ult(iadd(idx, c_lo), limit)` with
 *    `c_lo <= c_hi` or constant `ult(G_lo, limit)` with `G_lo <= G_hi`, folds
 *    to true (stripping ACCESS_CAN_SPECULATE on affected loads when
 *    `!soft_fault`).
 *
 * 2. Contiguous multi-granule cluster collapse (agx_nir_opt_ubo_zero_page_clusters):
 *    When a basic block contains multiple zero-page pointer muxes sharing the
 *    same `(base, limit, base_idx)` with `>= 2` distinct dynamic offsets `c_i`
 *    (supporting `base_idx`, `iadd(base_idx, c_i)`, `imadshl_agx(a, b, c_i, s)`,
 *    and `usub_sat(limit, c_i)`), or `>= 3` distinct constant granules
 *    `ult(G_i, limit)`, guard only the tight load cluster with one check:
 *
 *       all_ok = ult(base_idx, usub_sat(limit, c_max))   (dynamic)
 *       all_ok = ult(G_max, limit)                       (constant)
 *
 *    If `all_ok` is true, `usub_sat(limit, c_max) > 0` implies `limit > c_max`
 *    and `base_idx + c_max < limit <= UINT32_MAX`, proving every
 *    `(uint32_t)(base_idx + c_i) < limit` with zero 32-bit wraparound; the fast
 *    arm issues direct loads from `base` (with ACCESS_CAN_SPECULATE cleared).
 *    Otherwise (including `base_idx = 0xffffffff`, `limit = 0`, `limit <= c_max`,
 *    and partial-OOB accesses), the cold slow arm executes the exact original
 *    per-granule muxes and loads.
 */

#include <math.h>
#include <string.h>

#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_compiler.h"
#include "agx_nir.h"

#define ZP_PREAMBLE_SLOTS       512u
#define ZP_MAX_FACTS            64u
#define ZP_MAX_CANDIDATES       16u
#define ZP_EVAL_MAX_DEPTH       12u
#define ZP_DYN_MIN_MUXES        2u
#define ZP_CONST_MIN_MUXES      3u
#define ZP_DYN_MAX_LOADS        16u
#define ZP_CONST_MAX_LOADS      12u
#define ZP_DYN_MAX_CLUSTER_INS  64u
#define ZP_CONST_MAX_CLUSTER_INS 48u

struct zp_preamble_map {
   bool has_preamble;
   nir_def *def[ZP_PREAMBLE_SLOTS];
   uint8_t comp[ZP_PREAMBLE_SLOTS];
   bool occupied[ZP_PREAMBLE_SLOTS];
   bool ambiguous[ZP_PREAMBLE_SLOTS];
   uint16_t span_start[ZP_PREAMBLE_SLOTS];
   uint16_t span_end[ZP_PREAMBLE_SLOTS];
};

struct zp_mux_info {
   nir_scalar valid;
   bool valid_want_true;
   bool is_split;
   nir_def *base64;
   nir_scalar base_lo;
   nir_scalar base_hi;
   nir_alu_instr *ptr_alu;
   nir_alu_instr *lo_alu;
   nir_alu_instr *hi_alu;
};

static void
zp_preamble_mark_ambiguous(struct zp_preamble_map *map, unsigned start,
                           unsigned end)
{
   unsigned lo = start;
   unsigned hi = MIN2(end, ZP_PREAMBLE_SLOTS);
   for (unsigned i = lo; i < hi; ++i) {
      if (map->occupied[i]) {
         lo = MIN2(lo, (unsigned)map->span_start[i]);
         hi = MAX2(hi, (unsigned)map->span_end[i]);
      }
   }
   hi = MIN2(hi, ZP_PREAMBLE_SLOTS);
   for (unsigned i = lo; i < hi; ++i) {
      map->ambiguous[i] = true;
      map->def[i] = NULL;
      map->comp[i] = 0;
   }
}

static void
zp_preamble_map_init(struct zp_preamble_map *map, nir_function_impl *impl)
{
   memset(map, 0, sizeof(*map));
   if (!impl || !impl->preamble || !impl->preamble->impl)
      return;

   map->has_preamble = true;
   nir_foreach_block(block, impl->preamble->impl) {
      const bool top_level = block->cf_node.parent->type == nir_cf_node_function;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;

         const unsigned base = nir_intrinsic_base(intr);
         if (base >= ZP_PREAMBLE_SLOTS)
            continue;
         nir_def *val = intr->src[0].ssa;
         const unsigned stride = MAX2(1u, DIV_ROUND_UP(val->bit_size, 16u));
         const unsigned halves = stride * val->num_components;
         const unsigned end = MIN2(base + halves, ZP_PREAMBLE_SLOTS);
         const bool supported =
            (val->bit_size == 32) ||
            ((val->bit_size == 1 || val->bit_size == 16 ||
              val->bit_size == 64) &&
             val->num_components == 1);

         if (!top_level || !supported) {
            zp_preamble_mark_ambiguous(map, base, end);
            continue;
         }

         bool overlap = false;
         for (unsigned i = base; i < end; ++i) {
            if (map->ambiguous[i] || map->occupied[i])
               overlap = true;
         }
         if (overlap) {
            zp_preamble_mark_ambiguous(map, base, end);
            continue;
         }

         for (unsigned c = 0; c < val->num_components; ++c) {
            const unsigned slot = base + c * stride;
            if (slot + stride <= ZP_PREAMBLE_SLOTS) {
               map->def[slot] = val;
               map->comp[slot] = (uint8_t)c;
               for (unsigned h = slot; h < slot + stride; ++h) {
                  map->occupied[h] = true;
                  map->span_start[h] = (uint16_t)slot;
                  map->span_end[h] = (uint16_t)(slot + stride);
               }
            } else if (slot < ZP_PREAMBLE_SLOTS) {
               zp_preamble_mark_ambiguous(map, slot, ZP_PREAMBLE_SLOTS);
            }
         }
      }
   }
}

static nir_scalar
zp_chase_scalar(const struct zp_preamble_map *map, nir_scalar s)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!map || !map->has_preamble || !nir_scalar_is_intrinsic(s))
      return s;

   nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
   if (intr->intrinsic != nir_intrinsic_load_preamble ||
       nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
      return s;

   const unsigned stride = MAX2(1u, DIV_ROUND_UP(s.def->bit_size, 16u));
   const unsigned slot = nir_intrinsic_base(intr) + s.comp * stride;
   if (slot >= ZP_PREAMBLE_SLOTS || map->ambiguous[slot] || !map->def[slot])
      return s;

   if (map->def[slot]->bit_size != s.def->bit_size)
      return s;

   return nir_scalar_resolved(map->def[slot], map->comp[slot]);
}

static bool
zp_scalars_equal_depth(const struct zp_preamble_map *map, nir_scalar a,
                       nir_scalar b, unsigned depth)
{
   a = zp_chase_scalar(map, a);
   b = zp_chase_scalar(map, b);

   if (a.def == b.def && a.comp == b.comp)
      return true;
   if (a.def->bit_size != b.def->bit_size)
      return false;
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   if (nir_scalar_is_intrinsic(a) && nir_scalar_is_intrinsic(b)) {
      nir_intrinsic_instr *ia = nir_def_as_intrinsic(a.def);
      nir_intrinsic_instr *ib = nir_def_as_intrinsic(b.def);
      if (ia->intrinsic == nir_intrinsic_load_preamble &&
          ib->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_preamble_class(ia) ==
             nir_intrinsic_preamble_class(ib)) {
         const unsigned stride = MAX2(1u, DIV_ROUND_UP(a.def->bit_size, 16u));
         return nir_intrinsic_base(ia) + a.comp * stride ==
                nir_intrinsic_base(ib) + b.comp * stride;
      }
      if (depth > 0 && ia->intrinsic == nir_intrinsic_load_constant_agx &&
          ib->intrinsic == nir_intrinsic_load_constant_agx &&
          a.comp == b.comp &&
          nir_intrinsic_base(ia) == nir_intrinsic_base(ib) &&
          nir_intrinsic_format(ia) == nir_intrinsic_format(ib) &&
          nir_intrinsic_sign_extend(ia) == nir_intrinsic_sign_extend(ib)) {
         return zp_scalars_equal_depth(map, nir_get_scalar(ia->src[0].ssa, 0),
                                       nir_get_scalar(ib->src[0].ssa, 0),
                                       depth - 1) &&
                zp_scalars_equal_depth(map, nir_get_scalar(ia->src[1].ssa, 0),
                                       nir_get_scalar(ib->src[1].ssa, 0),
                                       depth - 1);
      }
   }
   return false;
}

static bool
zp_scalars_equal(const struct zp_preamble_map *map, nir_scalar a, nir_scalar b)
{
   return zp_scalars_equal_depth(map, a, b, 4);
}

/* Unwrap nested `usub_sat(limit, const_k)` chains. Returns false if the
 * accumulated subtraction saturates at or past UINT32_MAX. */
static bool
zp_unwrap_usub_sat(const struct zp_preamble_map *map, nir_scalar bound,
                   nir_scalar *limit_out, uint32_t *sub_out)
{
   nir_scalar cur = zp_chase_scalar(map, bound);
   if (cur.def->bit_size != 32)
      return false;

   uint64_t total_sub = 0;
   for (unsigned depth = 0; depth < 8; ++depth) {
      if (!nir_scalar_is_alu(cur) ||
          nir_scalar_alu_op(cur) != nir_op_usub_sat)
         break;

      nir_scalar rhs = zp_chase_scalar(map, nir_scalar_chase_alu_src(cur, 1));
      if (!nir_scalar_is_const(rhs))
         break;

      total_sub += nir_scalar_as_uint(rhs);
      if (total_sub >= UINT32_MAX)
         return false;

      cur = zp_chase_scalar(map, nir_scalar_chase_alu_src(cur, 0));
   }

   *limit_out = cur;
   *sub_out = (uint32_t)total_sub;
   return true;
}

/* Conservative bitmask of bits that may be 1 in a 32-bit scalar. */
static uint32_t
zp_scalar_nonzero_mask(const struct zp_preamble_map *map, nir_scalar s,
                       unsigned depth)
{
   s = zp_chase_scalar(map, s);
   if (s.def->bit_size != 32)
      return 0xffffffffu;
   if (nir_scalar_is_const(s))
      return (uint32_t)nir_scalar_as_uint(s);
   if (depth == 0 || !nir_scalar_is_alu(s))
      return 0xffffffffu;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_iand:
      return zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0),
                                    depth - 1) &
             zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 1),
                                    depth - 1);
   case nir_op_ior:
   case nir_op_ixor:
      return zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0),
                                    depth - 1) |
             zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 1),
                                    depth - 1);
   case nir_op_ishl: {
      nir_scalar sh = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh))
         return 0xffffffffu;
      const uint32_t shift = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      return zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0),
                                    depth - 1) << shift;
   }
   case nir_op_ushr: {
      nir_scalar sh = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh))
         return 0xffffffffu;
      const uint32_t shift = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      return zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0),
                                    depth - 1) >> shift;
   }
   case nir_op_ubfe: {
      nir_scalar off_s = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 1));
      nir_scalar bits_s = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 2));
      if (!nir_scalar_is_const(off_s) || !nir_scalar_is_const(bits_s))
         return 0xffffffffu;
      const uint32_t off = (uint32_t)nir_scalar_as_uint(off_s) & 31u;
      const uint32_t bits = (uint32_t)nir_scalar_as_uint(bits_s) & 31u;
      if (bits == 0)
         return 0u;
      const uint32_t val_mask =
         zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0), depth - 1);
      if (off + bits < 32u)
         return (val_mask >> off) & ((1u << bits) - 1u);
      return val_mask >> off;
   }
   case nir_op_ubitfield_extract: {
      nir_scalar off_s = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 1));
      nir_scalar bits_s = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 2));
      if (!nir_scalar_is_const(off_s) || !nir_scalar_is_const(bits_s))
         return 0xffffffffu;
      const int64_t off = nir_scalar_as_int(off_s);
      const int64_t bits = nir_scalar_as_int(bits_s);
      if (bits == 0)
         return 0u;
      if (off < 0 || bits < 0 || off + bits > 32)
         return 0xffffffffu;
      const uint32_t val_mask =
         zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0), depth - 1);
      const uint32_t width_mask =
         bits == 32 ? 0xffffffffu : ((1u << (uint32_t)bits) - 1u);
      return (val_mask >> (uint32_t)off) & width_mask;
   }
   case nir_op_imadshl_agx: {
      nir_scalar a = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 1));
      nir_scalar c = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 2));
      nir_scalar sh = zp_chase_scalar(map, nir_scalar_chase_alu_src(s, 3));
      if (!nir_scalar_is_const(sh))
         return 0xffffffffu;
      const uint32_t shift = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      const uint32_t c_mask = zp_scalar_nonzero_mask(map, c, depth - 1);
      if ((nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
          (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0))
         return c_mask << shift;

      const uint32_t a_mask = zp_scalar_nonzero_mask(map, a, depth - 1);
      const uint32_t b_mask = zp_scalar_nonzero_mask(map, b, depth - 1);
      const unsigned tz_ab =
         (a_mask == 0 || b_mask == 0)
            ? 32u
            : MIN2(32u, (unsigned)__builtin_ctz(a_mask) +
                           (unsigned)__builtin_ctz(b_mask));
      const unsigned tz_c =
         c_mask == 0 ? 32u : MIN2(32u, (unsigned)__builtin_ctz(c_mask) + shift);
      const unsigned tz = MIN2(tz_ab, tz_c);
      return tz >= 32u ? 0u : ~((1u << tz) - 1u);
   }
   case nir_op_imul:
   case nir_op_amul: {
      const uint32_t a_mask =
         zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 0), depth - 1);
      const uint32_t b_mask =
         zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if (a_mask == 0 || b_mask == 0)
         return 0u;
      const unsigned tz =
         MIN2(32u, (unsigned)__builtin_ctz(a_mask) +
                      (unsigned)__builtin_ctz(b_mask));
      return tz >= 32u ? 0u : ~((1u << tz) - 1u);
   }
   case nir_op_bcsel:
      return zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 1),
                                    depth - 1) |
             zp_scalar_nonzero_mask(map, nir_scalar_chase_alu_src(s, 2),
                                    depth - 1);
   default:
      return 0xffffffffu;
   }
}

/* Match either:
 *  - 64-bit `bcsel(valid, base64, AGX_ZERO_PAGE_ADDRESS)` (either polarity)
 *  - lowered `pack_64_2x32_split(bcsel(valid, base_lo, 0), bcsel(valid, base_hi, 1))`
 */
static bool
zp_match_mux(const struct zp_preamble_map *map, nir_scalar ptr,
             struct zp_mux_info *out)
{
   ptr = zp_chase_scalar(map, ptr);
   if (ptr.def->bit_size != 64 || !nir_scalar_is_alu(ptr))
      return false;

   nir_alu_instr *ptr_alu = nir_def_as_alu(ptr.def);
   memset(out, 0, sizeof(*out));
   out->ptr_alu = ptr_alu;

   if (ptr_alu->op == nir_op_bcsel) {
      nir_scalar cond = zp_chase_scalar(map, nir_scalar_chase_alu_src(ptr, 0));
      nir_scalar s1 = zp_chase_scalar(map, nir_scalar_chase_alu_src(ptr, 1));
      nir_scalar s2 = zp_chase_scalar(map, nir_scalar_chase_alu_src(ptr, 2));
      if (cond.def->bit_size != 1)
         return false;

      if (nir_scalar_is_const(s2) &&
          nir_scalar_as_uint(s2) == AGX_ZERO_PAGE_ADDRESS) {
         if (s1.def->num_components != 1)
            return false;
         out->valid = cond;
         out->valid_want_true = true;
         out->is_split = false;
         out->base64 = s1.def;
         return true;
      }
      if (nir_scalar_is_const(s1) &&
          nir_scalar_as_uint(s1) == AGX_ZERO_PAGE_ADDRESS) {
         if (s2.def->num_components != 1)
            return false;
         out->valid = cond;
         out->valid_want_true = false;
         out->is_split = false;
         out->base64 = s2.def;
         return true;
      }
      return false;
   }

   if (ptr_alu->op == nir_op_pack_64_2x32_split) {
      nir_scalar lo = zp_chase_scalar(map, nir_scalar_chase_alu_src(ptr, 0));
      nir_scalar hi = zp_chase_scalar(map, nir_scalar_chase_alu_src(ptr, 1));
      if (!nir_scalar_is_alu(lo) || nir_scalar_alu_op(lo) != nir_op_bcsel ||
          !nir_scalar_is_alu(hi) || nir_scalar_alu_op(hi) != nir_op_bcsel)
         return false;

      nir_scalar lc = zp_chase_scalar(map, nir_scalar_chase_alu_src(lo, 0));
      nir_scalar hc = zp_chase_scalar(map, nir_scalar_chase_alu_src(hi, 0));
      if (lc.def->bit_size != 1 || !zp_scalars_equal(map, lc, hc))
         return false;

      const uint32_t zero_lo = (uint32_t)AGX_ZERO_PAGE_ADDRESS;
      const uint32_t zero_hi = (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32);

      nir_scalar l1 = zp_chase_scalar(map, nir_scalar_chase_alu_src(lo, 1));
      nir_scalar l2 = zp_chase_scalar(map, nir_scalar_chase_alu_src(lo, 2));
      nir_scalar h1 = zp_chase_scalar(map, nir_scalar_chase_alu_src(hi, 1));
      nir_scalar h2 = zp_chase_scalar(map, nir_scalar_chase_alu_src(hi, 2));

      out->is_split = true;
      out->valid = lc;
      out->lo_alu = nir_def_as_alu(lo.def);
      out->hi_alu = nir_def_as_alu(hi.def);

      if (nir_scalar_is_const(l2) && nir_scalar_as_uint(l2) == zero_lo &&
          nir_scalar_is_const(h2) && nir_scalar_as_uint(h2) == zero_hi) {
         out->valid_want_true = true;
         out->base_lo = l1;
         out->base_hi = h1;
         return true;
      }
      if (nir_scalar_is_const(l1) && nir_scalar_as_uint(l1) == zero_lo &&
          nir_scalar_is_const(h1) && nir_scalar_as_uint(h1) == zero_hi) {
         out->valid_want_true = false;
         out->base_lo = l2;
         out->base_hi = h2;
         return true;
      }
   }

   return false;
}

/* Strip up to two constant or masked-32-bit `iadd` offsets from a 64-bit
 * address rooted at a zero-page pointer mux. */
static bool
zp_match_load_addr_mux(const struct zp_preamble_map *map, nir_scalar addr,
                       struct zp_mux_info *mux_out, uint64_t *max_off_out)
{
   nir_scalar cur = zp_chase_scalar(map, addr);
   uint64_t max_off = 0;

   for (unsigned step = 0; step < 3; ++step) {
      if (zp_match_mux(map, cur, mux_out)) {
         *max_off_out = max_off;
         return true;
      }

      if (!nir_scalar_is_alu(cur) || nir_scalar_alu_op(cur) != nir_op_iadd)
         return false;

      nir_scalar s0 = zp_chase_scalar(map, nir_scalar_chase_alu_src(cur, 0));
      nir_scalar s1 = zp_chase_scalar(map, nir_scalar_chase_alu_src(cur, 1));
      nir_scalar next_ptr = {0};
      nir_scalar off_s = {0};

      if (nir_scalar_is_const(s1)) {
         next_ptr = s0;
         off_s = s1;
      } else if (nir_scalar_is_const(s0)) {
         next_ptr = s1;
         off_s = s0;
      } else if (nir_scalar_is_alu(s1) &&
                 nir_scalar_alu_op(s1) == nir_op_u2u64) {
         next_ptr = s0;
         off_s = s1;
      } else if (nir_scalar_is_alu(s0) &&
                 nir_scalar_alu_op(s0) == nir_op_u2u64) {
         next_ptr = s1;
         off_s = s0;
      } else {
         return false;
      }

      uint64_t add_max = 0;
      if (nir_scalar_is_const(off_s)) {
         add_max = nir_scalar_as_uint(off_s);
      } else {
         nir_scalar inner =
            zp_chase_scalar(map, nir_scalar_chase_alu_src(off_s, 0));
         if (inner.def->bit_size != 32)
            return false;
         add_max = zp_scalar_nonzero_mask(map, inner, 8);
      }
      if (add_max > AGX_ZERO_PAGE_SIZE ||
          max_off > AGX_ZERO_PAGE_SIZE - add_max)
         return false;
      max_off += add_max;
      cur = next_ptr;
   }

   return false;
}

static bool
zp_index_is_zero_when_oob(const struct zp_preamble_map *map, nir_scalar idx,
                          nir_scalar valid, bool valid_want_true)
{
   idx = zp_chase_scalar(map, idx);
   if (!nir_scalar_is_alu(idx) || nir_scalar_alu_op(idx) != nir_op_bcsel)
      return false;

   nir_scalar c = zp_chase_scalar(map, nir_scalar_chase_alu_src(idx, 0));
   if (!zp_scalars_equal(map, c, valid))
      return false;

   nir_scalar oob = zp_chase_scalar(
      map, nir_scalar_chase_alu_src(idx, valid_want_true ? 2 : 1));
   return nir_scalar_is_const(oob) && nir_scalar_as_uint(oob) == 0;
}

/* Verify that `load` reads strictly within [AGX_ZERO_PAGE_ADDRESS,
 * AGX_ZERO_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE) whenever its pointer mux selects
 * the zero page, guaranteeing an all-bits-zero return value. */
static bool
zp_match_zero_page_load(const struct zp_preamble_map *map,
                        nir_intrinsic_instr *load, struct zp_mux_info *mux_out)
{
   if (load->intrinsic == nir_intrinsic_load_global_constant) {
      uint64_t max_off = 0;
      if (!zp_match_load_addr_mux(map, nir_get_scalar(load->src[0].ssa, 0),
                                  mux_out, &max_off))
         return false;
      const uint64_t size_B =
         (uint64_t)load->def.num_components * (load->def.bit_size / 8u);
      return size_B > 0 && max_off + size_B <= AGX_ZERO_PAGE_SIZE;
   }

   if (load->intrinsic != nir_intrinsic_load_constant_agx &&
       load->intrinsic != nir_intrinsic_load_agx)
      return false;

   const unsigned base_field = nir_intrinsic_base(load);
   if (base_field & AGX_NIR_MEMORY_PACKED_COUNT_MASK)
      return false;

   unsigned format_shift = 0;
   const enum pipe_format fmt = nir_intrinsic_format(load);
   if (base_field & AGX_NIR_MEMORY_UNPACK_W8_WORD) {
      if (fmt != PIPE_FORMAT_R8_UINT)
         return false;
      format_shift = 0;
   } else if ((fmt == PIPE_FORMAT_R32_UINT || fmt == PIPE_FORMAT_R32_SINT ||
               fmt == PIPE_FORMAT_R32_FLOAT) &&
              load->def.bit_size == 32) {
      format_shift = 2;
   } else if ((fmt == PIPE_FORMAT_R16_UINT || fmt == PIPE_FORMAT_R16_SINT ||
               fmt == PIPE_FORMAT_R16_FLOAT) &&
              load->def.bit_size == 16) {
      format_shift = 1;
   } else if ((fmt == PIPE_FORMAT_R8_UINT || fmt == PIPE_FORMAT_R8_SINT) &&
              load->def.bit_size == 8) {
      format_shift = 0;
   } else {
      return false;
   }

   const bool byte_idx = (base_field & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned shift = base_field & 7u;
   if (byte_idx && shift != 0)
      return false;
   if (!byte_idx && shift > 3u)
      return false;

   uint64_t ptr_max_off = 0;
   if (!zp_match_load_addr_mux(map, nir_get_scalar(load->src[0].ssa, 0),
                               mux_out, &ptr_max_off))
      return false;

   const int64_t byte_off =
      (int16_t)(base_field >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const unsigned scale = byte_idx ? 0u : (format_shift + shift);
   const uint64_t size_B = (uint64_t)load->def.num_components << format_shift;

   nir_scalar idx_s = zp_chase_scalar(map, nir_get_scalar(load->src[1].ssa, 0));
   if (nir_scalar_is_const(idx_s)) {
      const int64_t idx = nir_intrinsic_sign_extend(load)
                             ? nir_scalar_as_int(idx_s)
                             : (int64_t)nir_scalar_as_uint(idx_s);
      if (idx < -(1 << 20) || idx > (1 << 20))
         return false;
      const int64_t total_B =
         (int64_t)ptr_max_off + idx * (INT64_C(1) << scale) + byte_off;
      return total_B >= 0 && (uint64_t)total_B + size_B <= AGX_ZERO_PAGE_SIZE;
   }

   if (zp_index_is_zero_when_oob(map, idx_s, mux_out->valid,
                                 mux_out->valid_want_true)) {
      const int64_t total_B = (int64_t)ptr_max_off + byte_off;
      return total_B >= 0 && (uint64_t)total_B + size_B <= AGX_ZERO_PAGE_SIZE;
   }

   if (nir_intrinsic_sign_extend(load) || idx_s.def->bit_size != 32)
      return false;

   const uint64_t max_idx = zp_scalar_nonzero_mask(map, idx_s, 8);
   const int64_t base_B = (int64_t)ptr_max_off + byte_off;
   if (base_B < 0)
      return false;
   if (max_idx > (AGX_ZERO_PAGE_SIZE >> scale))
      return false;

   const uint64_t max_total_B = (uint64_t)base_B + (max_idx << scale);
   return max_total_B + size_B <= AGX_ZERO_PAGE_SIZE;
}

/* ============================================================================
 * Part 2(a): Monotonic Zero-Page Validity Implication
 * ============================================================================
 */

struct zp_fact {
   bool is_exact_pred;
   nir_scalar pred;
   bool pred_val;

   bool is_const;
   nir_scalar idx;
   nir_scalar limit;
   uint32_t c;
};

struct zp_cand {
   nir_scalar valid;
   bool want_true;
};

struct zp_imp_ctx {
   struct zp_preamble_map pre;
   bool soft_fault;
   bool progress;
   struct zp_fact facts[ZP_MAX_FACTS];
   unsigned num_facts;
   unsigned frame_base;
};

struct zp_eval_val {
   bool known;
   uint64_t u;
};

static void
zp_push_fact(struct zp_imp_ctx *ctx, struct zp_fact f)
{
   if (ctx->num_facts >= ZP_MAX_FACTS)
      return;

   for (unsigned i = 0; i < ctx->num_facts; ++i) {
      struct zp_fact *e = &ctx->facts[i];
      if (e->is_exact_pred != f.is_exact_pred)
         continue;
      if (f.is_exact_pred) {
         if (e->pred_val == f.pred_val &&
             zp_scalars_equal(&ctx->pre, e->pred, f.pred))
            return;
      } else if (e->is_const == f.is_const &&
                 zp_scalars_equal(&ctx->pre, e->limit, f.limit) &&
                 (f.is_const || zp_scalars_equal(&ctx->pre, e->idx, f.idx))) {
         if (e->c >= f.c)
            return;
         if (i >= ctx->frame_base) {
            e->c = f.c;
            return;
         }
      }
   }

   ctx->facts[ctx->num_facts++] = f;
}

/* Extract a monotonic fact (if sound) when `cmp == want_true`.
 * Note: For `ult(iadd(base_idx, k), limit)`, monotonicity wrt `base_idx` is
 * ONLY sound as a hypothesis when `iadd` has `no_unsigned_wrap`, because a
 * wrapping add can satisfy `(base_idx + k) < limit` with `base_idx >= limit`. */
static void
zp_extract_cmp_hypothesis(struct zp_imp_ctx *ctx, nir_scalar cmp,
                          bool want_true)
{
   cmp = zp_chase_scalar(&ctx->pre, cmp);
   if (!nir_scalar_is_alu(cmp))
      return;

   const nir_op op = nir_scalar_alu_op(cmp);
   nir_scalar s0, s1;

   switch (op) {
   case nir_op_ult:
      if (!want_true)
         return;
      s0 = zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 0));
      s1 = zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 1));
      break;
   case nir_op_uge:
      if (want_true) {
         /* uge(limit, const_k) with k >= 1 <=> ult(k - 1, limit) */
         nir_scalar a =
            zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 0));
         nir_scalar b =
            zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 1));
         nir_scalar lim;
         uint32_t sub = 0;
         if (b.def->bit_size == 32 && nir_scalar_is_const(b) &&
             nir_scalar_as_uint(b) >= 1 &&
             zp_unwrap_usub_sat(&ctx->pre, a, &lim, &sub)) {
            const uint64_t c = (nir_scalar_as_uint(b) - 1u) + (uint64_t)sub;
            if (c < UINT32_MAX) {
               zp_push_fact(ctx, (struct zp_fact){
                                    .is_const = true,
                                    .limit = lim,
                                    .c = (uint32_t)c,
                                 });
            }
         }
         return;
      }
      /* !uge(a, b) <=> ult(a, b) */
      s0 = zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 0));
      s1 = zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 1));
      break;
   case nir_op_ine:
   case nir_op_ieq: {
      const bool expect_nz = (op == nir_op_ine) ? want_true : !want_true;
      if (!expect_nz)
         return;
      nir_scalar a =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 0));
      nir_scalar b =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(cmp, 1));
      nir_scalar lim_raw = {0};
      if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)
         lim_raw = a;
      else if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0)
         lim_raw = b;
      else
         return;

      nir_scalar lim;
      uint32_t sub = 0;
      if (zp_unwrap_usub_sat(&ctx->pre, lim_raw, &lim, &sub)) {
         zp_push_fact(ctx, (struct zp_fact){
                              .is_const = true,
                              .limit = lim,
                              .c = sub,
                           });
      }
      return;
   }
   default:
      return;
   }

   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return;

   nir_scalar lim;
   uint32_t sub = 0;
   if (!zp_unwrap_usub_sat(&ctx->pre, s1, &lim, &sub))
      return;

   if (nir_scalar_is_const(s0)) {
      const uint64_t c = nir_scalar_as_uint(s0) + (uint64_t)sub;
      if (c < UINT32_MAX) {
         zp_push_fact(ctx, (struct zp_fact){
                              .is_const = true,
                              .limit = lim,
                              .c = (uint32_t)c,
                           });
      }
      return;
   }

   /* Always valid: `ult(s0, usub_sat(lim, sub))` implies `lim > sub`. */
   zp_push_fact(ctx, (struct zp_fact){
                        .is_const = true,
                        .limit = lim,
                        .c = sub,
                     });

   /* Dynamic monotonic fact on `(s0, lim, sub)`. */
   zp_push_fact(ctx, (struct zp_fact){
                        .is_const = false,
                        .idx = s0,
                        .limit = lim,
                        .c = sub,
                     });

   /* If `s0` is a proven non-wrapping `iadd(base_idx, const_k)`, also record
    * the stronger monotonic fact `(base_idx, lim, k + sub)`. */
   if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_iadd &&
       nir_def_as_alu(s0.def)->no_unsigned_wrap) {
      nir_scalar a =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s0, 0));
      nir_scalar b =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s0, 1));
      nir_scalar base_idx = {0};
      uint64_t k = 0;
      bool have_k = false;
      if (nir_scalar_is_const(b)) {
         base_idx = a;
         k = nir_scalar_as_uint(b);
         have_k = true;
      } else if (nir_scalar_is_const(a)) {
         base_idx = b;
         k = nir_scalar_as_uint(a);
         have_k = true;
      }
      if (have_k && k + (uint64_t)sub < UINT32_MAX) {
         zp_push_fact(ctx, (struct zp_fact){
                              .is_const = false,
                              .idx = base_idx,
                              .limit = lim,
                              .c = (uint32_t)(k + sub),
                           });
         zp_push_fact(ctx, (struct zp_fact){
                              .is_const = true,
                              .limit = lim,
                              .c = (uint32_t)(k + sub),
                           });
      }
   }
}

static void
zp_push_pred_facts(struct zp_imp_ctx *ctx, nir_scalar pred, bool want_true,
                   unsigned depth)
{
   if (depth > 8 || ctx->num_facts >= ZP_MAX_FACTS)
      return;

   pred = zp_chase_scalar(&ctx->pre, pred);
   if (pred.def->bit_size != 1 || nir_scalar_is_const(pred))
      return;

   zp_push_fact(ctx, (struct zp_fact){
                        .is_exact_pred = true,
                        .pred = pred,
                        .pred_val = want_true,
                     });

   if (!nir_scalar_is_alu(pred))
      return;

   const nir_op op = nir_scalar_alu_op(pred);
   if (op == nir_op_inot) {
      zp_push_pred_facts(ctx, nir_scalar_chase_alu_src(pred, 0), !want_true,
                         depth + 1);
      return;
   }
   if (op == nir_op_iand && want_true) {
      zp_push_pred_facts(ctx, nir_scalar_chase_alu_src(pred, 0), true,
                         depth + 1);
      zp_push_pred_facts(ctx, nir_scalar_chase_alu_src(pred, 1), true,
                         depth + 1);
      return;
   }
   if (op == nir_op_ior && !want_true) {
      zp_push_pred_facts(ctx, nir_scalar_chase_alu_src(pred, 0), false,
                         depth + 1);
      zp_push_pred_facts(ctx, nir_scalar_chase_alu_src(pred, 1), false,
                         depth + 1);
      return;
   }
   if (op == nir_op_bcsel) {
      nir_scalar s0 = nir_scalar_chase_alu_src(pred, 0);
      nir_scalar s1 =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(pred, 1));
      nir_scalar s2 =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(pred, 2));
      if (want_true) {
         if (nir_scalar_is_const(s2) && !nir_scalar_as_uint(s2)) {
            zp_push_pred_facts(ctx, s0, true, depth + 1);
            zp_push_pred_facts(ctx, s1, true, depth + 1);
         } else if (nir_scalar_is_const(s1) && !nir_scalar_as_uint(s1)) {
            zp_push_pred_facts(ctx, s0, false, depth + 1);
            zp_push_pred_facts(ctx, s2, true, depth + 1);
         }
      } else {
         if (nir_scalar_is_const(s2) && nir_scalar_as_uint(s2)) {
            zp_push_pred_facts(ctx, s0, true, depth + 1);
            zp_push_pred_facts(ctx, s1, false, depth + 1);
         } else if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1)) {
            zp_push_pred_facts(ctx, s0, false, depth + 1);
            zp_push_pred_facts(ctx, s2, false, depth + 1);
         }
      }
      return;
   }

   zp_extract_cmp_hypothesis(ctx, pred, want_true);
}

static void
zp_collect_candidates(const struct zp_imp_ctx *ctx, nir_scalar s,
                      struct zp_cand *cands, unsigned *num_cands,
                      unsigned depth)
{
   if (depth > ZP_EVAL_MAX_DEPTH || *num_cands >= ZP_MAX_CANDIDATES)
      return;

   s = zp_chase_scalar(&ctx->pre, s);
   if (nir_scalar_is_const(s))
      return;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      struct zp_mux_info mux;
      if (zp_match_zero_page_load(&ctx->pre, intr, &mux)) {
         for (unsigned i = 0; i < *num_cands; ++i) {
            if (cands[i].want_true == mux.valid_want_true &&
                zp_scalars_equal(&ctx->pre, cands[i].valid, mux.valid))
               return;
         }
         cands[(*num_cands)++] = (struct zp_cand){
            .valid = mux.valid,
            .want_true = mux.valid_want_true,
         };
      }
      return;
   }

   if (!nir_scalar_is_alu(s))
      return;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   const nir_op_info *info = &nir_op_infos[alu->op];
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      const unsigned in_sz = info->input_sizes[i];
      if (in_sz <= 1) {
         zp_collect_candidates(ctx, nir_scalar_chase_alu_src(s, i), cands,
                               num_cands, depth + 1);
      } else {
         for (unsigned c = 0; c < in_sz; ++c) {
            nir_scalar elem =
               nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[c]);
            zp_collect_candidates(ctx, elem, cands, num_cands, depth + 1);
         }
      }
   }
}

static uint64_t
zp_bit_mask(unsigned bit_size)
{
   return bit_size >= 64 ? UINT64_MAX : ((UINT64_C(1) << bit_size) - 1u);
}

static int64_t
zp_sign_extend(uint64_t u, unsigned bit_size)
{
   if (bit_size >= 64)
      return (int64_t)u;
   const uint64_t sign = UINT64_C(1) << (bit_size - 1);
   u &= zp_bit_mask(bit_size);
   return (u & sign) ? (int64_t)(u | ~zp_bit_mask(bit_size)) : (int64_t)u;
}

static double
zp_bits_to_double(uint64_t u, unsigned bit_size)
{
   if (bit_size == 32)
      return (double)uif((uint32_t)u);
   if (bit_size == 64) {
      double d = 0.0;
      memcpy(&d, &u, sizeof(d));
      return d;
   }
   return 0.0;
}

/* 3-valued contrapositive evaluator: compute `s` assuming zero-page mux
 * predicate `cand_valid` is in its OOB state (`!cand_want_true`), so any safe
 * zero-page load guarded by `cand_valid` returns exact all-bits-zero. */
static struct zp_eval_val
zp_eval_assuming_oob(const struct zp_imp_ctx *ctx, nir_scalar s,
                     nir_scalar cand_valid, bool cand_want_true, unsigned depth)
{
   const struct zp_eval_val unknown = {.known = false, .u = 0};
   s = zp_chase_scalar(&ctx->pre, s);

   if (nir_scalar_is_const(s)) {
      return (struct zp_eval_val){
         .known = true,
         .u = nir_scalar_as_uint(s) & zp_bit_mask(s.def->bit_size),
      };
   }

   if (s.def->bit_size == 1 && zp_scalars_equal(&ctx->pre, s, cand_valid)) {
      return (struct zp_eval_val){
         .known = true,
         .u = cand_want_true ? 0u : 1u,
      };
   }

   if (depth == 0)
      return unknown;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      struct zp_mux_info mux;
      if (zp_match_zero_page_load(&ctx->pre, intr, &mux) &&
          mux.valid_want_true == cand_want_true &&
          zp_scalars_equal(&ctx->pre, mux.valid, cand_valid)) {
         return (struct zp_eval_val){.known = true, .u = 0u};
      }
      return unknown;
   }

   if (!nir_scalar_is_alu(s))
      return unknown;

   const nir_op op = nir_scalar_alu_op(s);
   const unsigned dst_bits = s.def->bit_size;
   const uint64_t dst_mask = zp_bit_mask(dst_bits);

   switch (op) {
   case nir_op_inot: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      return (struct zp_eval_val){.known = true, .u = (~a.u) & dst_mask};
   }
   case nir_op_iand: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (b.known && b.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = (a.u & b.u) & dst_mask};
      return unknown;
   }
   case nir_op_ior: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == dst_mask)
         return (struct zp_eval_val){.known = true, .u = dst_mask};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (b.known && b.u == dst_mask)
         return (struct zp_eval_val){.known = true, .u = dst_mask};
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = (a.u | b.u) & dst_mask};
      return unknown;
   }
   case nir_op_ixor: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = (a.u ^ b.u) & dst_mask};
      return unknown;
   }
   case nir_op_imul:
   case nir_op_amul: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (b.known && b.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = (a.u * b.u) & dst_mask};
      return unknown;
   }
   case nir_op_umin: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (b.known && b.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = MIN2(a.u, b.u)};
      return unknown;
   }
   case nir_op_umax: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == dst_mask)
         return (struct zp_eval_val){.known = true, .u = dst_mask};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (b.known && b.u == dst_mask)
         return (struct zp_eval_val){.known = true, .u = dst_mask};
      if (a.known && b.known)
         return (struct zp_eval_val){.known = true, .u = MAX2(a.u, b.u)};
      return unknown;
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_usub_sat: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known || !b.known)
         return unknown;
      uint64_t r = 0;
      if (op == nir_op_iadd)
         r = (a.u + b.u) & dst_mask;
      else if (op == nir_op_isub)
         r = (a.u - b.u) & dst_mask;
      else
         r = a.u < b.u ? 0u : (a.u - b.u);
      return (struct zp_eval_val){.known = true, .u = r};
   }
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      struct zp_eval_val b = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known || !b.known || dst_bits == 0)
         return unknown;
      const unsigned sh = (unsigned)(b.u & (dst_bits - 1));
      uint64_t r = 0;
      if (op == nir_op_ishl)
         r = (a.u << sh) & dst_mask;
      else if (op == nir_op_ushr)
         r = (a.u & dst_mask) >> sh;
      else
         r = (uint64_t)(zp_sign_extend(a.u, dst_bits) >> sh) & dst_mask;
      return (struct zp_eval_val){.known = true, .u = r};
   }
   case nir_op_ubfe:
   case nir_op_ibfe: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      struct zp_eval_val off = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val bits = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 2), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known || !off.known || !bits.known || dst_bits != 32)
         return unknown;
      const unsigned o = (unsigned)(off.u & 31u);
      const unsigned w = (unsigned)(bits.u & 31u);
      if (w == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      const unsigned eff_w = (o + w < 32u) ? w : (32u - o);
      uint32_t v =
         ((uint32_t)a.u >> o) &
         (eff_w == 32u ? 0xffffffffu : ((1u << eff_w) - 1u));
      if (op == nir_op_ibfe && eff_w < 32u && (v & (1u << (eff_w - 1u))))
         v |= ~((1u << eff_w) - 1u);
      return (struct zp_eval_val){.known = true, .u = v};
   }
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val off = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val bits = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 2), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known || !off.known || !bits.known || dst_bits != 32)
         return unknown;
      const int64_t o = zp_sign_extend(off.u, 32);
      const int64_t w = zp_sign_extend(bits.u, 32);
      if (w == 0)
         return (struct zp_eval_val){.known = true, .u = 0};
      if (o < 0 || w < 0 || o + w > 32)
         return unknown;
      const unsigned uo = (unsigned)o;
      const unsigned uw = (unsigned)w;
      uint32_t v =
         ((uint32_t)a.u >> uo) & (uw == 32u ? 0xffffffffu : ((1u << uw) - 1u));
      if (op == nir_op_ibitfield_extract && uw < 32u && (v & (1u << (uw - 1u))))
         v |= ~((1u << uw) - 1u);
      return (struct zp_eval_val){.known = true, .u = v};
   }
   case nir_op_ineg:
   case nir_op_iabs: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      if (op == nir_op_ineg)
         return (struct zp_eval_val){.known = true, .u = (0u - a.u) & dst_mask};
      const int64_t sv = zp_sign_extend(a.u, dst_bits);
      const uint64_t uv = sv < 0 ? (0u - (uint64_t)sv) : (uint64_t)sv;
      return (struct zp_eval_val){.known = true, .u = uv & dst_mask};
   }
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
   case nir_op_b2i64: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      return (struct zp_eval_val){.known = true, .u = a.u ? 1u : 0u};
   }
   case nir_op_b2f32: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      return (struct zp_eval_val){.known = true, .u = fui(a.u ? 1.0f : 0.0f)};
   }
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64: {
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      return (struct zp_eval_val){.known = true, .u = a.u & dst_mask};
   }
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64: {
      nir_scalar src0 = nir_scalar_chase_alu_src(s, 0);
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, src0, cand_valid, cand_want_true, depth - 1);
      if (!a.known)
         return unknown;
      return (struct zp_eval_val){
         .known = true,
         .u = (uint64_t)zp_sign_extend(a.u, src0.def->bit_size) & dst_mask,
      };
   }
   case nir_op_f2f32: {
      nir_scalar src0 = nir_scalar_chase_alu_src(s, 0);
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, src0, cand_valid, cand_want_true, depth - 1);
      if (a.known && a.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0u};
      return unknown;
   }
   case nir_op_f2u32:
   case nir_op_f2u32_sat:
   case nir_op_f2i32:
   case nir_op_f2i32_sat: {
      nir_scalar src0 = nir_scalar_chase_alu_src(s, 0);
      if (src0.def->bit_size != 32 && src0.def->bit_size != 64)
         return unknown;
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, src0, cand_valid, cand_want_true, depth - 1);
      if (!a.known)
         return unknown;
      const double fv = zp_bits_to_double(a.u, src0.def->bit_size);
      if (fv == 0.0)
         return (struct zp_eval_val){.known = true, .u = 0u};
      return unknown;
   }
   case nir_op_u2f32:
   case nir_op_i2f32: {
      nir_scalar src0 = nir_scalar_chase_alu_src(s, 0);
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, src0, cand_valid, cand_want_true, depth - 1);
      if (!a.known)
         return unknown;
      const float fv =
         op == nir_op_u2f32
            ? (float)a.u
            : (float)zp_sign_extend(a.u, src0.def->bit_size);
      return (struct zp_eval_val){.known = true, .u = fui(fv)};
   }
   case nir_op_fneg:
   case nir_op_fabs: {
      if (dst_bits != 32)
         return unknown;
      struct zp_eval_val a = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (!a.known)
         return unknown;
      const float fv = uif((uint32_t)a.u);
      return (struct zp_eval_val){
         .known = true,
         .u = fui(op == nir_op_fneg ? -fv : fabsf(fv)),
      };
   }
   case nir_op_bcsel: {
      struct zp_eval_val c = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 0), cand_valid, cand_want_true,
         depth - 1);
      if (c.known) {
         return zp_eval_assuming_oob(ctx,
                                     nir_scalar_chase_alu_src(s, c.u ? 1 : 2),
                                     cand_valid, cand_want_true, depth - 1);
      }
      struct zp_eval_val t = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 1), cand_valid, cand_want_true,
         depth - 1);
      struct zp_eval_val f = zp_eval_assuming_oob(
         ctx, nir_scalar_chase_alu_src(s, 2), cand_valid, cand_want_true,
         depth - 1);
      if (t.known && f.known && t.u == f.u)
         return t;
      return unknown;
   }
   case nir_op_ine:
   case nir_op_ieq:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, s0, cand_valid, cand_want_true, depth - 1);
      struct zp_eval_val b =
         zp_eval_assuming_oob(ctx, s1, cand_valid, cand_want_true, depth - 1);
      if (op == nir_op_ult && b.known && b.u == 0)
         return (struct zp_eval_val){.known = true, .u = 0u};
      if (op == nir_op_uge && b.known && b.u == 0)
         return (struct zp_eval_val){.known = true, .u = 1u};
      if (!a.known || !b.known)
         return unknown;
      const unsigned cmp_bits = s0.def->bit_size;
      bool res = false;
      switch (op) {
      case nir_op_ine:
         res = a.u != b.u;
         break;
      case nir_op_ieq:
         res = a.u == b.u;
         break;
      case nir_op_ult:
         res = a.u < b.u;
         break;
      case nir_op_uge:
         res = a.u >= b.u;
         break;
      case nir_op_ilt:
         res = zp_sign_extend(a.u, cmp_bits) < zp_sign_extend(b.u, cmp_bits);
         break;
      case nir_op_ige:
         res = zp_sign_extend(a.u, cmp_bits) >= zp_sign_extend(b.u, cmp_bits);
         break;
      default:
         UNREACHABLE("handled above");
      }
      return (struct zp_eval_val){.known = true, .u = res ? 1u : 0u};
   }
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (s0.def->bit_size != 32 && s0.def->bit_size != 64)
         return unknown;
      struct zp_eval_val a =
         zp_eval_assuming_oob(ctx, s0, cand_valid, cand_want_true, depth - 1);
      struct zp_eval_val b =
         zp_eval_assuming_oob(ctx, s1, cand_valid, cand_want_true, depth - 1);
      if (!a.known || !b.known)
         return unknown;
      const double fa = zp_bits_to_double(a.u, s0.def->bit_size);
      const double fb = zp_bits_to_double(b.u, s1.def->bit_size);
      bool res = false;
      switch (op) {
      case nir_op_flt:
         res = fa < fb;
         break;
      case nir_op_fge:
         res = fa >= fb;
         break;
      case nir_op_feq:
         res = fa == fb;
         break;
      case nir_op_fneu:
         res = fa != fb;
         break;
      default:
         UNREACHABLE("handled above");
      }
      return (struct zp_eval_val){.known = true, .u = res ? 1u : 0u};
   }
   default:
      return unknown;
   }
}

static bool
zp_const_bound_proven(const struct zp_imp_ctx *ctx, nir_scalar limit,
                      uint32_t c_need)
{
   for (unsigned i = 0; i < ctx->num_facts; ++i) {
      const struct zp_fact *f = &ctx->facts[i];
      if (f->is_exact_pred)
         continue;
      if (f->c >= c_need && zp_scalars_equal(&ctx->pre, f->limit, limit))
         return true;
   }
   return false;
}

static bool
zp_dyn_bound_proven(const struct zp_imp_ctx *ctx, nir_scalar idx,
                    nir_scalar limit, uint32_t c_need)
{
   for (unsigned i = 0; i < ctx->num_facts; ++i) {
      const struct zp_fact *f = &ctx->facts[i];
      if (f->is_exact_pred || f->is_const)
         continue;
      if (f->c >= c_need && zp_scalars_equal(&ctx->pre, f->idx, idx) &&
          zp_scalars_equal(&ctx->pre, f->limit, limit))
         return true;
   }
   return false;
}

/* Check whether `ult(s0, s1)` is implied true by the active proven facts.
 * Note: As a query (conclusion), `ult(iadd(base_idx, k), usub_sat(lim, sub))`
 * IS implied by `ult(base_idx, usub_sat(lim, c_hi))` whenever `k + sub <= c_hi`
 * even without `no_unsigned_wrap`, because `base_idx + c_hi < lim <= UINT32_MAX`
 * proves `base_idx + k` cannot wrap 32-bit! */
static bool
zp_ult_is_proven(const struct zp_imp_ctx *ctx, nir_scalar s0, nir_scalar s1)
{
   s0 = zp_chase_scalar(&ctx->pre, s0);
   s1 = zp_chase_scalar(&ctx->pre, s1);
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return false;

   nir_scalar lim;
   uint32_t sub = 0;
   if (!zp_unwrap_usub_sat(&ctx->pre, s1, &lim, &sub))
      return false;

   if (nir_scalar_is_const(s0)) {
      const uint64_t c = nir_scalar_as_uint(s0) + (uint64_t)sub;
      return c < UINT32_MAX && zp_const_bound_proven(ctx, lim, (uint32_t)c);
   }

   if (zp_dyn_bound_proven(ctx, s0, lim, sub))
      return true;

   if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_iadd) {
      nir_scalar a =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s0, 0));
      nir_scalar b =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s0, 1));
      nir_scalar base_idx = {0};
      uint64_t k = 0;
      bool have_k = false;
      if (nir_scalar_is_const(b)) {
         base_idx = a;
         k = nir_scalar_as_uint(b);
         have_k = true;
      } else if (nir_scalar_is_const(a)) {
         base_idx = b;
         k = nir_scalar_as_uint(a);
         have_k = true;
      }
      if (have_k && k + (uint64_t)sub < UINT32_MAX &&
          zp_dyn_bound_proven(ctx, base_idx, lim, (uint32_t)(k + sub)))
         return true;
   }

   return false;
}

static bool
zp_alu_is_implied(const struct zp_imp_ctx *ctx, nir_alu_instr *alu,
                  bool *fold_val_out)
{
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;

   const nir_scalar s = nir_get_scalar(&alu->def, 0);

   for (unsigned i = 0; i < ctx->num_facts; ++i) {
      const struct zp_fact *f = &ctx->facts[i];
      if (f->is_exact_pred && zp_scalars_equal(&ctx->pre, s, f->pred)) {
         *fold_val_out = f->pred_val;
         return true;
      }
   }

   switch (alu->op) {
   case nir_op_ult: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (zp_ult_is_proven(ctx, s0, s1)) {
         *fold_val_out = true;
         return true;
      }
      return false;
   }
   case nir_op_uge: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (zp_ult_is_proven(ctx, s0, s1)) {
         *fold_val_out = false;
         return true;
      }
      /* uge(limit, const_k) with k >= 1 is implied true if ult(k - 1, limit) */
      nir_scalar a = zp_chase_scalar(&ctx->pre, s0);
      nir_scalar b = zp_chase_scalar(&ctx->pre, s1);
      nir_scalar lim;
      uint32_t sub = 0;
      if (b.def->bit_size == 32 && nir_scalar_is_const(b) &&
          nir_scalar_as_uint(b) >= 1 &&
          zp_unwrap_usub_sat(&ctx->pre, a, &lim, &sub)) {
         const uint64_t c = (nir_scalar_as_uint(b) - 1u) + (uint64_t)sub;
         if (c < UINT32_MAX && zp_const_bound_proven(ctx, lim, (uint32_t)c)) {
            *fold_val_out = true;
            return true;
         }
      }
      return false;
   }
   case nir_op_ine:
   case nir_op_ieq: {
      nir_scalar a =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s, 0));
      nir_scalar b =
         zp_chase_scalar(&ctx->pre, nir_scalar_chase_alu_src(s, 1));
      nir_scalar lim_raw = {0};
      if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)
         lim_raw = a;
      else if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0)
         lim_raw = b;
      else
         return false;

      nir_scalar lim;
      uint32_t sub = 0;
      if (zp_unwrap_usub_sat(&ctx->pre, lim_raw, &lim, &sub) &&
          zp_const_bound_proven(ctx, lim, sub)) {
         *fold_val_out = (alu->op == nir_op_ine);
         return true;
      }
      return false;
   }
   default:
      return false;
   }
}

static bool
zp_clear_speculate_on_users(nir_def *cmp_def)
{
   struct set *visited = _mesa_pointer_set_create(NULL);
   if (!visited)
      return false;

   struct util_dynarray stack = UTIL_DYNARRAY_INIT;
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;
   bool complete = true;

   if (!_mesa_set_add(visited, cmp_def)) {
      complete = false;
      goto out;
   }
   util_dynarray_append(&stack, cmp_def);

   while (util_dynarray_num_elements(&stack, nir_def *) > 0) {
      nir_def *cur = util_dynarray_pop(&stack, nir_def *);
      nir_foreach_use_including_if(u, cur) {
         if (nir_src_is_if(u)) {
            complete = false;
            goto out;
         }

         nir_instr *instr = nir_src_use_instr(u);
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_access(intr))
               util_dynarray_append(&intrs, intr);
            continue;
         }

         nir_def *next = NULL;
         if (instr->type == nir_instr_type_alu)
            next = &nir_instr_as_alu(instr)->def;
         else if (instr->type == nir_instr_type_phi)
            next = &nir_instr_as_phi(instr)->def;
         else
            continue;

         bool found = false;
         if (!_mesa_set_search_or_add(visited, next, &found)) {
            complete = false;
            goto out;
         }
         if (!found)
            util_dynarray_append(&stack, next);
      }
   }

   util_dynarray_foreach(&intrs, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *intr = *p;
      nir_intrinsic_set_access(
         intr, nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
   }

out:
   util_dynarray_fini(&intrs);
   util_dynarray_fini(&stack);
   _mesa_set_destroy(visited, NULL);
   return complete;
}

static void
zp_imp_collect_branch_facts(struct zp_imp_ctx *ctx, nir_scalar cond,
                            bool want_true)
{
   zp_push_pred_facts(ctx, cond, want_true, 0);

   struct zp_cand cands[ZP_MAX_CANDIDATES];
   unsigned num_cands = 0;
   zp_collect_candidates(ctx, cond, cands, &num_cands, 0);

   for (unsigned i = 0; i < num_cands; ++i) {
      struct zp_eval_val res = zp_eval_assuming_oob(
         ctx, cond, cands[i].valid, cands[i].want_true, ZP_EVAL_MAX_DEPTH);
      if (res.known && ((res.u != 0) == !want_true))
         zp_push_pred_facts(ctx, cands[i].valid, cands[i].want_true, 0);
   }
}

static void
zp_imp_walk_cf_list(struct exec_list *cf_list, struct zp_imp_ctx *ctx)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         if (ctx->num_facts == 0)
            break;
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool fold_val = false;
            if (!zp_alu_is_implied(ctx, alu, &fold_val))
               continue;

            if (!ctx->soft_fault && !zp_clear_speculate_on_users(&alu->def))
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&alu->def, nir_imm_bool(&b, fold_val));
            ctx->progress = true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         const nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
         const unsigned saved = ctx->num_facts;
         const unsigned saved_base = ctx->frame_base;

         ctx->frame_base = saved;
         zp_imp_collect_branch_facts(ctx, cond, true);
         zp_imp_walk_cf_list(&nif->then_list, ctx);
         ctx->num_facts = saved;

         ctx->frame_base = saved;
         zp_imp_collect_branch_facts(ctx, cond, false);
         zp_imp_walk_cf_list(&nif->else_list, ctx);
         ctx->num_facts = saved;
         ctx->frame_base = saved_base;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         zp_imp_walk_cf_list(&loop->body, ctx);
         zp_imp_walk_cf_list(&loop->continue_list, ctx);
         break;
      }
      default:
         break;
      }
   }
}

static bool
zp_cf_list_has_if(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if)
         return true;
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (zp_cf_list_has_if(&loop->body) ||
             zp_cf_list_has_if(&loop->continue_list))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_ubo_zero_page_implication(nir_shader *shader, bool soft_fault)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   if (!zp_cf_list_has_if(&impl->body)) {
      nir_foreach_function_impl(other, shader)
         nir_no_progress(other);
      return false;
   }

   struct zp_imp_ctx ctx = {
      .soft_fault = soft_fault,
      .progress = false,
      .num_facts = 0,
   };
   zp_preamble_map_init(&ctx.pre, impl);

   zp_imp_walk_cf_list(&impl->body, &ctx);

   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }

   return nir_progress(ctx.progress, impl,
                       ctx.progress ? nir_metadata_control_flow
                                    : nir_metadata_all);
}

/* ============================================================================
 * Part 2(b): Contiguous Multi-Granule UBO Mux Cluster Collapse
 * ============================================================================
 */

enum zp_dyn_kind {
   ZP_DYN_NONE = 0,
   ZP_DYN_SCALAR,
   ZP_DYN_MUL,
};

struct zp_cluster_key {
   bool is_const;
   bool is_split;
   nir_def *base64;
   nir_scalar base_lo;
   nir_scalar base_hi;
   nir_scalar limit;
   enum zp_dyn_kind dyn_kind;
   nir_scalar dyn_src0;
   nir_scalar dyn_src1;
};

struct zp_cluster_load {
   nir_intrinsic_instr *load;
   nir_alu_instr *addr_add;
   nir_scalar addr_off;
   nir_alu_instr *idx_bcsel;
   nir_scalar raw_idx;
};

struct zp_cluster_mux {
   struct zp_mux_info mux;
   struct zp_cluster_key key;
   uint32_t offset_c;
   nir_instr *valid_instr;
   nir_instr *lhs_instr;
   nir_instr *rhs_usub_instr;
   struct util_dynarray loads; /* struct zp_cluster_load */
};

static bool
zp_cluster_key_equal(const struct zp_cluster_key *a,
                     const struct zp_cluster_key *b)
{
   if (a->is_const != b->is_const || a->is_split != b->is_split ||
       a->dyn_kind != b->dyn_kind)
      return false;

   if (a->is_split) {
      if (!zp_scalars_equal(NULL, a->base_lo, b->base_lo) ||
          !zp_scalars_equal(NULL, a->base_hi, b->base_hi))
         return false;
   } else if (a->base64 != b->base64) {
      return false;
   }

   if (!zp_scalars_equal(NULL, a->limit, b->limit))
      return false;

   if (!a->is_const) {
      if (a->dyn_kind == ZP_DYN_SCALAR) {
         if (!zp_scalars_equal(NULL, a->dyn_src0, b->dyn_src0))
            return false;
      } else if (a->dyn_kind == ZP_DYN_MUL) {
         const bool same_order =
            zp_scalars_equal(NULL, a->dyn_src0, b->dyn_src0) &&
            zp_scalars_equal(NULL, a->dyn_src1, b->dyn_src1);
         const bool swap_order =
            zp_scalars_equal(NULL, a->dyn_src0, b->dyn_src1) &&
            zp_scalars_equal(NULL, a->dyn_src1, b->dyn_src0);
         if (!same_order && !swap_order)
            return false;
      }
   }

   return true;
}

static void
zp_set_dyn_base(nir_scalar base_s, enum zp_dyn_kind *kind_out,
                nir_scalar *src0_out, nir_scalar *src1_out)
{
   base_s = nir_scalar_resolved(base_s.def, base_s.comp);
   if (nir_scalar_is_alu(base_s)) {
      const nir_op op = nir_scalar_alu_op(base_s);
      if (op == nir_op_imul || op == nir_op_amul) {
         nir_scalar a = nir_scalar_chase_alu_src(base_s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(base_s, 1);
         if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1) {
            zp_set_dyn_base(a, kind_out, src0_out, src1_out);
            return;
         }
         if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1) {
            zp_set_dyn_base(b, kind_out, src0_out, src1_out);
            return;
         }
         *kind_out = ZP_DYN_MUL;
         *src0_out = a;
         *src1_out = b;
         return;
      }
      if (op == nir_op_imadshl_agx) {
         nir_scalar c = nir_scalar_chase_alu_src(base_s, 2);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == 0) {
            nir_scalar a = nir_scalar_chase_alu_src(base_s, 0);
            nir_scalar b = nir_scalar_chase_alu_src(base_s, 1);
            if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1) {
               zp_set_dyn_base(a, kind_out, src0_out, src1_out);
               return;
            }
            if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1) {
               zp_set_dyn_base(b, kind_out, src0_out, src1_out);
               return;
            }
            *kind_out = ZP_DYN_MUL;
            *src0_out = a;
            *src1_out = b;
            return;
         }
      }
   }

   *kind_out = ZP_DYN_SCALAR;
   *src0_out = base_s;
   *src1_out = (nir_scalar){0};
}

static bool
zp_parse_cluster_bound(nir_scalar valid, bool want_true,
                       struct zp_cluster_key *key, uint32_t *c_out,
                       nir_instr **valid_instr_out, nir_instr **lhs_instr_out,
                       nir_instr **rhs_usub_out)
{
   valid = nir_scalar_resolved(valid.def, valid.comp);
   if (!nir_scalar_is_alu(valid))
      return false;

   if (!want_true) {
      if (nir_scalar_alu_op(valid) != nir_op_inot)
         return false;
      valid = nir_scalar_chase_alu_src(valid, 0);
      if (!nir_scalar_is_alu(valid))
         return false;
   }

   nir_alu_instr *val_alu = nir_def_as_alu(valid.def);
   *valid_instr_out = &val_alu->instr;
   *lhs_instr_out = NULL;
   *rhs_usub_out = NULL;

   if (val_alu->op == nir_op_ine) {
      nir_scalar a = nir_scalar_chase_alu_src(valid, 0);
      nir_scalar b = nir_scalar_chase_alu_src(valid, 1);
      nir_scalar lim_raw = {0};
      if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)
         lim_raw = a;
      else if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0)
         lim_raw = b;
      else
         return false;

      nir_scalar lim;
      uint32_t sub = 0;
      if (!zp_unwrap_usub_sat(NULL, lim_raw, &lim, &sub))
         return false;

      key->is_const = true;
      key->limit = lim;
      key->dyn_kind = ZP_DYN_NONE;
      *c_out = sub;
      if (nir_scalar_is_alu(lim_raw) &&
          nir_scalar_alu_op(lim_raw) == nir_op_usub_sat)
         *rhs_usub_out = &nir_def_as_alu(lim_raw.def)->instr;
      return true;
   }

   if (val_alu->op != nir_op_ult)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(valid, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(valid, 1);
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return false;

   nir_scalar lim;
   uint32_t sub = 0;
   if (!zp_unwrap_usub_sat(NULL, s1, &lim, &sub))
      return false;

   if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_usub_sat)
      *rhs_usub_out = &nir_def_as_alu(s1.def)->instr;

   if (nir_scalar_is_const(s0)) {
      const uint64_t total = nir_scalar_as_uint(s0) + (uint64_t)sub;
      if (total > UINT32_MAX)
         return false;
      key->is_const = true;
      key->limit = lim;
      key->dyn_kind = ZP_DYN_NONE;
      *c_out = (uint32_t)total;
      return true;
   }

   key->is_const = false;
   key->limit = lim;

   if (nir_scalar_is_alu(s0)) {
      const nir_op lop = nir_scalar_alu_op(s0);
      if (lop == nir_op_imadshl_agx) {
         nir_scalar a = nir_scalar_chase_alu_src(s0, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s0, 1);
         nir_scalar c = nir_scalar_chase_alu_src(s0, 2);
         nir_scalar sh = nir_scalar_chase_alu_src(s0, 3);
         if (nir_scalar_is_const(c) && nir_scalar_is_const(sh)) {
            const uint32_t shift = (uint32_t)nir_scalar_as_uint(sh);
            if (shift < 32u) {
               const uint64_t off = nir_scalar_as_uint(c) << shift;
               if (off <= UINT32_MAX && off + (uint64_t)sub <= UINT32_MAX) {
                  if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1) {
                     zp_set_dyn_base(a, &key->dyn_kind, &key->dyn_src0,
                                     &key->dyn_src1);
                  } else if (nir_scalar_is_const(a) &&
                             nir_scalar_as_uint(a) == 1) {
                     zp_set_dyn_base(b, &key->dyn_kind, &key->dyn_src0,
                                     &key->dyn_src1);
                  } else {
                     key->dyn_kind = ZP_DYN_MUL;
                     key->dyn_src0 = a;
                     key->dyn_src1 = b;
                  }
                  *c_out = (uint32_t)(off + sub);
                  *lhs_instr_out = &nir_def_as_alu(s0.def)->instr;
                  return true;
               }
            }
         }
      } else if (lop == nir_op_iadd) {
         nir_scalar a = nir_scalar_chase_alu_src(s0, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s0, 1);
         if (nir_scalar_is_const(b)) {
            const uint64_t total = nir_scalar_as_uint(b) + (uint64_t)sub;
            if (total <= UINT32_MAX) {
               zp_set_dyn_base(a, &key->dyn_kind, &key->dyn_src0,
                               &key->dyn_src1);
               *c_out = (uint32_t)total;
               *lhs_instr_out = &nir_def_as_alu(s0.def)->instr;
               return true;
            }
         } else if (nir_scalar_is_const(a)) {
            const uint64_t total = nir_scalar_as_uint(a) + (uint64_t)sub;
            if (total <= UINT32_MAX) {
               zp_set_dyn_base(b, &key->dyn_kind, &key->dyn_src0,
                               &key->dyn_src1);
               *c_out = (uint32_t)total;
               *lhs_instr_out = &nir_def_as_alu(s0.def)->instr;
               return true;
            }
         }
      }
   }

   zp_set_dyn_base(s0, &key->dyn_kind, &key->dyn_src0, &key->dyn_src1);
   *c_out = sub;
   return true;
}

static bool
zp_is_readonly_reorderable_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return nir_intrinsic_can_reorder(intr);
   if (intr->intrinsic == nir_intrinsic_load_global_constant)
      return nir_intrinsic_can_reorder(intr);
   if (intr->intrinsic == nir_intrinsic_load_agx) {
      return nir_intrinsic_can_reorder(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) != 0;
   }
   return false;
}

static bool
zp_instr_is_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
      return true;
   default:
      return false;
   }
}

static bool
zp_instr_may_stop_lanes(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

/* Idempotency check: skip splitting if `block` is already the cold else-block
 * of an enclosing `if` testing the same or tighter cluster guard. */
static bool
zp_already_guarded_in_else(nir_block *block, const struct zp_cluster_key *key,
                           uint32_t c_max)
{
   for (nir_cf_node *node = &block->cf_node;
        node && node->parent && node->parent->type != nir_cf_node_function;
        node = node->parent) {
      if (node->parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node->parent);
      if (node != &nir_if_first_else_block(nif)->cf_node)
         continue;

      struct zp_cluster_key guard_key = *key;
      uint32_t guard_c = 0;
      nir_instr *v_ins = NULL, *l_ins = NULL, *r_ins = NULL;
      if (zp_parse_cluster_bound(nir_get_scalar(nif->condition.ssa, 0), true,
                                 &guard_key, &guard_c, &v_ins, &l_ins,
                                 &r_ins) &&
          zp_cluster_key_equal(key, &guard_key) && guard_c <= c_max)
         return true;
   }
   return false;
}

static bool
zp_gather_mux_loads(nir_block *block, struct zp_cluster_mux *cm)
{
   nir_def *ptr_def = &cm->mux.ptr_alu->def;
   bool any = false;

   nir_foreach_use_including_if(u, ptr_def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      if (ui->block != block)
         return false;

      if (zp_is_readonly_reorderable_load(ui)) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ui);
         if (u != &intr->src[0])
            return false;

         struct zp_cluster_load cl = {.load = intr};
         if (nir_intrinsic_infos[intr->intrinsic].num_srcs >= 2 &&
             zp_index_is_zero_when_oob(NULL,
                                       nir_get_scalar(intr->src[1].ssa, 0),
                                       cm->mux.valid, cm->mux.valid_want_true)) {
            nir_scalar idx_s = nir_scalar_resolved(intr->src[1].ssa, 0);
            cl.idx_bcsel = nir_def_as_alu(idx_s.def);
            cl.raw_idx = nir_scalar_chase_alu_src(
               idx_s, cm->mux.valid_want_true ? 1 : 2);
         }
         util_dynarray_append(&cm->loads, cl);
         any = true;
         continue;
      }

      if (ui->type == nir_instr_type_alu) {
         nir_alu_instr *add = nir_instr_as_alu(ui);
         if (add->op != nir_op_iadd || add->def.bit_size != 64 ||
             add->def.num_components != 1)
            return false;

         nir_scalar off_s = {0};
         if (add->src[0].src.ssa == ptr_def && add->src[1].src.ssa != ptr_def) {
            off_s = nir_scalar_chase_alu_src(nir_get_scalar(&add->def, 0), 1);
         } else if (add->src[1].src.ssa == ptr_def &&
                    add->src[0].src.ssa != ptr_def) {
            off_s = nir_scalar_chase_alu_src(nir_get_scalar(&add->def, 0), 0);
         } else {
            return false;
         }

         bool add_has_load = false;
         nir_foreach_use_including_if(au, &add->def) {
            if (nir_src_is_if(au))
               return false;
            nir_instr *aui = nir_src_use_instr(au);
            if (aui->block != block || !zp_is_readonly_reorderable_load(aui))
               return false;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(aui);
            if (au != &intr->src[0])
               return false;

            struct zp_cluster_load cl = {
               .load = intr,
               .addr_add = add,
               .addr_off = off_s,
            };
            if (nir_intrinsic_infos[intr->intrinsic].num_srcs >= 2 &&
                zp_index_is_zero_when_oob(
                   NULL, nir_get_scalar(intr->src[1].ssa, 0), cm->mux.valid,
                   cm->mux.valid_want_true)) {
               nir_scalar idx_s = nir_scalar_resolved(intr->src[1].ssa, 0);
               cl.idx_bcsel = nir_def_as_alu(idx_s.def);
               cl.raw_idx = nir_scalar_chase_alu_src(
                  idx_s, cm->mux.valid_want_true ? 1 : 2);
            }
            util_dynarray_append(&cm->loads, cl);
            add_has_load = true;
            any = true;
         }
         if (!add_has_load)
            return false;
         continue;
      }

      return false;
   }

   return any;
}

static bool
zp_pos_lookup(struct hash_table *pos_map, const nir_instr *instr,
              uint32_t *pos_out)
{
   struct hash_entry *e = _mesa_hash_table_search(pos_map, instr);
   if (!e)
      return false;
   *pos_out = (uint32_t)((uintptr_t)e->data - 1u);
   return true;
}

struct zp_before_ctx {
   nir_block *block;
   struct hash_table *pos_map;
   uint32_t anchor_pos;
   bool *in_loads;
   bool *in_slow;
   bool *in_hoist;
   bool *needed_before_if;
   struct util_dynarray *before_wl;
   bool failed;
};

static bool
zp_mark_before_def(struct zp_before_ctx *c, nir_def *def)
{
   nir_instr *di = nir_def_instr(def);
   if (di->block != c->block)
      return true;

   uint32_t dp = 0;
   if (!zp_pos_lookup(c->pos_map, di, &dp))
      return true;

   if (c->in_loads[dp]) {
      c->failed = true;
      return false;
   }
   if (c->needed_before_if[dp])
      return true;

   c->needed_before_if[dp] = true;
   c->in_slow[dp] = false;

   if (dp >= c->anchor_pos) {
      if (di->type != nir_instr_type_alu &&
          di->type != nir_instr_type_load_const) {
         c->failed = true;
         return false;
      }
      c->in_hoist[dp] = true;
   }

   util_dynarray_append(c->before_wl, dp);
   return true;
}

static bool
zp_before_src_cb(nir_src *src, void *data)
{
   struct zp_before_ctx *c = data;
   return zp_mark_before_def(c, src->ssa);
}

static bool
zp_slow_src_cb(nir_src *src, void *data)
{
   struct zp_before_ctx *c = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block != c->block)
      return true;

   uint32_t dp = 0;
   if (!zp_pos_lookup(c->pos_map, di, &dp))
      return true;

   if (c->in_loads[dp]) {
      c->failed = true;
      return false;
   }
   if (c->in_slow[dp])
      return true;

   return zp_mark_before_def(c, src->ssa);
}

struct zp_live_set {
   unsigned count;
   uint32_t ids[];
};

struct zp_pressure_state {
   nir_function_impl *impl;
   void *mem_ctx;
   nir_def **defs;
   unsigned *canonical;
   unsigned cap;
   unsigned ssa_alloc;
   struct hash_table *live_out_overrides;
   bool valid;
};

static inline unsigned
zp_canon(const struct zp_pressure_state *ps, unsigned idx)
{
   return idx < ps->cap ? ps->canonical[idx] : idx;
}

static bool
zp_grow_pressure_state(struct zp_pressure_state *ps, unsigned need_idx)
{
   if (need_idx < ps->cap) {
      if (need_idx + 1u > ps->ssa_alloc)
         ps->ssa_alloc = need_idx + 1u;
      return true;
   }

   const unsigned old_cap = ps->cap;
   const unsigned new_cap = MAX2(old_cap ? old_cap * 2u : 64u, need_idx + 1u);
   nir_def **new_defs = reralloc(ps->mem_ctx, ps->defs, nir_def *, new_cap);
   if (!new_defs)
      return false;
   ps->defs = new_defs;
   unsigned *new_canon =
      reralloc(ps->mem_ctx, ps->canonical, unsigned, new_cap);
   if (!new_canon)
      return false;
   ps->canonical = new_canon;

   memset(&ps->defs[old_cap], 0, (new_cap - old_cap) * sizeof(nir_def *));
   for (unsigned i = old_cap; i < new_cap; ++i)
      ps->canonical[i] = i;
   ps->cap = new_cap;
   if (need_idx + 1u > ps->ssa_alloc)
      ps->ssa_alloc = need_idx + 1u;
   return true;
}

static bool
zp_register_def(struct zp_pressure_state *ps, nir_def *def, unsigned canon_idx)
{
   if (!def)
      return true;
   if (!zp_grow_pressure_state(ps, def->index))
      return false;
   ps->defs[def->index] = def;
   ps->canonical[def->index] = canon_idx;
   return true;
}

static unsigned
zp_def_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return 0;

   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16u));
}

struct zp_live_walk {
   const struct zp_pressure_state *ps;
   BITSET_WORD *live;
   const BITSET_WORD *skip_defs;
   unsigned ssa_alloc;
   unsigned halves;
};

static bool
zp_walk_src(nir_src *src, void *data)
{
   struct zp_live_walk *walk = data;
   const unsigned idx = zp_canon(walk->ps, src->ssa->index);
   if (idx >= walk->ssa_alloc)
      return true;
   if (walk->skip_defs && BITSET_TEST(walk->skip_defs, idx))
      return true;
   if (!BITSET_TEST(walk->live, idx)) {
      BITSET_SET(walk->live, idx);
      walk->halves += zp_def_halves(src->ssa);
   }
   return true;
}

static bool
zp_walk_src_bits_only(nir_src *src, void *data)
{
   struct zp_live_walk *walk = data;
   const unsigned idx = zp_canon(walk->ps, src->ssa->index);
   if (idx < walk->ssa_alloc)
      BITSET_SET(walk->live, idx);
   return true;
}

static void
zp_seed_block_live_out(const struct zp_pressure_state *ps, nir_block *block,
                       BITSET_WORD *live, const BITSET_WORD *skip_defs,
                       unsigned *halves_out)
{
   const unsigned ssa_alloc = ps->ssa_alloc;
   struct hash_entry *e =
      ps->live_out_overrides
         ? _mesa_hash_table_search(ps->live_out_overrides, block)
         : NULL;
   if (e) {
      const struct zp_live_set *ls = e->data;
      for (unsigned k = 0; k < ls->count; ++k) {
         const unsigned i = zp_canon(ps, ls->ids[k]);
         if (i < ssa_alloc && ps->defs[i] &&
             (!skip_defs || !BITSET_TEST(skip_defs, i)) &&
             !BITSET_TEST(live, i)) {
            BITSET_SET(live, i);
            if (halves_out)
               *halves_out += zp_def_halves(ps->defs[i]);
         }
      }
      return;
   }

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, raw_i) {
      const unsigned i = zp_canon(ps, raw_i);
      if (i < ssa_alloc && ps->defs[i] &&
          (!skip_defs || !BITSET_TEST(skip_defs, i)) &&
          !BITSET_TEST(live, i)) {
         BITSET_SET(live, i);
         if (halves_out)
            *halves_out += zp_def_halves(ps->defs[i]);
      }
   }
}

static bool
zp_store_live_out_override(struct zp_pressure_state *ps, nir_block *block,
                           const BITSET_WORD *live, unsigned words)
{
   unsigned cnt = 0;
   for (unsigned w = 0; w < words; ++w)
      cnt += util_bitcount(live[w]);

   struct zp_live_set *ls =
      ralloc_size(ps->mem_ctx, sizeof(*ls) + (size_t)cnt * sizeof(uint32_t));
   if (!ls)
      return false;
   ls->count = cnt;
   unsigned pos = 0;
   unsigned i;
   BITSET_FOREACH_SET(i, live, words * BITSET_WORDBITS)
      ls->ids[pos++] = i;
   assert(pos == cnt);
   _mesa_hash_table_insert(ps->live_out_overrides, block, ls);
   return true;
}

static void
zp_walk_block_rev_bits(const struct zp_pressure_state *ps, nir_block *block,
                       BITSET_WORD *live)
{
   struct zp_live_walk walk = {
      .ps = ps,
      .live = live,
      .ssa_alloc = ps->ssa_alloc,
   };
   nir_if *nif = nir_block_get_following_if(block);
   if (nif)
      zp_walk_src_bits_only(&nif->condition, &walk);

   nir_foreach_instr_reverse(instr, block) {
      const nir_def *def = nir_instr_def(instr);
      if (def) {
         const unsigned di = zp_canon(ps, def->index);
         if (di < ps->ssa_alloc)
            BITSET_CLEAR(live, di);
      }
      if (instr->type != nir_instr_type_phi)
         nir_foreach_src(instr, zp_walk_src_bits_only, &walk);
   }
}

static bool
zp_ensure_pressure_state(struct zp_pressure_state *ps)
{
   if (ps->valid)
      return true;

   if (!ps->mem_ctx)
      return false;

   /* nir_live_defs_impl() sizes its block worklist from impl->num_blocks and
    * indexes it by block->index, so block indices must be valid before
    * computing liveness (especially in NDEBUG builds or after an earlier
    * collapse splits a block and invalidates metadata). */
   nir_metadata_require(ps->impl,
                        nir_metadata_block_index | nir_metadata_live_defs);
   const unsigned ssa_alloc = ps->impl->ssa_alloc;
   if (!ssa_alloc)
      return false;

   ralloc_free(ps->defs);
   ralloc_free(ps->canonical);
   ps->defs = rzalloc_array(ps->mem_ctx, nir_def *, ssa_alloc);
   ps->canonical = ralloc_array(ps->mem_ctx, unsigned, ssa_alloc);
   if (!ps->defs || !ps->canonical) {
      ps->ssa_alloc = 0;
      ps->cap = 0;
      return false;
   }
   for (unsigned i = 0; i < ssa_alloc; ++i)
      ps->canonical[i] = i;
   ps->cap = ssa_alloc;
   ps->ssa_alloc = ssa_alloc;
   if (!ps->live_out_overrides)
      ps->live_out_overrides = _mesa_pointer_hash_table_create(ps->mem_ctx);
   else
      _mesa_hash_table_clear(ps->live_out_overrides, NULL);

   nir_foreach_block(block, ps->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < ssa_alloc)
            ps->defs[def->index] = def;
      }
   }

   ps->valid = true;
   return true;
}

static bool
zp_cluster_pressure_ok(struct zp_pressure_state *ps, nir_block *block,
                       nir_instr **instrs, uint32_t n_instrs,
                       uint32_t anchor_pos, uint32_t min_span,
                       uint32_t max_span, const bool *in_loads,
                       const bool *in_slow, const bool *in_hoist,
                       struct zp_cluster_load **ordered_loads,
                       uint32_t total_loads, void *mem_ctx)
{
   if (!zp_ensure_pressure_state(ps))
      return true;

   const unsigned ssa_alloc = ps->ssa_alloc;
   const unsigned words = BITSET_WORDS(ssa_alloc);
   BITSET_WORD *live = rzalloc_array(mem_ctx, BITSET_WORD, words);
   BITSET_WORD *load_defs = rzalloc_array(mem_ctx, BITSET_WORD, words);
   BITSET_WORD *cluster_defs = rzalloc_array(mem_ctx, BITSET_WORD, words);
   if (!live || !load_defs || !cluster_defs) {
      ralloc_free(live);
      ralloc_free(load_defs);
      ralloc_free(cluster_defs);
      return true;
   }

   /* Scalarized merge PHIs hold all cluster loads simultaneously out of the
    * fast/slow diamond; account for vector padding on the widest load as well. */
   unsigned phi_halves = 0;
   unsigned max_vec_pad = 0;
   for (uint32_t i = 0; i < total_loads; ++i) {
      const nir_def *ldef = &ordered_loads[i]->load->def;
      const unsigned scalar_h =
         ldef->num_components * DIV_ROUND_UP(ldef->bit_size, 16u);
      const unsigned vec_h = zp_def_halves(ldef);
      phi_halves += scalar_h;
      if (vec_h > scalar_h)
         max_vec_pad = MAX2(max_vec_pad, vec_h - scalar_h);
      const unsigned ci = zp_canon(ps, ldef->index);
      if (ci < ssa_alloc) {
         BITSET_SET(load_defs, ci);
         BITSET_SET(cluster_defs, ci);
      }
   }
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (!in_slow[p])
         continue;
      const nir_def *def = nir_instr_def(instrs[p]);
      if (def) {
         const unsigned ci = zp_canon(ps, def->index);
         if (ci < ssa_alloc)
            BITSET_SET(cluster_defs, ci);
      }
   }

   /* Walk 1: original live register-half peak across [min_span, max_span]. */
   struct zp_live_walk walk = {
      .ps = ps,
      .live = live,
      .skip_defs = NULL,
      .ssa_alloc = ssa_alloc,
      .halves = 0,
   };
   zp_seed_block_live_out(ps, block, live, NULL, &walk.halves);
   nir_if *nif = nir_block_get_following_if(block);
   if (nif)
      zp_walk_src(&nif->condition, &walk);

   unsigned orig_span_peak = (max_span >= n_instrs) ? walk.halves : 0;
   for (uint32_t p = n_instrs; p-- > min_span;) {
      if (instrs[p]->type != nir_instr_type_phi)
         nir_foreach_src(instrs[p], zp_walk_src, &walk);
      if (p < max_span)
         orig_span_peak = MAX2(orig_span_peak, walk.halves);

      const nir_def *def = nir_instr_def(instrs[p]);
      if (def) {
         const unsigned ci = zp_canon(ps, def->index);
         if (ci < ssa_alloc && BITSET_TEST(live, ci)) {
            BITSET_CLEAR(live, ci);
            walk.halves -= zp_def_halves(def);
         }
      }
   }

   /* Walk 2: exact live halves carried past the split into post_block,
    * excluding the cluster's own loads (counted in phi_halves). */
   memset(live, 0, words * sizeof(BITSET_WORD));
   walk.halves = 0;
   walk.skip_defs = load_defs;
   zp_seed_block_live_out(ps, block, live, load_defs, &walk.halves);
   if (nif)
      zp_walk_src(&nif->condition, &walk);

   for (uint32_t p = n_instrs; p-- > anchor_pos;) {
      if (in_loads[p] || in_slow[p] || in_hoist[p])
         continue;
      if (instrs[p]->type != nir_instr_type_phi)
         nir_foreach_src(instrs[p], zp_walk_src, &walk);

      const nir_def *def = nir_instr_def(instrs[p]);
      if (def) {
         const unsigned ci = zp_canon(ps, def->index);
         if (ci < ssa_alloc && BITSET_TEST(live, ci)) {
            BITSET_CLEAR(live, ci);
            walk.halves -= zp_def_halves(def);
         }
      }
   }
   const unsigned live_into_post = walk.halves;

   /* Include pre-split operands consumed inside the diamond (live until the
    * last load in the slow arm). */
   walk.skip_defs = cluster_defs;
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (in_loads[p] || in_slow[p])
         nir_foreach_src(instrs[p], zp_walk_src, &walk);
   }
   const unsigned live_into_diamond = walk.halves;

   /* At the end of the slow arm, live_into_post values, all cluster PHI
    * results, vector load padding, and at least one 64-bit mux pointer (4h)
    * coexist simultaneously. */
   const unsigned new_diamond_peak =
      MAX2(live_into_diamond, live_into_post + phi_halves + max_vec_pad + 4u);

   /* Collapsing saves only zero-page pointer mux ALU instructions without
    * removing any loads. Allow it freely while live pressure stays inside the
    * full-occupancy register tier; above that tier, only collapse when doing
    * so does not raise the span's live-register peak. */
   const unsigned max_occ_regs =
      agx_occupancy_for_register_count(0).max_registers;

   const bool ok =
      new_diamond_peak <= max_occ_regs || new_diamond_peak <= orig_span_peak;
   ralloc_free(live);
   ralloc_free(load_defs);
   ralloc_free(cluster_defs);
   return ok;
}

static bool
zp_try_collapse_group(nir_shader *shader, struct zp_pressure_state *pstate,
                      nir_block *block, nir_instr **instrs,
                      uint32_t n_instrs, uint32_t first_non_phi_pos,
                      struct hash_table *pos_map,
                      struct zp_cluster_mux *muxes, uint32_t *group_idxs,
                      uint32_t group_count, void *mem_ctx,
                      nir_block **before_out)
{
   const struct zp_cluster_key *key = &muxes[group_idxs[0]].key;
   const uint32_t min_muxes =
      key->is_const ? ZP_CONST_MIN_MUXES : ZP_DYN_MIN_MUXES;
   const uint32_t max_loads =
      key->is_const ? ZP_CONST_MAX_LOADS : ZP_DYN_MAX_LOADS;
   const uint32_t max_cluster_ins =
      key->is_const ? ZP_CONST_MAX_CLUSTER_INS : ZP_DYN_MAX_CLUSTER_INS;

   /* Count distinct offsets and compute c_max. */
   uint32_t distinct = 0;
   uint32_t c_max = 0;
   uint32_t total_loads = 0;
   for (uint32_t i = 0; i < group_count; ++i) {
      const struct zp_cluster_mux *cm = &muxes[group_idxs[i]];
      c_max = MAX2(c_max, cm->offset_c);
      total_loads +=
         util_dynarray_num_elements(&cm->loads, struct zp_cluster_load);

      bool dup = false;
      for (uint32_t j = 0; j < i; ++j) {
         if (muxes[group_idxs[j]].offset_c == cm->offset_c) {
            dup = true;
            break;
         }
      }
      if (!dup)
         distinct++;
   }

   if (distinct < min_muxes || c_max == UINT32_MAX || total_loads == 0 ||
       total_loads > max_loads)
      return false;

   if (zp_already_guarded_in_else(block, key, c_max))
      return false;

   bool *in_loads = rzalloc_array(mem_ctx, bool, n_instrs);
   bool *in_slow = rzalloc_array(mem_ctx, bool, n_instrs);
   bool *in_hoist = rzalloc_array(mem_ctx, bool, n_instrs);
   bool *needed_before_if = rzalloc_array(mem_ctx, bool, n_instrs);
   struct zp_cluster_load **load_by_pos =
      rzalloc_array(mem_ctx, struct zp_cluster_load *, n_instrs);
   if (!in_loads || !in_slow || !in_hoist || !needed_before_if || !load_by_pos)
      return false;

   /* Mark loads and slow-arm mux ALU instructions (keep load_const before
    * the split so shared constants always dominate both arms). */
   for (uint32_t i = 0; i < group_count; ++i) {
      struct zp_cluster_mux *cm = &muxes[group_idxs[i]];
      uint32_t p = 0;
      if (zp_pos_lookup(pos_map, &cm->mux.ptr_alu->instr, &p))
         in_slow[p] = true;
      if (cm->mux.is_split) {
         if (zp_pos_lookup(pos_map, &cm->mux.lo_alu->instr, &p))
            in_slow[p] = true;
         if (zp_pos_lookup(pos_map, &cm->mux.hi_alu->instr, &p))
            in_slow[p] = true;
      }
      if (cm->valid_instr && zp_pos_lookup(pos_map, cm->valid_instr, &p))
         in_slow[p] = true;
      if (cm->lhs_instr && zp_pos_lookup(pos_map, cm->lhs_instr, &p))
         in_slow[p] = true;
      if (cm->rhs_usub_instr && zp_pos_lookup(pos_map, cm->rhs_usub_instr, &p))
         in_slow[p] = true;

      util_dynarray_foreach(&cm->loads, struct zp_cluster_load, cl) {
         if (!zp_pos_lookup(pos_map, &cl->load->instr, &p) || in_loads[p])
            return false;
         in_loads[p] = true;
         load_by_pos[p] = cl;
         if (cl->addr_add &&
             zp_pos_lookup(pos_map, &cl->addr_add->instr, &p))
            in_slow[p] = true;
         if (cl->idx_bcsel &&
             zp_pos_lookup(pos_map, &cl->idx_bcsel->instr, &p))
            in_slow[p] = true;
      }
   }

   /* Find earliest consumer of any cluster load inside `block`. */
   const uint32_t max_anchor_pos =
      (n_instrs > 0 && instrs[n_instrs - 1]->type == nir_instr_type_jump)
         ? (n_instrs - 1u)
         : n_instrs;
   uint32_t first_consumer_pos = max_anchor_pos;
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (!in_loads[p])
         continue;
      nir_def *ldef = nir_instr_def(instrs[p]);
      nir_foreach_use_including_if(u, ldef) {
         if (nir_src_is_if(u))
            continue;
         nir_instr *ui = nir_src_use_instr(u);
         uint32_t up = 0;
         if (ui->block == block && zp_pos_lookup(pos_map, ui, &up))
            first_consumer_pos = MIN2(first_consumer_pos, up);
      }
   }

   const uint32_t anchor_pos = first_consumer_pos;
   if (anchor_pos < first_non_phi_pos)
      return false;

   /* Unified dominance & escape closure:
    * - Every operand of the guard, fast-arm base, fast-arm loads, escaping
    *   instructions, and non-slow operands of `in_slow U in_loads` must be
    *   defined before `nif` (`needed_before_if`, disjoint from `in_slow`).
    * - Any `needed_before_if` instruction at `p >= anchor_pos` must be pure
    *   (ALU or load_const) and is hoisted to before `anchor_instr`. */
   struct util_dynarray before_wl = UTIL_DYNARRAY_INIT;
   struct zp_before_ctx bctx = {
      .block = block,
      .pos_map = pos_map,
      .anchor_pos = anchor_pos,
      .in_loads = in_loads,
      .in_slow = in_slow,
      .in_hoist = in_hoist,
      .needed_before_if = needed_before_if,
      .before_wl = &before_wl,
      .failed = false,
   };

   if (key->is_split) {
      zp_mark_before_def(&bctx, key->base_lo.def);
      zp_mark_before_def(&bctx, key->base_hi.def);
   } else {
      zp_mark_before_def(&bctx, key->base64);
   }
   zp_mark_before_def(&bctx, key->limit.def);
   if (!key->is_const) {
      zp_mark_before_def(&bctx, key->dyn_src0.def);
      if (key->dyn_kind == ZP_DYN_MUL)
         zp_mark_before_def(&bctx, key->dyn_src1.def);
   }

   for (uint32_t p = 0; p < n_instrs && !bctx.failed; ++p) {
      if (!in_loads[p])
         continue;
      struct zp_cluster_load *cl = load_by_pos[p];
      if (cl->addr_add)
         zp_mark_before_def(&bctx, cl->addr_off.def);
      if (cl->idx_bcsel)
         zp_mark_before_def(&bctx, cl->raw_idx.def);
      const unsigned num_srcs = nir_intrinsic_infos[cl->load->intrinsic].num_srcs;
      for (unsigned k = 1; k < num_srcs; ++k) {
         if (k == 1 && cl->idx_bcsel)
            continue;
         zp_mark_before_def(&bctx, cl->load->src[k].ssa);
      }
   }

   bool changed = true;
   while (changed && !bctx.failed) {
      changed = false;

      while (!bctx.failed &&
             util_dynarray_num_elements(&before_wl, uint32_t) > 0) {
         const uint32_t wp = util_dynarray_pop(&before_wl, uint32_t);
         nir_foreach_src(instrs[wp], zp_before_src_cb, &bctx);
      }
      if (bctx.failed)
         break;

      for (uint32_t p = 0; p < n_instrs && !bctx.failed; ++p) {
         if (!in_slow[p])
            continue;
         nir_def *def = nir_instr_def(instrs[p]);
         if (!def)
            continue;
         bool escapes = false;
         nir_foreach_use_including_if(u, def) {
            if (nir_src_is_if(u)) {
               escapes = true;
               break;
            }
            nir_instr *ui = nir_src_use_instr(u);
            uint32_t up = 0;
            if (ui->block != block || !zp_pos_lookup(pos_map, ui, &up) ||
                (!in_slow[up] && !in_loads[up])) {
               escapes = true;
               break;
            }
         }
         if (escapes) {
            zp_mark_before_def(&bctx, def);
            changed = true;
         }
      }

      if (!changed && !bctx.failed) {
         for (uint32_t p = 0; p < n_instrs && !bctx.failed; ++p) {
            if (!in_slow[p] && !in_loads[p])
               continue;
            const unsigned prev_wl =
               util_dynarray_num_elements(&before_wl, uint32_t);
            nir_foreach_src(instrs[p], zp_slow_src_cb, &bctx);
            if (util_dynarray_num_elements(&before_wl, uint32_t) > prev_wl)
               changed = true;
         }
      }
   }
   util_dynarray_fini(&before_wl);

   if (bctx.failed)
      return false;

   /* Verify every pointer mux remains slow-only and cluster size is bounded. */
   for (uint32_t i = 0; i < group_count; ++i) {
      const struct zp_cluster_mux *cm = &muxes[group_idxs[i]];
      uint32_t p = 0;
      if (!zp_pos_lookup(pos_map, &cm->mux.ptr_alu->instr, &p) || !in_slow[p])
         return false;
      if (cm->mux.is_split) {
         if (!zp_pos_lookup(pos_map, &cm->mux.lo_alu->instr, &p) ||
             !in_slow[p] ||
             !zp_pos_lookup(pos_map, &cm->mux.hi_alu->instr, &p) ||
             !in_slow[p])
            return false;
      }
   }

   uint32_t cluster_ins = 0;
   uint32_t min_moved_pos = n_instrs;
   uint32_t max_moved_pos = 0;
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (in_slow[p] || in_loads[p]) {
         cluster_ins++;
         min_moved_pos = MIN2(min_moved_pos, p);
         max_moved_pos = MAX2(max_moved_pos, p);
      } else if (in_hoist[p]) {
         min_moved_pos = MIN2(min_moved_pos, p);
         max_moved_pos = MAX2(max_moved_pos, p);
      }
   }
   if (cluster_ins > max_cluster_ins || min_moved_pos >= n_instrs)
      return false;

   /* Do not move any cluster or hoisted instruction across a barrier or
    * lane-stopping instruction. */
   const uint32_t min_span = MIN2(min_moved_pos, anchor_pos);
   const uint32_t max_span = MAX2(max_moved_pos + 1u, anchor_pos);
   for (uint32_t p = min_span; p < max_span && p < n_instrs; ++p) {
      if (zp_instr_is_barrier(instrs[p]) || zp_instr_may_stop_lanes(instrs[p]))
         return false;
   }

   /* Verify `anchor_instr` itself is not being moved. */
   if (anchor_pos < n_instrs &&
       (in_hoist[anchor_pos] || in_slow[anchor_pos] || in_loads[anchor_pos]))
      return false;

   /* Build ordered array of cluster loads for fast arm + phis. */
   struct zp_cluster_load **ordered_loads =
      rzalloc_array(mem_ctx, struct zp_cluster_load *, total_loads);
   nir_def **fast_defs = rzalloc_array(mem_ctx, nir_def *, total_loads);
   if (!ordered_loads || !fast_defs)
      return false;

   uint32_t load_idx = 0;
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (in_loads[p])
         ordered_loads[load_idx++] = load_by_pos[p];
   }
   assert(load_idx == total_loads);

   if (!zp_cluster_pressure_ok(pstate, block, instrs, n_instrs, anchor_pos,
                               min_span, max_span, in_loads, in_slow, in_hoist,
                               ordered_loads, total_loads, mem_ctx))
      return false;

   /* Capture block's exact canonical live-out before splitting so we can update
    * liveness locally for {before, then, else, post} instead of recomputing
    * global nir_live_defs_impl() on every collapsed cluster. */
   const unsigned orig_words =
      pstate->valid ? BITSET_WORDS(pstate->ssa_alloc) : 0;
   BITSET_WORD *orig_live_out =
      orig_words ? rzalloc_array(mem_ctx, BITSET_WORD, orig_words) : NULL;
   if (orig_live_out)
      zp_seed_block_live_out(pstate, block, orig_live_out, NULL, NULL);

   /* 1. Move any `in_hoist` instructions at/after `anchor_pos` to right before
    *    `anchor_instr` in original relative order. */
   nir_instr *anchor_instr = (anchor_pos < n_instrs) ? instrs[anchor_pos] : NULL;
   for (uint32_t p = anchor_pos; p < n_instrs; ++p) {
      if (in_hoist[p]) {
         nir_cursor dst = anchor_instr ? nir_before_instr(anchor_instr)
                                       : nir_after_block(block);
         nir_instr_move(dst, instrs[p]);
      }
   }

   /* 2. Emit the single cluster guard `all_ok` right before `anchor_instr`. */
   nir_builder b = nir_builder_at(anchor_instr ? nir_before_instr(anchor_instr)
                                               : nir_after_block(block));
   nir_def *lim_def = nir_channel(&b, key->limit.def, key->limit.comp);
   nir_def *cond = NULL;
   if (key->is_const) {
      cond = nir_ult(&b, nir_imm_int(&b, c_max), lim_def);
   } else {
      nir_def *base_idx = NULL;
      if (key->dyn_kind == ZP_DYN_MUL) {
         nir_def *d0 = nir_channel(&b, key->dyn_src0.def, key->dyn_src0.comp);
         nir_def *d1 = nir_channel(&b, key->dyn_src1.def, key->dyn_src1.comp);
         base_idx = nir_imul(&b, d0, d1);
      } else {
         base_idx = nir_channel(&b, key->dyn_src0.def, key->dyn_src0.comp);
      }
      nir_def *adj_lim =
         c_max ? nir_usub_sat(&b, lim_def, nir_imm_int(&b, c_max)) : lim_def;
      cond = nir_ult(&b, base_idx, adj_lim);
   }

   /* 3. Split `block` at `b.cursor` with `if (cond) { fast } else { slow }`. */
   nir_if *nif = nir_push_if(&b, cond);
   nir_pop_if(&b, nif);

   nir_block *before_block =
      nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);
   nir_block *post_block =
      nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   /* 4. Populate fast arm (`then_block`) with direct loads from `base`. */
   nir_builder bt = nir_builder_at(nir_before_block(then_block));
   nir_def *direct_base =
      key->is_split
         ? nir_pack_64_2x32_split(
              &bt, nir_channel(&bt, key->base_lo.def, key->base_lo.comp),
              nir_channel(&bt, key->base_hi.def, key->base_hi.comp))
         : key->base64;

   for (uint32_t i = 0; i < total_loads; ++i) {
      struct zp_cluster_load *cl = ordered_loads[i];
      nir_intrinsic_instr *fast_intr =
         nir_instr_as_intrinsic(nir_instr_clone(shader, &cl->load->instr));
      if (nir_intrinsic_has_access(fast_intr)) {
         nir_intrinsic_set_access(
            fast_intr, nir_intrinsic_access(fast_intr) & ~ACCESS_CAN_SPECULATE);
      }

      nir_def *fast_addr = direct_base;
      if (cl->addr_add) {
         nir_def *off_def =
            nir_channel(&bt, cl->addr_off.def, cl->addr_off.comp);
         fast_addr = nir_iadd(&bt, direct_base, off_def);
      }

      nir_def *fast_idx = NULL;
      if (cl->idx_bcsel)
         fast_idx = nir_channel(&bt, cl->raw_idx.def, cl->raw_idx.comp);

      fast_intr->src[0] = nir_src_for_ssa(fast_addr);
      if (fast_idx)
         fast_intr->src[1] = nir_src_for_ssa(fast_idx);
      nir_builder_instr_insert(&bt, &fast_intr->instr);

      fast_defs[i] = &fast_intr->def;
   }

   /* 5. Move original slow-only muxes and loads into `else_block` in exact
    *    original relative order. */
   for (uint32_t p = 0; p < n_instrs; ++p) {
      if (in_slow[p] || in_loads[p])
         nir_instr_move(nir_after_block(else_block), instrs[p]);
   }

   /* 6. Join fast and slow load results via phis in `post_block`. */
   nir_phi_instr **phis =
      rzalloc_array(mem_ctx, nir_phi_instr *, total_loads);
   for (uint32_t i = 0; i < total_loads; ++i) {
      nir_intrinsic_instr *orig_load = ordered_loads[i]->load;
      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def, orig_load->def.num_components,
                   orig_load->def.bit_size);
      nir_def_rewrite_uses(&orig_load->def, &phi->def);
      nir_phi_instr_add_src(phi, then_block, fast_defs[i]);
      nir_phi_instr_add_src(phi, else_block, &orig_load->def);
      nir_instr_insert(nir_before_block(post_block), &phi->instr);
      if (phis)
         phis[i] = phi;
   }

   /* Update pressure-state liveness locally for the four split blocks. Every
    * other block's live-out is unchanged up to replacing orig_load->def with
    * phi->def (which share the same canonical index and register width). */
   bool local_live_ok = orig_live_out && phis && pstate->valid;
   if (local_live_ok) {
      nir_foreach_instr(instr, before_block) {
         nir_def *def = nir_instr_def(instr);
         if (def && (def->index >= pstate->cap || !pstate->defs[def->index])) {
            if (!zp_register_def(pstate, def, def->index)) {
               local_live_ok = false;
               break;
            }
         }
      }
   }
   if (local_live_ok) {
      nir_foreach_instr(instr, then_block) {
         nir_def *def = nir_instr_def(instr);
         if (def && !zp_register_def(pstate, def, def->index)) {
            local_live_ok = false;
            break;
         }
      }
   }
   if (local_live_ok) {
      for (uint32_t i = 0; i < total_loads; ++i) {
         const unsigned canon =
            zp_canon(pstate, ordered_loads[i]->load->def.index);
         if (!zp_register_def(pstate, &phis[i]->def, canon)) {
            local_live_ok = false;
            break;
         }
      }
   }
   if (local_live_ok) {
      const unsigned new_words = BITSET_WORDS(pstate->ssa_alloc);
      BITSET_WORD *post_live = rzalloc_array(mem_ctx, BITSET_WORD, new_words);
      BITSET_WORD *then_live = rzalloc_array(mem_ctx, BITSET_WORD, new_words);
      BITSET_WORD *else_live = rzalloc_array(mem_ctx, BITSET_WORD, new_words);
      if (!post_live || !then_live || !else_live) {
         local_live_ok = false;
      } else {
         memcpy(post_live, orig_live_out, orig_words * sizeof(BITSET_WORD));
         local_live_ok &=
            zp_store_live_out_override(pstate, post_block, post_live, new_words);
         zp_walk_block_rev_bits(pstate, post_block, post_live);

         memcpy(then_live, post_live, new_words * sizeof(BITSET_WORD));
         memcpy(else_live, post_live, new_words * sizeof(BITSET_WORD));
         for (uint32_t i = 0; i < total_loads; ++i) {
            const unsigned fidx = zp_canon(pstate, fast_defs[i]->index);
            if (fidx < pstate->ssa_alloc)
               BITSET_SET(then_live, fidx);
            const unsigned sidx =
               zp_canon(pstate, ordered_loads[i]->load->def.index);
            if (sidx < pstate->ssa_alloc)
               BITSET_SET(else_live, sidx);
         }
         local_live_ok &=
            zp_store_live_out_override(pstate, then_block, then_live, new_words);
         local_live_ok &=
            zp_store_live_out_override(pstate, else_block, else_live, new_words);
         zp_walk_block_rev_bits(pstate, then_block, then_live);
         zp_walk_block_rev_bits(pstate, else_block, else_live);

         for (unsigned w = 0; w < new_words; ++w)
            then_live[w] |= else_live[w];
         local_live_ok &=
            zp_store_live_out_override(pstate, before_block, then_live, new_words);
      }
   }

   if (!local_live_ok) {
      nir_progress(true, pstate->impl, nir_metadata_none);
      pstate->valid = false;
   }
   *before_out = before_block;
   return true;
}

static bool
zp_collapse_one_cluster_in_block(nir_shader *shader,
                                 struct zp_pressure_state *pstate,
                                 nir_block *block, nir_block **before_out)
{
   uint32_t n_instrs = 0;
   uint32_t first_non_phi_pos = 0;
   bool seen_non_phi = false;
   nir_foreach_instr(instr, block) {
      if (!seen_non_phi && instr->type != nir_instr_type_phi) {
         first_non_phi_pos = n_instrs;
         seen_non_phi = true;
      }
      n_instrs++;
   }
   if (!seen_non_phi)
      first_non_phi_pos = n_instrs;
   if (n_instrs < 4)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   nir_instr **instrs = rzalloc_array(mem_ctx, nir_instr *, n_instrs);
   struct hash_table *pos_map = _mesa_pointer_hash_table_create(mem_ctx);
   if (!instrs || !pos_map) {
      ralloc_free(mem_ctx);
      return false;
   }

   uint32_t idx = 0;
   nir_foreach_instr(instr, block) {
      instrs[idx] = instr;
      _mesa_hash_table_insert(pos_map, instr, (void *)(uintptr_t)(idx + 1u));
      idx++;
   }

   struct util_dynarray muxes;
   util_dynarray_init(&muxes, mem_ctx);

   for (uint32_t p = first_non_phi_pos; p < n_instrs; ++p) {
      nir_instr *instr = instrs[p];
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size != 64 || alu->def.num_components != 1)
         continue;
      if (alu->op != nir_op_bcsel && alu->op != nir_op_pack_64_2x32_split)
         continue;

      struct zp_mux_info mux;
      if (!zp_match_mux(NULL, nir_get_scalar(&alu->def, 0), &mux))
         continue;
      if (mux.is_split &&
          (mux.lo_alu->instr.block != block ||
           mux.hi_alu->instr.block != block))
         continue;

      struct zp_cluster_key key = {
         .is_split = mux.is_split,
         .base64 = mux.base64,
         .base_lo = mux.base_lo,
         .base_hi = mux.base_hi,
      };
      uint32_t c = 0;
      nir_instr *valid_ins = NULL, *lhs_ins = NULL, *rhs_ins = NULL;
      if (!zp_parse_cluster_bound(mux.valid, mux.valid_want_true, &key, &c,
                                  &valid_ins, &lhs_ins, &rhs_ins))
         continue;

      struct zp_cluster_mux cm = {
         .mux = mux,
         .key = key,
         .offset_c = c,
         .valid_instr =
            (valid_ins && valid_ins->block == block) ? valid_ins : NULL,
         .lhs_instr = (lhs_ins && lhs_ins->block == block) ? lhs_ins : NULL,
         .rhs_usub_instr =
            (rhs_ins && rhs_ins->block == block) ? rhs_ins : NULL,
      };
      util_dynarray_init(&cm.loads, mem_ctx);

      if (!zp_gather_mux_loads(block, &cm))
         continue;

      util_dynarray_append(&muxes, cm);
   }

   const uint32_t num_muxes =
      util_dynarray_num_elements(&muxes, struct zp_cluster_mux);
   if (num_muxes < ZP_DYN_MIN_MUXES) {
      ralloc_free(mem_ctx);
      return false;
   }

   struct zp_cluster_mux *mux_arr = util_dynarray_begin(&muxes);
   bool *visited = rzalloc_array(mem_ctx, bool, num_muxes);
   uint32_t *group_idxs = rzalloc_array(mem_ctx, uint32_t, num_muxes);
   bool split = false;

   if (visited && group_idxs) {
      for (uint32_t i = 0; i < num_muxes; ++i) {
         if (visited[i])
            continue;
         uint32_t gcount = 0;
         group_idxs[gcount++] = i;
         visited[i] = true;
         for (uint32_t j = i + 1; j < num_muxes; ++j) {
            if (visited[j])
               continue;
            if (zp_cluster_key_equal(&mux_arr[i].key, &mux_arr[j].key)) {
               group_idxs[gcount++] = j;
               visited[j] = true;
            }
         }

         const uint32_t min_needed =
            mux_arr[i].key.is_const ? ZP_CONST_MIN_MUXES : ZP_DYN_MIN_MUXES;
         if (gcount < min_needed)
            continue;

         if (zp_try_collapse_group(shader, pstate, block, instrs, n_instrs,
                                   first_non_phi_pos, pos_map, mux_arr,
                                   group_idxs, gcount, mem_ctx, before_out)) {
            split = true;
            break;
         }
      }
   }

   ralloc_free(mem_ctx);
   return split;
}

static bool
zp_collapse_clusters_in_cf_list(nir_shader *shader,
                                struct zp_pressure_state *pstate,
                                struct exec_list *cf_list)
{
   if (exec_list_is_empty(cf_list))
      return false;

   bool progress = false;

   for (nir_cf_node *node = exec_node_data(nir_cf_node,
                                           exec_list_get_head_raw(cf_list),
                                           node);
        node && !exec_node_is_tail_sentinel(&node->node);) {
      if (node->type == nir_cf_node_block) {
         nir_block *cur = nir_cf_node_as_block(node);
         nir_block *before = NULL;
         while (zp_collapse_one_cluster_in_block(shader, pstate, cur,
                                                 &before)) {
            progress = true;
            cur = before;
         }
         node = nir_cf_node_next(&cur->cf_node);
         if (!node)
            break;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            zp_collapse_clusters_in_cf_list(shader, pstate, &nif->then_list);
         progress |=
            zp_collapse_clusters_in_cf_list(shader, pstate, &nif->else_list);
         node = nir_cf_node_next(node);
         if (!node)
            break;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            zp_collapse_clusters_in_cf_list(shader, pstate, &loop->body);
         if (nir_loop_has_continue_construct(loop)) {
            progress |= zp_collapse_clusters_in_cf_list(
               shader, pstate, &loop->continue_list);
         }
         node = nir_cf_node_next(node);
         if (!node)
            break;
      } else {
         node = nir_cf_node_next(node);
         if (!node)
            break;
      }
   }

   return progress;
}

bool
agx_nir_opt_ubo_zero_page_clusters(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }
      struct zp_pressure_state pstate = {
         .impl = impl,
         .mem_ctx = ralloc_context(NULL),
      };
      const bool collapsed =
         zp_collapse_clusters_in_cf_list(shader, &pstate, &impl->body);
      ralloc_free(pstate.mem_ctx);
      progress |= nir_progress(collapsed, impl,
                               collapsed ? nir_metadata_none
                                         : nir_metadata_all);
   }

   return progress;
}

bool
agx_nir_opt_ubo_zero_page(nir_shader *shader, bool soft_fault)
{
   bool progress = false;
   progress |= agx_nir_opt_ubo_zero_page_implication(shader, soft_fault);
   progress |= agx_nir_opt_ubo_zero_page_clusters(shader);
   return progress;
}
