/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "agx_nir_pressure.h"
#include "nir.h"

/*
 * Coarse dynamic buffer-bounds elimination across loops and multi-block struct
 * regions.
 *
 * Under VK_EXT_robustness2 (robustBufferAccess2), dynamically-indexed buffer
 * record reads (light records, shadow/cascade tables, culling structs) emit
 * per-field software bounds checks in three lowered forms that frequently
 * coexist for the same `(base_offset = X, buffer_size = S)`:
 *
 *   1. Remainder checks from agx_nir_share_bounds():
 *        bounds_agx(val, imm, usub_sat(S_k, X + x_c))   (imm >= 1)
 *      or direct dynamic checks:
 *        bounds_agx(val, X + c, S_k)
 *   2. Strict-lt scalar checks:
 *        bounds_lt_agx(val, X + c, S_k)
 *   3. Multi-component robust-per-element vector checks:
 *        cond = ult(X + c, S_k);  bcsel(cond, val.comp, 0)
 *
 * where `S_k = usub_sat(S, k)` (often hoisted into `@preamble` as separate
 * `load_preamble` slots for k in {0, 3, 7, 11}) and `X + c` is a chain of
 * `iadd`, `uadd_sat`, or `ior` with constant offsets.
 *
 * All three forms are implied true by a single unsigned comparison:
 *
 *    X < usub_sat(S, max_need_minus_1)
 *
 * Proof: If `X < usub_sat(S, M)` with `M >= c + k` (or `M >= k + x_c + imm - 1`
 * for `bounds_agx`), then `usub_sat(S, M) > 0`, so `S > M` and
 * `X + c <= X + M - k < S - k <= UINT32_MAX - k <= UINT32_MAX`.
 * Therefore:
 *  - No 32-bit `iadd(X, c)` wraps and no `uadd_sat(X, c)` saturates, so both
 *    evaluate to the exact mathematical sum `X + c`.
 *  - `ior(X, c) <= X + c` holds unconditionally for all unsigned integers.
 *  - `X + c < S - k = usub_sat(S, k)` (and `imm <= S - k - (X + x_c)` for
 *    `bounds_agx`), guaranteeing every matched check evaluates to in-bounds.
 *  - Moreover, on the fast path every `load_agx(ptr, iadd/uadd_sat(X, c))`
 *    with `c <= M` is proven non-wrapping, allowing `c` to fold into AGX3's
 *    immediate signed 16-bit byte offset.
 *
 * When `X < usub_sat(S, M)` is false (partial OOB, null descriptor `S == 0`,
 * or wrapping `X + c`), execution falls through to the exact original checks,
 * preserving bit-exact robustBufferAccess2 semantics for every input.
 */

#define COARSE_DYN_PREAMBLE_SLOTS       512u
#define COARSE_DYN_MAX_ROUNDS           16u
#define COARSE_DYN_MAX_VERSIONS         32u
#define COARSE_DYN_MAX_TOTAL_CLONED     2048u
#define COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_LOOP  12u
#define COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_FLAT  8u
#define COARSE_DYN_MAX_DIV_LIVE_OUTS_DIV_LOOP  8u
#define COARSE_DYN_MAX_DIV_LIVE_OUTS_GATHER    12u
#define COARSE_DYN_MAX_UNI_LIVE_OUTS_LOOP      64u
#define COARSE_DYN_MAX_UNI_LIVE_OUTS_FLAT      10u

#define COARSE_DYN_UNIFORM_LOOP_MAX_INS 384u
#define COARSE_DYN_UNIFORM_FLAT_MAX_INS 256u
#define COARSE_DYN_DIV_LOOP_MAX_INS     192u
#define COARSE_DYN_GATHER_MAX_SPAN_INS  48u
#define COARSE_DYN_GATHER_MAX_FEEDERS   8u
#define COARSE_DYN_GATHER_MAX_CHECKS    48u
#define COARSE_DYN_GATHER_MAX_BLK_INS   4096u
#define COARSE_DYN_WIN_MAX_PROBES_GROUP 32u
#define COARSE_DYN_WIN_MAX_PROBES_ROUND 128u
#define COARSE_DYN_GATHER_MAX_PROBES_GROUP 64u
#define COARSE_DYN_GATHER_MAX_PROBES_ROUND 256u
#define COARSE_DYN_FWD_WALK_MAX_INS     40u
#define COARSE_DYN_PRESSURE_RESERVE     24u

#define COARSE_DYN_UNIFORM_LOOP_MIN_SAV 5u
#define COARSE_DYN_UNIFORM_FLAT_MIN_SAV 8u
#define COARSE_DYN_DIV_LOOP_MIN_SAV     10u
#define COARSE_DYN_GATHER_MIN_SAV       10u

struct preamble_map {
   nir_function_impl *main_impl;
   nir_def *pre_def[COARSE_DYN_PREAMBLE_SLOTS];
   uint8_t pre_comp[COARSE_DYN_PREAMBLE_SLOTS];
   bool pre_occupied[COARSE_DYN_PREAMBLE_SLOTS];
   bool pre_ambiguous[COARSE_DYN_PREAMBLE_SLOTS];
   uint16_t pre_span_start[COARSE_DYN_PREAMBLE_SLOTS];
   uint16_t pre_span_end[COARSE_DYN_PREAMBLE_SLOTS];
};

enum check_kind {
   CHECK_BOUNDS_REM, /* bounds_agx(val, imm, usub_sat(S_k, X + x_c)) */
   CHECK_BOUNDS_IMM, /* bounds_agx(val, imm, rem) where rem = usub_sat(S, k) or raw */
   CHECK_BOUNDS_DIR, /* bounds_agx(val, X + c, S_k) */
   CHECK_BOUNDS_LT,  /* bounds_lt_agx(val, X + c, S_k) */
   CHECK_ULT_BCSEL,  /* ult(X + c, S_k) feeding bcsel(cond, val, 0) */
};

struct dyn_check {
   enum check_kind kind;
   nir_alu_instr *alu;
   nir_scalar x;
   nir_scalar size_canon; /* canonical base size (in main or @preamble) */
   nir_scalar size_rep;   /* available 32-bit scalar in main */
   uint32_t rep_k;        /* size_rep == usub_sat(size_canon, rep_k) */
   uint32_t need_minus_1; /* X < usub_sat(size_canon, need_minus_1) implies OK */
   nir_alu_instr *usub_rem; /* optional usub_sat(S_k, X + x_c) in main */
   nir_alu_instr *usub_k;   /* optional usub_sat(S, k) in main */
};

struct check_group {
   nir_scalar x;
   nir_scalar size_canon;
   struct util_dynarray checks; /* struct dyn_check */
};

struct span_candidate {
   struct check_group *group;
   struct dyn_check **checks;
   unsigned num_checks;
   unsigned order;
   uint32_t max_need_minus_1;

   nir_scalar size_rep;
   uint32_t rep_k;
   bool rep_is_preamble;
   bool rep_needs_remat;
   bool cond_uniform;
   bool in_loop;

   nir_cf_node *parent_cf;
   nir_cf_node *first_node;
   nir_cf_node *last_node;
   nir_instr *start_instr; /* non-NULL iff first_node is nir_block */
   nir_instr *end_instr;   /* non-NULL iff last_node is nir_block */
   nir_block *merge_block; /* non-NULL iff last_node is nir_if/nir_loop */

   unsigned span_instrs;
   unsigned saved_ops;
   unsigned live_outs;

   /* Pre-recorded block sets captured before any CF mutation in the round so
    * overlap checks never traverse mutated CF links. */
   struct util_dynarray touched_blocks; /* nir_block * */
   struct util_dynarray dep_blocks;     /* nir_block * */

   /* Optional single-block struct-load gather plan (applied only when this
    * candidate is chosen so rejected candidates leave the IR untouched). */
   bool has_gather;
   struct util_dynarray gather_instrs;  /* nir_instr * in original order */
};

static void
pmap_mark_ambiguous(struct preamble_map *pmap, unsigned lo, unsigned hi)
{
   unsigned cur_lo = lo;
   unsigned cur_hi = MIN2(hi, COARSE_DYN_PREAMBLE_SLOTS);
   for (unsigned i = lo; i < cur_hi; i++) {
      if (pmap->pre_occupied[i]) {
         cur_lo = MIN2(cur_lo, (unsigned)pmap->pre_span_start[i]);
         cur_hi = MAX2(cur_hi, (unsigned)pmap->pre_span_end[i]);
      }
   }
   cur_hi = MIN2(cur_hi, COARSE_DYN_PREAMBLE_SLOTS);
   for (unsigned i = cur_lo; i < cur_hi; i++) {
      pmap->pre_ambiguous[i] = true;
      pmap->pre_occupied[i] = true;
      pmap->pre_def[i] = NULL;
      pmap->pre_span_start[i] = cur_lo;
      pmap->pre_span_end[i] = cur_hi;
   }
}

static void
pmap_init(struct preamble_map *pmap, nir_function_impl *main_impl)
{
   memset(pmap, 0, sizeof(*pmap));
   pmap->main_impl = main_impl;

   if (!main_impl->preamble || !main_impl->preamble->impl)
      return;

   nir_foreach_block(block, main_impl->preamble->impl) {
      bool top_level = block->cf_node.parent->type == nir_cf_node_function;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;

         unsigned base = nir_intrinsic_base(intr);
         if (base >= COARSE_DYN_PREAMBLE_SLOTS)
            continue;
         nir_def *val = intr->src[0].ssa;
         unsigned stride = MAX2(1u, DIV_ROUND_UP(val->bit_size, 16u));
         unsigned halves = stride * val->num_components;
         unsigned end = MIN2(base + halves, COARSE_DYN_PREAMBLE_SLOTS);
         bool supported = (val->bit_size == 32) ||
                          ((val->bit_size == 1 || val->bit_size == 16 ||
                            val->bit_size == 64) &&
                           val->num_components == 1);

         if (!top_level || !supported) {
            pmap_mark_ambiguous(pmap, base, end);
            continue;
         }

         bool overlap = false;
         for (unsigned i = base; i < end; i++) {
            if (pmap->pre_ambiguous[i] || pmap->pre_occupied[i])
               overlap = true;
         }
         if (overlap) {
            pmap_mark_ambiguous(pmap, base, end);
            continue;
         }

         for (unsigned c = 0; c < val->num_components; c++) {
            unsigned slot = base + c * stride;
            if (slot + stride <= COARSE_DYN_PREAMBLE_SLOTS) {
               pmap->pre_def[slot] = val;
               pmap->pre_comp[slot] = c;
               for (unsigned h = slot; h < slot + stride; h++) {
                  pmap->pre_occupied[h] = true;
                  pmap->pre_span_start[h] = slot;
                  pmap->pre_span_end[h] = slot + stride;
               }
            } else if (slot < COARSE_DYN_PREAMBLE_SLOTS) {
               pmap_mark_ambiguous(pmap, slot, COARSE_DYN_PREAMBLE_SLOTS);
            }
         }
      }
   }
}

static bool
def_in_main(const struct preamble_map *pmap, const nir_def *def)
{
   nir_instr *instr = def ? nir_def_instr((nir_def *)def) : NULL;
   return instr && instr->block &&
          nir_cf_node_get_function(&instr->block->cf_node) == pmap->main_impl;
}

static bool
is_general_load_preamble(nir_def *def)
{
   if (!def)
      return false;
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
   return intr && intr->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_preamble_class(intr) == nir_preamble_class_general;
}

static nir_scalar
pmap_chase_preamble(nir_scalar s, const struct preamble_map *pmap)
{
   s = nir_scalar_chase_movs(s);
   if (def_in_main(pmap, s.def) && is_general_load_preamble(s.def)) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
      unsigned base = nir_intrinsic_base(intr);
      unsigned stride = MAX2(1u, DIV_ROUND_UP(s.def->bit_size, 16u));
      unsigned slot = base + s.comp * stride;
      if (slot + stride <= COARSE_DYN_PREAMBLE_SLOTS && pmap->pre_def[slot] &&
          pmap->pre_def[slot]->bit_size == s.def->bit_size) {
         bool clean = true;
         for (unsigned h = slot; h < slot + stride; h++) {
            if (pmap->pre_ambiguous[h]) {
               clean = false;
               break;
            }
         }
         if (clean) {
            return nir_scalar_chase_movs(
               nir_get_scalar(pmap->pre_def[slot], pmap->pre_comp[slot]));
         }
      }
   }
   return s;
}

/* Peel up to 4 constant-add/uadd_sat/ior steps from a 32-bit offset scalar.
 * When `allow_ior` is false (address folding), only exact `iadd`/`uadd_sat`
 * steps are peeled. */
static void
decompose_offset(nir_scalar s, bool allow_ior, nir_scalar *base_out,
                 uint32_t *c_out)
{
   nir_scalar cur = nir_scalar_chase_movs(s);
   uint64_t acc = 0;

   for (unsigned depth = 0; depth < 4; depth++) {
      if (cur.def->bit_size != 32 || !nir_scalar_is_alu(cur))
         break;
      nir_op op = nir_scalar_alu_op(cur);
      if (op != nir_op_iadd && op != nir_op_uadd_sat &&
          !(allow_ior && op == nir_op_ior))
         break;

      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 1));
      if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
         break;

      uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      nir_scalar other = nir_scalar_is_const(a) ? b : a;
      if (acc + k >= UINT32_MAX)
         break;
      acc += k;
      cur = other;
   }

   *base_out = cur;
   *c_out = (uint32_t)acc;
}

/* Decompose a 32-bit buffer size expression `s` in `main` into:
 *  - `rep_out`: highest available scalar in `main` after peeling `usub_sat(..., k)`
 *  - `canon_out`: canonical base scalar (possibly inside `@preamble`)
 *  - `total_k_out`: `s == usub_sat(canon_out, total_k_out)`
 *  - `rep_k_out`: `rep_out == usub_sat(canon_out, rep_k_out)`
 *  - `usub_k_out`: outermost `usub_sat(..., const)` in `main`, if any.
 */
static bool
decompose_size(nir_scalar s, const struct preamble_map *pmap,
               nir_scalar *canon_out, nir_scalar *rep_out,
               uint32_t *total_k_out, uint32_t *rep_k_out,
               nir_alu_instr **usub_k_out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;

   uint64_t main_k = 0;
   nir_scalar cur = s;
   nir_alu_instr *outer_usub = NULL;

   for (unsigned depth = 0; depth < 4; depth++) {
      if (!nir_scalar_is_alu(cur) || nir_scalar_alu_op(cur) != nir_op_usub_sat)
         break;
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 1));
      if (!nir_scalar_is_const(rhs))
         break;
      uint32_t k = (uint32_t)nir_scalar_as_uint(rhs);
      if (main_k + k >= UINT32_MAX)
         return false;
      if (!outer_usub)
         outer_usub = nir_instr_as_alu(nir_def_instr(cur.def));
      main_k += k;
      cur = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 0));
   }

   nir_scalar rep = cur;
   nir_scalar pre = pmap_chase_preamble(rep, pmap);
   uint64_t pre_k = 0;

   if (!nir_scalar_equal(pre, rep)) {
      cur = pre;
      for (unsigned depth = 0; depth < 4; depth++) {
         if (!nir_scalar_is_alu(cur) ||
             nir_scalar_alu_op(cur) != nir_op_usub_sat)
            break;
         nir_scalar rhs =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 1));
         if (!nir_scalar_is_const(rhs))
            break;
         uint32_t k = (uint32_t)nir_scalar_as_uint(rhs);
         if (main_k + pre_k + k >= UINT32_MAX)
            return false;
         pre_k += k;
         cur = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 0));
      }
   }

   if (nir_scalar_is_const(cur))
      return false;

   *canon_out = cur;
   *rep_out = rep;
   *total_k_out = (uint32_t)(main_k + pre_k);
   *rep_k_out = (uint32_t)pre_k;
   *usub_k_out = outer_usub;
   return true;
}

static bool
is_zero_fallback_bcsel(nir_src *use, nir_alu_instr **bcsel_out)
{
   if (nir_src_is_if(use))
      return false;
   nir_instr *instr = nir_src_use_instr(use);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel || use != &alu->src[0].src ||
       alu->def.num_components != 1)
      return false;
   nir_scalar s2 =
      nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   if (!nir_scalar_is_const(s2) || nir_scalar_as_uint(s2) != 0)
      return false;
   if (bcsel_out)
      *bcsel_out = alu;
   return true;
}

static bool
match_check_alu(nir_alu_instr *alu, const struct preamble_map *pmap,
                struct dyn_check *out)
{
   if (alu->def.num_components != 1)
      return false;

   memset(out, 0, sizeof(*out));
   out->alu = alu;

   if (alu->op == nir_op_bounds_agx && alu->def.bit_size == 32) {
      nir_scalar end =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      nir_scalar sz =
         nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
      if (end.def->bit_size != 32 || sz.def->bit_size != 32)
         return false;

      if (nir_scalar_is_const(end)) {
         uint32_t imm = (uint32_t)nir_scalar_as_uint(end);
         if (imm == 0)
            return false;

         if (nir_scalar_is_alu(sz) &&
             nir_scalar_alu_op(sz) == nir_op_usub_sat) {
            nir_scalar sz_lhs =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(sz, 0));
            nir_scalar sz_rhs =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(sz, 1));
            nir_scalar x;
            uint32_t x_c = 0;
            decompose_offset(sz_rhs, true, &x, &x_c);

            if (!nir_scalar_is_const(x)) {
               uint32_t total_k = 0, rep_k = 0;
               if (decompose_size(sz_lhs, pmap, &out->size_canon,
                                  &out->size_rep, &total_k, &rep_k,
                                  &out->usub_k)) {
                  uint64_t need_m1 = (uint64_t)total_k + x_c + (imm - 1u);
                  if (need_m1 < UINT32_MAX) {
                     out->kind = CHECK_BOUNDS_REM;
                     out->x = x;
                     out->rep_k = rep_k;
                     out->need_minus_1 = (uint32_t)need_m1;
                     out->usub_rem = nir_instr_as_alu(nir_def_instr(sz.def));
                     return true;
                  }
               }
               return false;
            }
         }

         /* Remainder-direct or constant-window bounds_agx(val, imm, rem)
          * where rem is a 32-bit remainder (e.g. loop phi or usub_sat(S, k)).
          * Guard: ult(max_need_minus_1 - rep_k, size_rep) <=>
          *        size_rep >= (max_need_minus_1 - rep_k) + 1. */
         uint32_t total_k = 0, rep_k = 0;
         if (!decompose_size(sz, pmap, &out->size_canon, &out->size_rep,
                             &total_k, &rep_k, &out->usub_k))
            return false;

         uint64_t need_m1 = (uint64_t)total_k + (imm - 1u);
         if (need_m1 >= UINT32_MAX)
            return false;

         out->kind = CHECK_BOUNDS_IMM;
         out->x = (nir_scalar){0};
         out->rep_k = rep_k;
         out->need_minus_1 = (uint32_t)need_m1;
         return true;
      }

      /* Direct dynamic bounds_agx(val, X + c, S_k). */
      nir_scalar x;
      uint32_t c = 0;
      decompose_offset(end, true, &x, &c);
      if (nir_scalar_is_const(x))
         return false;

      uint32_t total_k = 0, rep_k = 0;
      if (!decompose_size(sz, pmap, &out->size_canon, &out->size_rep, &total_k,
                          &rep_k, &out->usub_k))
         return false;

      uint64_t need_m1 = (uint64_t)total_k + (c > 0 ? c - 1u : 0u);
      if (need_m1 >= UINT32_MAX)
         return false;

      out->kind = CHECK_BOUNDS_DIR;
      out->x = x;
      out->rep_k = rep_k;
      out->need_minus_1 = (uint32_t)need_m1;
      return true;
   }

   if (alu->op == nir_op_bounds_lt_agx && alu->def.bit_size == 32) {
      nir_scalar off =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      nir_scalar sz =
         nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
      if (off.def->bit_size != 32 || sz.def->bit_size != 32)
         return false;

      nir_scalar x;
      uint32_t c = 0;
      decompose_offset(off, true, &x, &c);
      if (nir_scalar_is_const(x))
         return false;

      uint32_t total_k = 0, rep_k = 0;
      if (!decompose_size(sz, pmap, &out->size_canon, &out->size_rep, &total_k,
                          &rep_k, &out->usub_k))
         return false;

      uint64_t need_m1 = (uint64_t)total_k + c;
      if (need_m1 >= UINT32_MAX)
         return false;

      out->kind = CHECK_BOUNDS_LT;
      out->x = x;
      out->rep_k = rep_k;
      out->need_minus_1 = (uint32_t)need_m1;
      return true;
   }

   if (alu->op == nir_op_ult && alu->def.bit_size == 1) {
      unsigned num_bcsels = 0;
      nir_foreach_use_including_if(use, &alu->def) {
         if (is_zero_fallback_bcsel(use, NULL))
            num_bcsels++;
      }
      if (num_bcsels == 0)
         return false;

      nir_scalar off =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar sz =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (off.def->bit_size != 32 || sz.def->bit_size != 32)
         return false;

      nir_scalar x;
      uint32_t c = 0;
      decompose_offset(off, true, &x, &c);
      if (nir_scalar_is_const(x))
         return false;

      uint32_t total_k = 0, rep_k = 0;
      if (!decompose_size(sz, pmap, &out->size_canon, &out->size_rep, &total_k,
                          &rep_k, &out->usub_k))
         return false;

      uint64_t need_m1 = (uint64_t)total_k + c;
      if (need_m1 >= UINT32_MAX)
         return false;

      out->kind = CHECK_ULT_BCSEL;
      out->x = x;
      out->rep_k = rep_k;
      out->need_minus_1 = (uint32_t)need_m1;
      return true;
   }

   /* Remainder-comparison robust sub-32-bit bcsel checks:
    *   cond = uge(usub_sat(S_k, X + x_c), imm); bcsel(cond, val, 0)
    * (imm >= 1). Common for 16-bit buffer loads after agx_nir_share_bounds()
    * (which skips bounds_agx for non-32-bit loads). X < usub_sat(S, total_k +
    * x_c + imm - 1) implies S - total_k - (X + x_c) >= imm, so cond == true. */
   if (alu->op == nir_op_uge && alu->def.bit_size == 1) {
      unsigned num_bcsels = 0;
      nir_foreach_use_including_if(use, &alu->def) {
         if (is_zero_fallback_bcsel(use, NULL))
            num_bcsels++;
      }
      if (num_bcsels == 0)
         return false;

      nir_scalar lhs =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar rhs =
         nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32 ||
          !nir_scalar_is_const(rhs))
         return false;

      uint32_t imm = (uint32_t)nir_scalar_as_uint(rhs);
      if (imm == 0)
         return false;

      if (!nir_scalar_is_alu(lhs) ||
          nir_scalar_alu_op(lhs) != nir_op_usub_sat)
         return false;

      nir_scalar sz_lhs =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(lhs, 0));
      nir_scalar sz_rhs =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(lhs, 1));
      nir_scalar x;
      uint32_t x_c = 0;
      decompose_offset(sz_rhs, true, &x, &x_c);
      if (nir_scalar_is_const(x))
         return false;

      uint32_t total_k = 0, rep_k = 0;
      if (!decompose_size(sz_lhs, pmap, &out->size_canon, &out->size_rep,
                          &total_k, &rep_k, &out->usub_k))
         return false;

      uint64_t need_m1 = (uint64_t)total_k + x_c + (imm - 1u);
      if (need_m1 >= UINT32_MAX)
         return false;

      out->kind = CHECK_ULT_BCSEL;
      out->x = x;
      out->rep_k = rep_k;
      out->need_minus_1 = (uint32_t)need_m1;
      out->usub_rem = nir_instr_as_alu(nir_def_instr(lhs.def));
      return true;
   }

   return false;
}

static bool
preamble_scalar_slot(nir_scalar s, unsigned *slot_out)
{
   if (!is_general_load_preamble(s.def))
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
   unsigned stride = MAX2(1u, DIV_ROUND_UP(s.def->bit_size, 16u));
   *slot_out = nir_intrinsic_base(intr) + s.comp * stride;
   return true;
}

static bool
same_size_scalar(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_equal(a, b))
      return true;
   unsigned sa = 0, sb = 0;
   return a.def->bit_size == b.def->bit_size &&
          preamble_scalar_slot(a, &sa) && preamble_scalar_slot(b, &sb) &&
          sa == sb;
}

static uint32_t
group_hash(const void *key)
{
   const struct check_group *g = key;
   uint32_t h = g->x.def ? (_mesa_hash_pointer(g->x.def) ^ (g->x.comp * 31u))
                         : 0x9e3779b9u;
   unsigned slot = 0;
   if (preamble_scalar_slot(g->size_canon, &slot))
      return h ^ (slot * 2654435761u) ^ g->size_canon.def->bit_size;
   return h ^ (_mesa_hash_pointer(g->size_canon.def) * 7u) ^ g->size_canon.comp;
}

static bool
group_equal(const void *a, const void *b)
{
   const struct check_group *ga = a, *gb = b;
   bool x_eq = (!ga->x.def && !gb->x.def) ||
               (ga->x.def && gb->x.def && nir_scalar_equal(ga->x, gb->x));
   return x_eq && same_size_scalar(ga->size_canon, gb->size_canon);
}

static bool
node_inside_cf(const nir_cf_node *node, const nir_cf_node *ancestor)
{
   for (const nir_cf_node *cur = node; cur; cur = cur->parent) {
      if (cur == ancestor)
         return true;
   }
   return false;
}

static nir_loop *
enclosing_loop(const nir_cf_node *node)
{
   for (const nir_cf_node *cur = node->parent; cur; cur = cur->parent) {
      if (cur->type == nir_cf_node_loop)
         return nir_cf_node_as_loop((nir_cf_node *)cur);
   }
   return NULL;
}

static unsigned
cf_depth(const nir_cf_node *node)
{
   unsigned d = 0;
   for (const nir_cf_node *cur = node; cur; cur = cur->parent)
      d++;
   return d;
}

static nir_cf_node *
cf_lca(nir_cf_node *a, nir_cf_node *b)
{
   unsigned da = cf_depth(a);
   unsigned db = cf_depth(b);
   while (da > db) {
      a = a->parent;
      da--;
   }
   while (db > da) {
      b = b->parent;
      db--;
   }
   while (a != b) {
      a = a->parent;
      b = b->parent;
   }
   return a;
}

static struct exec_list *
cf_list_for_child(nir_cf_node *parent, nir_cf_node *child)
{
   switch (parent->type) {
   case nir_cf_node_function:
      return &nir_cf_node_as_function(parent)->body;
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(parent);
      foreach_list_typed(nir_cf_node, n, node, &loop->body) {
         if (n == child)
            return &loop->body;
      }
      return NULL;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(parent);
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child)
            return &nif->then_list;
      }
      foreach_list_typed(nir_cf_node, n, node, &nif->else_list) {
         if (n == child)
            return &nif->else_list;
      }
      return NULL;
   }
   default:
      return NULL;
   }
}

/* Return the direct child of `parent` containing `node`, or `node` if
 * `node->parent == parent`. */
static nir_cf_node *
lift_to_parent(nir_cf_node *node, nir_cf_node *parent)
{
   nir_cf_node *cur = node;
   while (cur && cur->parent != parent)
      cur = cur->parent;
   return cur;
}

static bool
instr_safe_for_clone(nir_instr *instr, bool cond_uniform,
                     nir_cf_node *span_parent, nir_cf_node *first_node,
                     nir_cf_node *last_node)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_deref:
      return true;

   case nir_instr_type_jump: {
      nir_jump_instr *j = nir_instr_as_jump(instr);
      if (j->type != nir_jump_break && j->type != nir_jump_continue)
         return false;
      /* A break/continue is safe only if its target loop is completely
       * contained strictly inside the span. */
      nir_loop *target = enclosing_loop(&instr->block->cf_node);
      if (!target)
         return false;
      nir_cf_node *top = lift_to_parent(&target->cf_node, span_parent);
      if (!top)
         return false;
      for (nir_cf_node *cur = first_node;; cur = nir_cf_node_next(cur)) {
         if (cur == top)
            return true;
         if (cur == last_node)
            break;
      }
      return false;
   }

   case nir_instr_type_tex:
      /* Never clone texture instructions into versioned fast/slow diamonds:
       * duplicating samples bloats code size and live-across-tex register
       * pressure, and under divergent guards would break implicit-LOD quad
       * derivatives. Per-block fallback can still version buffer clusters on
       * either side of a texture op. */
      return false;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_export_agx:
      case nir_intrinsic_store_zs_agx:
      case nir_intrinsic_store_output:
      case nir_intrinsic_store_per_vertex_output:
      /* AGX3 vertex output protocols (g17p_user_output_protocol /
       * g17p_position_protocol / early_vertex_outputs) forbid duplicating
       * static UVS stores across a versioned if/else. */
      case nir_intrinsic_store_uvs_agx:
      case nir_intrinsic_barrier:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
         return false;

      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ballot:
      case nir_intrinsic_vote_all:
      case nir_intrinsic_vote_any:
      case nir_intrinsic_vote_feq:
      case nir_intrinsic_vote_ieq:
      case nir_intrinsic_reduce:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_exclusive_scan:
      case nir_intrinsic_read_invocation:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_shuffle:
      case nir_intrinsic_shuffle_xor:
      case nir_intrinsic_shuffle_up:
      case nir_intrinsic_shuffle_down:
      case nir_intrinsic_quad_broadcast:
      case nir_intrinsic_quad_swap_horizontal:
      case nir_intrinsic_quad_swap_vertical:
      case nir_intrinsic_quad_swap_diagonal:
      case nir_intrinsic_quad_swizzle_amd:
      case nir_intrinsic_elect:
      case nir_intrinsic_first_invocation:
         return cond_uniform;

      default:
         if (!cond_uniform) {
            /* Under a divergent guard, require pure read-only/reorderable
             * intrinsics (no stores, atomics, or side-effecting ops). */
            if (!nir_intrinsic_can_reorder(intr))
               return false;
            if (nir_intrinsic_has_access(intr) &&
                (nir_intrinsic_access(intr) &
                 (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
               return false;
         }
         return true;
      }
   }

   default:
      return false;
   }
}

static bool
instr_in_span(const nir_instr *instr, const struct span_candidate *cand)
{
   nir_block *blk = instr->block;
   if (!blk)
      return false;

   if (cand->first_node == cand->last_node &&
       cand->first_node->type == nir_cf_node_block) {
      if (blk != nir_cf_node_as_block(cand->first_node))
         return false;
      return instr->index >= cand->start_instr->index &&
             instr->index <= cand->end_instr->index;
   }

   if (cand->first_node->type == nir_cf_node_block &&
       blk == nir_cf_node_as_block(cand->first_node))
      return instr->index >= cand->start_instr->index;

   if (cand->last_node->type == nir_cf_node_block &&
       blk == nir_cf_node_as_block(cand->last_node))
      return instr->index <= cand->end_instr->index;

   if (cand->merge_block && blk == cand->merge_block)
      return instr->type == nir_instr_type_phi;

   nir_cf_node *top = lift_to_parent(&blk->cf_node, cand->parent_cf);
   if (!top)
      return false;
   for (nir_cf_node *cur = cand->first_node;; cur = nir_cf_node_next(cur)) {
      if (cur == top)
         return true;
      if (cur == cand->last_node)
         break;
   }
   return false;
}

static bool
src_outside_span(const nir_src *src, const struct span_candidate *cand)
{
   if (nir_src_is_if(src)) {
      nir_if *nif = nir_src_use_if(src);
      nir_cf_node *top = lift_to_parent(&nif->cf_node, cand->parent_cf);
      if (!top)
         return true;
      for (nir_cf_node *cur = cand->first_node;; cur = nir_cf_node_next(cur)) {
         if (cur == top)
            return false;
         if (cur == cand->last_node)
            break;
      }
      return true;
   }
   return !instr_in_span(nir_src_use_instr(src), cand);
}

static bool
src_outside_cf_node(const nir_src *src, const nir_cf_node *cf)
{
   if (nir_src_is_if(src))
      return !node_inside_cf(&nir_src_use_if(src)->cf_node, cf);
   nir_instr *instr = nir_src_use_instr(src);
   return !instr->block || !node_inside_cf(&instr->block->cf_node, cf);
}

static bool
def_used_outside_span_tail(nir_def *def, const struct span_candidate *cand,
                           unsigned start_idx)
{
   if (!def)
      return false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) {
         if (src_outside_span(src, cand))
            return true;
         continue;
      }
      nir_instr *ui = nir_src_use_instr(src);
      if (cand->first_node->type == nir_cf_node_block &&
          ui->block == nir_cf_node_as_block(cand->first_node)) {
         if (ui->index < start_idx)
            return true;
         if (cand->first_node == cand->last_node &&
             ui->index > cand->end_instr->index)
            return true;
         continue;
      }
      if (src_outside_span(src, cand))
         return true;
   }
   return false;
}

/* Pull `start_instr` backward within `entry_block` to capture direct feeder
 * instructions (load_agx, iadd/uadd_sat/ior, usub_sat) of checks in
 * `entry_block`, strictly staying after `min_index` (phis, x, size_rep) and
 * never pulling instructions that have uses outside the span (which would add
 * unnecessary live-out phis and keep dead checks alive on the fast path). */
static nir_instr *
pull_start_back(nir_block *entry_block, nir_instr *first_check,
                bool has_min, unsigned min_index, struct dyn_check **checks,
                unsigned num_checks, bool cond_uniform,
                const struct span_candidate *cand)
{
   nir_instr *best = first_check;

   for (unsigned i = 0; i < num_checks; i++) {
      nir_alu_instr *alu = checks[i]->alu;
      if (alu->instr.block != entry_block)
         continue;

      /* Inspect operands up to depth 2 inside entry_block. */
      nir_def *work[8];
      unsigned nwork = 0;
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nsrcs && nwork < ARRAY_SIZE(work); s++)
         work[nwork++] = alu->src[s].src.ssa;

      for (unsigned w = 0; w < nwork; w++) {
         nir_instr *di = nir_def_instr(work[w]);
         if (di->block != entry_block || (has_min && di->index <= min_index) ||
             di->index >= best->index)
            continue;
         if (def_used_outside_span_tail(nir_instr_def(di), cand, di->index))
            continue;
         bool pullable = false;
         if (di->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(di)->op;
            if (op == nir_op_iadd || op == nir_op_uadd_sat || op == nir_op_ior ||
                op == nir_op_usub_sat || op == nir_op_mov) {
               pullable = true;
               if (nwork + 2 <= ARRAY_SIZE(work)) {
                  unsigned ns = nir_op_infos[op].num_inputs;
                  for (unsigned k = 0; k < ns && nwork < ARRAY_SIZE(work); k++)
                     work[nwork++] = nir_instr_as_alu(di)->src[k].src.ssa;
               }
            }
         } else if (di->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(di);
            if (intr->intrinsic == nir_intrinsic_load_agx ||
                intr->intrinsic == nir_intrinsic_load_constant_agx ||
                intr->intrinsic == nir_intrinsic_load_preamble) {
               pullable = true;
               if ((intr->intrinsic == nir_intrinsic_load_agx ||
                    intr->intrinsic == nir_intrinsic_load_constant_agx) &&
                   nwork < ARRAY_SIZE(work))
                  work[nwork++] = intr->src[1].ssa;
            }
         }
         if (pullable)
            best = di;
      }
   }

   /* Verify every instruction from `best` up to `first_check` is safe (and
    * avoid dragging a shared `usub_sat` with outside uses into the span). */
   for (nir_instr *cur = best; cur && cur != first_check;
        cur = nir_instr_next(cur)) {
      bool shared_usub =
         cur->type == nir_instr_type_alu &&
         nir_instr_as_alu(cur)->op == nir_op_usub_sat &&
         def_used_outside_span_tail(nir_instr_def(cur), cand, cur->index);
      if (shared_usub ||
          !instr_safe_for_clone(cur, cond_uniform, entry_block->cf_node.parent,
                                &entry_block->cf_node, &entry_block->cf_node)) {
         best = nir_instr_next(cur);
      }
   }

   return best;
}

static nir_scalar
peel_preamble_bool_cond(nir_scalar cond, const struct preamble_map *pmap)
{
   cond = pmap_chase_preamble(cond, pmap);
   if (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_ine) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      nir_scalar word = {0};
      if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0)
         word = b;
      else if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)
         word = a;
      if (word.def) {
         word = pmap_chase_preamble(word, pmap);
         if (nir_scalar_is_alu(word) &&
             (nir_scalar_alu_op(word) == nir_op_b2i32 ||
              nir_scalar_alu_op(word) == nir_op_b2i16)) {
            return nir_scalar_chase_movs(nir_scalar_chase_alu_src(word, 0));
         }
      }
   }
   return cond;
}

static bool
cond_has_coarse_guard_shape(nir_scalar cond, const struct preamble_map *pmap,
                            unsigned depth)
{
   if (depth > 8)
      return false;
   cond = peel_preamble_bool_cond(cond, pmap);
   if (!nir_scalar_is_alu(cond))
      return false;
   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_iand) {
      return cond_has_coarse_guard_shape(nir_scalar_chase_alu_src(cond, 0),
                                         pmap, depth + 1) ||
             cond_has_coarse_guard_shape(nir_scalar_chase_alu_src(cond, 1),
                                         pmap, depth + 1);
   }
   if (op == nir_op_ult) {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32)
         return false;
      return nir_scalar_is_const(lhs) ||
             (nir_scalar_is_alu(rhs) &&
              nir_scalar_alu_op(rhs) == nir_op_usub_sat &&
              nir_scalar_is_const(
                 nir_scalar_chase_movs(nir_scalar_chase_alu_src(rhs, 1))));
   }
   if (op == nir_op_uge) {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      return lhs.def->bit_size == 32 && rhs.def->bit_size == 32 &&
             nir_scalar_is_const(rhs);
   }
   return false;
}

static bool
guard_cond_implied_by(nir_scalar cond, nir_scalar x, nir_scalar size_canon,
                      uint32_t max_need_m1, const struct preamble_map *pmap,
                      unsigned depth)
{
   if (depth > 8)
      return false;
   cond = peel_preamble_bool_cond(cond, pmap);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_iand) {
      return guard_cond_implied_by(nir_scalar_chase_alu_src(cond, 0), x,
                                   size_canon, max_need_m1, pmap, depth + 1) &&
             guard_cond_implied_by(nir_scalar_chase_alu_src(cond, 1), x,
                                   size_canon, max_need_m1, pmap, depth + 1);
   }

   if (op == nir_op_ult) {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32)
         return false;

      nir_scalar gcanon, grep;
      uint32_t gtotal_k = 0, grep_k = 0;
      nir_alu_instr *gusub = NULL;
      if (!decompose_size(rhs, pmap, &gcanon, &grep, &gtotal_k, &grep_k,
                          &gusub) ||
          !same_size_scalar(gcanon, size_canon))
         return false;

      if (x.def) {
         nir_scalar gx;
         uint32_t gc = 0;
         decompose_offset(lhs, true, &gx, &gc);
         if (nir_scalar_is_const(gx) || !nir_scalar_equal(gx, x))
            return false;
         return (uint64_t)gc + gtotal_k <= max_need_m1;
      } else {
         if (!nir_scalar_is_const(lhs))
            return false;
         uint32_t imm = (uint32_t)nir_scalar_as_uint(lhs);
         return (uint64_t)imm + gtotal_k <= max_need_m1;
      }
   }

   if (op == nir_op_uge && !x.def) {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32 ||
          !nir_scalar_is_const(rhs))
         return false;

      nir_scalar gcanon, grep;
      uint32_t gtotal_k = 0, grep_k = 0;
      nir_alu_instr *gusub = NULL;
      if (!decompose_size(lhs, pmap, &gcanon, &grep, &gtotal_k, &grep_k,
                          &gusub) ||
          !same_size_scalar(gcanon, size_canon))
         return false;

      uint32_t imm = (uint32_t)nir_scalar_as_uint(rhs);
      if (imm == 0)
         return true;
      return (uint64_t)(imm - 1u) + gtotal_k <= max_need_m1;
   }

   return false;
}

static bool
is_coarse_guard_if(const nir_if *nif, const struct preamble_map *pmap,
                   const struct set *slow_ifs)
{
   if (slow_ifs && _mesa_set_search(slow_ifs, nif))
      return true;
   if (exec_list_is_empty(&nif->else_list))
      return false;
   if (nif->condition.ssa->num_components != 1 ||
       !cond_has_coarse_guard_shape(nir_get_scalar(nif->condition.ssa, 0), pmap,
                                    0))
      return false;

   /* Distinguish real coarse-bounds guards (e.g. from
    * agx_nir_opt_coarse_ubo_bounds or agx_nir_opt_ubo_zero_page_clusters)
    * from ordinary `if (c < x)` branches by checking that the else arm
    * actually contains a bounds check or a zero-fallback bcsel driven by ult. */
   foreach_list_typed(nir_cf_node, n, node, &nif->else_list) {
      nir_foreach_block_in_cf_node(blk, n) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bounds_agx || alu->op == nir_op_bounds_lt_agx)
               return true;
            if (alu->op == nir_op_ult) {
               nir_foreach_use(u, &alu->def) {
                  if (is_zero_fallback_bcsel(u, NULL))
                     return true;
               }
            }
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1) {
               nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa,
                                                   alu->src[0].swizzle[0]);
               nir_scalar s2 = nir_scalar_resolved(alu->src[2].src.ssa,
                                                   alu->src[2].swizzle[0]);
               if (nir_scalar_is_const(s2) && nir_scalar_as_uint(s2) == 0 &&
                   nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_ult)
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
span_contains_loop_cf(const nir_cf_node *node)
{
   if (node->type == nir_cf_node_loop)
      return true;
   if (node->type == nir_cf_node_if) {
      const nir_if *nif = nir_cf_node_as_if((nir_cf_node *)node);
      foreach_list_typed(nir_cf_node, c, node, &nif->then_list) {
         if (span_contains_loop_cf(c))
            return true;
      }
      foreach_list_typed(nir_cf_node, c, node, &nif->else_list) {
         if (span_contains_loop_cf(c))
            return true;
      }
   }
   return false;
}

static bool
span_contains_non_implied_coarse_guard_cf(nir_cf_node *node, nir_scalar x,
                                          nir_scalar size_canon,
                                          uint32_t max_need_m1,
                                          const struct preamble_map *pmap,
                                          const struct set *slow_ifs)
{
   if (node->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(node);
      if (is_coarse_guard_if(nif, pmap, slow_ifs)) {
         if (nif->condition.ssa->num_components != 1 ||
             !guard_cond_implied_by(nir_get_scalar(nif->condition.ssa, 0), x,
                                    size_canon, max_need_m1, pmap, 0))
            return true;
      }
      foreach_list_typed(nir_cf_node, c, node, &nif->then_list) {
         if (span_contains_non_implied_coarse_guard_cf(c, x, size_canon,
                                                       max_need_m1, pmap,
                                                       slow_ifs))
            return true;
      }
      foreach_list_typed(nir_cf_node, c, node, &nif->else_list) {
         if (span_contains_non_implied_coarse_guard_cf(c, x, size_canon,
                                                       max_need_m1, pmap,
                                                       slow_ifs))
            return true;
      }
   } else if (node->type == nir_cf_node_loop) {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, c, node, &loop->body) {
         if (span_contains_non_implied_coarse_guard_cf(c, x, size_canon,
                                                       max_need_m1, pmap,
                                                       slow_ifs))
            return true;
      }
   }
   return false;
}

static bool
is_any_bcsel_cond_use(nir_src *use, nir_alu_instr **bcsel_out)
{
   if (nir_src_is_if(use))
      return false;
   nir_instr *instr = nir_src_use_instr(use);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel || use != &alu->src[0].src ||
       alu->def.num_components != 1)
      return false;
   if (bcsel_out)
      *bcsel_out = alu;
   return true;
}

static bool
is_addr_load_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_agx || op == nir_intrinsic_load_constant_agx;
}

static bool
guard_cond_matches_size(nir_scalar cond, nir_scalar x, nir_scalar size_canon,
                        const struct preamble_map *pmap, unsigned depth)
{
   if (depth > 8)
      return false;
   cond = peel_preamble_bool_cond(cond, pmap);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_iand) {
      return guard_cond_matches_size(nir_scalar_chase_alu_src(cond, 0), x,
                                     size_canon, pmap, depth + 1) ||
             guard_cond_matches_size(nir_scalar_chase_alu_src(cond, 1), x,
                                     size_canon, pmap, depth + 1);
   }

   if (op != nir_op_ult && op != nir_op_uge)
      return false;

   nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32)
      return false;

   /* ult(off_or_const, size) vs uge(size, off_or_const). */
   nir_scalar off_s = (op == nir_op_ult) ? lhs : rhs;
   nir_scalar sz_s = (op == nir_op_ult) ? rhs : lhs;

   if (!x.def) {
      if (!nir_scalar_is_const(off_s))
         return false;
   } else {
      nir_scalar gx;
      uint32_t gc = 0;
      decompose_offset(off_s, true, &gx, &gc);
      if (!nir_scalar_equal(gx, x))
         return false;
   }

   nir_scalar gcanon, grep;
   uint32_t gtotal_k = 0, grep_k = 0;
   nir_alu_instr *gusub = NULL;
   return decompose_size(sz_s, pmap, &gcanon, &grep, &gtotal_k, &grep_k,
                         &gusub) &&
          same_size_scalar(gcanon, size_canon);
}

static bool
in_else_of_matching_guard(const nir_cf_node *node, nir_scalar x,
                          nir_scalar size_canon,
                          const struct preamble_map *pmap)
{
   for (const nir_cf_node *cur = node; cur && cur->parent; cur = cur->parent) {
      if (cur->parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(cur->parent);
      if (cf_list_for_child(&nif->cf_node, (nir_cf_node *)cur) != &nif->else_list)
         continue;
      if (nif->condition.ssa->num_components != 1)
         continue;
      if (guard_cond_matches_size(nir_get_scalar(nif->condition.ssa, 0), x,
                                  size_canon, pmap, 0))
         return true;
   }
   return false;
}

static bool
instr_safe_for_fwd_walk(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return is_general_load_preamble(nir_instr_def((nir_instr *)instr));
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size > 32)
         return false;
      /* Explicit allow-list of cheap pure scalar/vector reduction ALU ops;
       * transcendentals, division/modulo, bounds ops, and exotic ops are
       * never cloned into slow paths. */
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fsat:
      case nir_op_flrp:
      case nir_op_fdot2:
      case nir_op_fdot3:
      case nir_op_fdot4:
      case nir_op_fcsel:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_imul:
      case nir_op_imad:
      case nir_op_ineg:
      case nir_op_iabs:
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_umin:
      case nir_op_umax:
      case nir_op_uadd_sat:
      case nir_op_usub_sat:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_inot:
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr:
      case nir_op_bcsel:
      case nir_op_ilt:
      case nir_op_ige:
      case nir_op_ult:
      case nir_op_uge:
      case nir_op_ieq:
      case nir_op_ine:
      case nir_op_f2f16:
      case nir_op_f2f32:
      case nir_op_f2i32:
      case nir_op_f2u32:
      case nir_op_i2f32:
      case nir_op_u2f32:
      case nir_op_i2i16:
      case nir_op_i2i32:
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_b2f32:
      case nir_op_b2i32:
      case nir_op_b2i16:
      case nir_op_pack_32_2x16_split:
      case nir_op_unpack_32_2x16_split_x:
      case nir_op_unpack_32_2x16_split_y:
      case nir_op_pack_half_2x16_split:
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
is_gatherable_readonly_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_agx &&
       intr->intrinsic != nir_intrinsic_load_constant_agx)
      return false;
   enum gl_access_qualifier acc = nir_intrinsic_access(intr);
   const enum gl_access_qualifier req =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;
   const enum gl_access_qualifier forbid =
      ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC;
   return (acc & req) == req && !(acc & forbid);
}

static bool
instr_breaks_gather_epoch(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_deref:
      return false;
   case nir_instr_type_intrinsic:
      return !is_general_load_preamble(nir_instr_def((nir_instr *)instr)) &&
             !is_gatherable_readonly_load(instr);
   default:
      /* Barriers, stores, atomics, textures, jumps, calls, subgroup ops, and
       * non-speculatable/volatile/coherent loads all break the memory epoch. */
      return true;
   }
}

static bool
is_gatherable_addr_alu(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_uadd_sat:
   case nir_op_usub_sat:
   case nir_op_ior:
   case nir_op_iand:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_imadshl_agx:
   case nir_op_ubfe:
   case nir_op_ubitfield_extract:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_pack_64_2x32_split:
      return true;
   default:
      return false;
   }
}

struct pressure_walk_ctx {
   BITSET_WORD *live;
   const uint8_t *halves;
   unsigned ssa_alloc;
   unsigned live_halves;
};

static bool
pressure_gen_src(nir_src *src, void *data)
{
   struct pressure_walk_ctx *ctx = data;
   unsigned idx = src->ssa->index;
   if (idx < ctx->ssa_alloc && !BITSET_TEST(ctx->live, idx)) {
      BITSET_SET(ctx->live, idx);
      ctx->live_halves += ctx->halves[idx];
   }
   return true;
}

unsigned
agx_nir_pressure_block_order_peak(nir_block *block, nir_instr *const *order,
                                  unsigned count,
                                  const struct agx_nir_pressure_state *ps)
{
   if (!ps->ssa_alloc)
      return 0u;
   BITSET_WORD *live = ps->live;
   memset(live, 0, BITSET_WORDS(ps->ssa_alloc) * sizeof(BITSET_WORD));
   struct pressure_walk_ctx ctx = {
      .live = live,
      .halves = ps->halves,
      .ssa_alloc = ps->ssa_alloc,
      .live_halves = 0,
   };

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, idx) {
      if (idx < ps->ssa_alloc && !BITSET_TEST(live, idx)) {
         BITSET_SET(live, idx);
         ctx.live_halves += ps->halves[idx];
      }
   }

   nir_if *following_if = nir_block_get_following_if(block);
   if (following_if)
      pressure_gen_src(&following_if->condition, &ctx);

   unsigned peak = ctx.live_halves;

   for (unsigned i = count; i-- > 0;) {
      nir_instr *instr = order[i];
      if (instr->type == nir_instr_type_phi)
         continue;
      nir_foreach_src(instr, pressure_gen_src, &ctx);
      peak = MAX2(peak, ctx.live_halves);
      nir_def *def = nir_instr_def(instr);
      if (def && def->index < ps->ssa_alloc &&
          BITSET_TEST(live, def->index)) {
         BITSET_CLEAR(live, def->index);
         ctx.live_halves -= ps->halves[def->index];
      }
   }
   return peak;
}

void
agx_nir_pressure_ensure(struct agx_nir_pressure_state *ps,
                        nir_function_impl *impl, void *mem_ctx)
{
   if (ps->ready)
      return;
   ps->ready = true;
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_live_defs);

   ps->ssa_alloc = impl->ssa_alloc;
   ps->num_blocks = impl->num_blocks;
   if (!ps->ssa_alloc || !ps->num_blocks)
      return;

   ps->halves = rzalloc_array(mem_ctx, uint8_t, ps->ssa_alloc);
   ps->blk_peak = rzalloc_array(mem_ctx, uint16_t, ps->num_blocks);
   ps->live = BITSET_RZALLOC(mem_ctx, ps->ssa_alloc);

   /* Charge every SSA def in main (both divergent and unpromoted convergent
    * defs, since AGX stores all non-preamble main defs in the general GPR
    * file) except constants, undefs, and @load_preamble uniforms, matching
    * agx_nir_opt_preamble's live-register pressure model. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            continue;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_preamble)
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= ps->ssa_alloc)
            continue;
         unsigned h = def->bit_size == 1
                         ? 1u
                         : def->num_components * DIV_ROUND_UP(def->bit_size, 16u);
         ps->halves[def->index] = (uint8_t)MIN2(h, 255u);
      }
   }

   unsigned peak = 0;
   struct util_dynarray order;
   util_dynarray_init(&order, mem_ctx);
   nir_foreach_block(block, impl) {
      util_dynarray_clear(&order);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            util_dynarray_append(&order, instr);
      }
      unsigned bp = agx_nir_pressure_block_order_peak(
         block, order.data, util_dynarray_num_elements(&order, nir_instr *),
         ps);
      ps->blk_peak[block->index] = (uint16_t)MIN2(bp, UINT16_MAX);
      peak = MAX2(peak, bp);
   }
   util_dynarray_fini(&order);
   ps->shader_peak = peak;
}

bool
agx_nir_pressure_fits_occupancy(unsigned shader_peak, unsigned blk_peak_before,
                                unsigned blk_peak_after,
                                unsigned extra_guard_halves, unsigned max_regs)
{
   const unsigned reserve = COARSE_DYN_PRESSURE_RESERVE;
   const unsigned align = 8u;
   const unsigned limit = max_regs ? max_regs : 192u;
   const unsigned post_blk = blk_peak_after + extra_guard_halves;
   const unsigned post_peak = MAX2(shader_peak, post_blk);
   const unsigned post_demand = ALIGN_POT(post_peak + reserve, align);

   /* Never risk pushing the shader past the register file into spilling. */
   if (post_demand > limit)
      return false;

   /* Case 1: Entire shader remains comfortably at maximum AGX occupancy
    * (<= 104 half-regs = 1024 threads, below the first occupancy cliff). */
   if (post_demand <= 104u)
      return true;

   /* Case 2: Strictly non-peak block (`blk_peak_before < shader_peak`) with
    * >= 8 half-regs of headroom below another block's global peak, so this
    * block cannot raise global nr_gprs or drop an occupancy tier. We do not
    * accept NIR-order pressure drops inside a peak block, because AGX's
    * scheduler can already pack the original block below NIR order while
    * versioning pins live-out join phis across the coarse-guard diamond. */
   if (blk_peak_before < shader_peak && post_blk + 8u <= shader_peak)
      return true;

   /* Otherwise, this block sits at/near the shader's peak above the first
    * occupancy cliff, where AGX occupancy tiers are as narrow as 8 half-regs
    * (104/112, 128/136/144). Refuse versioning here. */
   return false;
}

static bool
def_used_outside_single_block_span(const nir_def *def, const nir_block *blk,
                                   unsigned start_idx, unsigned end_idx)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return true;
      nir_instr *ui = nir_src_use_instr(src);
      if (ui->block != blk || ui->index < start_idx || ui->index > end_idx)
         return true;
   }
   return false;
}

struct span_scratch {
   struct set *needed;
   struct set *foldable_adds;
   struct set *seen_usubs;
   struct set *guarded_defs;
   struct set *checked_defs;
};

static void
span_scratch_init(struct span_scratch *sc, void *mem_ctx)
{
   sc->needed = _mesa_pointer_set_create(mem_ctx);
   sc->foldable_adds = _mesa_pointer_set_create(mem_ctx);
   sc->seen_usubs = _mesa_pointer_set_create(mem_ctx);
   sc->guarded_defs = _mesa_pointer_set_create(mem_ctx);
   sc->checked_defs = _mesa_pointer_set_create(mem_ctx);
}

static bool
build_span_candidate(nir_function_impl *impl, struct check_group *group,
                     struct dyn_check **checks, unsigned num_checks,
                     bool fold_byte_offsets, const struct preamble_map *pmap,
                     const struct set *slow_ifs, unsigned max_regs,
                     struct agx_nir_pressure_state *ps,
                     struct span_scratch *scratch, void *mem_ctx,
                     struct span_candidate *out)
{
   if (num_checks < 2)
      return false;

   memset(out, 0, sizeof(*out));
   out->group = group;
   out->checks = checks;
   out->num_checks = num_checks;

   uint32_t max_need_m1 = 0;
   for (unsigned i = 0; i < num_checks; i++)
      max_need_m1 = MAX2(max_need_m1, checks[i]->need_minus_1);
   out->max_need_minus_1 = max_need_m1;

   /* Find LCA CF-node of all check blocks. */
   nir_cf_node *lca = &checks[0]->alu->instr.block->cf_node;
   for (unsigned i = 1; i < num_checks; i++)
      lca = cf_lca(lca, &checks[i]->alu->instr.block->cf_node);

   nir_cf_node *parent_cf = NULL;
   if (lca->type == nir_cf_node_block) {
      parent_cf = lca->parent;
   } else if (lca->type == nir_cf_node_if) {
      /* Checks may all lie inside the same arm of `lca`, or straddle both arms. */
      struct exec_list *arm0 =
         cf_list_for_child(lca, lift_to_parent(&checks[0]->alu->instr.block->cf_node, lca));
      bool same_arm = arm0 != NULL;
      for (unsigned i = 1; i < num_checks && same_arm; i++) {
         nir_cf_node *c =
            lift_to_parent(&checks[i]->alu->instr.block->cf_node, lca);
         if (cf_list_for_child(lca, c) != arm0)
            same_arm = false;
      }
      parent_cf = same_arm ? lca : lca->parent;
   } else {
      parent_cf = lca;
   }

   if (!parent_cf)
      return false;

   /* Determine first_node and last_node in `parent_cf`'s CF list. */
   nir_cf_node *first_node = NULL, *last_node = NULL;
   if (lca->type == nir_cf_node_block) {
      first_node = lca;
      last_node = lca;
   } else {
      nir_cf_node *first_child =
         lift_to_parent(&checks[0]->alu->instr.block->cf_node, parent_cf);
      if (!first_child)
         return false;
      struct exec_list *cf_list = cf_list_for_child(parent_cf, first_child);
      if (!cf_list)
         return false;

      _mesa_set_clear(scratch->needed, NULL);
      for (unsigned i = 0; i < num_checks; i++) {
         nir_cf_node *c =
            lift_to_parent(&checks[i]->alu->instr.block->cf_node, parent_cf);
         if (!c || cf_list_for_child(parent_cf, c) != cf_list)
            return false;
         _mesa_set_add(scratch->needed, c);
      }

      foreach_list_typed(nir_cf_node, n, node, cf_list) {
         if (_mesa_set_search(scratch->needed, n)) {
            if (!first_node)
               first_node = n;
            last_node = n;
         }
      }
      if (!first_node || !last_node)
         return false;
   }

   /* Never wrap a second coarse bounds guard around an unrelated or stronger
    * coarse guard, and never clone an entire nested loop into both arms of a
    * versioned guard (duplicating loop bodies inflates register pressure, CF
    * drains, and code size; checks inside the loop are handled independently).
    * Implied inner guards on the exact same (x, size_canon) are permitted
    * because apply_span_candidate() folds them to true on the fast path so
    * nir_opt_dead_cf() eliminates the redundant inner branch. */
   for (nir_cf_node *cur = first_node;; cur = nir_cf_node_next(cur)) {
      if (span_contains_loop_cf(cur) ||
          span_contains_non_implied_coarse_guard_cf(
             cur, group->x, group->size_canon, max_need_m1, pmap, slow_ifs))
         return false;
      if (cur == last_node)
         break;
   }

   /* Entry block where the guard will be inserted (must be dominated by X). */
   nir_block *entry_block = NULL;
   if (first_node->type == nir_cf_node_block) {
      entry_block = nir_cf_node_as_block(first_node);
   } else {
      nir_cf_node *prev = nir_cf_node_prev(first_node);
      if (!prev || prev->type != nir_cf_node_block)
         return false;
      entry_block = nir_cf_node_as_block(prev);
   }
   if (nir_block_is_unreachable(entry_block))
      return false;

   const bool has_x = group->x.def != NULL;
   nir_block *x_blk = has_x ? nir_def_block(group->x.def) : NULL;
   if (has_x && !nir_block_dominates(x_blk, entry_block))
      return false;

   /* Find earliest check in entry_block (if first_node is a block). */
   nir_instr *first_check_in_entry = NULL;
   if (first_node->type == nir_cf_node_block) {
      for (unsigned i = 0; i < num_checks; i++) {
         nir_instr *ci = &checks[i]->alu->instr;
         if (ci->block == entry_block &&
             (!first_check_in_entry || ci->index < first_check_in_entry->index))
            first_check_in_entry = ci;
      }
      if (!first_check_in_entry)
         return false;
   }

   /* Pick the best dominating `size_rep` with smallest `rep_k <= max_need_m1`.
    * `load_preamble` can always be rematerialized at the guard site if it does
    * not already dominate `entry_block` before `first_check_in_entry`. */
   bool found_rep = false;
   nir_scalar best_rep = {0};
   uint32_t best_rep_k = UINT32_MAX;
   bool best_rep_preamble = false;
   bool best_rep_needs_remat = false;

   for (unsigned i = 0; i < num_checks; i++) {
      if (checks[i]->rep_k > max_need_m1)
         continue;
      nir_scalar rep = checks[i]->size_rep;
      if (!rep.def)
         continue;
      bool is_pre = is_general_load_preamble(rep.def);
      nir_block *rblk = nir_def_block(rep.def);
      bool dom = nir_block_dominates(rblk, entry_block) &&
                 !(first_node->type == nir_cf_node_block &&
                   rblk == entry_block &&
                   nir_def_instr(rep.def)->index >=
                      first_check_in_entry->index);
      if (!dom && !is_pre)
         continue;
      bool needs_remat = !dom;
      if (!found_rep || checks[i]->rep_k < best_rep_k ||
          (checks[i]->rep_k == best_rep_k && !needs_remat &&
           best_rep_needs_remat) ||
          (checks[i]->rep_k == best_rep_k && needs_remat == best_rep_needs_remat &&
           is_pre && !best_rep_preamble)) {
         found_rep = true;
         best_rep = rep;
         best_rep_k = checks[i]->rep_k;
         best_rep_preamble = is_pre;
         best_rep_needs_remat = needs_remat;
      }
   }
   if (!found_rep)
      return false;

   const bool cond_uniform =
      (!has_x || !nir_def_is_divergent_at_use_block(group->x.def, entry_block)) &&
      (best_rep_preamble ||
       !nir_def_is_divergent_at_use_block(best_rep.def, entry_block));
   const bool in_loop = enclosing_loop(first_node) != NULL;

   /* Constant-offset / remainder-direct checks (CHECK_BOUNDS_IMM) outside
    * loops are already covered by agx_nir_opt_coarse_ubo_bounds; restrict
    * CHECK_BOUNDS_IMM to loops. Similarly, outside loops a one-shot guard
    * inside divergent control flow or on a divergent condition adds SIMT
    * branch/phi overhead without loop trip-count amplification, so require
    * truly convergent control flow for non-loop candidates. */
   if ((!has_x || !cond_uniform || entry_block->divergent) && !in_loop)
      return false;

   /* Compute end_instr / merge_block first so pull_start_back knows the exact
    * span extent when rejecting feeders with uses outside the span. */
   nir_instr *end_instr = NULL;
   nir_block *merge_block = NULL;
   if (last_node->type == nir_cf_node_block) {
      nir_block *end_blk = nir_cf_node_as_block(last_node);
      if (nir_block_is_unreachable(end_blk))
         return false;
      for (unsigned i = 0; i < num_checks; i++) {
         nir_instr *ci = &checks[i]->alu->instr;
         if (ci->block != end_blk)
            continue;
         if (!end_instr || ci->index > end_instr->index)
            end_instr = ci;
         if (checks[i]->kind == CHECK_ULT_BCSEL) {
            nir_foreach_use(u, &checks[i]->alu->def) {
               nir_alu_instr *bcsel = NULL;
               if (!is_any_bcsel_cond_use(u, &bcsel) ||
                   bcsel->instr.block != end_blk)
                  continue;
               if (bcsel->instr.index <= ci->index + 16 &&
                   bcsel->instr.index > end_instr->index)
                  end_instr = &bcsel->instr;

               /* Extend past immediate pack_64 + load_agx/load_constant_agx
                * consumers so the last load enters the guarded span instead of
                * leaking address/pointer phis across the branch. */
               nir_foreach_use(bu, &bcsel->def) {
                  nir_instr *bui = nir_src_use_instr(bu);
                  if (bui->block != end_blk || bui->index > ci->index + 24)
                     continue;
                  if (is_addr_load_intrinsic(bui)) {
                     if (bui->index > end_instr->index)
                        end_instr = bui;
                  } else if (bui->type == nir_instr_type_alu &&
                             nir_instr_as_alu(bui)->op ==
                                nir_op_pack_64_2x32_split) {
                     nir_alu_instr *pack = nir_instr_as_alu(bui);
                     if (pack->instr.index > end_instr->index)
                        end_instr = &pack->instr;
                     nir_foreach_use(pu, &pack->def) {
                        nir_instr *pui = nir_src_use_instr(pu);
                        if (pui->block == end_blk &&
                            pui->index <= ci->index + 24 &&
                            is_addr_load_intrinsic(pui) &&
                            pui->index > end_instr->index)
                           end_instr = pui;
                     }
                  }
               }
            }
         }
      }
      if (!end_instr || end_instr->type == nir_instr_type_jump)
         return false;
   } else {
      nir_cf_node *next = nir_cf_node_next(last_node);
      if (!next || next->type != nir_cf_node_block)
         return false;
      merge_block = nir_cf_node_as_block(next);
      if (nir_block_is_unreachable(merge_block))
         return false;
   }

   out->size_rep = best_rep;
   out->rep_k = best_rep_k;
   out->rep_is_preamble = best_rep_preamble;
   out->rep_needs_remat = best_rep_needs_remat;
   out->cond_uniform = cond_uniform;
   out->in_loop = in_loop;
   out->parent_cf = parent_cf;
   out->first_node = first_node;
   out->last_node = last_node;
   out->start_instr = first_check_in_entry;
   out->end_instr = end_instr;
   out->merge_block = merge_block;

   nir_instr *start_instr = NULL;
   if (first_node->type == nir_cf_node_block) {
      bool has_min = false;
      unsigned min_index = 0;
      nir_foreach_phi(phi, entry_block) {
         min_index = has_min ? MAX2(min_index, phi->instr.index) : phi->instr.index;
         has_min = true;
      }
      if (has_x && x_blk == entry_block) {
         unsigned xi = nir_def_instr(group->x.def)->index;
         min_index = has_min ? MAX2(min_index, xi) : xi;
         has_min = true;
      }
      if (!best_rep_needs_remat && nir_def_block(best_rep.def) == entry_block) {
         unsigned ri = nir_def_instr(best_rep.def)->index;
         min_index = has_min ? MAX2(min_index, ri) : ri;
         has_min = true;
      }
      if (has_min && first_check_in_entry->index <= min_index)
         return false;

      start_instr = pull_start_back(entry_block, first_check_in_entry, has_min,
                                    min_index, checks, num_checks,
                                    cond_uniform, out);
      if (!start_instr || (has_min && start_instr->index <= min_index) ||
          start_instr->type == nir_instr_type_phi)
         return false;
      if (first_node == last_node && end_instr->index < start_instr->index)
         return false;
   } else if (nir_block_ends_in_jump(entry_block)) {
      return false;
   }

   out->start_instr = start_instr;

   /* Walk every instruction inside the span: validate safety, count cloned
    * instructions, count live-outs, and tally foldable byte-offset adds. */
   const unsigned max_span_instrs =
      cond_uniform ? (in_loop ? COARSE_DYN_UNIFORM_LOOP_MAX_INS
                              : COARSE_DYN_UNIFORM_FLAT_MAX_INS)
                   : COARSE_DYN_DIV_LOOP_MAX_INS;
   const unsigned max_div_live_outs =
      cond_uniform ? (in_loop ? COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_LOOP
                              : COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_FLAT)
                   : COARSE_DYN_MAX_DIV_LIVE_OUTS_DIV_LOOP;
   const unsigned max_uni_live_outs =
      in_loop ? COARSE_DYN_MAX_UNI_LIVE_OUTS_LOOP
              : COARSE_DYN_MAX_UNI_LIVE_OUTS_FLAT;

   nir_block *exit_block =
      merge_block ? merge_block : nir_cf_node_as_block(last_node);
   unsigned span_instrs = 0;
   unsigned div_live_outs = 0;
   unsigned uni_live_outs = 0;
   struct set *foldable_adds = scratch->foldable_adds;
   _mesa_set_clear(foldable_adds, NULL);
   const bool single_block_span =
      first_node == last_node && first_node->type == nir_cf_node_block;
   bool exceeded_div_live_outs = false;

   for (nir_cf_node *cur = first_node;; cur = nir_cf_node_next(cur)) {
      nir_foreach_block_in_cf_node(blk, cur) {
         if (exec_list_is_empty(&blk->instr_list))
            continue;
         nir_instr *iter_start =
            (cur == first_node && first_node->type == nir_cf_node_block &&
             blk == entry_block)
               ? start_instr
               : nir_block_first_instr(blk);
         nir_instr *iter_end =
            (cur == last_node && last_node->type == nir_cf_node_block &&
             blk == nir_cf_node_as_block(last_node))
               ? end_instr
               : NULL;
         for (nir_instr *instr = iter_start; instr;
              instr = nir_instr_next(instr)) {
            if (!instr_safe_for_clone(instr, cond_uniform, parent_cf,
                                      first_node, last_node))
               return false;

            if (instr->type != nir_instr_type_load_const &&
                instr->type != nir_instr_type_undef) {
               if (++span_instrs > max_span_instrs)
                  return false;
            }

            nir_def *def = nir_instr_def(instr);
            if (def && instr->type != nir_instr_type_load_const &&
                instr->type != nir_instr_type_undef &&
                !is_general_load_preamble(def)) {
               bool is_live_out = false;
               nir_foreach_use_including_if(src, def) {
                  if (src_outside_span(src, out)) {
                     is_live_out = true;
                     break;
                  }
               }
               if (is_live_out) {
                  /* Never leak 64-bit address/pointer phis across a coarse
                   * bounds guard (keeps GPR pressure flat and rejects spans
                   * that cut before pointer-consuming loads). */
                  if (def->bit_size == 64 &&
                      instr->type == nir_instr_type_alu &&
                      (nir_instr_as_alu(instr)->op ==
                          nir_op_pack_64_2x32_split ||
                       nir_instr_as_alu(instr)->op == nir_op_bcsel))
                     return false;

                  unsigned weight =
                     DIV_ROUND_UP(def->bit_size, 32u) * def->num_components;
                  /* A value produced under a divergent guard or escaping an
                   * inner divergent-break loop joins at a divergent phi
                   * (occupying GPRs) even if the producer itself was convergent
                   * at its definition site. */
                  if (!cond_uniform ||
                      nir_def_is_divergent_at_use_block(def, exit_block)) {
                     div_live_outs += weight;
                     if (div_live_outs > max_div_live_outs) {
                        if (!single_block_span)
                           return false;
                        exceeded_div_live_outs = true;
                     }
                  } else {
                     uni_live_outs += weight;
                     if (uni_live_outs > max_uni_live_outs)
                        return false;
                  }
               }
            }

            if (fold_byte_offsets && has_x &&
                instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if ((intr->intrinsic == nir_intrinsic_load_agx ||
                    intr->intrinsic == nir_intrinsic_load_constant_agx) &&
                   nir_intrinsic_sign_extend(intr) == 0 &&
                   (nir_intrinsic_base(intr) &
                    ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) ==
                      AGX_NIR_MEMORY_INDEX_BYTES &&
                   intr->src[1].ssa->bit_size == 32 &&
                   intr->src[1].ssa->num_components == 1) {
                  nir_scalar base_s;
                  uint32_t c = 0;
                  decompose_offset(nir_get_scalar(intr->src[1].ssa, 0), false,
                                   &base_s, &c);
                  int16_t cur_off =
                     (int16_t)(nir_intrinsic_base(intr) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                  int64_t new_off = (int64_t)cur_off + (int64_t)c;
                  if (c > 0 && c <= max_need_m1 &&
                      new_off >= INT16_MIN && new_off <= INT16_MAX &&
                      nir_scalar_equal(base_s, group->x) &&
                      instr_in_span(nir_def_instr(intr->src[1].ssa), out)) {
                     _mesa_set_add(foldable_adds, intr->src[1].ssa);
                  }
               }
            }

            if (instr == iter_end)
               break;
         }
      }

      if (cur == last_node)
         break;
   }

   /* Single-block post-load reduction walk: multi-vector struct loads (e.g.
    * 4x3 / 4x4 shadow or transform matrices) often have 12-16 live-out scalars
    * right after the last bcsel that collapse to 3-8 scalars across the
    * immediately following pure ffma/fadd dot products. Walking `end_instr`
    * forward over pure non-transcendental ALU avoids hoisting any loads while
    * shrinking join phis below `max_div_live_outs`. Update live-out counts
    * incrementally per step so compile time stays O(walk_len) independent of
    * block size. */
   if (exceeded_div_live_outs) {
      nir_block *blk = nir_cf_node_as_block(first_node);
      agx_nir_pressure_ensure(ps, impl, mem_ctx);
      unsigned blk_peak =
         blk->index < ps->num_blocks ? ps->blk_peak[blk->index] : 0u;
      if (!agx_nir_pressure_fits_occupancy(ps->shader_peak, blk_peak,
                                           blk_peak + 2u, 0u, max_regs))
         return false;

      nir_instr *best_end = NULL;
      unsigned best_div_lo = UINT_MAX;
      unsigned best_uni_lo = 0;
      unsigned best_span = 0;
      unsigned extra_nonconst = 0;
      unsigned since_best = 0;
      unsigned cur_span = span_instrs;
      unsigned step_div = div_live_outs;
      unsigned step_uni = uni_live_outs;
      const unsigned start_idx = start_instr->index;

      for (nir_instr *cur = nir_instr_next(end_instr); cur;
           cur = nir_instr_next(cur)) {
         if (!instr_safe_for_fwd_walk(cur))
            break;

         bool counts = cur->type != nir_instr_type_load_const &&
                       cur->type != nir_instr_type_undef;
         if (!counts)
            continue;

         if (++extra_nonconst > COARSE_DYN_FWD_WALK_MAX_INS)
            break;
         if (++cur_span > max_span_instrs)
            break;

         if (cur->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(cur);
            unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
            for (unsigned si = 0; si < nsrcs; si++) {
               nir_def *sdef = alu->src[si].src.ssa;
               bool dup = false;
               for (unsigned pj = 0; pj < si; pj++) {
                  if (alu->src[pj].src.ssa == sdef) {
                     dup = true;
                     break;
                  }
               }
               if (dup)
                  continue;

               nir_instr *sins = nir_def_instr(sdef);
               if (sins->block != blk || sins->index < start_idx ||
                   sins->index >= cur->index ||
                   sins->type == nir_instr_type_load_const ||
                   sins->type == nir_instr_type_undef ||
                   is_general_load_preamble(sdef))
                  continue;

               if (!def_used_outside_single_block_span(sdef, blk, start_idx,
                                                       cur->index)) {
                  unsigned w =
                     DIV_ROUND_UP(sdef->bit_size, 32u) * sdef->num_components;
                  if (!cond_uniform ||
                      nir_def_is_divergent_at_use_block(sdef, blk)) {
                     assert(step_div >= w);
                     step_div -= w;
                  } else {
                     assert(step_uni >= w);
                     step_uni -= w;
                  }
               }
            }

            if (def_used_outside_single_block_span(&alu->def, blk, start_idx,
                                                   cur->index)) {
               unsigned w = DIV_ROUND_UP(alu->def.bit_size, 32u) *
                            alu->def.num_components;
               if (!cond_uniform ||
                   nir_def_is_divergent_at_use_block(&alu->def, blk))
                  step_div += w;
               else
                  step_uni += w;
            }
         }

         if (step_uni <= max_uni_live_outs && step_div <= max_div_live_outs) {
            if (!best_end || step_div < best_div_lo) {
               best_end = cur;
               best_div_lo = step_div;
               best_uni_lo = step_uni;
               best_span = cur_span;
               since_best = 0;
            } else if (++since_best >= 8u) {
               break;
            }
         } else if (best_end && ++since_best >= 8u) {
            break;
         }
      }

      if (!best_end)
         return false;

      /* Forward-walking carries the collapsed outputs across the if/else
       * diamond; require occupancy headroom for all live-out join phis plus
       * the guard condition before accepting the extended span. */
      unsigned extra_halves = (best_div_lo + best_uni_lo) * 2u + 2u;
      if (!agx_nir_pressure_fits_occupancy(ps->shader_peak, blk_peak,
                                           blk_peak + extra_halves, 0u,
                                           max_regs))
         return false;

      end_instr = best_end;
      out->end_instr = best_end;
      span_instrs = best_span;
      div_live_outs = best_div_lo;
      uni_live_outs = best_uni_lo;
   }

   /* Reject spans where a CHECK_ULT_BCSEL's bcsel feeds an address/pointer
    * consumer outside the span (e.g. pointer/offset muxes whose loads lie
    * later, or split zero-page pointer halves escaping to pointer math). */
   for (unsigned i = 0; i < num_checks; i++) {
      if (checks[i]->kind != CHECK_ULT_BCSEL)
         continue;
      bool has_nonzero_fallback = false;
      nir_foreach_use(u, &checks[i]->alu->def) {
         nir_alu_instr *bcsel = NULL;
         if (is_any_bcsel_cond_use(u, &bcsel) &&
             !is_zero_fallback_bcsel(u, NULL)) {
            has_nonzero_fallback = true;
            break;
         }
      }
      nir_foreach_use(u, &checks[i]->alu->def) {
         nir_alu_instr *bcsel = NULL;
         if (!is_any_bcsel_cond_use(u, &bcsel))
            continue;
         nir_foreach_use_including_if(bu, &bcsel->def) {
            if (!src_outside_span(bu, out) || nir_src_is_if(bu))
               continue;
            nir_instr *bui = nir_src_use_instr(bu);
            if (has_nonzero_fallback || is_addr_load_intrinsic(bui) ||
                (bui->type == nir_instr_type_alu &&
                 nir_instr_as_alu(bui)->op == nir_op_pack_64_2x32_split))
               return false;
         }
      }
   }

   if (merge_block) {
      nir_foreach_phi(phi, merge_block) {
         nir_foreach_use_including_if(src, &phi->def) {
            if (src_outside_span(src, out)) {
               unsigned weight =
                  DIV_ROUND_UP(phi->def.bit_size, 32u) *
                  phi->def.num_components;
               if (phi->def.divergent || !cond_uniform) {
                  div_live_outs += weight;
                  if (div_live_outs > max_div_live_outs)
                     return false;
               } else {
                  uni_live_outs += weight;
                  if (uni_live_outs > max_uni_live_outs)
                     return false;
               }
               break;
            }
         }
      }
   }

   /* Count exact instructions saved on the fast path and distinct guarded
    * buffer loads / values. Versioning a single vector load (even one with
    * zero-page pointer/offset bcsels plus per-component bounds_agx) into an
    * if/else diamond splits the basic block, adds phi/CF overhead, and breaks
    * load overlap across neighboring accesses without amortizing the guard
    * across multiple loads. */
   unsigned saved_ops = foldable_adds->entries;
   struct set *seen_usubs = scratch->seen_usubs;
   struct set *guarded_defs = scratch->guarded_defs;
   _mesa_set_clear(seen_usubs, NULL);
   _mesa_set_clear(guarded_defs, NULL);

   for (unsigned i = 0; i < num_checks; i++) {
      struct dyn_check *chk = checks[i];
      if (chk->kind == CHECK_ULT_BCSEL) {
         saved_ops += 1u;
         nir_foreach_use(u, &chk->alu->def) {
            nir_alu_instr *bcsel = NULL;
            if (is_any_bcsel_cond_use(u, &bcsel) &&
                instr_in_span(&bcsel->instr, out) &&
                !in_else_of_matching_guard(&bcsel->instr.block->cf_node,
                                           group->x, group->size_canon, pmap)) {
               saved_ops++;

               bool fed_addr_load = false;
               nir_foreach_use(bu, &bcsel->def) {
                  nir_instr *bui = nir_src_use_instr(bu);
                  if (!instr_in_span(bui, out))
                     continue;
                  if (is_addr_load_intrinsic(bui)) {
                     _mesa_set_add(guarded_defs,
                                   &nir_instr_as_intrinsic(bui)->def);
                     fed_addr_load = true;
                  } else if (bui->type == nir_instr_type_alu &&
                             nir_instr_as_alu(bui)->op ==
                                nir_op_pack_64_2x32_split) {
                     nir_alu_instr *pack = nir_instr_as_alu(bui);
                     nir_foreach_use(pu, &pack->def) {
                        nir_instr *pui = nir_src_use_instr(pu);
                        if (instr_in_span(pui, out) &&
                            is_addr_load_intrinsic(pui)) {
                           _mesa_set_add(guarded_defs,
                                         &nir_instr_as_intrinsic(pui)->def);
                           fed_addr_load = true;
                        }
                     }
                  }
               }
               if (!fed_addr_load) {
                  nir_scalar val = nir_scalar_resolved(
                     bcsel->src[1].src.ssa, bcsel->src[1].swizzle[0]);
                  _mesa_set_add(guarded_defs, val.def);
               }
            }
         }
      } else {
         saved_ops += 1u;
         nir_scalar val = nir_scalar_resolved(chk->alu->src[0].src.ssa,
                                              chk->alu->src[0].swizzle[0]);
         _mesa_set_add(guarded_defs, val.def);
      }

      if (chk->usub_rem && instr_in_span(&chk->usub_rem->instr, out)) {
         bool found = false;
         _mesa_set_search_or_add(seen_usubs, chk->usub_rem, &found);
         if (!found)
            saved_ops++;
      }
      if (chk->usub_k && instr_in_span(&chk->usub_k->instr, out)) {
         bool found = false;
         _mesa_set_search_or_add(seen_usubs, chk->usub_k, &found);
         if (!found)
            saved_ops++;
      }
   }

   if (guarded_defs->entries < 2u)
      return false;

   const unsigned min_saved =
      cond_uniform ? (in_loop ? COARSE_DYN_UNIFORM_LOOP_MIN_SAV
                              : COARSE_DYN_UNIFORM_FLAT_MIN_SAV)
                   : COARSE_DYN_DIV_LOOP_MIN_SAV;
   const unsigned density_div =
      (cond_uniform && in_loop) ? 24u : 16u;

   if (saved_ops < min_saved || saved_ops * density_div < span_instrs)
      return false;

   out->span_instrs = span_instrs;
   out->saved_ops = saved_ops;
   out->live_outs = div_live_outs + uni_live_outs;

   util_dynarray_init(&out->touched_blocks, mem_ctx);
   util_dynarray_init(&out->dep_blocks, mem_ctx);
   for (nir_cf_node *cur = first_node;; cur = nir_cf_node_next(cur)) {
      nir_foreach_block_in_cf_node(blk, cur)
         util_dynarray_append(&out->touched_blocks, blk);
      if (cur == last_node)
         break;
   }
   if (merge_block)
      util_dynarray_append(&out->touched_blocks, merge_block);
   if (first_node->type != nir_cf_node_block)
      util_dynarray_append(&out->touched_blocks, entry_block);
   if (has_x)
      util_dynarray_append(&out->dep_blocks, x_blk);
   if (!best_rep_needs_remat) {
      nir_block *rblk = nir_def_block(best_rep.def);
      util_dynarray_append(&out->dep_blocks, rblk);
   }
   return true;
}

static int
check_ptr_index_cmp(const void *pa, const void *pb)
{
   const struct dyn_check *a = *(const struct dyn_check *const *)pa;
   const struct dyn_check *b = *(const struct dyn_check *const *)pb;
   if (a->alu->instr.index != b->alu->instr.index)
      return a->alu->instr.index < b->alu->instr.index ? -1 : 1;
   return 0;
}

static bool
bcsel_feeds_addr_or_ptr(const nir_alu_instr *bcsel)
{
   nir_foreach_use_including_if(bu, &bcsel->def) {
      if (nir_src_is_if(bu))
         continue;
      nir_instr *bui = nir_src_use_instr(bu);
      if (is_addr_load_intrinsic(bui) ||
          (bui->type == nir_instr_type_alu &&
           nir_instr_as_alu(bui)->op == nir_op_pack_64_2x32_split))
         return true;
   }
   return false;
}

/* Single-block struct-load cluster gathering:
 * When multiple checks sharing `(X, S)` in one basic block are separated by
 * intervening pure shading ALU (e.g. light/material/shadow struct fields read
 * between math stages), gather pure address ALU, read-only speculatable loads
 * (`ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE` and
 * without `VOLATILE | COHERENT | ATOMIC`), checks, and zero-fallback bcsels
 * within the same memory-ordering epoch into one tight contiguous span.
 *
 * No IR is mutated here: the gather plan is recorded in `out->gather_instrs`
 * and applied only if `apply_span_candidate()` selects this candidate. */
struct gather_src_ctx {
   nir_block *blk;
   unsigned first_idx;
   unsigned anchor_end_ord;
   unsigned run_epoch;
   const unsigned *epoch;
   const BITSET_WORD *in_gather;
   BITSET_WORD *trial_h;
   unsigned *work;
   unsigned *nwork;
   unsigned max_work;
   unsigned *h_nonconst;
   unsigned *h_feeders;
   bool ok;
};

static bool
gather_collect_src_cb(nir_src *src, void *data)
{
   struct gather_src_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block != ctx->blk)
      return true;
   unsigned dord = di->index - ctx->first_idx;
   if (dord <= ctx->anchor_end_ord || BITSET_TEST(ctx->in_gather, dord) ||
       BITSET_TEST(ctx->trial_h, dord))
      return true;
   if (ctx->epoch[dord] != ctx->run_epoch) {
      ctx->ok = false;
      return false;
   }
   bool trivial = di->type == nir_instr_type_load_const ||
                  di->type == nir_instr_type_undef ||
                  is_general_load_preamble(nir_instr_def(di));
   bool allowed = trivial || is_gatherable_readonly_load(di) ||
                  (di->type == nir_instr_type_alu &&
                   is_gatherable_addr_alu(nir_instr_as_alu(di)->op));
   if (!allowed || *ctx->nwork >= ctx->max_work) {
      ctx->ok = false;
      return false;
   }
   if (!trivial) {
      if (++(*ctx->h_feeders) > COARSE_DYN_GATHER_MAX_FEEDERS) {
         ctx->ok = false;
         return false;
      }
      (*ctx->h_nonconst)++;
   }
   BITSET_SET(ctx->trial_h, dord);
   ctx->work[(*ctx->nwork)++] = dord;
   return true;
}

static bool
build_gathered_block_candidate(nir_function_impl *impl,
                               struct check_group *group,
                               struct dyn_check **checks, unsigned num_checks,
                               bool fold_byte_offsets, unsigned max_regs,
                               struct agx_nir_pressure_state *ps,
                               struct span_scratch *scratch,
                               unsigned *round_probes_left, void *mem_ctx,
                               struct span_candidate *out)
{
   if (num_checks < 2 || num_checks > COARSE_DYN_GATHER_MAX_CHECKS ||
       !*round_probes_left)
      return false;

   nir_block *blk = checks[0]->alu->instr.block;
   if (nir_block_is_unreachable(blk) || exec_list_is_empty(&blk->instr_list))
      return false;

   const bool has_x = group->x.def != NULL;
   nir_block *x_blk = has_x ? nir_def_block(group->x.def) : NULL;
   if (has_x && !nir_block_dominates(x_blk, blk))
      return false;

   const bool in_loop = enclosing_loop(&blk->cf_node) != NULL;
   if ((!has_x || blk->divergent) && !in_loop)
      return false;

   nir_instr *first_blk_instr = nir_block_first_instr(blk);
   nir_instr *last_blk_instr = nir_block_last_instr(blk);
   unsigned first_idx = first_blk_instr->index;
   unsigned n_blk_instrs = last_blk_instr->index - first_idx + 1u;
   if (n_blk_instrs < 2 || n_blk_instrs > COARSE_DYN_GATHER_MAX_BLK_INS)
      return false;

   /* Reject blocks that cannot pass the occupancy gate for any post-gather
    * peak (e.g. a peak block already above the 104h occupancy cliff) before
    * allocating per-block tables or scanning checkpoints. */
   agx_nir_pressure_ensure(ps, impl, mem_ctx);
   const unsigned blk_peak_before =
      blk->index < ps->num_blocks ? ps->blk_peak[blk->index] : 0u;
   if (!agx_nir_pressure_fits_occupancy(ps->shader_peak, blk_peak_before, 0u,
                                        6u, max_regs))
      return false;

   /* Sort checks in block order. */
   struct dyn_check **sorted =
      ralloc_array(mem_ctx, struct dyn_check *, num_checks);
   memcpy(sorted, checks, num_checks * sizeof(*sorted));
   qsort(sorted, num_checks, sizeof(*sorted), check_ptr_index_cmp);

   nir_instr **blk_instrs = ralloc_array(mem_ctx, nir_instr *, n_blk_instrs);
   unsigned *epoch = ralloc_array(mem_ctx, unsigned, n_blk_instrs);
   unsigned cur_epoch = 0;
   unsigned n_nonphi = 0;

   nir_foreach_instr(instr, blk) {
      unsigned ord = instr->index - first_idx;
      assert(ord < n_blk_instrs);
      blk_instrs[ord] = instr;
      if (instr->type != nir_instr_type_phi)
         n_nonphi++;
      if (instr_breaks_gather_epoch(instr)) {
         cur_epoch++;
         epoch[ord] = cur_epoch;
         cur_epoch++;
      } else {
         epoch[ord] = cur_epoch;
      }
   }

   bool have_best = false;
   struct span_candidate best_cand;
   memset(&best_cand, 0, sizeof(best_cand));

   BITSET_WORD *in_gather = BITSET_RZALLOC(mem_ctx, n_blk_instrs);
   BITSET_WORD *trial_h = BITSET_RZALLOC(mem_ctx, n_blk_instrs);
   BITSET_WORD *run_check_instrs = BITSET_RZALLOC(mem_ctx, n_blk_instrs);
   unsigned *gathered_ords = ralloc_array(mem_ctx, unsigned, n_blk_instrs);
   struct dyn_check **sel_checks =
      ralloc_array(mem_ctx, struct dyn_check *, num_checks);
   nir_instr **sim_order = NULL;
   unsigned group_probes_left =
      MIN2(COARSE_DYN_GATHER_MAX_PROBES_GROUP, *round_probes_left);

   /* Partition sorted checks into same-epoch runs. */
   for (unsigned r0 = 0; r0 < num_checks && group_probes_left;) {
      unsigned run_epoch = epoch[sorted[r0]->alu->instr.index - first_idx];
      unsigned r1 = r0 + 1u;
      while (r1 < num_checks &&
             epoch[sorted[r1]->alu->instr.index - first_idx] == run_epoch)
         r1++;

      if (r1 - r0 < 2u) {
         r0 = r1;
         continue;
      }

      /* Pre-mark all check alus and zero-fallback bcsels in this run so we
       * allow feeders (e.g. a vector load_agx shared by sibling scalar
       * bounds_lt_agx checks) to stay live across sibling checks in the run. */
      memset(run_check_instrs, 0,
             BITSET_WORDS(n_blk_instrs) * sizeof(BITSET_WORD));
      for (unsigned i = r0; i < r1; i++) {
         BITSET_SET(run_check_instrs,
                    sorted[i]->alu->instr.index - first_idx);
         if (sorted[i]->kind == CHECK_ULT_BCSEL) {
            nir_foreach_use(u, &sorted[i]->alu->def) {
               nir_alu_instr *bcsel = NULL;
               if (is_zero_fallback_bcsel(u, &bcsel) &&
                   bcsel->instr.block == blk) {
                  BITSET_SET(run_check_instrs,
                             bcsel->instr.index - first_idx);
               }
            }
         }
      }

      for (unsigned start_i = r0;
           start_i + 1u < r1 && group_probes_left; start_i++) {
         struct dyn_check *c0 = sorted[start_i];
         unsigned c0_ord = c0->alu->instr.index - first_idx;

         /* Pick best size_rep dominating c0 with rep_k <= c0->need_minus_1. */
         bool found_rep = false;
         nir_scalar best_rep = {0};
         uint32_t best_rep_k = UINT32_MAX;
         bool best_rep_preamble = false;
         bool best_rep_needs_remat = false;

         for (unsigned i = start_i; i < r1; i++) {
            if (sorted[i]->rep_k > c0->need_minus_1)
               continue;
            nir_scalar rep = sorted[i]->size_rep;
            if (!rep.def)
               continue;
            bool is_pre = is_general_load_preamble(rep.def);
            nir_block *rblk = nir_def_block(rep.def);
            bool dom = nir_block_dominates(rblk, blk) &&
                       !(rblk == blk &&
                         nir_def_instr(rep.def)->index >=
                            c0->alu->instr.index);
            if (!dom && !is_pre)
               continue;
            bool needs_remat = !dom;
            if (!found_rep || sorted[i]->rep_k < best_rep_k ||
                (sorted[i]->rep_k == best_rep_k && !needs_remat &&
                 best_rep_needs_remat) ||
                (sorted[i]->rep_k == best_rep_k &&
                 needs_remat == best_rep_needs_remat && is_pre &&
                 !best_rep_preamble)) {
               found_rep = true;
               best_rep = rep;
               best_rep_k = sorted[i]->rep_k;
               best_rep_preamble = is_pre;
               best_rep_needs_remat = needs_remat;
            }
         }
         if (!found_rep)
            continue;

         const bool cond_uniform =
            (!has_x || !nir_def_is_divergent_at_use_block(group->x.def, blk)) &&
            (best_rep_preamble ||
             !nir_def_is_divergent_at_use_block(best_rep.def, blk));
         if (!cond_uniform && !in_loop)
            continue;

         /* Compute min_index inside blk (must stay strictly after phis, X,
          * and non-rematerialized size_rep). */
         bool has_min = false;
         unsigned min_index = 0;
         nir_foreach_phi(phi, blk) {
            min_index =
               has_min ? MAX2(min_index, phi->instr.index) : phi->instr.index;
            has_min = true;
         }
         if (has_x && x_blk == blk) {
            unsigned xi = nir_def_instr(group->x.def)->index;
            min_index = has_min ? MAX2(min_index, xi) : xi;
            has_min = true;
         }
         if (!best_rep_needs_remat && nir_def_block(best_rep.def) == blk) {
            unsigned ri = nir_def_instr(best_rep.def)->index;
            min_index = has_min ? MAX2(min_index, ri) : ri;
            has_min = true;
         }
         if (has_min && c0->alu->instr.index <= min_index)
            continue;

         /* Validate anchor check c0 and compute [anchor_start, anchor_end]. */
         nir_instr *anchor_end = &c0->alu->instr;
         bool c0_valid = true;
         if (c0->kind == CHECK_ULT_BCSEL) {
            unsigned nbcsel = 0;
            nir_foreach_use_including_if(u, &c0->alu->def) {
               nir_alu_instr *bcsel = NULL;
               if (!is_zero_fallback_bcsel(u, &bcsel) ||
                   bcsel->instr.block != blk ||
                   epoch[bcsel->instr.index - first_idx] != run_epoch ||
                   bcsel->instr.index > c0->alu->instr.index + 16u ||
                   bcsel_feeds_addr_or_ptr(bcsel)) {
                  c0_valid = false;
                  break;
               }
               nbcsel++;
               if (bcsel->instr.index > anchor_end->index)
                  anchor_end = &bcsel->instr;
            }
            if (nbcsel == 0)
               c0_valid = false;
         } else if (c0->alu->def.bit_size == 64) {
            c0_valid = false;
         }
         if (!c0_valid || anchor_end->type == nir_instr_type_jump)
            continue;

         struct span_candidate tmp_anchor = {
            .parent_cf = blk->cf_node.parent,
            .first_node = &blk->cf_node,
            .last_node = &blk->cf_node,
            .start_instr = &c0->alu->instr,
            .end_instr = anchor_end,
         };
         nir_instr *anchor_start =
            pull_start_back(blk, &c0->alu->instr, has_min, min_index, &c0, 1u,
                            cond_uniform, &tmp_anchor);
         if (!anchor_start || (has_min && anchor_start->index <= min_index) ||
             anchor_start->type == nir_instr_type_phi)
            continue;

         unsigned anchor_start_ord = anchor_start->index - first_idx;
         unsigned anchor_end_ord = anchor_end->index - first_idx;
         while (anchor_start_ord < c0_ord &&
                epoch[anchor_start_ord] != run_epoch)
            anchor_start_ord++;
         anchor_start = blk_instrs[anchor_start_ord];

         /* Verify every instruction inside [anchor_start, anchor_end]. */
         unsigned anchor_nonconst = 0;
         bool anchor_ok = true;
         for (unsigned o = anchor_start_ord; o <= anchor_end_ord; o++) {
            nir_instr *ins = blk_instrs[o];
            if (epoch[o] != run_epoch ||
                !instr_safe_for_clone(ins, cond_uniform, blk->cf_node.parent,
                                      &blk->cf_node, &blk->cf_node)) {
               anchor_ok = false;
               break;
            }
            if (ins->type != nir_instr_type_load_const &&
                ins->type != nir_instr_type_undef)
               anchor_nonconst++;
         }
         if (!anchor_ok || anchor_nonconst > COARSE_DYN_GATHER_MAX_SPAN_INS)
            continue;

         /* Greedily gather subsequent checks in this run into `in_gather`. */
         memset(in_gather, 0, BITSET_WORDS(n_blk_instrs) * sizeof(BITSET_WORD));
         unsigned ngathered = 0;
         unsigned cur_span_nonconst = anchor_nonconst;

         unsigned nsel = 0;
         sel_checks[nsel++] = c0;
         uint32_t cur_max_need_m1 = c0->need_minus_1;

         const unsigned max_div_live_outs =
            cond_uniform ? (in_loop ? COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_LOOP
                                    : COARSE_DYN_MAX_DIV_LIVE_OUTS_UNI_FLAT)
                         : COARSE_DYN_MAX_DIV_LIVE_OUTS_DIV_LOOP;
         const unsigned max_uni_live_outs =
            in_loop ? COARSE_DYN_MAX_UNI_LIVE_OUTS_LOOP
                    : COARSE_DYN_MAX_UNI_LIVE_OUTS_FLAT;
         const unsigned min_saved =
            MAX2(cond_uniform ? (in_loop ? COARSE_DYN_UNIFORM_LOOP_MIN_SAV
                                         : COARSE_DYN_UNIFORM_FLAT_MIN_SAV)
                              : COARSE_DYN_DIV_LOOP_MIN_SAV,
                 COARSE_DYN_GATHER_MIN_SAV);
         const unsigned density_div = (cond_uniform && in_loop) ? 24u : 16u;

         for (unsigned j = start_i + 1u; j < r1 && group_probes_left; j++) {
            group_probes_left--;
            (*round_probes_left)--;
            struct dyn_check *ck = sorted[j];
            unsigned ck_ord = ck->alu->instr.index - first_idx;
            if (epoch[ck_ord] != run_epoch)
               continue;

            /* Build hoist closure H_k for check `ck`. */
            memset(trial_h, 0, BITSET_WORDS(n_blk_instrs) * sizeof(BITSET_WORD));
            unsigned work[64];
            unsigned nwork = 0;
            bool ck_ok = true;
            unsigned h_nonconst = 0;
            unsigned h_feeders = 0;

            if (ck->kind == CHECK_ULT_BCSEL) {
               unsigned nbcsel = 0;
               nir_foreach_use_including_if(u, &ck->alu->def) {
                  nir_alu_instr *bcsel = NULL;
                  if (!is_zero_fallback_bcsel(u, &bcsel) ||
                      bcsel->instr.block != blk ||
                      epoch[bcsel->instr.index - first_idx] != run_epoch ||
                      bcsel_feeds_addr_or_ptr(bcsel)) {
                     ck_ok = false;
                     break;
                  }
                  nbcsel++;
                  unsigned bo = bcsel->instr.index - first_idx;
                  if (bo > anchor_end_ord && !BITSET_TEST(in_gather, bo) &&
                      !BITSET_TEST(trial_h, bo)) {
                     if (nwork >= ARRAY_SIZE(work)) {
                        ck_ok = false;
                        break;
                     }
                     BITSET_SET(trial_h, bo);
                     work[nwork++] = bo;
                     h_nonconst++;
                  }
               }
               if (nbcsel == 0)
                  ck_ok = false;
            } else if (ck->alu->def.bit_size == 64) {
               ck_ok = false;
            }
            if (!ck_ok)
               continue;

            if (ck_ord > anchor_end_ord && !BITSET_TEST(in_gather, ck_ord) &&
                !BITSET_TEST(trial_h, ck_ord)) {
               if (nwork >= ARRAY_SIZE(work))
                  continue;
               BITSET_SET(trial_h, ck_ord);
               work[nwork++] = ck_ord;
               h_nonconst++;
            }

            unsigned seed_count = nwork;
            for (unsigned w = 0; w < nwork && ck_ok; w++) {
               nir_instr *cur = blk_instrs[work[w]];
               if (!instr_safe_for_clone(cur, cond_uniform, blk->cf_node.parent,
                                         &blk->cf_node, &blk->cf_node)) {
                  ck_ok = false;
                  break;
               }

               struct gather_src_ctx fctx = {
                  .blk = blk,
                  .first_idx = first_idx,
                  .anchor_end_ord = anchor_end_ord,
                  .run_epoch = run_epoch,
                  .epoch = epoch,
                  .in_gather = in_gather,
                  .trial_h = trial_h,
                  .work = work,
                  .nwork = &nwork,
                  .max_work = ARRAY_SIZE(work),
                  .h_nonconst = &h_nonconst,
                  .h_feeders = &h_feeders,
                  .ok = true,
               };
               nir_foreach_src(cur, gather_collect_src_cb, &fctx);
               if (!fctx.ok)
                  ck_ok = false;
            }

            if (!ck_ok ||
                cur_span_nonconst + h_nonconst > COARSE_DYN_GATHER_MAX_SPAN_INS)
               continue;

            /* Verify non-trivial feeders in H_k (work[seed_count..nwork-1])
             * have no uses outside (span U H_k U sibling run checks), so raw
             * loads and intermediate address ops never leak as extra live-outs. */
            for (unsigned w = seed_count; w < nwork && ck_ok; w++) {
               nir_instr *fi = blk_instrs[work[w]];
               nir_def *fdef = nir_instr_def(fi);
               if (!fdef || fi->type == nir_instr_type_load_const ||
                   fi->type == nir_instr_type_undef ||
                   is_general_load_preamble(fdef))
                  continue;
               nir_foreach_use_including_if(u, fdef) {
                  if (nir_src_is_if(u)) {
                     ck_ok = false;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(u);
                  if (ui->block != blk) {
                     ck_ok = false;
                     break;
                  }
                  unsigned uo = ui->index - first_idx;
                  bool in_s = (uo >= anchor_start_ord && uo <= anchor_end_ord) ||
                              BITSET_TEST(in_gather, uo) ||
                              BITSET_TEST(trial_h, uo);
                  if (!in_s && !BITSET_TEST(run_check_instrs, uo)) {
                     ck_ok = false;
                     break;
                  }
               }
            }
            if (!ck_ok)
               continue;

            /* Snapshot before speculatively committing H_k so a rejected check
             * can be cleanly rolled back without poisoning later checks. */
            const unsigned prev_span_nonconst = cur_span_nonconst;
            const uint32_t prev_max_need_m1 = cur_max_need_m1;
            const unsigned prev_ngathered = ngathered;
            for (unsigned w = 0; w < nwork; w++) {
               BITSET_SET(in_gather, work[w]);
               gathered_ords[ngathered++] = work[w];
            }
            cur_span_nonconst += h_nonconst;
            sel_checks[nsel++] = ck;
            cur_max_need_m1 = MAX2(cur_max_need_m1, ck->need_minus_1);

            /* Must actually hoist at least one instruction beyond anchor_end. */
            if (ngathered == 0 || nsel < 2u)
               continue;

            /* Evaluate current checkpoint: direct checked-field set, live-outs,
             * saved_ops, guarded_defs, and simulated post-gather occupancy. */
            struct set *checked_defs = scratch->checked_defs;
            struct set *seen_usubs = scratch->seen_usubs;
            struct set *guarded_defs = scratch->guarded_defs;
            struct set *foldable_adds = scratch->foldable_adds;
            _mesa_set_clear(checked_defs, NULL);
            _mesa_set_clear(seen_usubs, NULL);
            _mesa_set_clear(guarded_defs, NULL);
            _mesa_set_clear(foldable_adds, NULL);
            unsigned saved_ops = 0;

            for (unsigned si = 0; si < nsel; si++) {
               struct dyn_check *sc = sel_checks[si];
               if (sc->kind == CHECK_ULT_BCSEL) {
                  saved_ops += 1u;
                  nir_foreach_use(u, &sc->alu->def) {
                     nir_alu_instr *bcsel = NULL;
                     if (is_zero_fallback_bcsel(u, &bcsel) &&
                         bcsel->instr.block == blk) {
                        unsigned bo = bcsel->instr.index - first_idx;
                        if ((bo >= anchor_start_ord && bo <= anchor_end_ord) ||
                            BITSET_TEST(in_gather, bo)) {
                           saved_ops++;
                           _mesa_set_add(checked_defs, &bcsel->def);
                           nir_scalar val = nir_scalar_resolved(
                              bcsel->src[1].src.ssa, bcsel->src[1].swizzle[0]);
                           _mesa_set_add(guarded_defs, val.def);
                        }
                     }
                  }
               } else {
                  saved_ops += 1u;
                  _mesa_set_add(checked_defs, &sc->alu->def);
                  nir_scalar val = nir_scalar_resolved(
                     sc->alu->src[0].src.ssa, sc->alu->src[0].swizzle[0]);
                  _mesa_set_add(guarded_defs, val.def);
               }

               if (sc->usub_rem && sc->usub_rem->instr.block == blk) {
                  unsigned uo = sc->usub_rem->instr.index - first_idx;
                  if ((uo >= anchor_start_ord && uo <= anchor_end_ord) ||
                      BITSET_TEST(in_gather, uo)) {
                     bool found = false;
                     _mesa_set_search_or_add(seen_usubs, sc->usub_rem, &found);
                     if (!found)
                        saved_ops++;
                  }
               }
               if (sc->usub_k && sc->usub_k->instr.block == blk) {
                  unsigned uo = sc->usub_k->instr.index - first_idx;
                  if ((uo >= anchor_start_ord && uo <= anchor_end_ord) ||
                      BITSET_TEST(in_gather, uo)) {
                     bool found = false;
                     _mesa_set_search_or_add(seen_usubs, sc->usub_k, &found);
                     if (!found)
                        saved_ops++;
                  }
               }
            }

            if (guarded_defs->entries < 2u)
               continue;

            unsigned div_lo = 0, uni_lo = 0;
            bool all_div_lo_checked = true;
            bool lo_ok = true;
            bool has_pending_run_vec = false;

            const unsigned anchor_len = anchor_end_ord - anchor_start_ord + 1u;
            const unsigned span_ord_count = anchor_len + ngathered;
            for (unsigned si = 0; si < span_ord_count; si++) {
               unsigned o = si < anchor_len ? (anchor_start_ord + si)
                                            : gathered_ords[si - anchor_len];
               nir_instr *ins = blk_instrs[o];

               if (fold_byte_offsets && has_x &&
                   ins->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                  if ((intr->intrinsic == nir_intrinsic_load_agx ||
                       intr->intrinsic == nir_intrinsic_load_constant_agx) &&
                      nir_intrinsic_sign_extend(intr) == 0 &&
                      (nir_intrinsic_base(intr) &
                       ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) ==
                         AGX_NIR_MEMORY_INDEX_BYTES &&
                      intr->src[1].ssa->bit_size == 32 &&
                      intr->src[1].ssa->num_components == 1) {
                     nir_scalar base_s;
                     uint32_t c = 0;
                     decompose_offset(nir_get_scalar(intr->src[1].ssa, 0),
                                      false, &base_s, &c);
                     int16_t cur_off =
                        (int16_t)(nir_intrinsic_base(intr) >>
                                  AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                     int64_t new_off = (int64_t)cur_off + (int64_t)c;
                     nir_instr *ai = nir_def_instr(intr->src[1].ssa);
                     bool ai_in_s = false;
                     if (ai->block == blk) {
                        unsigned ao = ai->index - first_idx;
                        ai_in_s =
                           (ao >= anchor_start_ord && ao <= anchor_end_ord) ||
                           BITSET_TEST(in_gather, ao);
                     }
                     if (c > 0 && c <= cur_max_need_m1 &&
                         new_off >= INT16_MIN && new_off <= INT16_MAX &&
                         nir_scalar_equal(base_s, group->x) && ai_in_s) {
                        _mesa_set_add(foldable_adds, intr->src[1].ssa);
                     }
                  }
               }

               nir_def *def = nir_instr_def(ins);
               if (!def || ins->type == nir_instr_type_load_const ||
                   ins->type == nir_instr_type_undef ||
                   is_general_load_preamble(def))
                  continue;

               bool is_live_out = false;
               nir_foreach_use_including_if(u, def) {
                  if (nir_src_is_if(u)) {
                     is_live_out = true;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(u);
                  if (ui->block != blk) {
                     is_live_out = true;
                     break;
                  }
                  unsigned uo = ui->index - first_idx;
                  bool ui_in_s =
                     (uo >= anchor_start_ord && uo <= anchor_end_ord) ||
                     BITSET_TEST(in_gather, uo);
                  if (!ui_in_s) {
                     is_live_out = true;
                     break;
                  }
               }
               if (!is_live_out)
                  continue;

               /* A gathered read-only load or address feeder whose remaining
                * outside uses are all sibling checks in this run (e.g. per-
                * component bounds_lt_agx sharing `v` and `o = x + c`) is only
                * transiently live-out until those sibling checks are gathered;
                * defer candidate recording instead of rolling back or counting
                * it against live-outs. */
               if (is_gatherable_readonly_load(ins) ||
                   (ins->type == nir_instr_type_alu &&
                    is_gatherable_addr_alu(nir_instr_as_alu(ins)->op))) {
                  bool all_in_run = true;
                  nir_foreach_use_including_if(u, def) {
                     if (nir_src_is_if(u)) {
                        all_in_run = false;
                        break;
                     }
                     nir_instr *ui = nir_src_use_instr(u);
                     if (ui->block != blk) {
                        all_in_run = false;
                        break;
                     }
                     unsigned uo = ui->index - first_idx;
                     bool ui_in_s =
                        (uo >= anchor_start_ord && uo <= anchor_end_ord) ||
                        BITSET_TEST(in_gather, uo);
                     if (!ui_in_s && !BITSET_TEST(run_check_instrs, uo)) {
                        all_in_run = false;
                        break;
                     }
                  }
                  if (all_in_run) {
                     has_pending_run_vec = true;
                     continue;
                  }
               }

               if (is_addr_load_intrinsic(ins) ||
                   (def->bit_size == 64 && ins->type == nir_instr_type_alu &&
                    (nir_instr_as_alu(ins)->op == nir_op_pack_64_2x32_split ||
                     nir_instr_as_alu(ins)->op == nir_op_bcsel))) {
                  lo_ok = false;
                  break;
               }

               unsigned weight =
                  DIV_ROUND_UP(def->bit_size, 32u) * def->num_components;
               if (!cond_uniform || nir_def_is_divergent_at_use_block(def, blk)) {
                  div_lo += weight;
                  if (!_mesa_set_search(checked_defs, def))
                     all_div_lo_checked = false;
               } else {
                  uni_lo += weight;
               }
            }

            bool div_lo_hard_fail =
               div_lo > max_div_live_outs &&
               !(div_lo <= COARSE_DYN_MAX_DIV_LIVE_OUTS_GATHER &&
                 all_div_lo_checked);
            if (!lo_ok || uni_lo > max_uni_live_outs || div_lo_hard_fail) {
               for (unsigned w = 0; w < nwork; w++)
                  BITSET_CLEAR(in_gather, work[w]);
               ngathered = prev_ngathered;
               cur_span_nonconst = prev_span_nonconst;
               nsel--;
               cur_max_need_m1 = prev_max_need_m1;
               continue;
            }
            if (has_pending_run_vec)
               continue;

            saved_ops += foldable_adds->entries;
            if (saved_ops < min_saved ||
                saved_ops * density_div < cur_span_nonconst)
               continue;

            /* Prefer highest saved_ops, then smallest span_instrs. */
            if (have_best &&
                (saved_ops < best_cand.saved_ops ||
                 (saved_ops == best_cand.saved_ops &&
                  cur_span_nonconst >= best_cand.span_instrs)))
               continue;

            /* Simulate post-gather block instruction order and reject any
             * gather that would drop an AGX occupancy tier or cause spilling. */
            if (!sim_order)
               sim_order = ralloc_array(mem_ctx, nir_instr *, n_nonphi);

            unsigned sw = 0;
            for (unsigned o = 0; o < n_blk_instrs; o++) {
               nir_instr *ins = blk_instrs[o];
               if (ins->type == nir_instr_type_phi || BITSET_TEST(in_gather, o))
                  continue;
               sim_order[sw++] = ins;
               if (o == anchor_end_ord) {
                  for (unsigned h = anchor_end_ord + 1u; h < n_blk_instrs; h++) {
                     if (BITSET_TEST(in_gather, h))
                        sim_order[sw++] = blk_instrs[h];
                  }
               }
            }
            assert(sw == n_nonphi);

            unsigned blk_peak_after = agx_nir_pressure_block_order_peak(
               blk, sim_order, n_nonphi, ps);
            /* Reserve 6 half-regs for the new coarse-guard diamond and join
             * phis so a small NIR temp reduction cannot hide a post-RA tier
             * drop. */
            unsigned extra_guard = 6u;
            if (!agx_nir_pressure_fits_occupancy(ps->shader_peak,
                                                 blk_peak_before,
                                                 blk_peak_after, extra_guard,
                                                 max_regs)) {
               for (unsigned w = 0; w < nwork; w++)
                  BITSET_CLEAR(in_gather, work[w]);
               ngathered = prev_ngathered;
               cur_span_nonconst = prev_span_nonconst;
               nsel--;
               cur_max_need_m1 = prev_max_need_m1;
               continue;
            }

            /* Record valid best gathered candidate (no IR mutated yet!). */
            memset(&best_cand, 0, sizeof(best_cand));
            best_cand.group = group;
            best_cand.checks =
               ralloc_array(mem_ctx, struct dyn_check *, nsel);
            memcpy(best_cand.checks, sel_checks,
                   nsel * sizeof(*best_cand.checks));
            best_cand.num_checks = nsel;
            best_cand.max_need_minus_1 = cur_max_need_m1;
            best_cand.size_rep = best_rep;
            best_cand.rep_k = best_rep_k;
            best_cand.rep_is_preamble = best_rep_preamble;
            best_cand.rep_needs_remat = best_rep_needs_remat;
            best_cand.cond_uniform = cond_uniform;
            best_cand.in_loop = in_loop;
            best_cand.parent_cf = blk->cf_node.parent;
            best_cand.first_node = &blk->cf_node;
            best_cand.last_node = &blk->cf_node;
            best_cand.start_instr = anchor_start;
            best_cand.end_instr = anchor_end;
            best_cand.merge_block = NULL;
            best_cand.span_instrs = cur_span_nonconst;
            best_cand.saved_ops = saved_ops;
            best_cand.live_outs = div_lo + uni_lo;
            best_cand.has_gather = true;

            util_dynarray_init(&best_cand.gather_instrs, mem_ctx);
            for (unsigned h = anchor_end_ord + 1u; h < n_blk_instrs; h++) {
               if (BITSET_TEST(in_gather, h))
                  util_dynarray_append(&best_cand.gather_instrs, blk_instrs[h]);
            }

            util_dynarray_init(&best_cand.touched_blocks, mem_ctx);
            util_dynarray_init(&best_cand.dep_blocks, mem_ctx);
            util_dynarray_append(&best_cand.touched_blocks, blk);
            if (has_x)
               util_dynarray_append(&best_cand.dep_blocks, x_blk);
            if (!best_rep_needs_remat && best_rep.def) {
               nir_block *rblk = nir_def_block(best_rep.def);
               util_dynarray_append(&best_cand.dep_blocks, rblk);
            }
            have_best = true;
         }
      }

      r0 = r1;
   }

   if (!have_best)
      return false;

   *out = best_cand;
   return true;
}

static void
collect_checks_cf_list(struct exec_list *cf_list, const struct preamble_map *pmap,
                       struct set *slow_ifs, struct set *group_set,
                       struct util_dynarray *group_order, void *mem_ctx)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            struct dyn_check chk;
            if (!match_check_alu(nir_instr_as_alu(instr), pmap, &chk))
               continue;
            if (in_else_of_matching_guard(&blk->cf_node, chk.x, chk.size_canon,
                                          pmap))
               continue;

            struct check_group key = {
               .x = chk.x,
               .size_canon = chk.size_canon,
            };
            bool found = false;
            struct set_entry *e =
               _mesa_set_search_or_add(group_set, &key, &found);
            struct check_group *g;
            if (!found) {
               g = rzalloc(mem_ctx, struct check_group);
               g->x = chk.x;
               g->size_canon = chk.size_canon;
               util_dynarray_init(&g->checks, mem_ctx);
               e->key = g;
               util_dynarray_append(group_order, g);
            } else {
               g = (struct check_group *)e->key;
            }
            util_dynarray_append(&g->checks, chk);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (nir_src_is_const(nif->condition)) {
            if (nir_src_as_bool(nif->condition))
               collect_checks_cf_list(&nif->then_list, pmap, slow_ifs,
                                      group_set, group_order, mem_ctx);
            else if (!_mesa_set_search(slow_ifs, nif))
               collect_checks_cf_list(&nif->else_list, pmap, slow_ifs,
                                      group_set, group_order, mem_ctx);
            break;
         }
         collect_checks_cf_list(&nif->then_list, pmap, slow_ifs, group_set,
                                group_order, mem_ctx);
         if (!_mesa_set_search(slow_ifs, nif)) {
            collect_checks_cf_list(&nif->else_list, pmap, slow_ifs, group_set,
                                   group_order, mem_ctx);
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         collect_checks_cf_list(&loop->body, pmap, slow_ifs, group_set,
                                group_order, mem_ctx);
         break;
      }
      default:
         break;
      }
   }
}

static int
candidate_cmp(const void *pa, const void *pb)
{
   const struct span_candidate *a = pa, *b = pb;
   /* Prefer in-loop uniform candidates and higher saved_ops. */
   unsigned sa = a->saved_ops * (a->in_loop ? 4u : 1u) * (a->cond_uniform ? 2u : 1u);
   unsigned sb = b->saved_ops * (b->in_loop ? 4u : 1u) * (b->cond_uniform ? 2u : 1u);
   if (sa != sb)
      return sa > sb ? -1 : 1;
   if (a->span_instrs != b->span_instrs)
      return a->span_instrs < b->span_instrs ? -1 : 1;
   return a->order < b->order ? -1 : (a->order > b->order ? 1 : 0);
}

static void
mark_span_blocks(const struct span_candidate *cand, struct set *mutated_blocks,
                 struct set *read_blocks)
{
   util_dynarray_foreach(&cand->touched_blocks, nir_block *, bp)
      _mesa_set_add(mutated_blocks, *bp);
   util_dynarray_foreach(&cand->dep_blocks, nir_block *, bp)
      _mesa_set_add(read_blocks, *bp);
}

static bool
span_overlaps_used(const struct span_candidate *cand,
                   struct set *mutated_blocks, struct set *read_blocks)
{
   util_dynarray_foreach(&cand->touched_blocks, nir_block *, bp) {
      if (_mesa_set_search(mutated_blocks, *bp) ||
          _mesa_set_search(read_blocks, *bp))
         return true;
   }
   util_dynarray_foreach(&cand->dep_blocks, nir_block *, bp) {
      if (_mesa_set_search(mutated_blocks, *bp))
         return true;
   }
   return false;
}

static void
fold_fast_path_byte_offsets(nir_builder *b, nir_if *nif, nir_scalar x,
                            uint32_t max_need_m1)
{
   foreach_list_typed(nir_cf_node, node, node, &nif->then_list) {
      nir_foreach_block_in_cf_node(blk, node) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic != nir_intrinsic_load_agx &&
                 intr->intrinsic != nir_intrinsic_load_constant_agx) ||
                nir_intrinsic_sign_extend(intr) != 0 ||
                (nir_intrinsic_base(intr) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) !=
                   AGX_NIR_MEMORY_INDEX_BYTES ||
                intr->src[1].ssa->bit_size != 32 ||
                intr->src[1].ssa->num_components != 1)
               continue;

            nir_scalar base_s;
            uint32_t c = 0;
            decompose_offset(nir_get_scalar(intr->src[1].ssa, 0), false,
                             &base_s, &c);
            if (c == 0 || c > max_need_m1 || !nir_scalar_equal(base_s, x))
               continue;

            int16_t cur_off = (int16_t)(nir_intrinsic_base(intr) >>
                                        AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            int64_t new_off = (int64_t)cur_off + (int64_t)c;
            if (new_off < INT16_MIN || new_off > INT16_MAX)
               continue;

            b->cursor = nir_before_instr(&intr->instr);
            nir_src_rewrite(&intr->src[1], nir_mov_scalar(b, x));
            nir_intrinsic_set_base(
               intr, AGX_NIR_MEMORY_INDEX_BYTES |
                        ((uint32_t)(uint16_t)(int16_t)new_off
                         << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT));
         }
      }
   }
}

static void
collect_implied_fast_path_guards(struct exec_list *cf_list, nir_scalar x,
                                 nir_scalar size_canon, uint32_t max_need_m1,
                                 const struct preamble_map *pmap,
                                 struct util_dynarray *out_ifs)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *inner = nir_cf_node_as_if(node);
         bool implied =
            inner->condition.ssa->num_components == 1 &&
            !nir_src_is_const(inner->condition) &&
            !nir_block_ends_in_jump(nir_if_last_then_block(inner)) &&
            guard_cond_implied_by(nir_get_scalar(inner->condition.ssa, 0), x,
                                  size_canon, max_need_m1, pmap, 0);
         /* Collect post-order (innermost first) so collapsing children never
          * invalidates an ancestor nir_if pointer. */
         collect_implied_fast_path_guards(&inner->then_list, x, size_canon,
                                          max_need_m1, pmap, out_ifs);
         if (implied) {
            util_dynarray_append(out_ifs, inner);
         } else {
            collect_implied_fast_path_guards(&inner->else_list, x, size_canon,
                                             max_need_m1, pmap, out_ifs);
         }
      } else if (node->type == nir_cf_node_loop) {
         collect_implied_fast_path_guards(&nir_cf_node_as_loop(node)->body, x,
                                          size_canon, max_need_m1, pmap,
                                          out_ifs);
      }
   }
}

static void
collapse_implied_fast_path_guards(struct exec_list *cf_list, nir_scalar x,
                                  nir_scalar size_canon, uint32_t max_need_m1,
                                  const struct preamble_map *pmap,
                                  void *mem_ctx)
{
   struct util_dynarray implied_ifs;
   util_dynarray_init(&implied_ifs, mem_ctx);
   collect_implied_fast_path_guards(cf_list, x, size_canon, max_need_m1, pmap,
                                    &implied_ifs);

   util_dynarray_foreach(&implied_ifs, nir_if *, inner_ptr) {
      nir_if *inner = *inner_ptr;
      nir_block *last_then = nir_if_last_then_block(inner);
      if (nir_block_ends_in_jump(last_then))
         continue;

      nir_block *after =
         nir_cf_node_as_block(nir_cf_node_next(&inner->cf_node));
      nir_foreach_phi_safe(phi, after) {
         nir_def *def = NULL;
         nir_foreach_phi_src(phi_src, phi) {
            if (phi_src->pred == last_then) {
               def = phi_src->src.ssa;
               break;
            }
         }
         assert(def);
         nir_def_replace(&phi->def, def);
      }

      nir_cf_list then_cf;
      nir_cf_list_extract(&then_cf, &inner->then_list);
      nir_cf_reinsert(&then_cf, nir_after_cf_node(&inner->cf_node));
      nir_cf_node_remove(&inner->cf_node);
   }
}

static void
apply_span_candidate(nir_shader *nir, nir_function_impl *impl,
                     const struct span_candidate *cand, bool fold_byte_offsets,
                     const struct preamble_map *pmap, struct set *slow_ifs,
                     void *mem_ctx)
{
   nir_instr *end_instr = cand->end_instr;
   if (cand->has_gather) {
      nir_instr *insert_after = end_instr;
      util_dynarray_foreach(&cand->gather_instrs, nir_instr *, ip) {
         nir_instr *hi = *ip;
         nir_instr_move(nir_after_instr(insert_after), hi);
         insert_after = hi;
      }
      end_instr = insert_after;
   }

   nir_cursor start = cand->first_node->type == nir_cf_node_block
                         ? nir_before_instr(cand->start_instr)
                         : nir_before_cf_node(cand->first_node);
   nir_cursor end = cand->last_node->type == nir_cf_node_block
                       ? nir_after_instr(end_instr)
                       : nir_after_phis(cand->merge_block);

   nir_cf_list span_cf;
   nir_cursor insert_cur = nir_cf_extract(&span_cf, start, end);

   nir_builder b = nir_builder_at(insert_cur);

   nir_def *rep_val;
   if (cand->rep_needs_remat) {
      nir_intrinsic_instr *orig_pre =
         nir_instr_as_intrinsic(nir_def_instr(cand->size_rep.def));
      nir_def *loaded = nir_load_preamble(
         &b, orig_pre->def.num_components, orig_pre->def.bit_size,
         .base = nir_intrinsic_base(orig_pre),
         .preamble_class = nir_preamble_class_general);
      rep_val = nir_channel(&b, loaded, cand->size_rep.comp);
   } else {
      rep_val = nir_mov_scalar(&b, cand->size_rep);
   }

   uint32_t delta = cand->max_need_minus_1 - cand->rep_k;
   nir_def *cond;
   if (cand->group->x.def) {
      nir_def *limit =
         delta ? nir_usub_sat(&b, rep_val, nir_imm_int(&b, delta)) : rep_val;
      nir_def *x_val = nir_mov_scalar(&b, cand->group->x);
      cond = nir_ult(&b, x_val, limit);
   } else {
      /* CHECK_BOUNDS_IMM: delta < rep_val <=> rep_val >= delta + 1. */
      cond = nir_ult(&b, nir_imm_int(&b, delta), rep_val);
   }

   nir_if *nif = nir_push_if(&b, cond);
   nir_pop_if(&b, nif);

   struct hash_table *remap = _mesa_pointer_hash_table_create(mem_ctx);
   nir_cf_list_clone_and_reinsert(
      &span_cf, &nif->cf_node, nir_before_block(nir_if_first_then_block(nif)),
      remap);
   nir_cf_reinsert(&span_cf, nir_before_block(nir_if_first_else_block(nif)));

   _mesa_set_add(slow_ifs, nif);

   /* Clear ACCESS_CAN_SPECULATE on fast-path memory loads so later passes
    * never hoist an unguarded load above the coarse bounds branch. */
   foreach_list_typed(nir_cf_node, node, node, &nif->then_list) {
      nir_foreach_block_in_cf_node(blk, node) {
         nir_foreach_instr(instr, blk) {
            if (is_addr_load_intrinsic(instr)) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               nir_intrinsic_set_access(
                  intr, nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
            }
         }
      }
   }

   /* Wire live-out SSA values through join phis in `after_if` BEFORE replacing
    * fast-path checks, so nir_def_replace() automatically updates phi inputs
    * that directly reference a replaced check. */
   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);

   foreach_list_typed(nir_cf_node, node, node, &nif->else_list) {
      nir_foreach_block_in_cf_node(blk, node) {
         nir_foreach_instr(instr, blk) {
            nir_def *orig_def = nir_instr_def(instr);
            if (!orig_def)
               continue;

            bool live_out = false;
            nir_foreach_use_including_if(src, orig_def) {
               if (src_outside_cf_node(src, &nif->cf_node)) {
                  live_out = true;
                  break;
               }
            }
            if (!live_out)
               continue;

            /* Never create a join phi for load_const, undef, or load_preamble:
             * downstream instruction selection requires constants to stay
             * load_const, and hoisting load_preamble avoids turning a uniform
             * read into a GPR phi. */
            if (instr->type == nir_instr_type_load_const ||
                instr->type == nir_instr_type_undef ||
                is_general_load_preamble(orig_def)) {
               nir_instr *hoisted = nir_instr_clone(nir, instr);
               nir_instr_insert(nir_before_cf_node(&nif->cf_node), hoisted);
               nir_def *hoisted_def = nir_instr_def(hoisted);
               nir_foreach_use_including_if_safe(src, orig_def) {
                  if (src_outside_cf_node(src, &nif->cf_node))
                     nir_src_rewrite(src, hoisted_def);
               }
               continue;
            }

            struct hash_entry *he = _mesa_hash_table_search(remap, orig_def);
            assert(he && he->data);
            nir_def *fast_def = he->data;

            nir_phi_instr *phi = nir_phi_instr_create(nir);
            nir_def_init(&phi->instr, &phi->def, orig_def->num_components,
                         orig_def->bit_size);

            /* Rewrite all existing outside uses BEFORE attaching orig_def to
             * `phi` and inserting `phi` so nir_instr_insert registers both
             * phi sources cleanly without rewriting `phi`'s own else source. */
            nir_foreach_use_including_if_safe(src, orig_def) {
               if (src_outside_cf_node(src, &nif->cf_node))
                  nir_src_rewrite(src, &phi->def);
            }

            nir_phi_instr_add_src(phi, then_last, fast_def);
            nir_phi_instr_add_src(phi, else_last, orig_def);
            nir_instr_insert(nir_before_block(after_if), &phi->instr);
         }
      }
   }

   /* Eliminate every matched bounds check in the fast path. */
   for (unsigned i = 0; i < cand->num_checks; i++) {
      struct dyn_check *chk = cand->checks[i];
      struct hash_entry *he = _mesa_hash_table_search(remap, &chk->alu->def);
      assert(he && he->data);
      nir_alu_instr *fast_alu = nir_def_as_alu(he->data);
      b.cursor = nir_before_instr(&fast_alu->instr);

      if (chk->kind == CHECK_ULT_BCSEL) {
         /* Fold all bcsel(cond, a, b) immediately since cond == true on the
          * fast path (covers both zero-fallback and split zero-page hi muxes). */
         nir_foreach_use_safe(u, &fast_alu->def) {
            nir_alu_instr *bcsel = NULL;
            if (is_any_bcsel_cond_use(u, &bcsel)) {
               nir_builder bb = nir_builder_at(nir_before_instr(&bcsel->instr));
               nir_def *val = nir_ssa_for_alu_src(&bb, bcsel, 1);
               nir_def_replace(&bcsel->def, val);
            }
         }
         nir_def_replace(&fast_alu->def, nir_imm_true(&b));
      } else {
         nir_def *raw = nir_ssa_for_alu_src(&b, fast_alu, 0);
         nir_def_replace(&fast_alu->def, raw);
      }
   }

   /* Collapse any inner coarse-bounds guards implied by our outer guard
    * directly in place on the fast path so redundant nested branches and join
    * phis vanish without running global dead-CF over unrelated shader regions. */
   collapse_implied_fast_path_guards(&nif->then_list, cand->group->x,
                                     cand->group->size_canon,
                                     cand->max_need_minus_1, pmap, mem_ctx);

   if (fold_byte_offsets && cand->group->x.def)
      fold_fast_path_byte_offsets(&b, nif, cand->group->x,
                                  cand->max_need_minus_1);
}

bool
agx_nir_opt_coarse_dynamic_bounds_ex(nir_shader *nir, bool fold_byte_offsets,
                                     unsigned max_regs)
{
   if (nir->info.internal)
      return false;

   if (nir->info.stage != MESA_SHADER_COMPUTE &&
       nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_VERTEX)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   if (!max_regs)
      max_regs = 192u;

   struct preamble_map pmap;
   pmap_init(&pmap, impl);

   void *top_ctx = ralloc_context(NULL);
   struct set *slow_ifs = _mesa_pointer_set_create(top_ctx);
   unsigned total_versions = 0;
   unsigned total_cloned = 0;
   bool any_progress = false;

   for (unsigned round = 0;
        round < COARSE_DYN_MAX_ROUNDS &&
        total_versions < COARSE_DYN_MAX_VERSIONS &&
        total_cloned < COARSE_DYN_MAX_TOTAL_CLONED;
        round++) {
      if (!(impl->valid_metadata & nir_metadata_divergence)) {
         nir_divergence_options opts =
            nir->options ? nir->options->divergence_analysis_options : 0;
         nir_divergence_analysis_impl(impl, opts);
      }
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_index_instrs(impl);

      void *round_ctx = ralloc_context(top_ctx);
      struct agx_nir_pressure_state ps = {0};
      struct span_scratch sc;
      span_scratch_init(&sc, round_ctx);
      unsigned win_probes_left = COARSE_DYN_WIN_MAX_PROBES_ROUND;
      unsigned gather_probes_left = COARSE_DYN_GATHER_MAX_PROBES_ROUND;
      struct set *group_set = _mesa_set_create(round_ctx, group_hash, group_equal);
      struct util_dynarray group_order;
      util_dynarray_init(&group_order, round_ctx);

      collect_checks_cf_list(&impl->body, &pmap, slow_ifs, group_set,
                             &group_order, round_ctx);

      struct util_dynarray cands;
      util_dynarray_init(&cands, round_ctx);

      util_dynarray_foreach(&group_order, struct check_group *, gp) {
         struct check_group *g = *gp;
         unsigned n = util_dynarray_num_elements(&g->checks, struct dyn_check);
         if (n < 2)
            continue;

         struct dyn_check *arr = g->checks.data;
         struct dyn_check **ptrs = ralloc_array(round_ctx, struct dyn_check *, n);
         for (unsigned i = 0; i < n; i++)
            ptrs[i] = &arr[i];

         struct span_candidate cand;
         if (build_span_candidate(impl, g, ptrs, n, fold_byte_offsets, &pmap,
                                  slow_ifs, max_regs, &ps, &sc, round_ctx,
                                  &cand)) {
            cand.order =
               util_dynarray_num_elements(&cands, struct span_candidate);
            util_dynarray_append(&cands, cand);
            continue;
         }

         /* Full LCA span was rejected (e.g. an escaping break or large gap
          * separated clusters): fall back to per-block sub-groups, maximal
          * contiguous sub-block windows, and tight struct-load gathering. */
         struct set *seen_blks = _mesa_pointer_set_create(round_ctx);
         for (unsigned i = 0; i < n; i++) {
            nir_block *blk = arr[i].alu->instr.block;
            bool found = false;
            _mesa_set_search_or_add(seen_blks, blk, &found);
            if (found)
               continue;

            unsigned bn = 0;
            struct dyn_check **bptrs =
               ralloc_array(round_ctx, struct dyn_check *, n);
            for (unsigned j = i; j < n; j++) {
               if (arr[j].alu->instr.block == blk)
                  bptrs[bn++] = &arr[j];
            }
            if (bn < 2)
               continue;

            qsort(bptrs, bn, sizeof(*bptrs), check_ptr_index_cmp);

            if (build_span_candidate(impl, g, bptrs, bn, fold_byte_offsets,
                                     &pmap, slow_ifs, max_regs, &ps, &sc,
                                     round_ctx, &cand)) {
               cand.order =
                  util_dynarray_num_elements(&cands, struct span_candidate);
               util_dynarray_append(&cands, cand);
               continue;
            }

            /* Try maximal contiguous sub-block windows (>= 3 checks) inside
             * loops without hoisting (e.g. a 6x vec3 matrix cluster at the top
             * of a large loop body block). Requiring >= 3 checks avoids
             * splitting a 3-load struct cluster into a 2-load tail fragment
             * that belongs to build_gathered_block_candidate() (which enforces
             * the live-register occupancy guard). */
            bool found_win = false;
            struct span_candidate best_win;
            memset(&best_win, 0, sizeof(best_win));
            unsigned n_blk_ins =
               exec_list_is_empty(&blk->instr_list)
                  ? 0u
                  : (nir_block_last_instr(blk)->index -
                     nir_block_first_instr(blk)->index + 1u);
            if (enclosing_loop(&blk->cf_node) != NULL && bn >= 4 && bn <= 32 &&
                n_blk_ins <= COARSE_DYN_GATHER_MAX_BLK_INS &&
                win_probes_left) {
               agx_nir_pressure_ensure(&ps, impl, round_ctx);
               const unsigned win_blk_pk =
                  blk->index < ps.num_blocks ? ps.blk_peak[blk->index] : 0u;
               const bool win_pressure_ok = agx_nir_pressure_fits_occupancy(
                  ps.shader_peak, win_blk_pk, win_blk_pk, 2u, max_regs);
               const bool x_div =
                  g->x.def && nir_def_is_divergent_at_use_block(g->x.def, blk);
               const unsigned max_win_span =
                  (x_div ? COARSE_DYN_DIV_LOOP_MAX_INS
                         : COARSE_DYN_UNIFORM_LOOP_MAX_INS) *
                  3u;
               unsigned group_win_probes =
                  MIN2(COARSE_DYN_WIN_MAX_PROBES_GROUP, win_probes_left);
               for (unsigned wi = 0;
                    wi + 2u < bn && win_pressure_ok && group_win_probes; wi++) {
                  for (unsigned wj = bn; wj >= wi + 3u && group_win_probes;
                       wj--) {
                     if (wi == 0 && wj == bn)
                        continue;
                     if (bptrs[wj - 1]->alu->instr.index -
                            bptrs[wi]->alu->instr.index >
                         max_win_span)
                        continue;
                     group_win_probes--;
                     win_probes_left--;
                     struct span_candidate wc;
                     if (build_span_candidate(impl, g, bptrs + wi, wj - wi,
                                              fold_byte_offsets, &pmap,
                                              slow_ifs, max_regs, &ps, &sc,
                                              round_ctx, &wc)) {
                        if (wc.saved_ops < COARSE_DYN_GATHER_MIN_SAV)
                           break;
                        if (!agx_nir_pressure_fits_occupancy(
                               ps.shader_peak, win_blk_pk,
                               win_blk_pk + wc.live_outs * 2u, 2u, max_regs))
                           continue;
                        if (!found_win || wc.saved_ops > best_win.saved_ops ||
                            (wc.saved_ops == best_win.saved_ops &&
                             wc.span_instrs < best_win.span_instrs)) {
                           best_win = wc;
                           found_win = true;
                        }
                        break;
                     }
                  }
               }
            }
            if (found_win) {
               best_win.order =
                  util_dynarray_num_elements(&cands, struct span_candidate);
               util_dynarray_append(&cands, best_win);
               continue;
            }

            if (build_gathered_block_candidate(impl, g, bptrs, bn,
                                               fold_byte_offsets, max_regs, &ps,
                                               &sc, &gather_probes_left,
                                               round_ctx, &cand)) {
               cand.order =
                  util_dynarray_num_elements(&cands, struct span_candidate);
               util_dynarray_append(&cands, cand);
            }
         }
      }

      unsigned ncands =
         util_dynarray_num_elements(&cands, struct span_candidate);
      if (ncands == 0) {
         ralloc_free(round_ctx);
         break;
      }

      qsort(cands.data, ncands, sizeof(struct span_candidate), candidate_cmp);

      struct set *mutated_blocks = _mesa_pointer_set_create(round_ctx);
      struct set *read_blocks = _mesa_pointer_set_create(round_ctx);
      bool round_progress = false;

      util_dynarray_foreach(&cands, struct span_candidate, cp) {
         if (total_versions >= COARSE_DYN_MAX_VERSIONS ||
             total_cloned + cp->span_instrs > COARSE_DYN_MAX_TOTAL_CLONED)
            continue;
         if (span_overlaps_used(cp, mutated_blocks, read_blocks))
            continue;

         mark_span_blocks(cp, mutated_blocks, read_blocks);
         apply_span_candidate(nir, impl, cp, fold_byte_offsets, &pmap, slow_ifs,
                              round_ctx);
         total_versions++;
         total_cloned += cp->span_instrs;
         round_progress = true;
         any_progress = true;
      }

      ralloc_free(round_ctx);
      if (!round_progress)
         break;

      nir_progress(true, impl, nir_metadata_none);
   }

   ralloc_free(top_ctx);

   nir_foreach_function_impl(other, nir) {
      if (other == impl) {
         nir_progress(any_progress, other,
                      any_progress ? nir_metadata_none : nir_metadata_all);
      } else {
         nir_no_progress(other);
      }
   }

   return any_progress;
}

bool
agx_nir_opt_coarse_dynamic_bounds(nir_shader *nir, bool fold_byte_offsets)
{
   return agx_nir_opt_coarse_dynamic_bounds_ex(nir, fold_byte_offsets, 192u);
}

static bool
is_trivial_between_ult_and_bcsel(nir_instr *ins, nir_def *ult_def)
{
   switch (ins->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return is_general_load_preamble(nir_instr_def(ins));
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(ins);
      if (alu->op == nir_op_mov)
         return true;
      if (alu->op == nir_op_bcsel && alu->src[0].src.ssa == ult_def)
         return true;
      return false;
   }
   default:
      return false;
   }
}

/*
 * Fold remaining unversioned multi-component robust-per-element vector bounds
 * checks:
 *
 *    cond = ult(off, u_limit);
 *    res.c = bcsel(cond, val.c, 0);   (for >= 2 components of one load)
 *
 * into:
 *
 *    res.c = bounds_lt_agx(val.c, off, u_limit);
 *
 * ONLY when:
 *  1. `u_limit` is a uniform 32-bit aligned general `@load_preamble` slot
 *     (`< 512`), occupying zero GPRs in AGX `icmpsel`. Divergent or GPR
 *     limits are never folded because keeping a 32-bit limit live across
 *     selects can cost more GPRs than a 16-bit predicate.
 *  2. Every use of `ult` is an in-block 32-bit scalar zero-fallback `bcsel`
 *     selecting a component of the same multi-component `robust-per-element`
 *     `load_agx` or `load_constant_agx`.
 *  3. `off` is either already live past the last `bcsel` or no non-trivial
 *     instruction sits between `ult` and the last `bcsel`, ensuring `off`'s
 *     32-bit live range is never extended across intervening ALU or loads.
 */
bool
agx_nir_fold_vec_bounds_lt(nir_shader *nir)
{
   if (nir->info.internal)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   if (!(impl->valid_metadata & nir_metadata_divergence)) {
      nir_divergence_options opts =
         nir->options ? nir->options->divergence_analysis_options : 0;
      nir_divergence_analysis_impl(impl, opts);
   }
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_instrs(impl);

   bool progress = false;
   void *mem_ctx = ralloc_context(NULL);
   struct util_dynarray matched;
   util_dynarray_init(&matched, mem_ctx);

   nir_foreach_block(blk, impl) {
      util_dynarray_clear(&matched);

      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_ult || alu->def.num_components != 1 ||
             alu->def.bit_size != 1)
            continue;

         nir_scalar off = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar lim = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         if (off.def->bit_size != 32 || lim.def->bit_size != 32)
            continue;

         /* Strict zero-GPR uniform preamble limit guard. */
         if (lim.def->divergent || !is_general_load_preamble(lim.def))
            continue;
         nir_intrinsic_instr *lim_pre =
            nir_instr_as_intrinsic(nir_def_instr(lim.def));
         unsigned lim_slot = nir_intrinsic_base(lim_pre) + lim.comp * 2u;
         if ((lim_slot & 1u) || lim_slot + 2u > COARSE_DYN_PREAMBLE_SLOTS)
            continue;

         /* Every use of `ult` must be an in-block 32-bit zero-fallback bcsel
          * selecting components of the same multi-component robust load. */
         nir_intrinsic_instr *vec_load = NULL;
         nir_alu_instr *last_bcsel = NULL;
         unsigned num_bcsels = 0;
         bool ok = true;

         nir_foreach_use_including_if(u, &alu->def) {
            nir_alu_instr *bcsel = NULL;
            if (!is_zero_fallback_bcsel(u, &bcsel) ||
                bcsel->instr.block != blk || bcsel->def.bit_size != 32) {
               ok = false;
               break;
            }

            nir_scalar val = nir_scalar_resolved(bcsel->src[1].src.ssa,
                                                 bcsel->src[1].swizzle[0]);
            nir_intrinsic_instr *ld = nir_def_as_intrinsic_or_null(val.def);
            if (!ld ||
                (ld->intrinsic != nir_intrinsic_load_agx &&
                 ld->intrinsic != nir_intrinsic_load_constant_agx) ||
                ld->def.bit_size != 32 || ld->def.num_components < 2 ||
                !(nir_intrinsic_access(ld) & ACCESS_ROBUST_PER_ELEMENT)) {
               ok = false;
               break;
            }

            if (!vec_load)
               vec_load = ld;
            else if (vec_load != ld) {
               ok = false;
               break;
            }

            if (!last_bcsel || bcsel->instr.index > last_bcsel->instr.index)
               last_bcsel = bcsel;
            num_bcsels++;
         }

         if (!ok || num_bcsels < 2u || !last_bcsel)
            continue;

         /* Ensure folding does not extend `off`'s 32-bit live range across
          * non-trivial instructions. Only treat `off` as already live past
          * `last_bcsel` when a scalar use is strictly later in `blk` or in a
          * block/predecessor dominated by `blk` (never an earlier or sibling
          * block). */
         bool off_already_live = false;
         if (off.def->num_components == 1) {
            nir_foreach_use_including_if(u, off.def) {
               if (nir_src_is_if(u)) {
                  nir_block *if_pred = nir_cf_node_as_block(
                     nir_cf_node_prev(&nir_src_use_if(u)->cf_node));
                  if (if_pred == blk || nir_block_dominates(blk, if_pred)) {
                     off_already_live = true;
                     break;
                  }
                  continue;
               }
               nir_instr *ui = nir_src_use_instr(u);
               if (ui->type == nir_instr_type_phi) {
                  nir_phi_instr *phi = nir_instr_as_phi(ui);
                  nir_foreach_phi_src(psrc, phi) {
                     if (&psrc->src == u &&
                         (psrc->pred == blk ||
                          nir_block_dominates(blk, psrc->pred))) {
                        off_already_live = true;
                        break;
                     }
                  }
                  if (off_already_live)
                     break;
                  continue;
               }
               if ((ui->block == blk && ui->index > last_bcsel->instr.index) ||
                   (ui->block != blk && nir_block_dominates(blk, ui->block))) {
                  off_already_live = true;
                  break;
               }
            }
         }

         if (!off_already_live) {
            for (nir_instr *cur = nir_instr_next(&alu->instr);
                 cur && cur != &last_bcsel->instr; cur = nir_instr_next(cur)) {
               if (!is_trivial_between_ult_and_bcsel(cur, &alu->def)) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               continue;
         }

         util_dynarray_append(&matched, alu);
      }

      util_dynarray_foreach(&matched, nir_alu_instr *, alup) {
         nir_alu_instr *alu = *alup;
         nir_scalar off = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar lim = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));

         nir_foreach_use_safe(u, &alu->def) {
            nir_alu_instr *bcsel = nir_instr_as_alu(nir_src_use_instr(u));
            nir_alu_instr *blt =
               nir_alu_instr_create(nir, nir_op_bounds_lt_agx);
            nir_def_init(&blt->instr, &blt->def, 1, 32);
            blt->src[0].src = nir_src_for_ssa(bcsel->src[1].src.ssa);
            blt->src[0].swizzle[0] = bcsel->src[1].swizzle[0];
            blt->src[1].src = nir_src_for_ssa(off.def);
            blt->src[1].swizzle[0] = off.comp;
            blt->src[2].src = nir_src_for_ssa(lim.def);
            blt->src[2].swizzle[0] = lim.comp;
            nir_instr_insert(nir_before_instr(&bcsel->instr), &blt->instr);
            nir_def_replace(&bcsel->def, &blt->def);
         }

         nir_instr_remove(&alu->instr);
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   nir_foreach_function_impl(other, nir) {
      if (other == impl) {
         nir_progress(progress, other,
                      progress ? nir_metadata_control_flow : nir_metadata_all);
      } else {
         nir_no_progress(other);
      }
   }

   return progress;
}
