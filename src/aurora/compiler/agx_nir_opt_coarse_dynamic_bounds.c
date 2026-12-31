/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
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
#define COARSE_DYN_MAX_UNI_LIVE_OUTS_LOOP      64u
#define COARSE_DYN_MAX_UNI_LIVE_OUTS_FLAT      10u

#define COARSE_DYN_UNIFORM_LOOP_MAX_INS 384u
#define COARSE_DYN_UNIFORM_FLAT_MAX_INS 256u
#define COARSE_DYN_DIV_LOOP_MAX_INS     192u

#define COARSE_DYN_UNIFORM_LOOP_MIN_SAV 5u
#define COARSE_DYN_UNIFORM_FLAT_MIN_SAV 8u
#define COARSE_DYN_DIV_LOOP_MIN_SAV     10u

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
build_span_candidate(struct check_group *group, struct dyn_check **checks,
                     unsigned num_checks, bool fold_byte_offsets,
                     const struct preamble_map *pmap,
                     const struct set *slow_ifs, void *mem_ctx,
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
   nir_cf_node *first_child =
      lift_to_parent(&checks[0]->alu->instr.block->cf_node, parent_cf);
   if (!first_child)
      return false;
   struct exec_list *cf_list = cf_list_for_child(parent_cf, first_child);
   if (!cf_list)
      return false;

   struct set *needed = _mesa_pointer_set_create(mem_ctx);
   for (unsigned i = 0; i < num_checks; i++) {
      nir_cf_node *c =
         lift_to_parent(&checks[i]->alu->instr.block->cf_node, parent_cf);
      if (!c || cf_list_for_child(parent_cf, c) != cf_list)
         return false;
      _mesa_set_add(needed, c);
   }

   nir_cf_node *first_node = NULL, *last_node = NULL;
   foreach_list_typed(nir_cf_node, n, node, cf_list) {
      if (_mesa_set_search(needed, n)) {
         if (!first_node)
            first_node = n;
         last_node = n;
      }
   }
   if (!first_node || !last_node)
      return false;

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
   struct set *foldable_adds = _mesa_pointer_set_create(mem_ctx);

   for (nir_cf_node *cur = first_node;; cur = nir_cf_node_next(cur)) {
      nir_foreach_block_in_cf_node(blk, cur) {
         nir_foreach_instr(instr, blk) {
            if (!instr_in_span(instr, out))
               continue;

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
                     if (div_live_outs > max_div_live_outs)
                        return false;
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
         }
      }

      if (cur == last_node)
         break;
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
   struct set *seen_usubs = _mesa_pointer_set_create(mem_ctx);
   struct set *guarded_defs = _mesa_pointer_set_create(mem_ctx);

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
   nir_cursor start = cand->first_node->type == nir_cf_node_block
                         ? nir_before_instr(cand->start_instr)
                         : nir_before_cf_node(cand->first_node);
   nir_cursor end = cand->last_node->type == nir_cf_node_block
                       ? nir_after_instr(cand->end_instr)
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
agx_nir_opt_coarse_dynamic_bounds(nir_shader *nir, bool fold_byte_offsets)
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
         if (build_span_candidate(g, ptrs, n, fold_byte_offsets, &pmap,
                                  slow_ifs, round_ctx, &cand)) {
            cand.order =
               util_dynarray_num_elements(&cands, struct span_candidate);
            util_dynarray_append(&cands, cand);
            continue;
         }

         /* Full LCA span was rejected (e.g. an escaping break or large gap
          * separated clusters): fall back to per-block sub-groups. */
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
            if (bn >= 2 &&
                build_span_candidate(g, bptrs, bn, fold_byte_offsets, &pmap,
                                     slow_ifs, round_ctx, &cand)) {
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
