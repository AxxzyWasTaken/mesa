/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Partial scratch-to-SSA promotion for Borealis ray-tracing megakernels.
 *
 * Per-stage lowering places payloads, hit attributes, and any surviving local
 * arrays into one flat scratch buffer. When a shader has even one dynamic
 * scratch offset (for example a small local array), nir_lower_scratch_to_var()
 * cannot run on the whole shader, leaving all static-offset RT payload words
 * in thread-private scratch memory.
 *
 * This pass:
 *   1. Splits small constant-only bcsel scratch offsets (<= 4 constant
 *      outcomes) into conditional constant-offset scratch ops; if no indirect
 *      scratch remains, delegates to nir_lower_scratch_to_var() for full
 *      elimination.
 *   2. Computes a sound conservative unsigned byte range for every remaining
 *      dynamic scratch access (failing closed on any possible 32-bit wrap or
 *      unbounded offset), and taints every 4-byte word touched by a dynamic,
 *      sub-32-bit, unaligned, or out-of-bounds access.
 *   3. Promotes every remaining untainted 4-byte word exclusively accessed by
 *      aligned 32-bit/64-bit constant-offset ops to a function_temp variable
 *      and runs SSA promotion + cleanup.
 */

#include "hk_nir_ray_tracing.h"

#include "nir_builder.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#define MAX_PROMOTE_SCRATCH_BYTES (1u << 20)
#define MAX_BCSEL_CONDS           2u
#define MAX_RANGE_DEPTH           16u

static bool
collect_offset_bcsels(nir_scalar s, nir_def *conds[MAX_BCSEL_CONDS],
                      unsigned *ncond, unsigned depth)
{
   if (depth > 8)
      return false;
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel: {
      nir_scalar c = nir_scalar_chase_alu_src(s, 0);
      if (!c.def || c.def->bit_size != 1 || c.comp != 0 ||
          c.def->num_components != 1)
         return false;
      bool found = false;
      for (unsigned i = 0; i < *ncond; ++i) {
         if (conds[i] == c.def) {
            found = true;
            break;
         }
      }
      if (!found) {
         if (*ncond >= MAX_BCSEL_CONDS)
            return false;
         conds[(*ncond)++] = c.def;
      }
      return collect_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 2), conds, ncond,
                                   depth + 1);
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ishl:
   case nir_op_ior:
      return collect_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                                   depth + 1);
   default:
      return false;
   }
}

static bool
eval_offset_bcsels(nir_scalar s, nir_def *const conds[MAX_BCSEL_CONDS],
                   unsigned ncond, unsigned mask, uint32_t *out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_uint(s);
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel: {
      nir_scalar c = nir_scalar_chase_alu_src(s, 0);
      for (unsigned i = 0; i < ncond; ++i) {
         if (conds[i] == c.def) {
            bool take_then = ((mask >> i) & 1u) != 0;
            return eval_offset_bcsels(
               nir_scalar_chase_alu_src(s, take_then ? 1 : 2), conds, ncond,
               mask, out);
         }
      }
      return false;
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ishl:
   case nir_op_ior: {
      uint32_t a = 0, b = 0;
      if (!eval_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                              mask, &a) ||
          !eval_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                              mask, &b))
         return false;
      switch (nir_scalar_alu_op(s)) {
      case nir_op_iadd:
         *out = a + b;
         return true;
      case nir_op_isub:
         *out = a - b;
         return true;
      case nir_op_imul:
         *out = a * b;
         return true;
      case nir_op_ishl:
         *out = a << (b & 31u);
         return true;
      case nir_op_ior:
         *out = a | b;
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static uint32_t
const_offset_align_mul(uint32_t off)
{
   if (off == 0)
      return 16u;
   unsigned shift = ffs(off) - 1;
   return shift >= 4 ? 16u : (1u << shift);
}

static nir_def *
emit_const_bcsel_scratch_rec(nir_builder *b, nir_intrinsic_instr *orig,
                             nir_def *const conds[MAX_BCSEL_CONDS],
                             unsigned ncond, unsigned level, unsigned mask,
                             const uint32_t offsets[1u << MAX_BCSEL_CONDS])
{
   if (level == ncond) {
      const uint32_t off = offsets[mask];
      const uint32_t align_mul = const_offset_align_mul(off);
      if (orig->intrinsic == nir_intrinsic_load_scratch) {
         return nir_load_scratch(b, orig->def.num_components,
                                 orig->def.bit_size, nir_imm_int(b, off),
                                 .align_mul = align_mul, .align_offset = 0);
      } else {
         nir_store_scratch(b, orig->src[0].ssa, nir_imm_int(b, off),
                           .align_mul = align_mul, .align_offset = 0,
                           .write_mask = nir_intrinsic_write_mask(orig));
         return NULL;
      }
   }

   nir_push_if(b, conds[level]);
   nir_def *t_val = emit_const_bcsel_scratch_rec(
      b, orig, conds, ncond, level + 1, mask | (1u << level), offsets);
   nir_push_else(b, NULL);
   nir_def *e_val = emit_const_bcsel_scratch_rec(
      b, orig, conds, ncond, level + 1, mask, offsets);
   nir_pop_if(b, NULL);
   return t_val ? nir_if_phi(b, t_val, e_val) : NULL;
}

struct bcsel_scratch_fold {
   nir_intrinsic_instr *intr;
   nir_def *conds[MAX_BCSEL_CONDS];
   unsigned ncond;
   uint32_t offsets[1u << MAX_BCSEL_CONDS];
};

static bool
fold_const_bcsel_scratch(nir_shader *shader, nir_function_impl *impl)
{
   struct util_dynarray folds;
   util_dynarray_init(&folds, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         if (nir_src_is_const(*off_src))
            continue;

         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         if (bit_size < 8 || (bit_size % 8) != 0 || num_comps == 0)
            continue;
         const uint64_t access_bytes = (uint64_t)(bit_size / 8) * num_comps;

         struct bcsel_scratch_fold f = { .intr = intr };
         nir_scalar off_s = nir_get_scalar(off_src->ssa, 0);
         if (!collect_offset_bcsels(off_s, f.conds, &f.ncond, 0) ||
             f.ncond == 0)
            continue;

         bool all_ok = true;
         for (unsigned m = 0; m < (1u << f.ncond); ++m) {
            if (!eval_offset_bcsels(off_s, f.conds, f.ncond, m, &f.offsets[m]) ||
                (uint64_t)f.offsets[m] + access_bytes > shader->scratch_size) {
               all_ok = false;
               break;
            }
         }
         if (!all_ok)
            continue;

         util_dynarray_append(&folds, f);
      }
   }

   bool progress = util_dynarray_num_elements(&folds, struct bcsel_scratch_fold) > 0;
   if (progress) {
      nir_builder b = nir_builder_create(impl);
      util_dynarray_foreach(&folds, struct bcsel_scratch_fold, f) {
         b.cursor = nir_before_instr(&f->intr->instr);
         nir_def *res = emit_const_bcsel_scratch_rec(
            &b, f->intr, f->conds, f->ncond, 0, 0, f->offsets);
         if (res)
            nir_def_rewrite_uses(&f->intr->def, res);
         nir_instr_remove(&f->intr->instr);
      }
      nir_progress(true, impl, nir_metadata_none);
   }

   util_dynarray_fini(&folds);
   return progress;
}

/* Sound conservative unsigned 32-bit interval [out_lo, out_hi] for `s`.
 * Any possible 32-bit wrap-around falls back to [0, UINT32_MAX]. */
static void
scratch_offset_bounds(nir_shader *shader, struct hash_table *range_ht,
                      nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                      nir_phi_instr **visited_phis, unsigned num_visited,
                      unsigned depth)
{
   *out_lo = 0;
   *out_hi = UINT32_MAX;

   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32)
      return;
   if (nir_scalar_is_const(s)) {
      *out_lo = *out_hi = nir_scalar_as_uint(s);
      return;
   }
   if (depth >= MAX_RANGE_DEPTH) {
      *out_hi = nir_unsigned_upper_bound(shader, range_ht, s);
      return;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned i = 0; i < num_visited; ++i) {
         if (visited_phis[i] == phi) {
            *out_hi = nir_unsigned_upper_bound(shader, range_ht, s);
            return;
         }
      }
      if (num_visited >= MAX_RANGE_DEPTH) {
         *out_hi = nir_unsigned_upper_bound(shader, range_ht, s);
         return;
      }
      visited_phis[num_visited] = phi;
      uint32_t lo = UINT32_MAX, hi = 0;
      bool any = false;
      nir_foreach_phi_src(psrc, phi) {
         uint32_t slo, shi;
         scratch_offset_bounds(shader, range_ht,
                               nir_get_scalar(psrc->src.ssa, s.comp), &slo,
                               &shi, visited_phis, num_visited + 1, depth + 1);
         lo = MIN2(lo, slo);
         hi = MAX2(hi, shi);
         any = true;
      }
      if (any) {
         *out_lo = lo;
         *out_hi = hi;
      }
      return;
   }

   if (!nir_scalar_is_alu(s)) {
      *out_hi = nir_unsigned_upper_bound(shader, range_ht, s);
      return;
   }

   switch (nir_scalar_alu_op(s)) {
   case nir_op_iadd: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      if ((uint64_t)ahi + (uint64_t)bhi <= UINT32_MAX) {
         *out_lo = alo + blo;
         *out_hi = ahi + bhi;
      }
      return;
   }
   case nir_op_isub: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      if (alo >= bhi) {
         *out_lo = alo - bhi;
         *out_hi = ahi - blo;
      }
      return;
   }
   case nir_op_imul: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      if ((uint64_t)ahi * (uint64_t)bhi <= UINT32_MAX) {
         *out_lo = alo * blo;
         *out_hi = ahi * bhi;
      }
      return;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & 31u;
         uint32_t alo, ahi;
         scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                               &alo, &ahi, visited_phis, num_visited, depth + 1);
         if (((uint64_t)ahi << k) <= UINT32_MAX) {
            *out_lo = alo << k;
            *out_hi = ahi << k;
         }
      }
      return;
   }
   case nir_op_ushr: {
      uint32_t alo, ahi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & 31u;
         *out_lo = alo >> k;
         *out_hi = ahi >> k;
      } else {
         *out_lo = 0;
         *out_hi = ahi;
      }
      return;
   }
   case nir_op_iand: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      *out_lo = 0;
      *out_hi = MIN2(ahi, bhi);
      return;
   }
   case nir_op_ior: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      *out_lo = MAX2(alo, blo);
      uint64_t sum = (uint64_t)ahi + (uint64_t)bhi;
      *out_hi = sum <= UINT32_MAX ? (uint32_t)sum : UINT32_MAX;
      return;
   }
   case nir_op_umin: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      *out_lo = MIN2(alo, blo);
      *out_hi = MIN2(ahi, bhi);
      return;
   }
   case nir_op_umax: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      *out_lo = MAX2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return;
   }
   case nir_op_umod: {
      nir_scalar m = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(m) && nir_scalar_as_uint(m) > 0) {
         *out_lo = 0;
         *out_hi = nir_scalar_as_uint(m) - 1u;
      }
      return;
   }
   case nir_op_bcsel: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &alo, &ahi, visited_phis, num_visited, depth + 1);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 2),
                            &blo, &bhi, visited_phis, num_visited, depth + 1);
      *out_lo = MIN2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return;
   }
   default:
      *out_hi = nir_unsigned_upper_bound(shader, range_ht, s);
      return;
   }
}

static void
taint_byte_range(BITSET_WORD *tainted, uint32_t num_words,
                 uint64_t byte_lo, uint64_t byte_hi)
{
   if (byte_lo >= byte_hi)
      return;
   uint32_t w_lo = (uint32_t)MIN2((uint64_t)num_words, byte_lo / 4);
   uint32_t w_hi = (uint32_t)MIN2((uint64_t)num_words, (byte_hi + 3) / 4);
   for (uint32_t w = w_lo; w < w_hi; ++w)
      BITSET_SET(tainted, w);
}

static bool
shader_has_scratch(nir_shader *shader, bool *out_indirect)
{
   bool any = false, indirect = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scratch) {
               any = true;
               indirect |= !nir_src_is_const(intr->src[0]);
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               any = true;
               indirect |= !nir_src_is_const(intr->src[1]);
            }
         }
      }
   }
   if (out_indirect)
      *out_indirect = indirect;
   return any;
}

bool
hk_nir_promote_disjoint_scratch(nir_shader *shader)
{
   if (exec_list_length(&shader->functions) != 1 ||
       shader->scratch_size == 0 ||
       shader->scratch_size > MAX_PROMOTE_SCRATCH_BYTES)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   bool folded = fold_const_bcsel_scratch(shader, impl);

   bool indirect = false;
   if (!shader_has_scratch(shader, &indirect)) {
      shader->scratch_size = 0;
      return folded;
   }
   if (!indirect) {
      NIR_PASS(_, shader, nir_lower_scratch_to_var);
      return true;
   }

   void *mem_ctx = ralloc_context(NULL);
   const uint32_t num_words = DIV_ROUND_UP(shader->scratch_size, 4);
   const unsigned bwords = BITSET_WORDS(num_words);
   BITSET_WORD *tainted = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   BITSET_WORD *static_used = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   struct hash_table *range_ht = _mesa_pointer_hash_table_create(mem_ctx);

   bool fail_closed = false;
   nir_foreach_block(block, impl) {
      if (fail_closed)
         break;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         if (bit_size < 8 || (bit_size % 8) != 0 || num_comps == 0) {
            fail_closed = true;
            break;
         }
         const uint64_t elem_bytes = bit_size / 8;
         const uint64_t access_bytes = elem_bytes * num_comps;

         if (!nir_src_is_const(*off_src)) {
            nir_phi_instr *visited[MAX_RANGE_DEPTH];
            uint32_t off_lo = 0, off_hi = UINT32_MAX;
            scratch_offset_bounds(shader, range_ht,
                                  nir_get_scalar(off_src->ssa, 0),
                                  &off_lo, &off_hi, visited, 0, 0);
            uint64_t byte_hi = (uint64_t)off_hi + access_bytes;
            if (byte_hi > UINT32_MAX) {
               fail_closed = true;
               break;
            }
            taint_byte_range(tainted, num_words, off_lo, byte_hi);
         } else {
            const uint64_t const_off = nir_src_as_uint(*off_src);
            const bool clean_aligned =
               (const_off % 4 == 0) &&
               (bit_size == 32 || bit_size == 64) &&
               (const_off + access_bytes <= shader->scratch_size);
            if (!clean_aligned) {
               taint_byte_range(tainted, num_words, const_off,
                                const_off + access_bytes);
            } else {
               const unsigned wmask =
                  is_store ? nir_intrinsic_write_mask(intr)
                           : nir_component_mask(num_comps);
               const uint32_t base_w = (uint32_t)(const_off / 4);
               for (unsigned c = 0; c < num_comps; ++c) {
                  if (!(wmask & (1u << c)))
                     continue;
                  if (bit_size == 32) {
                     BITSET_SET(static_used, base_w + c);
                  } else {
                     BITSET_SET(static_used, base_w + 2 * c);
                     BITSET_SET(static_used, base_w + 2 * c + 1);
                  }
               }
            }
         }
      }
   }

   if (fail_closed) {
      ralloc_free(mem_ctx);
      return folded;
   }

   bool any_promotable = false;
   nir_variable **slot_vars = rzalloc_array(mem_ctx, nir_variable *, num_words);
   for (uint32_t w = 0; w < num_words; ++w) {
      if (BITSET_TEST(static_used, w) && !BITSET_TEST(tainted, w)) {
         slot_vars[w] = nir_local_variable_create(impl, glsl_uint_type(),
                                                  "rt.scratch_slot");
         any_promotable = true;
      }
   }

   if (!any_promotable) {
      ralloc_free(mem_ctx);
      return folded;
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         if (!nir_src_is_const(*off_src))
            continue;

         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         const uint64_t const_off = nir_src_as_uint(*off_src);
         const uint64_t access_bytes = (uint64_t)(bit_size / 8) * num_comps;
         if ((const_off % 4 != 0) ||
             (bit_size != 32 && bit_size != 64) ||
             (const_off + access_bytes > shader->scratch_size))
            continue;

         const unsigned wmask =
            is_store ? nir_intrinsic_write_mask(intr)
                     : nir_component_mask(num_comps);
         const uint32_t base_w = (uint32_t)(const_off / 4);
         bool touches_promoted = false;
         for (unsigned c = 0; c < num_comps; ++c) {
            if (!(wmask & (1u << c)))
               continue;
            if (bit_size == 32) {
               if (slot_vars[base_w + c]) {
                  touches_promoted = true;
                  break;
               }
            } else {
               if (slot_vars[base_w + 2 * c] || slot_vars[base_w + 2 * c + 1]) {
                  touches_promoted = true;
                  break;
               }
            }
         }
         if (!touches_promoted)
            continue;

         b.cursor = nir_before_instr(instr);
         if (!is_store) {
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < num_comps; ++c) {
               if (bit_size == 32) {
                  uint32_t w = base_w + c;
                  comps[c] = slot_vars[w]
                     ? nir_load_var(&b, slot_vars[w])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w),
                                        .align_mul = 4);
               } else {
                  uint32_t w0 = base_w + 2 * c, w1 = w0 + 1;
                  nir_def *lo = slot_vars[w0]
                     ? nir_load_var(&b, slot_vars[w0])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w0),
                                        .align_mul = 4);
                  nir_def *hi = slot_vars[w1]
                     ? nir_load_var(&b, slot_vars[w1])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w1),
                                        .align_mul = 4);
                  comps[c] = nir_pack_64_2x32_split(&b, lo, hi);
               }
            }
            nir_def_rewrite_uses(&intr->def, nir_vec(&b, comps, num_comps));
         } else {
            nir_def *val = intr->src[0].ssa;
            for (unsigned c = 0; c < num_comps; ++c) {
               if (!(wmask & (1u << c)))
                  continue;
               nir_def *cv = nir_channel(&b, val, c);
               if (bit_size == 32) {
                  uint32_t w = base_w + c;
                  if (slot_vars[w]) {
                     nir_store_var(&b, slot_vars[w], cv, 0x1);
                  } else {
                     nir_store_scratch(&b, cv, nir_imm_int(&b, 4 * w),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
               } else {
                  uint32_t w0 = base_w + 2 * c, w1 = w0 + 1;
                  nir_def *lo = nir_unpack_64_2x32_split_x(&b, cv);
                  nir_def *hi = nir_unpack_64_2x32_split_y(&b, cv);
                  if (slot_vars[w0]) {
                     nir_store_var(&b, slot_vars[w0], lo, 0x1);
                  } else {
                     nir_store_scratch(&b, lo, nir_imm_int(&b, 4 * w0),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
                  if (slot_vars[w1]) {
                     nir_store_var(&b, slot_vars[w1], hi, 0x1);
                  } else {
                     nir_store_scratch(&b, hi, nir_imm_int(&b, 4 * w1),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
               }
            }
         }
         nir_instr_remove(instr);
      }
   }

   ralloc_free(mem_ctx);
   nir_progress(true, impl, nir_metadata_control_flow);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_copy_prop_vars);
      NIR_PASS(progress, shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_algebraic);
      NIR_PASS(progress, shader, nir_opt_copy_prop);
      NIR_PASS(progress, shader, nir_opt_cse);
      NIR_PASS(progress, shader, nir_opt_dce);
   } while (progress);
   NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   if (!shader_has_scratch(shader, NULL))
      shader->scratch_size = 0;

   return true;
}
