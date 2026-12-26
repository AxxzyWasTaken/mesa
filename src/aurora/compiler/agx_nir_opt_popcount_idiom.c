/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Population counts written out with masks and shifts (16-bit, 32-bit, and
 * 64-bit SWAR idioms), as shaders without a bitCount() builtin do:
 *
 * 1. Masked tree form:
 *    x = (x & 0x55555555) + ((x >> 1) & 0x55555555);   ... and so on to
 *    x = (x & 0x0000ffff) + ((x >> 16) [& 0x0000ffff]);
 *
 * 2. Hacker's Delight unmasked tree form:
 *    x -= (x >> 1) & 0x55555555;
 *    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
 *    x = (x + (x >> 4)) & 0x0f0f0f0f;
 *    x = x + (x >> 8);
 *    x = x + (x >> 16);
 *    c = x & 0x3f;   (or 0x7f / 0xff)
 *
 * 3. Multiply form (16/32/64-bit):
 *    x -= (x >> 1) & 0x55..55;   (or pre-masked add form)
 *    x = (x & 0x33..33) + ((x >> 2) & 0x33..33);
 *    x = (x + (x >> 4)) & 0x0f..0f;   (or pre-masked add form)
 *    c = (x * 0x01..01) >> (bits - 8);
 *
 * Each level also recognizes algebraic-folded ((v & (m << sh)) >> sh) forms.
 * AGX counts 16-bit and 32-bit bits in one instruction (and 64-bit in two
 * 32-bit popcounts + one add).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

static uint64_t
repeat_mask(uint64_t pattern64, unsigned bits)
{
   if (bits == 64)
      return pattern64;
   return pattern64 & ((1ull << bits) - 1ull);
}

static bool
is_op(nir_scalar s, nir_op op, unsigned bits)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op &&
          s.def->bit_size == bits;
}

static bool
is_imm(nir_scalar s, uint64_t v)
{
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == v;
}

static bool
same(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

/* s = v & m */
static bool
match_and(nir_scalar s, uint64_t m, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iand, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      if (is_imm(nir_scalar_chase_alu_src(s, i), m)) {
         *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         return true;
      }
   }
   return false;
}

/* s = v & const_mask */
static bool
match_and_const(nir_scalar s, unsigned bits, nir_scalar *v, uint64_t *mask_out)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iand, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(c)) {
         *mask_out = nir_scalar_as_uint(c);
         *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         return true;
      }
   }
   return false;
}

/* s = v >> sh */
static bool
match_shr(nir_scalar s, unsigned sh, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_ushr, bits) || !is_imm(nir_scalar_chase_alu_src(s, 1), sh))
      return false;
   *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   return true;
}

/* s = (v >> sh) & m, or ((v & (m << sh)) >> sh), or unmasked (v >> (bits/2)) */
static bool
match_shifted_mask(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   nir_scalar tmp;
   if (match_and(s, m, bits, &tmp) && match_shr(tmp, sh, bits, v))
      return true;

   uint64_t hi_mask = repeat_mask(m << sh, bits);
   if ((hi_mask >> sh) == m && match_shr(s, sh, bits, &tmp) &&
       match_and(tmp, hi_mask, bits, v))
      return true;

   if (sh * 2 == bits && m == ((1ull << sh) - 1ull) &&
       match_shr(s, sh, bits, v))
      return true;

   return false;
}

/* s = v + (v >> sh) */
static bool
match_add_shr(nir_scalar s, unsigned sh, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iadd, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      nir_scalar b;
      if (match_shr(nir_scalar_chase_alu_src(s, 1 - i), sh, bits, &b) &&
          same(a, b)) {
         *v = a;
         return true;
      }
   }
   return false;
}

/* s = (v & m) + ((v >> sh) & m) (accepting (v & (m << sh)) >> sh and unmasked
 * half-width final shift). */
static bool
match_level_masked(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iadd, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a, b;
      if (match_and(nir_scalar_chase_alu_src(s, i), m, bits, &a) &&
          match_shifted_mask(nir_scalar_chase_alu_src(s, 1 - i), m, sh, bits,
                             &b) &&
          same(a, b)) {
         *v = a;
         return true;
      }
   }
   return false;
}

/* s = (v & m) + ((v >> sh) & m) OR (v + (v >> sh)) & m (valid for sh >= 4). */
static bool
match_level_either(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   if (match_level_masked(s, m, sh, bits, v))
      return true;

   nir_scalar tmp;
   return match_and(s, m, bits, &tmp) && match_add_shr(tmp, sh, bits, v);
}

/* Level 1: 2-bit pair counts via add or Hacker's Delight subtract form. */
static bool
match_level1(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t m1 = repeat_mask(UINT64_C(0x5555555555555555), bits);
   if (match_level_masked(s, m1, 1, bits, x))
      return true;

   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_isub, bits))
      return false;

   nir_scalar xx = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar t;
   if (!match_shifted_mask(nir_scalar_chase_alu_src(s, 1), m1, 1, bits, &t) ||
       !same(t, xx))
      return false;

   *x = xx;
   return true;
}

/* Levels 1..3 producing per-byte popcounts in [0, 8]. */
static bool
match_byte_sums(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t m2 = repeat_mask(UINT64_C(0x3333333333333333), bits);
   const uint64_t m3 = repeat_mask(UINT64_C(0x0f0f0f0f0f0f0f0f), bits);
   nir_scalar l2, l1;
   return match_level_either(s, m3, 4, bits, &l2) &&
          match_level_masked(l2, m2, 2, bits, &l1) &&
          match_level1(l1, bits, x);
}

static bool
match_multiply(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t mul = repeat_mask(UINT64_C(0x0101010101010101), bits);
   nir_scalar p;
   if (!match_shr(s, bits - 8, bits, &p) || !is_op(p, nir_op_imul, bits))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      if (is_imm(nir_scalar_chase_alu_src(p, i), mul)) {
         nir_scalar q = nir_scalar_chase_movs(nir_scalar_chase_alu_src(p, 1 - i));
         return match_byte_sums(q, bits, x);
      }
   }

   return false;
}

/* Pre-masked final iadd tree (16/32/64-bit). */
static bool
match_tree_add(nir_scalar s, unsigned bits, nir_scalar *x)
{
   if (bits == 16) {
      nir_scalar b3;
      return match_level_masked(s, UINT64_C(0x00ff), 8, 16, &b3) &&
             match_byte_sums(b3, 16, x);
   }

   const uint64_t m4 = repeat_mask(UINT64_C(0x00ff00ff00ff00ff), bits);
   if (bits == 32) {
      nir_scalar l4, b3;
      return match_level_masked(s, UINT64_C(0x0000ffff), 16, 32, &l4) &&
             match_level_either(l4, m4, 8, 32, &b3) &&
             match_byte_sums(b3, 32, x);
   }

   nir_scalar l5, l4, b3;
   return match_level_masked(s, UINT64_C(0x00000000ffffffff), 32, 64, &l5) &&
          match_level_either(l5, UINT64_C(0x0000ffff0000ffff), 16, 64, &l4) &&
          match_level_either(l4, m4, 8, 64, &b3) &&
          match_byte_sums(b3, 64, x);
}

/* Post-masked final iand tree (e.g. Hacker's Delight (v + (v >> 16)) & 0x3f). */
static bool
match_tree_and(nir_scalar s, unsigned bits, nir_scalar *x)
{
   nir_scalar inner;
   uint64_t mask;
   if (!match_and_const(s, bits, &inner, &mask))
      return false;

   if (bits == 16) {
      if ((mask & UINT64_C(0x1f)) != UINT64_C(0x1f) ||
          (mask & ~UINT64_C(0xff)) != 0)
         return false;
      nir_scalar b3;
      return match_add_shr(inner, 8, 16, &b3) && match_byte_sums(b3, 16, x);
   }

   const uint64_t m4 = repeat_mask(UINT64_C(0x00ff00ff00ff00ff), bits);
   if (bits == 32) {
      if ((mask & UINT64_C(0x3f)) != UINT64_C(0x3f))
         return false;
      nir_scalar l4, b3;
      if (!match_add_shr(inner, 16, 32, &l4))
         return false;
      /* Masked level 4 leaves bits [0..15] clean; unmasked level 4 leaves
       * garbage in byte 1, so mask must clear bits >= 8. */
      if ((mask & ~UINT64_C(0xffff)) == 0 &&
          match_level_either(l4, m4, 8, 32, &b3) && match_byte_sums(b3, 32, x))
         return true;
      return (mask & ~UINT64_C(0xff)) == 0 && match_add_shr(l4, 8, 32, &b3) &&
             match_byte_sums(b3, 32, x);
   }

   if ((mask & UINT64_C(0x7f)) != UINT64_C(0x7f))
      return false;
   nir_scalar l5, l4, b3;
   if (!match_add_shr(inner, 32, 64, &l5))
      return false;

   if ((mask & ~UINT64_C(0xffffffff)) == 0 &&
       match_level_either(l5, UINT64_C(0x0000ffff0000ffff), 16, 64, &l4) &&
       match_level_either(l4, m4, 8, 64, &b3) && match_byte_sums(b3, 64, x))
      return true;

   return (mask & ~UINT64_C(0xff)) == 0 && match_add_shr(l5, 16, 64, &l4) &&
          match_add_shr(l4, 8, 64, &b3) && match_byte_sums(b3, 64, x);
}

static bool
pass(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const unsigned bits = alu->def.bit_size;
   if ((bits != 16 && bits != 32 && bits != 64) ||
       alu->def.num_components != 1)
      return false;

   if (alu->op != nir_op_iadd && alu->op != nir_op_ushr &&
       alu->op != nir_op_iand)
      return false;

   nir_scalar s = nir_get_scalar(&alu->def, 0), x;
   bool matched = false;
   if (alu->op == nir_op_iadd)
      matched = match_tree_add(s, bits, &x);
   else if (alu->op == nir_op_iand)
      matched = match_tree_and(s, bits, &x);
   else
      matched = match_multiply(s, bits, &x);

   if (!matched)
      return false;

   b->cursor = nir_after_instr(&alu->instr);
   nir_def *src = nir_channel(b, x.def, x.comp);
   nir_def *count;
   if (bits == 32) {
      count = nir_bit_count(b, src);
   } else if (bits == 16) {
      count = nir_u2u16(b, nir_bit_count(b, src));
   } else {
      nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, src);
      count = nir_u2u64(b, nir_iadd(b, nir_bit_count(b, lo),
                                    nir_bit_count(b, hi)));
   }
   nir_def_rewrite_uses(&alu->def, count);
   return true;
}

bool
agx_nir_opt_popcount_idiom(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, pass, nir_metadata_control_flow, NULL);
}

/*
 * Lowest-set-bit clear sharing (x & (x - 1) -> x ^ (x & -x)):
 *
 * Bitmask iteration loops using findLSB(mask) + (mask &= mask - 1) lower
 * findLSB on architectures with native ffs (AGX2, AGX3C, AGX3D) to
 * ufind_msb(mask & -mask). When the same basic block already computes
 * bit = mask & -mask and mask has no other live uses after bit except
 * mask & (mask - 1), replace mask & (mask - 1) with mask ^ bit immediately
 * after bit. This is bit-exact for all integers (including 0 and INT_MIN),
 * eliminates the (mask - 1) subtract, and kills old mask immediately without
 * extending bit's live range.
 */

#define AGX_BITMASK_CLEAR_MAX_OPS 32

struct bitmask_iso_entry {
   nir_alu_instr *alu;
   nir_alu_instr *neg_alu;
   nir_scalar x;
   unsigned x_src_idx;
   unsigned pos;
};

struct bitmask_clr_entry {
   nir_alu_instr *alu;
   nir_alu_instr *sub_alu;
   nir_scalar x;
   unsigned pos;
};

static bool
match_isolate_lowest_bit(nir_alu_instr *alu, nir_scalar *x_out,
                         unsigned *x_src_idx, nir_alu_instr **neg_alu_out)
{
   const unsigned bits = alu->def.bit_size;
   if (alu->op != nir_op_iand || alu->def.num_components != 1 ||
       (bits != 16 && bits != 32 && bits != 64))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s_x = nir_scalar_chase_movs(nir_scalar_resolved(
         alu->src[1 - i].src.ssa, alu->src[1 - i].swizzle[0]));
      nir_scalar s_neg = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[0]));

      if (is_op(s_neg, nir_op_ineg, bits)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s_neg, 0));
         if (same(a, s_x)) {
            *x_out = s_x;
            *x_src_idx = 1 - i;
            *neg_alu_out = nir_def_as_alu(s_neg.def);
            return true;
         }
      } else if (is_op(s_neg, nir_op_isub, bits) &&
                 is_imm(nir_scalar_chase_alu_src(s_neg, 0), 0)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s_neg, 1));
         if (same(a, s_x)) {
            *x_out = s_x;
            *x_src_idx = 1 - i;
            *neg_alu_out = nir_def_as_alu(s_neg.def);
            return true;
         }
      }
   }

   return false;
}

static bool
match_clear_lowest_bit(nir_alu_instr *alu, nir_scalar *x_out,
                       nir_alu_instr **sub_alu_out)
{
   const unsigned bits = alu->def.bit_size;
   if (alu->op != nir_op_iand || alu->def.num_components != 1 ||
       (bits != 16 && bits != 32 && bits != 64))
      return false;

   const uint64_t all_ones = repeat_mask(~UINT64_C(0), bits);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s_x = nir_scalar_chase_movs(nir_scalar_resolved(
         alu->src[1 - i].src.ssa, alu->src[1 - i].swizzle[0]));
      nir_scalar s_sub = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[0]));

      if (is_op(s_sub, nir_op_iadd, bits)) {
         for (unsigned k = 0; k < 2; ++k) {
            if (is_imm(nir_scalar_chase_alu_src(s_sub, k), all_ones)) {
               nir_scalar a =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s_sub, 1 - k));
               if (same(a, s_x)) {
                  *x_out = s_x;
                  *sub_alu_out = nir_def_as_alu(s_sub.def);
                  return true;
               }
            }
         }
      } else if (is_op(s_sub, nir_op_isub, bits) &&
                 is_imm(nir_scalar_chase_alu_src(s_sub, 1), 1)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s_sub, 0));
         if (same(a, s_x)) {
            *x_out = s_x;
            *sub_alu_out = nir_def_as_alu(s_sub.def);
            return true;
         }
      }
   }

   return false;
}

static bool
instr_precedes_in_block(nir_instr *a, nir_instr *b)
{
   for (nir_instr *p = nir_instr_prev(b); p; p = nir_instr_prev(p)) {
      if (p == a)
         return true;
   }
   return false;
}

static bool
x_dies_at_clear_after_iso(nir_def *x_def, nir_block *block,
                          nir_alu_instr *iso_alu, nir_alu_instr *neg_alu,
                          nir_alu_instr *clr_alu, nir_alu_instr *sub_alu)
{
   nir_foreach_use_including_if(use, x_def) {
      if (nir_src_is_if(use)) {
         nir_block *if_blk = nir_src_get_block(use);
         if (if_blk == block || !nir_block_dominates(if_blk, block))
            return false;
         continue;
      }

      nir_instr *u = nir_src_use_instr(use);
      if (u == &iso_alu->instr || u == &neg_alu->instr ||
          u == &clr_alu->instr || u == &sub_alu->instr)
         continue;

      if (u->block == block) {
         if (!instr_precedes_in_block(u, &iso_alu->instr))
            return false;
         continue;
      }

      /* Reject phi uses in successor blocks and any non-dominating uses. */
      if (u->type == nir_instr_type_phi ||
          !nir_block_dominates(u->block, block))
         return false;
   }
   return true;
}

static bool
opt_bitmask_clear_block(nir_builder *b, nir_block *block)
{
   struct bitmask_iso_entry isos[AGX_BITMASK_CLEAR_MAX_OPS];
   struct bitmask_clr_entry clrs[AGX_BITMASK_CLEAR_MAX_OPS];
   unsigned num_isos = 0;
   unsigned num_clrs = 0;
   unsigned pos = 0;

   nir_foreach_instr(instr, block) {
      ++pos;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_iand)
         continue;

      nir_scalar x;
      unsigned x_src_idx = 0;
      nir_alu_instr *neg_alu = NULL;
      nir_alu_instr *sub_alu = NULL;
      if (match_isolate_lowest_bit(alu, &x, &x_src_idx, &neg_alu)) {
         if (num_isos < AGX_BITMASK_CLEAR_MAX_OPS) {
            isos[num_isos++] = (struct bitmask_iso_entry){
               .alu = alu,
               .neg_alu = neg_alu,
               .x = x,
               .x_src_idx = x_src_idx,
               .pos = pos,
            };
         }
      } else if (match_clear_lowest_bit(alu, &x, &sub_alu)) {
         if (num_clrs < AGX_BITMASK_CLEAR_MAX_OPS) {
            clrs[num_clrs++] = (struct bitmask_clr_entry){
               .alu = alu,
               .sub_alu = sub_alu,
               .x = x,
               .pos = pos,
            };
         }
      }
   }

   if (num_isos == 0 || num_clrs == 0)
      return false;

   bool progress = false;
   for (unsigned i = 0; i < num_clrs; ++i) {
      nir_alu_instr *clr = clrs[i].alu;
      /* Only rewrite when (x - 1) is single-use so it becomes dead. */
      if (!list_is_singular(&clrs[i].sub_alu->def.uses))
         continue;

      struct bitmask_iso_entry *match = NULL;

      for (unsigned j = 0; j < num_isos; ++j) {
         if (isos[j].pos < clrs[i].pos &&
             isos[j].alu->def.bit_size == clr->def.bit_size &&
             same(isos[j].x, clrs[i].x)) {
            match = &isos[j];
            break;
         }
      }

      if (!match)
         continue;

      /* Require x to have no other live uses after iso (other than clr and
       * its (x - 1) sub) so placing ixor(x, iso) right after iso kills old x
       * immediately without extending live ranges. */
      if (!x_dies_at_clear_after_iso(match->x.def, block, match->alu,
                                     match->neg_alu, clr, clrs[i].sub_alu))
         continue;

      b->cursor = nir_after_instr(&match->alu->instr);
      nir_alu_src *xs = &match->alu->src[match->x_src_idx];
      nir_def *x_val = xs->src.ssa->num_components == 1
                          ? xs->src.ssa
                          : nir_channel(b, xs->src.ssa, xs->swizzle[0]);
      nir_def *rep = nir_ixor(b, x_val, &match->alu->def);
      nir_def_replace(&clr->def, rep);
      progress = true;
   }

   return progress;
}

bool
agx_nir_opt_bitmask_clear_from_isolate(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         impl_progress |= opt_bitmask_clear_block(&b, block);
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}
