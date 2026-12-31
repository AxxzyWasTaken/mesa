/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Factor common constant multipliers and sign-split small negative constant
 * multipliers in scalar integer linear combinations:
 *
 *    a * C + b * C  ->  (a + b) * C
 *    (a << k) + (b << k)  ->  (a + b) << k
 *    acc + a * (-C1) + b * (-C2)  ->  acc - (a * C1 + b * C2)
 *
 * In Z / 2^B Z (16- and 32-bit modular integer arithmetic), addition is
 * associative and commutative, multiplication distributes over addition, and
 * left-shifting by 0 < k < B is exact multiplication by 2^k, so this rewrite
 * is bit-exact for all signed and unsigned integer inputs regardless of
 * wrap-around.
 *
 * Symmetric separable convolution / FIR filters repeat weights in pairs, and
 * quantized integer dot products / convolutions frequently carry many small
 * negative weights (-255..-1). AGX's immediate imad only encodes unsigned
 * 8-bit multipliers (0..255), so accumulating negative-weight terms as a
 * positive-weight chain and subtracting once (which fuses into imsub on
 * AGX3B) eliminates 32-bit negative-constant materializations and frees the
 * registers holding them, while flattening nested imadshl/imsubshl subtrees
 * removes redundant tree-merge additions.
 */

#define MAX_LEAVES 128

static bool
is_scalar_int_linear(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1 ||
       (alu->def.bit_size != 16 && alu->def.bit_size != 32))
      return false;

   if (alu->op == nir_op_iadd || alu->op == nir_op_isub)
      return true;

   if (alu->op == nir_op_imadshl_agx || alu->op == nir_op_imsubshl_agx) {
      return nir_src_is_const(alu->src[3].src) &&
             nir_alu_src_as_uint(alu->src[3]) <= 4;
   }

   return false;
}

static bool
is_interior_linear(nir_alu_instr *alu)
{
   if (!list_is_singular(&alu->def.uses))
      return false;

   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;

   nir_instr *user = nir_src_use_instr(use);
   if (user->block != alu->instr.block || !is_scalar_int_linear(user))
      return false;

   nir_alu_instr *ualu = nir_instr_as_alu(user);
   if (ualu->def.bit_size != alu->def.bit_size)
      return false;

   if (ualu->op == nir_op_iadd || ualu->op == nir_op_isub)
      return true;

   /* For imadshl_agx/imsubshl_agx(a, b, c, s), we only flatten into the
    * unshifted addend c (s == 0), or into a when b == 1 (iaddshl/isubshl). */
   unsigned s = nir_alu_src_as_uint(ualu->src[3]);
   if (&ualu->src[2].src == use && s == 0)
      return true;
   if (&ualu->src[0].src == use && nir_src_is_const(ualu->src[1].src) &&
       nir_alu_src_as_uint(ualu->src[1]) == 1)
      return true;
   if (&ualu->src[1].src == use && nir_src_is_const(ualu->src[0].src) &&
       nir_alu_src_as_uint(ualu->src[0]) == 1)
      return true;

   return false;
}

static bool
all_uses_in_block_linear(nir_def *def, nir_block *block)
{
   if (list_is_empty(&def->uses))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->block != block || !is_scalar_int_linear(user))
         return false;

      nir_alu_instr *ualu = nir_instr_as_alu(user);
      if (ualu->def.bit_size != def->bit_size)
         return false;

      if (ualu->op == nir_op_imadshl_agx || ualu->op == nir_op_imsubshl_agx) {
         unsigned s = nir_alu_src_as_uint(ualu->src[3]);
         bool ok_slot = (&ualu->src[2].src == use && s == 0) ||
                        (&ualu->src[0].src == use &&
                         nir_src_is_const(ualu->src[1].src) &&
                         nir_alu_src_as_uint(ualu->src[1]) == 1) ||
                        (&ualu->src[1].src == use &&
                         nir_src_is_const(ualu->src[0].src) &&
                         nir_alu_src_as_uint(ualu->src[0]) == 1);
         if (!ok_slot)
            return false;
      }
   }

   return true;
}

/*
 * Match an in-block pure constant multiply `x * C` (where |C| fits in 2..255,
 * non-power-of-two or small shift), including CSE'd shift-add idioms such as
 * `imadshl_agx(x, 1, x, k)` = `(1 + 2^k) * x` and `imsubshl_agx(x, 1, x, k)`
 * = `(1 - 2^k) * x`.
 */
static bool
match_const_mul_leaf(nir_scalar s, nir_block *block, uint64_t mask,
                     nir_scalar *base_out, uint64_t *coeff_out)
{
   if (!nir_scalar_is_alu(s) || s.def->num_components != 1 ||
       nir_def_instr(s.def)->block != block)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_imul) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1)) {
         *base_out = s0;
         *coeff_out = nir_scalar_as_uint(s1) & mask;
         return true;
      }
      if (nir_scalar_is_const(s0)) {
         *base_out = s1;
         *coeff_out = nir_scalar_as_uint(s0) & mask;
         return true;
      }
      return false;
   }

   if (op == nir_op_imadshl_agx || op == nir_op_imsubshl_agx) {
      nir_alu_instr *alu = nir_scalar_as_alu(s);
      if (!nir_src_is_const(alu->src[3].src))
         return false;
      unsigned shift = nir_alu_src_as_uint(alu->src[3]);
      if (shift < 1 || shift > 4)
         return false;

      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      nir_scalar x;
      if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1)
         x = a;
      else if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1)
         x = b;
      else
         return false;

      if (x.def == c.def && x.comp == c.comp) {
         uint64_t sh = UINT64_C(1) << shift;
         *base_out = x;
         *coeff_out = (op == nir_op_imadshl_agx ? (1 + sh) : (1 - sh)) & mask;
         return true;
      }
      return false;
   }

   if (op == nir_op_iadd || op == nir_op_isub) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar sh = (side == 0) ? s1 : s0;
         nir_scalar plain = (side == 0) ? s0 : s1;
         if (!nir_scalar_is_alu(sh) || nir_scalar_alu_op(sh) != nir_op_ishl)
            continue;
         nir_scalar x = nir_scalar_chase_alu_src(sh, 0);
         nir_scalar k_sc = nir_scalar_chase_alu_src(sh, 1);
         if (!nir_scalar_is_const(k_sc))
            continue;
         unsigned k = nir_scalar_as_uint(k_sc) & (s.def->bit_size - 1);
         if (k < 1 || k > 4 || x.def != plain.def || x.comp != plain.comp)
            continue;
         uint64_t shv = UINT64_C(1) << k;
         uint64_t coeff;
         if (op == nir_op_iadd)
            coeff = (1 + shv) & mask;
         else if (side == 0)
            coeff = (1 - shv) & mask;
         else
            coeff = (shv - 1) & mask;
         *base_out = x;
         *coeff_out = coeff;
         return true;
      }
   }

   return false;
}

static bool
is_single_use_in_block(nir_scalar s, nir_block *block)
{
   return nir_scalar_is_alu(s) && s.def->num_components == 1 &&
          list_is_singular(&s.def->uses) &&
          nir_def_instr(s.def)->block == block;
}

static nir_scalar
alu_src_scalar(nir_scalar s, unsigned alu_src_idx)
{
   nir_alu_instr *alu = nir_scalar_as_alu(s);
   nir_scalar out = {
      .def = alu->src[alu_src_idx].src.ssa,
      .comp = alu->src[alu_src_idx].swizzle[s.comp],
   };
   return out;
}

static nir_scalar
chase_single_use_movs_and_negs(nir_scalar s, nir_block *block, bool *neg)
{
   while (is_single_use_in_block(s, block)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_mov) {
         s = alu_src_scalar(s, 0);
      } else if (op == nir_op_ineg) {
         *neg = !(*neg);
         s = alu_src_scalar(s, 0);
      } else {
         break;
      }
   }
   return s;
}

struct signed_leaf {
   nir_scalar s;
   bool neg;
};

struct var_mul {
   nir_scalar a;
   nir_scalar b;
   bool neg;
};

struct lin_term {
   nir_scalar base;
   uint64_t coeff;
   bool from_mul_mask;
};

struct scaled_group {
   uint64_t factor;
   unsigned pos_count;
   unsigned neg_count;
   nir_scalar pos_items[MAX_LEAVES];
   nir_scalar neg_items[MAX_LEAVES];
};

/* Heap-allocated per-pass scratchpad so factor_iadd_tree() keeps a tiny
 * stack frame even on application threads with 256-512 KB stacks. */
struct factor_tree_scratch {
   struct signed_leaf stack[MAX_LEAVES];
   struct signed_leaf leaves[MAX_LEAVES];
   struct lin_term terms[MAX_LEAVES];
   struct var_mul var_muls[MAX_LEAVES];
   nir_scalar plain_pos[MAX_LEAVES];
   nir_scalar plain_neg[MAX_LEAVES];
   struct scaled_group groups[MAX_LEAVES];
};

static bool
is_small_pow2(uint64_t f)
{
   return util_is_power_of_two_nonzero(f) && (unsigned)(ffsll(f) - 1) <= 4;
}

static bool
emit_as_shift(uint64_t f)
{
   return util_is_power_of_two_nonzero(f) && (f <= 16 || f >= 256);
}

static bool
is_neg_byte_const(uint64_t c, uint64_t mask)
{
   uint64_t mag = (-c) & mask;
   return mag >= 2 && mag <= 255;
}

static bool
add_lin_term(struct lin_term *terms, unsigned *num_terms,
             uint64_t *const_sum, nir_scalar base, uint64_t coeff,
             bool from_mul_mask, uint64_t mask, bool *merged_same_base)
{
   coeff &= mask;
   if (coeff == 0)
      return true;

   nir_scalar resolved = nir_scalar_chase_movs(base);
   if (nir_scalar_is_const(resolved)) {
      uint64_t c = nir_scalar_as_uint(resolved) & mask;
      *const_sum = (*const_sum + ((c * coeff) & mask)) & mask;
      return true;
   }

   for (unsigned i = 0; i < *num_terms; ++i) {
      if (terms[i].base.def == base.def && terms[i].base.comp == base.comp) {
         terms[i].coeff = (terms[i].coeff + coeff) & mask;
         terms[i].from_mul_mask |= from_mul_mask;
         *merged_same_base = true;
         return true;
      }
   }

   if (*num_terms >= MAX_LEAVES)
      return false;

   terms[(*num_terms)++] = (struct lin_term){
      .base = base,
      .coeff = coeff,
      .from_mul_mask = from_mul_mask,
   };
   return true;
}

static bool
factor_iadd_tree(nir_builder *b, nir_alu_instr *root,
                 struct factor_tree_scratch *scratch)
{
   nir_block *block = root->instr.block;
   const unsigned bit_size = root->def.bit_size;
   const uint64_t mask = BITFIELD64_MASK(bit_size);
   const uint64_t sign_bit = UINT64_C(1) << (bit_size - 1);

   /* Flatten single-use in-block iadd/isub/imadshl_agx/imsubshl_agx nodes. */
   struct signed_leaf *stack = scratch->stack;
   struct signed_leaf *leaves = scratch->leaves;
   struct lin_term *terms = scratch->terms;
   struct var_mul *var_muls = scratch->var_muls;
   unsigned sp = 0;
   unsigned num_leaves = 0;
   unsigned num_terms = 0;
   unsigned num_var_muls = 0;
   uint64_t const_sum = 0;
   bool merged_same_base = false;
   unsigned orig_neg_byte_muls = 0;
   unsigned orig_imad_nodes = 0;
   unsigned orig_imad_merges = 0;
   unsigned orig_shifted_imad_splits = 0;
   unsigned expanded_multiuse_pos_muls = 0;
   unsigned expanded_multiuse_neg_muls = 0;

   stack[sp++] = (struct signed_leaf){
      .s = nir_get_scalar(&root->def, 0),
      .neg = false,
   };

   while (sp > 0) {
      struct signed_leaf cur = stack[--sp];
      nir_scalar s =
         (cur.s.def == &root->def)
            ? cur.s
            : chase_single_use_movs_and_negs(cur.s, block, &cur.neg);

      const bool expand =
         (s.def == &root->def) || is_single_use_in_block(s, block);
      if (expand && nir_scalar_is_alu(s)) {
         nir_alu_instr *alu = nir_scalar_as_alu(s);
         if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
            if (num_leaves + num_terms + sp + 2 > MAX_LEAVES)
               return false;
            nir_scalar s0 = alu_src_scalar(s, 0);
            nir_scalar s1 = alu_src_scalar(s, 1);
            const bool sub = alu->op == nir_op_isub;
            if (is_single_use_in_block(s0, block) &&
                is_single_use_in_block(s1, block)) {
               nir_op op0 = nir_scalar_alu_op(s0);
               nir_op op1 = nir_scalar_alu_op(s1);
               bool im0 = op0 == nir_op_imadshl_agx || op0 == nir_op_imsubshl_agx;
               bool im1 = op1 == nir_op_imadshl_agx || op1 == nir_op_imsubshl_agx;
               if (im0 && im1)
                  orig_imad_merges++;
            }
            stack[sp++] = (struct signed_leaf){
               .s = s1,
               .neg = sub ? !cur.neg : cur.neg,
            };
            stack[sp++] = (struct signed_leaf){
               .s = s0,
               .neg = cur.neg,
            };
            continue;
         } else if ((alu->op == nir_op_imadshl_agx ||
                     alu->op == nir_op_imsubshl_agx) &&
                    nir_src_is_const(alu->src[3].src) &&
                    nir_alu_src_as_uint(alu->src[3]) <= 4) {
            if (num_leaves + num_terms + num_var_muls + sp + 2 > MAX_LEAVES)
               return false;
            orig_imad_nodes++;
            const bool is_sub = alu->op == nir_op_imsubshl_agx;
            const unsigned shift = nir_alu_src_as_uint(alu->src[3]);
            const bool add_neg = is_sub ? !cur.neg : cur.neg;

            nir_scalar a = alu_src_scalar(s, 0);
            nir_scalar b_sc = alu_src_scalar(s, 1);
            nir_scalar c = alu_src_scalar(s, 2);

            /* Addend term: c << shift */
            if (shift == 0) {
               stack[sp++] = (struct signed_leaf){.s = c, .neg = add_neg};
            } else {
               uint64_t coeff = UINT64_C(1) << shift;
               if (add_neg)
                  coeff = (-coeff) & mask;
               if (!add_lin_term(terms, &num_terms, &const_sum, c, coeff, false,
                                 mask, &merged_same_base))
                  return false;
            }

            /* Product term: a * b_sc */
            nir_scalar ar = nir_scalar_chase_movs(a);
            nir_scalar br = nir_scalar_chase_movs(b_sc);
            bool a_const = nir_scalar_is_const(ar);
            bool b_const = nir_scalar_is_const(br);
            if (a_const && b_const) {
               uint64_t p = (nir_scalar_as_uint(ar) * nir_scalar_as_uint(br)) & mask;
               const_sum = (const_sum + (cur.neg ? ((-p) & mask) : p)) & mask;
            } else if (a_const || b_const) {
               uint64_t cv = nir_scalar_as_uint(a_const ? ar : br) & mask;
               nir_scalar base = a_const ? b_sc : a;
               if (cv == 0) {
                  /* zero product */
               } else if (cv == 1) {
                  /* iaddshl/isubshl: flatten base too */
                  stack[sp++] = (struct signed_leaf){.s = base, .neg = cur.neg};
               } else if (cv == mask) {
                  stack[sp++] = (struct signed_leaf){.s = base, .neg = !cur.neg};
               } else {
                  if (shift > 0)
                     orig_shifted_imad_splits++;
                  if (is_neg_byte_const(cv, mask))
                     orig_neg_byte_muls++;
                  uint64_t coeff = cur.neg ? ((-cv) & mask) : cv;
                  if (!add_lin_term(terms, &num_terms, &const_sum, base, coeff,
                                    false, mask, &merged_same_base))
                     return false;
               }
            } else {
               if (shift > 0)
                  orig_shifted_imad_splits++;
               if (num_var_muls >= MAX_LEAVES)
                  return false;
               var_muls[num_var_muls++] = (struct var_mul){
                  .a = a,
                  .b = b_sc,
                  .neg = cur.neg,
               };
            }
            continue;
         }
      }

      if (num_leaves >= MAX_LEAVES)
         return false;
      leaves[num_leaves++] = (struct signed_leaf){.s = s, .neg = cur.neg};
   }

   if (num_leaves + num_terms + num_var_muls < 2)
      return false;

   for (unsigned i = 0; i < num_leaves; ++i) {
      nir_scalar s = leaves[i].s;
      bool neg = leaves[i].neg;
      nir_scalar resolved = nir_scalar_chase_movs(s);
      if (nir_scalar_is_const(resolved)) {
         uint64_t c = nir_scalar_as_uint(resolved) & mask;
         const_sum = (const_sum + (neg ? ((-c) & mask) : c)) & mask;
         continue;
      }

      uint64_t raw_c = 1;
      nir_scalar base = s;
      bool from_mul_mask = false;

      if (is_single_use_in_block(s, block)) {
         nir_op op = nir_scalar_alu_op(s);
         if (op == nir_op_imul) {
            nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
            nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
            if (nir_scalar_is_const(s1)) {
               raw_c = nir_scalar_as_uint(s1) & mask;
               base = s0;
               if (is_neg_byte_const(raw_c, mask))
                  orig_neg_byte_muls++;
               if (raw_c == mask)
                  from_mul_mask = true;
            } else if (nir_scalar_is_const(s0)) {
               raw_c = nir_scalar_as_uint(s0) & mask;
               base = s1;
               if (is_neg_byte_const(raw_c, mask))
                  orig_neg_byte_muls++;
               if (raw_c == mask)
                  from_mul_mask = true;
            }
         } else if (op == nir_op_ishl) {
            nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
            nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
            if (nir_scalar_is_const(s1)) {
               unsigned k = nir_scalar_as_uint(s1) & (bit_size - 1);
               if (k > 0) {
                  raw_c = (UINT64_C(1) << k) & mask;
                  base = s0;
               }
            }
         }
      } else if (nir_scalar_is_alu(s) && s.def->num_components == 1 &&
                 all_uses_in_block_linear(s.def, block)) {
         nir_scalar mb;
         uint64_t mc = 0;
         if (match_const_mul_leaf(s, block, mask, &mb, &mc)) {
            uint64_t mag = (mc & sign_bit) ? ((-mc) & mask) : mc;
            if (mag >= 2 && mag <= 255 && !is_small_pow2(mag)) {
               raw_c = mc;
               base = mb;
               uint64_t eff_preview = neg ? ((-raw_c) & mask) : raw_c;
               if (eff_preview & sign_bit)
                  expanded_multiuse_neg_muls++;
               else
                  expanded_multiuse_pos_muls++;
            }
         }
      }

      if (raw_c == 0)
         continue;

      uint64_t eff = neg ? ((-raw_c) & mask) : raw_c;
      if (!add_lin_term(terms, &num_terms, &const_sum, base, eff, from_mul_mask,
                        mask, &merged_same_base))
         return false;
   }

   nir_scalar *plain_pos = scratch->plain_pos;
   nir_scalar *plain_neg = scratch->plain_neg;
   unsigned num_plain_pos = 0, num_plain_neg = 0;

   struct scaled_group *groups = scratch->groups;
   unsigned num_groups = 0;

   for (unsigned i = 0; i < num_terms; ++i) {
      uint64_t eff = terms[i].coeff & mask;
      if (eff == 0)
         continue;
      if (eff == 1) {
         plain_pos[num_plain_pos++] = terms[i].base;
         continue;
      }
      if (eff == mask && !terms[i].from_mul_mask) {
         plain_neg[num_plain_neg++] = terms[i].base;
         continue;
      }

      bool item_neg = false;
      uint64_t mag = eff;
      if (eff != sign_bit && eff != mask && (eff & sign_bit)) {
         mag = (-eff) & mask;
         item_neg = true;
      }

      unsigned idx = num_groups;
      for (unsigned g = 0; g < num_groups; ++g) {
         if (groups[g].factor == mag) {
            idx = g;
            break;
         }
      }
      if (idx == num_groups) {
         groups[num_groups].factor = mag;
         groups[num_groups].pos_count = 0;
         groups[num_groups].neg_count = 0;
         num_groups++;
      }
      if (item_neg)
         groups[idx].neg_items[groups[idx].neg_count++] = terms[i].base;
      else
         groups[idx].pos_items[groups[idx].pos_count++] = terms[i].base;
   }

   unsigned num_pos_mul_groups = 0;
   unsigned num_neg_mul_groups = 0;
   unsigned num_neg_byte_groups = 0;
   unsigned num_neg_small_shifts = 0;
   bool has_shared_factor = false;
   for (unsigned g = 0; g < num_groups; ++g) {
      const uint64_t f = groups[g].factor;
      const bool small_shift = is_small_pow2(f);
      const bool all_neg = groups[g].pos_count == 0;
      if (!small_shift && groups[g].pos_count + groups[g].neg_count >= 2)
         has_shared_factor = true;
      if (all_neg) {
         if (small_shift) {
            num_neg_small_shifts++;
         } else {
            num_neg_mul_groups++;
            if (f >= 2 && f <= 255)
               num_neg_byte_groups++;
         }
      } else if (!small_shift) {
         num_pos_mul_groups++;
      }
   }

   unsigned num_pos_var_muls = 0, num_neg_var_muls = 0;
   for (unsigned i = 0; i < num_var_muls; ++i) {
      if (var_muls[i].neg)
         num_neg_var_muls++;
      else
         num_pos_var_muls++;
   }

   /* Profitable when we:
    *  1. Factor a repeated non-small-pow2 multiplier or merge duplicate bases,
    *  2. Eliminate negative-byte constant materializations (-255..-2) by
    *     accumulating negative-weight terms positively and subtracting once
    *     (fusing into imsub when a positive multiply is present, or reusing an
    *     existing subtraction), or
    *  3. Flatten an existing imadshl/imsubshl tree that had tree-merge iadds
    *     or shifted-imad splits on AGX3.
    */
   bool profitable = has_shared_factor;
   if (orig_neg_byte_muls >= 2 && num_neg_byte_groups >= 2)
      profitable = true;
   if (orig_neg_byte_muls >= 1 && num_neg_byte_groups >= 1 &&
       (num_plain_neg >= 1 || num_neg_small_shifts >= 1 ||
        num_neg_var_muls >= 1 || num_pos_mul_groups >= 1 ||
        num_pos_var_muls >= 1))
      profitable = true;
   if (orig_imad_nodes > 0 &&
       (orig_imad_merges > 0 || orig_shifted_imad_splits > 0))
      profitable = true;
   if (merged_same_base && orig_imad_nodes > 0)
      profitable = true;
   if (expanded_multiuse_pos_muls > 0)
      profitable = true;
   if (expanded_multiuse_neg_muls > 0 &&
       (num_pos_mul_groups > 0 || num_pos_var_muls > 0 ||
        num_plain_neg + num_neg_mul_groups + num_neg_small_shifts +
           num_neg_var_muls >= 2))
      profitable = true;

   if (!profitable)
      return false;

   b->cursor = nir_before_instr(&root->instr);

   const bool const_is_small_pos = const_sum >= 1 && const_sum <= 255;
   const bool const_is_small_neg =
      const_sum != 0 && ((-const_sum) & mask) >= 1 &&
      ((-const_sum) & mask) <= 255;
   const bool has_neg_chain =
      num_neg_mul_groups > 0 || num_neg_small_shifts > 0 ||
      num_neg_var_muls > 0;

   /* When neg_acc starts with a multiply (imad(..., #0)) and pos_acc will
    * consume neg_acc via imsub, folding a single plain_pos[0] into the first
    * negative multiply as `imsub(neg_mul, plain_pos[0])` uses the otherwise
    * wasted #0 addend slot and saves one iadd instruction:
    *   pos_mul - (neg_mul - p0) == pos_mul - neg_mul + p0. */
   const bool seed_neg_with_plain_pos =
      has_neg_chain && num_plain_neg == 0 && num_plain_pos >= 1 &&
      (num_neg_mul_groups > 0 || num_neg_var_muls > 0) &&
      (num_pos_mul_groups > 0 || num_pos_var_muls > 0);
   unsigned plain_pos_start = 0;

   /* Build the negative-side sum positively so every multiplier in 2..255 uses
    * an inline 8-bit immediate and every small shift uses a positive shifted
    * iadd (AGX3B has no shifted isub). */
   nir_def *neg_acc = NULL;
   if (has_neg_chain) {
      for (unsigned i = 0; i < num_plain_neg; ++i) {
         nir_def *v = nir_mov_scalar(b, plain_neg[i]);
         neg_acc = neg_acc ? nir_iadd(b, neg_acc, v) : v;
      }

      /* Emit non-small-pow2 negative multiplies first, then small shifts. */
      for (unsigned pass = 0; pass < 2; ++pass) {
         for (unsigned g = 0; g < num_groups; ++g) {
            if (groups[g].pos_count != 0)
               continue;
            const uint64_t f = groups[g].factor;
            if (is_small_pow2(f) != (pass == 1))
               continue;

            nir_def *sum = nir_mov_scalar(b, groups[g].neg_items[0]);
            for (unsigned j = 1; j < groups[g].neg_count; ++j)
               sum = nir_iadd(b, sum, nir_mov_scalar(b, groups[g].neg_items[j]));

            nir_def *scaled =
               emit_as_shift(f)
                  ? nir_ishl_imm(b, sum, (unsigned)(ffsll(f) - 1))
                  : nir_imul(b, sum, nir_imm_intN_t(b, f, bit_size));
            if (!neg_acc && pass == 0 && seed_neg_with_plain_pos &&
                plain_pos_start == 0) {
               neg_acc =
                  nir_isub(b, scaled, nir_mov_scalar(b, plain_pos[0]));
               plain_pos_start = 1;
            } else {
               neg_acc = neg_acc ? nir_iadd(b, neg_acc, scaled) : scaled;
            }
         }
      }

      for (unsigned i = 0; i < num_var_muls; ++i) {
         if (!var_muls[i].neg)
            continue;
         nir_def *prod = nir_imul(b, nir_mov_scalar(b, var_muls[i].a),
                                  nir_mov_scalar(b, var_muls[i].b));
         if (!neg_acc && seed_neg_with_plain_pos && plain_pos_start == 0) {
            neg_acc = nir_isub(b, prod, nir_mov_scalar(b, plain_pos[0]));
            plain_pos_start = 1;
         } else {
            neg_acc = neg_acc ? nir_iadd(b, neg_acc, prod) : prod;
         }
      }

      if (const_is_small_neg) {
         neg_acc = nir_iadd(
            b, neg_acc, nir_imm_intN_t(b, (-const_sum) & mask, bit_size));
         const_sum = 0;
      }
   }

   /* Build the positive side. If neg_acc is non-NULL and we have a positive
    * non-small-pow2 multiply (or var_mul), start pos_acc with
    * `isub(first_pos_mul, neg_acc)` so agx_nir_fuse_algebraic_late fuses it
    * directly into a single imsub with zero extra subtraction instruction! */
   nir_def *pos_acc = NULL;
   bool neg_consumed = !neg_acc;

   if (!neg_consumed && (num_pos_mul_groups > 0 || num_pos_var_muls > 0)) {
      /* Defer large const_sum and remaining plain_pos until after the seed imsub. */
   } else {
      if (const_sum != 0 && !const_is_small_pos && !const_is_small_neg) {
         pos_acc = nir_imm_intN_t(b, const_sum, bit_size);
         const_sum = 0;
      }
      for (unsigned i = plain_pos_start; i < num_plain_pos; ++i) {
         nir_def *v = nir_mov_scalar(b, plain_pos[i]);
         pos_acc = pos_acc ? nir_iadd(b, pos_acc, v) : v;
      }
   }

   const bool deferred_plain_pos =
      !neg_consumed && (num_pos_mul_groups > 0 || num_pos_var_muls > 0);

   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned g = 0; g < num_groups; ++g) {
         if (groups[g].pos_count == 0)
            continue;
         const uint64_t f = groups[g].factor;
         if (is_small_pow2(f) != (pass == 1))
            continue;

         nir_def *sum = nir_mov_scalar(b, groups[g].pos_items[0]);
         for (unsigned j = 1; j < groups[g].pos_count; ++j)
            sum = nir_iadd(b, sum, nir_mov_scalar(b, groups[g].pos_items[j]));
         for (unsigned j = 0; j < groups[g].neg_count; ++j)
            sum = nir_isub(b, sum, nir_mov_scalar(b, groups[g].neg_items[j]));

         nir_def *scaled =
            emit_as_shift(f)
               ? nir_ishl_imm(b, sum, (unsigned)(ffsll(f) - 1))
               : nir_imul(b, sum, nir_imm_intN_t(b, f, bit_size));

         if (!neg_consumed && pass == 0) {
            pos_acc = nir_isub(b, scaled, neg_acc);
            neg_consumed = true;
         } else {
            pos_acc = pos_acc ? nir_iadd(b, pos_acc, scaled) : scaled;
         }
      }
   }

   for (unsigned i = 0; i < num_var_muls; ++i) {
      if (var_muls[i].neg)
         continue;
      nir_def *prod = nir_imul(b, nir_mov_scalar(b, var_muls[i].a),
                               nir_mov_scalar(b, var_muls[i].b));
      if (!neg_consumed) {
         prod = nir_isub(b, prod, neg_acc);
         neg_consumed = true;
      }
      /* The small shifts above may have started the sum already. */
      pos_acc = pos_acc ? nir_iadd(b, pos_acc, prod) : prod;
   }

   if (deferred_plain_pos) {
      for (unsigned i = plain_pos_start; i < num_plain_pos; ++i) {
         nir_def *v = nir_mov_scalar(b, plain_pos[i]);
         pos_acc = pos_acc ? nir_iadd(b, pos_acc, v) : v;
      }
   }

   nir_def *acc = pos_acc;
   if (!neg_consumed)
      acc = acc ? nir_isub(b, acc, neg_acc) : nir_ineg(b, neg_acc);

   if (!has_neg_chain) {
      for (unsigned i = 0; i < num_plain_neg; ++i) {
         nir_def *v = nir_mov_scalar(b, plain_neg[i]);
         acc = acc ? nir_isub(b, acc, v) : nir_ineg(b, v);
      }
   }

   if (const_sum != 0) {
      if (const_is_small_neg && acc) {
         acc = nir_isub(
            b, acc, nir_imm_intN_t(b, (-const_sum) & mask, bit_size));
      } else {
         nir_def *c = nir_imm_intN_t(b, const_sum, bit_size);
         acc = acc ? nir_iadd(b, acc, c) : c;
      }
   }

   if (!acc)
      acc = nir_imm_intN_t(b, 0, bit_size);

   nir_def_replace(&root->def, acc);
   return true;
}

bool
agx_nir_opt_factor_const_mul(nir_shader *shader)
{
   bool progress = false;
   struct factor_tree_scratch *scratch = NULL;

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (!is_scalar_int_linear(instr))
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (list_is_empty(&alu->def.uses) || is_interior_linear(alu))
               continue;

            if (!scratch) {
               scratch = malloc(sizeof(*scratch));
               if (!scratch)
                  return progress;
            }

            impl_progress |= factor_iadd_tree(&b, alu, scratch);
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   free(scratch);
   return progress;
}
