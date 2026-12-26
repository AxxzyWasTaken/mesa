/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <string.h>
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "agx_nir.h"

/*
 * A sum of n products needs n operations, and its first multiplication has
 * room for one more addend. Move a lone addition there:
 *
 *    x - (a * b + (c * d + e * f))  ->  -a * b + (-c * d + (-e * f + x))
 *
 * This is 1 - dot(n, m), for example, or the sum of two dot products.
 * nir_opt_algebraic_late does the same for some depths and signs, but never
 * for a constant x. AGX encodes the constant in the multiply-add.
 *
 * Also handles:
 *  - Same-block anti-symmetric fast-math fadd CSE: when a later fast-math
 *    fadd computes the exact negation of an earlier fadd (e.g. b - a beside
 *    a - b, or -x - c beside x + c in CReLU pairs), rewrite it via the earlier
 *    result whenever every consumer absorbs the negation without emitting an
 *    extra fneg and live-range growth is bounded. This eliminates redundant
 *    fadds directly and drops shared operands to single-use so bias addends
 *    can fold into their producer FMA chains.
 *  - FP16 and FP32 multi-chain sum trees: flatten same-block single-use
 *    fast-math fadd/fneg trees into product chains sorted by leaf order and
 *    chain dominating addends/predecessors strictly in place (zero instruction
 *    movement and shrinking partial-sum live ranges), keeping non-in-place
 *    chain moves capped at MAX_MOVE_PRODUCTS.
 *
 * Runs after multiply-add fusion. Only touches operations that allow any
 * reassociation and contraction.
 *
 * AGX3B reads a 16-bit register as an operand of an FP32 multiply-add, but not
 * negated and not next to a constant addend. A product of such a value would
 * need a conversion after the change, so leave those sums alone there.
 */

/* Cap for chains moved out of their original position to meet a late addend. */
#define MAX_MOVE_PRODUCTS 4
/* Cap for in-place chains and flattened sum trees (no instruction movement). */
#define MAX_IN_PLACE_PRODUCTS 64
#define MAX_TREE_TERMS        64
#define MAX_CHAIN_POOL        256
#define MAX_AVAIL_ENTRIES     (MAX_TREE_TERMS * 3)
#define MAX_CSE_EXTEND_DIST   16

static nir_alu_instr *
fast_float(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && def->num_components == 1 &&
                (def->bit_size == 16 || def->bit_size == 32) &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

static nir_alu_instr *
fast_fp32(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && def->num_components == 1 && def->bit_size == 32 &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

static inline uint32_t
float_sign_bit(unsigned bit_size)
{
   return bit_size == 16 ? UINT32_C(0x8000) : UINT32_C(0x80000000);
}

static inline uint32_t
float_bits_mask(unsigned bit_size)
{
   return bit_size == 16 ? UINT32_C(0xffff) : UINT32_C(0xffffffff);
}

static inline bool
float_bits_is_nan(uint32_t bits, unsigned bit_size)
{
   if (bit_size == 16)
      return (bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu) != 0;
   return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
}

static inline bool
float_bits_is_zero(uint32_t bits, unsigned bit_size)
{
   return (bits & (float_bits_mask(bit_size) & ~float_sign_bit(bit_size))) == 0;
}

static bool
scalar_const_non_nan_bits(nir_scalar s, unsigned bit_size, uint32_t *bits_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   uint32_t bits = (uint32_t)nir_scalar_as_uint(s) & float_bits_mask(bit_size);
   if (float_bits_is_nan(bits, bit_size))
      return false;
   *bits_out = bits;
   return true;
}

static nir_scalar
alu_scalar_src(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
}

static bool
multiplies_half(const nir_alu_instr *mul)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_alu_instr *src = nir_def_as_alu_or_null(mul->src[i].src.ssa);
      while (src && src->op == nir_op_fneg)
         src = nir_def_as_alu_or_null(src->src[0].src.ssa);
      if (src && src->op == nir_op_f2f32 && src->src[0].src.ssa->bit_size == 16)
         return true;
   }
   return false;
}

static bool
single_use_is_fsat(const nir_alu_instr *alu)
{
   if (!list_is_singular(&alu->def.uses))
      return false;
   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;
   nir_instr *user = nir_src_use_instr(use);
   return user->type == nir_instr_type_alu &&
          nir_instr_as_alu(user)->op == nir_op_fsat;
}

/* ============================================================================
 * Sub-pass 1: Same-block anti-symmetric fast-math fadd CSE
 * ============================================================================ */

struct neg_fadd_key {
   nir_def *def0;
   nir_def *def1; /* NULL when operand 1 is a constant */
   uint32_t const_bits;
   uint8_t comp0;
   uint8_t comp1;
   uint8_t bit_size;
   uint8_t neg1; /* sign of operand 1 when def1 != NULL */
};

struct neg_fadd_entry {
   struct neg_fadd_key key;
   nir_alu_instr *pos; /* overall_neg == false */
   nir_alu_instr *neg; /* overall_neg == true */
};

static uint32_t
hash_neg_fadd_key(const void *data)
{
   return _mesa_hash_data(data, sizeof(struct neg_fadd_key));
}

static bool
equal_neg_fadd_key(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct neg_fadd_key)) == 0;
}

static nir_scalar
strip_fneg_scalar(nir_scalar s, bool *neg)
{
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg) {
      *neg = !*neg;
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   }
   return s;
}

static bool
build_neg_fadd_key(nir_alu_instr *add, struct neg_fadd_key *key,
                   bool *overall_neg, nir_scalar var_ops[2],
                   unsigned *num_vars)
{
   const unsigned bs = add->def.bit_size;
   const uint32_t sign = float_sign_bit(bs);

   bool neg[2] = {false, false};
   nir_scalar op[2];
   bool is_const[2] = {false, false};
   uint32_t cbits[2] = {0, 0};

   for (unsigned i = 0; i < 2; ++i) {
      op[i] = strip_fneg_scalar(alu_scalar_src(add, i), &neg[i]);
      if (nir_scalar_is_const(op[i])) {
         uint32_t bits = (uint32_t)nir_scalar_as_uint(op[i]) & float_bits_mask(bs);
         if (float_bits_is_nan(bits, bs) || float_bits_is_zero(bits, bs))
            return false;
         if (neg[i]) {
            bits ^= sign;
            neg[i] = false;
         }
         is_const[i] = true;
         cbits[i] = bits;
      }
   }

   if (is_const[0] && is_const[1])
      return false;

   /* Canonicalize order: non-constant first; two variables by (def, comp). */
   bool swap = false;
   if (is_const[0]) {
      swap = true;
   } else if (!is_const[1]) {
      if (op[0].def == op[1].def && op[0].comp == op[1].comp)
         return false;
      if ((uintptr_t)op[1].def < (uintptr_t)op[0].def ||
          (op[1].def == op[0].def && op[1].comp < op[0].comp))
         swap = true;
   }
   if (swap) {
      nir_scalar ts = op[0]; op[0] = op[1]; op[1] = ts;
      bool tn = neg[0]; neg[0] = neg[1]; neg[1] = tn;
      bool tc = is_const[0]; is_const[0] = is_const[1]; is_const[1] = tc;
      uint32_t tb = cbits[0]; cbits[0] = cbits[1]; cbits[1] = tb;
   }

   /* Normalize overall sign so op[0] is always positive in the key. */
   const bool flip = neg[0];
   *overall_neg = flip;

   memset(key, 0, sizeof(*key));
   key->def0 = op[0].def;
   key->comp0 = op[0].comp;
   key->bit_size = bs;

   var_ops[0] = op[0];
   if (is_const[1]) {
      key->def1 = NULL;
      key->const_bits = flip ? (cbits[1] ^ sign) : cbits[1];
      *num_vars = 1;
   } else {
      key->def1 = op[1].def;
      key->comp1 = op[1].comp;
      key->neg1 = (uint8_t)(neg[1] ^ flip);
      var_ops[1] = op[1];
      *num_vars = 2;
   }
   return true;
}

static bool
is_preamble_uniform_scalar(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) == nir_intrinsic_load_preamble;
}

static bool
is_const_or_preamble_uniform(nir_scalar s)
{
   bool neg = false;
   s = strip_fneg_scalar(s, &neg);
   return nir_scalar_is_const(s) || is_preamble_uniform_scalar(s);
}

/* M5/G18G FP32 uniform-ALU FFMA legality after replacing def_alu with -p
 * (mirroring agx3_uniform_alu.c:65-101 and agx3c_canonicalize_float_uniform_neg). */
static bool
m5_ffma_accepts_neg(const nir_alu_instr *user, const nir_alu_instr *def_alu)
{
   bool is_uni[3] = {false, false, false};
   bool is_const[3] = {false, false, false};
   bool is_half_uni[3] = {false, false, false};
   bool post_neg[3] = {false, false, false};

   for (unsigned i = 0; i < 3; ++i) {
      bool neg = false;
      nir_scalar sc =
         strip_fneg_scalar(alu_scalar_src((nir_alu_instr *)user, i), &neg);
      post_neg[i] = neg;
      if (nir_scalar_is_const(sc)) {
         is_const[i] = true;
      } else if (is_preamble_uniform_scalar(sc)) {
         is_uni[i] = true;
      } else if (nir_scalar_is_alu(sc) &&
                 nir_scalar_alu_op(sc) == nir_op_f2f32 &&
                 nir_scalar_chase_alu_src(sc, 0).def->bit_size == 16 &&
                 is_preamble_uniform_scalar(nir_scalar_chase_alu_src(sc, 0))) {
         is_uni[i] = true;
         is_half_uni[i] = true;
      }
   }

   const bool s0 = user->src[0].src.ssa == &def_alu->def;
   const bool s1 = user->src[1].src.ssa == &def_alu->def;
   const bool s2 = user->src[2].src.ssa == &def_alu->def;

   if (s0 && s1) {
      /* (-p) * (-p) = p * p: multiplicand signs stay unchanged. */
   } else if (s0 || s1) {
      const unsigned idx = s0 ? 0 : 1;
      const unsigned other = 1 - idx;
      uint32_t dummy;
      if (!scalar_const_non_nan_bits(alu_scalar_src((nir_alu_instr *)user, other),
                                     32, &dummy))
         post_neg[idx] = !post_neg[idx];
   }
   if (s2)
      post_neg[2] = !post_neg[2];

   /* (-a) * (-b) == a * b cancels both multiplicand negations. */
   if (post_neg[0] && post_neg[1]) {
      post_neg[0] = false;
      post_neg[1] = false;
   }
   const bool prod_neg = post_neg[0] || post_neg[1];

   const bool u0 = is_uni[0];
   const bool u1 = is_uni[1];
   const bool u2 = is_uni[2];

   if (!u0 && !u1) {
      /* R*R+U (or R*R+const that may be promoted to preamble uniform) rejects
       * any negation on M5. */
      if ((u2 || is_const[2]) && (prod_neg || post_neg[2]))
         return false;
      return true;
   }

   if (u0 && u1)
      return true;

   /* Exactly one uniform multiplicand and one register/constant multiplicand. */
   const unsigned ui = u0 ? 0 : 1;
   const unsigned ri = 1 - ui;
   if (is_const[ri])
      return true;

   /* 16-bit uniform multiplicands in f32 FMA cannot carry .neg. */
   if (is_half_uni[ui] && prod_neg)
      return false;

   if (u2)
      return !post_neg[2];

   if (is_const[2])
      return !single_use_is_fsat(user);

   /* Register addend: R*U+R, R*(-U)+R, and plain R*U-R are native; R*U-R
    * rejects any negated multiplicand beside a negated register addend. */
   return !(post_neg[2] && prod_neg);
}

static bool
can_absorb_neg(const nir_shader *shader, const nir_alu_instr *def_alu,
               bool agx3b, bool allow_minmax)
{
   const unsigned bs = def_alu->def.bit_size;
   if (list_is_empty(&def_alu->def.uses))
      return false;

   nir_foreach_use_including_if(use, &def_alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->block != def_alu->instr.block ||
          parent->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *user = nir_instr_as_alu(parent);
      if (user->def.num_components != 1 || user->def.bit_size != bs)
         return false;

      switch (user->op) {
      case nir_op_fneg:
      case nir_op_fabs:
         break;

      case nir_op_fmul: {
         const bool s0 = user->src[0].src.ssa == &def_alu->def;
         const bool s1 = user->src[1].src.ssa == &def_alu->def;
         if (s0 && s1)
            break;
         const unsigned other = s0 ? 1 : 0;
         uint32_t dummy;
         if (scalar_const_non_nan_bits(alu_scalar_src(user, other), bs, &dummy))
            break;
         /* AGX3 HMUL rejects register .neg; AGX3B FP32 mixed-half rejects .neg.
          * M5 saturating uniform FMUL (fsat(R * U)) also rejects register .neg
          * and cannot rewrite through FFMA(R, -U, -0.0) without losing .sat. */
         if (bs == 16 || (agx3b && multiplies_half(user)))
            return false;
         if (bs == 32 && !agx3b &&
             is_preamble_uniform_scalar(alu_scalar_src(user, other)) &&
             single_use_is_fsat(user))
            return false;
         break;
      }

      case nir_op_ffma: {
         const bool s0 = user->src[0].src.ssa == &def_alu->def;
         const bool s1 = user->src[1].src.ssa == &def_alu->def;
         const bool s2 = user->src[2].src.ssa == &def_alu->def;
         if (s0 || s1) {
            if (s0 && s1) {
               /* (-p) * (-p) = p * p: zero negation on multiplicands. */
            } else {
               const unsigned other = s0 ? 1 : 0;
               uint32_t dummy;
               const bool const_partner = scalar_const_non_nan_bits(
                  alu_scalar_src(user, other), bs, &dummy);
               if (!const_partner) {
                  if (bs == 32 && agx3b && multiplies_half(user))
                     return false;
                  /* AGX3 HFMA(r, r, imm) cannot carry .neg on multiplicands,
                   * and AGX3B saturated HFMA rejects .neg (agx_opt_cse.c). */
                  if (bs == 16 &&
                      (nir_src_is_const(user->src[2].src) ||
                       (agx3b && single_use_is_fsat(user))))
                     return false;
               }
            }
         }
         if (s2) {
            if (bs == 32 && agx3b && multiplies_half(user))
               return false;
            if (bs == 16 && agx3b && single_use_is_fsat(user))
               return false;
         }
         if (bs == 32 && !agx3b && !m5_ffma_accepts_neg(user, def_alu))
            return false;
         break;
      }

      case nir_op_fadd:
         /* AGX3B HADD rejects .neg (legalizing to HFMA + mov_imm 1.0h); M5
          * saturated HADD also rejects .neg (matching agx_opt_cse.c). */
         if (bs == 16 && (agx3b || single_use_is_fsat(user)))
            return false;
         /* M5 FP32 uniform FADD(R, U) only allows .neg on the uniform, not on
          * the register operand. */
         if (bs == 32 && !agx3b &&
             (is_const_or_preamble_uniform(alu_scalar_src(user, 0)) ||
              is_const_or_preamble_uniform(alu_scalar_src(user, 1))))
            return false;
         break;

      case nir_op_fmax:
      case nir_op_fmin:
      case nir_op_fmax_agx:
      case nir_op_fmin_agx: {
         if (!allow_minmax)
            return false;
         const unsigned ftz =
            bs == 16 ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16
                     : FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
         if (shader->info.float_controls_execution_mode & ftz)
            return false;
         const bool s0 = user->src[0].src.ssa == &def_alu->def;
         const bool s1 = user->src[1].src.ssa == &def_alu->def;
         if (s0 == s1)
            return false;
         const unsigned other = s0 ? 1 : 0;
         uint32_t cbits = 0;
         if (!scalar_const_non_nan_bits(alu_scalar_src(user, other), bs, &cbits))
            return false;
         /* Keep +0.0 inline (no -0.0 materialization) only when signed zero is
          * not preserved on this min/max. */
         if (cbits == 0 && (user->fp_math_ctrl & nir_fp_preserve_signed_zero))
            return false;
         if (!can_absorb_neg(shader, user, agx3b, false))
            return false;
         break;
      }

      default:
         return false;
      }
   }

   return true;
}

static void
apply_absorbed_neg(nir_builder *b, nir_alu_instr *old_alu, nir_def *pos_def,
                   unsigned bit_size)
{
   const uint32_t sign = float_sign_bit(bit_size);

   while (!list_is_empty(&old_alu->def.uses)) {
      nir_src *use = list_first_entry(&old_alu->def.uses, nir_src, use_link);
      nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));

      b->cursor = nir_before_instr(&user->instr);
      b->fp_math_ctrl = nir_fp_fast_math;

      switch (user->op) {
      case nir_op_fneg:
         nir_def_rewrite_uses(&user->def, pos_def);
         nir_src_rewrite(&user->src[0].src, pos_def);
         user->src[0].swizzle[0] = 0;
         break;

      case nir_op_fabs:
         nir_src_rewrite(&user->src[0].src, pos_def);
         user->src[0].swizzle[0] = 0;
         break;

      case nir_op_fmul: {
         const bool s0 = user->src[0].src.ssa == &old_alu->def;
         const bool s1 = user->src[1].src.ssa == &old_alu->def;
         if (s0 && s1) {
            nir_src_rewrite(&user->src[0].src, pos_def);
            nir_src_rewrite(&user->src[1].src, pos_def);
            user->src[0].swizzle[0] = 0;
            user->src[1].swizzle[0] = 0;
         } else {
            const unsigned idx = s0 ? 0 : 1;
            const unsigned other = 1 - idx;
            uint32_t cbits = 0;
            if (scalar_const_non_nan_bits(alu_scalar_src(user, other),
                                          bit_size, &cbits)) {
               nir_def *neg_c = nir_imm_intN_t(b, cbits ^ sign, bit_size);
               nir_def_instr(neg_c)->index = user->instr.index;
               nir_src_rewrite(&user->src[other].src, neg_c);
               user->src[other].swizzle[0] = 0;
               nir_src_rewrite(&user->src[idx].src, pos_def);
               user->src[idx].swizzle[0] = 0;
            } else {
               nir_def *neg_p = nir_fneg(b, pos_def);
               nir_def_instr(neg_p)->index = user->instr.index;
               nir_src_rewrite(&user->src[idx].src, neg_p);
               user->src[idx].swizzle[0] = 0;
            }
         }
         break;
      }

      case nir_op_ffma: {
         const bool s0 = user->src[0].src.ssa == &old_alu->def;
         const bool s1 = user->src[1].src.ssa == &old_alu->def;
         const bool s2 = user->src[2].src.ssa == &old_alu->def;
         nir_def *neg_p = NULL;
         if (s0 && s1) {
            nir_src_rewrite(&user->src[0].src, pos_def);
            nir_src_rewrite(&user->src[1].src, pos_def);
            user->src[0].swizzle[0] = 0;
            user->src[1].swizzle[0] = 0;
         } else if (s0 || s1) {
            const unsigned idx = s0 ? 0 : 1;
            const unsigned other = 1 - idx;
            uint32_t cbits = 0;
            if (scalar_const_non_nan_bits(alu_scalar_src(user, other),
                                          bit_size, &cbits)) {
               nir_def *neg_c = nir_imm_intN_t(b, cbits ^ sign, bit_size);
               nir_def_instr(neg_c)->index = user->instr.index;
               nir_src_rewrite(&user->src[other].src, neg_c);
               user->src[other].swizzle[0] = 0;
               nir_src_rewrite(&user->src[idx].src, pos_def);
               user->src[idx].swizzle[0] = 0;
            } else {
               neg_p = nir_fneg(b, pos_def);
               nir_def_instr(neg_p)->index = user->instr.index;
               nir_src_rewrite(&user->src[idx].src, neg_p);
               user->src[idx].swizzle[0] = 0;
            }
         }
         if (s2) {
            if (!neg_p) {
               neg_p = nir_fneg(b, pos_def);
               nir_def_instr(neg_p)->index = user->instr.index;
            }
            nir_src_rewrite(&user->src[2].src, neg_p);
            user->src[2].swizzle[0] = 0;
         }
         break;
      }

      case nir_op_fadd: {
         nir_def *neg_p = nir_fneg(b, pos_def);
         nir_def_instr(neg_p)->index = user->instr.index;
         for (unsigned s = 0; s < 2; ++s) {
            if (user->src[s].src.ssa == &old_alu->def) {
               nir_src_rewrite(&user->src[s].src, neg_p);
               user->src[s].swizzle[0] = 0;
            }
         }
         break;
      }

      case nir_op_fmax:
      case nir_op_fmin:
      case nir_op_fmax_agx:
      case nir_op_fmin_agx: {
         const unsigned idx = user->src[0].src.ssa == &old_alu->def ? 0 : 1;
         const unsigned other = 1 - idx;
         uint32_t cbits = 0;
         UNUSED bool ok = scalar_const_non_nan_bits(alu_scalar_src(user, other),
                                                    bit_size, &cbits);
         assert(ok);
         const uint32_t neg_cbits = cbits == 0 ? 0 : (cbits ^ sign);
         nir_def *neg_c = nir_imm_intN_t(b, neg_cbits, bit_size);
         nir_def_instr(neg_c)->index = user->instr.index;

         b->fp_math_ctrl = user->fp_math_ctrl;
         nir_def *s0 = idx == 0 ? pos_def : neg_c;
         nir_def *s1 = idx == 0 ? neg_c : pos_def;
         nir_def *flipped;
         if (user->op == nir_op_fmax)
            flipped = nir_fmin(b, s0, s1);
         else if (user->op == nir_op_fmin)
            flipped = nir_fmax(b, s0, s1);
         else if (user->op == nir_op_fmax_agx)
            flipped = nir_fmin_agx(b, s0, s1);
         else
            flipped = nir_fmax_agx(b, s0, s1);
         nir_def_instr(flipped)->index = user->instr.index;

         apply_absorbed_neg(b, user, flipped, bit_size);
         /* Detach user from old_alu without unlinking it during traversal;
          * nir_opt_dce removes it cleanly after the pass. */
         nir_src_rewrite(&user->src[idx].src, pos_def);
         user->src[idx].swizzle[0] = 0;
         break;
      }

      default:
         UNREACHABLE("unexpected user in apply_absorbed_neg");
      }
   }
}

static bool
use_reads_component(const nir_src *use, uint8_t comp)
{
   if (nir_src_is_if(use))
      return true;
   const nir_instr *instr = nir_src_use_instr(use);
   if (instr->type != nir_instr_type_alu)
      return true;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const unsigned n_in = nir_op_infos[alu->op].num_inputs;
   for (unsigned s = 0; s < n_in; ++s) {
      if (&alu->src[s].src != use)
         continue;
      const unsigned n_comp = nir_ssa_alu_instr_src_components(alu, s);
      for (unsigned c = 0; c < n_comp; ++c) {
         if (alu->src[s].swizzle[c] == comp)
            return true;
      }
      return false;
   }
   return true;
}

static bool
single_use_fneg_chain_ends_at(const nir_instr *instr, const nir_instr *target,
                              const nir_block *block)
{
   const nir_instr *cur = instr;
   while (cur->block == block && cur->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(cur);
      if (alu->op != nir_op_fneg || !list_is_singular(&alu->def.uses))
         return false;
      nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
      if (nir_src_is_if(use))
         return false;
      cur = nir_src_use_instr(use);
      if (cur == target)
         return true;
   }
   return false;
}

static bool
operand_killed_at_p_if_q_removed(nir_scalar op, const nir_alu_instr *p,
                                 const nir_alu_instr *q, const nir_block *block)
{
   bool seen_q_use = false;
   nir_foreach_use_including_if(use, op.def) {
      if (!use_reads_component(use, op.comp))
         continue;
      if (nir_src_is_if(use))
         return false;
      const nir_instr *user = nir_src_use_instr(use);
      /* A same-block phi reads along a loop back-edge at block exit, keeping
       * the operand live past q even though phi->index < p->index. */
      if (user->block != block || user->type == nir_instr_type_phi)
         return false;
      if (user == &q->instr ||
          single_use_fneg_chain_ends_at(user, &q->instr, block)) {
         seen_q_use = true;
         continue;
      }
      if (user->index <= p->instr.index)
         continue;
      return false;
   }
   return seen_q_use;
}

static bool
cse_live_range_ok(const nir_alu_instr *p, const nir_alu_instr *q,
                  const nir_scalar var_ops[2], unsigned num_vars,
                  const nir_block *block)
{
   unsigned p_last_use = p->instr.index;
   nir_foreach_use_including_if(use, &p->def) {
      if (nir_src_is_if(use))
         return true;
      const nir_instr *user = nir_src_use_instr(use);
      if (user->block != block || user->type == nir_instr_type_phi ||
          user->index >= q->instr.index)
         return true; /* p is already live at q: zero extra register pressure. */
      if (user->index > p_last_use)
         p_last_use = user->index;
   }

   /* Swapping at least one dead base operand for p adds <= 0 live registers. */
   for (unsigned i = 0; i < num_vars; ++i) {
      if (operand_killed_at_p_if_q_removed(var_ops[i], p, q, block))
         return true;
   }

   /* Otherwise allow only a tiny local extension of p's live range. */
   return q->instr.index > p_last_use &&
          q->instr.index - p_last_use <= MAX_CSE_EXTEND_DIST;
}

static bool
cse_negated_fadds_block(nir_builder *b, nir_block *block, bool agx3b)
{
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *ht =
      _mesa_hash_table_create(mem_ctx, hash_neg_fadd_key, equal_neg_fadd_key);
   bool progress = false;

   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = fast_float(&nir_instr_as_alu(instr)->def);
      if (!alu || alu->op != nir_op_fadd)
         continue;

      struct neg_fadd_key key;
      bool overall_neg = false;
      nir_scalar var_ops[2];
      unsigned num_vars = 0;
      if (!build_neg_fadd_key(alu, &key, &overall_neg, var_ops, &num_vars))
         continue;

      struct hash_entry *he = _mesa_hash_table_search(ht, &key);
      struct neg_fadd_entry *ent = he ? he->data : NULL;
      nir_alu_instr *opp = ent ? (overall_neg ? ent->pos : ent->neg) : NULL;

      if (opp &&
          can_absorb_neg(b->shader, alu, agx3b, true) &&
          cse_live_range_ok(opp, alu, var_ops, num_vars, block)) {
         apply_absorbed_neg(b, alu, &opp->def, alu->def.bit_size);
         progress = true;
         continue;
      }

      if (!ent) {
         ent = rzalloc(mem_ctx, struct neg_fadd_entry);
         ent->key = key;
         _mesa_hash_table_insert(ht, &ent->key, ent);
      }
      if (overall_neg) {
         if (!ent->neg)
            ent->neg = alu;
      } else {
         if (!ent->pos)
            ent->pos = alu;
      }
   }

   ralloc_free(mem_ctx);
   return progress;
}

static bool
cse_negated_fadds(nir_shader *nir, bool agx3b)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         impl_progress |= cse_negated_fadds_block(&b, block, agx3b);
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

/* ============================================================================
 * Sub-pass 2: FP16 + FP32 ordered sum-tree FMA chaining
 * ============================================================================ */

struct sum_chain {
   unsigned pool_off;
   unsigned n;
   unsigned leaf_idx;
   unsigned root_idx;
   nir_instr *leaf_instr;
   nir_scalar root_scalar;
   bool root_neg;
   bool has_seed;
   nir_scalar seed;
   bool seed_neg;
   bool any_neg;
   nir_def *out_def;
};

struct avail_val {
   bool is_const;
   bool is_chain;
   bool neg;
   bool consumed;
   bool depends_on_phi;
   unsigned phi_fma_depth;
   int chain_idx; /* >= 0 when produced by chains[chain_idx] */
   nir_scalar scalar;
   nir_def *def;  /* materialized def (NULL for chain until emitted) */
   unsigned def_idx;
   nir_block *def_block;
};

static bool
scalar_is_phi(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return false;
   s = nir_scalar_chase_movs(s);
   return !nir_scalar_is_const(s) &&
          nir_def_instr(s.def)->type == nir_instr_type_phi;
}

static bool
is_interior_fast_fadd(const nir_alu_instr *add)
{
   const nir_def *cur = &add->def;
   const nir_block *block = add->instr.block;
   const unsigned bs = add->def.bit_size;

   while (list_is_singular(&cur->uses)) {
      nir_src *use = list_first_entry(&cur->uses, nir_src, use_link);
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->block != block || user->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ualu = fast_float(&nir_instr_as_alu(user)->def);
      if (!ualu || ualu->def.bit_size != bs)
         return false;
      if (ualu->op == nir_op_fadd)
         return true;
      if (ualu->op != nir_op_fneg)
         return false;
      cur = &ualu->def;
   }
   return false;
}

static bool
scalar_dominates_target(const struct avail_val *v, const nir_instr *target)
{
   if (v->is_const)
      return true;
   if (v->def_block == target->block)
      return v->def_idx < target->index;
   return nir_block_dominates(v->def_block, target->block);
}

static bool
nir_scalar_dominates_target(nir_scalar s, const nir_instr *target)
{
   if (nir_scalar_is_const(s))
      return true;
   const nir_instr *def = nir_def_instr(s.def);
   if (def->block == target->block)
      return def->index < target->index;
   return nir_block_dominates(def->block, target->block);
}

static bool
negated_chain_cost_ok(nir_alu_instr *const *pool_ops, const bool *pool_neg,
                      unsigned off, unsigned n, unsigned bit_size, bool any_neg)
{
   if (!any_neg || n <= MAX_MOVE_PRODUCTS)
      return true;
   /* Negating a long chain modifies every product; on M5 uniform-ALU FMA,
    * negating a uniform multiplicand widens instructions from 6B to 8B and
    * can materialize immediate addends. Only allow long negated chains when
    * every negated product flips a constant multiplicand directly in NIR. */
   for (unsigned i = 0; i < n; ++i) {
      if (!pool_neg[off + i])
         continue;
      nir_alu_instr *m = pool_ops[off + i];
      uint32_t dummy;
      if (!scalar_const_non_nan_bits(alu_scalar_src(m, 0), bit_size, &dummy) &&
          !scalar_const_non_nan_bits(alu_scalar_src(m, 1), bit_size, &dummy))
         return false;
   }
   return true;
}

static bool
extract_chain(nir_scalar leaf, bool outer_neg, nir_block *block,
              unsigned bit_size, bool agx3b, nir_alu_instr **pool_ops,
              bool *pool_neg, unsigned *pool_used, struct sum_chain *out)
{
   const unsigned saved_pool = *pool_used;
   nir_def *def = leaf.def;
   bool neg = outer_neg;
   unsigned n = 0;
   bool any_neg = false;

   while (true) {
      nir_alu_instr *alu = fast_float(def);
      if (!alu || alu->def.bit_size != bit_size ||
          !list_is_singular(&def->uses) || alu->instr.block != block)
         break;

      if (alu->op == nir_op_fneg) {
         neg = !neg;
         def = alu->src[0].src.ssa;
         continue;
      }

      if (alu->op != nir_op_ffma && alu->op != nir_op_fmul)
         break;

      if (bit_size == 32 && agx3b && multiplies_half(alu)) {
         *pool_used = saved_pool;
         return false;
      }

      if (n == MAX_IN_PLACE_PRODUCTS || *pool_used == MAX_CHAIN_POOL) {
         *pool_used = saved_pool;
         return false;
      }

      pool_ops[*pool_used] = alu;
      pool_neg[*pool_used] = neg;
      (*pool_used)++;
      n++;
      any_neg |= neg;

      if (alu->op == nir_op_fmul) {
         if (!negated_chain_cost_ok(pool_ops, pool_neg, saved_pool, n,
                                    bit_size, any_neg)) {
            *pool_used = saved_pool;
            return false;
         }
         *out = (struct sum_chain){
            .pool_off = saved_pool,
            .n = n,
            .leaf_idx = alu->instr.index,
            .root_idx = pool_ops[saved_pool]->instr.index,
            .leaf_instr = &alu->instr,
            .root_scalar = leaf,
            .root_neg = outer_neg,
            .has_seed = false,
            .any_neg = any_neg,
         };
         return true;
      }

      /* ffma: check if src[2] continues a single-use same-block chain. */
      nir_def *next_def = alu->src[2].src.ssa;
      nir_alu_instr *peek = fast_float(next_def);
      bool continues = false;
      while (peek && peek->def.bit_size == bit_size &&
             list_is_singular(&peek->def.uses) && peek->instr.block == block) {
         if (peek->op == nir_op_fneg) {
            peek = fast_float(peek->src[0].src.ssa);
            continue;
         }
         continues = (peek->op == nir_op_ffma || peek->op == nir_op_fmul);
         break;
      }

      if (!continues) {
         if (!negated_chain_cost_ok(pool_ops, pool_neg, saved_pool, n,
                                    bit_size, any_neg)) {
            *pool_used = saved_pool;
            return false;
         }
         *out = (struct sum_chain){
            .pool_off = saved_pool,
            .n = n,
            .leaf_idx = alu->instr.index,
            .root_idx = pool_ops[saved_pool]->instr.index,
            .leaf_instr = &alu->instr,
            .root_scalar = leaf,
            .root_neg = outer_neg,
            .has_seed = true,
            .seed = alu_scalar_src(alu, 2),
            .seed_neg = neg,
            .any_neg = any_neg,
         };
         return true;
      }

      def = next_def;
   }

   *pool_used = saved_pool;
   return false;
}

static nir_def *
materialize_avail(nir_builder *b, const struct avail_val *v,
                  const struct sum_chain *chains, unsigned bit_size,
                  unsigned anchor_idx)
{
   nir_def *res;
   if (v->is_const) {
      uint32_t bits =
         (uint32_t)nir_scalar_as_uint(v->scalar) & float_bits_mask(bit_size);
      if (v->neg && !float_bits_is_nan(bits, bit_size)) {
         bits ^= float_sign_bit(bit_size);
         res = nir_imm_intN_t(b, bits, bit_size);
         nir_def_instr(res)->index = anchor_idx;
         return res;
      }
      res = nir_imm_intN_t(b, bits, bit_size);
      nir_def_instr(res)->index = anchor_idx;
   } else if (v->is_chain) {
      res = chains[v->chain_idx].out_def;
   } else {
      res = nir_channel(b, v->scalar.def, v->scalar.comp);
      if (res != v->scalar.def)
         nir_def_instr(res)->index = anchor_idx;
   }

   if (v->neg) {
      res = nir_fneg(b, res);
      nir_def_instr(res)->index = anchor_idx;
   }
   return res;
}

static bool
seed_compatible_with_chain(const struct avail_val *v,
                           const struct sum_chain *c,
                           nir_alu_instr *const *pool_ops,
                           const bool *pool_neg, unsigned bit_size)
{
   /* Never extend a loop-carried phi dependency chain beyond MAX_MOVE_PRODUCTS
    * FMAs: longer chains are accumulations, not short dot products, and
    * seeding the loop phi serializes all N products onto the back-edge. */
   if (v->depends_on_phi && v->phi_fma_depth + c->n > MAX_MOVE_PRODUCTS)
      return false;

   /* AGX3 HFMA cannot negate a product beside an immediate addend, so seeding
    * a negated FP16 leaf with a constant materializes the constant unless a
    * multiplicand is a constant whose sign flips directly in NIR. */
   if (bit_size == 16 && v->is_const && pool_neg[c->pool_off + c->n - 1]) {
      nir_alu_instr *leaf = pool_ops[c->pool_off + c->n - 1];
      uint32_t dummy;
      if (!scalar_const_non_nan_bits(alu_scalar_src(leaf, 0), 16, &dummy) &&
          !scalar_const_non_nan_bits(alu_scalar_src(leaf, 1), 16, &dummy))
         return false;
   }
   return true;
}

static nir_def *
emit_chain_with_seed(nir_builder *b, struct sum_chain *c,
                     nir_alu_instr *const *pool_ops, const bool *pool_neg,
                     const struct avail_val *seed_val,
                     const struct sum_chain *chains, bool in_place,
                     bool peeled, nir_alu_instr *root, unsigned bit_size)
{
   nir_alu_instr *leaf_alu = pool_ops[c->pool_off + c->n - 1];
   const uint32_t sign = float_sign_bit(bit_size);

   /* Fast in-place path when no negation needs to be propagated along the
    * chain: update only the innermost leaf instruction and keep the rest of
    * the chain untouched in place. */
   if (in_place && !c->any_neg) {
      b->cursor = nir_before_instr(&leaf_alu->instr);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_def *seed_def =
         materialize_avail(b, seed_val, chains, bit_size, leaf_alu->instr.index);
      if (peeled) {
         assert(leaf_alu->op == nir_op_ffma);
         nir_src_rewrite(&leaf_alu->src[2].src, seed_def);
         leaf_alu->src[2].swizzle[0] = 0;
         return &pool_ops[c->pool_off]->def;
      } else {
         assert(leaf_alu->op == nir_op_fmul);
         nir_def *f0 = nir_ssa_for_alu_src(b, leaf_alu, 0);
         nir_def *f1 = nir_ssa_for_alu_src(b, leaf_alu, 1);
         nir_def *fma = nir_ffma(b, f0, f1, seed_def);
         nir_def_instr(fma)->index = leaf_alu->instr.index;
         nir_def_replace(&leaf_alu->def, fma);
         return c->n == 1 ? fma : &pool_ops[c->pool_off]->def;
      }
   }

   nir_def *sum = NULL;
   for (unsigned i = c->n; i-- > 0;) {
      nir_alu_instr *mul = pool_ops[c->pool_off + i];
      const unsigned anchor_idx =
         in_place ? mul->instr.index : root->instr.index;
      b->cursor = nir_before_instr(in_place ? &mul->instr : &root->instr);
      b->fp_math_ctrl = nir_fp_fast_math;

      if (!sum)
         sum = materialize_avail(b, seed_val, chains, bit_size, anchor_idx);

      nir_def *f0 = NULL;
      nir_def *f1 = NULL;
      if (pool_neg[c->pool_off + i]) {
         uint32_t cbits = 0;
         if (scalar_const_non_nan_bits(alu_scalar_src(mul, 1), bit_size, &cbits)) {
            f0 = nir_ssa_for_alu_src(b, mul, 0);
            f1 = nir_imm_intN_t(b, cbits ^ sign, bit_size);
            nir_def_instr(f1)->index = anchor_idx;
         } else if (scalar_const_non_nan_bits(alu_scalar_src(mul, 0), bit_size,
                                              &cbits)) {
            f0 = nir_imm_intN_t(b, cbits ^ sign, bit_size);
            nir_def_instr(f0)->index = anchor_idx;
            f1 = nir_ssa_for_alu_src(b, mul, 1);
         } else if (is_preamble_uniform_scalar(alu_scalar_src(mul, 1)) &&
                    !is_preamble_uniform_scalar(alu_scalar_src(mul, 0))) {
            /* M5 uniform-ALU FMA (R*U+R / R*U+imm) encodes .neg on the uniform
             * multiplicand, not on the register one. */
            f0 = nir_ssa_for_alu_src(b, mul, 0);
            f1 = nir_fneg(b, nir_ssa_for_alu_src(b, mul, 1));
            nir_def_instr(f1)->index = anchor_idx;
         } else {
            f0 = nir_fneg(b, nir_ssa_for_alu_src(b, mul, 0));
            nir_def_instr(f0)->index = anchor_idx;
            f1 = nir_ssa_for_alu_src(b, mul, 1);
         }
      } else {
         f0 = nir_ssa_for_alu_src(b, mul, 0);
         f1 = nir_ssa_for_alu_src(b, mul, 1);
      }

      sum = nir_ffma(b, f0, f1, sum);
      nir_def_instr(sum)->index = anchor_idx;
   }

   return sum;
}

static bool
fuse_sum_tree(nir_builder *b, nir_alu_instr *root, void *data)
{
   if (root->op != nir_op_fadd || !fast_float(&root->def))
      return false;

   if (is_interior_fast_fadd(root))
      return false;

   const bool agx3b = *(const bool *)data;
   const unsigned bs = root->def.bit_size;
   nir_block *block = root->instr.block;

   /* Flatten maximal same-block single-use fast-math fadd/fneg tree. */
   nir_scalar leaf_sc[MAX_TREE_TERMS];
   bool leaf_neg[MAX_TREE_TERMS];
   unsigned num_leaves = 0;

   struct {
      nir_scalar sc;
      bool neg;
   } stack[MAX_TREE_TERMS * 2];
   unsigned sp = 0;
   stack[sp].sc = nir_get_scalar(&root->def, 0);
   stack[sp].neg = false;
   sp++;

   while (sp > 0) {
      nir_scalar cur = stack[--sp].sc;
      bool neg = stack[sp].neg;

      nir_alu_instr *alu = fast_float(cur.def);
      while (alu && alu->def.bit_size == bs && alu->instr.block == block &&
             alu->op == nir_op_fneg && list_is_singular(&cur.def->uses)) {
         neg = !neg;
         cur = alu_scalar_src(alu, 0);
         alu = fast_float(cur.def);
      }

      if (alu && alu->def.bit_size == bs && alu->instr.block == block &&
          alu->op == nir_op_fadd &&
          (alu == root || list_is_singular(&cur.def->uses))) {
         if (sp + 2 > ARRAY_SIZE(stack))
            return false;
         stack[sp].sc = alu_scalar_src(alu, 1);
         stack[sp].neg = neg;
         sp++;
         stack[sp].sc = alu_scalar_src(alu, 0);
         stack[sp].neg = neg;
         sp++;
         continue;
      }

      if (num_leaves >= MAX_TREE_TERMS)
         return false;
      leaf_sc[num_leaves] = cur;
      leaf_neg[num_leaves] = neg;
      num_leaves++;
   }

   if (num_leaves < 2)
      return false;

   /* Classify leaves into single-use FMA chains vs plain addends. */
   nir_alu_instr *pool_ops[MAX_CHAIN_POOL];
   bool pool_neg[MAX_CHAIN_POOL];
   unsigned pool_used = 0;

   struct sum_chain chains[MAX_TREE_TERMS];
   unsigned nc = 0;

   nir_scalar plain_sc[MAX_TREE_TERMS];
   bool plain_neg[MAX_TREE_TERMS];
   unsigned np = 0;

   for (unsigned i = 0; i < num_leaves; ++i) {
      if (extract_chain(leaf_sc[i], leaf_neg[i], block, bs, agx3b, pool_ops,
                        pool_neg, &pool_used, &chains[nc])) {
         nc++;
      } else {
         plain_sc[np] = leaf_sc[i];
         plain_neg[np] = leaf_neg[i];
         np++;
      }
   }

   if (nc == 0)
      return false;

   /* Insertion-sort chains by ascending leaf_idx (small nc <= 64). */
   for (unsigned i = 1; i < nc; ++i) {
      struct sum_chain key = chains[i];
      unsigned j = i;
      while (j > 0 && chains[j - 1].leaf_idx > key.leaf_idx) {
         chains[j] = chains[j - 1];
         j--;
      }
      chains[j] = key;
   }

   /* Tentatively peel seeded chains whose seed dominates an earlier strictly
    * preceding open/peeled chain, so all chains can fuse in place. */
   bool peeled[MAX_TREE_TERMS] = {false};
   for (unsigned k = 0; k < nc; ++k) {
      if (!chains[k].has_seed)
         continue;
      for (unsigned j = 0; j < k; ++j) {
         if (chains[j].has_seed && !peeled[j])
            continue;
         if (chains[j].root_idx < chains[k].leaf_idx &&
             nir_scalar_dominates_target(chains[k].seed, chains[j].leaf_instr)) {
            peeled[k] = true;
            break;
         }
      }
   }

   /* Dry-run planning loop: guarantee every peeled chain actually gets
    * re-seeded in place before mutating any NIR instruction. */
   struct avail_val avail[MAX_AVAIL_ENTRIES];
   unsigned na = 0;
   bool plan_in_place[MAX_TREE_TERMS];
   int plan_seed[MAX_TREE_TERMS];
   unsigned move_order[MAX_TREE_TERMS];
   unsigned num_moves = 0;
   unsigned fused_count = 0;

   for (unsigned iter = 0; iter <= nc; ++iter) {
      na = 0;
      num_moves = 0;
      fused_count = 0;
      for (unsigned i = 0; i < nc; ++i) {
         plan_in_place[i] = false;
         plan_seed[i] = -1;
      }

      /* Populate initial available values: plain addends, unpeeled seeded
       * chains, and peeled seeds. */
      int peeled_seed_avail[MAX_TREE_TERMS];
      for (unsigned i = 0; i < nc; ++i)
         peeled_seed_avail[i] = -1;

      for (unsigned i = 0; i < np; ++i) {
         nir_scalar s = plain_sc[i];
         const bool c = nir_scalar_is_const(s);
         const nir_instr *di = c ? NULL : nir_def_instr(s.def);
         assert(na < MAX_AVAIL_ENTRIES);
         avail[na++] = (struct avail_val){
            .is_const = c,
            .neg = plain_neg[i],
            .depends_on_phi = scalar_is_phi(s),
            .phi_fma_depth = 0,
            .chain_idx = -1,
            .scalar = s,
            .def_idx = di ? di->index : 0,
            .def_block = di ? di->block : NULL,
         };
      }
      for (unsigned i = 0; i < nc; ++i) {
         if (!chains[i].has_seed)
            continue;
         assert(na < MAX_AVAIL_ENTRIES);
         if (peeled[i]) {
            nir_scalar s = chains[i].seed;
            const bool c = nir_scalar_is_const(s);
            const nir_instr *di = c ? NULL : nir_def_instr(s.def);
            peeled_seed_avail[i] = (int)na;
            avail[na++] = (struct avail_val){
               .is_const = c,
               .neg = chains[i].seed_neg,
               .depends_on_phi = scalar_is_phi(s),
               .phi_fma_depth = 0,
               .chain_idx = -1,
               .scalar = s,
               .def_idx = di ? di->index : 0,
               .def_block = di ? di->block : NULL,
            };
         } else {
            nir_scalar s = chains[i].root_scalar;
            const nir_instr *di = nir_def_instr(s.def);
            const bool phi_seed = scalar_is_phi(chains[i].seed);
            avail[na++] = (struct avail_val){
               .is_const = false,
               .neg = chains[i].root_neg,
               .depends_on_phi = phi_seed,
               .phi_fma_depth = phi_seed ? chains[i].n : 0,
               .chain_idx = -1,
               .scalar = s,
               .def_idx = di->index,
               .def_block = di->block,
            };
         }
      }

      /* Step 1: 100% in-place chaining in ascending leaf order. */
      int untouched_avail[MAX_TREE_TERMS];
      for (unsigned i = 0; i < nc; ++i)
         untouched_avail[i] = -1;

      for (unsigned i = 0; i < nc; ++i) {
         if (chains[i].has_seed && !peeled[i])
            continue;

         /* Pick best dominating available value: prefer latest non-constant
          * (retires a live accumulator immediately), else a constant. */
         int best = -1;
         for (unsigned a = 0; a < na; ++a) {
            if (avail[a].consumed)
               continue;
            if (!scalar_dominates_target(&avail[a], chains[i].leaf_instr))
               continue;
            if (!seed_compatible_with_chain(&avail[a], &chains[i], pool_ops,
                                            pool_neg, bs))
               continue;
            if (best < 0) {
               best = (int)a;
            } else if (avail[best].is_const && !avail[a].is_const) {
               best = (int)a;
            } else if (!avail[best].is_const && !avail[a].is_const &&
                       avail[a].def_block == block &&
                       (avail[best].def_block != block ||
                        avail[a].def_idx > avail[best].def_idx)) {
               best = (int)a;
            }
         }

         assert(na < MAX_AVAIL_ENTRIES);
         if (best >= 0) {
            avail[best].consumed = true;
            plan_in_place[i] = true;
            plan_seed[i] = best;
            fused_count++;
            avail[na++] = (struct avail_val){
               .is_chain = true,
               .depends_on_phi = avail[best].depends_on_phi,
               .phi_fma_depth = avail[best].depends_on_phi
                                   ? avail[best].phi_fma_depth + chains[i].n
                                   : 0,
               .chain_idx = (int)i,
               .def_idx = chains[i].root_idx,
               .def_block = block,
            };
         } else {
            untouched_avail[i] = (int)na;
            avail[na++] = (struct avail_val){
               .is_const = false,
               .neg = chains[i].root_neg,
               .chain_idx = (int)i,
               .scalar = chains[i].root_scalar,
               .def_idx = chains[i].root_idx,
               .def_block = block,
            };
         }
      }

      /* Verify every peeled chain was both re-seeded in place and had its
       * peeled seed consumed by an earlier chain (avoiding dangling seeds
       * that would extend live ranges without reducing fadd count). */
      bool retry = false;
      for (unsigned i = 0; i < nc; ++i) {
         if (peeled[i] &&
             (!plan_in_place[i] || !avail[peeled_seed_avail[i]].consumed)) {
            peeled[i] = false;
            retry = true;
         }
      }
      if (retry)
         continue;

      /* Step 2: Short non-in-place fallback (<= MAX_MOVE_PRODUCTS), matching
       * the original heuristic for late addends and interleaved short chains. */
      while (true) {
         unsigned active = 0;
         for (unsigned a = 0; a < na; ++a)
            active += !avail[a].consumed;
         if (active < 2)
            break;

         int best_c = -1;
         int best_other = -1;
         for (unsigned i = 0; i < nc; ++i) {
            int ua = untouched_avail[i];
            if (ua < 0 || avail[ua].consumed || peeled[i] ||
                chains[i].n > MAX_MOVE_PRODUCTS)
               continue;
            if (best_c >= 0 && chains[i].n >= chains[best_c].n)
               continue;
            for (unsigned a = 0; a < na; ++a) {
               if ((int)a == ua || avail[a].consumed)
                  continue;
               if (!seed_compatible_with_chain(&avail[a], &chains[i],
                                               pool_ops, pool_neg, bs))
                  continue;
               best_c = (int)i;
               best_other = (int)a;
               break;
            }
         }
         if (best_c < 0)
            break;

         int ua = untouched_avail[best_c];

         avail[ua].consumed = true;
         avail[best_other].consumed = true;
         plan_seed[best_c] = best_other;
         move_order[num_moves++] = (unsigned)best_c;
         fused_count++;
         avail[na++] = (struct avail_val){
            .is_chain = true,
            .depends_on_phi = avail[best_other].depends_on_phi,
            .phi_fma_depth = avail[best_other].depends_on_phi
                                ? avail[best_other].phi_fma_depth + chains[best_c].n
                                : 0,
            .chain_idx = best_c,
            .def_idx = root->instr.index,
            .def_block = block,
         };
      }

      break;
   }

   unsigned active_rem = 0;
   for (unsigned a = 0; a < na; ++a)
      active_rem += !avail[a].consumed;

   const unsigned orig_fadds = num_leaves - 1;
   const unsigned rem_fadds = active_rem > 0 ? active_rem - 1 : 0;
   if (fused_count == 0 || rem_fadds >= orig_fadds)
      return false;

   /* Materialize all planned in-place chains in ascending leaf order. */
   for (unsigned i = 0; i < nc; ++i) {
      if (!plan_in_place[i])
         continue;
      chains[i].out_def = emit_chain_with_seed(
         b, &chains[i], pool_ops, pool_neg, &avail[plan_seed[i]], chains, true,
         peeled[i], root, bs);
   }

   /* Materialize any planned short moved chains at root. */
   for (unsigned m = 0; m < num_moves; ++m) {
      const unsigned i = move_order[m];
      chains[i].out_def = emit_chain_with_seed(
         b, &chains[i], pool_ops, pool_neg, &avail[plan_seed[i]], chains, false,
         false, root, bs);
   }

   /* Sum remaining active values at root. */
   b->cursor = nir_before_instr(&root->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   nir_def *total = NULL;
   for (unsigned a = 0; a < na; ++a) {
      if (avail[a].consumed)
         continue;
      nir_def *v =
         materialize_avail(b, &avail[a], chains, bs, root->instr.index);
      if (!total) {
         total = v;
      } else {
         total = nir_fadd(b, total, v);
         nir_def_instr(total)->index = root->instr.index;
      }
   }

   assert(total != NULL);
   nir_def_replace(&root->def, total);
   return true;
}

/* ============================================================================
 * Sub-pass 3: Common multiplier factoring in FP32 FMA chains
 * ============================================================================ */

struct factor_term {
   nir_scalar a;
   nir_scalar b;
   bool neg;
   nir_alu_instr *fma;
   nir_alu_instr *mul;
};

static bool
same_fp32_scalar(nir_scalar a, nir_scalar b)
{
   return nir_scalar_equal(a, b) ||
          (nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
           nir_scalar_as_uint(a) == nir_scalar_as_uint(b));
}

static nir_scalar
strip_fp32_fneg(nir_scalar s, bool *neg, nir_block *block, bool require_single)
{
   while (true) {
      nir_alu_instr *alu = fast_fp32(s.def);
      if (!alu || alu->op != nir_op_fneg || alu->instr.block != block)
         break;
      if (require_single && !list_is_singular(&s.def->uses))
         break;
      *neg = !*neg;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   return s;
}

static nir_scalar
fp32_alu_src(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
}

/* Match a product K * a * b in a fast FP32 fma/fmul whose inner fmul is
 * single-use and in the same block. If `want_k` is non-NULL, match that exact
 * common factor K; otherwise populate `candidates` (up to 6).
 */
static unsigned
match_factor_product(nir_alu_instr *op, nir_block *block, bool agx3b,
                     const nir_scalar *want_k, nir_scalar candidates[6],
                     struct factor_term *out)
{
   if (agx3b && multiplies_half(op))
      return 0;

   unsigned n_cand = 0;
   for (unsigned side = 0; side < 2; ++side) {
      bool neg_outer = false;
      nir_scalar s_mul =
         strip_fp32_fneg(fp32_alu_src(op, side), &neg_outer, block, true);
      nir_scalar s_other =
         strip_fp32_fneg(fp32_alu_src(op, 1 - side), &neg_outer, block, true);

      nir_alu_instr *mul = fast_fp32(s_mul.def);
      if (!mul || mul->op != nir_op_fmul || mul->instr.block != block ||
          !list_is_singular(&mul->def.uses) ||
          (agx3b && multiplies_half(mul)))
         continue;

      bool neg_inner = neg_outer;
      nir_scalar m0 =
         strip_fp32_fneg(fp32_alu_src(mul, 0), &neg_inner, block, true);
      nir_scalar m1 =
         strip_fp32_fneg(fp32_alu_src(mul, 1), &neg_inner, block, true);

      /* Form 1: s_other * (m0 * m1) -> K = s_other, term = (m0, m1) */
      if (want_k) {
         if (same_fp32_scalar(s_other, *want_k)) {
            *out = (struct factor_term){
               .a = m0, .b = m1, .neg = neg_inner, .fma = op, .mul = mul,
            };
            return 1;
         }
      } else if (n_cand < 6) {
         candidates[n_cand++] = s_other;
      }

      /* Form 2: (m0 * m1) * s_other -> K = m0 (term m1, s_other) or K = m1 */
      for (unsigned mi = 0; mi < 2; ++mi) {
         nir_scalar k = mi == 0 ? m0 : m1;
         nir_scalar partner = mi == 0 ? m1 : m0;
         if (want_k) {
            if (same_fp32_scalar(k, *want_k)) {
               *out = (struct factor_term){
                  .a = partner,
                  .b = s_other,
                  .neg = neg_inner,
                  .fma = op,
                  .mul = mul,
               };
               return 1;
            }
         } else if (n_cand < 6) {
            candidates[n_cand++] = k;
         }
      }
   }
   return n_cand;
}

/*
 * Factor a common multiplier K out of a chain of fast-math multiply-adds
 * whose multiplied operands are single-use products:
 *
 *    fma(K, a2*b2, fma(K, a1*b1, fma(K, a0*b0, c)))
 *       -> fma(K, fma(a2, b2, fma(a1, b1, a0*b0)), c)
 *
 * and likewise when K is folded into each inner product:
 *
 *    fma(K*a2, b2, fma(K*a1, b1, fma(K*a0, b0, c)))
 *       -> fma(K, fma(a2, b2, fma(a1, b1, a0*b0)), c)
 *
 * Each chain of n >= 2 terms drops from 2n FP32 operations to n + 1.
 */
static bool
factor_common_fma(nir_builder *b, nir_alu_instr *root, void *data)
{
   if (root->op != nir_op_ffma || !fast_fp32(&root->def))
      return false;

   const bool agx3b = *(const bool *)data;
   nir_block *block = root->instr.block;

   nir_scalar candidates[6];
   unsigned n_cand =
      match_factor_product(root, block, agx3b, NULL, candidates, NULL);
   if (!n_cand)
      return false;

   /* Only start at the outermost FMA of a common-factor chain so sub-chains
    * are not prematurely broken, while still factoring a chain whose result
    * feeds an unrelated outer FMA addend. */
   if (list_is_singular(&root->def.uses)) {
      nir_src *use = list_first_entry(&root->def.uses, nir_src, use_link);
      if (!nir_src_is_if(use)) {
         nir_instr *user = nir_src_use_instr(use);
         if (user->block == block && user->type == nir_instr_type_alu) {
            nir_alu_instr *ualu = nir_instr_as_alu(user);
            if (fast_fp32(&ualu->def) && ualu->op == nir_op_ffma &&
                fp32_alu_src(ualu, 2).def == &root->def) {
               struct factor_term dummy;
               for (unsigned ci = 0; ci < n_cand; ++ci) {
                  if (match_factor_product(ualu, block, agx3b, &candidates[ci],
                                           NULL, &dummy))
                     return false;
               }
            }
         }
      }
   }

   struct factor_term best_terms[MAX_MOVE_PRODUCTS];
   unsigned best_n = 0;
   nir_scalar best_k = {0};
   nir_scalar best_addend = {0};
   bool best_has_addend = false;

   for (unsigned ci = 0; ci < n_cand; ++ci) {
      nir_scalar k = candidates[ci];
      struct factor_term terms[MAX_MOVE_PRODUCTS];
      unsigned n = 0;
      nir_alu_instr *cur = root;
      nir_scalar addend = {0};
      bool has_addend = false;

      while (n < MAX_MOVE_PRODUCTS) {
         if (!match_factor_product(cur, block, agx3b, &k, NULL, &terms[n]))
            break;
         n++;

         if (cur->op == nir_op_fmul) {
            has_addend = false;
            break;
         }

         nir_scalar acc = fp32_alu_src(cur, 2);
         addend = acc;
         has_addend = true;

         nir_alu_instr *next = fast_fp32(acc.def);
         if (!next || next->instr.block != block ||
             !list_is_singular(&next->def.uses) ||
             (next->op != nir_op_ffma && next->op != nir_op_fmul))
            break;
         cur = next;
      }

      if (n >= 2 && n > best_n) {
         best_n = n;
         best_k = k;
         best_addend = addend;
         best_has_addend = has_addend;
         memcpy(best_terms, terms, n * sizeof(terms[0]));
      }
   }

   if (best_n < 2)
      return false;

   /* Avoid breaking AGX3B half-float FMA rules if we need to negate a term. */
   if (agx3b) {
      for (unsigned i = 0; i < best_n; ++i) {
         if (best_terms[i].neg) {
            for (unsigned s = 0; s < 2; ++s) {
               nir_scalar sc = s == 0 ? best_terms[i].a : best_terms[i].b;
               nir_alu_instr *src = nir_def_as_alu_or_null(sc.def);
               if (src && src->op == nir_op_f2f32 &&
                   src->src[0].src.ssa->bit_size == 16)
                  return false;
            }
         }
      }
   }

   b->cursor = nir_before_instr(&root->instr);
   b->fp_math_ctrl = nir_fp_fast_math;

   nir_def *dot = NULL;
   for (unsigned i = best_n; i-- > 0;) {
      nir_def *a = nir_mov_scalar(b, best_terms[i].a);
      nir_def *bb = nir_mov_scalar(b, best_terms[i].b);
      if (best_terms[i].neg)
         a = nir_fneg(b, a);
      dot = dot ? nir_ffma(b, a, bb, dot) : nir_fmul(b, a, bb);
   }

   nir_def *k_def = nir_mov_scalar(b, best_k);
   nir_def *res = best_has_addend
                     ? nir_ffma(b, k_def, dot, nir_mov_scalar(b, best_addend))
                     : nir_fmul(b, k_def, dot);
   nir_def_replace(&root->def, res);
   return true;
}

bool
agx_nir_fuse_sum_addend(nir_shader *nir, bool agx3b)
{
   /* Two shaders that compute one position must agree on its rounding, and
    * not all of them say so. Keep the pass compute-only: fragment shaders
    * regressed instructions and occupancy in large-game measurements.
    */
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_instr_index);
   }

   bool cse_progress = cse_negated_fadds(nir, agx3b);
   if (cse_progress) {
      /* Remove dead negated fadds/fnegs immediately so shared producers drop
       * to single-use before sum-tree FMA chaining runs. */
      nir_opt_dce(nir);
      nir_foreach_function_impl(impl, nir) {
         nir_metadata_require(impl, nir_metadata_dominance |
                                       nir_metadata_instr_index);
      }
   }

   bool progress = cse_progress;
   bool tree_progress;
   do {
      tree_progress = nir_shader_alu_pass(nir, fuse_sum_tree,
                                          nir_metadata_control_flow, &agx3b);
      if (tree_progress) {
         progress = true;
         nir_opt_dce(nir);
         nir_foreach_function_impl(impl, nir) {
            nir_metadata_require(impl, nir_metadata_dominance |
                                          nir_metadata_instr_index);
         }
      }
   } while (tree_progress);
   progress |= nir_shader_alu_pass(nir, factor_common_fma,
                                   nir_metadata_control_flow, &agx3b);
   return progress;
}
