/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * 1. Lower groups of byte-paired narrow signed bitfield extracts converted to
 * float (`i2f32(ibfe(word, o, w))` for w in {2, 3, 4}, o + w <= 8, paired with
 * o + 8) into a single 16-bit XOR sign-bit flip plus 16-bit unsigned byte pairs
 * minus 2^(w-1):
 *
 *    s_k = ibfe(W, k, w) = ubfe(W ^ sign_mask, k, w) - 2^(w - 1)
 *
 * Pairing lane `o` with lane `o + 8` packs both unsigned values into the low
 * and high bytes of a single 16-bit half-word:
 *
 *    P16 = ((W16 ^ sign_mask) >> o) & (mask | (mask << 8))
 *    s_o     = u2f32(u2u8(P16))       - 2^(w - 1)
 *    s_{o+8} = u2f32(ushr(P16, 8))    - 2^(w - 1)
 *
 * 2. Lower 32-bit byte-packed 3-bit signed subtractions (`u2f32(q_b) - u2f32(h_b)`
 * where each byte `q_b` of `Q` lies in `[0, 3]` and each byte `h_b` of `H` lies
 * in `{0, 4}`, as in 4-byte Q3_K superblock unpacking) into 16-bit unsigned
 * byte pairs minus 4.0f:
 *
 *    q_b - h_b == (q_b | (h_b ^ 4)) - 4
 *
 * Bit-exact (including +0.0f) for all 8 `(q_b, h_b)` combinations in
 * `{0..3} x {0, 4}`. When `H` comes from an inverted byte-mask shift
 * `(((~M) & (0x01010101 << (s + k))) >> (s + k)) << 2` with `s + k <= 7`, the
 * inversion cancels the `^ 0x04040404` flip and collapses to a single base
 * shift `M >> s` shared across `k in {0..3}` with constant bit shifts.
 *
 * On AGX3C / G18G, agx_opt_agx3_normflt_byte_pairs() decodes each 16-bit byte
 * pair with a single `normflt_agx3(U8NORM)` instruction instead of separate
 * byte extracts, integer subtractions, and scalar conversions, and when the
 * float is immediately added to a shared constant or constant-arm `bcsel` bias
 * (such as IQ1_S / IQ1_M delta) or multiplied by a block scale, the bias and
 * 255.0f scale fold into downstream FMA/scale arithmetic.
 *
 * For the `ibfe` path, requires at least 2 disjoint pairs (>= 4 fields from
 * the same 16-bit word) so the rewrite is strictly fewer instructions even
 * without normflt scale factoring, and caps per-lane consumer fanout at 4:
 * high-fanout dot-product loops (e.g. 8-column GEMV near the 232-248 GPR
 * ceiling) are FMA-dominated with 32+ live unpacked weights, where aligned
 * 64-bit normflt output pairs and low-occupancy latency hurt rather than help.
 */

#define AGX_PACKED_SBFE_MAX_FANOUT 4u

struct sbfe_lane {
   nir_alu_instr *conv; /* i2f32 */
   nir_scalar base;     /* 16-bit or 32-bit scalar source word */
   uint8_t offset;      /* 0..15 */
   uint8_t width;       /* 2..4 */
   uint32_t pos;        /* instruction index within block */
};

struct delta_cache_entry {
   nir_def *orig_delta;
   float bias;
   nir_def *biased_delta;
};

static bool
match_sbfe_conv(nir_alu_instr *conv, nir_block *block, uint32_t pos,
                struct sbfe_lane *out)
{
   if (conv->op != nir_op_i2f32 || conv->def.num_components != 1 ||
       conv->def.bit_size != 32)
      return false;

   nir_scalar s =
      nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&conv->def, 0), 0));
   if (!nir_scalar_is_alu(s) || nir_def_instr(s.def)->block != block ||
       s.def->num_components != 1 || !list_is_singular(&s.def->uses))
      return false;

   nir_alu_instr *ext = nir_def_as_alu(s.def);
   nir_scalar word = {0};
   unsigned offset = 0, width = 0;

   if (ext->op == nir_op_ibitfield_extract) {
      if (ext->def.bit_size != 16 && ext->def.bit_size != 32)
         return false;
      nir_scalar off_s = nir_scalar_chase_alu_src(s, 1);
      nir_scalar wid_s = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(off_s) || !nir_scalar_is_const(wid_s))
         return false;
      offset = nir_scalar_as_uint(off_s);
      width = nir_scalar_as_uint(wid_s);
      word = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   } else if (ext->op == nir_op_ishr) {
      const unsigned bs = ext->def.bit_size;
      if (bs != 16 && bs != 32)
         return false;
      nir_scalar shr_s = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(shr_s))
         return false;
      const unsigned shr = nir_scalar_as_uint(shr_s) & (bs - 1);
      if (shr >= bs)
         return false;
      width = bs - shr;
      nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (nir_scalar_is_alu(inner) &&
          nir_scalar_alu_op(inner) == nir_op_ishl &&
          nir_def_instr(inner.def)->block == block &&
          inner.def->num_components == 1 &&
          list_is_singular(&inner.def->uses)) {
         nir_scalar shl_s = nir_scalar_chase_alu_src(inner, 1);
         if (!nir_scalar_is_const(shl_s))
            return false;
         const unsigned shl = nir_scalar_as_uint(shl_s) & (bs - 1);
         if (shl > shr)
            return false;
         offset = shr - shl;
         word = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
      } else if (bs == 32 && nir_scalar_is_alu(inner) &&
                 nir_scalar_alu_op(inner) == nir_op_pack_32_2x16_split &&
                 nir_def_instr(inner.def)->block == block &&
                 inner.def->num_components == 1 &&
                 list_is_singular(&inner.def->uses) && shr >= 16) {
         offset = shr - 16;
         word = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
      } else if (bs == 16) {
         offset = shr;
         word = inner;
      } else {
         return false;
      }
   } else {
      return false;
   }

   if (width < 2 || width > 4 || offset + width > 16)
      return false;

   /* Unwrap u2u32/i2i32 of a 16-bit word so we operate directly in 16-bit. */
   if (word.def->bit_size == 32 && nir_scalar_is_alu(word)) {
      const nir_op wop = nir_scalar_alu_op(word);
      if (wop == nir_op_u2u32 || wop == nir_op_i2i32) {
         nir_scalar w16 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(word, 0));
         if (w16.def->bit_size == 16)
            word = w16;
      }
   }

   if (word.def->bit_size != 16 && word.def->bit_size != 32)
      return false;

   *out = (struct sbfe_lane){
      .conv = conv,
      .base = word,
      .offset = (uint8_t)offset,
      .width = (uint8_t)width,
      .pos = pos,
   };
   return true;
}

static nir_alu_instr *
sole_fast_fadd_use(nir_alu_instr *conv, nir_block *block, nir_def **other_out)
{
   if (!list_is_singular(&conv->def.uses))
      return NULL;

   nir_src *use = list_first_entry(&conv->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return NULL;

   nir_instr *ui = nir_src_use_instr(use);
   if (ui->block != block || ui->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *add = nir_instr_as_alu(ui);
   if (add->op != nir_op_fadd || add->def.num_components != 1 ||
       add->def.bit_size != 32 || add->fp_math_ctrl != nir_fp_fast_math)
      return NULL;

   const unsigned slot =
      (nir_alu_src *)container_of(use, nir_alu_src, src) - add->src;
   nir_scalar other =
      nir_scalar_chase_movs(nir_scalar_chase_alu_src(nir_get_scalar(&add->def, 0),
                                                     1 - slot));
   if (other.def->num_components != 1 || other.def->bit_size != 32)
      return NULL;

   *other_out = other.def;
   return add;
}

static nir_def *
get_biased_delta(nir_builder *b, nir_block *block, nir_def *delta, float bias,
                 nir_alu_instr *earliest_conv, struct delta_cache_entry *cache,
                 unsigned *ncache, unsigned cap)
{
   for (unsigned i = 0; i < *ncache; ++i) {
      if (cache[i].orig_delta == delta && cache[i].bias == bias)
         return cache[i].biased_delta;
   }

   nir_def *res = NULL;
   nir_scalar ds = nir_get_scalar(delta, 0);
   if (nir_scalar_is_const(ds)) {
      b->cursor = nir_before_instr(&earliest_conv->instr);
      res = nir_imm_float(b, (float)nir_scalar_as_float(ds) - bias);
   } else {
      /* Insert right after delta if it lives in this block, otherwise before
       * earliest_conv (delta dominates the block and earliest_conv dominates
       * every fadd in this group). */
      if (nir_def_instr(delta)->block == block &&
          nir_def_instr(delta)->type != nir_instr_type_phi)
         b->cursor = nir_after_instr(nir_def_instr(delta));
      else if (nir_def_instr(delta)->block == block)
         b->cursor = nir_after_phis(block);
      else
         b->cursor = nir_before_instr(&earliest_conv->instr);

      nir_alu_instr *dalu = nir_def_as_alu_or_null(delta);
      if (dalu && dalu->op == nir_op_bcsel && dalu->def.num_components == 1 &&
          dalu->def.bit_size == 32) {
         nir_scalar s1 = nir_scalar_chase_alu_src(ds, 1);
         nir_scalar s2 = nir_scalar_chase_alu_src(ds, 2);
         if (nir_scalar_is_const(s1) && nir_scalar_is_const(s2)) {
            const float c1 = (float)nir_scalar_as_float(s1);
            const float c2 = (float)nir_scalar_as_float(s2);
            if (isfinite(c1) && isfinite(c2)) {
               nir_def *cond =
                  nir_mov_scalar(b, nir_scalar_chase_alu_src(ds, 0));
               res = nir_bcsel(b, cond, nir_imm_float(b, c1 - bias),
                               nir_imm_float(b, c2 - bias));
            }
         }
      }

      if (!res) {
         b->fp_math_ctrl = nir_fp_fast_math;
         res = nir_fadd_imm(b, delta, -bias);
      }
   }

   if (*ncache < cap) {
      cache[(*ncache)++] = (struct delta_cache_entry){
         .orig_delta = delta,
         .bias = bias,
         .biased_delta = res,
      };
   }
   return res;
}

static unsigned
lane_fanout(nir_alu_instr *conv, nir_block *block)
{
   nir_def *delta = NULL;
   nir_alu_instr *add = sole_fast_fadd_use(conv, block, &delta);
   nir_def *out = add ? &add->def : &conv->def;
   unsigned uses = 0;
   nir_foreach_use_including_if(use, out) {
      /* Ignore dead ALU instructions left by late algebraic FMA fusion before
       * the trailing nir_opt_dce(). */
      if (!nir_src_is_if(use)) {
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type == nir_instr_type_alu &&
             list_is_empty(&nir_instr_as_alu(ui)->def.uses))
            continue;
      }
      uses++;
   }
   return uses;
}

static void
rewrite_lane_conv(nir_builder *b, nir_block *block, nir_alu_instr *conv,
                  nir_alu_instr *earliest_conv, nir_def *u_f32, float bias,
                  struct delta_cache_entry *cache, unsigned *ncache,
                  unsigned cap)
{
   nir_def *delta = NULL;
   nir_alu_instr *add = sole_fast_fadd_use(conv, block, &delta);
   if (add) {
      nir_def *biased_delta =
         get_biased_delta(b, block, delta, bias, earliest_conv, cache, ncache,
                          cap);
      b->cursor = nir_before_instr(&add->instr);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_def *rep = nir_fadd(b, u_f32, biased_delta);
      nir_def_rewrite_uses(&add->def, rep);
      return;
   }

   b->cursor = nir_before_instr(&conv->instr);
   b->fp_math_ctrl = conv->fp_math_ctrl;
   nir_def *rep = nir_fadd_imm(b, u_f32, -bias);
   nir_def_rewrite_uses(&conv->def, rep);
}

static bool
process_block(nir_builder *b, nir_block *block, bool check_high_fanout_only)
{
   struct util_dynarray lanes;
   util_dynarray_init(&lanes, NULL);

   uint32_t pos = 0;
   nir_foreach_instr(instr, block) {
      pos++;
      if (instr->type != nir_instr_type_alu)
         continue;
      struct sbfe_lane lane;
      if (match_sbfe_conv(nir_instr_as_alu(instr), block, pos, &lane))
         util_dynarray_append(&lanes, lane);
   }

   const unsigned nlanes = util_dynarray_num_elements(&lanes, struct sbfe_lane);
   if (nlanes < 4) {
      util_dynarray_fini(&lanes);
      return false;
   }

   bool result = false;
   struct sbfe_lane *arr = lanes.data;

   for (unsigned i = 0; i < nlanes; ++i) {
      const nir_scalar base = arr[i].base;
      const uint8_t width = arr[i].width;

      bool seen = false;
      for (unsigned j = 0; j < i; ++j) {
         if (nir_scalar_equal(arr[j].base, base) && arr[j].width == width) {
            seen = true;
            break;
         }
      }
      if (seen)
         continue;

      /* Collect first occurrence of each bit offset 0..15 for (base, width). */
      int slot[16];
      for (unsigned k = 0; k < 16; ++k)
         slot[k] = -1;
      for (unsigned j = i; j < nlanes; ++j) {
         if (nir_scalar_equal(arr[j].base, base) && arr[j].width == width &&
             slot[arr[j].offset] < 0)
            slot[arr[j].offset] = (int)j;
      }

      /* Greedily select disjoint byte-paired offsets (o, o + 8). */
      uint8_t pairs[8];
      unsigned npairs = 0;
      uint16_t used_bits = 0;
      uint16_t sign_mask = 0;
      nir_alu_instr *earliest_conv = NULL;
      uint32_t earliest_pos = UINT32_MAX;

      for (unsigned o = 0; o + width <= 8; ++o) {
         if (slot[o] < 0 || slot[o + 8] < 0)
            continue;
         const uint16_t field_bits =
            (uint16_t)((BITFIELD_MASK(width) << o) |
                       (BITFIELD_MASK(width) << (o + 8)));
         if (used_bits & field_bits)
            continue;
         used_bits |= field_bits;
         sign_mask |= (uint16_t)(BITFIELD_BIT(o + width - 1) |
                                 BITFIELD_BIT(o + 8 + width - 1));
         pairs[npairs++] = (uint8_t)o;

         const struct sbfe_lane *lo = &arr[slot[o]];
         const struct sbfe_lane *hi = &arr[slot[o + 8]];
         if (lo->pos < earliest_pos) {
            earliest_pos = lo->pos;
            earliest_conv = lo->conv;
         }
         if (hi->pos < earliest_pos) {
            earliest_pos = hi->pos;
            earliest_conv = hi->conv;
         }
      }

      if (npairs < 2)
         continue;

      /* Skip high-fanout FMA-dominated multi-column loops where aligned 64-bit
       * normflt pairs add low-occupancy register/latency pressure. */
      bool high_fanout = false;
      for (unsigned p = 0; p < npairs; ++p) {
         const uint8_t o = pairs[p];
         if (lane_fanout(arr[slot[o]].conv, block) > AGX_PACKED_SBFE_MAX_FANOUT ||
             lane_fanout(arr[slot[o + 8]].conv, block) >
                AGX_PACKED_SBFE_MAX_FANOUT) {
            high_fanout = true;
            break;
         }
      }
      if (check_high_fanout_only) {
         if (high_fanout) {
            result = true;
            break;
         }
         continue;
      }
      if (high_fanout)
         continue;

      /* Emit single 16-bit XOR sign-bit flip before earliest conversion. */
      b->cursor = nir_before_instr(&earliest_conv->instr);
      b->fp_math_ctrl = nir_fp_fast_math;
      nir_def *base_scalar = nir_mov_scalar(b, base);
      nir_def *w16 =
         (base_scalar->bit_size == 16) ? base_scalar : nir_u2u16(b, base_scalar);
      nir_def *y16 = nir_ixor(b, w16, nir_imm_intN_t(b, sign_mask, 16));

      const uint16_t fmask = (uint16_t)BITFIELD_MASK(width);
      const uint16_t pmask = (uint16_t)(fmask | (fmask << 8));
      const float bias = (float)(1u << (width - 1));

      struct delta_cache_entry dcache[8];
      unsigned ndcache = 0;

      for (unsigned p = 0; p < npairs; ++p) {
         const uint8_t o = pairs[p];
         const struct sbfe_lane *lo = &arr[slot[o]];
         const struct sbfe_lane *hi = &arr[slot[o + 8]];

         nir_alu_instr *anchor = lo->pos < hi->pos ? lo->conv : hi->conv;
         b->cursor = nir_before_instr(&anchor->instr);
         b->fp_math_ctrl = nir_fp_fast_math;

         nir_def *shifted = o ? nir_ushr_imm(b, y16, o) : y16;
         nir_def *pair16 = nir_iand_imm(b, shifted, pmask);
         nir_def *u_lo = nir_u2f32(b, nir_u2u8(b, pair16));
         nir_def *u_hi = nir_u2f32(b, nir_ushr_imm(b, pair16, 8));

         rewrite_lane_conv(b, block, lo->conv, earliest_conv, u_lo, bias,
                           dcache, &ndcache, ARRAY_SIZE(dcache));
         rewrite_lane_conv(b, block, hi->conv, earliest_conv, u_hi, bias,
                           dcache, &ndcache, ARRAY_SIZE(dcache));
      }

      result = true;
   }

   util_dynarray_fini(&lanes);
   return result;
}

/*
 * Packed 32-bit 4x3-bit signed subtraction lowering:
 *   fadd(u2f32(q_b), fneg(u2f32(h_b)))  or  fsub(u2f32(q_b), u2f32(h_b))
 * where each byte q_b of Q lies in [0, 3] and each byte h_b of H lies in
 * {0, 4}. Rewrites byte-paired lanes (0, 1) and/or (2, 3) into 16-bit
 * unsigned byte pairs of P = (Q & 0x03030303) | (H ^ 0x04040404) minus 4.0f.
 */

struct packed_3bit_h {
   nir_scalar word;
   bool has_inv_shift;
   nir_scalar inv_src;
   nir_scalar inv_shift;
   nir_scalar inv_base_s;
   unsigned inv_k;
   bool has_inv_direct;
   nir_scalar inv_direct_src;
};

struct packed_3bit_sub_lane {
   nir_alu_instr *sub;
   nir_scalar q_word;
   struct packed_3bit_h h;
   uint8_t byte_idx; /* 0..3 */
   uint32_t pos;
};

static bool
match_const_shl(nir_scalar s, nir_scalar *base_out, unsigned *k_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ishl) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      *base_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      *k_out = nir_scalar_as_uint(sh) & 31u;
      return true;
   }
   if (op == nir_op_imadshl_agx) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0 &&
          nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1 &&
          nir_scalar_is_const(sh)) {
         *base_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
         *k_out = nir_scalar_as_uint(sh) & 31u;
         return true;
      }
   }
   return false;
}

static uint32_t
max_u32_bound(nir_scalar s, unsigned depth)
{
   if (depth > 6)
      return UINT32_MAX;

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return UINT32_MAX;
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);
   if (!nir_scalar_is_alu(s))
      return UINT32_MAX;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_iand) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      uint32_t m0 = max_u32_bound(s0, depth + 1);
      uint32_t m1 = max_u32_bound(s1, depth + 1);
      return MIN2(m0, m1);
   }
   if (op == nir_op_ubitfield_extract || op == nir_op_ubfe) {
      nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(bits))
         return UINT32_MAX;
      unsigned w = nir_scalar_as_uint(bits);
      if (op == nir_op_ubfe)
         w &= 31u;
      if (w == 0)
         return 0;
      if (w < 32)
         return BITFIELD_MASK(w);
      return UINT32_MAX;
   }
   if (op == nir_op_ushr) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return UINT32_MAX;
      return max_u32_bound(nir_scalar_chase_alu_src(s, 0), depth + 1) >>
             (nir_scalar_as_uint(sh) & 31u);
   }
   nir_scalar shl_base = {0};
   unsigned shl_k = 0;
   if (match_const_shl(s, &shl_base, &shl_k)) {
      uint32_t m = max_u32_bound(shl_base, depth + 1);
      if (m <= (UINT32_MAX >> shl_k))
         return m << shl_k;
      return UINT32_MAX;
   }
   if (op == nir_op_iadd) {
      uint32_t m0 = max_u32_bound(nir_scalar_chase_alu_src(s, 0), depth + 1);
      uint32_t m1 = max_u32_bound(nir_scalar_chase_alu_src(s, 1), depth + 1);
      if (m0 <= UINT32_MAX - m1)
         return m0 + m1;
      return UINT32_MAX;
   }
   return UINT32_MAX;
}

static void
split_base_plus_const(nir_scalar s, nir_scalar *base_out, unsigned *k_out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd &&
       s.def->bit_size == 32) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1)) {
         *base_out = nir_scalar_chase_movs(s0);
         *k_out = nir_scalar_as_uint(s1);
         return;
      }
      if (nir_scalar_is_const(s0)) {
         *base_out = nir_scalar_chase_movs(s1);
         *k_out = nir_scalar_as_uint(s0);
         return;
      }
   }
   *base_out = s;
   *k_out = 0;
}

static bool
match_masked_shl_01010101(nir_scalar m, nir_scalar s, nir_scalar *base_s_out,
                          unsigned *k_out, bool *all_4_bytes_out)
{
   m = nir_scalar_chase_movs(m);
   s = nir_scalar_chase_movs(s);

   if (nir_scalar_is_const(m) && nir_scalar_is_const(s)) {
      const uint32_t mc = nir_scalar_as_uint(m);
      const unsigned sh = nir_scalar_as_uint(s) & 31u;
      if (((mc >> sh) & ~0x01010101u) != 0)
         return false;
      *base_s_out = s;
      *k_out = 0;
      *all_4_bytes_out = sh <= 7u && mc == (0x01010101u << sh);
      return true;
   }

   /* Peel constant left shifts on mask m: m = base_m << mk. */
   unsigned mk = 0;
   nir_scalar base_m = m;
   for (unsigned iter = 0; iter < 4; ++iter) {
      nir_scalar inner = {0};
      unsigned k = 0;
      if (!match_const_shl(base_m, &inner, &k) || mk + k >= 32)
         break;
      mk += k;
      base_m = inner;
   }

   if (!nir_scalar_is_alu(base_m) || nir_scalar_alu_op(base_m) != nir_op_ishl ||
       base_m.def->bit_size != 32)
      return false;

   nir_scalar mc_s = nir_scalar_chase_alu_src(base_m, 0);
   nir_scalar ms = nir_scalar_chase_movs(nir_scalar_chase_alu_src(base_m, 1));
   if (!nir_scalar_is_const(mc_s))
      return false;
   const uint32_t mc = nir_scalar_as_uint(mc_s);

   nir_scalar s_base = {0};
   unsigned sk = 0;
   split_base_plus_const(s, &s_base, &sk);
   if (!nir_scalar_equal(ms, s_base) || sk < mk || sk >= 32)
      return false;

   const unsigned diff = sk - mk;
   /* Check that (mc >> diff) is a subset of 0x01010101 and mc has no bits
    * below diff that could survive the right shift by (ms + sk). */
   if (diff >= 32 || (mc & BITFIELD_MASK(diff)) != 0 ||
       ((mc >> diff) & ~0x01010101u) != 0)
      return false;

   const uint32_t base_max = max_u32_bound(ms, 0);
   if (base_max > 31u - sk)
      return false;

   *base_s_out = ms;
   *k_out = sk;
   *all_4_bytes_out = (base_max + sk <= 7u) && (mc == (0x01010101u << diff));
   return true;
}

static bool
match_packed_3bit_h_word(nir_scalar h, struct packed_3bit_h *out)
{
   h = nir_scalar_chase_movs(h);
   if (!nir_scalar_is_alu(h) || h.def->bit_size != 32)
      return false;

   memset(out, 0, sizeof(*out));
   out->word = h;

   /* Case 1: H = iand(X, c) where c subset of 0x04040404. */
   if (nir_scalar_alu_op(h) == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(h, i);
         if (nir_scalar_is_const(c) &&
             (nir_scalar_as_uint(c) & ~0x04040404u) == 0)
            return true;
      }
      return false;
   }

   /* Case 2: H = ishl(X, 2) (or imadshl_agx(0, 1, X, 2)) with X subset of
    * 0x01010101. */
   nir_scalar x = {0};
   unsigned shl_k = 0;
   if (!match_const_shl(h, &x, &shl_k) || shl_k != 2)
      return false;

   x = nir_scalar_chase_movs(x);
   if (!nir_scalar_is_alu(x) || x.def->bit_size != 32)
      return false;

   const nir_op xop = nir_scalar_alu_op(x);
   if (xop == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(x, i);
         nir_scalar y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 1 - i));
         if (nir_scalar_is_const(c) &&
             (nir_scalar_as_uint(c) & ~0x01010101u) == 0) {
            if (nir_scalar_as_uint(c) == 0x01010101u && nir_scalar_is_alu(y) &&
                nir_scalar_alu_op(y) == nir_op_inot) {
               out->has_inv_direct = true;
               out->inv_direct_src =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(y, 0));
            }
            return true;
         }
      }
      return false;
   }

   if (xop == nir_op_ixor) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(x, i);
         nir_scalar y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 1 - i));
         if (!nir_scalar_is_const(c))
            continue;
         const uint32_t cv = nir_scalar_as_uint(c);
         if ((cv & ~0x01010101u) != 0 || !nir_scalar_is_alu(y) ||
             nir_scalar_alu_op(y) != nir_op_iand)
            continue;
         for (unsigned j = 0; j < 2; ++j) {
            nir_scalar yc = nir_scalar_chase_alu_src(y, j);
            if (nir_scalar_is_const(yc) && nir_scalar_as_uint(yc) == cv) {
               if (cv == 0x01010101u) {
                  out->has_inv_direct = true;
                  out->inv_direct_src =
                     nir_scalar_chase_movs(nir_scalar_chase_alu_src(y, 1 - j));
               }
               return true;
            }
         }
      }
      return false;
   }

   if (xop == nir_op_ushr) {
      nir_scalar y_and = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
      nir_scalar shift = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 1));
      if (!nir_scalar_is_alu(y_and) || nir_scalar_alu_op(y_and) != nir_op_iand)
         return false;

      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar m = nir_scalar_chase_alu_src(y_and, i);
         nir_scalar y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(y_and, 1 - i));
         nir_scalar base_s = {0};
         unsigned k = 0;
         bool all_4_bytes = false;
         if (match_masked_shl_01010101(m, shift, &base_s, &k, &all_4_bytes)) {
            if (all_4_bytes && nir_scalar_is_alu(y) &&
                nir_scalar_alu_op(y) == nir_op_inot) {
               out->has_inv_shift = true;
               out->inv_src =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(y, 0));
               out->inv_shift = shift;
               out->inv_base_s = base_s;
               out->inv_k = k;
            }
            return true;
         }
      }
   }

   return false;
}

/* Strip an outer `iand(w, 0x03030303)` so bytes extracted via `iand(w, 0x03030303)`
 * and byte 3 extracted via `ubitfield_extract(w, 24, 2)` resolve to the same
 * underlying 32-bit word `w`. */
static nir_scalar
strip_03030303_mask(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand &&
       s.def->bit_size == 32) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == 0x03030303u)
            return nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
      }
   }
   return s;
}

/* Unwrap a byte extraction (`u2u8`, `& 0xff`, `extract_u16`, `ushr(..., 8*b)`,
 * `ubitfield_extract/ubfe(..., 8*b, 8)`, or 16-bit `unpack_32_2x16_split_{x,y}`
 * / `u2u16`) to its 32-bit source word and byte index (0..3). */
static bool
unwrap_u32_byte(nir_scalar v, bool has_u8, nir_scalar *w32_out,
                uint8_t *byte_out)
{
   v = nir_scalar_chase_movs(v);
   if (v.def->bit_size == 8 && nir_scalar_is_alu(v) &&
       nir_scalar_alu_op(v) == nir_op_u2u8) {
      v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
      has_u8 = true;
   }

   if (v.def->bit_size == 16) {
      if (!nir_scalar_is_alu(v))
         return false;
      if (nir_scalar_alu_op(v) == nir_op_iand) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar c = nir_scalar_chase_alu_src(v, i);
            if (nir_scalar_is_const(c) &&
                (nir_scalar_as_uint(c) & 0xffffu) == 0xffu) {
               v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 1 - i));
               has_u8 = true;
               break;
            }
         }
         if (!nir_scalar_is_alu(v))
            return false;
      }

      unsigned hi_byte = 0;
      if (nir_scalar_alu_op(v) == nir_op_ushr) {
         nir_scalar sh = nir_scalar_chase_alu_src(v, 1);
         if (!nir_scalar_is_const(sh) || (nir_scalar_as_uint(sh) & 15u) != 8u)
            return false;
         v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
         hi_byte = 1;
         if (!nir_scalar_is_alu(v))
            return false;
      } else if (!has_u8) {
         return false;
      }

      const nir_op op = nir_scalar_alu_op(v);
      if (op == nir_op_unpack_32_2x16_split_y) {
         *w32_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
         *byte_out = (uint8_t)(2u + hi_byte);
         return (*w32_out).def->bit_size == 32;
      }
      if (op == nir_op_unpack_32_2x16_split_x || op == nir_op_u2u16) {
         nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
         if (src.def->bit_size != 32)
            return false;
         if (op == nir_op_u2u16 && nir_scalar_is_alu(src) &&
             nir_scalar_alu_op(src) == nir_op_ushr) {
            nir_scalar sh = nir_scalar_chase_alu_src(src, 1);
            if (nir_scalar_is_const(sh) &&
                (nir_scalar_as_uint(sh) & 31u) == 16u) {
               *w32_out =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(src, 0));
               *byte_out = (uint8_t)(2u + hi_byte);
               return true;
            }
         }
         *w32_out = src;
         *byte_out = (uint8_t)hi_byte;
         return true;
      }
      return false;
   }

   if (v.def->bit_size != 32)
      return false;

   if (nir_scalar_is_alu(v) && nir_scalar_alu_op(v) == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(v, i);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == 0xffu) {
            v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 1 - i));
            has_u8 = true;
            break;
         }
      }
   }

   if (nir_scalar_is_alu(v)) {
      const nir_op op = nir_scalar_alu_op(v);
      if (op == nir_op_extract_u16 && has_u8) {
         nir_scalar idx_s = nir_scalar_chase_alu_src(v, 1);
         if (nir_scalar_is_const(idx_s) && nir_scalar_as_uint(idx_s) <= 1u) {
            *w32_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
            *byte_out = (uint8_t)(nir_scalar_as_uint(idx_s) * 2u);
            return true;
         }
      } else if (op == nir_op_ubitfield_extract || op == nir_op_ubfe) {
         nir_scalar off_s = nir_scalar_chase_alu_src(v, 1);
         nir_scalar wid_s = nir_scalar_chase_alu_src(v, 2);
         if (nir_scalar_is_const(off_s) && nir_scalar_is_const(wid_s)) {
            unsigned off = nir_scalar_as_uint(off_s);
            unsigned wid = nir_scalar_as_uint(wid_s);
            if (op == nir_op_ubfe) {
               off &= 31u;
               wid &= 31u;
            }
            if (wid == 8 && off <= 24 && (off & 7u) == 0) {
               *w32_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
               *byte_out = (uint8_t)(off >> 3);
               return true;
            }
         }
      } else if (op == nir_op_ushr) {
         nir_scalar sh_s = nir_scalar_chase_alu_src(v, 1);
         if (nir_scalar_is_const(sh_s)) {
            const unsigned sh = nir_scalar_as_uint(sh_s) & 31u;
            if (sh > 0 && sh <= 24 && (sh & 7u) == 0 && (has_u8 || sh == 24)) {
               *w32_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
               *byte_out = (uint8_t)(sh >> 3);
               return true;
            }
         }
      }
   }

   if (!has_u8)
      return false;
   *w32_out = v;
   *byte_out = 0;
   return true;
}

/* Unwrap `u2f32(byte_extract(W, byte_idx))` where byte `byte_idx` of W is
 * masked to bits [0..1] (value in [0, 3]). */
static bool
match_q_u2f_byte(nir_scalar f, nir_scalar *q_word_out, uint8_t *byte_out)
{
   f = nir_scalar_chase_movs(f);
   if (!nir_scalar_is_alu(f) || nir_scalar_alu_op(f) != nir_op_u2f32 ||
       f.def->bit_size != 32)
      return false;

   nir_scalar v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(f, 0));
   bool has_u8 = false;
   if (v.def->bit_size == 8 && nir_scalar_is_alu(v) &&
       nir_scalar_alu_op(v) == nir_op_u2u8) {
      v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 0));
      has_u8 = true;
   }

   /* Explicit per-lane 2-bit mask or 2-bit extract:
    *   iand(byte, 0x03)  or  ubitfield_extract/ubfe(W, 8*b, 2). */
   if (nir_scalar_is_alu(v)) {
      const nir_op op = nir_scalar_alu_op(v);
      if (op == nir_op_iand) {
         const uint32_t bm =
            v.def->bit_size == 8 ? 0xffu : v.def->bit_size == 16 ? 0xffffu : ~0u;
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar c = nir_scalar_chase_alu_src(v, i);
            if (!nir_scalar_is_const(c))
               continue;
            const uint32_t cv = (uint32_t)nir_scalar_as_uint(c) & bm;
            if ((has_u8 && (cv & 0xffu) == 0x03u) || cv == 0x03u) {
               nir_scalar inner =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(v, 1 - i));
               nir_scalar w32 = {0};
               uint8_t b = 0;
               if (unwrap_u32_byte(inner, true, &w32, &b)) {
                  *q_word_out = strip_03030303_mask(w32);
                  *byte_out = b;
                  return true;
               }
            }
         }
      } else if ((op == nir_op_ubitfield_extract || op == nir_op_ubfe) &&
                 v.def->bit_size == 32) {
         nir_scalar off_s = nir_scalar_chase_alu_src(v, 1);
         nir_scalar wid_s = nir_scalar_chase_alu_src(v, 2);
         if (nir_scalar_is_const(off_s) && nir_scalar_is_const(wid_s)) {
            unsigned off = nir_scalar_as_uint(off_s);
            unsigned wid = nir_scalar_as_uint(wid_s);
            if (op == nir_op_ubfe) {
               off &= 31u;
               wid &= 31u;
            }
            if (wid == 2 && off <= 24 && (off & 7u) == 0) {
               *q_word_out = strip_03030303_mask(
                  nir_scalar_chase_alu_src(v, 0));
               *byte_out = (uint8_t)(off >> 3);
               return true;
            }
         }
      }
   }

   /* Word-level masked byte extract: byte b of `iand(W, C)` where byte b of C
    * is 0x03 (e.g. `0x03030303`). */
   nir_scalar w32 = {0};
   uint8_t b = 0;
   if (!unwrap_u32_byte(v, has_u8, &w32, &b))
      return false;

   if (nir_scalar_is_alu(w32) && nir_scalar_alu_op(w32) == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(w32, i);
         if (!nir_scalar_is_const(c))
            continue;
         const uint32_t shifted = nir_scalar_as_uint(c) >> (8u * b);
         if ((shifted & 0xffu) == 0x03u) {
            *q_word_out =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(w32, 1 - i));
            *byte_out = b;
            return true;
         }
      }
   }
   return false;
}

/* Unwrap `u2f32(byte_extract(H, byte_idx))` where H has nonzero bits subset
 * of 0x04040404. */
static bool
match_h_u2f_byte(nir_scalar f, struct packed_3bit_h *h_out, uint8_t *byte_out)
{
   f = nir_scalar_chase_movs(f);
   if (!nir_scalar_is_alu(f) || nir_scalar_alu_op(f) != nir_op_u2f32 ||
       f.def->bit_size != 32)
      return false;

   nir_scalar h_word = {0};
   uint8_t b = 0;
   if (!unwrap_u32_byte(nir_scalar_chase_alu_src(f, 0), false, &h_word, &b))
      return false;
   if (!match_packed_3bit_h_word(h_word, h_out))
      return false;

   *byte_out = b;
   return true;
}

static bool
match_packed_3bit_sub(nir_alu_instr *sub, uint32_t pos,
                      struct packed_3bit_sub_lane *out)
{
   if (sub->def.num_components != 1 || sub->def.bit_size != 32)
      return false;

   nir_scalar q_src = {0}, h_src = {0};
   if (sub->op == nir_op_fsub) {
      q_src = nir_scalar_chase_alu_src(nir_get_scalar(&sub->def, 0), 0);
      h_src = nir_scalar_chase_alu_src(nir_get_scalar(&sub->def, 0), 1);
   } else if (sub->op == nir_op_fadd) {
      bool found = false;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar neg = nir_scalar_chase_movs(
            nir_scalar_chase_alu_src(nir_get_scalar(&sub->def, 0), i));
         if (nir_scalar_is_alu(neg) && nir_scalar_alu_op(neg) == nir_op_fneg &&
             neg.def->bit_size == 32) {
            q_src =
               nir_scalar_chase_alu_src(nir_get_scalar(&sub->def, 0), 1 - i);
            h_src = nir_scalar_chase_alu_src(neg, 0);
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   } else {
      return false;
   }

   nir_scalar q_word = {0};
   struct packed_3bit_h h = {0};
   uint8_t q_byte = 0, h_byte = 0;
   if (!match_q_u2f_byte(q_src, &q_word, &q_byte) ||
       !match_h_u2f_byte(h_src, &h, &h_byte) || q_byte != h_byte)
      return false;

   *out = (struct packed_3bit_sub_lane){
      .sub = sub,
      .q_word = q_word,
      .h = h,
      .byte_idx = q_byte,
      .pos = pos,
   };
   return true;
}

static nir_def *
emit_packed_3bit_h_pos(nir_builder *b, const struct packed_3bit_h *h)
{
   if (h->has_inv_shift) {
      nir_def *src = nir_mov_scalar(b, h->inv_src);
      if (h->inv_k <= 3 && max_u32_bound(h->inv_base_s, 0) <= 4) {
         nir_def *base =
            (nir_scalar_is_const(h->inv_base_s) &&
             nir_scalar_as_uint(h->inv_base_s) == 0)
               ? src
               : nir_ushr(b, src, nir_mov_scalar(b, h->inv_base_s));
         nir_def *aligned;
         if (h->inv_k == 0)
            aligned = nir_ishl_imm(b, base, 2);
         else if (h->inv_k == 1)
            aligned = nir_ishl_imm(b, base, 1);
         else if (h->inv_k == 2)
            aligned = base;
         else
            aligned = nir_ushr_imm(b, base, 1);
         return nir_iand_imm(b, aligned, 0x04040404u);
      }
      nir_def *shifted = nir_ushr(b, src, nir_mov_scalar(b, h->inv_shift));
      return nir_ishl_imm(b, nir_iand_imm(b, shifted, 0x01010101u), 2);
   }

   if (h->has_inv_direct) {
      nir_def *src = nir_mov_scalar(b, h->inv_direct_src);
      return nir_ishl_imm(b, nir_iand_imm(b, src, 0x01010101u), 2);
   }

   return nir_ixor(b, nir_mov_scalar(b, h->word), nir_imm_int(b, 0x04040404u));
}

static bool
process_packed_3bit_sub_block(nir_builder *b, nir_block *block)
{
   struct util_dynarray lanes;
   util_dynarray_init(&lanes, NULL);

   uint32_t pos = 0;
   nir_foreach_instr(instr, block) {
      pos++;
      if (instr->type != nir_instr_type_alu)
         continue;
      struct packed_3bit_sub_lane lane;
      if (match_packed_3bit_sub(nir_instr_as_alu(instr), pos, &lane))
         util_dynarray_append(&lanes, lane);
   }

   const unsigned nlanes =
      util_dynarray_num_elements(&lanes, struct packed_3bit_sub_lane);
   if (nlanes < 2) {
      util_dynarray_fini(&lanes);
      return false;
   }

   bool result = false;
   struct packed_3bit_sub_lane *arr = lanes.data;

   for (unsigned i = 0; i < nlanes; ++i) {
      const nir_scalar q_word = arr[i].q_word;
      const nir_scalar h_word = arr[i].h.word;

      bool seen = false;
      for (unsigned j = 0; j < i; ++j) {
         if (nir_scalar_equal(arr[j].q_word, q_word) &&
             nir_scalar_equal(arr[j].h.word, h_word)) {
            seen = true;
            break;
         }
      }
      if (seen)
         continue;

      int slot[4] = {-1, -1, -1, -1};
      for (unsigned j = i; j < nlanes; ++j) {
         if (nir_scalar_equal(arr[j].q_word, q_word) &&
             nir_scalar_equal(arr[j].h.word, h_word) &&
             slot[arr[j].byte_idx] < 0)
            slot[arr[j].byte_idx] = (int)j;
      }

      const bool has_lo_pair = slot[0] >= 0 && slot[1] >= 0;
      const bool has_hi_pair = slot[2] >= 0 && slot[3] >= 0;
      if (!has_lo_pair && !has_hi_pair)
         continue;

      nir_alu_instr *earliest_sub = NULL;
      uint32_t earliest_pos = UINT32_MAX;
      for (unsigned k = 0; k < 4; ++k) {
         if (slot[k] < 0)
            continue;
         if ((k < 2 && !has_lo_pair) || (k >= 2 && !has_hi_pair))
            continue;
         if (arr[slot[k]].pos < earliest_pos) {
            earliest_pos = arr[slot[k]].pos;
            earliest_sub = arr[slot[k]].sub;
         }
      }

      b->cursor = nir_before_instr(&earliest_sub->instr);
      const uint32_t q_mask =
         (has_lo_pair && has_hi_pair) ? 0x03030303u
         : has_lo_pair                ? 0x00000303u
                                      : 0x03030000u;
      nir_def *q_masked = nir_iand_imm(b, nir_mov_scalar(b, q_word), q_mask);
      nir_def *h_pos = emit_packed_3bit_h_pos(b, &arr[i].h);
      nir_def *packed32 = nir_ior(b, q_masked, h_pos);

      for (unsigned half = 0; half < 2; ++half) {
         if ((half == 0 && !has_lo_pair) || (half == 1 && !has_hi_pair))
            continue;
         const struct packed_3bit_sub_lane *lo = &arr[slot[half * 2]];
         const struct packed_3bit_sub_lane *hi = &arr[slot[half * 2 + 1]];

         nir_alu_instr *anchor = lo->pos < hi->pos ? lo->sub : hi->sub;
         b->cursor = nir_before_instr(&anchor->instr);
         nir_def *pair16 =
            half ? nir_unpack_32_2x16_split_y(b, packed32)
                 : nir_unpack_32_2x16_split_x(b, packed32);
         nir_def *u_lo = nir_u2f32(b, nir_u2u8(b, pair16));
         nir_def *u_hi = nir_u2f32(b, nir_ushr_imm(b, pair16, 8));

         b->cursor = nir_before_instr(&lo->sub->instr);
         b->fp_math_ctrl = lo->sub->fp_math_ctrl;
         nir_def_rewrite_uses(&lo->sub->def, nir_fadd_imm(b, u_lo, -4.0f));

         b->cursor = nir_before_instr(&hi->sub->instr);
         b->fp_math_ctrl = hi->sub->fp_math_ctrl;
         nir_def_rewrite_uses(&hi->sub->def, nir_fadd_imm(b, u_hi, -4.0f));
      }

      result = true;
   }

   util_dynarray_fini(&lanes);
   return result;
}

bool
agx_nir_opt_packed_sbfe(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         if (process_packed_3bit_sub_block(&b, block))
            impl_progress = true;
      }

      /* If any block in this function has a high-fanout packed-sbfe group
       * (e.g. an 8-column GEMV main loop), skip the ibfe path for the whole
       * function so cold remainder branches do not add extra constants/uniforms
       * that push the hot loop past the low uniform bank. */
      bool skip_sbfe = false;
      nir_foreach_block(block, impl) {
         if (process_block(NULL, block, true)) {
            skip_sbfe = true;
            break;
         }
      }
      if (!skip_sbfe) {
         nir_foreach_block(block, impl) {
            if (process_block(&b, block, false))
               impl_progress = true;
         }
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
