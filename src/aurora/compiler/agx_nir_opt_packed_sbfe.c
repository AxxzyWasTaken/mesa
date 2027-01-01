/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * Lower groups of byte-paired narrow signed bitfield extracts converted to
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
 * On AGX3C / G18G, agx_opt_agx3_normflt_byte_pairs() decodes each 16-bit byte
 * pair with a single `normflt_agx3(U8NORM)` instruction instead of two
 * `bfi + asr + convert` chains, and when the float is immediately added to a
 * shared constant or constant-arm `bcsel` bias (such as IQ1_S / IQ1_M delta),
 * the -2^(w-1) bias folds into the bias operand at zero extra cost.
 *
 * Requires at least 2 disjoint pairs (>= 4 fields from the same 16-bit word)
 * so the rewrite is strictly fewer instructions even without normflt scale
 * factoring, and caps per-lane consumer fanout at 4: high-fanout dot-product
 * loops (e.g. 8-column GEMV near the 232-248 GPR ceiling) are FMA-dominated
 * with 32+ live unpacked weights, where aligned 64-bit normflt output pairs
 * and low-occupancy latency hurt rather than help.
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

bool
agx_nir_opt_packed_sbfe(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      /* If any block in this function has a high-fanout packed-sbfe group
       * (e.g. an 8-column GEMV main loop), skip the whole function so cold
       * remainder branches do not add extra constants/uniforms that push the
       * hot loop past the low uniform bank. */
      bool skip_impl = false;
      nir_foreach_block(block, impl) {
         if (process_block(NULL, block, true)) {
            skip_impl = true;
            break;
         }
      }
      if (skip_impl) {
         nir_progress(false, impl, nir_metadata_all);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         if (process_block(&b, block, false))
            impl_progress = true;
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
