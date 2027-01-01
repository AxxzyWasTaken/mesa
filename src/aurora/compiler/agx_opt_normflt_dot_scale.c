/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/u_math.h"

/*
 * Linear and affine dot-product scale factoring for AGX3C (M5 and G18G) U8NORM
 * byte-pair dequantization (`agx_opt_agx3_normflt_dot_scale`):
 *
 * After `agx_opt_agx3_normflt_byte_pairs()` lowers paired byte unpacks to
 * `normflt_agx3(U8NORM)` (producing lanes in `[0, 1] = byte / 255.0f`) followed
 * by per-lane `fmul(lane, 255.0)` or, on M5 (`!emit_agx3d`), `normflt.f16` +
 * `hmul(lane, 255.0h)` (and, for signed/biased quant formats such as Q6_K,
 * per-lane `hadd(lane * 255.0h, -32.0h)` or `fadd(lane * 255.0f, bias)`),
 * quantized dot-product kernels feed dozens of these leaves into `fmul`/`ffma`
 * accumulation trees before multiplying by a single block-level scale.
 *
 * 1. Linear leaves (`lane * 255.0`): track homogeneous powers of 255 (`255^1`
 *    and `255^2 = 65025.0f`) within each basic block.
 * 2. Affine dot chains (`sum_i x_i * (lane_i * 255.0 + bias)` with constant
 *    non-zero `bias`, `|bias| <= 255.0`): rewrite to
 *       `255.0 * (sum_i(x_i * lane_i) + (bias / 255.0f) * sum_i(x_i))`
 *    folding the bias term directly into the chain's first `fmul` -> `ffma`
 *    when all `x_i` dominate it, deduplicating `(x_0..x_{N-1}, bias)` across
 *    rows in the same block (e.g. Q6_K multi-row GEMV / MoE MUL_MAT_ID), and
 *    feeding the homogeneously scaled (`255^1`) chain root into the same
 *    component propagation and exit rescale folding.
 *
 * When a connected component saves strictly more instructions than the exit
 * rescales required (net >= 2 instructions saved), rewrite its leaves and
 * affine chains and re-apply `255^exp` once at each exit — folding the rescale
 * directly into an f16 scale partner `d` in F32 when overflow-safe
 * (`max_f16 * 65025.0f = 4.26e9 << FLT_MAX`). Any winning M5 `normflt.f16`
 * pair is widened to `normflt.f32` so `lane * 255.0f` remains exact for all
 * 256 byte values, converting any surviving sibling `hmul` to narrowing
 * `fmul.f16`.
 */

#define MAX_AFFINE_CHAIN_LEN 16u
#define MAX_BIAS_CACHE_ENTRIES 32u

static bool
eval_const_float(agx_index idx, const bool *is_mov_imm,
                 const uint64_t *mov_imm_val, unsigned nalloc, float *out)
{
   if (idx.memory || agx_channels(idx) != 1)
      return false;

   float f = 0.0f;
   if (idx.type == AGX_INDEX_IMMEDIATE) {
      if (idx.value > 0xff)
         return false;
      f = agx_minifloat_decode((uint8_t)idx.value);
   } else if (idx.type == AGX_INDEX_NORMAL &&
              (idx.size == AGX_SIZE_32 || idx.size == AGX_SIZE_16) &&
              idx.value < nalloc && is_mov_imm[idx.value]) {
      f = idx.size == AGX_SIZE_16
             ? _mesa_half_to_float((uint16_t)mov_imm_val[idx.value])
             : uif((uint32_t)mov_imm_val[idx.value]);
   } else {
      return false;
   }

   if (idx.abs)
      f = fabsf(f);
   if (idx.neg)
      f = -f;
   if (!isfinite(f))
      return false;

   *out = f;
   return true;
}

static bool
is_const_zero_or_sign_mask(agx_index idx, const bool *is_mov_imm,
                           const uint64_t *mov_imm_val, unsigned nalloc)
{
   if (idx.memory || idx.abs || idx.neg || agx_channels(idx) != 1)
      return false;
   if (idx.type == AGX_INDEX_IMMEDIATE)
      return idx.value == 0;
   if (idx.type == AGX_INDEX_NORMAL && idx.size == AGX_SIZE_32 &&
       idx.value < nalloc && is_mov_imm[idx.value]) {
      const uint32_t v = (uint32_t)mov_imm_val[idx.value];
      return v == 0u || v == 0x80000000u;
   }
   return false;
}

static bool
is_sign_bit_only_mask(agx_index idx, agx_instr **def_instr,
                      const bool *is_mov_imm, const uint64_t *mov_imm_val,
                      unsigned nalloc)
{
   if (is_const_zero_or_sign_mask(idx, is_mov_imm, mov_imm_val, nalloc))
      return true;
   if (idx.type != AGX_INDEX_NORMAL || idx.size != AGX_SIZE_32 || idx.memory ||
       idx.abs || idx.neg || agx_channels(idx) != 1 || idx.value >= nalloc)
      return false;

   const agx_instr *def = def_instr[idx.value];
   if (!def || def->nr_dests != 1 || def->saturate)
      return false;

   if ((def->op == AGX_OPCODE_ICMPSEL || def->op == AGX_OPCODE_FCMPSEL) &&
       def->nr_srcs == 4) {
      return is_const_zero_or_sign_mask(def->src[2], is_mov_imm, mov_imm_val,
                                        nalloc) &&
             is_const_zero_or_sign_mask(def->src[3], is_mov_imm, mov_imm_val,
                                        nalloc);
   }

   if (def->op == AGX_OPCODE_BFI && def->nr_srcs == 3 && def->bfi_mask == 0 &&
       def->dest[0].size == AGX_SIZE_32 &&
       agx_is_equiv(def->src[0], agx_zero()) &&
       def->src[2].type == AGX_INDEX_IMMEDIATE && !def->src[2].abs &&
       !def->src[2].neg && !def->src[2].memory && def->src[2].value == 31)
      return true;

   return false;
}

static bool
extract_f16_scale_source(agx_index idx, agx_instr **def_instr, unsigned nalloc,
                         agx_index *out_f16)
{
   if (idx.memory || agx_channels(idx) != 1)
      return false;
   if (idx.size == AGX_SIZE_16 &&
       (idx.type == AGX_INDEX_NORMAL || idx.type == AGX_INDEX_UNIFORM)) {
      *out_f16 = idx;
      return true;
   }
   if (idx.type != AGX_INDEX_NORMAL || idx.size != AGX_SIZE_32 ||
       idx.value >= nalloc)
      return false;

   const agx_instr *def = def_instr[idx.value];
   if (!def || def->op != AGX_OPCODE_FADD || def->saturate ||
       def->round_toward_zero || def->nr_dests != 1 || def->nr_srcs != 2 ||
       !agx_is_equiv(def->src[1], agx_negzero()))
      return false;

   agx_index s = def->src[0];
   if ((s.type != AGX_INDEX_NORMAL && s.type != AGX_INDEX_UNIFORM) ||
       s.size != AGX_SIZE_16 || s.memory || agx_channels(s) != 1)
      return false;

   if (idx.abs) {
      s.neg = false;
      s.abs = true;
   }
   s.neg ^= idx.neg;
   *out_f16 = s;
   return true;
}

static bool
is_int_to_float_convert(agx_index idx, agx_instr **def_instr, unsigned nalloc)
{
   if (idx.memory || agx_channels(idx) != 1 || idx.type != AGX_INDEX_NORMAL ||
       idx.size != AGX_SIZE_32 || idx.value >= nalloc)
      return false;

   const agx_instr *def = def_instr[idx.value];
   if (!def || def->op != AGX_OPCODE_CONVERT || def->saturate ||
       def->nr_dests != 1 || def->nr_srcs != 2 ||
       def->src[0].type != AGX_INDEX_IMMEDIATE)
      return false;

   switch ((enum agx_convert)def->src[0].value) {
   case AGX_CONVERT_U8_TO_F:
   case AGX_CONVERT_S8_TO_F:
   case AGX_CONVERT_U16_TO_F:
   case AGX_CONVERT_S16_TO_F:
   case AGX_CONVERT_U32_TO_F:
   case AGX_CONVERT_S32_TO_F:
      return true;
   default:
      return false;
   }
}

static bool
is_overflow_safe_scale_factor(agx_index idx, agx_instr **def_instr,
                              const bool *is_mov_imm,
                              const uint64_t *mov_imm_val, unsigned nalloc)
{
   if (idx.memory || agx_channels(idx) != 1)
      return false;
   if (idx.size == AGX_SIZE_16)
      return idx.type == AGX_INDEX_NORMAL || idx.type == AGX_INDEX_UNIFORM;
   if (is_int_to_float_convert(idx, def_instr, nalloc))
      return true;
   if (idx.type != AGX_INDEX_NORMAL || idx.size != AGX_SIZE_32 ||
       idx.value >= nalloc)
      return false;

   const agx_instr *def = def_instr[idx.value];
   if (!def || def->saturate || def->round_toward_zero || def->nr_dests != 1)
      return false;

   /* Affine functions of an integer-to-float conversion with bounded constants
    * (e.g. `scale + 0.5f` or `fma(scale, 0.25f, 0.125f)` in IQ2/IQ3 blocks)
    * satisfy `|val| <= 2^32 * 256 + 256 ~ 1.1e12`, so multiplying by
    * `max_f16 * 65025 ~ 4.26e9` stays far below `FLT_MAX`. */
   if ((def->op == AGX_OPCODE_FADD || def->op == AGX_OPCODE_FMUL) &&
       def->nr_srcs == 2) {
      for (unsigned s = 0; s < 2; ++s) {
         float c = 0.0f;
         if (is_int_to_float_convert(def->src[s], def_instr, nalloc) &&
             eval_const_float(def->src[1 - s], is_mov_imm, mov_imm_val, nalloc,
                              &c) &&
             fabsf(c) <= 256.0f)
            return true;
      }
   } else if (def->op == AGX_OPCODE_FFMA && def->nr_srcs == 3) {
      float b = 0.0f;
      if (eval_const_float(def->src[2], is_mov_imm, mov_imm_val, nalloc, &b) &&
          fabsf(b) <= 256.0f) {
         for (unsigned s = 0; s < 2; ++s) {
            float a = 0.0f;
            if (is_int_to_float_convert(def->src[s], def_instr, nalloc) &&
                eval_const_float(def->src[1 - s], is_mov_imm, mov_imm_val,
                                 nalloc, &a) &&
                fabsf(a) <= 256.0f)
               return true;
         }
      }
   }

   return false;
}

static bool
extract_scaled_f16_partner(agx_index idx, agx_block *block,
                           agx_instr **def_instr, agx_block **def_block,
                           const bool *is_mov_imm, const uint64_t *mov_imm_val,
                           unsigned nalloc, agx_index *out_f16,
                           agx_instr **out_mul, unsigned *out_const_slot,
                           float *out_const)
{
   agx_index d = agx_null();
   if (extract_f16_scale_source(idx, def_instr, nalloc, &d)) {
      if (out_f16)
         *out_f16 = d;
      if (out_mul)
         *out_mul = NULL;
      if (out_const_slot)
         *out_const_slot = 0;
      if (out_const)
         *out_const = 1.0f;
      return true;
   }

   if (idx.type != AGX_INDEX_NORMAL || idx.size != AGX_SIZE_32 || idx.memory ||
       idx.abs || idx.neg || agx_channels(idx) != 1 || idx.value >= nalloc ||
       def_block[idx.value] != block)
      return false;

   agx_instr *M = def_instr[idx.value];
   if (!M || M->op != AGX_OPCODE_FMUL || M->saturate || M->no_contraction ||
       M->no_reassoc || M->round_toward_zero || M->nr_dests != 1 ||
       M->nr_srcs != 2 || M->dest[0].size != AGX_SIZE_32 ||
       agx_channels(M->dest[0]) != 1)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      agx_index d = agx_null();
      float c = 0.0f;
      if (extract_f16_scale_source(M->src[s], def_instr, nalloc, &d) &&
          eval_const_float(M->src[1 - s], is_mov_imm, mov_imm_val, nalloc,
                           &c) &&
          c != 0.0f && fabsf(c) <= 1.0f) {
         if (out_f16)
            *out_f16 = d;
         if (out_mul)
            *out_mul = M;
         if (out_const_slot)
            *out_const_slot = 1 - s;
         if (out_const)
            *out_const = c;
         return true;
      }
   }

   return false;
}

static bool
match_foldable_partner_fmul(agx_instr *P, agx_block *block,
                            agx_instr **def_instr, agx_block **def_block,
                            const bool *is_mov_imm, const uint64_t *mov_imm_val,
                            unsigned nalloc, int *out_f16_slot,
                            agx_index *out_f16, agx_instr **out_mul,
                            unsigned *out_const_slot, float *out_const)
{
   if (!P || P->op != AGX_OPCODE_FMUL || P->saturate || P->no_contraction ||
       P->no_reassoc || P->round_toward_zero || P->nr_dests != 1 ||
       P->nr_srcs != 2 || P->dest[0].type != AGX_INDEX_NORMAL ||
       P->dest[0].size != AGX_SIZE_32 || agx_channels(P->dest[0]) != 1 ||
       P->dest[0].value >= nalloc)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (extract_scaled_f16_partner(P->src[s], block, def_instr, def_block,
                                     is_mov_imm, mov_imm_val, nalloc, out_f16,
                                     out_mul, out_const_slot, out_const) &&
          is_overflow_safe_scale_factor(P->src[1 - s], def_instr, is_mov_imm,
                                        mov_imm_val, nalloc)) {
         if (out_f16_slot)
            *out_f16_slot = (int)s;
         return true;
      }
   }

   return false;
}

static bool
match_exit_mul_partner(unsigned v, agx_instr *U, agx_block *v_blk,
                       agx_block *u_blk, agx_index *out_partner,
                       unsigned *out_partner_slot)
{
   if (!U || u_blk != v_blk ||
       (U->op != AGX_OPCODE_FMUL && U->op != AGX_OPCODE_FFMA) || U->saturate ||
       U->no_contraction || U->no_reassoc || U->round_toward_zero ||
       U->nr_dests != 1 || U->dest[0].size != AGX_SIZE_32 ||
       agx_channels(U->dest[0]) != 1)
      return false;

   unsigned hits = 0, slot = 0;
   for (unsigned s = 0; s < 2; ++s) {
      if (U->src[s].type == AGX_INDEX_NORMAL && U->src[s].value == v) {
         hits++;
         slot = s;
      }
   }
   const bool in_addend =
      U->op == AGX_OPCODE_FFMA && U->src[2].type == AGX_INDEX_NORMAL &&
      U->src[2].value == v;
   if (hits != 1 || in_addend)
      return false;

   *out_partner = U->src[1 - slot];
   *out_partner_slot = 1 - slot;
   return true;
}

static bool
match_const_sel_bias(const agx_instr *I, const bool *is_mov_imm,
                     const uint64_t *mov_imm_val, unsigned nalloc,
                     float *out_c2, float *out_c3)
{
   if (!I ||
       (I->op != AGX_OPCODE_ICMPSEL && I->op != AGX_OPCODE_FCMPSEL) ||
       I->saturate || I->invert_cond || I->fcmpsel_minifloat_select ||
       I->nr_dests != 1 || I->nr_srcs != 4 ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != 1)
      return false;

   if ((I->src[2].type == AGX_INDEX_IMMEDIATE && I->src[2].value != 0) ||
       (I->src[3].type == AGX_INDEX_IMMEDIATE && I->src[3].value != 0))
      return false;

   float c2 = 0.0f, c3 = 0.0f;
   if (!eval_const_float(I->src[2], is_mov_imm, mov_imm_val, nalloc, &c2) ||
       !eval_const_float(I->src[3], is_mov_imm, mov_imm_val, nalloc, &c3))
      return false;
   if (fabsf(c2) > 256.0f || fabsf(c3) > 256.0f)
      return false;

   if (out_c2)
      *out_c2 = c2;
   if (out_c3)
      *out_c3 = c3;
   return true;
}

static bool
is_const_255(agx_index idx, const bool *is_mov_imm, const uint64_t *mov_imm_val,
             unsigned nalloc)
{
   float f = 0.0f;
   return eval_const_float(idx, is_mov_imm, mov_imm_val, nalloc, &f) &&
          f == 255.0f;
}

static bool
is_hmul_u8_lane_255(const agx_instr *I, unsigned lane_val,
                    const bool *is_mov_imm, const uint64_t *mov_imm_val,
                    unsigned nalloc)
{
   if (!I || I->op != AGX_OPCODE_HMUL || I->saturate || I->no_contraction ||
       I->no_reassoc || I->round_toward_zero || I->nr_dests != 1 ||
       I->nr_srcs != 2 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].size != AGX_SIZE_16 || agx_channels(I->dest[0]) != 1 ||
       I->dest[0].value >= nalloc)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      const agx_index u = I->src[s];
      const agx_index k = I->src[1 - s];
      if (u.type == AGX_INDEX_NORMAL && u.size == AGX_SIZE_16 &&
          agx_channels(u) == 1 && !u.abs && !u.neg && u.value == lane_val &&
          is_const_255(k, is_mov_imm, mov_imm_val, nalloc))
         return true;
   }

   return false;
}

static bool
is_normflt_u8_lane_mul255(const agx_instr *I, bool allow_f16_dest,
                          const bool *is_normflt_lane,
                          const bool *is_normflt_f16_lane,
                          const bool *is_mov_imm, const uint64_t *mov_imm_val,
                          unsigned nalloc, agx_index *out_lane)
{
   if (!I || I->saturate || I->no_contraction || I->no_reassoc ||
       I->round_toward_zero || I->nr_dests != 1 || I->nr_srcs != 2 ||
       I->dest[0].type != AGX_INDEX_NORMAL || agx_channels(I->dest[0]) != 1)
      return false;

   const bool is_fmul = I->op == AGX_OPCODE_FMUL &&
                        (I->dest[0].size == AGX_SIZE_32 ||
                         (allow_f16_dest && I->dest[0].size == AGX_SIZE_16));
   const bool is_hmul = allow_f16_dest && I->op == AGX_OPCODE_HMUL &&
                        I->dest[0].size == AGX_SIZE_16;
   if (!is_fmul && !is_hmul)
      return false;

   const enum agx_size want_lane_size = is_hmul ? AGX_SIZE_16 : AGX_SIZE_32;
   for (unsigned s = 0; s < 2; ++s) {
      const agx_index u = I->src[s];
      const agx_index k = I->src[1 - s];
      if (u.type == AGX_INDEX_NORMAL && u.size == want_lane_size &&
          agx_channels(u) == 1 && !u.abs && !u.neg && u.value < nalloc &&
          is_normflt_lane[u.value] &&
          is_normflt_f16_lane[u.value] == is_hmul &&
          is_const_255(k, is_mov_imm, mov_imm_val, nalloc)) {
         if (out_lane)
            *out_lane = u;
         return true;
      }
   }

   return false;
}

static bool
is_valid_affine_partner(agx_index x, const bool *is_affine_leaf,
                        const bool *is_mul255, unsigned nalloc)
{
   if (x.memory || agx_channels(x) != 1)
      return false;
   if (x.size != AGX_SIZE_32 && x.size != AGX_SIZE_16)
      return false;
   if (x.type == AGX_INDEX_NORMAL) {
      if (x.value >= nalloc || is_affine_leaf[x.value] || is_mul255[x.value])
         return false;
      return true;
   }
   return x.type == AGX_INDEX_UNIFORM;
}

static int
cmp_agx_operand(agx_index a, agx_index b)
{
   if (a.type != b.type)
      return a.type < b.type ? -1 : 1;
   if (a.value != b.value)
      return a.value < b.value ? -1 : 1;
   if (a.size != b.size)
      return a.size < b.size ? -1 : 1;
   if (a.abs != b.abs)
      return a.abs < b.abs ? -1 : 1;
   if (a.neg != b.neg)
      return a.neg < b.neg ? -1 : 1;
   return 0;
}

static void
sort_agx_operands(agx_index *xs, unsigned n)
{
   for (unsigned i = 1; i < n; ++i) {
      agx_index key = xs[i];
      unsigned j = i;
      while (j > 0 && cmp_agx_operand(xs[j - 1], key) > 0) {
         xs[j] = xs[j - 1];
         j--;
      }
      xs[j] = key;
   }
}

struct bias_cache_entry {
   unsigned count;
   uint32_t bias_bits;
   agx_index sorted_x[MAX_AFFINE_CHAIN_LEN];
   agx_index bias_ssa;
};

static agx_index
emit_balanced_fadd_tree(agx_context *ctx, agx_builder *b,
                        const agx_index *vals, unsigned count)
{
   assert(count >= 1 && count <= MAX_AFFINE_CHAIN_LEN);
   if (count == 1)
      return vals[0];
   agx_index cur[MAX_AFFINE_CHAIN_LEN];
   memcpy(cur, vals, count * sizeof(agx_index));

   unsigned n = count;
   while (n > 1) {
      unsigned out = 0;
      for (unsigned i = 0; i + 1 < n; i += 2) {
         agx_index sum = agx_temp(ctx, AGX_SIZE_32);
         agx_fadd_to(b, sum, cur[i], cur[i + 1]);
         cur[out++] = sum;
      }
      if (n & 1)
         cur[out++] = cur[n - 1];
      n = out;
   }
   return cur[0];
}

static unsigned
uf_find(unsigned *parent, unsigned x)
{
   while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
   }
   return x;
}

static void
uf_union(unsigned *parent, unsigned a, unsigned b)
{
   unsigned ra = uf_find(parent, a);
   unsigned rb = uf_find(parent, b);
   if (ra != rb)
      parent[rb] = ra;
}

static bool
factor_normflt_dot_scale(agx_context *ctx)
{
   const bool allow_f16_normflt = !ctx->key->dev.emit_agx3d;
   bool has_normflt = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_NORMFLT_AGX3 &&
             I->format == AGX_FORMAT_U8NORM && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL &&
             (I->dest[0].size == AGX_SIZE_32 ||
              (allow_f16_normflt && I->dest[0].size == AGX_SIZE_16))) {
            has_normflt = true;
            break;
         }
      }
      if (has_normflt)
         break;
   }
   if (!has_normflt)
      return false;

   void *memctx = ralloc_context(NULL);
   const unsigned nalloc = MAX2(ctx->alloc, 1u);
   agx_instr **def_instr = rzalloc_array(memctx, agx_instr *, nalloc);
   agx_block **def_block = rzalloc_array(memctx, agx_block *, nalloc);
   uint32_t *def_pos = rzalloc_array(memctx, uint32_t, nalloc);
   uint32_t *uses = rzalloc_array(memctx, uint32_t, nalloc);
   agx_instr **sole_use = rzalloc_array(memctx, agx_instr *, nalloc);
   bool *is_mov_imm = rzalloc_array(memctx, bool, nalloc);
   uint64_t *mov_imm_val = rzalloc_array(memctx, uint64_t, nalloc);
   bool *is_normflt_lane = rzalloc_array(memctx, bool, nalloc);
   bool *is_normflt_f16_lane = rzalloc_array(memctx, bool, nalloc);
   unsigned *lane_nf_val = rzalloc_array(memctx, unsigned, nalloc);
   agx_instr **nf_split_instr = rzalloc_array(memctx, agx_instr *, nalloc);

   agx_foreach_block(ctx, block) {
      uint32_t pos = 0;
      agx_foreach_instr_in_block(block, I) {
         pos++;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v < nalloc) {
               def_block[v] = block;
               def_pos[v] = pos;
               if (I->nr_dests == 1)
                  def_instr[v] = I;
            }
         }
         if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
             I->dest[0].value < nalloc && I->op == AGX_OPCODE_MOV_IMM) {
            is_mov_imm[I->dest[0].value] = true;
            mov_imm_val[I->dest[0].value] = I->imm;
         } else if (I->op == AGX_OPCODE_SPLIT && I->nr_srcs == 1 &&
                    I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].abs &&
                    !I->src[0].neg && I->src[0].value < nalloc &&
                    is_mov_imm[I->src[0].value]) {
            agx_foreach_ssa_dest(I, d) {
               const unsigned v = I->dest[d].value;
               if (v < nalloc && I->dest[d].size == AGX_SIZE_16 && d < 4) {
                  is_mov_imm[v] = true;
                  mov_imm_val[v] =
                     (mov_imm_val[I->src[0].value] >> (16u * d)) & 0xffffu;
               }
            }
         }
         agx_foreach_ssa_src(I, s) {
            if (I->src[s].value < nalloc) {
               const unsigned v = I->src[s].value;
               if (uses[v] == 0)
                  sole_use[v] = I;
               else
                  sole_use[v] = NULL;
               uses[v]++;
            }
         }
      }
   }

   bool any_lane = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs != 1 ||
             I->src[0].type != AGX_INDEX_NORMAL || I->src[0].value >= nalloc)
            continue;
         agx_instr *nf = def_instr[I->src[0].value];
         if (!nf || nf->op != AGX_OPCODE_NORMFLT_AGX3 ||
             nf->format != AGX_FORMAT_U8NORM || nf->nr_dests != 1)
            continue;
         if (nf->dest[0].size == AGX_SIZE_32) {
            agx_foreach_dest(I, d) {
               if (I->dest[d].type == AGX_INDEX_NORMAL &&
                   I->dest[d].size == AGX_SIZE_32 &&
                   agx_channels(I->dest[d]) == 1 && I->dest[d].value < nalloc) {
                  is_normflt_lane[I->dest[d].value] = true;
                  any_lane = true;
               }
            }
         } else if (allow_f16_normflt && nf->dest[0].size == AGX_SIZE_16 &&
                    uses[I->src[0].value] == 1) {
            bool pair_ok = true;
            bool has_live_lane = false;
            agx_foreach_dest(I, d) {
               if (I->dest[d].type == AGX_INDEX_NULL)
                  continue;
               if (I->dest[d].type != AGX_INDEX_NORMAL ||
                   I->dest[d].size != AGX_SIZE_16 ||
                   agx_channels(I->dest[d]) != 1 ||
                   I->dest[d].value >= nalloc) {
                  pair_ok = false;
                  break;
               }
               const unsigned lv = I->dest[d].value;
               if (uses[lv] == 0)
                  continue;
               if (uses[lv] != 1 ||
                   !is_hmul_u8_lane_255(sole_use[lv], lv, is_mov_imm,
                                        mov_imm_val, nalloc)) {
                  pair_ok = false;
                  break;
               }
               has_live_lane = true;
            }
            if (!pair_ok || !has_live_lane)
               continue;

            const unsigned nf_val = nf->dest[0].value;
            nf_split_instr[nf_val] = I;
            agx_foreach_dest(I, d) {
               if (I->dest[d].type == AGX_INDEX_NORMAL &&
                   I->dest[d].value < nalloc) {
                  const unsigned lv = I->dest[d].value;
                  is_normflt_lane[lv] = true;
                  is_normflt_f16_lane[lv] = true;
                  lane_nf_val[lv] = nf_val;
                  any_lane = true;
               }
            }
         }
      }
   }

   if (!any_lane) {
      ralloc_free(memctx);
      return false;
   }

   /* Pass 0: recognize normflt*255 leaves (f32 or f16) and single-use affine
    * leaves `hadd/fadd(normflt*255, const_bias)`, then match maximal affine
    * dot-product chains `sum_i x_i * (255*lane_i + bias)` within each block. */
   bool *is_mul255 = rzalloc_array(memctx, bool, nalloc);
   bool *mul255_used_by_affine = rzalloc_array(memctx, bool, nalloc);
   agx_index *mul255_lane = rzalloc_array(memctx, agx_index, nalloc);
   bool *is_affine_leaf = rzalloc_array(memctx, bool, nalloc);
   agx_index *affine_lane = rzalloc_array(memctx, agx_index, nalloc);
   unsigned *affine_mul = rzalloc_array(memctx, unsigned, nalloc);
   float *affine_bias = rzalloc_array(memctx, float, nalloc);
   bool any_affine_leaf = false;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
             agx_channels(I->dest[0]) != 1 || I->dest[0].value >= nalloc)
            continue;
         if (I->saturate || I->no_contraction || I->no_reassoc ||
             I->round_toward_zero)
            continue;

         const unsigned dst = I->dest[0].value;
         agx_index lane;
         if (is_normflt_u8_lane_mul255(I, true, is_normflt_lane,
                                       is_normflt_f16_lane, is_mov_imm,
                                       mov_imm_val, nalloc, &lane)) {
            is_mul255[dst] = true;
            mul255_lane[dst] = lane;
            continue;
         }

         if ((I->op == AGX_OPCODE_HADD || I->op == AGX_OPCODE_FADD) &&
             I->nr_srcs == 2 &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32) &&
             uses[dst] == 1) {
            for (unsigned s = 0; s < 2; ++s) {
               const agx_index m = I->src[s];
               const agx_index c = I->src[1 - s];
               float bias = 0.0f;
               if (m.type == AGX_INDEX_NORMAL && m.value < nalloc &&
                   !m.abs && !m.neg && def_block[m.value] == block &&
                   is_mul255[m.value] && uses[m.value] == 1 &&
                   eval_const_float(c, is_mov_imm, mov_imm_val, nalloc,
                                    &bias) &&
                   fabsf(bias) >= 1e-30f && fabsf(bias) <= 255.0f) {
                  is_affine_leaf[dst] = true;
                  mul255_used_by_affine[m.value] = true;
                  affine_lane[dst] = mul255_lane[m.value];
                  affine_mul[dst] = m.value;
                  affine_bias[dst] = bias;
                  any_affine_leaf = true;
                  break;
               }
            }
         }
      }
   }

   uint8_t *chain_len = NULL;
   unsigned *chain_prev = NULL;
   unsigned *chain_first = NULL;
   bool *chain_has_next = NULL;
   float *chain_bias = NULL;
   agx_index *chain_x = NULL;
   agx_index *chain_lane = NULL;
   unsigned *chain_leaf = NULL;
   bool *is_affine_root = rzalloc_array(memctx, bool, nalloc);
   bool *is_affine_inner = rzalloc_array(memctx, bool, nalloc);

   if (any_affine_leaf) {
      chain_len = rzalloc_array(memctx, uint8_t, nalloc);
      chain_prev = rzalloc_array(memctx, unsigned, nalloc);
      chain_first = rzalloc_array(memctx, unsigned, nalloc);
      chain_has_next = rzalloc_array(memctx, bool, nalloc);
      chain_bias = rzalloc_array(memctx, float, nalloc);
      chain_x = rzalloc_array(memctx, agx_index, nalloc);
      chain_lane = rzalloc_array(memctx, agx_index, nalloc);
      chain_leaf = rzalloc_array(memctx, unsigned, nalloc);

      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            if ((I->op != AGX_OPCODE_FMUL && I->op != AGX_OPCODE_FFMA) ||
                I->saturate || I->no_contraction || I->no_reassoc ||
                I->round_toward_zero || I->nr_dests != 1 ||
                I->dest[0].type != AGX_INDEX_NORMAL ||
                I->dest[0].size != AGX_SIZE_32 ||
                agx_channels(I->dest[0]) != 1 || I->dest[0].value >= nalloc)
               continue;

            const unsigned dst = I->dest[0].value;
            int leaf_slot = -1;
            for (unsigned s = 0; s < 2; ++s) {
               const agx_index src = I->src[s];
               if (src.type == AGX_INDEX_NORMAL && src.value < nalloc &&
                   !src.abs && def_block[src.value] == block &&
                   is_affine_leaf[src.value]) {
                  if (leaf_slot >= 0) {
                     leaf_slot = -2;
                     break;
                  }
                  leaf_slot = (int)s;
               }
            }
            if (leaf_slot < 0)
               continue;

            const unsigned lv = I->src[leaf_slot].value;
            agx_index x = I->src[1 - leaf_slot];
            if (!is_valid_affine_partner(x, is_affine_leaf, is_mul255, nalloc))
               continue;
            if (I->src[leaf_slot].neg)
               x.neg = !x.neg;

            if (I->op == AGX_OPCODE_FMUL) {
               chain_len[dst] = 1;
               chain_prev[dst] = 0;
               chain_first[dst] = dst;
               chain_bias[dst] = affine_bias[lv];
               chain_x[dst] = x;
               chain_lane[dst] = affine_lane[lv];
               chain_leaf[dst] = lv;
            } else {
               const agx_index acc = I->src[2];
               if (acc.type == AGX_INDEX_NORMAL && acc.value < nalloc &&
                   !acc.abs && !acc.neg && def_block[acc.value] == block &&
                   chain_len[acc.value] > 0 &&
                   chain_len[acc.value] < MAX_AFFINE_CHAIN_LEN &&
                   uses[acc.value] == 1 &&
                   chain_bias[acc.value] == affine_bias[lv]) {
                  chain_len[dst] = chain_len[acc.value] + 1;
                  chain_prev[dst] = acc.value;
                  chain_first[dst] = chain_first[acc.value];
                  chain_bias[dst] = affine_bias[lv];
                  chain_x[dst] = x;
                  chain_lane[dst] = affine_lane[lv];
                  chain_leaf[dst] = lv;
                  chain_has_next[acc.value] = true;
               }
            }
         }
      }

      /* Mark valid terminal affine chain roots (including single-term
       * `fmul(scale, normflt * 255 + bias)` as in Q3_K) whose partners all
       * dominate the chain's opening `fmul`. */
      for (unsigned r = 0; r < nalloc; ++r) {
         if (chain_len[r] < 1 || chain_has_next[r])
            continue;
         const unsigned first = chain_first[r];
         const agx_block *blk = def_block[r];
         const uint32_t first_pos = def_pos[first];
         bool dom_ok = true;
         unsigned cur = r;
         for (unsigned step = 0; step < chain_len[r]; ++step) {
            const agx_index x = chain_x[cur];
            if (x.type == AGX_INDEX_NORMAL && def_block[x.value] == blk &&
                def_pos[x.value] >= first_pos) {
               dom_ok = false;
               break;
            }
            cur = chain_prev[cur];
         }
         if (dom_ok) {
            is_affine_root[r] = true;
            cur = r;
            for (unsigned step = 1; step < chain_len[r]; ++step) {
               cur = chain_prev[cur];
               is_affine_inner[cur] = true;
            }
         }
      }
   }

   uint8_t *scale_exp = rzalloc_array(memctx, uint8_t, nalloc);
   bool *is_leaf = rzalloc_array(memctx, bool, nalloc);
   agx_index *leaf_lane = rzalloc_array(memctx, agx_index, nalloc);
   unsigned *fadd_sel_bias = rzalloc_array(memctx, unsigned, nalloc);
   uint8_t *fadd_sel_slot = rzalloc_array(memctx, uint8_t, nalloc);
   bool any_fadd_sel_bias = false;

   /* Pass 1: forward propagation of homogeneous 255^k (k in {1, 2}) factors
    * within each basic block, seeded by both linear `* 255` leaves and
    * candidate affine dot-product chain roots. */
   bool any_candidate = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
             agx_channels(I->dest[0]) != 1 || I->dest[0].value >= nalloc)
            continue;

         if (I->saturate || I->no_contraction || I->no_reassoc ||
             I->round_toward_zero)
            continue;

         const unsigned dst = I->dest[0].value;
         if (is_mul255[dst] && !mul255_used_by_affine[dst] &&
             (I->dest[0].size == AGX_SIZE_32 ||
              (allow_f16_normflt && I->op == AGX_OPCODE_HMUL &&
               I->dest[0].size == AGX_SIZE_16))) {
            scale_exp[dst] = 1;
            is_leaf[dst] = true;
            leaf_lane[dst] = mul255_lane[dst];
            any_candidate = true;
            continue;
         }

         if (I->dest[0].size != AGX_SIZE_32)
            continue;

         if (is_affine_root[dst]) {
            scale_exp[dst] = 1;
            any_candidate = true;
            continue;
         }

         /* The bias sum adds up all x_i, so every x_i must have the same scale.
          * Keep the chain out of the components of its x_i: its reads are then
          * external uses and see the rescaled values. */
         if (is_affine_inner[dst])
            continue;

         if (I->op == AGX_OPCODE_FMUL && I->nr_srcs == 2) {
            uint8_t e0 = 0, e1 = 0;
            if (I->src[0].type == AGX_INDEX_NORMAL &&
                I->src[0].value < nalloc &&
                def_block[I->src[0].value] == block)
               e0 = scale_exp[I->src[0].value];
            if (I->src[1].type == AGX_INDEX_NORMAL &&
                I->src[1].value < nalloc &&
                def_block[I->src[1].value] == block)
               e1 = scale_exp[I->src[1].value];
            unsigned sum = (unsigned)e0 + (unsigned)e1;
            if (sum >= 1 && sum <= 2)
               scale_exp[dst] = sum;
         } else if (I->op == AGX_OPCODE_FADD && I->nr_srcs == 2) {
            if (agx_is_equiv(I->src[1], agx_negzero())) {
               /* Propagate pure fmov/fneg (`!abs`) for sign-selected dot
                * products, while leaving `fabs` (`src[0].abs`) untouched so
                * SAD-to-integer trees remain intact for
                * `agx_opt_agx3_normflt_fold_sad_255()`. */
               if (!I->src[0].abs && I->src[0].type == AGX_INDEX_NORMAL &&
                   I->src[0].size == AGX_SIZE_32 && I->src[0].value < nalloc &&
                   def_block[I->src[0].value] == block)
                  scale_exp[dst] = scale_exp[I->src[0].value];
            } else {
               uint8_t e0 = 0, e1 = 0;
               if (I->src[0].type == AGX_INDEX_NORMAL &&
                   I->src[0].value < nalloc &&
                   def_block[I->src[0].value] == block)
                  e0 = scale_exp[I->src[0].value];
               if (I->src[1].type == AGX_INDEX_NORMAL &&
                   I->src[1].value < nalloc &&
                   def_block[I->src[1].value] == block)
                  e1 = scale_exp[I->src[1].value];
               if (e0 > 0 && e0 == e1) {
                  scale_exp[dst] = e0;
               } else if ((e0 == 1 && e1 == 0) || (e1 == 1 && e0 == 0)) {
                  const unsigned other_slot = (e0 == 1) ? 1u : 0u;
                  const agx_index other = I->src[other_slot];
                  if (other.type == AGX_INDEX_NORMAL &&
                      other.size == AGX_SIZE_32 && !other.memory &&
                      !other.abs && !other.neg && agx_channels(other) == 1 &&
                      other.value < nalloc &&
                      def_block[other.value] == block &&
                      match_const_sel_bias(def_instr[other.value], is_mov_imm,
                                           mov_imm_val, nalloc, NULL, NULL)) {
                     scale_exp[dst] = 1;
                     fadd_sel_bias[dst] = other.value + 1;
                     fadd_sel_slot[dst] = (uint8_t)other_slot;
                     any_fadd_sel_bias = true;
                  }
               }
            }
         } else if ((I->op == AGX_OPCODE_IADD && I->shift == 0) ||
                    (I->op == AGX_OPCODE_BITOP &&
                     I->truth_table == UTIL_LUT2(a ^ b))) {
            /* Bitwise IEEE-754 sign flip (iadd/xor with 0x80000000) preserves
             * any positive 255^k scale factor bit-exactly. */
            if (I->nr_srcs == 2) {
               for (unsigned s = 0; s < 2; ++s) {
                  const agx_index v = I->src[s];
                  const agx_index m = I->src[1 - s];
                  if (v.type == AGX_INDEX_NORMAL && v.size == AGX_SIZE_32 &&
                      !v.memory && !v.abs && !v.neg && agx_channels(v) == 1 &&
                      v.value < nalloc && def_block[v.value] == block &&
                      scale_exp[v.value] > 0 &&
                      is_sign_bit_only_mask(m, def_instr, is_mov_imm,
                                            mov_imm_val, nalloc)) {
                     scale_exp[dst] = scale_exp[v.value];
                     break;
                  }
               }
            }
         } else if ((I->op == AGX_OPCODE_ICMPSEL ||
                     I->op == AGX_OPCODE_FCMPSEL) &&
                    I->nr_srcs == 4) {
            /* Selecting between two values with the same 255^k scale factor
             * (with unscaled comparands) preserves that scale factor. */
            bool cond_scaled = false;
            for (unsigned s = 0; s < 2; ++s) {
               if (I->src[s].type == AGX_INDEX_NORMAL &&
                   I->src[s].value < nalloc &&
                   scale_exp[I->src[s].value] > 0)
                  cond_scaled = true;
            }
            if (!cond_scaled) {
               const agx_index a = I->src[2];
               const agx_index b = I->src[3];
               if (a.type == AGX_INDEX_NORMAL && b.type == AGX_INDEX_NORMAL &&
                   a.size == AGX_SIZE_32 && b.size == AGX_SIZE_32 &&
                   !a.memory && !b.memory && !a.abs && !a.neg &&
                   !b.abs && !b.neg && agx_channels(a) == 1 &&
                   agx_channels(b) == 1 && a.value < nalloc &&
                   b.value < nalloc && def_block[a.value] == block &&
                   def_block[b.value] == block &&
                   scale_exp[a.value] > 0 &&
                   scale_exp[a.value] == scale_exp[b.value])
                  scale_exp[dst] = scale_exp[a.value];
            }
         } else if (I->op == AGX_OPCODE_FFMA && I->nr_srcs == 3) {
            uint8_t e0 = 0, e1 = 0, e2 = 0;
            if (I->src[0].type == AGX_INDEX_NORMAL &&
                I->src[0].value < nalloc &&
                def_block[I->src[0].value] == block)
               e0 = scale_exp[I->src[0].value];
            if (I->src[1].type == AGX_INDEX_NORMAL &&
                I->src[1].value < nalloc &&
                def_block[I->src[1].value] == block)
               e1 = scale_exp[I->src[1].value];
            if (I->src[2].type == AGX_INDEX_NORMAL &&
                I->src[2].value < nalloc &&
                def_block[I->src[2].value] == block)
               e2 = scale_exp[I->src[2].value];
            if (e2 > 0 && (unsigned)e0 + (unsigned)e1 == e2)
               scale_exp[dst] = e2;
         }
      }
   }

   if (!any_candidate) {
      ralloc_free(memctx);
      return false;
   }

   /* Pass 2: build connected components within each block and track external
    * uses (exits). */
   unsigned *parent = rzalloc_array(memctx, unsigned, nalloc);
   uint32_t *ext_uses = rzalloc_array(memctx, uint32_t, nalloc);
   agx_instr **sole_ext_use = rzalloc_array(memctx, agx_instr *, nalloc);
   agx_block **sole_ext_blk = rzalloc_array(memctx, agx_block *, nalloc);
   for (unsigned i = 0; i < nalloc; ++i)
      parent[i] = i;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         const bool I_scaled =
            I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
            I->dest[0].value < nalloc && scale_exp[I->dest[0].value] > 0 &&
            !is_leaf[I->dest[0].value] && !is_affine_root[I->dest[0].value];

         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= nalloc || scale_exp[v] == 0)
               continue;

            if (I_scaled && def_block[v] == block) {
               uf_union(parent, v, I->dest[0].value);
            } else {
               if (ext_uses[v] == 0) {
                  sole_ext_use[v] = I;
                  sole_ext_blk[v] = block;
               } else {
                  sole_ext_use[v] = NULL;
                  sole_ext_blk[v] = NULL;
               }
               ext_uses[v]++;
            }
         }
      }
   }

   /* Count net instructions saved before exit rescales (1 per removable linear
    * leaf; N per N-term affine chain before cross-row bias-sum sharing) and
    * required exit rescales per connected component. Exits within a component
    * that share the same foldable 32-bit sub-block fmul partner (which is
    * already live in F32 across those exits) with the same scale_exp share a
    * single rescale and are counted once. */
   struct exit_partner_key {
      unsigned comp;
      uint8_t exp;
      unsigned partner_val;
   };
   struct exit_partner_key *seen_partners = NULL;
   unsigned nseen_partners = 0, cap_seen_partners = 0;

   uint32_t *comp_saved = rzalloc_array(memctx, uint32_t, nalloc);
   uint32_t *comp_exits = rzalloc_array(memctx, uint32_t, nalloc);
   struct sel_bias_comp_key {
      unsigned comp;
      unsigned sel_val;
      uint32_t count;
   };
   struct sel_bias_comp_key *seen_sel_bias = NULL;
   unsigned nseen_sel_bias = 0, cap_seen_sel_bias = 0;

   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0)
         continue;
      unsigned r = uf_find(parent, v);
      if (fadd_sel_bias[v]) {
         const unsigned sv = fadd_sel_bias[v] - 1;
         bool found = false;
         for (unsigned i = 0; i < nseen_sel_bias; ++i) {
            if (seen_sel_bias[i].comp == r && seen_sel_bias[i].sel_val == sv) {
               seen_sel_bias[i].count++;
               found = true;
               break;
            }
         }
         if (!found) {
            if (nseen_sel_bias == cap_seen_sel_bias) {
               cap_seen_sel_bias =
                  cap_seen_sel_bias ? cap_seen_sel_bias * 2 : 16;
               seen_sel_bias = reralloc_array_size(
                  memctx, seen_sel_bias, sizeof(*seen_sel_bias),
                  cap_seen_sel_bias);
            }
            seen_sel_bias[nseen_sel_bias++] = (struct sel_bias_comp_key){
               .comp = r,
               .sel_val = sv,
               .count = 1,
            };
         }
      }
      if (is_leaf[v]) {
         if (ext_uses[v] == 0)
            comp_saved[r]++;
      } else {
         if (is_affine_root[v])
            comp_saved[r] += chain_len[v];
         if (ext_uses[v] > 0) {
            bool dup = false;
            agx_index p = agx_null();
            unsigned pslot = 0;
            if (ext_uses[v] == 1 &&
                match_exit_mul_partner(v, sole_ext_use[v], def_block[v],
                                       sole_ext_blk[v], &p, &pslot) &&
                p.type == AGX_INDEX_NORMAL && p.size == AGX_SIZE_32 &&
                !p.memory && agx_channels(p) == 1 && p.value < nalloc &&
                scale_exp[p.value] == 0 && def_block[p.value] == def_block[v] &&
                match_foldable_partner_fmul(def_instr[p.value], def_block[v],
                                            def_instr, def_block, is_mov_imm,
                                            mov_imm_val, nalloc, NULL, NULL,
                                            NULL, NULL, NULL)) {
               for (unsigned i = 0; i < nseen_partners; ++i) {
                  if (seen_partners[i].comp == r &&
                      seen_partners[i].exp == scale_exp[v] &&
                      seen_partners[i].partner_val == p.value) {
                     dup = true;
                     break;
                  }
               }
               if (!dup) {
                  if (nseen_partners == cap_seen_partners) {
                     cap_seen_partners =
                        cap_seen_partners ? cap_seen_partners * 2 : 32;
                     seen_partners = reralloc_array_size(
                        memctx, seen_partners, sizeof(*seen_partners),
                        cap_seen_partners);
                  }
                  seen_partners[nseen_partners++] = (struct exit_partner_key){
                     .comp = r,
                     .exp = scale_exp[v],
                     .partner_val = p.value,
                  };
               }
            }
            if (!dup)
               comp_exits[r]++;
         }
      }
   }

   /* Account for cloning a constant-arm select bias if it has uses outside a
    * single component. */
   for (unsigned i = 0; i < nseen_sel_bias; ++i) {
      if (seen_sel_bias[i].count < uses[seen_sel_bias[i].sel_val])
         comp_exits[seen_sel_bias[i].comp]++;
   }

   bool *comp_win = rzalloc_array(memctx, bool, nalloc);
   bool any_win = false;
   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0 || uf_find(parent, v) != v)
         continue;
      if (comp_exits[v] > 0 && comp_saved[v] >= comp_exits[v] + 2) {
         comp_win[v] = true;
         any_win = true;
      }
   }

   if (!any_win) {
      ralloc_free(memctx);
      return false;
   }

   /* Pass 3: rewrite winning components. */
   bool *widen_nf =
      allow_f16_normflt ? rzalloc_array(memctx, bool, nalloc) : NULL;
   bool any_widen_nf = false;
   bool *dead_affine_instr = NULL;

   /* 3.0. Rewrite winning affine dot-product chains in opening-`fmul` order per
    * block so shared `(x_0..x_{N-1}, bias)` bias terms dominate later rows. */
   if (any_affine_leaf) {
      unsigned *first_to_root = rzalloc_array(memctx, unsigned, nalloc);
      dead_affine_instr = rzalloc_array(memctx, bool, nalloc);
      bool any_win_affine = false;

      for (unsigned r = 0; r < nalloc; ++r) {
         if (is_affine_root[r] && comp_win[uf_find(parent, r)]) {
            first_to_root[chain_first[r]] = r + 1;
            any_win_affine = true;
         }
      }

      if (any_win_affine) {
         agx_foreach_block(ctx, block) {
            struct bias_cache_entry bias_cache[MAX_BIAS_CACHE_ENTRIES];
            unsigned nbias_cache = 0;
            struct {
               uint32_t bits;
               agx_index reg;
            } const_cache[8];
            unsigned nconst_cache = 0;

            agx_foreach_instr_in_block_safe(block, I) {
               if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3 ||
                   I->op == AGX_OPCODE_THREADGROUP_BARRIER) {
                  nbias_cache = 0;
                  continue;
               }
               if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
                   I->dest[0].value >= nalloc)
                  continue;
               const unsigned entry = first_to_root[I->dest[0].value];
               if (!entry)
                  continue;

               const unsigned r = entry - 1;
               const unsigned n = chain_len[r];
               unsigned nodes[MAX_AFFINE_CHAIN_LEN];
               unsigned cur = r;
               for (unsigned i = n; i > 0; --i) {
                  nodes[i - 1] = cur;
                  cur = chain_prev[cur];
               }

               agx_index xs[MAX_AFFINE_CHAIN_LEN];
               agx_index sorted_xs[MAX_AFFINE_CHAIN_LEN];
               for (unsigned i = 0; i < n; ++i)
                  xs[i] = sorted_xs[i] = chain_x[nodes[i]];
               sort_agx_operands(sorted_xs, n);

               /* The bias sum reads each x_i as well, and the opening `fmul` is
                * replaced below, so no rescale may be folded into a sole use. */
               for (unsigned i = 0; i < n; ++i) {
                  if (xs[i].type == AGX_INDEX_NORMAL)
                     sole_ext_use[xs[i].value] = NULL;
               }

               const float bias = chain_bias[r];
               const uint32_t bias_bits = fui(bias);
               agx_index bias_ssa = agx_null();
               for (unsigned c = 0; c < nbias_cache; ++c) {
                  if (bias_cache[c].count == n &&
                      bias_cache[c].bias_bits == bias_bits) {
                     bool eq = true;
                     for (unsigned i = 0; i < n; ++i) {
                        if (cmp_agx_operand(bias_cache[c].sorted_x[i],
                                            sorted_xs[i]) != 0) {
                           eq = false;
                           break;
                        }
                     }
                     if (eq) {
                        bias_ssa = bias_cache[c].bias_ssa;
                        break;
                     }
                  }
               }

               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               if (agx_is_null(bias_ssa)) {
                  agx_index sum_x = emit_balanced_fadd_tree(ctx, &b, xs, n);
                  const uint32_t scaled_bits = fui(bias / 255.0f);
                  agx_index k_bias = agx_null();
                  for (unsigned c = 0; c < nconst_cache; ++c) {
                     if (const_cache[c].bits == scaled_bits) {
                        k_bias = const_cache[c].reg;
                        break;
                     }
                  }
                  if (agx_is_null(k_bias)) {
                     k_bias = agx_mov_imm(&b, 32, scaled_bits);
                     if (nconst_cache < ARRAY_SIZE(const_cache)) {
                        const_cache[nconst_cache].bits = scaled_bits;
                        const_cache[nconst_cache].reg = k_bias;
                        nconst_cache++;
                     }
                  }
                  bias_ssa = agx_temp(ctx, AGX_SIZE_32);
                  agx_fmul_to(&b, bias_ssa, sum_x, k_bias);
                  if (nbias_cache < MAX_BIAS_CACHE_ENTRIES) {
                     bias_cache[nbias_cache].count = n;
                     bias_cache[nbias_cache].bias_bits = bias_bits;
                     memcpy(bias_cache[nbias_cache].sorted_x, sorted_xs,
                            n * sizeof(agx_index));
                     bias_cache[nbias_cache].bias_ssa = bias_ssa;
                     nbias_cache++;
                  }
               }

               /* Replace opening `fmul(x0, leaf0)` with `ffma(x0, lane0, bias_ssa)`. */
               agx_index lane0 = chain_lane[nodes[0]];
               if (allow_f16_normflt && is_normflt_f16_lane[lane0.value]) {
                  lane0.size = AGX_SIZE_32;
                  widen_nf[lane_nf_val[lane0.value]] = true;
                  any_widen_nf = true;
               }
               agx_instr *new_first =
                  agx_ffma_to(&b, I->dest[0], chain_x[nodes[0]], lane0,
                              bias_ssa);
               def_instr[nodes[0]] = new_first;
               agx_remove_instruction(I);

               /* Rewrite remaining `ffma(x_i, leaf_i, acc)` -> `ffma(x_i, lane_i, acc)`. */
               for (unsigned i = 1; i < n; ++i) {
                  agx_instr *step_I = def_instr[nodes[i]];
                  agx_index lane = chain_lane[nodes[i]];
                  if (allow_f16_normflt && is_normflt_f16_lane[lane.value]) {
                     lane.size = AGX_SIZE_32;
                     widen_nf[lane_nf_val[lane.value]] = true;
                     any_widen_nf = true;
                  }
                  step_I->src[0] = chain_x[nodes[i]];
                  step_I->src[1] = lane;
               }

               /* Mark all N affine leaves and their `* 255` defs for removal. */
               for (unsigned i = 0; i < n; ++i) {
                  const unsigned lv = chain_leaf[nodes[i]];
                  dead_affine_instr[lv] = true;
                  dead_affine_instr[affine_mul[lv]] = true;
               }
            }
         }

         for (unsigned v = 0; v < nalloc; ++v) {
            if (dead_affine_instr[v] && def_instr[v])
               agx_remove_instruction(def_instr[v]);
         }
      }
   }

   agx_index *exit_rescaled = rzalloc_array(memctx, agx_index, nalloc);
   for (unsigned v = 0; v < nalloc; ++v)
      exit_rescaled[v] = agx_null();

   /* 3a. Emit exit rescales (folding into an f16 partner scale `d` or a shared
    * `fmul(d_f16, bounded)` sub-block scale in F32 when overflow-safe). */
   bool *exit_folded_in_use = rzalloc_array(memctx, bool, nalloc);
   uint32_t *partner_hits = rzalloc_array(memctx, uint32_t, nalloc);
   uint8_t *partner_exp = rzalloc_array(memctx, uint8_t, nalloc);
   bool *partner_folded = rzalloc_array(memctx, bool, nalloc);
   bool *partner_is_foldable = rzalloc_array(memctx, bool, nalloc);
   agx_index *partner_rescaled_e1 = rzalloc_array(memctx, agx_index, nalloc);
   agx_index *partner_rescaled_e2 = rzalloc_array(memctx, agx_index, nalloc);
   for (unsigned i = 0; i < nalloc; ++i) {
      partner_rescaled_e1[i] = agx_null();
      partner_rescaled_e2[i] = agx_null();
   }
   bool any_partner_cand = false;

   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0 || is_leaf[v] || ext_uses[v] != 1)
         continue;
      if (!comp_win[uf_find(parent, v)])
         continue;
      agx_index p = agx_null();
      unsigned pslot = 0;
      if (!match_exit_mul_partner(v, sole_ext_use[v], def_block[v],
                                  sole_ext_blk[v], &p, &pslot))
         continue;
      if (p.type != AGX_INDEX_NORMAL || p.size != AGX_SIZE_32 || p.memory ||
          agx_channels(p) != 1 || p.value >= nalloc || scale_exp[p.value] != 0 ||
          def_block[p.value] != def_block[v])
         continue;

      if (partner_exp[p.value] == 0)
         partner_exp[p.value] = scale_exp[v];
      else if (partner_exp[p.value] != scale_exp[v])
         partner_exp[p.value] = 0xff;
      partner_hits[p.value]++;
      any_partner_cand = true;
   }

   if (any_partner_cand) {
      agx_foreach_block(ctx, block) {
         struct {
            agx_index d_bare;
            uint8_t exp;
            agx_index scaled;
         } d_cache[16];
         unsigned nd_cache = 0;

         agx_foreach_instr_in_block(block, P) {
            if (P->op == AGX_OPCODE_SCOPED_BARRIER_AGX3 ||
                P->op == AGX_OPCODE_THREADGROUP_BARRIER) {
               nd_cache = 0;
               continue;
            }
            if (P->nr_dests != 1 || P->dest[0].type != AGX_INDEX_NORMAL ||
                P->dest[0].value >= nalloc)
               continue;

            const unsigned pv = P->dest[0].value;
            if (!partner_hits[pv])
               continue;

            int f16_slot = -1;
            agx_index d = agx_null();
            agx_instr *scaled_mul = NULL;
            unsigned const_slot = 0;
            float mul_const = 1.0f;
            if (!match_foldable_partner_fmul(
                   P, block, def_instr, def_block, is_mov_imm, mov_imm_val,
                   nalloc, &f16_slot, &d, &scaled_mul, &const_slot, &mul_const))
               continue;

            partner_is_foldable[pv] = true;

            if (partner_hits[pv] != uses[pv] ||
                (partner_exp[pv] != 1 && partner_exp[pv] != 2))
               continue;

            const float factor =
               (partner_exp[pv] == 1) ? 255.0f : 65025.0f;

            if (scaled_mul) {
               const float new_c = mul_const * factor;
               if (uses[scaled_mul->dest[0].value] == 1) {
                  agx_builder b =
                     agx_init_builder(ctx, agx_before_instr(scaled_mul));
                  scaled_mul->src[const_slot] =
                     agx_mov_imm(&b, 32, fui(new_c));
               } else {
                  agx_builder b = agx_init_builder(ctx, agx_before_instr(P));
                  agx_index k = agx_mov_imm(&b, 32, fui(new_c));
                  agx_index dK = agx_temp(ctx, AGX_SIZE_32);
                  agx_fmul_to(&b, dK, d, k);
                  P->src[f16_slot] = dK;
               }
               partner_folded[pv] = true;
               continue;
            }

            agx_index d_bare = d;
            d_bare.abs = false;
            d_bare.neg = false;

            agx_index dK = agx_null();
            for (unsigned c = 0; c < nd_cache; ++c) {
               if (d_cache[c].exp == partner_exp[pv] &&
                   cmp_agx_operand(d_cache[c].d_bare, d_bare) == 0) {
                  dK = d_cache[c].scaled;
                  break;
               }
            }
            if (agx_is_null(dK)) {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(P));
               agx_index k = agx_mov_imm(&b, 32, fui(factor));
               dK = agx_temp(ctx, AGX_SIZE_32);
               agx_fmul_to(&b, dK, d_bare, k);
               if (nd_cache < ARRAY_SIZE(d_cache)) {
                  d_cache[nd_cache].d_bare = d_bare;
                  d_cache[nd_cache].exp = partner_exp[pv];
                  d_cache[nd_cache].scaled = dK;
                  nd_cache++;
               }
            }
            dK.abs = d.abs;
            dK.neg = d.neg;
            P->src[f16_slot] = dK;
            partner_folded[pv] = true;
         }
      }
   }

   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0 || is_leaf[v] || ext_uses[v] == 0)
         continue;
      if (!comp_win[uf_find(parent, v)])
         continue;

      const uint8_t exp = scale_exp[v];
      const float factor = (exp == 1) ? 255.0f : 65025.0f;
      agx_instr *U = sole_ext_use[v];
      bool folded = false;
      agx_index d = agx_null();
      unsigned dslot = 0;
      if (ext_uses[v] == 1 &&
          match_exit_mul_partner(v, U, def_block[v], sole_ext_blk[v], &d,
                                 &dslot)) {
         if (d.type == AGX_INDEX_NORMAL && d.size == AGX_SIZE_32 &&
             d.value < nalloc && partner_folded[d.value]) {
            exit_folded_in_use[v] = true;
            folded = true;
         } else if (d.type == AGX_INDEX_NORMAL && d.size == AGX_SIZE_32 &&
                    d.value < nalloc && partner_is_foldable[d.value]) {
            agx_index *slot_ref =
               (exp == 1) ? &partner_rescaled_e1[d.value]
                          : &partner_rescaled_e2[d.value];
            if (agx_is_null(*slot_ref)) {
               agx_instr *P = def_instr[d.value];
               agx_builder b = agx_init_builder(ctx, agx_after_instr(P));
               agx_index k = agx_mov_imm(&b, 32, fui(factor));
               agx_index pK = agx_temp(ctx, AGX_SIZE_32);
               agx_fmul_to(&b, pK, P->dest[0], k);
               *slot_ref = pK;
            }
            agx_index pK = *slot_ref;
            pK.abs = d.abs;
            pK.neg = d.neg;
            U->src[dslot] = pK;
            exit_folded_in_use[v] = true;
            folded = true;
         } else if ((d.type == AGX_INDEX_NORMAL ||
                     d.type == AGX_INDEX_UNIFORM) &&
                    d.size == AGX_SIZE_16 && !d.memory &&
                    agx_channels(d) == 1) {
            agx_index d_bare = d;
            d_bare.abs = false;
            d_bare.neg = false;
            agx_builder b = agx_init_builder(ctx, agx_before_instr(U));
            agx_index k = agx_mov_imm(&b, 32, fui(factor));
            agx_index dK = agx_temp(ctx, AGX_SIZE_32);
            agx_fmul_to(&b, dK, d_bare, k);
            dK.abs = d.abs;
            dK.neg = d.neg;
            U->src[dslot] = dK;
            exit_folded_in_use[v] = true;
            folded = true;
         }
      }

      if (!folded) {
         agx_instr *D = def_instr[v];
         agx_builder b = agx_init_builder(ctx, agx_after_instr(D));
         agx_index k = agx_mov_imm(&b, 32, fui(factor));
         agx_index rescaled = agx_temp(ctx, AGX_SIZE_32);
         agx_fmul_to(&b, rescaled, D->dest[0], k);
         exit_rescaled[v] = rescaled;
      }
   }

   /* 3b. Rewrite internal uses of leaves -> raw normflt lanes, external uses of
    * non-folded exits -> exit_rescaled[v], and rescale winning select biases. */
   if (any_fadd_sel_bias) {
      uint32_t *sel_win_uses = rzalloc_array(memctx, uint32_t, nalloc);
      bool *sel_inplace_done = rzalloc_array(memctx, bool, nalloc);
      agx_index *sel_clone = rzalloc_array(memctx, agx_index, nalloc);
      for (unsigned i = 0; i < nalloc; ++i)
         sel_clone[i] = agx_null();

      for (unsigned v = 0; v < nalloc; ++v) {
         if (fadd_sel_bias[v] && comp_win[uf_find(parent, v)])
            sel_win_uses[fadd_sel_bias[v] - 1]++;
      }

      for (unsigned v = 0; v < nalloc; ++v) {
         if (!fadd_sel_bias[v] || !comp_win[uf_find(parent, v)])
            continue;
         agx_instr *I = def_instr[v];
         if (!I)
            continue;

         const unsigned sv = fadd_sel_bias[v] - 1;
         agx_instr *S = def_instr[sv];
         float c2 = 0.0f, c3 = 0.0f;
         match_const_sel_bias(S, is_mov_imm, mov_imm_val, nalloc, &c2, &c3);
         if (sel_win_uses[sv] == uses[sv]) {
            if (!sel_inplace_done[sv]) {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(S));
               S->src[2] = agx_mov_imm(&b, 32, fui(c2 / 255.0f));
               S->src[3] = agx_mov_imm(&b, 32, fui(c3 / 255.0f));
               sel_inplace_done[sv] = true;
            }
         } else {
            if (agx_is_null(sel_clone[sv])) {
               agx_builder b = agx_init_builder(ctx, agx_after_instr(S));
               agx_index k2 = agx_mov_imm(&b, 32, fui(c2 / 255.0f));
               agx_index k3 = agx_mov_imm(&b, 32, fui(c3 / 255.0f));
               agx_index dst = agx_temp(ctx, AGX_SIZE_32);
               if (S->op == AGX_OPCODE_ICMPSEL)
                  agx_icmpsel_to(&b, dst, S->src[0], S->src[1], k2, k3,
                                 S->icond);
               else
                  agx_fcmpsel_to(&b, dst, S->src[0], S->src[1], k2, k3,
                                 S->fcond);
               sel_clone[sv] = dst;
            }
            I->src[fadd_sel_slot[v]] = sel_clone[sv];
         }
      }
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         const bool I_in_win =
            I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
            I->dest[0].value < nalloc && scale_exp[I->dest[0].value] > 0 &&
            !is_leaf[I->dest[0].value] && !is_affine_root[I->dest[0].value] &&
            comp_win[uf_find(parent, I->dest[0].value)];

         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= nalloc || scale_exp[v] == 0)
               continue;
            if (!comp_win[uf_find(parent, v)])
               continue;

            if (I_in_win && def_block[v] == block) {
               if (is_leaf[v]) {
                  agx_index rep = leaf_lane[v];
                  if (allow_f16_normflt && is_normflt_f16_lane[rep.value]) {
                     rep.size = AGX_SIZE_32;
                     widen_nf[lane_nf_val[rep.value]] = true;
                     any_widen_nf = true;
                  }
                  rep.abs = I->src[s].abs;
                  rep.neg = I->src[s].neg;
                  I->src[s] = rep;
               }
            } else if (!is_leaf[v] && !exit_folded_in_use[v] &&
                       !agx_is_null(exit_rescaled[v])) {
               /* Do not rewrite the rescale fmul itself. */
               if (I->nr_dests == 1 &&
                   I->dest[0].type == AGX_INDEX_NORMAL &&
                   I->dest[0].value == exit_rescaled[v].value)
                  continue;
               agx_index rep = exit_rescaled[v];
               rep.abs = I->src[s].abs;
               rep.neg = I->src[s].neg;
               I->src[s] = rep;
            }
         }
      }
   }

   /* 3c. Remove now-dead leaves in winning components. */
   bool *removed_leaf =
      any_widen_nf ? rzalloc_array(memctx, bool, nalloc) : NULL;
   for (unsigned v = 0; v < nalloc; ++v) {
      if (is_leaf[v] && ext_uses[v] == 0 && comp_win[uf_find(parent, v)] &&
          def_instr[v]) {
         if (removed_leaf)
            removed_leaf[v] = true;
         agx_remove_instruction(def_instr[v]);
      }
   }

   /* 3d. Widen any winning M5 normflt.f16 pair to normflt.f32 so factored
    * `lane * 255.0f` keeps exact byte values; convert any surviving sibling
    * `hmul(lane, 255.0h)` to narrowing `fmul.f16`. */
   if (any_widen_nf) {
      for (unsigned nv = 0; nv < nalloc; ++nv) {
         if (!widen_nf[nv])
            continue;
         agx_instr *nf = def_instr[nv];
         agx_instr *sp = nf_split_instr[nv];
         assert(nf && sp);
         nf->dest[0].size = AGX_SIZE_32;
         sp->src[0].size = AGX_SIZE_32;
         agx_foreach_dest(sp, d) {
            if (sp->dest[d].type != AGX_INDEX_NORMAL)
               continue;
            const unsigned lv = sp->dest[d].value;
            sp->dest[d].size = AGX_SIZE_32;
            if (uses[lv] != 1)
               continue;
            agx_instr *hm = sole_use[lv];
            const unsigned hmv = hm->dest[0].value;
            if ((dead_affine_instr && dead_affine_instr[hmv]) ||
                removed_leaf[hmv])
               continue;
            hm->op = AGX_OPCODE_FMUL;
            agx_foreach_src(hm, hs) {
               if (hm->src[hs].type == AGX_INDEX_NORMAL &&
                   hm->src[hs].value == lv)
                  hm->src[hs].size = AGX_SIZE_32;
            }
         }
      }
   }

   ralloc_free(memctx);
   return true;
}

void
agx_opt_agx3_normflt_dot_scale(agx_context *ctx)
{
   if (ctx->is_preamble ||
       ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C)
      return;

   factor_normflt_dot_scale(ctx);
}
