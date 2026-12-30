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
 * Linear dot-product scale factoring for G18G (AGX3D) U8NORM byte-pair
 * dequantization (`agx_opt_agx3_normflt_dot_scale`):
 *
 * After `agx_opt_agx3_normflt_byte_pairs()` lowers paired byte unpacks to
 * `normflt_agx3(U8NORM)` (producing lanes in `[0, 1] = byte / 255.0f`) followed
 * by per-lane `fmul(lane, 255.0f)`, quantized dot-product kernels (such as
 * Q2_K, Q4_K, and Q5_K GEMV / MoE MUL_MAT_ID) feed dozens of `lane * 255.0f`
 * leaves into homogeneous linear `fmul` / `fadd` / `ffma` accumulation trees
 * before multiplying by a single block-level scale.
 *
 * Track homogeneous powers of 255 (`255^1` and `255^2 = 65025.0f`) within each
 * basic block. When a connected component eliminates strictly more leaf
 * `fmul(*255)` instructions than exit rescales needed (net >= 2 instructions
 * saved), strip `* 255` from every removable leaf and re-apply `255^exp` once
 * at each exit — folding the rescale directly into an f16 scale partner `d` in
 * F32 when overflow-safe (`max_f16 * 65025.0f = 4.26e9 << FLT_MAX`).
 */

static bool
is_const_255(agx_index idx, const bool *is_mov_imm, const uint64_t *mov_imm_val,
             unsigned nalloc)
{
   if (idx.type != AGX_INDEX_NORMAL ||
       (idx.size != AGX_SIZE_32 && idx.size != AGX_SIZE_16) ||
       agx_channels(idx) != 1 || idx.value >= nalloc ||
       !is_mov_imm[idx.value])
      return false;

   float f = idx.size == AGX_SIZE_16
                ? _mesa_half_to_float((uint16_t)mov_imm_val[idx.value])
                : uif((uint32_t)mov_imm_val[idx.value]);
   if (idx.abs)
      f = fabsf(f);
   if (idx.neg)
      f = -f;
   return f == 255.0f;
}

static bool
is_normflt_u8_lane_mul255(const agx_instr *I, const bool *is_normflt_lane,
                          const bool *is_mov_imm, const uint64_t *mov_imm_val,
                          unsigned nalloc, agx_index *out_lane)
{
   if (!I || I->op != AGX_OPCODE_FMUL || I->saturate || I->no_contraction ||
       I->no_reassoc || I->round_toward_zero || I->nr_dests != 1 ||
       I->nr_srcs != 2 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      const agx_index u = I->src[s];
      const agx_index k = I->src[1 - s];
      if (u.type == AGX_INDEX_NORMAL && u.size == AGX_SIZE_32 &&
          agx_channels(u) == 1 && !u.abs && !u.neg && u.value < nalloc &&
          is_normflt_lane[u.value] &&
          is_const_255(k, is_mov_imm, mov_imm_val, nalloc)) {
         if (out_lane)
            *out_lane = u;
         return true;
      }
   }

   return false;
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
   bool has_normflt = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_NORMFLT_AGX3 &&
             I->format == AGX_FORMAT_U8NORM && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL &&
             I->dest[0].size == AGX_SIZE_32) {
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
   bool *is_mov_imm = rzalloc_array(memctx, bool, nalloc);
   uint64_t *mov_imm_val = rzalloc_array(memctx, uint64_t, nalloc);
   bool *is_normflt_lane = rzalloc_array(memctx, bool, nalloc);

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
             I->dest[0].value < nalloc) {
            def_instr[I->dest[0].value] = I;
            def_block[I->dest[0].value] = block;
            if (I->op == AGX_OPCODE_MOV_IMM) {
               is_mov_imm[I->dest[0].value] = true;
               mov_imm_val[I->dest[0].value] = I->imm;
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
             nf->format != AGX_FORMAT_U8NORM || nf->nr_dests != 1 ||
             nf->dest[0].size != AGX_SIZE_32)
            continue;
         agx_foreach_dest(I, d) {
            if (I->dest[d].type == AGX_INDEX_NORMAL &&
                I->dest[d].size == AGX_SIZE_32 &&
                agx_channels(I->dest[d]) == 1 && I->dest[d].value < nalloc) {
               is_normflt_lane[I->dest[d].value] = true;
               any_lane = true;
            }
         }
      }
   }

   if (!any_lane) {
      ralloc_free(memctx);
      return false;
   }

   uint8_t *scale_exp = rzalloc_array(memctx, uint8_t, nalloc);
   bool *is_leaf = rzalloc_array(memctx, bool, nalloc);
   agx_index *leaf_lane = rzalloc_array(memctx, agx_index, nalloc);

   /* Pass 1: forward propagation of homogeneous 255^k (k in {1, 2}) factors
    * within each basic block. */
   bool any_candidate = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
             I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1 ||
             I->dest[0].value >= nalloc)
            continue;

         if (I->saturate || I->no_contraction || I->no_reassoc ||
             I->round_toward_zero)
            continue;

         const unsigned dst = I->dest[0].value;
         agx_index lane;
         if (is_normflt_u8_lane_mul255(I, is_normflt_lane, is_mov_imm,
                                       mov_imm_val, nalloc, &lane)) {
            scale_exp[dst] = 1;
            is_leaf[dst] = true;
            leaf_lane[dst] = lane;
            any_candidate = true;
            continue;
         }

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
         } else if (I->op == AGX_OPCODE_FADD && I->nr_srcs == 2 &&
                    !agx_is_equiv(I->src[1], agx_negzero())) {
            uint8_t e0 = 0, e1 = 0;
            if (I->src[0].type == AGX_INDEX_NORMAL &&
                I->src[0].value < nalloc &&
                def_block[I->src[0].value] == block)
               e0 = scale_exp[I->src[0].value];
            if (I->src[1].type == AGX_INDEX_NORMAL &&
                I->src[1].value < nalloc &&
                def_block[I->src[1].value] == block)
               e1 = scale_exp[I->src[1].value];
            if (e0 > 0 && e0 == e1)
               scale_exp[dst] = e0;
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
            !is_leaf[I->dest[0].value];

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

   /* Count removable leaves (leaves with zero external uses) and required exit
    * rescales per connected component. */
   uint32_t *comp_leaves = rzalloc_array(memctx, uint32_t, nalloc);
   uint32_t *comp_exits = rzalloc_array(memctx, uint32_t, nalloc);
   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0)
         continue;
      unsigned r = uf_find(parent, v);
      if (is_leaf[v]) {
         if (ext_uses[v] == 0)
            comp_leaves[r]++;
      } else if (ext_uses[v] > 0) {
         comp_exits[r]++;
      }
   }

   bool *comp_win = rzalloc_array(memctx, bool, nalloc);
   bool any_win = false;
   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0 || uf_find(parent, v) != v)
         continue;
      if (comp_exits[v] > 0 && comp_leaves[v] >= comp_exits[v] + 2) {
         comp_win[v] = true;
         any_win = true;
      }
   }

   if (!any_win) {
      ralloc_free(memctx);
      return false;
   }

   /* Pass 3: rewrite winning components. */
   agx_index *exit_rescaled = rzalloc_array(memctx, agx_index, nalloc);
   for (unsigned v = 0; v < nalloc; ++v)
      exit_rescaled[v] = agx_null();

   /* 3a. Emit exit rescales (folding into an f16 partner scale `d` in F32 when
    * overflow-safe). */
   bool *exit_folded_in_use = rzalloc_array(memctx, bool, nalloc);
   for (unsigned v = 0; v < nalloc; ++v) {
      if (scale_exp[v] == 0 || is_leaf[v] || ext_uses[v] == 0)
         continue;
      if (!comp_win[uf_find(parent, v)])
         continue;

      const float factor = (scale_exp[v] == 1) ? 255.0f : 65025.0f;
      agx_instr *U = sole_ext_use[v];
      bool folded = false;
      if (ext_uses[v] == 1 && U && sole_ext_blk[v] == def_block[v] &&
          (U->op == AGX_OPCODE_FMUL || U->op == AGX_OPCODE_FFMA) &&
          !U->saturate && !U->no_contraction && !U->no_reassoc &&
          !U->round_toward_zero && U->nr_dests == 1 &&
          U->dest[0].size == AGX_SIZE_32 && agx_channels(U->dest[0]) == 1) {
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
         if (hits == 1 && !in_addend) {
            const agx_index d = U->src[1 - slot];
            if ((d.type == AGX_INDEX_NORMAL || d.type == AGX_INDEX_UNIFORM) &&
                d.size == AGX_SIZE_16 && !d.memory && agx_channels(d) == 1) {
               agx_index d_bare = d;
               d_bare.abs = false;
               d_bare.neg = false;
               agx_builder b = agx_init_builder(ctx, agx_before_instr(U));
               agx_index k = agx_mov_imm(&b, 32, fui(factor));
               agx_index dK = agx_temp(ctx, AGX_SIZE_32);
               agx_fmul_to(&b, dK, d_bare, k);
               dK.abs = d.abs;
               dK.neg = d.neg;
               U->src[1 - slot] = dK;
               exit_folded_in_use[v] = true;
               folded = true;
            }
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

   /* 3b. Rewrite internal uses of leaves -> raw normflt lanes, and external
    * uses of non-folded exits -> exit_rescaled[v]. */
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         const bool I_in_win =
            I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
            I->dest[0].value < nalloc && scale_exp[I->dest[0].value] > 0 &&
            !is_leaf[I->dest[0].value] &&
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
   for (unsigned v = 0; v < nalloc; ++v) {
      if (is_leaf[v] && ext_uses[v] == 0 && comp_win[uf_find(parent, v)] &&
          def_instr[v]) {
         agx_remove_instruction(def_instr[v]);
      }
   }

   ralloc_free(memctx);
   return true;
}

void
agx_opt_agx3_normflt_dot_scale(agx_context *ctx)
{
   if (ctx->is_preamble || !ctx->key->dev.emit_agx3d)
      return;

   factor_normflt_dot_scale(ctx);
}
