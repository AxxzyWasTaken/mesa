/*
 * Copyright 2024 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/half_float.h"
#include "util/u_debug.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

static bool
has_compactable_f32_imm(agx_context *ctx)
{
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].size == AGX_SIZE_32) {
         uint16_t compact = _mesa_float_to_half(uif(I->imm));
         if (I->imm == fui(_mesa_half_to_float(compact)))
            return true;
      }
   }
   return false;
}

/*
 * AGX can convert 16-bit sources to 32-bit for free, so it's beneficial to
 * compact 32-bit constants down to 16-bit when doing so is lossless. This
 * reduces register pressure (GPR or uniform, depending on whether the constant
 * is promoted).
 */
void
agx_opt_compact_constants(agx_context *ctx)
{
   if (ctx->alloc == 0 || !has_compactable_f32_imm(ctx))
      return;

   /* TODO: Handle ints too */
   enum { STACK_BITS = 4096 };
   BITSET_DECLARE(stack_float, STACK_BITS);
   BITSET_DECLARE(stack_other, STACK_BITS);
   BITSET_DECLARE(stack_wide, STACK_BITS);
   BITSET_DECLARE(stack_replaced, STACK_BITS);
   const bool on_stack = ctx->alloc <= STACK_BITS;
   BITSET_WORD *src_float, *src_other, *src_wide, *replaced;
   if (on_stack) {
      const size_t bytes = BITSET_BYTES(ctx->alloc);
      memset(stack_float, 0, bytes);
      memset(stack_other, 0, bytes);
      memset(stack_wide, 0, bytes);
      memset(stack_replaced, 0, bytes);
      src_float = stack_float;
      src_other = stack_other;
      src_wide = stack_wide;
      replaced = stack_replaced;
   } else {
      src_float = BITSET_CALLOC(ctx->alloc);
      src_other = BITSET_CALLOC(ctx->alloc);
      src_wide = BITSET_CALLOC(ctx->alloc);
      replaced = BITSET_CALLOC(ctx->alloc);
   }

   /* An AGX3 f32 add takes at most one half register, so a constant added to
    * a half in an f32 add must stay 32-bit. On AGX3C/AGX3D, unfused FCMP
    * widens half comparands back to f32; on AGX3D, mixed-width CF float
    * compares and non-bool-select 32-bit (or untied 16-bit) FCMPSEL also widen
    * half comparands back to f32, turning a compacted constant into a 16-bit
    * uniform/immediate load plus split plus fadd(-0.0) instead of a direct
    * 32-bit uniform or immediate read. */
   const bool agx3 = ctx->key && agx_encoding_is_agx3(ctx->key->dev.encoding);
   const bool agx3c =
      ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   const bool agx3d = agx3c && ctx->key->dev.emit_agx3d;

   /* Analyze the types that we read constants as */
   agx_foreach_instr_global(ctx, I) {
      const bool wide_float_op =
         agx3 && (I->op == AGX_OPCODE_FLTNORM_AGX3 ||
                  I->op == AGX_OPCODE_NORMFLT_AGX3 ||
                  I->op == AGX_OPCODE_PACK_RGB10A2_AGX3 ||
                  I->op == AGX_OPCODE_SINC_AGX3 ||
                  I->op == AGX_OPCODE_BITTEST_SELECT_AGX3 ||
                  I->op == AGX_OPCODE_PERSP_MUL_AGX3 ||
                  I->op == AGX_OPCODE_PERSP_RCP_AGX3 ||
                  I->op == AGX_OPCODE_UNIFORM_FADD_AGX3 ||
                  I->op == AGX_OPCODE_UNIFORM_FMUL_AGX3 ||
                  I->op == AGX_OPCODE_UNIFORM_FFMA_AGX3 ||
                  I->op == AGX_OPCODE_RSQRT ||
                  (I->op == AGX_OPCODE_SRSQRT && I->nr_srcs == 1 &&
                   (I->src[0].abs || I->src[0].neg)));
      const bool agx3c_wide_fcmp =
         agx3c && I->op == AGX_OPCODE_FCMP && I->nr_srcs == 2;
      const bool agx3d_cf_fcmp =
         agx3d && I->nr_srcs == 2 &&
         (I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_WHILE_FCMP ||
          I->op == AGX_OPCODE_BREAK_IF_FCMP);
      const bool agx3d_fcmpsel =
         agx3d && I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4 &&
         I->nr_dests == 1;
      const bool agx3d_fcmpsel_bool32 =
         agx3d_fcmpsel && I->dest[0].size == AGX_SIZE_32 &&
         I->src[2].type == AGX_INDEX_IMMEDIATE &&
         I->src[3].type == AGX_INDEX_IMMEDIATE &&
         I->src[2].value + I->src[3].value == 1;

      agx_foreach_ssa_src(I, s) {
         const bool half_pair =
            agx3 &&
            (I->op == AGX_OPCODE_FADD ||
             (agx3d && I->op == AGX_OPCODE_FMUL)) &&
            I->nr_srcs == 2 && I->dest[0].size == AGX_SIZE_32 && s < 2 &&
            I->src[1 - s].type == AGX_INDEX_NORMAL &&
            I->src[1 - s].size == AGX_SIZE_16;
         const bool wide_cmp_src =
            s < 2 &&
            (agx3c_wide_fcmp ||
             (agx3d_cf_fcmp && I->src[s ^ 1].size == AGX_SIZE_32) ||
             (agx3d_fcmpsel &&
              ((I->dest[0].size == AGX_SIZE_32 &&
                (!agx3d_fcmpsel_bool32 ||
                 I->src[s ^ 1].size == AGX_SIZE_16)) ||
               I->dest[0].size == AGX_SIZE_16)));

         if (agx_is_float_src(I, s) && !half_pair) {
            BITSET_SET(src_float, I->src[s].value);
            if (wide_float_op || wide_cmp_src)
               BITSET_SET(src_wide, I->src[s].value);
         } else
            BITSET_SET(src_other, I->src[s].value);
      }
   }

   bool any_replaced = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].size == AGX_SIZE_32) {
         unsigned v = I->dest[0].value;

         if (BITSET_TEST(src_float, v) && !BITSET_TEST(src_other, v) &&
             !BITSET_TEST(src_wide, v)) {
            /* Try to compact to f16 */
            uint16_t compact = _mesa_float_to_half(uif(I->imm));

            if (I->imm == fui(_mesa_half_to_float(compact))) {
               I->dest[0].size = AGX_SIZE_16;
               I->imm = compact;
               BITSET_SET(replaced, v);
               any_replaced = true;
            }
         }
      }
   }

   if (any_replaced) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_MOV_IMM)
            continue;
         agx_foreach_ssa_src(I, s) {
            if (BITSET_TEST(replaced, I->src[s].value))
               I->src[s].size = AGX_SIZE_16;
         }
      }
   }

   if (!on_stack) {
      free(replaced);
      free(src_wide);
      free(src_float);
      free(src_other);
   }
}

/* Bound pairing lookahead inside AGX3B's 16-instruction register-cache window
 * so the hoisted high half stays hot in the register cache without evicting
 * nearby temporaries. */
#define AGX3_PAIR_MOV_IMM16_MAX_DIST 12u

static bool
is_pairable_mov_imm16(const agx_instr *I)
{
   return I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 && I->nr_srcs == 0 &&
          !I->saturate && I->dest[0].type == AGX_INDEX_NORMAL &&
          !I->dest[0].memory && I->dest[0].size == AGX_SIZE_16 &&
          agx_channels(I->dest[0]) == 1 && I->imm > 0xffu &&
          I->imm <= UINT16_MAX;
}

static bool
is_pairable_g18g_lowered_mov_imm(const agx_instr *I)
{
   return I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 && I->nr_srcs == 0 &&
          !I->saturate && I->dest[0].type == AGX_INDEX_NORMAL &&
          !I->dest[0].memory && I->dest[0].size == AGX_SIZE_32 &&
          agx_channels(I->dest[0]) == 1 && I->imm > 0xffu &&
          I->imm <= UINT16_MAX;
}

static bool
mov_imm16_user_is_ineligible(const agx_instr *I)
{
   if (agx_is_texture_publication(I))
      return true;

   switch (I->op) {
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_EXPORT:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_IMAGE_WRITE:
   case AGX_OPCODE_PACK_SAMPLER_LOD_AGX3:
   case AGX_OPCODE_ST_TILE:
   case AGX_OPCODE_ST_VARY:
   case AGX_OPCODE_ST_VARY_MUL_AGX3:
   case AGX_OPCODE_ST_VARY_FMA_AGX3:
   case AGX_OPCODE_SINC_AGX3:
   case AGX_OPCODE_BITTEST_SELECT_AGX3:
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_FLTNORM_AGX3:
      return true;
   default:
      return false;
   }
}

static bool
breaks_mov_imm_pair_window(const agx_instr *I)
{
   if (instr_after_logical_end(I))
      return true;

   const enum agx_schedule_class cls = agx_opcodes_info[I->op].schedule_class;
   return cls == AGX_SCHEDULE_CLASS_BARRIER ||
          cls == AGX_SCHEDULE_CLASS_COVERAGE ||
          cls == AGX_SCHEDULE_CLASS_INVALID;
}

static bool
g18g_lowered_split_matches(const agx_instr *I, const agx_instr *S,
                           unsigned orig_alloc, const BITSET_WORD *has_use,
                           const BITSET_WORD *ineligible)
{
   if (!S || S->op != AGX_OPCODE_SPLIT || S->nr_srcs != 1 || S->nr_dests != 2)
      return false;

   if (S->src[0].type != AGX_INDEX_NORMAL || S->src[0].memory ||
       S->src[0].value != I->dest[0].value || S->src[0].size != AGX_SIZE_32 ||
       agx_channels(S->src[0]) != 1)
      return false;

   if (S->dest[0].type != AGX_INDEX_NORMAL || S->dest[0].memory ||
       S->dest[0].size != AGX_SIZE_16 || agx_channels(S->dest[0]) != 1)
      return false;

   if (S->dest[1].type != AGX_INDEX_NULL) {
      if (S->dest[1].type != AGX_INDEX_NORMAL || S->dest[1].memory ||
          S->dest[1].value >= orig_alloc ||
          BITSET_TEST(has_use, S->dest[1].value))
         return false;
   }

   const unsigned v = S->dest[0].value;
   return v < orig_alloc && BITSET_TEST(has_use, v) &&
          !BITSET_TEST(ineligible, v);
}

/*
 * On AGX3B, AGX3C, and G18G (AGX3D), materializing two nearby non-trivial
 * 16-bit immediates (> 0xff) costs two ldimm instructions (16 bytes on
 * AGX3B/AGX3C; two 6-byte dword ldimms on G18G after agx_lower_agx3_immediates
 * widens each half constant to mov_imm.32(c) + split(lo, null)).
 * Pack nearby intra-block pairs of 16-bit `mov_imm` instructions (and on G18G,
 * lowered single-half `mov_imm.32` + `split(lo, null)` pairs) into a single
 * 32-bit `mov_imm(c0 | (c1 << 16))` (8 bytes on AGX3B/AGX3C; 6-byte even-dest
 * `ldimm 2` on AGX3D) followed by a killed `split`, which register allocation
 * coalesces into an aligned `(rXl, rXh)` pair with zero copies.
 *
 * Only pair when exact post-pairing demand (including the temporary split
 * accounting in agx_calc_block_register_demand()) stays within `demand_cap`,
 * guaranteeing zero spills and zero occupancy-tier regressions.
 */
bool
agx3_opt_pair_mov_imm16(agx_context *ctx, unsigned demand_cap)
{
   if (!ctx->key || ctx->is_preamble || ctx->key->is_helper ||
       ctx->alloc == 0 || demand_cap == 0)
      return false;

   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   if (enc != AGX_ISA_ENCODING_AGX3B && enc != AGX_ISA_ENCODING_AGX3C)
      return false;

   const bool is_g18g = agx_is_agx3d(&ctx->key->dev);
   if (is_g18g && ctx->out && ctx->out->uses_ray_traversal)
      return false;

   /* Fast early exit when no block has at least two candidate 16-bit loads. */
   bool any_candidate_block = false;
   agx_foreach_block(ctx, block) {
      unsigned count = 0;
      agx_foreach_instr_in_block(block, I) {
         if ((is_pairable_mov_imm16(I) ||
              (is_g18g && is_pairable_g18g_lowered_mov_imm(I))) &&
             ++count >= 2u) {
            any_candidate_block = true;
            break;
         }
      }
      if (any_candidate_block)
         break;
   }
   if (!any_candidate_block)
      return false;

   const unsigned orig_alloc = ctx->alloc;
   enum { STACK_BITS = 4096 };
   BITSET_DECLARE(stack_has_use, STACK_BITS);
   BITSET_DECLARE(stack_ineligible, STACK_BITS);
   const bool on_stack = orig_alloc <= STACK_BITS;
   BITSET_WORD *has_use, *ineligible;
   if (on_stack) {
      const size_t bytes = BITSET_BYTES(orig_alloc);
      memset(stack_has_use, 0, bytes);
      memset(stack_ineligible, 0, bytes);
      has_use = stack_has_use;
      ineligible = stack_ineligible;
   } else {
      has_use = BITSET_CALLOC(orig_alloc);
      ineligible = BITSET_CALLOC(orig_alloc);
      if (!has_use || !ineligible) {
         free(has_use);
         free(ineligible);
         return false;
      }
   }

   uint8_t *use_count = NULL;
   agx_instr **sole_user = NULL;
   agx_block **sole_user_block = NULL;
   if (is_g18g) {
      use_count = calloc(orig_alloc, sizeof(*use_count));
      sole_user = calloc(orig_alloc, sizeof(*sole_user));
      sole_user_block = calloc(orig_alloc, sizeof(*sole_user_block));
      if (!use_count || !sole_user || !sole_user_block) {
         free(use_count);
         free(sole_user);
         free(sole_user_block);
         if (!on_stack) {
            free(has_use);
            free(ineligible);
         }
         return false;
      }
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         const bool bad_user = mov_imm16_user_is_ineligible(I);
         agx_foreach_ssa_src(I, s) {
            if (I->src[s].memory)
               continue;
            const unsigned v = I->src[s].value;
            if (v < orig_alloc) {
               BITSET_SET(has_use, v);
               if (bad_user)
                  BITSET_SET(ineligible, v);
               if (is_g18g) {
                  if (use_count[v] == 0) {
                     use_count[v] = 1;
                     sole_user[v] = I;
                     sole_user_block[v] = block;
                  } else if (use_count[v] == 1) {
                     use_count[v] = 2;
                     sole_user[v] = NULL;
                     sole_user_block[v] = NULL;
                  }
               }
            }
         }
      }
   }

   any_candidate_block = false;
   agx_foreach_block(ctx, block) {
      unsigned count = 0;
      agx_foreach_instr_in_block(block, I) {
         if (is_pairable_mov_imm16(I)) {
            const unsigned v = I->dest[0].value;
            if (v < orig_alloc && BITSET_TEST(has_use, v) &&
                !BITSET_TEST(ineligible, v) && ++count >= 2u) {
               any_candidate_block = true;
               break;
            }
         } else if (is_g18g && is_pairable_g18g_lowered_mov_imm(I)) {
            const unsigned w = I->dest[0].value;
            if (w < orig_alloc && use_count[w] == 1 &&
                sole_user_block[w] == block &&
                g18g_lowered_split_matches(I, sole_user[w], orig_alloc, has_use,
                                           ineligible) &&
                ++count >= 2u) {
               any_candidate_block = true;
               break;
            }
         }
      }
      if (any_candidate_block)
         break;
   }
   if (!any_candidate_block) {
      free(use_count);
      free(sole_user);
      free(sole_user_block);
      if (!on_stack) {
         free(has_use);
         free(ineligible);
      }
      return false;
   }

   agx_compute_liveness(ctx);

   struct agx_demand_info dinfo;
   agx_demand_info_init(&dinfo, ctx, false);

   const unsigned split_extra =
      agx_trial_coalesces_killed_split(ctx) ? 2u : 4u;

   agx_instr **instr_arr = NULL;
   agx_instr **split_arr = NULL;
   int *split_idx = NULL;
   struct agx_instr_demand *demand = NULL;
   unsigned *real_pos = NULL;
   uint8_t *flags = NULL;
   unsigned arr_cap = 0;
   bool progress = false;

   enum {
      PAIR_FLAG_ELIGIBLE = 1u << 0,
      PAIR_FLAG_BARRIER = 1u << 1,
   };

   agx_foreach_block(ctx, block) {
      unsigned n = 0;
      unsigned eligible_count = 0;
      agx_foreach_instr_in_block(block, I) {
         n++;
         if (is_pairable_mov_imm16(I)) {
            const unsigned v = I->dest[0].value;
            if (v < orig_alloc && BITSET_TEST(has_use, v) &&
                !BITSET_TEST(ineligible, v))
               eligible_count++;
         } else if (is_g18g && is_pairable_g18g_lowered_mov_imm(I)) {
            const unsigned w = I->dest[0].value;
            if (w < orig_alloc && use_count[w] == 1 &&
                sole_user_block[w] == block &&
                g18g_lowered_split_matches(I, sole_user[w], orig_alloc, has_use,
                                           ineligible))
               eligible_count++;
         }
      }
      if (eligible_count < 2u)
         continue;

      if (n > arr_cap) {
         free(instr_arr);
         free(split_arr);
         free(split_idx);
         free(demand);
         free(real_pos);
         free(flags);
         instr_arr = malloc(n * sizeof(*instr_arr));
         split_arr = malloc(n * sizeof(*split_arr));
         split_idx = malloc(n * sizeof(*split_idx));
         demand = malloc(n * sizeof(*demand));
         real_pos = malloc(n * sizeof(*real_pos));
         flags = malloc(n * sizeof(*flags));
         if (!instr_arr || !split_arr || !split_idx || !demand || !real_pos ||
             !flags) {
            arr_cap = 0;
            break;
         }
         arr_cap = n;
      }

      dinfo.instrs = demand;
      agx_calc_block_register_demand(ctx, block, &dinfo);

      unsigned pos = 0;
      unsigned idx = 0;
      agx_foreach_instr_in_block(block, I) {
         instr_arr[idx] = I;
         split_arr[idx] = NULL;
         split_idx[idx] = -1;
         flags[idx] = breaks_mov_imm_pair_window(I) ? PAIR_FLAG_BARRIER : 0;

         if (I->op != AGX_OPCODE_PHI && I->op != AGX_OPCODE_SPLIT &&
             I->op != AGX_OPCODE_COLLECT)
            pos++;
         real_pos[idx] = pos;
         idx++;
      }

      for (unsigned i = 0; i < n; ++i) {
         if (flags[i] & PAIR_FLAG_BARRIER)
            continue;
         agx_instr *I = instr_arr[i];
         if (is_pairable_mov_imm16(I)) {
            const unsigned v = I->dest[0].value;
            if (v < orig_alloc && BITSET_TEST(has_use, v) &&
                !BITSET_TEST(ineligible, v))
               flags[i] |= PAIR_FLAG_ELIGIBLE;
         } else if (is_g18g && is_pairable_g18g_lowered_mov_imm(I)) {
            const unsigned w = I->dest[0].value;
            if (w < orig_alloc && use_count[w] == 1 &&
                sole_user_block[w] == block &&
                g18g_lowered_split_matches(I, sole_user[w], orig_alloc, has_use,
                                           ineligible)) {
               agx_instr *S = sole_user[w];
               int s_pos = -1;
               for (unsigned j = i + 1; j < n; ++j) {
                  if (instr_arr[j] == S) {
                     s_pos = (int)j;
                     break;
                  }
                  if (flags[j] & PAIR_FLAG_BARRIER)
                     break;
               }
               if (s_pos > (int)i) {
                  flags[i] |= PAIR_FLAG_ELIGIBLE;
                  split_arr[i] = S;
                  split_idx[i] = s_pos;
               }
            }
         }
      }

      /* Greedily pair disjoint nearby 16-bit mov_imm instructions whose
       * post-pairing peak demand stays within demand_cap. Because accepted
       * pairs are disjoint and leave demand unchanged after idx1 (or S1), the
       * precomputed demand remains exact for every subsequent pair. */
      int pending = -1;
      for (unsigned i = 0; i < n; ++i) {
         if (flags[i] & PAIR_FLAG_BARRIER) {
            pending = -1;
            continue;
         }
         if (!(flags[i] & PAIR_FLAG_ELIGIBLE))
            continue;

         if (pending < 0) {
            if (demand[i].before + split_extra <= demand_cap)
               pending = (int)i;
            continue;
         }

         const unsigned idx0 = (unsigned)pending;
         const unsigned idx1 = i;
         bool can_pair =
            (real_pos[idx1] - real_pos[idx0] <= AGX3_PAIR_MOV_IMM16_MAX_DIST) &&
            (split_idx[idx0] < 0 || split_idx[idx0] < (int)idx1) &&
            (demand[idx0].before + split_extra <= demand_cap);

         if (can_pair) {
            for (unsigned k = idx0 + 1; k < idx1; ++k) {
               if (demand[k].after + 1u > demand_cap) {
                  can_pair = false;
                  break;
               }
            }
         }

         if (can_pair) {
            agx_instr *I0 = instr_arr[idx0];
            agx_instr *I1 = instr_arr[idx1];
            agx_instr *S0 = split_arr[idx0];
            agx_instr *S1 = split_arr[idx1];
            const agx_index dst0 = S0 ? S0->dest[0] : I0->dest[0];
            const agx_index dst1 = S1 ? S1->dest[0] : I1->dest[0];
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I0));
            agx_index packed = agx_temp(ctx, AGX_SIZE_32);
            const uint32_t packed_imm =
               (uint32_t)(uint16_t)I0->imm |
               ((uint32_t)(uint16_t)I1->imm << 16);

            agx_mov_imm_to(&b, packed, packed_imm);
            agx_instr *split = agx_split(&b, 2, packed);
            split->dest[0] = dst0;
            split->dest[1] = dst1;

            if (S0)
               agx_remove_instruction(S0);
            agx_remove_instruction(I0);
            if (S1)
               agx_remove_instruction(S1);
            agx_remove_instruction(I1);
            pending = -1;
            progress = true;
         } else {
            pending =
               (demand[i].before + split_extra <= demand_cap) ? (int)i : -1;
         }
      }
   }

   free(instr_arr);
   free(split_arr);
   free(split_idx);
   free(demand);
   free(real_pos);
   free(flags);
   free(use_count);
   free(sole_user);
   free(sole_user_block);
   agx_demand_info_fini(&dinfo);
   if (!on_stack) {
      free(has_use);
      free(ineligible);
   }
   return progress;
}
