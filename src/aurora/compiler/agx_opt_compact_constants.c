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
    * a half in an f32 add must stay 32-bit. */
   const bool agx3 = ctx->key && agx_encoding_is_agx3(ctx->key->dev.encoding);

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
                  (I->op == AGX_OPCODE_SRSQRT && I->nr_srcs == 1 &&
                   (I->src[0].abs || I->src[0].neg)));

      agx_foreach_ssa_src(I, s) {
         const bool half_pair =
            agx3 && I->op == AGX_OPCODE_FADD && I->nr_srcs == 2 &&
            I->dest[0].size == AGX_SIZE_32 && s < 2 &&
            I->src[1 - s].type == AGX_INDEX_NORMAL &&
            I->src[1 - s].size == AGX_SIZE_16;

         if (agx_is_float_src(I, s) && !half_pair) {
            BITSET_SET(src_float, I->src[s].value);
            if (wide_float_op)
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

/*
 * On AGX3B and AGX3C, materializing a non-trivial 16-bit immediate (> 0xff)
 * uses the same 8-byte `ldimm` encoding as a 32-bit immediate. Pack nearby
 * intra-block pairs of 16-bit `mov_imm` instructions into a single 32-bit
 * `mov_imm(c0 | (c1 << 16))` followed by a killed `split`, which register
 * allocation coalesces into an aligned `(rXl, rXh)` pair with zero copies.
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
   if (ctx->key->dev.emit_agx3d ||
       (enc != AGX_ISA_ENCODING_AGX3B && enc != AGX_ISA_ENCODING_AGX3C))
      return false;

   /* Fast early exit when no block has at least two candidate 16-bit loads. */
   bool any_candidate_block = false;
   agx_foreach_block(ctx, block) {
      unsigned count = 0;
      agx_foreach_instr_in_block(block, I) {
         if (is_pairable_mov_imm16(I) && ++count >= 2u) {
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

   agx_foreach_instr_global(ctx, I) {
      const bool bad_user = mov_imm16_user_is_ineligible(I);
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].memory)
            continue;
         const unsigned v = I->src[s].value;
         if (v < orig_alloc) {
            BITSET_SET(has_use, v);
            if (bad_user)
               BITSET_SET(ineligible, v);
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
         }
      }
      if (any_candidate_block)
         break;
   }
   if (!any_candidate_block) {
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
   const unsigned reserved = agx_reserved_registers(ctx);

   agx_instr **instr_arr = NULL;
   unsigned *demand_before = NULL;
   unsigned *demand_after = NULL;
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
         }
      }
      if (eligible_count < 2u)
         continue;

      if (n > arr_cap) {
         free(instr_arr);
         free(demand_before);
         free(demand_after);
         free(real_pos);
         free(flags);
         instr_arr = malloc(n * sizeof(*instr_arr));
         demand_before = malloc(n * sizeof(*demand_before));
         demand_after = malloc(n * sizeof(*demand_after));
         real_pos = malloc(n * sizeof(*real_pos));
         flags = malloc(n * sizeof(*flags));
         if (!instr_arr || !demand_before || !demand_after || !real_pos ||
             !flags) {
            arr_cap = 0;
            break;
         }
         arr_cap = n;
      }

      /* Compute exact per-instruction register demand matching
       * agx_calc_block_register_demand(). */
      unsigned demand = reserved;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
         if (i < orig_alloc && dinfo.classes[i] == RA_GPR)
            demand += dinfo.widths[i];
      }

      unsigned late_kill_count = 0;
      unsigned pos = 0;
      unsigned idx = 0;
      agx_foreach_instr_in_block(block, I) {
         instr_arr[idx] = I;
         uint8_t fl = 0;
         if (breaks_mov_imm_pair_window(I))
            fl |= PAIR_FLAG_BARRIER;
         else if (is_pairable_mov_imm16(I)) {
            const unsigned v = I->dest[0].value;
            if (v < orig_alloc && BITSET_TEST(has_use, v) &&
                !BITSET_TEST(ineligible, v))
               fl |= PAIR_FLAG_ELIGIBLE;
         }
         flags[idx] = fl;

         if (I->op != AGX_OPCODE_PHI && I->op != AGX_OPCODE_SPLIT &&
             I->op != AGX_OPCODE_COLLECT)
            pos++;
         real_pos[idx] = pos;

         if (I->op == AGX_OPCODE_PHI) {
            demand_before[idx] = demand;
            demand_after[idx] = demand;
            idx++;
            continue;
         }

         demand -= late_kill_count;
         late_kill_count = 0;
         demand_before[idx] = demand;

         const bool split = agx_trial_coalesces_split(ctx, I);
         agx_foreach_src(I, s) {
            if (!I->src[s].kill)
               continue;
            assert(I->src[s].type == AGX_INDEX_NORMAL);
            if (ra_class_for_index(I->src[s]) != RA_GPR)
               continue;

            bool skip = false;
            for (unsigned backwards = 0; backwards < s; ++backwards) {
               if (agx_is_equiv(I->src[backwards], I->src[s])) {
                  skip = true;
                  break;
               }
            }

            if (!skip) {
               const unsigned w = dinfo.widths[I->src[s].value];
               if (split)
                  demand -= w;
               else
                  late_kill_count += w;
            }
         }

         agx_foreach_ssa_dest(I, d) {
            if (ra_class_for_index(I->dest[d]) != RA_GPR)
               continue;

            const unsigned v = I->dest[d].value;
            const unsigned real_width = dinfo.widths[v];
            const unsigned pot_width = util_next_power_of_two(real_width);
            demand += pot_width;
            late_kill_count += (pot_width - real_width);

            if (I->op == AGX_OPCODE_ENTER_QUERY_M5 && v < orig_alloc &&
                !BITSET_TEST(has_use, v))
               late_kill_count += real_width;
         }

         demand_after[idx] = demand;
         idx++;
      }

      /* Greedily pair disjoint nearby 16-bit mov_imm instructions whose
       * post-pairing peak demand stays within demand_cap. Because accepted
       * pairs are disjoint and leave demand unchanged after idx1, the
       * precomputed demand arrays remain exact for every subsequent pair. */
      int pending = -1;
      for (unsigned i = 0; i < n; ++i) {
         if (flags[i] & PAIR_FLAG_BARRIER) {
            pending = -1;
            continue;
         }
         if (!(flags[i] & PAIR_FLAG_ELIGIBLE))
            continue;

         if (pending < 0) {
            if (demand_before[i] + split_extra <= demand_cap)
               pending = (int)i;
            continue;
         }

         const unsigned idx0 = (unsigned)pending;
         const unsigned idx1 = i;
         bool can_pair =
            (real_pos[idx1] - real_pos[idx0] <= AGX3_PAIR_MOV_IMM16_MAX_DIST) &&
            (demand_before[idx0] + split_extra <= demand_cap);

         if (can_pair) {
            for (unsigned k = idx0 + 1; k < idx1; ++k) {
               if (demand_after[k] + 1u > demand_cap) {
                  can_pair = false;
                  break;
               }
            }
         }

         if (can_pair) {
            agx_instr *I0 = instr_arr[idx0];
            agx_instr *I1 = instr_arr[idx1];
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I0));
            agx_index packed = agx_temp(ctx, AGX_SIZE_32);
            const uint32_t packed_imm =
               (uint32_t)(uint16_t)I0->imm |
               ((uint32_t)(uint16_t)I1->imm << 16);

            agx_mov_imm_to(&b, packed, packed_imm);
            agx_instr *split = agx_split(&b, 2, packed);
            split->dest[0] = I0->dest[0];
            split->dest[1] = I1->dest[0];

            agx_remove_instruction(I0);
            agx_remove_instruction(I1);
            pending = -1;
            progress = true;
         } else {
            pending = (demand_before[i] + split_extra <= demand_cap) ? (int)i
                                                                     : -1;
         }
      }
   }

   free(instr_arr);
   free(demand_before);
   free(demand_after);
   free(real_pos);
   free(flags);
   agx_demand_info_fini(&dinfo);
   if (!on_stack) {
      free(has_use);
      free(ineligible);
   }
   return progress;
}
