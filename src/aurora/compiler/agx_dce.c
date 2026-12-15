/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"

static bool
agx_device_load_can_narrow(const agx_instr *I, unsigned alloc)
{
   if (I->op != AGX_OPCODE_DEVICE_LOAD || I->coherent || I->memory_is_packed ||
       I->agx3_tex_coord_stage || I->agx3_tex_coord_start)
      return false;

   if (I->format != AGX_FORMAT_I8 && I->format != AGX_FORMAT_I16 &&
       I->format != AGX_FORMAT_F16 && I->format != AGX_FORMAT_I32)
      return false;

   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].value >= alloc)
      return false;

   if (I->dest[0].size != AGX_SIZE_16 && I->dest[0].size != AGX_SIZE_32)
      return false;

   if (I->mask < 3 || I->mask > 15)
      return false;

   unsigned n_ch = util_bitcount(I->mask);
   if (I->mask != BITFIELD_MASK(n_ch) || agx_channels(I->dest[0]) != n_ch)
      return false;

   return true;
}

/*
 * When partial DCE has nulled dead trailing destinations of SPLIT instructions
 * fed by a non-coherent contiguous-mask device_load (e.g. xyzw -> xyz), narrow
 * the device_load mask and destination channel count (and shrink the SPLITs)
 * so RA does not allocate register space for dead trailing channels and the
 * hardware does not fetch unused trailing components.
 */
static void
agx_narrow_dead_device_loads(agx_context *ctx)
{
   if (ctx->alloc == 0)
      return;

   agx_instr **loads = NULL;
   uint8_t *max_live = NULL;
   bool *ineligible = NULL;
   unsigned n_cands = 0;

   agx_foreach_instr_global(ctx, I) {
      if (!agx_device_load_can_narrow(I, ctx->alloc))
         continue;

      if (!loads) {
         loads = calloc(ctx->alloc, sizeof(*loads));
         max_live = calloc(ctx->alloc, sizeof(*max_live));
         ineligible = calloc(ctx->alloc, sizeof(*ineligible));
         if (!loads || !max_live || !ineligible) {
            free(loads);
            free(max_live);
            free(ineligible);
            return;
         }
      }

      loads[I->dest[0].value] = I;
      n_cands++;
   }

   if (n_cands == 0)
      return;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s) {
         unsigned v = I->src[s].value;
         if (v >= ctx->alloc || !loads[v] || ineligible[v])
            continue;

         agx_instr *ld = loads[v];
         unsigned n_ch = agx_channels(ld->dest[0]);

         if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs != 1 || s != 0 ||
             I->nr_dests != n_ch || I->src[0].size != ld->dest[0].size ||
             agx_channels(I->src[0]) != n_ch) {
            ineligible[v] = true;
            continue;
         }

         unsigned hi = 0;
         bool ok = true;
         agx_foreach_dest(I, d) {
            if (I->dest[d].type == AGX_INDEX_NULL)
               continue;
            if (I->dest[d].type != AGX_INDEX_NORMAL ||
                I->dest[d].size != ld->dest[0].size ||
                agx_channels(I->dest[d]) != 1) {
               ok = false;
               break;
            }
            hi = d + 1;
         }

         if (!ok) {
            ineligible[v] = true;
            continue;
         }

         if (hi > max_live[v])
            max_live[v] = hi;
      }
   }

   bool any_narrowed = false;
   for (unsigned v = 0; v < ctx->alloc; ++v) {
      agx_instr *ld = loads[v];
      if (!ld || ineligible[v])
         continue;

      unsigned n_ch = agx_channels(ld->dest[0]);
      unsigned new_n = max_live[v];
      if (new_n >= 1 && new_n < n_ch) {
         ld->mask = BITFIELD_MASK(new_n);
         ld->dest[0].channels_m1 = new_n - 1;
         any_narrowed = true;
      } else {
         ineligible[v] = true;
      }
   }

   if (any_narrowed) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs != 1 ||
             I->src[0].type != AGX_INDEX_NORMAL)
            continue;

         unsigned v = I->src[0].value;
         if (v >= ctx->alloc || !loads[v] || ineligible[v])
            continue;

         unsigned new_n = max_live[v];
         I->nr_dests = new_n;
         I->src[0].channels_m1 = new_n - 1;
      }
   }

   free(loads);
   free(max_live);
   free(ineligible);
}

/**
 * SSA-based scalar dead code elimination.
 * This pass assumes that no loop header phis are dead.
 */
void
agx_dce(agx_context *ctx, bool partial)
{
   BITSET_WORD *seen = BITSET_CALLOC(ctx->alloc);

   agx_foreach_block(ctx, block) {
      if (block->loop_header) {
         agx_foreach_phi_in_block(block, I) {
            agx_foreach_ssa_src(I, s) {
               BITSET_SET(seen, I->src[s].value);
            }
         }
      }
   }

   agx_foreach_block_rev(ctx, block) {
      agx_foreach_instr_in_block_safe_rev(block, I) {
         if (block->loop_header && I->op == AGX_OPCODE_PHI)
            break;

         /* RT-completion loads wait for a traversal producer even when their
          * byte result is unread. Ordinary dead SCS metadata loads remain
          * removable. Keep a real destination, as the native load writes it. */
         const bool rt_completion =
            (I->op == AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3 ||
             I->op == AGX_OPCODE_SCS_LOAD_REGISTER_BASE_AGX3) &&
            I->scs_rt_completion;
         bool needed = false;

         agx_foreach_ssa_dest(I, d) {
            /* Eliminate destinations that are never read, as RA needs to
             * handle them specially. Visible only for instructions that write
             * multiple destinations (splits) or that write a destination but
             * cannot be DCE'd (atomics).
             */
            if (BITSET_TEST(seen, I->dest[d].value)) {
               needed = true;
            } else if (partial && I->op != AGX_OPCODE_ENTER_QUERY_M5 &&
                       !rt_completion) {
               /* The M5 query entry always writes its result register, so
                * it must keep a real destination even when it is unread.
                */
               I->dest[d] = agx_null();
            }
         }

         if (!needed && agx_opcodes_info[I->op].can_eliminate &&
             !I->agx3_tex_coord_stage && !rt_completion) {
            agx_remove_instruction(I);
         } else {
            agx_foreach_ssa_src(I, s) {
               BITSET_SET(seen, I->src[s].value);
            }
         }
      }
   }

   free(seen);

   if (partial)
      agx_narrow_dead_device_loads(ctx);
}
