/*
 * Copyright 2024 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * AGX shuffle instructions read indices to shuffle with from the entire quad
 * and accumulate them. That means that an inactive thread anywhere in the quad
 * can make the whole shuffle undefined! To workaround, we reserve a scratch
 * register which we keep zero throughout the program... except for when
 * actually shuffling, when we copy the shuffle index into it for the
 * operation. This ensures that inactive threads read 0 for their index and
 * hence do not contribute to the accumulated index. AGX2 uses r0h, while
 * AGX3's full-width register-lane form uses the separately reserved r1.
 *
 * Zero it again right after the last shuffle of the block rather than at the
 * end of the block. Nothing else reads the scratch register, so this is the
 * same for every later shuffle, but it keeps the zeroing out of a vertex
 * shader's terminal output bundle: the outputs are moved to the end of the
 * last block ahead of STOP, and AGX3 encodes them only when nothing but STOP
 * follows them.
 */
static bool
agx_shuffle_instr_changes_exec(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_BEGIN_CF:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_STOP:
   case AGX_OPCODE_TRAP:
      return true;
   default:
      return false;
   }
}

static bool
agx_shuffle_instr_invalidates_cache(const agx_instr *I)
{
   if (agx_shuffle_instr_changes_exec(I))
      return true;

   switch (I->op) {
   case AGX_OPCODE_SWAP:
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_SAMPLE_MASK_AGX3:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
   case AGX_OPCODE_RT_BARRIER_GEN1:
   case AGX_OPCODE_INTERSECT_RAY_GEN1:
   case AGX_OPCODE_CONTINUE_RAY_GEN1:
   case AGX_OPCODE_INTERSECT_RAY_M5:
   case AGX_OPCODE_CONTINUE_RAY_M5:
      return true;
   default:
      return false;
   }
}

static bool
agx_shuffle_same_lane_reg(agx_index a, agx_index b)
{
   return a.type == AGX_INDEX_REGISTER && b.type == AGX_INDEX_REGISTER &&
          a.value == b.value && a.size == b.size &&
          a.channels_m1 == b.channels_m1 && a.memory == b.memory &&
          a.abs == b.abs && a.neg == b.neg;
}

void
agx_lower_divergent_shuffle(agx_context *ctx)
{
   agx_builder b = agx_init_builder(ctx, agx_before_function(ctx));
   /* Keep AGX3 off r0: its low half is the control-flow nesting counter. */
   const bool agx3 = ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2;
   agx_index scratch =
      agx_register(agx3 ? 2 : 1, agx3 ? AGX_SIZE_32 : AGX_SIZE_16);
   const unsigned scratch_lo = scratch.value;
   const unsigned scratch_hi = scratch_lo + agx_index_size_16(scratch);

   assert(ctx->any_quad_divergent_shuffle);

   bool any_cf_divergent = false;
   agx_foreach_block(ctx, block)
      any_cf_divergent |= block->cf_divergent;

   agx_mov_imm_to(&b, scratch, 0);

   agx_foreach_block(ctx, block) {
      /* Blocks outside divergent control flow execute with all quad lanes
       * active holding the same uniform lane index, so no scratch zeroing is
       * needed. Keep lowering when no block carries cf_divergent metadata
       * (e.g. direct unit tests of this pass). */
      if (any_cf_divergent && !block->cf_divergent)
         continue;

      agx_instr *last_shuffle = NULL;
      agx_index loaded = agx_null();

      agx_foreach_instr_in_block_safe(block, I) {
         if (agx_is_shuffle(I) && I->src[1].type == AGX_INDEX_REGISTER) {
            assert(I->dest[0].value != scratch.value);
            assert(I->src[0].value != scratch.value);
            assert(I->src[1].value != scratch.value);

            /* Use scratch register for our input, then zero it after the last
             * shuffle in the block so all inactive threads read zero. Reuse
             * the already-loaded scratch value across same-block shuffles
             * sharing an unmodified lane register.
             */
            const agx_index lane = I->src[1];
            if (!agx_shuffle_same_lane_reg(loaded, lane)) {
               b.cursor = agx_before_instr(I);
               agx_mov_to(&b, scratch, lane);
               loaded = lane;
            }
            last_shuffle = I;

            I->src[1] = scratch;
         }

         if (last_shuffle && agx_shuffle_instr_changes_exec(I)) {
            b.cursor = agx_after_instr(last_shuffle);
            agx_mov_imm_to(&b, scratch, 0);
            last_shuffle = NULL;
            loaded = agx_null();
         } else if (loaded.type == AGX_INDEX_REGISTER) {
            if (agx_shuffle_instr_invalidates_cache(I)) {
               loaded = agx_null();
            } else {
               const unsigned loaded_lo = loaded.value;
               const unsigned loaded_hi =
                  loaded_lo + agx_index_size_16(loaded);
               agx_foreach_dest(I, d) {
                  if (I->dest[d].type != AGX_INDEX_REGISTER)
                     continue;
                  const unsigned d_lo = I->dest[d].value;
                  const unsigned d_hi = d_lo + agx_index_size_16(I->dest[d]);
                  if ((d_lo < loaded_hi && d_hi > loaded_lo) ||
                      (d_lo < scratch_hi && d_hi > scratch_lo)) {
                     loaded = agx_null();
                     break;
                  }
               }
            }
         }
      }

      if (last_shuffle) {
         b.cursor = agx_after_instr(last_shuffle);
         agx_mov_imm_to(&b, scratch, 0);
      }
   }
}
