/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"
#include "util/u_dynarray.h"

/*
 * AGX control flow instructions predicate out threads. No forward branches are
 * inserted during instruction selection, only backwards branches at the end of
 * loops exist before this pass. This means, prior to this pass, we would always
 * execute both sides of an if.
 *
 * To improve performance, this pass inserts conservative forward branches after
 * if_*cmp, else_*cmp, and break_if_*cmp instructions, jumping the
 * subgroup to their logical destination if all threads in the subgroup are
 * inactive. This has the effect of skipping over the unexecuted half of an if.
 * That means this pass is critical for control flow performance.
 */

/* Estimated cost of inserting a jmp_exec_none. This value is tuned to Dolphin
 * ubershaders. It needs to be retuned in lockstep with changes to the cost
 * estimation heuristic.
 *
 * On AGX3B a group with every lane off still spends a cycle per instruction, so
 * short guarded paths pay for the jump: 5 is 4-6% faster than 19 there, and
 * 10, 5 and 2 are alike. AGX3C fragment shaders share the lower threshold.
 * Other AGX3C stages keep COST_JMP for divergent conditions, so short
 * bounds-checked compute kernels do not emit spurious forward skips, and take
 * the lower threshold for a subgroup-uniform condition: every lane leaves the
 * arm together, so the jump is taken exactly when the arm would otherwise run
 * with no lane active.
 */
#define COST_JMP (19)
#define COST_JMP_AGX3 (5)

static uint32_t
cost_instr(const agx_context *ctx, agx_instr *I)
{
   /* TODO: Better heuristic */
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
      return 10;
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_IMAGE_WRITE:
   case AGX_OPCODE_INTERSECT_RAY_GEN1:
   case AGX_OPCODE_CONTINUE_RAY_GEN1:
   case AGX_OPCODE_INTERSECT_RAY_M5:
   case AGX_OPCODE_CONTINUE_RAY_M5:
   case AGX_OPCODE_ENTER_QUERY_M5:
      return 50;
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_SINC_AGX3:
      /* AGX3 SFU transcendentals are much slower than regular FP32 ALU.
       * Against COST_JMP (19) * inverse_probability (2) = 38, device load
       * cost 10, and ALU cost 1, weighting SFU ops at 16 lets a guarded body
       * with an SFU op plus a load and ~12+ ALU clear 38 and emit
       * jmp_exec_none, while short bounds checks (e.g. 2 loads + 5 ALU = 25)
       * and standalone SFU ops stay jump-free. */
      return agx_isa_is_agx3(ctx->key->dev.encoding) ? 16 : 1;
   default:
      return 1;
   }
}

static bool
agx3_barrier_scope_is_rendezvous(uint64_t scope)
{
   switch (scope) {
   case AGX3_BARRIER_SCOPE_EXECUTION:
   case AGX3_BARRIER_SCOPE_THREADGROUP:
   case AGX3_BARRIER_SCOPE_DEVICE:
   case AGX3_BARRIER_SCOPE_TEXTURE:
   case AGX3_BARRIER_SCOPE_IMAGEBLOCK:
      return true;
   default:
      return false;
   }
}

static bool
must_skip_empty_exec(const agx_context *ctx, const agx_instr *I)
{
   /* A workgroup execution rendezvous barrier must never be reached with
    * EXEC == 0 (for example after a uniform break or skipped branch): inactive
    * subgroups still count against hardware barrier arrivals and deadlock. */
   if (I->op == AGX_OPCODE_THREADGROUP_BARRIER)
      return true;

   if (!agx_isa_is_agx3(ctx->key->dev.encoding))
      return false;

   if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3 &&
       agx3_barrier_scope_is_rendezvous(I->imm))
      return true;

   /* Device atomics (such as spinlock unlocks) must skip empty-exec arms so
    * spinning subgroups do not fall through into locked critical sections. */
   if (I->op == AGX_OPCODE_ATOMIC)
      return true;

   /* imgwblk can write a tile even with no active lane, using coordinates
    * that the inactive subgroup did not compute. */
   if (I->op == AGX_OPCODE_BLOCK_IMAGE_STORE)
      return true;

   /* The empty depth/stencil test arm would still run pixel wait, update
    * and release, stopping the 3D stage. */
   return I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 && (I->imm & 2);
}

static const agx_instr *
target_stop_instr(const agx_block *target, bool loop_exit)
{
   if (loop_exit) {
      bool after_backedge = false;
      agx_foreach_instr_in_block(target, I) {
         if (after_backedge && I->op == AGX_OPCODE_POP_EXEC)
            return I;
         after_backedge = I->op == AGX_OPCODE_JMP_EXEC_ANY;
      }
   }

   return agx_last_instr((agx_block *)target);
}

/*
 * Estimate the cost between the instruction and the branch target. This is an
 * input for our heuristic. The branch target is guaranteed to be a forward
 * branch.
 */
static uint32_t
cost_between(agx_context *ctx, agx_block *from, agx_instr *from_I,
             agx_block *target, bool skip_to_end_of_target, bool loop_exit,
             bool *must_skip)
{
   uint32_t cost = 0;
   const agx_instr *stop =
      skip_to_end_of_target ? target_stop_instr(target, loop_exit) : NULL;

   /* Consider the cost in the rest of this block */
   if (from_I != agx_last_instr(from)) {
      agx_foreach_instr_in_block_from(from, J, from_I) {
         /* If we reach the end, we're done */
         if (from == target && skip_to_end_of_target && J == stop)
            break;

         *must_skip |= must_skip_empty_exec(ctx, J);
         cost += cost_instr(ctx, J);
      }
   }

   if (from == target)
      return cost;

   /* Consider the cost in the subsequent blocks */
   agx_foreach_block_from(ctx, from, block) {
      if (block == from)
         continue;

      if (block == target && !skip_to_end_of_target)
         break;

      agx_foreach_instr_in_block(block, I) {
         if (block == target && I == stop)
            break;

         *must_skip |= must_skip_empty_exec(ctx, I);
         cost += cost_instr(ctx, I);
      }

      if (block == target) {
         assert(skip_to_end_of_target);
         break;
      }
   }

   return cost;
}

static bool
block_is_at_or_after(agx_context *ctx, agx_block *from, agx_block *target)
{
   agx_foreach_block_from(ctx, from, block) {
      if (block == target)
         return true;
   }
   return false;
}

static void
try_insert_jmp_at(agx_context *ctx, agx_block *from, agx_instr *from_I,
                  agx_cursor cursor, agx_block *target,
                  bool skip_to_end_of_target, bool loop_exit,
                  bool uniform_cond, unsigned inverse_probability)
{
   /* If the control flow instruction was only inserted for its side effects,
    * there is nowhere to jump. Bail.
    */
   if (!target)
      return;

   if (from == target && !skip_to_end_of_target)
      return;

   if (!block_is_at_or_after(ctx, from, target))
      return;

   /* If we do not insert a jump, we execute the predicated instructions
    * unconditionally, with an expected cost C.
    *
    * If we do insert a jump, then we pay the cost J of the jump, AND if we do
    * not take the jump, also the cost of the instructions C. The expected cost
    * if we insert a jump is therefore J + P(not all threads inactive) C.
    *
    * Therefore, we should insert a jump if:
    *
    *    J + P(not all threads inactive) C < C
    *
    * To model the implicit (i-cache, etc) costs of inserting a jump
    * instruction, we tie break conservatively, comparing with < instead of <=.
    *
    * Rearranging terms, we should NOT insert a jump if:
    *
    *    C < J / P(all threads inactive).
    */
   /* Some operations must be skipped with empty EXEC even when
    * the block is too short to justify a jump on instruction cost alone. */
   bool must_skip = false;
   uint32_t cost_instructions =
      cost_between(ctx, from, from_I, target, skip_to_end_of_target, loop_exit,
                   &must_skip);

   const bool low_cost_jmp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
      ((ctx->stage == MESA_SHADER_FRAGMENT || uniform_cond) &&
       ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C);
   const uint32_t cost_jmp = low_cost_jmp ? COST_JMP_AGX3 : COST_JMP;
   if (!must_skip && cost_instructions < cost_jmp * inverse_probability)
      return;

   agx_builder b = agx_init_builder(ctx, cursor);
   if (skip_to_end_of_target) {
      agx_instr *jmp = agx_jmp_exec_none_after(&b, target);
      jmp->loop_exit = loop_exit;
   } else {
      agx_jmp_exec_none(&b, target);
   }
}

enum cf_scope_kind {
   CF_SCOPE_GUARD,
   CF_SCOPE_IF,
   CF_SCOPE_LOOP,
};

struct cf_scope {
   enum cf_scope_kind kind;
   agx_block *target;
   bool in_else;
   bool has_break;
   bool uniform_cond;
};

struct loop_span {
   agx_block *header;
   agx_block *footer;
   unsigned header_ord;
   unsigned footer_ord;
   bool pushed;
};

static bool
is_unconditional_push_exec(const agx_instr *I)
{
   return I->op == AGX_OPCODE_IF_FCMP && I->target == NULL &&
          I->fcond == AGX_FCOND_EQ && !I->invert_cond && I->nr_srcs == 2 &&
          agx_is_equiv(I->src[0], agx_zero()) &&
          agx_is_equiv(I->src[1], agx_zero());
}

static void
mark_enclosing_ifs_broken(struct cf_scope *scopes, unsigned depth,
                          unsigned break_nest)
{
   unsigned rem = break_nest > 1 ? break_nest - 1 : 0;
   for (unsigned s = depth; s > 0 && rem > 0; --s) {
      if (scopes[s - 1].kind == CF_SCOPE_LOOP)
         break;
      if (scopes[s - 1].kind == CF_SCOPE_IF) {
         scopes[s - 1].has_break = true;
         rem--;
      }
   }
}

static bool
block_is_loop_header_span(const struct util_dynarray *loops,
                          const agx_block *blk)
{
   if (blk->loop_header)
      return true;
   util_dynarray_foreach(loops, struct loop_span, span) {
      if (span->header == blk)
         return true;
   }
   return false;
}

static bool
shader_has_cf_branch_ops(agx_context *ctx)
{
   agx_foreach_instr_global(ctx, I) {
      switch (I->op) {
      case AGX_OPCODE_IF_ICMP:
      case AGX_OPCODE_IF_FCMP:
      case AGX_OPCODE_ELSE_ICMP:
      case AGX_OPCODE_ELSE_FCMP:
      case AGX_OPCODE_BREAK_IF_ICMP:
      case AGX_OPCODE_BREAK_IF_FCMP:
      case AGX_OPCODE_BREAK:
      case AGX_OPCODE_POP_EXEC:
      case AGX_OPCODE_JMP_EXEC_ANY:
         return true;
      default:
         break;
      }
   }
   return false;
}

void
agx_opt_jmp_none(agx_context *ctx)
{
   if (list_is_empty(&ctx->blocks) || !shader_has_cf_branch_ops(ctx))
      return;

   void *mem_ctx = ralloc_context(NULL);
   struct util_dynarray loops, scopes;
   util_dynarray_init(&loops, mem_ctx);
   util_dynarray_init(&scopes, mem_ctx);

   /* Map each loop's header -> footer by scanning JMP_EXEC_ANY + POP_EXEC
    * footers in linear block order. */
   unsigned num_blocks = 0;
   agx_foreach_block(ctx, blk)
      num_blocks++;

   agx_block **ord_blocks = rzalloc_array(mem_ctx, agx_block *,
                                          MAX2(num_blocks, 1u));
   unsigned ord = 0;
   agx_foreach_block(ctx, blk)
      ord_blocks[ord++] = blk;

   for (unsigned i = 0; i < num_blocks; ++i) {
      agx_block *blk = ord_blocks[i];
      agx_foreach_instr_in_block(blk, I) {
         if (I->op != AGX_OPCODE_JMP_EXEC_ANY || !I->target)
            continue;
         if (I->link.next == &blk->instructions)
            continue;
         agx_instr *next = list_entry(I->link.next, agx_instr, link);
         if (next->op != AGX_OPCODE_POP_EXEC)
            continue;

         unsigned header_ord = num_blocks;
         for (unsigned j = 0; j <= i; ++j) {
            if (ord_blocks[j] == I->target) {
               header_ord = j;
               break;
            }
         }
         if (header_ord <= i) {
            struct loop_span span = {
               .header = I->target,
               .footer = blk,
               .header_ord = header_ord,
               .footer_ord = i,
               .pushed = false,
            };
            util_dynarray_append(&loops, span);
         }
      }
   }

   /* Walk structured control flow in linear order, maintaining the active
    * if/loop nesting stack so deep breaks (nest > 1) and post-pop_exec exits
    * can skip inactive tails (including workgroup rendezvous barriers) while
    * preserving every enclosing pop_exec / else transition. */
   agx_foreach_block(ctx, blk) {
      /* Push any loop starting at this block that had no explicit push_exec
       * (e.g. AGX2 top-level loops), outermost first. */
      for (;;) {
         struct loop_span *outer = NULL;
         util_dynarray_foreach(&loops, struct loop_span, span) {
            if (!span->pushed && span->header == blk &&
                (!outer || span->footer_ord > outer->footer_ord))
               outer = span;
         }
         if (!outer)
            break;
         outer->pushed = true;
         struct cf_scope sc = {
            .kind = CF_SCOPE_LOOP,
            .target = outer->footer,
         };
         util_dynarray_append(&scopes, sc);
      }

      bool after_loop_backedge = false;
      agx_foreach_instr_in_block_safe(blk, I) {
         unsigned depth = util_dynarray_num_elements(&scopes, struct cf_scope);
         struct cf_scope *arr = scopes.data;

         if (I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP) {
            if (depth > 0 && arr[depth - 1].kind == CF_SCOPE_IF &&
                !arr[depth - 1].in_else) {
               arr[depth - 1].in_else = true;
               arr[depth - 1].target = I->target;
            }
            /* The target of the else is the last block of the else, so we skip
             * to the end of the block (to start execution with the pop_exec).
             */
            try_insert_jmp_at(ctx, blk, I, agx_after_instr(I), I->target, true,
                              false, I->uniform_cond, 2);
         } else if (I->op == AGX_OPCODE_BREAK_IF_ICMP ||
                    I->op == AGX_OPCODE_BREAK_IF_FCMP) {
            mark_enclosing_ifs_broken(arr, depth, I->nest);

            if (I->nest == 1) {
               /* The target of the break is the block immediately after the
                * end of the loop, so jump to the loop footer's exit pop. */
               agx_block *target =
                  I->target ? agx_prev_block(I->target) : NULL;
               try_insert_jmp_at(ctx, blk, I, agx_after_instr(I), target, true,
                                 true, I->uniform_cond, 10);
            } else if (I->nest > 1 && depth > 0 &&
                       arr[depth - 1].kind == CF_SCOPE_IF &&
                       arr[depth - 1].target) {
               /* A deep break (nest > 1) sits inside one or more enclosing ifs.
                * Jumping directly to the loop footer would skip enclosing
                * pop_exec / else transitions, corrupting the nesting counter
                * for both broken lanes and lanes masked by a divergent outer
                * if. Instead, jump to the end of the innermost enclosing if
                * arm (else_block for then-arms, end_else's pop_exec for
                * else-arms); if EXEC remains empty after that pop_exec, the
                * POP_EXEC handler below cascades out one scope at a time. */
               const struct cf_scope *enc = &arr[depth - 1];
               try_insert_jmp_at(ctx, blk, I, agx_after_instr(I), enc->target,
                                 enc->in_else, false,
                                 I->uniform_cond && enc->uniform_cond, 10);
            }
         } else if (I->op == AGX_OPCODE_BREAK) {
            mark_enclosing_ifs_broken(arr, depth, I->nest);
         } else if (I->op == AGX_OPCODE_IF_ICMP ||
                    I->op == AGX_OPCODE_IF_FCMP) {
            if (I->target) {
               try_insert_jmp_at(ctx, blk, I, agx_after_instr(I), I->target,
                                 false, false, I->uniform_cond, 2);
               struct cf_scope sc = {
                  .kind = CF_SCOPE_IF,
                  .target = I->target,
                  .uniform_cond = I->uniform_cond,
               };
               util_dynarray_append(&scopes, sc);
            } else if (is_unconditional_push_exec(I) && I->nest == 1) {
               agx_block *next_blk =
                  blk->link.next != &ctx->blocks ? agx_next_block(blk) : NULL;
               struct loop_span *outer = NULL;
               if (next_blk) {
                  util_dynarray_foreach(&loops, struct loop_span, span) {
                     if (!span->pushed && span->header == next_blk &&
                         (!outer || span->footer_ord > outer->footer_ord))
                        outer = span;
                  }
               }
               if (outer) {
                  outer->pushed = true;
                  struct cf_scope sc = {
                     .kind = CF_SCOPE_LOOP,
                     .target = outer->footer,
                  };
                  util_dynarray_append(&scopes, sc);
               } else {
                  struct cf_scope sc = {.kind = CF_SCOPE_GUARD};
                  util_dynarray_append(&scopes, sc);
               }
            } else {
               struct cf_scope sc = {.kind = CF_SCOPE_GUARD};
               util_dynarray_append(&scopes, sc);
            }
         } else if (I->op == AGX_OPCODE_POP_EXEC) {
            bool exited_break_if = false;
            bool popped_uniform = false;

            if (after_loop_backedge) {
               if (depth > 0) {
                  (void)util_dynarray_pop(&scopes, struct cf_scope);
                  depth--;
               }
            } else {
               for (unsigned p = 0; p < I->nest && depth > 0; ++p) {
                  struct cf_scope popped =
                     util_dynarray_pop(&scopes, struct cf_scope);
                  depth--;
                  if (popped.kind == CF_SCOPE_IF && popped.has_break) {
                     exited_break_if = true;
                     popped_uniform = popped.uniform_cond;
                  }
               }
            }

            arr = scopes.data;
            if (exited_break_if && depth > 0) {
               const struct cf_scope *enc = &arr[depth - 1];
               agx_block *target = NULL;
               bool skip_to_end = false;
               bool loop_exit = false;

               if (enc->kind == CF_SCOPE_IF && enc->target) {
                  target = enc->target;
                  skip_to_end = enc->in_else;
               } else if (enc->kind == CF_SCOPE_LOOP && enc->target) {
                  target = enc->target;
                  skip_to_end = true;
                  loop_exit = true;
               }

               if (target) {
                  if (I == agx_last_instr(blk)) {
                     /* Keep pop_exec as the final instruction of blk so any
                      * JMP_EXEC_NONE_AFTER targeting blk still executes it. */
                     agx_block *next_blk = blk->link.next != &ctx->blocks
                                              ? agx_next_block(blk)
                                              : NULL;
                     if (next_blk && !block_is_loop_header_span(&loops, next_blk) &&
                         (next_blk != target || skip_to_end) &&
                         block_is_at_or_after(ctx, next_blk, target)) {
                        try_insert_jmp_at(ctx, blk, I,
                                          agx_before_block(next_blk), target,
                                          skip_to_end, loop_exit,
                                          popped_uniform, 10);
                     }
                  } else {
                     try_insert_jmp_at(ctx, blk, I, agx_after_instr(I), target,
                                       skip_to_end, loop_exit, popped_uniform,
                                       10);
                  }
               }
            }
         }

         after_loop_backedge = I->op == AGX_OPCODE_JMP_EXEC_ANY;
      }
   }

   ralloc_free(mem_ctx);
}
