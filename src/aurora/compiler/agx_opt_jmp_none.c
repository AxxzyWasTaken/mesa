/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_shader_profile.h"
#include "agx_opcodes.h"
#include "util/bitset.h"
#include "util/hash_table.h"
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
   case AGX_OPCODE_INTERP_AGX3:
   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
   case AGX_OPCODE_LDCF:
      /* Varying interpolation runs on the dedicated interpolator unit at lower
       * throughput than regular ALU. Weighting it at 8 on AGX3 keeps a lone
       * guarded interp jump-free (8 < COST_JMP_AGX3 * 2 = 10) while emitting
       * bn for 1 interp + >= 2 ALU or >= 2 interps. */
      return agx_isa_is_agx3(ctx->key->dev.encoding) ? 8 : 1;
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

struct jmp_none_ctx {
   unsigned num_blocks;
   bool linear_indices;
   struct hash_table *block_ords;
   const BITSET_WORD *loop_headers;
};

static inline bool
block_ord_lookup(const struct jmp_none_ctx *jctx, const agx_block *blk,
                 unsigned *ord_out)
{
   if (jctx->linear_indices) {
      if (blk->index >= jctx->num_blocks)
         return false;
      *ord_out = blk->index;
      return true;
   }

   struct hash_entry *he = _mesa_hash_table_search(jctx->block_ords, blk);
   if (!he)
      return false;
   *ord_out = (unsigned)((uintptr_t)he->data - 1u);
   return true;
}

static inline bool
block_is_at_or_after(const struct jmp_none_ctx *jctx, const agx_block *from,
                     const agx_block *target)
{
   unsigned from_ord, target_ord;
   return block_ord_lookup(jctx, from, &from_ord) &&
          block_ord_lookup(jctx, target, &target_ord) &&
          from_ord <= target_ord;
}

/*
 * Track pending AGX3 asynchronous scoreboard producers across joined
 * structured control-flow arms.
 *
 * When a joined `if` arm launches an asynchronous operation (such as a texture
 * sample or memory load) and leaves it in flight across `else`, the AGX3 slot
 * allocator keeps that scoreboard slot pending inside `else` for correctness
 * on divergent subgroups. Any instruction in `else` that overwrites or reads
 * that result (WAW/RAW) or overwrites a late-read source (WAR) must carry a
 * scoreboard wait bit, which stalls the subgroup for the full async latency
 * even when EXEC == 0 (all lanes took `then`). Inserting a forward skip jump
 * (`jmp_exec_none_after`, which carries `AGX3_SLOT_CF_NONE` on joined arms)
 * lets all-`then` subgroups bypass the wait without draining the scoreboard
 * and overlap independent texture operations across consecutive `if`s.
 */
#define AGX3_PENDING_ASYNC_MAX 16

struct agx3_pending_async {
   uint16_t dst_lo, dst_hi;
   uint16_t late_lo[2], late_hi[2];
   uint8_t nr_late;
   uint8_t cost;
   bool texture_read;
};

struct agx3_pending_set {
   struct agx3_pending_async ops[AGX3_PENDING_ASYNC_MAX];
   unsigned count;
};

static inline bool
agx3_reg_range(agx_index idx, uint16_t *lo, uint16_t *hi)
{
   if (idx.type != AGX_INDEX_REGISTER || idx.memory)
      return false;
   unsigned halves = agx_index_size_16(idx);
   if (!halves)
      return false;
   *lo = (uint16_t)idx.value;
   *hi = (uint16_t)(idx.value + halves);
   return true;
}

static inline bool
agx3_ranges_overlap(uint16_t a_lo, uint16_t a_hi, uint16_t b_lo, uint16_t b_hi)
{
   return a_lo < b_hi && b_lo < a_hi;
}

static uint8_t
agx3_async_hazard_cost(const agx_context *ctx, const agx_instr *I)
{
   if (!agx3_is_async(I)) {
      switch (I->op) {
      case AGX_OPCODE_INTERSECT_RAY_GEN1:
      case AGX_OPCODE_CONTINUE_RAY_GEN1:
      case AGX_OPCODE_INTERSECT_RAY_M5:
      case AGX_OPCODE_CONTINUE_RAY_M5:
      case AGX_OPCODE_ENTER_QUERY_M5:
         return 50;
      default:
         return 0;
      }
   }

   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      return 50;
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_LDCF:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_SCS_LOAD_AGX3:
   case AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3:
   case AGX_OPCODE_SCS_LOAD_REGISTER_BASE_AGX3:
   case AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3:
   case AGX_OPCODE_LOAD_CPROG_AGX3:
      return 10;
   case AGX_OPCODE_STACK_STORE:
      return ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ? 10 : 0;
   default:
      return 0;
   }
}

static bool
agx3_instr_drains_scoreboard(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_WAIT:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
   case AGX_OPCODE_SAMPLE_MASK_AGX3:
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_ZS_EMIT_AGX3:
      return true;
   default:
      return false;
   }
}

static void
agx3_pending_add(struct agx3_pending_set *set, struct agx3_pending_async entry)
{
   if (set->count == AGX3_PENDING_ASYNC_MAX) {
      memmove(&set->ops[0], &set->ops[1],
              (AGX3_PENDING_ASYNC_MAX - 1) * sizeof(set->ops[0]));
      set->count--;
   }
   set->ops[set->count++] = entry;
}

static void
agx3_pending_merge(struct agx3_pending_set *dst,
                   const struct agx3_pending_set *src)
{
   for (unsigned i = 0; i < src->count; ++i) {
      const struct agx3_pending_async *cand = &src->ops[i];
      bool exists = false;
      for (unsigned j = 0; j < dst->count; ++j) {
         const struct agx3_pending_async *cur = &dst->ops[j];
         if (cur->dst_lo == cand->dst_lo && cur->dst_hi == cand->dst_hi &&
             cur->nr_late == cand->nr_late && cur->cost == cand->cost &&
             cur->texture_read == cand->texture_read) {
            bool same_late = true;
            for (unsigned k = 0; k < cand->nr_late; ++k) {
               if (cur->late_lo[k] != cand->late_lo[k] ||
                   cur->late_hi[k] != cand->late_hi[k]) {
                  same_late = false;
                  break;
               }
            }
            if (same_late) {
               exists = true;
               break;
            }
         }
      }
      if (!exists)
         agx3_pending_add(dst, *cand);
   }
}

static bool
agx3_instr_collides_pending(const agx_instr *I,
                            const struct agx3_pending_async *p)
{
   if (p->texture_read &&
       (I->op == AGX_OPCODE_IMAGE_WRITE || I->op == AGX_OPCODE_DEVICE_STORE ||
        I->op == AGX_OPCODE_ATOMIC))
      return true;

   const bool has_dst = p->dst_lo < p->dst_hi;

   if (has_dst) {
      for (unsigned s = 0; s < I->nr_srcs; ++s) {
         uint16_t lo, hi;
         if (agx3_reg_range(I->src[s], &lo, &hi) &&
             agx3_ranges_overlap(lo, hi, p->dst_lo, p->dst_hi))
            return true;
      }
   }

   for (unsigned d = 0; d < I->nr_dests; ++d) {
      uint16_t lo, hi;
      if (!agx3_reg_range(I->dest[d], &lo, &hi))
         continue;
      if (has_dst && agx3_ranges_overlap(lo, hi, p->dst_lo, p->dst_hi))
         return true;
      for (unsigned k = 0; k < p->nr_late; ++k) {
         if (agx3_ranges_overlap(lo, hi, p->late_lo[k], p->late_hi[k]))
            return true;
      }
   }

   return false;
}

static uint32_t
agx3_retire_pending_hazards(struct agx3_pending_set *set, const agx_instr *I,
                            uint8_t min_cost)
{
   if (!set->count || I->op == AGX_OPCODE_EXPORT || I->op == AGX_OPCODE_STOP ||
       I->op == AGX_OPCODE_BEGIN_CF)
      return 0;

   uint32_t hazard_cost = 0;
   unsigned i = 0;
   while (i < set->count) {
      if (agx3_instr_collides_pending(I, &set->ops[i])) {
         if (set->ops[i].cost >= min_cost)
            hazard_cost += set->ops[i].cost;
         set->ops[i] = set->ops[--set->count];
      } else {
         i++;
      }
   }
   return hazard_cost;
}

static void
agx3_record_pending_async(const agx_context *ctx, struct agx3_pending_set *set,
                          const agx_instr *I)
{
   uint8_t cost = agx3_async_hazard_cost(ctx, I);
   if (!cost)
      return;

   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   struct agx3_pending_async entry = {
      .cost = cost,
      .texture_read =
         I->op == AGX_OPCODE_IMAGE_LOAD && !I->memory_can_reorder,
   };

   if (I->nr_dests >= 1) {
      agx_index dest = I->dest[0];
      if (enc == AGX_ISA_ENCODING_AGX3C &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && !I->sparse &&
          I->gather == AGX_GATHER_NONE && !I->query_lod &&
          dest.size == AGX_SIZE_32 && I->mask && !(I->mask & ~0xfu)) {
         unsigned channels = util_bitcount(I->mask);
         if (channels < agx_channels(dest))
            dest.channels_m1 = channels - 1;
      }
      uint16_t lo, hi;
      if (agx3_reg_range(dest, &lo, &hi)) {
         /* AGX3B 16-bit scalar TPS reloads claim both halves of their 32-bit
          * register pair in the slot allocator. */
         if (enc == AGX_ISA_ENCODING_AGX3B && dest.size == AGX_SIZE_16 &&
             agx_channels(dest) == 1 &&
             (I->op == AGX_OPCODE_LOAD_CPROG_AGX3 ||
              (I->op == AGX_OPCODE_STACK_LOAD &&
               !(I->nr_srcs == 1 &&
                 (I->src[0].type == AGX_INDEX_REGISTER ||
                  (I->format == AGX_FORMAT_I8 && I->memory_is_packed)))))) {
            lo = lo & ~1u;
            hi = lo + 2;
         }
         entry.dst_lo = lo;
         entry.dst_hi = hi;
      }
   }

   /* Mirror late-read source registers from agx3_pack_binary.c. */
   const bool agx3c_fetch =
      enc == AGX_ISA_ENCODING_AGX3C && !ctx->key->dev.emit_agx3d &&
      (I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD);
   for (unsigned s = 0; s < I->nr_srcs && entry.nr_late < 2; ++s) {
      bool late = false;
      if (enc == AGX_ISA_ENCODING_AGX3C &&
          ((I->op == AGX_OPCODE_TEXTURE_SAMPLE && (s == 3 || s == 4)) ||
           (agx3c_fetch && s == 3))) {
         late = true;
      } else if (enc == AGX_ISA_ENCODING_AGX3B &&
                 I->op == AGX_OPCODE_STACK_STORE && s == 0) {
         late = true;
      }
      uint16_t lo, hi;
      if (late && agx3_reg_range(I->src[s], &lo, &hi)) {
         entry.late_lo[entry.nr_late] = lo;
         entry.late_hi[entry.nr_late] = hi;
         entry.nr_late++;
      }
   }

   if (entry.dst_lo < entry.dst_hi || entry.nr_late > 0 || entry.texture_read)
      agx3_pending_add(set, entry);
}

static void
agx3_pending_step_instr(const agx_context *ctx, struct agx3_pending_set *set,
                        const agx_instr *I)
{
   (void)agx3_retire_pending_hazards(set, I, 0);
   if (agx3_instr_drains_scoreboard(I)) {
      set->count = 0;
      return;
   }
   agx3_record_pending_async(ctx, set, I);
}

static bool
agx3_if_is_joined_arm(const agx_instr *if_I)
{
   if (!if_I->target)
      return false;
   const agx_instr *first = agx_first_instr((agx_block *)if_I->target);
   if (!first)
      return false;
   if (first->op == AGX_OPCODE_POP_EXEC)
      return first->nest == 1;
   if (first->op == AGX_OPCODE_ELSE_ICMP ||
       first->op == AGX_OPCODE_ELSE_FCMP) {
      const agx_instr *stop =
         first->target ? target_stop_instr(first->target, false) : NULL;
      return stop && stop->op == AGX_OPCODE_POP_EXEC && stop->nest == 1;
   }
   return false;
}

/*
 * Check whether the span between `from_I` and `target` either contains an
 * operation that must be skipped with empty EXEC or reaches `threshold`
 * instruction cost. The branch target is guaranteed to be a forward branch.
 *
 * Stopping as soon as either condition triggers bounds the scan to O(threshold)
 * instructions per branch instead of walking the full span on every nested if.
 */
static bool
should_insert_jmp(agx_context *ctx, agx_block *from, agx_instr *from_I,
                  agx_block *target, bool skip_to_end_of_target, bool loop_exit,
                  uint32_t threshold, const struct agx3_pending_set *pending,
                  uint8_t min_hazard_cost)
{
   if (threshold == 0)
      return true;

   uint32_t cost = 0;
   struct agx3_pending_set sim;
   bool check_hazards = pending && pending->count > 0;
   if (check_hazards)
      sim = *pending;

   /* Consider the cost in the rest of this block */
   if (from_I != agx_last_instr(from)) {
      const agx_instr *stop =
         (from == target && skip_to_end_of_target)
            ? target_stop_instr(target, loop_exit)
            : NULL;
      agx_foreach_instr_in_block_from(from, J, from_I) {
         /* If we reach the end, we're done */
         if (from == target && skip_to_end_of_target && J == stop)
            break;

         if (must_skip_empty_exec(ctx, J))
            return true;

         cost += cost_instr(ctx, J);
         if (check_hazards) {
            cost += agx3_retire_pending_hazards(&sim, J, min_hazard_cost);
            if (agx3_instr_drains_scoreboard(J))
               sim.count = 0;
            check_hazards = sim.count > 0;
         }
         if (cost >= threshold)
            return true;
      }
   }

   if (from == target)
      return false;

   /* Consider the cost in the subsequent blocks */
   agx_foreach_block_from(ctx, from, block) {
      if (block == from)
         continue;

      if (block == target && !skip_to_end_of_target)
         break;

      const agx_instr *stop =
         (block == target) ? target_stop_instr(target, loop_exit) : NULL;

      agx_foreach_instr_in_block(block, I) {
         if (block == target && I == stop)
            break;

         if (must_skip_empty_exec(ctx, I))
            return true;

         cost += cost_instr(ctx, I);
         if (check_hazards) {
            cost += agx3_retire_pending_hazards(&sim, I, min_hazard_cost);
            if (agx3_instr_drains_scoreboard(I))
               sim.count = 0;
            check_hazards = sim.count > 0;
         }
         if (cost >= threshold)
            return true;
      }

      if (block == target) {
         assert(skip_to_end_of_target);
         break;
      }
   }

   return false;
}

static void
try_insert_jmp_at(agx_context *ctx, const struct jmp_none_ctx *jctx,
                  agx_block *from, agx_instr *from_I, agx_cursor cursor,
                  agx_block *target, bool skip_to_end_of_target, bool loop_exit,
                  bool uniform_cond, unsigned inverse_probability,
                  const struct agx3_pending_set *pending,
                  uint8_t min_hazard_cost)
{
   /* If the control flow instruction was only inserted for its side effects,
    * there is nowhere to jump. Bail.
    */
   if (!target)
      return;

   if (from == target && !skip_to_end_of_target)
      return;

   if (!block_is_at_or_after(jctx, from, target))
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
   const bool low_cost_jmp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
      ((ctx->stage == MESA_SHADER_FRAGMENT || uniform_cond) &&
       ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C);
   const uint32_t cost_jmp = low_cost_jmp ? COST_JMP_AGX3 : COST_JMP;
   const unsigned eff_inv_prob =
      (from_I && from_I->likely_empty_exec && inverse_probability == 2)
         ? 1
         : inverse_probability;
   uint32_t threshold = cost_jmp * eff_inv_prob;

   /* A full vertex row gets the cheaper jump only once its cost reaches
    * 12. Fold both tests into the threshold so the scan can stop early. */
   if (!low_cost_jmp && ctx->stage == MESA_SHADER_VERTEX &&
       agx_encoding_is_agx3(ctx->key->dev.encoding) && from_I &&
       from_I->op == AGX_OPCODE_IF_ICMP &&
       from_I->icond == AGX_ICOND_ULT && !from_I->invert_cond &&
       from_I->src[1].type == AGX_INDEX_IMMEDIATE &&
       from_I->src[1].value == 48 &&
       agx_shader_profile(ctx->nir)->kind == AGX_PROFILE_VERTEX)
      threshold = MAX2(12u, COST_JMP_AGX3 * inverse_probability);

   if (!should_insert_jmp(ctx, from, from_I, target, skip_to_end_of_target,
                          loop_exit, threshold, pending, min_hazard_cost))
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
   bool joined_arm;
   bool has_pending_then_end;
   struct agx3_pending_set pending_at_if;
   struct agx3_pending_set pending_then_end;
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

struct cf_scope_stack {
   struct cf_scope inline_buf[32];
   struct cf_scope *data;
   unsigned size;
   unsigned cap;
   bool heap;
};

static inline void
cf_scope_stack_init(struct cf_scope_stack *st)
{
   st->data = st->inline_buf;
   st->size = 0;
   st->cap = ARRAY_SIZE(st->inline_buf);
   st->heap = false;
}

static inline void
cf_scope_stack_fini(struct cf_scope_stack *st)
{
   if (st->heap)
      free(st->data);
}

static void
cf_scope_stack_push(struct cf_scope_stack *st, struct cf_scope sc)
{
   if (st->size == st->cap) {
      unsigned new_cap = st->cap * 2;
      struct cf_scope *new_data;
      if (st->heap) {
         new_data = realloc(st->data, new_cap * sizeof(*new_data));
      } else {
         new_data = malloc(new_cap * sizeof(*new_data));
         if (new_data)
            memcpy(new_data, st->inline_buf, st->size * sizeof(*new_data));
      }
      if (!new_data)
         return;
      st->data = new_data;
      st->cap = new_cap;
      st->heap = true;
   }
   st->data[st->size++] = sc;
}

static inline struct cf_scope
cf_scope_stack_pop(struct cf_scope_stack *st)
{
   return st->data[--st->size];
}

static bool
block_is_loop_header_span(const struct jmp_none_ctx *jctx,
                          const agx_block *blk)
{
   if (blk->loop_header)
      return true;
   if (!jctx->loop_headers)
      return false;
   unsigned ord;
   return block_ord_lookup(jctx, blk, &ord) &&
          BITSET_TEST(jctx->loop_headers, ord);
}

void
agx_opt_jmp_none(agx_context *ctx)
{
   if (list_is_empty(&ctx->blocks))
      return;

   bool has_cf_branch = false;
   bool has_backedge = false;
   bool linear_indices = true;
   unsigned num_blocks = 0;

   agx_foreach_block(ctx, blk) {
      if (blk->index != num_blocks)
         linear_indices = false;
      num_blocks++;

      agx_foreach_instr_in_block(blk, I) {
         switch (I->op) {
         case AGX_OPCODE_IF_ICMP:
         case AGX_OPCODE_IF_FCMP:
         case AGX_OPCODE_ELSE_ICMP:
         case AGX_OPCODE_ELSE_FCMP:
         case AGX_OPCODE_BREAK_IF_ICMP:
         case AGX_OPCODE_BREAK_IF_FCMP:
         case AGX_OPCODE_BREAK:
         case AGX_OPCODE_POP_EXEC:
            has_cf_branch = true;
            break;
         case AGX_OPCODE_JMP_EXEC_ANY:
            has_cf_branch = true;
            if (I->target && I->link.next != &blk->instructions) {
               agx_instr *next = list_entry(I->link.next, agx_instr, link);
               if (next->op == AGX_OPCODE_POP_EXEC)
                  has_backedge = true;
            }
            break;
         default:
            break;
         }
      }
   }

   if (!has_cf_branch)
      return;

   void *mem_ctx = NULL;
   struct jmp_none_ctx jctx = {
      .num_blocks = num_blocks,
      .linear_indices = linear_indices,
   };

   if (!linear_indices) {
      mem_ctx = ralloc_context(NULL);
      jctx.block_ords = _mesa_pointer_hash_table_create(mem_ctx);
      unsigned ord = 0;
      agx_foreach_block(ctx, blk) {
         _mesa_hash_table_insert(jctx.block_ords, blk,
                                 (void *)(uintptr_t)(++ord));
      }
   }

   struct util_dynarray loops = {0};
   BITSET_DECLARE(stack_loop_headers, 1024);
   BITSET_WORD *loop_headers = NULL;

   if (has_backedge) {
      if (!mem_ctx)
         mem_ctx = ralloc_context(NULL);
      util_dynarray_init(&loops, mem_ctx);

      if (num_blocks <= 1024) {
         memset(stack_loop_headers, 0,
                BITSET_WORDS(num_blocks) * sizeof(BITSET_WORD));
         loop_headers = stack_loop_headers;
      } else {
         loop_headers =
            rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_blocks));
      }

      /* Map each loop's header -> footer by scanning JMP_EXEC_ANY + POP_EXEC
       * footers in linear block order. */
      unsigned footer_ord = 0;
      agx_foreach_block(ctx, blk) {
         agx_foreach_instr_in_block(blk, I) {
            if (I->op != AGX_OPCODE_JMP_EXEC_ANY || !I->target)
               continue;
            if (I->link.next == &blk->instructions)
               continue;
            agx_instr *next = list_entry(I->link.next, agx_instr, link);
            if (next->op != AGX_OPCODE_POP_EXEC)
               continue;

            unsigned header_ord;
            if (block_ord_lookup(&jctx, I->target, &header_ord) &&
                header_ord <= footer_ord) {
               struct loop_span span = {
                  .header = I->target,
                  .footer = blk,
                  .header_ord = header_ord,
                  .footer_ord = footer_ord,
                  .pushed = false,
               };
               util_dynarray_append(&loops, span);
               BITSET_SET(loop_headers, header_ord);
            }
         }
         footer_ord++;
      }

      if (util_dynarray_num_elements(&loops, struct loop_span) > 0)
         jctx.loop_headers = loop_headers;
   }

   struct cf_scope_stack scopes;
   cf_scope_stack_init(&scopes);

   const bool track_pending =
      agx_encoding_is_agx3(ctx->key->dev.encoding) &&
      !ctx->agx3_arm_join_off && !ctx->agx3_cf_drain_all;
   struct agx3_pending_set cur_pending = {0};

   /* Walk structured control flow in linear order, maintaining the active
    * if/loop nesting stack so deep breaks (nest > 1) and post-pop_exec exits
    * can skip inactive tails (including workgroup rendezvous barriers) while
    * preserving every enclosing pop_exec / else transition. */
   unsigned blk_ord = 0;
   agx_foreach_block(ctx, blk) {
      /* Push any loop starting at this block that had no explicit push_exec
       * (e.g. AGX2 top-level loops), outermost first. */
      if (jctx.loop_headers && BITSET_TEST(jctx.loop_headers, blk_ord)) {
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
            cf_scope_stack_push(&scopes, sc);
            cur_pending.count = 0;
         }
      }

      bool after_loop_backedge = false;
      agx_foreach_instr_in_block_safe(blk, I) {
         unsigned depth = scopes.size;
         struct cf_scope *arr = scopes.data;

         if (I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP) {
            bool joined_else = false;
            if (track_pending) {
               if (agx3_retire_pending_hazards(&cur_pending, I, 0) > 0)
                  cur_pending.count = 0;
               const agx_instr *stop =
                  I->target ? target_stop_instr(I->target, false) : NULL;
               joined_else = depth > 0 && arr[depth - 1].kind == CF_SCOPE_IF &&
                             !arr[depth - 1].in_else && stop &&
                             stop->op == AGX_OPCODE_POP_EXEC && stop->nest == 1;
            }
            if (depth > 0 && arr[depth - 1].kind == CF_SCOPE_IF &&
                !arr[depth - 1].in_else) {
               arr[depth - 1].in_else = true;
               arr[depth - 1].target = I->target;
               if (joined_else) {
                  arr[depth - 1].joined_arm = true;
                  arr[depth - 1].has_pending_then_end = true;
                  arr[depth - 1].pending_then_end = cur_pending;
                  agx3_pending_merge(&cur_pending,
                                     &arr[depth - 1].pending_at_if);
               } else if (track_pending) {
                  arr[depth - 1].joined_arm = false;
                  cur_pending.count = 0;
               }
            } else if (track_pending) {
               cur_pending.count = 0;
            }
            /* The target of the else is the last block of the else, so we skip
             * to the end of the block (to start execution with the pop_exec).
             */
            try_insert_jmp_at(ctx, &jctx, blk, I, agx_after_instr(I),
                              I->target, true, false, I->uniform_cond, 2,
                              joined_else ? &cur_pending : NULL, 0);
         } else if (I->op == AGX_OPCODE_BREAK_IF_ICMP ||
                    I->op == AGX_OPCODE_BREAK_IF_FCMP) {
            mark_enclosing_ifs_broken(arr, depth, I->nest);
            if (track_pending)
               (void)agx3_retire_pending_hazards(&cur_pending, I, 0);

            if (I->nest == 1) {
               /* The target of the break is the block immediately after the
                * end of the loop, so jump to the loop footer's exit pop. */
               agx_block *target =
                  (I->target && I->target->link.prev != &ctx->blocks)
                     ? agx_prev_block(I->target)
                     : NULL;
               try_insert_jmp_at(ctx, &jctx, blk, I, agx_after_instr(I), target,
                                 true, true, I->uniform_cond, 10, NULL, 0);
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
               try_insert_jmp_at(ctx, &jctx, blk, I, agx_after_instr(I),
                                 enc->target, enc->in_else, false,
                                 I->uniform_cond && enc->uniform_cond, 10, NULL,
                                 0);
            }
         } else if (I->op == AGX_OPCODE_BREAK) {
            mark_enclosing_ifs_broken(arr, depth, I->nest);
            cur_pending.count = 0;
         } else if (I->op == AGX_OPCODE_IF_ICMP ||
                    I->op == AGX_OPCODE_IF_FCMP) {
            if (track_pending)
               (void)agx3_retire_pending_hazards(&cur_pending, I, 0);

            if (I->target) {
               const bool joined_if = track_pending && agx3_if_is_joined_arm(I);
               /* For short `then` arms, only high-latency texture/image/RT
                * hazards from before the `if` justify emitting an extra skip
                * jump (avoiding extra branches on common bounds-check ifs
                * reading a preceding device load). */
               try_insert_jmp_at(ctx, &jctx, blk, I, agx_after_instr(I),
                                 I->target, false, false, I->uniform_cond, 2,
                                 joined_if ? &cur_pending : NULL, 50);
               struct cf_scope sc = {
                  .kind = CF_SCOPE_IF,
                  .target = I->target,
                  .uniform_cond = I->uniform_cond,
                  .joined_arm = joined_if,
               };
               if (joined_if)
                  sc.pending_at_if = cur_pending;
               else if (track_pending)
                  cur_pending.count = 0;
               cf_scope_stack_push(&scopes, sc);
            } else if (is_unconditional_push_exec(I) && I->nest == 1) {
               agx_block *next_blk =
                  blk->link.next != &ctx->blocks ? agx_next_block(blk) : NULL;
               struct loop_span *outer = NULL;
               if (next_blk && jctx.loop_headers &&
                   BITSET_TEST(jctx.loop_headers, blk_ord + 1)) {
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
                  cf_scope_stack_push(&scopes, sc);
                  cur_pending.count = 0;
               } else {
                  struct cf_scope sc = {.kind = CF_SCOPE_GUARD};
                  cf_scope_stack_push(&scopes, sc);
                  cur_pending.count = 0;
               }
            } else {
               struct cf_scope sc = {.kind = CF_SCOPE_GUARD};
               cf_scope_stack_push(&scopes, sc);
               cur_pending.count = 0;
            }
         } else if (I->op == AGX_OPCODE_POP_EXEC) {
            bool exited_break_if = false;
            bool popped_uniform = false;

            if (after_loop_backedge) {
               if (depth > 0) {
                  (void)cf_scope_stack_pop(&scopes);
                  depth--;
               }
               cur_pending.count = 0;
            } else if (I->nest == 1 && depth > 0) {
               struct cf_scope popped = cf_scope_stack_pop(&scopes);
               depth--;
               if (popped.kind == CF_SCOPE_IF && popped.has_break) {
                  exited_break_if = true;
                  popped_uniform = popped.uniform_cond;
               }
               if (track_pending && popped.kind == CF_SCOPE_IF &&
                   popped.joined_arm) {
                  agx3_pending_merge(&cur_pending,
                                     popped.has_pending_then_end
                                        ? &popped.pending_then_end
                                        : &popped.pending_at_if);
               } else if (track_pending) {
                  cur_pending.count = 0;
               }
            } else {
               for (unsigned p = 0; p < I->nest && depth > 0; ++p) {
                  struct cf_scope popped = cf_scope_stack_pop(&scopes);
                  depth--;
                  if (popped.kind == CF_SCOPE_IF && popped.has_break) {
                     exited_break_if = true;
                     popped_uniform = popped.uniform_cond;
                  }
               }
               cur_pending.count = 0;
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
                     if (next_blk && !block_is_loop_header_span(&jctx, next_blk) &&
                         (next_blk != target || skip_to_end) &&
                         block_is_at_or_after(&jctx, next_blk, target)) {
                        try_insert_jmp_at(ctx, &jctx, blk, I,
                                          agx_before_block(next_blk), target,
                                          skip_to_end, loop_exit,
                                          popped_uniform, 10, NULL, 0);
                     }
                  } else {
                     try_insert_jmp_at(ctx, &jctx, blk, I, agx_after_instr(I),
                                       target, skip_to_end, loop_exit,
                                       popped_uniform, 10, NULL, 0);
                  }
               }
            }
         } else if (track_pending) {
            agx3_pending_step_instr(ctx, &cur_pending, I);
         }

         after_loop_backedge = I->op == AGX_OPCODE_JMP_EXEC_ANY;
      }
      blk_ord++;
   }

   cf_scope_stack_fini(&scopes);
   if (mem_ctx)
      ralloc_free(mem_ctx);
}
