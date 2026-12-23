/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx3_resource_ir.h"

#include <stdlib.h>
#include <string.h>

struct interval {
   uint32_t value, first, last, completion_last;
   uint16_t base, halves;
};

/* For each event, find the first existing dataflow dependency that must
 * complete it: a drain, or an access to a token it writes (n if none).
 * This is an allocation preference, not a substitute for scoreboard hazards:
 * slot pressure may complete it sooner, and reusing its range may itself need
 * a wait. Avoid such a wait when another otherwise-dead range is available.
 */
static bool
find_completions(const struct agx3_slot_instr *base, unsigned n,
                 uint32_t *completion)
{
   /* Where each token is next accessed. Zero means nowhere: an access that
    * follows an event is never the first instruction. */
   uint32_t *next_access = NULL;
   uint32_t next_drain = n;

   for (unsigned i = 0; i < n && !next_access; ++i) {
      if (base[i].is_async && base[i].nr_dsts) {
         next_access = calloc(AGX3_SLOT_NUM_TOKENS, sizeof(*next_access));
         if (!next_access)
            return false;
      }
   }

   for (unsigned i = n; i-- > 0;) {
      completion[i] = next_drain;
      if (base[i].drain)
         next_drain = i;
      if (!next_access)
         continue;
      for (unsigned d = 0; d < base[i].nr_dsts; ++d) {
         const uint32_t next = next_access[base[i].dst[d]];
         if (next && next < completion[i])
            completion[i] = next;
      }
      for (unsigned d = 0; d < base[i].nr_dsts; ++d)
         next_access[base[i].dst[d]] = i;
      for (unsigned s = 0; s < base[i].nr_srcs; ++s)
         next_access[base[i].src[s]] = i;
   }

   free(next_access);
   return true;
}

static int
compare_intervals(const void *ap, const void *bp)
{
   const struct interval *a = ap, *b = bp;
   if (a->first != b->first)
      return a->first < b->first ? -1 : 1;
   return (a->value > b->value) - (a->value < b->value);
}

/* Count an occupied range against every aligned candidate base at which
 * `halves` halves would intersect it. Counts are kept as differences between
 * adjacent candidates.
 */
static void
count_candidates(uint32_t *delta, unsigned base, unsigned base_halves,
                 unsigned halves, unsigned align_shift)
{
   const unsigned first = base >= halves ? base - halves + 1 : 0;
   delta[(first + (1u << align_shift) - 1) >> align_shift]++;
   delta[((base + base_halves - 1) >> align_shift) + 1]--;
}

static bool
append_token(struct agx3_slot_instr *I, uint16_t token, bool write, bool late)
{
   uint8_t *count = write ? &I->nr_dsts : &I->nr_srcs;
   uint16_t *tokens = write ? I->dst : I->src;
   unsigned i;
   for (i = 0; i < *count && tokens[i] != token; ++i)
      ;
   if (i == *count) {
      if (*count == AGX3_SLOT_MAX_REGS)
         return false;
      tokens[(*count)++] = token;
   }
   if (late)
      I->late_src_mask |= UINT32_C(1) << i;
   return true;
}

bool
agx3_resource_lower(const struct agx3_resource_value *values, size_t value_count,
                    const struct agx3_resource_use *uses, size_t use_count,
                    const struct agx3_slot_instr *base,
                    unsigned instruction_count, unsigned capacity,
                    uint16_t *placements, struct agx3_slot_instr *out)
{
   size_t instruction_bytes;
   if (!capacity || capacity > AGX3_SLOT_RESOURCE_HALVES ||
       (value_count && (!values || !placements)) || (use_count && !uses) ||
       (instruction_count && (!base || !out)) || value_count > UINT32_MAX ||
       value_count > SIZE_MAX / sizeof(struct interval) ||
       __builtin_mul_overflow((size_t)instruction_count,
                              sizeof(struct agx3_slot_instr),
                              &instruction_bytes))
      return false;

   const size_t val_n = value_count ? value_count : 1;
   const size_t ins_n = instruction_count ? instruction_count : 1;
   enum { STACK_VALS = 64, STACK_INS = 256 };
   struct interval stack_live[STACK_VALS];
   struct interval stack_order[STACK_VALS];
   struct agx3_slot_instr stack_lowered[STACK_INS];
   uint32_t stack_completion[STACK_INS];
   struct interval *live = val_n <= STACK_VALS
                              ? stack_live
                              : calloc(val_n, sizeof(*live));
   struct interval *order = val_n <= STACK_VALS
                               ? stack_order
                               : calloc(val_n, sizeof(*order));
   struct agx3_slot_instr *lowered = ins_n <= STACK_INS
                                        ? stack_lowered
                                        : calloc(ins_n, sizeof(*lowered));
   uint32_t *completion = ins_n <= STACK_INS
                             ? stack_completion
                             : malloc(ins_n * sizeof(*completion));
   bool ok = false;
   if (!live || !order || !lowered || !completion)
      goto done;
   if (live == stack_live)
      memset(stack_live, 0, val_n * sizeof(*live));
   if (order == stack_order)
      memset(stack_order, 0, val_n * sizeof(*order));
   if (lowered == stack_lowered)
      memset(stack_lowered, 0, ins_n * sizeof(*lowered));

   for (unsigned i = 0; i < instruction_count; ++i) {
      if (base[i].nr_srcs > AGX3_SLOT_MAX_REGS ||
          base[i].nr_dsts > AGX3_SLOT_MAX_REGS ||
          (base[i].nr_srcs < 32 &&
           (base[i].late_src_mask >> base[i].nr_srcs)))
         goto done;
      /* Resource tokens belong exclusively to the lowering below. */
      for (unsigned s = 0; s < base[i].nr_srcs; ++s)
         if (base[i].src[s] >= AGX3_SLOT_NUM_TOKENS ||
             (base[i].src[s] >= AGX3_SLOT_RESOURCE_TOKEN_BASE &&
              base[i].src[s] < AGX3_SLOT_RESOURCE_TOKEN_BASE +
                                 AGX3_SLOT_RESOURCE_HALVES))
            goto done;
      for (unsigned d = 0; d < base[i].nr_dsts; ++d)
         if (base[i].dst[d] >= AGX3_SLOT_NUM_TOKENS ||
             (base[i].dst[d] >= AGX3_SLOT_RESOURCE_TOKEN_BASE &&
              base[i].dst[d] < AGX3_SLOT_RESOURCE_TOKEN_BASE +
                                 AGX3_SLOT_RESOURCE_HALVES))
            goto done;
      lowered[i] = base[i];
   }
   /* Completions only rank reusing one value's range against another's. */
   const bool rank_reuse = value_count > 1;
   if (rank_reuse && !find_completions(base, instruction_count, completion))
      goto done;

   for (size_t v = 0; v < value_count; ++v) {
      const struct agx3_resource_value *V = &values[v];
      if (V->producer >= instruction_count || !base[V->producer].is_async ||
          !V->halves || V->halves > capacity || !V->alignment ||
          (V->alignment & (V->alignment - 1)) ||
          (V->fixed_base != UINT16_MAX &&
           (V->fixed_base % V->alignment ||
            V->fixed_base > capacity - V->halves)))
         goto done;
      live[v] = (struct interval){
         .value = v, .first = V->producer, .last = V->producer,
         .completion_last = V->producer, .halves = V->halves,
      };
   }

   for (size_t u = 0; u < use_count; ++u) {
      const struct agx3_resource_use *U = &uses[u];
      if (U->value >= value_count || U->instruction >= instruction_count)
         goto done;
      const struct agx3_resource_value *V = &values[U->value];
      if (U->instruction <= V->producer || !U->count ||
          U->first >= V->halves || U->count > V->halves - U->first ||
          (U->through_completion && !base[U->instruction].is_async))
         goto done;
      if (U->instruction > live[U->value].last)
         live[U->value].last = U->instruction;
      if (U->through_completion && rank_reuse) {
         const unsigned end = completion[U->instruction] - 1;
         if (end > live[U->value].completion_last)
            live[U->value].completion_last = end;
      }
   }

   memcpy(order, live, value_count * sizeof(*order));
   qsort(order, value_count, sizeof(*order), compare_intervals);
   /* Intervals are placed in order of their first instruction. The consumed
    * prefix of order[] keeps the placed ones that can still matter: those live
    * at, or not known to be complete by, the interval being placed.
    */
   size_t nr_active = 0;
   for (size_t i = 0; i < value_count; ++i) {
      struct interval L = order[i];
      const struct agx3_resource_value *V = &values[L.value];
      const unsigned shift = __builtin_ctz(V->alignment);
      const unsigned nr_candidates = ((capacity - V->halves) >> shift) + 1;
      uint32_t conflict_delta[AGX3_SLOT_RESOURCE_HALVES + 1] = {0};
      uint32_t cost_delta[AGX3_SLOT_RESOURCE_HALVES + 1] = {0};

      size_t kept = 0;
      for (size_t j = 0; j < nr_active; ++j) {
         const struct interval P = order[j];
         /* Inputs must coexist with outputs at one instruction. Completion of
          * asynchronous inputs is enforced later by the scoreboard.
          */
         if (L.first <= P.last)
            count_candidates(conflict_delta, P.base, P.halves, L.halves, shift);
         else if (L.first <= P.completion_last)
            count_candidates(cost_delta, P.base, P.halves, L.halves, shift);
         else
            continue;
         order[kept++] = P;
      }
      nr_active = kept;

      /* Account for future fixed ABI values as well as values already
       * placed. A movable interval must not occupy their reservation.
       */
      for (size_t j = i + 1; j < value_count && order[j].first <= L.last; ++j) {
         const uint16_t fixed_base = values[order[j].value].fixed_base;
         if (fixed_base != UINT16_MAX)
            count_candidates(conflict_delta, fixed_base, order[j].halves,
                             L.halves, shift);
      }

      /* Take the lowest free base that needs the fewest waits. */
      uint32_t conflicts = 0, cost = 0, best_cost = UINT32_MAX;
      for (unsigned c = 0; c < nr_candidates && best_cost; ++c) {
         const unsigned b = c << shift;
         conflicts += conflict_delta[c];
         cost += cost_delta[c];
         if (conflicts || cost >= best_cost ||
             (V->fixed_base != UINT16_MAX && V->fixed_base != b))
            continue;
         L.base = b;
         best_cost = cost;
      }
      if (best_cost == UINT32_MAX)
         goto done;
      live[L.value].base = L.base;
      order[nr_active++] = L;
      for (unsigned h = 0; h < V->halves; ++h)
         if (!append_token(&lowered[V->producer],
               AGX3_SLOT_RESOURCE_TOKEN_BASE + L.base + h, true, false))
            goto done;
   }

   for (size_t u = 0; u < use_count; ++u) {
      const struct agx3_resource_use *U = &uses[u];
      const unsigned first_source = lowered[U->instruction].nr_srcs;
      for (unsigned h = 0; h < U->count; ++h)
         if (!append_token(&lowered[U->instruction],
               AGX3_SLOT_RESOURCE_TOKEN_BASE + live[U->value].base + U->first + h,
               false, U->through_completion))
            goto done;
      /* A resource consumer may recycle its publication's completed event
       * slot. Slot assignment checks the real producer generation; a value
       * already made synchronous by another consumer contributes no stale
       * slot. This preserves separate events without spending two unrelated
       * scoreboard slots on a dependency chain.
       */
      if (U->through_completion && !lowered[U->instruction].coalesce_src &&
          first_source < lowered[U->instruction].nr_srcs)
         lowered[U->instruction].coalesce_src = first_source + 1;
   }

   for (size_t v = 0; v < value_count; ++v)
      placements[v] = live[v].base;
   if (instruction_count)
      memcpy(out, lowered, instruction_bytes);
   ok = true;
done:
   if (live != stack_live)
      free(live);
   if (order != stack_order)
      free(order);
   if (lowered != stack_lowered)
      free(lowered);
   if (completion != stack_completion)
      free(completion);
   return ok;
}
