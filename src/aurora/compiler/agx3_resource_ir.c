/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx3_resource_ir.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

struct interval {
   uint32_t value, first, last, completion_last;
   uint16_t base, halves;
};

struct cf_level {
   uint32_t post_drain;
   uint32_t else_drain;
   uint32_t *post_access;
   uint32_t *else_access;
   bool has_else;
};

static inline uint32_t
u32_min(uint32_t a, uint32_t b)
{
   return a < b ? a : b;
}

static inline uint32_t
u32_max(uint32_t a, uint32_t b)
{
   return a > b ? a : b;
}

static inline void
cf_state_copy(uint32_t *dst_drain, uint32_t *dst_access, uint32_t src_drain,
              const uint32_t *src_access, unsigned token_count)
{
   *dst_drain = src_drain;
   if (token_count)
      memcpy(dst_access, src_access, (size_t)token_count * sizeof(uint32_t));
}

static inline void
cf_state_merge(uint32_t *dst_drain, uint32_t *dst_access, uint32_t src_drain,
               const uint32_t *src_access, unsigned token_count)
{
   const uint32_t d_drain = *dst_drain;
   *dst_drain = u32_max(d_drain, src_drain);
   for (unsigned t = 0; t < token_count; ++t) {
      const uint32_t d_eff = u32_min(d_drain, dst_access[t]);
      const uint32_t s_eff = u32_min(src_drain, src_access[t]);
      dst_access[t] = u32_max(d_eff, s_eff);
   }
}

/* For each event, find the earliest instruction by which existing dataflow or
 * drains must permanently retire it across structured control flow (n if none).
 *
 * The backward pass mirrors agx3_slot_core.c's forward structured CF joins in
 * exact reverse order:
 *  - An else arm's accesses do not overwrite next_access[] seen by its sibling
 *    then arm (which joins post-pop directly, skipping else).
 *  - An access inside a single-arm if or loop body does not retire an event
 *    from outside that level (merging the post-pop state at cf_push keeps the
 *    later of the two paths).
 *  - A break joins the target loop's post-pop state, so accesses or backedge
 *    drains after the break do not retire events issued before it.
 *  - AGX3_SLOT_CF_DRAIN clears pending generations after the instruction
 *    executes (before its CF joins), retiring them by i + 1.
 *
 * This is an allocation preference, not a substitute for scoreboard hazards:
 * slot pressure may complete it sooner, and reusing its range may itself need
 * a wait. Avoid such a wait when another otherwise-dead range is available.
 */
static bool
find_completions(const struct agx3_slot_instr *base, unsigned n,
                 const struct agx3_resource_use *uses, size_t use_count,
                 uint32_t *completion)
{
   unsigned token_count = 0;
   for (size_t u = 0; u < use_count; ++u) {
      if (!uses[u].through_completion)
         continue;
      const struct agx3_slot_instr *I = &base[uses[u].instruction];
      for (unsigned d = 0; d < (unsigned)I->nr_dsts; ++d) {
         if ((unsigned)I->dst[d] + 1u > token_count)
            token_count = (unsigned)I->dst[d] + 1u;
      }
   }

   bool cf_valid = true;
   unsigned depth = 0, max_depth = 0;
   for (unsigned i = 0; i < n; ++i) {
      const struct agx3_slot_instr *I = &base[i];
      if ((unsigned)I->cf_break > depth || (I->cf_else && !depth) ||
          (unsigned)I->cf_pop > depth) {
         cf_valid = false;
         break;
      }
      depth -= I->cf_pop;
      if ((unsigned)I->cf_push > UINT_MAX - depth) {
         cf_valid = false;
         break;
      }
      depth += I->cf_push;
      if (depth > max_depth)
         max_depth = depth;
   }
   const unsigned end_depth = depth;

   enum {
      STACK_TOKENS = 256,
      STACK_DEPTH = 8,
      STACK_ARENA = 2048,
   };
   const unsigned max_cf_depth = 65536u;
   const size_t max_arena_elems = (size_t)1u << 20;

   if (!cf_valid || max_depth > max_cf_depth) {
      for (unsigned i = 0; i < n; ++i)
         completion[i] = n;
      return true;
   }

   size_t arena_elems = 0;
   if (max_depth && token_count) {
      if ((size_t)max_depth > SIZE_MAX / 2u ||
          (size_t)max_depth * 2u > SIZE_MAX / token_count ||
          (size_t)max_depth * 2u * token_count > max_arena_elems) {
         /* Deep nesting with a wide token space: drop per-token tracking and
          * keep conservative CF-aware drain tracking only. */
         token_count = 0;
      } else {
         arena_elems = (size_t)max_depth * 2u * token_count;
      }
   }

   uint32_t stack_next[STACK_TOKENS];
   struct cf_level stack_levels[STACK_DEPTH];
   uint32_t stack_arena[STACK_ARENA];
   uint32_t *next_access = NULL;
   struct cf_level *levels = NULL;
   uint32_t *arena = NULL;
   bool ok = false;

   if (token_count) {
      next_access = token_count <= (unsigned)STACK_TOKENS
                       ? stack_next
                       : malloc((size_t)token_count * sizeof(*next_access));
      if (!next_access)
         goto done;
      for (unsigned t = 0; t < token_count; ++t)
         next_access[t] = n;
   }

   if (max_depth) {
      levels = max_depth <= (unsigned)STACK_DEPTH
                  ? stack_levels
                  : malloc((size_t)max_depth * sizeof(*levels));
      if (!levels)
         goto done;
      if (arena_elems) {
         arena = arena_elems <= (size_t)STACK_ARENA
                    ? stack_arena
                    : malloc(arena_elems * sizeof(*arena));
         if (!arena)
            goto done;
      }
      uint32_t *cursor = arena;
      for (unsigned d = 0; d < max_depth; ++d) {
         levels[d].post_drain = n;
         levels[d].else_drain = n;
         levels[d].has_else = false;
         if (token_count) {
            levels[d].post_access = cursor;
            cursor += token_count;
            levels[d].else_access = cursor;
            cursor += token_count;
         } else {
            levels[d].post_access = NULL;
            levels[d].else_access = NULL;
         }
      }
   }

   uint32_t next_drain = n;
   unsigned bdepth = 0;
   for (unsigned d = 0; d < end_depth; ++d) {
      struct cf_level *L = &levels[bdepth++];
      L->has_else = false;
      cf_state_copy(&L->post_drain, L->post_access, next_drain, next_access,
                    token_count);
   }

   for (unsigned i = n; i-- > 0;) {
      const struct agx3_slot_instr *I = &base[i];

      if (max_depth) {
         for (unsigned p = 0; p < (unsigned)I->cf_push; ++p) {
            const struct cf_level *L = &levels[--bdepth];
            if (L->has_else) {
               cf_state_merge(&next_drain, next_access, L->else_drain,
                              L->else_access, token_count);
            } else {
               cf_state_merge(&next_drain, next_access, L->post_drain,
                              L->post_access, token_count);
            }
         }
         for (unsigned p = 0; p < (unsigned)I->cf_pop; ++p) {
            struct cf_level *L = &levels[bdepth++];
            L->has_else = false;
            cf_state_copy(&L->post_drain, L->post_access, next_drain,
                          next_access, token_count);
         }
         if (I->cf_else) {
            struct cf_level *L = &levels[bdepth - 1];
            if (!L->has_else) {
               cf_state_copy(&L->else_drain, L->else_access, next_drain,
                             next_access, token_count);
               L->has_else = true;
            } else {
               cf_state_merge(&L->else_drain, L->else_access, next_drain,
                              next_access, token_count);
            }
            /* Forward execution from then reaches both pop (when all active
             * lanes took then) and else (via agx3_slot_core's join at else).
             * Merging L->post into the else state ignores earlier else-only
             * retirements while preserving any break out of else past pop. */
            cf_state_merge(&next_drain, next_access, L->post_drain,
                           L->post_access, token_count);
         }
         if (I->cf_break) {
            const struct cf_level *L = &levels[bdepth - I->cf_break];
            cf_state_merge(&next_drain, next_access, L->post_drain,
                           L->post_access, token_count);
         }
      }

      if (I->cf == AGX3_SLOT_CF_DRAIN && i + 1 < next_drain)
         next_drain = i + 1;

      uint32_t c = next_drain;
      if (token_count) {
         for (unsigned d = 0; d < (unsigned)I->nr_dsts; ++d) {
            const unsigned tok = I->dst[d];
            if (tok < token_count && next_access[tok] < c)
               c = next_access[tok];
         }
      }
      completion[i] = c;

      if (I->drain)
         next_drain = i;
      if (token_count) {
         for (unsigned d = 0; d < (unsigned)I->nr_dsts; ++d) {
            const unsigned tok = I->dst[d];
            if (tok < token_count)
               next_access[tok] = i;
         }
         for (unsigned s = 0; s < (unsigned)I->nr_srcs; ++s) {
            const unsigned tok = I->src[s];
            if (tok < token_count)
               next_access[tok] = i;
         }
      }
   }

   ok = true;
done:
   if (arena && arena != stack_arena)
      free(arena);
   if (levels && levels != stack_levels)
      free(levels);
   if (next_access && next_access != stack_next)
      free(next_access);
   return ok;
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

   bool has_through_completion = false;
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
      has_through_completion |= U->through_completion;
   }

   if (rank_reuse && has_through_completion) {
      if (!find_completions(base, instruction_count, uses, use_count,
                            completion))
         goto done;
      for (size_t u = 0; u < use_count; ++u) {
         const struct agx3_resource_use *U = &uses[u];
         if (!U->through_completion)
            continue;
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
