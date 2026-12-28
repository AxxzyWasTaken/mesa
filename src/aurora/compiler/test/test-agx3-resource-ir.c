/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Placement of sampler-private resource values.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agx3_resource_ir.h"

static unsigned checks, failures;
#define CHECK(x)                                                               \
   do {                                                                        \
      checks++;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x);           \
         failures++;                                                           \
      }                                                                        \
   } while (0)

#define MOVABLE    UINT16_MAX
#define MAX_INSTRS 4096
#define MAX_VALUES 1024
#define MAX_USES   2048

struct stream {
   unsigned nr_instrs, nr_values, nr_uses, capacity;
   struct agx3_slot_instr base[MAX_INSTRS], out[MAX_INSTRS];
   struct agx3_resource_value values[MAX_VALUES];
   struct agx3_resource_use uses[MAX_USES];
   uint16_t placements[MAX_VALUES];
};

static struct stream S;

static void
reset(unsigned nr_instrs, unsigned capacity)
{
   memset(&S, 0, sizeof(S));
   S.nr_instrs = nr_instrs;
   S.capacity = capacity;
   for (unsigned i = 0; i < nr_instrs; ++i)
      S.base[i].is_async = true;
}

static unsigned
value(unsigned producer, unsigned halves, unsigned alignment, uint16_t fixed)
{
   S.values[S.nr_values] = (struct agx3_resource_value){
      .producer = producer,
      .halves = halves,
      .alignment = alignment,
      .fixed_base = fixed,
   };
   return S.nr_values++;
}

static void
use(unsigned v, unsigned instruction, bool through_completion)
{
   S.uses[S.nr_uses++] = (struct agx3_resource_use){
      .instruction = instruction,
      .value = v,
      .count = S.values[v].halves,
      .through_completion = through_completion,
   };
}

static bool
lower(void)
{
   memset(S.placements, 0xa5, sizeof(S.placements));
   memset(S.out, 0x5a, sizeof(S.out));
   return agx3_resource_lower(S.values, S.nr_values, S.uses, S.nr_uses, S.base,
                              S.nr_instrs, S.capacity, S.placements, S.out);
}

static bool
outputs_untouched(void)
{
   const uint8_t *p = (const uint8_t *)S.placements;
   const uint8_t *o = (const uint8_t *)S.out;
   for (size_t i = 0; i < sizeof(S.placements); ++i)
      if (p[i] != 0xa5)
         return false;
   for (size_t i = 0; i < sizeof(S.out); ++i)
      if (o[i] != 0x5a)
         return false;
   return true;
}

static bool
reads(const struct agx3_slot_instr *I, uint16_t token)
{
   for (unsigned s = 0; s < I->nr_srcs; ++s)
      if (I->src[s] == token)
         return true;
   return false;
}

static bool
writes(const struct agx3_slot_instr *I, uint16_t token)
{
   for (unsigned d = 0; d < I->nr_dsts; ++d)
      if (I->dst[d] == token)
         return true;
   return false;
}

/* The placement rules written out directly: values take their base in order of
 * (producer, index), at the lowest aligned base free of live and reserved
 * ranges that reuses the fewest ranges still waiting for a completion. */
static bool
reference(uint16_t *placements)
{
   static unsigned last[MAX_VALUES], complete[MAX_VALUES];
   static bool placed[MAX_VALUES];
   memset(placed, 0, sizeof(placed));
   for (unsigned v = 0; v < S.nr_values; ++v)
      last[v] = complete[v] = S.values[v].producer;
   for (unsigned u = 0; u < S.nr_uses; ++u) {
      const struct agx3_resource_use *U = &S.uses[u];
      const struct agx3_slot_instr *event = &S.base[U->instruction];
      if (U->instruction > last[U->value])
         last[U->value] = U->instruction;
      if (!U->through_completion)
         continue;
      unsigned i = U->instruction + 1;
      for (; i < S.nr_instrs && !S.base[i].drain; ++i) {
         bool touches = false;
         for (unsigned d = 0; d < event->nr_dsts; ++d)
            touches |= reads(&S.base[i], event->dst[d]) ||
                       writes(&S.base[i], event->dst[d]);
         if (touches)
            break;
      }
      if (i - 1 > complete[U->value])
         complete[U->value] = i - 1;
   }

   for (unsigned n = 0; n < S.nr_values; ++n) {
      unsigned v = S.nr_values;
      for (unsigned c = 0; c < S.nr_values; ++c)
         if (!placed[c] &&
             (v == S.nr_values || S.values[c].producer < S.values[v].producer))
            v = c;
      const struct agx3_resource_value *V = &S.values[v];
      unsigned best = UINT32_MAX;
      for (unsigned b = 0; b + V->halves <= S.capacity; b += V->alignment) {
         if (V->fixed_base != MOVABLE && V->fixed_base != b)
            continue;
         unsigned cost = 0;
         bool conflict = false;
         for (unsigned p = 0; p < S.nr_values; ++p) {
            const struct agx3_resource_value *P = &S.values[p];
            if (p == v || (!placed[p] && P->fixed_base == MOVABLE))
               continue;
            const unsigned pb = placed[p] ? placements[p] : P->fixed_base;
            if (b >= pb + P->halves || pb >= b + V->halves)
               continue;
            if (V->producer <= last[p] && P->producer <= last[v])
               conflict = true;
            else if (placed[p] && V->producer <= complete[p])
               cost++;
         }
         if (!conflict && cost < best) {
            best = cost;
            placements[v] = b;
         }
      }
      if (best == UINT32_MAX)
         return false;
      placed[v] = true;
   }
   return true;
}

static void
test_alignment(void)
{
   reset(8, 32);
   const unsigned a = value(0, 2, 2, MOVABLE), b = value(1, 6, 4, MOVABLE);
   const unsigned c = value(2, 8, 8, MOVABLE), d = value(3, 2, 2, MOVABLE);
   for (unsigned v = 0; v < 4; ++v)
      use(v, 6, true);
   CHECK(lower());
   CHECK(S.placements[a] == 0);
   CHECK(S.placements[b] == 4);
   CHECK(S.placements[c] == 16);
   /* The lowest hole, left by the alignment of the second value. */
   CHECK(S.placements[d] == 2);
   for (unsigned h = 0; h < 6; ++h) {
      CHECK(writes(&S.out[1], AGX3_SLOT_RESOURCE_TOKEN_BASE + 4 + h));
      CHECK(reads(&S.out[6], AGX3_SLOT_RESOURCE_TOKEN_BASE + 4 + h));
   }
   CHECK(S.out[6].coalesce_src == 1);
}

static void
test_fixed_base(void)
{
   /* A movable value steps around a later fixed one it would overlap. */
   reset(8, 16);
   const unsigned a = value(0, 4, 4, MOVABLE), f = value(2, 4, 4, 0);
   use(a, 4, false);
   use(f, 5, false);
   CHECK(lower());
   CHECK(S.placements[a] == 4);
   CHECK(S.placements[f] == 0);

   /* It only has to if their lifetimes meet. */
   S.uses[0].instruction = 1;
   CHECK(lower());
   CHECK(S.placements[a] == 0);

   /* Reading at the instruction that writes the fixed value is a conflict. */
   S.uses[0].instruction = 2;
   CHECK(lower());
   CHECK(S.placements[a] == 4);

   /* Two live values cannot share a fixed base. */
   value(3, 4, 4, 0);
   CHECK(!lower());
   CHECK(outputs_untouched());
}

static void
test_completion_preference(void)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      reset(10, 8);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      /* The consumer's result is read at 6, or redefined there. */
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      if (mode == 1) {
         S.base[6].nr_dsts = 1;
         S.base[6].dst[0] = 20;
      } else {
         S.base[6].nr_srcs = 2;
         S.base[6].src[1] = 20;
      }
      if (mode == 2)
         S.base[3].drain = true;
      if (mode == 3)
         S.base[1].nr_dsts = 0;
      const unsigned b = value(4, 4, 4, MOVABLE);
      const unsigned c = value(6, 4, 4, MOVABLE);
      CHECK(lower());
      /* Avoid the range the consumer may still hold, unless it was drained. */
      CHECK(S.placements[b] == (mode == 2 ? 0 : 4));
      /* The access at 6 completes it. Without one, both ranges are dead and
       * only the second is free of a wait. */
      CHECK(S.placements[c] == (mode == 3 ? 4 : 0));
   }

   /* With every range waiting, take the lowest that reuses the fewest. */
   reset(10, 16);
   use(value(0, 4, 4, 0), 1, true);
   use(value(0, 4, 4, 4), 1, true);
   use(value(0, 8, 8, 8), 1, true);
   value(4, 8, 8, MOVABLE);
   CHECK(lower());
   CHECK(S.placements[3] == 8);
   S.values[3] = (struct agx3_resource_value){.producer = 4,
                                              .halves = 4,
                                              .alignment = 4,
                                              .fixed_base = MOVABLE};
   CHECK(lower());
   CHECK(S.placements[3] == 0);
}

static void
test_pressure(void)
{
   reset(80, AGX3_SLOT_RESOURCE_HALVES);
   for (unsigned v = 0; v < 64; ++v)
      use(value(v, 4, 4, MOVABLE), 70, false);
   /* One instruction holds only 32 tokens, so read the values apart. */
   for (unsigned u = 0; u < 64; ++u)
      S.uses[u].instruction = 70 + u % 8;
   CHECK(lower());
   for (unsigned v = 0; v < 64; ++v)
      CHECK(S.placements[v] == 4 * v);
   value(65, 1, 1, MOVABLE);
   CHECK(!lower());
   CHECK(outputs_untouched());
}

static uint32_t rng = 1;
static unsigned
rnd(unsigned n)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng % n;
}

static void
random_stream(unsigned nr_instrs, unsigned nr_values, unsigned fixed_percent)
{
   reset(nr_instrs, rnd(3) ? AGX3_SLOT_RESOURCE_HALVES : 16 + rnd(49));
   const unsigned drain_percent = rnd(2) * rnd(10);
   for (unsigned i = 0; i < nr_instrs; ++i) {
      struct agx3_slot_instr *I = &S.base[i];
      I->drain = rnd(100) < drain_percent;
      I->nr_dsts = rnd(3);
      I->nr_srcs = rnd(4);
      for (unsigned d = 0; d < I->nr_dsts; ++d)
         I->dst[d] = rnd(16) ? rnd(64) : AGX3_SLOT_TPS_TOKEN_BASE + rnd(8);
      for (unsigned s = 0; s < I->nr_srcs; ++s)
         I->src[s] = rnd(16) ? rnd(64) : AGX3_SLOT_TPS_TOKEN_BASE + rnd(8);
   }
   /* Three values of eight halves at most keep an instruction within its
    * tokens, so only pressure can refuse a stream. */
   static uint8_t producers[MAX_INSTRS], consumers[MAX_INSTRS];
   memset(producers, 0, sizeof(producers));
   memset(consumers, 0, sizeof(consumers));
   const unsigned span = 1 + 12 * nr_instrs / nr_values;
   for (unsigned i = 0; i < nr_values; ++i) {
      const unsigned halves = 1 + rnd(8), alignment = 1u << rnd(4);
      const bool fixed = rnd(100) < fixed_percent;
      const unsigned producer = rnd(nr_instrs);
      if (producers[producer]++ >= 3)
         continue;
      const unsigned v =
         value(producer, halves, alignment,
               fixed ? alignment * rnd((S.capacity - halves) / alignment + 1)
                     : MOVABLE);
      for (unsigned u = 0; u < 2; ++u) {
         const unsigned at = producer + 1 + rnd(span);
         if (at < nr_instrs && consumers[at]++ < 3)
            use(v, at, rnd(4));
      }
   }
}

static void
test_against_reference(void)
{
   static uint16_t expected[MAX_VALUES];
   unsigned fits = 0, refused = 0;
   for (unsigned i = 0; i < 2020; ++i) {
      /* A few long streams: placement must not depend on the value count. */
      if (i < 20)
         random_stream(MAX_INSTRS, 256 + rnd(257), rnd(2) * 3);
      else
         random_stream(8 + rnd(100), 1 + rnd(24), rnd(2) * rnd(40));
      const bool ok = reference(expected);
      CHECK(lower() == ok);
      if (ok) {
         CHECK(
            !memcmp(S.placements, expected, S.nr_values * sizeof(*expected)));
         fits++;
      } else {
         CHECK(outputs_untouched());
         refused++;
      }
   }
   CHECK(fits > 500 && refused > 100);
}

/* Nothing here ever completes, so every placed value stays a candidate to wait
 * for until the end of the stream. */
static void
test_many_values(void)
{
   reset(MAX_INSTRS, AGX3_SLOT_RESOURCE_HALVES);
   for (unsigned v = 0; v < MAX_VALUES; ++v) {
      value(4 * v, 4, 4, MOVABLE);
      use(v, 4 * v + 1, true);
   }
   CHECK(lower());
   /* Each pass over the register file reuses every range once more. */
   for (unsigned v = 0; v < MAX_VALUES; ++v)
      CHECK(S.placements[v] == 4 * v % AGX3_SLOT_RESOURCE_HALVES);
}

static void
test_cf_completions(void)
{
   /* 1. Two consecutive if/else published samples where each else arm writes a
    *    fallback value to the sample's destination register. The else-arm
    *    write must not prematurely truncate completion of the then-arm sample,
    *    while an unconditional post-pop consumer does allow bank reuse. */
   for (unsigned consume_between = 0; consume_between < 2; ++consume_between) {
      reset(16, 16);
      S.base[0].is_async = false;
      S.base[0].cf_push = 1;
      S.base[0].cf_arm = true;
      const unsigned a = value(1, 4, 4, MOVABLE);
      use(a, 2, true);
      S.base[2].nr_dsts = 1;
      S.base[2].dst[0] = 20;
      S.base[3].is_async = false;
      S.base[3].cf_else = true;
      S.base[4].is_async = false;
      S.base[4].nr_dsts = 1;
      S.base[4].dst[0] = 20;
      S.base[5].is_async = false;
      S.base[5].cf_pop = 1;
      S.base[6].is_async = false;
      if (consume_between) {
         S.base[6].nr_srcs = 1;
         S.base[6].src[0] = 20;
      }
      S.base[7].is_async = false;
      S.base[7].cf_push = 1;
      S.base[7].cf_arm = true;
      const unsigned b = value(8, 4, 4, MOVABLE);
      use(b, 9, true);
      S.base[9].nr_dsts = 1;
      S.base[9].dst[0] = 22;
      S.base[10].is_async = false;
      S.base[10].cf_else = true;
      S.base[11].is_async = false;
      S.base[11].nr_dsts = 1;
      S.base[11].dst[0] = 22;
      S.base[12].is_async = false;
      S.base[12].cf_pop = 1;
      S.base[13].is_async = false;
      S.base[13].nr_srcs = 1;
      S.base[13].src[0] = 20;
      S.base[14].is_async = false;
      S.base[14].nr_srcs = 1;
      S.base[14].src[0] = 22;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == (consume_between ? 0 : 4));
   }

   /* 2. Nested if/else in both arms: neither inner nor outer else fallbacks
    *    retire a then-arm sample before the outer pop, while an unconditional
    *    consumer after the outer pop releases its bank for later publications. */
   {
      reset(18, 16);
      S.base[0].is_async = false;
      S.base[0].cf_push = 1;
      S.base[0].cf_arm = true;
      S.base[1].is_async = false;
      S.base[1].cf_push = 1;
      S.base[1].cf_arm = true;
      const unsigned a = value(2, 4, 4, MOVABLE);
      use(a, 3, true);
      S.base[3].nr_dsts = 1;
      S.base[3].dst[0] = 20;
      S.base[4].is_async = false;
      S.base[4].cf_else = true;
      S.base[5].is_async = false;
      S.base[5].nr_dsts = 1;
      S.base[5].dst[0] = 20;
      S.base[6].is_async = false;
      S.base[6].cf_pop = 1;
      S.base[7].is_async = false;
      S.base[7].cf_else = true;
      S.base[8].is_async = false;
      S.base[8].cf_push = 1;
      S.base[8].cf_arm = true;
      S.base[9].is_async = false;
      S.base[9].nr_dsts = 1;
      S.base[9].dst[0] = 20;
      S.base[10].is_async = false;
      S.base[10].cf_else = true;
      S.base[11].is_async = false;
      S.base[11].nr_dsts = 1;
      S.base[11].dst[0] = 20;
      S.base[12].is_async = false;
      S.base[12].cf_pop = 1;
      S.base[13].is_async = false;
      S.base[13].cf_pop = 1;
      const unsigned b = value(14, 4, 4, MOVABLE);
      use(b, 15, true);
      S.base[15].nr_srcs = 1;
      S.base[15].src[0] = 20;
      S.base[15].nr_dsts = 1;
      S.base[15].dst[0] = 24;
      const unsigned c = value(16, 4, 4, MOVABLE);
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
      CHECK(S.placements[c] == 0);
   }

   /* 3a. Single-arm if/pop: an access inside the conditional arm must not
    *     retire a pre-if async producer (lanes skipping the arm do not wait). */
   {
      reset(10, 16);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      S.base[2].is_async = false;
      S.base[2].cf_push = 1;
      S.base[2].cf_arm = true;
      S.base[3].is_async = false;
      S.base[3].nr_srcs = 1;
      S.base[3].src[0] = 20;
      S.base[4].is_async = false;
      S.base[4].cf_pop = 1;
      const unsigned b = value(5, 4, 4, MOVABLE);
      S.base[6].is_async = false;
      S.base[6].nr_srcs = 1;
      S.base[6].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
   }

   /* 3b. Two-arm if/else: a pre-if producer is retired by pop iff BOTH arms
    *     retire it (access+access or access+drain); retiring in only one arm
    *     keeps the pre-if bank reserved past pop. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      reset(10, 16);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      S.base[2].is_async = false;
      S.base[2].cf_push = 1;
      S.base[2].cf_arm = true;
      S.base[3].is_async = false;
      if (mode != 2) {
         S.base[3].nr_srcs = 1;
         S.base[3].src[0] = 20;
      }
      S.base[4].is_async = false;
      S.base[4].cf_else = true;
      S.base[5].is_async = false;
      if (mode == 1) {
         S.base[5].drain = true;
      } else {
         S.base[5].nr_dsts = 1;
         S.base[5].dst[0] = 20;
      }
      S.base[6].is_async = false;
      S.base[6].cf_pop = 1;
      const unsigned b = value(7, 4, 4, MOVABLE);
      S.base[8].is_async = false;
      S.base[8].nr_srcs = 1;
      S.base[8].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == (mode == 2 ? 4 : 0));
   }

   /* 4a. Loop cf_break: an async op before a non-draining break escapes to
    *     loop_pop, so post-break accesses and the backedge AGX3_SLOT_CF_DRAIN
    *     do not retire it; a draining break does retire it. */
   for (unsigned draining_break = 0; draining_break < 2; ++draining_break) {
      reset(12, 16);
      S.base[0].is_async = false;
      S.base[0].cf_push = 1;
      S.base[0].cf_arm = true;
      S.base[0].cf_loop = true;
      const unsigned a = value(1, 4, 4, MOVABLE);
      use(a, 2, true);
      S.base[2].nr_dsts = 1;
      S.base[2].dst[0] = 20;
      S.base[3].is_async = false;
      S.base[3].cf_break = 1;
      if (draining_break)
         S.base[3].cf = AGX3_SLOT_CF_DRAIN;
      S.base[4].is_async = false;
      S.base[4].nr_srcs = 1;
      S.base[4].src[0] = 20;
      S.base[5].is_async = false;
      S.base[5].cf = AGX3_SLOT_CF_DRAIN;
      S.base[6].is_async = false;
      S.base[6].cf_pop = 1;
      const unsigned b = value(7, 4, 4, MOVABLE);
      S.base[8].is_async = false;
      S.base[8].nr_srcs = 1;
      S.base[8].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == (draining_break ? 0 : 4));
   }

   /* 4b. Nested if/else inside a loop where else executes cf_break = 2:
    *     agx3_slot_core carries then's state through else's join into the
    *     break, so an in-loop consumer after if_pop must not retire the
    *     then-arm op before a post-loop publication. */
   {
      reset(14, 16);
      S.base[0].is_async = false;
      S.base[0].cf_push = 1;
      S.base[0].cf_arm = true;
      S.base[0].cf_loop = true;
      S.base[1].is_async = false;
      S.base[1].cf_push = 1;
      S.base[1].cf_arm = true;
      const unsigned a = value(2, 4, 4, MOVABLE);
      use(a, 3, true);
      S.base[3].nr_dsts = 1;
      S.base[3].dst[0] = 20;
      S.base[4].is_async = false;
      S.base[4].cf_else = true;
      S.base[5].is_async = false;
      S.base[5].cf_break = 2;
      S.base[6].is_async = false;
      S.base[6].cf_pop = 1;
      S.base[7].is_async = false;
      S.base[7].nr_srcs = 1;
      S.base[7].src[0] = 20;
      S.base[8].is_async = false;
      S.base[8].cf = AGX3_SLOT_CF_DRAIN;
      S.base[9].is_async = false;
      S.base[9].cf_pop = 1;
      const unsigned b = value(10, 4, 4, MOVABLE);
      S.base[11].is_async = false;
      S.base[11].nr_srcs = 1;
      S.base[11].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
   }

   /* 4c. AGX3_SLOT_CF_DRAIN inside only one arm does not retire a pre-if op,
    *     while draining in both arms or on the unconditional if itself does. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      reset(12, 16);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      S.base[2].is_async = false;
      S.base[2].cf_push = 1;
      S.base[2].cf_arm = true;
      if (mode == 2)
         S.base[2].cf = AGX3_SLOT_CF_DRAIN;
      S.base[3].is_async = false;
      S.base[3].cf = AGX3_SLOT_CF_DRAIN;
      S.base[4].is_async = false;
      S.base[4].cf_else = true;
      S.base[5].is_async = false;
      if (mode == 1)
         S.base[5].cf = AGX3_SLOT_CF_DRAIN;
      S.base[6].is_async = false;
      S.base[6].cf_pop = 1;
      const unsigned b = value(7, 4, 4, MOVABLE);
      S.base[8].is_async = false;
      S.base[8].nr_srcs = 1;
      S.base[8].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == (mode == 0 ? 4 : 0));
   }

   /* 5a. Multi-pop (cf_pop = 2) closing two nested conditional levels. */
   {
      reset(10, 16);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      S.base[2].is_async = false;
      S.base[2].cf_push = 1;
      S.base[3].is_async = false;
      S.base[3].cf_push = 1;
      S.base[4].is_async = false;
      S.base[4].nr_srcs = 1;
      S.base[4].src[0] = 20;
      S.base[5].is_async = false;
      S.base[5].cf_pop = 2;
      const unsigned b = value(6, 4, 4, MOVABLE);
      S.base[7].is_async = false;
      S.base[7].nr_srcs = 1;
      S.base[7].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
   }

   /* 5b. Deep nesting (> stack fast-path depth 8) exercises heap allocation. */
   {
      const unsigned depth = 16;
      reset(64, 16);
      for (unsigned d = 0; d < depth; ++d) {
         S.base[d].is_async = false;
         S.base[d].cf_push = 1;
         S.base[d].cf_arm = true;
      }
      const unsigned a = value(depth, 4, 4, MOVABLE);
      use(a, depth + 1, true);
      S.base[depth + 1].nr_dsts = 1;
      S.base[depth + 1].dst[0] = 20;
      S.base[depth + 2].is_async = false;
      S.base[depth + 2].cf_else = true;
      S.base[depth + 3].is_async = false;
      S.base[depth + 3].nr_dsts = 1;
      S.base[depth + 3].dst[0] = 20;
      for (unsigned d = 0; d < depth; ++d) {
         S.base[depth + 4 + d].is_async = false;
         S.base[depth + 4 + d].cf_pop = 1;
      }
      const unsigned b = value(2 * depth + 4, 4, 4, MOVABLE);
      S.base[2 * depth + 5].is_async = false;
      S.base[2 * depth + 5].nr_srcs = 1;
      S.base[2 * depth + 5].src[0] = 20;
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
   }

   /* 5c. Malformed / unbalanced CF falls back conservatively without failing. */
   {
      reset(10, 16);
      const unsigned a = value(0, 4, 4, MOVABLE);
      use(a, 1, true);
      S.base[1].nr_dsts = 1;
      S.base[1].dst[0] = 20;
      S.base[2].is_async = false;
      S.base[2].cf_pop = 1;
      S.base[3].is_async = false;
      S.base[3].nr_srcs = 1;
      S.base[3].src[0] = 20;
      const unsigned b = value(4, 4, 4, MOVABLE);
      CHECK(lower());
      CHECK(S.placements[a] == 0);
      CHECK(S.placements[b] == 4);
   }
}

int
main(void)
{
   test_alignment();
   test_fixed_base();
   test_completion_preference();
   test_pressure();
   test_against_reference();
   test_many_values();
   test_cf_completions();
   printf("agx3_resource_ir: %u checks, %u failures\n", checks, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
