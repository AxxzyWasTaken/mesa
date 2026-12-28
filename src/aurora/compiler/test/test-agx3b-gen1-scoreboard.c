/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Check the register use of the AGX3B gen1 triangle, AABB and instance push
 * intersector bodies, full and compact, in the bytes the generators emit:
 *
 *  - no instruction reads or writes a register that a load on a scoreboard
 *    slot may still have to fill, and
 *  - no instruction reads a register that nothing has written, or whose last
 *    read discarded it.
 *
 * The op tables are scheduled by hand, so both are easy to break by moving a
 * load, narrowing a wait mask or reusing a register.
 *
 * Every instruction is decoded with the encoding tables and the body is
 * walked over all its paths. What may be true of a register is kept apart for
 * the lanes at each nesting count of the execution mask (cndst and friends),
 * because the two arms of an if run one after the other but in different
 * lanes. A wait counts for all lanes.
 *
 * The walk itself is checked by running it on each full body with every wait
 * ignored, and with every register read discarding: both must be reported.
 */

#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_triangle.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Every body starts with the same 64-byte header. */
#define HEADER    64u
#define BODY_MAX  (HEADER + 16384u)
#define INSTR_MAX 2048u

/* Registers are counted in 16-bit halves. */
#define NUM_HALVES 256u
#define NUM_SLOTS  6u

/* Highest nesting count of the execution mask that is followed. The bodies
 * reach 7. */
#define MAX_NEST 12u

/* What may be true of a register half: a load on slot n + 1 has yet to fill it
 * (bit n), or it holds nothing. */
#define PENDING   BITFIELD_MASK(NUM_SLOTS)
#define UNDEFINED BITFIELD_BIT(NUM_SLOTS)

/* An operand is a block of fields; a source's block starts at its immediate. */
#define SRC_REG     1u
#define SRC_CLASS   8u
#define SRC_SIZE    9u
#define SRC_DISCARD 12u

enum operand_class {
   CLASS_NONE = 0,
   CLASS_IMMEDIATE = 1,
   CLASS_REGISTER = 2,
   CLASS_UNIFORM = 3,
   CLASS_SPECIAL = 7,
};

enum dest_kind {
   DEST_NONE,
   DEST_REG,    /* register, class and size at fields 2, 9 and 10 */
   DEST_SELECT, /* the same from field 3 or 17, or a predicate */
};

/* Where the fields of each instruction the bodies use are. An instruction
 * that is not listed fails the test. */
static const struct op_layout {
   enum agx3_mnemonic name;
   enum dest_kind dest;
   uint8_t wait; /* the first of the six wait fields, 0 for none */
   uint8_t src_count;
   uint8_t src[4];
} op_layouts[] = {
   {AGX3_MN_b, DEST_NONE, 3},
   {AGX3_MN_barrier, DEST_NONE, 16},
   {AGX3_MN_bit_and, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_bit_andc, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_bit_or, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_bit_xor, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_bn, DEST_NONE, 3},
   {AGX3_MN_cbs, DEST_REG, 31, 1, {15}},
   {AGX3_MN_clr, DEST_REG, 0},
   {AGX3_MN_cndef, DEST_NONE, 4},
   {AGX3_MN_cndend, DEST_NONE, 2},
   {AGX3_MN_cndlt, DEST_NONE, 4},
   {AGX3_MN_cndst, DEST_NONE, 4},
   {AGX3_MN_copy, DEST_REG, 30, 1, {15}},
   {AGX3_MN_end, DEST_NONE, 0},
   {AGX3_MN_extract, DEST_REG, 60, 3, {15, 30, 44}},
   {AGX3_MN_f32add, DEST_REG, 52, 2, {17, 34}},
   {AGX3_MN_f32fma, DEST_REG, 97, 3, {17, 34, 51}},
   {AGX3_MN_f32mul, DEST_REG, 80, 2, {17, 34}},
   {AGX3_MN_f32rcp, DEST_REG, 49, 1, {17}},
   {AGX3_MN_f32rint, DEST_REG, 35, 1, {17}},
   {AGX3_MN_flt2int, DEST_REG, 33, 1, {15}},
   {AGX3_MN_fsel, DEST_SELECT, 102, 4, {34, 51, 68, 85}},
   {AGX3_MN_iadd, DEST_REG, 45, 2, {15, 30}},
   {AGX3_MN_icmp, DEST_NONE, 34, 2, {1, 16}},
   {AGX3_MN_imadd, DEST_REG, 60, 3, {15, 30, 45}},
   {AGX3_MN_int2flt, DEST_REG, 33, 1, {17}},
   {AGX3_MN_isel, DEST_SELECT, 98, 4, {34, 49, 64, 81}},
   {AGX3_MN_isub, DEST_REG, 45, 2, {15, 30}},
   {AGX3_MN_lddev, DEST_REG, 60, 2, {15, 30}},
   {AGX3_MN_ldimm, DEST_REG, 17},
   {AGX3_MN_ldscs, DEST_REG, 60, 2, {15, 30}},
   {AGX3_MN_rld, DEST_REG, 0, 1, {15}},
   {AGX3_MN_simdiballot, DEST_REG, 46, 2, {15, 30}},
   {AGX3_MN_simdshftdn, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_simdshftup, DEST_REG, 44, 2, {15, 29}},
   {AGX3_MN_sll, DEST_REG, 60, 3, {15, 30, 44}},
   {AGX3_MN_srl, DEST_REG, 60, 3, {15, 30, 44}},
   {AGX3_MN_stscs, DEST_NONE, 60, 3, {1, 15, 30}},
   {AGX3_MN_update_bvh, DEST_NONE, 2},
};

struct halves {
   uint16_t first;
   uint8_t count;
   bool discard; /* sources only */
};

struct instr {
   enum agx3_mnemonic name;
   unsigned at; /* byte offset in the body, after the header */
   uint8_t wait;
   uint8_t load_slot; /* 1..6 when a load fills dst later, or 0 */
   uint8_t nest;      /* how far cndst, cndlt and cndend move the count */
   unsigned target;   /* branches: the instruction it lands on */
   unsigned src_count;
   struct halves src[4];
   struct halves dst;
};

struct program {
   const char *name;
   unsigned count;
   struct instr instrs[INSTR_MAX];
};

/* What may be true before an instruction, for the lanes at each nesting count
 * of the execution mask. Lanes at count 0 are active. */
struct state {
   /* lanes[0] says some path can have an active lane. Track separately
    * whether any incoming path can have none. */
   bool may_be_empty;
   bool lanes[MAX_NEST + 1]; /* whether a lane may be at this count */
   uint8_t half[MAX_NEST + 1][NUM_HALVES];
};

enum walk_mode {
   WALK_AS_IS,
   WALK_IGNORE_WAITS,
   WALK_DISCARD_ALL,
};

static bool
decode_operand(const char *name, const struct instr *in, uint64_t reg,
               uint64_t class, uint64_t size, struct halves *out)
{
   static const uint8_t halves[] = {1, 1, 2, 4};
   *out = (struct halves){0};
   switch (class) {
   case CLASS_NONE:
   case CLASS_IMMEDIATE:
   case CLASS_UNIFORM:
   case CLASS_SPECIAL:
      return true;
   case CLASS_REGISTER:
      break;
   default:
      fprintf(stderr, "%s: byte %u (%s) has an operand of class %u\n", name,
              in->at, agx3_mnemonic_name(in->name), (unsigned)class);
      return false;
   }
   if (size >= ARRAY_SIZE(halves) || reg + halves[size] > NUM_HALVES) {
      fprintf(stderr, "%s: byte %u (%s) has a bad register operand\n", name,
              in->at, agx3_mnemonic_name(in->name));
      return false;
   }
   out->first = reg;
   out->count = halves[size];
   return true;
}

/* A memory instruction moves one element for each bit of its mask. */
static bool
set_element_count(const char *name, const struct instr *in, uint64_t mask,
                  struct halves *data)
{
   if (!data->count)
      return true;
   const unsigned count = data->count * util_bitcount64(mask);
   if (!mask || data->first + count > NUM_HALVES) {
      fprintf(stderr, "%s: byte %u (%s) has a bad element mask\n", name, in->at,
              agx3_mnemonic_name(in->name));
      return false;
   }
   data->count = count;
   return true;
}

static bool
decode_instr(const char *name, const uint64_t f[AGX3_MAX_FIELDS],
             struct instr *in)
{
   const struct op_layout *layout = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(op_layouts); ++i) {
      if (op_layouts[i].name == in->name)
         layout = &op_layouts[i];
   }
   if (!layout) {
      fprintf(stderr, "%s: byte %u: this test does not know %s\n", name, in->at,
              agx3_mnemonic_name(in->name));
      return false;
   }

   for (unsigned i = 0; layout->wait && i < NUM_SLOTS; ++i) {
      if (f[layout->wait + i])
         in->wait |= BITFIELD_BIT(i);
   }

   in->src_count = layout->src_count;
   for (unsigned i = 0; i < layout->src_count; ++i) {
      const uint64_t *block = &f[layout->src[i]];
      if (!decode_operand(name, in, block[SRC_REG], block[SRC_CLASS],
                          block[SRC_SIZE], &in->src[i]))
         return false;
      in->src[i].discard = block[SRC_DISCARD] != 0;
   }

   if (layout->dest == DEST_REG) {
      if (!decode_operand(name, in, f[2], f[9], f[10], &in->dst))
         return false;
   } else if (layout->dest == DEST_SELECT && f[0] != 2) {
      const unsigned d = f[0] == 1 ? 17 : 3;
      if (!decode_operand(name, in, f[d], f[d + 7], f[d + 8], &in->dst))
         return false;
   }

   switch (in->name) {
   case AGX3_MN_bit_and:
      /* x & 0 does not use x. The compact triangle drains the scoreboard with
       * one. */
      for (unsigned i = 0; i < 2; ++i) {
         const uint64_t *block = &f[layout->src[i]];
         if (block[SRC_CLASS] == CLASS_IMMEDIATE && block[0] == 0)
            in->src[!i].count = 0;
      }
      return true;
   case AGX3_MN_ldscs:
   case AGX3_MN_lddev:
   case AGX3_MN_rld:
      if (f[12] > NUM_SLOTS) {
         fprintf(stderr, "%s: byte %u loads on slot %u\n", name, in->at,
                 (unsigned)f[12]);
         return false;
      }
      in->load_slot = f[12];
      if (in->name == AGX3_MN_rld)
         return true;
      return set_element_count(name, in, f[in->name == AGX3_MN_ldscs ? 68 : 73],
                               &in->dst);
   case AGX3_MN_stscs:
      return set_element_count(name, in, f[68], &in->src[0]);
   case AGX3_MN_sll:
      /* A 32-bit shift by 16 or more does not use the high half. */
      if (in->src[0].count == 2 && f[30 + SRC_CLASS] == CLASS_IMMEDIATE &&
          f[30] >= 16)
         in->src[0].count = 1;
      return true;
   case AGX3_MN_cndst:
   case AGX3_MN_cndlt:
      in->nest = f[12];
      return true;
   case AGX3_MN_cndend:
      in->nest = f[10];
      return true;
   default:
      return true;
   }
}

static bool
is_branch(const struct instr *in)
{
   return in->name == AGX3_MN_b || in->name == AGX3_MN_bn;
}

static bool
decode_program(const char *name, const uint8_t *code, unsigned length,
               struct program *p)
{
   static int64_t lands[INSTR_MAX];
   p->name = name;
   p->count = 0;
   for (unsigned at = 0; at < length;) {
      if (p->count == INSTR_MAX) {
         fprintf(stderr, "%s: more than %u instructions\n", name, INSTR_MAX);
         return false;
      }
      const int n = agx3b_instr_length(code + at, length - at, NULL);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = -1;
      if (n > 0 && (unsigned)n <= length - at)
         form = agx3_decode(&agx3b_table, code + at, n, AGX3_MN_NONE, fields);
      if (form < 0) {
         fprintf(stderr, "%s: no instruction decodes at byte %u\n", name, at);
         return false;
      }
      struct instr *in = &p->instrs[p->count];
      *in = (struct instr){.name = agx3b_table.forms[form].mnemonic, .at = at};
      if (!decode_instr(name, fields, in))
         return false;
      if (is_branch(in))
         lands[p->count] = at + util_mask_sign_extend(fields[0], 48);
      p->count++;
      at += n;
   }

   for (unsigned i = 0; i < p->count; ++i) {
      struct instr *in = &p->instrs[i];
      if (!is_branch(in))
         continue;
      unsigned t = 0;
      while (t < p->count && p->instrs[t].at != lands[i])
         t++;
      if (t == p->count) {
         fprintf(stderr, "%s: the branch at byte %u lands at byte %lld\n", name,
                 in->at, (long long)lands[i]);
         return false;
      }
      in->target = t;
   }
   return true;
}

/* Add the lanes at count src of s to those at count dst of out. */
static bool
merge_lanes(struct state *out, unsigned dst, const struct state *s,
            unsigned src)
{
   if (!s->lanes[src])
      return false;
   bool changed = !out->lanes[dst];
   out->lanes[dst] = true;
   for (unsigned h = 0; h < NUM_HALVES; ++h) {
      changed |= (s->half[src][h] & ~out->half[dst][h]) != 0;
      out->half[dst][h] |= s->half[src][h];
   }
   return changed;
}

struct walk {
   const struct program *p;
   enum walk_mode mode;
   struct state *states;
   bool *dirty;
   bool *reported;
   unsigned problems;
};

static void
flow_to(struct walk *w, unsigned to, const struct state *s)
{
   if (to >= w->p->count)
      return;
   if (s->may_be_empty && !w->states[to].may_be_empty) {
      w->states[to].may_be_empty = true;
      w->dirty[to] = true;
   }
   for (unsigned c = 0; c <= MAX_NEST; ++c) {
      if (merge_lanes(&w->states[to], c, s, c))
         w->dirty[to] = true;
   }
}

static void
problem(struct walk *w, unsigned i, const char *verb, unsigned half,
        uint8_t state)
{
   if (w->reported[i])
      return;
   w->reported[i] = true;
   w->problems++;
   if (w->mode != WALK_AS_IS)
      return;
   const struct instr *in = &w->p->instrs[i];
   fprintf(stderr, "%s: instruction %u, byte %u (%s) %s h%u, ", w->p->name, i,
           in->at, agx3_mnemonic_name(in->name), verb, half);
   if (state & PENDING)
      fprintf(stderr, "which a load on slot %u may still have to fill\n",
              ffs(state & PENDING));
   else
      fprintf(stderr, "which may hold nothing\n");
}

static void
access_registers(struct walk *w, unsigned i, uint8_t half[NUM_HALVES])
{
   const struct instr *in = &w->p->instrs[i];
   for (unsigned s = 0; s < in->src_count; ++s) {
      for (unsigned k = 0; k < in->src[s].count; ++k) {
         const unsigned h = in->src[s].first + k;
         if (half[h])
            problem(w, i, "reads", h, half[h]);
      }
   }
   for (unsigned s = 0; s < in->src_count; ++s) {
      for (unsigned k = 0; k < in->src[s].count; ++k) {
         if (in->src[s].discard || w->mode == WALK_DISCARD_ALL)
            half[in->src[s].first + k] |= UNDEFINED;
      }
   }
   for (unsigned k = 0; k < in->dst.count; ++k) {
      const unsigned h = in->dst.first + k;
      if (half[h] & PENDING)
         problem(w, i, "writes", h, half[h]);
      half[h] = in->load_slot ? BITFIELD_BIT(in->load_slot - 1) : 0;
   }
}

/* Move the lanes at each nesting count as the instruction may move them. */
static bool
move_lanes(const struct instr *in, const struct state *s, struct state *out)
{
   memset(out, 0, sizeof(*out));
   /* Conservatively forget non-emptiness when the mask changes. */
   out->may_be_empty = true;
   for (unsigned c = 0; c <= MAX_NEST; ++c) {
      if (!s->lanes[c])
         continue;
      unsigned to = c;
      bool may_stay_active = false;
      switch (in->name) {
      case AGX3_MN_cndst: /* an if: lanes that fail it stop */
         to = c + in->nest;
         may_stay_active = c == 0;
         break;
      case AGX3_MN_cndlt: /* the end of a loop: lanes that pass it go on */
         to = MAX2(c, in->nest);
         may_stay_active = c < in->nest;
         break;
      case AGX3_MN_cndef: /* an else */
         to = c == 0 ? 1 : c == 1 ? 0 : c;
         break;
      case AGX3_MN_cndend:
         to = c > in->nest ? c - in->nest : 0;
         break;
      default:
         UNREACHABLE("not an execution mask instruction");
      }
      if (to > MAX_NEST)
         return false;
      merge_lanes(out, to, s, c);
      if (may_stay_active)
         merge_lanes(out, 0, s, c);
   }
   return true;
}

/* The number of instructions that may misuse a register, or -1. */
static int
walk_program(const struct program *p, enum walk_mode mode)
{
   struct walk w = {
      .p = p,
      .mode = mode,
      .states = calloc(p->count, sizeof(struct state)),
      .dirty = calloc(p->count, sizeof(bool)),
      .reported = calloc(p->count, sizeof(bool)),
   };
   static struct state s, moved;
   int result = -1;
   if (!w.states || !w.dirty || !w.reported) {
      fprintf(stderr, "%s: out of memory\n", p->name);
      goto out;
   }

   /* All lanes start active with no register written. */
   memset(&s, 0, sizeof(s));
   s.lanes[0] = true;
   memset(s.half[0], UNDEFINED, NUM_HALVES);
   flow_to(&w, 0, &s);

   for (unsigned i = 0; i < p->count;) {
      if (!w.dirty[i]) {
         i++;
         continue;
      }
      w.dirty[i] = false;
      const struct instr *in = &p->instrs[i];
      s = w.states[i];
      if (mode != WALK_IGNORE_WAITS) {
         for (unsigned c = 0; c <= MAX_NEST; ++c) {
            for (unsigned h = 0; h < NUM_HALVES; ++h)
               s.half[c][h] &= ~in->wait;
         }
      }

      unsigned next = i + 1;
      switch (in->name) {
      case AGX3_MN_end:
         /* The out-of-line triangle edge tests follow end in memory. */
         break;
      case AGX3_MN_b:
      case AGX3_MN_bn: {
         /* b branches when a lane is active, bn when none is. */
         const bool b = in->name == AGX3_MN_b;
         /* A taken b proves a nonempty mask until the next mask op.
          * In particular, a straight-line edge test entered by b cannot
          * fall through its return b into a different edge test. */
         const bool may_be_empty = s.may_be_empty;
         if (s.lanes[0]) {
            s.may_be_empty = false;
            flow_to(&w, b ? in->target : i + 1, &s);
         }
         if (may_be_empty) {
            s.may_be_empty = true;
            s.lanes[0] = false;
            flow_to(&w, b ? i + 1 : in->target, &s);
         }
         next = MIN2(next, in->target);
         break;
      }
      case AGX3_MN_cndst:
      case AGX3_MN_cndef:
      case AGX3_MN_cndlt:
      case AGX3_MN_cndend:
         if (!move_lanes(in, &s, &moved)) {
            fprintf(stderr, "%s: byte %u nests deeper than %u\n", p->name,
                    in->at, MAX_NEST);
            goto out;
         }
         flow_to(&w, i + 1, &moved);
         break;
      default:
         if (s.lanes[0])
            access_registers(&w, i, s.half[0]);
         flow_to(&w, i + 1, &s);
         break;
      }
      i = next;
   }
   result = w.problems;

out:
   free(w.states);
   free(w.dirty);
   free(w.reported);
   return result;
}

static const struct {
   const char *name;
   bool (*generate)(uint8_t *out, size_t capacity, size_t *length);
   bool full;
} bodies[] = {
   {"triangle", agx3_rt_gen1_triangle_body_generate, true},
   {"compact triangle", agx3b_rt_gen1_compact_triangle_body_generate},
   {"aabb", agx3_rt_gen1_aabb_body_generate, true},
   {"compact aabb", agx3b_rt_gen1_compact_aabb_body_generate},
   {"instance push", agx3_rt_gen1_instance_push_body_generate, true},
   {"compact instance push", agx3b_rt_gen1_compact_instance_push_body_generate},
};

int
main(void)
{
   static uint8_t body[BODY_MAX];
   static struct program program;
   bool ok = true;

   for (unsigned b = 0; b < ARRAY_SIZE(bodies); ++b) {
      const char *name = bodies[b].name;
      size_t length = 0;
      if (!bodies[b].generate(body, sizeof(body), &length) ||
          length <= HEADER || length > sizeof(body)) {
         fprintf(stderr, "%s: the body does not generate\n", name);
         ok = false;
         continue;
      }
      if (!decode_program(name, body + HEADER, length - HEADER, &program)) {
         ok = false;
         continue;
      }

      const int problems = walk_program(&program, WALK_AS_IS);
      if (problems != 0) {
         ok = false;
         continue;
      }
      if (bodies[b].full) {
         const int waits = walk_program(&program, WALK_IGNORE_WAITS);
         const int discards = walk_program(&program, WALK_DISCARD_ALL);
         if (waits <= 0 || discards <= 0) {
            fprintf(stderr,
                    "%s: the walk reports %d instructions without waits and "
                    "%d with every read discarding, expected some of both\n",
                    name, waits, discards);
            ok = false;
            continue;
         }
      }
      printf("%s: %u instructions: OK\n", name, program.count);
   }

   puts(ok ? "agx3b_gen1_scoreboard: PASS" : "agx3b_gen1_scoreboard: FAIL");
   return ok ? 0 : 1;
}
