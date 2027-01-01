/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Check each AGX3B compact (88 B/thread, Profile 1) gen1 intersector body
 * against the full body it is cut from, instruction by instruction.
 *
 * The expected compact body is worked out here from the full body and the
 * op tables, not from the generators' own skip lists: drop the instructions
 * of the ops listed below, move the immediate SCS offsets listed below down
 * past the omitted [1792, 7040) region, and point every branch back at the
 * instruction it reached in the full body. test-agx3b-compact-rq.c compares
 * only lengths, which let mesa#2924's bug through: the compact triangle body
 * had also dropped the leaf-action arm, ops 449..456, that updates the hit
 * word.
 *
 * Every check reports and fails on its own, so the test still checks in
 * -Db_ndebug=true builds.
 */

#include "agx3_alu_core.h"
#include "agx3_binder.h"
#include "agx3_cf_core.h"
#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_aabb_ops.h"
#include "agx3_rt_gen1_clique.h"
#include "agx3_rt_gen1_clique_ops.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_instance_push_ops.h"
#include "agx3_rt_gen1_triangle.h"
#include "agx3_rt_gen1_triangle_ops.h"
#include "aurora/isa/disasm.h"
#include "util/macros.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define ENC AGX_ISA_ENCODING_AGX3B

/* Every body starts with the same 64-byte header. */
#define HEADER     64u
#define BODY_MAX   (HEADER + 16384u)
#define INSTR_MAX  8192u
#define REBASE_MAX  16u
#define REPLACE_MAX 4u

/* Field 71 of ldscs/stscs is the immediate SCS byte offset. */
#define SCS_OFFSET_FIELD 71u

/* The compact layout leaves out the full layout's candidate control and
 * queue region [1792, 7040), so the SCS offsets above it that a compact
 * body still uses move down by its size. */
#define OMITTED_REGION_SIZE 5248u

struct op_range {
   unsigned first, last; /* inclusive */
};

struct op_replace {
   unsigned op;
   uint8_t bytes[16];
   uint8_t len;
};

struct compact_spec {
   const char *name;
   /* Ops of the full program that the compact body leaves out. */
   const struct op_range *omit;
   unsigned omit_count;
   /* Ops of the full program replaced by a different instruction in the
    * compact body (e.g., triangle op 424 draining scoreboards). */
   const struct op_replace *replace;
   unsigned replace_count;
   /* Immediate SCS offsets that move down by OMITTED_REGION_SIZE. Each one
    * must occur in an op the compact body keeps. */
   const unsigned *rebase;
   unsigned rebase_count;
};

struct instrs {
   unsigned count;
   unsigned start[INSTR_MAX + 1]; /* start[count] is the body length */
};

static uint8_t branch_template[2][AGX3_CF_MAX_LENGTH];

static bool PRINTFLIKE(2, 3)
fail(const char *name, const char *format, ...)
{
   va_list args;
   va_start(args, format);
   fprintf(stderr, "%s: ", name);
   vfprintf(stderr, format, args);
   fputc('\n', stderr);
   va_end(args);
   return false;
}

static void
print_bytes(const char *label, const uint8_t *bytes, unsigned count)
{
   fprintf(stderr, "  %-8s", label);
   for (unsigned i = 0; i < count; ++i)
      fprintf(stderr, " %02x", bytes[i]);
   fputc('\n', stderr);
}

static unsigned
instr_size(const struct instrs *in, unsigned k)
{
   return in->start[k + 1] - in->start[k];
}

static bool
split(const char *name, const uint8_t *code, unsigned length,
      struct instrs *out)
{
   out->count = 0;
   for (unsigned at = 0; at < length;) {
      if (out->count == INSTR_MAX)
         return fail(name, "more than %u instructions", INSTR_MAX);
      const signed n = agx3b_instr_length(code + at, length - at, NULL);
      if (n <= 0 || (unsigned)n > length - at)
         return fail(name, "no instruction decodes at byte %u", at);
      out->start[out->count++] = at;
      at += (unsigned)n;
   }
   out->start[out->count] = length;
   return true;
}

/* The branch the generators emit (agx3_cf_branch()), with displacement d. */
static bool
make_branch(bool bn, int64_t d, uint8_t out[AGX3_CF_BRANCH_LENGTH])
{
   memcpy(out, branch_template[bn], AGX3_CF_BRANCH_LENGTH);
   return agx3_cf_patch_branch(ENC, bn, out, d);
}

/* The instruction that the branch at instruction k lands on (in->count for
 * the end of the body), or -1 when instruction k is not such a branch. */
static int
branch_target(const uint8_t *code, const struct instrs *in, unsigned k, bool bn)
{
   /* AGX3B displacements start at bit 25. */
   if (instr_size(in, k) != AGX3_CF_BRANCH_LENGTH ||
       memcmp(code + in->start[k], branch_template[bn], 3))
      return -1;
   for (unsigned t = 0; t <= in->count; ++t) {
      uint8_t branch[AGX3_CF_BRANCH_LENGTH];
      if (make_branch(bn, (int64_t)in->start[t] - (int64_t)in->start[k],
                      branch) &&
          !memcmp(branch, code + in->start[k], AGX3_CF_BRANCH_LENGTH))
         return (int)t;
   }
   return -1;
}

static bool
op_matches(const uint8_t *code, const struct instrs *in, const int *target,
           unsigned k, const struct agx3_rt_gen1_native_op *op)
{
   if (instr_size(in, k) != op->size)
      return false;
   if (op->target != UINT32_MAX)
      return target[k] >= 0;
   uint8_t bytes[16], n = 0;
   return agx3_bind_compose(ENC, op->name, op->ep, op->fields, op->nfields,
                            NULL, 0, bytes, &n) &&
          n == op->size && !memcmp(bytes, code + in->start[k], n);
}

static bool
omitted(const struct compact_spec *spec, unsigned j)
{
   for (unsigned i = 0; i < spec->omit_count; ++i) {
      if (j >= spec->omit[i].first && j <= spec->omit[i].last)
         return true;
   }
   return false;
}

static int
replace_index(const struct compact_spec *spec, int op)
{
   if (op < 0)
      return -1;
   for (unsigned i = 0; i < spec->replace_count; ++i) {
      if (spec->replace[i].op == (unsigned)op)
         return (int)i;
   }
   return -1;
}

/* The index in spec->rebase of the SCS offset op moves, or -1. */
static int
rebase_index(const struct compact_spec *spec,
             const struct agx3_rt_gen1_native_op *op)
{
   if (op->name != AGX3_MN_ldscs && op->name != AGX3_MN_stscs)
      return -1;
   for (unsigned f = 0; f < op->nfields; ++f) {
      if (op->fields[f].field != SCS_OFFSET_FIELD)
         continue;
      for (unsigned r = 0; r < spec->rebase_count; ++r) {
         if (op->fields[f].value == spec->rebase[r])
            return (int)r;
      }
   }
   return -1;
}


struct triangle_injected_slot {
   const char *label;
   unsigned k;
};

static bool
instr_bytes_match(const char *name, const char *label, const uint8_t *code,
                  const struct instrs *fi, unsigned k, const uint8_t *want,
                  unsigned want_len, const char *want_mn_prefix, bool quiet)
{
   const unsigned got_len = instr_size(fi, k);
   const uint8_t *got = code + fi->start[k];
   const char *disp = NULL;
   const signed dec_len = agx3b_instr_length(got, got_len, &disp);
   if (got_len != want_len || memcmp(got, want, want_len) != 0 ||
       dec_len != (signed)want_len ||
       (want_mn_prefix && (!disp || strncmp(disp, want_mn_prefix, strlen(want_mn_prefix)) != 0))) {
      if (!quiet) {
         fail(name, "injected %s at instr %u encoding mismatch (got disp=%s)",
              label, k, disp ? disp : "<null>");
         print_bytes("expected", want, want_len);
         print_bytes("got", got, got_len);
      }
      return false;
   }
   return true;
}

static bool
verify_triangle_injected_ops(const char *name, const uint8_t *code,
                             const struct instrs *fi, const int *target,
                             const bool *bn, const int *k_of_op, bool quiet,
                             struct triangle_injected_slot out_slots[12])
{
   const int k156 = k_of_op[156], k260 = k_of_op[260], k297 = k_of_op[297];
   const int k415 = k_of_op[415], k425 = k_of_op[425], k428 = k_of_op[428];
   const int k429 = k_of_op[429], k443 = k_of_op[443], k449 = k_of_op[449];
   const int k450 = k_of_op[450], k454 = k_of_op[454], k459 = k_of_op[459];
   if (k156 < 0 || k260 < 0 || k297 < 0 || k415 < 0 || k425 < 0 || k428 < 0 ||
       k429 < 0 || k443 < 4 || k449 < 0 || k450 < 0 || k454 < 0 || k459 < 0)
      return quiet ? false : fail(name, "missing anchor op for triangle guard check");

   const struct triangle_injected_slot slots[12] = {
      {"clr16 r96 (after op 156)", (unsigned)(k156 + 1)},
      {"ldimm16 r96=1 (after op 415)", (unsigned)(k415 + 1)},
      {"simdiballot r98,(r96==1) (op 428+1)", (unsigned)(k428 + 1)},
      {"non-opaque join b -> op 429 (op 428+2)", (unsigned)(k428 + 2)},
      {"opaque pad cndend 1 (op 428+3)", (unsigned)(k428 + 3)},
      {"opaque pad clr32 r98 (op 428+4)", (unsigned)(k428 + 4)},
      {"qcheck band r98,r98(discard),r4(none) (op 443-4)", (unsigned)(k443 - 4)},
      {"qcheck icmp.ugt r98,0 (op 443-3)", (unsigned)(k443 - 3)},
      {"qcheck cndst 0,false,1 (op 443-2)", (unsigned)(k443 - 2)},
      {"qcheck skip bn -> op 450 (op 443-1)", (unsigned)(k443 - 1)},
      {"qcheck close cndend 1 (after op 449)", (unsigned)(k449 + 1)},
      {"hitword skip bn -> op 459 (after op 454)", (unsigned)(k454 + 1)},
   };
   if (out_slots)
      memcpy(out_slots, slots, sizeof(slots));

   uint8_t want[16];
   uint8_t n = 0;

   /* [0] clr16 r96 after op 156 */
   {
      const struct agx3_field_kv f[] = {{2, 96}, {9, 2}, {10, 1}};
      if (!agx3_bind_compose(ENC, AGX3_MN_clr, 0, f, ARRAY_SIZE(f), NULL, 0, want, &n) ||
          !instr_bytes_match(name, slots[0].label, code, fi, slots[0].k, want, n, "clr", quiet))
         return false;
   }
   /* [1] ldimm16 r96 = 1 after op 415 */
   {
      const struct agx3_field_kv f[] = {{2, 96}, {9, 2}, {10, 1}, {14, 1}};
      if (!agx3_bind_compose(ENC, AGX3_MN_ldimm, 1, f, ARRAY_SIZE(f), NULL, 0, want, &n) ||
          !instr_bytes_match(name, slots[1].label, code, fi, slots[1].k, want, n, "ldimm", quiet))
         return false;
   }
   /* [2] simdiballot r98, (r96 == 1) after op 428 */
   {
      const struct agx3_field_kv f[] = {
         {2, 98}, {9, 2}, {10, 2}, {16, 96}, {23, 2}, {24, 1},
         {27, 1}, {30, 1}, {38, 1}, {39, 1},
      };
      if (!agx3_bind_compose(ENC, AGX3_MN_simdiballot, 0, f, ARRAY_SIZE(f), NULL, 0, want, &n) ||
          !instr_bytes_match(name, slots[2].label, code, fi, slots[2].k, want, n, "simdiballot", quiet))
         return false;
   }
   /* [3] non-opaque join b -> op 429 */
   {
      const int64_t disp = (int64_t)fi->start[k429] - (int64_t)fi->start[slots[3].k];
      if (bn[slots[3].k] || target[slots[3].k] != k429 ||
          !make_branch(false, disp, want) ||
          !instr_bytes_match(name, slots[3].label, code, fi, slots[3].k, want,
                             AGX3_CF_BRANCH_LENGTH, "b", quiet))
         return quiet ? false : fail(name, "non-opaque join b should land on op 429");
   }
   /* [4] opaque pad cndend 1 (target of op 260) */
   {
      if (!agx3_cf_cndend(ENC, 1, want, &n) ||
          !instr_bytes_match(name, slots[4].label, code, fi, slots[4].k, want, n, "cndend", quiet))
         return false;
   }
   /* [5] opaque pad clr32 r98 */
   {
      const struct agx3_field_kv f[] = {{2, 98}, {9, 2}, {10, 2}};
      if (!agx3_bind_compose(ENC, AGX3_MN_clr, 0, f, ARRAY_SIZE(f), NULL, 0, want, &n) ||
          !instr_bytes_match(name, slots[5].label, code, fi, slots[5].k, want, n, "clr", quiet))
         return false;
   }
   /* [6] qcheck band r98, r98(discard), r4(none) — r4 must NOT be discarded */
   {
      const uint16_t src[2] = {98, 4};
      const enum agx3_alu_hint hints[2] = {AGX3_ALU_HINT_DISCARD, AGX3_ALU_HINT_NONE};
      if (!agx3_alu_bit_reg(ENC, AGX3_ALU_BAND, 98, src, hints, 0, want, &n) ||
          !instr_bytes_match(name, slots[6].label, code, fi, slots[6].k, want, n, "bit_and", quiet))
         return false;
   }
   /* [7] qcheck icmp.ugt r98, 0 */
   {
      if (!agx3_cf_icmp_imm_wait(ENC, AGX3_CF_ICOND_UGT, 0, 98, 0, 0, want, &n) ||
          !instr_bytes_match(name, slots[7].label, code, fi, slots[7].k, want, n, "icmp", quiet))
         return false;
   }
   /* [8] qcheck cndst 0, false, 1 */
   {
      if (!agx3_cf_cndst(ENC, 0, false, 1, want, &n) ||
          !instr_bytes_match(name, slots[8].label, code, fi, slots[8].k, want, n, "cndst", quiet))
         return false;
   }
   /* [9] qcheck skip bn -> op 450 */
   {
      const int64_t disp = (int64_t)fi->start[k450] - (int64_t)fi->start[slots[9].k];
      if (!bn[slots[9].k] || target[slots[9].k] != k450 ||
          !make_branch(true, disp, want) ||
          !instr_bytes_match(name, slots[9].label, code, fi, slots[9].k, want,
                             AGX3_CF_BRANCH_LENGTH, "bn", quiet))
         return quiet ? false : fail(name, "candidate-queue guard bn should land on op 450");
   }
   /* [10] qcheck close cndend 1 after op 449 */
   {
      if (!agx3_cf_cndend(ENC, 1, want, &n) ||
          !instr_bytes_match(name, slots[10].label, code, fi, slots[10].k, want, n, "cndend", quiet))
         return false;
   }
   /* [11] hitword skip bn -> op 459 after op 454 */
   {
      const int64_t disp = (int64_t)fi->start[k459] - (int64_t)fi->start[slots[11].k];
      if (!bn[slots[11].k] || target[slots[11].k] != k459 ||
          !make_branch(true, disp, want) ||
          !instr_bytes_match(name, slots[11].label, code, fi, slots[11].k, want,
                             AGX3_CF_BRANCH_LENGTH, "bn", quiet))
         return quiet ? false : fail(name, "hitword skip bn should land on op 459");
   }

   /* Verify existing branch fixups around the injected guard ops. */
   if (target[k260] != (int)slots[4].k)
      return quiet ? false : fail(name, "op 260 should land on opaque cndend pad");
   if (target[k425] != k297)
      return quiet ? false : fail(name, "op 425 loop branch should land on op 297");

   return true;
}

static bool
check_triangle_guard_mutations(void)
{
   static uint8_t full[BODY_MAX], mutated[BODY_MAX];
   static struct instrs fi;
   static int target[INSTR_MAX], k_of_op[1024];
   static bool bn[INSTR_MAX];
   size_t full_length = 0;

   if (!agx3_rt_gen1_triangle_body_generate(full, sizeof(full), &full_length))
      return fail("triangle-guard-mut", "full body does not generate");
   const uint8_t *code = full + HEADER;
   const size_t code_len = full_length - HEADER;
   if (!split("triangle-guard-mut", code, code_len, &fi))
      return false;
   for (unsigned k = 0; k < fi.count; ++k) {
      target[k] = branch_target(code, &fi, k, true);
      bn[k] = target[k] >= 0;
      if (!bn[k])
         target[k] = branch_target(code, &fi, k, false);
   }
   const unsigned count = ARRAY_SIZE(agx3_rt_gen1_triangle_ops);
   for (unsigned j = 0; j < count; ++j)
      k_of_op[j] = -1;
   unsigned k = 0;
   for (unsigned j = 0; j < count; ++j) {
      if ((j >= 65 && j < 101) || (j >= 120 && j < 156))
         continue;
      if (j == 443)
         k += 4;
      k_of_op[j] = (int)k++;
      if (j == 156 || j == 415 || j == 449 || j == 454)
         k++;
      else if (j == 428)
         k += 4;
   }

   struct triangle_injected_slot slots[12];
   if (!verify_triangle_injected_ops("triangle-guard-mut", code, &fi, target,
                                     bn, k_of_op, false, slots))
      return false;

   /* Negative test 1: mutating any byte of each of the 12 injected instructions
    * must be rejected by verify_triangle_injected_ops(). */
   for (unsigned s = 0; s < ARRAY_SIZE(slots); ++s) {
      memcpy(mutated, code, code_len);
      const unsigned off = fi.start[slots[s].k];
      const unsigned len = instr_size(&fi, slots[s].k);
      mutated[off + len - 1] ^= 0x01u;
      if (verify_triangle_injected_ops("triangle-guard-mut", mutated, &fi,
                                       target, bn, k_of_op, true, NULL))
         return fail("triangle-guard-mut",
                     "failed to reject byte mutation of %s", slots[s].label);
   }

   /* Negative test 2: semantic encoding mutations that keep valid AGX3B
    * instructions (wrong register, wrong immediate, discarding live r4, wrong
    * cndend depth, wrong branch target/kind) must all be rejected. */
   struct {
      unsigned slot_idx;
      const char *desc;
      uint8_t bad[16];
      uint8_t len;
   } sem[7] = {
      {.slot_idx = 0, .desc = "clr16 wrong reg r97"},
      {.slot_idx = 1, .desc = "ldimm16 wrong imm 0"},
      {.slot_idx = 2, .desc = "simdiballot wrong src r97"},
      {.slot_idx = 4, .desc = "opaque pad cndend depth 2"},
      {.slot_idx = 6, .desc = "qcheck band discards live r4"},
      {.slot_idx = 8, .desc = "qcheck cndst depth 2"},
      {.slot_idx = 10, .desc = "qcheck close cndend depth 2"},
   };
   {
      const struct agx3_field_kv f0[] = {{2, 97}, {9, 2}, {10, 1}};
      const struct agx3_field_kv f1[] = {{2, 96}, {9, 2}, {10, 1}, {14, 0}};
      const struct agx3_field_kv f2[] = {
         {2, 98}, {9, 2}, {10, 2}, {16, 97}, {23, 2}, {24, 1},
         {27, 1}, {30, 1}, {38, 1}, {39, 1},
      };
      const uint16_t src6[2] = {98, 4};
      const enum agx3_alu_hint bad_hints6[2] = {AGX3_ALU_HINT_DISCARD,
                                                AGX3_ALU_HINT_DISCARD};
      if (!agx3_bind_compose(ENC, AGX3_MN_clr, 0, f0, ARRAY_SIZE(f0), NULL, 0, sem[0].bad, &sem[0].len) ||
          !agx3_bind_compose(ENC, AGX3_MN_ldimm, 1, f1, ARRAY_SIZE(f1), NULL, 0, sem[1].bad, &sem[1].len) ||
          !agx3_bind_compose(ENC, AGX3_MN_simdiballot, 0, f2, ARRAY_SIZE(f2), NULL, 0, sem[2].bad, &sem[2].len) ||
          !agx3_cf_cndend(ENC, 2, sem[3].bad, &sem[3].len) ||
          !agx3_alu_bit_reg(ENC, AGX3_ALU_BAND, 98, src6, bad_hints6, 0, sem[4].bad, &sem[4].len) ||
          !agx3_cf_cndst(ENC, 0, false, 2, sem[5].bad, &sem[5].len) ||
          !agx3_cf_cndend(ENC, 2, sem[6].bad, &sem[6].len))
         return fail("triangle-guard-mut", "failed to compose semantic mutation");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(sem); ++i) {
      const unsigned kslot = slots[sem[i].slot_idx].k;
      if (sem[i].len != instr_size(&fi, kslot))
         return fail("triangle-guard-mut", "length mismatch on semantic mutation %s", sem[i].desc);
      memcpy(mutated, code, code_len);
      memcpy(mutated + fi.start[kslot], sem[i].bad, sem[i].len);
      if (verify_triangle_injected_ops("triangle-guard-mut", mutated, &fi,
                                       target, bn, k_of_op, true, NULL))
         return fail("triangle-guard-mut",
                     "failed to reject semantic mutation: %s", sem[i].desc);
   }

   /* Negative test 3: swapping branch kind (b <-> bn) or target on the 3
    * injected branches (slots 3, 9, 11) must be rejected. */
   const unsigned branch_slots[3] = {3, 9, 11};
   for (unsigned i = 0; i < ARRAY_SIZE(branch_slots); ++i) {
      const unsigned kslot = slots[branch_slots[i]].k;
      bool bad_bn[INSTR_MAX];
      memcpy(bad_bn, bn, sizeof(bad_bn));
      bad_bn[kslot] = !bad_bn[kslot];
      if (verify_triangle_injected_ops("triangle-guard-mut", code, &fi,
                                       target, bad_bn, k_of_op, true, NULL))
         return fail("triangle-guard-mut",
                     "failed to reject branch kind flip on %s",
                     slots[branch_slots[i]].label);
      int bad_target[INSTR_MAX];
      memcpy(bad_target, target, sizeof(bad_target));
      bad_target[kslot] = target[kslot] + 1;
      if (verify_triangle_injected_ops("triangle-guard-mut", code, &fi,
                                       bad_target, bn, k_of_op, true, NULL))
         return fail("triangle-guard-mut",
                     "failed to reject branch target shift on %s",
                     slots[branch_slots[i]].label);
   }

   printf("triangle guard encodings + 25 negative mutations: OK\n");
   return true;
}

static bool
check_compact_body(const struct compact_spec *spec,
                   const struct agx3_rt_gen1_native_op *ops, unsigned count,
                   const uint8_t *full, size_t full_length,
                   const uint8_t *compact, size_t compact_length)
{
   static struct instrs fi, ci;
   static int op_of[INSTR_MAX], target[INSTR_MAX];
   static bool keep[INSTR_MAX], bn[INSTR_MAX];
   static unsigned at[INSTR_MAX + 1];
   static uint8_t expect[BODY_MAX];
   const char *name = spec->name;

   if (spec->rebase_count > REBASE_MAX)
      return fail(name, "more than %u SCS offsets to move", REBASE_MAX);
   if (spec->replace_count > REPLACE_MAX)
      return fail(name, "more than %u ops to replace", REPLACE_MAX);
   for (unsigned i = 0; i < spec->omit_count; ++i) {
      if (spec->omit[i].first > spec->omit[i].last ||
          spec->omit[i].last >= count)
         return fail(name, "bad omitted op range %u..%u", spec->omit[i].first,
                     spec->omit[i].last);
   }
   if (full_length < HEADER || compact_length < HEADER ||
       full_length > BODY_MAX || compact_length > BODY_MAX)
      return fail(name, "body lengths %zu and %zu out of range", full_length,
                  compact_length);
   if (memcmp(full, compact, HEADER))
      return fail(name, "the 64-byte headers differ");

   const uint8_t *code = full + HEADER;
   if (!split(name, code, full_length - HEADER, &fi) ||
       !split(name, compact + HEADER, compact_length - HEADER, &ci))
      return false;

   for (unsigned k = 0; k < fi.count; ++k) {
      op_of[k] = -1;
      target[k] = branch_target(code, &fi, k, true);
      bn[k] = target[k] >= 0;
      if (!bn[k])
         target[k] = branch_target(code, &fi, k, false);
   }

   unsigned hi = fi.count;
   static bool force_omit[INSTR_MAX];
   memset(force_omit, 0, fi.count * sizeof(force_omit[0]));
   unsigned omitted_ops = 0, placed_omitted_ops = 0, unplaced_omitted_ops = 0;
   for (unsigned j = 0; j < count; ++j)
      omitted_ops += omitted(spec, j);

   if (ops == agx3_rt_gen1_triangle_ops) {
      /* Removing ops 65..100 and 120..155 puts the second guard at 83.
       * Both b instructions must reach the starts of the two straight-line
       * tests after end, and each must return to its own cndend. The full
       * triangle body also injects 11 candidate-queue fast-path guard ops
       * (omitted in compact) plus 1 hitword skip branch after op 454 (kept
       * in both full and compact). */
      const unsigned a = 64, b = 119 - (101 - 65);
      hi = count - (101 - 65) - (156 - 120) + 12;
      if (hi >= fi.count || bn[a] || bn[b] || target[a] != (int)hi ||
          target[b] <= (int)hi + 1 || target[b] >= (int)fi.count - 1)
         return fail(name, "bad exact edge entry");
      const unsigned back_a = target[b] - 1, back_b = fi.count - 1;
      if (bn[back_a] || bn[back_b] || target[back_a] != (int)a + 1 ||
          target[back_b] != (int)b + 1)
         return fail(name, "bad exact edge return");
      /* Each block must contain its original arithmetic, in order, among
       * the injected ownership checks. This also catches swapped blocks. */
      for (unsigned tri = 0; tri < 2; ++tri) {
         unsigned j = tri ? 120 : 65;
         const unsigned end = tri ? 156 : 101;
         const unsigned back = tri ? back_b : back_a;
         for (unsigned k = tri ? back_a + 1 : hi; k < back; ++k) {
            if (target[k] >= 0)
               return fail(name, "branch in exact edge test at %u", k);
            if (j < end && op_matches(code, &fi, target, k, &ops[j]))
               ++j;
         }
         if (j != end)
            return fail(name, "missing exact edge op %u", j);
      }

      /* Walk the main path [0, hi) in order, placing every non-outlined op
       * and verifying the exact positions and branch targets of the injected
       * candidate-queue guard and hitword skip branch. */
      static int k_of_op[1024];
      for (unsigned j = 0; j < count; ++j)
         k_of_op[j] = -1;
      unsigned k = 0;
      for (unsigned j = 0; j < count; ++j) {
         if ((j >= 65 && j < 101) || (j >= 120 && j < 156))
            continue;
         if (j == 443) {
            /* 4-op candidate-queue guard before op 443 (full only). */
            if (k + 4 > hi || !bn[k + 3])
               return fail(name, "bad candidate-queue guard before op 443");
            for (unsigned g = 0; g < 4; ++g)
               force_omit[k + g] = true;
            k += 4;
         }
         if (k >= hi)
            return fail(name, "ran out of full instructions at op %u", j);
         /* op 425 is a backward b whose displacement shifts for op 415+1. */
         bool match = (j == 425) ? (!bn[k] && target[k] >= 0)
                                 : op_matches(code, &fi, target, k, &ops[j]);
         if (!match)
            return fail(name, "full instruction %u did not match op %u", k, j);
         op_of[k] = (int)j;
         k_of_op[j] = (int)k;
         k++;
         if (j == 156 || j == 415 || j == 449) {
            if (k >= hi)
               return fail(name, "missing full-only guard op after op %u", j);
            force_omit[k++] = true;
         } else if (j == 428) {
            /* 4-op ballot + join b + opaque cndend + clr32 (full only). */
            if (k + 4 > hi || bn[k + 1] || target[k + 1] < 0)
               return fail(name, "bad non-opaque/opaque join pad after op 428");
            for (unsigned g = 0; g < 4; ++g)
               force_omit[k + g] = true;
            k += 4;
         } else if (j == 454) {
            /* hitword skip bn -> op 459 (kept in both full and compact). */
            if (k >= hi || !bn[k] || target[k] < 0)
               return fail(name, "missing hitword skip bn after op 454");
            k++;
         }
      }
      if (k != hi)
         return fail(name, "triangle main path ended at %u, expected %u", k, hi);

      /* Verify exact per-instruction encodings and branch targets for all 12
       * injected guard/skip instructions, then re-aim op 260 to op 428 for
       * compact body comparison (full body aims op 260 at the opaque pad). */
      if (!verify_triangle_injected_ops(name, code, &fi, target, bn, k_of_op,
                                        false, NULL))
         return false;
      target[k_of_op[260]] = k_of_op[428];

      for (unsigned i = 0; i < fi.count; ++i) {
         keep[i] = force_omit[i] ? false
                                 : (op_of[i] < 0 ? true : !omitted(spec, op_of[i]));
         placed_omitted_ops += op_of[i] >= 0 && !keep[i];
      }
   } else {
      /* Place the table's ops from both ends of the main path. The AABB's
       * injected rules stay unplaced. */
      unsigned lo_op = 0, lo = 0;
      while (lo_op < count && lo < hi &&
             op_matches(code, &fi, target, lo, &ops[lo_op])) {
         op_of[lo] = (int)lo_op;
         if (target[lo] >= (int)hi && !bn[lo] && ops[lo_op].name == AGX3_MN_bn)
            lo_op = ops[lo_op].target;
         else
            lo_op++;
         lo++;
      }
      unsigned hi_op = count;
      while (hi_op > lo_op && hi > lo &&
             op_matches(code, &fi, target, hi - 1, &ops[hi_op - 1])) {
         hi--;
         hi_op--;
         op_of[hi] = (int)hi_op;
      }

      /* The unplaced instructions [lo, hi) lie among ops [lo_op, hi_op) and may
       * belong to the placed op on either side, so all of those ops must be
       * kept, or all omitted. */
      bool unplaced_kept = true;
      if (lo < hi || lo_op < hi_op) {
         if (lo == hi)
            return fail(name, "ops %u..%u are not in the full body", lo_op,
                        hi_op - 1);
         const unsigned first = lo_op ? lo_op - 1 : 0;
         const unsigned last = hi_op < count ? hi_op : count - 1;
         unsigned kept = 0, dropped = 0;
         for (unsigned j = first; j <= last; ++j) {
            if (omitted(spec, j))
               dropped++;
            else
               kept++;
         }
         if (kept && dropped)
            return fail(name,
                        "ops %u..%u are partly omitted, but full instructions "
                        "%u..%u between them could not be placed",
                        first, last, lo, hi - 1);
         unplaced_kept = kept != 0;
         for (unsigned j = lo_op; j < hi_op; ++j) {
            if (unplaced_kept && rebase_index(spec, &ops[j]) >= 0)
               return fail(name, "op %u moves an SCS offset but could not be placed",
                           j);
            unplaced_omitted_ops += !unplaced_kept;
         }
      }

      for (unsigned k = 0; k < fi.count; ++k) {
         keep[k] = op_of[k] < 0 ? unplaced_kept : !omitted(spec, op_of[k]);
         placed_omitted_ops += op_of[k] >= 0 && !keep[k];
      }
   }
   if (placed_omitted_ops + unplaced_omitted_ops != omitted_ops)
      return fail(name, "%u of the %u omitted ops were found in the full body",
                  placed_omitted_ops + unplaced_omitted_ops, omitted_ops);

   at[0] = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k]) {
         at[k + 1] = at[k];
         continue;
      }
      const int rep = replace_index(spec, op_of[k]);
      at[k + 1] = at[k] + (rep >= 0 ? spec->replace[rep].len : instr_size(&fi, k));
   }

   /* Build the expected compact body. */
   bool used[REBASE_MAX] = {false};
   bool replaced[REPLACE_MAX] = {false};
   unsigned moved = 0, branches = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k])
         continue;
      const int rep = replace_index(spec, op_of[k]);
      if (rep >= 0) {
         memcpy(expect + at[k], spec->replace[rep].bytes, spec->replace[rep].len);
         replaced[rep] = true;
         continue;
      }
      const unsigned n = instr_size(&fi, k);
      uint8_t *out = expect + at[k];
      memcpy(out, code + fi.start[k], n);

      if (target[k] >= 0) {
         const unsigned t = (unsigned)target[k];
         if (t < fi.count && !keep[t])
            return fail(name,
                        "the branch at full instruction %u (op %d) lands on "
                        "full instruction %u (op %d), which is omitted",
                        k, op_of[k], t, op_of[t]);
         if (!make_branch(bn[k], (int64_t)at[t] - (int64_t)at[k], out))
            return fail(name, "cannot re-aim the branch at full instruction %u",
                        k);
         branches++;
         continue;
      }

      if (op_of[k] < 0)
         continue;
      const struct agx3_rt_gen1_native_op *op = &ops[op_of[k]];
      const int r = rebase_index(spec, op);
      if (r < 0)
         continue;
      const struct agx3_field_kv offset = {
         .field = SCS_OFFSET_FIELD,
         .value = spec->rebase[r] - OMITTED_REGION_SIZE,
      };
      uint8_t bytes[16], len = 0;
      if (!agx3_bind_compose(ENC, op->name, op->ep, op->fields, op->nfields,
                             &offset, 1, bytes, &len) ||
          len != n)
         return fail(name, "op %d does not encode with SCS offset %u",
                     op_of[k], (unsigned)offset.value);
      memcpy(out, bytes, n);
      used[r] = true;
      moved++;
   }
   for (unsigned r = 0; r < spec->rebase_count; ++r) {
      if (!used[r])
         return fail(name, "no kept op uses SCS offset %u", spec->rebase[r]);
   }
   for (unsigned r = 0; r < spec->replace_count; ++r) {
      if (!replaced[r])
         return fail(name, "no kept op matches replacement op %u",
                     spec->replace[r].op);
   }

   /* Compare instruction by instruction, so that a difference names its op. */
   const uint8_t *got = compact + HEADER;
   unsigned c = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k])
         continue;
      const unsigned n = at[k + 1] - at[k];
      if (c < ci.count && ci.start[c] == at[k] && instr_size(&ci, c) == n &&
          !memcmp(got + at[k], expect + at[k], n)) {
         c++;
         continue;
      }
      if (op_of[k] >= 0)
         fail(name,
              "compact instruction %u (byte %u) should be op %d, full "
              "instruction %u",
              c, at[k], op_of[k], k);
      else
         fail(name,
              "compact instruction %u (byte %u) should be full instruction "
              "%u, which the full body adds between ops",
              c, at[k], k);
      fprintf(stderr, "  compact body is %zu bytes, expected %u\n",
              compact_length - HEADER, at[fi.count]);
      print_bytes("expected", expect + at[k], n);
      if (c < ci.count)
         print_bytes("got", got + ci.start[c], instr_size(&ci, c));
      return false;
   }
   if (c != ci.count)
      return fail(name, "compact body has %u instructions, expected %u",
                  ci.count, c);

   printf("%s: %u ops, %u omitted, %u SCS offsets moved, %u branches: OK\n",
          name, count, omitted_ops, moved, branches);
   return true;
}

typedef bool (*body_generate)(uint8_t *out, size_t capacity, size_t *length);

static bool
check_program(const struct compact_spec *spec,
              const struct agx3_rt_gen1_native_op *ops, unsigned count,
              body_generate generate_full, body_generate generate_compact)
{
   static uint8_t full[BODY_MAX], compact[BODY_MAX];
   size_t full_length = 0, compact_length = 0;
   if (!generate_full(full, sizeof(full), &full_length))
      return fail(spec->name, "the full body does not generate");
   if (!generate_compact(compact, sizeof(compact), &compact_length))
      return fail(spec->name, "the compact body does not generate");
   return check_compact_body(spec, ops, count, full, full_length, compact,
                             compact_length);
}

/* The triangle leaf leaves out its candidate-queue code: the
 * enqueue block 261..426 (op 260 branches over it), and the queue-full
 * check 443..451 with the end 460 that closes it. Ops 452..459 between
 * them stay: they pick the leaf action and update the hit word at query
 * offset 260 (mesa#2924). The instance pointers move from 7680/7872 to
 * 2432/2624. */
static const struct op_range triangle_omit[] = {
   {261, 426},
   {443, 451},
   {460, 460},
};
static const unsigned triangle_rebase[] = {7680, 7684, 7872, 7876};

/* Compact Profile 1 never generates AABB hits: only the AABB body's 7-op
 * traversal-exit tail stays. */
static const struct op_range aabb_omit[] = {
   {0, ARRAY_SIZE(agx3_rt_gen1_aabb_ops) - 8},
};

static const unsigned instance_push_rebase[] = {
   7040, 7296, 7300, 7302, 7304, 7306, 7872, 7874, 7876,
};

/* Slot 140 leaves out slot 190's candidate-queue count check at query
 * offset 1792. */
static const struct op_range clique_140_omit[] = {
   {7, 7},
   {10, 11},
   {15, 19},
};
static const unsigned clique_147_rebase[] = {7296, 7300, 7302, 7304, 7306};

static const struct {
   unsigned slot, source_slot;
   struct compact_spec spec;
} clique_specs[] = {
   {140, 190,
    {.name = "clique 140",
     .omit = clique_140_omit,
     .omit_count = ARRAY_SIZE(clique_140_omit)}},
   {22, 102, {.name = "clique 22"}},
   {146, 196, {.name = "clique 146"}},
   {147, 197,
    {.name = "clique 147",
     .rebase = clique_147_rebase,
     .rebase_count = ARRAY_SIZE(clique_147_rebase)}},
   {145, 195, {.name = "clique 145"}},
   {26, 106, {.name = "clique 26"}},
};

static bool
check_cliques(void)
{
   static uint8_t full[BODY_MAX], compact[BODY_MAX];
   bool seen[ARRAY_SIZE(clique_specs)] = {false};
   bool ok = true;
   unsigned slot, source_slot;

   for (unsigned i = 0;
        agx3b_rt_gen1_compact_clique_slot(i, &slot, &source_slot); ++i) {
      unsigned s = 0;
      while (s < ARRAY_SIZE(clique_specs) && clique_specs[s].slot != slot)
         s++;
      if (s == ARRAY_SIZE(clique_specs) || seen[s] ||
          clique_specs[s].source_slot != source_slot) {
         ok = fail("clique", "unexpected compact slot %u from slot %u", slot,
                   source_slot);
         continue;
      }
      seen[s] = true;
      const struct compact_spec *spec = &clique_specs[s].spec;

      unsigned p = 0;
      while (p < ARRAY_SIZE(agx3_rt_gen1_clique_programs) &&
             agx3_rt_gen1_clique_programs[p].slot != source_slot)
         p++;
      if (p == ARRAY_SIZE(agx3_rt_gen1_clique_programs)) {
         ok = fail(spec->name, "no op table for slot %u", source_slot);
         continue;
      }

      size_t full_length = 0, compact_length = 0;
      if (!agx3_rt_gen1_clique_body_generate(source_slot, full, sizeof(full),
                                             &full_length) ||
          !agx3b_rt_gen1_compact_clique_body_generate(
             slot, compact, sizeof(compact), &compact_length)) {
         ok = fail(spec->name, "a body does not generate");
         continue;
      }
      if (!check_compact_body(spec, agx3_rt_gen1_clique_programs[p].ops,
                              agx3_rt_gen1_clique_programs[p].count, full,
                              full_length, compact, compact_length))
         ok = false;
   }
   for (unsigned s = 0; s < ARRAY_SIZE(clique_specs); ++s) {
      if (!seen[s])
         ok = fail(clique_specs[s].spec.name, "no such compact slot");
   }
   return ok;
}

int
main(void)
{
   uint8_t n = 0;
   for (unsigned bn = 0; bn < 2; ++bn) {
      if (!agx3_cf_branch(ENC, bn, branch_template[bn], &n) ||
          n != AGX3_CF_BRANCH_LENGTH) {
         fprintf(stderr, "agx3_cf_branch() failed\n");
         return 1;
      }
   }

   /* Compact triangle replaces op 427 (clr r19 on the non-opaque arm) with a
    * 16-bit zeroing AND carrying scoreboard wait mask 0x3f so ops 158/159
    * (r18/r74) have completed before op 429 despite omitting ops 261..426. */
   struct op_replace triangle_replace[1] = {{.op = 427}};
   if (!agx3_alu_bit_imm(ENC, AGX3_ALU_BAND, true, 19, 19, 0,
                         AGX3_ALU_HINT_NONE, 0x3f,
                         triangle_replace[0].bytes,
                         &triangle_replace[0].len)) {
      fprintf(stderr, "agx3_alu_bit_imm() failed\n");
      return 1;
   }

   const struct compact_spec triangle = {
      .name = "triangle",
      .omit = triangle_omit,
      .omit_count = ARRAY_SIZE(triangle_omit),
      .replace = triangle_replace,
      .replace_count = ARRAY_SIZE(triangle_replace),
      .rebase = triangle_rebase,
      .rebase_count = ARRAY_SIZE(triangle_rebase),
   };
   static const struct compact_spec aabb = {
      .name = "aabb",
      .omit = aabb_omit,
      .omit_count = ARRAY_SIZE(aabb_omit),
   };
   static const struct compact_spec instance_push = {
      .name = "instance push",
      .rebase = instance_push_rebase,
      .rebase_count = ARRAY_SIZE(instance_push_rebase),
   };

   bool ok = true;
   if (!check_program(&triangle, agx3_rt_gen1_triangle_ops,
                      ARRAY_SIZE(agx3_rt_gen1_triangle_ops),
                      agx3_rt_gen1_triangle_body_generate,
                      agx3b_rt_gen1_compact_triangle_body_generate))
      ok = false;
   if (!check_program(&aabb, agx3_rt_gen1_aabb_ops,
                      ARRAY_SIZE(agx3_rt_gen1_aabb_ops),
                      agx3_rt_gen1_aabb_body_generate,
                      agx3b_rt_gen1_compact_aabb_body_generate))
      ok = false;
   if (!check_program(&instance_push, agx3_rt_gen1_instance_push_ops,
                      ARRAY_SIZE(agx3_rt_gen1_instance_push_ops),
                      agx3_rt_gen1_instance_push_body_generate,
                      agx3b_rt_gen1_compact_instance_push_body_generate))
      ok = false;
   if (!check_cliques())
      ok = false;
   if (!check_triangle_guard_mutations())
      ok = false;

   /* Verify the candidate early-suspend compares (count > 0) and 8-slot
    * (160 B/lane) queue stride in both leaf programs, while leaving triangle
    * op 250's uniform u12 (0x00400000) intact for opaque hit commits. */
   static const struct {
      const char *name;
      const struct agx3_rt_gen1_native_op *cmp;
      unsigned cmp_reg;
      const struct agx3_rt_gen1_native_op *stride;
   } suspend_checks[] = {
      {"triangle", &agx3_rt_gen1_triangle_ops[445], 6,
       &agx3_rt_gen1_triangle_ops[290]},
      {"aabb", &agx3_rt_gen1_aabb_ops[213], 2,
       &agx3_rt_gen1_aabb_ops[179]},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(suspend_checks); ++i) {
      const struct agx3_rt_gen1_native_op *op = suspend_checks[i].cmp;
      uint8_t bytes[16] = {0}, len = 0;
      uint64_t f2 = ~0ull, f9 = ~0ull, f10 = ~0ull, f13 = ~0ull;
      uint64_t f24 = ~0ull, f25 = ~0ull, f42 = ~0ull;
      bool saw_imm_or_uniform = false;
      for (unsigned f = 0; f < op->nfields; ++f) {
         switch (op->fields[f].field) {
         case 2:  f2 = op->fields[f].value; break;
         case 9:  f9 = op->fields[f].value; break;
         case 10: f10 = op->fields[f].value; break;
         case 13: f13 = op->fields[f].value; break;
         case 16:
         case 18: saw_imm_or_uniform = true; break;
         case 24: f24 = op->fields[f].value; break;
         case 25: f25 = op->fields[f].value; break;
         case 42: f42 = op->fields[f].value; break;
         default: break;
         }
      }
      const char *disp = NULL;
      if (op->name != AGX3_MN_icmp || op->ep != 0 || op->size != 6 ||
          f2 != suspend_checks[i].cmp_reg || f9 != 2 || f10 != 2 || f13 != 1 ||
          f24 != 1 || f25 != 1 || f42 != AGX3_CF_ICOND_UGT ||
          saw_imm_or_uniform ||
          !agx3_bind_compose(ENC, op->name, op->ep, op->fields, op->nfields,
                             NULL, 0, bytes, &len) ||
          len != 6 || agx3b_instr_length(bytes, len, &disp) != 6 ||
          !disp || strncmp(disp, "icmp", 4) != 0) {
         ok = fail(suspend_checks[i].name,
                   "early-suspend icmp.ugt r%u, 0 encoding mismatch",
                   suspend_checks[i].cmp_reg);
      }
      const struct agx3_rt_gen1_native_op *st = suspend_checks[i].stride;
      uint64_t f30 = ~0ull;
      for (unsigned f = 0; f < st->nfields; ++f) {
         if (st->fields[f].field == 30)
            f30 = st->fields[f].value;
      }
      if (st->name != AGX3_MN_imadd || f30 != 160) {
         ok = fail(suspend_checks[i].name,
                   "candidate lane stride imadd expected 160, got %llu",
                   (unsigned long long)f30);
      }
   }
   {
      const struct agx3_rt_gen1_native_op *op = &agx3_rt_gen1_triangle_ops[250];
      uint64_t f32 = ~0ull, f38 = ~0ull;
      for (unsigned f = 0; f < op->nfields; ++f) {
         if (op->fields[f].field == 32)
            f32 = op->fields[f].value;
         else if (op->fields[f].field == 38)
            f38 = op->fields[f].value;
      }
      if (op->name != AGX3_MN_iadd || f32 != 12 || f38 != 3)
         ok = fail("triangle", "op 250 opaque commit no longer reads u12");
   }

   puts(ok ? "agx3b_compact_bodies: PASS" : "agx3b_compact_bodies: FAIL");
   return ok ? 0 : 1;
}
