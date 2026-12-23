/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * agx3_pack_program() packs a program with control flow several times and
 * lets each attempt copy what an earlier one emitted alike. Check on random
 * structured programs that this changes nothing but the work done: the
 * program, its block offsets and everything the packer reports have to match
 * those of attempts that each emit every instruction.
 */

#include "agx_test.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include <gtest/gtest.h>

#include "aurora/lib/agx_chip.h"
#include "agx3_native_stats.h"

namespace {

struct target {
   const char *name;
   enum agx_isa_encoding encoding;
   bool emit_agx3d, ray_traversal;
};

const struct target targets[] = {
   {"AGX3B", AGX_ISA_ENCODING_AGX3B, false, false},
   {"AGX3B ray traversal", AGX_ISA_ENCODING_AGX3B, false, true},
   {"AGX3C", AGX_ISA_ENCODING_AGX3C, false, false},
   {"AGX3C ray traversal", AGX_ISA_ENCODING_AGX3C, false, true},
   {"AGX3D", AGX_ISA_ENCODING_AGX3C, true, false},
};

struct shape {
   /* About how many instructions */
   unsigned instrs;
   /* Scales how much code there is between branches */
   unsigned stretch;
   /* Only this many instructions, from the start, access memory: nothing the
    * rest does stays in flight. */
   unsigned busy;
   /* Whether the rest has ifs and loops too, or is a row of plain blocks */
   bool quiet_branches;
   /* One in how many of the busy instructions is a waiter, 0 for none. If one
    * waits for more than it can name, the packer drops all its attempts and
    * drains at every boundary: there is nothing to share then. */
   unsigned waiters;
};

/* Instructions that wait for several loads one by one on some target, each on
 * the operand it writes */
enum waiter {
   SELECT,
   BITTEST,
   ADD_SAT32,
   ADD_SAT16,
   SUB_SAT16,
   SUB16,
   ADD_SHIFTED_HALF,
   ADD_MIXED,
   SHIFT_RIGHT16,
   NUM_WAITERS,
};

bool
supports(const struct target &t, enum waiter w)
{
   const bool agx3b = t.encoding == AGX_ISA_ENCODING_AGX3B;
   switch (w) {
   case SUB_SAT16:
      return !agx3b;
   case BITTEST:
   case ADD_SHIFTED_HALF:
   case SHIFT_RIGHT16:
      return agx3b;
   default:
      return true;
   }
}

/* A random compute program of nested ifs and loops, whose loads stay in flight
 * across them */
class program {
 public:
   void *mem_ctx;
   agx_shader_key key = {};
   agx_shader_info out = {};
   agx_context *ctx;

   program(const struct target &t, unsigned seed, const struct shape &shape)
       : target(t), state(seed * 2654435761u + 1), left(shape.instrs),
         shape(shape)
   {
      begin();
      while (left)
         region(0, 0, NULL);
      end();
   }

   /* A loop entered with every slot in flight, whose body frees slot 2 for one
    * load, then slot 1 for another. An attempt that drains the loop's entry
    * hands the two out the other way round. From then on both attempts are in
    * the same state and wait for the same slots, but `w`, which needs both
    * loads, has to wait for each on another operand. */
   program(const struct target &t, enum waiter w)
       : target(t), state(1), left(0), shape({})
   {
      const unsigned slots = t.encoding == AGX_ISA_ENCODING_AGX3B ? 6 : 8;
      begin();
      for (unsigned i = 0; i < slots; ++i)
         load(reg(4 + 2 * i), agx_immediate(4 * i));

      agx_block *header = create(), *test = create(), *footer = create();
      agx_block *after = create();
      header->loop_header = true;
      agx_push_exec(&b, 1);
      place(header);
      use(6);
      load(reg(24), agx_immediate(64));
      use(4);
      load(reg(26), agx_immediate(68));
      for (unsigned i = 2; i < slots; ++i)
         use(4 + 2 * i);
      /* Enough for the packer to look whether it can share what follows */
      quiet(100);
      place(create());
      wait_apart(w, reg(28), reg(24), reg(26), reg(24), reg(26));
      quiet(100);

      place(test);
      agx_break_if_icmp(&b, reg(0), reg(2), 1, false, AGX_ICOND_ULT, after);
      agx_jmp_exec_none_after(&b, footer);
      place(footer);
      agx_jmp_exec_any(&b, header);
      agx_pop_exec(&b, 1);
      agx_block_add_successor(block, header);
      place(after);
      end();
   }

   ~program()
   {
      ralloc_free(mem_ctx);
   }

 private:
   const struct target &target;
   uint64_t state;
   /* Instructions still to generate */
   unsigned left;
   const struct shape shape;
   agx_builder b;
   agx_block *block;

   unsigned random(unsigned n)
   {
      state = state * UINT64_C(6364136223846793005) + 1442695040888963407ull;
      return (unsigned)((state >> 33) % n);
   }

   void begin()
   {
      mem_ctx = ralloc_context(NULL);
      key.dev.encoding = target.encoding;
      if (target.emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      out.uses_ray_traversal = target.ray_traversal;

      agx_builder *start = agx_test_builder(mem_ctx);
      ctx = start->shader;
      ctx->key = &key;
      ctx->out = &out;
      ctx->stage = MESA_SHADER_COMPUTE;
      b = *start;
      block = agx_start_block(ctx);
      agx_begin_cf(&b);
   }

   void end()
   {
      for (unsigned r = 4; r < 40; r += 2)
         store(r);
      agx_stop(&b);
   }

   bool busy()
   {
      return shape.instrs - left < shape.busy;
   }

   agx_index reg(unsigned r)
   {
      return agx_register(r, AGX_SIZE_32);
   }

   /* r0 to r3 feed the branches. */
   unsigned any()
   {
      return 4 + 2 * random(18);
   }

   agx_block *create()
   {
      agx_block *blk = rzalloc(ctx, agx_block);
      util_dynarray_init(&blk->predecessors, blk);
      list_inithead(&blk->instructions);
      return blk;
   }

   void place(agx_block *blk, bool falls_through = true)
   {
      if (falls_through)
         agx_block_add_successor(block, blk);
      blk->index = ctx->num_blocks++;
      list_addtail(&blk->link, &ctx->blocks);
      block = blk;
      b = agx_init_builder(ctx, agx_after_block(blk));
   }

   void store(unsigned r)
   {
      agx_device_store(&b, reg(r), agx_uniform(0, AGX_SIZE_64),
                       agx_immediate(4 * random(32)), AGX_FORMAT_I32, 1, 0,
                       false);
   }

   void load(agx_index dest, agx_index offset)
   {
      agx_device_load_to(&b, dest, agx_uniform(0, AGX_SIZE_64), offset,
                         AGX_FORMAT_I32, 1, 0, false);
   }

   void use(unsigned r)
   {
      agx_fadd_to(&b, reg(30), reg(r), reg(r));
   }

   void quiet(unsigned n)
   {
      for (unsigned i = 0; i < n; ++i)
         agx_fadd_to(&b, reg(32), reg(34), reg(36));
   }

   agx_index half(agx_index r)
   {
      return agx_register(r.value, AGX_SIZE_16);
   }

   void wait_apart(enum waiter w, agx_index dest, agx_index x, agx_index y,
                   agx_index z, agx_index u)
   {
      switch (w) {
      case SELECT:
         agx_icmpsel_to(&b, dest, x, y, z, u, AGX_ICOND_ULT);
         break;
      case BITTEST:
         agx_bittest_select_agx3_to(&b, dest, x, y, z, 4);
         break;
      case ADD_SAT32:
         agx_iadd_to(&b, dest, x, y, 0)->saturate = true;
         break;
      case ADD_SAT16:
         agx_iadd_to(&b, half(dest), half(x), half(y), 0)->saturate = true;
         break;
      case SUB_SAT16:
         agx_iadd_to(&b, half(dest), half(x), agx_neg(half(y)), 0)->saturate =
            true;
         break;
      case SUB16:
         agx_iadd_to(&b, half(dest), half(x), agx_neg(half(y)), 0);
         break;
      case ADD_SHIFTED_HALF:
         agx_iadd_to(&b, dest, x, half(y), 2);
         break;
      case ADD_MIXED:
         agx_iadd_to(&b, dest, x, half(y), 0);
         break;
      case SHIFT_RIGHT16:
         agx_asr_to(&b, half(dest), half(x), y);
         break;
      default:
         UNREACHABLE("not a waiter");
      }
   }

   void straight(unsigned n)
   {
      for (; n && left; --n, --left) {
         /* One by one: compilers differ in the order they evaluate arguments. */
         const agx_index dest = reg(any()), x = reg(any()), y = reg(any());
         const agx_index z = reg(any()), u = reg(any());
         const agx_index offset = agx_immediate(4 * random(32));
         const bool to_branch = !random(24);
         if (busy() && shape.waiters && !random(shape.waiters)) {
            const enum waiter w = (enum waiter)random(NUM_WAITERS);
            wait_apart(supports(target, w) ? w : SELECT, dest, x, y, z, u);
            continue;
         }
         switch (busy() ? random(8) : 3 + random(5)) {
         case 0:
         case 1:
            load(to_branch ? reg(0) : dest, offset);
            break;
         case 2:
            store(any());
            break;
         case 3:
            agx_mov_imm_to(&b, dest, random(1u << 20));
            break;
         case 4:
            agx_fmul_to(&b, dest, x, y);
            break;
         case 5:
            agx_ffma_to(&b, dest, x, y, z);
            break;
         default:
            agx_fadd_to(&b, dest, x, y);
            break;
         }
      }
   }

   /* `ifs` is how many ifs are open inside the innermost loop, which ends at
    * `after`. */
   void region(unsigned depth, unsigned ifs, agx_block *after)
   {
      straight(1 + random((random(6) ? 12 : 120) * shape.stretch));
      if (!left)
         return;

      if (!busy() && !shape.quiet_branches) {
         place(create());
         return;
      }

      const unsigned kind = random(8);
      if (depth < 5 && kind < 4)
         branch(depth, ifs, after);
      else if (depth < 4 && kind < 6)
         loop(depth);
      else if (after && ifs) {
         agx_break_if_icmp(&b, reg(0), reg(2), ifs + 1, random(2),
                           AGX_ICOND_ULT, after);
      }
   }

   void branch(unsigned depth, unsigned ifs, agx_block *after)
   {
      const bool has_else = random(2), skips = random(3);
      agx_block *then_arm = create(), *pop = create();
      agx_block *else_arm = has_else ? create() : pop;

      agx_if_icmp(&b, reg(0), reg(2), 1, AGX_ICOND_ULT, random(2), else_arm);
      if (skips)
         agx_jmp_exec_none(&b, else_arm);
      agx_block_add_successor(block, else_arm);

      place(then_arm);
      for (unsigned i = 0; i <= random(3); ++i)
         region(depth + 1, ifs + 1, after);

      if (has_else) {
         place(else_arm);
         agx_else_fcmp(&b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, pop);
         if (skips)
            agx_jmp_exec_none(&b, pop);
         for (unsigned i = 0; i <= random(3); ++i)
            region(depth + 1, ifs + 1, after);
      }

      place(pop);
      agx_pop_exec(&b, 1);
   }

   void loop(unsigned depth)
   {
      agx_block *header = create(), *test = create(), *footer = create();
      agx_block *after = create();
      header->loop_header = true;

      agx_push_exec(&b, 1);
      place(header);
      for (unsigned i = 0; i <= random(3); ++i)
         region(depth + 1, 0, after);

      place(test);
      agx_break_if_icmp(&b, reg(0), reg(2), 1, false, AGX_ICOND_ULT, after);
      agx_jmp_exec_none_after(&b, footer);
      straight(random(8));

      place(footer);
      agx_jmp_exec_any(&b, header);
      agx_pop_exec(&b, 1);
      agx_block_add_successor(block, header);
      place(after);
   }
};

struct packed {
   bool ok;
   std::vector<uint8_t> bytes;
   struct agx3_native_stats stats;
};

packed
pack(program &p, bool unshared)
{
   struct util_dynarray bin;
   util_dynarray_init(&bin, p.mem_ctx);
   /* The program need not start the binary. */
   memset(util_dynarray_grow_bytes(&bin, 1, 6), 0xab, 6);

   p.ctx->agx3_pack_unshared = unshared;
   packed r;
   r.ok = agx3_pack_program(p.ctx, &bin);
   r.bytes.assign((const uint8_t *)bin.data,
                  (const uint8_t *)bin.data + bin.size);
   r.stats = agx3_native_stats;
   return r;
}

/* Pack the program both ways, compare the results and add up the work. */
struct work {
   uint64_t shared, unshared;
   unsigned accepted;
   /* Of those, how many were packed once more, draining at every boundary */
   unsigned drained;
};

void
compare(program &a, program &b, struct work *work)
{
   const packed shared = pack(a, false), full = pack(b, true);

   ASSERT_EQ(shared.ok, full.ok);
   work->shared += a.ctx->agx3_packed_instrs;
   work->unshared += b.ctx->agx3_packed_instrs;
   if (!full.ok)
      return;
   ++work->accepted;
   work->drained += b.ctx->agx3_cf_drain_all;

   ASSERT_EQ(shared.bytes, full.bytes);
   EXPECT_EQ(memcmp(&shared.stats, &full.stats, sizeof(full.stats)), 0);
   EXPECT_EQ(a.ctx->max_reg, b.ctx->max_reg);
   EXPECT_EQ(a.ctx->agx3_staging_halfs, b.ctx->agx3_staging_halfs);
   EXPECT_EQ(a.ctx->agx3_staging_known, b.ctx->agx3_staging_known);
   EXPECT_EQ(a.ctx->agx3_loop_carriers, b.ctx->agx3_loop_carriers);
   EXPECT_EQ(a.ctx->agx3_joined_breaks, b.ctx->agx3_joined_breaks);
   EXPECT_EQ(a.ctx->agx3_joined_arm_drains, b.ctx->agx3_joined_arm_drains);
   EXPECT_EQ(a.ctx->agx3_kept_loop_entries, b.ctx->agx3_kept_loop_entries);
   EXPECT_EQ(a.ctx->agx3_break_joins, b.ctx->agx3_break_joins);
   EXPECT_EQ(a.ctx->agx3_arm_join_off, b.ctx->agx3_arm_join_off);
   EXPECT_EQ(a.ctx->agx3_loop_entry_drain_all,
             b.ctx->agx3_loop_entry_drain_all);
   EXPECT_EQ(a.ctx->agx3_cf_drain_all, b.ctx->agx3_cf_drain_all);

   ASSERT_EQ(a.ctx->num_blocks, b.ctx->num_blocks);
   auto *y = list_first_entry(&b.ctx->blocks, agx_block, link);
   agx_foreach_block(a.ctx, x) {
      EXPECT_EQ(x->offset, y->offset);
      EXPECT_EQ(x->last_offset, y->last_offset);
      EXPECT_EQ(x->loop_exit_offset, y->loop_exit_offset);
      y = list_entry(y->link.next, agx_block, link);
   }
}

void
compare(const struct target &t, unsigned seed, const struct shape &shape,
        struct work *work)
{
   SCOPED_TRACE(::testing::Message()
                << t.name << " seed " << seed << " size " << shape.instrs
                << " stretch " << shape.stretch << " busy " << shape.busy);
   program a(t, seed, shape), b(t, seed, shape);
   compare(a, b, work);
}

} // namespace

/* Attempts can wait for the same slots in the same state and still differ in
 * which load each slot is. */
TEST(AGX3PackSharing, SlotsSwappedBetweenAttempts)
{
   for (const struct target &t : targets) {
      for (unsigned w = 0; w < NUM_WAITERS; ++w) {
         if (!supports(t, (enum waiter)w))
            continue;
         SCOPED_TRACE(::testing::Message() << t.name << " waiter " << w);
         program a(t, (enum waiter)w), b(t, (enum waiter)w);
         struct work work = {};
         compare(a, b, &work);
         EXPECT_EQ(work.accepted, 1u);
         EXPECT_LT(work.shared, work.unshared);
         /* The attempt that swaps them has to win for this to test anything.
          * On AGX3D its drain takes an instruction of its own. */
         if (!t.emit_agx3d) {
            EXPECT_TRUE(b.ctx->agx3_loop_entry_drain_all);
         }
      }
   }
}

static void
match_full_packs(unsigned first_seed, unsigned seeds, unsigned max_instrs)
{
   for (const struct target &t : targets) {
      struct work work = {};
      for (unsigned seed = first_seed; seed < first_seed + seeds; ++seed) {
         const unsigned instrs = 20 + (seed * 7919) % max_instrs;
         const struct shape shape = {
            .instrs = instrs,
            .stretch = 1u << (seed % 5),
            .busy = seed % 7 ? instrs : instrs / 4,
            .quiet_branches = seed % 2 == 0,
            .waiters = 5u << (seed / 2 % 4 * 2),
         };
         compare(t, seed, shape, &work);
         if (::testing::Test::HasFatalFailure())
            return;
      }
      printf("%s: %u of %u programs accepted, %u drained everywhere\n", t.name,
             work.accepted, seeds, work.drained);
      /* The comparison is worth little if most programs are refused, or packed
       * in the one way that has nothing to share. */
      EXPECT_GT(work.accepted, seeds * 3 / 4) << t.name;
      EXPECT_LT(work.drained, work.accepted / 2) << t.name;
      EXPECT_LT(work.shared, work.unshared) << t.name;
   }
}

TEST(AGX3PackSharing, AttemptsMatchFullPacks)
{
   match_full_packs(0, 200, 1500);
}

/* The same for 10,000 larger programs, which takes minutes. Run it after
 * changing the packer: --gtest_also_run_disabled_tests
 * --gtest_filter=AGX3PackSharing.DISABLED_Soak */
TEST(AGX3PackSharing, DISABLED_Soak)
{
   match_full_packs(20000, 2000, 3000);
}

/* Attempts differ all through a program whose results stay in flight across
 * every branch. They also do where nothing is in flight, as they still choose
 * whether its breaks and loop entries drain, and those choices are compared
 * whether or not there is anything to drain. So of these programs only part of
 * the work is shared: a quarter to two thirds of it was left when this was
 * written. */
TEST(AGX3PackSharing, LargeProgramsShareWork)
{
   for (const struct target &t : targets) {
      for (unsigned stretch : {1u, 4u, 16u}) {
         for (unsigned busy : {10000u, 200u}) {
            const struct shape shape = {
               .instrs = 10000,
               .stretch = stretch,
               .busy = busy,
               .quiet_branches = true,
               .waiters = 0,
            };
            struct work work = {};
            for (unsigned seed = 1000; seed < 1004; ++seed) {
               compare(t, seed, shape, &work);
               if (HasFatalFailure())
                  return;
            }
            printf("%s stretch %u busy %u: %.0f%% of the work\n", t.name,
                   stretch, busy, 100.0 * work.shared / work.unshared);
            EXPECT_GT(work.accepted, 0u) << t.name << " stretch " << stretch;
            EXPECT_LT(work.shared * 4, work.unshared * 3)
               << t.name << " stretch " << stretch << " busy " << busy;
         }
      }
   }
}

/* Attempts have nothing to choose after the start of these programs. However
 * large the program and however many the attempts, the rest is emitted once. */
TEST(AGX3PackSharing, CodeThatAttemptsAgreeOnIsEmittedOnce)
{
   for (const struct target &t : targets) {
      for (unsigned stretch : {1u, 4u}) {
         const struct shape shape = {
            .instrs = 10000,
            .stretch = stretch,
            .busy = 400,
            .quiet_branches = false,
            .waiters = 0,
         };
         struct work work = {};
         uint64_t once = 0;
         for (unsigned seed = 1000; seed < 1004; ++seed) {
            compare(t, seed, shape, &work);
            if (HasFatalFailure())
               return;
            program p(t, seed, shape);
            agx_foreach_instr_global(p.ctx, I)
               ++once;
         }
         printf("%s stretch %u: emitted %.2f times instead of %.2f\n", t.name,
                stretch, (double)work.shared / once,
                (double)work.unshared / once);
         EXPECT_GT(work.accepted, 0u) << t.name << " stretch " << stretch;
         EXPECT_GT(work.unshared, once * 2) << t.name << " stretch " << stretch;
         EXPECT_LT(work.shared * 2, once * 3)
            << t.name << " stretch " << stretch;
      }
   }
}
