/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "aurora/lib/agx_chip.h"

#define AGX_MAX_PENDING (8)

/* Larger shaders wait at the end of each block, as the ranges in
 * wait_cfg_edge() are quadratic. */
#define WAIT_CFG_MAX_BLOCKS 4096

/*
 * Returns whether an instruction is asynchronous and needs a scoreboard slot
 */
static bool
instr_is_async(agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

/*
 * Read-only sampled/fetched textures and non-aliasing global/image loads write
 * only private registers and cannot race with threadgroup memory, so they may
 * stay in flight across a bare threadgroup_barrier until their destination
 * registers are consumed (or a memory_barrier/block exit is reached).
 */
static bool
async_can_cross_tg_barrier(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
      return true;
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      return I->memory_can_reorder;
   default:
      return false;
   }
}

static bool
async_is_tex_op(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD;
}

/* Depth/stencil and coverage operations have no register dependency on the
 * reads of the attachment that they write. */
static bool
instr_writes_zs_or_coverage(const agx_instr *I)
{
   return I->op == AGX_OPCODE_ZS_EMIT || I->op == AGX_OPCODE_SAMPLE_MASK;
}

static bool
instr_drains_all_slots(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_MEMORY_BARRIER:
   case AGX_OPCODE_MEMORY_BARRIER_2:
   case AGX_OPCODE_MEMORY_BARRIER_3:
   case AGX_OPCODE_DEVICE_BARRIER_1:
   case AGX_OPCODE_DEVICE_BARRIER_2:
   case AGX_OPCODE_UNKNOWN_BARRIER_1:
   case AGX_OPCODE_UNKNOWN_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_1:
   case AGX_OPCODE_IMAGE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_3:
   case AGX_OPCODE_IMAGE_BARRIER_4:
   case AGX_OPCODE_FLUSH_MEMORY_TO_TEXTURE:
   case AGX_OPCODE_STACK_ADJUST:
   case AGX_OPCODE_DOORBELL:
   case AGX_OPCODE_STACK_MAP:
   case AGX_OPCODE_STACK_UNMAP:
      return true;
   default:
      return false;
   }
}

static bool
instr_drains_tg_slots(const agx_instr *I)
{
   return I->op == AGX_OPCODE_THREADGROUP_BARRIER ||
          I->op == AGX_OPCODE_WAIT_PIX ||
          I->op == AGX_OPCODE_SIGNAL_PIX;
}

struct slot {
   /* Set of registers this slot is currently writing */
   BITSET_DECLARE(writes, AGX_NUM_REGS);

   /* Number of pending messages on this slot. Must not exceed
    * AGX_MAX_PENDING for correct results.
    */
   uint8_t nr_pending;

   /* Whether a threadgroup barrier must wait for this slot. */
   bool drain_on_tg_barrier;

   /* Whether any pending op on this slot is a higher-latency texture/image op. */
   bool has_tex;
};

/* Messages in flight at a block boundary */
struct wait_state {
   struct slot slots[2];
};

static bool
wait_state_merge(struct wait_state *dst, const struct wait_state *src)
{
   bool changed = false;

   for (unsigned i = 0; i < ARRAY_SIZE(dst->slots); ++i) {
      struct slot *d = &dst->slots[i];
      const struct slot *s = &src->slots[i];

      if (!s->nr_pending)
         continue;

      for (unsigned w = 0; w < ARRAY_SIZE(d->writes); ++w) {
         changed |= (s->writes[w] & ~d->writes[w]) != 0;
         d->writes[w] |= s->writes[w];
      }
      if (s->nr_pending > d->nr_pending) {
         d->nr_pending = s->nr_pending;
         changed = true;
      }
      if (s->drain_on_tg_barrier && !d->drain_on_tg_barrier) {
         d->drain_on_tg_barrier = true;
         changed = true;
      }
      if (s->has_tex && !d->has_tex) {
         d->has_tex = true;
         changed = true;
      }
   }

   return changed;
}

/*
 * Insert waits within a block to stall after every async instruction. Useful
 * for debugging.
 */
static void
agx_insert_waits_trivial(agx_context *ctx, agx_block *block)
{
   agx_foreach_instr_in_block_safe(block, I) {
      if (instr_is_async(I)) {
         agx_builder b = agx_init_builder(ctx, agx_after_instr(I));
         agx_wait(&b, I->scoreboard);
      }
   }
}

/*
 * Assign scoreboard slots within a block and, if insert is set, insert waits.
 * state holds the messages in flight at the start of the block, and at the end
 * of the block on return. Without insert, this only computes the state.
 *
 * XXX: Do any instructions read their sources asynchronously?
 */
/* Precompute the first-use (or next-draining-barrier) instruction index for
 * every instruction in the block in a single O(N) backward pass so smart-wait
 * slot assignment and its 16-instruction lookahead run in linear time even on
 * long blocks with many independent async loads.
 */
static unsigned *
compute_first_use_positions(agx_block *block, unsigned *stack_buf,
                            unsigned stack_cap, unsigned *count_out)
{
   unsigned n = 0;
   bool has_async = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_is_async(I))
         has_async = true;
      n++;
   }

   *count_out = n;
   if (!n || !has_async)
      return NULL;

   unsigned *first_use =
      n <= stack_cap ? stack_buf : malloc(n * sizeof(unsigned));
   if (!first_use)
      return NULL;

   unsigned next_use[AGX_NUM_REGS];
   for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
      next_use[r] = n;
   unsigned next_mem_barrier = n;
   unsigned next_tg_barrier = n;

   unsigned pos = n;
   agx_foreach_instr_in_block_rev(block, I) {
      pos--;
      if (instr_drains_all_slots(I)) {
         first_use[pos] = pos;
         next_mem_barrier = pos;
         next_tg_barrier = pos;
         for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
         continue;
      }
      if (instr_drains_tg_slots(I)) {
         first_use[pos] = pos;
         next_tg_barrier = pos;
         continue;
      }

      if (instr_is_async(I)) {
         bool crosses_tg = async_can_cross_tg_barrier(I);
         unsigned u = crosses_tg ? next_mem_barrier
                                 : MIN2(next_mem_barrier, next_tg_barrier);
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]) ||
                I->dest[d].type != AGX_INDEX_REGISTER)
               continue;
            unsigned end = I->dest[d].value + agx_index_size_16(I->dest[d]);
            for (unsigned r = I->dest[d].value; r < end && r < AGX_NUM_REGS; ++r) {
               if (next_use[r] < u)
                  u = next_use[r];
            }
         }
         first_use[pos] = u;
      } else {
         first_use[pos] = n;
      }

      agx_foreach_src(I, s) {
         if (I->src[s].type != AGX_INDEX_REGISTER)
            continue;
         unsigned end = I->src[s].value + agx_index_size_16(I->src[s]);
         for (unsigned r = I->src[s].value; r < end && r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
      }
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_REGISTER)
            continue;
         unsigned end = I->dest[d].value + agx_index_size_16(I->dest[d]);
         for (unsigned r = I->dest[d].value; r < end && r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
      }
   }

   return first_use;
}

static void
agx_insert_waits_local(agx_context *ctx, agx_block *block,
                       struct wait_state *state, bool insert, bool drain)
{
   struct slot *slots = state->slots;
   unsigned slot_min_use[2] = {UINT_MAX, UINT_MAX};
   const bool smart_waits =
      (ctx->stage == MESA_SHADER_COMPUTE ||
       ctx->stage == MESA_SHADER_FRAGMENT ||
       ctx->stage == MESA_SHADER_VERTEX) &&
      ctx->key && agx_chip_is_agx2(ctx->key->dev.chip);
   /* Such a shader must have read before its depth operations run. */
   const bool reads_own_zs = ctx->stage == MESA_SHADER_FRAGMENT && ctx->key &&
                             ctx->key->fs.reads_own_zs;
   unsigned block_len = 0;
   unsigned stack_first_use[512];
   unsigned *first_use =
      smart_waits
         ? compute_first_use_positions(block, stack_first_use,
                                       ARRAY_SIZE(stack_first_use), &block_len)
         : NULL;
   unsigned pos = 0;

   for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
      if (slots[slot].nr_pending)
         slot_min_use[slot] = block_len;
   }

   agx_foreach_instr_in_block_safe(block, I) {
      uint8_t wait_mask = 0;

      if (slots[0].nr_pending || slots[1].nr_pending) {
         /* Check for read-after-write */
         agx_foreach_src(I, s) {
            if (I->src[s].type != AGX_INDEX_REGISTER)
               continue;

            unsigned nr_read = agx_index_size_16(I->src[s]);
            for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
               if (slots[slot].nr_pending &&
                   BITSET_TEST_COUNT(slots[slot].writes, I->src[s].value,
                                     nr_read))
                  wait_mask |= BITSET_BIT(slot);
            }
         }

         /* Check for write-after-write */
         agx_foreach_dest(I, d) {
            if (I->dest[d].type != AGX_INDEX_REGISTER)
               continue;

            unsigned nr_writes = agx_index_size_16(I->dest[d]);
            for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
               if (slots[slot].nr_pending &&
                   BITSET_TEST_COUNT(slots[slot].writes, I->dest[d].value,
                                     nr_writes))
                  wait_mask |= BITSET_BIT(slot);
            }
         }

         if (reads_own_zs && instr_writes_zs_or_coverage(I)) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
               if (slots[slot].nr_pending && slots[slot].has_tex)
                  wait_mask |= BITSET_BIT(slot);
            }
         }

         /* Check for barriers */
         if (instr_drains_tg_slots(I)) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
               if (slots[slot].nr_pending && slots[slot].drain_on_tg_barrier)
                  wait_mask |= BITSET_BIT(slot);
            }
         } else if (instr_drains_all_slots(I)) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
               if (slots[slot].nr_pending)
                  wait_mask |= BITSET_BIT(slot);
            }
         }
      }

      unsigned my_use = UINT_MAX;
      /* Try to assign a slot */
      if (instr_is_async(I)) {
         const bool my_drain_on_tg = !async_can_cross_tg_barrier(I);
         const unsigned p0 = (wait_mask & 1u) ? 0u : slots[0].nr_pending;
         const unsigned p1 = (wait_mask & 2u) ? 0u : slots[1].nr_pending;
         const bool d0_tg = p0 ? slots[0].drain_on_tg_barrier : false;
         const bool d1_tg = p1 ? slots[1].drain_on_tg_barrier : false;

         if (!smart_waits) {
            if (p0 == 0 && p1 == 0) {
               I->scoreboard = 0;
            } else if (p0 == 0 || p1 == 0) {
               I->scoreboard = (p0 == 0) ? 0u : 1u;
            } else if (d0_tg != d1_tg &&
                       ((d0_tg == my_drain_on_tg && p0 < AGX_MAX_PENDING) ||
                        (d1_tg == my_drain_on_tg && p1 < AGX_MAX_PENDING))) {
               I->scoreboard = (d0_tg == my_drain_on_tg) ? 0u : 1u;
            } else {
               I->scoreboard = (p0 <= p1) ? 0u : 1u;
            }
         } else {
            my_use = (first_use && pos < block_len) ? first_use[pos] : block_len;
            unsigned u0 = p0 ? slot_min_use[0] : UINT_MAX;
            unsigned u1 = p1 ? slot_min_use[1] : UINT_MAX;

            if (p0 == 0 && p1 == 0) {
               I->scoreboard = 0;
            } else if (p0 == 0 || p1 == 0) {
               unsigned free_s = (p0 == 0) ? 0u : 1u;
               unsigned busy_s = 1u - free_s;
               unsigned bp = busy_s ? p1 : p0;
               unsigned bu = busy_s ? u1 : u0;
               bool bd_tg = busy_s ? d1_tg : d0_tg;
               unsigned diff = (my_use > bu) ? (my_use - bu) : (bu - my_use);
               bool upcoming_far = false;
               unsigned look = 0;
               for (agx_instr *K = list_entry(I->link.next, agx_instr, link);
                    &K->link != &block->instructions && look < 16;
                    K = list_entry(K->link.next, agx_instr, link), ++look) {
                  if (instr_is_async(K)) {
                     unsigned kpos = pos + 1 + look;
                     unsigned ku = (first_use && kpos < block_len)
                                      ? first_use[kpos]
                                      : block_len;
                     unsigned kdiff = (ku > bu) ? (ku - bu) : (bu - ku);
                     if (kdiff > 64) {
                        upcoming_far = true;
                        break;
                     }
                  }
               }
               if (bp < AGX_MAX_PENDING && bd_tg == my_drain_on_tg &&
                   diff <= 48 && upcoming_far)
                  I->scoreboard = busy_s;
               else
                  I->scoreboard = free_s;
            } else {
               if (p0 >= AGX_MAX_PENDING && p1 < AGX_MAX_PENDING) {
                  I->scoreboard = 1;
               } else if (p1 >= AGX_MAX_PENDING && p0 < AGX_MAX_PENDING) {
                  I->scoreboard = 0;
               } else if (p0 >= AGX_MAX_PENDING && p1 >= AGX_MAX_PENDING) {
                  /* Both slots are full so this issue forces a wait; drain the
                   * slot with the earliest consumer so far-use ops stay in
                   * flight. */
                  I->scoreboard = (u0 <= u1) ? 0u : 1u;
               } else if (d0_tg != d1_tg) {
                  I->scoreboard = (d0_tg == my_drain_on_tg) ? 0u : 1u;
               } else {
                  const bool my_tex = async_is_tex_op(I);
                  const bool t0 = slots[0].has_tex;
                  const bool t1 = slots[1].has_tex;
                  /* Adding a newly issued op to a slot whose earliest consumer
                   * is before my_use pulls that earlier consumer's wait onto
                   * the new op. Penalize pulling earlier consumers (especially
                   * onto slower texture/image ops) while preserving far-use
                   * clustering. */
                  const uint64_t pull0 =
                     (my_use > u0) ? (uint64_t)(my_use - u0) * 2u +
                                        ((my_tex && !t0) ? 16u : 0u)
                                   : (uint64_t)(u0 - my_use) +
                                        ((!my_tex && t0) ? 16u : 0u);
                  const uint64_t pull1 =
                     (my_use > u1) ? (uint64_t)(my_use - u1) * 2u +
                                        ((my_tex && !t1) ? 16u : 0u)
                                   : (uint64_t)(u1 - my_use) +
                                        ((!my_tex && t1) ? 16u : 0u);
                  if (pull0 < pull1)
                     I->scoreboard = 0;
                  else if (pull1 < pull0)
                     I->scoreboard = 1;
                  else if (u0 != u1)
                     I->scoreboard = (u0 > u1) ? 0 : 1;
                  else
                     I->scoreboard = (p0 <= p1) ? 0 : 1;
               }
            }
         }
      }

      /* Check for slot overflow */
      if (instr_is_async(I) &&
          !(wait_mask & BITSET_BIT(I->scoreboard)) &&
          slots[I->scoreboard].nr_pending >= AGX_MAX_PENDING)
         wait_mask |= BITSET_BIT(I->scoreboard);

      /* Insert the appropriate waits, clearing the slots */
      u_foreach_bit(slot, wait_mask) {
         if (insert) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_wait(&b, slot);
         }

         BITSET_ZERO(slots[slot].writes);
         slots[slot].nr_pending = 0;
         slots[slot].drain_on_tg_barrier = false;
         slots[slot].has_tex = false;
         slot_min_use[slot] = UINT_MAX;
      }

      /* Record access */
      if (instr_is_async(I)) {
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]))
               continue;

            assert(I->dest[d].type == AGX_INDEX_REGISTER);
            BITSET_SET_COUNT(slots[I->scoreboard].writes, I->dest[d].value,
                             agx_index_size_16(I->dest[d]));
         }

         if (!async_can_cross_tg_barrier(I))
            slots[I->scoreboard].drain_on_tg_barrier = true;
         if (async_is_tex_op(I))
            slots[I->scoreboard].has_tex = true;

         slots[I->scoreboard].nr_pending++;
         if (smart_waits && my_use < slot_min_use[I->scoreboard])
            slot_min_use[I->scoreboard] = my_use;
      }

      pos++;
   }

   if (first_use != stack_first_use)
      free(first_use);

   /* If there are outstanding messages, wait for them. An ordinary shader's
    * exit block does not need a wait because nothing executes afterward.
    * Preamble state stores (consumed by the main shader), no_stop shader parts
    * (which fall through into a linked epilog or wrapper), and fragment shaders
    * running inside a sample loop must drain before exiting.
    */
   const bool drain_exit =
      ctx->is_preamble ||
      (ctx->key && (ctx->key->no_stop ||
                    (ctx->stage == MESA_SHADER_FRAGMENT &&
                     ctx->key->fs.inside_sample_loop)));
   if (block != agx_exit_block(ctx) ? drain : drain_exit) {
      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

      for (unsigned slot = 0; slot < ARRAY_SIZE(state->slots); ++slot) {
         if (slots[slot].nr_pending && insert)
            agx_wait(&b, slot);
      }
      memset(state, 0, sizeof(*state));
   }
}

/* Where an instruction sends threads or the whole subgroup. The edge may be
 * missing from the logical successors: a loop whose last block breaks still ends
 * in a jump to its header. */
static agx_block *
jump_target(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
      return I->target;
   default:
      return NULL;
   }
}

struct wait_cfg {
   unsigned count;
   agx_block **order;   /* blocks in program order */
   unsigned *pos;       /* and back, by index */
   unsigned *loop_end;  /* by position: the last back edge to a loop header */
   struct wait_state *in;
   bool *dirty;
};

static void
wait_cfg_merge(struct wait_cfg *cfg, unsigned first, unsigned last,
               const struct wait_state *state)
{
   for (unsigned b = first; b <= last && b < cfg->count; ++b)
      cfg->dirty[b] |= wait_state_merge(&cfg->in[b], state);
}

/* Hand the messages in flight at the end of block a to all blocks that the
 * subgroup may run before the threads that take the edge a -> t resume at t.
 * Like physical_liveness(), this follows program order: the blocks up to t, or,
 * for a back edge, the rest of the loop. If the edge leaves loops, the remaining
 * threads may run every block of them again. None of the blocks between can be
 * relied on to wait, as a jump skips those that have no active threads.
 */
static void
wait_cfg_edge(struct wait_cfg *cfg, unsigned a, unsigned t,
              const struct wait_state *state)
{
   if (t > a) {
      wait_cfg_merge(cfg, a + 1, t, state);
   } else {
      wait_cfg_merge(cfg, t, t, state);
      wait_cfg_merge(cfg, a + 1, cfg->loop_end[t], state);
   }

   for (unsigned h = 0; h <= a; ++h) {
      if (cfg->loop_end[h] != UINT_MAX && cfg->loop_end[h] >= a &&
          (t < h || t > cfg->loop_end[h]))
         wait_cfg_merge(cfg, h, cfg->loop_end[h], state);
   }
}

/*
 * Track messages across blocks, so that a branch, a loop back edge or a merge
 * does not wait for reads that nothing needs yet. A message writes the threads
 * that were active when it was issued, whatever is active when it arrives. The
 * registers and the limit on pending messages are those of the whole subgroup,
 * so follow the order in which the subgroup runs the blocks.
 *
 * States only grow until nothing changes. Then the waits are inserted.
 */
static bool
agx_insert_waits_global(agx_context *ctx)
{
   unsigned n = 0, count = 0;
   agx_foreach_block(ctx, block) {
      n = MAX2(n, block->index + 1);
      count++;
   }

   if (count > WAIT_CFG_MAX_BLOCKS)
      return false;

   struct wait_cfg cfg = {
      .count = count,
      .order = calloc(count, sizeof(*cfg.order)),
      .pos = calloc(n, sizeof(*cfg.pos)),
      .loop_end = malloc(count * sizeof(*cfg.loop_end)),
      .in = calloc(count, sizeof(*cfg.in)),
      .dirty = malloc(count * sizeof(*cfg.dirty)),
   };
   const bool ok =
      cfg.order && cfg.pos && cfg.loop_end && cfg.in && cfg.dirty;

   if (ok) {
      unsigned a = 0;
      agx_foreach_block(ctx, block) {
         cfg.order[a] = block;
         cfg.loop_end[a] = UINT_MAX;
         cfg.dirty[a] = true;
         cfg.pos[block->index] = a++;
      }

      for (a = 0; a < count; ++a) {
         agx_foreach_successor(cfg.order[a], succ) {
            const unsigned t = cfg.pos[succ->index];
            if (t <= a)
               cfg.loop_end[t] = a;
         }
         agx_foreach_instr_in_block(cfg.order[a], I) {
            agx_block *target = jump_target(I);
            if (target && cfg.pos[target->index] <= a)
               cfg.loop_end[cfg.pos[target->index]] = a;
         }
      }

      bool progress;
      do {
         progress = false;
         for (a = 0; a < count; ++a) {
            if (!cfg.dirty[a])
               continue;

            cfg.dirty[a] = false;
            progress = true;

            struct wait_state state = cfg.in[a];
            agx_insert_waits_local(ctx, cfg.order[a], &state, false, false);
            if (!state.slots[0].nr_pending && !state.slots[1].nr_pending)
               continue;

            wait_cfg_merge(&cfg, a + 1, a + 1, &state);
            agx_foreach_successor(cfg.order[a], succ)
               wait_cfg_edge(&cfg, a, cfg.pos[succ->index], &state);
            agx_foreach_instr_in_block(cfg.order[a], I) {
               agx_block *target = jump_target(I);
               if (target)
                  wait_cfg_edge(&cfg, a, cfg.pos[target->index], &state);
            }

            /* Threads that end here never resume, but their messages stay in
             * flight for whatever the others run until the end. */
            if (!cfg.order[a]->successors[0] && !cfg.order[a]->successors[1])
               wait_cfg_edge(&cfg, a, count, &state);
         }
      } while (progress);

      for (a = 0; a < count; ++a)
         agx_insert_waits_local(ctx, cfg.order[a], &cfg.in[a], true, false);
   }

   free(cfg.order);
   free(cfg.pos);
   free(cfg.loop_end);
   free(cfg.in);
   free(cfg.dirty);
   return ok;
}

/*
 * Assign scoreboard slots to asynchronous instructions and insert waits for the
 * appropriate hazard tracking.
 */
void
agx_insert_waits(agx_context *ctx)
{
   if (agx_compiler_debug & AGX_DBG_WAIT) {
      agx_foreach_block(ctx, block)
         agx_insert_waits_trivial(ctx, block);
      return;
   }

   if (agx_insert_waits_global(ctx))
      return;

   /* Too large, or out of memory: wait at the end of each block */

   agx_foreach_block(ctx, block) {
      struct wait_state state = {0};
      agx_insert_waits_local(ctx, block, &state, true, true);
   }
}
