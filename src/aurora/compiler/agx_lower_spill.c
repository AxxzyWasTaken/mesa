/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/macros.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"

/* Lower moves involving memory registers (created when spilling) to concrete
 * spills and fills.
 */

static void
spill_fill(agx_builder *b, agx_instr *I, enum agx_size size, unsigned channels,
           unsigned component_offset_el)
{
   unsigned size_B = agx_size_align_16(size) * 2;
   enum agx_format format = size_B == 2 ? AGX_FORMAT_I16 : AGX_FORMAT_I32;
   unsigned format_size_B = size_B == 2 ? 2 : 4;

   unsigned offset_B = component_offset_el * size_B;
   unsigned effective_chans = size == AGX_SIZE_64 ? (channels * 2) : channels;
   unsigned mask = BITFIELD_MASK(effective_chans);

   assert(effective_chans <= 4);

   /* Pick off the memory and register parts of the move */
   agx_index mem = I->dest[0].memory ? I->dest[0] : I->src[0];
   agx_index reg = I->dest[0].memory ? I->src[0] : I->dest[0];

   assert(mem.type == AGX_INDEX_REGISTER && mem.memory);
   assert(reg.type == AGX_INDEX_REGISTER && !reg.memory);

   /* Slice the register according to the part of the spill we're handling */
   if (component_offset_el > 0 || channels != agx_channels(reg)) {
      reg.value += component_offset_el * agx_size_align_16(reg.size);
      reg.channels_m1 = channels - 1;
   }

   /* Calculate stack offset in bytes. IR registers are 2-bytes each. */
   unsigned stack_offs_B = b->shader->spill_base_B + (mem.value * 2) + offset_B;
   unsigned stack_offs_end_B = stack_offs_B + (effective_chans * format_size_B);

   assert(stack_offs_end_B <= b->shader->scratch_size_B &&
          "RA allocates enough scratch");

   /* Emit the spill/fill */
   if (I->dest[0].memory) {
      agx_stack_store(b, reg, agx_immediate(stack_offs_B), format, mask);
   } else {
      agx_stack_load_to(b, reg, agx_immediate(stack_offs_B), format, mask);
   }
}

struct agx_stack_run_item {
   agx_instr *I;
   enum agx_format format;
   unsigned reg;
   unsigned off;
   unsigned nr;
   unsigned halves;
   unsigned elem_B;
   unsigned scoreboard;
   bool kill;
};

static bool
agx2_stack_op_info(agx_instr *I, bool *is_store_out,
                   struct agx_stack_run_item *out)
{
   const bool is_store = I->op == AGX_OPCODE_STACK_STORE;
   if (!is_store && I->op != AGX_OPCODE_STACK_LOAD)
      return false;

   if (I->nr_dests != (is_store ? 0 : 1) ||
       I->nr_srcs != (is_store ? 2 : 1) || I->memory_is_packed ||
       (I->format != AGX_FORMAT_I16 && I->format != AGX_FORMAT_I32))
      return false;

   const enum agx_size expected_size =
      I->format == AGX_FORMAT_I32 ? AGX_SIZE_32 : AGX_SIZE_16;
   const unsigned halves = expected_size == AGX_SIZE_32 ? 2u : 1u;
   const unsigned elem_B = halves * 2u;

   const agx_index data = is_store ? I->src[0] : I->dest[0];
   const agx_index offset = I->src[is_store ? 1 : 0];

   if (data.type != AGX_INDEX_REGISTER || data.memory || data.abs || data.neg ||
       data.cache || data.discard || data.size != expected_size ||
       (data.value & (halves - 1u)) != 0)
      return false;

   const unsigned nr = util_bitcount(I->mask);
   if (nr == 0 || nr > 4 || I->mask != BITFIELD_MASK(nr) ||
       agx_channels(data) != nr || data.value + nr * halves > AGX_NUM_REGS)
      return false;

   if (offset.type != AGX_INDEX_IMMEDIATE || offset.memory || offset.neg ||
       offset.cache || offset.discard || offset.kill ||
       offset.size != AGX_SIZE_16 || agx_channels(offset) != 1 ||
       offset.value >= 0x10000u || (offset.value & (elem_B - 1u)) != 0)
      return false;

   *is_store_out = is_store;
   *out = (struct agx_stack_run_item){
      .I = I,
      .format = I->format,
      .reg = data.value,
      .off = offset.value,
      .nr = nr,
      .halves = halves,
      .elem_B = elem_B,
      .scoreboard = I->scoreboard,
      .kill = is_store ? data.kill : false,
   };
   return true;
}

static bool
agx_stack_run_conflicts(const struct agx_stack_run_item *run, unsigned run_len,
                        const struct agx_stack_run_item *item, bool is_store)
{
   const unsigned item_off_end = item->off + item->nr * item->elem_B;
   const unsigned item_reg_end = item->reg + item->nr * item->halves;

   for (unsigned k = 0; k < run_len; ++k) {
      if (is_store) {
         const unsigned k_end = run[k].off + run[k].nr * run[k].elem_B;
         if (item->off < k_end && run[k].off < item_off_end)
            return true;
      } else {
         const unsigned k_end = run[k].reg + run[k].nr * run[k].halves;
         if (item->reg < k_end && run[k].reg < item_reg_end)
            return true;
      }
   }
   return false;
}

static void
agx2_flush_stack_run(struct agx_stack_run_item *run, unsigned run_len,
                     bool is_store)
{
   if (run_len < 2)
      return;

   unsigned order[64];
   for (unsigned i = 0; i < run_len; ++i) {
      order[i] = i;
      for (unsigned j = i; j > 0; --j) {
         const struct agx_stack_run_item *a = &run[order[j - 1]];
         const struct agx_stack_run_item *b = &run[order[j]];
         if (a->format < b->format ||
             (a->format == b->format &&
              (a->off < b->off || (a->off == b->off && a->reg <= b->reg))))
            break;
         unsigned tmp = order[j - 1];
         order[j - 1] = order[j];
         order[j] = tmp;
      }
   }

   bool consumed[64] = {false};
   for (unsigned i = 0; i < run_len; ++i) {
      if (consumed[i])
         continue;
      struct agx_stack_run_item *base = &run[order[i]];
      if (base->nr >= 4)
         continue;

      for (unsigned k = i + 1; k < run_len && base->nr < 4; ++k) {
         if (consumed[k])
            continue;
         struct agx_stack_run_item *next = &run[order[k]];
         if (next->format != base->format)
            break;

         const unsigned expect_off = base->off + base->nr * base->elem_B;
         if (next->off > expect_off)
            break;
         if (next->off < expect_off)
            continue;

         if (next->scoreboard != base->scoreboard ||
             next->reg != base->reg + base->nr * base->halves ||
             base->nr + next->nr > 4 ||
             base->reg + (base->nr + next->nr) * base->halves > AGX_NUM_REGS)
            continue;

         base->nr += next->nr;
         base->kill = base->kill && next->kill;
         base->I->mask = BITFIELD_MASK(base->nr);
         if (is_store) {
            base->I->src[0].channels_m1 = base->nr - 1;
            base->I->src[0].kill = base->kill;
         } else {
            base->I->dest[0].channels_m1 = base->nr - 1;
            base->I->dest[0].kill = false;
         }
         agx_remove_instruction(next->I);
         consumed[k] = true;
      }
   }
}

/*
 * AGX2 stack_store / stack_load natively support up to 4 contiguous 16-bit or
 * 32-bit components (up to 128 bits per instruction). Coalesce pure runs of
 * non-overlapping scalar/narrow stack stores or loads with contiguous GPRs and
 * stack offsets into wider vector accesses.
 */
static void
agx2_coalesce_stack_runs(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      struct agx_stack_run_item run[64];
      unsigned run_len = 0;
      bool run_is_store = false;

      agx_foreach_instr_in_block_safe(block, I) {
         struct agx_stack_run_item item;
         bool is_store = false;
         if (!agx2_stack_op_info(I, &is_store, &item)) {
            agx2_flush_stack_run(run, run_len, run_is_store);
            run_len = 0;
            continue;
         }

         if (run_len > 0 &&
             (is_store != run_is_store || run_len == ARRAY_SIZE(run) ||
              agx_stack_run_conflicts(run, run_len, &item, is_store))) {
            agx2_flush_stack_run(run, run_len, run_is_store);
            run_len = 0;
         }

         run_is_store = is_store;
         run[run_len++] = item;
      }

      agx2_flush_stack_run(run, run_len, run_is_store);
   }
}

void
agx_lower_spill(agx_context *ctx)
{
   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_MOV || (!I->dest[0].memory && !I->src[0].memory))
         continue;

      enum agx_size size = I->dest[0].size;
      unsigned channels = agx_channels(I->dest[0]);

      assert(size == I->src[0].size);
      assert(channels == agx_channels(I->src[0]));

      /* Texture gradient sources can be vec6, and if such a vector is spilled,
       * we need to be able to spill/fill a vec6. Since stack_store/stack_load
       * only work up to four 32-bit words, we break up into (at most) vec4
       * components, or vec2 for 64-bit values, which take two words each.
       */
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      unsigned chunk = size == AGX_SIZE_64 ? 2 : 4;

      for (unsigned c = 0; c < channels; c += chunk) {
         spill_fill(&b, I, size, MIN2(channels - c, chunk), c);
      }

      agx_remove_instruction(I);
   }

   if (!ctx->key || ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2)
      agx2_coalesce_stack_runs(ctx);
}

static bool
agx3_static_scalar_stack_info(agx_instr *I, bool *is_store_out,
                              struct agx_stack_run_item *out)
{
   const bool is_store = I->op == AGX_OPCODE_STACK_STORE;
   if (!is_store && I->op != AGX_OPCODE_STACK_LOAD)
      return false;

   if (I->nr_dests != (is_store ? 0 : 1) ||
       I->nr_srcs != (is_store ? 2 : 1) || I->memory_is_packed ||
       I->mask != 1 ||
       (I->format != AGX_FORMAT_I16 && I->format != AGX_FORMAT_I32) ||
       I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start)
      return false;

   const bool wide = I->format == AGX_FORMAT_I32;
   const unsigned halves = wide ? 2u : 1u;
   const unsigned elem_B = wide ? 4u : 2u;
   const agx_index data = is_store ? I->src[0] : I->dest[0];
   const agx_index offset = I->src[is_store ? 1 : 0];

   if (data.type != AGX_INDEX_REGISTER || data.memory || data.abs || data.neg ||
       (data.cache && data.discard) ||
       (!is_store && (data.discard || data.kill)) ||
       data.size != (wide ? AGX_SIZE_32 : AGX_SIZE_16) ||
       agx_channels(data) != 1 || (wide && (data.value & 1u) != 0) ||
       data.value + halves > AGX_NUM_REGS)
      return false;

   if (offset.type != AGX_INDEX_IMMEDIATE || offset.memory || offset.neg ||
       offset.cache || offset.discard || offset.kill ||
       offset.size != AGX_SIZE_16 || agx_channels(offset) != 1 ||
       (offset.value & (elem_B - 1u)) != 0 ||
       offset.value + elem_B > 0x10000u)
      return false;

   *is_store_out = is_store;
   *out = (struct agx_stack_run_item){
      .I = I,
      .format = I->format,
      .reg = data.value,
      .off = offset.value,
      .nr = 1,
      .halves = halves,
      .elem_B = elem_B,
      .scoreboard = I->scoreboard,
      .kill = is_store ? data.kill : false,
   };
   return true;
}

static void
agx3_flush_i16_pair_run(struct agx_stack_run_item *run, unsigned run_len,
                        bool is_store)
{
   if (run_len < 2)
      return;

   bool consumed[64] = {false};
   for (unsigned i = 0; i < run_len; ++i) {
      if (consumed[i] || run[i].format != AGX_FORMAT_I16)
         continue;

      const unsigned reg = run[i].reg;
      const unsigned off = run[i].off;
      if ((reg & 1u) != 0 || reg > 254u || (off & 3u) != 0 || off > 0xfffcu)
         continue;

      for (unsigned k = 0; k < run_len; ++k) {
         if (k == i || consumed[k] || run[k].format != AGX_FORMAT_I16)
            continue;
         if (run[k].reg != reg + 1u || run[k].off != off + 2u ||
             run[k].scoreboard != run[i].scoreboard)
            continue;

         agx_instr *lo = run[i].I;
         agx_instr *hi = run[k].I;
         lo->format = AGX_FORMAT_I32;
         if (is_store) {
            lo->src[0].size = AGX_SIZE_32;
            lo->src[0].kill = lo->src[0].kill && hi->src[0].kill;
            lo->src[0].discard = lo->src[0].discard && hi->src[0].discard;
            lo->src[0].cache = lo->src[0].cache && hi->src[0].cache;
         } else {
            lo->dest[0].size = AGX_SIZE_32;
            lo->dest[0].cache = lo->dest[0].cache && hi->dest[0].cache;
            lo->dest[0].discard = false;
            lo->dest[0].kill = false;
         }
         agx_remove_instruction(hi);
         consumed[i] = true;
         consumed[k] = true;
         break;
      }
   }
}

/*
 * Pair adjacent aligned scalar 16-bit static TPS accesses within a pure run
 * into single 32-bit W32 accesses, halving TPS instruction count and
 * scoreboard traffic across AGX3B/AGX3C/AGX3D.
 */
static void
agx3_widen_scalar_i16_stack_runs(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      struct agx_stack_run_item run[64];
      unsigned run_len = 0;
      bool run_is_store = false;

      agx_foreach_instr_in_block_safe(block, I) {
         struct agx_stack_run_item item;
         bool is_store = false;
         if (!agx3_static_scalar_stack_info(I, &is_store, &item)) {
            agx3_flush_i16_pair_run(run, run_len, run_is_store);
            run_len = 0;
            continue;
         }

         if (run_len > 0 &&
             (is_store != run_is_store || run_len == ARRAY_SIZE(run) ||
              agx_stack_run_conflicts(run, run_len, &item, is_store))) {
            agx3_flush_i16_pair_run(run, run_len, run_is_store);
            run_len = 0;
         }

         run_is_store = is_store;
         run[run_len++] = item;
      }

      agx3_flush_i16_pair_run(run, run_len, run_is_store);
   }
}

static bool
agx3_reg_overlaps(agx_index a, agx_index b)
{
   if (a.memory || b.memory || a.type != AGX_INDEX_REGISTER ||
       b.type != AGX_INDEX_REGISTER)
      return false;

   return a.value < b.value + agx_index_size_16(b) &&
          b.value < a.value + agx_index_size_16(a);
}

static bool
agx3_reg_overlaps_half(agx_index a, unsigned half)
{
   if (a.memory || a.type != AGX_INDEX_REGISTER)
      return false;

   return half >= a.value && half < a.value + agx_index_size_16(a);
}

static bool
agx3_instr_reads_half(const agx_instr *I, unsigned half)
{
   agx_foreach_src(I, s) {
      if (agx3_reg_overlaps_half(I->src[s], half))
         return true;
   }
   return false;
}

static bool
agx3_instr_writes_half(const agx_instr *I, unsigned half)
{
   agx_foreach_dest(I, d) {
      if (agx3_reg_overlaps_half(I->dest[d], half))
         return true;
   }
   return false;
}

static bool
agx3_static_stack_byte_range(const agx_instr *I, uint32_t *start_B,
                             uint32_t *end_B)
{
   const bool is_store = I->op == AGX_OPCODE_STACK_STORE;
   if (!is_store && I->op != AGX_OPCODE_STACK_LOAD)
      return false;

   if (I->nr_dests != (is_store ? 0 : 1) ||
       I->nr_srcs != (is_store ? 2 : 1) || I->memory_is_packed || !I->mask ||
       (I->mask & ~0xfu))
      return false;

   unsigned elem_B;
   if (I->format == AGX_FORMAT_I16)
      elem_B = 2;
   else if (I->format == AGX_FORMAT_I32)
      elem_B = 4;
   else
      return false;

   const agx_index off = I->src[is_store ? 1 : 0];
   if (off.type != AGX_INDEX_IMMEDIATE || off.memory || off.neg)
      return false;

   const unsigned span_chans = util_last_bit(I->mask);
   const uint32_t start = off.value;
   const uint32_t bytes = span_chans * elem_B;
   if (bytes == 0 || start > UINT32_MAX - bytes)
      return false;

   *start_B = start;
   *end_B = start + bytes;
   return true;
}

static bool
agx3_stack_pair_intervening_ok(const agx_instr *J)
{
   if (J->agx3_tex_coord_stage || J->agx3_tex_coord_component ||
       J->agx3_tex_coord_start || J->agx3_tex_coords_staged ||
       J->agx3_inline_stage || agx_texture_resource(J))
      return false;

   switch (J->op) {
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE: {
      uint32_t s = 0, e = 0;
      if (!agx3_static_stack_byte_range(J, &s, &e))
         return false;
      if (J->op == AGX_OPCODE_STACK_LOAD &&
          (J->dest[0].type != AGX_INDEX_REGISTER || J->dest[0].memory ||
           J->dest[0].value == 0))
         return false;
      break;
   }
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
      if (J->nr_dests != 1 || J->dest[0].type != AGX_INDEX_REGISTER ||
          J->dest[0].memory || J->dest[0].value == 0)
         return false;
      break;
   default: {
      const struct agx_opcode_info info = agx_opcodes_info[J->op];
      if (!info.can_eliminate || !info.can_reorder ||
          info.schedule_class != AGX_SCHEDULE_CLASS_NONE)
         return false;
      if (J->nr_dests == 0)
         return false;
      agx_foreach_dest(J, d) {
         if (agx_is_null(J->dest[d]))
            continue;
         if (J->dest[d].type != AGX_INDEX_REGISTER || J->dest[d].memory ||
             J->dest[d].value == 0)
            return false;
      }
      break;
   }
   }

   agx_foreach_src(J, s) {
      if (J->src[s].memory)
         return false;
      if (J->src[s].type != AGX_INDEX_REGISTER &&
          J->src[s].type != AGX_INDEX_UNIFORM &&
          J->src[s].type != AGX_INDEX_IMMEDIATE &&
          J->src[s].type != AGX_INDEX_NULL)
         return false;
   }

   return true;
}

static void
agx3_apply_w32_pair(agx_instr *keep, agx_instr *drop, unsigned lo_reg,
                    unsigned lo_off, bool is_store, bool kill_ok)
{
   keep->format = AGX_FORMAT_I32;
   if (is_store) {
      keep->src[0].value = lo_reg;
      keep->src[0].size = AGX_SIZE_32;
      keep->src[0].kill =
         kill_ok && keep->src[0].kill && drop->src[0].kill;
      keep->src[0].discard =
         kill_ok && keep->src[0].discard && drop->src[0].discard;
      keep->src[0].cache = keep->src[0].cache && drop->src[0].cache;
      keep->src[1] = agx_immediate(lo_off);
   } else {
      keep->dest[0].value = lo_reg;
      keep->dest[0].size = AGX_SIZE_32;
      keep->dest[0].cache = keep->dest[0].cache && drop->dest[0].cache;
      keep->dest[0].discard = false;
      keep->dest[0].kill = false;
      keep->src[0] = agx_immediate(lo_off);
   }
   agx_remove_instruction(drop);
}

/*
 * Pair aligned scalar 16-bit static TPS loads or stores separated by a small
 * window of independent instructions into a single 32-bit W32 access.
 *
 * For loads, try hoisting the second load to the first, sinking the first to
 * the second, or hoisting a single disjoint intervening stack_store of the
 * second load's half before the first load so both halves merge cleanly.
 * For stores, try sinking the first store to the second or hoisting the second
 * store to the first.
 */
static void
agx3_widen_scalar_i16_stack_window(agx_context *ctx)
{
   const unsigned max_window = 16;

   agx_foreach_block(ctx, block) {
      for (struct list_head *pos = block->instructions.next;
           pos != &block->instructions;) {
         agx_instr *first = list_entry(pos, agx_instr, link);
         struct list_head *next_pos = pos->next;
         struct agx_stack_run_item a;
         bool is_store = false;
         if (!agx3_static_scalar_stack_info(first, &is_store, &a) ||
             a.format != AGX_FORMAT_I16 || a.reg == 0) {
            pos = next_pos;
            continue;
         }

         const unsigned want_reg = a.reg ^ 1u;
         const unsigned lo_reg = a.reg & ~1u;
         const unsigned want_off = (a.reg & 1u) ? (a.off - 2u) : (a.off + 2u);
         const unsigned lo_off = (a.reg & 1u) ? want_off : a.off;
         if (lo_reg == 0 || lo_reg > 254u || (lo_off & 3u) != 0 ||
             lo_off > 0xfffcu || ((a.reg & 1u) && a.off < 2u)) {
            pos = next_pos;
            continue;
         }

         bool can_hoist_second = true;
         bool can_sink_first = true;
         bool hoist_store_kill_ok = true;
         agx_instr *hoist_blocker_store = NULL;
         bool hoist_blocker_valid = true;

         struct list_head *cur = first->link.next;
         for (unsigned dist = 0;
              dist < max_window && cur != &block->instructions;
              ++dist, cur = cur->next) {
            agx_instr *J = list_entry(cur, agx_instr, link);

            struct agx_stack_run_item b;
            bool b_is_store = false;
            if (agx3_static_scalar_stack_info(J, &b_is_store, &b) &&
                b_is_store == is_store && b.format == AGX_FORMAT_I16 &&
                b.reg == want_reg && b.off == want_off &&
                b.scoreboard == a.scoreboard) {
               if (!is_store) {
                  if (can_hoist_second) {
                     agx3_apply_w32_pair(first, J, lo_reg, lo_off, false, true);
                     next_pos = first->link.next;
                     break;
                  }
                  if (can_sink_first) {
                     agx3_apply_w32_pair(J, first, lo_reg, lo_off, false, true);
                     break;
                  }
                  if (hoist_blocker_valid && hoist_blocker_store) {
                     uint32_t s_start = 0, s_end = 0;
                     bool can_move_store = agx3_static_stack_byte_range(
                        hoist_blocker_store, &s_start, &s_end);
                     if (can_move_store &&
                         (lo_off < s_end && s_start < lo_off + 4u))
                        can_move_store = false;
                     for (struct list_head *p = &first->link;
                          can_move_store && p != &hoist_blocker_store->link;
                          p = p->next) {
                        agx_instr *K = list_entry(p, agx_instr, link);
                        if (K != first && !agx3_stack_pair_intervening_ok(K)) {
                           can_move_store = false;
                           break;
                        }
                        agx_foreach_dest(K, d) {
                           if (agx3_reg_overlaps(K->dest[d],
                                                 hoist_blocker_store->src[0]))
                              can_move_store = false;
                        }
                        agx_foreach_src(K, s) {
                           if (agx3_reg_overlaps(K->src[s],
                                                 hoist_blocker_store->src[0]))
                              can_move_store = false;
                        }
                        if (K->op == AGX_OPCODE_STACK_LOAD ||
                            K->op == AGX_OPCODE_STACK_STORE) {
                           uint32_t ks = 0, ke = 0;
                           if (!agx3_static_stack_byte_range(K, &ks, &ke) ||
                               (ks < s_end && s_start < ke))
                              can_move_store = false;
                        }
                     }
                     if (can_move_store) {
                        list_del(&hoist_blocker_store->link);
                        list_addtail(&hoist_blocker_store->link, &first->link);
                        agx3_apply_w32_pair(first, J, lo_reg, lo_off, false,
                                            true);
                        next_pos = first->link.next;
                        break;
                     }
                  }
               } else {
                  if (can_sink_first) {
                     agx3_apply_w32_pair(J, first, lo_reg, lo_off, true, true);
                     break;
                  }
                  if (can_hoist_second) {
                     agx3_apply_w32_pair(first, J, lo_reg, lo_off, true,
                                         hoist_store_kill_ok);
                     next_pos = first->link.next;
                     break;
                  }
               }
               break;
            }

            if (!agx3_stack_pair_intervening_ok(J))
               break;

            uint32_t j_start = 0, j_end = 0;
            const bool j_is_stack =
               J->op == AGX_OPCODE_STACK_LOAD ||
               J->op == AGX_OPCODE_STACK_STORE;
            if (j_is_stack)
               agx3_static_stack_byte_range(J, &j_start, &j_end);

            if (!is_store) {
               const bool writes_want = agx3_instr_writes_half(J, want_reg);
               const bool reads_want = agx3_instr_reads_half(J, want_reg);
               const bool stores_want_off =
                  J->op == AGX_OPCODE_STACK_STORE &&
                  (want_off < j_end && j_start < want_off + 2u);

               if (writes_want || stores_want_off) {
                  can_hoist_second = false;
                  hoist_blocker_valid = false;
               } else if (reads_want) {
                  can_hoist_second = false;
                  if (hoist_blocker_valid &&
                      J->op == AGX_OPCODE_STACK_STORE &&
                      !hoist_blocker_store) {
                     hoist_blocker_store = J;
                  } else {
                     hoist_blocker_valid = false;
                  }
               }

               if (agx3_instr_reads_half(J, a.reg) ||
                   agx3_instr_writes_half(J, a.reg) ||
                   (J->op == AGX_OPCODE_STACK_STORE &&
                    (a.off < j_end && j_start < a.off + 2u))) {
                  can_sink_first = false;
               }
            } else {
               if (agx3_instr_writes_half(J, a.reg) ||
                   (j_is_stack && (a.off < j_end && j_start < a.off + 2u)))
                  can_sink_first = false;

               if (agx3_instr_writes_half(J, want_reg) ||
                   (j_is_stack &&
                    (want_off < j_end && j_start < want_off + 2u)))
                  can_hoist_second = false;
               else if (agx3_instr_reads_half(J, want_reg))
                  hoist_store_kill_ok = false;
            }

            if (!can_hoist_second && !can_sink_first &&
                (!hoist_blocker_valid || is_store))
               break;
         }

         pos = next_pos;
      }
   }
}

/*
 * Split a multi-component thread-private-storage access into scalar static TPS
 * instructions for AGX3, widening aligned 16-bit pairs (even GPR half and
 * 4-byte-aligned stack offset) directly to grounded 32-bit W32 forms.
 *
 * G17P/G17S grounded static TPS forms move a single 16-bit (W16) or 32-bit
 * (W32) component: agx3_translate_static_spill() admits `mask == 1` only, and
 * the AGX3 slot allocator describes the TPS tokens the same way. Any wider
 * access failed the whole shader closed -- so a vec4 spill, or a vector
 * element of a scratch-lowered array, was unencodable regardless of what the
 * shader computed. That silently capped shader complexity across the driver.
 *
 * Splitting needs no new encoding: `mask` is always contiguous from component
 * zero (both producers build it with BITFIELD_MASK), the components live in
 * consecutive registers, and their stack slots are consecutive, so scalar W16
 * and aligned-pair W32 accesses are exactly equivalent. Both producers are
 * covered by running after register allocation: agx_lower_spill()'s real
 * spills and agx_emit_{load,store}_scratch()'s NIR scratch access.
 *
 * Restricted to 16-bit and 32-bit components with an immediate offset -- the
 * domain the scalar TPS forms are witnessed at. A spilled 64-bit scalar is
 * represented as an I32 mask of two consecutive words, so reinterpret those
 * two halves as independent W32 copies as well. Anything else is left exactly
 * as it was and still refuses, rather than being split into something
 * unwitnessed. AGX2 never reaches here, so none of its bytes change.
 */
void
agx3_split_vector_stack_access(agx_context *ctx)
{
   agx_foreach_instr_global_safe(ctx, I) {
      const bool is_store = I->op == AGX_OPCODE_STACK_STORE;
      if (!is_store && I->op != AGX_OPCODE_STACK_LOAD)
         continue;

      const unsigned nr = util_bitcount(I->mask);
      if (nr <= 1)
         continue;

      /* Only a contiguous mask starting at component 0 is a plain vector. */
      if (I->mask != BITFIELD_MASK(nr))
         continue;

      const agx_index data = is_store ? I->src[0] : I->dest[0];
      const agx_index offset = I->src[is_store ? 1 : 0];
      const enum agx_size size = I->format == AGX_FORMAT_I32   ? AGX_SIZE_32
                                 : I->format == AGX_FORMAT_I16 ? AGX_SIZE_16
                                                               : AGX_SIZE_64;
      const bool split_64_as_32 =
         size == AGX_SIZE_32 && data.size == AGX_SIZE_64 &&
         nr == 2 * agx_channels(data);
      if (size == AGX_SIZE_64 || offset.type != AGX_INDEX_IMMEDIATE ||
          (data.size != size && !split_64_as_32))
         continue;

      /* IR register values are 16-bit halves: a 32-bit component is two of
       * them and occupies four stack bytes, a 16-bit one is one and two. */
      const unsigned halves = agx_size_align_16(size);
      const bool can_widen_i16 =
         size == AGX_SIZE_16 && !I->memory_is_packed &&
         data.type == AGX_INDEX_REGISTER && !data.memory && !data.abs &&
         !data.neg && !(data.cache && data.discard) &&
         (is_store || (!data.discard && !data.kill)) &&
         !offset.memory && !offset.neg && !offset.cache && !offset.discard &&
         !offset.kill && offset.size == AGX_SIZE_16 &&
         agx_channels(offset) == 1 && !I->agx3_tex_coord_stage &&
         !I->agx3_tex_coord_component && !I->agx3_tex_coord_start;
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      for (unsigned c = 0; c < nr;) {
         const unsigned reg = data.value + c * halves;
         const unsigned off_B = offset.value + c * halves * 2u;

         if (can_widen_i16 && c + 1 < nr && (reg & 1u) == 0 && reg <= 254u &&
             (off_B & 3u) == 0 && off_B <= 0xfffcu) {
            agx_index comp = data;
            comp.value = reg;
            comp.channels_m1 = 0;
            comp.size = AGX_SIZE_32;

            const agx_index off = agx_immediate(off_B);
            if (is_store)
               agx_stack_store(&b, comp, off, AGX_FORMAT_I32, 1);
            else
               agx_stack_load_to(&b, comp, off, AGX_FORMAT_I32, 1);
            c += 2;
            continue;
         }

         agx_index comp = data;
         comp.value = reg;
         comp.channels_m1 = 0;
         comp.size = size;

         const agx_index off = agx_immediate(off_B);
         if (is_store)
            agx_stack_store(&b, comp, off, I->format, 1);
         else
            agx_stack_load_to(&b, comp, off, I->format, 1);
         c += 1;
      }

      agx_remove_instruction(I);
   }

   agx3_widen_scalar_i16_stack_runs(ctx);
   agx3_widen_scalar_i16_stack_window(ctx);
}
