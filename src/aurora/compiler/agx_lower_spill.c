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
}
