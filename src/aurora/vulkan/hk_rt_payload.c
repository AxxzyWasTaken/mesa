/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_rt_payload.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

/* Words of a stage's own frame that are tracked. */
#define FRAME_WORDS 4096

/* A stage addresses its own frame with constants, and the payload it was given
 * relative to load_shader_call_data_offset. */
enum base {
   BASE_FRAME,
   BASE_PAYLOAD,
   BASE_UNKNOWN,
};

struct call_site {
   uint32_t word;
   bool callable;
};

struct frame {
   BITSET_DECLARE(reads, FRAME_WORDS);
   struct util_dynarray sites;
   bool unknown;
};

static enum base
resolve(nir_def *offset, uint32_t *constant)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(offset, 0));
   *constant = 0;

   while (true) {
      if (nir_scalar_is_const(s)) {
         *constant += nir_scalar_as_uint(s);
         return BASE_FRAME;
      }
      if (nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) ==
             nir_intrinsic_load_shader_call_data_offset_lvp)
         return BASE_PAYLOAD;
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
         return BASE_UNKNOWN;

      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a)) {
         *constant += nir_scalar_as_uint(a);
         s = b;
      } else if (nir_scalar_is_const(b)) {
         *constant += nir_scalar_as_uint(b);
         s = a;
      } else {
         return BASE_UNKNOWN;
      }
   }
}

/* The words [*first, *last] that component c of an access touches. */
static void
component_words(uint32_t offset, unsigned c, unsigned bit_size, uint32_t *first,
                uint32_t *last)
{
   const uint32_t start = offset + c * (bit_size / 8);
   *first = start / 4;
   *last = (start + bit_size / 8 - 1) / 4;
}

static bool
is_callee(const nir_shader *stage)
{
   return stage->info.stage == MESA_SHADER_ANY_HIT ||
          stage->info.stage == MESA_SHADER_CLOSEST_HIT ||
          stage->info.stage == MESA_SHADER_MISS;
}

/* The payload source of a call, or -1. */
static int
payload_src(const nir_intrinsic_instr *intr, bool *callable)
{
   *callable = intr->intrinsic == nir_intrinsic_execute_callable;
   switch (intr->intrinsic) {
   case nir_intrinsic_trace_ray:
   case nir_intrinsic_hit_object_trace_ray:
      return 10;
   case nir_intrinsic_hit_object_execute_shader:
   case nir_intrinsic_execute_callable:
      return 1;
   default:
      return -1;
   }
}

/* Find the stage's calls and what it reads of its frame, and add what it reads
 * of its payload to `use`, if that is given. */
static void
scan(nir_shader *stage, struct frame *frame, struct hk_rt_payload_use *use)
{
   const bool is_callable = stage->info.stage == MESA_SHADER_CALLABLE;

   nir_foreach_block(block, nir_shader_get_entrypoint(stage)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         uint32_t offset;

         if (intr->intrinsic == nir_intrinsic_load_scratch) {
            const nir_component_mask_t read = nir_def_components_read(&intr->def);
            const enum base base = resolve(intr->src[0].ssa, &offset);
            BITSET_WORD *payload_reads =
               !use ? NULL : is_callable ? use->callable_reads : use->callee_reads;
            if (base == BASE_UNKNOWN) {
               /* An array index: somewhere in this frame or this payload. */
               if (read) {
                  memset(frame->reads, 0xff, sizeof(frame->reads));
                  if (payload_reads)
                     memset(payload_reads, 0xff, sizeof(use->callee_reads));
               }
               continue;
            }
            u_foreach_bit(c, read) {
               uint32_t first, last;
               component_words(offset, c, intr->def.bit_size, &first, &last);
               for (uint32_t w = first; w <= last; ++w) {
                  if (base == BASE_FRAME) {
                     if (w < FRAME_WORDS)
                        BITSET_SET(frame->reads, w);
                  } else if (payload_reads && w < HK_RT_PAYLOAD_WORDS) {
                     BITSET_SET(payload_reads, w);
                  }
               }
            }
            continue;
         }

         bool callable;
         const int src = payload_src(intr, &callable);
         if (src < 0)
            continue;
         const enum base base = resolve(intr->src[src].ssa, &offset);
         if (base == BASE_FRAME && !(offset & 3)) {
            struct call_site site = {offset / 4, callable};
            util_dynarray_append(&frame->sites, site);
         } else if (base != BASE_PAYLOAD || offset || callable != is_callable) {
            /* Passing on its own payload adds no reader: callees read the same
             * words that this stage was given. */
            frame->unknown = true;
         }
      }
   }
}

void
hk_rt_payload_gather(nir_shader *stage, struct hk_rt_payload_use *use)
{
   /* An intersection shader has no payload and calls nothing. */
   if (stage->info.stage == MESA_SHADER_INTERSECTION)
      return;

   struct frame *frame = rzalloc(NULL, struct frame);
   util_dynarray_init(&frame->sites, frame);
   scan(stage, frame, use);
   use->unknown |= frame->unknown;

   util_dynarray_foreach(&frame->sites, struct call_site, site) {
      /* What a callable leaves behind is never removed. */
      if (site->callable)
         continue;
      for (uint32_t w = 0; w < HK_RT_PAYLOAD_WORDS; ++w) {
         if (site->word >= FRAME_WORDS - w ||
             BITSET_TEST(frame->reads, site->word + w))
            BITSET_SET(use->caller_reads, w);
      }
   }
   ralloc_free(frame);
}

static bool
payload_word_read(const BITSET_WORD *reads, uint32_t w)
{
   return w >= HK_RT_PAYLOAD_WORDS || BITSET_TEST(reads, w);
}

static bool
frame_word_read(const struct frame *frame, const struct hk_rt_payload_use *use,
                uint32_t w)
{
   if (w >= FRAME_WORDS || BITSET_TEST(frame->reads, w))
      return true;
   util_dynarray_foreach(&frame->sites, struct call_site, site) {
      /* The size of the payload is not known: it could reach to the end. */
      if (w >= site->word &&
          payload_word_read(site->callable ? use->callable_reads
                                           : use->callee_reads, w - site->word))
         return true;
   }
   return false;
}

bool
hk_rt_payload_remove_dead_stores(nir_shader *stage,
                                 const struct hk_rt_payload_use *use)
{
   /* Any-hit and closest-hit shaders read what an intersection shader leaves in
    * its frame. */
   if (use->unknown || stage->info.stage == MESA_SHADER_INTERSECTION)
      return false;

   struct frame *frame = rzalloc(NULL, struct frame);
   util_dynarray_init(&frame->sites, frame);
   scan(stage, frame, NULL);

   nir_function_impl *impl = nir_shader_get_entrypoint(stage);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         uint32_t offset;
         const enum base base = resolve(intr->src[1].ssa, &offset);
         if (base == BASE_UNKNOWN ||
             (base == BASE_PAYLOAD && !is_callee(stage)))
            continue;

         nir_def *value = intr->src[0].ssa;
         const unsigned mask = nir_intrinsic_write_mask(intr);
         unsigned live = 0;
         u_foreach_bit(c, mask) {
            uint32_t first, last;
            component_words(offset, c, value->bit_size, &first, &last);
            for (uint32_t w = first; w <= last; ++w) {
               if (base == BASE_FRAME
                      ? frame_word_read(frame, use, w)
                      : payload_word_read(use->callee_reads, w) ||
                           payload_word_read(use->caller_reads, w))
                  live |= BITFIELD_BIT(c);
            }
         }
         if (live == mask)
            continue;

         b.cursor = nir_before_instr(instr);
         while (live) {
            int start, count;
            u_bit_scan_consecutive_range(&live, &start, &count);
            const unsigned skip = start * (value->bit_size / 8);
            const unsigned align_mul = nir_intrinsic_align_mul(intr);
            nir_store_scratch(
               &b, nir_channels(&b, value, BITFIELD_RANGE(start, count)),
               nir_iadd_imm(&b, intr->src[1].ssa, skip), .align_mul = align_mul,
               .align_offset =
                  (nir_intrinsic_align_offset(intr) + skip) & (align_mul - 1),
               .write_mask = BITFIELD_MASK(count));
         }
         nir_instr_remove(instr);
         progress = true;
      }
   }

   ralloc_free(frame);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
