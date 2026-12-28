/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_rt_payload.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/* A stage addresses its own frame with constants (or frame-local expressions
 * independent of load_shader_call_data_offset), and the payload it was given
 * relative to load_shader_call_data_offset. */
enum base {
   BASE_FRAME,
   BASE_PAYLOAD,
   BASE_FRAME_DYNAMIC,
   BASE_PAYLOAD_DYNAMIC,
   BASE_UNKNOWN,
};

struct call_site {
   uint32_t word;
   bool callable;
};

struct frame {
   BITSET_DECLARE(reads, HK_RT_FRAME_WORDS);
   struct util_dynarray sites;
   bool unknown;
};

static bool
is_callee_stage(mesa_shader_stage stage)
{
   return stage == MESA_SHADER_ANY_HIT ||
          stage == MESA_SHADER_CLOSEST_HIT ||
          stage == MESA_SHADER_MISS;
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

/* Check whether load_shader_call_data_offset_lvp can escape into memory or a
 * non-address operand (which would let a later load_scratch secretly carry it). */
static bool
call_data_offset_escapes(nir_function_impl *impl)
{
   nir_def *queue[256];
   unsigned head = 0, tail = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_shader_call_data_offset_lvp)
            continue;
         if (tail >= ARRAY_SIZE(queue))
            return true;
         queue[tail++] = &intr->def;
      }
   }

   if (tail == 0)
      return false;

   struct set *visited = _mesa_pointer_set_create(NULL);
   for (unsigned i = 0; i < tail; ++i)
      _mesa_set_add(visited, queue[i]);

   bool escapes = false;
   while (head < tail && !escapes) {
      nir_def *def = queue[head++];
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            escapes = true;
            break;
         }
         nir_instr *parent = nir_src_use_instr(use);
         if (parent->type == nir_instr_type_alu ||
             parent->type == nir_instr_type_phi) {
            nir_def *next = nir_instr_def(parent);
            if (!_mesa_set_search(visited, next)) {
               if (tail >= ARRAY_SIZE(queue)) {
                  escapes = true;
                  break;
               }
               _mesa_set_add(visited, next);
               queue[tail++] = next;
            }
            continue;
         }
         if (parent->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
            if (intr->intrinsic == nir_intrinsic_load_scratch &&
                use == &intr->src[0])
               continue;
            if (intr->intrinsic == nir_intrinsic_store_scratch &&
                use == &intr->src[1])
               continue;
            bool callable;
            int psrc = payload_src(intr, &callable);
            if (psrc >= 0 && use == &intr->src[psrc])
               continue;
         }
         escapes = true;
         break;
      }
   }

   _mesa_set_destroy(visited, NULL);
   return escapes;
}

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

/* Sound overflow-checked [lo, hi] unsigned 32-bit byte offset bounds. */
static bool
offset_bounds(nir_scalar s, uint32_t *lo, uint32_t *hi, unsigned depth)
{
   if (depth > 16 || s.def->bit_size != 32)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *lo = *hi = nir_scalar_as_uint(s);
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   uint32_t a0, a1, b0, b1, c0, c1;

   switch (op) {
   case nir_op_iadd:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1))
         return false;
      if ((uint64_t)a1 + b1 > UINT32_MAX)
         return false;
      *lo = a0 + b0;
      *hi = a1 + b1;
      return true;

   case nir_op_isub:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1))
         return false;
      if (a0 < b1)
         return false;
      *lo = a0 - b1;
      *hi = a1 - b0;
      return true;

   case nir_op_imul:
   case nir_op_amul:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1))
         return false;
      if ((uint64_t)a1 * b1 > UINT32_MAX)
         return false;
      *lo = a0 * b0;
      *hi = a1 * b1;
      return true;

   case nir_op_imad:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 2), &c0, &c1, depth + 1))
         return false;
      if ((uint64_t)a1 * b1 + c1 > UINT32_MAX)
         return false;
      *lo = a0 * b0 + c0;
      *hi = a1 * b1 + c1;
      return true;

   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      const uint32_t shift = nir_scalar_as_uint(sh) & 31u;
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1))
         return false;
      if (((uint64_t)a1 << shift) > UINT32_MAX)
         return false;
      *lo = a0 << shift;
      *hi = a1 << shift;
      return true;
   }

   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      const uint32_t shift = nir_scalar_as_uint(sh) & 31u;
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1))
         return false;
      *lo = a0 >> shift;
      *hi = a1 >> shift;
      return true;
   }

   case nir_op_umin: {
      const bool ba =
         offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1);
      const bool bb =
         offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1);
      if (ba && bb) {
         *lo = MIN2(a0, b0);
         *hi = MIN2(a1, b1);
         return true;
      }
      if (ba) {
         *lo = 0;
         *hi = a1;
         return true;
      }
      if (bb) {
         *lo = 0;
         *hi = b1;
         return true;
      }
      return false;
   }

   case nir_op_iand: {
      nir_scalar sa = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sb = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sb)) {
         const uint32_t mask = nir_scalar_as_uint(sb);
         *lo = 0;
         *hi = offset_bounds(sa, &a0, &a1, depth + 1) ? MIN2(mask, a1) : mask;
         return true;
      }
      if (nir_scalar_is_const(sa)) {
         const uint32_t mask = nir_scalar_as_uint(sa);
         *lo = 0;
         *hi = offset_bounds(sb, &b0, &b1, depth + 1) ? MIN2(mask, b1) : mask;
         return true;
      }
      return false;
   }

   case nir_op_ior:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 0), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 1), &b0, &b1, depth + 1))
         return false;
      if ((uint64_t)a1 + b1 > UINT32_MAX)
         return false;
      *lo = MAX2(a0, b0);
      *hi = a1 + b1;
      return true;

   case nir_op_bcsel:
      if (!offset_bounds(nir_scalar_chase_alu_src(s, 1), &a0, &a1, depth + 1) ||
          !offset_bounds(nir_scalar_chase_alu_src(s, 2), &b0, &b1, depth + 1))
         return false;
      *lo = MIN2(a0, b0);
      *hi = MAX2(a1, b1);
      return true;

   case nir_op_u2u32: {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      if (src.def->bit_size < 32) {
         *lo = 0;
         *hi = BITFIELD_MASK(src.def->bit_size);
         return true;
      }
      return false;
   }

   case nir_op_b2i32:
      *lo = 0;
      *hi = 1;
      return true;

   default:
      return false;
   }
}

/* Return 0 if `def` definitely does not reach load_shader_call_data_offset_lvp,
 * 1 if it does, or -1 if the search budget was exhausted. */
static int
reaches_call_data_offset(nir_def *root)
{
   nir_def *stack[64];
   unsigned top = 0;
   struct set *visited = _mesa_pointer_set_create(NULL);
   unsigned budget = 64;

   stack[top++] = root;
   _mesa_set_add(visited, root);

   int result = 0;
   while (top > 0) {
      nir_def *def = stack[--top];
      nir_instr *instr = nir_def_instr(def);
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_shader_call_data_offset_lvp) {
            result = 1;
            break;
         }
         continue;
      }
      if (instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef)
         continue;
      if (instr->type != nir_instr_type_alu &&
          instr->type != nir_instr_type_phi) {
         result = -1;
         break;
      }
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < num_srcs; ++i) {
            nir_def *s = alu->src[i].src.ssa;
            if (_mesa_set_search(visited, s))
               continue;
            if (!budget || top >= ARRAY_SIZE(stack)) {
               result = -1;
               break;
            }
            budget--;
            _mesa_set_add(visited, s);
            stack[top++] = s;
         }
      } else {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(src, phi) {
            nir_def *s = src->src.ssa;
            if (_mesa_set_search(visited, s))
               continue;
            if (!budget || top >= ARRAY_SIZE(stack)) {
               result = -1;
               break;
            }
            budget--;
            _mesa_set_add(visited, s);
            stack[top++] = s;
         }
      }
      if (result < 0)
         break;
   }

   _mesa_set_destroy(visited, NULL);
   return result;
}

static enum base
classify_offset(nir_def *offset, bool cdo_escapes, uint32_t *constant,
                uint32_t *lo, uint32_t *hi, bool *bounded)
{
   *bounded = false;
   *lo = 0;
   *hi = UINT32_MAX;

   enum base exact = resolve(offset, constant);
   if (exact != BASE_UNKNOWN)
      return exact;

   if (cdo_escapes)
      return BASE_UNKNOWN;

   int cdo = reaches_call_data_offset(offset);
   if (cdo < 0)
      return BASE_UNKNOWN;

   if (cdo == 0) {
      *bounded = offset_bounds(nir_get_scalar(offset, 0), lo, hi, 0);
      return BASE_FRAME_DYNAMIC;
   }

   /* Peel `load_shader_call_data_offset_lvp + rel_expr` chains. */
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(offset, 0));
   uint32_t acc_lo = 0, acc_hi = 0;
   bool acc_bounded = true;
   unsigned steps = 0;
   while (steps++ < 16) {
      if (nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) ==
             nir_intrinsic_load_shader_call_data_offset_lvp) {
         *bounded = acc_bounded;
         if (acc_bounded) {
            *lo = acc_lo;
            *hi = acc_hi;
         }
         return BASE_PAYLOAD_DYNAMIC;
      }
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
         return BASE_UNKNOWN;

      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      int ca = reaches_call_data_offset(a.def);
      int cb = reaches_call_data_offset(b.def);
      if (ca == 1 && cb == 0) {
         uint32_t t0, t1;
         if (acc_bounded && offset_bounds(b, &t0, &t1, 0) &&
             (uint64_t)acc_hi + t1 <= UINT32_MAX) {
            acc_lo += t0;
            acc_hi += t1;
         } else {
            acc_bounded = false;
         }
         s = a;
      } else if (cb == 1 && ca == 0) {
         uint32_t t0, t1;
         if (acc_bounded && offset_bounds(a, &t0, &t1, 0) &&
             (uint64_t)acc_hi + t1 <= UINT32_MAX) {
            acc_lo += t0;
            acc_hi += t1;
         } else {
            acc_bounded = false;
         }
         s = b;
      } else {
         return BASE_UNKNOWN;
      }
   }
   return BASE_UNKNOWN;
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

static void
mark_word_range(BITSET_WORD *bits, uint32_t max_words, uint32_t first,
                uint32_t last, bool *beyond)
{
   if (last >= max_words && beyond)
      *beyond = true;
   if (first >= max_words)
      return;
   const uint32_t end = MIN2(last, max_words - 1);
   for (uint32_t w = first; w <= end; ++w)
      BITSET_SET(bits, w);
}

/* Find the stage's calls and what it reads of its frame, and add what it reads
 * and writes of its payload to `use`, if that is given. */
static void
scan_impl(nir_function_impl *impl, mesa_shader_stage stage, struct frame *frame,
          struct hk_rt_payload_use *use)
{
   const bool is_callable = stage == MESA_SHADER_CALLABLE;
   const bool is_callee = is_callee_stage(stage);
   const bool has_payload = is_callee || is_callable;
   const bool cdo_escapes = has_payload ? call_data_offset_escapes(impl) : false;

   BITSET_WORD *payload_reads =
      (!use || !has_payload) ? NULL
      : is_callable          ? use->callable_reads
                             : use->callee_reads;
   BITSET_WORD *payload_writes =
      (!use || !is_callee) ? NULL : use->callee_writes;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         uint32_t offset, lo, hi;
         bool bounded;

         if (intr->intrinsic == nir_intrinsic_load_scratch) {
            const nir_component_mask_t read = nir_def_components_read(&intr->def);
            if (!read)
               continue;
            const enum base base = classify_offset(
               intr->src[0].ssa, cdo_escapes, &offset, &lo, &hi, &bounded);
            const uint32_t access_bytes =
               intr->def.num_components * (intr->def.bit_size / 8);

            if (base == BASE_FRAME || base == BASE_PAYLOAD) {
               u_foreach_bit(c, read) {
                  uint32_t first, last;
                  component_words(offset, c, intr->def.bit_size, &first, &last);
                  if (base == BASE_FRAME) {
                     mark_word_range(frame->reads, HK_RT_FRAME_WORDS, first,
                                     last, NULL);
                  } else if (payload_reads) {
                     mark_word_range(payload_reads, HK_RT_PAYLOAD_WORDS, first,
                                     last,
                                     is_callee ? &use->callee_read_beyond
                                               : NULL);
                  }
               }
            } else if (base == BASE_FRAME_DYNAMIC) {
               if (bounded && access_bytes > 0 &&
                   (uint64_t)hi + access_bytes - 1 <= UINT32_MAX) {
                  mark_word_range(frame->reads, HK_RT_FRAME_WORDS, lo / 4,
                                  (hi + access_bytes - 1) / 4, NULL);
               } else {
                  memset(frame->reads, 0xff, sizeof(frame->reads));
               }
            } else if (base == BASE_PAYLOAD_DYNAMIC) {
               if (payload_reads) {
                  if (bounded && access_bytes > 0 &&
                      (uint64_t)hi + access_bytes - 1 <= UINT32_MAX) {
                     mark_word_range(payload_reads, HK_RT_PAYLOAD_WORDS, lo / 4,
                                     (hi + access_bytes - 1) / 4,
                                     is_callee ? &use->callee_read_beyond
                                               : NULL);
                  } else {
                     memset(payload_reads, 0xff, sizeof(use->callee_reads));
                     if (is_callee)
                        use->callee_read_beyond = true;
                  }
               }
            } else {
               memset(frame->reads, 0xff, sizeof(frame->reads));
               if (payload_reads) {
                  memset(payload_reads, 0xff, sizeof(use->callee_reads));
                  if (is_callee)
                     use->callee_read_beyond = true;
               }
            }
            continue;
         }

         if (intr->intrinsic == nir_intrinsic_store_scratch) {
            if (!payload_writes)
               continue;
            const unsigned wmask = nir_intrinsic_write_mask(intr);
            if (!wmask)
               continue;
            nir_def *value = intr->src[0].ssa;
            const uint32_t access_bytes =
               value->num_components * (value->bit_size / 8);
            const enum base base = classify_offset(
               intr->src[1].ssa, cdo_escapes, &offset, &lo, &hi, &bounded);

            if (base == BASE_PAYLOAD) {
               u_foreach_bit(c, wmask) {
                  uint32_t first, last;
                  component_words(offset, c, value->bit_size, &first, &last);
                  mark_word_range(payload_writes, HK_RT_PAYLOAD_WORDS, first,
                                  last, &use->callee_write_beyond);
               }
            } else if (base == BASE_PAYLOAD_DYNAMIC) {
               if (bounded && access_bytes > 0 &&
                   (uint64_t)hi + access_bytes - 1 <= UINT32_MAX) {
                  uint32_t first = lo / 4;
                  uint32_t last = (hi + access_bytes - 1) / 4;
                  mark_word_range(payload_writes, HK_RT_PAYLOAD_WORDS, first,
                                  last, &use->callee_write_beyond);
                  mark_word_range(use->callee_dyn_writes, HK_RT_PAYLOAD_WORDS,
                                  first, last, NULL);
               } else {
                  memset(payload_writes, 0xff, sizeof(use->callee_writes));
                  memset(use->callee_dyn_writes, 0xff,
                         sizeof(use->callee_dyn_writes));
                  use->callee_write_beyond = true;
               }
            } else if (base == BASE_UNKNOWN) {
               memset(payload_writes, 0xff, sizeof(use->callee_writes));
               memset(use->callee_dyn_writes, 0xff,
                      sizeof(use->callee_dyn_writes));
               use->callee_write_beyond = true;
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
         } else if (base != BASE_PAYLOAD || offset || callable != is_callable ||
                    !has_payload) {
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
   scan_impl(nir_shader_get_entrypoint(stage), stage->info.stage, frame, use);
   use->unknown |= frame->unknown;

   util_dynarray_foreach(&frame->sites, struct call_site, site) {
      /* What a callable leaves behind is never removed. */
      if (site->callable)
         continue;
      for (uint32_t w = 0; w < HK_RT_PAYLOAD_WORDS; ++w) {
         if (site->word >= HK_RT_FRAME_WORDS - w ||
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
   if (w >= HK_RT_FRAME_WORDS || BITSET_TEST(frame->reads, w))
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

void
hk_rt_payload_shared_site_liveness(struct nir_shader *raygen,
                                   const struct hk_rt_payload_use *use,
                                   struct hk_rt_shared_site_liveness *out)
{
   memset(out, 0, sizeof(*out));
   if (!use || use->unknown || use->callee_read_beyond ||
       use->callee_write_beyond)
      return;

   struct frame *frame = rzalloc(NULL, struct frame);
   util_dynarray_init(&frame->sites, frame);
   scan_impl(nir_shader_get_entrypoint(raygen), raygen->info.stage, frame, NULL);
   if (frame->unknown) {
      ralloc_free(frame);
      return;
   }

   for (uint32_t w = 0; w < HK_RT_FRAME_WORDS; ++w) {
      if (frame_word_read(frame, use, w))
         BITSET_SET(out->raygen_reads, w);
   }

   uint32_t max_w = 0;
   for (uint32_t w = 0; w < HK_RT_PAYLOAD_WORDS; ++w) {
      if (BITSET_TEST(use->callee_reads, w) ||
          BITSET_TEST(use->callee_dyn_writes, w) ||
          (BITSET_TEST(use->callee_writes, w) &&
           BITSET_TEST(use->caller_reads, w)))
         max_w = w + 1;
   }
   out->window_words = max_w;
   out->valid = true;
   ralloc_free(frame);
}

bool
hk_rt_payload_remove_dead_stores_impl(nir_function_impl *impl,
                                      mesa_shader_stage stage,
                                      const struct hk_rt_payload_use *use)
{
   /* Any-hit and closest-hit shaders read what an intersection shader leaves in
    * its frame. */
   if (!use || use->unknown || stage == MESA_SHADER_INTERSECTION)
      return false;

   struct frame *frame = rzalloc(NULL, struct frame);
   util_dynarray_init(&frame->sites, frame);
   scan_impl(impl, stage, frame, NULL);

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
             (base == BASE_PAYLOAD && !is_callee_stage(stage)))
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

bool
hk_rt_payload_remove_dead_stores(nir_shader *stage,
                                 const struct hk_rt_payload_use *use)
{
   return hk_rt_payload_remove_dead_stores_impl(
      nir_shader_get_entrypoint(stage), stage->info.stage, use);
}

bool
hk_rt_stage_barycentrics_only(nir_shader *stage, uint32_t hit_attribs_size)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(stage);
   const bool cdo_escapes = call_data_offset_escapes(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components
                     : intr->def.num_components;
         const uint32_t access_bytes = (bit_size / 8) * num_comps;

         uint32_t offset, lo, hi;
         bool bounded;
         const enum base base = classify_offset(off_src->ssa, cdo_escapes,
                                                &offset, &lo, &hi, &bounded);
         if (base == BASE_PAYLOAD || base == BASE_PAYLOAD_DYNAMIC)
            continue;
         if (base == BASE_FRAME) {
            if (offset >= hit_attribs_size)
               continue;
            if (is_store || !nir_src_is_const(*off_src) || bit_size != 32 ||
                (offset & 3) != 0 || offset + access_bytes > 8)
               return false;
            continue;
         }
         if (base == BASE_FRAME_DYNAMIC) {
            if (bounded && lo >= hit_attribs_size &&
                (uint64_t)hi + access_bytes <= UINT32_MAX)
               continue;
            return false;
         }
         return false;
      }
   }
   return true;
}
