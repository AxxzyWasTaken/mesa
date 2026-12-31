/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX3 (AGX3B and AGX3C/M5) loads and stores add a signed 16-bit byte offset
 * to base + index. Move constant parts of buffer offsets there, in two cases
 * agx_nir_lower_address cannot see once agx_nir_fuse_lea has turned the offset
 * into a LEA:
 *
 * 1. An array element base + u2u64(amul(i + c, s)), as nir_lower_explicit_io
 *    emits for buf[i + c]. On M5 (INT32_MAX bindings) a valid access has
 *    0 <= i + c < 2^31 / s; on AGX3B (full_u32_range = true, UINT32_MAX
 *    bindings) 0 <= i + c < 2^32 / s, which still keeps sext(i) * s + c * s
 *    exact for s >= 4 (any sign) and for s == 2 with non-negative byte offsets
 *    (including all sibling groups anchored at cmin). The unrolled iterations
 *    of a loop over buf[i], buf[i + 1], ... all index with i.
 *
 * 2. Other offsets X + c, such as byte buffers addressed by the shader itself
 *    or array elements whose stride is not a power of two (the 18-byte blocks
 *    of a quantized matrix, read 16 bits at a time), indexed in bytes. On M5
 *    (INT32_MAX bindings), zext(X + c) = zext(X + c0) + (c - c0) unless X + c
 *    wraps between them; then one of the two offsets is past 2^32 - 2^16,
 *    outside every M5 buffer. When accesses at X + c0 and X + c run together
 *    (one block, nothing between them that ends the invocation), a shader that
 *    executes them on such offsets has undefined behaviour, so all of them may
 *    share the index X + c0 with byte offsets c - c0. On AGX3B (full_u32_range
 *    = true, UINT32_MAX bindings), fold byte-indexed siblings with a
 *    zero-extended shared index only when (uint64_t)(uint32_t)(X + c0) +
 *    (cmax - c0) <= UINT32_MAX is proven unconditionally (either via
 *    nir_unsigned_upper_bound() or a modular no-carry proof from power-of-two
 *    term alignment), guaranteeing zero 32-bit wrap even on speculative lanes.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

#include "agx_nir_linear.h"

struct access {
   nir_intrinsic_instr *intr;
   nir_def *base, *offset;
   struct lin lin;
   bool is_binding_base;
   /* An array element: offset = amul(index, 1 << log_stride). */
   bool array;
   nir_scalar index;
   unsigned log_stride;
};

/* base + u2u64(offset) with a 32-bit offset into a buffer binding (see
 * agx_lin_binding_base) or a 64-bit BDA pointer (agx_lin_bda_base, which
 * requires an unconditional 32-bit no-wrap proof before folding). */
static bool
split_address(nir_def *addr, nir_def **base, nir_def **offset,
              bool *is_binding_base)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64 || addr->num_components != 1 ||
       !agx_lin_is_op(s, nir_op_iadd))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar u = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (agx_lin_is_op(u, nir_op_u2u64) && !agx_lin_is_op(other, nir_op_u2u64) &&
          other.def->num_components == 1) {
         nir_scalar off = nir_scalar_chase_alu_src(u, 0);
         if (off.def->bit_size == 32 && off.def->num_components == 1) {
            if (agx_lin_binding_base(other.def)) {
               *base = other.def;
               *offset = off.def;
               *is_binding_base = true;
               return true;
            }
            if (agx_lin_bda_base(other.def)) {
               *base = other.def;
               *offset = off.def;
               *is_binding_base = false;
               return true;
            }
         }
      }
   }
   return false;
}

static unsigned
access_bit_size(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global
             ? nir_src_bit_size(intr->src[0])
             : intr->def.bit_size;
}

static unsigned
access_num_components(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global
             ? nir_src_num_components(intr->src[0])
             : intr->def.num_components;
}

static nir_src *
address_src(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global ? &intr->src[1]
                                                        : &intr->src[0];
}

static enum pipe_format
format_for(unsigned bit_size)
{
   switch (bit_size) {
   case 8:
      return PIPE_FORMAT_R8_UINT;
   case 16:
      return PIPE_FORMAT_R16_UINT;
   case 32:
      return PIPE_FORMAT_R32_UINT;
   default:
      UNREACHABLE("unsupported bit size");
   }
}

/* Replace an access by the native form base + index << shift + byte_offset. */
static void
emit_native(nir_builder *b, nir_intrinsic_instr *intr, nir_def *base,
            nir_def *index, unsigned shift, int32_t byte_offset, bool sext)
{
   const unsigned bit_size = access_bit_size(intr);
   const uint32_t mem_base =
      shift | ((uint32_t)(uint16_t)byte_offset << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const enum pipe_format format = format_for(bit_size);

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      nir_def_replace(&intr->def,
                      nir_load_agx(b, intr->def.num_components, bit_size, base,
                                   index, .access = nir_intrinsic_access(intr),
                                   .base = mem_base, .format = format,
                                   .sign_extend = sext));
      break;
   case nir_intrinsic_load_global_constant:
      nir_def_replace(&intr->def,
                      nir_load_constant_agx(b, intr->def.num_components,
                                            bit_size, base, index,
                                            .access = nir_intrinsic_access(intr),
                                            .base = mem_base, .format = format,
                                            .sign_extend = sext));
      break;
   default:
      nir_store_agx(b, intr->src[0].ssa, base, index,
                    .access = nir_intrinsic_access(intr), .base = mem_base,
                    .format = format, .sign_extend = sext);
      nir_instr_remove(&intr->instr);
      break;
   }
}

/* offset = amul(index, s) with a power-of-two stride the index scale covers. */
static bool
match_array(struct access *a)
{
   nir_scalar off = nir_scalar_chase_movs(nir_get_scalar(a->offset, 0));
   if (!agx_lin_is_op(off, nir_op_amul))
      return false;
   const unsigned format_shift = util_logbase2(access_bit_size(a->intr) / 8);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar stride = nir_scalar_chase_alu_src(off, i);
      nir_scalar index = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 1 - i));
      if (!nir_scalar_is_const(stride) || nir_scalar_is_const(index))
         continue;
      const uint64_t s = nir_scalar_as_uint(stride);
      if (!util_is_power_of_two_nonzero64(s))
         return false;
      const unsigned log_s = util_logbase2_64(s);
      if (log_s < format_shift || log_s > format_shift + 2)
         return false;
      a->array = true;
      a->index = index;
      a->log_stride = log_s;
      return true;
   }
   return false;
}

/* Case 1: base + u2u64(amul(iadd(i, #c), #s)).
 *
 * When full_u32_range is false (M5 2 GiB / INT32_MAX bindings), valid indices
 * satisfy 0 <= i + c < 2^31 / s:
 * - For s >= 2 (log_s >= 1), 0 <= i + c < 2^30 and |c| <= 16384, so i stays
 *   strictly within signed int32_t and sext(i) * s + c * s is exact for both
 *   positive and negative c.
 * - For s == 1 (log_s == 0), 0 <= i + c < 2^31, so sext(i) is exact whenever
 *   c >= 0 (i <= 2^31 - 1 and i >= -32767); negative c could wrap i to 2^31.
 *
 * When full_u32_range is true (AGX3B 4 GiB bindings), valid indices satisfy
 * 0 <= i + c < 2^32 / s:
 * - For s >= 4 (log_s >= 2), 0 <= i + c < 2^30 and |c| <= 8192, so i stays
 *   strictly within signed int32_t and sext(i) * s + c * s is exact for both
 *   positive and negative c.
 * - For s == 2 (log_s == 1), 0 <= i + c < 2^31, so sext(i) is exact whenever
 *   c >= 0 (i <= 2^31 - 1 and i >= -16384); negative c could wrap i to 2^31.
 * - For s == 1 (log_s == 0), valid i + c can reach 2^32 - 1, so skip. */
static bool
fold_array_element(nir_builder *b, struct access *a, bool full_u32_range)
{
   nir_scalar off = nir_scalar_chase_movs(nir_get_scalar(a->offset, 0));
   if (!agx_lin_is_op(off, nir_op_amul))
      return false;

   const unsigned bit_size = access_bit_size(a->intr);
   const unsigned format_shift = util_logbase2(bit_size / 8);

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar stride = nir_scalar_chase_alu_src(off, i);
      nir_scalar index = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 1 - i));
      if (!nir_scalar_is_const(stride) || !agx_lin_is_op(index, nir_op_iadd))
         continue;

      const uint64_t s = nir_scalar_as_uint(stride);
      if (!util_is_power_of_two_nonzero64(s))
         return false;
      const unsigned log_s = util_logbase2_64(s);
      if (log_s < format_shift || log_s > format_shift + 2)
         return false;
      if (full_u32_range && log_s == 0)
         return false;

      for (unsigned j = 0; j < 2; ++j) {
         nir_scalar k = nir_scalar_chase_alu_src(index, j);
         nir_scalar rest = nir_scalar_chase_alu_src(index, 1 - j);
         if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
            continue;
         const int64_t byte_offset = nir_scalar_as_int(k) * (int64_t)s;
         if (byte_offset < INT16_MIN || byte_offset > INT16_MAX)
            return false;
         if (byte_offset < 0 && (full_u32_range ? log_s == 1 : log_s == 0))
            return false;
         b->cursor = nir_before_instr(&a->intr->instr);
         emit_native(b, a->intr, a->base, nir_channel(b, rest.def, rest.comp),
                     log_s - format_shift, (int32_t)byte_offset, true);
         return true;
      }
      return false;
   }
   return false;
}

static bool
ends_invocation(nir_instr *instr)
{
   if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      return true;
   default:
      return false;
   }
}

/* Match iadd(rest, #c) with 1 <= c <= INT16_MAX and non-constant rest.
 * Skip `iadd(ishl(x, 1..4), #c)` for small c <= 255 when the shift has a
 * single use: AGX3 already fuses that into one `iadd #c, x, shift=k`, so
 * peeling #c saves zero instructions while widening the load encoding. */
static bool
match_pos_iadd_const(nir_scalar s, nir_scalar *rest_out, int32_t *c_out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || !agx_lin_is_op(s, nir_op_iadd))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar k = nir_scalar_chase_alu_src(s, i);
      nir_scalar rest = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
      if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
         continue;
      const int64_t c = nir_scalar_as_int(k);
      if (c < 1 || c > INT16_MAX)
         return false;
      if (c <= 255 && agx_lin_is_op(rest, nir_op_ishl) &&
          list_is_singular(&rest.def->uses)) {
         nir_scalar sh = nir_scalar_chase_alu_src(rest, 1);
         if (nir_scalar_is_const(sh)) {
            const unsigned amt = nir_scalar_as_uint(sh) & 31;
            if (amt >= 1 && amt <= 4)
               return false;
         }
      }
      *rest_out = rest;
      *c_out = (int32_t)c;
      return true;
   }
   return false;
}

static bool
collect_u2u64_accesses(nir_def *u64_def, struct access *acc, const bool *done,
                       unsigned n, unsigned *out_acc, unsigned *nout,
                       unsigned cap)
{
   bool any = false;
   nir_foreach_use_including_if(u_use, u64_def) {
      if (nir_src_is_if(u_use))
         return false;
      nir_instr *addr_instr = nir_src_use_instr(u_use);
      if (addr_instr->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *addr_alu = nir_instr_as_alu(addr_instr);
      if (addr_alu->op != nir_op_iadd || addr_alu->def.bit_size != 64 ||
          addr_alu->def.num_components != 1)
         return false;

      bool addr_used = false;
      nir_foreach_use_including_if(a_use, &addr_alu->def) {
         if (nir_src_is_if(a_use))
            return false;
         nir_instr *mem_instr = nir_src_use_instr(a_use);
         int match_j = -1;
         for (unsigned j = 0; j < n; ++j) {
            if (!done[j] && &acc[j].intr->instr == mem_instr &&
                a_use == address_src(acc[j].intr)) {
               match_j = (int)j;
               break;
            }
         }
         if (match_j < 0)
            return false;

         struct access *aj = &acc[match_j];
         if (!aj->is_binding_base || aj->array ||
             !(nir_intrinsic_access(aj->intr) & ACCESS_IN_BOUNDS))
            return false;

         bool live_binding = false;
         if (!split_address(address_src(aj->intr)->ssa, &aj->base, &aj->offset,
                            &live_binding) ||
             !live_binding)
            return false;

         bool dup = false;
         for (unsigned k = 0; k < *nout; ++k) {
            if (out_acc[k] == (unsigned)match_j) {
               dup = true;
               break;
            }
         }
         if (!dup) {
            if (*nout >= cap)
               return false;
            out_acc[(*nout)++] = (unsigned)match_j;
         }
         addr_used = true;
         any = true;
      }
      if (!addr_used)
         return false;
   }
   return any;
}

/* Fold a lone (or identically-offset) ACCESS_IN_BOUNDS byte-indexed access
 * `base + u2u64(X + c)` (or `base + u2u64((X + c) + Y)` when every use of
 * `X + c` is folded in the same block) into a native signed-index access with
 * byte offset `c` (`1 <= c <= INT16_MAX`) on 2 GiB M5/G18G bindings.
 *
 * Soundness on !full_u32_range (INT32_MAX bindings): ACCESS_IN_BOUNDS ensures
 * `0 <= (uint32_t)(idx + c) < 2^31`, which implies either
 * `0 <= idx <= 2^31 - 1 - c` or `2^32 - c <= idx <= 2^32 - 1`. In both cases
 * `sext(idx) + c == zext((uint32_t)(idx + c))` identically for all 32-bit idx. */
static bool
fold_in_bounds_byte_addend(nir_builder *b, struct access *acc, bool *done,
                           unsigned n, unsigned idx)
{
   struct access *a = &acc[idx];
   if (!a->is_binding_base || a->array ||
       !(nir_intrinsic_access(a->intr) & ACCESS_IN_BOUNDS))
      return false;

   bool live_binding = false;
   if (!split_address(address_src(a->intr)->ssa, &a->base, &a->offset,
                      &live_binding) ||
       !live_binding)
      return false;

   nir_scalar off = nir_scalar_chase_movs(nir_get_scalar(a->offset, 0));
   nir_scalar rest;
   int32_t c = 0;

   /* Case A: offset = iadd(rest, #c). Zero new instructions emitted. */
   if (match_pos_iadd_const(off, &rest, &c)) {
      b->cursor = nir_before_instr(&a->intr->instr);
      emit_native(b, a->intr, a->base, nir_channel(b, rest.def, rest.comp),
                  access_bit_size(a->intr) == 8 ? 0 : AGX_NIR_MEMORY_INDEX_BYTES,
                  c, true);
      done[idx] = true;
      return true;
   }

   /* Case B: offset = iadd(inner, y) where inner = iadd(x, #c) and every use
    * of inner in the shader feeds only foldable ACCESS_IN_BOUNDS accesses in
    * this block (directly via u2u64 or through iadd(inner, y_k) -> u2u64), so
    * rewriting all of them eliminates `inner = iadd(x, #c)` (net -1 iadd). */
   if (off.def->bit_size != 32 || !agx_lin_is_op(off, nir_op_iadd))
      return false;

   for (unsigned side = 0; side < 2; ++side) {
      nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, side));
      nir_scalar x;
      if (inner.def->num_components != 1 || !match_pos_iadd_const(inner, &x, &c))
         continue;

      struct inner_group {
         nir_instr *parent_iadd; /* NULL for direct u2u64(inner) */
         unsigned other_src;
         unsigned start;
         unsigned count;
      } groups[64];
      unsigned ngroups = 0;
      unsigned matched_acc[64];
      unsigned nmatched = 0;
      bool all_covered = true;

      nir_foreach_use_including_if(use, inner.def) {
         if (nir_src_is_if(use) || ngroups >= ARRAY_SIZE(groups)) {
            all_covered = false;
            break;
         }
         nir_instr *u_instr = nir_src_use_instr(use);
         if (u_instr->type != nir_instr_type_alu) {
            all_covered = false;
            break;
         }
         nir_alu_instr *ualu = nir_instr_as_alu(u_instr);
         unsigned start = nmatched;

         if (ualu->op == nir_op_u2u64 && ualu->def.num_components == 1) {
            if (!collect_u2u64_accesses(&ualu->def, acc, done, n, matched_acc,
                                        &nmatched, ARRAY_SIZE(matched_acc))) {
               all_covered = false;
               break;
            }
            groups[ngroups++] = (struct inner_group){
               .parent_iadd = NULL,
               .start = start,
               .count = nmatched - start,
            };
         } else if (ualu->op == nir_op_iadd && ualu->def.bit_size == 32 &&
                    ualu->def.num_components == 1) {
            nir_scalar u_sc = nir_get_scalar(&ualu->def, 0);
            nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(u_sc, 0));
            nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(u_sc, 1));
            unsigned other_src;
            if (s0.def == inner.def && s1.def != inner.def)
               other_src = 1;
            else if (s1.def == inner.def && s0.def != inner.def)
               other_src = 0;
            else {
               all_covered = false;
               break;
            }

            bool ok = false;
            nir_foreach_use_including_if(p_use, &ualu->def) {
               if (nir_src_is_if(p_use)) {
                  ok = false;
                  break;
               }
               nir_instr *u64_instr = nir_src_use_instr(p_use);
               if (u64_instr->type != nir_instr_type_alu) {
                  ok = false;
                  break;
               }
               nir_alu_instr *u64_alu = nir_instr_as_alu(u64_instr);
               if (u64_alu->op != nir_op_u2u64 ||
                   u64_alu->def.num_components != 1 ||
                   !collect_u2u64_accesses(&u64_alu->def, acc, done, n,
                                           matched_acc, &nmatched,
                                           ARRAY_SIZE(matched_acc))) {
                  ok = false;
                  break;
               }
               ok = true;
            }
            if (!ok) {
               all_covered = false;
               break;
            }
            groups[ngroups++] = (struct inner_group){
               .parent_iadd = u_instr,
               .other_src = other_src,
               .start = start,
               .count = nmatched - start,
            };
         } else {
            all_covered = false;
            break;
         }
      }

      if (!all_covered || nmatched == 0)
         continue;

      /* Re-read live SSA operands from parent_iadd and address_src right before
       * emitting: an earlier group's emit_native() calls nir_def_replace() and
       * removes the old load, which may have fed a later group's `other` addend
       * or address base in the same block. */
      for (unsigned g = 0; g < ngroups; ++g) {
         nir_def *base_idx = NULL;
         if (groups[g].parent_iadd) {
            nir_scalar u_sc =
               nir_get_scalar(&nir_instr_as_alu(groups[g].parent_iadd)->def, 0);
            nir_scalar live_other = nir_scalar_chase_movs(
               nir_scalar_chase_alu_src(u_sc, groups[g].other_src));
            b->cursor = nir_before_instr(groups[g].parent_iadd);
            base_idx = nir_iadd(b, nir_channel(b, x.def, x.comp),
                                nir_channel(b, live_other.def, live_other.comp));
         }
         for (unsigned k = 0; k < groups[g].count; ++k) {
            unsigned j = matched_acc[groups[g].start + k];
            struct access *ak = &acc[j];
            nir_def *live_base = ak->base;
            nir_scalar addr_s = nir_scalar_resolved(address_src(ak->intr)->ssa, 0);
            if (agx_lin_is_op(addr_s, nir_op_iadd)) {
               for (unsigned s = 0; s < 2; ++s) {
                  nir_scalar u = nir_scalar_chase_alu_src(addr_s, s);
                  nir_scalar other = nir_scalar_chase_alu_src(addr_s, 1 - s);
                  if (agx_lin_is_op(u, nir_op_u2u64) &&
                      !agx_lin_is_op(other, nir_op_u2u64)) {
                     live_base = other.def;
                     break;
                  }
               }
            }
            b->cursor = nir_before_instr(&ak->intr->instr);
            nir_def *idx_val =
               base_idx ? base_idx : nir_channel(b, x.def, x.comp);
            emit_native(b, ak->intr, live_base, idx_val,
                        access_bit_size(ak->intr) == 8
                           ? 0
                           : AGX_NIR_MEMORY_INDEX_BYTES,
                        c, true);
            done[j] = true;
         }
      }
      return true;
   }

   return false;
}

static bool
fold_block(nir_builder *b, nir_block *block, struct util_dynarray *list,
           struct hash_table *ranges, bool soft_fault, bool full_u32_range,
           bool checked_offsets)
{
   bool progress = false;
   util_dynarray_clear(list);

   /* Accesses since the last instruction that can end the invocation. */
   unsigned segment = 0;
   struct util_dynarray segs;
   util_dynarray_init(&segs, NULL);

   nir_foreach_instr_safe(instr, block) {
      if (ends_invocation(instr)) {
         segment++;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_global &&
          intr->intrinsic != nir_intrinsic_load_global_constant &&
          intr->intrinsic != nir_intrinsic_store_global)
         continue;
      if (checked_offsets && !(nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS))
         continue;

      /* Native load_agx/store_agx only support 8/16/32-bit formats with 1..4
       * components and full-width stores (no write_mask). */
      const unsigned bit_size = access_bit_size(intr);
      const unsigned num_components = access_num_components(intr);
      if ((bit_size != 8 && bit_size != 16 && bit_size != 32) ||
          num_components == 0 || num_components > 4)
         continue;
      if (intr->intrinsic == nir_intrinsic_store_global &&
          nir_intrinsic_write_mask(intr) != nir_component_mask(num_components))
         continue;

      /* Without soft faults, a speculatable access may have been hoisted out
       * of the code that guarded it, so its offset need not be one the
       * program accesses. With soft faults (and unchecked offsets),
       * set_speculate() marks every access ACCESS_CAN_SPECULATE; folding
       * stays sound when byte-sibling groups sign-extend their shared index
       * (valid M5 buffer offsets lie in [0, 2^31), while full_u32_range skips
       * byte siblings entirely, so sext(X + cmin) + (c - cmin) == zext(X + c)
       * for every executed lane even if an earlier sibling was hoisted from a
       * guard, while soft faults absorb out-of-bounds reads on discarded
       * lanes). */
      if (!soft_fault && (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
         continue;

      struct access a = {.intr = intr};
      if (!split_address(address_src(intr)->ssa, &a.base, &a.offset,
                         &a.is_binding_base))
         continue;

      a.lin = (struct lin){.valid = true};
      if (a.is_binding_base && match_array(&a)) {
         lin_parse(&a.lin, a.index, 1, 8);
      } else {
         lin_parse(&a.lin, nir_get_scalar(a.offset, 0), 1, 8);
      }
      if (!a.lin.valid)
         continue;
      lin_normalize(&a.lin);
      if (a.lin.n == 0)
         continue;
      util_dynarray_append(list, a);
      util_dynarray_append(&segs, segment);
   }

   unsigned n = util_dynarray_num_elements(list, struct access);
   if (n == 0) {
      util_dynarray_fini(&segs);
      return false;
   }
   struct access *acc = list->data;
   unsigned *seg = segs.data;
   bool *done = calloc(n, sizeof(bool));

   for (unsigned i = 0; i < n; ++i) {
      if (done[i])
         continue;

      /* The group of i: same base and terms; array elements of one stride,
       * or byte-indexed offsets in one segment. */
      unsigned members[64], m = 0;
      uint32_t cmin = acc[i].lin.constant;
      for (unsigned j = i; j < n && m < ARRAY_SIZE(members); ++j) {
         if (done[j] || acc[j].base != acc[i].base ||
             acc[j].is_binding_base != acc[i].is_binding_base ||
             acc[j].array != acc[i].array ||
             (acc[i].array ? acc[j].log_stride != acc[i].log_stride
                           : seg[j] != seg[i]) ||
             !lin_same_terms(&acc[i].lin, &acc[j].lin))
            continue;
         /* Keep the spread small enough for the byte offset. */
         int32_t d = (int32_t)(acc[j].lin.constant - acc[i].lin.constant);
         int64_t byte_d =
            acc[i].array ? (int64_t)d * (INT64_C(1) << acc[i].log_stride) : d;
         if (byte_d < -0x3fff || byte_d > 0x3fff)
            continue;
         members[m++] = j;
         if ((int32_t)(acc[j].lin.constant - cmin) < 0)
            cmin = acc[j].lin.constant;
      }
      /* Replacing an earlier access of the block also replaced its result,
       * which may be what indexes this group (idx = a[i + 1]; b[idx] + b[idx + 3])
       * or a binding descriptor load that produced its base. Re-read the live
       * address and skip if the base or pattern no longer matches. */
      bool live_binding = false;
      if (!split_address(address_src(acc[i].intr)->ssa, &acc[i].base,
                         &acc[i].offset, &live_binding) ||
          live_binding != acc[i].is_binding_base ||
          (acc[i].array && !match_array(&acc[i]))) {
         for (unsigned k = 0; k < m; ++k)
            done[members[k]] = true;
         continue;
      }

      bool distinct = false;
      for (unsigned k = 1; k < m; ++k)
         distinct |= acc[members[k]].lin.constant != acc[members[0]].lin.constant;
      if (m < 2 || !distinct) {
         /* A lone array element still folds its own constant addend, and on
          * 2 GiB bindings an ACCESS_IN_BOUNDS byte-indexed access folds a
          * positive constant addend `X + c` into the native byte offset. */
         if (acc[i].array) {
            if (fold_array_element(b, &acc[i], full_u32_range))
               progress = true;
            for (unsigned k = 0; k < m; ++k)
               done[members[k]] = true;
         } else if (!full_u32_range) {
            for (unsigned k = 0; k < m; ++k) {
               if (done[members[k]])
                  continue;
               if (fold_in_bounds_byte_addend(b, acc, done, n, members[k]))
                  progress = true;
               done[members[k]] = true;
            }
         } else {
            for (unsigned k = 0; k < m; ++k)
               done[members[k]] = true;
         }
         continue;
      }

      for (unsigned k = 0; k < m; ++k)
         done[members[k]] = true;

      if (acc[i].array) {
         /* Array elements X + c of one array, as unrolled iterations read
          * them: one index X + cmin, sign-extended, and non-negative byte
          * offsets (c - cmin) * stride. On full_u32_range (4 GiB bindings),
          * valid indices have 0 <= X + c < 2^32 / stride <= 2^31 whenever
          * log_stride >= 1, and X + cmin <= X + c keeps X + cmin in int32_t;
          * skip byte arrays (log_stride == 0) whose valid index can reach
          * 2^32 - 1. */
         if (full_u32_range && acc[i].log_stride == 0)
            continue;
         b->cursor = nir_before_instr(&acc[i].intr->instr);
         nir_def *index =
            nir_iadd_imm(b, nir_channel(b, acc[i].index.def, acc[i].index.comp),
                         (uint32_t)(cmin - acc[i].lin.constant));
         for (unsigned k = 0; k < m; ++k) {
            struct access *a = &acc[members[k]];
            const int64_t off =
               (int64_t)(int32_t)(a->lin.constant - cmin) *
               (INT64_C(1) << a->log_stride);
            const unsigned fs = util_logbase2(access_bit_size(a->intr) / 8);
            if (off < INT16_MIN || off > INT16_MAX)
               continue;
            emit_native(b, a->intr, acc[i].base, index, a->log_stride - fs,
                        (int32_t)off, true);
         }
         progress = true;
         continue;
      }

      bool any_speculative = false;
      for (unsigned k = 0; k < m; ++k)
         any_speculative |=
            (nir_intrinsic_access(acc[members[k]].intr) & ACCESS_CAN_SPECULATE) != 0;

      /* On full 4 GiB AGX3B bindings or raw BDA pointers, byte-indexed siblings
       * cannot be sign-extended (valid offsets reach >= 2^31 or arbitrary VA)
       * and arbitrary wrapping byte offsets (x + k) can cross 2^32. Fold them
       * with a zero-extended shared index only when the minimum sibling offset
       * plus the group span is unconditionally proven <= UINT32_MAX (no 32-bit
       * carry possible). */
      const bool require_nowrap = full_u32_range || !acc[i].is_binding_base;
      if (require_nowrap) {
         uint64_t span = 0;
         int min_idx = -1;
         for (unsigned k = 0; k < m; ++k) {
            uint32_t disp = (uint32_t)(acc[members[k]].lin.constant - cmin);
            if (disp > span)
               span = disp;
            if (min_idx < 0 && acc[members[k]].lin.constant == cmin)
               min_idx = (int)members[k];
         }
         nir_def *min_base = NULL, *min_offset = NULL;
         bool min_binding = false;
         if (min_idx < 0 ||
             !split_address(address_src(acc[min_idx].intr)->ssa, &min_base,
                            &min_offset, &min_binding) ||
             !agx_lin_u32_offset_cannot_wrap(
                b->shader, ranges, nir_get_scalar(min_offset, 0), span))
            continue;
      }

      /* The shared index X + cmin, computed at the first access (i): its
       * offset value dominates every later one in the block. On M5 (2 GiB
       * bindings), sign-extend the shared index when any member is speculatable
       * so a hoisted earlier sibling (e.g. X = -1 while X + 1 = 0 executes)
       * cannot wrap the executed lane past 2^32; under full_u32_range or BDA,
       * the modular/range check above guarantees zero 32-bit wrap
       * unconditionally, keeping the shared index zero-extended. */
      b->cursor = nir_before_instr(&acc[i].intr->instr);
      nir_def *index = nir_iadd_imm(b, acc[i].offset,
                                    (uint32_t)(cmin - acc[i].lin.constant));
      for (unsigned k = 0; k < m; ++k) {
         struct access *a = &acc[members[k]];
         emit_native(b, a->intr, acc[i].base, index,
                     access_bit_size(a->intr) == 8 ? 0
                                                   : AGX_NIR_MEMORY_INDEX_BYTES,
                     (int32_t)(a->lin.constant - cmin),
                     require_nowrap ? false : any_speculative);
      }
      progress = true;
   }

   free(done);
   util_dynarray_fini(&segs);
   return progress;
}

static bool
impl_has_fold_candidate(nir_function_impl *impl, bool soft_fault,
                        bool checked_offsets)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global &&
             intr->intrinsic != nir_intrinsic_load_global_constant &&
             intr->intrinsic != nir_intrinsic_store_global)
            continue;
         if (checked_offsets &&
             !(nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS))
            continue;
         const unsigned bit_size = access_bit_size(intr);
         const unsigned num_components = access_num_components(intr);
         if ((bit_size != 8 && bit_size != 16 && bit_size != 32) ||
             num_components == 0 || num_components > 4)
            continue;
         if (intr->intrinsic == nir_intrinsic_store_global &&
             nir_intrinsic_write_mask(intr) !=
                nir_component_mask(num_components))
            continue;
         if (!soft_fault && (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            continue;
         return true;
      }
   }
   return false;
}

bool
agx_nir_fold_m5_offsets_checked(nir_shader *shader, bool soft_fault,
                                bool full_u32_range, bool checked_offsets)
{
   bool any = false;
   struct util_dynarray list = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_fold_candidate(impl, soft_fault, checked_offsets)) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_ssa_defs(impl);
      nir_builder b = nir_builder_create(impl);
      struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
      bool progress = false;
      nir_foreach_block(block, impl)
         progress |= fold_block(&b, block, &list, ranges, soft_fault,
                                full_u32_range, checked_offsets);
      _mesa_hash_table_destroy(ranges, NULL);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&list);
   return any;
}

bool
agx_nir_fold_m5_offsets_ex(nir_shader *shader, bool soft_fault,
                           bool full_u32_range)
{
   return agx_nir_fold_m5_offsets_checked(shader, soft_fault, full_u32_range,
                                          false);
}

bool
agx_nir_fold_m5_offsets(nir_shader *shader, bool soft_fault)
{
   return agx_nir_fold_m5_offsets_ex(shader, soft_fault, false);
}
