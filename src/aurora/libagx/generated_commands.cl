/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "generated_commands.h"

/*
 * Write the push constants, sequence indices and vertex buffers of generated
 * commands into the root descriptor tables their draws and dispatches read.
 */
KERNEL(32)
libagx_dgc_patch_roots(constant struct libagx_dgc_desc *desc,
                       constant struct libagx_dgc_root *roots)
{
   libagx_dgc_patch_root(desc, &roots[cl_global_id.x]);
}

/*
 * Batched form of libagx_dgc_patch_roots(): patches root descriptor tables
 * accumulated across consecutive graphics vkCmdExecuteGeneratedCommandsEXT()
 * calls in one pre-graphics launch. Each entry in `roots[0..count-1]` selects
 * its `struct libagx_dgc_desc` via `descs[desc_indices[i]]`.
 */
KERNEL(32)
libagx_dgc_patch_roots_batch(constant uint64_t *descs,
                             constant uint16_t *desc_indices,
                             constant struct libagx_dgc_root *roots,
                             uint32_t count)
{
   libagx_dgc_patch_root_batch_one(descs, desc_indices, roots, cl_global_id.x,
                                   count);
}

/*
 * Batched GPU builder for AGX3+ graphics generated commands: compacts non-empty
 * active sequences (0 <= seq < *sequenceCount with count != 0 &&
 * instanceCount != 0) per 32-sequence SIMDgroup chunk using ballot + popcount
 * with zero shared memory and zero barriers. Only live sequences emit GPU-local
 * root tables, VS/FS Ioto programs, FS PPP records, and VDM draw records; each
 * active chunk terminates with a VDM Stream Link to the next chunk or directly
 * to return_link_compact on the last active chunk (collapsing empty chunks to
 * one 8-byte Stream Link).
 */
KERNEL(LIBAGX_DGC_VDM_WG_SIZE)
libagx_build_dgc_vdm_batch(constant uint64_t *descs,
                           constant struct libagx_dgc_vdm_wg *wgs,
                           uint32_t wg_count)
{
   static_assert(LIBAGX_DGC_VDM_SEQS_PER_WG == LIBAGX_DGC_VDM_WG_SIZE,
                 "one sequence per thread avoids serial loop overhead");
   static_assert(LIBAGX_DGC_VDM_WG_SIZE == 32u,
                 "single 32-lane SIMDgroup ballot compaction");

   const uint32_t wg_id = cl_group_id.x;
   const uint32_t lid = cl_local_id.x;
   if (wg_id >= wg_count)
      return;

   const struct libagx_dgc_vdm_wg wg = wgs[wg_id];
   constant struct libagx_dgc_vdm_desc *desc =
      (constant struct libagx_dgc_vdm_desc *)(uintptr_t)descs[wg.job_idx];
   const uint32_t count = libagx_dgc_vdm_effective_count(desc);

   if (wg.seq_base >= count) {
      if (wg.seq_base == 0u && lid == 0u)
         libagx_dgc_vdm_write_stream_link(desc->sub_vdm,
                                          desc->return_link_compact);
      return;
   }

   const bool live =
      libagx_dgc_vdm_lane_is_live(desc, wg.seq_base + lid, count);
   const uint32_t live_mask = sub_group_ballot(live).x;
   const uint32_t live_count = popcount(live_mask);
   const uint32_t compact_idx = popcount(live_mask & ((1u << lid) - 1u));

   libagx_build_dgc_vdm_lane_emit(desc, wg.seq_base, count, lid, live,
                                  compact_idx, live_count);
}

/*
 * Copy the indirect arguments of every sequence, zeroing those at or past the
 * sequence count. A zero record draws or dispatches nothing.
 */
KERNEL(32)
libagx_dgc_select_actions(global uint32_t *out, constant uint32_t *in,
                          uint64_t count, uint32_t stride_el, uint32_t words)
{
   uint sequence = cl_global_id.x;
   bool enabled =
      sequence < libagx_dgc_sequence_count(count, 0xffffffffu);

   out += (uint64_t)sequence * words;
   in += (uint64_t)sequence * stride_el;

   if (words == 4u) {
      vstore4(enabled ? vload4(0, in) : (uint4)(0), 0, out);
   } else if (words == 3u) {
      vstore3(enabled ? vload3(0, in) : (uint3)(0), 0, out);
   } else if (words == 5u) {
      vstore4(enabled ? vload4(0, in) : (uint4)(0), 0, out);
      out[4] = enabled ? in[4] : 0u;
   } else {
      for (uint i = 0u; i < words; ++i)
         out[i] = enabled ? in[i] : 0u;
   }
}

/*
 * The hardware takes the address and the size of indices from the command
 * stream, so an index buffer token cannot be bound there. Widen the indices
 * one indexed draw reads into the geometry heap, which the driver binds as a
 * 32-bit index buffer, and point the draw at them.
 *
 * in_draw is a zero record for a sequence past the sequence count. Its token
 * may be garbage then, and is not read.
 */
KERNEL(1024)
libagx_dgc_widen_indices(global struct poly_heap *heap,
                         constant uint32_t *token,
                         constant uint32_t *in_draw, global uint32_t *out_draw,
                         uint32_t dxgi, uint32_t restart)
{
   uint tid = cl_local_id.x;
   uint instances = in_draw[1];
   uint count = instances ? in_draw[0] : 0;
   uint first = in_draw[2];

   local uint offs_sh;
   local uint ok_sh;

   if (tid == 0) {
      uint offs = 0;
      uint ok = count > 0 &&
                poly_heap_try_alloc_offs(heap, (uint64_t)count * 4, &offs);

      offs_sh = offs;
      ok_sh = ok;

      /* As for the other users of the heap, running out of it drops the draw
       * rather than writing outside of it. */
      out_draw[0] = ok ? count : 0;
      out_draw[1] = instances;
      out_draw[2] = ok ? (offs / 4) : 0;
      out_draw[3] = in_draw[3];
      out_draw[4] = in_draw[4];
   }

   barrier(CLK_LOCAL_MEM_FENCE);

   if (!ok_sh)
      return;

   uint64_t address = libagx_dgc_load_u64(token);
   uint index_B = libagx_dgc_index_size(token[3], dxgi);
   uint size_el = index_B == 4u   ? (token[2] >> 2)
                  : index_B == 2u ? (token[2] >> 1)
                  : index_B == 1u ? token[2]
                                  : 0u;
   global uint32_t *out = (global uint32_t *)(heap->base + offs_sh);

   /* Split into a 32-bit in-bounds loop with index-size/restart hoisted out
    * and a zero-fill tail for out-of-bounds or null-buffer elements. Use
    * difference-based termination so a 32-bit cursor cannot wrap at UINT_MAX. */
   uint in_count = (address && index_B && first < size_el)
                      ? min(count, size_el - first)
                      : 0u;

   if (tid < in_count) {
      uint i = tid;
      if (index_B == 4u) {
         constant uint32_t *src =
            (constant uint32_t *)(uintptr_t)address + (uint64_t)first;
         for (;;) {
            out[i] = src[i];
            if (in_count - i <= 1024u)
               break;
            i += 1024u;
         }
      } else if (index_B == 2u) {
         constant uint16_t *src =
            (constant uint16_t *)(uintptr_t)address + (uint64_t)first;
         if (restart) {
            for (;;) {
               uint32_t value = src[i];
               out[i] = value == 0xffffu ? 0xffffffffu : value;
               if (in_count - i <= 1024u)
                  break;
               i += 1024u;
            }
         } else {
            for (;;) {
               out[i] = src[i];
               if (in_count - i <= 1024u)
                  break;
               i += 1024u;
            }
         }
      } else {
         constant uint8_t *src =
            (constant uint8_t *)(uintptr_t)address + (uint64_t)first;
         if (restart) {
            for (;;) {
               uint32_t value = src[i];
               out[i] = value == 0xffu ? 0xffffffffu : value;
               if (in_count - i <= 1024u)
                  break;
               i += 1024u;
            }
         } else {
            for (;;) {
               out[i] = src[i];
               if (in_count - i <= 1024u)
                  break;
               i += 1024u;
            }
         }
      }
   }

   uint tail = count - in_count;
   if (tid < tail) {
      global uint32_t *out_tail = out + (uint64_t)in_count;
      uint i = tid;
      for (;;) {
         out_tail[i] = 0u;
         if (tail - i <= 1024u)
            break;
         i += 1024u;
      }
   }
}
