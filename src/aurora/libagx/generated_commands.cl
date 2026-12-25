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

   for (uint i = 0; i < words; ++i)
      out[i] = enabled ? in[i] : 0;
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
   uint size_el = index_B ? token[2] / index_B : 0;
   global uint32_t *out = (global uint32_t *)(heap->base + offs_sh);

   /* A 32-bit cursor could wrap before it reaches a 32-bit count. */
   for (uint64_t i = tid; i < count; i += 1024) {
      out[i] = libagx_dgc_widen_index(address, size_el, index_B,
                                      (uint64_t)first + i, restart);
   }
}
