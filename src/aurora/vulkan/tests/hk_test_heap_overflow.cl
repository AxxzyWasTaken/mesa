/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What the kernels do with a draw that needs memory from the geometry heap, as
 * library functions for test-hk-heap-overflow-draws.c.
 */
#include "aurora/libagx/draws.cl"
#include "aurora/libagx/geometry.cl"
#include "aurora/libagx/query.cl"

/* This kernel has no local variables, so it can be a library function too. */
#undef KERNEL
#define KERNEL(x) void
#include "aurora/libagx/tessellation.cl"

/* One lane of libagx_draw_robust_index() */
void
hk_test_robust_index(global struct poly_heap *heap,
                     constant VkDrawIndexedIndirectCommand *cmd,
                     uint64_t index_buffer, uint64_t range_B, uint points,
                     uint index_size, uint lane, global uint64_t *out)
{
   struct agx_draw draw = libagx_resolve_robust_index(
      heap, cmd, (uint2)(cmd->indexCount, cmd->instanceCount), index_buffer,
      range_B, 0, 0, points ? AGX_PRIMITIVE_POINTS : AGX_PRIMITIVE_TRIANGLES,
      (enum agx_index_size)index_size, lane);

   out[0] = draw.b.count[0];
   out[1] = draw.b.count[1];
   out[2] = draw.index_buffer;
   out[3] = draw.index_buffer_range_B;
   out[4] = draw.start;
}

/* The end of libagx_prefix_sum_tess() */
void
hk_test_tess_write_draw(global struct poly_tess_params *p,
                        global uint64_t *total)
{
   *total = tess_write_draw(p, *total);
}

/* One entry of libagx_write_u32s() */
void
hk_test_imm_write(constant struct libagx_imm_write *entry)
{
   libagx_apply_imm_write(entry);
}

/* The index-writing loop of libagx_write_adj_indices_indirect() */
void
hk_test_adj_indices_indirect_emit(global uint *out, uint count, uint first,
                                  uint vertex_offset, uint64_t index_buffer,
                                  uint index_buffer_range_el, uint index_size_B,
                                  enum mesa_prim prim, uint flatshade_first,
                                  uint lane)
{
   libagx_write_adj_indices_indirect_emit(out, count, first, vertex_offset,
                                          index_buffer, index_buffer_range_el,
                                          index_size_B, prim, flatshade_first,
                                          lane);
}
