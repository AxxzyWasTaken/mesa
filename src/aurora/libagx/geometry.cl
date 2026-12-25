/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "libagx_dgc.h"
#include "poly/cl/restart.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "util/macros.h"
#include "util/u_math.h"

KERNEL(1)
libagx_increment_ia(global uint32_t *ia_vertices,
                    global uint32_t *ia_primitives,
                    global uint32_t *vs_invocations, global uint32_t *c_prims,
                    global uint32_t *c_invs, constant uint32_t *draw,
                    enum mesa_prim prim, unsigned verts_per_patch)
{
   poly_increment_ia(ia_vertices, ia_primitives, vs_invocations, c_prims,
                     c_invs, draw, prim, verts_per_patch);
}

static inline void
increment_ia_restart(global uint32_t *ia_vertices,
                     global uint32_t *ia_primitives,
                     global uint32_t *vs_invocations,
                     global uint32_t *c_prims, global uint32_t *c_invs,
                     constant uint32_t *draw, uint64_t index_buffer,
                     uint32_t index_buffer_range_el, uint32_t restart_index,
                     uint32_t index_size_B, enum mesa_prim prim,
                     unsigned verts_per_patch, bool pointers_nonnull,
                     local uint *scratch)
{
   const uint count = draw[0];
   const uint inst_count = draw[1];
   const bool need_verts = pointers_nonnull || ia_vertices || vs_invocations;
   const bool need_prims =
      pointers_nonnull || ia_primitives || c_prims || c_invs;

   if (count == 0u || inst_count == 0u || (!need_verts && !need_prims))
      return;

   const uint sg_id = get_sub_group_id();
   const uint lid = get_sub_group_local_id();
   const uint tid = sg_id * 32u + lid;
   const uint start = draw[2];

   uint local_verts = 0u;
   uint local_prims = 0u;
   uint carry_len = 0u;

   /* Single coalesced 1024-wide pass over the index buffer: count non-restart
    * vertices and decompose every restart-delimited run in parallel using
    * subgroup ballots and a 32-entry per-subgroup summary in scratch[0..31]. */
   uint base = 0u;
   uint remaining = count;
   while (remaining > 0u) {
      const uint tile_len = min(1024u, remaining);
      const bool in_tile = tid < tile_len;
      bool is_restart = false;

      if (in_tile) {
         uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                      start + base + tid, index_size_B);
         is_restart = (index == restart_index);
         if (!is_restart)
            local_verts++;
      }

      if (need_prims) {
         uint mask = sub_group_ballot(is_restart).x;
         uint sg_last_p1 = mask ? (sg_id * 32u + 32u - clz(mask)) : 0u;

         if (base > 0u)
            barrier(CLK_LOCAL_MEM_FENCE);
         if (lid == 0u)
            scratch[sg_id] = sg_last_p1;
         barrier(CLK_LOCAL_MEM_FENCE);

         uint s_last = scratch[lid];
         uint sg_nz = sub_group_ballot(s_last != 0u).x;

         if (sg_nz == 0u) {
            carry_len += tile_len;
         } else {
            uint last_sg = 31u - clz(sg_nz);
            uint tile_last_p1 = scratch[last_sg];

            uint prev_sg_mask = sg_nz & ((1u << sg_id) - 1u);
            uint prev_sg_last_p1 =
               prev_sg_mask ? scratch[31u - clz(prev_sg_mask)] : 0u;

            if (is_restart) {
               uint before_mask = mask & ((1u << lid) - 1u);
               uint prev_p1 = before_mask
                                 ? (sg_id * 32u + 32u - clz(before_mask))
                                 : prev_sg_last_p1;
               uint run_len = prev_p1 ? (tid - prev_p1) : (carry_len + tid);
               if (run_len > 0u) {
                  local_prims += poly_decomposed_prims_for_vertices_with_tess(
                     prim, run_len, verts_per_patch);
               }
            }

            carry_len = tile_len - tile_last_p1;
         }
      }

      base += tile_len;
      remaining -= tile_len;
   }

   if (need_prims && tid == 0u && carry_len > 0u) {
      local_prims += poly_decomposed_prims_for_vertices_with_tess(
         prim, carry_len, verts_per_patch);
   }

   /* Atomic-free two-level subgroup reduction using scratch[0..63]. */
   uint sg_verts = 0u;
   if (need_verts)
      sg_verts = sub_group_scan_exclusive_add(local_verts) + local_verts;
   uint sg_prims = 0u;
   if (need_prims) {
      sg_prims = sub_group_scan_exclusive_add(local_prims) + local_prims;
      barrier(CLK_LOCAL_MEM_FENCE);
   }

   if (lid == 31u) {
      if (need_verts)
         scratch[sg_id] = sg_verts;
      if (need_prims)
         scratch[32u + sg_id] = sg_prims;
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   if (sg_id == 0u) {
      uint total_verts = 0u;
      if (need_verts) {
         uint v = scratch[lid];
         total_verts = sub_group_scan_exclusive_add(v) + v;
      }
      uint total_prims = 0u;
      if (need_prims) {
         uint p = scratch[32u + lid];
         total_prims = sub_group_scan_exclusive_add(p) + p;
      }

      if (lid == 31u) {
         if (need_verts) {
            uint vert_inc = total_verts * inst_count;
            if (pointers_nonnull) {
               *ia_vertices += vert_inc;
               *vs_invocations += vert_inc;
            } else {
               poly_increment_counters(ia_vertices, vs_invocations, NULL,
                                       vert_inc);
            }
         }

         if (need_prims) {
            uint prim_inc = total_prims * inst_count;
            if (pointers_nonnull) {
               *ia_primitives += prim_inc;
               *c_prims += prim_inc;
               *c_invs += prim_inc;
            } else {
               poly_increment_counters(ia_primitives, c_prims, c_invs,
                                       prim_inc);
            }
         }
      }
   }
}

KERNEL(1024)
libagx_increment_ia_restart(global uint32_t *ia_vertices,
                            global uint32_t *ia_primitives,
                            global uint32_t *vs_invocations,
                            global uint32_t *c_prims, global uint32_t *c_invs,
                            constant uint32_t *draw, uint64_t index_buffer,
                            uint32_t index_buffer_range_el,
                            uint32_t restart_index, uint32_t index_size_B,
                            enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch[64];
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        false, scratch);
}

/* Honeykrisp's native G17P path passes the scratch page for every disabled
 * counter and does not expose geometry or tessellation.  All five addresses
 * are therefore valid and non-null, allowing this specialization to avoid
 * pointer-presence reductions while preserving the exact restart accounting. */
KERNEL(1024)
libagx_increment_ia_restart_nonnull(
   global uint32_t *ia_vertices, global uint32_t *ia_primitives,
   global uint32_t *vs_invocations, global uint32_t *c_prims,
   global uint32_t *c_invs, constant uint32_t *draw, uint64_t index_buffer,
   uint32_t index_buffer_range_el, uint32_t restart_index,
   uint32_t index_size_B, enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch[64];
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        true, scratch);
}

KERNEL(1024)
libagx_unroll_restart(global struct poly_heap *heap, uint64_t index_buffer,
                      constant uint *in_draw, global uint32_t *out_draw,
                      uint32_t max_draws, uint32_t restart_index,
                      uint32_t index_buffer_size_el, uint32_t index_size_log2,
                      uint32_t flatshade_first, uint mode__11)
{
   uint32_t index_size_B = 1 << index_size_log2;
   enum mesa_prim mode = poly_uncompact_prim(mode__11);

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);
   poly_unroll_restart(out_draw, heap, in_draw, index_buffer,
                       index_buffer_size_el, index_size_B, restart_index,
                       flatshade_first, mode, scratch);
}

/* Unroll primitive restart for MESA_PRIM_PATCHES: each contiguous non-restart
 * run emits floor(subcount / verts_per_patch) complete patches and discards
 * any trailing incomplete control points before a restart or end of draw. */
KERNEL(1024)
libagx_unroll_restart_patches(global struct poly_heap *heap,
                              uint64_t index_buffer, constant uint *in_draw,
                              global uint32_t *out_draw, uint32_t restart_index,
                              uint32_t index_buffer_size_el,
                              uint32_t index_size_log2,
                              uint32_t verts_per_patch)
{
   uint tid = cl_local_id.x;
   uint count = in_draw[0];
   uint index_size_B = 1u << index_size_log2;

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);

   uintptr_t out_ptr = 0;
   if (tid == 0) {
      uint max_patches = verts_per_patch ? (count / verts_per_patch) : 0;
      uint64_t max_verts = (uint64_t)max_patches * verts_per_patch;
      uint old_heap_bottom_B = 0;
      if (poly_heap_try_alloc_offs(heap, max_verts * index_size_B,
                                   &old_heap_bottom_B)) {
         out_draw[1] = in_draw[1];                       /* instance count */
         out_draw[2] = old_heap_bottom_B / index_size_B; /* index offset */
         out_draw[3] = in_draw[3];                       /* index bias */
         out_draw[4] = in_draw[4];                       /* base instance */
         out_ptr = (uintptr_t)((global uchar *)heap->base + old_heap_bottom_B);
      } else {
         out_draw[0] = 0;
         out_draw[1] = 0;
         out_draw[2] = 0;
         out_draw[3] = 0;
         out_draw[4] = 0;
      }
      if (get_num_sub_groups() > 1)
         *(uintptr_t *)scratch = out_ptr;
   }

   if (get_num_sub_groups() > 1) {
      barrier(CLK_LOCAL_MEM_FENCE);
      out_ptr = *(uintptr_t *)scratch;
   } else {
      out_ptr = sub_group_broadcast(out_ptr, 0);
   }

   if (out_ptr == 0)
      return;

   uintptr_t in_ptr = (uintptr_t)(poly_index_buffer(
      index_buffer, index_buffer_size_el, in_draw[2], index_size_B,
      nir_load_ro_sink_address_poly()));
   uint in_range_el =
      poly_index_buffer_range_el(index_buffer_size_el, in_draw[2]);

   uint out_verts = 0;
   uint needle = 0;
   while (needle < count) {
      uint next_restart = needle;
      for (;;) {
         uint idx = next_restart + tid;
         bool restart =
            idx >= count || poly_load_index(in_ptr, in_range_el, idx,
                                            index_size_B) == restart_index;

         uint next_offs = poly_work_group_first_true(restart, scratch);

         next_restart += next_offs;
         if (next_offs < cl_local_size.x)
            break;
      }

      uint subcount = next_restart - needle;
      uint subverts =
         verts_per_patch ? ((subcount / verts_per_patch) * verts_per_patch) : 0;
      for (uint i = tid; i < subverts; i += cl_local_size.x) {
         uint idx = poly_load_index(in_ptr, in_range_el, needle + i,
                                    index_size_B);
         poly_store_index(out_ptr, index_size_B, out_verts + i, idx);
      }

      out_verts += subverts;
      if (next_restart >= count)
         break;
      needle = next_restart + 1;
   }

   if (tid == 0)
      out_draw[0] = out_verts;
}

KERNEL(1)
libagx_gs_setup_indirect(
   uint64_t index_buffer, constant uint *draw,
   global struct poly_vertex_params *vp /* output */,
   global struct poly_geometry_params *p /* output */,
   global struct poly_heap *heap,
   uint64_t vs_outputs /* Vertex (TES) output mask */,
   uint32_t index_size_B /* 0 if no index bffer */,
   uint32_t index_buffer_range_el,
   uint32_t prim /* Input primitive type, enum mesa_prim */,
   int is_prefix_summing, uint max_indices, enum poly_gs_shape shape)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, p, heap,
                          vs_outputs, index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices, shape);
}

KERNEL(64)
libagx_gs_setup_indirect_batch(
   constant struct libagx_gs_setup_indirect_job *jobs, uint32_t count)
{
   uint idx = cl_global_id.x;
   if (idx >= count)
      return;

   struct libagx_gs_setup_indirect_job j = jobs[idx];
   poly_gs_setup_indirect(j.index_buffer, (constant uint *)(uintptr_t)j.draw,
                          (global struct poly_vertex_params *)(uintptr_t)j.vp,
                          (global struct poly_geometry_params *)(uintptr_t)j.p,
                          (global struct poly_heap *)(uintptr_t)j.heap,
                          j.vs_outputs, j.index_size_B,
                          j.index_buffer_range_el, j.prim,
                          j.is_prefix_summing, j.max_indices,
                          (enum poly_gs_shape)j.shape);
}

KERNEL(1024)
libagx_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->count_buffer, p->input_primitives,
                   p->count_buffer_stride / 4, cl_group_id.x, 1024);
}

/* Allocate the index buffer for the `total` indices of a tessellated draw and
 * write the draw. Returns the number of indices drawn: 0 without room. */
static uint
tess_write_draw(global struct poly_tess_params *p, uint64_t total)
{
   /* Allocate 4-byte indices */
   uint32_t elsize_B = sizeof(uint32_t);
   uint64_t size_B = total * elsize_B;
   uint alloc_B = 0;
   bool allocated = poly_heap_try_alloc_offs(p->heap, size_B, &alloc_B);
   if (!allocated) {
      total = 0;
      p->nr_patches = 0;
   }
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* ...and now we can generate the API indexed draw */
   global uint32_t *desc = p->out_draws;

   desc[0] = (uint)total;        /* count fits the allocated index buffer */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */

   if (!allocated && !p->no_abort_on_overflow)
      abort();

   return total;
}

KERNEL(1024)
libagx_prefix_sum_tess(global struct poly_tess_params *p, global uint *c_prims,
                       global uint *c_invs, global uint *prims_generated,
                       uint increment_stats__2)
{
   local uint scratch[32];
   /* Each workgroup sums at most 1024 patches of bounded tessellation
    * output. Across groups the index count can exceed 32 bits. */
   uint64_t total = poly_prefix_sum(scratch, p->counts, p->nr_patches,
                                    1 /* words */, 0 /* word */, 1024);

   /* After prefix summing, we know the total # of indices, so allocate the
    * index buffer now. Elect a thread for the allocation.
    */
   if (cl_local_id.x != 0)
      return;

   total = tess_write_draw(p, total);

   /* If necessary, increment clipper statistics too. This is only used when
    * there's no geometry shader following us. See poly_nir_lower_gs.c for more
    * info on the emulation. We just need to calculate the # of primitives
    * tessellated.
    */
   if (increment_stats__2) {
      uint prims = p->points_mode ? total
                   : p->isolines  ? (total / 2)
                                  : (total / 3);

      poly_increment_counters(c_prims, c_invs, prims_generated, prims);
   }
}

/* Batched software-tessellation prefix sum + index allocation across N draws
 * without pipeline/clipper statistics counters. One 1024-thread workgroup per
 * draw executes poly_prefix_sum() and atomic poly_heap_try_alloc_offs() in
 * parallel so a tessellation batch emits one launch instead of N launches. */
KERNEL(1024)
libagx_prefix_sum_tess_batch(constant uint64_t *params, uint32_t count)
{
   local uint scratch[32];
   uint draw = cl_group_id.x;
   if (draw >= count)
      return;

   global struct poly_tess_params *p =
      (global struct poly_tess_params *)(uintptr_t)params[draw];
   uint64_t total = poly_prefix_sum(scratch, p->counts, p->nr_patches,
                                    1 /* words */, 0 /* word */, 1024);

   if (cl_local_id.x == 0)
      tess_write_draw(p, total);
}

static inline bool
line_stipple_clip_plane(float a, float b, float *t0, float *t1)
{
   if (b == 0.0f)
      return a >= 0.0f;
   float t = -a / b;
   if (b > 0.0f) {
      if (t > *t0)
         *t0 = t;
   } else {
      if (t < *t1)
         *t1 = t;
   }
   return *t0 <= *t1;
}

/* The hardware rounds window coordinates to 1/256 pixel, and halves up, before
 * it picks pixels. Do the same, or a point that this moves to a pixel center or
 * the outline of a diamond seems to be next to it. Also used by
 * agx_nir_mesh_line_stipple_record().
 */
float
libagx_line_stipple_snap(float x)
{
   return floor(x * 256.0f + 0.5f) / 256.0f;
}

/* The column a point is in. On the edge between two rows it is in the row
 * above, whose diamonds have their bottom tips there
 * (line_stipple_in_diamond()). Also used by agx_nir_mesh_line_stipple_record().
 */
int
libagx_line_stipple_col(float u, bool y_major)
{
   return (int)(y_major ? ceil(u) - 1.0f : floor(u));
}

/* Whether the hardware takes a point to be in a diamond of the column with
 * center cu. The lower half of the outline (larger y) and the bottom tip belong
 * to the diamond, the upper half and the top tip do not. The side tips do not
 * matter: a line that starts or ends on one draws the same columns either way.
 */
static inline bool
line_stipple_in_diamond(float u, float v, float cu, bool y_major)
{
   float du = u - cu;
   float dv = y_major ? v - floor(v) - 0.5f : v - ceil(v) + 0.5f;
   float dist = fabs(du) + fabs(dv);
   return dist < 0.5f || (dist == 0.5f && (y_major ? du : dv) > 0.0f);
}

/* Whether a line draws fragments in a column. u is the major coordinate and v
 * the minor one, in window space: y_major lines have rows as their columns. Also
 * used by the native mesh shader lowering (agx_nir_mesh_line_stipple_record()).
 *
 * The hardware draws a line wider than 1 pixel in the columns with their center
 * between the ends of the line, including a center at the lower end but not at
 * the upper one, whichever way the line goes. v has no part in it, and neither
 * has the half pixel that Vulkan moves lines of even width by.
 *
 * At width 1 it uses the diamond-exit rule. v changes no faster than u, so a
 * line only gets closer to the diamonds of a column until it passes the
 * column's center, and only leaves them after that. It is in a diamond of the
 * column if it starts in one or passes the center, and exits it unless it ends
 * in one.
 *
 * Exactly on a pixel edge, a line passes the center where the tips of two
 * diamonds touch. The hardware draws the fragment there too.
 */
bool
libagx_line_stipple_col_exits(float u0, float v0, float u1, float v1, int col,
                              bool wide, bool y_major)
{
   float cu = (float)col + 0.5f;
   if (wide)
      return (u0 <= cu) != (u1 <= cu);

   bool passes = u0 < u1 ? (u0 <= cu && cu < u1) : (u0 >= cu && cu > u1);
   return (passes || line_stipple_in_diamond(u0, v0, cu, y_major)) &&
          !line_stipple_in_diamond(u1, v1, cu, y_major);
}

/* The first column of a line that is not above the viewport, where col is the
 * first one it draws. u0 and u1 are the major coordinates of its ends.
 *
 * A line of width 1 that goes down from a bottom tip draws the pixel above it
 * too. On the top edge of the viewport nobody sees that pixel, so the pattern
 * must not count it. Lines that cross the edge start there after clipping. The
 * edge is rounded like the ends, as a fractional height can make it inexact.
 * Also used by agx_nir_mesh_line_stipple_record().
 */
int
libagx_line_stipple_visible_col(int col, float u0, float u1, bool y_major,
                                float vp_scale_y, float vp_trans_y)
{
   float top = libagx_line_stipple_snap(vp_trans_y - fabs(vp_scale_y));
   return y_major && u0 < u1 && (float)(col + 1) <= top ? col + 1 : col;
}

/* The first word of a record. The pattern starts at a column and goes on in the
 * direction of the line. The hardware does not clip lines at the edges of the
 * viewport, so it can draw the column before if the edge is between two pixels.
 * The fragment shader needs the direction to hide it.
 */
static inline uint
line_stipple_start(int col, int dir)
{
   return ((uint)col << 1) | (dir < 0 ? 1u : 0u);
}

/* Compute {(start_coord << 1) | is_backward, (step_count << 1) | is_y_major} for
 * a single clip-space line segment (p0 -> p1). Returns step_count == 0 when
 * clipped or empty. Not static, so that tests can evaluate it. */
uint2
libagx_line_stipple_segment_record(float4 p0, float4 p1,
                                   uint32_t depth_clip_flags, bool wide,
                                   float vp_scale_x, float vp_scale_y,
                                   float vp_trans_x, float vp_trans_y)
{
   float4 d = p1 - p0;
   float t0 = 0.0f, t1 = 1.0f;

   /* Clip against frustum planes in homogeneous clip space. */
   if (!line_stipple_clip_plane(p0.x + p0.w, d.x + d.w, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.w - p0.x, d.w - d.x, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.y + p0.w, d.y + d.w, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.w - p0.y, d.w - d.y, &t0, &t1))
      return (uint2)(0u, 0u);

   if (depth_clip_flags & 1u) {
      if (depth_clip_flags & 2u) {
         if (!line_stipple_clip_plane(p0.z + p0.w, d.z + d.w, &t0, &t1))
            return (uint2)(0u, 0u);
      } else {
         if (!line_stipple_clip_plane(p0.z, d.z, &t0, &t1))
            return (uint2)(0u, 0u);
      }
      if (!line_stipple_clip_plane(p0.w - p0.z, d.w - d.z, &t0, &t1))
         return (uint2)(0u, 0u);
   }

   float4 c0 = p0 + d * t0;
   float4 c1 = p0 + d * t1;
   if (!(c0.w > 0.0f) || !(c1.w > 0.0f))
      return (uint2)(0u, 0u);

   float x0 = libagx_line_stipple_snap((c0.x / c0.w) * vp_scale_x + vp_trans_x);
   float y0 = libagx_line_stipple_snap((c0.y / c0.w) * vp_scale_y + vp_trans_y);
   float x1 = libagx_line_stipple_snap((c1.x / c1.w) * vp_scale_x + vp_trans_x);
   float y1 = libagx_line_stipple_snap((c1.y / c1.w) * vp_scale_y + vp_trans_y);

   float dx = x1 - x0;
   float dy = y1 - y0;
   if (dx == 0.0f && dy == 0.0f)
      return (uint2)(0u, 0u);

   bool is_y_major = fabs(dy) > fabs(dx);
   float u0 = is_y_major ? y0 : x0;
   float v0 = is_y_major ? x0 : y0;
   float u1 = is_y_major ? y1 : x1;
   float v1 = is_y_major ? x1 : y1;

   int dir = (u1 > u0) ? 1 : -1;

   /* The hardware does not clip lines at the edges of the viewport. A line that
    * crosses the bottom edge does not end in the last row, even if the clipped
    * end is on the bottom tip of a diamond there. Move it past the tip.
    */
   if (is_y_major && dir > 0 && t1 < 1.0f && u1 == floor(u1) &&
       u1 >= libagx_line_stipple_snap(vp_trans_y + fabs(vp_scale_y)))
      u1 += 0.5f;

   int i0 = libagx_line_stipple_col(u0, is_y_major);
   int i1 = libagx_line_stipple_col(u1, is_y_major);

   int start_c;
   if (libagx_line_stipple_col_exits(u0, v0, u1, v1, i0, wide, is_y_major))
      start_c = i0;
   else if (libagx_line_stipple_col_exits(u0, v0, u1, v1, i0 + dir, wide,
                                          is_y_major))
      start_c = i0 + dir;
   else
      return (uint2)(line_stipple_start(i0, dir), is_y_major ? 1u : 0u);

   start_c = libagx_line_stipple_visible_col(start_c, u0, u1, is_y_major,
                                             vp_scale_y, vp_trans_y);

   int end_c;
   if (libagx_line_stipple_col_exits(u0, v0, u1, v1, i1, wide, is_y_major))
      end_c = i1;
   else if (libagx_line_stipple_col_exits(u0, v0, u1, v1, i1 - dir, wide,
                                          is_y_major))
      end_c = i1 - dir;
   else
      return (uint2)(line_stipple_start(start_c, dir), is_y_major ? 1u : 0u);

   uint steps = 0u;
   if (dir > 0) {
      if (start_c <= end_c)
         steps = (uint)(end_c - start_c + 1);
   } else {
      if (start_c >= end_c)
         steps = (uint)(start_c - end_c + 1);
   }

   return (uint2)(line_stipple_start(start_c, dir),
                  (steps << 1) | (is_y_major ? 1u : 0u));
}

static inline void
line_stipple_scan_range(global uint2 *records, uint base, uint start, uint len,
                        uint period, uint tid, local uint *s_chunk)
{
   uint chunk = (len + 63u) / 64u;
   uint c_start = min(tid * chunk, len);
   uint c_end = min(c_start + chunk, len);

   uint local_s = 0u;
   for (uint i = c_start; i < c_end; ++i) {
      uint2 r = records[base + start + i];
      uint steps = r.y >> 1;
      records[base + start + i] = (uint2)(r.x, (local_s << 1) | (r.y & 1u));
      local_s = (local_s + steps) % period;
   }
   s_chunk[tid] = local_s;
   barrier(CLK_LOCAL_MEM_FENCE);

   if (tid == 0) {
      uint acc = 0u;
      for (uint lane = 0; lane < 64u; ++lane) {
         uint t = s_chunk[lane];
         s_chunk[lane] = acc;
         acc = (acc + t) % period;
      }
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   uint offset = s_chunk[tid];
   if (offset != 0u) {
      for (uint i = c_start; i < c_end; ++i) {
         uint2 r = records[base + start + i];
         uint s = ((r.y >> 1) + offset) % period;
         records[base + start + i] = (uint2)(r.x, (s << 1) | (r.y & 1u));
      }
   }
}

KERNEL(64)
libagx_line_stipple_setup(
   global uint64_t *out_table_ptr, uint64_t fixed_table,
   global struct poly_heap *heap, constant struct poly_vertex_params *vp,
   global struct poly_geometry_params *gp, uint64_t orig_index_buffer,
   constant uint *orig_draw, uint32_t orig_index_buffer_range_el,
   uint32_t orig_index_size_B, uint32_t orig_restart_index, uint32_t flags,
   uint32_t orig_mode, uint32_t stipple_period, float vp_scale_x,
   float vp_scale_y, float vp_trans_x, float vp_trans_y)
{
   uint tid = cl_local_id.x;
   uint verts_per_inst = vp->verts_per_instance;

   local uint64_t s_table_va;
   local uint s_prims_per_inst;
   local uint s_inst_count;
   local uint s_chunk[64];
   local uint s_sub[2];
   if (tid == 0) {
      uint prims_per_inst = gp->grid[0];
      uint inst_count = gp->grid[1];
      uint64_t total_prims64 = (uint64_t)prims_per_inst * inst_count;
      bool table_fits = total_prims64 <= (uint64_t)UINT32_MAX / 8u;
      uint64_t ptr = table_fits ? fixed_table : 0;
      if (!ptr && total_prims64 > 0 && table_fits) {
         uint offs = 0;
         if (poly_heap_try_alloc_offs(heap, total_prims64 * 8u, &offs))
            ptr = (uint64_t)(uintptr_t)((global uchar *)heap->base + offs);
      }
      if (ptr) {
         *out_table_ptr = ptr;
      } else if (total_prims64 > 0) {
         /* Drop the draw when the stipple table cannot be represented or
          * allocated so downstream GS/VDM work skips cleanly instead of
          * reading past AGX_ZERO_PAGE_ADDRESS. Preserve gp->grid[2..5]
          * (1 and workgroup size) for indirect-local dispatches. */
         gp->grid[0] = 0;
         gp->grid[1] = 0;
         gp->draw.index_count = 0;
         gp->draw.instance_count = 0;
         gp->input_primitives = 0;
      }
      s_table_va = ptr;
      s_prims_per_inst = prims_per_inst;
      s_inst_count = inst_count;
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   uint64_t table_va = s_table_va;
   uint prims_per_inst = s_prims_per_inst;
   uint inst_count = s_inst_count;
   uint64_t total_prims64 = (uint64_t)prims_per_inst * inst_count;
   if (!table_va || total_prims64 == 0)
      return;

   uint total_prims = (uint)total_prims64;

   global uint2 *records = (global uint2 *)(uintptr_t)table_va;
   global float4 *out_buf = (global float4 *)(uintptr_t)vp->output_buffer;
   uint64_t vs_outputs = vp->outputs;

   bool is_strip = (flags & 1u) != 0u;
   bool is_adj = (flags & 2u) != 0u;
   bool orig_restart = (flags & 4u) != 0u;
   uint32_t depth_clip_flags = (flags >> 3) & 3u;
   bool wide = (flags & 32u) != 0u;
   bool unrolled_list = !is_strip || orig_restart;
   uint period = stipple_period ? stipple_period : 16u;

   for (uint p = tid; p < total_prims; p += 64u) {
      uint inst = p / prims_per_inst;
      uint prim_in_inst = p - inst * prims_per_inst;
      uint lv0, lv1;
      if (is_adj) {
         lv0 = (unrolled_list ? (prim_in_inst * 4u) : prim_in_inst) + 1u;
         lv1 = lv0 + 1u;
      } else {
         lv0 = unrolled_list ? (prim_in_inst * 2u) : prim_in_inst;
         lv1 = lv0 + 1u;
      }

      uint gv0 = inst * verts_per_inst + lv0;
      uint gv1 = inst * verts_per_inst + lv1;
      float4 p0 = out_buf[poly_tcs_in_offs_el(gv0, VARYING_SLOT_POS, vs_outputs)];
      float4 p1 = out_buf[poly_tcs_in_offs_el(gv1, VARYING_SLOT_POS, vs_outputs)];

      uint2 rec = libagx_line_stipple_segment_record(
         p0, p1, depth_clip_flags, wide, vp_scale_x, vp_scale_y, vp_trans_x,
         vp_trans_y);
      if (!is_strip)
         rec.y &= 1u;
      records[p] = rec;
   }

   if (!is_strip)
      return;

   barrier(CLK_GLOBAL_MEM_FENCE);

   if (!orig_restart) {
      if (inst_count >= 64u) {
         for (uint inst = tid; inst < inst_count; inst += 64u) {
            uint base = inst * prims_per_inst;
            uint s0 = 0u;
            for (uint i = 0; i < prims_per_inst; ++i) {
               uint2 r = records[base + i];
               uint steps = r.y >> 1;
               records[base + i] = (uint2)(r.x, (s0 << 1) | (r.y & 1u));
               s0 = (s0 + steps) % period;
            }
         }
      } else {
         for (uint inst = 0; inst < inst_count; ++inst) {
            line_stipple_scan_range(records, inst * prims_per_inst, 0u,
                                    prims_per_inst, period, tid, s_chunk);
         }
      }
   } else {
      uint count = orig_draw[0];
      uint first_idx = orig_draw[2];
      uintptr_t in_ptr = (uintptr_t)poly_index_buffer(
         orig_index_buffer, orig_index_buffer_range_el, first_idx,
         orig_index_size_B, nir_load_ro_sink_address_poly());
      uint in_range =
         poly_index_buffer_range_el(orig_index_buffer_range_el, first_idx);

      /* Scan the index buffer once to find sub-strip runs; every instance
       * shares the same index boundaries and scans its own records in
       * parallel. */
      uint needle = 0u;
      uint out_p = 0u;
      while (true) {
         if (tid == 0) {
            uint sub_start = out_p;
            uint sub_len = 0u;
            while (needle < count && out_p < prims_per_inst && sub_len == 0u) {
               uint next_r = needle;
               while (next_r < count &&
                      poly_load_index(in_ptr, in_range, next_r,
                                      orig_index_size_B) !=
                         orig_restart_index) {
                  next_r++;
               }
               uint subcount = next_r - needle;
               uint subprims =
                  u_decomposed_prims_for_vertices((enum mesa_prim)orig_mode,
                                                  subcount);
               uint avail = prims_per_inst - out_p;
               sub_len = min(subprims, avail);
               sub_start = out_p;
               out_p += sub_len;
               needle = next_r + 1u;
            }
            s_sub[0] = sub_start;
            s_sub[1] = sub_len;
         }
         barrier(CLK_LOCAL_MEM_FENCE);

         uint sub_start = s_sub[0];
         uint sub_len = s_sub[1];
         if (sub_len == 0u)
            break;

         if (inst_count >= 8u || sub_len < 64u) {
            for (uint inst = tid; inst < inst_count; inst += 64u) {
               uint base = inst * prims_per_inst + sub_start;
               uint s0 = 0u;
               for (uint k = 0; k < sub_len; ++k) {
                  uint2 r = records[base + k];
                  uint steps = r.y >> 1;
                  records[base + k] = (uint2)(r.x, (s0 << 1) | (r.y & 1u));
                  s0 = (s0 + steps) % period;
               }
            }
         } else {
            for (uint inst = 0; inst < inst_count; ++inst) {
               line_stipple_scan_range(records, inst * prims_per_inst,
                                       sub_start, sub_len, period, tid,
                                       s_chunk);
            }
         }
         barrier(CLK_LOCAL_MEM_FENCE);
      }
   }
}
