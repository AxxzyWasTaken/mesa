/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Which operations tie the lanes of a quad, SIMD-group or workgroup together.
 * NIR flags the generic ones (subgroup and quad operations, derivatives), but
 * not the AGX operations listed here. */

#pragma once

#include "compiler/nir/nir.h"

/* The result depends on which lanes run the operation together. */
static inline bool
agx_nir_reads_active_lanes(const nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_infos[intr->intrinsic].flags &
       (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_load_helper_invocation:
      return true;
   default:
      return false;
   }
}

/* A loop with this operation must not be copied, split or unrolled: lanes that
 * ran the same iteration together would then run different copies. On top of
 * the above these are the operations that end or demote lanes, barriers, and
 * the AGX operations that act for the whole SIMD-group or workgroup (ray
 * traversal and its shared state, mesh payload barriers). */
static inline bool
agx_nir_lane_dependent(const nir_intrinsic_instr *intr)
{
   if (agx_nir_reads_active_lanes(intr))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_intersect_ray_agx:
   case nir_intrinsic_continue_ray_agx:
   case nir_intrinsic_intersect_ray_gen1_agx:
   case nir_intrinsic_continue_ray_gen1_agx:
   case nir_intrinsic_load_scs_uniform_agx:
   case nir_intrinsic_store_scs_uniform_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
      return true;
   default:
      return false;
   }
}
