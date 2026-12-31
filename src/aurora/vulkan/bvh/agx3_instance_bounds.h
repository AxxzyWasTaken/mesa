/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Bounds of instances, for leaf generation. Include this before leaf.h.
 */
#ifndef HK_AGX3_INSTANCE_BOUNDS_H
#define HK_AGX3_INSTANCE_BOUNDS_H

#include "../../libagx/agx3c_as_metadata.h"
#include "vk_bvh_helpers.h"

/* The box around a rotated box is larger than the box around what is in it.
 * Rotate the up to eight child boxes of the bottom level's root node instead.
 * They are part of the structure this build reads its bounds from.
 *
 * GEN1 and M5 root nodes pack the words read here alike (see root_word() in
 * agx3_node.h and agx3c_legacy_leaf.comp). On GEN1, a copy that moves a
 * structure changes only the child slot in the low halves of words 5 and 6. */
struct hk_agx3_root_node {
   uvec2 word[8];
};
TYPE(hk_agx3_root_node, 8);

vk_aabb calculate_instance_node_bounds(vk_aabb blas_aabb, mat3x4 otw_matrix);

vk_aabb
hk_agx3_fine_instance_bounds_ex(uint64_t image, vk_aabb blas, vk_aabb coarse,
                                mat3x4 otw_matrix)
{
   REF(hk_agx3_root_node) root = REF(hk_agx3_root_node)(image);
   uint count = LIBAGX_M5_NODE_CHILD_COUNT(DEREF(root).word[7].x);
   if (count == 0u || count > 8u)
      return coarse;

   /* Compute slack before the child loop so `blas` dies before the loop's
    * register-pressure peak. */
   vec3 reach = vec4(max(abs(blas.min), abs(blas.max)), 1.0) *
                mat3x4(abs(otw_matrix[0]), abs(otw_matrix[1]), abs(otw_matrix[2]));
   vec3 slack = reach * 4.76837158203125e-7 /* 2^-21 */;

   vec3 base = uintBitsToFloat(
      uvec3(DEREF(root).word[1].x, DEREF(root).word[2].x, DEREF(root).word[3].x) << 16);
   uint exponent_x = DEREF(root).word[0].x, exponent_yz = DEREF(root).word[4].x;
   vec3 grid = uintBitsToFloat(uvec3(LIBAGX_M5_NODE_EXPONENT_X(exponent_x),
                                     LIBAGX_M5_NODE_EXPONENT_Y(exponent_yz),
                                     LIBAGX_M5_NODE_EXPONENT_Z(exponent_yz)) << 23);
   vk_aabb fine = vk_aabb(vec3(INFINITY), vec3(-INFINITY));
   /* Unrolled, this would take registers, and so threads, from every leaf. */
   [[dont_unroll]] for (uint c = 0u; c < count; ++c) {
      uvec2 w = DEREF(root).word[c];
      /* As the encoder evaluates them, so that each box holds its child. */
      precise vec3 lo = base + vec3(LIBAGX_M5_NODE_LO_X(w.y), LIBAGX_M5_NODE_LO_Y(w.y),
                                    LIBAGX_M5_NODE_LO_Z(w.y)) * grid;
      precise vec3 hi = base + vec3(LIBAGX_M5_NODE_HI_X(w.y), LIBAGX_M5_NODE_HI_Y(w.x, w.y),
                                    LIBAGX_M5_NODE_HI_Z(w.x)) * grid;
      /* The grid line above a child close to FLT_MAX can be infinite. */
      hi = min(hi, uintBitsToFloat(0x7f7fffffu));
      vk_aabb child = calculate_instance_node_bounds(vk_aabb(lo, hi), otw_matrix);
      fine.min = min(fine.min, child.min);
      fine.max = max(fine.max, child.max);
   }

   /* The coarse box has slack to hide the rounding of the transform far from
    * the origin. Keep a few units in the last place of it here. */
   fine.min = max(fine.min - slack, coarse.min);
   fine.max = min(fine.max + slack, coarse.max);
   if (!all(lessThanEqual(fine.min, fine.max)))
      return coarse;
   return fine;
}

vk_aabb
hk_agx3_fine_instance_bounds(uint64_t image, mat3x4 otw_matrix)
{
   vk_aabb blas = DEREF(REF(vk_aabb)(image + BVH_BOUNDS_OFFSET));
   vk_aabb coarse = calculate_instance_node_bounds(blas, otw_matrix);
   return hk_agx3_fine_instance_bounds_ex(image, blas, coarse, otw_matrix);
}
#define CALCULATE_FINE_INSTANCE_NODE_BOUNDS hk_agx3_fine_instance_bounds
#define CALCULATE_FINE_INSTANCE_NODE_BOUNDS_EX hk_agx3_fine_instance_bounds_ex

#endif
