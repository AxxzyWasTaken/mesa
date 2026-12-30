/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The margin of the box tests in a top-level structure.
 *
 * A box test rounds, so traversal widens boxes. The ray brings one margin for
 * all boxes of a structure: some units in the last place of the distance from
 * its origin to the farthest bound of the structure (Woop et al. 2013). A
 * single instance that reaches out to 1e8 makes that 30 units or more, for the
 * small boxes next to the ray too, and the ray enters every instance that it
 * passes within 30 units of.
 *
 * So a ray counts bounds only up to AGX3_AS_NEAR from the world's origin, and
 * the encoder adds the rest to each box that reaches farther. A bound e is
 * |e - o| <= |o| + |e| from a ray's origin o. The ray's margin is that of
 * |o| + AGX3_AS_NEAR, and the box has that of |e| - AGX3_AS_NEAR. Together
 * they are never less than the 5 * 2^-24 * (distance along the major axis +
 * the larger distance along the other two) of the paper.
 *
 * Nothing changes for a structure within AGX3_AS_BOX_NEAR of the origin.
 */
#ifndef LIBAGX_AGX3_AS_MARGIN_H
#define LIBAGX_AGX3_AS_MARGIN_H

#define AGX3_AS_NEAR 65536.0f

/* Boxes are widened from half of that on, by 6 * 2^-24 of the distance. The
 * difference makes up for rounding the wider box. */
#define AGX3_AS_BOX_NEAR  32768.0f
#define AGX3_AS_BOX_SLACK 3.5762786865234375e-07f

/* Hits farther out than 2^100 do not matter. With this limit, the slack is too
 * small to make a bound close to FLT_MAX infinite. */
#define AGX3_AS_BOX_FAR 1.2676506002282294e30f

/* Child bounds are multiples of a step from the node's base. When that base is
 * far away, for the sake of one child, the test of a child close to the ray
 * can be off by a rounding error of the distance to the base. 2^-14 steps are
 * at least 8 * 2^-24 of the node's extent. */
#define AGX3_AS_STEP_SLACK 6.103515625e-05f

#ifdef VULKAN
/* Widen the box of an instance, or of a node above instances. A box never gets
 * less than another box inside it, so nodes still hold their children. */
void
agx3_as_widen_box(inout vec3 lo, inout vec3 hi)
{
   vec3 reach = min(max(abs(lo), abs(hi)), AGX3_AS_BOX_FAR);
   vec3 beyond = max(reach - AGX3_AS_BOX_NEAR, 0.0);
   float two_axes = max(beyond.x + beyond.y,
                        beyond.z + max(beyond.x, beyond.y));
   lo -= two_axes * AGX3_AS_BOX_SLACK;
   hi += two_axes * AGX3_AS_BOX_SLACK;
}

/* Widen the node's grid step when a far base puts the last grid line on or
 * within AGX3_AS_STEP_SLACK of node_hi, so clamping in agx3_as_widen_child()
 * never strips the slack. */
void
agx3_as_widen_grid(vec3 base, vec3 node_hi, inout uvec3 exponent)
{
   for (uint a = 0u; a < 3u; ++a) {
      if (abs(base[a]) > AGX3_AS_BOX_NEAR && exponent[a] < 254u) {
         float unit = uintBitsToFloat(exponent[a] << 23);
         precise float last = base[a] + 127.0 * unit;
         precise float hi = node_hi[a] + unit * AGX3_AS_STEP_SLACK;
         if (hi > last)
            ++exponent[a];
      }
   }
}

/* Widen the bounds of a child before they are rounded to its node's grid. They
 * stay on the grid, which holds them. */
void
agx3_as_widen_child(vec3 base, uvec3 exponent, inout vec3 lo, inout vec3 hi)
{
   for (uint a = 0u; a < 3u; ++a) {
      if (abs(base[a]) > AGX3_AS_BOX_NEAR) {
         float unit = uintBitsToFloat(exponent[a] << 23);
         precise float last = base[a] + 127.0 * unit;
         lo[a] = max(lo[a] - unit * AGX3_AS_STEP_SLACK, base[a]);
         hi[a] = min(hi[a] + unit * AGX3_AS_STEP_SLACK,
                     min(last, uintBitsToFloat(0x7f7fffffu)));
      }
   }
}
#endif

#endif
