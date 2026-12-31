/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Native G17P node encoding helpers shared by node encoding (agx3_leaf.comp)
 * and refit propagation (agx3_refit.comp).
 */
#ifndef HK_AGX3_NODE_H
#define HK_AGX3_NODE_H

#include "../../libagx/agx3_as_margin.h"

TYPE(uvec3, 4);

#define RO_TYPE(type, align)                                                  \
   layout(buffer_reference, buffer_reference_align = align, scalar)           \
   readonly buffer type##_ro_ref                                              \
   {                                                                          \
      type value;                                                             \
   };
#define RO_REF(type) type##_ro_ref
#define RO_INDEX(type, ptr, idx) (RO_REF(type)(uint64_t(ptr)) + (idx))

RO_TYPE(uint32_t, 4);
RO_TYPE(hk_agx3_retained_state, 4);
RO_TYPE(hk_agx3_retained_job, 4);

bool
finite(float x)
{
   return !isnan(x) && !isinf(x);
}
float
origin_down(float x)
{
   uint bits = floatBitsToUint(x);
   uint upper_bits = bits >> 16;
   if ((bits & 0x80000000u) != 0 && (bits & 65535u) != 0)
      ++upper_bits;
   return uintBitsToFloat(upper_bits << 16);
}

/* Whether an axis has no encoding in a node. Its extent is measured from the
 * rounded origin, which overflows for some bounds whose hi - lo does not. Of
 * finite bounds, fit_root() refuses just these; an envelope must refuse them
 * too, as it runs beside node encoding and cannot see what that refused. */
bool
root_overflows(float lo, float hi)
{
   precise float extent = hi - origin_down(lo);
   return isinf(extent);
}

/* Gives a flat axis of an envelope some thickness: above the plane, or below a
 * plane so close to FLT_MAX that the upper bound would be infinite. */
void
pad_flat_axis(inout float lo, inout float hi)
{
   float pad = max(abs(lo), 1.0) * 1.52587890625e-05;
   precise float above = lo + pad;
   if (isinf(above))
      lo -= pad;
   else
      hi = above;
}

float
step(uint exponent)
{
   return uintBitsToFloat(exponent << 23);
}

float
inv_step(uint exponent)
{
   /* Exact reciprocal of step(exponent) = 2^(exponent - 127) for 1 <= exponent <= 254. */
   float s = uintBitsToFloat((254u - min(exponent, 253u)) << 23);
   return exponent == 254u ? s * 0.5 : s;
}

bool
fit_root(vec3 lo, vec3 hi, out vec3 base, out uvec3 exponent)
{
   for (uint a = 0; a < 3; ++a) {
      base[a] = origin_down(lo[a]);
      precise float extent = hi[a] - base[a];
      if (!finite(base[a]) || !finite(extent) || lo[a] > hi[a])
         return false;
      precise float unit = extent * (1.0 / 127.0);
      uint bits = floatBitsToUint(unit);
      uint e = (bits >> 23) & 255u;
      if (e != 0 && (bits & 0x7fffffu) != 0)
         ++e;
      e = max(e, 1u);
      /* step(e) is an exact power of two, so 127.0 * step(e) is exact in f32
       * (or +inf for e >= 249, where any finite extent satisfies <= 127 * step(e)).
       * unit = extent * (1.0 / 127.0) is within 1 ULP of extent/127, so at
       * most one step bump is needed for extent and at most one more when
       * base + 127 * step(e) rounds below hi. */
      if (e < 255u && extent > 127.0 * step(e))
         ++e;
      if (e < 255u) {
         precise float hi_bound = base[a] + 127.0 * step(e);
         if (hi_bound < hi[a])
            ++e;
      }
      if (e == 255u)
         return false;
      exponent[a] = e;
   }
   return true;
}

/* Stores go through these helpers: glslang's precise propagation runs out
 * of memory on buffer-reference stores written out in main(). */
void
store32(uint64_t address, uint value)
{
   DEREF(REF(uint32_t)(address)) = value;
}

void
store_word64(uint64_t address, uint64_t value)
{
   DEREF(REF(uint64_t)(address)) = value;
}

void
store96(uint64_t address, uvec3 value)
{
   DEREF(REF(uvec3)(address)) = value;
}

void
store128(uint64_t address, uvec4 value)
{
   DEREF(REF(uvec4)(address)) = value;
}

void
store_aabb(uint64_t address, vec3 lo, vec3 hi)
{
   DEREF(REF(vk_aabb)(address)).min = lo;
   DEREF(REF(vk_aabb)(address)).max = hi;
}

/* The 128-byte header at +64 of a nonempty image, each word written once.
 * Offsets are from the image; tables that a structure does not have point at
 * its descriptor.
 *
 * A structure whose bounds the nodes cannot encode is not live. Like an empty
 * one it has NaN bounds and no readiness, so rays and instances never enter
 * it. It keeps its size, so that a copy leaves room for an update that brings
 * it back within range, but its descriptor counts no primitives: serialization
 * would look for a record of each instance, which a failed node did not write.
 * The rest of the descriptor belongs to a live structure. */
void
gen1_write_header(uint64_t image, bool live, bool instances, uint version,
                  uint64_t size, vec3 lo, vec3 hi, uint64_t transforms,
                  uint64_t descriptor, uint64_t pointers, uint resource_id,
                  uint opaque_build_word)
{
   uint64_t h = image + 64ul;
   uvec3 lo_bits = live ? floatBitsToUint(lo) : uvec3(0x7fc00000u);
   uvec3 hi_bits = live ? floatBitsToUint(hi) : uvec3(0x7fc00000u);
   uvec2 t = unpackUint2x32(transforms), d = unpackUint2x32(descriptor);
   store128(h, uvec4((instances ? 0x8000f032u : 0x2000f032u) | (version << 24),
                     0x08000000u, unpackUint2x32(size)));
   store128(h + 16ul, uvec4(lo_bits, hi_bits.x));
   store128(h + 32ul, uvec4(hi_bits.yz, t));
   store128(h + 48ul, uvec4(d, d));
   store128(h + 64ul, uvec4(unpackUint2x32(pointers), t));
   store128(h + 80ul, uvec4(unpackUint2x32(image), t));
   store128(h + 96ul, uvec4(live ? 1u : 0u, 0u, 0u, 0u));
   store128(h + 112ul, uvec4(max(resource_id, 1u), 0u, opaque_build_word,
                             0x01000000u));
   if (!live)
      store32(image + descriptor, 0u);
}

/* Bounds a refit leaves for a job that failed: its ancestors fail too. */
#define HK_AGX3_FAILED_BOUNDS vec3(uintBitsToFloat(0x7fc00000u))

/* Root word t of a node with `count` children: its header bits, then the
 * bounds of child t (lo, hi) quantized against the node's base and
 * exponent. Clears `ok` when the bounds do not fit. For HK_AGX3_NODE_MIXED,
 * `count` packs HK_AGX3_MIXED_COUNTS(inner_count, leaf_count) with lanes
 * 0..inner_count-1 as inner children and lanes inner_count..total-1 as leaf
 * boxes (capacity = 1, w0 = 0xa2, w7 = 0x40c0 | (type << 8) | control). */
uint64_t
root_word(uint t, uint count, uint kind, uint triangle_type0, uint child_slot,
          uint slot_bias, vec3 base, uvec3 exponent, vec3 lo, vec3 hi, inout bool ok)
{
   bool leaf = kind == HK_AGX3_NODE_LEAF, instances = kind == HK_AGX3_NODE_INSTANCES;
   bool aabbs = kind == HK_AGX3_NODE_AABBS;
   bool mixed = kind == HK_AGX3_NODE_MIXED;
   uint inner_count = mixed ? HK_AGX3_MIXED_INNER_COUNT(count)
                            : ((leaf || instances || aabbs) ? 0u : count);
   uint leaf_count = mixed ? HK_AGX3_MIXED_LEAF_COUNT(count)
                           : ((leaf || instances || aabbs) ? count : 0u);
   uint total = inner_count + leaf_count;
   uint capacity = mixed ? 1u : max(min(leaf_count, 4u), 1u);
   uint word = 0u;
   uint high = 0u;
   if (t == 0)
      word = (instances ? 0xe1u : 0xa0u) |
             ((leaf || mixed) ? capacity << 1 : 0u) | (exponent.x << 8);
   else if (t <= 3)
      word = floatBitsToUint(base[t - 1u]) >> 16;
   else if (t == 4)
      word = (exponent.y << 8) | exponent.z;
   else if (t == 5)
      word = (child_slot + slot_bias) >> 16;
   else if (t == 6)
      word = (child_slot + slot_bias) & 65535u;
   else
      word = instances ? (0x1a00u | (count == 8u ? 0x3fu : count << 3))
             : aabbs ? (0x18c0u | (count == 8u ? 0x3fu : count << 3))
             : mixed ? (0x40c0u | (triangle_type0 << 8) | (count & 0x3fu))
             : leaf ? (0x40c0u | (triangle_type0 << 8) |
                                 (count == 8u ? 0x3fu : count << 3))
                    : (0x1f00u | (count == 8u ? 0u : count));
   if (t < total) {
      if (leaf || instances || aabbs || (mixed && t >= inner_count))
         word |= ((t - inner_count) << 16) | (1u << 20);
      for (uint a = 0; a < 3; ++a) {
         float s = step(exponent[a]);
         float inv_s = inv_step(exponent[a]);
         uint lo_q = uint(clamp(floor((lo[a] - base[a]) * inv_s), 0.0, 127.0));
         uint hi_q = uint(clamp(ceil((hi[a] - base[a]) * inv_s), 0.0, 127.0));
         precise float rlo = base[a] + float(lo_q) * s;
         precise float rhi = base[a] + float(hi_q) * s;
         while (rlo > lo[a] && lo_q > 0u) {
            --lo_q;
            rlo = base[a] + float(lo_q) * s;
         }
         while (rhi < hi[a] && hi_q < 127u) {
            ++hi_q;
            rhi = base[a] + float(hi_q) * s;
         }
         if (rlo > lo[a] || rhi < hi[a])
            ok = false;
         if (a == 0u) {
            high |= (lo_q << 25) | (hi_q << 4);
         } else if (a == 1u) {
            word |= hi_q << 29;
            high |= (lo_q << 18) | (hi_q >> 3);
         } else {
            word |= hi_q << 22;
            high |= lo_q << 11;
         }
      }
   }
   return packUint2x32(uvec2(word, high));
}

#endif /* HK_AGX3_NODE_H */
