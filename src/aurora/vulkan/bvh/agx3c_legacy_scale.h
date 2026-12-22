/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

void
store128(uint64_t address, uvec4 value)
{
   DEREF(REF(uvec4)(address)) = value;
}

/* A node keeps the upper half of its origin, rounded down. */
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

/* The reciprocal of a root node's step, 2^(exponent - 127). A finite extent
 * over 127 steps gives a root exponent of 1 to 249, so both are normal powers
 * of two, and multiplying by this is exactly dividing by the step. */
float
m5_root_inv_step(uint exponent)
{
   return uintBitsToFloat((254u - exponent) << 23);
}

/* The 128-byte header at +64 of a nonempty image, each word written once.
 * Offsets are from the image; tables that a structure does not have point at
 * its descriptor.
 *
 * A structure whose bounds the nodes cannot encode is not live. Like an empty
 * one it has NaN bounds and no readiness or ID, so rays and instances never
 * enter it, but its size and offsets are real: its metadata is behind the
 * image, instance encoding finds its tables, and a copy leaves room for an
 * update that brings it back within range. */
void
m5_write_header(uint64_t image, bool live, bool instances, uint64_t size,
                vec3 lo, vec3 hi, uint64_t transforms, uint64_t descriptor,
                uint64_t pointers, uint resource_id, uint opaque_build_word)
{
   uint64_t h = image + 64ul;
   uvec3 lo_bits = live ? floatBitsToUint(lo) : uvec3(0x7fc00000u);
   uvec3 hi_bits = live ? floatBitsToUint(hi) : uvec3(0x7fc00000u);
   uint id = live ? max(resource_id, 1u) : 0u;
   uvec2 t = unpackUint2x32(transforms), d = unpackUint2x32(descriptor);
   store128(h, uvec4(instances ? 0x8300f032u : 0x2300f032u, 0x08000000u,
                     unpackUint2x32(size)));
   store128(h + 16ul, uvec4(lo_bits, hi_bits.x));
   store128(h + 32ul, uvec4(hi_bits.yz, t));
   store128(h + 48ul, uvec4(d, d));
   store128(h + 64ul, uvec4(unpackUint2x32(pointers), t));
   store128(h + 80ul, uvec4(unpackUint2x32(image), t));
   store128(h + 96ul, uvec4(live ? 1u : 0u, 0u, 0u, 0u));
   store128(h + 112ul, uvec4(id, 0u, opaque_build_word, 0x01000000u));
}

/* Use the reciprocal estimate only to locate an integer quotient. Its exact
 * 48-bit product/remainder gives round-to-nearest-even without shader f64 or
 * a general 64-bit division. A float/FMA refinement alone was insufficient
 * on the current M5 compiler path for some captured-envelope scale tests. */
uint
reciprocal_rte(float value)
{
   uint bits = floatBitsToUint(value);
   if ((bits & 0x80000000u) != 0 || (bits & 0x7fffffffu) == 0 ||
       (bits & 0x7f800000u) == 0x7f800000u)
      return 0x7f800000u;
   int exponent = int((bits >> 23) & 255u);
   uint mantissa = bits & 0x7fffffu;
   if (exponent != 0) {
      mantissa |= 0x800000u;
   } else {
      int shift = 23 - findMSB(mantissa);
      mantissa <<= shift;
      exponent = 1 - shift;
   }
   int result_exponent = max(253 - exponent, 0);
   if (result_exponent >= 255)
      return 0x7f800000u;
   int numerator_bit = result_exponent == 0 ? 299 - exponent : 47;
   uint64_t numerator = 1ul << numerator_bit;
   uint estimate_bits = floatBitsToUint(1.0 / float(mantissa));
   int estimate_exponent = int((estimate_bits >> 23) & 255u);
   uint estimate_mantissa = 0x800000u | (estimate_bits & 0x7fffffu);
   int estimate_shift = 150 - numerator_bit - estimate_exponent;
   /* An exact power-of-two mantissa has a reciprocal exponent one higher
    * than the other mantissas. Scale left in that case: a negative right
    * shift otherwise loses the estimate and makes correction take millions
    * of iterations (or wrap), hanging the envelope dispatch. */
   uint quotient = estimate_shift < 0
                      ? estimate_mantissa << uint(-estimate_shift)
                      : estimate_mantissa >> uint(estimate_shift);
   uint64_t product = uint64_t(mantissa) * uint64_t(quotient);
   while (product > numerator) {
      --quotient;
      product -= uint64_t(mantissa);
   }
   while (product + uint64_t(mantissa) <= numerator) {
      ++quotient;
      product += uint64_t(mantissa);
   }
   uint64_t twice_remainder = (numerator - product) * 2ul;
   if (twice_remainder > uint64_t(mantissa) ||
       (twice_remainder == uint64_t(mantissa) && (quotient & 1u) != 0))
      ++quotient;
   if (quotient == 0x1000000u) {
      quotient >>= 1;
      ++result_exponent;
   }
   return result_exponent == 0
             ? quotient
             : (uint(result_exponent) << 23) | (quotient & 0x7fffffu);
}

/* A point or axis-aligned line has zero surface area. Keep its exact bounds
 * and use a neutral scale. The area of bounds that fit the nodes can still
 * underflow or overflow in float32. Clamp it to the closest normal value, so
 * that the reciprocal is finite and not zero. Callers refuse the bounds that do
 * not fit. */
uint
m5_envelope_scale(vec3 lo, vec3 hi)
{
   bvec3 collapsed = equal(lo, hi);
   if (uint(collapsed.x) + uint(collapsed.y) + uint(collapsed.z) >= 2u)
      return 0x3f800000u;

   precise vec3 extent = hi - lo;
   precise float xy = extent.x * extent.y;
   precise float xz = extent.x * extent.z;
   precise float yz = extent.y * extent.z;
   precise float area = (xy + xz) + yz;
   if (isnan(area) || area < 0.0)
      return 0x7f800000u;
   return reciprocal_rte(clamp(area, uintBitsToFloat(0x00800000u),
                               uintBitsToFloat(0x7f7fffffu)));
}
