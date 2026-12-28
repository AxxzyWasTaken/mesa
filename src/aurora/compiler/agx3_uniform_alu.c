/* SPDX-License-Identifier: MIT */
#include "agx3_uniform_alu.h"
#include <string.h>
#include "agx3_binder.h"

static bool
uniform_float_encode(enum agx_isa_encoding encoding,
                     enum agx3_uniform_float_op op, uint16_t dest,
                     const struct agx3_uniform_float_src src[3], bool saturate,
                     bool dest_cache, uint8_t wait_mask, bool half,
                     bool uniform_dest,
                     uint8_t output[16], uint8_t *length)
{
   const bool m5 = encoding == AGX_ISA_ENCODING_AGX3C;
   if ((!m5 && encoding != AGX_ISA_ENCODING_AGX3B) || !src || !output || !length ||
       (unsigned)op > AGX3_UNIFORM_FMA || dest >= 256 ||
       (!half && (dest & 1)) || wait_mask > (m5 ? 0xff : 0x3f))
      return false;

   /* AGX3C (M5) and AGX3D (M6) natively encode uniform operands on f32 and
    * f16 ADD/MUL/FMA with saturate, abs, and neg modifiers (register indices
    * stay below M5's 252-half allocator limit). Uniform destinations remain
    * restricted to the constant-program forms (FMA R*R+R and MUL imm*R). */
   if (m5) {
      const unsigned count = op == AGX3_UNIFORM_FMA ? 3 : 2;
      unsigned regs = 0, immediates = 0;
      for (unsigned i = 0; i < count; ++i) {
         regs += src[i].kind == AGX3_FLOAT_REGISTER;
         immediates += src[i].kind == AGX3_FLOAT_IMMEDIATE;
         if ((src[i].half && !half &&
              ((src[i].kind == AGX3_FLOAT_UNIFORM &&
                (op != AGX3_UNIFORM_FMA || i == 2 || src[i].abs || src[i].neg)) ||
               (src[i].kind == AGX3_FLOAT_REGISTER && uniform_dest) ||
               src[i].kind == AGX3_FLOAT_IMMEDIATE)) ||
             (src[i].kind == AGX3_FLOAT_REGISTER && src[i].value >= 252))
            return false;
      }
      if (dest >= 252)
         return false;
      if (uniform_dest) {
         /* U=RRR FMA and U=IR MUL, unmodified, f32 only. */
         if (half || saturate || op == AGX3_UNIFORM_FADD ||
             (op == AGX3_UNIFORM_FMA && regs != 3) ||
             (op == AGX3_UNIFORM_FMUL && (regs != 1 || immediates != 1)))
            return false;
         for (unsigned i = 0; i < count; ++i) {
            if (src[i].neg || src[i].abs)
               return false;
         }
      }
   }

   /* Direct uniform destinations are witnessed in constant programs, with
    * aligned low-file f32 results and plain GPR/immediate sources. Keep the
    * independently qualified main-program source contract unchanged. */
   if (uniform_dest && (half || dest >= 128 || dest_cache || saturate))
      return false;

   const unsigned count = op == AGX3_UNIFORM_FMA ? 3 : 2;
   bool uniform = false, reg = false;
   unsigned half_uniforms = 0;
   unsigned half_regs = 0;
   for (unsigned i = 0; i < count; ++i) {
      const bool source_half = half || src[i].half;
      const bool allow_half_reg =
         !half && !uniform_dest && src[i].kind == AGX3_FLOAT_REGISTER;
      if (src[i].half && !half && src[i].kind != AGX3_FLOAT_UNIFORM &&
          !allow_half_reg)
         return false;
      if (src[i].half && !half) {
         if (src[i].kind == AGX3_FLOAT_UNIFORM) {
            if (++half_uniforms > 1 || saturate)
               return false;
         } else {
            half_regs++;
         }
      }
      if (uniform_dest && (src[i].kind == AGX3_FLOAT_UNIFORM ||
                           src[i].abs || src[i].neg))
         return false;
      switch (src[i].kind) {
      case AGX3_FLOAT_UNIFORM:
         uniform = true;
         if (src[i].value >= 512 || (!source_half && (src[i].value & 1)) ||
             src[i].cache || src[i].discard)
            return false;
         if (!half && source_half && (src[i].abs || src[i].neg)) {
            /* Keep mixed-width half uniforms in f32 ops plain. */
            return false;
         }
         break;
      case AGX3_FLOAT_REGISTER:
         reg = true;
         if (src[i].value >= 256 || (!source_half && (src[i].value & 1)) ||
             (src[i].cache && src[i].discard))
            return false;
         break;
      case AGX3_FLOAT_IMMEDIATE:
         if (src[i].value > 255 || src[i].cache || src[i].discard)
            return false;
         break;
      default:
         return false;
      }

   }
   /* Native main-program witnesses all retain at least one GPR operand.
    * All-uniform/immediate expressions keep one materialized input until
    * their port and constant-program contracts have their own witness. */
   if (!reg || (!uniform_dest && !uniform) || (half_uniforms && half_regs))
      return false;

   /* Apple G17P/G16G uniform_repeat: 09010e0d210e02c2. Domain 3 selects
    * uniform f36/f53 instead of register f35/f52. ADD and MUL use the same
    * first two operand records. */
   enum agx3_mnemonic mnemonic = half ? (op == AGX3_UNIFORM_FADD   ? AGX3_MN_f16add
                                  : op == AGX3_UNIFORM_FMUL ? AGX3_MN_f16mul
                                                            : AGX3_MN_f16fma)
                               : (op == AGX3_UNIFORM_FADD   ? AGX3_MN_f32add
                                  : op == AGX3_UNIFORM_FMUL ? AGX3_MN_f32mul
                                                            : AGX3_MN_f32fma);
   uint8_t best[16], best_length = 0;
   for (unsigned swap = 0; swap < 2; ++swap) {
      /* For plain M5 FMA without uniform addend, prefer uniform in operand 1
       * (for compact 6B ep2); when modifiers are present try both orders so
       * negated/abs operands can use shorter endpoints. */
      if (m5 && op == AGX3_UNIFORM_FMA && !uniform_dest &&
          src[2].kind != AGX3_FLOAT_UNIFORM &&
          !src[0].half && !src[1].half && !src[2].half &&
          !src[0].abs && !src[0].neg && !src[1].abs && !src[1].neg &&
          src[1 ^ swap].kind != AGX3_FLOAT_UNIFORM)
         continue;
      if (m5 && op == AGX3_UNIFORM_FMUL && uniform_dest &&
          src[swap].kind != AGX3_FLOAT_IMMEDIATE)
         continue;
      struct agx3_field_kv fields[48] = {
         {uniform_dest ? 3 : 2, dest},
         {9, uniform_dest ? 3 : 2}, {10, half ? 1 : 2},
      };
      unsigned n = 3;
      if (dest_cache)
         fields[n++] = (struct agx3_field_kv){11, 1};
      if (saturate)
         fields[n++] = (struct agx3_field_kv){14, 1};
      for (unsigned i = 0; i < count; ++i) {
         const struct agx3_uniform_float_src *s = &src[i < 2 ? i ^ swap : i];
         const unsigned base = (half ? 16 : 17) + 17 * i;
         unsigned value = s->value;
         if (s->kind == AGX3_FLOAT_IMMEDIATE) {
            if (s->abs)
               value &= 0x7f;
            if (s->neg)
               value ^= 0x80;
         }
         if (value)
            fields[n++] = (struct agx3_field_kv){base + s->kind - 1, value};
         fields[n++] = (struct agx3_field_kv){base + 8, s->kind};
         fields[n++] =
            (struct agx3_field_kv){base + 9, half || s->half ? 1 : 2};
         if (s->cache)
            fields[n++] = (struct agx3_field_kv){base + 10, 1};
         if (s->discard)
            fields[n++] = (struct agx3_field_kv){base + 12, 1};
         if (s->kind != AGX3_FLOAT_IMMEDIATE && s->abs)
            fields[n++] = (struct agx3_field_kv){base + 13, 1};
         if (s->kind != AGX3_FLOAT_IMMEDIATE && s->neg)
            fields[n++] = (struct agx3_field_kv){base + 14, 1};
      }
      if (!half && op == AGX3_UNIFORM_FMUL) {
         fields[n++] = (struct agx3_field_kv){60, 2};
         fields[n++] = (struct agx3_field_kv){74, 2};
      } else if (!half && op == AGX3_UNIFORM_FMA) {
         fields[n++] = (struct agx3_field_kv){77, 2};
         fields[n++] = (struct agx3_field_kv){91, 2};
      }
      if (m5) {
         if (half) {
            fields[n++] = (struct agx3_field_kv){
               op == AGX3_UNIFORM_FMA ? 66 : 49, 3};
            fields[n++] = (struct agx3_field_kv){
               op == AGX3_UNIFORM_FMA ? 67 : 50,
               op == AGX3_UNIFORM_FMA    ? 42
               : op == AGX3_UNIFORM_FMUL ? 47
                                         : 41};
         } else {
            /* f95/f78 is 3 for a GPR result and 1 for a uniform one; ADD has
             * f50=3/f51=48 instead. */
            const unsigned kind = uniform_dest ? 1 : 3;
            fields[n++] = (struct agx3_field_kv){
               op == AGX3_UNIFORM_FMA ? 95 : op == AGX3_UNIFORM_FMUL ? 78 : 50,
               op == AGX3_UNIFORM_FADD ? 3 : kind};
            fields[n++] = (struct agx3_field_kv){
               op == AGX3_UNIFORM_FMA ? 96 : op == AGX3_UNIFORM_FMUL ? 79 : 51,
               op == AGX3_UNIFORM_FMA ? 55 : op == AGX3_UNIFORM_FMUL ? 62 : 48};
         }
      }
      if (wait_mask) {
         const unsigned wait_base = half ? (op == AGX3_UNIFORM_FMA ? 68 : 51)
                                    : op == AGX3_UNIFORM_FADD ? 52
                                    : op == AGX3_UNIFORM_FMUL ? 80
                                                              : 97;
         for (unsigned i = 0; i < (m5 ? 8 : 6); ++i)
            if (wait_mask & (1u << i))
               fields[n++] = (struct agx3_field_kv){wait_base + i, 1};
      }

      /* M5 adds the slot-seven/eight endpoints, and its f32 MUL endpoints
       * are not ordered by length. Use the same complete endpoint domain
       * as the native register-only FALU encoder. */
      const unsigned last_ep = (m5 && !half)
                                  ? (op == AGX3_UNIFORM_FMA    ? 7
                                     : op == AGX3_UNIFORM_FADD ? 3
                                                               : 5)
                                  : op == AGX3_UNIFORM_FMA ? 5 : 3;
      /* Compact wait selectors express one slot. Use the independent fields
       * for multiple producers, without draining unrelated outstanding work. */
      const unsigned first_ep = (wait_mask & (wait_mask - 1))
                                   ? (m5 && !half && op == AGX3_UNIFORM_FMUL
                                         ? 3
                                         : last_ep)
                                   : 0;
      uint8_t bytes[16], size;
      if (agx3_bind_compose_ep_range(encoding, mnemonic, first_ep, last_ep,
                                     -1, best_length, !m5, NULL, 0, fields, n,
                                     bytes, &size)) {
         memcpy(best, bytes, size);
         best_length = size;
      }
   }
   if (!best_length)
      return false;
   memcpy(output, best, best_length);
   *length = best_length;
   return true;
}

bool
agx3_uniform_float_encode(enum agx_isa_encoding encoding,
                          enum agx3_uniform_float_op op, uint16_t dest,
                          const struct agx3_uniform_float_src src[3],
                          bool saturate, bool dest_cache, uint8_t wait_mask,
                          uint8_t output[16], uint8_t *length)
{
   return uniform_float_encode(encoding, op, dest, src, saturate, dest_cache,
                               wait_mask, false, false, output, length);
}

bool
agx3_uniform_half_encode(enum agx_isa_encoding encoding,
                         enum agx3_uniform_float_op op, uint16_t dest,
                         const struct agx3_uniform_float_src src[3],
                         bool saturate, bool dest_cache, uint8_t wait_mask,
                         uint8_t output[16], uint8_t *length)
{
   return uniform_float_encode(encoding, op, dest, src, saturate, dest_cache,
                               wait_mask, true, false, output, length);
}

bool
agx3_uniform_float_store_encode(enum agx_isa_encoding encoding,
                                enum agx3_uniform_float_op op, uint16_t dest,
                                const struct agx3_uniform_float_src src[3],
                                uint8_t wait_mask,
                                uint8_t output[16], uint8_t *length)
{
   return uniform_float_encode(encoding, op, dest, src, false, false,
                               wait_mask, false, true, output, length);
}

bool
agx3_uniform_minmax_encode(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t reg, uint16_t uniform, bool half,
                           bool maximum, bool cache, bool discard,
                           bool dest_cache, uint8_t wait_mask,
                           uint8_t output[16], uint8_t *length)
{
   if (encoding != AGX_ISA_ENCODING_AGX3B || !output || !length ||
       dest >= 256 || reg >= 256 || uniform >= 512 ||
       (!half && ((dest | reg | uniform) & 1)) || (cache && discard) ||
       wait_mask > 0x3f)
      return false;

   const unsigned width = half ? 1 : 2;
   struct agx3_field_kv fields[32] = {
      {3, dest},        {10, 2},       {11, width},
      {12, dest_cache}, {35, reg},     {42, 2},
      {43, width},      {44, cache},   {46, discard},
      {53, uniform},    {59, 3},       {60, width},
      {69, reg},        {76, 2},       {77, width},
      {78, cache},      {80, discard}, {87, uniform},
      {93, 3},          {94, width},   {110, maximum ? 7 : 3},
   };
   unsigned n = 21;
   for (unsigned i = 0; i < 6; ++i)
      fields[n++] = (struct agx3_field_kv){102 + i, (wait_mask >> i) & 1};
   for (unsigned ep = half ? 5 : 7; ep < 36; ++ep) {
      uint8_t candidate[16], size;
      if (agx3_bind_compose(encoding, AGX3_MN_fsel, ep, NULL, 0, fields, n, candidate,
                            &size)) {
         memcpy(output, candidate, size);
         *length = size;
         return true;
      }
   }
   return false;
}
