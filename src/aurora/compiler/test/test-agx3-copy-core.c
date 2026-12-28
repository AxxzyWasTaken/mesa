/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * `copy dest32, uniform32` reproduced byte-for-byte against Apple's own
 * instructions.  Every positive vector below is lifted verbatim from the
 * G16G (AGX3b) and G17S (AGX3c) corpus in agx3_compose_corpus_vectors.c,
 * where these appear as copy.ep0 with f23 = 3 (uniform source kind),
 * f24 = 2 (32-bit), f2 = destination half, f17 = uniform half.
 */

#include "agx3_copy_core.h"

#include "agx3_binder.h"
#include "agx3_compose/agx3_decode.h"

#include "util/macros.h"

#include <stdio.h>
#include <string.h>

static unsigned checks;
static unsigned failures;

#define CHECK(x)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         ++failures;                                                           \
      }                                                                        \
   } while (0)

static bool
agx3b_ep0_wait_ok(uint16_t wait_mask)
{
   return wait_mask == 0 || (wait_mask & (wait_mask - 1)) == 0 ||
          wait_mask == 0x03u;
}

static bool
reference_reg_to_uniform(uint16_t uniform_half, uint16_t src_half, bool kill,
                         uint8_t out[AGX3_COPY_MAX_LENGTH], uint8_t *len)
{
   const struct agx3_field_kv compact[] = {
      {9, 3}, {10, 2}, {23, 2}, {24, 2},
   };
   const struct agx3_field_kv extended[] = {
      {9, 3}, {10, 2}, {23, 2}, {24, 2}, {39, 1},
   };
   const struct agx3_field_kv overrides[] = {
      {3, uniform_half}, {16, src_half}, {27, kill},
   };
   const bool wide = uniform_half >= 128;
   return agx3_bind_compose(
      AGX_ISA_ENCODING_AGX3B, AGX3_MN_copy, wide ? 1 : 0,
      wide ? extended : compact,
      wide ? ARRAY_SIZE(extended) : ARRAY_SIZE(compact), overrides,
      ARRAY_SIZE(overrides), out, len);
}

struct copy_vec {
   enum agx_isa_encoding enc;
   uint16_t dest_half;
   uint16_t uniform_half;
   uint8_t bytes[AGX3_COPY_MAX_LENGTH];
   uint8_t length;
};

static const struct copy_vec vectors[] = {
   {AGX_ISA_ENCODING_AGX3B, 70, 36, {0x3b, 0x24, 0x81, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 72, 38, {0x4b, 0x26, 0x81, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 26, 80, {0xdb, 0x50, 0x01, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 28, 82, {0xeb, 0x52, 0x01, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 22, 120, {0xbb, 0x78, 0x01, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 16, 56, {0x8b, 0x38, 0x01, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 74, 0, {0x5b, 0x00, 0x81, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 76, 2, {0x6b, 0x02, 0x81, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 62, 4, {0xfb, 0x04, 0x41, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 42, 64, {0x5b, 0x40, 0x41, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 96, 80, {0x0b, 0x50, 0xc1, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3B, 6, 56, {0x3b, 0x38, 0x01, 0x08}, 4},
   {AGX_ISA_ENCODING_AGX3C, 52, 36, {0xab, 0x24, 0x41, 0x08}, 4},
};

int
main(void)
{
   for (unsigned i = 0; i < sizeof(vectors) / sizeof(vectors[0]); ++i) {
      const struct copy_vec *v = &vectors[i];
      uint8_t out[AGX3_COPY_MAX_LENGTH];
      uint8_t len = 0;

      memset(out, 0xcd, sizeof(out));
      const bool ok = agx3_copy_encode_uniform_to_reg32(
         v->enc, v->dest_half, v->uniform_half, out, &len);

      CHECK(ok);
      if (!ok)
         continue;

      CHECK(len == v->length);
      if (len != v->length)
         continue;

      if (memcmp(out, v->bytes, len) != 0) {
         ++failures;
         fprintf(stderr, "FAIL vector %u (r%u <- u%u): got", i, v->dest_half,
                 v->uniform_half);
         for (unsigned b = 0; b < len; ++b)
            fprintf(stderr, " %02x", out[b]);
         fprintf(stderr, ", want");
         for (unsigned b = 0; b < v->length; ++b)
            fprintf(stderr, " %02x", v->bytes[b]);
         fprintf(stderr, "\n");
      }
      ++checks;
   }

   /* The 16-bit register-to-register move, including an odd destination. */
   {
      static const struct {
         uint16_t dest, src;
         uint8_t bytes[4];
      } reg16[] = {
         {0, 5, {0x03, 0x05, 0x29, 0x00}},
         {1, 6, {0x03, 0x06, 0x29, 0x01}},
      };
      for (unsigned i = 0; i < 2; ++i) {
         uint8_t o[AGX3_COPY_MAX_LENGTH];
         uint8_t l = 0;
         CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, reg16[i].dest,
                                      reg16[i].src, true, false, true, 0, o, &l));
         CHECK(l == 4);
         CHECK(memcmp(o, reg16[i].bytes, 4) == 0);
      }
      uint8_t o[AGX3_COPY_MAX_LENGTH];
      uint8_t l = 0;
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, 256, 5, true, false, true, 0, o, &l));
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, 0, 256, true, false, true, 0, o, &l));

      /* Pin the ep0/ep1 split at AGX3_COPY_REG16_DEST_HALVES (128) from both
       * sides: half 127 stays four-byte ep0, half 128 escalates to ten-byte
       * ep1 for both reg16 and uniform_to_reg16, and half 256 fails closed. */
      CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B,
                                   AGX3_COPY_REG16_DEST_HALVES - 1, 5, true,
                                   false, true, 0, o, &l) &&
            l == 4);
      CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B,
                                   AGX3_COPY_REG16_DEST_HALVES, 5, true,
                                   false, true, 0, o, &l) &&
            l == 10);
      CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B,
                                              AGX3_COPY_REG16_DEST_HALVES - 1, 5,
                                              true, o, &l) &&
            l == 4);
      CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B,
                                              AGX3_COPY_REG16_DEST_HALVES, 5,
                                              true, o, &l) &&
            l == 10);
      CHECK(!agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 256, 5,
                                               true, o, &l));
      CHECK(!agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 0, 512,
                                               true, o, &l));
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX2, 0, 5, true, false, true, 0, o, &l));

      /* A slot-1 wait is f30, reproducing an Apple corpus copy exactly. */
      static const uint8_t waited[4] = {0x93, 0x05, 0x21, 0x20};
      CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, 18, 5, true, false, false, 1u << 0, o,
                                   &l));
      CHECK(l == 4 && memcmp(o, waited, 4) == 0);
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, 18, 5, true, false, false, 1u << 6, o,
                                    &l));
   }

   /* Independent AGX3c corpus witnesses: by813, by835 and by836. */
   {
      const struct {
         unsigned dest, src, wait;
         bool discard;
         uint8_t bytes[4];
      } native[] = {
         {16, 1, 1, false, {0x83, 0x01, 0x21, 0x20}},
         {0, 1, 0, true, {0x03, 0x01, 0x29, 0x00}},
         {1, 2, 0, true, {0x03, 0x02, 0x29, 0x01}},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(native); ++i) {
         uint8_t out[AGX3_COPY_MAX_LENGTH], length = 0;
         CHECK(agx3_copy_encode_reg16(
            AGX_ISA_ENCODING_AGX3C, native[i].dest, native[i].src, true,
            false, native[i].discard, native[i].wait, out, &length));
         CHECK(length == 4 && !memcmp(out, native[i].bytes, 4));
      }
      uint8_t out[AGX3_COPY_MAX_LENGTH], length = 0;
      memset(out, 0xcd, sizeof(out));
      /* G17G's extended form reaches all 256 halves and eight wait slots. */
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3C, 256, 1,
                                     true, false, false, 0, out, &length));
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3C, 0, 256,
                                     true, false, false, 0, out, &length));
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3C, 0, 1,
                                     true, true, true, 0, out, &length));
      CHECK(!agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3C, 0, 1,
                                     true, false, false, 1u << 8, out, &length));
      CHECK(length == 0);
      for (unsigned i = 0; i < sizeof(out); ++i)
         CHECK(out[i] == 0xcd);
   }

   /* Fresh Apple copy-live.nat and half-live.nat: ordinary live sources and
    * true dead sources, including odd halves, retain their distinct hints. */
   {
      const struct { unsigned dest, src; bool discard; uint8_t bytes[4]; } v[] = {
         {2, 3, false, {0x13,0x03,0x01,0x00}},
         {0, 5, false, {0x03,0x05,0x01,0x00}},
         {6, 8, true, {0x33,0x08,0x09,0x00}},
         {0, 9, false, {0x03,0x09,0x01,0x00}},
      };
      for (unsigned i=0;i<sizeof(v)/sizeof(v[0]);i++) {
         uint8_t o[AGX3_COPY_MAX_LENGTH], l=0;
         CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, v[i].dest,
               v[i].src, false, false, v[i].discard, 0, o, &l));
         CHECK(l==4 && !memcmp(o,v[i].bytes,4));
      }
   }

   /* The 16-bit uniform-to-register move, byte-exact against the two agx3b
    * copy.ep0 instructions in the Apple corpus that carry f9=2, f10=1,
    * f23=3, f24=1 -- the form the 32-bit encoder below deliberately refuses.
    * Without this, agx_lower_uniform_sources()'s 16-bit move stayed a bitop
    * with a uniform source and the packer refused the whole shader, which is
    * what u_blitter's texel-fetch program hit on G17P.
    */
   {
      static const struct {
         uint16_t dest, uniform;
         uint8_t bytes[4];
      } uni16[] = {
         {7, 114, {0x33, 0x72, 0x21, 0x09}},
         {3, 114, {0x13, 0x72, 0x21, 0x09}},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(uni16); ++i) {
         uint8_t o[AGX3_COPY_MAX_LENGTH];
         uint8_t l = 0;
         CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B,
                                                 uni16[i].dest,
                                                 uni16[i].uniform, true, o,
                                                 &l));
         CHECK(l == 4);
         CHECK(memcmp(o, uni16[i].bytes, 4) == 0);
      }

      /* An odd destination half needs no separate encoding point, and the
       * cache hint is an independent bit, exactly as in the register form. */
      uint8_t o[AGX3_COPY_MAX_LENGTH];
      uint8_t l = 0;
      CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 5, 19,
                                              false, o, &l));
      CHECK(l == 4);
      uint8_t cached[AGX3_COPY_MAX_LENGTH];
      uint8_t cached_len = 0;
      CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 5, 19,
                                              true, cached, &cached_len));
      CHECK(cached_len == 4 && memcmp(o, cached, 4) != 0);

      /* High destinations escalate to ten-byte ep1; fail closed at 256+. */
      CHECK(agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 128, 5,
                                              true, o, &l) && l == 10);
      CHECK(!agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 256, 5,
                                               true, o, &l));
      CHECK(!agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX3B, 0, 512,
                                               true, o, &l));
      CHECK(!agx3_copy_encode_uniform_to_reg16(AGX_ISA_ENCODING_AGX2, 7, 114,
                                               true, o, &l));
   }

   /* Fresh G17P metal-nt containers for half mul, compare/select, and FMA/min
    * fragment pipelines all terminate their constant-program prefix with the
    * same 32-bit copy into an aligned uniform pair. None emits a 16-bit
    * uniform-destination copy; retain Apple's observed width contract. */
   {
      static const uint8_t apple[4] = {0x2b, 0x00, 0x09, 0x04};
      uint8_t o[AGX3_COPY_MAX_LENGTH];
      uint8_t l = 0;
      CHECK(agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX3B, 4, 0, true, 0, o, &l));
      CHECK(l == 4 && memcmp(o, apple, 4) == 0);
      CHECK(!agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX3B, 4, 0, true, 1, o, &l));

      /* First pair beyond ep0's seven-bit destination uses Apple's extended
       * constant-program COPY and preserves the upper destination bits. */
      static const uint8_t extended[10] = {
         0x0b, 0x03, 0x0f, 0x00, 0x42, 0x10, 0x00, 0x00, 0x60, 0x00,
      };
      CHECK(agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX3B, 128, 2, true, 0, o, &l));
      CHECK(l == 10 && memcmp(o, extended, 10) == 0);

      CHECK(!agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX3B, 511, 0, true, 0, o, &l));
      CHECK(!agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX3B, 4, 256, true, 0, o, &l));
      CHECK(!agx3_copy_encode_reg_to_uniform(
         AGX_ISA_ENCODING_AGX2, 4, 0, true, 0, o, &l));

      /* Apple Metal, applegpu_g17g: the fragment preamble's copy of the
       * freshly loaded r0 pair into uniform pair 4, waiting for slot 1
       * (gpu/m5-fragment-depth-reference.metal, five identical witnesses).
       * The AGX3c form is ep1 with f42 and carries its own wait. */
      static const uint8_t g17g[8] = {0x23, 0x04, 0x07, 0x02,
                                      0x56, 0xa0, 0xa4, 0x0a};
      CHECK(agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX3C, 4, 0, true, 1u << 0, o, &l));
      CHECK(l == 8 && memcmp(o, g17g, 8) == 0);
      static const uint8_t g17g_nowait[8] = {0x23, 0x00, 0x07, 0x02,
                                             0x56, 0xa0, 0xa4, 0x0a};
      CHECK(agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX3C, 4, 0, true, 0, o, &l));
      CHECK(l == 8 && memcmp(o, g17g_nowait, 8) == 0);
      /* Above half 127 the same form deposits f3's upper bits (the
       * geometry preamble publishes its pointer table up to half 148). */
      static const uint8_t g17g_high[8] = {0xa3, 0x00, 0x0f, 0x02,
                                           0x56, 0xa0, 0xa4, 0x0a};
      CHECK(agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX3C, 148, 0, true, 0, o, &l));
      CHECK(l == 8 && memcmp(o, g17g_high, 8) == 0);
      CHECK(!agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX3C, 511, 0, true, 0, o, &l));
      CHECK(!agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX3C, 4, 0, true, 1u << 8, o, &l));
      CHECK(!agx3_copy_encode_reg_to_uniform_g18g(
         AGX_ISA_ENCODING_AGX2, 4, 0, true, 0, o, &l));

      /* Both direct packers must remain byte-identical to the authoritative
       * table composer over the complete aligned CProg/GPR domain. */
      bool mismatch_reported = false;
      for (uint16_t dest = 0; dest < 512; dest += 2) {
         for (uint16_t src = 0; src < 256; src += 2) {
            for (unsigned kill = 0; kill < 2; ++kill) {
               uint8_t fast[AGX3_COPY_MAX_LENGTH] = {0};
               uint8_t reference[AGX3_COPY_MAX_LENGTH] = {0};
               uint8_t fast_len = 0, reference_len = 0;
               const bool match =
                  agx3_copy_encode_reg_to_uniform(
                     AGX_ISA_ENCODING_AGX3B, dest, src, kill, 0, fast,
                     &fast_len) &&
                  reference_reg_to_uniform(dest, src, kill, reference,
                                            &reference_len) &&
                  fast_len == reference_len &&
                  memcmp(fast, reference, fast_len) == 0;
               ++checks;
               if (!match) {
                  ++failures;
                  if (!mismatch_reported) {
                     fprintf(stderr,
                             "FAIL reg-to-uniform exhaustive u%u <- r%u "
                             "kill=%u: fast_len=%u reference_len=%u\n  fast:",
                             dest, src, kill, fast_len, reference_len);
                     for (unsigned b = 0; b < fast_len; ++b)
                        fprintf(stderr, " %02x", fast[b]);
                     fprintf(stderr, "\n  reference:");
                     for (unsigned b = 0; b < reference_len; ++b)
                        fprintf(stderr, " %02x", reference[b]);
                     fprintf(stderr, "\n");
                     mismatch_reported = true;
                  }
               }
            }
         }
      }
   }

   /* Fail closed outside the witnessed domain. */
   uint8_t out[AGX3_COPY_MAX_LENGTH];
   uint8_t len = 0;

   /* A 16-bit half of either file is a different form (Apple sets f11), which
    * agx3_copy_encode_uniform_to_reg16() above encodes. */
   CHECK(!agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX3B, 7, 114,
                                            out, &len));
   CHECK(!agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX3B, 8, 115,
                                            out, &len));

   /* Past the end of either file. */
   CHECK(!agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX3B, 256, 4,
                                            out, &len));
   CHECK(!agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX3B, 4, 512,
                                            out, &len));

   /*
    * A destination at or above half 128 does not fit the compact four-byte
    * point's seven-bit f2 and moves to the ten-byte ep1, the way Apple's own
    * compiler moves it. metal-nt -arch applegpu_g17p, on a 100-value
    * loop-carried register rotation and on a uniform-chain readback at the
    * same pressure, puts destinations 18..126 in ep0 and 128..190 in ep1 and
    * never widens for a high SOURCE -- its ep0 copies carry sources up to
    * 148. Two of those instructions verbatim:
    *
    *   copy r67, r10.kill  3b 15 0f 00 02 10 00 00 00 00   f2=134 f16=20
    *   copy r95, r59.kill  fb 77 4f 00 02 10 00 00 00 00   f2=190 f16=118
    *
    * The destination deposit below is byte-identical to those: half 134 is
    * byte 0 = 0x3b with byte 5 bit 4 set, half 190 is byte 0 = 0xfb with the
    * same byte 5 bit, and only the source-kind and source-index bytes differ.
    *
    * Ray-query shaders are what reach it. agx_lower_uniform_sources()
    * materializes a move for every generic-ALU uniform source, and under
    * their register pressure register allocation placed those destinations
    * at halves 134-154, so every ray-query shader was refused.
    */
   static const struct copy_vec wide[] = {
      {AGX_ISA_ENCODING_AGX3B, 128, 8,
       {0x0b, 0x09, 0x07, 0x00, 0x82, 0x10, 0x00, 0x00, 0x00, 0x00}, 10},
      {AGX_ISA_ENCODING_AGX3B, 134, 14,
       {0x3b, 0x0f, 0x07, 0x00, 0x82, 0x10, 0x00, 0x00, 0x00, 0x00}, 10},
      {AGX_ISA_ENCODING_AGX3B, 136, 18,
       {0x4b, 0x13, 0x07, 0x00, 0x82, 0x10, 0x00, 0x00, 0x00, 0x00}, 10},
      {AGX_ISA_ENCODING_AGX3B, 154, 12,
       {0xdb, 0x0d, 0x07, 0x00, 0x82, 0x10, 0x00, 0x00, 0x00, 0x00}, 10},
      {AGX_ISA_ENCODING_AGX3B, 190, 12,
       {0xfb, 0x0d, 0x47, 0x00, 0x82, 0x10, 0x00, 0x00, 0x00, 0x00}, 10},
      {AGX_ISA_ENCODING_AGX3B, 254, 510,
       {0xfb, 0x7f, 0xcf, 0x00, 0x82, 0x11, 0x00, 0x00, 0x00, 0x00}, 10},
   };
   for (unsigned i = 0; i < sizeof(wide) / sizeof(wide[0]); ++i) {
      const struct copy_vec *v = &wide[i];
      uint8_t w[AGX3_COPY_MAX_LENGTH];
      uint8_t wl = 0;
      memset(w, 0xcd, sizeof(w));
      CHECK(agx3_copy_encode_uniform_to_reg32(v->enc, v->dest_half,
                                              v->uniform_half, w, &wl));
      CHECK(wl == v->length);
      if (wl != v->length)
         continue;
      if (memcmp(w, v->bytes, wl) != 0) {
         ++failures;
         fprintf(stderr, "FAIL wide vector %u (r%u <- u%u): got", i,
                 v->dest_half, v->uniform_half);
         for (unsigned b = 0; b < wl; ++b)
            fprintf(stderr, " %02x", w[b]);
         fprintf(stderr, ", want");
         for (unsigned b = 0; b < v->length; ++b)
            fprintf(stderr, " %02x", v->bytes[b]);
         fprintf(stderr, "\n");
      }
      ++checks;
   }

   /* The split is exactly the seven-bit boundary, from both sides: the last
    * half the compact point can name stays four bytes, the first one it
    * cannot becomes ten. A regression either way shows up here rather than as
    * a whole refused shader. */
   CHECK(agx3_copy_encode_uniform_to_reg32(
            AGX_ISA_ENCODING_AGX3B, AGX3_COPY_REG16_DEST_HALVES - 2, 12, out,
            &len) &&
         len == 4);
   CHECK(agx3_copy_encode_uniform_to_reg32(
            AGX_ISA_ENCODING_AGX3B, AGX3_COPY_REG16_DEST_HALVES, 12, out,
            &len) &&
         len == 10);

   /* A high uniform SOURCE is encodable at the compact point, as Apple's own
    * ep0 copies with sources past 128 show; it must not drag the instruction
    * to the wide form. */
   CHECK(agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX3B, 4, 500,
                                           out, &len) &&
         len == 4);

   /* AGX2 has no `copy`; its move is a bitop that reads the uniform file. */
   CHECK(!agx3_copy_encode_uniform_to_reg32(AGX_ISA_ENCODING_AGX2, 4, 4, out,
                                            &len));

   /* Verbatim metal-nt -arch applegpu_g17p reg32 copy.ep1 witnesses. */
   {
      static const struct {
         uint16_t dest, src;
         uint8_t bytes[10];
      } g17p_ep1[] = {
         {134, 20, {0x3b, 0x15, 0x0f, 0x00, 0x02, 0x10, 0x00, 0x00, 0x00, 0x00}},
         {190, 118, {0xfb, 0x77, 0x4f, 0x00, 0x02, 0x10, 0x00, 0x00, 0x00, 0x00}},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(g17p_ep1); ++i) {
         uint8_t buf[AGX3_COPY_MAX_LENGTH];
         uint8_t blen = 0;
         CHECK(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, g17p_ep1[i].dest,
                                      g17p_ep1[i].src, false, false, true, 0,
                                      buf, &blen));
         CHECK(blen == 10 && memcmp(buf, g17p_ep1[i].bytes, 10) == 0);
      }
   }

   /* Exhaustive AGX3B encode + agx3_decode round-trip across low (< 128) and
    * high (128..255) halves, low & high uniform banks (u0..u511), all valid
    * cache/discard hints, and all 64 6-bit wait masks (0x00..0x3f). */
   {
      static const uint16_t src32_samples[] = {0, 2, 126, 128, 190, 254};
      static const uint16_t src16_samples[] = {0, 1, 127, 128, 191, 255};
      static const uint16_t uni32_samples[] = {0, 2, 126, 128, 254, 256, 510};
      static const uint16_t uni16_samples[] = {0, 1, 127, 128, 255, 256, 510, 511};
      uint64_t fields[AGX3_MAX_FIELDS];

      /* reg32: all even dest 0..254 x sample src x all 64 wait masks + hints */
      for (uint16_t dest = 0; dest < 256; dest += 2) {
         for (unsigned si = 0; si < ARRAY_SIZE(src32_samples); ++si) {
            const uint16_t src = src32_samples[si];
            for (uint16_t wait = 0; wait < 64; ++wait) {
               const unsigned h = (dest / 2 + si + wait) % 6;
               const bool dc = (h & 1) != 0;
               const bool sc = (h >> 1) == 1;
               const bool sd = (h >> 1) == 2;
               uint8_t buf[AGX3_COPY_MAX_LENGTH];
               uint8_t blen = 0;
               const uint8_t want_len =
                  (dest < AGX3_COPY_REG16_DEST_HALVES && agx3b_ep0_wait_ok(wait))
                     ? 4u : 10u;
               CHECK(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, dest, src,
                                            dc, sc, sd, wait, buf, &blen));
               CHECK(blen == want_len);
               int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                          fields);
               CHECK(form >= 0 &&
                     agx3b_table.forms[form].ep == (want_len == 4u ? 0 : 1));
               if (form >= 0) {
                  CHECK(fields[9] == 2 && fields[10] == 2 &&
                        fields[23] == 2 && fields[24] == 2 &&
                        fields[2] == dest && fields[16] == src &&
                        fields[11] == (uint64_t)dc &&
                        fields[25] == (uint64_t)sc &&
                        fields[27] == (uint64_t)sd);
                  for (unsigned b = 0; b < 6; ++b)
                     CHECK(fields[30 + b] == ((wait >> b) & 1u));
               }
            }
         }
      }
      /* reg32: every even src 0..254 with low & high dest */
      static const uint16_t dest32_check[] = {6, 126, 128, 254};
      for (unsigned di = 0; di < ARRAY_SIZE(dest32_check); ++di) {
         const uint16_t dest = dest32_check[di];
         for (uint16_t src = 0; src < 256; src += 2) {
            uint8_t buf[AGX3_COPY_MAX_LENGTH];
            uint8_t blen = 0;
            const uint8_t want_len = dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
            CHECK(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, dest, src,
                                         true, false, true, 0, buf, &blen));
            CHECK(blen == want_len);
            int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                       fields);
            CHECK(form >= 0 && fields[2] == dest && fields[16] == src);
         }
      }

      /* reg16: all dest 0..255 x sample src x all 64 wait masks + hints */
      for (uint16_t dest = 0; dest < 256; ++dest) {
         for (unsigned si = 0; si < ARRAY_SIZE(src16_samples); ++si) {
            const uint16_t src = src16_samples[si];
            for (uint16_t wait = 0; wait < 64; ++wait) {
               const unsigned h = (dest + si + wait) % 6;
               const bool dc = (h & 1) != 0;
               const bool sc = (h >> 1) == 1;
               const bool sd = (h >> 1) == 2;
               uint8_t buf[AGX3_COPY_MAX_LENGTH];
               uint8_t blen = 0;
               const uint8_t want_len =
                  (dest < AGX3_COPY_REG16_DEST_HALVES && agx3b_ep0_wait_ok(wait))
                     ? 4u : 10u;
               CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, dest, src,
                                            dc, sc, sd, wait, buf, &blen));
               CHECK(blen == want_len);
               int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                          fields);
               CHECK(form >= 0 &&
                     agx3b_table.forms[form].ep == (want_len == 4u ? 0 : 1));
               if (form >= 0) {
                  CHECK(fields[9] == 2 && fields[10] == 1 &&
                        fields[23] == 2 && fields[24] == 1 &&
                        fields[2] == dest && fields[16] == src &&
                        fields[11] == (uint64_t)dc &&
                        fields[25] == (uint64_t)sc &&
                        fields[27] == (uint64_t)sd);
                  for (unsigned b = 0; b < 6; ++b)
                     CHECK(fields[30 + b] == ((wait >> b) & 1u));
               }
            }
         }
      }
      /* reg16: every src 0..255 with low & high dest */
      static const uint16_t dest16_check[] = {0, 127, 128, 255};
      for (unsigned di = 0; di < ARRAY_SIZE(dest16_check); ++di) {
         const uint16_t dest = dest16_check[di];
         for (uint16_t src = 0; src < 256; ++src) {
            uint8_t buf[AGX3_COPY_MAX_LENGTH];
            uint8_t blen = 0;
            const uint8_t want_len = dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
            CHECK(agx3_copy_encode_reg16(AGX_ISA_ENCODING_AGX3B, dest, src,
                                         false, true, false, 0, buf, &blen));
            CHECK(blen == want_len);
            int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                       fields);
            CHECK(form >= 0 && fields[2] == dest && fields[16] == src);
         }
      }

      /* uniform_to_reg16: all dest 0..255 x sample uniforms, plus all u0..u511 */
      for (uint16_t dest = 0; dest < 256; ++dest) {
         for (unsigned ui = 0; ui < ARRAY_SIZE(uni16_samples); ++ui) {
            const uint16_t u = uni16_samples[ui];
            for (unsigned dc = 0; dc < 2; ++dc) {
               uint8_t buf[AGX3_COPY_MAX_LENGTH];
               uint8_t blen = 0;
               const uint8_t want_len =
                  dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
               CHECK(agx3_copy_encode_uniform_to_reg16(
                  AGX_ISA_ENCODING_AGX3B, dest, u, dc != 0, buf, &blen));
               CHECK(blen == want_len);
               int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                          fields);
               CHECK(form >= 0 &&
                     agx3b_table.forms[form].ep == (want_len == 4u ? 0 : 1));
               if (form >= 0) {
                  CHECK(fields[9] == 2 && fields[10] == 1 &&
                        fields[23] == 3 && fields[24] == 1 &&
                        fields[2] == dest && fields[17] == u &&
                        fields[11] == dc);
               }
            }
         }
      }
      for (unsigned di = 0; di < ARRAY_SIZE(dest16_check); ++di) {
         const uint16_t dest = dest16_check[di];
         for (uint16_t u = 0; u < 512; ++u) {
            uint8_t buf[AGX3_COPY_MAX_LENGTH];
            uint8_t blen = 0;
            const uint8_t want_len = dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
            CHECK(agx3_copy_encode_uniform_to_reg16(
               AGX_ISA_ENCODING_AGX3B, dest, u, (u & 1) != 0, buf, &blen));
            CHECK(blen == want_len);
            int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                       fields);
            CHECK(form >= 0 && fields[2] == dest && fields[17] == u);
         }
      }

      /* uniform_to_reg32: all even dest 0..254 x sample uniforms, plus all even u0..u510 */
      for (uint16_t dest = 0; dest < 256; dest += 2) {
         for (unsigned ui = 0; ui < ARRAY_SIZE(uni32_samples); ++ui) {
            const uint16_t u = uni32_samples[ui];
            uint8_t buf[AGX3_COPY_MAX_LENGTH];
            uint8_t blen = 0;
            const uint8_t want_len = dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
            CHECK(agx3_copy_encode_uniform_to_reg32(
               AGX_ISA_ENCODING_AGX3B, dest, u, buf, &blen));
            CHECK(blen == want_len);
            int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                       fields);
            CHECK(form >= 0 &&
                  agx3b_table.forms[form].ep == (want_len == 4u ? 0 : 1));
            if (form >= 0) {
               CHECK(fields[9] == 2 && fields[10] == 2 &&
                     fields[23] == 3 && fields[24] == 2 &&
                     fields[2] == dest && fields[17] == u);
            }
         }
      }
      for (unsigned di = 0; di < ARRAY_SIZE(dest32_check); ++di) {
         const uint16_t dest = dest32_check[di];
         for (uint16_t u = 0; u < 512; u += 2) {
            uint8_t buf[AGX3_COPY_MAX_LENGTH];
            uint8_t blen = 0;
            const uint8_t want_len = dest < AGX3_COPY_REG16_DEST_HALVES ? 4u : 10u;
            CHECK(agx3_copy_encode_uniform_to_reg32(
               AGX_ISA_ENCODING_AGX3B, dest, u, buf, &blen));
            CHECK(blen == want_len);
            int32_t form = agx3_decode(&agx3b_table, buf, blen, AGX3_MN_copy,
                                       fields);
            CHECK(form >= 0 && fields[2] == dest && fields[17] == u);
         }
      }
   }

   /* Waiting uniform-to-register copies carry scoreboard wait masks directly
    * on ep0 (single-slot low dest) and ep1 (multi-slot or high dest) across
    * both AGX3B (6 slots) and AGX3C (8 slots). */
   {
      const enum agx_isa_encoding encs[] = {
         AGX_ISA_ENCODING_AGX3B,
         AGX_ISA_ENCODING_AGX3C,
      };
      const uint16_t d16s[] = {0, 127, 128, 255};
      const uint16_t u16s[] = {0, 255, 256, 511};
      const uint16_t d32s[] = {0, 126, 128, 254};
      const uint16_t u32s[] = {0, 254, 256, 510};
      for (unsigned ei = 0; ei < ARRAY_SIZE(encs); ++ei) {
         const enum agx_isa_encoding enc = encs[ei];
         const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
         const unsigned slots = m5 ? 8u : 6u;
         const agx3_table *tbl = m5 ? &agx3c_table : &agx3b_table;
         const uint16_t masks[] = {
            0u, 1u, 1u << 5, (uint16_t)(m5 ? (1u << 6) : 0x3fu),
            (uint16_t)(m5 ? (1u << 7) : 0x25u),
            (uint16_t)((1u << slots) - 1u),
         };
         uint8_t buf[AGX3_COPY_MAX_LENGTH];
         uint8_t blen = 0;
         uint64_t fields[AGX3_MAX_FIELDS];

         for (unsigned di = 0; di < ARRAY_SIZE(d16s); ++di) {
            for (unsigned ui = 0; ui < ARRAY_SIZE(u16s); ++ui) {
               for (unsigned mi = 0; mi < ARRAY_SIZE(masks); ++mi) {
                  const bool cache = ((di + ui + mi) & 1u) != 0;
                  CHECK(agx3_copy_encode_uniform_to_reg16_wait(
                     enc, d16s[di], u16s[ui], cache, masks[mi], buf, &blen));
                  int32_t form = agx3_decode(tbl, buf, blen, AGX3_MN_copy,
                                             fields);
                  CHECK(form >= 0 && fields[9] == 2 && fields[10] == 1 &&
                        fields[23] == 3 && fields[24] == 1 &&
                        fields[2] == d16s[di] && fields[17] == u16s[ui] &&
                        fields[11] == (cache ? 1u : 0u));
                  for (unsigned s = 0; s < slots; ++s)
                     CHECK(fields[30 + s] == ((masks[mi] >> s) & 1u));
               }
            }
         }
         for (unsigned di = 0; di < ARRAY_SIZE(d32s); ++di) {
            for (unsigned ui = 0; ui < ARRAY_SIZE(u32s); ++ui) {
               for (unsigned mi = 0; mi < ARRAY_SIZE(masks); ++mi) {
                  const bool cache = ((di + ui + mi) & 1u) != 0;
                  CHECK(agx3_copy_encode_uniform_to_reg32_wait(
                     enc, d32s[di], u32s[ui], cache, masks[mi], buf, &blen));
                  int32_t form = agx3_decode(tbl, buf, blen, AGX3_MN_copy,
                                             fields);
                  CHECK(form >= 0 && fields[9] == 2 && fields[10] == 2 &&
                        fields[23] == 3 && fields[24] == 2 &&
                        fields[2] == d32s[di] && fields[17] == u32s[ui] &&
                        fields[11] == (cache ? 1u : 0u));
                  for (unsigned s = 0; s < slots; ++s)
                     CHECK(fields[30 + s] == ((masks[mi] >> s) & 1u));
               }
            }
         }

         /* Reject out-of-range wait mask. */
         CHECK(!agx3_copy_encode_uniform_to_reg16_wait(
            enc, 0, 0, false, (uint16_t)(1u << slots), buf, &blen));
         CHECK(!agx3_copy_encode_uniform_to_reg32_wait(
            enc, 0, 0, false, (uint16_t)(1u << slots), buf, &blen));
      }
   }

   printf("%u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
