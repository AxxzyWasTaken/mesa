/* SPDX-License-Identifier: MIT */
#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include "agx3_compose/agx3_decode.h"
#include "agx3_copy_core.h"
extern "C" {
#include "agx3_transcode.h"
}
#include "agx3_select_core.h"
#include "agx_test.h"

TEST(AGX3RegisterCopy, MetalGameVectors)
{
   struct vector {
      unsigned dest, src;
      bool dest_cache, src_cache, discard;
      unsigned wait;
      std::array<uint8_t, 4> bytes;
   };
   const vector vectors[] = {
      {6, 20, false, false, true, 0, {0x3b, 0x14, 0x09, 0x00}},
      {20, 0, true, false, false, 0, {0xab, 0x00, 0x21, 0x00}},
      {22, 26, false, false, true, 0, {0xbb, 0x1a, 0x09, 0x00}},
      {20, 12, true, true, false, 0, {0xab, 0x8c, 0x21, 0x00}},
      {20, 12, false, false, false, 0, {0xab, 0x0c, 0x01, 0x00}},
      {22, 68, true, false, true, 8, {0xbb, 0x44, 0x29, 0x80}},
      {20, 12, true, false, true, 32, {0xab, 0x0c, 0x29, 0xc0}},
   };
   for (const auto &v : vectors) {
      uint8_t bytes[AGX3_COPY_MAX_LENGTH] = {};
      uint8_t len = 0;
      ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, v.dest, v.src,
                                         v.dest_cache, v.src_cache, v.discard,
                                         v.wait, bytes, &len));
      ASSERT_EQ(len, v.bytes.size());
      EXPECT_EQ(memcmp(bytes, v.bytes.data(), len), 0);
   }

   /* Verbatim AGX3C (M5) Apple corpus witnesses (f9=2, f10=2, f23=2, f24=2). */
   const vector agx3c_vectors[] = {
      {62, 10, false, false, false, 0x01, {0xfb, 0x0a, 0x41, 0x20}},
      {64, 76, false, false, false, 0x08, {0x0b, 0x4c, 0x81, 0x80}},
      {66, 12, false, false, false, 0x00, {0x1b, 0x0c, 0x81, 0x00}},
      {16, 80, false, true, false, 0x00, {0x8b, 0xd0, 0x01, 0x00}},
      {32, 10, false, false, false, 0x02, {0x0b, 0x0a, 0x41, 0x40}},
   };
   for (const auto &v : agx3c_vectors) {
      uint8_t bytes[AGX3_COPY_MAX_LENGTH] = {};
      uint8_t len = 0;
      ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3C, v.dest, v.src,
                                         v.dest_cache, v.src_cache, v.discard,
                                         v.wait, bytes, &len));
      ASSERT_EQ(len, v.bytes.size());
      EXPECT_EQ(memcmp(bytes, v.bytes.data(), len), 0);
   }

   /* Verbatim AGX3D (M6) Apple corpus witnesses via AGX3C->AGX3D transcode. */
   struct agx3d_vector {
      unsigned dest, src;
      bool dest_cache, src_cache, discard;
      unsigned wait;
      uint8_t len;
      std::array<uint8_t, 6> bytes;
   };
   const agx3d_vector agx3d_vectors[] = {
      {12, 0, true, true, false, 0x00, 4, {0x83, 0x8c, 0x80, 0x00, 0, 0}},
      {18, 0, true, false, false, 0x00, 4, {0x83, 0x92, 0x00, 0x00, 0, 0}},
      {0, 12, false, false, true, 0x00, 4, {0xc3, 0x00, 0x0c, 0x00, 0, 0}},
      {12, 14, false, false, true, 0x00, 4, {0xc3, 0x0c, 0x0e, 0x00, 0, 0}},
      {2, 0, true, false, false, 0x01, 6, {0xa3, 0x82, 0x00, 0x00, 0x01, 0x00}},
   };
   for (const auto &v : agx3d_vectors) {
      uint8_t bytes[AGX3_COPY_MAX_LENGTH] = {};
      uint8_t len = 0;
      ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3C, v.dest, v.src,
                                         v.dest_cache, v.src_cache, v.discard,
                                         v.wait, bytes, &len));
      util_dynarray bin;
      util_dynarray_init(&bin, NULL);
      memcpy(util_dynarray_grow_bytes(&bin, 1, len), bytes, len);
      const char *why = NULL;
      unsigned fail_off = 0;
      ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
         << (why ? why : "");
      ASSERT_EQ(bin.size, v.len);
      EXPECT_EQ(memcmp(bin.data, v.bytes.data(), v.len), 0);
      util_dynarray_fini(&bin);
   }
}

TEST(AGX3RegisterCopy, RejectWithoutWrites)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B,
                    AGX_ISA_ENCODING_AGX3C}) {
      const unsigned max_wait = enc == AGX_ISA_ENCODING_AGX3C ? 256u : 64u;
      for (unsigned dest : {0u, 1u, 126u, 128u, 254u, 256u}) {
         for (unsigned src : {0u, 1u, 126u, 128u, 254u, 256u}) {
            for (unsigned wait : {0u, 3u, 5u, 63u, 64u, 255u, 256u}) {
               for (bool conflict : {false, true}) {
                  if ((enc == AGX_ISA_ENCODING_AGX3B ||
                       enc == AGX_ISA_ENCODING_AGX3C) &&
                      dest < 256 && src < 256 && !((dest | src) & 1) &&
                      wait < max_wait && !conflict)
                     continue;
                  uint8_t bytes[AGX3_COPY_MAX_LENGTH];
                  memset(bytes, 0xa5, sizeof(bytes));
                  uint8_t len = 0x5a;
                  EXPECT_FALSE(agx3_copy_encode_reg32(enc, dest, src, false,
                                                      conflict, conflict, wait,
                                                      bytes, &len));
                  for (auto byte : bytes)
                     EXPECT_EQ(byte, 0xa5);
                  EXPECT_EQ(len, 0x5a);
               }
            }
         }
      }
   }
}

TEST(AGX3RegisterCopy, OperandFieldRoundtrip)
{
   for (unsigned dest = 0; dest < 128; dest += 2) {
      for (unsigned src = 0; src < 256; src += 2) {
         for (unsigned hints = 0; hints < 6; ++hints) {
            for (unsigned wait : {0u, 1u, 2u, 4u, 8u, 16u, 32u}) {
               const bool dest_cache = hints & 1;
               const bool src_cache = (hints >> 1) == 1;
               const bool discard = (hints >> 1) == 2;
               uint8_t bytes[AGX3_COPY_MAX_LENGTH];
               uint8_t len;
               ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, dest,
                                                  src, dest_cache, src_cache,
                                                  discard, wait, bytes, &len));
               ASSERT_EQ(len, 4);
               EXPECT_EQ(((bytes[0] >> 3) & 0x1e) | ((bytes[2] >> 1) & 0x60),
                         dest);
               EXPECT_EQ((bytes[1] & 0x7f) | ((bytes[3] & 0x10) << 3), src);
               EXPECT_EQ((bytes[2] >> 5) & 1, dest_cache);
               EXPECT_EQ(bytes[1] >> 7, src_cache);
               EXPECT_EQ((bytes[2] >> 3) & 1, discard);
               const unsigned selector = (bytes[3] >> 5) & 7;
               EXPECT_EQ(selector, wait ? __builtin_ctz(wait) + 1u : 0u);
            }
         }
      }
   }
}

TEST(AGX3RegisterCopy, ExtendedCopyRoundtrip)
{
   uint64_t fields[AGX3_MAX_FIELDS];
   for (unsigned dest : {0u, 126u, 128u, 190u, 254u}) {
      for (unsigned src : {0u, 126u, 128u, 190u, 254u}) {
         for (unsigned wait = 0; wait < 64; ++wait) {
            uint8_t bytes[AGX3_COPY_MAX_LENGTH];
            uint8_t len = 0;
            const bool ep0_wait =
               wait == 0 || (wait & (wait - 1)) == 0 || wait == 0x03u;
            const uint8_t want_len = (dest < 128 && ep0_wait) ? 4u : 10u;
            ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3B, dest,
                                               src, true, false, true, wait,
                                               bytes, &len));
            ASSERT_EQ(len, want_len);
            int32_t form =
               agx3_decode(&agx3b_table, bytes, len, AGX3_MN_copy, fields);
            ASSERT_GE(form, 0);
            EXPECT_EQ(agx3b_table.forms[form].ep, want_len == 4u ? 0 : 1);
            EXPECT_EQ(fields[2], dest);
            EXPECT_EQ(fields[16], src);
            EXPECT_EQ(fields[11], 1u);
            EXPECT_EQ(fields[25], 0u);
            EXPECT_EQ(fields[27], 1u);
            for (unsigned b = 0; b < 6; ++b)
               EXPECT_EQ(fields[30 + b], (wait >> b) & 1u);
         }
      }
   }
}

TEST(AGX3RegisterCopy, BinaryUsesCompactAndExtendedCopy)
{
   for (unsigned dest : {6u, 126u, 128u, 190u, 254u}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index src = agx_register(20, AGX_SIZE_32);
      src.discard = true;
      agx_bitop_to(b, agx_register(dest, AGX_SIZE_32), src, agx_immediate(0),
                   AGX3_SEL_TT_MOV);
      agx_stop(b);
      util_dynarray bytes;
      util_dynarray_init(&bytes, mem);
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bytes));
      const auto *data = static_cast<const uint8_t *>(bytes.data);
      uint8_t expected[AGX3_COPY_MAX_LENGTH];
      uint8_t len = 0;
      ASSERT_TRUE(agx3_copy_encode_reg32(key.dev.encoding, dest, 20, false,
                                         false, true, 0, expected, &len));
      EXPECT_EQ(len, dest < 128 ? 4u : 10u);
      ASSERT_GE(bytes.size, len);
      EXPECT_EQ(memcmp(data, expected, len), 0);
      ralloc_free(mem);
   }
}

TEST(AGX3RegisterCopy, AGX3CAndAGX3DRoundtrip)
{
   uint64_t fields[AGX3_MAX_FIELDS];
   for (unsigned dest : {0u, 126u, 128u, 190u, 254u}) {
      for (unsigned src : {0u, 126u, 128u, 190u, 254u}) {
         for (unsigned wait : {0u, 1u, 2u, 4u, 8u, 0x10u, 0x80u, 0x03u, 0xffu}) {
            for (unsigned hints = 0; hints < 6; ++hints) {
               const bool dest_cache = hints & 1;
               const bool src_cache = (hints >> 1) == 1;
               const bool discard = (hints >> 1) == 2;
               uint8_t bytes[AGX3_COPY_MAX_LENGTH];
               uint8_t len = 0;
               ASSERT_TRUE(agx3_copy_encode_reg32(AGX_ISA_ENCODING_AGX3C, dest,
                                                  src, dest_cache, src_cache,
                                                  discard, wait, bytes, &len));
               const bool ep0_wait =
                  wait == 0 || ((wait & (wait - 1)) == 0 && wait < 0x40u) ||
                  wait == 0x03u;
               EXPECT_EQ(len, (dest < 128 && ep0_wait) ? 4u : 8u)
                  << "dest=" << dest << " src=" << src << " wait=" << wait;
               int32_t form = agx3_decode(&agx3c_table, bytes, len,
                                          AGX3_MN_copy, fields);
               ASSERT_GE(form, 0);
               EXPECT_EQ(fields[2], dest);
               EXPECT_EQ(fields[16], src);
               EXPECT_EQ(fields[11], dest_cache ? 1u : 0u);
               EXPECT_EQ(fields[25], src_cache ? 1u : 0u);
               EXPECT_EQ(fields[27], discard ? 1u : 0u);
               for (unsigned b = 0; b < 8; ++b)
                  EXPECT_EQ(fields[30 + b], (wait >> b) & 1u);

               /* Verify AGX3C -> AGX3D transcode roundtrips every case. */
               util_dynarray bin;
               util_dynarray_init(&bin, NULL);
               memcpy(util_dynarray_grow_bytes(&bin, 1, len), bytes, len);
               const char *why = NULL;
               unsigned fail_off = 0;
               ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
                  << "dest=" << dest << " src=" << src << " wait=" << wait
                  << " why=" << (why ? why : "");
               int32_t dform = agx3_decode(&agx3d_table,
                                           (const uint8_t *)bin.data, bin.size,
                                           AGX3_MN_copy, fields);
               ASSERT_GE(dform, 0);
               EXPECT_EQ(fields[2], dest);
               EXPECT_EQ(fields[16], src);
               EXPECT_EQ(fields[11], dest_cache ? 1u : 0u);
               EXPECT_EQ(fields[25], src_cache ? 1u : 0u);
               EXPECT_EQ(fields[27], discard ? 1u : 0u);
               for (unsigned b = 0; b < 8; ++b)
                  EXPECT_EQ(fields[30 + b], (wait >> b) & 1u);
               util_dynarray_fini(&bin);
            }
         }
      }
   }
}
