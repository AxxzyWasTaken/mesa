/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AGX import decoders against synthetic records: valid records decode to
 * the expected recipes, and truncated or mutated records are refused
 * without reading outside their bytes (run under AddressSanitizer in CI).
 */
#include <stdlib.h>

#include "util/format/u_formats.h"
#include "hk_agx_import_records.h"

/* The whole decode chain the driver runs before touching a device. */
static bool
decode(const uint8_t *p, size_t n, struct hk_agx_import_recipe *r,
       struct hk_agx_import_link *l)
{
   struct hk_agx_import_record rec;
   struct hk_agx_import_blob blob;
   return hk_agx_import_parse_record(p, n, &rec) &&
          hk_agx_import_parse_blob(&rec.sections[HK_AGX_IMPORT_BLOB], &blob) &&
          hk_agx_import_decode_recipe(&blob.recipe, r) &&
          hk_agx_import_decode_link(&blob.link, l);
}

/* Decode from an exact-size heap copy, so ASan sees any read past it. */
static bool
decode_copy(const uint8_t *p, size_t n)
{
   uint8_t *copy = malloc(n ? n : 1);
   memcpy(copy, p, n);
   struct hk_agx_import_recipe r;
   struct hk_agx_import_link l;
   const bool ok = decode(copy, n, &r, &l);
   free(copy);
   return ok;
}

/* Every truncation is refused (sizes are exact), and single-byte and random
 * multi-byte mutations never read out of bounds. */
static int
sweep(const struct buf *good, unsigned *accepted)
{
   for (size_t n = 0; n < good->n; n++)
      CHECK(!decode_copy(good->b, n));

   static const uint8_t values[] = {0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff};
   struct buf m = *good;
   for (size_t i = 0; i < good->n; i++) {
      for (unsigned v = 0; v < sizeof(values); v++) {
         m.b[i] = values[v];
         *accepted += decode_copy(m.b, m.n);
         m.b[i] ^= 0x55;
         *accepted += decode_copy(m.b, m.n);
         m.b[i] = good->b[i];
      }
   }
   uint32_t seed = 0x1234567;
   for (unsigned iter = 0; iter < 20000; iter++) {
      m = *good;
      for (unsigned k = 0; k < 1 + iter % 8; k++) {
         seed = seed * 1103515245 + 12345;
         m.b[(seed >> 8) % m.n] = seed >> 24;
      }
      seed = seed * 1103515245 + 12345;
      *accepted += decode_copy(m.b, (seed >> 8) % 4 ? m.n : (seed >> 12) % m.n);
   }
   return 0;
}

int
main(void)
{
   struct hk_agx_import_recipe r;
   struct hk_agx_import_link l;

   const struct buf render = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x10);
   CHECK(decode(render.b, render.n, &r, &l));
   CHECK(r.rt_count == 1 && r.formats[0] == PIPE_FORMAT_R8G8B8A8_UNORM &&
         r.masks[0] == 0xf && r.tile_sizes[0] == 4 && r.written == 1);
   CHECK(r.fragment && r.tiles && r.keeps == 9 && r.stages[1].array == 1);
   CHECK(r.samples == 1 && r.flags == HK_AGX_IMPORT_SAMPLES && !r.vertex.robustness);
   CHECK(r.stages[0].ptr_count == 1 &&
         r.stages[0].pointers[0] == HK_AGX_IMPORT_SRC_BUFFER);
   CHECK(r.stages[1].first == 0 && r.stages[1].pointers[0] == HK_AGX_IMPORT_SRC_TEXTURES);
   CHECK(r.stages[1].load_count == 1 && r.stages[1].loads[0].count == 4 &&
         r.stages[1].loads[0].data[3] == 0x3f);
   CHECK(l.nr_bindings == 2 && l.user == 4 && l.words == 8);
   CHECK(hk_agx_import_pushed_offset(&r, 0) == 8);

   const struct buf inputs = record(SEED_INPUTS, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(decode(inputs.b, inputs.n, &r, &l));
   CHECK(r.buffers == 1 && r.pushed == 1);
   CHECK(r.vertex.robustness == 3 && r.vertex.count == 1 && r.vertex.bindings[0] == 0 &&
         r.vertex.strides[0] == HK_AGX_IMPORT_BOUND_STRIDE);
   CHECK(r.stages[0].pre_size == 16 && r.stages[0].live[1] == 1);
   CHECK(r.stages[0].pointers[1] == HK_AGX_IMPORT_SRC_PUSHED &&
         r.stages[0].loads[1].source == HK_AGX_IMPORT_SRC_VERTEX_COUNT);
   CHECK(r.flags == HK_AGX_IMPORT_WRITES_DEPTH && r.keeps == 8 && !r.written);
   CHECK(hk_agx_import_pushed_offset(&r, 0) == 0);

   /* Stale versions, stages other than vertex and fragment, and robust fetch
    * from a binding with no layout or count are refused. */
   const struct buf stale = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION + 1, 0x10);
   const struct buf compute = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x20);
   const struct buf unbounded = record(SEED_UNBOUNDED, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(!decode_copy(stale.b, stale.n) && !decode_copy(compute.b, compute.n));
   CHECK(!decode_copy(unbounded.b, unbounded.n));
   /* Its recipe decodes once it claims no robust fetch: the VERTEX record
    * ends it with {level, no layouts}. */
   struct buf plain = {0};
   recipe_render(&plain, true);
   plain.b[plain.n - 2] = 0;
   CHECK(hk_agx_import_decode_recipe(&(struct hk_agx_import_bytes){plain.b, plain.n}, &r));

   unsigned accepted = 0;
   if (sweep(&render, &accepted) || sweep(&inputs, &accepted))
      return 1;
   printf("agx import: %zu- and %zu-byte records, %u mutations decoded\n",
          render.n, inputs.n, accepted);
   return 0;
}
