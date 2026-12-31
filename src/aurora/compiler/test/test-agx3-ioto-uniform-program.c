/* Copyright 2026 Aurora Silicon */
/* SPDX-License-Identifier: MIT */

#include "agx3_ioto_uniform_program.h"
#include "agx3_copy_core.h"
#include "agx3_static_spill_core.h"

#include <stdio.h>
#include <string.h>

static unsigned checks;

#define CHECK(x)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                  \
         return false;                                                         \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

static const enum agx_chip gpu0_targets[] = {
   AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G15D,
   AGX_CHIP_G16G, AGX_CHIP_G16S, AGX_CHIP_G16C, AGX_CHIP_G17P,
};

static const enum agx_chip gpu1_targets[] = {
   AGX_CHIP_G17G,
   AGX_CHIP_G17S,
   AGX_CHIP_G17C,
   AGX_CHIP_G17D,
};

struct fixture {
   uint8_t body[1024];
   uint8_t output[1200];
   struct agx_ioto_inflight_load loads[64];
   struct agx_ioto_inflight_load sort[64];
   struct agx_ioto_load_cache_entry cache[64];
};

static bool
is_gpu1(enum agx_chip chip)
{
   return chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S ||
          chip == AGX_CHIP_G17C ||
          chip == AGX_CHIP_G17D;
}

static struct agx3_ioto_uniform_program_workspace
workspace(struct fixture *f)
{
   return (struct agx3_ioto_uniform_program_workspace){
      .body = f->body,
      .body_capacity = sizeof(f->body),
      .loads = f->loads,
      .load_capacity = ARRAY_SIZE(f->loads),
      .sort = f->sort,
      .sort_capacity = ARRAY_SIZE(f->sort),
      .cache = f->cache,
      .cache_capacity = ARRAY_SIZE(f->cache),
   };
}

static struct agx3_ioto_uniform_program_desc
program_desc(const struct agx3_ioto_uniform_range *ranges, size_t range_count)
{
   return (struct agx3_ioto_uniform_program_desc){
      .ranges = ranges,
      .range_count = range_count,
   };
}

static bool
test_exact_uniform_body(void)
{
   static const struct agx3_ioto_uniform_range range = {
      .start_halfs = 20,
      .size_halfs = 4,
      .address = 0x20,
   };
   static const uint8_t gpu0_body[] = {
      0x0c, 0x20, 0x1c, 0x00, 0x67, 0x00, 0x54, 0x04, 0x00, 0x00, 0x00, 0x00,
      0x59, 0x00, 0x00, 0x40, 0x22, 0x00, 0x06, 0x08, 0x06, 0x00, 0x06, 0x00,
      0x06, 0x00, 0xab, 0x04, 0x09, 0x04, 0xbb, 0x06, 0x09, 0x04,
   };
   static const uint8_t gpu1_body[] = {
      0x04, 0x20, 0x14, 0x00, 0x2f, 0x00, 0x03, 0x00, 0xa0, 0x0c,
      0x00, 0x20,
   };

   const enum agx_chip targets[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G15D,
      AGX_CHIP_G16G, AGX_CHIP_G16S, AGX_CHIP_G16C, AGX_CHIP_G17P,
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (size_t i = 0; i < ARRAY_SIZE(targets); ++i) {
      const enum agx_chip chip = targets[i];
      struct agx3_ioto_uniform_program_desc desc =
         program_desc(&range, 1);
      struct fixture f;
      memset(&f, 0xa5, sizeof(f));
      size_t written = SIZE_MAX, copy_offset = SIZE_MAX;
      CHECK(agx3_ioto_uniform_program_body_generate(
         chip, &desc, workspace(&f), &written, &copy_offset));

      const uint8_t *expected_body = is_gpu1(chip) ? gpu1_body : gpu0_body;
      const size_t expected_body_size =
         is_gpu1(chip) ? sizeof(gpu1_body) : sizeof(gpu0_body);
      CHECK(written == expected_body_size + (is_gpu1(chip) ? 8 : 0));
      CHECK(memcmp(f.body, expected_body, expected_body_size) == 0);
      CHECK(f.body[written] == 0xa5);
   }
   return true;
}

static bool
test_g17p_background_clear_body(void)
{
   static const struct agx3_ioto_uniform_range range = {
      .start_halfs = 4,
      .size_halfs = 8,
      .address = UINT64_C(0x1000008c000),
   };
   static const uint8_t expected[] = {
      0x0c, 0x80, 0x02, 0x00, 0x00, 0x00, 0x46, 0x00, 0x1c, 0x80, 0x02,
      0x00, 0x04, 0x00, 0x00, 0x00, 0x67, 0x00, 0x54, 0x04, 0x00, 0x00,
      0x00, 0x00, 0x57, 0x00, 0x00, 0x40, 0x22, 0x00, 0x06, 0x08, 0x06,
      0x00, 0x06, 0x00, 0x06, 0x00, 0x2b, 0x04, 0x09, 0x04, 0x3b, 0x06,
      0x09, 0x04, 0x4b, 0x08, 0x09, 0x04, 0x5b, 0x0a, 0x09, 0x04,
   };
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(&range, 1);
   struct fixture f;
   memset(&f, 0xa5, sizeof(f));
   size_t written = SIZE_MAX, copy_offset = SIZE_MAX;
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, workspace(&f), &written, &copy_offset));
   CHECK(written == sizeof(expected));
   CHECK(copy_offset == 38);
   CHECK(memcmp(f.body, expected, sizeof(expected)) == 0);
   CHECK(f.body[written] == 0xa5);

   written = 27;
   copy_offset = 29;
   struct agx3_ioto_uniform_program_workspace ws = workspace(&f);
   ws.load_capacity = 0;
   CHECK(!agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17P, &desc, ws,
                                                  &written, &copy_offset));
   CHECK(written == 27 && copy_offset == 29);
   return true;
}

static bool
test_bounds_and_cohorts(void)
{
   const struct agx3_ioto_uniform_range ranges[] = {
      {.start_halfs = 0, .size_halfs = 10, .address = 0x1000},
      {.start_halfs = 20, .size_halfs = 4, .address = 0x2000},
   };
   size_t bytes, chunks;
   for (size_t i = 0; i < ARRAY_SIZE(gpu0_targets); ++i) {
      CHECK(agx3_ioto_uniform_program_body_bound(
         gpu0_targets[i], ranges, ARRAY_SIZE(ranges), &bytes, &chunks));
      CHECK(chunks == 3 && bytes == 3 * 78);
   }
   for (size_t i = 0; i < ARRAY_SIZE(gpu1_targets); ++i) {
      CHECK(agx3_ioto_uniform_program_body_bound(
         gpu1_targets[i], ranges, ARRAY_SIZE(ranges), &bytes, &chunks));
      CHECK(chunks == 3 && bytes == 3 * 64);
   }

   CHECK(!agx3_ioto_uniform_program_body_bound(AGX_CHIP_G14G, ranges, 1, &bytes,
                                               &chunks));
   CHECK(!agx3_ioto_uniform_program_body_bound(AGX_CHIP_G15G, NULL, 1, &bytes,
                                               &chunks));
   CHECK(agx3_ioto_uniform_program_body_bound(AGX_CHIP_G15G, NULL, 0, &bytes,
                                              &chunks));
   CHECK(bytes == AGX_IOTO_LOAD_GPU0_ROUND_NOP_SIZE && chunks == 0);
   CHECK(agx3_ioto_uniform_program_body_bound(AGX_CHIP_G17G, NULL, 0, &bytes,
                                              &chunks));
   CHECK(bytes == 0 && chunks == 0);
   return true;
}

static bool
test_preloaded_base_survives_rollover(void)
{
   /* Sixty-four four-dword loads cannot fit in one temporary-register round.
    * The ordinary program must therefore materialize this address more than
    * once, while a launcher-owned r0:r1 base must survive every rollover and
    * leave no address relocations anywhere in the body. */
   static const struct agx3_ioto_uniform_range range = {
      .start_halfs = 0,
      .size_halfs = 512,
      .address = 0x100,
   };
   struct {
      uint8_t body[8192];
      struct agx_ioto_inflight_load loads[128];
      struct agx_ioto_inflight_load sort[128];
      struct agx_ioto_load_cache_entry cache[128];
      struct agx_ioto_load_relocation relocations[128];
   } f;
   struct agx3_ioto_uniform_program_workspace ws = {
      .body = f.body,
      .body_capacity = sizeof(f.body),
      .loads = f.loads,
      .load_capacity = ARRAY_SIZE(f.loads),
      .sort = f.sort,
      .sort_capacity = ARRAY_SIZE(f.sort),
      .cache = f.cache,
      .cache_capacity = ARRAY_SIZE(f.cache),
      .relocations = f.relocations,
      .relocation_capacity = ARRAY_SIZE(f.relocations),
   };
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(&range, 1);
   size_t written = SIZE_MAX, copy_offset = SIZE_MAX;
   size_t relocations = SIZE_MAX;
   ws.relocation_count = &relocations;

   memset(&f, 0xa5, sizeof(f));
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, &written, &copy_offset));
   CHECK(written > copy_offset);
   CHECK(relocations > 1);

   memset(&f, 0xa5, sizeof(f));
   desc.initial_gpr_dwords = 2;
   desc.preloaded_base_valid = true;
   desc.preloaded_base_half = 0;
   desc.preloaded_base_address = 0;
   written = copy_offset = relocations = SIZE_MAX;
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, &written, &copy_offset));
   CHECK(written > copy_offset);
   CHECK(relocations == 0);
   return true;
}

static bool
generate_fails_unchanged(enum agx_chip chip,
                         struct agx3_ioto_uniform_program_desc *desc,
                         struct agx3_ioto_uniform_program_workspace ws)
{
   size_t written = 47, copy_offset = 53;
   CHECK(!agx3_ioto_uniform_program_body_generate(chip, desc, ws, &written,
                                                  &copy_offset));
   CHECK(written == 47 && copy_offset == 53);
   return true;
}

static bool
test_fail_closed(void)
{
   struct fixture f;
   memset(&f, 0, sizeof(f));
   struct agx3_ioto_uniform_range range = {
      .start_halfs = 20,
      .size_halfs = 4,
      .address = 0x20,
   };
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(&range, 1);
   struct agx3_ioto_uniform_program_workspace ws = workspace(&f);

   range.start_halfs = 21;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   range.start_halfs = 20;
   range.size_halfs = 3;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   range.size_halfs = 4;
   range.address = 0x22;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   range.address = 0x20;
   range.start_halfs = 510;
   range.size_halfs = 4;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));

   range.start_halfs = 20;
   ws.body_capacity = 33;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   ws = workspace(&f);
   ws.load_capacity = 0;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   ws = workspace(&f);
   CHECK(generate_fails_unchanged(AGX_CHIP_G14G, &desc, ws));

   ws = workspace(&f);
   ws.loads = (struct agx_ioto_inflight_load *)f.body;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   ws = workspace(&f);
   ws.sort = ws.loads;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));
   ws = workspace(&f);
   ws.cache = (struct agx_ioto_load_cache_entry *)ws.sort;
   CHECK(generate_fails_unchanged(AGX_CHIP_G15G, &desc, ws));

   /* Neither result may point into an array of the workspace. */
   ws = workspace(&f);
   size_t *const inside[] = {
      (size_t *)f.body,
      (size_t *)f.loads,
      (size_t *)f.sort,
      (size_t *)f.cache,
   };
   size_t written = 47, copy_offset = 53;
   for (size_t i = 0; i < ARRAY_SIZE(inside); ++i) {
      CHECK(!agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G15G, &desc, ws, inside[i], &copy_offset));
      CHECK(!agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G15G, &desc, ws, &written, inside[i]));
      CHECK(written == 47 && copy_offset == 53);
   }

   /* The same call with both outside is fine. */
   CHECK(agx3_ioto_uniform_program_body_generate(AGX_CHIP_G15G, &desc, ws,
                                                 &written, &copy_offset));
   return true;
}

static bool
test_cprog_publication(void)
{
   /* Exhaust every sparse selection in one four-dword load. Decode the
    * actual round suffix and verify every source lifetime and compact cell. */
   const struct agx3_ioto_uniform_range range = {0, 8, 0x12340000};
   for (unsigned variant = 0; variant < 768; ++variant) {
      const unsigned mask = variant % 256, mode = variant / 256;
      struct fixture f = {0};
      uint64_t halves[8] = {mask};
      struct agx3_cprog_inputs inputs;
      CHECK(agx3_cprog_inputs_init(halves, &inputs));
      struct agx3_ioto_uniform_program_desc desc =
         program_desc(&range, 1);
      desc.cprog_inputs = &inputs;
      size_t written, copies;
      if (mode == 0) {
         CHECK(agx3_ioto_uniform_program_body_generate(
            AGX_CHIP_G17P, &desc, workspace(&f), &written, &copies));
      } else {
         size_t base;
         CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
            AGX_CHIP_G17P, mode == 2 ? 508 : 0, mode == 2, 24, 0, 8,
            NULL, f.output, sizeof(f.output), &base));
         CHECK(base >= 16);
         copies = base - 16;
         CHECK(agx3_ioto_load_indirect_uniform_range_cprog(
            AGX_CHIP_G17P, mode == 2 ? 508 : 0, mode == 2, 24, 0, 8,
            &inputs, f.body, sizeof(f.body), &written));
         CHECK(!memcmp(f.body, f.output, copies));
      }
      const unsigned source = mode ? 8 : 4;
      size_t offset = copies;
      unsigned tps = 8;
      for (unsigned word = 0; word < 4; ++word) {
         const unsigned selected = (mask >> (2 * word)) & 3;
         uint8_t uniform[AGX3_COPY_MAX_LENGTH], length;
         CHECK(agx3_copy_encode_reg_to_uniform(AGX_ISA_ENCODING_AGX3B,
            2 * word, source + 2 * word, !selected, 0, uniform, &length));
         CHECK(offset + length <= written);
         CHECK(!memcmp(f.body + offset, uniform, length));
         offset += length;
         for (unsigned h = 0; h < 2; ++h) {
            if (!(selected & (1u << h)))
               continue;
            const bool pair = h == 0 && selected == 3 && !(tps & 1);
            struct agx3_static_spill_store_desc copy;
            CHECK(offset + 10 <= written);
            CHECK(agx3_static_spill_decode_store(AGX_ISA_ENCODING_AGX3B,
               f.body + offset, 10, &copy));
            CHECK(copy.tps_half == tps);
            CHECK(copy.src == source + 2 * word + h);
            CHECK(copy.width == (pair ? AGX3_MEM_W32 : AGX3_MEM_W16));
            CHECK(copy.slot == 6 && copy.wait_mask == 0 && copy.src_kill);
            offset += 10;
            tps += pair ? 2 : 1;
            h += pair;
         }
      }
      CHECK(offset == written);
      CHECK(tps == 8u + inputs.count);
   }
   return true;
}

static bool
test_cprog_publication_refusals(void)
{
   struct fixture f = {0};
   struct agx3_ioto_uniform_range ranges[] = {
      {0, 4, 0x12340000}, {4, 4, 0x23450000},
   };
   uint64_t halves[8] = {0x32};
   struct agx3_cprog_inputs inputs;
   CHECK(agx3_cprog_inputs_init(halves, &inputs));
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(ranges, 2);
   desc.cprog_inputs = &inputs;
   size_t size, chunks;
   CHECK(agx3_ioto_uniform_program_desc_body_bound(
      AGX_CHIP_G17P, &desc, &size, &chunks));
   CHECK(chunks == 2);
   desc.range_count = 1;
   CHECK(generate_fails_unchanged(AGX_CHIP_G17P, &desc, workspace(&f)));
   size = 31;
   chunks = 37;
   CHECK(!agx3_ioto_uniform_program_desc_body_bound(
      AGX_CHIP_G17P, &desc, &size, &chunks));
   CHECK(size == 31 && chunks == 37);
   desc.range_count = 2;
   ranges[1].start_halfs = 0;
   CHECK(generate_fails_unchanged(AGX_CHIP_G17P, &desc, workspace(&f)));
   ranges[1].start_halfs = 4;
   desc.fast_path_enabled = true;
   CHECK(generate_fails_unchanged(AGX_CHIP_G17P, &desc, workspace(&f)));
   desc.fast_path_enabled = false;
   /* No CProg on AGX2. G15 carries one (agx_chip_supports_cprog()); whether
    * it forms one is the device's firmware decision. */
   CHECK(generate_fails_unchanged(AGX_CHIP_G14G, &desc, workspace(&f)));
   CHECK(agx3_ioto_uniform_program_desc_body_bound(
      AGX_CHIP_G15G, &desc, &size, &chunks));
   CHECK(agx3_ioto_uniform_program_desc_body_bound(
      AGX_CHIP_G16G, &desc, &size, &chunks));
   struct agx3_ioto_uniform_program_workspace small = workspace(&f);
   small.body_capacity = 1;
   CHECK(generate_fails_unchanged(AGX_CHIP_G17P, &desc, small));
   inputs.storage_bytes += 16;
   CHECK(generate_fails_unchanged(AGX_CHIP_G17P, &desc, workspace(&f)));
   return true;
}

static bool
test_cprog_program_body(void)
{
   /* Visit high uniforms first. Packed TPS positions must follow the input
    * bitmap, regardless of range order or allocator round boundaries. */
   const struct agx3_ioto_uniform_range ranges[] = {
      {.start_halfs = 20, .size_halfs = 4, .address = 0x20},
      {.start_halfs = 0, .size_halfs = 4, .address = 0x1000},
   };
   const uint64_t no_halves[8] = {0};
   const uint64_t halves[8] = {(UINT64_C(1) << 1) | (UINT64_C(1) << 3) |
                               (UINT64_C(1) << 20) | (UINT64_C(3) << 22)};
   struct agx3_cprog_inputs empty, inputs;
   CHECK(agx3_cprog_inputs_init(no_halves, &empty));
   CHECK(agx3_cprog_inputs_init(halves, &inputs));
   const uint16_t expected_tps[] = {10, 11, 12, 8, 9};
   for (unsigned rollover = 0; rollover < 2; ++rollover) {
      struct fixture baseline, f;
      struct agx3_ioto_uniform_program_desc desc =
         program_desc(ranges, ARRAY_SIZE(ranges));
      /* Leave room for one four-dword allocation before the native
       * allocator limit. Workspace capacity alone never triggers rollover. */
      desc.initial_gpr_dwords = rollover ? 92 : 0;
      struct agx3_ioto_uniform_program_workspace ws = workspace(&baseline);
      size_t base_length, base_copy_offset;
      CHECK(agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G17P, &desc, ws, &base_length, &base_copy_offset));

      desc.cprog_inputs = &empty;
      ws = workspace(&f);
      size_t length, copy_offset;
      CHECK(agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G17P, &desc, ws, &length, &copy_offset));
      CHECK(length == base_length && copy_offset == base_copy_offset);
      CHECK(memcmp(f.body, baseline.body, length) == 0);

      desc.cprog_inputs = &inputs;
      size_t g15_bytes, g15_chunks, bound, chunks;
      CHECK(agx3_ioto_uniform_program_desc_body_bound(
         AGX_CHIP_G15S, &desc, &g15_bytes, &g15_chunks));
      CHECK(agx3_ioto_uniform_program_desc_body_bound(
         AGX_CHIP_G17P, &desc, &bound, &chunks));
      CHECK(g15_bytes == bound && g15_chunks == chunks);
      CHECK(chunks == 2 && bound == 2 * 78 + 5 * 10);

      struct fixture fg15;
      size_t g15_len, g15_copy_off;
      CHECK(agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G15S, &desc, workspace(&fg15), &g15_len, &g15_copy_off));
      ws = workspace(&f);
      CHECK(agx3_ioto_uniform_program_body_generate(
         AGX_CHIP_G17P, &desc, ws, &length, &copy_offset));
      CHECK(g15_len == length && g15_copy_off == copy_offset);
      CHECK(memcmp(fg15.body, f.body, length) == 0);
      CHECK(length == base_length + 50 && length <= bound);
      CHECK(copy_offset == base_copy_offset + (rollover ? 30 : 0));

      size_t cursor = 0, base_cursor = 0;
      unsigned stores = 0, uniform_copies = 0;
      while (cursor < length) {
         struct agx_ioto_program_record record;
         size_t consumed;
         CHECK(agx_ioto_decode_program_record(
            AGX_CHIP_G17P, f.body + cursor, length - cursor, &record, &consumed));
         CHECK(consumed != 0);
         struct agx3_static_spill_store_desc store;
         if (agx3_static_spill_decode_store(AGX_ISA_ENCODING_AGX3B,
                                             f.body + cursor, consumed, &store)) {
            CHECK(stores < ARRAY_SIZE(expected_tps));
            CHECK(store.tps_half == expected_tps[stores++]);
            CHECK(store.width == AGX3_MEM_W16);
            CHECK(store.src_kill && store.slot == 6 && store.wait_mask == 0);
         } else {
            struct agx_ioto_program_record original;
            size_t original_size;
            CHECK(agx_ioto_decode_program_record(
               AGX_CHIP_G17P, baseline.body + base_cursor,
               base_length - base_cursor, &original, &original_size));
            CHECK(original_size == consumed && original.kind == record.kind);
            if (record.kind == AGX_IOTO_PROGRAM_RECORD_IOTO &&
                (record.ioto.kind == AGX_IOTO_KIND_COPY_EP0 ||
                 record.ioto.kind == AGX_IOTO_KIND_COPY_EP1)) {
               ++uniform_copies;
               /* Ignore only the witnessed source-lifetime flag. */
               record.bytes[2] &= ~0x08;
               original.bytes[2] &= ~0x08;
            }
            CHECK(memcmp(record.bytes, original.bytes, consumed) == 0);
            base_cursor += original_size;
         }
         cursor += consumed;
      }
      CHECK(stores == 5 && uniform_copies == 4 && base_cursor == base_length);
      size_t suffix_offset = SIZE_MAX;
      CHECK(agx_ioto_program_copy_suffix_offset(
         AGX_CHIP_G17P, f.body + copy_offset, length - copy_offset,
         &suffix_offset));
      CHECK(suffix_offset == 0);
   }
   return true;
}

static bool
test_cprog_rollover(void)
{
   struct fixture f = {0};
   uint8_t body[12288];
   struct agx3_ioto_uniform_program_workspace ws = workspace(&f);
   ws.body = body;
   ws.body_capacity = sizeof(body);
   uint64_t halves[8];
   for (unsigned i = 0; i < 8; ++i)
      halves[i] = UINT64_MAX;
   struct agx3_cprog_inputs inputs;
   CHECK(agx3_cprog_inputs_init(halves, &inputs));
   const struct agx3_ioto_uniform_range range = {0, 512, 0x12340000};
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(&range, 1);
   desc.cprog_inputs = &inputs;
   size_t written, copies;
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, &written, &copies));
   bool seen[512] = {0};
   unsigned loaded = 0, published = 0, rounds = 0;
   for (size_t offset = 0; offset < written;) {
      struct agx_ioto_program_record record;
      size_t consumed;
      CHECK(agx_ioto_decode_program_record(AGX_CHIP_G17P,
         body + offset, written - offset, &record, &consumed));
      CHECK(consumed > 0);
      loaded += record.kind == AGX_IOTO_PROGRAM_RECORD_GPU0_INLINE_LDDEV;
      rounds += record.kind == AGX_IOTO_PROGRAM_RECORD_IOTO &&
                record.ioto.kind >= AGX_IOTO_KIND_NOP_EP0 &&
                record.ioto.kind <= AGX_IOTO_KIND_NOP_EP10;
      struct agx3_static_spill_store_desc copy;
      if (agx3_static_spill_decode_store(AGX_ISA_ENCODING_AGX3B,
                                         body + offset, consumed, &copy)) {
         CHECK(copy.tps_half >= 8 && copy.tps_half < 519);
         CHECK(copy.width == AGX3_MEM_W32 && copy.slot == 6 && copy.src_kill);
         for (unsigned h = 0; h < 2; ++h) {
            CHECK(!seen[copy.tps_half - 8 + h]);
            seen[copy.tps_half - 8 + h] = true;
            ++published;
         }
      }
      offset += consumed;
   }
   CHECK(loaded == 64); /* No duplicated device loads for CProg. */
   CHECK(rounds > 4); /* More than one completed loader round. */
   CHECK(published == 512);
   return true;
}

static bool
test_relocation_aliasing_and_overflow(void)
{
   struct fixture f;
   memset(&f, 0, sizeof(f));
   const struct agx3_ioto_uniform_range range = {
      .start_halfs = 20,
      .size_halfs = 4,
      .address = 0x1000,
   };
   struct agx3_ioto_uniform_program_desc desc =
      program_desc(&range, 1);

   struct agx_ioto_load_relocation relocs[8];
   size_t reloc_count = 41, written = 29, copy_offset = 31;
   struct agx3_ioto_uniform_program_workspace ws = workspace(&f);
   ws.relocations = relocs;
   ws.relocation_capacity = ARRAY_SIZE(relocs);
   ws.relocation_count = &reloc_count;

   /* Negative controls: workspace.relocations overlapping body/loads/sort/cache. */
   struct agx3_ioto_uniform_program_workspace bad = ws;
   bad.relocations = (struct agx_ioto_load_relocation *)f.body;
   bad.relocation_capacity = 2;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31 && reloc_count == 41);

   bad = ws;
   bad.relocations = (struct agx_ioto_load_relocation *)f.loads;
   bad.relocation_capacity = 2;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31 && reloc_count == 41);

   bad = ws;
   bad.relocations = (struct agx_ioto_load_relocation *)f.sort;
   bad.relocation_capacity = 2;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31 && reloc_count == 41);

   bad = ws;
   bad.relocations = (struct agx_ioto_load_relocation *)f.cache;
   bad.relocation_capacity = 2;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31 && reloc_count == 41);

   /* Negative control: relocation_capacity multiplication overflow. */
   bad = ws;
   bad.relocation_capacity =
      SIZE_MAX / sizeof(struct agx_ioto_load_relocation) + 1;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31 && reloc_count == 41);

   /* Negative controls: relocations without a count, and aliased output scalar
    * pointers and relocation_count. */
   bad = ws;
   bad.relocation_count = NULL;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31);

   bad = ws;
   bad.relocation_count = &written;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31);

   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, &written, &written));
   CHECK(written == 29 && reloc_count == 41);

   bad = ws;
   bad.relocation_count = &copy_offset;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31);

   bad = ws;
   bad.relocation_count = (size_t *)f.body;
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, bad, &written, &copy_offset));
   CHECK(written == 29 && copy_offset == 31);

   /* Negative control: written points into the relocations. */
   CHECK(!agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, (size_t *)relocs, &copy_offset));
   CHECK(copy_offset == 31 && reloc_count == 41);

   size_t aliased_bound = 17;
   CHECK(!agx3_ioto_uniform_program_body_bound(
      AGX_CHIP_G17P, &range, 1, &aliased_bound, &aliased_bound));
   CHECK(aliased_bound == 17);
   CHECK(!agx3_ioto_uniform_program_desc_body_bound(
      AGX_CHIP_G17P, &desc, &aliased_bound, &aliased_bound));
   CHECK(aliased_bound == 17);

   /* Positive controls: disjoint buffers, and NULL relocations with non-NULL
    * relocation_count, both succeed with the same body. */
   reloc_count = 0;
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, ws, &written, &copy_offset));
   CHECK(written > 0 && reloc_count == 1);
   CHECK(relocs[0].address == range.address);

   struct fixture no_reloc;
   struct agx3_ioto_uniform_program_workspace no_reloc_ws =
      workspace(&no_reloc);
   size_t unused_count = 77, ref_written = 0;
   no_reloc_ws.relocation_count = &unused_count;
   CHECK(agx3_ioto_uniform_program_body_generate(
      AGX_CHIP_G17P, &desc, no_reloc_ws, &ref_written, &copy_offset));
   CHECK(ref_written == written && unused_count == 77);
   CHECK(memcmp(f.body, no_reloc.body, written) == 0);
   return true;
}

static bool
test_patchable_mask_isolation(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};

   for (size_t c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      /* 1. Same-round isolation: ranges 1 and 2 are masked patchable while
       * ranges 0 and 3 are static and within INT16_MAX of each other.
       * Range 1 intentionally lies near range 0 (must NOT reuse range 0's
       * base), range 2 has a small address (must emit long LDIMMs), and
       * range 3 must still reuse range 0's cached base across both masked
       * ranges. */
      const struct agx3_ioto_uniform_range same_round[] = {
         {.start_halfs = 0, .size_halfs = 4, .address = UINT64_C(0x1000000000)},
         {.start_halfs = 4, .size_halfs = 4, .address = UINT64_C(0x1000000040)},
         {.start_halfs = 8, .size_halfs = 4, .address = UINT64_C(0x0000002000)},
         {.start_halfs = 12, .size_halfs = 4, .address = UINT64_C(0x1000000080)},
      };
      struct {
         uint8_t body[2048];
         struct agx_ioto_inflight_load loads[64];
         struct agx_ioto_inflight_load sort[64];
         struct agx_ioto_load_cache_entry cache[64];
         struct agx_ioto_load_relocation relocs[32];
      } f_mask, f_glob;
      size_t reloc_mask = 0, reloc_glob = 0;
      size_t written_mask = 0, copy_mask = 0;
      size_t written_glob = 0, copy_glob = 0;

      struct agx3_ioto_uniform_program_workspace ws_mask = {
         .body = f_mask.body, .body_capacity = sizeof(f_mask.body),
         .loads = f_mask.loads, .load_capacity = ARRAY_SIZE(f_mask.loads),
         .sort = f_mask.sort, .sort_capacity = ARRAY_SIZE(f_mask.sort),
         .cache = f_mask.cache, .cache_capacity = ARRAY_SIZE(f_mask.cache),
         .relocations = f_mask.relocs,
         .relocation_capacity = ARRAY_SIZE(f_mask.relocs),
         .relocation_count = &reloc_mask,
      };
      struct agx3_ioto_uniform_program_desc d_mask = {
         .ranges = same_round,
         .range_count = ARRAY_SIZE(same_round),
         .patchable_mask = (UINT64_C(1) << 1) | (UINT64_C(1) << 2),
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chip, &d_mask, ws_mask, &written_mask, &copy_mask));
      CHECK(reloc_mask == 3);
      CHECK(f_mask.relocs[0].range_index == 0 &&
            f_mask.relocs[0].address == same_round[0].address);
      CHECK(f_mask.relocs[1].range_index == 1 &&
            f_mask.relocs[1].address == same_round[1].address &&
            f_mask.relocs[1].low_length == 8 &&
            f_mask.relocs[1].high_length == 2);
      CHECK(f_mask.relocs[2].range_index == 2 &&
            f_mask.relocs[2].address == same_round[2].address &&
            f_mask.relocs[2].low_length == 8 &&
            f_mask.relocs[2].high_length == 2);

      struct agx3_ioto_uniform_program_workspace ws_glob = {
         .body = f_glob.body, .body_capacity = sizeof(f_glob.body),
         .loads = f_glob.loads, .load_capacity = ARRAY_SIZE(f_glob.loads),
         .sort = f_glob.sort, .sort_capacity = ARRAY_SIZE(f_glob.sort),
         .cache = f_glob.cache, .cache_capacity = ARRAY_SIZE(f_glob.cache),
         .relocations = f_glob.relocs,
         .relocation_capacity = ARRAY_SIZE(f_glob.relocs),
         .relocation_count = &reloc_glob,
      };
      struct agx3_ioto_uniform_program_desc d_glob = {
         .ranges = same_round,
         .range_count = ARRAY_SIZE(same_round),
         .patchable = true,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chip, &d_glob, ws_glob, &written_glob, &copy_glob));
      CHECK(reloc_glob == 4);
      CHECK(written_mask < written_glob);

      /* 2. Round rollover inside a masked patchable range must invalidate
       * earlier static cached bases so subsequent static ranges re-emit their
       * base in the new round, while a preloaded fixed base still survives. */
      const struct agx3_ioto_uniform_range rollover[] = {
         {.start_halfs = 0, .size_halfs = 8, .address = UINT64_C(0x1000000000)},
         {.start_halfs = 8, .size_halfs = 240, .address = UINT64_C(0x2000000000)},
         {.start_halfs = 248, .size_halfs = 8, .address = UINT64_C(0x1000000040)},
      };
      struct {
         uint8_t body[8192];
         struct agx_ioto_inflight_load loads[128];
         struct agx_ioto_inflight_load sort[128];
         struct agx_ioto_load_cache_entry cache[128];
         struct agx_ioto_load_relocation relocs[64];
      } f_roll;
      size_t reloc_roll = 0, written_roll = 0, copy_roll = 0;
      struct agx3_ioto_uniform_program_workspace ws_roll = {
         .body = f_roll.body, .body_capacity = sizeof(f_roll.body),
         .loads = f_roll.loads, .load_capacity = ARRAY_SIZE(f_roll.loads),
         .sort = f_roll.sort, .sort_capacity = ARRAY_SIZE(f_roll.sort),
         .cache = f_roll.cache, .cache_capacity = ARRAY_SIZE(f_roll.cache),
         .relocations = f_roll.relocs,
         .relocation_capacity = ARRAY_SIZE(f_roll.relocs),
         .relocation_count = &reloc_roll,
      };
      struct agx3_ioto_uniform_program_desc d_roll = {
         .ranges = rollover,
         .range_count = ARRAY_SIZE(rollover),
         .patchable_mask = UINT64_C(1) << 1,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chip, &d_roll, ws_roll, &written_roll, &copy_roll));
      bool saw_r0 = false, saw_r1 = false, saw_r2 = false;
      for (size_t r = 0; r < reloc_roll; ++r) {
         if (f_roll.relocs[r].range_index == 0)
            saw_r0 = true;
         else if (f_roll.relocs[r].range_index == 1)
            saw_r1 = true;
         else if (f_roll.relocs[r].range_index == 2)
            saw_r2 = true;
      }
      CHECK(saw_r0 && saw_r1 && saw_r2);

      /* With a preloaded fixed base covering ranges 0 and 2, range 1 must
       * still materialize its own base while range 2 reuses the fixed base
       * after rollover. */
      struct agx3_ioto_uniform_program_desc d_pre = d_roll;
      d_pre.initial_gpr_dwords = 2;
      d_pre.preloaded_base_valid = true;
      d_pre.preloaded_base_half = 0;
      d_pre.preloaded_base_address = UINT64_C(0x1000000000);
      reloc_roll = 0;
      CHECK(agx3_ioto_uniform_program_body_generate(
         chip, &d_pre, ws_roll, &written_roll, &copy_roll));
      CHECK(reloc_roll >= 2);
      for (size_t r = 0; r < reloc_roll; ++r) {
         const uint8_t exp_hi = f_roll.relocs[r].dest_half + 2 < 32 ? 2 : 8;
         CHECK(f_roll.relocs[r].range_index == 1 &&
               f_roll.relocs[r].low_length == 8 &&
               f_roll.relocs[r].high_length == exp_hi);
      }
   }
   return true;
}

static bool
test_base_groups_and_long_ldimm(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};
   /* Four nearby ranges (< 32 KiB apart): ranges 0 and 2 belong to group 1
    * (e.g. two spans of one UBO), ranges 1 and 3 belong to group 2 (e.g. two
    * spans of push constants). */
   const struct agx3_ioto_uniform_range ranges[] = {
      {.start_halfs = 0, .size_halfs = 8, .address = UINT64_C(0x1000010000)},
      {.start_halfs = 8, .size_halfs = 8, .address = UINT64_C(0x1000010040)},
      {.start_halfs = 16, .size_halfs = 8, .address = UINT64_C(0x1000010080)},
      {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x10000100c0)},
   };
   const uint8_t groups[] = {1, 2, 1, 2};

   for (size_t c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct {
         uint8_t body[4096];
         struct agx_ioto_inflight_load loads[64];
         struct agx_ioto_inflight_load sort[64];
         struct agx_ioto_load_cache_entry cache[64];
         struct agx_ioto_load_relocation relocs[32];
      } f;
      size_t reloc_grp = 0, written_grp = 0, copy_grp = 0;
      struct agx3_ioto_uniform_program_workspace ws = {
         .body = f.body, .body_capacity = sizeof(f.body),
         .loads = f.loads, .load_capacity = ARRAY_SIZE(f.loads),
         .sort = f.sort, .sort_capacity = ARRAY_SIZE(f.sort),
         .cache = f.cache, .cache_capacity = ARRAY_SIZE(f.cache),
         .relocations = f.relocs, .relocation_capacity = ARRAY_SIZE(f.relocs),
         .relocation_count = &reloc_grp,
      };

      /* Compact grouped mode: exactly 2 bases (one per group), short_hi
       * allowed since hi = 0x10 < 128. */
      struct agx3_ioto_uniform_program_desc d_grp = {
         .ranges = ranges,
         .range_count = ARRAY_SIZE(ranges),
         .base_groups = groups,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_grp, ws, &written_grp, &copy_grp));
      CHECK(reloc_grp == 2);
      CHECK(f.relocs[0].range_index == 0 && f.relocs[1].range_index == 1);
      CHECK(f.relocs[0].high_length == 2 && f.relocs[1].high_length == 2);

      /* long_ldimm + base_groups: still 2 bases (keeps intra-group sharing!),
       * but both low and high LDIMMs are full 8-byte unconstrained forms. */
      size_t reloc_long = 0, written_long = 0, copy_long = 0;
      ws.relocation_count = &reloc_long;
      struct agx3_ioto_uniform_program_desc d_long = d_grp;
      d_long.long_ldimm = true;
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_long, ws, &written_long, &copy_long));
      CHECK(reloc_long == 2);
      CHECK(f.relocs[0].range_index == 0 && f.relocs[1].range_index == 1);
      CHECK(f.relocs[0].low_length == 8 && f.relocs[0].high_length == 8);
      CHECK(f.relocs[1].low_length == 8 && f.relocs[1].high_length == 8);
      CHECK(written_long > written_grp);

      /* Strictly smaller than full patchable (which emits 4 bases). */
      size_t reloc_patch = 0, written_patch = 0, copy_patch = 0;
      ws.relocation_count = &reloc_patch;
      struct agx3_ioto_uniform_program_desc d_patch = {
         .ranges = ranges,
         .range_count = ARRAY_SIZE(ranges),
         .patchable = true,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_patch, ws, &written_patch, &copy_patch));
      CHECK(reloc_patch == 4);
      CHECK(written_long < written_patch);
   }
   return true;
}

static bool
test_patchable_short_hi_and_va_boundary(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};
   const uint64_t va_max_short = (UINT64_C(1) << 39) - 4u; /* hi = 127 */
   const uint64_t va_min_long = UINT64_C(1) << 39;         /* hi = 128 */

   for (size_t c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct {
         uint8_t body[4096];
         struct agx_ioto_inflight_load loads[64];
         struct agx_ioto_inflight_load sort[64];
         struct agx_ioto_load_cache_entry cache[64];
         struct agx_ioto_load_relocation relocs[32];
      } f_short, f_long, f_bound, f_moved;

      /* 1. All VAs < 2^39 (including exact max boundary 2^39 - 4): patchable
       * keeps low_length == 8 and uses 2-byte short_hi whenever
       * dest_half + 2 < 32, saving 6 B/reloc vs explicit long_ldimm = true. */
      const struct agx3_ioto_uniform_range under[] = {
         {.start_halfs = 0, .size_halfs = 4, .address = UINT64_C(0x1000000040)},
         {.start_halfs = 4, .size_halfs = 4, .address = va_max_short},
         {.start_halfs = 8, .size_halfs = 4, .address = UINT64_C(0x0000000004)},
         {.start_halfs = 12, .size_halfs = 4, .address = UINT64_C(0x7e00010000)},
      };
      size_t reloc_short = 0, written_short = 0, copy_short = 0;
      struct agx3_ioto_uniform_program_workspace ws_short = {
         .body = f_short.body, .body_capacity = sizeof(f_short.body),
         .loads = f_short.loads, .load_capacity = ARRAY_SIZE(f_short.loads),
         .sort = f_short.sort, .sort_capacity = ARRAY_SIZE(f_short.sort),
         .cache = f_short.cache, .cache_capacity = ARRAY_SIZE(f_short.cache),
         .relocations = f_short.relocs,
         .relocation_capacity = ARRAY_SIZE(f_short.relocs),
         .relocation_count = &reloc_short,
      };
      struct agx3_ioto_uniform_program_desc d_short = {
         .ranges = under,
         .range_count = ARRAY_SIZE(under),
         .patchable = true,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_short, ws_short, &written_short, &copy_short));
      CHECK(reloc_short == 4);
      for (size_t r = 0; r < reloc_short; ++r) {
         CHECK(f_short.relocs[r].low_length == 8);
         CHECK(f_short.relocs[r].high_length == 2);
      }

      /* Explicit long_ldimm = true forces 8-byte high halves (+24 bytes). */
      size_t reloc_long = 0, written_long = 0, copy_long = 0;
      struct agx3_ioto_uniform_program_workspace ws_long = {
         .body = f_long.body, .body_capacity = sizeof(f_long.body),
         .loads = f_long.loads, .load_capacity = ARRAY_SIZE(f_long.loads),
         .sort = f_long.sort, .sort_capacity = ARRAY_SIZE(f_long.sort),
         .cache = f_long.cache, .cache_capacity = ARRAY_SIZE(f_long.cache),
         .relocations = f_long.relocs,
         .relocation_capacity = ARRAY_SIZE(f_long.relocs),
         .relocation_count = &reloc_long,
      };
      struct agx3_ioto_uniform_program_desc d_long = d_short;
      d_long.long_ldimm = true;
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_long, ws_long, &written_long, &copy_long));
      CHECK(reloc_long == 4);
      for (size_t r = 0; r < reloc_long; ++r) {
         CHECK(f_long.relocs[r].low_length == 8);
         CHECK(f_long.relocs[r].high_length == 8);
      }
      CHECK(written_short + 24u == written_long);

      /* Patching short_hi template to different < 2^39 addresses matches a
       * fresh generation bit-for-bit. */
      const struct agx3_ioto_uniform_range moved[] = {
         {.start_halfs = 0, .size_halfs = 4, .address = va_max_short},
         {.start_halfs = 4, .size_halfs = 4, .address = UINT64_C(0x0000000010)},
         {.start_halfs = 8, .size_halfs = 4, .address = UINT64_C(0x7f12345678)},
         {.start_halfs = 12, .size_halfs = 4, .address = UINT64_C(0x0100000000)},
      };
      uint8_t patched[4096];
      memcpy(patched, f_short.body, written_short);
      for (size_t r = 0; r < reloc_short; ++r) {
         const struct agx_ioto_load_relocation *rel = &f_short.relocs[r];
         const uint64_t addr = moved[rel->range_index].address;
         uint8_t lo[8], hi[8], hi_len = 0;
         agx_ioto_load_pack_ldimm_long(rel->dest_half, (uint32_t)addr, lo);
         CHECK(agx_ioto_load_pack_ldimm(chips[c], rel->dest_half + 2,
                                        (uint32_t)(addr >> 32), hi, &hi_len) &&
               hi_len == 2);
         memcpy(patched + rel->offset, lo, 8);
         memcpy(patched + rel->offset + 8, hi, 2);
      }
      size_t reloc_moved = 0, written_moved = 0, copy_moved = 0;
      struct agx3_ioto_uniform_program_workspace ws_moved = {
         .body = f_moved.body, .body_capacity = sizeof(f_moved.body),
         .loads = f_moved.loads, .load_capacity = ARRAY_SIZE(f_moved.loads),
         .sort = f_moved.sort, .sort_capacity = ARRAY_SIZE(f_moved.sort),
         .cache = f_moved.cache, .cache_capacity = ARRAY_SIZE(f_moved.cache),
         .relocations = f_moved.relocs,
         .relocation_capacity = ARRAY_SIZE(f_moved.relocs),
         .relocation_count = &reloc_moved,
      };
      struct agx3_ioto_uniform_program_desc d_moved = {
         .ranges = moved,
         .range_count = ARRAY_SIZE(moved),
         .patchable = true,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_moved, ws_moved, &written_moved, &copy_moved));
      CHECK(written_moved == written_short);
      CHECK(!memcmp(patched, f_moved.body, written_short));

      /* 2. VA == 2^39 (hi == 128) automatically promotes that relocation's
       * high half to 8 bytes while keeping < 2^39 ranges at 2 bytes. */
      const struct agx3_ioto_uniform_range boundary[] = {
         {.start_halfs = 0, .size_halfs = 8, .address = va_max_short},
         {.start_halfs = 8, .size_halfs = 8, .address = va_min_long},
      };
      size_t reloc_bound = 0, written_bound = 0, copy_bound = 0;
      struct agx3_ioto_uniform_program_workspace ws_bound = {
         .body = f_bound.body, .body_capacity = sizeof(f_bound.body),
         .loads = f_bound.loads, .load_capacity = ARRAY_SIZE(f_bound.loads),
         .sort = f_bound.sort, .sort_capacity = ARRAY_SIZE(f_bound.sort),
         .cache = f_bound.cache, .cache_capacity = ARRAY_SIZE(f_bound.cache),
         .relocations = f_bound.relocs,
         .relocation_capacity = ARRAY_SIZE(f_bound.relocs),
         .relocation_count = &reloc_bound,
      };
      struct agx3_ioto_uniform_program_desc d_bound = {
         .ranges = boundary,
         .range_count = ARRAY_SIZE(boundary),
         .patchable = true,
      };
      CHECK(agx3_ioto_uniform_program_body_generate(
         chips[c], &d_bound, ws_bound, &written_bound, &copy_bound));
      CHECK(reloc_bound == 2);
      CHECK(f_bound.relocs[0].low_length == 8 &&
            f_bound.relocs[0].high_length == 2);
      CHECK(f_bound.relocs[1].low_length == 8 &&
            f_bound.relocs[1].high_length == 8);
   }
   return true;
}

static bool
test_mixed_inline_imm_ranges(void)
{
   struct {
      uint8_t body[4096];
      struct agx_ioto_inflight_load loads[64];
      struct agx_ioto_inflight_load sort[64];
      struct agx_ioto_load_cache_entry cache[64];
      struct agx_ioto_load_relocation relocs[32];
   } f_mem, f_inl;

   /* Range 0: 1-slot VB base (4 halfs = 2 dwords, VA pair)
    * Range 1: 3-dword push (6 halfs = 3 dwords, odd trailing u32)
    * Range 2: 8-dword dynbuf (16 halfs = 8 dwords, LDDEV) */
   const struct agx3_ioto_uniform_range ranges[] = {
      {.start_halfs = 0, .size_halfs = 4, .address = UINT64_C(0x1000100000)},
      {.start_halfs = 40, .size_halfs = 6,
       .address = (UINT64_C(0x00100000) << 32) | UINT64_C(0x00200000)},
      {.start_halfs = 24, .size_halfs = 16, .address = UINT64_C(0x1000300000)},
   };

   size_t rel_mem = 0, wr_mem = 0, cp_mem = 0;
   struct agx3_ioto_uniform_program_workspace ws_mem = {
      .body = f_mem.body, .body_capacity = sizeof(f_mem.body),
      .loads = f_mem.loads, .load_capacity = ARRAY_SIZE(f_mem.loads),
      .sort = f_mem.sort, .sort_capacity = ARRAY_SIZE(f_mem.sort),
      .cache = f_mem.cache, .cache_capacity = ARRAY_SIZE(f_mem.cache),
      .relocations = f_mem.relocs, .relocation_capacity = ARRAY_SIZE(f_mem.relocs),
      .relocation_count = &rel_mem,
   };
   struct agx3_ioto_uniform_program_desc d_mem = {
      .ranges = ranges,
      .range_count = ARRAY_SIZE(ranges),
      .patchable = true,
   };
   CHECK(agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17G, &d_mem, ws_mem,
                                                 &wr_mem, &cp_mem));
   CHECK(rel_mem == 3);

   size_t rel_inl = 0, wr_inl = 0, cp_inl = 0;
   struct agx3_ioto_uniform_program_workspace ws_inl = {
      .body = f_inl.body, .body_capacity = sizeof(f_inl.body),
      .loads = f_inl.loads, .load_capacity = ARRAY_SIZE(f_inl.loads),
      .sort = f_inl.sort, .sort_capacity = ARRAY_SIZE(f_inl.sort),
      .cache = f_inl.cache, .cache_capacity = ARRAY_SIZE(f_inl.cache),
      .relocations = f_inl.relocs, .relocation_capacity = ARRAY_SIZE(f_inl.relocs),
      .relocation_count = &rel_inl,
   };
   struct agx3_ioto_uniform_program_desc d_inl = {
      .ranges = ranges,
      .range_count = ARRAY_SIZE(ranges),
      .patchable = true,
      .inline_imm_mask = (UINT64_C(1) << 0) | (UINT64_C(1) << 1),
      .inline_imm_va_mask = UINT64_C(1) << 0,
   };
   CHECK(agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17G, &d_inl, ws_inl,
                                                 &wr_inl, &cp_inl));
   /* 1 LDDEV reloc (range 2) + 1 VA pair reloc (range 0) + 2 u32 relocs (range 1: pair + odd). */
   CHECK(rel_inl == 4);
   CHECK(f_inl.relocs[0].range_index == 2);
   CHECK(f_inl.relocs[1].range_index == 0 && f_inl.relocs[1].dest_half >= 8 &&
         f_inl.relocs[1].low_length == 8 && f_inl.relocs[1].high_length == 8);
   CHECK(f_inl.relocs[2].range_index == 1 && f_inl.relocs[2].dest_half >= 8 &&
         f_inl.relocs[2].low_length == 8 && f_inl.relocs[2].high_length == 8);
   CHECK(f_inl.relocs[3].range_index == 1 && f_inl.relocs[3].dest_half >= 8 &&
         f_inl.relocs[3].low_length == 8 && f_inl.relocs[3].high_length == 0);
   CHECK(wr_inl < wr_mem);

   /* Fail-closed checks: GPU0 unsupported, va_mask outside imm_mask, > 4 dwords,
    * odd dword count for VA pairs. */
   CHECK(!agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17P, &d_inl, ws_inl,
                                                  &wr_inl, &cp_inl));
   struct agx3_ioto_uniform_program_desc d_bad = d_inl;
   d_bad.inline_imm_va_mask = UINT64_C(1) << 2;
   CHECK(!agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17G, &d_bad, ws_inl,
                                                  &wr_inl, &cp_inl));
   d_bad = d_inl;
   d_bad.inline_imm_mask = UINT64_C(1) << 2; /* 16 halfs > 8 */
   d_bad.inline_imm_va_mask = 0;
   CHECK(!agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17G, &d_bad, ws_inl,
                                                  &wr_inl, &cp_inl));
   d_bad = d_inl;
   d_bad.inline_imm_mask = UINT64_C(1) << 1; /* 6 halfs = 3 dwords */
   d_bad.inline_imm_va_mask = UINT64_C(1) << 1;
   CHECK(!agx3_ioto_uniform_program_body_generate(AGX_CHIP_G17G, &d_bad, ws_inl,
                                                  &wr_inl, &cp_inl));
   return true;
}

int
main(void)
{
   if (!test_exact_uniform_body() || !test_g17p_background_clear_body() ||
       !test_bounds_and_cohorts() ||
       !test_preloaded_base_survives_rollover() || !test_fail_closed() ||
       !test_cprog_publication() || !test_cprog_publication_refusals() ||
       !test_cprog_rollover() || !test_cprog_program_body() ||
       !test_relocation_aliasing_and_overflow() ||
       !test_patchable_mask_isolation() ||
       !test_base_groups_and_long_ldimm() ||
       !test_patchable_short_hi_and_va_boundary() ||
       !test_mixed_inline_imm_ranges())
      return 1;

   printf("agx3_ioto_uniform_program: %u checks passed\n", checks);
   return 0;
}
