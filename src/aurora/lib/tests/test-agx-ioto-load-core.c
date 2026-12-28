/* Copyright 2026 Aurora Silicon */
/* SPDX-License-Identifier: MIT */

#include "../agx_ioto_load_core.h"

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

static const uint8_t gpu0_lddev14[] = {
   0x67, 0x00, 0x54, 0x00, 0x01, 0x01, 0x20,
   0x00, 0x51, 0x01, 0x00, 0x40, 0x46, 0x00,
};
static const uint8_t gpu1_lddev0[] = {
   0x0f, 0x04, 0x03, 0x00, 0x18, 0x04, 0x90, 0x20,
};
static const uint8_t gpu0_copy1[] = {
   0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x60, 0x00,
};
static const uint8_t gpu1_copy1[] = {
   0x23, 0x00, 0x07, 0x02, 0x42, 0x20, 0xa0, 0x02,
};

struct emit_context {
   unsigned loads;
   unsigned copies;
   unsigned fail_load;
   unsigned fail_copy;
   uint32_t order[16];
};

static bool
pack_load(void *opaque, enum agx_chip chip,
          const struct agx_ioto_inflight_load *load,
          struct agx_ioto_load_raw_record *record, uint8_t *signal_slot)
{
   struct emit_context *ctx = opaque;
   ++ctx->loads;
   if (ctx->loads == ctx->fail_load)
      return false;
   ctx->order[ctx->loads - 1] = load->sequence;
   *signal_slot = 1;

   if (agx_ioto_load_target_encoding(chip) == AGX_IOTO_LOAD_ENCODING_GPU0) {
      record->kind = AGX_IOTO_GPU0_INLINE_LDDEV14;
      record->length = sizeof(gpu0_lddev14);
      memcpy(record->bytes, gpu0_lddev14, sizeof(gpu0_lddev14));
   } else {
      record->kind = AGX_IOTO_LOAD_RAW_LDDEV_EP0;
      record->length = sizeof(gpu1_lddev0);
      memcpy(record->bytes, gpu1_lddev0, sizeof(gpu1_lddev0));
   }
   return true;
}

static bool
pack_copy(void *opaque, enum agx_chip chip,
          const struct agx_ioto_inflight_load *load, uint8_t dword,
          uint8_t lane_code, struct agx_ioto_load_raw_record *record)
{
   struct emit_context *ctx = opaque;
   (void)load;
   (void)dword;
   (void)lane_code;
   ++ctx->copies;
   if (ctx->copies == ctx->fail_copy)
      return false;

   record->kind = AGX_IOTO_LOAD_RAW_COPY_EP1;
   if (agx_ioto_load_target_encoding(chip) == AGX_IOTO_LOAD_ENCODING_GPU0) {
      record->length = sizeof(gpu0_copy1);
      memcpy(record->bytes, gpu0_copy1, sizeof(gpu0_copy1));
   } else {
      record->length = sizeof(gpu1_copy1);
      memcpy(record->bytes, gpu1_copy1, sizeof(gpu1_copy1));
   }
   return true;
}

static struct agx_ioto_load_emit_ops
ops(struct emit_context *ctx)
{
   return (struct agx_ioto_load_emit_ops){
      .pack_load = pack_load,
      .pack_copy = pack_copy,
      .context = ctx,
   };
}

struct fixture {
   uint8_t bytes[8192];
   struct agx_ioto_inflight_load loads[128];
   struct agx_ioto_inflight_load scratch[128];
   struct agx_ioto_load_cache_entry cache[128];
   struct agx_ioto_load_core core;
};

static bool
fixture_init(struct fixture *f, enum agx_chip chip, uint8_t initial, bool fast,
             bool nops)
{
   memset(f, 0, sizeof(*f));
   return agx_ioto_load_core_init(
      &f->core, chip,
      (struct agx_ioto_load_sink){f->bytes, sizeof(f->bytes), 0}, f->loads,
      ARRAY_SIZE(f->loads), f->cache, ARRAY_SIZE(f->cache), initial, fast,
      nops);
}

static struct agx_ioto_load_workspace
workspace(struct fixture *f)
{
   return (struct agx_ioto_load_workspace){f->scratch, ARRAY_SIZE(f->scratch)};
}

static bool
test_targets(void)
{
   for (size_t i = 0; i < ARRAY_SIZE(gpu0_targets); ++i) {
      CHECK(agx_ioto_load_target_encoding(gpu0_targets[i]) ==
            AGX_IOTO_LOAD_ENCODING_GPU0);
   }
   for (size_t i = 0; i < ARRAY_SIZE(gpu1_targets); ++i) {
      CHECK(agx_ioto_load_target_encoding(gpu1_targets[i]) ==
            AGX_IOTO_LOAD_ENCODING_GPU1);
   }
   CHECK(agx_ioto_load_target_encoding(AGX_CHIP_G14G) ==
         AGX_IOTO_LOAD_ENCODING_UNSUPPORTED);
   CHECK(agx_ioto_load_target_encoding(AGX_CHIP_G15P) ==
         AGX_IOTO_LOAD_ENCODING_UNSUPPORTED);
   return true;
}

static bool
test_ldimm_nop(void)
{
   uint8_t bytes[8], length;
   static const uint8_t long_witness[] = {
      0x0c, 0xf8, 0x02, 0x12, 0x18, 0x08, 0xa2, 0x01,
   };
   CHECK(
      agx_ioto_load_pack_ldimm(AGX_CHIP_G15G, 0, 0x12345678, bytes, &length));
   CHECK(length == sizeof(long_witness));
   CHECK(memcmp(bytes, long_witness, sizeof(long_witness)) == 0);
   CHECK(
      agx_ioto_load_pack_ldimm(AGX_CHIP_G17G, 0, 0x12345678, bytes, &length));
   CHECK(memcmp(bytes, long_witness, sizeof(long_witness)) == 0);
   CHECK(agx_ioto_load_pack_ldimm(AGX_CHIP_G15G, 0, 0x20, bytes, &length));
   CHECK(length == 2 && bytes[0] == 0x0c && bytes[1] == 0x20);
   CHECK(agx_ioto_load_pack_ldimm(AGX_CHIP_G17G, 0, 0x20, bytes, &length));
   CHECK(length == 2 && bytes[0] == 0x04 && bytes[1] == 0x20);
   CHECK(!agx_ioto_load_pack_ldimm(AGX_CHIP_G17G, 1, 0, bytes, &length));
   static const uint8_t scs_base[] = {
      0x4c, 0x80, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00,
   };
   CHECK(agx_ioto_load_pack_ldimm(AGX_CHIP_G15G, 8, 0x6000, bytes, &length));
   CHECK(length == sizeof(scs_base) &&
         memcmp(bytes, scs_base, sizeof(scs_base)) == 0);
   CHECK(agx_ioto_load_pack_ldimm(AGX_CHIP_G17G, 8, 0x6000, bytes, &length));
   CHECK(length == sizeof(scs_base) &&
         memcmp(bytes, scs_base, sizeof(scs_base)) == 0);

   uint8_t nop[2];
   agx_ioto_load_pack_nop(0x2a, nop);
   CHECK(nop[0] == 0x06 && nop[1] == 0xa8);
   agx_ioto_load_pack_nop(0, nop);
   CHECK(nop[0] == 0x06 && nop[1] == 0x00);
   return true;
}

static bool
test_absolute_fields(void)
{
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   const enum agx_chip representatives[] = {AGX_CHIP_G15G, AGX_CHIP_G17G};
   for (size_t i = 0; i < ARRAY_SIZE(representatives); ++i) {
      struct fixture f;
      CHECK(fixture_init(&f, representatives[i], 0, false, true));
      struct agx_ioto_load_absolute load = {
         .native_slot = 7,
         .count_dwords = 2,
         .address = 0x6000,
         .lane_mask = 0xf,
         .cprog_dest_half = 40,
      };
      struct agx_ioto_load_allocation allocation;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f),
                                   &allocation));
      CHECK(allocation.temp_half == 0 && allocation.reserved_dwords == 4);
      CHECK(f.core.loads[0].data.half == 4 && f.core.loads[0].data.type == 3 &&
            f.core.loads[0].data.value == 1 && f.core.loads[0].base.half == 0 &&
            f.core.loads[0].base.type == 4 && f.core.loads[0].base.value == 8 &&
            f.core.loads[0].byte_offset == 0 &&
            f.core.loads[0].native_slot_half == 14 &&
            f.core.loads[0].lane_mask == 0xf &&
            f.core.loads[0].cprog_dest_half == 40);

      /* A second load near the first one shares its base without reserving a
       * dead 2-dword base slot. */
      const size_t length = f.core.sink.length;
      load.address += 0x124;
      load.cprog_dest_half = 44;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f),
                                   &allocation));
      CHECK(f.core.sink.length == length && f.core.load_count == 2);
      CHECK(allocation.temp_half == 8 && allocation.reserved_dwords == 2);
      CHECK(f.core.loads[1].data.half == 8 && f.core.loads[1].base.half == 0 &&
            f.core.loads[1].byte_offset == 0x124);

      /* A lane past the last dword is refused and changes nothing. */
      const uint8_t current = f.core.current_gpr_dwords;
      load.lane_mask = 0x80;
      CHECK(!agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f),
                                    &allocation));
      CHECK(allocation.temp_half == 0 && allocation.reserved_dwords == 0 &&
            !allocation.fast_path);
      CHECK(f.core.sink.length == length && f.core.load_count == 2 &&
            f.core.current_gpr_dwords == current);
   }
   return true;
}

static bool
test_allocator_boundaries(void)
{
   struct fixture f;
   struct agx_ioto_load_allocation a;
   CHECK(fixture_init(&f, AGX_CHIP_G15G, 0, false, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 2, 40, 0xf, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(a.temp_half == 0 && a.reserved_dwords == 2 &&
         f.core.current_gpr_dwords == 2);
   CHECK(fixture_init(&f, AGX_CHIP_G15G, 0, false, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 96, 0, 0, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(f.core.current_gpr_dwords == 96);
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 2, 0, 0, &a) ==
         AGX_IOTO_LOAD_ALLOC_NEEDS_ROUND);
   CHECK(f.core.current_gpr_dwords == 96);
   CHECK(fixture_init(&f, AGX_CHIP_G15G, 0, false, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 97, 0, 0, &a) ==
         AGX_IOTO_LOAD_ALLOC_INVALID);

   CHECK(fixture_init(&f, AGX_CHIP_G17G, 0, false, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 126, 0, 0, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(f.core.current_gpr_dwords == 126);
   CHECK(fixture_init(&f, AGX_CHIP_G17G, 0, false, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 127, 0, 0, &a) ==
         AGX_IOTO_LOAD_ALLOC_INVALID);
   return true;
}

static bool
test_fast_path(void)
{
   struct fixture f;
   struct agx_ioto_load_allocation a;
   CHECK(fixture_init(&f, AGX_CHIP_G17G, 7, true, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 2, 40, 0xf, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(a.fast_path && a.temp_half == 40 && f.core.current_gpr_dwords == 7);
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 2, 40, 0x7, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(!a.fast_path && a.temp_half == 14 && f.core.current_gpr_dwords == 9);
   CHECK(fixture_init(&f, AGX_CHIP_G17G, 0, true, false));
   CHECK(agx_ioto_load_allocator_reserve(&f.core, 2, 146, 0xf, &a) ==
         AGX_IOTO_LOAD_ALLOC_OK);
   CHECK(!a.fast_path);
   return true;
}

static bool
queue_absolute(struct fixture *f, const struct agx_ioto_load_emit_ops *emit,
               uint64_t address, uint16_t dest)
{
   const struct agx_ioto_load_absolute load = {
      .native_slot = 3,
      .count_dwords = 2,
      .address = address,
      .lane_mask = 0xf,
      .cprog_dest_half = dest,
   };
   struct agx_ioto_load_allocation allocation;
   return agx_ioto_load_absolute(&f->core, &load, emit, workspace(f),
                                 &allocation);
}

static bool
test_cache_and_rollback(void)
{
   struct fixture f;
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   CHECK(fixture_init(&f, AGX_CHIP_G17G, 0, false, false));
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x123456789abc0000), 40));
   const size_t first_length = f.core.sink.length;
   CHECK(first_length == 16 && f.core.cache_count == 1 &&
         f.core.load_count == 1);
   CHECK(f.core.loads[0].byte_offset == 0);
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x123456789abc7fff), 44));
   CHECK(f.core.sink.length == first_length && f.core.cache_count == 1);
   CHECK(f.core.loads[1].byte_offset == 32767);
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x123456789abc8000), 48));
   CHECK(f.core.sink.length == first_length + 16 && f.core.cache_count == 2);
   CHECK(f.core.loads[2].byte_offset == 0);

   struct fixture full;
   CHECK(fixture_init(&full, AGX_CHIP_G17G, 0, false, false));
   full.core.cache_capacity = 1;
   CHECK(queue_absolute(&full, &emit, UINT64_C(0x10000), 40));
   const size_t full_length = full.core.sink.length;
   const size_t full_loads = full.core.load_count;
   const uint8_t full_current = full.core.current_gpr_dwords;
   CHECK(!queue_absolute(&full, &emit, UINT64_C(0x20000), 44));
   CHECK(full.core.sink.length == full_length &&
         full.core.load_count == full_loads && full.core.cache_count == 1 &&
         full.core.current_gpr_dwords == full_current);

   struct fixture small;
   CHECK(fixture_init(&small, AGX_CHIP_G17G, 0, false, false));
   small.core.sink.capacity = 15;
   memset(small.bytes, 0xa5, sizeof(small.bytes));
   CHECK(!queue_absolute(&small, &emit, UINT64_C(0x123456789abc0000), 40));
   CHECK(small.core.sink.length == 0 && small.core.cache_count == 0 &&
         small.core.load_count == 0 && small.core.current_gpr_dwords == 0);
   return true;
}

static bool
test_comparator(void)
{
   struct agx_ioto_inflight_load a = {
      .base = {10, 4, 8},
      .data = {20, 3, 1},
   };
   struct agx_ioto_inflight_load b = a;
   b.base.half = 12;
   CHECK(agx_ioto_load_compare(&a, &b) < 0);
   b = a;
   b.data.half = 18;
   CHECK(agx_ioto_load_compare(&a, &b) > 0);
   b = a;
   b.base.type = 5;
   CHECK(agx_ioto_load_compare(&a, &b) < 0);
   b = a;
   b.base.value = 9;
   CHECK(agx_ioto_load_compare(&a, &b) < 0);
   return true;
}

static bool
test_two_phase_and_nops(void)
{
   struct fixture f;
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   CHECK(fixture_init(&f, AGX_CHIP_G15G, 0, false, true));
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x20000), 40));
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x10000), 44));
   /* Exercise the native tuple comparator, independent of queue order. */
   f.core.loads[0].base.half = 8;
   f.core.loads[1].base.half = 4;
   const size_t ldimms = f.core.sink.length;
   CHECK(agx_ioto_load_finish_round(&f.core, false, &emit, workspace(&f)));
   CHECK(ctx.loads == 2 && ctx.order[0] == 1 && ctx.order[1] == 0);
   CHECK(f.core.load_count == 2 && f.core.loads[0].processed &&
         f.core.loads[1].processed);
   const size_t after_loads = f.core.sink.length;
   CHECK(after_loads == ldimms + 2 * sizeof(gpu0_lddev14));
   CHECK(agx_ioto_load_finish_round(&f.core, false, &emit, workspace(&f)));
   CHECK(f.core.sink.length == after_loads && ctx.loads == 2);
   CHECK(agx_ioto_load_finish_round(&f.core, true, &emit, workspace(&f)));
   CHECK(f.core.load_count == 0 && f.core.current_gpr_dwords == 0);
   CHECK(f.core.cache_count == 0);
   CHECK(f.bytes[after_loads + 0] == 0x06 && f.bytes[after_loads + 1] == 0x08);
   CHECK(f.bytes[after_loads + 2] == 0x06 && f.bytes[after_loads + 3] == 0x00);
   CHECK(ctx.copies == 4);
   return true;
}

static bool
test_finish_rollback(void)
{
   struct fixture f;
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   CHECK(fixture_init(&f, AGX_CHIP_G17G, 0, false, false));
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x10000), 40));
   const size_t old_length = f.core.sink.length;
   const uint8_t old_current = f.core.current_gpr_dwords;
   ctx.fail_copy = 2;
   CHECK(!agx_ioto_load_finish_round(&f.core, true, &emit, workspace(&f)));
   CHECK(f.core.sink.length == old_length && f.core.load_count == 1 &&
         f.core.current_gpr_dwords == old_current &&
         !f.core.loads[0].processed);

   memset(&ctx, 0, sizeof(ctx));
   emit = ops(&ctx);
   ctx.fail_load = 1;
   CHECK(!agx_ioto_load_finish_round(&f.core, false, &emit, workspace(&f)));
   CHECK(f.core.sink.length == old_length && !f.core.loads[0].processed);
   return true;
}

static bool
test_rollover(void)
{
   struct fixture f;
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   /* Each absolute load now reserves count+2 dwords: two for the 64-bit
    * base and count for the loaded data, which must not overlap.  Start
    * two dwords lower so this still exercises the rollover boundary
    * rather than the allocator's hard limit. */
   CHECK(fixture_init(&f, AGX_CHIP_G15G, 92, false, false));
   f.core.cache_capacity = 1;
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x10000), 40));
   CHECK(f.core.current_gpr_dwords == 96 && f.core.load_count == 1);
   const size_t first_length = f.core.sink.length;
   CHECK(f.core.cache_count == 1);
   CHECK(queue_absolute(&f, &emit, UINT64_C(0x10000), 44));
   CHECK(ctx.loads == 1 && ctx.copies == 2);
   CHECK(f.core.load_count == 1 && f.core.current_gpr_dwords == 96 &&
         f.core.cache_count == 1);
   /* The same address is re-materialized after complete-round cache clear. */
   CHECK(f.core.sink.length ==
         first_length + sizeof(gpu0_lddev14) + 2 * sizeof(gpu0_copy1) + 16);
   return true;
}

static bool
test_cache_hit_tight_gpr_packing(void)
{
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   const enum agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17G};
   for (size_t c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fixture f;
      struct agx_ioto_load_allocation a;
      CHECK(fixture_init(&f, chips[c], 0, false, false));

      /* First load misses: reserves 2 (base) + 1 (data) = 3 dwords. */
      struct agx_ioto_load_absolute load = {
         .native_slot = 0,
         .count_dwords = 1,
         .address = UINT64_C(0x2000100000),
         .lane_mask = 0x3,
         .cprog_dest_half = 0,
      };
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(a.temp_half == 0 && a.reserved_dwords == 3 &&
            f.core.current_gpr_dwords == 3 && f.core.loads[0].base.half == 0 &&
            f.core.loads[0].data.half == 4);

      /* Subsequent 1/2/3/4-dword hits reserve exact count_dwords with zero gap. */
      const uint8_t sizes[] = {1, 2, 3, 4};
      uint8_t expected_gpr = 3;
      const size_t sink_after_base = f.core.sink.length;
      for (size_t i = 0; i < ARRAY_SIZE(sizes); ++i) {
         load.address += 16;
         load.count_dwords = sizes[i];
         load.lane_mask = (uint8_t)((1u << (2u * sizes[i])) - 1u);
         load.native_slot = (uint32_t)(i + 1);
         CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
         CHECK(f.core.sink.length == sink_after_base);
         CHECK(a.temp_half == 2u * expected_gpr && a.reserved_dwords == sizes[i]);
         CHECK(f.core.loads[i + 1].base.half == 0 &&
               f.core.loads[i + 1].data.half == 2u * expected_gpr);
         expected_gpr += sizes[i];
         CHECK(f.core.current_gpr_dwords == expected_gpr);
      }

      /* A cache hit that still triggers round rollover becomes a post-rollover
       * miss and reserves count_dwords + 2 with disjoint base/data. */
      const uint8_t limit = chips[c] == AGX_CHIP_G15G ? 97 : 127;
      CHECK(fixture_init(&f, chips[c], (uint8_t)(limit - 6), false, false));
      load.address = UINT64_C(0x2000200000);
      load.count_dwords = 2;
      load.lane_mask = 0xf;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(f.core.current_gpr_dwords == limit - 2);
      /* 1-dword hit fits right up to limit - 1 without rolling over. */
      load.address += 8;
      load.count_dwords = 1;
      load.lane_mask = 0x3;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(f.core.completed_rounds == 0 &&
            f.core.current_gpr_dwords == limit - 1 &&
            f.core.loads[1].data.half == 2u * (limit - 2));
      /* Next 1-dword hit overflows (limit - 1 + 1 == limit): rolls over,
       * clears cache, re-materializes base + 1 dword data (3 dwords). */
      load.address += 4;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(f.core.completed_rounds == 1 && f.core.load_count == 1 &&
            a.reserved_dwords == 3 &&
            f.core.current_gpr_dwords == (uint8_t)(limit - 6 + 3) &&
            f.core.loads[0].base.half == a.temp_half &&
            f.core.loads[0].data.half == a.temp_half + 4u);

      /* Fixed base survives rollover and stays data-only (no dead base). */
      CHECK(fixture_init(&f, chips[c], (uint8_t)(limit - 4), false, false));
      CHECK(agx_ioto_load_core_set_fixed_base(&f.core, UINT64_C(0x2000300000),
                                              0));
      load.address = UINT64_C(0x2000300010);
      load.count_dwords = 2;
      load.lane_mask = 0xf;
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(f.core.completed_rounds == 0 && a.reserved_dwords == 2 &&
            f.core.loads[0].base.half == 0 &&
            f.core.loads[0].data.half == 2u * (limit - 4));
      /* Second fixed-base load overflows round -> rolls over, still hits
       * fixed_base, reserves only 2 dwords (NOT 4, which would fail!). */
      load.address = UINT64_C(0x2000300020);
      CHECK(agx_ioto_load_absolute(&f.core, &load, &emit, workspace(&f), &a));
      CHECK(f.core.completed_rounds == 1 && a.reserved_dwords == 2 &&
            f.core.loads[0].base.half == 0 &&
            f.core.loads[0].data.half == 2u * (limit - 4) &&
            f.core.loads[0].byte_offset == 0x20);
   }
   return true;
}

static bool
test_base_group_isolation(void)
{
   struct emit_context ctx = {0};
   struct agx_ioto_load_emit_ops emit = ops(&ctx);
   static const enum agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17G};
   for (size_t c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fixture f;
      struct agx_ioto_load_allocation a;
      CHECK(fixture_init(&f, chips[c], 0, false, false));

      /* Nearby addresses in different base_groups must materialize separate
       * base registers, whereas a later load in the same base_group reuses
       * its group's cached base with a positive byte_offset. */
      struct agx_ioto_load_absolute l0 = {
         .native_slot = 0,
         .count_dwords = 2,
         .address = UINT64_C(0x2000400000),
         .lane_mask = 0xf,
         .base_group = 1,
      };
      struct agx_ioto_load_absolute l1 = {
         .native_slot = 4,
         .count_dwords = 2,
         .address = UINT64_C(0x2000400040),
         .lane_mask = 0xf,
         .base_group = 2,
      };
      struct agx_ioto_load_absolute l2 = {
         .native_slot = 8,
         .count_dwords = 2,
         .address = UINT64_C(0x2000400080),
         .lane_mask = 0xf,
         .base_group = 1,
      };
      struct agx_ioto_load_absolute l3 = {
         .native_slot = 12,
         .count_dwords = 2,
         .address = UINT64_C(0x20004000c0),
         .lane_mask = 0xf,
         .base_group = 2,
      };
      CHECK(agx_ioto_load_absolute(&f.core, &l0, &emit, workspace(&f), &a));
      CHECK(agx_ioto_load_absolute(&f.core, &l1, &emit, workspace(&f), &a));
      CHECK(agx_ioto_load_absolute(&f.core, &l2, &emit, workspace(&f), &a));
      CHECK(agx_ioto_load_absolute(&f.core, &l3, &emit, workspace(&f), &a));
      CHECK(f.core.load_count == 4 && f.core.cache_count == 2);
      CHECK(f.core.loads[0].base.half != f.core.loads[1].base.half);
      CHECK(f.core.loads[0].byte_offset == 0 &&
            f.core.loads[1].byte_offset == 0);
      CHECK(f.core.loads[2].base.half == f.core.loads[0].base.half &&
            f.core.loads[2].byte_offset == 0x80);
      CHECK(f.core.loads[3].base.half == f.core.loads[1].base.half &&
            f.core.loads[3].byte_offset == 0x80);

      /* Non-zero base_group must never alias a group-0 fixed_base, neither
       * before nor after a round rollover. */
      const uint8_t limit = chips[c] == AGX_CHIP_G15G ? 97 : 127;
      CHECK(fixture_init(&f, chips[c], (uint8_t)(limit - 6), false, false));
      CHECK(agx_ioto_load_core_set_fixed_base(&f.core, UINT64_C(0x2000400000),
                                              0));
      struct agx_ioto_load_absolute l_nz = {
         .native_slot = 0,
         .count_dwords = 2,
         .address = UINT64_C(0x2000400010),
         .lane_mask = 0xf,
         .base_group = 3,
      };
      CHECK(agx_ioto_load_absolute(&f.core, &l_nz, &emit, workspace(&f), &a));
      CHECK(f.core.loads[0].base.half != 0 &&
            f.core.loads[0].byte_offset == 0 && a.reserved_dwords == 4);
      /* Force rollover: second load in base_group=3 must still materialize
       * its own base instead of hitting fixed_base. */
      l_nz.address = UINT64_C(0x2000400020);
      CHECK(agx_ioto_load_absolute(&f.core, &l_nz, &emit, workspace(&f), &a));
      CHECK(f.core.completed_rounds == 1 && f.core.loads[0].base.half != 0 &&
            f.core.loads[0].byte_offset == 0 && a.reserved_dwords == 4);
   }
   return true;
}

static bool
test_cohort_parity(void)
{
   uint8_t reference[8];
   uint8_t reference_length = 0;
   for (size_t i = 0; i < ARRAY_SIZE(gpu0_targets); ++i) {
      uint8_t bytes[8], length;
      CHECK(agx_ioto_load_pack_ldimm(gpu0_targets[i], 0, 42, bytes, &length));
      if (i == 0) {
         memcpy(reference, bytes, length);
         reference_length = length;
      } else {
         CHECK(length == reference_length &&
               memcmp(bytes, reference, length) == 0);
      }
   }
   for (size_t i = 0; i < ARRAY_SIZE(gpu1_targets); ++i) {
      uint8_t bytes[8], length;
      CHECK(agx_ioto_load_pack_ldimm(gpu1_targets[i], 0, 42, bytes, &length));
      if (i == 0) {
         memcpy(reference, bytes, length);
         reference_length = length;
      } else {
         CHECK(length == reference_length &&
               memcmp(bytes, reference, length) == 0);
      }
   }
   return true;
}

int
main(void)
{
   if (!test_targets() || !test_ldimm_nop() || !test_allocator_boundaries() ||
       !test_fast_path() || !test_absolute_fields() ||
       !test_cache_and_rollback() || !test_comparator() ||
       !test_two_phase_and_nops() || !test_finish_rollback() ||
       !test_rollover() || !test_cache_hit_tight_gpr_packing() ||
       !test_base_group_isolation() || !test_cohort_parity())
      return 1;

   printf("agx_ioto_load_core: %u checks passed\n", checks);
   return 0;
}
