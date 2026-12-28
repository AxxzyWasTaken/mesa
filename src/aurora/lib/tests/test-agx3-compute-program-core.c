/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "../agx3_compute_program_core.h"
#include "aurora/genxml/agx3_cmdstream.h"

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

static const enum agx_chip targets[] = {
   AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G15D,
   AGX_CHIP_G16G, AGX_CHIP_G16S, AGX_CHIP_G16C, AGX_CHIP_G17P,
   AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
};

static bool
bytes_are(const void *data, size_t size, uint8_t value)
{
   const uint8_t *bytes = data;
   for (size_t i = 0; i < size; ++i) {
      if (bytes[i] != value)
         return false;
   }
   return true;
}

/* The stream decoder checks every direct launch with
 * agx3_cdm_direct_launch_unpack(). Read back what the matching packer wrote. */
static struct agx3_cdm_direct_launch_info
make_launch(enum agx_chip chip)
{
   struct agx3_cdm_direct_launch_info launch = {
      .chip = chip,
      .pipeline = UINT64_C(0x123456789a80),
      .dimensions = 3,
      .global_size = {28, 40, 54},
      .local_size = {4, 5, 6},
   };
   const struct agx3_cdm_direct_template_sources sources = {
      .ti_spill_bytes = 0x345,
      .ti_largest_ipr_bytes = 0x124,
      .ray_traversal_depth_nonzero = true,
   };
   agx3_cdm_direct_template_build_from_sources(&sources,
                                               &launch.template_words);
   return launch;
}

static bool
test_direct_launch_round_trip(void)
{
   for (size_t i = 0; i < ARRAY_SIZE(targets); ++i) {
      const struct agx3_cdm_direct_launch_info launch = make_launch(targets[i]);
      CHECK(launch.template_words.word1 != 0);
      uint8_t packed[AGX3_CDM_DIRECT_LAUNCH_SIZE];
      CHECK(agx3_cdm_direct_launch_pack(&launch, packed));

      struct agx3_cdm_direct_launch_info decoded;
      CHECK(agx3_cdm_direct_launch_unpack(targets[i], packed, sizeof(packed),
                                          &decoded));
      CHECK(decoded.pipeline == launch.pipeline);
      CHECK(decoded.global_size[0] == 28 && decoded.global_size[1] == 40 &&
            decoded.global_size[2] == 54);
      CHECK(decoded.local_size[0] == 4 && decoded.local_size[1] == 5 &&
            decoded.local_size[2] == 6);
      CHECK(decoded.dimensions == 3);
      CHECK(memcmp(&decoded.template_words, &launch.template_words,
                   sizeof(launch.template_words)) == 0);
   }

   return true;
}

static bool
test_direct_launch_one_dimension(void)
{
   struct agx3_cdm_direct_launch_info launch = make_launch(AGX_CHIP_G17P);
   launch.dimensions = 1;
   launch.global_size[0] = 257;
   launch.global_size[1] = launch.global_size[2] = 1;
   launch.local_size[0] = 32;
   launch.local_size[1] = launch.local_size[2] = 1;
   uint8_t packed[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   CHECK(agx3_cdm_direct_launch_pack(&launch, packed));

   struct agx3_cdm_direct_launch_info decoded;
   CHECK(agx3_cdm_direct_launch_unpack(AGX_CHIP_G17P, packed, sizeof(packed),
                                       &decoded));
   struct agx3_cdm_direct_template_fields fields;
   CHECK(agx3_cdm_direct_template_decode(&decoded.template_words, &fields));
   CHECK(!fields.subkernel_x_target_workitems);
   CHECK(fields.ray_traversal_depth_nonzero);
   CHECK(decoded.pipeline == launch.pipeline);
   CHECK(decoded.global_size[0] == 257 && decoded.global_size[1] == 1 &&
         decoded.global_size[2] == 1);
   return true;
}

static bool
direct_launch_fails_cleared(const struct agx3_cdm_direct_launch_info *launch)
{
   uint8_t packed[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   memset(packed, 0xa5, sizeof(packed));
   CHECK(!agx3_cdm_direct_launch_pack(launch, packed));
   CHECK(bytes_are(packed, sizeof(packed), 0));
   return true;
}

static bool
test_direct_launch_fail_closed(void)
{
   struct agx3_cdm_direct_launch_info launch = make_launch(AGX_CHIP_G17P);
   CHECK(!agx3_cdm_direct_launch_pack(&launch, NULL));
   CHECK(direct_launch_fails_cleared(NULL));

   launch.local_size[0] = 0x800;
   CHECK(direct_launch_fails_cleared(&launch));

   launch = make_launch(AGX_CHIP_G17P);
   launch.g15x_has_multiple_agcs = true;
   CHECK(direct_launch_fails_cleared(&launch));

   launch = make_launch(AGX_CHIP_G17P);
   launch.pipeline |= 1;
   CHECK(direct_launch_fails_cleared(&launch));

   launch = make_launch(AGX_CHIP_G14X);
   CHECK(direct_launch_fails_cleared(&launch));
   return true;
}

/* G15 (M3): legacy firmware (RTKit 2419) parses the older launch layout,
 * which has no room for template word 1, so a launch carrying
 * thread-invariant spill is refused there. With the spill-carrying launch
 * (agx_dev_g15_spill_launch()) the device sets g15_hal200_launch and the
 * launch takes the HAL200 layout, packing the same bytes as G16G's. */
static bool
test_g15_hal200_launch(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G15G,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program program;
   CHECK(agx3_g17p_native_compute_program_bind(&desc, &program));
   CHECK(!program.g15_hal200_launch);

   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {96, 4, 1},
      .local_size = {32, 2, 1},
      .dimensions = 2,
   };
   uint8_t data[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];

   /* Legacy layout, no spill: word 3 is the bare control 0x40. */
   struct agx3_compute_dispatch_sink sink = {
      .data = data, .capacity = sizeof(data), .length = 0,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(&program, &grid, &sink));
   CHECK(data[12] == 0x40 && data[13] == 0 && data[14] == 0 && data[15] == 0);

   /* A launch that reserves thread-invariant spill (template word 1), as a
    * resource-info query's does. On legacy firmware: refused, sink
    * untouched. */
   struct agx3_cdm_direct_template_sources spill_sources;
   CHECK(agx3_cdm_direct_template_sources_compute(true, false, false,
                                                   &spill_sources));
   struct agx3_g17p_native_compute_program_desc spill_desc = desc;
   spill_desc.launch_sources = spill_sources;
   struct agx3_compute_program spill;
   CHECK(agx3_g17p_native_compute_program_bind(&spill_desc, &spill));
   CHECK(spill.launch_template.word1 != 0);
   sink.length = 0;
   CHECK(!agx3_g17p_native_compute_dispatch_append(&spill, &grid, &sink));
   CHECK(sink.length == 0);

   /* Spill with the spill-carrying launch: the HAL200 layout carries word 1. */
   spill.g15_hal200_launch = true;
   CHECK(agx3_g17p_native_compute_dispatch_append(&spill, &grid, &sink));
   CHECK(sink.length == AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   /* Word 1: template word 1 with program_va[47:38] in bits 22..31; word 2:
    * program_va >> 6; word 3: 0x40000000 | program_va[47:40]. */
   const uint32_t word1 = agx3_cmdstream_load_le32(data + 4);
   CHECK(word1 == ((uint32_t)((desc.program_va >> 38) & 0x3ff) << 22 |
                   spill.launch_template.word1));
   CHECK(agx3_cmdstream_load_le32(data + 8) ==
         (uint32_t)(desc.program_va >> 6));
   CHECK(agx3_cmdstream_load_le32(data + 12) ==
         (UINT32_C(0x40000000) | (uint32_t)((desc.program_va >> 40) & 0xff)));
   CHECK(agx3_cmdstream_load_le32(data + 16) == 96 &&
         agx3_cmdstream_load_le32(data + 20) == 4 &&
         agx3_cmdstream_load_le32(data + 28) == 32);

   /* G16G with the same program packs the same bytes. */
   struct agx3_compute_program g16g = spill;
   g16g.chip = AGX_CHIP_G16G;
   g16g.g15_hal200_launch = false;
   uint8_t g16g_data[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
   struct agx3_compute_dispatch_sink g16g_sink = {
      .data = g16g_data, .capacity = sizeof(g16g_data), .length = 0,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(&g16g, &grid, &g16g_sink));
   CHECK(memcmp(data, g16g_data, AGX3_CDM_DIRECT_LAUNCH_SIZE) == 0);

   /* Indirect dispatch: its geometry helper is a direct launch and must take
    * the same layout. A helper that reserves spill is refused on legacy
    * firmware and packs the HAL200 bytes with the flag. */
   const struct agx3_g17p_native_indirect_dispatch indirect = {
      .helper_program = &spill,
      .geometry_va = UINT64_C(0x1000020000),
   };
   struct agx3_compute_program legacy_helper = spill;
   legacy_helper.g15_hal200_launch = false;
   const struct agx3_g17p_native_indirect_dispatch legacy_indirect = {
      .helper_program = &legacy_helper,
      .geometry_va = indirect.geometry_va,
   };
   uint8_t ind[AGX3_NATIVE_INDIRECT_COMPUTE_DISPATCH_MAX_SIZE];
   struct agx3_compute_dispatch_sink ind_sink = {
      .data = ind, .capacity = sizeof(ind), .length = 0,
   };
   CHECK(!agx3_g17p_native_indirect_compute_dispatch_append(
      &program, &legacy_indirect, &ind_sink));
   CHECK(ind_sink.length == 0);
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &program, &indirect, &ind_sink));
   CHECK(ind_sink.length ==
         agx3_native_indirect_compute_dispatch_size(AGX_CHIP_G15G));
   /* The helper's launch is the first record: the same HAL200 words. */
   CHECK(agx3_cmdstream_load_le32(ind + 4) == word1);
   CHECK(agx3_cmdstream_load_le32(ind + 12) ==
         (UINT32_C(0x40000000) | (uint32_t)((desc.program_va >> 40) & 0xff)));

   /* Without spill, the legacy helper keeps the legacy layout (word 3 is the
    * bare control 0x40). */
   struct agx3_compute_program plain_helper = program;
   const struct agx3_g17p_native_indirect_dispatch plain_indirect = {
      .helper_program = &plain_helper,
      .geometry_va = indirect.geometry_va,
   };
   ind_sink.length = 0;
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &program, &plain_indirect, &ind_sink));
   CHECK(agx3_cmdstream_load_le32(ind + 12) == UINT32_C(0x40));
   return true;
}

/* Verify that G15 with the HAL200-layout spill-carrying launch
 * (agx_dev_g15_spill_launch()) matches the exact 11-word single-kick
 * vkCmdTraceRays* template/select transform across 1D/2D/3D and partial-edge
 * grids, while legacy G15 firmware keeps bit 19 set on 1D grids (justifying
 * gating single-kick on agx_dev_g15_spill_launch()). */
static bool
test_g15_hal200_single_kick_launch(void)
{
   static const enum agx_chip g15_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
   };
   static const uint32_t dims[][3] = {
      {1, 1, 1}, {31, 1, 1}, {32, 1, 1}, {33, 1, 1}, {64, 1, 7},
      {1, 2, 1}, {7, 2, 1}, {8, 2, 1}, {9, 2, 1}, {9, 2, 2},
      {1, 4, 1}, {7, 4, 1}, {8, 4, 1}, {9, 4, 1}, {9, 4, 2},
      {1, 5, 1}, {7, 5, 1}, {8, 5, 1}, {9, 5, 1}, {9, 5, 2},
      {1920, 1080, 1},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(g15_chips); ++c) {
      const enum agx_chip chip = g15_chips[c];
      CHECK(agx_chip_has_record(chip, AGX_RECORD_CDM_STREAM_LINK));
      CHECK(agx3_cdm_barrier_flags_grounded(chip, 5));

      for (unsigned spill = 0; spill < 2; ++spill) {
         struct agx3_cdm_direct_template_sources sources;
         CHECK(agx3_cdm_direct_template_sources_compute(spill != 0, false, false,
                                                        &sources));
         const struct agx3_g17p_native_compute_program_desc desc = {
            .chip = chip,
            .program_va = UINT64_C(0x100000b0000),
            .shader_va = UINT64_C(0x10000000100),
            .launch_sources = sources,
         };
         struct agx3_compute_program program;
         CHECK(agx3_g17p_native_compute_program_bind(&desc, &program));
         program.g15_hal200_launch = true;

         const struct agx3_compute_direct_grid tmpl_grid = {
            .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
            .size = {32, 2, 2},
            .local_size = {32, 1, 1},
            .dimensions = 3,
         };
         uint32_t tmpl[11];
         struct agx3_compute_dispatch_sink sink = {
            .data = (uint8_t *)tmpl,
            .capacity = sizeof(tmpl),
            .length = 0,
         };
         CHECK(agx3_g17p_native_compute_dispatch_append_with_barrier(
            &program, &tmpl_grid, 0, &sink));
         CHECK(sink.length == sizeof(tmpl));

         for (unsigned i = 0; i < ARRAY_SIZE(dims); ++i) {
            const uint32_t w = dims[i][0], h = dims[i][1], d = dims[i][2];
            const uint32_t groups_x = h > 1 ? ((w >> 3) + ((w & 7) ? 1 : 0))
                                            : ((w >> 5) + ((w & 31) ? 1 : 0));
            const uint32_t groups_y = h > 1 ? ((h >> 2) + ((h & 3) ? 1 : 0)) : h;

            uint32_t model[11];
            memcpy(model, tmpl, sizeof(model));
            if (groups_y < 2 && d < 2)
               model[0] &= UINT32_C(0xfff1ffff);
            model[4] = groups_x << 5;
            model[5] = groups_y;
            model[6] = d;

            const struct agx3_compute_direct_grid grid = {
               .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
               .size = {groups_x * 32, groups_y, d},
               .local_size = {32, 1, 1},
               .dimensions = d != 1 ? 3 : groups_y != 1 ? 2 : 1,
            };
            uint32_t host[11];
            struct agx3_compute_dispatch_sink host_sink = {
               .data = (uint8_t *)host,
               .capacity = sizeof(host),
               .length = 0,
            };
            CHECK(agx3_g17p_native_compute_dispatch_append_with_barrier(
               &program, &grid, 0, &host_sink));
            CHECK(host_sink.length == sizeof(host));
            CHECK(memcmp(model, host, sizeof(host)) == 0);
         }

         /* Legacy G15 without spill-launch keeps word 0 unchanged on 1D grids. */
         if (!spill) {
            struct agx3_compute_program legacy = program;
            legacy.g15_hal200_launch = false;
            const struct agx3_compute_direct_grid grid_1d = {
               .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
               .size = {32, 1, 1},
               .local_size = {32, 1, 1},
               .dimensions = 1,
            };
            uint32_t legacy_1d[11];
            struct agx3_compute_dispatch_sink legacy_sink = {
               .data = (uint8_t *)legacy_1d,
               .capacity = sizeof(legacy_1d),
               .length = 0,
            };
            CHECK(agx3_g17p_native_compute_dispatch_append_with_barrier(
               &legacy, &grid_1d, 0, &legacy_sink));
            CHECK(legacy_sink.length == sizeof(legacy_1d));
            CHECK(legacy_1d[0] == tmpl[0]);
            CHECK((legacy_1d[0] & UINT32_C(0x000e0000)) != 0);
         }
      }
   }

   return true;
}

static bool
test_g17p_native_compute_join(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(true, false, false,
                                                   &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program program;
   CHECK(agx3_g17p_native_compute_program_bind(&desc, &program));
   CHECK(program.chip == AGX_CHIP_G17P);
   CHECK(program.program_va == desc.program_va);
   CHECK(program.shader_va == desc.shader_va);
   CHECK(program.g17p_native_compute_live_bound);

   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {96, 4, 1},
      .local_size = {32, 2, 1},
      .dimensions = 2,
   };
   static const uint8_t expected[] = {
      0x00, 0x00, 0x08, 0x00, 0x40, 0x00, 0x00, 0x01,
      0x00, 0x2c, 0x00, 0x00, 0x01, 0x00, 0x00, 0x40,
      0x60, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
      0x01, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00,
      0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x60, 0x01, 0x00, 0x60,
   };
   uint8_t dispatch[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE + 2];
   memset(dispatch, 0xa5, sizeof(dispatch));
   struct agx3_compute_dispatch_sink sink = {
      .data = dispatch,
      .capacity = sizeof(dispatch),
      .length = 1,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(&program, &grid, &sink));
   CHECK(sink.length == 1 + sizeof(expected));
   CHECK(dispatch[0] == 0xa5 && dispatch[sink.length] == 0xa5);
   CHECK(memcmp(dispatch + 1, expected, sizeof(expected)) == 0);

   uint8_t strong_dispatch[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE + 2];
   memset(strong_dispatch, 0xa5, sizeof(strong_dispatch));
   struct agx3_compute_dispatch_sink strong_sink = {
      .data = strong_dispatch,
      .capacity = sizeof(strong_dispatch),
      .length = 1,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append_with_barrier(
      &program, &grid, 0x5, &strong_sink));
   CHECK(strong_sink.length == 1 + sizeof(expected));
   CHECK(memcmp(strong_dispatch + 1, expected,
                AGX3_CDM_DIRECT_LAUNCH_SIZE) == 0);
   static const uint8_t strong_barrier[4] = {
      0x60, 0x15, 0x00, 0x60,
   };
   CHECK(memcmp(strong_dispatch + 1 + AGX3_CDM_DIRECT_LAUNCH_SIZE,
                strong_barrier, sizeof(strong_barrier)) == 0);
   const size_t strong_length = strong_sink.length;
   CHECK(!agx3_g17p_native_compute_dispatch_append_with_barrier(
      &program, &grid, 0x10, &strong_sink));
   CHECK(strong_sink.length == strong_length);

   struct agx3_cdm_direct_template_sources indirect_sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &indirect_sources));
   struct agx3_g17p_native_compute_program_desc indirect_program_desc = desc;
   indirect_program_desc.launch_sources = indirect_sources;
   struct agx3_compute_program indirect_program;
   CHECK(agx3_g17p_native_compute_program_bind(&indirect_program_desc,
                                                &indirect_program));

   struct agx3_compute_program helper_program = indirect_program;
   helper_program.program_va = UINT64_C(0x100000b0100);
   helper_program.launch_template.word1 = 0x88;
   const struct agx3_g17p_native_indirect_dispatch indirect = {
      .helper_program = &helper_program,
      .geometry_va = UINT64_C(0x100001014c0),
   };
   /* The direct record names the helper and its own resource template.
    * The compact record names the application, in mode 2, and its geometry. */
   static const uint8_t expected_indirect[] = {
      0x00, 0x00, 0x00, 0x00, 0x88, 0x00, 0x00, 0x01,
      0x04, 0x2c, 0x00, 0x00, 0x01, 0x00, 0x00, 0x40,
      0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x60, 0x01, 0x00, 0x60,
      0x00, 0x00, 0x08, 0x10, 0x00, 0x00, 0x00, 0x01,
      0x00, 0x2c, 0x00, 0x00, 0x01, 0x00, 0x00, 0x40,
      0x00, 0x01, 0x00, 0x00, 0xc0, 0x14, 0x10, 0x00,
      0x60, 0x01, 0x00, 0x60,
   };
   uint8_t indirect_bytes[sizeof(expected_indirect) + 2];
   memset(indirect_bytes, 0x4d, sizeof(indirect_bytes));
   struct agx3_compute_dispatch_sink indirect_sink = {
      .data = indirect_bytes,
      .capacity = sizeof(indirect_bytes),
      .length = 1,
   };
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &indirect_program, &indirect, &indirect_sink));
   CHECK(indirect_sink.length == 1 + sizeof(expected_indirect));
   CHECK(indirect_bytes[0] == 0x4d &&
         indirect_bytes[indirect_sink.length] == 0x4d);
   CHECK(memcmp(indirect_bytes + 1, expected_indirect,
                sizeof(expected_indirect)) == 0);

   const uint8_t indirect_before[sizeof(indirect_bytes)] = {
      [0 ... sizeof(indirect_bytes) - 1] = 0x4d,
   };
   struct agx3_g17p_native_indirect_dispatch bad_indirect = indirect;
   struct agx3_compute_program bad_helper = helper_program;
   bad_helper.program_va |= 1;
   bad_indirect.helper_program = &bad_helper;
   struct agx3_compute_dispatch_sink bad_indirect_sink = {
      .data = indirect_bytes,
      .capacity = sizeof(indirect_bytes),
   };
   memcpy(indirect_bytes, indirect_before, sizeof(indirect_bytes));
   CHECK(!agx3_g17p_native_indirect_compute_dispatch_append(
      &indirect_program, &bad_indirect, &bad_indirect_sink));
   CHECK(bad_indirect_sink.length == 0 &&
         memcmp(indirect_bytes, indirect_before, sizeof(indirect_bytes)) == 0);

   /* The standalone launch is byte-for-byte the tail of the coupled pair --
    * the same six words plus the same barrier -- so GL, whose grid producer
    * is already its own dispatch, gets the identical record without a helper
    * prefix it has no use for. */
   const uint8_t *expected_standalone =
      expected_indirect + sizeof(expected_indirect) -
      AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   uint8_t standalone_bytes[AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE + 2];
   memset(standalone_bytes, 0x4d, sizeof(standalone_bytes));
   struct agx3_compute_dispatch_sink standalone_sink = {
      .data = standalone_bytes,
      .capacity = sizeof(standalone_bytes),
      .length = 1,
   };
   CHECK(agx3_g17p_native_indirect_compute_launch_append(
      &indirect_program, indirect.geometry_va, 0, &standalone_sink));
   CHECK(standalone_sink.length == 1 + AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   CHECK(standalone_bytes[0] == 0x4d &&
         standalone_bytes[standalone_sink.length] == 0x4d);
   CHECK(memcmp(standalone_bytes + 1, expected_standalone,
                AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE) == 0);

   /* A caller-selected barrier reaches only the trailing barrier word. */
   uint8_t strong_standalone[AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE];
   struct agx3_compute_dispatch_sink strong_standalone_sink = {
      .data = strong_standalone,
      .capacity = sizeof(strong_standalone),
   };
   CHECK(agx3_g17p_native_indirect_compute_launch_append(
      &indirect_program, indirect.geometry_va, 5, &strong_standalone_sink));
   CHECK(strong_standalone_sink.length ==
         AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   CHECK(memcmp(strong_standalone, expected_standalone,
                AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE) == 0);
   CHECK(memcmp(strong_standalone + AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE,
                expected_standalone + AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE, 4) != 0);

   /* Bare indirect launch omits the trailing barrier word (24 bytes only). */
   uint8_t bare_bytes[AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE + 2];
   memset(bare_bytes, 0x4d, sizeof(bare_bytes));
   struct agx3_compute_dispatch_sink bare_sink = {
      .data = bare_bytes,
      .capacity = sizeof(bare_bytes),
      .length = 1,
   };
   CHECK(agx3_g17p_native_indirect_compute_launch_append_bare(
      &indirect_program, indirect.geometry_va, &bare_sink));
   CHECK(bare_sink.length == 1 + AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE);
   CHECK(bare_bytes[0] == 0x4d && bare_bytes[bare_sink.length] == 0x4d);
   CHECK(memcmp(bare_bytes + 1, expected_standalone,
                AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE) == 0);

   uint8_t bare_tight[AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE - 1];
   struct agx3_compute_dispatch_sink bare_tight_sink = {
      .data = bare_tight,
      .capacity = sizeof(bare_tight),
   };
   CHECK(!agx3_g17p_native_indirect_compute_launch_append_bare(
      &indirect_program, indirect.geometry_va, &bare_tight_sink));
   CHECK(bare_tight_sink.length == 0);

   /* Every refusal leaves the sink untouched: a misaligned or out-of-range
    * geometry address, a zero one, and a sink one byte short. */
   static const uint64_t bad_geometry[] = {
      0, UINT64_C(0x100001014c2), UINT64_C(1) << 48,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_geometry); ++i) {
      uint8_t rejected[AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE];
      memset(rejected, 0x4d, sizeof(rejected));
      struct agx3_compute_dispatch_sink rejected_sink = {
         .data = rejected,
         .capacity = sizeof(rejected),
      };
      CHECK(!agx3_g17p_native_indirect_compute_launch_append(
         &indirect_program, bad_geometry[i], 0, &rejected_sink));
      CHECK(rejected_sink.length == 0);
      for (unsigned b = 0; b < sizeof(rejected); ++b)
         CHECK(rejected[b] == 0x4d);
   }

   uint8_t tight[AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE - 1];
   struct agx3_compute_dispatch_sink tight_sink = {
      .data = tight,
      .capacity = sizeof(tight),
   };
   CHECK(!agx3_g17p_native_indirect_compute_launch_append(
      &indirect_program, indirect.geometry_va, 0, &tight_sink));
   CHECK(tight_sink.length == 0);

   uint8_t before[sizeof(dispatch)];
   memcpy(before, dispatch, sizeof(dispatch));
   struct agx3_compute_dispatch_sink failed = {
      .data = dispatch,
      .capacity = sizeof(dispatch),
   };
   struct agx3_compute_direct_grid invalid_grid = grid;
   invalid_grid.dimensions = 1;
   CHECK(!agx3_g17p_native_compute_dispatch_append(
      &program, &invalid_grid, &failed));
   CHECK(failed.length == 0 &&
         memcmp(dispatch, before, sizeof(dispatch)) == 0);
   invalid_grid = grid;
   invalid_grid.local_size[0] = 0;
   CHECK(!agx3_g17p_native_compute_dispatch_append(
      &program, &invalid_grid, &failed));
   CHECK(failed.length == 0 &&
         memcmp(dispatch, before, sizeof(dispatch)) == 0);
   /* 0x7ff is the largest local size. */
   invalid_grid.local_size[0] = 0x800;
   CHECK(!agx3_g17p_native_compute_dispatch_append(
      &program, &invalid_grid, &failed));
   CHECK(failed.length == 0 &&
         memcmp(dispatch, before, sizeof(dispatch)) == 0);

   const struct agx3_compute_program program_before = program;
   struct agx3_g17p_native_compute_program_desc invalid_desc = desc;
   invalid_desc.program_va |= 1;
   CHECK(!agx3_g17p_native_compute_program_bind(&invalid_desc, &program));
   CHECK(memcmp(&program, &program_before, sizeof(program)) == 0);
   /* More IPR bytes than the launch template can hold. */
   invalid_desc = desc;
   invalid_desc.launch_sources.ti_largest_ipr_bytes = UINT32_MAX;
   CHECK(!agx3_g17p_native_compute_program_bind(&invalid_desc, &program));
   CHECK(memcmp(&program, &program_before, sizeof(program)) == 0);
   return true;
}

/* Every witnessed G17P launch record was captured with a program VA that has
 * bit 40 set (0x100000a8000, 0x100000b0000), where word 1's `(va >> 38) << 22`
 * and word 3's `va[47:40]` BOTH evaluate to the same 2^40 contribution
 * (4 << 38 == 1 << 40).  Hard-coding either one therefore "reproduces" the
 * witness while injecting 2^40 into any bit-40-clear VA -- which is every
 * address in Mesa's USC window at 0x11xxxxxxxx.  Hardware proved this for
 * word 1 (program at 0x11fffac100 fetched from 0x111fffac100, FAULT_ADDR
 * 0x447ffeb04).  Pin BOTH fields as VA-derived against a USC-window VA:
 *
 *   word 1 bits 22..31 == program_va[47:38]  (derived, so 0 here)
 *   word at +8         == program_va >> 6    (truncated to 32 bits)
 *   word at +12        == 0x40000000 | program_va[47:40]  (so 0x40000000 here)
 *
 * and the same for the indirect record's pointer pair.  Under any OR of the
 * two overlapping high fields the reconstruction is then exactly the VA.
 */
static uint32_t
load_le32(const uint8_t *bytes)
{
   return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
          ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

/* The command-buffer prepared indirect path copies this pair verbatim at the
 * matching draw.  Pin that the pair encoder is exactly the ordinary helper
 * dispatch followed by the ordinary indirect-main launch, so preparation
 * cannot silently diverge from the authoritative live encoders. */
static bool
test_g17p_prepared_indirect_template_matches_encoder(void)
{
   struct agx3_cdm_direct_template_sources main_sources;
   struct agx3_cdm_direct_template_sources helper_sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &main_sources));
   CHECK(agx3_cdm_direct_template_sources_compute(true, false, false,
                                                   &helper_sources));

   const struct agx3_g17p_native_compute_program_desc main_desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x11ffff8000),
      .shader_va = UINT64_C(0x11ffff0000),
      .launch_sources = main_sources,
   };
   const struct agx3_g17p_native_compute_program_desc helper_desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x11fffe8000),
      .shader_va = UINT64_C(0x11fffe0000),
      .launch_sources = helper_sources,
   };
   struct agx3_compute_program main_program;
   struct agx3_compute_program helper_program;
   CHECK(agx3_g17p_native_compute_program_bind(&main_desc, &main_program));
   CHECK(agx3_g17p_native_compute_program_bind(&helper_desc,
                                                &helper_program));

   const uint64_t geometry_va = UINT64_C(0x1200004000);
   const struct agx3_g17p_native_indirect_dispatch indirect = {
      .helper_program = &helper_program,
      .geometry_va = geometry_va,
   };
   uint8_t prepared[AGX3_G17P_NATIVE_INDIRECT_COMPUTE_DISPATCH_SIZE];
   struct agx3_compute_dispatch_sink prepared_sink = {
      .data = prepared,
      .capacity = sizeof(prepared),
   };
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &main_program, &indirect, &prepared_sink));
   CHECK(prepared_sink.length == sizeof(prepared));

   uint8_t expected[sizeof(prepared)];
   struct agx3_compute_dispatch_sink expected_sink = {
      .data = expected,
      .capacity = sizeof(expected),
   };
   const struct agx3_compute_direct_grid helper_grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {1, 1, 1},
      .local_size = {1, 1, 1},
      .dimensions = 1,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(
      &helper_program, &helper_grid, &expected_sink));
   CHECK(agx3_g17p_native_indirect_compute_launch_append(
      &main_program, geometry_va, 0, &expected_sink));
   CHECK(expected_sink.length == sizeof(expected));
   CHECK(memcmp(prepared, expected, sizeof(prepared)) == 0);
   return true;
}

static bool
test_g17p_usc_window_va_is_encoded_without_constants(void)
{
   /* A real USC-window address: dev->shader_base is 0x1100000000 on T8140
    * (ALIGN_POT(2^36 + printf, 4 GiB)) and util_vma_heap allocates high, so
    * the first Ioto program BO lands just under shader_base + 4 GiB. */
   const uint64_t program_va = UINT64_C(0x11ffff8000);
   const uint64_t shader_va = UINT64_C(0x11ffff0000);

   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = program_va,
      .shader_va = shader_va,
      .launch_sources = sources,
   };
   struct agx3_compute_program program;
   CHECK(agx3_g17p_native_compute_program_bind(&desc, &program));

   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {64, 1, 1},
      .local_size = {32, 1, 1},
      .dimensions = 1,
   };
   uint8_t dispatch[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
   struct agx3_compute_dispatch_sink sink = {
      .data = dispatch,
      .capacity = sizeof(dispatch),
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(&program, &grid, &sink));

   /* bit 40 is clear, so the derived high field must be zero -- the old
    * hard-coded 0x01000000 would have injected 2^40 into the fetch. */
   CHECK((load_le32(dispatch + 4) >> 22) == 0);
   CHECK(load_le32(dispatch + 8) == (uint32_t)(program_va >> 6));
   CHECK(load_le32(dispatch + 12) == UINT32_C(0x40000000));

   /* The hardware reconstruction must land exactly on the program VA under
    * the OR of BOTH high fields -- word 1 bits 22..31 at bit 38 and word 3's
    * low byte at bit 40 -- because the witness cannot distinguish which of
    * them the hardware consumes. */
   const uint64_t reconstructed =
      ((uint64_t)(load_le32(dispatch + 4) >> 22) << 38) |
      ((uint64_t)load_le32(dispatch + 8) << 6) |
      ((uint64_t)(load_le32(dispatch + 12) & 0xff) << 40);
   CHECK(reconstructed == program_va);

   /* Indirect record: same two fields, plus the helper's pointer pair. */
   struct agx3_compute_program helper_program = program;
   helper_program.program_va = UINT64_C(0x11fffe8000);
   const struct agx3_g17p_native_indirect_dispatch indirect = {
      .helper_program = &helper_program,
      .geometry_va = UINT64_C(0x11fffe0000),
   };
   uint8_t indirect_bytes[AGX3_G17P_NATIVE_INDIRECT_COMPUTE_DISPATCH_SIZE];
   struct agx3_compute_dispatch_sink indirect_sink = {
      .data = indirect_bytes,
      .capacity = sizeof(indirect_bytes),
   };
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &program, &indirect, &indirect_sink));
   CHECK((load_le32(indirect_bytes + 4) >> 22) == 0);
   CHECK(load_le32(indirect_bytes + 8) == (uint32_t)(helper_program.program_va >> 6));
   CHECK(load_le32(indirect_bytes + 12) == UINT32_C(0x40000000));

   const uint8_t *main =
      indirect_bytes + AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   CHECK((load_le32(main + 4) >> 22) == 0);
   CHECK(load_le32(main + 8) == (uint32_t)(program_va >> 6));
   CHECK(load_le32(main + 12) == UINT32_C(0x40000000));
   return true;
}

static bool
test_g17g_native_compute_join(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   struct agx3_g17p_native_compute_program_desc desc = {
      .program_va = UINT64_C(0x10000090000),
      .shader_va = UINT64_C(0x100000003c0),
      .launch_sources = sources,
   };
   struct agx3_compute_program program;
   CHECK(agx3_g17g_native_compute_program_bind(&desc, &program));
   CHECK(program.chip == AGX_CHIP_G17G && program.g17g_native_compute_live_bound);
   CHECK(!program.g17p_native_compute_live_bound);
   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {1024, 1, 1}, .local_size = {64, 1, 1}, .dimensions = 1,
   };
   /* Captured M5 native add program, through its post-dispatch barrier.
    * The enclosing command stream supplies the final terminate record. */
   static const uint32_t expected[] = {
      0x00080000, 0x01000000, 0x00002400, 0x40000001,
      0x00000400, 1, 1, 0x40, 1, 1, 0x60000160,
   };
   uint8_t bytes[AGX3_G17G_NATIVE_COMPUTE_DISPATCH_SIZE + 2];
   memset(bytes, 0xa5, sizeof(bytes));
   struct agx3_compute_dispatch_sink sink = {
      .data = bytes, .capacity = sizeof(bytes), .length = 1,
   };
   CHECK(agx3_g17g_native_compute_dispatch_append(&program, &grid, 0, &sink));
   CHECK(sink.length == 1 + sizeof(expected));
   for (unsigned i = 0; i < sizeof(expected) / sizeof(expected[0]); i++)
      CHECK(load_le32(bytes + 1 + 4*i) == expected[i]);
   CHECK(bytes[0] == 0xa5 && bytes[sink.length] == 0xa5);
   sink.length = 0;
   CHECK(!agx3_g17p_native_compute_dispatch_append(&program, &grid, &sink));
   program.g17g_native_compute_live_bound = false;
   CHECK(!agx3_g17g_native_compute_dispatch_append(&program, &grid, 0, &sink));
   return true;
}

static bool
test_direct_launch_mode_bits_rejected(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x11ffff8000),
      .shader_va = UINT64_C(0x11ffff0000),
      .launch_sources = sources,
   };
   struct agx3_compute_program g17p, g17g, m5;
   CHECK(agx3_g17p_native_compute_program_bind(&desc, &g17p));
   CHECK(agx3_g17g_native_compute_program_bind(&desc, &g17g));
   CHECK(agx3_m5_native_compute_program_bind(AGX_CHIP_G17S, &desc, &m5));

   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {64, 4, 1},
      .local_size = {32, 2, 1},
      .dimensions = 2,
   };

   static const uint32_t bad_modes[] = {
      UINT32_C(1) << 27,
      UINT32_C(2) << 27,
      UINT32_C(3) << 27,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_modes); ++i) {
      uint8_t buf[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
      memset(buf, 0x5a, sizeof(buf));
      struct agx3_compute_dispatch_sink sink = {
         .data = buf, .capacity = sizeof(buf), .length = 0,
      };

      struct agx3_compute_program p = g17p;
      p.launch_template.word0 |= bad_modes[i];
      CHECK(!agx3_g17p_native_compute_dispatch_append(&p, &grid, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x5a));

      p = g17g;
      p.launch_template.word0 |= bad_modes[i];
      CHECK(!agx3_g17g_native_compute_dispatch_append(&p, &grid, 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x5a));

      p = m5;
      p.launch_template.word0 |= bad_modes[i];
      CHECK(!agx3_m5_native_compute_dispatch_append(&p, &grid, 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x5a));
   }

   /* Positive controls: clean direct templates (bits 27..28 clear) succeed. */
   uint8_t ok_buf[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
   struct agx3_compute_dispatch_sink ok_sink = {
      .data = ok_buf, .capacity = sizeof(ok_buf), .length = 0,
   };
   CHECK(agx3_g17p_native_compute_dispatch_append(&g17p, &grid, &ok_sink));
   CHECK(ok_sink.length == sizeof(ok_buf));
   CHECK((load_le32(ok_buf) >> 27) == 0);

   ok_sink.length = 0;
   CHECK(agx3_g17g_native_compute_dispatch_append(&g17g, &grid, 0, &ok_sink));
   CHECK(ok_sink.length == sizeof(ok_buf));
   CHECK((load_le32(ok_buf) >> 27) == 0);

   /* G18G memory-scoped strong flush packs 0x6000157c; plain flags=5 keeps 0x60001560. */
   struct agx3_g17p_native_compute_program_desc g18_desc = desc;
   g18_desc.chip = AGX_CHIP_G18G;
   struct agx3_compute_program g18g;
   CHECK(agx3_g17g_native_compute_program_bind(&g18_desc, &g18g));
   ok_sink.length = 0;
   CHECK(agx3_g17g_native_compute_dispatch_append_ex(&g18g, &grid, 5, false, &ok_sink));
   CHECK(ok_sink.length == sizeof(ok_buf));
   CHECK(load_le32(ok_buf + sizeof(ok_buf) - 4) == UINT32_C(0x60001560));
   ok_sink.length = 0;
   CHECK(agx3_g17g_native_compute_dispatch_append_ex(&g18g, &grid, 5, true, &ok_sink));
   CHECK(ok_sink.length == sizeof(ok_buf));
   CHECK(load_le32(ok_buf + sizeof(ok_buf) - 4) == UINT32_C(0x6000157c));

   ok_sink.length = 0;
   CHECK(agx3_m5_native_compute_dispatch_append(&m5, &grid, 0, &ok_sink));
   CHECK(ok_sink.length == sizeof(ok_buf));
   CHECK((load_le32(ok_buf) >> 27) == 0);
   return true;
}

static bool
test_indirect_grid_va_span_bounds(void)
{
   const uint64_t limit = UINT64_C(1) << 48;
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x11ffff8000),
      .shader_va = UINT64_C(0x11ffff0000),
      .launch_sources = sources,
   };
   struct agx3_compute_program g17p, helper, g17g, m5;
   CHECK(agx3_g17p_native_compute_program_bind(&desc, &g17p));
   helper = g17p;
   helper.program_va = UINT64_C(0x11fffe8000);
   CHECK(agx3_g17g_native_compute_program_bind(&desc, &g17g));
   CHECK(agx3_m5_native_compute_program_bind(AGX_CHIP_G17S, &desc, &m5));

   const uint32_t local_size[3] = {32, 1, 1};
   uint8_t buf[AGX3_NATIVE_INDIRECT_COMPUTE_DISPATCH_MAX_SIZE];

   /* 24-byte indirect-local / G17P geometry span crossing 2^48 must fail. */
   static const uint64_t bad_24[] = {
      (UINT64_C(1) << 48) - 20,
      (UINT64_C(1) << 48) - 12,
      (UINT64_C(1) << 48) - 4,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_24); ++i) {
      memset(buf, 0x4d, sizeof(buf));
      struct agx3_compute_dispatch_sink sink = {
         .data = buf, .capacity = sizeof(buf), .length = 0,
      };
      CHECK(!agx3_g17p_native_indirect_compute_launch_append(
         &g17p, bad_24[i], 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));

      const struct agx3_g17p_native_indirect_dispatch ind = {
         .helper_program = &helper,
         .geometry_va = bad_24[i],
      };
      CHECK(!agx3_g17p_native_indirect_compute_dispatch_append(
         &g17p, &ind, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));

      CHECK(!agx3_g17g_native_indirect_compute_launch_append(
         &g17g, bad_24[i], 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));

      CHECK(!agx3_m5_native_indirect_dispatch_append(
         &m5, bad_24[i], NULL, 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));
   }

   /* 12-byte indirect-groups span crossing 2^48 must fail. */
   static const uint64_t bad_12[] = {
      (UINT64_C(1) << 48) - 8,
      (UINT64_C(1) << 48) - 4,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_12); ++i) {
      memset(buf, 0x4d, sizeof(buf));
      struct agx3_compute_dispatch_sink sink = {
         .data = buf, .capacity = sizeof(buf), .length = 0,
      };
      CHECK(!agx3_g17g_native_indirect_groups_compute_launch_append(
         &g17g, bad_12[i], local_size, 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));

      CHECK(!agx3_m5_native_indirect_dispatch_append(
         &m5, bad_12[i], local_size, 0, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x4d));
   }

   /* Positive controls: exact inclusive 48-bit top boundaries succeed. */
   struct agx3_compute_dispatch_sink sink = {
      .data = buf, .capacity = sizeof(buf), .length = 0,
   };
   CHECK(agx3_g17p_native_indirect_compute_launch_append(
      &g17p, limit - 24, 0, &sink));
   CHECK(sink.length == AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);

   sink.length = 0;
   const struct agx3_g17p_native_indirect_dispatch ok_ind = {
      .helper_program = &helper,
      .geometry_va = limit - 24,
   };
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(
      &g17p, &ok_ind, &sink));
   CHECK(sink.length == agx3_native_indirect_compute_dispatch_size(AGX_CHIP_G17P));

   sink.length = 0;
   CHECK(agx3_g17g_native_indirect_compute_launch_append(
      &g17g, limit - 24, 0, &sink));
   CHECK(sink.length == AGX3_G17G_NATIVE_INDIRECT_LOCAL_LAUNCH_SIZE + 4);

   sink.length = 0;
   CHECK(agx3_m5_native_indirect_dispatch_append(
      &m5, limit - 24, NULL, 0, &sink));
   CHECK(sink.length == AGX3_G17G_NATIVE_INDIRECT_LOCAL_LAUNCH_SIZE + 4);

   sink.length = 0;
   CHECK(agx3_g17g_native_indirect_groups_compute_launch_append(
      &g17g, limit - 12, local_size, 0, &sink));
   CHECK(sink.length == AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE + 4);

   sink.length = 0;
   CHECK(agx3_m5_native_indirect_dispatch_append(
      &m5, limit - 12, local_size, 0, &sink));
   CHECK(sink.length == AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE + 4);
   return true;
}

static bool
test_indirect_helper_chip_mismatch(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc g17p_desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = UINT64_C(0x11ffff8000),
      .shader_va = UINT64_C(0x11ffff0000),
      .launch_sources = sources,
   };
   struct agx3_g17p_native_compute_program_desc g15g_desc = g17p_desc;
   g15g_desc.chip = AGX_CHIP_G15G;
   g15g_desc.program_va = UINT64_C(0x11fffe8000);
   struct agx3_g17p_native_compute_program_desc g16g_desc = g15g_desc;
   g16g_desc.chip = AGX_CHIP_G16G;

   struct agx3_compute_program main_p, g15_helper, g16_helper, g17p_helper;
   CHECK(agx3_g17p_native_compute_program_bind(&g17p_desc, &main_p));
   CHECK(agx3_g17p_native_compute_program_bind(&g15g_desc, &g15_helper));
   CHECK(agx3_g17p_native_compute_program_bind(&g16g_desc, &g16_helper));
   g17p_helper = main_p;
   g17p_helper.program_va = UINT64_C(0x11fffe8000);

   uint8_t buf[AGX3_NATIVE_INDIRECT_COMPUTE_DISPATCH_MAX_SIZE];
   const struct agx3_compute_program *bad_helpers[] = {&g15_helper, &g16_helper};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_helpers); ++i) {
      memset(buf, 0x3c, sizeof(buf));
      struct agx3_compute_dispatch_sink sink = {
         .data = buf, .capacity = sizeof(buf), .length = 0,
      };
      const struct agx3_g17p_native_indirect_dispatch bad = {
         .helper_program = bad_helpers[i],
         .geometry_va = UINT64_C(0x11fffd0000),
      };
      CHECK(!agx3_g17p_native_indirect_compute_dispatch_append(
         &main_p, &bad, &sink));
      CHECK(sink.length == 0 && bytes_are(buf, sizeof(buf), 0x3c));
   }

   /* Positive control: matching chip helper succeeds. */
   struct agx3_compute_dispatch_sink sink = {
      .data = buf, .capacity = sizeof(buf), .length = 0,
   };
   const struct agx3_g17p_native_indirect_dispatch ok = {
      .helper_program = &g17p_helper,
      .geometry_va = UINT64_C(0x11fffd0000),
   };
   CHECK(agx3_g17p_native_indirect_compute_dispatch_append(&main_p, &ok, &sink));
   CHECK(sink.length == agx3_native_indirect_compute_dispatch_size(AGX_CHIP_G17P));
   return true;
}

static bool
test_g17p_native_indirect_groups_launch(void)
{
   static const struct {
      enum agx_chip chip;
      bool g15_hal200_launch;
      uint32_t expected_strong_barrier;
   } ok_cases[] = {
      {AGX_CHIP_G16G, false, UINT32_C(0x60001560)},
      {AGX_CHIP_G17P, false, UINT32_C(0x60001560)},
      {AGX_CHIP_G15G, true, UINT32_C(0x600215fe)},
      {AGX_CHIP_G15S, true, UINT32_C(0x600215fe)},
      {AGX_CHIP_G15C, true, UINT32_C(0x600215fe)},
   };

   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   const uint32_t local_size[3] = {32, 4, 2};
   const uint64_t groups_va = UINT64_C(0x11fffc1234);
   const uint64_t program_va = UINT64_C(0x11ffff8000);
   const uint64_t shader_va = UINT64_C(0x11ffff0000);

   for (unsigned i = 0; i < ARRAY_SIZE(ok_cases); ++i) {
      const struct agx3_g17p_native_compute_program_desc desc = {
         .chip = ok_cases[i].chip,
         .program_va = program_va,
         .shader_va = shader_va,
         .launch_sources = sources,
      };
      struct agx3_compute_program program;
      CHECK(agx3_g17p_native_compute_program_bind(&desc, &program));
      program.g15_hal200_launch = ok_cases[i].g15_hal200_launch;

      uint8_t bytes[AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE + 2];
      memset(bytes, 0x5a, sizeof(bytes));
      struct agx3_compute_dispatch_sink sink = {
         .data = bytes,
         .capacity = sizeof(bytes),
         .length = 1,
      };
      CHECK(agx3_g17p_native_indirect_groups_compute_launch_append(
         &program, groups_va, local_size, 0, &sink));
      CHECK(sink.length == 1 + AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE);
      CHECK(bytes[0] == 0x5a && bytes[sink.length] == 0x5a);

      const uint8_t *rec = bytes + 1;
      CHECK(load_le32(rec + 0) ==
            (program.launch_template.word0 |
             AGX3_G17P_NATIVE_INDIRECT_GROUPS_MODE));
      CHECK((load_le32(rec + 4) >> 22) == (uint32_t)(program_va >> 38));
      CHECK(load_le32(rec + 8) == (uint32_t)(program_va >> 6));
      CHECK(load_le32(rec + 12) ==
            (UINT32_C(0x40000000) | (uint32_t)((program_va >> 40) & 0xff)));
      CHECK(load_le32(rec + 16) == (uint32_t)(groups_va >> 32));
      CHECK(load_le32(rec + 20) == (uint32_t)groups_va);
      CHECK(load_le32(rec + 24) == local_size[0]);
      CHECK(load_le32(rec + 28) == local_size[1]);
      CHECK(load_le32(rec + 32) == local_size[2]);
      CHECK(load_le32(rec + 36) == UINT32_C(0x60000160));

      /* Round-trip through the AGX3 CDM indirect-36 unpacker. */
      struct agx3_cdm_indirect_launch_36_info decoded;
      CHECK(agx3_cdm_indirect_launch_36_unpack(
         ok_cases[i].chip, rec, AGX3_G17P_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE,
         &decoded));
      CHECK((decoded.word0_payload >> 27) == 1);
      CHECK(decoded.pipeline == program_va);
      CHECK(decoded.indirect_parameters == groups_va);
      CHECK(decoded.trailing_words[0] == local_size[0]);
      CHECK(decoded.trailing_words[1] == local_size[1]);
      CHECK(decoded.trailing_words[2] == local_size[2]);

      /* Strong barrier flag (5) selects wide visibility on G15 and plain
       * strong flush on HAL200. */
      uint8_t strong[AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE];
      struct agx3_compute_dispatch_sink strong_sink = {
         .data = strong, .capacity = sizeof(strong),
      };
      CHECK(agx3_g17p_native_indirect_groups_compute_launch_append(
         &program, groups_va, local_size, 5, &strong_sink));
      CHECK(strong_sink.length == AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE);
      CHECK(memcmp(strong, rec, AGX3_G17P_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE) ==
            0);
      CHECK(load_le32(strong + AGX3_G17P_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE) ==
            ok_cases[i].expected_strong_barrier);
   }

   /* Exact 48-bit top boundary (2^48 - 12) succeeds; crossing 2^48 fails. */
   const struct agx3_g17p_native_compute_program_desc g17p_desc = {
      .chip = AGX_CHIP_G17P,
      .program_va = program_va,
      .shader_va = shader_va,
      .launch_sources = sources,
   };
   struct agx3_compute_program g17p;
   CHECK(agx3_g17p_native_compute_program_bind(&g17p_desc, &g17p));

   const uint64_t limit = UINT64_C(1) << 48;
   uint8_t buf[AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE];
   struct agx3_compute_dispatch_sink ok_sink = {
      .data = buf, .capacity = sizeof(buf),
   };
   CHECK(agx3_g17p_native_indirect_groups_compute_launch_append(
      &g17p, limit - 12u, local_size, 0, &ok_sink));
   CHECK(ok_sink.length == AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE);

   /* Fail-closed rejections: legacy G15 without HAL200 launch, bad groups_va,
    * out-of-range local_size, and undersized sink must leave sink untouched. */
   struct agx3_g17p_native_compute_program_desc g15_desc = g17p_desc;
   g15_desc.chip = AGX_CHIP_G15S;
   struct agx3_compute_program g15;
   CHECK(agx3_g17p_native_compute_program_bind(&g15_desc, &g15));
   memset(buf, 0x3c, sizeof(buf));
   struct agx3_compute_dispatch_sink fail_sink = {
      .data = buf, .capacity = sizeof(buf),
   };
   CHECK(!agx3_g17p_native_indirect_groups_compute_launch_append(
      &g15, groups_va, local_size, 0, &fail_sink));
   CHECK(fail_sink.length == 0 && bytes_are(buf, sizeof(buf), 0x3c));

   static const uint64_t bad_vas[] = {
      0, groups_va + 2, limit - 8u, limit - 4u, limit,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_vas); ++i) {
      CHECK(!agx3_g17p_native_indirect_groups_compute_launch_append(
         &g17p, bad_vas[i], local_size, 0, &fail_sink));
      CHECK(fail_sink.length == 0 && bytes_are(buf, sizeof(buf), 0x3c));
   }

   static const uint32_t bad_locals[][3] = {
      {0, 1, 1}, {1, 0, 1}, {1, 1, 0},
      {0x800, 1, 1}, {1, 0x800, 1}, {1, 1, 0x800},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_locals); ++i) {
      CHECK(!agx3_g17p_native_indirect_groups_compute_launch_append(
         &g17p, groups_va, bad_locals[i], 0, &fail_sink));
      CHECK(fail_sink.length == 0 && bytes_are(buf, sizeof(buf), 0x3c));
   }

   uint8_t tight[AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE - 1];
   memset(tight, 0x3c, sizeof(tight));
   struct agx3_compute_dispatch_sink tight_sink = {
      .data = tight, .capacity = sizeof(tight),
   };
   CHECK(!agx3_g17p_native_indirect_groups_compute_launch_append(
      &g17p, groups_va, local_size, 0, &tight_sink));
   CHECK(tight_sink.length == 0 && bytes_are(tight, sizeof(tight), 0x3c));
   return true;
}

static bool
test_g17g_native_indirect_append_ex(void)
{
   struct agx3_cdm_direct_template_sources sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false, &sources));
   const uint64_t program_va = UINT64_C(0x11ffff8000);
   const uint64_t shader_va = UINT64_C(0x11ffff0000);
   const uint64_t groups_va = UINT64_C(0x11fffc2340);
   const uint64_t local_va = UINT64_C(0x11fffc4560);
   const uint32_t local_size[3] = {64, 2, 1};

   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G18G,
      .program_va = program_va,
      .shader_va = shader_va,
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   CHECK(agx3_g17g_native_compute_program_bind(&desc, &prog));
   /* Shared-memory bit 23 must survive Mode-1/Mode-2 indirect packing. */
   prog.launch_template.word0 |= UINT32_C(1) << 23;

   for (unsigned flush_mem = 0; flush_mem < 2; ++flush_mem) {
      const uint32_t expected_barrier =
         flush_mem ? UINT32_C(0x6000157c) : UINT32_C(0x60001560);

      /* Mode-1 INDIRECT_GLOBAL (36B launch + 4B strong flags=5 barrier). */
      uint8_t m1[AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE +
                 AGX3_CDM_BARRIER_SIZE];
      struct agx3_compute_dispatch_sink m1_sink = {
         .data = m1, .capacity = sizeof(m1),
      };
      CHECK(agx3_g17g_native_indirect_groups_compute_launch_append_ex(
         &prog, groups_va, local_size, 5, flush_mem != 0, &m1_sink));
      CHECK(m1_sink.length == sizeof(m1));
      CHECK(load_le32(m1 + 0) ==
            (prog.launch_template.word0 |
             AGX3_G17G_NATIVE_INDIRECT_GROUPS_MODE));
      CHECK((load_le32(m1 + 0) & (UINT32_C(1) << 23)) != 0);
      CHECK(load_le32(m1 + 16) == (uint32_t)(groups_va >> 32));
      CHECK(load_le32(m1 + 20) == (uint32_t)groups_va);
      CHECK(load_le32(m1 + 24) == local_size[0]);
      CHECK(load_le32(m1 + 28) == local_size[1]);
      CHECK(load_le32(m1 + 32) == local_size[2]);
      CHECK(load_le32(m1 + AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE) ==
            expected_barrier);

      struct agx3_cdm_indirect_launch_36_info m1_dec;
      CHECK(agx3_cdm_indirect_launch_36_unpack(
         AGX_CHIP_G18G, m1, AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE,
         &m1_dec));
      CHECK((m1_dec.word0_payload >> 27) == 1);
      CHECK(m1_dec.pipeline == program_va);
      CHECK(m1_dec.indirect_parameters == groups_va);
      CHECK(m1_dec.trailing_words[0] == local_size[0] &&
            m1_dec.trailing_words[1] == local_size[1] &&
            m1_dec.trailing_words[2] == local_size[2]);

      /* Mode-2 INDIRECT_LOCAL (24B launch + 4B strong flags=5 barrier). */
      uint8_t m2[AGX3_G17G_NATIVE_INDIRECT_LOCAL_LAUNCH_SIZE +
                 AGX3_CDM_BARRIER_SIZE];
      struct agx3_compute_dispatch_sink m2_sink = {
         .data = m2, .capacity = sizeof(m2),
      };
      CHECK(agx3_g17g_native_indirect_compute_launch_append_ex(
         &prog, local_va, 5, flush_mem != 0, &m2_sink));
      CHECK(m2_sink.length == sizeof(m2));
      CHECK(load_le32(m2 + 0) ==
            (prog.launch_template.word0 |
             AGX3_G17G_NATIVE_INDIRECT_LOCAL_MODE));
      CHECK((load_le32(m2 + 0) & (UINT32_C(1) << 23)) != 0);
      CHECK(load_le32(m2 + 16) == (uint32_t)(local_va >> 32));
      CHECK(load_le32(m2 + 20) == (uint32_t)local_va);
      CHECK(load_le32(m2 + AGX3_G17G_NATIVE_INDIRECT_LOCAL_LAUNCH_SIZE) ==
            expected_barrier);

      struct agx3_cdm_indirect_launch_info m2_dec;
      CHECK(agx3_cdm_indirect_launch_unpack(
         AGX_CHIP_G18G, m2, AGX3_G17G_NATIVE_INDIRECT_LOCAL_LAUNCH_SIZE,
         &m2_dec));
      CHECK((m2_dec.word0_payload >> 27) == 2);
      CHECK(m2_dec.pipeline == program_va);
      CHECK(m2_dec.indirect_parameters == local_va);
   }

   /* Unbound program must fail closed. */
   prog.g17g_native_compute_live_bound = false;
   uint8_t buf[AGX3_G17G_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE +
               AGX3_CDM_BARRIER_SIZE];
   memset(buf, 0x5a, sizeof(buf));
   struct agx3_compute_dispatch_sink fail_sink = {
      .data = buf, .capacity = sizeof(buf),
   };
   CHECK(!agx3_g17g_native_indirect_groups_compute_launch_append_ex(
      &prog, groups_va, local_size, 5, true, &fail_sink));
   CHECK(!agx3_g17g_native_indirect_compute_launch_append_ex(
      &prog, local_va, 5, true, &fail_sink));
   CHECK(fail_sink.length == 0 && bytes_are(buf, sizeof(buf), 0x5a));
   return true;
}

int
main(void)
{
   if (!test_direct_launch_round_trip() ||
       !test_direct_launch_one_dimension() ||
       !test_direct_launch_fail_closed() ||
       !test_g15_hal200_launch() ||
       !test_g15_hal200_single_kick_launch() ||
       !test_g17p_native_compute_join() ||
       !test_g17p_prepared_indirect_template_matches_encoder() ||
       !test_g17g_native_compute_join() ||
       !test_g17p_usc_window_va_is_encoded_without_constants() ||
       !test_direct_launch_mode_bits_rejected() ||
       !test_indirect_grid_va_span_bounds() ||
       !test_indirect_helper_chip_mismatch() ||
       !test_g17p_native_indirect_groups_launch() ||
       !test_g17g_native_indirect_append_ex())
      return 1;

   printf("agx3_compute_program_core: %u checks passed\n", checks);
   return 0;
}
