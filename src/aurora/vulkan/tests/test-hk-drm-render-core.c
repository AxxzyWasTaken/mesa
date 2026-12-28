/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_drm_prior_core.h"
#include "hk_drm_render_core.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static void
test_uapi_extension_layout(void)
{
   static_assert(DRM_ASAHI_RENDER_RSRC_SPEC_HI == (1U << 4),
                 "resource-specifier high-tail flag ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_eot_rsrc_spec_hi) == 240,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_eot_partial_rsrc_spec_hi) == 244,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render, bg_rsrc_spec_hi) == 248,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render,
                          bg_partial_rsrc_spec_hi) == 252,
                 "append-only render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render, ts_frag_end_copies) ==
                    256,
                 "append-only render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render) == 320,
                 "extended render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render_with_prior) == 336,
                 "exact-prior render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute) == 128,
                 "compute command ABI");

   /* The G18 commands embed the complete render/compute command. */
   static_assert(sizeof(struct drm_asahi_cmd_render_with_ray_query) == 448,
                 "ray-query render command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_render_g18, resources) == 448,
                 "G18 render resources ABI");
   static_assert(sizeof(struct drm_asahi_cmd_render_g18) == 528,
                 "G18 render command ABI");
   static_assert(offsetof(struct agx_drm_cmd_render_g18_staged,
                          g18.resources) == 448,
                 "G18 staged render resources offset ABI");
   static_assert(offsetof(struct agx_drm_cmd_render_g18_staged,
                          stage_prefixes) == 528,
                 "G18 staged render stage prefixes offset ABI");
   static_assert(sizeof(struct agx_drm_cmd_render_g18_staged) == 560,
                 "G18 staged render command ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute_with_prior) == 200,
                 "exact-prior compute command ABI");
   static_assert(offsetof(struct drm_asahi_cmd_compute_g18, resources) == 200,
                 "G18 compute resources ABI");
   static_assert(sizeof(struct drm_asahi_cmd_compute_g18) == 264,
                 "G18 compute command ABI");
   static_assert(DRM_ASAHI_RENDER_G18_RESOURCES == (1U << 25),
                 "G18 render flag ABI");
   static_assert(DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE == (1U << 18),
                 "compute texture-state flag ABI");
   static_assert(DRM_ASAHI_COMPUTE_G18_RESOURCES == (1U << 19),
                 "G18 compute flag ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH == (1ULL << 31),
                 "G18 graphics scratch feature ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES == (1ULL << 32),
                 "G18 native tile samples feature ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES == (1ULL << 52),
                 "G18 compute resources feature ABI");
   static_assert(DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH_WIDE == (1ULL << 60),
                 "G18 wide graphics scratch feature ABI");
}

static void
test_exact_g17p_specs(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.flags = DRM_ASAHI_RENDER_VERTEX_SCRATCH;
   cmd.bg.usc = UINT32_C(0x12345644);
   cmd.eot.usc = UINT32_C(0x23456784);

   const struct hk_drm_render_resource_specs specs = {
      .bg = UINT64_C(0x0007800000000040),
      .eot = UINT64_C(0x8),
      .partial_bg = UINT64_C(0x0007800000000040),
      .partial_eot = UINT64_C(0x8),
   };
   hk_drm_render_resource_specs_pack(&specs, &cmd);

   assert(cmd.bg.rsrc_spec == UINT32_C(0x40));
   assert(cmd.eot.rsrc_spec == UINT32_C(0x8));
   assert(cmd.partial_bg.rsrc_spec == UINT32_C(0x40));
   assert(cmd.partial_eot.rsrc_spec == UINT32_C(0x8));
   assert(cmd.bg_eot_rsrc_spec_hi == 0);
   assert(cmd.bg_eot_partial_rsrc_spec_hi == 0);
   assert(cmd.bg_rsrc_spec_hi == UINT32_C(0x00078000));
   assert(cmd.bg_partial_rsrc_spec_hi == UINT32_C(0x00078000));
   assert(cmd.flags == (DRM_ASAHI_RENDER_VERTEX_SCRATCH |
                        DRM_ASAHI_RENDER_RSRC_SPEC_HI));
   assert(cmd.bg.usc == UINT32_C(0x12345644));
   assert(cmd.eot.usc == UINT32_C(0x23456784));
}

static void
test_field_order_and_flag_clear(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   const struct hk_drm_render_resource_specs distinct = {
      .bg = UINT64_C(0x1111111122222222),
      .eot = UINT64_C(0x3333333344444444),
      .partial_bg = UINT64_C(0x5555555566666666),
      .partial_eot = UINT64_C(0x7777777788888888),
   };
   hk_drm_render_resource_specs_pack(&distinct, &cmd);
   assert(cmd.bg_eot_rsrc_spec_hi == UINT32_C(0x33333333));
   assert(cmd.bg_eot_partial_rsrc_spec_hi == UINT32_C(0x77777777));
   assert(cmd.bg_rsrc_spec_hi == UINT32_C(0x11111111));
   assert(cmd.bg_partial_rsrc_spec_hi == UINT32_C(0x55555555));
   assert(cmd.eot.rsrc_spec == UINT32_C(0x44444444));
   assert(cmd.partial_eot.rsrc_spec == UINT32_C(0x88888888));
   assert(cmd.bg.rsrc_spec == UINT32_C(0x22222222));
   assert(cmd.partial_bg.rsrc_spec == UINT32_C(0x66666666));
   assert(cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI);

   const struct hk_drm_render_resource_specs low_only = {
      .bg = 1,
      .eot = 2,
      .partial_bg = 3,
      .partial_eot = 4,
   };
   hk_drm_render_resource_specs_pack(&low_only, &cmd);
   assert((cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI) == 0);
   assert(cmd.bg_eot_rsrc_spec_hi == 0);
   assert(cmd.bg_eot_partial_rsrc_spec_hi == 0);
   assert(cmd.bg_rsrc_spec_hi == 0);
   assert(cmd.bg_partial_rsrc_spec_hi == 0);
}

static void
test_submit_command_limit(void)
{
   assert(hk_drm_submit_command_limit(false, 64) == 1);
   assert(hk_drm_submit_command_limit(true, 64) == 64);
   assert(hk_drm_submit_command_limit(true, 32) == 32);
   assert(hk_drm_submit_command_limit(true, 1) == 1);
   assert(hk_drm_submit_command_limit(false, 0) == 1);
}

static void
test_g17p_zls_pixels_follow_backing_storage(void)
{
   /* Native M5 color has no ZLS dimensions; D32 clear/store is ff00ff.
    * Keep the G17P representation unchanged below. */
   assert(hk_drm_m5_zls_pixels(256, 256, 0, 0, 0, 0) == 0);
   assert(hk_drm_m5_zls_pixels(256, 256, 0x100000c8000,
                              0x10000108000, 0, 0) == 0x00ff00ff);
   assert(hk_drm_m5_zls_pixels(256, 256, 0x100000c8000, 0, 0, 0) ==
          0x00ff00ff);
   /* All 303 colour-only records in the valid G17P corpus have a zero
    * dimension register beside four null depth/stencil addresses.  This is
    * true for both the main and partial render phases. */
   for (unsigned phase = 0; phase < 2; ++phase) {
      (void)phase;
      assert(hk_drm_g17p_zls_pixels(0, 0, 0, 0, 0, 0) == 0);
      assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0, 0) == 0);
      assert(hk_drm_g17p_zls_pixels(2408, 1506, 0, 0, 0, 0) == 0);
   }

   /* Every valid native record with non-zero dimensions also publishes at
    * least one Z/S mapping.  Either a depth or stencil plane is sufficient. */
   const uint32_t pixels_32 = UINT32_C(0x000f801f);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0x1000, 0, 0, 0) ==
          pixels_32);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0x2000, 0) ==
          pixels_32);

   /* Count a metadata-only witness as active rather than silently emitting
    * the inactive tuple.  Such a tuple would be malformed, but fail closed. */
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0x3000, 0, 0) ==
          pixels_32);
   assert(hk_drm_g17p_zls_pixels(32, 32, 0, 0, 0, 0x4000) ==
          pixels_32);
}

static void
test_g17p_inactive_zls_uses_neutral_depth(void)
{
   /* The valid corpus has a perfect split: every item with all Z/S mappings
    * absent uses 1.0, while mapped Z/S preserves the application clear. */
   assert(hk_drm_g17p_depth_clear(0, 0, 0, 0, 0) == UINT32_C(0x3f800000));
   assert(hk_drm_g17p_depth_clear(UINT32_C(0x3f000000), 0, 0, 0, 0) ==
          UINT32_C(0x3f800000));
   assert(hk_drm_g17p_depth_clear(0, 0x1000, 0, 0, 0) == 0);
   assert(hk_drm_g17p_depth_clear(UINT32_C(0x3f000000), 0, 0, 0x2000, 0) ==
          UINT32_C(0x3f000000));
}

static void
test_fragment_attachment_ranges(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   assert(set.complete && set.count == 0);

   assert(hk_drm_attachment_set_add(&set, 0x1000, 0x1000));
   assert(hk_drm_attachment_set_add(&set, 0x4000, 0x1000));
   assert(set.count == 2);

   /* Bridge both ranges, proving adjacency and overlap are coalesced even if
    * the bridge is appended after both original ranges. */
   assert(hk_drm_attachment_set_add(&set, 0x2000, 0x2000));
   assert(set.count == 1);
   assert(set.list[0].pointer == 0x1000);
   assert(set.list[0].size == 0x4000);

   /* Duplicate depth/stencil or resolve views do not consume another slot. */
   assert(hk_drm_attachment_set_add(&set, 0x1800, 0x100));
   assert(set.count == 1 && set.complete);

   assert(!hk_drm_attachment_set_add(&set, 0, 0x1000));
   assert(!set.complete);
}

static void
test_fragment_attachment_cover(void)
{
   /* Reverse VA order, with depth appended last at the highest address.
    * The first four gaps are the cheapest. Leave the wide depth gap open.
    */
   const uint64_t top = UINT64_C(1) << 48;
   for (unsigned count = 17; count <= HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++count) {
      struct hk_drm_attachment_set set = {0};
      hk_drm_attachment_set_init(&set);
      for (unsigned i = count - 1; i > 0; --i) {
         const uint64_t va = i <= 5 ? 0x2000 * i : 0x10000 * i;
         assert(hk_drm_attachment_set_add(&set, va, 0x1000));
      }
      assert(hk_drm_attachment_set_add(&set, top - 0x4000, 0x4000));

      const struct hk_drm_attachment_set before = set;
      struct drm_asahi_attachment out[17] = {0};
      hk_drm_attachment_cover(&set, 16, out);
      assert(set.count == before.count && set.complete == before.complete);
      assert(!memcmp(set.list, before.list, count * sizeof(set.list[0])));
      assert(out[0].pointer == 0x2000);
      assert(out[0].size == 0x1000 + (count - 16) * 0x2000);
      assert(out[15].pointer == top - 0x4000 && out[15].size == 0x4000);
      assert(!out[16].size);
      for (unsigned i = 0; i < 16; ++i) {
         assert(!out[i].pad && !out[i].flags);
         if (i)
            assert(out[i - 1].pointer + out[i - 1].size < out[i].pointer);
      }
   }
}

static void
test_attachment_set_can_add_limit(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   for (unsigned i = 0; i < 15; ++i)
      assert(hk_drm_attachment_set_add(&set, 0x10000 + i * 0x4000, 0x1000));
   assert(set.count == 15);

   const struct drm_asahi_attachment one_new = {0x90000, 0x1000};
   const struct drm_asahi_attachment two_new[2] = {
      {0x90000, 0x1000},
      {0xa0000, 0x1000},
   };
   const struct drm_asahi_attachment one_existing_one_new[2] = {
      {0x10000, 0x1000},
      {0x90000, 0x1000},
   };
   const struct drm_asahi_attachment bridge_and_two[3] = {
      {0x11000, 0x3000},
      {0x90000, 0x1000},
      {0xa0000, 0x1000},
   };

   assert(hk_drm_attachment_set_can_add(&set, &one_new, 1, 16));
   assert(!hk_drm_attachment_set_can_add(&set, two_new, 2, 16));
   assert(hk_drm_attachment_set_can_add(&set, one_existing_one_new, 2, 16));
   assert(hk_drm_attachment_set_can_add(&set, bridge_and_two, 3, 16));
   assert(set.count == 15);

   /* Fill to the 16-entry kernel limit: adding a disjoint range must fail,
    * while re-adding an existing range still fits. */
   assert(hk_drm_attachment_set_add(&set, 0x90000, 0x1000));
   assert(set.count == 16);
   const struct drm_asahi_attachment another_new = {0xa0000, 0x1000};
   assert(!hk_drm_attachment_set_can_add(&set, &another_new, 1, 16));
   assert(hk_drm_attachment_set_can_add(&set, &one_new, 1, 16));
}

static void
append_command(uint8_t *buffer, size_t *size, uint16_t type,
               uint16_t payload_size)
{
   const struct drm_asahi_cmd_header header = {
      .cmd_type = type,
      .size = payload_size,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   memcpy(buffer + *size, &header, sizeof(header));
   *size += sizeof(header);
   memset(buffer + *size, 0, payload_size);
   *size += payload_size;
}

static void
test_hardware_command_spans_skip_attachment_commands(void)
{
   uint8_t buffer[1024] = {0};
   size_t size = 0;
   append_command(buffer, &size, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                  2 * sizeof(struct drm_asahi_attachment));
   const size_t first_render = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  sizeof(struct drm_asahi_cmd_render));
   append_command(buffer, &size, DRM_ASAHI_SET_COMPUTE_ATTACHMENTS,
                  sizeof(struct drm_asahi_attachment));
   append_command(buffer, &size, DRM_ASAHI_CMD_COMPUTE,
                  sizeof(struct drm_asahi_cmd_compute));
   const size_t second_span = size;
   append_command(buffer, &size, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, 0);
   const size_t second_render = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  sizeof(struct drm_asahi_cmd_render));

   struct hk_drm_command_span span;
   assert(hk_drm_next_command_span(buffer, size, 0, 2, &span));
   assert(span.first_hardware_offset == first_render);
   assert(span.end_offset == second_span);
   assert(span.hardware_count == 2);
   assert(span.render_count == 1);
   assert(span.compute_count == 1);

   assert(hk_drm_next_command_span(buffer, size, span.end_offset, 1, &span));
   assert(span.first_hardware_offset == second_render);
   assert(span.end_offset == size);
   assert(span.hardware_count == 1 && span.render_count == 1);

   /* A synthetic command must keep both barriers at NONE. */
   ((struct drm_asahi_cmd_header *)buffer)->vdm_barrier = 0;
   assert(!hk_drm_next_command_span(buffer, size, 0, 1, &span));
}

static void
test_legacy_kernel_command_boundaries(void)
{
   uint8_t buffer[1024] = {0};
   size_t size = 0;
   append_command(buffer, &size, DRM_ASAHI_CMD_RENDER,
                  hk_drm_render_command_size(false, false));
   const size_t compute_offset = size;
   append_command(buffer, &size, DRM_ASAHI_CMD_COMPUTE,
                  sizeof(struct drm_asahi_cmd_compute));

   /* The legacy kernel's Reader::read_up_to consumes min(sizeof(T), size).
    * Its next header must be the compute command, not a resource-spec tail.
    * Pin the old kernel's size independently of the extended C structure. */
   struct drm_asahi_cmd_header header;
   memcpy(&header, buffer, sizeof(header));
   const size_t consumed = header.size < 240 ? header.size : 240;
   const size_t next = sizeof(header) + consumed;
   assert(next == compute_offset);
   memcpy(&header, buffer + next, sizeof(header));
   assert(header.cmd_type == DRM_ASAHI_CMD_COMPUTE);
   assert(next + sizeof(header) + header.size == size);

   struct hk_drm_command_span span;
   assert(hk_drm_next_command_span(buffer, size, 0, 2, &span));
   assert(span.end_offset == size);
   assert(span.render_count == 1 && span.compute_count == 1);

   assert(hk_drm_render_command_size(true, false) == 320);
   assert(hk_drm_render_command_size(false, true) == 336);
   assert(hk_drm_render_command_size(true, true) == 336);
}

static void
test_g18_compute_resources_feature_gate(void)
{
   struct drm_asahi_cmd_compute base = {
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x10000),
      .cdm_ctrl_stream_end = UINT64_C(0x10040),
   };
   const struct drm_asahi_g18_compute_resources res_v2 = {
      .version = 2,
      .flags = 1,
      .registers_16 = 64,
      .scratch_bytes = 256,
      .spectpr_scratch_bytes = 256,
      .staging_16 = 8,
      .local_bytes = 1024,
      .local_size = {32, 4, 1},
   };
   struct drm_asahi_cmd_compute_g18 out;
   uint16_t size = 0;

   /* Without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, do not emit the suffix. */
   assert(!hk_drm_compute_command_g18_pack(0, &base, &res_v2, &out, &size));
   assert(!hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
         DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES,
      &base, &res_v2, &out, &size));
   assert((base.flags & DRM_ASAHI_COMPUTE_G18_RESOURCES) == 0);

   /* With the feature bit, emit the 264-byte payload with the flag and suffix. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_v2, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.base.legacy.flags ==
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES));
   assert(out.base.legacy.cdm_ctrl_stream_base == base.cdm_ctrl_stream_base);
   assert(out.base.legacy.cdm_ctrl_stream_end == base.cdm_ctrl_stream_end);
   assert(out.base.scs_layout == 0);
   assert(out.base.prior_vdm == 0 && out.base.prior_cdm == 0);
   assert(out.resources.version == 2);
   assert(out.resources.registers_16 == 64);
   assert(out.resources.scratch_bytes == 256);
   assert(out.resources.spectpr_scratch_bytes == 256);
   assert(out.resources.local_bytes == 1024);
   assert(out.resources.local_size[0] == 32 &&
          out.resources.local_size[1] == 4 &&
          out.resources.local_size[2] == 1);

   /* Zero-private-scratch textured dispatch still requires bit 52. */
   const struct drm_asahi_g18_compute_resources res_zero_scratch = {
      .version = 2,
      .flags = 1,
      .registers_16 = 40,
      .scratch_bytes = 0,
      .spectpr_scratch_bytes = 0,
      .local_size = {32, 1, 1},
   };
   assert(!hk_drm_compute_command_g18_pack(0, &base, &res_zero_scratch, &out,
                                           &size));
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_zero_scratch, &out,
      &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.base.legacy.flags ==
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES));
   assert(out.resources.scratch_bytes == 0);
   assert(out.resources.spectpr_scratch_bytes == 0);

   /* Uninitialized version defaults to 1. */
   const struct drm_asahi_g18_compute_resources res_v0 = {
      .version = 0,
      .flags = 1,
      .registers_16 = 32,
   };
   assert(hk_drm_compute_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res_v0, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.resources.version == 1);
   assert(out.resources.registers_16 == 32);

   /* Exact priors are gated on DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_compute_command_g18_pack_priors(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, 17, 29, &res_v2, &out,
      &size));
   assert(out.base.prior_vdm == 0 && out.base.prior_cdm == 0);

   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_compute_command_g18_pack_priors(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES |
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS,
      &base, 17, 29, &res_v2, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_compute_g18));
   assert(out.base.prior_vdm == 17 && out.base.prior_cdm == 29);
   assert(out.resources.version == 2 && out.resources.registers_16 == 64);
}

static void
test_g18_render_resources_feature_gate(void)
{
   const struct drm_asahi_cmd_render base = {
      .flags = DRM_ASAHI_RENDER_RSRC_SPEC_HI,
      .vdm_ctrl_stream_base = UINT64_C(0x10000),
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .utile_width_px = 32,
      .utile_height_px = 32,
      .samples = 1,
      .sample_size_B = 8,
   };
   const struct drm_asahi_g18_render_resources res = {
      .version = 1,
      .flags = 3,
      .vertex_registers_16 = 64,
      .vertex_scratch_bytes = 528,
      .vertex_staging_16 = 8,
      .fragment_registers_16 = 48,
      .fragment_scratch_bytes = 0,
      .fragment_staging_16 = 4,
      .tile_registers_16 = {24, 28, 0, 0},
      .tile_staging_16 = {4, 4, 0, 0},
   };
   struct drm_asahi_cmd_render_g18 out;
   uint16_t size = 0;

   /* Feature gate required. */
   assert(!hk_drm_render_command_g18_pack(0, &base, &res, &out, &size));
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, &base, &res, &out, &size));

   /* Valid single-sample 32x32 8B/sample render packs to 528 bytes. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &base, &res, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_render_g18));
   assert(size == 528);
   assert(out.legacy.legacy.legacy.flags ==
          (DRM_ASAHI_RENDER_RSRC_SPEC_HI | DRM_ASAHI_RENDER_G18_RESOURCES));
   assert(out.legacy.legacy.prior_vdm == 0 && out.legacy.legacy.prior_cdm == 0);
   assert(out.resources.version == 1 && out.resources.flags == 3);
   assert(out.resources.vertex_registers_16 == 64 &&
          out.resources.vertex_scratch_bytes == 528);
   assert(out.resources.fragment_registers_16 == 48 &&
          out.resources.fragment_scratch_bytes == 0);
   assert(out.resources.tile_registers_16[0] == 24 &&
          out.resources.tile_registers_16[1] == 28 &&
          out.resources.tile_registers_16[2] == 0);

   /* Exact priors are gated on DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack_priors(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &base, 41, 53, &res, &out,
      &size));
   assert(out.legacy.legacy.prior_vdm == 0 && out.legacy.legacy.prior_cdm == 0);

   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack_priors(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS,
      &base, 41, 53, &res, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_render_g18));
   assert(out.legacy.legacy.prior_vdm == 41 && out.legacy.legacy.prior_cdm == 53);
   assert(out.resources.version == 1 && out.resources.flags == 3);
   assert(out.resources.vertex_registers_16 == 64 &&
          out.resources.vertex_scratch_bytes == 528);

   /* Colour-free single-sample 32x32 renders promote sample_size_B to 8
    * (matching Apple's 8-byte SPECLM spelling for colour-free passes). */
   struct drm_asahi_cmd_render colourless = base;
   colourless.sample_size_B = 0;
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &colourless, &res, &out, &size));
   assert(size == sizeof(struct drm_asahi_cmd_render_g18));
   assert(out.legacy.legacy.legacy.sample_size_B == 8);
   assert(out.legacy.legacy.legacy.flags ==
          (DRM_ASAHI_RENDER_RSRC_SPEC_HI | DRM_ASAHI_RENDER_G18_RESOURCES));

   /* Zero scratch across both stages is refused (keeps fixed policy). */
   struct drm_asahi_g18_render_resources no_scratch = res;
   no_scratch.vertex_scratch_bytes = 0;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &base, &no_scratch, &out, &size));

   /* Unaligned scratch or bad envelope is refused. */
   struct drm_asahi_g18_render_resources bad_align = res;
   bad_align.vertex_scratch_bytes = 24;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &base, &bad_align, &out, &size));

   struct drm_asahi_cmd_render msaa = base;
   msaa.samples = 4;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &msaa, &res, &out, &size));

   struct drm_asahi_cmd_render wide_sample = base;
   wide_sample.sample_size_B = 16;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &wide_sample, &res, &out, &size));

   struct drm_asahi_cmd_render layered = base;
   layered.layers = 2;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &layered, &res, &out, &size));

   struct drm_asahi_cmd_render small_utile = base;
   small_utile.utile_width_px = 32;
   small_utile.utile_height_px = 16;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &small_utile, &res, &out, &size));
   small_utile.utile_width_px = 16;
   small_utile.utile_height_px = 16;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &small_utile, &res, &out, &size));

   /* WIDE alone without G18_GRAPHICS_SCRATCH is still refused. */
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH_WIDE, &base, &res, &out, &size));

   struct drm_asahi_g18_render_resources bad_tile = res;
   bad_tile.tile_registers_16[2] = 0;
   bad_tile.tile_staging_16[2] = 4;
   assert(!hk_drm_render_command_g18_pack(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH, &base, &bad_tile, &out, &size));

   /* Wide envelope: multi-MRT, 2x/4x MSAA, layered, 16x16/32x16/32x32 utiles. */
   const uint64_t wide_feat = DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
                              DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH_WIDE;

   /* Multi-MRT 1x 32x32 up to 128 B/sample (128 KiB). */
   const uint8_t wide_1x_samples[] = {16, 32, 64, 128};
   for (unsigned i = 0; i < ARRAY_SIZE(wide_1x_samples); ++i) {
      struct drm_asahi_cmd_render c = base;
      c.sample_size_B = wide_1x_samples[i];
      memset(&out, 0xaa, sizeof(out));
      assert(hk_drm_render_command_g18_pack(wide_feat, &c, &res, &out, &size));
      assert(size == sizeof(struct drm_asahi_cmd_render_g18));
      assert(out.legacy.legacy.legacy.sample_size_B == wide_1x_samples[i]);
      assert(out.legacy.legacy.legacy.flags ==
             (DRM_ASAHI_RENDER_RSRC_SPEC_HI | DRM_ASAHI_RENDER_G18_RESOURCES));
   }

   /* MSAA 2x and 4x across 32x32, 32x16, and 16x16 utiles up to 96 KiB. */
   const struct {
      uint8_t samples;
      uint8_t uw, uh;
      uint8_t sample_B;
      uint16_t layers;
   } valid_wide[] = {
      {2, 32, 32, 8, 1},
      {2, 32, 32, 48, 1},   /* 96 KiB exact */
      {2, 32, 16, 48, 4},   /* 48 KiB layered */
      {2, 16, 16, 48, 2},   /* 24 KiB layered */
      {4, 32, 16, 8, 1},
      {4, 32, 16, 48, 4},   /* 96 KiB exact, layered */
      {4, 16, 16, 96, 1},   /* 96 KiB exact */
      {4, 32, 32, 24, 1},   /* 96 KiB exact */
      {1, 32, 32, 64, 4},   /* 64 KiB 1x layered multi-MRT */
      {1, 32, 16, 128, 4},  /* 64 KiB 1x 32x16 layered */
      {1, 16, 16, 128, 4},  /* 32 KiB 1x 16x16 layered */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(valid_wide); ++i) {
      struct drm_asahi_cmd_render c = base;
      c.samples = valid_wide[i].samples;
      c.utile_width_px = valid_wide[i].uw;
      c.utile_height_px = valid_wide[i].uh;
      c.sample_size_B = valid_wide[i].sample_B;
      c.layers = valid_wide[i].layers;
      memset(&out, 0xaa, sizeof(out));
      assert(hk_drm_render_command_g18_pack_priors(
         wide_feat | DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS, &c, 7, 11, &res,
         &out, &size));
      assert(size == sizeof(struct drm_asahi_cmd_render_g18));
      assert(out.legacy.legacy.legacy.samples == valid_wide[i].samples);
      assert(out.legacy.legacy.legacy.utile_width_px == valid_wide[i].uw);
      assert(out.legacy.legacy.legacy.utile_height_px == valid_wide[i].uh);
      assert(out.legacy.legacy.legacy.sample_size_B == valid_wide[i].sample_B);
      assert(out.legacy.legacy.legacy.layers == valid_wide[i].layers);
      assert(out.legacy.legacy.prior_vdm == 7 &&
             out.legacy.legacy.prior_cdm == 11);
   }

   /* Colourless wide passes still promote sample_size_B == 0 to 8. */
   struct drm_asahi_cmd_render wide_colourless = base;
   wide_colourless.samples = 4;
   wide_colourless.utile_width_px = 32;
   wide_colourless.utile_height_px = 16;
   wide_colourless.layers = 4;
   wide_colourless.sample_size_B = 0;
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack(wide_feat, &wide_colourless, &res,
                                         &out, &size));
   assert(out.legacy.legacy.legacy.sample_size_B == 8);

   /* Invalid bounds are still rejected under wide mode. */
   const struct {
      uint8_t samples;
      uint8_t uw, uh;
      uint8_t sample_B;
      uint16_t layers;
   } invalid_wide[] = {
      {0, 32, 32, 8, 1},    /* samples = 0 */
      {3, 32, 32, 8, 1},    /* samples = 3 */
      {8, 32, 16, 8, 1},    /* samples = 8 */
      {1, 32, 32, 8, 0},    /* layers = 0 */
      {1, 32, 32, 136, 1},  /* 1x > 128 KiB (136 KiB) */
      {1, 32, 32, 144, 1},  /* 1x > 128 KiB (144 KiB) */
      {2, 32, 32, 56, 1},   /* 2x > 96 KiB (112 KiB) */
      {4, 32, 16, 56, 1},   /* 4x > 96 KiB (112 KiB) */
      {4, 32, 16, 64, 1},   /* 4x > 96 KiB (128 KiB) */
      {4, 16, 16, 104, 1},  /* 4x > 96 KiB (104 KiB) */
      {1, 16, 32, 8, 1},    /* bad utile 16x32 */
      {1, 64, 32, 8, 1},    /* bad utile 64x32 */
      {1, 8, 8, 8, 1},      /* bad utile 8x8 */
      {1, 0, 0, 8, 1},      /* bad utile 0x0 */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(invalid_wide); ++i) {
      struct drm_asahi_cmd_render c = base;
      c.samples = invalid_wide[i].samples;
      c.utile_width_px = invalid_wide[i].uw;
      c.utile_height_px = invalid_wide[i].uh;
      c.sample_size_B = invalid_wide[i].sample_B;
      c.layers = invalid_wide[i].layers;
      assert(!hk_drm_render_command_g18_pack(wide_feat, &c, &res, &out, &size));
   }
}

static void
test_g18_render_staged_pack_and_rebase(void)
{
   const struct drm_asahi_cmd_render base = {
      .flags = DRM_ASAHI_RENDER_RSRC_SPEC_HI,
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .samples = 1,
      .sample_size_B = 8,
      .utile_width_px = 32,
      .utile_height_px = 32,
   };
   const struct drm_asahi_g18_render_resources res = {
      .version = 1,
      .flags = 3,
      .vertex_registers_16 = 64,
      .vertex_scratch_bytes = 528,
      .vertex_staging_16 = 8,
      .fragment_registers_16 = 48,
      .fragment_scratch_bytes = 256,
      .fragment_staging_16 = 4,
      .tile_registers_16 = {24, 28, 0, 0},
      .tile_staging_16 = {4, 4, 0, 0},
   };
   const struct drm_asahi_render_stage_prefixes sp = {
      .ta_cdm_barrier = 2,
      .ta_prior_cdm = 10,
      .ta_vdm_barrier = 3,
      .ta_prior_vdm = 20,
   };
   const uint64_t feats = DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
                          DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                          DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   struct agx_drm_cmd_render_g18_staged out;
   uint16_t size = 0;

   /* Missing exact-prior or stage-prefix feature bits are rejected. */
   assert(!hk_drm_render_command_g18_pack_staged(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
         DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2,
      &base, 41, 53, &res, &sp, &out, &size));
   assert(!hk_drm_render_command_g18_pack_staged(
      DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH |
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS,
      &base, 41, 53, &res, &sp, &out, &size));

   /* Non-zero reserved fields in stage_prefixes are rejected. */
   struct drm_asahi_render_stage_prefixes bad_sp = sp;
   bad_sp.reserved1 = 1;
   assert(!hk_drm_render_command_g18_pack_staged(
      feats, &base, 41, 53, &res, &bad_sp, &out, &size));

   /* Valid staged G18 render packs to 560 bytes with both flags and tails. */
   memset(&out, 0xaa, sizeof(out));
   assert(hk_drm_render_command_g18_pack_staged(feats, &base, 41, 53, &res, &sp,
                                                &out, &size));
   assert(size == sizeof(struct agx_drm_cmd_render_g18_staged));
   assert(size == 560);
   assert(out.g18.legacy.legacy.legacy.flags ==
          (DRM_ASAHI_RENDER_RSRC_SPEC_HI | DRM_ASAHI_RENDER_G18_RESOURCES |
           DRM_ASAHI_RENDER_STAGE_PREFIXES));
   assert(out.g18.legacy.legacy.prior_vdm == 41 &&
          out.g18.legacy.legacy.prior_cdm == 53);
   assert(out.g18.resources.vertex_scratch_bytes == 528 &&
          out.g18.resources.fragment_scratch_bytes == 256);
   assert(out.stage_prefixes.ta_vdm_barrier == 3 &&
          out.stage_prefixes.ta_prior_vdm == 20 &&
          out.stage_prefixes.ta_cdm_barrier == 2 &&
          out.stage_prefixes.ta_prior_cdm == 10);

   /* hk_drm_rebase_prior() rebases both main and TA stage prefixes on 560B
    * staged G18 renders while preserving G18 resources untouched. */
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = size,
      .vdm_barrier = 6,
      .cdm_barrier = 4,
   };
   const uint64_t initial[2] = {100, 200};
   /* Slice boundary at vdm_before=4, cdm_before=2:
    * - main vdm_barrier 6 > 4 -> 2, prior_vdm stays 41
    * - main cdm_barrier 4 > 2 -> 2, prior_cdm stays 53
    * - ta_vdm_barrier 3 <= 4 -> NONE, ta_prior_vdm becomes 100 + 3 = 103
    * - ta_cdm_barrier 2 <= 2 -> NONE, ta_prior_cdm becomes 200 + 2 = 202 */
   assert(hk_drm_rebase_prior(&hdr, &out, 4, 2, initial, true));
   assert(hdr.vdm_barrier == 2 && hdr.cdm_barrier == 2);
   assert(out.g18.legacy.legacy.prior_vdm == 41 &&
          out.g18.legacy.legacy.prior_cdm == 53);
   assert(out.stage_prefixes.ta_vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
          out.stage_prefixes.ta_prior_vdm == 103 &&
          out.stage_prefixes.ta_cdm_barrier == DRM_ASAHI_BARRIER_NONE &&
          out.stage_prefixes.ta_prior_cdm == 202);
   assert(out.g18.resources.vertex_scratch_bytes == 528 &&
          out.g18.resources.fragment_scratch_bytes == 256);

   /* Mismatched sizes/flags are refused atomically by hk_drm_rebase_prior(). */
   struct drm_asahi_cmd_header bad_hdr = hdr;
   bad_hdr.size = sizeof(struct drm_asahi_cmd_render_g18);
   assert(!hk_drm_rebase_prior(&bad_hdr, &out, 0, 0, initial, true));
   bad_hdr.size = sizeof(struct drm_asahi_cmd_render_staged);
   assert(!hk_drm_rebase_prior(&bad_hdr, &out, 0, 0, initial, true));

   struct agx_drm_cmd_render_g18_staged non_g18 = out;
   non_g18.g18.legacy.legacy.legacy.flags &= ~DRM_ASAHI_RENDER_G18_RESOURCES;
   bad_hdr = hdr;
   bad_hdr.size = sizeof(struct agx_drm_cmd_render_g18_staged);
   assert(!hk_drm_rebase_prior(&bad_hdr, &non_g18, 0, 0, initial, true));
}

static int
check_null_guards(void)
{
   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0x5a, sizeof(cmd));
   const struct hk_drm_render_resource_specs specs = {
      .bg = 0x100000001ULL,
      .eot = 0x200000002ULL,
   };
   hk_drm_render_resource_specs_pack(NULL, &cmd);
   hk_drm_render_resource_specs_pack(&specs, NULL);

   struct drm_asahi_cmd_compute base = {0};
   struct drm_asahi_cmd_compute_g18 out;
   uint16_t size = 0xbeef;
   if (hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       NULL, NULL, &out, &size) ||
       hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, NULL, NULL, &size) ||
       hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, NULL, &out, NULL)) {
      fprintf(stderr, "FAIL: null pointers accepted by g18 compute pack\n");
      return 1;
   }

   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(NULL);
   hk_drm_attachment_set_init(&set);
   hk_drm_attachment_set_copy(NULL, &set);
   hk_drm_attachment_set_copy(&set, NULL);
   if (hk_drm_attachment_set_add(NULL, 0x1000, 0x1000)) {
      fprintf(stderr, "FAIL: NULL set accepted by attachment_set_add\n");
      return 1;
   }

   const struct drm_asahi_attachment att = {0x1000, 0x1000};
   if (hk_drm_attachment_set_can_add(NULL, &att, 1, 16) ||
       hk_drm_attachment_set_can_add(&set, NULL, 1, 16)) {
      fprintf(stderr, "FAIL: NULL args accepted by attachment_set_can_add\n");
      return 1;
   }

   return 0;
}

static int
check_zls_pixel_bounds(void)
{
   if (hk_drm_g17p_zls_pixels(0, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(32, 0, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(0x8001, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_g17p_zls_pixels(32, 0x8001, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(0, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(32, 0, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(0x10001, 32, 0x1000, 0, 0, 0) != 0 ||
       hk_drm_m5_zls_pixels(32, 0x10001, 0x1000, 0, 0, 0) != 0) {
      fprintf(stderr, "FAIL: out-of-range ZLS pixels did not return 0\n");
      return 1;
   }

   if (hk_drm_g17p_zls_pixels(0x8000, 0x8000, 0x1000, 0, 0, 0) !=
          (UINT32_C(0x7fff) | (UINT32_C(0x7fff) << 15)) ||
       hk_drm_m5_zls_pixels(0x10000, 0x10000, 0x1000, 0, 0, 0) !=
          UINT32_C(0xffffffff)) {
      fprintf(stderr, "FAIL: maximum ZLS pixel dimensions mismatch\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_count_oob(void)
{
   const uint64_t src_canary_val = UINT64_C(0x1122334455667788);
   const uint64_t canary_val = UINT64_C(0xdeadbeefcafebabe);
   struct {
      struct hk_drm_attachment_set set;
      uint64_t canary[8];
   } src_box, dst_box, add_box;

   memset(&src_box, 0, sizeof(src_box));
   memset(&dst_box, 0, sizeof(dst_box));
   memset(&add_box, 0, sizeof(add_box));
   for (unsigned i = 0; i < 8; ++i) {
      src_box.canary[i] = src_canary_val;
      dst_box.canary[i] = canary_val;
      add_box.canary[i] = canary_val;
   }

   hk_drm_attachment_set_init(&src_box.set);
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i)
      src_box.set.list[i] =
         (struct drm_asahi_attachment){0x10000 + i * 0x4000, 0x1000};
   src_box.set.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS + 2;
   src_box.set.complete = true;

   hk_drm_attachment_set_copy(&dst_box.set, &src_box.set);
   for (unsigned i = 0; i < 8; ++i) {
      if (dst_box.canary[i] != canary_val) {
         fprintf(stderr, "FAIL: attachment_set_copy overwrote past list\n");
         return 1;
      }
   }
   if (dst_box.set.count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       dst_box.set.complete) {
      fprintf(stderr, "FAIL: attachment_set_copy kept OOB count=%u complete=%d\n",
              dst_box.set.count, dst_box.set.complete);
      return 1;
   }

   add_box.set = src_box.set;
   add_box.set.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS + 1;
   add_box.set.complete = true;
   if (hk_drm_attachment_set_add(&add_box.set, 0x900000, 0x1000)) {
      fprintf(stderr, "FAIL: attachment_set_add succeeded with OOB count\n");
      return 1;
   }
   for (unsigned i = 0; i < 8; ++i) {
      if (add_box.canary[i] != canary_val) {
         fprintf(stderr, "FAIL: attachment_set_add overwrote past list\n");
         return 1;
      }
   }
   if (add_box.set.count > HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       add_box.set.complete) {
      fprintf(stderr, "FAIL: attachment_set_add kept OOB count=%u complete=%d\n",
              add_box.set.count, add_box.set.complete);
      return 1;
   }

   return 0;
}

static int
check_attachment_existing_wrap(void)
{
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = UINT64_MAX - UINT64_C(0xfff),
      .size = UINT64_C(0x2000),
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: wrapping existing attachment accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0,
      .size = 0x1000,
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: null-pointer existing attachment accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   set.count = 1;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0x2000,
      .size = 0,
   };
   if (hk_drm_attachment_set_add(&set, 0x4000, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: zero-size existing attachment accepted\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_can_add_incomplete(void)
{
   /* Best-effort compute attachment sets start with complete == false
    * (hk_cs_create_at). can_add must still test coalescing against limit
    * while rejecting wrapping spans and oversized counts. */
   struct hk_drm_attachment_set set = {0};
   set.complete = false;
   assert(hk_drm_attachment_set_add(&set, 0x10000, 0x1000));
   assert(!set.complete);

   const struct drm_asahi_attachment one_new = {0x20000, 0x1000};
   if (!hk_drm_attachment_set_can_add(&set, &one_new, 1, 2) ||
       hk_drm_attachment_set_can_add(&set, &one_new, 1, 1)) {
      fprintf(stderr, "FAIL: can_add mishandled incomplete best-effort set\n");
      return 1;
   }

   const struct drm_asahi_attachment wrap_span = {UINT64_MAX - 0xfff, 0x2000};
   if (hk_drm_attachment_set_can_add(&set, &wrap_span, 1, 16)) {
      fprintf(stderr, "FAIL: can_add accepted 64-bit wrapping span\n");
      return 1;
   }

   const struct drm_asahi_attachment skip_slots[] = {
      {0, 0},
      {0, 0x1000},
      {0x20000, 0},
   };
   if (!hk_drm_attachment_set_can_add(&set, skip_slots, 3, 1)) {
      fprintf(stderr, "FAIL: can_add failed to skip empty/zero-size slots\n");
      return 1;
   }

   return 0;
}

static int
check_command_span_failure_and_align(void)
{
   uint8_t buf[64] = {0};
   size_t size = 0;
   append_command(buf, &size, DRM_ASAHI_CMD_RENDER, 0);
   /* Append truncated trailing header (4 bytes < 8-byte header). */
   memset(buf + size, 0xff, 4);
   size += 4;

   struct hk_drm_command_span span;
   if (hk_drm_next_command_span(buf, size, 0, 2, &span)) {
      fprintf(stderr, "FAIL: truncated command span unexpectedly succeeded\n");
      return 1;
   }
   if (span.hardware_count != 0 || span.render_count != 0 ||
       span.compute_count != 0 || span.first_hardware_offset != SIZE_MAX ||
       span.end_offset != 0) {
      fprintf(stderr,
              "FAIL: failed next_command_span left partial state "
              "(hw=%u render=%u compute=%u first=%zu end=%zu)\n",
              span.hardware_count, span.render_count, span.compute_count,
              span.first_hardware_offset, span.end_offset);
      return 1;
   }

   /* Odd-sized hardware payload leaves the following header unaligned. */
   size = 0;
   append_command(buf, &size, DRM_ASAHI_CMD_RENDER, 3);
   append_command(buf, &size, DRM_ASAHI_CMD_COMPUTE, 0);
   if (!hk_drm_next_command_span(buf, size, 0, 2, &span) ||
       span.hardware_count != 2 || span.render_count != 1 ||
       span.compute_count != 1 || span.first_hardware_offset != 0 ||
       span.end_offset != size) {
      fprintf(stderr, "FAIL: unaligned follow-on header span failed\n");
      return 1;
   }

   return 0;
}

static int
check_attachment_atomic_and_va48(void)
{
   const uint64_t va_limit = UINT64_C(1) << 48;

   /* 1. Partial mutation on error: when list[0] overlaps the new range and
    * list[1] is corrupted (wrapping), hk_drm_attachment_set_add() must fail
    * without dropping list[0] or shrinking set.count. */
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);
   set.count = 2;
   set.complete = true;
   set.list[0] = (struct drm_asahi_attachment){
      .pointer = 0x10000,
      .size = 0x2000,
   };
   set.list[1] = (struct drm_asahi_attachment){
      .pointer = UINT64_MAX - UINT64_C(0xfff),
      .size = UINT64_C(0x2000),
   };
   if (hk_drm_attachment_set_add(&set, 0x11000, 0x2000) || set.complete) {
      fprintf(stderr, "FAIL: add succeeded with wrapping list[1]\n");
      return 1;
   }
   if (set.count != 2 || set.list[0].pointer != 0x10000 ||
       set.list[0].size != 0x2000) {
      fprintf(stderr,
              "FAIL: failed add dropped valid list[0] (count=%u ptr=0x%llx sz=0x%llx)\n",
              set.count, (unsigned long long)set.list[0].pointer,
              (unsigned long long)set.list[0].size);
      return 1;
   }

   /* 2. 48-bit GPU VA span limits: exact top-of-48-bit span succeeds, crossing
    * or starting at (1ULL << 48) fails in both add() and can_add(). */
   hk_drm_attachment_set_init(&set);
   if (!hk_drm_attachment_set_add(&set, va_limit - 0x1000, 0x1000) ||
       set.count != 1 || !set.complete) {
      fprintf(stderr, "FAIL: valid top-of-48-bit attachment rejected\n");
      return 1;
   }

   if (hk_drm_attachment_set_add(&set, va_limit - 0x1000, 0x1001) ||
       set.complete) {
      fprintf(stderr, "FAIL: span crossing 48-bit VA limit accepted\n");
      return 1;
   }
   if (set.count != 1 || set.list[0].pointer != va_limit - 0x1000 ||
       set.list[0].size != 0x1000) {
      fprintf(stderr, "FAIL: rejected 48-bit span mutated existing entry\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   if (hk_drm_attachment_set_add(&set, va_limit, 0x1000) || set.complete) {
      fprintf(stderr, "FAIL: attachment at 1ULL<<48 accepted\n");
      return 1;
   }

   hk_drm_attachment_set_init(&set);
   const struct drm_asahi_attachment over48 = {
      .pointer = va_limit - 0x1000,
      .size = 0x1001,
   };
   if (hk_drm_attachment_set_can_add(&set, &over48, 1, 16)) {
      fprintf(stderr, "FAIL: can_add accepted span crossing 48-bit VA limit\n");
      return 1;
   }
   const struct drm_asahi_attachment exact48 = {
      .pointer = va_limit - 0x1000,
      .size = 0x1000,
   };
   if (!hk_drm_attachment_set_can_add(&set, &exact48, 1, 16)) {
      fprintf(stderr, "FAIL: can_add rejected valid top-of-48-bit span\n");
      return 1;
   }

   /* 3. can_add() with count == 0 must still reject a set containing corrupted
    * existing entries (zero/wrapping/above-48-bit). */
   struct hk_drm_attachment_set corrupt;
   hk_drm_attachment_set_init(&corrupt);
   corrupt.count = 1;
   corrupt.list[0] = (struct drm_asahi_attachment){
      .pointer = va_limit,
      .size = 0x1000,
   };
   if (hk_drm_attachment_set_can_add(&corrupt, NULL, 0, 16)) {
      fprintf(stderr, "FAIL: can_add(count=0) accepted corrupted existing entry\n");
      return 1;
   }

   return 0;
}

static int
check_aliasing_safety(void)
{
   /* 1. hk_drm_compute_command_g18_pack: in-place input/output aliasing must
    * stage locally instead of zeroing base/resources before copying. */
   struct drm_asahi_cmd_compute_g18 inplace;
   memset(&inplace, 0x55, sizeof(inplace));
   inplace.base.legacy = (struct drm_asahi_cmd_compute){
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x12340000),
      .cdm_ctrl_stream_end = UINT64_C(0x12340040),
   };
   inplace.resources = (struct drm_asahi_g18_compute_resources){
      .version = 2,
      .flags = 1,
      .registers_16 = 64,
      .scratch_bytes = 256,
   };
   uint16_t size = 0;
   if (!hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                        &inplace.base.legacy,
                                        &inplace.resources, &inplace, &size) ||
       size != sizeof(inplace) ||
       inplace.base.legacy.cdm_ctrl_stream_base != UINT64_C(0x12340000) ||
       inplace.base.legacy.cdm_ctrl_stream_end != UINT64_C(0x12340040) ||
       inplace.base.legacy.flags !=
          (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE |
           DRM_ASAHI_COMPUTE_G18_RESOURCES) ||
       inplace.base.prior_vdm != 0 || inplace.base.prior_cdm != 0 ||
       inplace.resources.version != 2 || inplace.resources.registers_16 != 64 ||
       inplace.resources.scratch_bytes != 256) {
      fprintf(stderr,
              "FAIL: in-place g18 compute pack clobbered aliased inputs "
              "(base=0x%llx ver=%u regs=%u)\n",
              (unsigned long long)inplace.base.legacy.cdm_ctrl_stream_base,
              inplace.resources.version, inplace.resources.registers_16);
      return 1;
   }

   /* Output-output aliasing (size_out overlapping out) must fail closed without
    * mutating either output. */
   union {
      struct drm_asahi_cmd_compute_g18 cmd;
      struct {
         uint8_t pad[16];
         uint16_t size_alias;
      } aliased;
   } g18_overlap;
   memset(&g18_overlap, 0x3c, sizeof(g18_overlap));
   const struct drm_asahi_cmd_compute base = {
      .flags = DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE,
      .cdm_ctrl_stream_base = UINT64_C(0x10000),
      .cdm_ctrl_stream_end = UINT64_C(0x10040),
   };
   const struct drm_asahi_g18_compute_resources res = {
      .version = 2,
      .registers_16 = 48,
   };
   struct drm_asahi_cmd_compute_g18 before_g18 = g18_overlap.cmd;
   if (hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                       &base, &res, &g18_overlap.cmd,
                                       &g18_overlap.aliased.size_alias)) {
      fprintf(stderr, "FAIL: overlapping out/size_out accepted in g18 pack\n");
      return 1;
   }
   if (memcmp(&g18_overlap.cmd, &before_g18, sizeof(before_g18)) != 0) {
      fprintf(stderr, "FAIL: rejected out/size_out overlap mutated out\n");
      return 1;
   }

   /* Positive control: adjacent non-overlapping out and size_out succeed. */
   struct {
      struct drm_asahi_cmd_compute_g18 cmd;
      uint16_t size;
   } adj = {0};
   if (!hk_drm_compute_command_g18_pack(DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                                        &base, &res, &adj.cmd, &adj.size) ||
       adj.size != sizeof(adj.cmd) || adj.cmd.resources.registers_16 != 48) {
      fprintf(stderr, "FAIL: adjacent out/size_out rejected in g18 pack\n");
      return 1;
   }

   /* 2. hk_drm_render_resource_specs_pack: specs overlapping cmd high words
    * must be staged before cmd is mutated. */
   union {
      struct drm_asahi_cmd_render cmd;
      struct {
         uint8_t pad[offsetof(struct drm_asahi_cmd_render, bg_eot_rsrc_spec_hi)];
         struct hk_drm_render_resource_specs specs;
      } aliased;
   } render_u;
   memset(&render_u, 0, sizeof(render_u));
   render_u.aliased.specs = (struct hk_drm_render_resource_specs){
      .bg = UINT64_C(0x1111111122222222),
      .eot = UINT64_C(0x3333333344444444),
      .partial_bg = UINT64_C(0x5555555566666666),
      .partial_eot = UINT64_C(0x7777777788888888),
   };
   hk_drm_render_resource_specs_pack(&render_u.aliased.specs, &render_u.cmd);
   if (render_u.cmd.bg.rsrc_spec != UINT32_C(0x22222222) ||
       render_u.cmd.eot.rsrc_spec != UINT32_C(0x44444444) ||
       render_u.cmd.partial_bg.rsrc_spec != UINT32_C(0x66666666) ||
       render_u.cmd.partial_eot.rsrc_spec != UINT32_C(0x88888888) ||
       render_u.cmd.bg_rsrc_spec_hi != UINT32_C(0x11111111) ||
       render_u.cmd.bg_eot_rsrc_spec_hi != UINT32_C(0x33333333) ||
       render_u.cmd.bg_partial_rsrc_spec_hi != UINT32_C(0x55555555) ||
       render_u.cmd.bg_eot_partial_rsrc_spec_hi != UINT32_C(0x77777777) ||
       !(render_u.cmd.flags & DRM_ASAHI_RENDER_RSRC_SPEC_HI)) {
      fprintf(stderr,
              "FAIL: aliased render_resource_specs_pack corrupted hi words "
              "(bg_hi=0x%x eot_hi=0x%x pbg_hi=0x%x peot_hi=0x%x)\n",
              render_u.cmd.bg_rsrc_spec_hi, render_u.cmd.bg_eot_rsrc_spec_hi,
              render_u.cmd.bg_partial_rsrc_spec_hi,
              render_u.cmd.bg_eot_partial_rsrc_spec_hi);
      return 1;
   }

   /* 3. hk_drm_next_command_span: span aliasing cmdbuf must parse before
    * writing *span. */
   union {
      struct hk_drm_command_span span;
      uint8_t buf[512];
   } span_u;
   memset(&span_u, 0, sizeof(span_u));
   size_t cmd_sz = 0;
   append_command(span_u.buf, &cmd_sz, DRM_ASAHI_CMD_RENDER, 16);
   append_command(span_u.buf, &cmd_sz, DRM_ASAHI_CMD_COMPUTE, 8);
   if (!hk_drm_next_command_span(span_u.buf, cmd_sz, 0, 2, &span_u.span) ||
       span_u.span.hardware_count != 2 || span_u.span.render_count != 1 ||
       span_u.span.compute_count != 1 ||
       span_u.span.first_hardware_offset != 0 ||
       span_u.span.end_offset != cmd_sz) {
      fprintf(stderr,
              "FAIL: aliased next_command_span clobbered cmdbuf before parse\n");
      return 1;
   }

   /* 4. hk_drm_attachment_set_copy: self-copy and partially overlapping copy
    * where dst->count aliases src->list[19] must preserve all entries. */
   union {
      struct {
         struct hk_drm_attachment_set dst;
         uint8_t tail[16];
      } a;
      struct {
         uint8_t pad[16];
         struct hk_drm_attachment_set src;
      } b;
   } att_u;
   memset(&att_u, 0, sizeof(att_u));
   hk_drm_attachment_set_init(&att_u.b.src);
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i) {
      att_u.b.src.list[i] = (struct drm_asahi_attachment){
         .pointer = UINT64_C(0x100000) + (uint64_t)i * 0x4000,
         .size = 0x1000,
      };
   }
   att_u.b.src.count = HK_DRM_MAX_FRAGMENT_ATTACHMENTS;
   att_u.b.src.complete = true;

   /* Self-copy positive check first. */
   hk_drm_attachment_set_copy(&att_u.b.src, &att_u.b.src);
   if (att_u.b.src.count != HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       !att_u.b.src.complete ||
       att_u.b.src.list[19].pointer != UINT64_C(0x100000) + 19 * 0x4000) {
      fprintf(stderr, "FAIL: self-copy of attachment set corrupted data\n");
      return 1;
   }

   /* Partial overlap where a.dst.count sits on b.src.list[19]. */
   hk_drm_attachment_set_copy(&att_u.a.dst, &att_u.b.src);
   if (att_u.a.dst.count != HK_DRM_MAX_FRAGMENT_ATTACHMENTS ||
       !att_u.a.dst.complete) {
      fprintf(stderr, "FAIL: overlapping attachment_set_copy corrupted header\n");
      return 1;
   }
   for (unsigned i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i) {
      const uint64_t want_ptr = UINT64_C(0x100000) + (uint64_t)i * 0x4000;
      if (att_u.a.dst.list[i].pointer != want_ptr ||
          att_u.a.dst.list[i].size != 0x1000) {
         fprintf(stderr,
                 "FAIL: overlapping attachment_set_copy corrupted list[%u]: "
                 "got (0x%llx, 0x%llx) want (0x%llx, 0x1000)\n",
                 i, (unsigned long long)att_u.a.dst.list[i].pointer,
                 (unsigned long long)att_u.a.dst.list[i].size,
                 (unsigned long long)want_ptr);
         return 1;
      }
   }

   return 0;
}

static int
check_rebase_prior_overflow_and_atomicity(void)
{
   const uint64_t initial[2] = {100, 200};
   const uint32_t vdm_before = 70000;
   const uint32_t cdm_before = 80000;
   const uint64_t slice_vdm_base = initial[0] + vdm_before;
   const uint64_t slice_cdm_base = initial[1] + cdm_before;

   /* 1. Compute command with overflowed intra-slice prior_vdm and prior_cdm. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_COMPUTE,
         .size = sizeof(struct drm_asahi_cmd_compute_with_prior),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_compute_with_prior c = {
         .prior_vdm = slice_vdm_base + 42,
         .prior_cdm = slice_cdm_base + 11,
      };
      if (!hk_drm_rebase_prior(&h, &c, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: compute prior_vdm/prior_cdm rebase failed\n");
         return 1;
      }
      if (h.vdm_barrier != 42 || c.prior_vdm != slice_vdm_base ||
          h.cdm_barrier != 11 || c.prior_cdm != slice_cdm_base) {
         fprintf(stderr,
                 "FAIL: compute overflow rebase got vdm=(%u,%llu) cdm=(%u,%llu)\n",
                 h.vdm_barrier, (unsigned long long)c.prior_vdm,
                 h.cdm_barrier, (unsigned long long)c.prior_cdm);
         return 1;
      }
   }

   /* 2. Staged render (G17P drm_asahi_cmd_render_staged) with overflowed
    *    prior_vdm, prior_cdm, ta_prior_vdm, and ta_prior_cdm. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(struct drm_asahi_cmd_render_staged),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_render_staged r = {
         .render = {
            .legacy = {
               .legacy = {.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES},
               .prior_vdm = slice_vdm_base + 7,
               .prior_cdm = slice_cdm_base + 23,
            },
         },
         .stage_prefixes = {
            .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_prior_vdm = slice_vdm_base + 5,
            .ta_prior_cdm = slice_cdm_base + 17,
         },
      };
      if (!hk_drm_rebase_prior(&h, &r, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: staged render rebase failed\n");
         return 1;
      }
      if (h.vdm_barrier != 7 || r.render.legacy.prior_vdm != slice_vdm_base ||
          h.cdm_barrier != 23 || r.render.legacy.prior_cdm != slice_cdm_base ||
          r.stage_prefixes.ta_vdm_barrier != 5 ||
          r.stage_prefixes.ta_prior_vdm != slice_vdm_base ||
          r.stage_prefixes.ta_cdm_barrier != 17 ||
          r.stage_prefixes.ta_prior_cdm != slice_cdm_base) {
         fprintf(stderr,
                 "FAIL: staged render rebase got hdr=(%u,%llu; %u,%llu) "
                 "ta=(%u,%llu; %u,%llu)\n",
                 h.vdm_barrier, (unsigned long long)r.render.legacy.prior_vdm,
                 h.cdm_barrier, (unsigned long long)r.render.legacy.prior_cdm,
                 r.stage_prefixes.ta_vdm_barrier,
                 (unsigned long long)r.stage_prefixes.ta_prior_vdm,
                 r.stage_prefixes.ta_cdm_barrier,
                 (unsigned long long)r.stage_prefixes.ta_prior_cdm);
         return 1;
      }
   }

   /* 3. Stage-prefixes render (M5 drm_asahi_cmd_render_with_stage_prefixes)
    *    with overflowed ta_prior_vdm and ta_prior_cdm. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(struct drm_asahi_cmd_render_with_stage_prefixes),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_render_with_stage_prefixes r = {
         .legacy = {
            .legacy = {.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES},
            .prior_vdm = slice_vdm_base + 3,
            .prior_cdm = slice_cdm_base + 9,
         },
         .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_prior_vdm = slice_vdm_base + 2,
         .ta_prior_cdm = slice_cdm_base + 6,
      };
      if (!hk_drm_rebase_prior(&h, &r, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: stage_prefixes render rebase failed\n");
         return 1;
      }
      if (h.vdm_barrier != 3 || r.legacy.prior_vdm != slice_vdm_base ||
          h.cdm_barrier != 9 || r.legacy.prior_cdm != slice_cdm_base ||
          r.ta_vdm_barrier != 2 || r.ta_prior_vdm != slice_vdm_base ||
          r.ta_cdm_barrier != 6 || r.ta_prior_cdm != slice_cdm_base) {
         fprintf(stderr,
                 "FAIL: stage_prefixes rebase got ta=(%u,%llu; %u,%llu)\n",
                 r.ta_vdm_barrier, (unsigned long long)r.ta_prior_vdm,
                 r.ta_cdm_barrier, (unsigned long long)r.ta_prior_cdm);
         return 1;
      }
   }

   /* 4. Compute-stage-barriers render (drm_asahi_cmd_render_with_stage_prior)
    *    with overflowed ta_prior_cdm. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(struct drm_asahi_cmd_render_with_stage_prior),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_render_with_stage_prior r = {
         .legacy = {
            .legacy = {.flags = DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS},
            .prior_cdm = slice_cdm_base + 25,
         },
         .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_prior_cdm = slice_cdm_base + 19,
      };
      if (!hk_drm_rebase_prior(&h, &r, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: compute-stage-barriers render rebase failed\n");
         return 1;
      }
      if (h.cdm_barrier != 25 || r.legacy.prior_cdm != slice_cdm_base ||
          r.ta_cdm_barrier != 19 || r.ta_prior_cdm != slice_cdm_base) {
         fprintf(stderr,
                 "FAIL: compute-stage-barriers got ta_cdm=(%u,%llu)\n",
                 r.ta_cdm_barrier, (unsigned long long)r.ta_prior_cdm);
         return 1;
      }
   }

   /* 5. Out-of-slice ta_prior_cdm / prior_vdm must fail atomically without
    *    mutating header barriers or priors. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(struct drm_asahi_cmd_render_staged),
         .vdm_barrier = 10,
         .cdm_barrier = 12,
      };
      struct drm_asahi_cmd_render_staged r = {
         .render = {
            .legacy = {
               .legacy = {.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES},
               .prior_vdm = 50,
               .prior_cdm = 60,
            },
         },
         .stage_prefixes = {
            .ta_vdm_barrier = 4,
            .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_prior_vdm = 10,
            .ta_prior_cdm = slice_cdm_base + DRM_ASAHI_BARRIER_NONE,
         },
      };
      const struct drm_asahi_cmd_header orig_h = h;
      const struct drm_asahi_cmd_render_staged orig_r = r;
      if (hk_drm_rebase_prior(&h, &r, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: out-of-slice ta_prior_cdm should be rejected\n");
         return 1;
      }
      if (memcmp(&h, &orig_h, sizeof(h)) != 0 ||
          memcmp(&r, &orig_r, sizeof(r)) != 0) {
         fprintf(stderr, "FAIL: failed rebase mutated header or payload\n");
         return 1;
      }
   }

   /* 6. Bad stage-prefix size must fail atomically without mutating header. */
   {
      struct drm_asahi_cmd_header h = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(struct drm_asahi_cmd_render_with_prior),
         .vdm_barrier = 10,
         .cdm_barrier = 12,
      };
      struct drm_asahi_cmd_render_with_prior r = {
         .legacy = {.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES},
         .prior_vdm = 50,
         .prior_cdm = 60,
      };
      const struct drm_asahi_cmd_header orig_h = h;
      const struct drm_asahi_cmd_render_with_prior orig_r = r;
      if (hk_drm_rebase_prior(&h, &r, vdm_before, cdm_before, initial, true)) {
         fprintf(stderr, "FAIL: short staged render size should be rejected\n");
         return 1;
      }
      if (memcmp(&h, &orig_h, sizeof(h)) != 0 ||
          memcmp(&r, &orig_r, sizeof(r)) != 0) {
         fprintf(stderr, "FAIL: bad-size rebase mutated header or payload\n");
         return 1;
      }
   }

   return 0;
}

static int
check_attachment_inplace_coalesce_and_overflow(void)
{
   /* 1. Full capacity set (HK_DRM_MAX_FRAGMENT_ATTACHMENTS disjoint spans):
    * adding a 21st disjoint span must fail atomically without mutating any
    * existing entry, while clearing set.complete. */
   struct hk_drm_attachment_set full;
   hk_drm_attachment_set_init(&full);
   for (uint32_t i = 0; i < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++i) {
      if (!hk_drm_attachment_set_add(&full, 0x10000 + (uint64_t)i * 0x4000,
                                     0x1000)) {
         fprintf(stderr, "FAIL: failed to populate attachment slot %u\n", i);
         return 1;
      }
   }
   assert(full.count == HK_DRM_MAX_FRAGMENT_ATTACHMENTS && full.complete);

   const struct hk_drm_attachment_set snapshot = full;
   struct hk_drm_attachment_set overflow = full;
   if (hk_drm_attachment_set_add(&overflow, 0x900000, 0x1000) ||
       overflow.complete) {
      fprintf(stderr, "FAIL: disjoint add past capacity succeeded\n");
      return 1;
   }
   if (overflow.count != snapshot.count ||
       memcmp(overflow.list, snapshot.list,
              snapshot.count * sizeof(snapshot.list[0])) != 0) {
      fprintf(stderr, "FAIL: rejected overflow add mutated set->list\n");
      return 1;
   }

   /* 2. Full capacity set: a bridging span overlapping slots 2..5 must succeed
    * in-place, collapsing 4 entries into 1 (count drops from 20 to 17). */
   const struct drm_asahi_attachment bridge = {
      .pointer = 0x10000 + 2 * 0x4000 + 0x800,
      .size = 3 * 0x4000,
   };
   if (!hk_drm_attachment_set_can_add(&full, &bridge, 1,
                                      HK_DRM_MAX_FRAGMENT_ATTACHMENTS - 3) ||
       hk_drm_attachment_set_can_add(&full, &bridge, 1,
                                     HK_DRM_MAX_FRAGMENT_ATTACHMENTS - 4)) {
      fprintf(stderr, "FAIL: can_add miscomputed in-place bridge collapse\n");
      return 1;
   }
   if (!hk_drm_attachment_set_add(&full, bridge.pointer, bridge.size) ||
       !full.complete || full.count != HK_DRM_MAX_FRAGMENT_ATTACHMENTS - 3) {
      fprintf(stderr,
              "FAIL: bridge merge at capacity failed (count=%u complete=%d)\n",
              full.count, full.complete);
      return 1;
   }
   const uint64_t expected_start = 0x10000 + 2 * 0x4000;
   const uint64_t expected_size = 3 * 0x4000 + 0x1000;
   bool found_merged = false;
   for (uint32_t i = 0; i < full.count; ++i) {
      if (full.list[i].pointer == expected_start &&
          full.list[i].size == expected_size) {
         found_merged = true;
         break;
      }
   }
   if (!found_merged) {
      fprintf(stderr, "FAIL: merged span [0x%llx, +0x%llx) missing\n",
              (unsigned long long)expected_start,
              (unsigned long long)expected_size);
      return 1;
   }

   /* 3. can_add(count=0) checks limit and existing entry validity without
    * mutating or accepting corrupted entries. */
   if (!hk_drm_attachment_set_can_add(&full, NULL, 0, full.count) ||
       hk_drm_attachment_set_can_add(&full, NULL, 0, full.count - 1)) {
      fprintf(stderr, "FAIL: can_add(count=0) limit check failed\n");
      return 1;
   }

   /* 4. Overlapping list[0] with corrupted list[3] must fail atomically and
    * leave every entry unmodified. */
   struct hk_drm_attachment_set partial;
   hk_drm_attachment_set_init(&partial);
   partial.count = 4;
   partial.list[0] = (struct drm_asahi_attachment){0x10000, 0x2000};
   partial.list[1] = (struct drm_asahi_attachment){0x20000, 0x2000};
   partial.list[2] = (struct drm_asahi_attachment){0x30000, 0x2000};
   partial.list[3] = (struct drm_asahi_attachment){0, 0x1000};
   const struct hk_drm_attachment_set partial_orig = partial;
   if (hk_drm_attachment_set_add(&partial, 0x11000, 0x10000) ||
       partial.complete) {
      fprintf(stderr, "FAIL: add succeeded despite corrupted list[3]\n");
      return 1;
   }
   if (partial.count != partial_orig.count ||
       memcmp(partial.list, partial_orig.list,
              partial_orig.count * sizeof(partial_orig.list[0])) != 0) {
      fprintf(stderr, "FAIL: failed add mutated earlier entries before list[3]\n");
      return 1;
   }
   if (hk_drm_attachment_set_can_add(&partial, NULL, 0, 16)) {
      fprintf(stderr, "FAIL: can_add(count=0) accepted null-pointer list[3]\n");
      return 1;
   }

   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-zls-pixel-bounds"))
         return check_zls_pixel_bounds();
      if (!strcmp(argv[1], "--check-attachment-count-oob"))
         return check_attachment_count_oob();
      if (!strcmp(argv[1], "--check-attachment-existing-wrap"))
         return check_attachment_existing_wrap();
      if (!strcmp(argv[1], "--check-attachment-can-add-incomplete"))
         return check_attachment_can_add_incomplete();
      if (!strcmp(argv[1], "--check-command-span-failure-and-align"))
         return check_command_span_failure_and_align();
      if (!strcmp(argv[1], "--check-attachment-atomic-and-va48"))
         return check_attachment_atomic_and_va48();
      if (!strcmp(argv[1], "--check-aliasing-safety"))
         return check_aliasing_safety();
      if (!strcmp(argv[1], "--check-rebase-prior-overflow"))
         return check_rebase_prior_overflow_and_atomicity();
      if (!strcmp(argv[1], "--check-attachment-inplace-coalesce"))
         return check_attachment_inplace_coalesce_and_overflow();
      fprintf(stderr, "Unknown check: %s\n", argv[1]);
      return 2;
   }

   test_uapi_extension_layout();
   test_exact_g17p_specs();
   test_field_order_and_flag_clear();
   test_submit_command_limit();
   test_g17p_zls_pixels_follow_backing_storage();
   test_g17p_inactive_zls_uses_neutral_depth();
   test_fragment_attachment_ranges();
   test_fragment_attachment_cover();
   test_attachment_set_can_add_limit();
   test_hardware_command_spans_skip_attachment_commands();
   test_legacy_kernel_command_boundaries();
   test_g18_compute_resources_feature_gate();
   test_g18_render_resources_feature_gate();
   test_g18_render_staged_pack_and_rebase();
   assert(check_null_guards() == 0);
   assert(check_zls_pixel_bounds() == 0);
   assert(check_attachment_count_oob() == 0);
   assert(check_attachment_existing_wrap() == 0);
   assert(check_attachment_can_add_incomplete() == 0);
   assert(check_command_span_failure_and_align() == 0);
   assert(check_attachment_atomic_and_va48() == 0);
   assert(check_aliasing_safety() == 0);
   assert(check_rebase_prior_overflow_and_atomicity() == 0);
   assert(check_attachment_inplace_coalesce_and_overflow() == 0);
   puts("Borealis DRM render resource specs: all checks passed");
   return 0;
}
