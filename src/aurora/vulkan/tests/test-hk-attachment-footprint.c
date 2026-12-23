/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_attachment_footprint.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Exact kernel overlap predicate (drm/aurora Footprint::overlaps & g17/hazard.rs). */
static bool
span_overlaps(const struct drm_asahi_attachment *a,
              const struct drm_asahi_attachment *b)
{
   const uint64_t a_end = a->pointer + a->size;
   const uint64_t b_end = b->pointer + b->size;
   return a->pointer < b_end && b->pointer < a_end;
}

static bool
spans_overlap(const struct hk_attachment_spans *a,
              const struct hk_attachment_spans *b)
{
   for (uint32_t i = 0; i < a->count; ++i) {
      for (uint32_t j = 0; j < b->count; ++j) {
         if (span_overlaps(&a->list[i], &b->list[j]))
            return true;
      }
   }
   return false;
}

static bool
set_overlaps(const struct hk_drm_attachment_set *a,
             const struct hk_drm_attachment_set *b)
{
   for (uint32_t i = 0; i < a->count; ++i) {
      for (uint32_t j = 0; j < b->count; ++j) {
         if (span_overlaps(&a->list[i], &b->list[j]))
            return true;
      }
   }
   return false;
}

static struct ail_layout
make_m5_layout(enum pipe_format format, uint32_t width, uint32_t height,
               uint32_t layers, uint8_t levels, bool compressed,
               bool mipmapped_z)
{
   struct ail_layout layout = {
      .policy = AIL_LAYOUT_POLICY_M5,
      .tiling = AIL_TILING_GPU,
      .compressed = compressed,
      .mipmapped_z = mipmapped_z,
      .format = format,
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .levels = levels,
      .sample_count_sa = 1,
      .writeable_image = !compressed,
      .renderable = true,
   };
   ail_make_miptree(&layout);
   return layout;
}

static void
assert_spans_inside_plane(const struct hk_attachment_spans *s, uint64_t base,
                          uint64_t size_B)
{
   assert(s->count >= 1 && s->count <= HK_ATTACHMENT_MAX_SPANS);
   for (uint32_t i = 0; i < s->count; ++i) {
      assert(s->list[i].size > 0);
      assert(s->list[i].pointer >= base);
      assert(s->list[i].pointer - base <= size_B);
      assert(s->list[i].size <= size_B - (s->list[i].pointer - base));
      assert((s->list[i].pointer % AIL_CACHELINE) == 0);
      assert((s->list[i].size % AIL_CACHELINE) == 0);
   }
}

/* (a) Disjoint layers and disjoint mips of a 32-layer / 6-mip R11G11B10F array
 * (including mip-tail POT levels) must produce strictly disjoint footprints. */
static void
test_r11_32layer_6mip_disjoint(void)
{
   const uint64_t base = UINT64_C(0x100000000);
   struct ail_layout layout =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 256, 256, 32, 6, false, false);
   assert(!layout.compressed);
   assert(layout.depth_px == 32);
   assert(layout.levels >= 6);
   assert(layout.mip_tail_first_lod < 6); /* Ensures mip tail is exercised. */

   /* All 32 layers x 6 mips are pairwise disjoint. */
   struct hk_attachment_spans grid[32][6];
   for (uint32_t layer = 0; layer < 32; ++layer) {
      for (uint32_t level = 0; level < 6; ++level) {
         assert(hk_attachment_plane_spans(&layout, base, level, 1, layer, 1,
                                          true, &grid[layer][level]));
         assert(grid[layer][level].count == 1);
         assert_spans_inside_plane(&grid[layer][level], base, layout.size_B);
         /* Strictly narrower than the whole plane. */
         assert(grid[layer][level].list[0].size < layout.size_B);
      }
   }

   for (uint32_t la = 0; la < 32; ++la) {
      for (uint32_t ma = 0; ma < 6; ++ma) {
         assert(spans_overlap(&grid[la][ma], &grid[la][ma]));
         for (uint32_t lb = la; lb < 32; ++lb) {
            for (uint32_t mb = 0; mb < 6; ++mb) {
               if (la == lb && ma == mb)
                  continue;
               assert(!spans_overlap(&grid[la][ma], &grid[lb][mb]));
            }
         }
      }
   }

   /* Verify exact byte bounds for a mip-tail level (level 5 = 8x8). */
   const uint64_t expected_ptr =
      base + 7 * layout.layer_stride_B + layout.level_offsets_B[5];
   const uint64_t expected_sz =
      layout.level_offsets_B[6] - layout.level_offsets_B[5];
   assert(grid[7][5].list[0].pointer == expected_ptr);
   assert(grid[7][5].list[0].size == expected_sz);

   /* Non-power-of-two 1920x1080x4 6-mip R11 array: distinct layers and mips
    * stay strictly disjoint and cacheline-aligned. */
   struct ail_layout npot =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 1920, 1080, 4, 6, false, false);
   struct hk_attachment_spans npot_spans[4][6];
   for (uint32_t layer = 0; layer < 4; ++layer) {
      for (uint32_t level = 0; level < 6; ++level) {
         assert(hk_attachment_plane_spans(&npot, base, level, 1, layer, 1,
                                          true, &npot_spans[layer][level]));
         assert(npot_spans[layer][level].count == 1);
         assert_spans_inside_plane(&npot_spans[layer][level], base, npot.size_B);
      }
   }
   for (uint32_t la = 0; la < 4; ++la) {
      for (uint32_t ma = 0; ma < 6; ++ma) {
         for (uint32_t lb = la; lb < 4; ++lb) {
            for (uint32_t mb = 0; mb < 6; ++mb) {
               if (la == lb && ma == mb)
                  continue;
               assert(!spans_overlap(&npot_spans[la][ma], &npot_spans[lb][mb]));
            }
         }
      }
   }
}

/* (b) Overlapping layers/mips and multi-layer views must overlap conservatively,
 * while disjoint multi-layer ranges remain disjoint. */
static void
test_overlapping_and_multilayer(void)
{
   const uint64_t base = UINT64_C(0x200000000);
   struct ail_layout layout =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 256, 256, 32, 6, false, false);

   struct hk_attachment_spans l0_m0, l1_m3, l2_m0, multi_0_2, multi_1_3,
      multi_2_4, multi_all;

   assert(hk_attachment_plane_spans(&layout, base, 0, 1, 0, 1, true, &l0_m0));
   assert(hk_attachment_plane_spans(&layout, base, 3, 1, 1, 1, true, &l1_m3));
   assert(hk_attachment_plane_spans(&layout, base, 0, 1, 2, 1, true, &l2_m0));
   assert(
      hk_attachment_plane_spans(&layout, base, 0, 1, 0, 2, true, &multi_0_2));
   assert(
      hk_attachment_plane_spans(&layout, base, 0, 1, 1, 2, true, &multi_1_3));
   assert(
      hk_attachment_plane_spans(&layout, base, 0, 1, 2, 2, true, &multi_2_4));
   assert(
      hk_attachment_plane_spans(&layout, base, 0, 1, 0, 32, true, &multi_all));

   /* Multi-layer [0, 2) covers whole layers 0..1, so it overlaps layer 0 mip 0
    * AND layer 1 mip 3 (different mip inside an overlapping layer) AND [1, 3). */
   assert(spans_overlap(&multi_0_2, &l0_m0));
   assert(spans_overlap(&multi_0_2, &l1_m3));
   assert(spans_overlap(&multi_0_2, &multi_1_3));

   /* Disjoint layer ranges remain disjoint. */
   assert(!spans_overlap(&multi_0_2, &l2_m0));
   assert(!spans_overlap(&multi_0_2, &multi_2_4));

   /* All-layers view falls back to single whole-plane span and overlaps all. */
   assert(multi_all.count == 1);
   assert(multi_all.list[0].pointer == base);
   assert(multi_all.list[0].size == layout.size_B);
   assert(spans_overlap(&multi_all, &l0_m0));
   assert(spans_overlap(&multi_all, &l1_m3));
   assert(spans_overlap(&multi_all, &l2_m0));
}

/* (c) Compressed color & depth/stencil metadata overlap handling. */
static void
test_compressed_metadata(void)
{
   const uint64_t base = UINT64_C(0x300000000);
   /* 256x256x8 compressed RGBA8 with 6 mips:
    * levels 0..4 (256, 128, 64, 32, 16) are allocated compressed;
    * level 5 (8x8) is in the uncompressed mip tail. */
   struct ail_layout color =
      make_m5_layout(PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, 8, 6, true, false);
   assert(color.compressed);
   assert(ail_is_level_allocated_compressed(&color, 0));
   assert(ail_is_level_allocated_compressed(&color, 4));
   assert(!ail_is_level_allocated_compressed(&color, 5));

   struct hk_attachment_spans l0_m0, l1_m0, l0_m1, l0_m4, l0_m5, l1_m5,
      multi_0_2, multi_2_4;
   assert(hk_attachment_plane_spans(&color, base, 0, 1, 0, 1, true, &l0_m0));
   assert(hk_attachment_plane_spans(&color, base, 0, 1, 1, 1, true, &l1_m0));
   assert(hk_attachment_plane_spans(&color, base, 1, 1, 0, 1, true, &l0_m1));
   assert(hk_attachment_plane_spans(&color, base, 4, 1, 0, 1, true, &l0_m4));
   assert(hk_attachment_plane_spans(&color, base, 5, 1, 0, 1, true, &l0_m5));
   assert(hk_attachment_plane_spans(&color, base, 5, 1, 1, 1, true, &l1_m5));
   assert(hk_attachment_plane_spans(&color, base, 0, 1, 0, 2, true, &multi_0_2));
   assert(hk_attachment_plane_spans(&color, base, 0, 1, 2, 2, true, &multi_2_4));

   assert(l0_m0.count == 2);
   assert(l1_m0.count == 2);
   assert(l0_m1.count == 2);
   assert(l0_m4.count == 2);
   assert(l0_m5.count == 2);
   assert(multi_0_2.count == 2);
   assert_spans_inside_plane(&l0_m0, base, color.size_B);
   assert_spans_inside_plane(&l1_m0, base, color.size_B);
   assert_spans_inside_plane(&l0_m5, base, color.size_B);

   /* Metadata span sits in [metadata_offset_B, size_B). */
   assert(l0_m0.list[1].pointer >= base + color.metadata_offset_B);
   assert(l1_m0.list[1].pointer >= base + color.metadata_offset_B);

   /* Distinct layers are disjoint in both data and compression metadata. */
   assert(!spans_overlap(&l0_m0, &l1_m0));
   assert(!spans_overlap(&l0_m5, &l1_m5));
   assert(!spans_overlap(&l0_m5, &l1_m0));
   assert(!spans_overlap(&multi_0_2, &multi_2_4));

   /* Distinct compressed mips of the same layer are disjoint in both data and
    * compression metadata. */
   assert(!spans_overlap(&l0_m0, &l0_m1));
   assert(!spans_overlap(&l0_m0, &l0_m4));
   assert(!spans_overlap(&l0_m1, &l0_m4));

   /* Uncompressed tail mip (level 5) of a compressed image conservatively
    * covers layer 0's full metadata buffer, so it overlaps compressed mips of
    * layer 0 (protecting against base-metadata descriptor aliasing) while
    * staying disjoint from layer 1. */
   assert(spans_overlap(&l0_m5, &l0_m0));
   assert(spans_overlap(&l0_m5, &l0_m4));
   assert(!spans_overlap(&l0_m5, &l1_m0));

   /* Multi-layer compressed view overlaps every mip of its layers. */
   assert(spans_overlap(&multi_0_2, &l0_m0));
   assert(spans_overlap(&multi_0_2, &l1_m0));
   assert(spans_overlap(&multi_0_2, &l1_m5));

   /* Single-layer, single-mip compressed image stays a single whole-plane span. */
   struct ail_layout single =
      make_m5_layout(PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1, true, false);
   struct hk_attachment_spans single_s;
   assert(hk_attachment_plane_spans(&single, base, 0, 1, 0, 1, true, &single_s));
   assert(single_s.count == 1);
   assert(single_s.list[0].pointer == base && single_s.list[0].size == single.size_B);

   /* Non-square compressed mip chain (64x16, 4 mips): levels 0..2 are
    * allocated compressed (distinct metadata slices); level 3 (8x2) is not
    * allocated compressed and conservatively covers the layer's metadata. */
   struct ail_layout rect =
      make_m5_layout(PIPE_FORMAT_R8G8B8A8_UNORM, 64, 16, 2, 4, true, false);
   assert(ail_is_level_allocated_compressed(&rect, 0));
   assert(ail_is_level_allocated_compressed(&rect, 2));
   assert(!ail_is_level_allocated_compressed(&rect, 3));
   struct hk_attachment_spans r0, r1, r2, r3, r1_l0;
   assert(hk_attachment_plane_spans(&rect, base, 0, 1, 0, 1, true, &r0));
   assert(hk_attachment_plane_spans(&rect, base, 1, 1, 0, 1, true, &r1));
   assert(hk_attachment_plane_spans(&rect, base, 2, 1, 0, 1, true, &r2));
   assert(hk_attachment_plane_spans(&rect, base, 3, 1, 0, 1, true, &r3));
   assert(hk_attachment_plane_spans(&rect, base, 0, 1, 1, 1, true, &r1_l0));
   assert(!spans_overlap(&r0, &r1));
   assert(!spans_overlap(&r0, &r2));
   assert(!spans_overlap(&r1, &r2));
   assert(spans_overlap(&r3, &r0));
   assert(spans_overlap(&r3, &r2));
   assert(!spans_overlap(&r3, &r1_l0));

   /* Compressed depth (Z32_FLOAT) & stencil (S8_UINT) 6-layer arrays. */
   struct ail_layout depth =
      make_m5_layout(PIPE_FORMAT_Z32_FLOAT, 512, 512, 6, 1, true, false);
   struct ail_layout stencil =
      make_m5_layout(PIPE_FORMAT_S8_UINT, 512, 512, 6, 1, true, false);
   const uint64_t depth_base = UINT64_C(0x400000000);
   const uint64_t stencil_base = depth_base + align64(depth.size_B, AIL_PAGESIZE);

   struct hk_attachment_spans d0, d1, s0, s1;
   assert(hk_attachment_plane_spans(&depth, depth_base, 0, 1, 0, 1, true, &d0));
   assert(hk_attachment_plane_spans(&depth, depth_base, 0, 1, 1, 1, true, &d1));
   assert(
      hk_attachment_plane_spans(&stencil, stencil_base, 0, 1, 0, 1, true, &s0));
   assert(
      hk_attachment_plane_spans(&stencil, stencil_base, 0, 1, 1, 1, true, &s1));
   assert(d0.count == 2 && d1.count == 2 && s0.count == 2 && s1.count == 2);
   assert(!spans_overlap(&d0, &d1));
   assert(!spans_overlap(&s0, &s1));
   assert(!spans_overlap(&d0, &s0));
   assert(spans_overlap(&d0, &d0));
}

/* Fail-closed fallbacks: 3D, sparse, unaligned, invalid subresources. */
static void
test_fail_closed_fallbacks(void)
{
   const uint64_t base = UINT64_C(0x500000000);

   /* 3D (mipmapped_z) falls back to whole-plane. */
   struct ail_layout vol =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 64, 64, 16, 4, false, true);
   struct hk_attachment_spans s;
   assert(hk_attachment_plane_spans(&vol, base, 0, 1, 0, 1, true, &s));
   assert(s.count == 1 && s.list[0].pointer == base && s.list[0].size == vol.size_B);

   /* Sparse residency falls back to whole-plane. */
   struct ail_layout sparse =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 256, 256, 8, 4, false, false);
   sparse.sparse_residency = true;
   assert(hk_attachment_plane_spans(&sparse, base, 0, 1, 0, 1, true, &s));
   assert(s.count == 1 && s.list[0].pointer == base && s.list[0].size == sparse.size_B);

   /* allow_narrow == false falls back to whole-plane. */
   struct ail_layout arr =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 256, 256, 8, 4, false, false);
   assert(hk_attachment_plane_spans(&arr, base, 0, 1, 0, 1, false, &s));
   assert(s.count == 1 && s.list[0].pointer == base && s.list[0].size == arr.size_B);

   /* Non-cacheline-aligned plane address falls back to whole-plane. */
   assert(hk_attachment_plane_spans(&arr, base + 0x40, 0, 1, 0, 1, true, &s));
   assert(s.count == 1 && s.list[0].pointer == base + 0x40 &&
          s.list[0].size == arr.size_B);

   /* Out-of-bounds layer or level falls back to whole-plane. */
   assert(hk_attachment_plane_spans(&arr, base, 0, 1, 8, 1, true, &s));
   assert(s.count == 1 && s.list[0].pointer == base && s.list[0].size == arr.size_B);
   assert(hk_attachment_plane_spans(&arr, base, 0, 0, 0, 1, true, &s));
   assert(s.count == 1 && s.list[0].pointer == base && s.list[0].size == arr.size_B);

   /* Zero address or zero size returns false. */
   assert(!hk_attachment_plane_spans(&arr, 0, 0, 1, 0, 1, true, &s));
   assert(s.count == 0);
}

/* Slot-budget protection: 10 distinct compressed array attachments into a
 * 16-slot budget must never drop an attachment or exceed 16 slots. */
static void
test_slot_budget_fallback(void)
{
   struct ail_layout comp =
      make_m5_layout(PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, 8, 4, true, false);
   struct hk_drm_attachment_set set;
   hk_drm_attachment_set_init(&set);

   const uint32_t max_slots = 16;
   const uint32_t total = 10;
   for (uint32_t i = 0; i < total; ++i) {
      const uint64_t addr = UINT64_C(0x600000000) + (uint64_t)i * 0x10000000ULL;
      const uint32_t remaining = total - 1 - i;
      assert(hk_drm_attachment_set_add_subresource(
         &set, &comp, addr, 0, 1, 0, 1, true, max_slots, remaining));
   }

   assert(set.complete);
   assert(set.count == max_slots);

   /* Every one of the 10 attachments' layer-0 mip-0 must be covered. */
   for (uint32_t i = 0; i < total; ++i) {
      const uint64_t addr = UINT64_C(0x600000000) + (uint64_t)i * 0x10000000ULL;
      struct hk_attachment_spans expected;
      assert(hk_attachment_plane_spans(&comp, addr, 0, 1, 0, 1, true, &expected));
      struct hk_drm_attachment_set probe;
      hk_drm_attachment_set_init(&probe);
      for (uint32_t j = 0; j < expected.count; ++j)
         assert(hk_drm_attachment_set_add(&probe, expected.list[j].pointer,
                                          expected.list[j].size));
      assert(set_overlaps(&set, &probe));
   }
}

/* End-to-end capture through hk_cs_capture_fragment_attachments(). */
static void
test_capture_fragment_attachments(void)
{
   struct agx_aurora_v2_state aurora = {
      .info = {
         .feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      },
   };
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.dev.chip = AGX_CHIP_G17C;
   dev.dev.aurora_v2 = &aurora;
   dev.dev.params.max_attachments = DRM_AURORA_MAX_ATTACHMENTS;
   assert(agx_uses_fragment_attachments(&dev.dev));

   /* 32-layer / 6-mip R11G11B10F array image. */
   struct hk_image r11_img;
   memset(&r11_img, 0, sizeof(r11_img));
   r11_img.vk.image_type = VK_IMAGE_TYPE_2D;
   r11_img.vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   r11_img.vk.extent = (VkExtent3D){256, 256, 1};
   r11_img.vk.mip_levels = 6;
   r11_img.vk.array_layers = 32;
   r11_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   r11_img.plane_count = 1;
   r11_img.planes[0].addr = UINT64_C(0x700000000);
   r11_img.planes[0].layout =
      make_m5_layout(PIPE_FORMAT_R11G11B10_FLOAT, 256, 256, 32, 6, false, false);

   struct hk_image_view v_l0_m0, v_l1_m0, v_l0_m1, v_l2_m0, v_l4_m0, v_multi;
   memset(&v_l0_m0, 0, sizeof(v_l0_m0));
   v_l0_m0.vk.image = &r11_img.vk;
   v_l0_m0.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   v_l0_m0.vk.base_mip_level = 0;
   v_l0_m0.vk.level_count = 1;
   v_l0_m0.vk.base_array_layer = 0;
   v_l0_m0.vk.layer_count = 1;
   v_l0_m0.planes[0].image_plane = 0;

   v_l1_m0 = v_l0_m0;
   v_l1_m0.vk.base_array_layer = 1;

   v_l0_m1 = v_l0_m0;
   v_l0_m1.vk.base_mip_level = 1;

   v_l2_m0 = v_l0_m0;
   v_l2_m0.vk.base_array_layer = 2;

   v_l4_m0 = v_l0_m0;
   v_l4_m0.vk.base_array_layer = 4;

   v_multi = v_l0_m0;
   v_multi.vk.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   v_multi.vk.base_array_layer = 0;
   v_multi.vk.layer_count = 4;

   struct hk_rendering_state render;
   struct hk_cs cs_l0_m0, cs_l1_m0, cs_l0_m1, cs_l2_m0, cs_l4_m0, cs_mv;
   memset(&cs_l0_m0, 0, sizeof(cs_l0_m0));
   memset(&cs_l1_m0, 0, sizeof(cs_l1_m0));
   memset(&cs_l0_m1, 0, sizeof(cs_l0_m1));
   memset(&cs_l2_m0, 0, sizeof(cs_l2_m0));
   memset(&cs_l4_m0, 0, sizeof(cs_l4_m0));
   memset(&cs_mv, 0, sizeof(cs_mv));

   /* Pass A: layer 0, mip 0. */
   memset(&render, 0, sizeof(render));
   render.layer_count = 1;
   render.color_att_count = 1;
   render.color_att[0].iview = &v_l0_m0;
   hk_drm_attachment_set_init(&cs_l0_m0.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_l0_m0);

   /* Pass B: layer 1, mip 0. */
   render.color_att[0].iview = &v_l1_m0;
   hk_drm_attachment_set_init(&cs_l1_m0.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_l1_m0);

   /* Pass C: layer 0, mip 1. */
   render.color_att[0].iview = &v_l0_m1;
   hk_drm_attachment_set_init(&cs_l0_m1.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_l0_m1);

   /* Pass D: layer 2, mip 0. */
   render.color_att[0].iview = &v_l2_m0;
   hk_drm_attachment_set_init(&cs_l2_m0.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_l2_m0);

   /* Pass E: layer 4, mip 0. */
   render.color_att[0].iview = &v_l4_m0;
   hk_drm_attachment_set_init(&cs_l4_m0.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_l4_m0);

   /* Pass F: sparse multiview (view_mask = 0b1010 -> pass_layers = 4, covers 0..3). */
   memset(&render, 0, sizeof(render));
   render.view_mask = 0b1010;
   render.layer_count = 0;
   render.color_att_count = 1;
   render.color_att[0].iview = &v_multi;
   hk_drm_attachment_set_init(&cs_mv.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_mv);

   assert(cs_l0_m0.fragment_attachments.complete);
   assert(cs_l1_m0.fragment_attachments.complete);
   assert(cs_l0_m1.fragment_attachments.complete);
   assert(cs_mv.fragment_attachments.complete);

   /* Distinct layers and distinct mips are disjoint. */
   assert(!set_overlaps(&cs_l0_m0.fragment_attachments,
                        &cs_l1_m0.fragment_attachments));
   assert(!set_overlaps(&cs_l0_m0.fragment_attachments,
                        &cs_l0_m1.fragment_attachments));
   assert(!set_overlaps(&cs_l1_m0.fragment_attachments,
                        &cs_l0_m1.fragment_attachments));

   /* Sparse multiview mask 0b1010 covers layers 0, 1, 2, 3 (including preserved
    * inactive layers 0 and 2) and is disjoint from layer 4. */
   assert(set_overlaps(&cs_mv.fragment_attachments, &cs_l0_m0.fragment_attachments));
   assert(set_overlaps(&cs_mv.fragment_attachments, &cs_l1_m0.fragment_attachments));
   assert(set_overlaps(&cs_mv.fragment_attachments, &cs_l2_m0.fragment_attachments));
   assert(set_overlaps(&cs_mv.fragment_attachments, &cs_l0_m1.fragment_attachments));
   assert(!set_overlaps(&cs_mv.fragment_attachments, &cs_l4_m0.fragment_attachments));

   /* Seven compressed resident views consume 14 slots. Adding seven
    * direct resolves must rebudget the original metadata splits.
    */
   struct hk_image images[14];
   struct hk_image_view views[14];
   memset(&render, 0, sizeof(render));
   render.layer_count = 1;
   render.color_att_count = 7;
   dev.dev.params.max_attachments = 16;
   for (unsigned i = 0; i < 14; ++i) {
      images[i] = r11_img;
      images[i].planes[0].addr = UINT64_C(0x600000000) + i * UINT64_C(0x10000000);
      images[i].planes[0].layout =
         make_m5_layout(PIPE_FORMAT_R8G8B8A8_UNORM, 256, 256, 8, 4, true, false);
      views[i] = v_l0_m0;
      views[i].vk.image = &images[i].vk;
      if (i < 7)
         render.color_att[i].iview = &views[i];
   }
   hk_drm_attachment_set_init(&cs_mv.fragment_attachments);
   hk_cs_capture_fragment_attachments(&dev, &render, &cs_mv);
   assert(cs_mv.fragment_attachments.count == 14);

   render.g17p_direct_color_resolve = true;
   for (unsigned i = 0; i < 7; ++i)
      render.color_att[i].resolve_iview = &views[i + 7];
   hk_cs_add_direct_resolves(&dev, &render, &cs_mv);
   assert(cs_mv.fragment_attachments.complete);
   assert(cs_mv.fragment_attachments.count == 16);
   for (unsigned i = 0; i < 14; ++i) {
      struct hk_drm_attachment_set probe;
      hk_drm_attachment_set_init(&probe);
      assert(hk_drm_attachment_set_add(&probe, images[i].planes[0].addr,
                                       images[i].planes[0].layout.size_B));
      assert(set_overlaps(&probe, &cs_mv.fragment_attachments));
   }
}

int
main(void)
{
   test_r11_32layer_6mip_disjoint();
   test_overlapping_and_multilayer();
   test_compressed_metadata();
   test_fail_closed_fallbacks();
   test_slot_budget_fallback();
   test_capture_fragment_attachments();
   printf("hk_attachment_footprint: PASS\n");
   return 0;
}
