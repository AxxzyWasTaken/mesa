/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Which storage decompressions and metadata resets share one cache flush
 * (hk_storage_batch.h), and the records they leave in the compute stream. */
#include "hk_agx3b_storage_decomp.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_storage_batch.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define LAUNCH_RECORD 0xa5a5a5a5u
#define WEAK_RECORD   0x60000160u

static struct ail_layout
make_layout(uint32_t width, uint32_t height, uint32_t layers, unsigned samples,
            unsigned levels, enum pipe_format format)
{
   struct ail_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .sample_count_sa = samples,
      .levels = levels,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .renderable = true,
      .format = format,
   };
   ail_make_miptree(&layout);
   return layout;
}

/* As index_metadata() in compression.cl. */
static uint32_t
metadata_index(uint32_t x, uint32_t y, uint32_t width, uint32_t height)
{
   const uint32_t bits = util_logbase2_ceil(MIN2(width, height));
   const uint32_t mask = (1u << bits) - 1;
   const uint32_t major = width > height ? x : y;

   return ail_space_bits(x & mask) + (ail_space_bits(y & mask) << 1) +
          ((major & ~mask) << bits);
}

/* What a launch on one level writes stays inside that level of its layer. */
static void
check_footprints(struct ail_layout *layout)
{
   assert(layout->level_offsets_B[layout->levels] <= layout->layer_stride_B);
   assert(layout->layer_stride_B * layout->depth_px <=
          layout->metadata_offset_B);

   for (unsigned l = 0; l < layout->levels; ++l) {
      if (!ail_is_level_logically_compressed(layout, l))
         continue;

      const struct ail_tile tile = layout->tilesize_el[l];
      const uint32_t width = u_minify(layout->width_px, l);
      const uint32_t height = u_minify(layout->height_px, l);
      const uint32_t aligned_width = align(width, tile.width_el);
      uint64_t last_px = 0;
      for (uint32_t y = 0; y < height; ++y) {
         for (uint32_t x = 0; x < width; ++x) {
            const uint32_t tx = x % tile.width_el, ty = y % tile.height_el;
            const uint64_t px = (uint64_t)(y - ty) * aligned_width +
                                (uint64_t)(x - tx) * tile.height_el +
                                ail_space_bits(tx) + (ail_space_bits(ty) << 1);
            last_px = MAX2(last_px, px);
         }
      }
      assert((last_px + 1) * ail_get_blocksize_B(layout) *
                layout->sample_count_sa <=
             ail_get_level_size_B(layout, l));

      const uint32_t width_tl = ail_metadata_width_tl(layout, l);
      const uint32_t height_tl = ail_metadata_height_tl(layout, l);
      uint64_t last_tl = 0;
      for (uint32_t y = 0; y < height_tl; ++y) {
         for (uint32_t x = 0; x < width_tl; ++x) {
            last_tl = MAX2(last_tl,
                           (uint64_t)metadata_index(x, y, width_tl, height_tl));
         }
      }
      const uint64_t metadata_end =
         l + 1 < layout->levels &&
               ail_is_level_allocated_compressed(layout, l + 1)
            ? layout->level_offsets_compressed_B[l + 1]
            : layout->compression_layer_stride_B;
      assert(layout->level_offsets_compressed_B[l] + (last_tl + 1) * 8 <=
             metadata_end);
   }
}

static void
test_footprints(void)
{
   static const struct {
      uint32_t width, height, layers;
      unsigned samples, levels;
      enum pipe_format format;
   } images[] = {
      {16, 16, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM},
      {256, 256, 1, 1, 9, PIPE_FORMAT_R8G8B8A8_UNORM},
      {257, 129, 3, 1, 9, PIPE_FORMAT_R16G16B16A16_FLOAT},
      {33, 270, 2, 1, 9, PIPE_FORMAT_R8_UNORM},
      {960, 540, 1, 1, 10, PIPE_FORMAT_R11G11B10_FLOAT},
      {1000, 17, 6, 1, 10, PIPE_FORMAT_R32G32B32A32_FLOAT},
      {130, 97, 2, 2, 1, PIPE_FORMAT_R8G8B8A8_UNORM},
      {130, 97, 2, 4, 1, PIPE_FORMAT_R16G16B16A16_FLOAT},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct ail_layout layout =
         make_layout(images[i].width, images[i].height, images[i].layers,
                     images[i].samples, images[i].levels, images[i].format);
      check_footprints(&layout);
   }
}

static struct hk_storage_batch_op
make_op(const struct ail_layout *layout, uint64_t base, uint32_t level,
        uint32_t layer, uint32_t layer_count)
{
   return (struct hk_storage_batch_op){
      .layout = layout,
      .base = base,
      .level = level,
      .layer = layer,
      .layer_count = layer_count,
   };
}

static void
test_rules(void)
{
   const struct ail_layout layout =
      make_layout(256, 256, 8, 1, 9, PIPE_FORMAT_R8G8B8A8_UNORM);
   const struct ail_layout copy = layout;
   const struct ail_layout other =
      make_layout(256, 256, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM);
   const uint64_t base = UINT64_C(0x1000000000);
   const struct hk_storage_batch_op a = make_op(&layout, base, 1, 2, 3);

   const struct {
      struct hk_storage_batch_op op;
      bool disjoint;
   } cases[] = {
      /* A level or a layer range of its own. */
      {make_op(&layout, base, 0, 2, 3), true},
      {make_op(&layout, base, 1, 0, 2), true},
      {make_op(&layout, base, 1, 5, 3), true},
      {make_op(&copy, base, 2, 2, 3), true},
      /* The same subresource, or one that shares a layer with it. */
      {a, false},
      {make_op(&copy, base, 1, 2, 3), false},
      {make_op(&layout, base, 1, 0, 3), false},
      {make_op(&layout, base, 1, 4, 1), false},
      {make_op(&layout, base, 1, 0, 8), false},
      /* Other images: only their memory counts. */
      {make_op(&other, base, 0, 0, 1), false},
      {make_op(&layout, base + layout.size_B - 128, 0, 0, 1), false},
      {make_op(&other, base - other.size_B + 128, 0, 0, 1), false},
      {make_op(&layout, base + layout.size_B, 1, 2, 3), true},
      {make_op(&other, base - other.size_B, 0, 0, 1), true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      assert(hk_storage_batch_ops_disjoint(&a, &cases[i].op) ==
             cases[i].disjoint);
      assert(hk_storage_batch_ops_disjoint(&cases[i].op, &a) ==
             cases[i].disjoint);
   }

   /* Any earlier launch of the batch counts, not only the last. The one that
    * conflicts starts the next batch. */
   struct hk_storage_batch batch = {0};
   struct hk_storage_batch_op op = make_op(&layout, base, 0, 0, 8);
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 1);
   op.level = 1;
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 2);
   op.level = 0;
   assert(!hk_storage_batch_add(&batch, &op) && batch.count == 1);
   op.level = 1;
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 2);

   /* A full batch cannot vouch for another launch. */
   batch.count = 0;
   for (uint32_t i = 0; i < HK_STORAGE_BATCH_MAX_OPS; ++i) {
      op = make_op(&other, base + i * other.size_B, 0, 0, 1);
      assert(hk_storage_batch_add(&batch, &op) && batch.count == i + 1);
   }
   op.base += other.size_B;
   assert(!hk_storage_batch_add(&batch, &op) && batch.count == 1);
}

/* The records hk_dispatch_precomp_g17p() leaves for a direct launch. */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *cs = cmd->current_cs.cs;
   assert(!(barrier & (AGX_PREGFX | AGX_POSTGFX)));

   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   uint32_t *words = cs->current;
   const bool overlap =
      (barrier & AGX_BARRIER_OVERLAP) && !(barrier & AGX_BARRIER_ALL);
   if (overlap && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end &&
       (g18 ? cs->current == cs->strong_flush_end
            : cs->current == cs->weak_barrier_end)) {
      words--;
      if (g18)
         cs->strong_flush_end = NULL;
   }

   words[0] = LAUNCH_RECORD;
   words[1] = WEAK_RECORD;
   cs->current = &words[2];
   if (g18 || (barrier & AGX_BARRIER_ALL)) {
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(dev, false, packed));
      memcpy(&words[1], packed, sizeof(packed));
      if (g18) {
         cs->strong_flush_end = cs->current;
         cs->weak_barrier_end = NULL;
      } else {
         hk_cdm_note_g17p_inline_strong_tail(cmd, cs);
      }
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = overlap ? cs->current : NULL;
   cs->stats.cmds++;
}

struct stream_fixture {
   struct hk_device dev;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   uint8_t upload_buf[0x4000];
   uint32_t stream[0x1000];
};

/* Resets the metadata of two images in one batch, `again` resetting the second
 * one twice, and compares the stream with `expected`: L for a launch, w and S
 * for the ordering record and the strong flush. */
static void
check_stream(enum agx_chip chip, uint32_t perftest, bool alias, bool again,
             const char *expected)
{
   static struct stream_fixture f;
   memset(&f, 0, sizeof(f));
   f.dev.dev.chip = chip;
   f.dev.perftest = perftest;
   f.dev.may_alias_memory = alias;
   f.sampler_va.addr = UINT64_C(0x90000000);
   f.sampler_bo.va = &f.sampler_va;
   f.dev.samplers.table.bo = &f.sampler_bo;
   f.cmd.vk.base.device = &f.dev.vk;
   list_inithead(&f.cmd.control_streams);
   list_inithead(&f.cmd.uploader.main.bos);
   f.cmd.uploader.main.map = f.upload_buf;
   f.cmd.uploader.main.capacity = sizeof(f.upload_buf);
   f.cmd.uploader.main.base = UINT64_C(0x30000000);
   hk_g17p_storage_cmd_init(&f.cmd.g17p_storage);
   f.cs.cmd = &f.cmd;
   f.cs.type = HK_CS_CDM;
   f.cs.start = f.cs.current = f.stream;
   f.cs.end = f.stream + ARRAY_SIZE(f.stream);
   f.cmd.current_cs.cs = &f.cs;
   assert(hk_cmd_alias_scope(&f.cmd) == alias);

   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *image = &images[i];
      image->vk.image_type = VK_IMAGE_TYPE_2D;
      image->vk.extent = (VkExtent3D){64, 64, 1};
      image->vk.array_layers = 1;
      image->vk.mip_levels = 7;
      image->plane_count = 1;
      image->g17p_storage_decomp = true;
      image->planes[0].addr = UINT64_C(0x1000000000) + i * 0x1000000;
      image->planes[0].layout =
         make_layout(64, 64, 1, 1, 7, PIPE_FORMAT_R8G8B8A8_UNORM);
      /* 64x64, 32x32 and 16x16 are compressed. */
      assert(ail_is_level_logically_compressed(&image->planes[0].layout, 2));
      assert(!ail_is_level_logically_compressed(&image->planes[0].layout, 3));
   }

   /* An unrelated launch that the next one could overlap. */
   __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP, 0, NULL,
                              0);

   const VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = VK_REMAINING_MIP_LEVELS,
      .layerCount = VK_REMAINING_ARRAY_LAYERS,
   };
   struct hk_storage_batch batch = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images) + again; ++i) {
      assert(hk_g17p_storage_emit_image_range(&f.cmd, &batch,
                                              &images[MIN2(i, 1)], &range,
                                              true));
   }
   hk_g17p_storage_batch_end(&f.cmd, &batch);
   assert(batch.count == 0);
   assert(f.cs.current == f.cs.strong_flush_end);

   /* Nothing is left to flush. */
   void *end = f.cs.current;
   hk_g17p_storage_batch_end(&f.cmd, &batch);
   assert(f.cs.current == end);

   uint32_t strong;
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   static_assert(sizeof(packed) == sizeof(strong), "one-word CDM barrier");
   assert(hk_cdm_pack_visibility_flush(&f.dev, false, packed));
   memcpy(&strong, packed, sizeof(strong));

   char records[64];
   unsigned count = 0;
   for (uint32_t *w = f.stream; w < (uint32_t *)f.cs.current; ++w) {
      assert(count + 1 < sizeof(records));
      records[count++] = *w == LAUNCH_RECORD ? 'L'
                         : *w == WEAK_RECORD ? 'w'
                         : *w == strong      ? 'S'
                                             : '?';
   }
   records[count] = '\0';
   if (strcmp(records, expected)) {
      fprintf(stderr, "%s: stream %s, want %s\n", agx_chip_name(chip), records,
              expected);
      assert(!"unexpected records");
   }

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
}

static void
test_streams(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const bool g18 = agx_chip_is_agx3d(chips[i]);
      /* One flush for both images, and the record before the batch stays. */
      check_stream(chips[i], 0, false, false, g18 ? "LSLLLLLLS" : "LwLLLLLLS");
      /* The second reset of an image waits for the first. */
      check_stream(chips[i], 0, false, true,
                   g18 ? "LSLLLLLLSLLLS" : "LwLLLLLLSLLLS");
      check_stream(chips[i], HK_PERF_FULLCDMBARRIER, false, false,
                   g18 ? "LSLSLSLSLSLSLS" : "LwLSLSLSLSLSLS");
      if (hk_va_tagged_caches(chips[i]))
         check_stream(chips[i], 0, true, false,
                      g18 ? "LSLSLSLSLSLSLS" : "LwLSLSLSLSLSLS");
   }
}

int
main(void)
{
   test_footprints();
   test_rules();
   test_streams();
   puts("hk_storage_batch: ok");
   return 0;
}
