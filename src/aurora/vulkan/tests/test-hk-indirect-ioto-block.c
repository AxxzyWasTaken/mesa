/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only tests for the memory of GPU-built indirect Ioto programs: a
 * recording uses a bounded part of the USC window however many records it
 * draws, and the builders that overwrite programs wait for their renders. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_ioto_arena_core.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

#define ALIGNMENT 64u
#define MIB       (1024u * 1024u)

/* One recording of GravityMark with 200000 asteroids: 52 multi-draws of 65535
 * records with a program of 384 bytes each. Three such recordings in flight
 * need more than the 4 GiB USC window if every record keeps its program. */
static void
test_bounded(void)
{
   const uint32_t calls = 52, records = 65535, stride = 384;
   const size_t size = (size_t)records * stride;
   assert((uint64_t)size * calls * 3 > UINT64_C(3700) * MIB);

   struct hk_ioto_block block = {.base = 0x100000, .capacity = 128 * MIB};
   struct hk_ioto_arena_span in_render[16];
   uint32_t render_spans = 0, renders = 1, recycled_calls = 0;

   for (uint32_t c = 0; c < calls; ++c) {
      struct hk_ioto_arena_span span;
      const struct hk_ioto_block before = block;
      enum hk_ioto_block_result res = hk_ioto_block_place(
         &block, size, ALIGNMENT, render_spans != 0, &span);
      if (res == HK_IOTO_BLOCK_END_RENDER) {
         /* Nothing changes until the render has ended. */
         assert(!memcmp(&before, &block, sizeof(block)));
         renders++;
         render_spans = 0;
         res = hk_ioto_block_place(&block, size, ALIGNMENT, false, &span);
      }
      assert(res == HK_IOTO_BLOCK_PLACED);
      assert(span.offset % ALIGNMENT == 0);
      assert(span.next_offset - span.offset == size);
      assert(span.next_offset <= block.capacity);

      /* The draws of one render never share memory. */
      for (uint32_t i = 0; i < render_spans; ++i) {
         assert(span.offset >= in_render[i].next_offset ||
                span.next_offset <= in_render[i].offset);
      }
      assert(render_spans < ARRAY_SIZE(in_render));
      in_render[render_spans++] = span;

      hk_ioto_block_commit(&block, &span);
      assert(block.cursor == span.next_offset);
      /* Overwriting starts with the second render. */
      assert(block.recycled == (renders > 1));
      recycled_calls += block.recycled;
   }

   assert(block.capacity == 128 * MIB);
   assert(renders == DIV_ROUND_UP(calls, block.capacity / size));
   assert(recycled_calls == calls - block.capacity / size);
}

static void
test_place_edges(void)
{
   struct hk_ioto_arena_span span = {.offset = 7, .next_offset = 9};
   struct hk_ioto_block block = {.capacity = 4096};

   /* Larger than the block, and nothing at all. */
   assert(hk_ioto_block_place(&block, 4097, ALIGNMENT, false, &span) ==
          HK_IOTO_BLOCK_TOO_LARGE);
   assert(hk_ioto_block_place(&block, 4097, ALIGNMENT, true, &span) ==
          HK_IOTO_BLOCK_TOO_LARGE);
   assert(hk_ioto_block_place(&block, 0, ALIGNMENT, false, &span) ==
          HK_IOTO_BLOCK_TOO_LARGE);
   assert(span.offset == 7 && span.next_offset == 9);

   /* An exact fit is not a reuse. */
   assert(hk_ioto_block_place(&block, 4096, ALIGNMENT, false, &span) ==
          HK_IOTO_BLOCK_PLACED);
   hk_ioto_block_commit(&block, &span);
   assert(span.offset == 0 && block.cursor == 4096 && !block.recycled);

   /* The open render still runs the programs; a later one does not. */
   assert(hk_ioto_block_place(&block, 64, ALIGNMENT, true, &span) ==
          HK_IOTO_BLOCK_END_RENDER);
   assert(hk_ioto_block_place(&block, 64, ALIGNMENT, false, &span) ==
          HK_IOTO_BLOCK_PLACED);
   hk_ioto_block_commit(&block, &span);
   assert(span.offset == 0 && block.cursor == 64 && block.recycled);

   /* Room after that is still memory of an earlier render. */
   assert(hk_ioto_block_place(&block, 64, ALIGNMENT, true, &span) ==
          HK_IOTO_BLOCK_PLACED);
   hk_ioto_block_commit(&block, &span);
   assert(span.offset == 64 && block.recycled);
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   uint8_t streams[8][256];
   unsigned stream_count;
};

static struct fixture g_fixture;

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint32_t generation)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = chip;
   f->pdev.dev.params.gpu_generation = generation;
   f->pdev.dev.params.num_clusters_total = 2;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = generation;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                                DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.control_streams);
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
}

static struct hk_cs *
create_stream(struct fixture *f, struct hk_cs **slot, bool compute)
{
   assert(f->stream_count < ARRAY_SIZE(f->streams));
   uint8_t *buf = f->streams[f->stream_count++];
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs);
   cs->cmd = &f->cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   cs->start = buf;
   cs->current = buf + 64;
   cs->end = buf + sizeof(f->streams[0]);
   cs->stats.cmds = 1;
   cs->stats.calls = 1;

   if (compute)
      list_addtail(&cs->node, &f->cmd.current_cs.gfx->node);
   else
      list_addtail(&cs->node, &f->cmd.control_streams);
   *slot = cs;
   hk_sync_stream_created(&f->cmd, cs, slot, compute);
   return cs;
}

static struct hk_cs *
begin_render(struct fixture *f)
{
   f->cmd.current_cs.gfx = NULL;
   f->cmd.current_cs.pre_gfx = NULL;
   hk_sync_begin_rendering(&f->cmd, false);
   return create_stream(f, &f->cmd.current_cs.gfx, false);
}

static struct hk_cs *
create_builder(struct fixture *f)
{
   f->cmd.state.indirect_vdm_recording = true;
   struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true);
   f->cmd.state.indirect_vdm_recording = false;
   return pre;
}

/* No API barrier separates the renders, so nothing else makes the builder of
 * the third one wait for the first two. */
static void
test_builder_waits(enum agx_chip chip, uint32_t generation)
{
   struct fixture *f = &g_fixture;
   fixture_init(f, chip, generation);

   begin_render(f);
   hk_sync_end_rendering(&f->cmd, false);
   struct hk_cs *second = begin_render(f);
   hk_sync_end_rendering(&f->cmd, false);

   struct hk_cs *third = begin_render(f);
   struct hk_cs *pre = create_builder(f);
   assert(!pre->sync.dep[HK_SYNC_VDM].cut);
   assert(!pre->sync.dep_ta[HK_SYNC_VDM].cut);

   /* As if the render had started without the invalidate. */
   uint32_t barrier = 0;
   third->agx3_vdm_barrier_ptr = (void *)&barrier;
   third->sync.usc_inval_elided = true;
   f->cmd.sync.usc_inval_vdm = second;

   hk_sync_pre_gfx_overwrites_programs(&f->cmd, pre);

   /* The latest earlier render covers the first; the open one is not
    * waited for, it runs after its builder. */
   assert(pre->sync.dep[HK_SYNC_VDM].cut == second);
   assert(pre->sync.dep_ta[HK_SYNC_VDM].cut == second);
   assert(!third->sync.usc_inval_elided);
   assert(barrier & AGX_VDM_BARRIER_CORE_USC_INVAL);
   assert(!f->cmd.sync.usc_inval_vdm);

   third->agx3_vdm_barrier_ptr = NULL;
   hk_sync_end_rendering(&f->cmd, false);
   fixture_fini(f);
}

/* The first render of a recording has nothing to wait for. */
static void
test_builder_first(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f, AGX_CHIP_G16G, 16);

   begin_render(f);
   struct hk_cs *pre = create_builder(f);
   hk_sync_pre_gfx_overwrites_programs(&f->cmd, pre);
   assert(!pre->sync.dep[HK_SYNC_VDM].cut);
   assert(!pre->sync.dep_ta[HK_SYNC_VDM].cut);

   hk_sync_end_rendering(&f->cmd, false);
   fixture_fini(f);
}

int
main(void)
{
   test_bounded();
   test_place_edges();
   test_builder_waits(AGX_CHIP_G15S, 15);
   test_builder_waits(AGX_CHIP_G16G, 16);
   test_builder_waits(AGX_CHIP_G17P, 17);
   test_builder_waits(AGX_CHIP_G17S, 17);
   test_builder_waits(AGX_CHIP_G18G, 18);
   test_builder_first();
   printf("test-hk-indirect-ioto-block: all tests passed\n");
   return 0;
}
