/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only unit tests for per-session transform feedback offset allocation in
 * hk_begin_end_xfb() so overlapping pre-graphics streams of independent render
 * passes in one command buffer cannot clobber each other's XFB byte offsets. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/libagx/query.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"

static unsigned checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

struct dispatch_record {
   enum libagx_program idx;
   enum agx_barrier barrier;
   uint32_t grid_x;
   struct libagx_xfb_counter_copy params;
};

static struct dispatch_record last_dispatch;
static unsigned dispatch_count;

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(idx == LIBAGX_COPY_XFB_COUNTERS);
   assert(data && data_size == sizeof(uint64_t));

   uint64_t params_gpu = 0;
   memcpy(&params_gpu, data, sizeof(params_gpu));
   assert(params_gpu >= cmd->uploader.main.base);
   uint64_t offset = params_gpu - cmd->uploader.main.base;
   assert(offset + sizeof(struct libagx_xfb_counter_copy) <=
          cmd->uploader.main.capacity);

   dispatch_count++;
   last_dispatch.idx = idx;
   last_dispatch.barrier = barrier;
   last_dispatch.grid_x = grid.count[0];
   memcpy(&last_dispatch.params, (const uint8_t *)cmd->uploader.main.map + offset,
          sizeof(last_dispatch.params));
}

struct test_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   uint8_t main_pool[0x4000];
   struct hk_cs stages[HK_GS_STAGES];
   uint8_t stage_mem[HK_GS_STAGES][0x4000];
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.vdm_allocations);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.oq_ends, NULL);
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   f->cmd.uploader.main.map = f->main_pool;
   f->cmd.uploader.main.base = UINT64_C(0x10000000);
   f->cmd.uploader.main.capacity = sizeof(f->main_pool);
   f->cmd.uploader.main.offset = 0;

   for (unsigned i = 0; i < HK_GS_STAGES; ++i) {
      f->stages[i] = (struct hk_cs){
         .cmd = &f->cmd,
         .type = HK_CS_CDM,
         .start = f->stage_mem[i],
         .current = f->stage_mem[i],
         .end = f->stage_mem[i] + sizeof(f->stage_mem[i]),
      };
      f->cmd.gs_batch.stages[i] = &f->stages[i];
   }

   dispatch_count = 0;
   memset(&last_dispatch, 0, sizeof(last_dispatch));
}

static void
fixture_fini(struct test_fixture *f)
{
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.oq_ends);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
}

static bool
ranges_disjoint(uint64_t a, uint64_t b, uint64_t size)
{
   return (a + size <= b) || (b + size <= a);
}

static int
test_chip(enum agx_chip chip)
{
   struct test_fixture f;
   fixture_init(&f, chip);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_buffer counter_buf = {0};
   counter_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   counter_buf.vk.base.device = &f.dev.vk;
   counter_buf.vk.size = 0x1000;
   counter_buf.vk.device_address = UINT64_C(0x40000000);
   VkBuffer counter_handle = hk_buffer_to_handle(&counter_buf);
   const VkDeviceSize counter_off0 = 0x40;
   const VkDeviceSize counter_off1 = 0x80;

   struct hk_cs pre_gfx = {
      .cmd = &f.cmd,
      .type = HK_CS_CDM,
   };
   f.cmd.current_cs.pre_gfx = &pre_gfx;

   /* Copies that join the geometry shader batch leave ordering to it. */
   const bool batch = hk_xfb_counters_batchable(chip);
   const enum agx_barrier expected_barrier =
      batch ? (AGX_BARRIER_OVERLAP | AGX_PREGFX)
      : agx_chip_cdm_pure_ssbo_weak(chip) ? (AGX_BARRIER_NONE | AGX_PREGFX)
                                          : (AGX_BARRIER_ALL | AGX_PREGFX);
   const bool expect_weak = !batch && !(expected_barrier & AGX_BARRIER_ALL);

   /* Session 0: begin without counter buffers, end with counter buffer 0. */
   hk_CmdBeginTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
   const uint64_t offs0 = f.cmd.state.gfx.xfb_offsets;
   CHECK(offs0 != 0);
   CHECK(f.cmd.state.gfx.xfb_enabled);
   CHECK(dispatch_count == 1);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(pre_gfx.pre_gfx_needs_end_flush == expect_weak);
   CHECK(last_dispatch.grid_x == 4);
   /* The load is pending right away, for a barrier ahead of the first draw. */
   CHECK(f.cmd.gs_batch.xfb == batch);
   CHECK(f.cmd.gs_batch.draws == (batch ? 1 : 0));
   for (unsigned i = 0; i < 4; ++i) {
      CHECK(last_dispatch.params.dest[i] == offs0 + i * sizeof(uint32_t));
      CHECK(last_dispatch.params.src[i] == 0);
   }

   hk_CmdEndTransformFeedbackEXT(cb, 0, 1, &counter_handle, &counter_off0);
   CHECK(!f.cmd.state.gfx.xfb_enabled);
   CHECK(f.cmd.state.gfx.xfb_offsets == offs0);
   CHECK(dispatch_count == 2);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(last_dispatch.grid_x == 1);
   CHECK(last_dispatch.params.dest[0] ==
         counter_buf.vk.device_address + counter_off0);
   CHECK(last_dispatch.params.src[0] == offs0);

   /* Session 1 (e.g. a second independent render pass in the same command
    * buffer): must allocate a fresh, disjoint 16-byte offset block so its
    * pre-graphics initialization cannot race with session 0's pre-GS write. */
   hk_CmdBeginTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
   const uint64_t offs1 = f.cmd.state.gfx.xfb_offsets;
   CHECK(offs1 != 0);
   CHECK(ranges_disjoint(offs0, offs1, 4 * sizeof(uint32_t)));
   CHECK(f.cmd.state.gfx.xfb_enabled);
   CHECK(dispatch_count == 3);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(last_dispatch.grid_x == 4);
   for (unsigned i = 0; i < 4; ++i) {
      CHECK(last_dispatch.params.dest[i] == offs1 + i * sizeof(uint32_t));
      CHECK(last_dispatch.params.src[i] == 0);
   }

   hk_CmdEndTransformFeedbackEXT(cb, 0, 1, &counter_handle, &counter_off1);
   CHECK(!f.cmd.state.gfx.xfb_enabled);
   CHECK(dispatch_count == 4);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(last_dispatch.grid_x == 1);
   CHECK(last_dispatch.params.dest[0] ==
         counter_buf.vk.device_address + counter_off1);
   CHECK(last_dispatch.params.src[0] == offs1);

   /* Session 2 via *2EXT with a resume counter on binding 1. */
   const VkBindTransformFeedbackBuffer2InfoEXT info2 = {
      .sType = VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
      .addressRange = {
         .address = UINT64_C(0x50000100),
         .size = sizeof(uint32_t),
      },
   };
   hk_CmdBeginTransformFeedback2EXT(cb, 1, 1, &info2);
   const uint64_t offs2 = f.cmd.state.gfx.xfb_offsets;
   CHECK(offs2 != 0);
   CHECK(ranges_disjoint(offs0, offs2, 4 * sizeof(uint32_t)));
   CHECK(ranges_disjoint(offs1, offs2, 4 * sizeof(uint32_t)));
   CHECK(dispatch_count == 5);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(last_dispatch.grid_x == 4);
   for (unsigned i = 0; i < 4; ++i)
      CHECK(last_dispatch.params.dest[i] == offs2 + i * sizeof(uint32_t));
   CHECK(last_dispatch.params.src[0] == 0);
   CHECK(last_dispatch.params.src[1] == UINT64_C(0x50000100));
   CHECK(last_dispatch.params.src[2] == 0);
   CHECK(last_dispatch.params.src[3] == 0);

   hk_CmdEndTransformFeedback2EXT(cb, 1, 1, &info2);
   CHECK(!f.cmd.state.gfx.xfb_enabled);
   CHECK(dispatch_count == 6);
   CHECK(last_dispatch.barrier == expected_barrier);
   CHECK(last_dispatch.grid_x == 1);
   CHECK(last_dispatch.params.dest[0] == UINT64_C(0x50000100));
   CHECK(last_dispatch.params.src[0] == offs2 + sizeof(uint32_t));

   /* Alias-scope and FULLCDMBARRIER guards must fall back to AGX_BARRIER_ALL
    * even on single-die coherent chips and leave pre_gfx_needs_end_flush clear. */
   pre_gfx.pre_gfx_needs_end_flush = false;
   f.dev.host_alias.dynamic = true;
   f.cmd.state.touches_alias_fd = true;
   hk_CmdBeginTransformFeedbackEXT(cb, 0, 0, NULL, NULL);
   CHECK(dispatch_count == 7);
   CHECK(last_dispatch.barrier ==
         (batch ? expected_barrier : (AGX_BARRIER_ALL | AGX_PREGFX)));
   CHECK(!pre_gfx.pre_gfx_needs_end_flush);
   f.cmd.state.touches_alias_fd = false;
   f.dev.host_alias.dynamic = false;

   f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
   hk_CmdEndTransformFeedbackEXT(cb, 0, 1, &counter_handle, &counter_off0);
   CHECK(dispatch_count == 8);
   CHECK(last_dispatch.barrier == (AGX_BARRIER_ALL | AGX_PREGFX));
   CHECK(!pre_gfx.pre_gfx_needs_end_flush);
   f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

   /* End with no offset block (e.g. after a prior OOM) must not dispatch. */
   f.cmd.state.gfx.xfb_offsets = 0;
   f.cmd.state.gfx.xfb_enabled = true;
   hk_CmdEndTransformFeedbackEXT(cb, 0, 1, &counter_handle, &counter_off0);
   CHECK(!f.cmd.state.gfx.xfb_enabled);
   CHECK(dispatch_count == 8);

   fixture_fini(&f);
   return 0;
}

int
main(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G17D,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (test_chip(chips[i]))
         return 1;
   }

   printf("hk_xfb_offsets: %u checks passed\n", checks);
   return 0;
}
