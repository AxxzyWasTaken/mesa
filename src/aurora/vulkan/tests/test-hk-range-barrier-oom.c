/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_lower_range_barriers() distinguishes host OOM from absent
 * VkMemoryRangeBarriersInfoKHR, and that hk_CmdPipelineBarrier2(),
 * hk_CmdSetEvent2(), and hk_CmdWaitEvents2() record
 * VK_ERROR_OUT_OF_HOST_MEMORY on the command buffer instead of silently
 * dropping device-address range barriers.
 */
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
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

void *__real_malloc(size_t size);
void *__wrap_malloc(size_t size);
void *__real_calloc(size_t nmemb, size_t size);
void *__wrap_calloc(size_t nmemb, size_t size);

static bool fail_malloc;
static unsigned fail_malloc_after;
static unsigned malloc_fail_hits;
static bool fail_calloc;
static unsigned calloc_fail_hits;

void *
__wrap_malloc(size_t size)
{
   if (fail_malloc) {
      if (fail_malloc_after > 0) {
         fail_malloc_after--;
      } else {
         fail_malloc = false;
         malloc_fail_hits++;
         return NULL;
      }
   }
   return __real_malloc(size);
}

void *
__wrap_calloc(size_t nmemb, size_t size)
{
   if (fail_calloc) {
      fail_calloc = false;
      calloc_fail_hits++;
      return NULL;
   }
   return __real_calloc(nmemb, size);
}

struct test_fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static struct test_fixture *
fixture_create(void)
{
   struct test_fixture *f = __real_calloc(1, sizeof(*f));
   assert(f != NULL);
   f->instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   f->instance.vk.base.client_visible = true;
   mtx_init(&f->instance.vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&f->instance.vk.debug_utils.callbacks);
   list_inithead(&f->instance.vk.debug_utils.instance_callbacks);
   mtx_init(&f->instance.vk.debug_report.callbacks_mutex, mtx_plain);
   list_inithead(&f->instance.vk.debug_report.callbacks);
   f->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   f->pdev.vk.instance = &f->instance.vk;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   return f;
}

static void
fixture_destroy(struct test_fixture *f)
{
   mtx_destroy(&f->instance.vk.debug_report.callbacks_mutex);
   mtx_destroy(&f->instance.vk.debug_utils.callbacks_mutex);
   free(f);
}

int
main(void)
{
   const VkMemoryRangeBarrierKHR range = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIER_KHR,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkMemoryRangeBarriersInfoKHR ranges = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO_KHR,
      .memoryRangeBarrierCount = 1,
      .pMemoryRangeBarriers = &range,
   };
   const VkDependencyInfo range_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .pNext = &ranges,
   };

   /* 1. Direct malloc OOM in hk_lower_range_barriers() returns
    *    VK_ERROR_OUT_OF_HOST_MEMORY while absent pNext succeeds without
    *    allocating. */
   {
      VkDependencyInfo absent = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      VkDependencyInfo out = {0};
      VkBufferMemoryBarrier2 *b = (VkBufferMemoryBarrier2 *)(uintptr_t)0x5678;

      fail_malloc = true;
      fail_malloc_after = 0;
      malloc_fail_hits = 0;
      assert(hk_lower_range_barriers(&absent, &out, &b) == VK_SUCCESS);
      assert(b == NULL && malloc_fail_hits == 0);

      assert(hk_lower_range_barriers(&range_dep, &out, &b) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(b == NULL && malloc_fail_hits == 1);
      fail_malloc = false;
   }

   /* 2. hk_CmdPipelineBarrier2() records VK_ERROR_OUT_OF_HOST_MEMORY on
    *    malloc OOM, and does not allocate when pNext is NULL. */
   {
      struct test_fixture *f = fixture_create();
      VkDependencyInfo empty_dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      fail_malloc = true;
      fail_malloc_after = 0;
      malloc_fail_hits = 0;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &empty_dep);
      assert(vk_command_buffer_get_record_result(&f->cmd.vk) == VK_SUCCESS);
      assert(malloc_fail_hits == 0);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &range_dep);
      fail_malloc = false;
      assert(malloc_fail_hits == 1);
      assert(vk_command_buffer_get_record_result(&f->cmd.vk) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      fixture_destroy(f);
   }

   /* 3. hk_CmdSetEvent2() records VK_ERROR_OUT_OF_HOST_MEMORY on malloc OOM
    *    without silently dropping the range barrier. */
   {
      struct test_fixture *f = fixture_create();
      struct hk_event ev = {0};
      ev.base.type = VK_OBJECT_TYPE_EVENT;

      fail_malloc = true;
      fail_malloc_after = 0;
      malloc_fail_hits = 0;
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f->cmd), hk_event_to_handle(&ev),
                      &range_dep);
      fail_malloc = false;
      assert(malloc_fail_hits == 1);
      assert(vk_command_buffer_get_record_result(&f->cmd.vk) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(!f->cmd.state.uses_events);
      fixture_destroy(f);
   }

   /* 4. hk_CmdWaitEvents2() records VK_ERROR_OUT_OF_HOST_MEMORY both when
    *    allocating deps/bs fails and when lowering a per-event range barrier
    *    fails mid-array. */
   {
      struct hk_event ev0 = {0}, ev1 = {0};
      ev0.base.type = VK_OBJECT_TYPE_EVENT;
      ev1.base.type = VK_OBJECT_TYPE_EVENT;
      VkEvent evs[2] = {hk_event_to_handle(&ev0), hk_event_to_handle(&ev1)};
      VkDependencyInfo deps[2] = {range_dep, range_dep};

      /* 4a: calloc(eventCount, sizeof(*bs)) fails while malloc(deps) succeeds. */
      struct test_fixture *f = fixture_create();
      fail_calloc = true;
      calloc_fail_hits = 0;
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(&f->cmd), 2, evs, deps);
      fail_calloc = false;
      assert(calloc_fail_hits == 1);
      assert(vk_command_buffer_get_record_result(&f->cmd.vk) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(!f->cmd.state.uses_events);
      fixture_destroy(f);

      /* 4b: deps + event 0 succeed (2 mallocs), event 1's range barrier fails
       *     on the 3rd malloc. */
      f = fixture_create();
      fail_malloc = true;
      fail_malloc_after = 2;
      malloc_fail_hits = 0;
      hk_CmdWaitEvents2(hk_cmd_buffer_to_handle(&f->cmd), 2, evs, deps);
      fail_malloc = false;
      assert(malloc_fail_hits == 1);
      assert(vk_command_buffer_get_record_result(&f->cmd.vk) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(!f->cmd.state.uses_events);
      fixture_destroy(f);
   }

   puts("PASS: hk_range_barrier_oom");
   return 0;
}
