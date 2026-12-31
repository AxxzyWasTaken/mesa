/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_ioto_program_core.h"

#include "util/cache_ops.h"
#include "util/log.h"
#include "util/u_dynarray.h"

#include <inttypes.h>
#include <string.h>

void
hk_ioto_arena_finish(struct hk_cmd_buffer *cmd)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);

   if (arena->retired_spans.next) {
      /* First, so that the pool reuses the spans in the same order. */
      if (arena->span)
         list_add(&arena->span->link, &arena->retired_spans);
      hk_cmd_pool_free_ioto_span_list(pool, &arena->retired_spans);
   } else if (arena->span) {
      hk_cmd_pool_free_ioto_span(pool, arena->span);
   }
   memset(arena, 0, sizeof(*arena));
}

/*
 * Start a new chunk. The old one keeps whatever it already recorded -- those
 * addresses are still live in the recorded stream -- and stays owned by
 * large_bos.
 */
/* With cached command memory, slab-backed Ioto spans are kept warm in the CPU
 * cache throughout recording and cleaned once at command-buffer publication
 * (hk_cmd_buffer_publish_cached_uploads()) behind the single completion fence.
 * Retired spans record their exact written prefix in span->used_size so
 * neither mid-draw overflows nor unwritten tail bytes pay dc civac. */
bool
hk_ioto_arena_clean(struct hk_cmd_buffer *cmd)
{
   struct hk_ioto_arena *arena = &cmd->ioto;

   if (!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev))
      return false;

   bool cleaned = arena->cleaned_retired_bo;
   arena->cleaned_retired_bo = false;

   if (arena->retired_spans.next) {
      list_for_each_entry(struct hk_vdm_allocation, span,
                          &arena->retired_spans, link) {
         if (span->used_size) {
            hk_cmd_pool_clean_vdm_range(span, span->used_size);
            cleaned = true;
         }
      }
   }

   if (arena->map && arena->cursor) {
      util_flush_inval_range_no_fence(arena->map, arena->cursor);
      cleaned = true;
   }
   return cleaned;
}

static void
hk_ioto_arena_retire_span(struct hk_ioto_arena *arena)
{
   if (!arena->span)
      return;
   arena->span->used_size =
      MIN2(arena->cursor, (uint32_t)arena->span->size);
   if (!arena->retired_spans.next)
      list_inithead(&arena->retired_spans);
   list_addtail(&arena->span->link, &arena->retired_spans);
   arena->span = NULL;
}

static void
hk_ioto_arena_retire_current(struct hk_cmd_buffer *cmd,
                             struct hk_ioto_arena *arena)
{
   if (arena->span) {
      hk_ioto_arena_retire_span(arena);
      return;
   }

   /* Non-span BO fallback chunks (> HK_CMD_BO_SIZE or slab exhaustion) live in
    * cmd->large_bos without per-chunk used_size tracking, so clean their
    * written prefix upon retirement and remember that the publication fence is
    * required even if the newly opened chunk remains empty. */
   if (arena->map && arena->cursor &&
       hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev)) {
      util_flush_inval_range_no_fence(arena->map, arena->cursor);
      arena->cleaned_retired_bo = true;
   }
}

static bool
hk_ioto_arena_grow(struct hk_cmd_buffer *cmd, size_t size, const char *label)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_ioto_arena *arena = &cmd->ioto;

   /* Start small (16 KiB) for light recordings; as a command buffer overflows,
    * step up through recyclable slab spans (16 KiB -> 64 KiB -> 128 KiB) before
    * falling back to per-command-buffer large BOs for > 128 KiB programs or
    * slab exhaustion. */
   if (hk_g17p_cached_cmd_memory(&dev->dev) && size <= HK_CMD_BO_SIZE) {
      uint32_t span_size;
      if (!arena->map && size <= HK_CMD_SPAN_SIZE)
         span_size = HK_CMD_SPAN_SIZE;
      else if (arena->capacity < HK_CMD_STREAM_SPAN_SIZE &&
               size <= HK_CMD_STREAM_SPAN_SIZE)
         span_size = HK_CMD_STREAM_SPAN_SIZE;
      else
         span_size = HK_CMD_BO_SIZE;

      struct agx_ptr ptr;
      struct hk_vdm_allocation *new_span = NULL;
      if (hk_cmd_pool_alloc_ioto_span_size(hk_cmd_buffer_pool(cmd), span_size,
                                           &ptr, &new_span) == VK_SUCCESS) {
         hk_ioto_arena_retire_current(cmd, arena);
         arena->bo = NULL;
         arena->span = new_span;
         arena->map = ptr.cpu;
         arena->base = ptr.gpu;
         arena->cursor = 0;
         arena->capacity = span_size;
         arena->chunk_bytes += span_size;
         return true;
      }
   }

   const size_t chunk =
      hk_ioto_arena_chunk_size(size, AGX_IOTO_PROGRAM_ALIGNMENT);
   if (chunk == 0)
      return false;

   struct agx_bo *bo =
      agx_bo_create(&dev->dev, chunk, AGX_IOTO_PROGRAM_ALIGNMENT,
                    AGX_BO_EXEC | AGX_BO_LOW_VA |
                       (hk_g17p_cached_cmd_memory(&dev->dev) ? AGX_BO_WRITEBACK
                                                             : 0),
                    "G17P Ioto program arena");
   if (!bo)
      return false;

   void *map = agx_bo_map(bo);
   if (!map || !bo->va) {
      agx_bo_unreference(&dev->dev, bo);
      return false;
   }

   /* The chunk is retained exactly like the per-program BOs it replaces. */
   util_dynarray_append(&cmd->large_bos, bo);

   hk_ioto_arena_retire_current(cmd, arena);
   arena->bo = bo;
   arena->map = map;
   arena->base = bo->va->addr;
   arena->cursor = 0;
   arena->capacity = bo->size > UINT32_MAX ? UINT32_MAX : (uint32_t)bo->size;
   arena->chunk_bytes += bo->size;

   return true;
}

bool ATTRIBUTE_COLD
hk_ioto_arena_try_grow(struct hk_cmd_buffer *cmd, size_t size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Synthetic unit-test fixtures that install a mock arena->bo without
    * initializing dev->vdm.slabs[] or a DRM fd cannot grow through the slab
    * or BO allocator; let callers decline cleanly. */
   if (unlikely(!cmd->ioto.span && dev->dev.fd < 0 &&
                !dev->vdm.slabs[HK_CMD_SLAB_IOTO].next))
      return false;

   return hk_ioto_arena_grow(cmd, size, "G17P fast bypass");
}

static_assert(HK_IOTO_PROGRAM_ALIGNMENT == AGX_IOTO_PROGRAM_ALIGNMENT,
              "inline Ioto reservation alignment");

bool
hk_cmd_reserve_ioto_program_slow(struct hk_cmd_buffer *cmd, size_t size,
                                 const char *label,
                                 struct hk_ioto_reservation *reservation)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   struct hk_ioto_arena_span span;

   if (!reservation || size == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   if (!arena->map ||
       !hk_ioto_arena_place(arena->cursor, arena->capacity, size,
                            AGX_IOTO_PROGRAM_ALIGNMENT, &span)) {
      if (!hk_ioto_arena_grow(cmd, size, label) ||
          !hk_ioto_arena_place(arena->cursor, arena->capacity, size,
                               AGX_IOTO_PROGRAM_ALIGNMENT, &span)) {
         /* Name what ran out. A bare VK_ERROR_OUT_OF_DEVICE_MEMORY from here
          * is indistinguishable from a texture allocation failing, and the
          * count is the number this recording actually needed. */
         mesa_loge("G17P Ioto arena exhausted requesting %zu bytes for %s "
                   "after %u programs (%" PRIu64 " program bytes "
                   "in %" PRIu64 " bytes of USC window; %zu bytes built on "
                   "the GPU, usage flags 0x%x); the CPU expanded %u "
                   "indirect draws of %" PRIu64 " records, the largest %u "
                   "records at stride %u: %s",
                   size, label ? label : "(program)", arena->programs,
                   arena->program_bytes, arena->chunk_bytes,
                   cmd->state.indirect_vdm_ioto_bytes, cmd->usage_flags,
                   cmd->state.indirect_cpu.calls,
                   cmd->state.indirect_cpu.records,
                   cmd->state.indirect_cpu.max_records,
                   cmd->state.indirect_cpu.stride,
                   cmd->state.indirect_cpu.reason
                      ? cmd->state.indirect_cpu.reason
                      : "no reason noted");
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
   }

   *reservation = (struct hk_ioto_reservation){
      .map = arena->map + span.offset,
      .va = arena->base + span.offset,
   };
   arena->cursor = span.next_offset;
   return true;
}

uint64_t
hk_cmd_publish_ioto_program(struct hk_cmd_buffer *cmd,
                            const struct hk_ioto_reservation *reservation,
                            size_t length)
{
   struct hk_ioto_arena *arena = &cmd->ioto;

   if (!reservation || !reservation->map || length == 0 ||
       length > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   assert(reservation->va >= arena->base);
   const uint64_t offset = reservation->va - arena->base;
   assert(offset <= arena->capacity && length <= arena->capacity - offset);

   arena->programs++;

   /* Give back everything the reservation over-reserved: sites reserve the
    * composer's bound and compose something shorter. */
   arena->cursor = (uint32_t)offset + (uint32_t)length;

   /* Cached memory is cleaned with its chunk (hk_ioto_arena_clean()). */
   if (!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev))
      agx_bo_assert_range(arena->bo, offset, length);
   arena->program_bytes += length;
   return reservation->va;
}
