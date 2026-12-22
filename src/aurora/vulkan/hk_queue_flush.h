/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The shader-less compute commands a queue builds itself, outside command
 * buffers: the sparse-table flush, the timestamp carrier and the host flush
 * that ends a submission (hk_queue.c).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx_chip.h"
#include "drm-uapi/asahi_drm.h"
#include "util/u_dynarray.h"
#include "hk_cs_root_size.h"
#include "hk_drm_render_core.h"

/* Layout inside the AIL_PAGESIZE (16 KiB) AGX_BO_EXEC | AGX_BO_LOW_VA BO for
 * a launch-backed queue timestamp carrier (G16G):
 *   [0x0000 .. 0x0030)  48B CDM stream (40B 1-thread launch + 4B strong
 *                       barrier + 4B terminate)
 *   [0x0030 .. 0x0830)  HK_CS_SPACE_PADDING (2048B) zeroed read-ahead padding
 *   [0x0900 .. 0x3900)  64B-aligned Ioto compute state-loader program
 *   [0x3900 .. 0x3c00)  Uniform args for LIBAGX_WRITE_U32 (+ optional printf)
 *   [0x3c00 .. 0x3c10)  16B scratch target on its own cache line
 */
#define HK_TS_CARRIER_LAUNCH_IOTO_OFF    0x0900u
#define HK_TS_CARRIER_LAUNCH_ARGS_OFF    0x3900u
#define HK_TS_CARRIER_LAUNCH_SCRATCH_OFF 0x3c00u

/* Whether queue->ts_carrier_bo uses a 1-thread dummy compute launch instead of
 * a shader-less [barrier, terminate] stream.
 *
 * Chips with AGX_RECORD_CDM_BARRIER_ONLY_COMMAND (G17P and M5) complete a
 * barrier-only CDM stream and keep that exact 8-byte path unchanged. Native
 * AGX3 chips without AGX_RECORD_CDM_BARRIER_ONLY_COMMAND (G15G/G15S/G15C and
 * G16G) hang compute pipe 0 on a shader-less stream, so their queue timestamp
 * carrier holds a self-contained 1-thread LIBAGX_WRITE_U32 launch to an
 * internal scratch slot inside the BO, followed by the strong barrier and
 * terminate. */
static inline bool
hk_ts_carrier_uses_launch(enum agx_chip chip)
{
   return !agx_chip_has_record(chip, AGX_RECORD_CDM_BARRIER_ONLY_COMMAND) &&
          agx_chip_native_agx3(chip);
}

/* Whether queue->ts_carrier_bo can be constructed and executed on this chip. */
static inline bool
hk_ts_carrier_supported(enum agx_chip chip)
{
   return agx_chip_has_record(chip, AGX_RECORD_CDM_BARRIER_ONLY_COMMAND) ||
          hk_ts_carrier_uses_launch(chip);
}

/* Whether the GPU completes a compute stream with these contents. A flush or a
 * timestamp is enough only where the chip completes a barrier-only stream: the
 * others need a launch (hk_ts_carrier_uses_launch()). `carrier` is set for a
 * stream that runs queue->ts_carrier_bo, whose launch no counter shows. */
static inline bool
hk_cdm_stream_completes(enum agx_chip chip, unsigned launches,
                        unsigned flushes, bool timestamp, bool carrier)
{
   if (launches || carrier)
      return true;

   return !hk_ts_carrier_uses_launch(chip) && (flushes || timestamp);
}

/* Byte length of the CDM control stream written at offset 0 of
 * queue->ts_carrier_bo (excluding HK_CS_SPACE_PADDING). */
static inline size_t
hk_ts_carrier_stream_len(enum agx_chip chip)
{
   return hk_ts_carrier_uses_launch(chip)
             ? (AGX3_CDM_LAUNCH_SIZE + AGX3_CDM_BARRIER_SIZE +
                AGX3_CDM_STREAM_TERMINATE_SIZE)
             : (AGX3_CDM_BARRIER_SIZE + AGX3_CDM_STREAM_TERMINATE_SIZE);
}

/* Writes a stream of one record and the terminator at the start of its
 * storage, a BO the queue keeps. The hardware reads past the end of a stream,
 * which is why every stream keeps HK_CS_SPACE_PADDING bytes after it
 * (hk_ensure_cs_has_space()). agx_bo_create() can return a BO from the BO
 * cache with the bytes its last user wrote, so those bytes are cleared, as
 * submit packing clears them after every stream it terminates
 * (hk_pack_runs()). The stream ends at record_size +
 * AGX3_CDM_STREAM_TERMINATE_SIZE. */
static inline bool
hk_queue_flush_stream_write(enum agx_chip chip, uint8_t *storage, size_t size,
                            const uint8_t *record, size_t record_size)
{
   const size_t length = record_size + AGX3_CDM_STREAM_TERMINATE_SIZE;
   if (!storage || !record || length > size ||
       HK_CS_SPACE_PADDING > size - length)
      return false;

   memcpy(storage, record, record_size);
   if (!agx3_cdm_stream_terminate_pack(chip, storage + record_size))
      return false;

   memset(storage + length, 0, HK_CS_SPACE_PADDING);
   return true;
}

/* The lists a shader-less compute command declares before itself: an empty
 * compute resource list on M5 kernels that take one, and an empty attachment
 * set where compute commands carry attachment hints
 * (asahi_append_compute_attachments()). An attachment set applies to every
 * later compute command of the submission until another replaces it, so
 * without one the command would take the set of the dispatch before it. */
static inline void
hk_queue_append_flush_lists(enum agx_chip chip, uint64_t features,
                            struct util_dynarray *payload)
{
   const struct drm_asahi_cmd_header empty = {
      .size = 0,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };

   if (agx_chip_g17_m5(chip) &&
       (features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES)) {
      struct drm_asahi_cmd_header resources = empty;
      resources.cmd_type = DRM_ASAHI_SET_COMPUTE_RESOURCES;
      util_dynarray_append(payload, resources);
   }

   if (agx_chip_uses_attachment_hints(chip)) {
      struct drm_asahi_cmd_header attachments = empty;
      attachments.cmd_type = DRM_ASAHI_SET_COMPUTE_ATTACHMENTS;
      util_dynarray_append(payload, attachments);
   }
}

/* What a compute command that launches nothing asks of the G18 private-memory
 * pool: the least the kernel accepts as a description, one thread of a program
 * with one register. The kernel keeps the pool that earlier commands sized. It
 * compares a description with that pool and grows the pool when needed, but it
 * refuses a command without one (ENOTSUPP) when the pool is smaller than the
 * profile it assumes for such commands. */
static const struct drm_asahi_g18_compute_resources
   hk_queue_no_launch_g18_resources = {
      .version = 2,
      .flags = 1u, /* main staging known */
      .registers_16 = 1,
      .local_size = {1, 1, 1},
};

/* Appends a shader-less compute command. `describe` is
 * hk_queue_g18_describes_no_launch(). */
static inline void
hk_queue_append_flush_command(uint64_t features, bool describe,
                              struct drm_asahi_cmd_header header,
                              const struct drm_asahi_cmd_compute_with_prior *cmd,
                              struct util_dynarray *payload)
{
   struct drm_asahi_cmd_compute_g18 g18;
   if (describe &&
       hk_drm_compute_command_g18_pack_priors(
          features, &cmd->legacy, cmd->prior_vdm, cmd->prior_cdm,
          &hk_queue_no_launch_g18_resources, &g18, &header.size)) {
      util_dynarray_append(payload, header);
      util_dynarray_append_array(payload, uint8_t, &g18, header.size);
      return;
   }

   util_dynarray_append(payload, header);
   util_dynarray_append_array(payload, uint8_t, cmd, header.size);
}
