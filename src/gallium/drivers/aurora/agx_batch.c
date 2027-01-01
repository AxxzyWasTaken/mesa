/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2019-2020 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx_device_virtio.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "aurora/lib/decode.h"
#include "drm-uapi/dma-buf.h"
#include "util/bitset.h"
#include "util/libsync.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include "util/u_range.h"
#include "agx_device.h"
#include "agx_fence.h"
#include "agx_state.h"
#include "vdrm.h"

#define foreach_active(ctx, idx)                                               \
   BITSET_FOREACH_SET(idx, ctx->batches.active, AGX_MAX_BATCHES)

static int
agx_drm_error(int ret)
{
   if (ret >= 0)
      return 0;
   if (ret == -1)
      return errno ? errno : EIO;
   return -ret;
}

static_assert(PIPE_NO_RESET == 0, "zero-initialized reset_status");

void
agx_context_mark_reset(struct agx_context *ctx, enum pipe_reset_status status)
{
   assert(status != PIPE_NO_RESET);

   if (status == PIPE_GUILTY_CONTEXT_RESET) {
      p_atomic_set(&ctx->reset_status, PIPE_GUILTY_CONTEXT_RESET);
      const bool first_fault = !p_atomic_xchg(&ctx->any_faults, true);
      if (first_fault && ctx->reset.reset)
         ctx->reset.reset(ctx->reset.data, PIPE_GUILTY_CONTEXT_RESET);
      return;
   }

   if (p_atomic_read(&ctx->any_faults))
      return;

   const uint32_t prev =
      p_atomic_cmpxchg(&ctx->reset_status, PIPE_NO_RESET, (uint32_t)status);
   if (prev == PIPE_NO_RESET && ctx->reset.reset)
      ctx->reset.reset(ctx->reset.data, status);
}

static void
agx_batch_mark_context_fault(struct agx_context *ctx)
{
   agx_context_mark_reset(ctx, PIPE_GUILTY_CONTEXT_RESET);
}

int
agx_syncobj_wait_retry(int fd, uint32_t *handles, unsigned count,
                       int64_t timeout, unsigned flags,
                       uint32_t *first_signaled)
{
   int ret;
   do {
      errno = 0;
      ret = drmSyncobjWait(fd, handles, count, timeout, flags, first_signaled);
   } while (ret < 0 && agx_drm_error(ret) == EINTR);
   return ret;
}

/* Append a split compute command, carrying the G18 resource suffix only when
 * the kernel advertises DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES. */
static void
agx_append_split_compute(struct util_dynarray *cmdbuf,
                         struct drm_asahi_cmd_header header,
                         struct drm_asahi_cmd_compute command,
                         bool g18_compute_resources,
                         const struct drm_asahi_g18_compute_resources *resources)
{
   if (g18_compute_resources) {
      /* The complete compute command (its prior, SCS, auxiliary and
       * intersection fields zero) plus the suffix. */
      struct drm_asahi_cmd_compute_g18 extended = {
         .base.legacy = command,
         .resources = *resources,
      };
      STATIC_ASSERT(offsetof(struct drm_asahi_cmd_compute_g18, resources) ==
                    sizeof(struct drm_asahi_cmd_compute_with_prior));
      extended.base.legacy.flags |= DRM_ASAHI_COMPUTE_G18_RESOURCES;
      if (!extended.resources.version)
         extended.resources.version = 1;
      header.size = sizeof(extended);
      util_dynarray_append(cmdbuf, header);
      util_dynarray_append(cmdbuf, extended);
   } else {
      assert(!(command.flags & DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE));
      util_dynarray_append(cmdbuf, header);
      util_dynarray_append(cmdbuf, command);
   }
}

#define foreach_queued(ctx, idx)                                               \
   BITSET_FOREACH_SET(idx, ctx->batches.queued, AGX_MAX_BATCHES)

#define foreach_submitted(ctx, idx)                                            \
   BITSET_FOREACH_SET(idx, ctx->batches.submitted, AGX_MAX_BATCHES)


#define batch_debug(batch, fmt, ...)                                           \
   do {                                                                        \
      if (unlikely(agx_device(batch->ctx->base.screen)->debug &                \
                   AGX_DBG_BATCH))                                             \
         agx_msg("[Queue %u Batch %u] " fmt "\n", batch->ctx->queue_id,        \
                 agx_batch_idx(batch), ##__VA_ARGS__);                         \
   } while (0)

/* The J873 BO-ownership trace; other chips keep agx3c's batch log. */
#define g18_batch_debug(batch, fmt, ...)                                       \
   do {                                                                        \
      if (agx_chip_is_agx3d(agx_device(batch->ctx->base.screen)->chip))          \
         batch_debug(batch, fmt, ##__VA_ARGS__);                               \
   } while (0)

bool
agx_batch_is_active(struct agx_batch *batch)
{
   return BITSET_TEST(batch->ctx->batches.active, agx_batch_idx(batch));
}

bool
agx_batch_is_queued(struct agx_batch *batch)
{
   return BITSET_TEST(batch->ctx->batches.queued, agx_batch_idx(batch));
}

bool
agx_batch_is_submitted(struct agx_batch *batch)
{
   return BITSET_TEST(batch->ctx->batches.submitted, agx_batch_idx(batch));
}

static void
agx_batch_mark_active(struct agx_batch *batch)
{
   unsigned batch_idx = agx_batch_idx(batch);

   batch_debug(batch, "ACTIVE");

   assert(!BITSET_TEST(batch->ctx->batches.submitted, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.queued, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.active, batch_idx));
   BITSET_SET(batch->ctx->batches.active, batch_idx);
}

static void
agx_batch_mark_queued(struct agx_batch *batch)
{
   unsigned batch_idx = agx_batch_idx(batch);

   batch_debug(batch, "QUEUED");

   assert(BITSET_TEST(batch->ctx->batches.active, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.queued, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.submitted, batch_idx));
   BITSET_CLEAR(batch->ctx->batches.active, batch_idx);
   BITSET_SET(batch->ctx->batches.queued, batch_idx);
}

static void
agx_batch_mark_submitted(struct agx_batch *batch)
{
   unsigned batch_idx = agx_batch_idx(batch);

   batch_debug(batch, "SUBMIT");

   assert(BITSET_TEST(batch->ctx->batches.active, batch_idx) ||
          BITSET_TEST(batch->ctx->batches.queued, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.submitted, batch_idx));
   BITSET_CLEAR(batch->ctx->batches.active, batch_idx);
   BITSET_CLEAR(batch->ctx->batches.queued, batch_idx);
   BITSET_SET(batch->ctx->batches.submitted, batch_idx);
}

static void
agx_batch_mark_complete(struct agx_batch *batch)
{
   unsigned batch_idx = agx_batch_idx(batch);

   batch_debug(batch, "COMPLETE");

   assert(!BITSET_TEST(batch->ctx->batches.active, batch_idx));
   assert(!BITSET_TEST(batch->ctx->batches.queued, batch_idx));
   assert(BITSET_TEST(batch->ctx->batches.submitted, batch_idx));
   BITSET_CLEAR(batch->ctx->batches.submitted, batch_idx);
}

struct agx_encoder
agx_encoder_allocate(struct agx_batch *batch, struct agx_device *dev)
{
   const size_t size = 0x80000;
   struct agx_bo *bo = agx_bo_create(dev, size, 0, 0, "Encoder");
   uint8_t *map = bo ? agx_bo_map(bo) : NULL;

   /* Without a BO, record into host memory and drop the batch at flush. */
   if (unlikely(!map)) {
      agx_bo_unreference(dev, bo);
      map = agx_pool_fail(&batch->pool, size);
      return (struct agx_encoder){.current = map, .end = map + size};
   }

   return (struct agx_encoder){.bo = bo, .current = map, .end = map + bo->size};
}

struct agx_g17p_vdm_alias {
   struct agx_bo *bo;
   uint64_t address;
};

uint64_t
agx_batch_get_g17p_vdm_alias(struct agx_batch *batch, struct agx_bo *bo,
                             uint64_t address)
{
   struct agx_device *dev = agx_device(batch->ctx->base.screen);
   if (!agx_chip_native_agx3(dev->chip))
      return address;

   if (!bo || !bo->va || address < bo->va->addr ||
       address - bo->va->addr >= bo->size)
      return 0;

   uint64_t alias = 0;
   util_dynarray_foreach(&batch->g17p_vdm_aliases,
                         struct agx_g17p_vdm_alias, entry) {
      if (entry->bo == bo) {
         alias = entry->address;
         break;
      }
   }

   if (!alias) {
      alias = agx_bo_get_g17p_vdm_alias(dev, bo);
      if (!alias)
         return 0;

      const struct agx_g17p_vdm_alias entry = {bo, alias};
      util_dynarray_append(&batch->g17p_vdm_aliases, entry);
   }

   return alias + (address - bo->va->addr);
}

static void
agx_encoder_bind_vdm_alias(struct agx_batch *batch, struct agx_device *dev,
                           struct agx_encoder *encoder)
{
   if (!agx_chip_native_agx3(dev->chip) || !encoder->bo)
      return;

   /* Mapping the alias takes VA and a bind, which can fail like a BO. */
   encoder->g17p_vdm_alias = agx_bo_get_g17p_vdm_alias(dev, encoder->bo);
   if (!encoder->g17p_vdm_alias)
      batch->pool.failed = true;
}

void
agx_encoder_cleanup(struct agx_device *dev, struct agx_encoder *encoder)
{
   agx_bo_unreference(dev, encoder->bo);
}

/*
 * M5 program storage on the G17 kernel runtime (agx_m5_render_resources).
 *
 * The kernel sizes each render's and dispatch's firmware pools from the
 * programs listed ahead of it in the submission, folding the list with a
 * per-field maximum after evaluating each entry on its own. A list is
 * therefore a set: identical entries add nothing, so keep each distinct one
 * once (a batch of a thousand draws of one program sends one record). The
 * records follow Honeykrisp's: hk_m5_note_render_resources(),
 * hk_cmd_buffer.c's tile record and hk_m5_compute_resources().
 */
void
agx_batch_note_m5_render_program(
   struct agx_batch *batch, const struct drm_asahi_render_program_v2 *program)
{
   util_dynarray_foreach(&batch->m5_render_programs,
                         struct drm_asahi_render_program_v2, entry) {
      if (!memcmp(entry, program, sizeof(*program)))
         return;
   }
   util_dynarray_append(&batch->m5_render_programs, *program);
}

void
agx_batch_note_m5_compute_program(
   struct agx_batch *batch, const struct drm_asahi_compute_program *program)
{
   util_dynarray_foreach(&batch->m5_compute_programs,
                         struct drm_asahi_compute_program, entry) {
      if (!memcmp(entry, program, sizeof(*program)))
         return;
   }
   util_dynarray_append(&batch->m5_compute_programs, *program);
}

/* The tile record: a fragment-stage entry carrying the render's imageblock
 * and the largest storage of its background and end-of-tile programs. The
 * multisample bytes are the native per-sample-count footprint, as
 * hk_cmd_buffer.c computes it. */
void
agx_batch_set_m5_tile_program(struct agx_batch *batch,
                              const struct asahi_bg_eot *const *programs,
                              unsigned count)
{
   const struct agx_tilebuffer_layout *tib = &batch->tilebuffer_layout;
   const uint32_t samples = MAX2(tib->nr_samples, 1);
   const uint32_t sample_bytes = tib->tile_size * tib->sample_size_B;

   batch->m5_tile_program = (struct drm_asahi_render_program){
      .stage = 1,
      .imageblock_bytes = sample_bytes * samples,
      .multisample_bytes = samples == 2   ? sample_bytes / 4
                           : samples == 4 ? sample_bytes
                           : samples == 8 ? 4 * sample_bytes
                                          : 0,
   };
   for (unsigned i = 0; programs && i < count; ++i) {
      if (!programs[i])
         continue;
      batch->m5_tile_program.primary_bytes =
         MAX2(batch->m5_tile_program.primary_bytes,
              programs[i]->primary_storage_B);
      batch->m5_tile_program.secondary_bytes =
         MAX2(batch->m5_tile_program.secondary_bytes,
              programs[i]->staging_storage_B);
   }
}

/* DRM_ASAHI_SET_COMPUTE_RESOURCES for the compute commands that follow, when
 * the kernel takes one. An empty list sends nothing unless force_clear is set
 * to reset persistent state from an earlier compute batch in the same
 * submission. Returns false if the list cannot be encoded (the header size is
 * 16 bits). */
static bool
agx_append_m5_compute_resources(struct agx_device *dev,
                                struct agx_batch *batch,
                                struct util_dynarray *cmdbuf, bool force_clear)
{
   if (!(dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES))
      return true;
   if (!batch->m5_compute_programs.size && !force_clear)
      return true;
   if (batch->m5_compute_programs.size > UINT16_MAX)
      return false;

   const struct drm_asahi_cmd_header header = {
      .cmd_type = DRM_ASAHI_SET_COMPUTE_RESOURCES,
      .size = batch->m5_compute_programs.size,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   util_dynarray_append(cmdbuf, header);
   if (batch->m5_compute_programs.size) {
      util_dynarray_append_array(cmdbuf, uint8_t,
                                 batch->m5_compute_programs.data,
                                 batch->m5_compute_programs.size);
   }
   return true;
}

/* The number of M5 compute commands that the batch's dispatches make. */
static unsigned
agx_m5_compute_command_count(const struct agx_batch *batch)
{
   unsigned count = 0;
   util_dynarray_foreach(&batch->cdm_dispatch, struct agx_cdm_dispatch, it)
      count += !it->joined;
   return count;
}

/* Compute commands first..end-1 of the batch's count, each with a dispatch and
 * those joined to it (see agx_batch_submit()). Each waits on the one before it
 * in its submission, the first on the queue's earlier submissions or an
 * earlier command of a coalesced submission. Only an independent first
 * dispatch can omit both waits. The timestamps bracket the entire batch. */
static void
agx_append_m5_compute_commands(struct agx_batch *batch,
                               const struct drm_asahi_cmd_compute *compute,
                               unsigned first, unsigned end, unsigned count,
                               uint16_t vdm_barrier, uint16_t cdm_barrier,
                               uint16_t nr_cdm, struct util_dynarray *cmdbuf)
{
   const struct agx_cdm_dispatch *next = batch->cdm_dispatch.data;
   const struct agx_cdm_dispatch *const stop =
      next + util_dynarray_num_elements(&batch->cdm_dispatch,
                                        struct agx_cdm_dispatch);
   const uint64_t cdm_base = batch->cdm.bo->va->addr;

   uint16_t cur_vdm_barrier = vdm_barrier;
   uint16_t cur_cdm_barrier = cdm_barrier;

   for (unsigned i = 0; i < end; ++i) {
      const struct agx_cdm_dispatch *const head = next++;
      while (next < stop && next->joined)
         ++next;
      if (i < first)
         continue;

      /* Two commands may only overlap if each is a single dispatch: in a longer
       * one there can be work that waits, or that has to be waited for. */
      if (i > first &&
          !(head->overlap && next == head + 1 && head[-1].overlap &&
            !head[-1].overlap_end && !head[-1].joined)) {
         /* Earlier dispatches in this batch already waited on vdm_barrier;
          * chaining on cur_cdm_barrier preserves that ordering without
          * re-stalling behind unrelated prior renders. */
         cur_vdm_barrier = DRM_ASAHI_BARRIER_NONE;
         cur_cdm_barrier = nr_cdm + (i - first);
      }
      struct drm_asahi_cmd_header header =
         agx_cmd_header(true, cur_vdm_barrier, cur_cdm_barrier);
      struct drm_asahi_cmd_compute one = *compute;
      one.cdm_ctrl_stream_base = cdm_base + head->start;
      one.cdm_ctrl_stream_end = cdm_base + next[-1].end;
      if (i != 0)
         memset(&one.ts.start, 0, sizeof(one.ts.start));
      if (i + 1 != count)
         memset(&one.ts.end, 0, sizeof(one.ts.end));

      util_dynarray_append(cmdbuf, header);
      util_dynarray_append(cmdbuf, one);
   }
}

/* DRM_ASAHI_SET_RENDER_RESOURCES(_V2) for the render that follows: the tile
 * record, then every linked program the render's draws ran. V2 kernels take
 * the 104-byte records through command 7; on others each record is cut to its
 * leading drm_asahi_render_program, which is all a Gallium render fills (no
 * mesh, object or ray-query stage). Returns false if the list cannot be
 * encoded. */
static bool
agx_append_m5_render_resources(struct agx_device *dev, struct agx_batch *batch,
                               struct util_dynarray *cmdbuf)
{
   const bool v2 =
      dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   const size_t stride = v2 ? sizeof(struct drm_asahi_render_program_v2)
                            : sizeof(struct drm_asahi_render_program);
   const unsigned count =
      1 + util_dynarray_num_elements(&batch->m5_render_programs,
                                     struct drm_asahi_render_program_v2);
   if (count * stride > UINT16_MAX)
      return false;

   const struct drm_asahi_cmd_header header = {
      .cmd_type = v2 ? DRM_ASAHI_SET_RENDER_RESOURCES_V2
                     : DRM_ASAHI_SET_RENDER_RESOURCES,
      .size = count * stride,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   util_dynarray_append(cmdbuf, header);

   const struct drm_asahi_render_program_v2 tile = {
      .legacy = batch->m5_tile_program,
   };
   util_dynarray_append_array(cmdbuf, uint8_t, &tile, stride);
   util_dynarray_foreach(&batch->m5_render_programs,
                         struct drm_asahi_render_program_v2, entry) {
      util_dynarray_append_array(cmdbuf, uint8_t, entry, stride);
   }
   return true;
}

static struct agx_timestamps *
agx_batch_timestamps(struct agx_batch *batch)
{
   struct agx_bo *ts_bo =
      __atomic_load_n(&batch->ctx->timestamps, __ATOMIC_ACQUIRE);
   if (!ts_bo)
      return NULL;

   struct agx_timestamps *ts = agx_bo_map(ts_bo);
   return ts ? ts + agx_batch_idx(batch) : NULL;
}

static void
agx_batch_clear_timestamps(struct agx_device *dev, struct agx_batch *batch)
{
   util_dynarray_foreach(&batch->timestamps, struct agx_batch_timestamp, it) {
      if (it->bo)
         agx_bo_unreference(dev, it->bo);
   }
   util_dynarray_clear(&batch->timestamps);
}

static struct agx_barrier_state
agx_barrier_state(const struct agx_context *ctx)
{
   return (struct agx_barrier_state){
      .seqnum = ctx->batches.barrier_seqnum,
      .shader_epoch = ctx->shader_barrier_epoch,
      .memory_epoch = ctx->memory_barrier_epoch,
      .global_shader_epoch = ctx->global_shader_barrier_epoch,
      .global_memory_epoch = ctx->global_memory_barrier_epoch,
   };
}

static struct agx_barrier_state
agx_batch_effective_barriers(const struct agx_context *ctx,
                             const struct agx_batch *batch)
{
   struct agx_barrier_state state = batch->work_barriers;
   state.memory_epoch = ctx->memory_barrier_epoch;
   state.global_memory_epoch = ctx->global_memory_barrier_epoch;
   return state;
}

void
agx_batch_record_barriers(struct agx_batch *batch)
{
   batch->work_barriers = agx_barrier_state(batch->ctx);
}

static void
agx_batch_init(struct agx_context *ctx,
               const struct pipe_framebuffer_state *key,
               struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   batch->ctx = ctx;
   util_copy_framebuffer_state(&batch->key, key);
   /* A framebuffer resolve (a multisampled window-system buffer) keeps its
    * multisample image as well: GL reads it back (glReadPixels, copies,
    * blits) and later batches load it. Reloading the resolved image into
    * every sample instead loses the samples, and a reader of the
    * multisample image saw whatever was there before. Only the DRI seed
    * copy (agx_blit) reloads from the single-sample image. */
   batch->g17p_resolve_reload = false;
   batch->g17p_resolve_preserve = key->resolve != NULL;
   batch->g17g_mrt_resident = false;
   batch->g17p_resolve_blit_attached = false;
   batch->agx2_late_resolve = false;
   batch->seqnum = ++ctx->batches.seqnum;
   batch->submit_seq = 0;
   batch->waited_flush_seqid = 0;
   batch->waited_flush_gen = 0;
   batch->g17p_fragment_program = 0;
   batch->vs_root_valid = false;
   batch->uploaded_attribs = 0;
   memset(batch->uniforms.attrib_base, 0, sizeof(batch->uniforms.attrib_base));
   memset(batch->uniforms.attrib_clamp, 0, sizeof(batch->uniforms.attrib_clamp));
   batch->g17p_emrt_heap = 0;
   batch->g17p_fragment_shader = NULL;
   batch->g17p_fragment_linked = NULL;
   batch->g17p_bind_tail_latched = false;
   memset(batch->g17p_resource_pair, 0, sizeof(batch->g17p_resource_pair));
   batch->g17p_have_latched_vs = false;
   batch->g17p_latched_vs_shader = NULL;
   batch->g17p_latched_vs_pipeline_template = 0;
   batch->repeat.valid = false;
   batch->repeat.program_ok = false;

   agx_bo_reference(screen->rodata);
   agx_pool_init(&batch->pool, dev, "Batch pool", 0, true);
   agx_pool_init(&batch->pipeline_pool, dev, "Batch executable low VA pool",
                 AGX_BO_LOW_VA | AGX_BO_EXEC, true);

   if (!batch->stage_uniforms) {
      if (ctx->stage_uniforms_cache) {
         batch->stage_uniforms = ctx->stage_uniforms_cache;
         ctx->stage_uniforms_cache = NULL;
         memset(batch->stage_uniforms, 0,
                MESA_SHADER_STAGES * sizeof(*batch->stage_uniforms));
      } else {
         batch->stage_uniforms =
            calloc(MESA_SHADER_STAGES, sizeof(*batch->stage_uniforms));
      }
   } else {
      memset(batch->stage_uniforms, 0,
             MESA_SHADER_STAGES * sizeof(*batch->stage_uniforms));
   }
   if (!batch->stage_uniforms)
      batch->pool.failed = true;

   /* Reuse storage across batches; both allocations are context-owned. */
   if (!batch->bo_list.set) {
      batch->bo_list.set = _mesa_pointer_set_create(ctx);
      util_dynarray_init(&batch->bo_list.list, ctx);
      util_dynarray_init(&batch->bo_list.written, ctx);
      batch->bo_list.ranges = _mesa_pointer_hash_table_create(ctx);
      util_dynarray_init(&batch->bo_list.range_list, ctx);
   } else {
      _mesa_set_clear(batch->bo_list.set, NULL);
      util_dynarray_clear(&batch->bo_list.list);
      util_dynarray_clear(&batch->bo_list.written);
      _mesa_hash_table_clear(batch->bo_list.ranges, NULL);
      util_dynarray_clear(&batch->bo_list.range_list);
   }
   memset(batch->bo_list.recent_bos, 0, sizeof(batch->bo_list.recent_bos));
   batch->bo_list.recent_bo_next = 0;
   memset(batch->bo_list.recent_range_bos, 0,
          sizeof(batch->bo_list.recent_range_bos));
   memset(batch->bo_list.recent_range_idx, 0,
          sizeof(batch->bo_list.recent_range_idx));
   batch->bo_list.recent_range_next = 0;
   batch->seq = p_atomic_inc_return(&agx_screen(ctx->base.screen)->batch_seq);
   batch->submitted_has_vdm = false;
   batch->submitted_has_cdm = false;
   batch->has_vdm_end_ts = false;
   batch->has_cdm_end_ts = false;
   batch->barrier_untracked = false;

   struct agx_timestamps *ts = agx_batch_timestamps(batch);
   if (ts)
      memset(ts, 0, sizeof(*ts));

   if (agx_batch_is_compute(batch)) {
      batch->cdm = agx_encoder_allocate(batch, dev);
      memset(&batch->vdm, 0, sizeof(batch->vdm));
   } else {
      batch->vdm = agx_encoder_allocate(batch, dev);
      agx_encoder_bind_vdm_alias(batch, dev, &batch->vdm);
      memset(&batch->cdm, 0, sizeof(batch->cdm));
   }

   util_dynarray_init(&batch->cdm_dispatch, ctx);
   batch->m5_tess.stage = AGX_TESS_STAGE_NONE;
   util_dynarray_init(&batch->m5_tess.params, ctx);
   for (unsigned i = 0; i < AGX_TESS_STAGES; ++i)
      util_dynarray_init(&batch->m5_tess.launches[i], ctx);
   util_dynarray_init(&batch->scissor, ctx);
   util_dynarray_init(&batch->depth_bias, ctx);
   util_dynarray_init(&batch->timestamps, ctx);
   util_dynarray_init(&batch->g17p_vdm_aliases, ctx);
   util_dynarray_init(&batch->faulttrace_cmdbuf, ctx);
   util_dynarray_init(&batch->m5_render_programs, ctx);
   util_dynarray_init(&batch->m5_compute_programs, ctx);
   memset(&batch->m5_tile_program, 0, sizeof(batch->m5_tile_program));
   memset(&batch->m5_command, 0, sizeof(batch->m5_command));
   batch->m5_shader_writes = false;
   batch->prims_unknown = false;
   batch->known_prims = 0;
   batch->faulttrace_seqid = 0;

   batch->clear = 0;
   batch->draw = 0;
   batch->load = 0;
   batch->resolve = 0;
   batch->feedback = 0;
   batch->elided_load_mask = 0;
   batch->rt0_covered = false;
   memset(&batch->elided_tile_box, 0, sizeof(batch->elided_tile_box));
   memset(batch->uploaded_clear_color, 0, sizeof(batch->uploaded_clear_color));
   memset(batch->clear_color, 0, sizeof(batch->clear_color));
   batch->zero_sink = 0;
   batch->clear_depth = 0;
   batch->clear_stencil = 0;
   batch->varyings = 0;
   batch->heap = 0;
   batch->heap_cpu = NULL;
   assert(!batch->heap_rsrc);
   batch->heap_rsrc = NULL;
   batch->initialized = false;
   batch->native_rejected = false;
   batch->compute_dropped = false;
   batch->render_dropped = false;
   batch->draws_refused = 0;
   batch->draws = 0;
   batch->g17g_prims = 0;
   batch->g17g_small_budget = false;
   memset(&batch->tess_heap, 0, sizeof(batch->tess_heap));
   batch->incoherent_writes = false;
   batch->cdm_barrier_end = NULL;
   batch->cdm_strong_barrier_end = NULL;
   batch->cdm_kept_barrier = false;
   batch->coherent_writes = false;
   batch->storage_dispatches = 0;
   batch->compute_internal = false;
   batch->storage_min_threads = UINT64_MAX;
   batch->barrier_epoch = ctx->memory_barrier_epoch;
   batch->work_barriers = agx_barrier_state(ctx);
   batch->storage_only = false;
   batch->vtx_needs_render_barrier = false;
   batch->vtx_needs_compute_barrier = false;
   batch->query_access = false;
   agx_bo_unreference(dev, batch->sampler_heap.bo);
   batch->sampler_heap.bo = NULL;
   batch->sampler_heap.count = 0;
   batch->vs_scratch = false;
   batch->fs_scratch = false;
   batch->cs_scratch = false;
   memset(&batch->g18, 0, sizeof(batch->g18));
   batch->vs_preamble_scratch = 0;
   batch->fs_preamble_scratch = 0;
   batch->cs_preamble_scratch = 0;

   /* May get read before write, need to initialize to 0 to avoid GPU-side UAF
    * conditions.
    */
   batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] = 0;
   batch->uniforms.viewport_remap = 0;
   batch->uniforms.viewport_cut = 0;

   /* We need to emit prim state at the start. Max collides with all. */
   batch->reduced_prim = MESA_PRIM_COUNT;
   batch->viewport_inset = (struct agx_pixel_inset){0};
   batch->viewport_cuts = false;

   if (!batch->syncobj) {
      int ret = drmSyncobjCreate(dev->fd, 0, &batch->syncobj);
      assert(!ret && batch->syncobj);
   }

   agx_batch_mark_active(batch);
}

static void
agx_batch_print_stats(struct agx_device *dev, struct agx_batch *batch)
{
   if (u_printf_check_abort(stdout, &dev->printf)) {
      fprintf(stderr, "GPU abort");
      abort();
   }

   if (likely(!(dev->debug & AGX_DBG_STATS)) ||
       !__atomic_load_n(&batch->ctx->timestamps, __ATOMIC_ACQUIRE))
      return;

   struct agx_timestamps *ts = agx_batch_timestamps(batch);
   const double hz = (double)dev->params.command_timestamp_frequency_hz;
   if (!ts || hz <= 0.0)
      return;

   /* One line per command, for per-pass profiles: start, GPU microseconds,
    * and what the pass renders. */
   if (batch->cdm.bo && !batch->compute_dropped && ts->comp_end > ts->comp_start) {
      mesa_logw("AGXPROF C start=%llu us=%.1f\n",
                (unsigned long long)ts->comp_start,
                (ts->comp_end - ts->comp_start) * 1e6 / hz);
   }

   if (batch->vdm.bo && !batch->render_dropped && ts->frag_end > ts->vtx_start) {
      char fmts[160] = "";
      for (unsigned i = 0; i < batch->key.nr_cbufs; i++) {
         const struct pipe_surface *cb = &batch->key.cbufs[i];
         if (cb->texture)
            snprintf(fmts + strlen(fmts), sizeof(fmts) - strlen(fmts), "%s%s",
                     i ? "," : "", util_format_short_name(cb->format));
      }
      const struct pipe_surface *zs = &batch->key.zsbuf;
      mesa_logw("AGXPROF R start=%llu us=%.1f %ux%u draws=%u cb=%s zs=%s "
                "clear=%x load=%x fs=%08x\n",
                (unsigned long long)ts->vtx_start,
                (ts->frag_end - ts->vtx_start) * 1e6 / hz, batch->key.width,
                batch->key.height, batch->draws, fmts[0] ? fmts : "-",
                zs->texture ? util_format_short_name(zs->format) : "-",
                batch->clear, batch->load, batch->last_fs_source);
   }
}

/* M5 sets heap memory aside for a patch before it knows the levels
 * (agx_tess_heap_per_patch_B()). Expect of the next batches what this one used.
 *
 * Four times as much leaves room for levels that double until the next batch
 * completes, and no patch counts for less than one at level 4 or so. Another
 * batch may have had finer patches: forget what it used only slowly. A heap
 * that was too small for one render and is in fact being used may grow, as it
 * does when it overflows.
 */
static void
agx_batch_learn_tess_heap(struct agx_context *ctx,
                          const struct agx_batch *batch, uint32_t used_B,
                          uint32_t size_B, uint32_t max_B, bool overflowed)
{
   if (!batch->tess_heap.patches ||
       batch->tess_heap.epoch != ctx->tess_heap.epoch)
      return;

   if (overflowed) {
      ctx->tess_heap.patch_B = 0;
      return;
   }

   const uint64_t patch_B =
      DIV_ROUND_UP((uint64_t)used_B * 4, batch->tess_heap.patches);
   const uint32_t last_B = ctx->tess_heap.patch_B;
   ctx->tess_heap.patch_B =
      MAX3(MIN2(patch_B, UINT32_MAX), last_B - last_B / 8, 512);

   if (batch->tess_heap.full && used_B >= size_B / 8 && size_B < max_B)
      ctx->heap_size_B = MAX2(ctx->heap_size_B, MIN2(size_B * 2u, max_B));
}

static void
agx_batch_check_geometry_heap(struct agx_context *ctx, struct agx_batch *batch,
                              bool reset)
{
   if (!batch->heap_rsrc)
      return;

   const uint32_t heap_B = batch->heap_rsrc->width0;
   if (!reset && batch->heap_cpu && !batch->pool.failed &&
       !batch->compute_dropped && heap_B >= POLY_HEAP_UNIT_B) {
      struct agx_device *dev = agx_device(ctx->base.screen);
      const uint32_t max_B = agx_geometry_heap_max_size_B(dev->total_ram_B);
      const struct poly_heap h = *batch->heap_cpu;
      const uint32_t size_B = h.size ? MIN2(h.size, heap_B) : heap_B;
      const uint32_t capacity = size_B / POLY_HEAP_UNIT_B;
      const uint32_t max_large = capacity / POLY_HEAP_LARGE_QUANTUM;
      const bool overflowed =
         h.bottom > capacity || h.large_demand > max_large ||
         (h.refused & POLY_HEAP_REFUSED_ROOM) != 0;

      agx_batch_learn_tess_heap(ctx, batch,
                                MIN2(h.bottom, capacity) * POLY_HEAP_UNIT_B,
                                size_B, max_B, overflowed);

      if (overflowed) {
         const uint32_t cur_B = MAX2(ctx->heap_size_B, size_B);
         if (cur_B < max_B) {
            const uint32_t next_B = MIN2(cur_B * 2u, max_B);
            ctx->heap_size_B = next_B;
            mesa_logw("aurora: geometry heap: a geometry, tessellation or "
                      "index pass needed more than %u MiB; growing next "
                      "batch heap to %u MiB",
                      size_B >> 20, next_B >> 20);
         } else if (!ctx->heap_drop_logged) {
            ctx->heap_drop_logged = true;
            mesa_logw("aurora: geometry heap: a geometry, tessellation or "
                      "index pass needed more than %u MiB, the maximum on "
                      "this context (reported once)",
                      size_B >> 20);
         }
      }
   }

   assert(ctx->heap_batch_refs > 0);
   ctx->heap_batch_refs--;
   pipe_resource_reference(&batch->heap_rsrc, NULL);
   batch->heap_cpu = NULL;

   if (ctx->heap_batch_refs == 0) {
      ctx->heap_last_used_ns = os_time_get_nano();
      /* Release an undersized cached heap right away so it returns to the BO
       * cache instead of sitting unused until the next draw allocates larger.
       */
      if (ctx->heap && ctx->heap->width0 < ctx->heap_size_B)
         pipe_resource_reference(&ctx->heap, NULL);
   }
}

bool
agx_context_trim_heap_if_idle(struct agx_context *ctx, int64_t now_ns,
                              int64_t idle_ns)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   if (!ctx->heap || ctx->heap_batch_refs != 0 || ctx->submit_quarantined ||
       p_atomic_read(&ctx->any_faults) || agx_device_vm_failed(dev))
      return false;

   if (idle_ns > 0 && (now_ns < ctx->heap_last_used_ns ||
                       now_ns - ctx->heap_last_used_ns < idle_ns))
      return false;

   pipe_resource_reference(&ctx->heap, NULL);
   return true;
}

size_t
agx_context_trim_scratch_if_idle(struct agx_context *ctx, int64_t now_ns,
                                 int64_t idle_ns)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   if (ctx->submit_quarantined || p_atomic_read(&ctx->any_faults) ||
       agx_device_vm_failed(dev))
      return 0;

   if (!BITSET_IS_EMPTY(ctx->batches.active) ||
       !BITSET_IS_EMPTY(ctx->batches.queued) ||
       !BITSET_IS_EMPTY(ctx->batches.submitted))
      return 0;

   size_t freed = 0;
   freed += agx_scratch_trim_if_idle(&ctx->scratch_vs, now_ns, idle_ns);
   freed += agx_scratch_trim_if_idle(&ctx->scratch_fs, now_ns, idle_ns);
   freed += agx_scratch_trim_if_idle(&ctx->scratch_cs, now_ns, idle_ns);
   return freed;
}

static void
agx_batch_cleanup(struct agx_context *ctx, struct agx_batch *batch, bool reset)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   if (ctx->last_submit_batch == batch)
      ctx->last_submit_batch = NULL;
   if (batch->exported_fence)
      agx_fence_reference(ctx->base.screen, &batch->exported_fence, NULL);

   assert(batch->ctx == ctx);
   assert(!batch->submit_quarantined);
   assert(agx_batch_is_submitted(batch));

   assert(ctx->batch != batch);

   uint64_t begin_ts = ~0, end_ts = 0;
   bool missing_end_ts = false;
   if (batch->timestamps.size) {
      struct agx_timestamps *ts = agx_batch_timestamps(batch);

      if (batch->cdm.bo && !batch->compute_dropped) {
         if (ts && batch->has_cdm_end_ts) {
            begin_ts = MIN2(begin_ts, ts->comp_start);
            end_ts = MAX2(end_ts, ts->comp_end);
         } else {
            missing_end_ts = true;
         }
      }

      if (batch->vdm.bo && !batch->render_dropped) {
         if (ts && batch->has_vdm_end_ts) {
            begin_ts = MIN2(begin_ts, ts->vtx_start);
            end_ts = MAX2(end_ts, ts->frag_end);
         } else {
            missing_end_ts = true;
         }
      }
   }

   agx_finish_batch_queries(batch, begin_ts, end_ts, missing_end_ts);

   /* Diagnostic CPU observation after retirement distinguishes an empty
    * multisample store from a later texture-fetch or resolve problem. */
   if (!reset && (dev->debug & AGX_DBG_ASYNCTRACE) &&
       batch->key.nr_cbufs == 1 && batch->key.cbufs[0].texture &&
       batch->key.cbufs[0].format == PIPE_FORMAT_R8_UNORM &&
       util_res_sample_count(batch->key.cbufs[0].texture) > 1) {
      struct agx_resource *rt = agx_resource(batch->key.cbufs[0].texture);
      const size_t size = MIN2(rt->layout.size_B, rt->bo->size);
      const uint8_t *map = size <= 4 * 1024 * 1024 ? agx_bo_map(rt->bo) : NULL;
      if (map) {
         size_t nonzero = 0, full = 0;
         size_t first = size, last = 0, quarters[4] = {0}, residues[4] = {0};
         for (size_t i = 0; i < size; ++i) {
            nonzero += map[i] != 0;
            full += map[i] == 0xff;
            if (map[i]) {
               first = MIN2(first, i);
               last = i;
               quarters[MIN2((i * 4) / size, 3)]++;
               residues[i % 4]++;
            }
         }
         agx_msg("MSAA image at retire: base=0x%llx size=0x%zx "
                 "nonzero=%zu full=%zu samples=%u first=0x%zx last=0x%zx "
                 "quarters=%zu,%zu,%zu,%zu residues4=%zu,%zu,%zu,%zu\n",
                 (unsigned long long)agx_map_gpu(rt), size, nonzero, full,
                 util_res_sample_count(&rt->base.b), first, last,
                 quarters[0], quarters[1], quarters[2], quarters[3],
                 residues[0], residues[1], residues[2], residues[3]);
      }
   }

   if (reset) {
      AGX_BATCH_FOREACH_BO(batch, entry) {
         struct agx_bo *bo = *entry;
         unsigned handle = bo->handle;
         /* We should write no buffers if this is an empty batch */
         assert(agx_writer_get(ctx, handle) != batch);

         agx_bo_unreference(dev, bo);
      }
   } else {
      AGX_BATCH_FOREACH_BO(batch, entry) {
         struct agx_bo *bo = *entry;
         unsigned handle = bo->handle;

         /* There is no more writer on this context for anything we wrote */
         struct agx_batch *writer = agx_writer_get(ctx, handle);

         if (writer == batch) {
            batch_debug(batch, "Releases BO @ 0x%" PRIx64, bo->va->addr);
            agx_writer_remove(ctx, handle);
         }

         p_atomic_cmpxchg(&bo->writer,
                          agx_bo_writer(ctx->queue_id, batch->syncobj), 0);

         agx_bo_unreference(dev, bo);
      }
   }

   agx_batch_check_geometry_heap(ctx, batch, reset);

   if (!reset && (batch->vs_scratch || batch->fs_scratch || batch->cs_scratch)) {
      const int64_t now_ns = os_time_get_nano();
      if (batch->vs_scratch)
         ctx->scratch_vs.last_used_ns = now_ns;
      if (batch->fs_scratch)
         ctx->scratch_fs.last_used_ns = now_ns;
      if (batch->cs_scratch)
         ctx->scratch_cs.last_used_ns = now_ns;
   }

   agx_bo_unreference(dev, screen->rodata);
   agx_bo_unreference(dev, batch->sampler_heap.bo);
   batch->sampler_heap.bo = NULL;
   batch->sampler_heap.count = 0;
   agx_encoder_cleanup(dev, &batch->vdm);
   agx_encoder_cleanup(dev, &batch->cdm);
   agx_pool_cleanup(&batch->pool);
   agx_pool_cleanup(&batch->pipeline_pool);

   util_dynarray_clear(&batch->bo_list.list);
   util_dynarray_clear(&batch->bo_list.written);
   batch->submit_seq = 0;
   batch->waited_flush_seqid = 0;
   batch->waited_flush_gen = 0;
   util_dynarray_fini(&batch->cdm_dispatch);
   util_dynarray_fini(&batch->m5_tess.params);
   for (unsigned i = 0; i < AGX_TESS_STAGES; ++i)
      util_dynarray_fini(&batch->m5_tess.launches[i]);
   util_dynarray_fini(&batch->scissor);
   util_dynarray_fini(&batch->depth_bias);
   agx_batch_clear_timestamps(dev, batch);
   util_dynarray_fini(&batch->timestamps);
   util_dynarray_fini(&batch->g17p_vdm_aliases);
   util_dynarray_fini(&batch->faulttrace_cmdbuf);
   util_dynarray_fini(&batch->m5_render_programs);
   util_dynarray_fini(&batch->m5_compute_programs);

   if (!(dev->debug & (AGX_DBG_TRACE | AGX_DBG_SYNC))) {
      agx_batch_print_stats(dev, batch);
   }

   if (batch->stage_uniforms) {
      if (!ctx->stage_uniforms_cache)
         ctx->stage_uniforms_cache = batch->stage_uniforms;
      else
         free(batch->stage_uniforms);
      batch->stage_uniforms = NULL;
   }

   util_unreference_framebuffer_state(&batch->key);
   agx_batch_mark_complete(batch);
}

/* On a queue that returns from a submission before it retires
 * (DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT), a batch that fails afterwards
 * signals its output fence with the error; only the queue's next submission
 * fails with it. Check the signalled fence before a batch is retired and
 * the caller reads what it wrote, and report the context as reset if the
 * batch failed.
 */
static void
agx_check_batch_fence(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   int fd = -1;

   /* drm/aurora returns from a submission before the GPU executes it without
    * advertising DRM_ASAHI_FEATURE_ASYNC_SUBMIT, and records VM failures on
    * the mapped status page before signalling the fence. Check it here (one
    * atomic load, no ioctl) so retiring a cancelled batch marks the context
    * faulted even before the next submit. */
   if (dev->aurora_v2 && agx_device_vm_failed(dev)) {
      agx_batch_mark_context_fault(ctx);
      return;
   }

   if (!ctx->async_submit)
      return;
   if (drmSyncobjExportSyncFile(dev->fd, batch->syncobj, &fd) || fd < 0)
      return;

   struct sync_file_info info = {0};
   int ret;
   do {
      ret = ioctl(fd, SYNC_IOC_FILE_INFO, &info);
   } while (ret == -1 && errno == EINTR);
   close(fd);
   if (ret || info.status >= 0)
      return;

   agx_msg("batch failed after submission: %s\n", strerror(-info.status));
   agx_batch_mark_context_fault(ctx);
}

static void
agx_retire_batch(struct agx_context *ctx, struct agx_batch *batch,
                 bool completed, bool check_fence)
{
   if (check_fence)
      agx_check_batch_fence(ctx, batch);

   if (completed) {
      if (!ctx->any_faults && batch->waited_flush_seqid) {
         if (batch->waited_flush_gen > ctx->flush_retired_gen) {
            ctx->flush_retired_gen = batch->waited_flush_gen;
            ctx->flush_retired_seqid = batch->waited_flush_seqid;
         } else if (batch->waited_flush_gen == ctx->flush_retired_gen) {
            ctx->flush_retired_seqid =
               MAX2(ctx->flush_retired_seqid, batch->waited_flush_seqid);
         }
      }
      if (batch->exported_fence)
         p_atomic_set(&batch->exported_fence->signaled, true);
      if (ctx->last_submit_batch == batch)
         ctx->last_submit_complete = true;
   }

   agx_batch_cleanup(ctx, batch, false);
}

/* Coalesced batches share a single kernel submission and completion fence.
 * Check fence error status once for the submission and retire all completed
 * siblings together so neither agx_cleanup_batches(), agx_poll_batch(), nor
 * agx_sync_batch() pays redundant sync_file exports or wait ioctls per batch. */
static void
agx_retire_batch_group(struct agx_context *ctx, struct agx_batch *batch,
                       bool completed)
{
   const uint64_t seq = completed ? batch->submit_seq : 0;
   agx_retire_batch(ctx, batch, completed, true);

   if (seq) {
      unsigned i;
      foreach_submitted(ctx, i) {
         struct agx_batch *slot = &ctx->batches.slots[i];
         if (!slot->submit_quarantined && slot->submit_seq == seq)
            agx_retire_batch(ctx, slot, true, false);
      }
   }
}

int
agx_cleanup_batches(struct agx_context *ctx)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   unsigned i;
   unsigned count = 0;
   struct agx_batch *batches[AGX_MAX_BATCHES];
   uint32_t syncobjs[AGX_MAX_BATCHES];
   uint32_t first = 0;

   foreach_submitted(ctx, i) {
      struct agx_batch *slot = &ctx->batches.slots[i];
      if (slot->submit_quarantined)
         continue;

      if (slot->exported_fence && p_atomic_read(&slot->exported_fence->signaled)) {
         agx_retire_batch_group(ctx, slot, true);
         return i;
      }

      /* Coalesced batches share a single kernel submission and fence; poll
       * each submission once and retire the whole group together below. */
      if (slot->submit_seq) {
         bool seen = false;
         for (unsigned j = 0; j < count; ++j) {
            if (batches[j]->submit_seq == slot->submit_seq) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;
      }

      batches[count] = slot;
      syncobjs[count++] = slot->syncobj;
   }

   if (!count)
      return -1;

   int ret = agx_syncobj_wait_retry(dev->fd, syncobjs, count, 0, 0, &first);
   if (ret || first >= count)
      return -1;
   int freed = agx_batch_idx(batches[first]);
   agx_retire_batch_group(ctx, batches[first], true);

   return freed;
}

unsigned
agx_reap_completed_batches(struct agx_context *ctx)
{
   unsigned reaped = 0;

   while (agx_cleanup_batches(ctx) >= 0)
      reaped++;

   if (ctx->heap || ctx->scratch_vs.buf || ctx->scratch_fs.buf ||
       ctx->scratch_cs.buf) {
      const int64_t now_ns = os_time_get_nano();
      agx_context_trim_heap_if_idle(ctx, now_ns, AGX_GEOMETRY_HEAP_IDLE_NS);
      agx_context_trim_scratch_if_idle(ctx, now_ns, AGX_SCRATCH_IDLE_TRIM_NS);
   }

   return reaped;
}

static struct agx_batch *
agx_get_batch_for_framebuffer(struct agx_context *ctx,
                              const struct pipe_framebuffer_state *state)
{
   /* Look if we have a matching batch */
   unsigned i;
   foreach_active(ctx, i) {
      struct agx_batch *candidate = &ctx->batches.slots[i];

      if (util_framebuffer_state_equal(&candidate->key, state)) {
         /* Its allocation failed, so it is lost: start a fresh one. */
         if (unlikely(agx_batch_alloc_failed(candidate))) {
            agx_flush_batch(ctx, candidate);
            break;
         }

         /* We found a match, increase the seqnum for the LRU
          * eviction logic.
          */
         candidate->seqnum = ++ctx->batches.seqnum;
         return candidate;
      }
   }

   /* Look for a free batch */
   for (i = 0; i < AGX_MAX_BATCHES; ++i) {
      if (!BITSET_TEST(ctx->batches.active, i) &&
          !BITSET_TEST(ctx->batches.queued, i) &&
          !BITSET_TEST(ctx->batches.submitted, i)) {
         struct agx_batch *batch = &ctx->batches.slots[i];
         agx_batch_init(ctx, state, batch);
         return batch;
      }
   }

   /* Try to clean up one batch */
   int freed = agx_cleanup_batches(ctx);
   if (freed >= 0) {
      struct agx_batch *batch = &ctx->batches.slots[freed];
      agx_batch_init(ctx, state, batch);
      return batch;
   }

   /* Drain queued batches before evicting so they become submitted and
    * eligible for retirement or LRU wait. */
   if (ctx->pending.batches.size) {
      agx_submit_pending(ctx);
      freed = agx_cleanup_batches(ctx);
      if (freed >= 0) {
         struct agx_batch *batch = &ctx->batches.slots[freed];
         agx_batch_init(ctx, state, batch);
         return batch;
      }
   }

   /* Else, evict something */
   struct agx_batch *batch = NULL;
   do {
      batch = NULL;
      bool submitted = false;
      for (i = 0; i < AGX_MAX_BATCHES; ++i) {
         struct agx_batch *candidate = &ctx->batches.slots[i];
         bool cand_submitted = BITSET_TEST(ctx->batches.submitted, i);
         if (candidate->submit_quarantined)
            continue;

         /* Prefer submitted batches first */
         if (!cand_submitted && submitted)
            continue;

         if (!batch || batch->seqnum > candidate->seqnum) {
            batch = candidate;
            submitted = cand_submitted;
         }
      }
      if (!batch) {
         ctx->submit_quarantined = true;
         p_atomic_set(&agx_screen(ctx->base.screen)->submit_quarantined, true);
         agx_batch_mark_context_fault(ctx);
         return NULL;
      }

      agx_sync_batch_for_reason(ctx, batch, "Too many batches");
   } while (batch->submit_quarantined);

   /* Batch is now free */
   agx_batch_init(ctx, state, batch);
   return batch;
}

void
agx_flush_kept_compute_batches(struct agx_context *ctx, const char *reason)
{
   unsigned idx;
   foreach_active(ctx, idx) {
      struct agx_batch *b = &ctx->batches.slots[idx];
      if (agx_batch_is_compute(b) && b->cdm_kept_barrier)
         agx_flush_batch_for_reason(ctx, b, reason);
   }
}

struct agx_batch *
agx_get_batch(struct agx_context *ctx)
{
   if (ctx->batch && unlikely(agx_batch_alloc_failed(ctx->batch)))
      agx_flush_batch(ctx, ctx->batch);

   agx_flush_kept_compute_batches(ctx, "Compute barrier before graphics");

   if (!ctx->batch || agx_batch_is_compute(ctx->batch)) {
      ctx->batch = agx_get_batch_for_framebuffer(ctx, &ctx->framebuffer);
      if (unlikely(!ctx->batch))
         return NULL;
      agx_dirty_all(ctx);
   }

   assert(util_framebuffer_state_equal(&ctx->framebuffer, &ctx->batch->key));
   return ctx->batch;
}

struct agx_batch *
agx_get_compute_batch(struct agx_context *ctx)
{
   agx_dirty_all(ctx);

   struct pipe_framebuffer_state key = {.width = AGX_COMPUTE_BATCH_WIDTH};
   ctx->batch = agx_get_batch_for_framebuffer(ctx, &key);
   return ctx->batch;
}

struct agx_batch *
agx_get_compute_batch_with_cdm_space(struct agx_context *ctx,
                                     unsigned launches)
{
   struct agx_batch *batch = agx_get_compute_batch(ctx);
   if (unlikely(!batch))
      return NULL;

   /* Reserve room for @launches precompiled dispatches (including any barrier
    * and stream terminate) while preserving the headroom agx_launch_grid()
    * expects before its post-dispatch flush check. */
   const size_t min_bytes =
      (size_t)launches * 128u + agx_cdm_dispatch_upper_bound();

   if (!batch->cdm.current || batch->cdm.end < batch->cdm.current ||
       (size_t)(batch->cdm.end - batch->cdm.current) < min_bytes) {
      agx_flush_batch_for_reason(ctx, batch, "CDM overfull");
      batch = agx_get_compute_batch(ctx);
      if (unlikely(!batch))
         return NULL;
   }

   agx_batch_init_state(batch);
   return batch;
}

void
agx_flush_all(struct agx_context *ctx, const char *reason)
{
   unsigned idx;
   foreach_active(ctx, idx) {
      if (reason)
         perf_debug_ctx(ctx, "Flushing due to: %s\n", reason);

      agx_flush_batch(ctx, &ctx->batches.slots[idx]);
   }

   agx_submit_pending(ctx);
}

void
agx_flush_batch_for_reason(struct agx_context *ctx, struct agx_batch *batch,
                           const char *reason)
{
   if (reason)
      perf_debug_ctx(ctx, "Flushing due to: %s\n", reason);

   if (agx_batch_is_active(batch))
      agx_flush_batch(ctx, batch);
}

#define AGX_RANGE_ALL UINT64_MAX

/* Record that @batch accesses [start, end) of @rsrc's BO. A whole-resource
 * access is recorded as [0, AGX_RANGE_ALL). */
static void
agx_batch_note_range(struct agx_batch *batch, struct agx_resource *rsrc,
                     uint64_t start, uint64_t end)
{
   if (rsrc->base.b.target != PIPE_BUFFER)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(batch->bo_list.recent_range_bos); ++i) {
      if (batch->bo_list.recent_range_bos[i] == rsrc->bo) {
         struct agx_bo_range *r = util_dynarray_element(
            &batch->bo_list.range_list, struct agx_bo_range,
            batch->bo_list.recent_range_idx[i]);
         r->start = MIN2(r->start, start);
         r->end = MAX2(r->end, end);
         return;
      }
   }

   struct hash_entry *e =
      _mesa_hash_table_search(batch->bo_list.ranges, rsrc->bo);
   if (e) {
      unsigned idx = (uintptr_t)e->data - 1;
      struct agx_bo_range *r = util_dynarray_element(
         &batch->bo_list.range_list, struct agx_bo_range, idx);
      r->start = MIN2(r->start, start);
      r->end = MAX2(r->end, end);
      unsigned slot = batch->bo_list.recent_range_next++ & 3u;
      batch->bo_list.recent_range_bos[slot] = rsrc->bo;
      batch->bo_list.recent_range_idx[slot] = idx;
   } else {
      struct agx_bo_range r = {start, end};
      util_dynarray_append(&batch->bo_list.range_list, r);
      unsigned count = util_dynarray_num_elements(&batch->bo_list.range_list,
                                                  struct agx_bo_range);
      _mesa_hash_table_insert(batch->bo_list.ranges, rsrc->bo,
                              (void *)(uintptr_t)count);
      unsigned slot = batch->bo_list.recent_range_next++ & 3u;
      batch->bo_list.recent_range_bos[slot] = rsrc->bo;
      batch->bo_list.recent_range_idx[slot] = count - 1;
   }
}

/* Whether @batch may touch [start, end) of @rsrc's BO. Conservative: any BO
 * in the batch without a recorded range counts as fully accessed. */
static bool
agx_batch_touches_range(struct agx_batch *batch, struct agx_resource *rsrc,
                        uint64_t start, uint64_t end)
{
   if (!agx_batch_uses_bo(batch, rsrc->bo))
      return false;
   if (rsrc->base.b.target != PIPE_BUFFER || (start == 0 && end == AGX_RANGE_ALL))
      return true;

   struct hash_entry *e =
      _mesa_hash_table_search(batch->bo_list.ranges, rsrc->bo);
   if (!e)
      return true;

   const struct agx_bo_range *r = util_dynarray_element(
      &batch->bo_list.range_list, struct agx_bo_range, (uintptr_t)e->data - 1);
   return r->start < end && start < r->end;
}

static void
agx_flush_readers_except_range(struct agx_context *ctx,
                               struct agx_resource *rsrc,
                               struct agx_batch *except, const char *reason,
                               bool sync, uint64_t start, uint64_t end)
{
   unsigned idx;

   /* Flush everything to the hardware first */
   foreach_active(ctx, idx) {
      struct agx_batch *batch = &ctx->batches.slots[idx];

      if (batch == except)
         continue;

      if (agx_batch_touches_range(batch, rsrc, start, end)) {
         perf_debug_ctx(ctx, "Flush reader due to: %s\n", reason);
         agx_flush_batch(ctx, batch);
      }
   }

   /* Then wait on everything if necessary */
   if (sync) {
      foreach_queued(ctx, idx) {
         struct agx_batch *batch = &ctx->batches.slots[idx];

         if (batch != except && agx_batch_uses_bo(batch, rsrc->bo)) {
            agx_submit_pending(ctx);
            break;
         }
      }

      foreach_submitted(ctx, idx) {
         struct agx_batch *batch = &ctx->batches.slots[idx];

         if (batch == except || !agx_batch_is_submitted(batch))
            continue;

         if (agx_batch_uses_bo(batch, rsrc->bo)) {
            perf_debug_ctx(ctx, "Sync reader due to: %s\n", reason);
            agx_sync_batch(ctx, batch);
         }
      }
   }
}

static void
agx_flush_readers_except(struct agx_context *ctx, struct agx_resource *rsrc,
                         struct agx_batch *except, const char *reason,
                         bool sync)
{
   agx_flush_readers_except_range(ctx, rsrc, except, reason, sync, 0,
                                  AGX_RANGE_ALL);
}

static void
agx_flush_writer_except(struct agx_context *ctx, struct agx_resource *rsrc,
                        struct agx_batch *except, const char *reason, bool sync)
{
   struct agx_batch *writer = agx_writer_get(ctx, rsrc->bo->handle);

   if (writer && writer != except &&
       (agx_batch_is_active(writer) || agx_batch_is_queued(writer) ||
        agx_batch_is_submitted(writer))) {
      if (agx_batch_is_active(writer) || sync) {
         perf_debug_ctx(ctx, "%s writer due to: %s\n", sync ? "Sync" : "Flush",
                        reason);
      }
      if (agx_batch_is_active(writer))
         agx_flush_batch(ctx, writer);
      if (sync && agx_batch_is_queued(writer))
         agx_submit_pending(ctx);
      /* Check for submitted state, because if the batch was a no-op it'll
       * already be cleaned up */
      if (sync && agx_batch_is_submitted(writer))
         agx_sync_batch(ctx, writer);
   }
}

bool
agx_any_batch_uses_resource(struct agx_context *ctx, struct agx_resource *rsrc)
{
   unsigned idx;
   foreach_active(ctx, idx) {
      struct agx_batch *batch = &ctx->batches.slots[idx];

      if (agx_batch_uses_bo(batch, rsrc->bo))
         return true;
   }

   foreach_queued(ctx, idx) {
      struct agx_batch *batch = &ctx->batches.slots[idx];

      if (agx_batch_uses_bo(batch, rsrc->bo))
         return true;
   }

   foreach_submitted(ctx, idx) {
      struct agx_batch *batch = &ctx->batches.slots[idx];

      if (agx_batch_uses_bo(batch, rsrc->bo))
         return true;
   }

   return false;
}

void
agx_flush_readers(struct agx_context *ctx, struct agx_resource *rsrc,
                  const char *reason)
{
   agx_flush_readers_except(ctx, rsrc, NULL, reason, false);
}

void
agx_sync_readers(struct agx_context *ctx, struct agx_resource *rsrc,
                 const char *reason)
{
   agx_flush_readers_except(ctx, rsrc, NULL, reason, true);
}

void
agx_flush_writer(struct agx_context *ctx, struct agx_resource *rsrc,
                 const char *reason)
{
   agx_flush_writer_except(ctx, rsrc, NULL, reason, false);
}

void
agx_sync_writer(struct agx_context *ctx, struct agx_resource *rsrc,
                const char *reason)
{
   agx_flush_writer_except(ctx, rsrc, NULL, reason, true);
}

static void agx_batch_reads_internal(struct agx_batch *batch,
                                     struct agx_resource *rsrc,
                                     uint64_t start, uint64_t end);

static bool
agx_batch_written_has_bo(const struct agx_batch *batch, const struct agx_bo *bo)
{
   util_dynarray_foreach(&batch->bo_list.written, struct agx_bo *, entry) {
      if (*entry == bo)
         return true;
   }
   return false;
}

static void
agx_batch_note_vtx_bo(struct agx_batch *batch, struct agx_bo *bo)
{
   struct agx_context *ctx = batch->ctx;
   uint64_t bw = p_atomic_read(&bo->writer);
   if ((bo->flags & AGX_BO_SHARED) ||
       (agx_bo_writer_syncobj(bw) &&
        agx_bo_writer_queue(bw) != ctx->queue_id)) {
      agx_batch_require_vtx_barriers(batch);
      return;
   }

   /* A live render can still become a CDM fast clear or a mixed batch. */
   struct agx_batch *writer = agx_writer_get(ctx, bo->handle);
   if (writer && writer != batch && agx_batch_is_active(writer)) {
      agx_batch_require_vtx_barriers(batch);
      return;
   }

   /* The writer table may already point to this batch. Inspect the actual
    * commands of every outstanding producer, including converted clears. */
   util_dynarray_foreach(&ctx->pending.batches, struct agx_pending_batch,
                         entry) {
      if (agx_batch_written_has_bo(entry->batch, bo)) {
         batch->vtx_needs_render_barrier |= entry->has_render;
         batch->vtx_needs_compute_barrier |= entry->has_compute;
      }
   }

   unsigned i;
   foreach_submitted(ctx, i) {
      struct agx_batch *other = &ctx->batches.slots[i];
      if (agx_batch_written_has_bo(other, bo)) {
         batch->vtx_needs_render_barrier |=
            other->submitted_has_vdm || other->submit_quarantined;
         batch->vtx_needs_compute_barrier |=
            other->submitted_has_cdm || other->submit_quarantined;
      }
   }
}

void
agx_batch_note_vtx_read(struct agx_batch *batch, struct agx_resource *rsrc)
{
   if (!rsrc || !rsrc->bo ||
       (batch->vtx_needs_render_barrier && batch->vtx_needs_compute_barrier))
      return;

   agx_batch_note_vtx_bo(batch, rsrc->bo);
   if (rsrc->separate_stencil && rsrc->separate_stencil->bo)
      agx_batch_note_vtx_bo(batch, rsrc->separate_stencil->bo);
}

void
agx_batch_reads(struct agx_batch *batch, struct agx_resource *rsrc)
{
   agx_batch_reads_internal(batch, rsrc, 0, AGX_RANGE_ALL);
}

void
agx_batch_reads_range(struct agx_batch *batch, struct agx_resource *rsrc,
                      uint64_t offset, uint64_t size)
{
   if (!size) {
      agx_batch_reads_internal(batch, rsrc, 0, AGX_RANGE_ALL);
      return;
   }

   uint64_t end;
   if (__builtin_add_overflow(offset, size, &end))
      end = AGX_RANGE_ALL;
   agx_batch_reads_internal(batch, rsrc, offset, end);
}

static void
agx_batch_reads_internal(struct agx_batch *batch, struct agx_resource *rsrc,
                         uint64_t start, uint64_t end)
{
   agx_batch_record_barriers(batch);
   agx_batch_add_bo(batch, rsrc->bo);
   agx_batch_note_range(batch, rsrc, start, end);

   if (rsrc->separate_stencil)
      agx_batch_add_bo(batch, rsrc->separate_stencil->bo);

   /* Don't hazard track fake resources internally created for meta */
   if (!rsrc->base.b.screen)
      return;

   batch_debug(batch, "Reads BO @ 0x%" PRIx64 " (%s)", rsrc->bo->va->addr,
               rsrc->bo->label ? rsrc->bo->label : "unlabelled");

   /* Hazard: read-after-write. A separate stencil plane is its own resource
    * with its own writer (a stencil-only blit renders to it alone), and the
    * BO was just added to this batch, so its writer is a hazard too.
    */
   struct agx_batch *writer = agx_writer_get(batch->ctx, rsrc->bo->handle);
   if (unlikely(writer && writer != batch))
      agx_flush_writer_except(batch->ctx, rsrc, batch, "Read from another batch",
                              false);

   /* A combined depth/stencil read also retains the separate stencil BO.
    * Its writer may differ after a plane-by-plane blit, so resolve that
    * dependency before submitting the reader as well. */
   if (rsrc->separate_stencil)
      agx_flush_writer_except(batch->ctx, rsrc->separate_stencil, batch,
                              "Read stencil from another batch", false);
}

static void
agx_batch_writes_internal(struct agx_batch *batch, struct agx_resource *rsrc,
                          unsigned level, uint64_t start, uint64_t end,
                          bool storage)
{
   agx_batch_record_barriers(batch);
   struct agx_context *ctx = batch->ctx;
   struct agx_batch *writer = agx_writer_get(ctx, rsrc->bo->handle);

   assert(batch->initialized);

   if (!storage)
      batch->coherent_writes = true;

   agx_flush_readers_except_range(ctx, rsrc, batch, "Write from other batch",
                                  false, start, end);

   agx_resource_set_valid(rsrc, level);

   /* Nothing to do if we're already writing */
   if (writer == batch) {
      agx_batch_note_range(batch, rsrc, start, end);
      return;
   }

   /* Hazard: writer-after-write, write-after-read */
   if (writer)
      agx_flush_writer(ctx, rsrc, "Multiple writers");

   /* Write is strictly stronger than a read */
   agx_batch_reads_internal(batch, rsrc, start, end);

   writer = agx_writer_get(ctx, rsrc->bo->handle);
   assert(!writer || agx_batch_is_submitted(writer) ||
          agx_batch_is_queued(writer));

   /* We are now the new writer. Disregard the previous writer -- anything that
    * needs to wait for the writer going forward needs to wait for us.
    */
   agx_writer_remove(ctx, rsrc->bo->handle);
   agx_writer_add(ctx, agx_batch_idx(batch), rsrc->bo->handle);
   util_dynarray_append(&batch->bo_list.written, rsrc->bo);
   if (rsrc->separate_stencil && rsrc->separate_stencil->bo)
      util_dynarray_append(&batch->bo_list.written, rsrc->separate_stencil->bo);
   assert(agx_batch_is_active(batch));
   batch_debug(batch, "Becomes writer of BO @ 0x%" PRIx64 " (%s)",
               rsrc->bo->va->addr,
               rsrc->bo->label ? rsrc->bo->label : "unlabelled");
}

static void
agx_batch_writes_whole(struct agx_batch *batch, struct agx_resource *rsrc,
                       unsigned level, bool storage)
{
   agx_batch_writes_internal(batch, rsrc, level, 0, AGX_RANGE_ALL, storage);

   if (rsrc->base.b.target == PIPE_BUFFER) {
      /* Assume BOs written by the GPU are fully valid */
      agx_valid_buffer_range_set_full(rsrc);
   }
}

static void
agx_batch_writes_buffer_range(struct agx_batch *batch,
                              struct agx_resource *rsrc, unsigned offset,
                              unsigned size, bool storage)
{
   assert(rsrc->base.b.target == PIPE_BUFFER);
   const uint64_t end = (uint64_t)offset + size;
   agx_batch_writes_internal(batch, rsrc, 0, offset, end, storage);
   agx_valid_buffer_range_add(rsrc, offset, (unsigned)MIN2(end, (uint64_t)UINT32_MAX));
}

void
agx_batch_writes(struct agx_batch *batch, struct agx_resource *rsrc,
                 unsigned level)
{
   agx_batch_writes_whole(batch, rsrc, level, false);
}

void
agx_batch_writes_range(struct agx_batch *batch, struct agx_resource *rsrc,
                       unsigned offset, unsigned size)
{
   agx_batch_writes_buffer_range(batch, rsrc, offset, size, false);
}

/* Writes through a shader storage binding: SSBOs, images and global
 * buffers. GL orders them against later commands only at a memory barrier.
 */
void
agx_batch_writes_storage(struct agx_batch *batch, struct agx_resource *rsrc,
                         unsigned level)
{
   agx_batch_writes_whole(batch, rsrc, level, true);
}

void
agx_batch_writes_storage_range(struct agx_batch *batch,
                               struct agx_resource *rsrc, unsigned offset,
                               unsigned size)
{
   agx_batch_writes_buffer_range(batch, rsrc, offset, size, true);
}

/* DRM_ASAHI_RENDER_FRAGMENT_BARRIERS moves a render's wait for earlier renders
 * to its fragment half. Kernels that accept the flag without
 * DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS may drop that wait instead, so
 * the flag is only set when both are reported. */
static bool
agx_ordered_fragment_barriers(const struct agx_device *dev)
{
   const uint64_t needed = DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                           DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
   return (dev->params.features & needed) == needed;
}

static bool
agx_batch_conflicts(const struct agx_batch *prev, const struct agx_batch *batch)
{
   if (prev->bo_list.written.size) {
      util_dynarray_foreach(&prev->bo_list.written, struct agx_bo *, entry) {
         if (_mesa_set_search(batch->bo_list.set, *entry))
            return true;
      }
   }

   if (batch->bo_list.written.size) {
      util_dynarray_foreach(&batch->bo_list.written, struct agx_bo *, entry) {
         if (_mesa_set_search(prev->bo_list.set, *entry))
            return true;
      }
   }

   return false;
}

/* Persist side effects, not the inputs to one ioctl. An explicit acquire
 * drains pending work and agx_get_in_sync imports it on every submit until
 * signalled. Each group waits on its own screen publication (including the
 * generation) until clean retirement. Shared and foreign BOs reacquire on
 * use, and local RAW/WAR/WAW hazards still go through agx_batch_conflicts.
 * A disjoint pass need not inherit a swapchain BO's acquire. */
static bool
agx_batch_untracked(const struct agx_batch *batch)
{
   return batch->barrier_untracked || batch->heap || batch->vs_scratch ||
          batch->fs_scratch || batch->cs_scratch || batch->timestamps.size ||
          batch->query_access || batch->ctx->global_buffers.size;
}


/* A shader barrier orders later stores after earlier reads too. The epoch
 * survives LRU seqnum updates to a still-active reader. */
static bool
agx_batch_ordered(const struct agx_batch *prev, struct agx_barrier_state state)
{
   return prev->seqnum <= state.seqnum ||
          prev->barrier_epoch < state.global_shader_epoch ||
          (prev->incoherent_writes &&
           prev->barrier_epoch < state.global_memory_epoch);
}

static bool
agx_batch_has_attachments(const struct agx_batch *batch)
{
   const struct pipe_framebuffer_state *fb = &batch->key;
   if (fb->resolve || fb->zsbuf.texture)
      return true;
   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (fb->cbufs[i].texture)
         return true;
   }
   return false;
}

static bool
agx_surface_matches_fb_extent(const struct pipe_framebuffer_state *fb,
                              const struct pipe_resource *tex, unsigned level)
{
   if (!tex)
      return false;
   return u_minify(tex->width0, level) == fb->width &&
          u_minify(tex->height0, level) == fb->height;
}

static bool
agx_batch_has_whole_attachments(const struct agx_batch *batch)
{
   const struct pipe_framebuffer_state *fb = &batch->key;
   if (!fb->width || !fb->height)
      return false;

   bool any = false;
   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      const struct pipe_surface *surf = &fb->cbufs[i];
      if (!surf->texture)
         continue;
      if (!agx_surface_matches_fb_extent(fb, surf->texture, surf->level))
         return false;
      any = true;
   }

   if (fb->resolve) {
      if (!agx_surface_matches_fb_extent(fb, fb->resolve, 0))
         return false;
      any = true;
   }

   if (fb->zsbuf.texture) {
      if (!agx_surface_matches_fb_extent(fb, fb->zsbuf.texture,
                                         fb->zsbuf.level))
         return false;
      any = true;
   }

   return any;
}

static bool
agx_batch_attachment_conflicts_bo(const struct agx_batch *prev,
                                  const struct agx_batch *batch,
                                  struct agx_bo *bo)
{
   if (!bo)
      return false;
   if (agx_batch_written_has_bo(prev, bo))
      return true;
   return agx_batch_written_has_bo(batch, bo) &&
          _mesa_set_search(prev->bo_list.set, bo) != NULL;
}

static bool
agx_batch_attachment_conflicts(const struct agx_batch *prev,
                               const struct agx_batch *batch)
{
   const struct pipe_framebuffer_state *fb = &batch->key;

   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (fb->cbufs[i].texture &&
          agx_batch_attachment_conflicts_bo(
             prev, batch, agx_resource(fb->cbufs[i].texture)->bo))
         return true;
   }

   if (fb->resolve &&
       agx_batch_attachment_conflicts_bo(prev, batch,
                                         agx_resource(fb->resolve)->bo))
      return true;

   if (fb->zsbuf.texture) {
      struct agx_resource *zs = agx_resource(fb->zsbuf.texture);
      if (agx_batch_attachment_conflicts_bo(prev, batch, zs->bo))
         return true;
      if (zs->separate_stencil &&
          agx_batch_attachment_conflicts_bo(prev, batch,
                                            zs->separate_stencil->bo))
         return true;
   }

   return false;
}

/* Without ordered partial renders (or when a render covers only part of an
 * attachment), an OOM partial render triggered during TA can load/store
 * framebuffer attachments before frag_prior completes. Keep TA ordered behind
 * any earlier render or compute that conflicts with this batch's attachments. */
static void
agx_batch_partial_render_blocks_split(
   struct agx_context *ctx, struct agx_batch *batch,
   const struct agx_pending_batch *entries, unsigned k,
   bool vdm_partial_ordered, bool cdm_partial_ordered,
   bool *block_vdm, bool *block_cdm)
{
   *block_vdm = false;
   *block_cdm = false;

   if ((vdm_partial_ordered && cdm_partial_ordered) ||
       !agx_batch_has_attachments(batch))
      return;

   if (ctx->global_buffers.size > 0) {
      *block_vdm = !vdm_partial_ordered;
      *block_cdm = !cdm_partial_ordered;
      return;
   }

   const struct agx_barrier_state state =
      entries ? entries[k].barriers : agx_batch_effective_barriers(ctx, batch);

   unsigned i;
   foreach_submitted(ctx, i) {
      struct agx_batch *prev = &ctx->batches.slots[i];
      const bool check_vdm =
         !vdm_partial_ordered && !*block_vdm &&
         (prev->submitted_has_vdm || prev->submit_quarantined);
      const bool check_cdm =
         !cdm_partial_ordered && !*block_cdm &&
         (prev->submitted_has_cdm || prev->submit_quarantined);
      if (!check_vdm && !check_cdm)
         continue;
      if (prev->submit_quarantined || prev->barrier_untracked ||
          agx_batch_ordered(prev, state) ||
          agx_batch_attachment_conflicts(prev, batch)) {
         *block_vdm |= check_vdm;
         *block_cdm |= check_cdm;
      }
   }

   for (unsigned j = 0; j < k; ++j) {
      const struct agx_pending_batch *prev = &entries[j];
      const bool check_vdm =
         !vdm_partial_ordered && !*block_vdm && prev->has_render;
      const bool check_cdm =
         !cdm_partial_ordered && !*block_cdm && prev->has_compute;
      if (!check_vdm && !check_cdm)
         continue;
      if (prev->untracked || agx_batch_ordered(prev->batch, state) ||
          agx_batch_attachment_conflicts(prev->batch, batch)) {
         *block_vdm |= check_vdm;
         *block_cdm |= check_cdm;
      }
   }
}

/* On M5 (AGX3C), vertex-stage thread-private storage (TPS) must not overlap
 * any earlier render's fragment work, even without a BO conflict. */
static bool
agx_m5_render_uses_vertex_tps(const struct agx_batch *batch)
{
   if (batch->vs_scratch || batch->vs_preamble_scratch > 0)
      return true;

   util_dynarray_foreach(&batch->m5_render_programs,
                         struct drm_asahi_render_program_v2, prog) {
      if (prog->legacy.stage == 0 && prog->legacy.primary_bytes != 0)
         return true;
   }

   return false;
}

/* On M5 kernels without DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS +
 * ordered fragment barriers, dependent renders keep TA(B) ordered after 3D(A)
 * without clobbering exact vdm_barrier prefixes. */
static bool
agx_m5_render_has_render_dep(struct agx_context *ctx, struct agx_batch *batch,
                             const struct agx_pending_batch *entries,
                             unsigned k)
{
   const struct agx_barrier_state state =
      entries ? entries[k].barriers : agx_batch_effective_barriers(ctx, batch);

   if (ctx->global_buffers.size > 0)
      return true;

   unsigned i;
   foreach_submitted(ctx, i) {
      struct agx_batch *prev = &ctx->batches.slots[i];
      if (!prev->submitted_has_vdm && !prev->submit_quarantined)
         continue;
      if (prev->submit_quarantined || agx_batch_ordered(prev, state) ||
          agx_batch_conflicts(prev, batch))
         return true;
   }

   for (unsigned j = 0; j < k; ++j) {
      if (!entries[j].has_render)
         continue;
      struct agx_batch *prev = entries[j].batch;
      if (agx_batch_ordered(prev, state) || agx_batch_conflicts(prev, batch))
         return true;
   }

   return false;
}

/* Zero waits for earlier ioctls. A positive prefix names the last conflicting
 * hardware command within this ioctl, independently for each subqueue. */
static void
agx_batch_compute_barriers(struct agx_context *ctx, struct agx_batch *batch,
                           bool untracked,
                           const struct agx_pending_batch *entries, unsigned k,
                           uint16_t *vdm, uint16_t *cdm)
{
   const struct agx_device *dev = agx_device(ctx->base.screen);
   *vdm = k ? entries[k - 1].vdm_end : 0;
   *cdm = k ? entries[k - 1].cdm_end : 0;
   /* Global addresses bypass descriptor tracking. Heap consumers use
    * pre-raster work, and query copies use CDM. Their outputs are tracked
    * BO writes. Timestamps and fragment-only accesses need no TA wait. */
   if (ctx->global_buffers.size || ctx->any_faults || ctx->submit_quarantined ||
       batch->heap || batch->query_access) {
      agx_batch_require_vtx_barriers(batch);
      return;
   }

   if (untracked ||
       (dev->debug & (AGX_DBG_TRACE | AGX_DBG_SYNC | AGX_DBG_SCRATCH)))
      return;

   const struct agx_barrier_state state =
      entries ? entries[k].barriers : agx_batch_effective_barriers(ctx, batch);
   /* Use exact per-BO barriers whenever the kernel advertises
    * DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS (all GPUs on drm/aurora) or on
    * native AGX3 / M5 render-resource queues. Legacy drm/asahi AGX2 queues
    * without the feature keep conservative cross-ioctl ordering. */
   const bool exact =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev) ||
      (dev->params.features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   bool need_vdm = !exact, need_cdm = !exact;
   unsigned i;
   foreach_submitted(ctx, i) {
      struct agx_batch *prev = &ctx->batches.slots[i];
      if (prev->submit_quarantined) {
         agx_batch_require_vtx_barriers(batch);
         return;
      }
      if (prev->barrier_untracked || agx_batch_ordered(prev, state) ||
          (exact && agx_batch_conflicts(prev, batch))) {
         need_vdm |= prev->submitted_has_vdm;
         need_cdm |= prev->submitted_has_cdm;
      }
   }

   uint16_t last_vdm = need_vdm ? 0 : DRM_ASAHI_BARRIER_NONE;
   uint16_t last_cdm = need_cdm ? 0 : DRM_ASAHI_BARRIER_NONE;
   for (unsigned j = 0; j < k; ++j) {
      const struct agx_pending_batch *prev = &entries[j];
      if (prev->untracked) {
         last_vdm = prev->vdm_end;
         last_cdm = prev->cdm_end;
         continue;
      }

      if (agx_batch_ordered(prev->batch, state) ||
          agx_batch_conflicts(prev->batch, batch)) {
         if (prev->has_render)
            last_vdm = prev->vdm_end;
         if (prev->has_compute)
            last_cdm = prev->cdm_end;
      }
   }

   if (exact) {
      *vdm = last_vdm;
      *cdm = last_cdm;
   }
}

/* A mixed batch consumes its own compute prepass in TA. For standalone
 * renders, keep the complete dependencies in the header and narrow only
 * the prefixes that the vertex half consumes. */
static void
agx_append_render_command(struct agx_device *dev, struct agx_batch *batch,
                          struct util_dynarray *cmdbuf,
                          const struct drm_asahi_cmd_render *render,
                          struct drm_asahi_cmd_header header, bool allow_split,
                          const struct agx_pending_batch *prior, unsigned count)
{
   const uint64_t features = dev->params.features;
   const bool m5_tps =
      agx_chip_g17_m5(dev->chip) && agx_m5_render_uses_vertex_tps(batch);
   /* TPS can require the entire render prefix even with no BO conflict. */
   if (m5_tps)
      header.vdm_barrier = count ? prior[count - 1].vdm_end : 0;

   /* On M5 with ORDERED_PARTIAL_RENDERS + ordered fragment barriers (class-1
    * render-after-render barrier), dependent non-TPS renders safely overlap
    * TA(B) with 3D(A). On older M5 kernels without ORDERED_PARTIAL_RENDERS,
    * suppress split_vdm on dependent renders while preserving exact
    * header.vdm_barrier. */
   const bool m5_ordered_split =
      (features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS) &&
      agx_ordered_fragment_barriers(dev);
   const bool m5_blocks_split =
      m5_tps ||
      (agx_chip_g17_m5(dev->chip) && !m5_ordered_split &&
       agx_m5_render_has_render_dep(batch->ctx, batch, prior, count));

   const bool no_overflow =
      !batch->prims_unknown && batch->known_prims <= AGX_NO_OVERFLOW_PRIMITIVES;
   const bool att_whole = agx_batch_has_whole_attachments(batch);
   const bool vdm_partial_ordered =
      att_whole &&
      (no_overflow || (features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS));
   const bool cdm_partial_ordered =
      att_whole &&
      (no_overflow || ((features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS) &&
                       dev->ordered_partial_renders_compute));

   bool partial_blocks_vdm = false, partial_blocks_cdm = false;
   if (allow_split) {
      agx_batch_partial_render_blocks_split(
         batch->ctx, batch, prior, count, vdm_partial_ordered,
         cdm_partial_ordered, &partial_blocks_vdm, &partial_blocks_cdm);
   }

   const bool split_vdm = allow_split && !batch->vtx_needs_render_barrier &&
                          !m5_blocks_split && !partial_blocks_vdm &&
                          header.vdm_barrier != DRM_ASAHI_BARRIER_NONE;
   const bool split_cdm = allow_split && !batch->vtx_needs_compute_barrier &&
                          !partial_blocks_cdm &&
                          header.cdm_barrier != DRM_ASAHI_BARRIER_NONE;
   const uint16_t ta_vdm =
      split_vdm ? DRM_ASAHI_BARRIER_NONE : header.vdm_barrier;
   const uint16_t ta_cdm =
      split_cdm ? DRM_ASAHI_BARRIER_NONE : header.cdm_barrier;

   /* Emit split TA/FRAG stage prefixes whenever the kernel advertises the
    * feature (all GPUs on drm/aurora, excluding G18 scratch renders handled
    * separately by DRM_ASAHI_RENDER_G18_RESOURCES). V2 places the prefixes
    * after the ray-query state, V1 immediately after the priors. */
   if (split_vdm || split_cdm) {
      if (features & DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) {
         struct drm_asahi_cmd_render_staged staged = {
            .render.legacy.legacy = *render,
            .stage_prefixes =
               {
                  .ta_vdm_barrier = ta_vdm,
                  .ta_cdm_barrier = ta_cdm,
               },
         };
         staged.render.legacy.legacy.flags |= DRM_ASAHI_RENDER_STAGE_PREFIXES;
         header.size = sizeof(staged);
         util_dynarray_append(cmdbuf, header);
         util_dynarray_append(cmdbuf, staged);
         return;
      }

      if (features & DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES) {
         struct drm_asahi_cmd_render_with_stage_prefixes staged = {
            .legacy.legacy = *render,
            .ta_vdm_barrier = ta_vdm,
            .ta_cdm_barrier = ta_cdm,
         };
         staged.legacy.legacy.flags |= DRM_ASAHI_RENDER_STAGE_PREFIXES;
         header.size = sizeof(staged);
         util_dynarray_append(cmdbuf, header);
         util_dynarray_append(cmdbuf, staged);
         return;
      }

      if (split_cdm && agx_chip_native_agx3(dev->chip) &&
          (features & DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS)) {
         struct drm_asahi_cmd_render_with_stage_prior staged = {
            .legacy.legacy = *render,
            .ta_cdm_barrier = ta_cdm,
         };
         staged.legacy.legacy.flags |= DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS;
         header.size = sizeof(staged);
         util_dynarray_append(cmdbuf, header);
         util_dynarray_append(cmdbuf, staged);
         return;
      }
   }

   struct drm_asahi_cmd_render cmd = *render;
   if (split_vdm && agx_ordered_fragment_barriers(dev))
      cmd.flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;

   header.size =
      agx_chip_is_agx3d(dev->chip) ? sizeof(cmd) : agx_render_command_size(dev);
   util_dynarray_append(cmdbuf, header);
   util_dynarray_append_array(cmdbuf, uint8_t, &cmd, header.size);
}

static bool
agx_get_in_sync(struct agx_context *ctx, uint32_t *syncobj)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   *syncobj = 0;

   if (ctx->in_sync_fd >= 0) {
      /* A submission's input fence does not order the start of later work
       * that skips queue barriers. Keep pending acquires as inputs to later
       * submissions too, so they cannot take either compute overlap path.
       * Keeping the sync file also lets fence_server_sync merge a new wait
       * with acquires that have already been submitted but are still pending.
       */
      if (!sync_wait(ctx->in_sync_fd, 0)) {
         close(ctx->in_sync_fd);
         ctx->in_sync_fd = -1;
         return true;
      }

      int ret =
         drmSyncobjImportSyncFile(dev->fd, ctx->in_sync_obj, ctx->in_sync_fd);

      if (!ret) {
         *syncobj = ctx->in_sync_obj;
         return true;
      }

      /* A native-fence import can fail under transient kernel allocation
       * pressure. Waiting on the original sync file preserves the acquire
       * ordering without losing the submission or poisoning the context. */
      ret = agx_fallback_wait(ctx->in_sync_fd, "acquire import failed");
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;

      if (ret) {
         agx_msg("native acquire fence import and fallback wait failed\n");
         return false;
      }
   }

   return true;
}

static void
agx_add_sync(struct drm_asahi_sync *syncs, unsigned *count, uint32_t handle)
{
   if (!handle)
      return;

   syncs[(*count)++] = (struct drm_asahi_sync){
      .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
      .handle = handle,
   };
}

static void
agx_add_sync_unique(struct drm_asahi_sync *syncs, unsigned *count,
                    uint32_t handle)
{
   if (!handle)
      return;

   for (unsigned i = 0; i < *count; ++i) {
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ &&
          syncs[i].handle == handle)
         return;
   }

   agx_add_sync(syncs, count, handle);
}

#define MAX_ATTACHMENTS 16

struct attachments {
   struct drm_asahi_attachment list[MAX_ATTACHMENTS];
   size_t count;
};

struct agx_shared_bo_sync {
   struct agx_bo *bo;
   uint32_t in_syncobj;
   bool written;
};

static bool
agx_batch_bo_is_written(const struct agx_batch *batch, const struct agx_bo *bo)
{
   /* OpenCL global buffers and bindless heaps bypass per-BO write tracking. */
   if (batch->ctx->global_buffers.size || batch->heap)
      return true;

   return agx_batch_written_has_bo(batch, bo);
}

static bool
agx_pending_bo_is_written(const struct agx_pending_batch *entries,
                          unsigned count, const struct agx_bo *bo)
{
   for (unsigned k = 0; k < count; ++k) {
      if (agx_batch_bo_is_written(entries[k].batch, bo))
         return true;
   }
   return false;
}

static bool
agx_wait_shared_bo(struct agx_bo *bo, bool written)
{
   const uint64_t rw = written ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ;
   struct dma_buf_sync sync = {
      .flags = DMA_BUF_SYNC_START | rw,
   };

   if (bo->prime_fd < 0 || drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync))
      return false;

   sync.flags = DMA_BUF_SYNC_END | rw;
   return drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync) == 0;
}

static int
agx_export_shared_sync_file(struct agx_bo *bo, bool written)
{
   struct dma_buf_export_sync_file ioctl_data = {
      .flags = written ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ,
      .fd = -1,
   };

   if (bo->prime_fd < 0) {
      errno = EINVAL;
      return -1;
   }

   int ret = drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &ioctl_data);
   if (ret || ioctl_data.fd < 0)
      return -1;

   return ioctl_data.fd;
}

static int
agx_import_shared_sync_file(struct agx_bo *bo, int fd, bool written)
{
   struct dma_buf_import_sync_file ioctl_data = {
      .flags = written ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ,
      .fd = fd,
   };

   if (fd < 0 || bo->prime_fd < 0) {
      errno = EINVAL;
      return -1;
   }

   return drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &ioctl_data);
}

/* Return true only when @fd is a sync_file whose fences have all signaled
 * cleanly without error. Non-sync_file fds (ENOTTY), unsignaled fences
 * (status == 0), and errored fences (status < 0) return false so callers keep
 * the fence as an explicit input dependency. */
static bool
agx_sync_file_signaled_clean(int fd)
{
   struct sync_file_info info = {0};
   return drmIoctl(fd, SYNC_IOC_FILE_INFO, &info) == 0 && info.status > 0;
}

/* Export one shared BO's dma-buf input fence and coalesce it into *merged_fd
 * so a multi-window compositor frame submits a single pooled input syncobj
 * instead of creating and destroying one kernel syncobj per shared BO. Falls
 * back to a per-BO pooled syncobj if sync_merge() is unsupported on the fd. */
static bool
agx_collect_shared_bo_in_sync(struct agx_screen *screen, struct agx_device *dev,
                              struct agx_bo *bo, bool written, int *merged_fd,
                              uint32_t *fallback_syncobj)
{
   *fallback_syncobj = 0;
   int in_sync_fd = agx_export_shared_sync_file(bo, written);
   if (in_sync_fd < 0)
      return agx_wait_shared_bo(bo, written);

   /* An already-signaled clean fence imposes no ordering and carries no error
    * status; dropping it avoids redundant sync_merge / syncobj import work and
    * preserves exact barriers and stage prefixes on coalesced submissions. */
   if (agx_sync_file_signaled_clean(in_sync_fd)) {
      close(in_sync_fd);
      return true;
   }

   if (*merged_fd < 0) {
      *merged_fd = in_sync_fd;
      return true;
   }

   int combined = sync_merge("aurora-shared", *merged_fd, in_sync_fd);
   if (combined >= 0) {
      close(*merged_fd);
      close(in_sync_fd);
      *merged_fd = combined;
      return true;
   }

   uint32_t handle = 0;
   int ret = agx_acquire_submit_syncobj(screen, &handle);
   if (!ret) {
      ret = drmSyncobjImportSyncFile(dev->fd, handle, in_sync_fd);
      if (ret) {
         agx_recycle_submit_syncobj(screen, handle);
         handle = 0;
      }
   }
   if (ret && agx_fallback_wait(in_sync_fd, "shared BO import failed")) {
      close(in_sync_fd);
      return false;
   }
   close(in_sync_fd);
   *fallback_syncobj = handle;
   return true;
}

static bool
agx_import_merged_shared_in_sync(struct agx_screen *screen,
                                 struct agx_device *dev, int *merged_fd,
                                 struct drm_asahi_sync *syncs,
                                 unsigned *in_sync_count,
                                 struct agx_shared_bo_sync *shared_bos,
                                 unsigned shared_bo_count)
{
   if (*merged_fd < 0)
      return true;

   uint32_t handle = 0;
   int ret = agx_acquire_submit_syncobj(screen, &handle);
   if (!ret) {
      ret = drmSyncobjImportSyncFile(dev->fd, handle, *merged_fd);
      if (ret) {
         agx_recycle_submit_syncobj(screen, handle);
         handle = 0;
      }
   }

   if (ret && agx_fallback_wait(*merged_fd, "shared BO import failed")) {
      close(*merged_fd);
      *merged_fd = -1;
      return false;
   }

   close(*merged_fd);
   *merged_fd = -1;

   if (handle) {
      agx_add_sync(syncs, in_sync_count, handle);
      /* Attach the single pooled handle to the first free shared_bos slot so
       * both normal completion and error retirement recycle it cleanly. */
      bool attached = false;
      for (unsigned i = 0; i < shared_bo_count; ++i) {
         if (!shared_bos[i].in_syncobj) {
            shared_bos[i].in_syncobj = handle;
            attached = true;
            break;
         }
      }
      assert(attached);
   }
   return true;
}

/* A fresh private output distinguishes publication by this ioctl from a fence
 * left in the reusable batch syncobj by an earlier generation. The supported
 * kernel publishes an aggregate before enqueue, or a completed error fence if
 * no work was accepted. Earlier failures can leave the output without a fence.
 */
/* With DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED, ENOMEM (memory) and ENOSPC
 * (GPU capacity) from SUBMIT mean the kernel queued none of it and changed no
 * output, so the same submission may be sent again. Virtio's host answers for
 * its own kernel. */
static bool
agx_submit_refused_untouched(const struct agx_device *dev, int error)
{
   return (error == ENOMEM || error == ENOSPC) && !dev->is_virtio &&
          (dev->params.features & DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED);
}

/* Wait until `abs_timeout` for this context's own in-flight batches when the
 * kernel refuses a submission. After an untouched ENOMEM or ENOSPC the wait is
 * bounded and precedes a retry: waiting on already-submitted batches releases
 * their firmware scratch and kernel capacity, and retiring them moves their
 * encoders, pools, and unreferenced resources into the BO cache so
 * agx_bo_cache_evict_all() can hand that memory back before the retry. Never
 * touches active or queued batches (including the unsent submission being
 * retried) and never recurses into submit. Returns whether all of that work
 * has completed. */
#define AGX_SUBMIT_REFUSAL_DRAIN_TIMEOUT_NS (2ull * 1000 * 1000 * 1000)

static bool
agx_drain_submitted(struct agx_context *ctx, uint32_t accepted_syncobj,
                    int64_t abs_timeout)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   /* First reap any batches that have already completed without blocking. */
   agx_reap_completed_batches(ctx);

   unsigned idx;
   unsigned batch_count = 0;
   struct agx_batch *batches[AGX_MAX_BATCHES];
   uint32_t syncobjs[AGX_MAX_BATCHES + 1];

   foreach_submitted(ctx, idx) {
      struct agx_batch *slot = &ctx->batches.slots[idx];
      if (slot->submit_quarantined)
         continue;

      if (slot->submit_seq) {
         bool seen = false;
         for (unsigned j = 0; j < batch_count; ++j) {
            if (batches[j]->submit_seq == slot->submit_seq) {
               seen = true;
               break;
            }
         }
         if (seen)
            continue;
      }

      batches[batch_count] = slot;
      syncobjs[batch_count++] = slot->syncobj;
   }

   unsigned wait_count = batch_count;
   if (accepted_syncobj)
      syncobjs[wait_count++] = accepted_syncobj;

   bool complete = true;
   if (wait_count) {
      const int wait_ret = agx_syncobj_wait_retry(
         dev->fd, syncobjs, wait_count, abs_timeout,
         DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

      complete = wait_ret == 0;
      if (complete) {
         for (unsigned j = 0; j < batch_count; ++j) {
            if (agx_batch_is_submitted(batches[j]))
               agx_retire_batch_group(ctx, batches[j], true);
         }
      } else {
         /* Even if the bounded wait timed out on one slow batch, reap
          * whichever batches did complete so their BOs can be evicted. */
         agx_reap_completed_batches(ctx);
      }
   }

   /* Release any cached geometry heap no longer pinned by a live batch. */
   agx_context_trim_heap_if_idle(ctx, 0, 0);
   return complete;
}

/* E2BIG from SUBMIT: a command needs more than the hardware's fixed limits,
 * such as a framebuffer whose tiles outgrow the tilemap. The kernel runs the
 * commands before it in the same submission and nothing after, and the VM and
 * queue stay healthy. Sending the same submission again cannot work, so its
 * batches are dropped.
 *
 * A dropped batch may have replaced an earlier one as the writer of a resource
 * (agx_batch_writes()), and a CPU access after the drop would not wait for that
 * one. Let the earlier work complete first, or else give up on the context. */
static bool
agx_submit_refused_too_big(struct agx_context *ctx, int error,
                           uint32_t accepted_syncobj)
{
   return error == E2BIG &&
          agx_drain_submitted(ctx, accepted_syncobj, INT64_MAX);
}

/* Submit; on an untouched refusal, drain this context's own in-flight work,
 * give the BO cache back to the kernel, and send the same submission once more
 * before the caller sees the failure. */
static int
agx_submit_ioctl(struct agx_context *ctx, struct drm_asahi_submit *submit,
                 struct agx_submit_virt *virt, uint32_t accepted_syncobj)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   errno = 0;
   int ret = dev->ops.submit(dev, submit, virt);
   if (unlikely(ret) &&
       agx_submit_refused_untouched(dev, agx_drm_error(ret))) {
      agx_drain_submitted(
         ctx, accepted_syncobj,
         os_time_get_absolute_timeout(AGX_SUBMIT_REFUSAL_DRAIN_TIMEOUT_NS));
      if (unlikely(p_atomic_read(&ctx->any_faults))) {
         errno = EIO;
         return -EIO;
      }
      agx_bo_cache_evict_all(dev);
      errno = 0;
      ret = dev->ops.submit(dev, submit, virt);
   }
   return ret;
}

/* The first submission creates the context's kernel queue
 * (agx_create_context). If the device has none left, the batch is lost
 * like any refused submission and the context reports a reset. Returns 0 or
 * the errno of the failed creation.
 */
static int
agx_context_queue(struct agx_context *ctx)
{
   if (ctx->queue_id != UINT32_MAX || ctx->any_faults)
      return 0;

   struct agx_device *dev = agx_device(ctx->base.screen);
   int error = 0;
   ctx->queue_id = agx_create_async_command_queue(
      dev, ctx->virt_ring_idx - 1, &ctx->async_submit);
   if (ctx->queue_id == UINT32_MAX) {
      error = errno ? errno : EIO;
      mesa_loge("aurora: no kernel queue for this context: %s",
                strerror(error));
   }
   /* The context's own queue is also sibling 0 (agx_batch_sibling_queue). */
   ctx->sib.id[0] = ctx->queue_id;
   return error;
}

static bool
agx_wait_failed_submit(struct agx_device *dev, uint32_t syncobj, bool accepted)
{
   if (!syncobj)
      return true;

   if (!accepted) {
      /* With a valid private handle, count=1, flags=0 and timeout=0,
       * SYNCOBJ_WAIT returns EINVAL only for a missing fence. In particular,
       * do not use sync-file export: it can also return EINVAL on allocation
       * failure even when a fence exists.
       */
      int ret = agx_syncobj_wait_retry(dev->fd, &syncobj, 1, 0, 0, NULL);
      const int err = agx_drm_error(ret);
      if (ret == 0 || err == EINVAL)
         return true;
      if (err != ETIME)
         return false;
   }

   int ret = agx_syncobj_wait_retry(dev->fd, &syncobj, 1, INT64_MAX,
                                    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

   return ret == 0;
}

/* Publish a submitted batch's state for agx_get_query_result_flushed(), which
 * u_threaded_context calls from the frontend thread. A quarantined batch's
 * completion is unknown, so it publishes no fence and no timestamps. */
static void
agx_publish_batch_query_state(struct agx_context *ctx, struct agx_batch *batch,
                              bool quarantined)
{
   unsigned idx = agx_batch_idx(batch);

   simple_mtx_lock(&ctx->query_lock);
   ctx->batches.query_state[idx].generation = ctx->batches.generation[idx];
   ctx->batches.query_state[idx].fallback_end_ts = 0;
   if (!quarantined)
      ctx->batches.query_state[idx].syncobj = batch->syncobj;
   ctx->batches.query_state[idx].submitted = true;
   ctx->batches.query_state[idx].quarantined = quarantined;
   ctx->batches.query_state[idx].has_cdm =
      !quarantined && batch->cdm.bo && !batch->compute_dropped;
   ctx->batches.query_state[idx].has_vdm =
      !quarantined && batch->vdm.bo && !batch->render_dropped;
   ctx->batches.query_state[idx].has_cdm_end_ts =
      ctx->batches.query_state[idx].has_cdm && batch->has_cdm_end_ts;
   ctx->batches.query_state[idx].has_vdm_end_ts =
      ctx->batches.query_state[idx].has_vdm && batch->has_vdm_end_ts;
   ctx->batches.query_state[idx].has_fallback_end_ts = false;
   simple_mtx_unlock(&ctx->query_lock);
}

/* A refused submission still gets an error fence on every output, including
 * the context's cumulative sibling anchor. Replacing the anchor prevents a
 * later submission from chaining that error into its own outputs, but earlier
 * sibling work on the old anchor must finish first so no ordering is lost. */
static bool
agx_reset_sibling_anchor(struct agx_device *dev, struct agx_context *ctx)
{
   uint64_t wait_point = ctx->sib.anchor_point;
   if (wait_point > 1 && ctx->sib.anchor) {
      int ret;
      do {
         errno = 0;
         ret = drmSyncobjTimelineWait(dev->fd, &ctx->sib.anchor, &wait_point, 1,
                                      INT64_MAX,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      } while (ret < 0 && agx_drm_error(ret) == EINTR);
      if (ret)
         return false;
   }

   uint32_t fresh = 0;
   uint64_t first_point = 1;
   if (drmSyncobjCreate(dev->fd, 0, &fresh) ||
       drmSyncobjTimelineSignal(dev->fd, &fresh, &first_point, 1)) {
      if (fresh)
         drmSyncobjDestroy(dev->fd, fresh);
      return false;
   }

   if (ctx->sib.anchor)
      drmSyncobjDestroy(dev->fd, ctx->sib.anchor);
   ctx->sib.anchor = fresh;
   ctx->sib.anchor_point = first_point;
   ctx->sib.anchor_signalled = first_point;
   ctx->sib.pending_point = 0;
   ctx->sib.anchored = false;
   return true;
}

static void
agx_retire_failed_submit(struct agx_context *ctx, struct agx_batch *batch,
                         struct drm_asahi_sync *syncs,
                         struct agx_shared_bo_sync *shared_bos,
                         unsigned shared_bo_count, void *extres,
                         struct util_dynarray *cmdbuf, int error,
                         uint32_t accepted_syncobj, uint32_t error_syncobj,
                         uint64_t anchor_point)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   for (unsigned i = 0; i < shared_bo_count; ++i) {
      if (shared_bos[i].in_syncobj)
         agx_recycle_submit_syncobj(screen, shared_bos[i].in_syncobj);
   }

   free(syncs);
   free(shared_bos);
   free(extres);
   util_dynarray_fini(cmdbuf);

   /* The kernel refuses a submission outside its admitted profile with
    * ENOTSUPP (524, a value libc does not name). Nothing was queued and no
    * fence will signal, so there is no completion to await and no fault to
    * record: drop the batch and keep the context usable.
    */
   const bool refused = (error == 524);

   /* The G17 runtime validates a whole submission before queueing any of it
    * and refuses one with EINVAL (a lost VM fails with EIO). Earlier split
    * submissions of the batch still run, so their wait below stays. */
   const bool g17 = agx_m5_render_resources(dev);
   const bool g17_refused = g17 && error == EINVAL;

   /* Refused twice without the kernel touching anything (agx_submit_ioctl()):
    * the batch ran nothing and the VM is still healthy, so leave
    * ctx->any_faults clear for non-robust callers while reporting
    * PIPE_UNKNOWN_CONTEXT_RESET so robust contexts know deferred work was
    * lost. */
   const bool untouched = agx_submit_refused_untouched(dev, error);

   /* Lost work on a healthy VM, reported the same way */
   const bool too_big =
      agx_submit_refused_too_big(ctx, error, accepted_syncobj);

   /* An ioctl error does not cancel accepted commands. Wait for both the
    * failed ioctl's aggregate (if published) and any earlier split/chunked
    * compute submission (even when the subsequent ioctl was refused).
    * Keep both handles alive until completion is established.
    */
   bool complete = refused || agx_wait_failed_submit(dev, error_syncobj, false);
   complete &= agx_wait_failed_submit(dev, accepted_syncobj, true);
   if (complete && anchor_point &&
       (refused || g17_refused || untouched || too_big))
      complete = agx_reset_sibling_anchor(dev, ctx);

   /* Never put resources in the BO cache on an inconclusive wait. Keep the
    * entire batch, its fences, context and screen until process exit. This
    * deliberately trades memory on a lost context for avoiding GPU use after
    * reuse, including on context/screen destruction. No command is replayed.
    */
   if (ctx->batch == batch)
      ctx->batch = NULL;
   agx_batch_mark_submitted(batch);
   if (complete) {
      if (accepted_syncobj)
         drmSyncobjDestroy(dev->fd, accepted_syncobj);
      if (error_syncobj)
         drmSyncobjDestroy(dev->fd, error_syncobj);
      /* A G17 or E2BIG refusal signals an error fence into every output, and
       * ctx->syncobj may name this one. A later wait on it would fail as a
       * cancelled dependency, so replace it with a clean signalled fence:
       * the slot's earlier work has completed and this batch ran nothing. */
      if ((g17 && (refused || g17_refused)) || untouched || too_big)
         drmSyncobjSignal(dev->fd, &batch->syncobj, 1);
      agx_batch_cleanup(ctx, batch, false);
   } else {
      batch->submit_quarantined = true;
      batch->failed_syncobjs[0] = accepted_syncobj;
      batch->failed_syncobjs[1] = error_syncobj;
      ctx->submit_quarantined = true;
      p_atomic_set(&agx_screen(ctx->base.screen)->submit_quarantined, true);
      agx_publish_batch_query_state(ctx, batch, true);

      agx_msg("submit completion unknown; quarantining context resources\n");
   }

   /* An untouched memory/capacity refusal drops this batch without poisoning
    * the VM, but deferred work was lost: report PIPE_UNKNOWN_CONTEXT_RESET
    * without setting ctx->any_faults. */
   if (untouched && complete) {
      mesa_loge("aurora: the kernel refused batch %u twice (%s); its work is "
                "dropped, reporting unknown context reset",
                agx_batch_idx(batch), strerror(error));
      agx_context_mark_reset(ctx, PIPE_UNKNOWN_CONTEXT_RESET);
   } else if (too_big && complete) {
      mesa_loge("aurora: batch %u exceeds the GPU's limits (%s); its work is "
                "dropped, reporting unknown context reset",
                agx_batch_idx(batch), strerror(error));
      agx_context_mark_reset(ctx, PIPE_UNKNOWN_CONTEXT_RESET);
   } else if (!((refused || g17_refused) && complete)) {
      agx_batch_mark_context_fault(ctx);
   }

   errno = error;
}

/* Drop a batch whose allocation failed (agx_batch_alloc_failed) instead of
 * submitting it. Its draws are lost, so report PIPE_UNKNOWN_CONTEXT_RESET
 * while keeping ctx->any_faults false so non-robust contexts stay usable and
 * the next batch allocates afresh. If BO creation failed because the kernel
 * failed our VM, retire it as a permanent fault instead.
 */
void
agx_batch_drop_alloc_failed(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   if (agx_device_vm_failed(dev)) {
      struct util_dynarray cmdbuf = UTIL_DYNARRAY_INIT;
      agx_retire_failed_submit(ctx, batch, NULL, NULL, 0, NULL, &cmdbuf, EIO, 0,
                               0, 0);
      return;
   }

   batch_debug(batch, "DROP");
   mesa_loge("aurora: out of GPU memory: dropping batch %u, nothing was "
             "submitted",
             agx_batch_idx(batch));
   if (ctx->batch == batch)
      ctx->batch = NULL;
   agx_batch_mark_submitted(batch);
   agx_batch_cleanup(ctx, batch, false);
   agx_context_mark_reset(ctx, PIPE_UNKNOWN_CONTEXT_RESET);
}

/* Drop a batch on a context that has faulted, without encoding it. This is
 * the retirement agx_batch_submit uses for the same case: the batch may write
 * BOs, so it needs the full cleanup that releases its writer entries, which
 * agx_batch_reset (for empty batches) does not do.
 */
void
agx_batch_retire_faulted(struct agx_context *ctx, struct agx_batch *batch)
{
   struct util_dynarray cmdbuf = UTIL_DYNARRAY_INIT;

   assert(ctx->any_faults);
   agx_retire_failed_submit(ctx, batch, NULL, NULL, 0, NULL, &cmdbuf, EIO, 0,
                            0, 0);
}

static bool
asahi_add_attachment(struct attachments *att, struct agx_resource *rsrc)
{
   if (!rsrc || !rsrc->bo || att->count >= MAX_ATTACHMENTS)
      return false;

   const uint64_t base_off = rsrc->layout.level_offsets_B[0];
   const uint64_t size =
      rsrc->layout.size_B > base_off ? rsrc->layout.size_B - base_off : 0;
   const uint64_t pointer = agx_map_gpu(rsrc);

   att->list[att->count++] = (struct drm_asahi_attachment){
      .size = size,
      .pointer = pointer,
   };
   return size > 0 && pointer <= UINT64_MAX - size;
}

static bool
agx_append_render_attachments(const struct agx_device *dev,
                              struct agx_batch *batch,
                              struct util_dynarray *cmdbuf,
                              bool *prev_had_attachments)
{
   struct attachments att = {.count = 0};
   struct pipe_framebuffer_state *fb = &batch->key;
   bool complete = true;

   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (fb->cbufs[i].texture)
         complete &=
            asahi_add_attachment(&att, agx_resource(fb->cbufs[i].texture));
   }

   if (fb->resolve)
      complete &= asahi_add_attachment(&att, agx_resource(fb->resolve));

   if (fb->zsbuf.texture) {
      struct agx_resource *rsrc = agx_resource(fb->zsbuf.texture);
      complete &= asahi_add_attachment(&att, rsrc);

      if (rsrc->separate_stencil)
         complete &= asahi_add_attachment(&att, rsrc->separate_stencil);
   }

   /* SET_FRAGMENT_ATTACHMENTS persists across render commands within a
    * multi-command submission; an attachmentless render following one with
    * attachments must emit an empty command to clear it. */
   if (att.count || *prev_had_attachments) {
      struct drm_asahi_cmd_header header = {
         .cmd_type = DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
         .size = sizeof(att.list[0]) * att.count,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };

      util_dynarray_append(cmdbuf, header);
      if (att.count) {
         util_dynarray_append_array(cmdbuf, struct drm_asahi_attachment,
                                    att.list, att.count);
      }
      *prev_had_attachments = att.count > 0;
   }

   return complete && att.count > 0 && att.count <= dev->params.max_attachments;
}

/* Set render-tracking flags used by drm/aurora for disjoint-render prefix
 * narrowing and HAL300 attachment/write-class hints, failing closed whenever
 * shader memory writes or incomplete/partial attachments are present. */
static void
agx_apply_render_tracking_flags(const struct agx_device *dev,
                                const struct agx_context *ctx,
                                const struct agx_batch *batch,
                                struct drm_asahi_cmd_render *render,
                                bool att_complete)
{
   const uint64_t features = dev->params.features;

   if ((features & DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES) &&
       (batch->m5_shader_writes || batch->incoherent_writes ||
        batch->barrier_untracked || ctx->global_buffers.size > 0))
      render->flags |= DRM_ASAHI_RENDER_SHADER_WRITES;

   if ((features & DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS) &&
       att_complete && agx_batch_has_whole_attachments(batch))
      render->flags |= DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS;
}

static void
agx_cmdtrace_dump_cmdbuf(struct agx_device *dev, struct agx_batch *batch,
                         struct util_dynarray *cmdbuf, const char *role,
                         uint64_t seqid, int submit_errno)
{
   fprintf(stderr,
           "aurora: cmdtrace role=%s queue=%u batch=%u seqid=%" PRIu64
           " syncobj=%u draws=%u errno=%d cmdbuf-bytes=%u\n",
           role, batch->ctx->queue_id, agx_batch_idx(batch), seqid,
           batch->syncobj, batch->draws, submit_errno, cmdbuf->size);

   if (!cmdbuf->size)
      return;

   /* G17P VDM encodes compact aliases rather than the allocator-owned BO
    * addresses tracked by agxdecode. Add decoder-only views for the lifetime
    * of this dump so it can follow the encoder and every aliased PPP payload
    * without changing any GPU mapping. */
   const unsigned payload_alias_count = util_dynarray_num_elements(
      &batch->g17p_vdm_aliases, struct agx_g17p_vdm_alias);
   const unsigned alias_count =
      (batch->vdm.g17p_vdm_alias != 0) + payload_alias_count;
   struct agx_bo *alias_bos = calloc(alias_count, sizeof(*alias_bos));
   struct agx_va *alias_vas = calloc(alias_count, sizeof(*alias_vas));
   unsigned alias_index = 0;

   if (alias_bos && alias_vas && batch->vdm.g17p_vdm_alias) {
      alias_bos[alias_index] = *batch->vdm.bo;
      alias_vas[alias_index] = (struct agx_va){
         .addr = batch->vdm.g17p_vdm_alias,
         .size_B = batch->vdm.bo->size,
      };
      alias_bos[alias_index].handle = UINT32_MAX - alias_index;
      alias_bos[alias_index].va = &alias_vas[alias_index];
      agxdecode_track_alloc(dev->agxdecode, &alias_bos[alias_index++]);
   }

   if (alias_bos && alias_vas) {
      util_dynarray_foreach(&batch->g17p_vdm_aliases,
                            struct agx_g17p_vdm_alias, entry) {
         alias_bos[alias_index] = *entry->bo;
         alias_vas[alias_index] = (struct agx_va){
            .addr = entry->address,
            .size_B = entry->bo->size,
         };
         alias_bos[alias_index].handle = UINT32_MAX - alias_index;
         alias_bos[alias_index].va = &alias_vas[alias_index];
         agxdecode_track_alloc(dev->agxdecode, &alias_bos[alias_index++]);
      }
   }

   agxdecode_drm_cmdbuf(dev->agxdecode, &dev->params, cmdbuf, true);
   agxdecode_next_frame();

   while (alias_index)
      agxdecode_track_free(dev->agxdecode, &alias_bos[--alias_index]);
   free(alias_vas);
   free(alias_bos);
}

static bool
agx_trace_bo_contains(struct agx_bo *bo, uint64_t address, size_t size)
{
   return bo && bo->va && address >= bo->va->addr &&
          address - bo->va->addr <= bo->size &&
          size <= bo->size - (address - bo->va->addr);
}

/* The batch/pools retain these BO references through the split submit loop. */
static struct agx_bo *
agx_trace_data_bo(struct agx_batch *batch, uint64_t address, size_t size)
{
   AGX_BATCH_FOREACH_BO(batch, entry) {
      struct agx_bo *bo = *entry;
      if (agx_trace_bo_contains(bo, address, size))
         return bo;
   }
   struct agx_pool *pools[] = {&batch->pool, &batch->pipeline_pool};
   for (unsigned i = 0; i < ARRAY_SIZE(pools); ++i) {
      util_dynarray_foreach(&pools[i]->bos, struct agx_bo *, bo) {
         if (agx_trace_bo_contains(*bo, address, size))
            return *bo;
      }
   }
   return NULL;
}

/* G18's synchronous split-submit path has retired the input dependencies and
 * every earlier dispatch before calling this. Indirect dimensions may have
 * been produced by those jobs, so resolving them at command encoding is too
 * early. An empty dispatch must not enter the hardware completion protocol. */
static int
agx_g18_indirect_empty(struct agx_batch *batch,
                       const struct agx_cdm_dispatch *dispatch, bool *empty)
{
   *empty = false;
   if (dispatch->trace_mode == AGX_CDM_MODE_DIRECT)
      return 0;

   const bool local = dispatch->trace_mode == AGX_CDM_MODE_INDIRECT_LOCAL;
   if (!local && dispatch->trace_mode != AGX_CDM_MODE_INDIRECT_GLOBAL)
      return EINVAL;

   const size_t size = (local ? 6 : 3) * sizeof(uint32_t);
   const uint64_t address = dispatch->trace_indirect;
   struct agx_bo *bo = agx_trace_data_bo(batch, address, size);
   if (!address || (address & 3) || !bo)
      return EINVAL;

   const uint8_t *map = agx_bo_map(bo);
   if (!map)
      return ENOMEM;

   const bool shared = agx_bo_is_shared(bo);
   struct dma_buf_sync sync = {.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ};
   if (shared && (bo->prime_fd < 0 ||
                  drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync)))
      return bo->prime_fd < 0 ? EINVAL : (errno ? errno : EIO);

   uint32_t dims[6] = {0};
   __sync_synchronize();
   memcpy(dims, map + (address - bo->va->addr), size);
   __sync_synchronize();

   if (shared) {
      sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
      if (drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync))
         return errno ? errno : EIO;
   }

   /* A malformed local size is not valid empty work. */
   if (local && (!dims[3] || !dims[4] || !dims[5]))
      return EINVAL;

   *empty = !dims[0] || !dims[1] || !dims[2];
   return 0;
}

/* Test the storage-only contract before queueing, and again at direct
 * submission where the final input fences and in-flight set are known. */
static bool
agx_storage_only(const struct agx_device *dev, const struct agx_batch *batch)
{
   if (agx_chip_m5_paths(dev->chip) &&
       (!agx_m5_render_resources(dev) || !batch->ctx->sib.anchor ||
        !agx_kernel_compute_overlap_supported(dev) ||
        agx_m5_compute_command_count(batch) >
           MAX2(dev->params.max_commands_per_submission, 2)))
      return false;

   return !batch->coherent_writes && !agx_batch_untracked(batch) &&
          batch->storage_dispatches && !batch->compute_internal;
}

/* Whether no in-flight batch of this context has to finish before this one
 * starts. A shader storage or image barrier orders later stores and atomics
 * after all earlier memory accesses, including reads on disjoint BOs. Other
 * barriers order storage writes to shared BOs. Without an intervening barrier,
 * storage-only batches may overlap each other.
 */
static bool
agx_batch_independent(struct agx_context *ctx, struct agx_batch *batch)
{
   unsigned i;
   foreach_submitted(ctx, i) {
      struct agx_batch *other = &ctx->batches.slots[i];

      if (other->submit_quarantined || other->barrier_untracked ||
          other->barrier_epoch < ctx->shader_barrier_epoch)
         return false;

      if (other->storage_only &&
          other->barrier_epoch == ctx->memory_barrier_epoch)
         continue;

      AGX_BATCH_FOREACH_BO(batch, entry) {
         if (agx_batch_uses_bo(other, *entry))
            return false;
      }
   }

   return true;
}

/* Whether at least AGX_SIBLING_COMPUTE_MIN_IN_FLIGHT earlier submissions of
 * this context are still running, read from the cumulative anchor. */
static bool
agx_sibling_deep(struct agx_device *dev, struct agx_context *ctx)
{
   const uint64_t submitted = ctx->sib.anchor_point;

   if (submitted - ctx->sib.anchor_signalled < AGX_SIBLING_COMPUTE_MIN_IN_FLIGHT)
      return false;

   uint64_t done = 0;
   if (drmSyncobjQuery(dev->fd, &ctx->sib.anchor, &done, 1))
      return false;

   ctx->sib.anchor_signalled = MAX2(ctx->sib.anchor_signalled, done);
   return submitted - ctx->sib.anchor_signalled >=
          AGX_SIBLING_COMPUTE_MIN_IN_FLIGHT;
}

/* The kernel queue for an independent storage-only compute batch: round-robin
 * over the context's queue and its siblings, which the firmware runs at the
 * same time, so back-to-back dispatch streams overlap their launch and drain.
 * Returns 0 (the context's own queue) to keep the batch there. */
static unsigned
agx_batch_sibling_queue(struct agx_device *dev, struct agx_context *ctx,
                        struct agx_batch *batch)
{
   if ((dev->debug & (AGX_DBG_SYNC | AGX_DBG_TRACE | AGX_DBG_STATS)) ||
       !agx_sibling_deep(dev, ctx))
      return 0;

   unsigned target = ctx->sib.next;
   ctx->sib.next = (ctx->sib.next + 1) % ctx->sib.count;

   if (target && ctx->sib.id[target] == UINT32_MAX) {
      bool async = false;
      uint32_t id =
         agx_create_async_command_queue(dev, ctx->sib.priority, &async);

      if (id != UINT32_MAX && async != ctx->async_submit) {
         agx_destroy_command_queue(dev, id);
         id = UINT32_MAX;
      }

      if (id == UINT32_MAX) {
         /* Out of kernel queues: keep the siblings already created. */
         ctx->sib.count = target;
         ctx->sib.next = 0;
         if (target == 1 && !ctx->sib.pending_point)
            ctx->sib.anchored = false;
         return 0;
      }

      ctx->sib.id[target] = id;
   }

   return target;
}

static bool
agx_validate_batch_for_submit(struct agx_context *ctx, struct agx_batch *batch,
                              struct drm_asahi_cmd_compute **compute_p,
                              struct drm_asahi_cmd_render **render_p)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct drm_asahi_cmd_compute *compute = *compute_p;
   struct drm_asahi_cmd_render *render = *render_p;
   const unsigned cdm_dispatch_count =
      util_dynarray_num_elements(&batch->cdm_dispatch, struct agx_cdm_dispatch);

   /* Encoding the batch for submission can run out of memory too. */
   if (unlikely(agx_batch_alloc_failed(batch))) {
      agx_batch_drop_alloc_failed(ctx, batch);
      return false;
   }

   /* Nothing from a batch that requested state without a proven native
    * encoding may reach the hardware. Retire it here without a context
    * reset: the draws simply never executed, which the application (and a
    * conformance run) observes as wrong output for exactly those commands.
    */
   /* A G18 render whose programs carry a TPS frame needs both API stages in
    * its resource suffix; the kernel sizes the shared TA/3D pool from it. */
   if (render && batch->g18.scratch && !batch->native_rejected &&
       (!batch->g18.resources.vertex_registers_16 ||
        !batch->g18.resources.fragment_registers_16)) {
      mesa_loge("aurora: a G18 render with a TPS frame has no recorded %s "
                "program on %s", batch->g18.resources.vertex_registers_16
                ? "fragment" : "vertex", agx_chip_name(dev->chip));
      batch->native_rejected = true;
   }

   /* G18G takes a per-dispatch split (see the prepass loop below), but its
    * hardware has run compute-only jobs (the J873 compute-add bring-up), so
    * it is not held to the M5 compute-before-render profile. A compute command with no
    * recorded dispatch carries no work -- the dispatch that opened the CDM
    * stream was refused -- and a stream without a launch is what M5 firmware
    * linked and never retired, so do not send it; the render still goes. */
   if (compute && !batch->native_rejected && agx_chip_is_agx3d(dev->chip) &&
       !cdm_dispatch_count) {
      compute = NULL;
      batch->compute_dropped = true;
      if (!render) {
         mesa_loge("aurora: a G18G compute batch without a dispatch carries "
                   "no work");
         batch->native_rejected = true;
      }
   }

   /* Legacy G15 kernels reject compressed stencil and reject compressed depth
    * whenever layers != 1 or samples != 1. Private attachments are
    * pre-decompressed in agx_set_framebuffer_state() and unsupported
    * compressed Z/S imports are rejected at import; fail closed here if an
    * un-decompressable resource still reaches render submission. */
   if (render && !batch->native_rejected &&
       agx_dev_g15_legacy_zls_compression_restricted(dev) &&
       (render->stencil.comp_base || render->stencil.comp_stride ||
        (render->depth.comp_base &&
         (render->layers != 1 || render->samples != 1)))) {
      mesa_loge("aurora: dropping render batch %u with unsupported legacy G15 "
                "compressed ZLS (layers=%u samples=%u depth_comp=%#llx "
                "stencil_comp=%#llx/%#x)",
                agx_batch_idx(batch), render->layers, render->samples,
                (unsigned long long)render->depth.comp_base,
                (unsigned long long)render->stencil.comp_base,
                render->stencil.comp_stride);
      batch->native_rejected = true;
   }

   if (batch->native_rejected) {
      batch_debug(batch, "DROP");
      mesa_loge("aurora: dropping work: batch %u used state with no proven "
                "native encoding on %s; nothing was submitted",
                agx_batch_idx(batch), agx_chip_name(dev->chip));
      if (ctx->batch == batch)
         ctx->batch = NULL;
      batch->compute_dropped = true;
      batch->render_dropped = true;
      agx_batch_clear_timestamps(dev, batch);
      agx_batch_mark_submitted(batch);
      agx_batch_cleanup(ctx, batch, false);
      return false;
   }

   /* Every draw in this batch was refused by the G17G profile, so its VDM
    * stream received none of them and the render has nothing to rasterize.
    * Submitting it anyway fails UAPI translation with a silent EINVAL, which
    * costs the compute prepass its result as well -- and a transform-feedback
    * capture is produced entirely by that prepass. Drop the render and keep
    * the dispatches. A batch that simply has no draws (an ordinary clear)
    * has no refusals and still submits its render. */
   if (render && batch->draws_refused && !batch->draws &&
       agx_chip_hal300_path(dev->chip)) {
      mesa_loge("aurora: dropping a render whose %u draws were all outside the "
                "native profile on %s; the batch's compute work still runs",
                batch->draws_refused, agx_chip_name(dev->chip));
      render = NULL;
      batch->render_dropped = true;
      /* With no compute either, nothing is left to submit: an empty
       * command buffer is an EINVAL from the M5 kernel. */
      if (!compute)
         batch->native_rejected = true;
   }

   /* M5 (G17G/G17S/G17C/G17D) submits the dispatches it recorded, so a
    * compute batch with none (its shader was empty) has no work, and the G17
    * runtime refuses a submission without a command. Leave compute out; a
    * render still goes. With no render, retire the batch: nothing waits on its
    * fences (it took no timeline point and is neither ctx->syncobj nor a BO's
    * writer), and a pending server wait stays queued for the next submission.
    */
   if (compute && !batch->native_rejected && agx_chip_g17_m5(dev->chip) &&
       !cdm_dispatch_count) {
      compute = NULL;
      batch->compute_dropped = true;
      if (!render) {
         batch_debug(batch, "EMPTY");
         if (ctx->batch == batch)
            ctx->batch = NULL;
         /* No GPU timestamps were written for it. */
         agx_batch_clear_timestamps(dev, batch);
         agx_batch_mark_submitted(batch);
         agx_batch_cleanup(ctx, batch, false);
         return false;
      }
   }

   /* The G17 runtime refuses a render without its program storage list, and
    * the list's 16-bit command size bounds it. A list that does not fit is
    * a batch this driver cannot describe to the kernel. */
   if (!batch->native_rejected && agx_m5_render_resources(dev)) {
      const size_t render_stride =
         (dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2)
            ? sizeof(struct drm_asahi_render_program_v2)
            : sizeof(struct drm_asahi_render_program);
      const size_t render_bytes =
         (1 + util_dynarray_num_elements(&batch->m5_render_programs,
                                         struct drm_asahi_render_program_v2)) *
         render_stride;
      if ((render && render_bytes > UINT16_MAX) ||
          (compute && batch->m5_compute_programs.size > UINT16_MAX)) {
         mesa_loge("aurora: the program storage list of batch %u does not fit "
                   "one command (%zu render, %u compute bytes)",
                   agx_batch_idx(batch), render ? render_bytes : 0,
                   compute ? batch->m5_compute_programs.size : 0);
         batch->native_rejected = true;
      }
   }

   if (batch->native_rejected) {
      batch_debug(batch, "DROP");
      mesa_loge("aurora: dropping work: batch %u used state with no proven "
                "native encoding on %s; nothing was submitted",
                agx_batch_idx(batch), agx_chip_name(dev->chip));
      if (ctx->batch == batch)
         ctx->batch = NULL;
      batch->compute_dropped = true;
      batch->render_dropped = true;
      agx_batch_clear_timestamps(dev, batch);
      agx_batch_mark_submitted(batch);
      agx_batch_cleanup(ctx, batch, false);
      return false;
   }

   *compute_p = compute;
   *render_p = render;
   return true;
}

static uint64_t
agx_context_flush_wait_seqid(struct agx_context *ctx,
                             struct agx_batch *debug_batch,
                             uint64_t *wait_gen_out)
{
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   simple_mtx_lock(&screen->flush_seqid_lock);
   uint64_t wait_seqid = p_atomic_read(&screen->flush_wait_seqid);
   uint64_t wait_gen = p_atomic_read(&screen->flush_pub_gen);
   simple_mtx_unlock(&screen->flush_seqid_lock);

   /* Elide syncing against our own queue only when no foreign flush
    * published after ours. */
   if (wait_seqid && wait_seqid == ctx->flush_my_seqid &&
       wait_gen == ctx->flush_my_gen) {
      if (debug_batch) {
         batch_debug(debug_batch,
                     "Wait sync point %" PRIu64 " is ours, waiting on %" PRIu64
                     " instead",
                     wait_seqid, ctx->flush_other_seqid);
      }
      wait_seqid = ctx->flush_other_seqid;
      wait_gen = ctx->flush_other_gen;
   }

   /* Only elide a retired wait_seqid when the screen publication generation
    * still matches the generation observed when that wait retired. */
   if (wait_seqid && wait_gen == ctx->flush_retired_gen &&
       wait_seqid <= ctx->flush_retired_seqid)
      wait_seqid = 0;

   *wait_gen_out = wait_seqid ? wait_gen : 0;
   return wait_seqid;
}

void
agx_batch_submit(struct agx_context *ctx, struct agx_batch *batch,
                 struct drm_asahi_cmd_compute *compute,
                 struct drm_asahi_cmd_render *render)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   if (!batch)
      return;

   /* Preserve strict FIFO ordering with any earlier coalesced batches. */
   if (ctx->pending.batches.size)
      agx_submit_pending(ctx);

   if (!agx_validate_batch_for_submit(ctx, batch, &compute, &render))
      return;

   const struct agx_cdm_dispatch *cdm_dispatch = batch->cdm_dispatch.data;
   const unsigned cdm_dispatch_count =
      util_dynarray_num_elements(&batch->cdm_dispatch, struct agx_cdm_dispatch);

   /* At most every BO contributes an input wait, followed by the explicit and
    * inter-context input fences. The submission then appends two output
    * fences and a private publication fence, all needing full records.
    */
   const bool split_compute =
      agx_chip_native_hal200(dev->chip) && compute && render &&
      dev->params.max_commands_per_submission < 2;
   unsigned bo_count = util_dynarray_num_elements(&batch->bo_list.list,
                                                  struct agx_bo *);
   unsigned sync_capacity = bo_count + 7 + split_compute;
   unsigned in_sync_count = 0;
   unsigned shared_bo_count = 0;
   struct drm_asahi_sync *syncs =
      malloc(sync_capacity * sizeof(*syncs));
   struct agx_shared_bo_sync *shared_bos =
      malloc(MAX2(bo_count, 1) * sizeof(*shared_bos));
   struct util_dynarray cmdbuf = UTIL_DYNARRAY_INIT;

   int queue_error = agx_context_queue(ctx);

   if (!syncs || !shared_bos || ctx->any_faults || queue_error) {
      agx_retire_failed_submit(ctx, batch, syncs, shared_bos, 0, NULL,
                               &cmdbuf,
                               queue_error ? queue_error :
                               ctx->any_faults ? EIO : ENOMEM, 0, 0, 0);
      return;
   }

   uint64_t wait_gen = 0;
   uint64_t wait_seqid =
      agx_context_flush_wait_seqid(ctx, batch, &wait_gen);

   struct agx_submit_virt virt = {.ring_idx = ctx->virt_ring_idx};

   uint64_t seqid = p_atomic_inc_return(&screen->flush_cur_seqid);
   assert(seqid > wait_seqid);

   batch_debug(batch, "Sync point is %" PRIu64, seqid);

   /* This lock protects against a subtle race scenario:
    * - Context 1 submits and registers itself as writer for a BO
    * - Context 2 runs the below loop, and finds the writer syncobj
    * - Context 1 is destroyed,
    *     - flushing all batches, unregistering itself as a writer, and
    *     - Destroying syncobjs for all batches
    * - Context 2 submits, with a now invalid syncobj ID
    *
    * Since batch syncobjs are only destroyed on context destruction, we can
    * protect against this scenario with a screen-wide rwlock to ensure that
    * the syncobj destroy code cannot run concurrently with any other
    * submission. If a submit runs before the wrlock is taken, the syncobjs
    * must still exist (even if the batch was flushed and no longer a writer).
    * If it runs after the wrlock is released, then by definition the
    * just-destroyed syncobjs cannot be writers for any BO at that point.
    *
    * A screen-wide (not device-wide) rwlock is sufficient because by definition
    * resources can only be implicitly shared within a screen. Any shared
    * resources across screens must have been imported and will go through the
    * AGX_BO_SHARED path instead, which has no race (but is slower).
    */
   u_rwlock_rdlock(&screen->destroy_lock);

   int merged_shared_in_fd = -1;
   AGX_BATCH_FOREACH_BO(batch, entry) {
      struct agx_bo *bo = *entry;

      if (agx_bo_is_shared(bo)) {
         const bool written = agx_batch_bo_is_written(batch, bo);
         batch_debug(batch, "Waits on shared BO @ 0x%" PRIx64 " (%s)",
                     bo->va->addr, written ? "rw" : "ro");

         uint32_t sync_handle = 0;
         if (!agx_collect_shared_bo_in_sync(screen, dev, bo, written,
                                            &merged_shared_in_fd,
                                            &sync_handle)) {
            const int sync_errno = errno ? errno : EIO;
            if (merged_shared_in_fd >= 0)
               close(merged_shared_in_fd);
            u_rwlock_rdunlock(&screen->destroy_lock);
            agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                     shared_bo_count, virt.extres, &cmdbuf,
                                     sync_errno, 0, 0, 0);
            return;
         }

         if (sync_handle)
            agx_add_sync(syncs, &in_sync_count, sync_handle);

         /* And keep track of the BO for cloning the out_sync */
         shared_bos[shared_bo_count++] = (struct agx_shared_bo_sync){
            .bo = bo,
            .in_syncobj = sync_handle,
            .written = written,
         };
         if (dev->is_virtio)
            virt.extres_count++;
      } else {
         /* Deal with BOs which are not externally shared, but which have been
          * written from another context within the same screen. We also need to
          * wait on these using their syncobj.
          */
         uint64_t writer = p_atomic_read_relaxed(&bo->writer);
         uint32_t queue_id = agx_bo_writer_queue(writer);
         if (writer && queue_id != ctx->queue_id) {
            batch_debug(
               batch, "Waits on inter-context BO @ 0x%" PRIx64 " from queue %u",
               bo->va->addr, queue_id);

            agx_add_sync(syncs, &in_sync_count, agx_bo_writer_syncobj(writer));
         }
      }
   }

   if (!agx_import_merged_shared_in_sync(screen, dev, &merged_shared_in_fd,
                                         syncs, &in_sync_count, shared_bos,
                                         shared_bo_count)) {
      const int sync_errno = errno ? errno : EIO;
      u_rwlock_rdunlock(&screen->destroy_lock);
      agx_retire_failed_submit(ctx, batch, syncs, shared_bos, shared_bo_count,
                               virt.extres, &cmdbuf, sync_errno, 0, 0, 0);
      return;
   }

   if (dev->is_virtio && virt.extres_count) {
      virt.extres =
         malloc(virt.extres_count * sizeof(struct asahi_ccmd_submit_res));
      if (!virt.extres) {
         u_rwlock_rdunlock(&screen->destroy_lock);
         agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                  shared_bo_count, NULL, &cmdbuf, ENOMEM, 0, 0,
                                  0);
         return;
      }

      for (unsigned i = 0; i < virt.extres_count; i++) {
         virt.extres[i].res_id = shared_bos[i].bo->uapi_handle;
         virt.extres[i].flags = ASAHI_EXTRES_READ | ASAHI_EXTRES_WRITE;
      }
   }

   if (dev->debug & AGX_DBG_SCRATCH) {
      if (compute)
         agx_scratch_debug_pre(&ctx->scratch_cs);
      if (render) {
         agx_scratch_debug_pre(&ctx->scratch_vs);
         agx_scratch_debug_pre(&ctx->scratch_fs);
      }
   }

   /* Add an explicit fence from gallium, if any */
   uint32_t explicit_syncobj = 0;
   if (!agx_get_in_sync(ctx, &explicit_syncobj)) {
      const int sync_errno = errno ? errno : EIO;
      u_rwlock_rdunlock(&screen->destroy_lock);
      agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                               shared_bo_count, virt.extres, &cmdbuf,
                               sync_errno, 0, 0, 0);
      return;
   }
   agx_add_sync(syncs, &in_sync_count, explicit_syncobj);

   /* Add an implicit cross-context flush sync point, if any */
   if (wait_seqid) {
      batch_debug(batch, "Waits on inter-context sync point %" PRIu64,
                  wait_seqid);
      syncs[in_sync_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = screen->flush_syncobj,
         .timeline_value = wait_seqid,
      };
   }

   /* A compute-only batch whose every dispatch is a plain application launch
    * and whose every write goes through shader storage may overlap later
    * independent storage-only work (agx_batch_independent). Such a batch may
    * run on a sibling kernel queue. Ordered work waits for the sibling work
    * submitted before it, the context's own queue ordering the rest.
    */
   const bool m5_compute_commands = agx_m5_render_resources(dev) && compute;
   const bool m5_split_prepass =
      agx_chip_m5_paths(dev->chip) && compute && !m5_compute_commands;

   /* A kernel that overlaps one queue's compute itself runs an independent
    * batch unordered on the context's own queue instead of on a sibling: its
    * first command waits on nothing. Only a batch that fits one submission,
    * whose chained commands then all follow that first one. */
   const bool kernel_overlap =
      ctx->sib.anchor && agx_kernel_compute_overlap_supported(dev);
   batch->storage_only = compute && !render && agx_storage_only(dev, batch);

   unsigned sib_target = 0;
   uint64_t sib_waited = 0;
   bool m5_unordered = false;
   if (ctx->sib.count > 1 || kernel_overlap) {
      const bool independent = batch->storage_only && !in_sync_count &&
                               agx_batch_independent(ctx, batch);

      if (independent &&
          batch->storage_min_threads >= AGX_SIBLING_COMPUTE_MIN_THREADS) {
         /* The first candidate starts the anchor on the context's own queue,
          * which orders it after all earlier work; later ones may use the
          * siblings, or run unordered. Contexts without such work never pay
          * for the anchor. A kernel that fans the work out itself needs no
          * depth threshold: on its channels a batch beside one earlier batch
          * loses nothing, and beside more it gains. */
         if (!ctx->sib.anchored)
            ctx->sib.anchored = true;
         else if (ctx->sib.count > 1)
            sib_target = agx_batch_sibling_queue(dev, ctx, batch);
         else
            m5_unordered =
               m5_compute_commands &&
               !(dev->debug & (AGX_DBG_SYNC | AGX_DBG_TRACE | AGX_DBG_STATS));
      } else if (!independent && ctx->sib.pending_point) {
         batch_debug(batch, "Waits on sibling queue point %" PRIu64,
                     ctx->sib.pending_point);
         syncs[in_sync_count++] = (struct drm_asahi_sync){
            .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
            .handle = ctx->sib.anchor,
            .timeline_value = ctx->sib.pending_point,
         };
         sib_waited = ctx->sib.pending_point;
      }
   }

   /* Subtle concurrency note: Since we assign seqids atomically and do
    * not lock submission across contexts, it is possible for two threads
    * to submit timeline syncobj updates out of order. As far as I can
    * tell, this case is handled in the kernel conservatively: it triggers
    * a fence context bump and effectively "splits" the timeline at the
    * larger point, causing future lookups for earlier points to return a
    * later point, waiting more. The signaling code still makes sure all
    * prior fences have to be signaled before considering a given point
    * signaled, regardless of order. That's good enough for us.
    *
    * (Note: this case breaks drm_syncobj_query_ioctl and for this reason
    * triggers a DRM_DEBUG message on submission, but we don't use that
    * so we don't care.)
    *
    * This case can be tested by setting seqid = 1 unconditionally here,
    * causing every single syncobj update to reuse the same timeline point.
    * Everything still works (but over-synchronizes because this effectively
    * serializes all submissions once any context flushes once).
    */
   /* Current G17P kernels accept mixed command arrays. Keep the old path
    * only for kernels advertising a single hardware command per ioctl.
    */
   uint32_t compute_syncobj = 0;
   uint32_t submit_syncobj = 0;
   int create_ret = agx_acquire_submit_syncobj(screen, &submit_syncobj);
   if (create_ret) {
      const int error = create_ret < -1 ? -create_ret : (errno ? errno : EIO);
      u_rwlock_rdunlock(&screen->destroy_lock);
      agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                               shared_bo_count, virt.extres, &cmdbuf,
                               error, 0, 0, 0);
      return;
   }
   if (unlikely(dev->debug & AGX_DBG_PERF)) {
      ctx->submit_perf.batches++;
      ctx->submit_perf.mixed_batches += compute && render;
   }
   if (split_compute) {
      struct util_dynarray compute_cmdbuf = UTIL_DYNARRAY_INIT;
      struct drm_asahi_sync *compute_syncs =
         malloc((in_sync_count + 1) * sizeof(*compute_syncs));
      int ret = compute_syncs ? drmSyncobjCreate(dev->fd, 0, &compute_syncobj)
                              : -1;

      if (!ret) {
         memcpy(compute_syncs, syncs, in_sync_count * sizeof(*syncs));
         compute_syncs[in_sync_count] = (struct drm_asahi_sync){
            .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
            .handle = compute_syncobj,
         };

         struct drm_asahi_cmd_header header = agx_cmd_header(true, 0, 0);
         util_dynarray_append(&compute_cmdbuf, header);
         util_dynarray_append(&compute_cmdbuf, *compute);

         struct drm_asahi_submit compute_submit = {
            .flags = 0,
            .queue_id = ctx->queue_id,
            .in_sync_count = in_sync_count,
            .out_sync_count = 1,
            .syncs = (uint64_t)(uintptr_t)(compute_syncs),
            .cmdbuf = (uint64_t)(uintptr_t)(compute_cmdbuf.data),
            .cmdbuf_size = compute_cmdbuf.size,
         };

         if (unlikely(dev->debug & AGX_DBG_PERF))
            ctx->submit_perf.submits++;
         ret = agx_submit_ioctl(ctx, &compute_submit, &virt, 0);
         if (unlikely((dev->debug & AGX_DBG_PERF) && ret))
            ctx->submit_perf.failures++;
      }

      const int compute_errno =
         ret < -1 ? -ret : (ret ? (errno ? errno : EIO) : 0);

      if (!ret && (dev->debug & AGX_DBG_ASYNCTRACE))
         agx_cmdtrace_dump_cmdbuf(dev, batch, &compute_cmdbuf,
                                  "accepted-compute", seqid, 0);

      free(compute_syncs);
      util_dynarray_fini(&compute_cmdbuf);

      if (ret) {
         fprintf(stderr, "DRM_IOCTL_ASAHI_SUBMIT compute failed: %s\n",
                 strerror(compute_errno));
         drmSyncobjDestroy(dev->fd, submit_syncobj);
         u_rwlock_rdunlock(&screen->destroy_lock);
         agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                  shared_bo_count, virt.extres, &cmdbuf,
                                  compute_errno, 0, compute_syncobj, 0);
         return;
      }

      batch_debug(batch, "Render waits on its own compute submission");
      agx_add_sync(syncs, &in_sync_count, compute_syncobj);
   }

   struct drm_asahi_sync *out_syncs = syncs + in_sync_count;
   assert(in_sync_count + 4 <= sync_capacity);

   out_syncs[0] = (struct drm_asahi_sync){
      .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
      .handle = batch->syncobj,
   };

   out_syncs[1] = (struct drm_asahi_sync){
      .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
      .handle = screen->flush_syncobj,
      .timeline_value = seqid,
   };

   out_syncs[2] = (struct drm_asahi_sync){
      .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
      .handle = submit_syncobj,
   };

   /* A G17 refusal fills every output with an error fence, and another
    * context's timeline wait can find it. Add the screen point only once the
    * kernel has accepted the batch. */
   const bool late_point = agx_m5_render_resources(dev);
   if (late_point)
      out_syncs[1] = out_syncs[2];

   /* With sibling queues, completion follows submission order through the
    * context's cumulative anchor: every output of this submission also
    * covers all earlier submissions of the context, whichever kernel queue
    * ran them. Advance ctx->sib.anchor_point only once the submit succeeds. */
   unsigned out_sync_count = late_point ? 2 : 3;
   uint64_t anchor_point = 0;
   if (ctx->sib.anchored) {
      anchor_point = ctx->sib.anchor_point + 1;
      out_syncs[out_sync_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE,
         .handle = ctx->sib.anchor,
         .timeline_value = anchor_point,
      };
   }

   /* G18G's bring-up submit path, like the M5 kernel it follows, admits
    * exactly one hardware command per submission, so every batch that needs
    * a compute prepass before its render -- which is every geometry-shader
    * and transform-feedback draw -- would be refused outright with ENOTSUPP
    * and drop its work. Send the prepass as its own submission instead. That
    * is ordered by construction rather than by a barrier: the runtime
    * installs, dispatches and waits for the compute command to retire inside
    * the ioctl, so it has completed before the render submission is even
    * issued. Only the last submission carries the batch's output syncs.
    *
    * One submission per dispatch. When a render follows, it is the tail
    * submission and owns the output syncs; with no render the final dispatch
    * takes that role, so the loop below stops one short.
    *
    * The G17 runtime that runs G17S and G17C has none of that restriction:
    * it takes a mixed command array and orders it with barriers, so the
    * recorded dispatches go as commands of this one submission. So
    * does G17G where it runs on that runtime (agx_m5_render_resources); only
    * on the M5 runtime of older kernels does it take one dispatch per
    * submission. */
   const unsigned m5_split_count =
      !m5_split_prepass  ? 0
      : render           ? cdm_dispatch_count
      : cdm_dispatch_count ? cdm_dispatch_count - 1
                                  : 0;

   /* Compute commands in this submission, which the render waits on. */
   unsigned compute_commands = 0;

   const bool untracked_current = agx_batch_untracked(batch) ||
                                  in_sync_count > 0 || shared_bo_count > 0 ||
                                  split_compute || m5_split_prepass;
   uint16_t vdm_barrier = 0, cdm_barrier = 0;
   if (!ctx->sib.anchored)
      agx_batch_compute_barriers(ctx, batch, untracked_current, NULL, 0,
                                 &vdm_barrier, &cdm_barrier);

   /* Submit! */
   if (compute && !split_compute && m5_compute_commands) {
      /* The G17 runtime (M5 Pro, M5 Max, and M5 on it) takes a mixed
       * command array. Recording has put the dispatches into as few compute
       * commands as it may (agx_m5_append_dispatch()). Command i waits on the
       * i before it and on all earlier work; the storage list precedes them
       * all.
       *
       * The kernel takes at most max_commands_per_submission render and
       * compute commands in one submission (64) and refuses a longer one
       * with EINVAL. The leading commands then go in submissions of their
       * own, as many as fit in each, each with the storage list. Barrier 0 on
       * their first command keeps the chain in order, and this submission
       * keeps the last commands and the render. */
      const unsigned limit = MAX2(dev->params.max_commands_per_submission, 2);
      const unsigned tail = limit - (render ? 1 : 0);
      const unsigned count = agx_m5_compute_command_count(batch);
      unsigned first = 0;

      while (count - first > tail) {
         const unsigned n = MIN2(limit, count - first - tail);
         struct util_dynarray chunk = UTIL_DYNARRAY_INIT;
         struct drm_asahi_sync *chunk_syncs =
            malloc((in_sync_count + 1) * sizeof(*chunk_syncs));
         int ret = -1;

         if (chunk_syncs &&
             (compute_syncobj ||
              !drmSyncobjCreate(dev->fd, 0, &compute_syncobj))) {
            memcpy(chunk_syncs, syncs, in_sync_count * sizeof(*syncs));
            chunk_syncs[in_sync_count] = (struct drm_asahi_sync){
               .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
               .handle = compute_syncobj,
            };

            ASSERTED bool encoded =
               agx_append_m5_compute_resources(dev, batch, &chunk, false);
            assert(encoded);
            const uint16_t chunk_vdm =
               first || m5_unordered ? DRM_ASAHI_BARRIER_NONE : vdm_barrier;
            const uint16_t chunk_cdm =
               first ? 0 : (m5_unordered ? DRM_ASAHI_BARRIER_NONE : cdm_barrier);
            agx_append_m5_compute_commands(batch, compute, first, first + n,
                                           count, chunk_vdm, chunk_cdm, 0,
                                           &chunk);

            struct drm_asahi_submit chunk_submit = {
               .flags = 0,
               .queue_id = ctx->queue_id,
               .in_sync_count = in_sync_count,
               .out_sync_count = 1,
               .syncs = (uint64_t)(uintptr_t)chunk_syncs,
               .cmdbuf = (uint64_t)(uintptr_t)chunk.data,
               .cmdbuf_size = chunk.size,
            };

            if (unlikely(dev->debug & AGX_DBG_PERF))
               ctx->submit_perf.submits++;
            ret = agx_submit_ioctl(ctx, &chunk_submit, &virt,
                                   first ? compute_syncobj : 0);
            if (unlikely((dev->debug & AGX_DBG_PERF) && ret))
               ctx->submit_perf.failures++;
         }

         const int chunk_errno =
            ret < -1 ? -ret : (ret ? (errno ? errno : EIO) : 0);
         free(chunk_syncs);
         util_dynarray_fini(&chunk);

         if (ret) {
            fprintf(stderr, "DRM_IOCTL_ASAHI_SUBMIT compute failed: %s\n",
                    strerror(chunk_errno));
            drmSyncobjDestroy(dev->fd, submit_syncobj);
            u_rwlock_rdunlock(&screen->destroy_lock);
            /* Earlier chunks are in flight: their fence is the accepted
             * one. Without them the syncobj holds no fence. */
            agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                     shared_bo_count, virt.extres, &cmdbuf,
                                     chunk_errno, first ? compute_syncobj : 0,
                                     first ? 0 : compute_syncobj, 0);
            return;
         }
         first += n;
      }

      ASSERTED bool encoded =
         agx_append_m5_compute_resources(dev, batch, &cmdbuf, false);
      assert(encoded);
      const uint16_t tail_vdm =
         first || m5_unordered ? DRM_ASAHI_BARRIER_NONE : vdm_barrier;
      const uint16_t tail_cdm =
         first ? 0 : (m5_unordered ? DRM_ASAHI_BARRIER_NONE : cdm_barrier);
      agx_append_m5_compute_commands(batch, compute, first, count, count,
                                     tail_vdm, tail_cdm, 0, &cmdbuf);
      compute_commands = count - first;
   } else if (compute && !split_compute) {
      /* Barrier on prior dependent submissions (NONE when disjoint on AGX3). */
      struct drm_asahi_cmd_header header =
         agx_cmd_header(true, vdm_barrier, cdm_barrier);

      util_dynarray_append(&cmdbuf, header);
      util_dynarray_append(&cmdbuf, *compute);
      compute_commands = 1;

      if (m5_split_prepass) {
         /* The M5 compute profile is grounded for a single-dispatch control
          * stream; a geometry or transform-feedback prepass emits several.
          * One command per dispatch. agx_launch_internal() terminated each
          * one where it ended and recorded its extent, so each command is
          * the single-dispatch stream the profile covers. They are ordered
          * by construction: the runtime polls for retirement inside the
          * ioctl, so dispatch N has completed before N+1 is issued. */
         const uint64_t cdm_base = batch->cdm.bo->va->addr;
         /* G18G only: a dispatch that bound texture or image state asks the
          * kernel for the native texture compute mode. M5's kernel refuses
          * the bit, and no other chip takes this split. */
         const bool g18g = agx_chip_is_agx3d(dev->chip);
         const bool g18_compute_res = agx_g18_compute_resources(dev);
         /* Pre-layout G18 kernels (without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES)
          * admitted texture mode under bit 1 and reject bit 18
          * (DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE) with ENOTSUPP, while clearing
          * the flag would select the buffer-only hardware mode. Explicitly
          * refuse textured dispatches when the feature bit is absent so we
          * neither emit bit 18 nor submit partial prepasses. */
         if (g18g && !g18_compute_res) {
            for (unsigned i = 0; i < cdm_dispatch_count; ++i) {
               if (cdm_dispatch[i].texture_state) {
                  fprintf(stderr,
                          "aurora: G18 textured compute requires "
                          "DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES\n");
                  drmSyncobjDestroy(dev->fd, submit_syncobj);
                  u_rwlock_rdunlock(&screen->destroy_lock);
                  agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                           shared_bo_count, virt.extres, &cmdbuf,
                                           ENOTSUP, 0, 0, 0);
                  return;
               }
            }
         }
         /* Every split prepass submission carries a private output syncobj so
          * any later dispatch or tail failure waits for the last accepted
          * prepass to retire before agx_retire_failed_submit() recycles batch
          * BOs and pools (on async queues such as drm/aurora, an out_sync-less
          * submit returns while the GPU is still executing). Ping-pong between
          * compute_syncobj (last accepted fence) and spare_syncobj (current
          * submit output) so a failing ioctl cannot overwrite the earlier
          * accepted fence with a signalled error fence.
          *
          * Before reading GPU-written indirect counts on the CPU
          * (agx_g18_indirect_empty), retire every earlier submission on this
          * queue with an explicit wait on compute_syncobj. */
         bool has_indirect = false;
         for (unsigned i = 0; g18g && i < cdm_dispatch_count; ++i)
            has_indirect |= cdm_dispatch[i].trace_mode != AGX_CDM_MODE_DIRECT;
         const bool need_prepass_sync =
            m5_split_count > 0 ||
            (has_indirect && cdm_dispatch_count &&
             cdm_dispatch[0].trace_mode != AGX_CDM_MODE_DIRECT);
         struct drm_asahi_sync *prepass_syncs = NULL;
         uint32_t spare_syncobj = 0;
         bool prepass_in_flight = false;
         if (need_prepass_sync) {
            int sync_err = 0;
            if (drmSyncobjCreate(dev->fd, 0, &compute_syncobj))
               sync_err = errno ? errno : ENOMEM;
            else {
               prepass_syncs =
                  malloc((in_sync_count + 1) * sizeof(*prepass_syncs));
               if (!prepass_syncs)
                  sync_err = ENOMEM;
            }
            if (sync_err) {
               if (compute_syncobj) {
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
                  compute_syncobj = 0;
               }
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        sync_err, 0, 0, 0);
               return;
            }
         }
         if (has_indirect &&
             cdm_dispatch[0].trace_mode != AGX_CDM_MODE_DIRECT) {
            if (in_sync_count)
               memcpy(prepass_syncs, syncs,
                      in_sync_count * sizeof(*syncs));
            prepass_syncs[in_sync_count] = (struct drm_asahi_sync){
               .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
               .handle = compute_syncobj,
            };
            struct drm_asahi_submit wait = {
               .queue_id = ctx->queue_id,
               .in_sync_count = in_sync_count,
               .out_sync_count = 1,
               .syncs = (uint64_t)(uintptr_t)prepass_syncs,
            };
            const int submit_ret = agx_submit_ioctl(ctx, &wait, &virt, 0);
            int wait_ret = 0;
            if (!submit_ret) {
               wait_ret = agx_syncobj_wait_retry(
                  dev->fd, &compute_syncobj, 1, INT64_MAX,
                  DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
               if (!wait_ret && drmSyncobjReset(dev->fd, &compute_syncobj, 1)) {
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
                  compute_syncobj = 0;
               }
            }
            const int ret = submit_ret ? submit_ret : wait_ret;
            if (ret) {
               const int error = ret < -1 ? -ret : (errno ? errno : EIO);
               const uint32_t accepted =
                  (!submit_ret && wait_ret) ? compute_syncobj : 0;
               const uint32_t err_sync = submit_ret ? compute_syncobj : 0;
               free(prepass_syncs);
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        error, accepted, err_sync, 0);
               return;
            }
            in_sync_count = 0;
         }
         for (unsigned i = 0; i < m5_split_count; ++i) {
            bool empty = false;
            const int error = g18g
               ? agx_g18_indirect_empty(batch, &cdm_dispatch[i], &empty) : 0;
            if (error) {
               fprintf(stderr, "aurora: cannot resolve indirect dispatch %u: %s\n",
                       i + 1, strerror(error));
               const uint32_t accepted =
                  prepass_in_flight ? compute_syncobj : 0;
               free(prepass_syncs);
               if (spare_syncobj)
                  drmSyncobjDestroy(dev->fd, spare_syncobj);
               if (compute_syncobj && !accepted)
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        error, accepted, 0, 0);
               return;
            }
            if (empty)
               continue;

            uint32_t out_syncobj = 0;
            int sync_err = 0;
            if (!prepass_in_flight) {
               if (!compute_syncobj &&
                   drmSyncobjCreate(dev->fd, 0, &compute_syncobj))
                  sync_err = errno ? errno : ENOMEM;
               out_syncobj = compute_syncobj;
            } else {
               if (!spare_syncobj) {
                  if (drmSyncobjCreate(dev->fd, 0, &spare_syncobj))
                     sync_err = errno ? errno : ENOMEM;
               } else if (drmSyncobjReset(dev->fd, &spare_syncobj, 1)) {
                  drmSyncobjDestroy(dev->fd, spare_syncobj);
                  spare_syncobj = 0;
                  if (drmSyncobjCreate(dev->fd, 0, &spare_syncobj))
                     sync_err = errno ? errno : ENOMEM;
               }
               out_syncobj = spare_syncobj;
            }
            if (sync_err) {
               const uint32_t accepted =
                  prepass_in_flight ? compute_syncobj : 0;
               free(prepass_syncs);
               if (spare_syncobj)
                  drmSyncobjDestroy(dev->fd, spare_syncobj);
               if (compute_syncobj && !accepted)
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        sync_err, accepted, 0, 0);
               return;
            }

            struct drm_asahi_cmd_compute one = *compute;
            one.cdm_ctrl_stream_base = cdm_base + cdm_dispatch[i].start;
            one.cdm_ctrl_stream_end = cdm_base + cdm_dispatch[i].end;
            if (g18g && cdm_dispatch[i].texture_state) {
               assert(g18_compute_res);
               one.flags |= DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE;
            }

            util_dynarray_clear(&cmdbuf);
            agx_append_split_compute(&cmdbuf, header, one, g18_compute_res,
                                     &cdm_dispatch[i].resources);

            const bool wait_after =
               g18g && has_indirect && i + 1 < cdm_dispatch_count &&
               cdm_dispatch[i + 1].trace_mode != AGX_CDM_MODE_DIRECT;
            if (in_sync_count)
               memcpy(prepass_syncs, syncs,
                      in_sync_count * sizeof(*syncs));
            prepass_syncs[in_sync_count] = (struct drm_asahi_sync){
               .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
               .handle = out_syncobj,
            };
            struct drm_asahi_submit prepass = {
               .flags = 0,
               .queue_id = ctx->queue_id,
               .in_sync_count = in_sync_count,
               .out_sync_count = 1,
               .syncs = (uint64_t)(uintptr_t)(prepass_syncs),
               .cmdbuf = (uint64_t)(uintptr_t)(cmdbuf.data),
               .cmdbuf_size = cmdbuf.size,
            };
            const int submit_ret = agx_submit_ioctl(
               ctx, &prepass, &virt, prepass_in_flight ? compute_syncobj : 0);
            int wait_ret = 0;
            if (!submit_ret) {
               if (prepass_in_flight) {
                  spare_syncobj = compute_syncobj;
                  compute_syncobj = out_syncobj;
               }
               prepass_in_flight = true;
               if (wait_after) {
                  wait_ret = agx_syncobj_wait_retry(
                     dev->fd, &compute_syncobj, 1, INT64_MAX,
                     DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
                  if (!wait_ret) {
                     if (drmSyncobjReset(dev->fd, &compute_syncobj, 1)) {
                        drmSyncobjDestroy(dev->fd, compute_syncobj);
                        compute_syncobj = 0;
                     }
                     prepass_in_flight = false;
                  }
               }
            }
            const int prepass_ret = submit_ret ? submit_ret : wait_ret;
            if (prepass_ret) {
               const int prepass_errno = prepass_ret < -1 ? -prepass_ret
                                         : (errno ? errno : EIO);
               const uint32_t accepted =
                  prepass_in_flight ? compute_syncobj : 0;
               const uint32_t err_sync = submit_ret ? out_syncobj : 0;
               fprintf(stderr,
                       "DRM_IOCTL_ASAHI_SUBMIT compute dispatch %u/%u failed: %s\n",
                       i + 1, m5_split_count,
                       strerror(prepass_errno));
               free(prepass_syncs);
               if (spare_syncobj && spare_syncobj != err_sync)
                  drmSyncobjDestroy(dev->fd, spare_syncobj);
               if (compute_syncobj && compute_syncobj != accepted &&
                   compute_syncobj != err_sync)
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        prepass_errno, accepted, err_sync, 0);
               return;
            }
            in_sync_count = 0;
         }

         /* The tail owns the output syncs and carries any input syncs
          * still pending. With no render it carries the final dispatch. */
         util_dynarray_clear(&cmdbuf);

         if (!render && cdm_dispatch_count) {
            const unsigned last = cdm_dispatch_count - 1;
            bool empty = false;
            const int error = g18g
               ? agx_g18_indirect_empty(batch, &cdm_dispatch[last], &empty) : 0;
            if (error) {
               fprintf(stderr, "aurora: cannot resolve indirect tail: %s\n", strerror(error));
               const uint32_t accepted =
                  prepass_in_flight ? compute_syncobj : 0;
               free(prepass_syncs);
               if (spare_syncobj)
                  drmSyncobjDestroy(dev->fd, spare_syncobj);
               if (compute_syncobj && !accepted)
                  drmSyncobjDestroy(dev->fd, compute_syncobj);
               drmSyncobjDestroy(dev->fd, submit_syncobj);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                                        shared_bo_count, virt.extres, &cmdbuf,
                                        error, accepted, 0, 0);
               return;
            }
            struct drm_asahi_cmd_compute one = *compute;
            one.cdm_ctrl_stream_base = cdm_base + cdm_dispatch[last].start;
            one.cdm_ctrl_stream_end = cdm_base + cdm_dispatch[last].end;
            if (g18g && cdm_dispatch[last].texture_state) {
               assert(g18_compute_res);
               one.flags |= DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE;
            }

            /* An all-empty batch still submits below: its normal kernel
             * output publication preserves binary and timeline ordering. */
            if (!empty) {
               agx_append_split_compute(&cmdbuf, header, one, g18_compute_res,
                                        &cdm_dispatch[last].resources);
            }
         }
         free(prepass_syncs);
         if (spare_syncobj)
            drmSyncobjDestroy(dev->fd, spare_syncobj);
         if (!prepass_in_flight && compute_syncobj) {
            drmSyncobjDestroy(dev->fd, compute_syncobj);
            compute_syncobj = 0;
         }
      }
   }

   if (render) {
      bool prev_att = false;
      const bool att_complete =
         agx_append_render_attachments(dev, batch, &cmdbuf, &prev_att);

      if (agx_m5_render_resources(dev)) {
         ASSERTED bool encoded =
            agx_append_m5_render_resources(dev, batch, &cmdbuf);
         assert(encoded);
      }

      agx_apply_render_tracking_flags(dev, ctx, batch, render, att_complete);

      /* Compute carries the batch's dependencies on both subqueues. Waiting
       * on its prefix orders render after the results and their dependencies,
       * including ioctl input syncs on older kernels that attach them only to
       * the first hardware command (hk's first_sq rule). Software attachment
       * and resource commands do not advance the hardware prefixes.
       * Every dispatch of a G18G split prepass went out as its own
       * submission above, and naming one here would be a barrier on a
       * command this submission does not contain.
       */
      const bool compute_here =
         compute && !split_compute && !m5_split_prepass && compute_commands;
      struct drm_asahi_cmd_header header = agx_cmd_header(
         false, compute_here ? DRM_ASAHI_BARRIER_NONE : vdm_barrier,
         compute_here ? compute_commands : cdm_barrier);
      if (batch->g18.scratch) {
         /* The complete render command (prior and ray-query fields zero =
          * absent) plus the suffix; see DRM_ASAHI_RENDER_G18_RESOURCES. */
         struct drm_asahi_cmd_render_g18 extended = {
            .legacy.legacy.legacy = *render,
            .resources = batch->g18.resources,
         };
         STATIC_ASSERT(offsetof(struct drm_asahi_cmd_render_g18, resources) ==
                       sizeof(struct drm_asahi_cmd_render_with_ray_query));
         extended.legacy.legacy.legacy.flags |= DRM_ASAHI_RENDER_G18_RESOURCES;
         extended.resources.version = 1;
         extended.resources.flags = 3;
         header.size = sizeof(extended);
         util_dynarray_append(&cmdbuf, header);
         util_dynarray_append(&cmdbuf, extended);
      } else {
         agx_append_render_command(
            dev, batch, &cmdbuf, render, header,
            !compute && !in_sync_count && !ctx->sib.anchored, NULL, 0);
      }
   }

   struct drm_asahi_submit submit = {
      .flags = 0,
      .queue_id = ctx->sib.id[sib_target],
      .in_sync_count = in_sync_count,
      .out_sync_count = out_sync_count,
      .syncs = (uint64_t)(uintptr_t)(in_sync_count ? syncs : out_syncs),
      .cmdbuf = (uint64_t)(uintptr_t)(cmdbuf.data),
      .cmdbuf_size = cmdbuf.size,
   };

   if (unlikely(dev->debug & AGX_DBG_PERF))
      ctx->submit_perf.submits++;
   if (dev->debug & AGX_DBG_FAULTTRACE) {
      util_dynarray_append_array(&batch->faulttrace_cmdbuf, uint8_t,
                                 cmdbuf.data, cmdbuf.size);
      batch->faulttrace_seqid = seqid;
   }
   int ret = agx_submit_ioctl(ctx, &submit, &virt, compute_syncobj);
   if (unlikely((dev->debug & AGX_DBG_PERF) && ret))
      ctx->submit_perf.failures++;
   const int submit_errno =
      ret < -1 ? -ret : (ret ? (errno ? errno : EIO) : 0);

   u_rwlock_rdunlock(&screen->destroy_lock);

   if (!ret && (dev->debug & AGX_DBG_ASYNCTRACE))
      agx_cmdtrace_dump_cmdbuf(dev, batch, &cmdbuf, "accepted-current",
                               seqid, 0);

   if (ret) {
      if (compute && !split_compute && !(m5_split_prepass && render)) {
         fprintf(stderr, "DRM_IOCTL_ASAHI_SUBMIT compute failed: %s\n",
                 strerror(submit_errno));
      }

      if (render) {
         struct drm_asahi_cmd_render *c = render;
         fprintf(
            stderr,
            "DRM_IOCTL_ASAHI_SUBMIT render failed: %s (%dx%d tile %dx%d layers %d samples %d)\n",
            strerror(submit_errno),
            c->width_px, c->height_px, c->utile_width_px, c->utile_height_px,
            c->layers, c->samples);
      }

      /* Unlike `trace`, faulttrace does not wait after or decode successful
       * submissions, so it preserves the compositor's queue chronology. BO
       * tracking was armed at device open and each submitted batch retained
       * its small DRM command wrapper. A wait-queue-timeline failure is
       * observed by the current (rejected) submit but was caused by an earlier
       * in-flight submit, so decode those candidates before the observer. */
      if (dev->debug & AGX_DBG_FAULTTRACE) {
         unsigned i;
         foreach_submitted(ctx, i) {
            struct agx_batch *candidate = &ctx->batches.slots[i];
            agx_cmdtrace_dump_cmdbuf(
               dev, candidate, &candidate->faulttrace_cmdbuf,
               "in-flight-prior", candidate->faulttrace_seqid, submit_errno);
         }

         agx_cmdtrace_dump_cmdbuf(dev, batch, &batch->faulttrace_cmdbuf,
                                  "rejected-current", seqid, submit_errno);
      } else if (dev->debug & AGX_DBG_ASYNCTRACE) {
         agx_cmdtrace_dump_cmdbuf(dev, batch, &cmdbuf, "rejected-current",
                                  seqid, submit_errno);
      }

      agx_retire_failed_submit(ctx, batch, syncs, shared_bos,
                               shared_bo_count, virt.extres, &cmdbuf,
                               submit_errno, compute_syncobj, submit_syncobj,
                               anchor_point);
      return;
   }

   /* Successful enqueue retains the fences in the kernel. */
   if (compute_syncobj)
      drmSyncobjDestroy(dev->fd, compute_syncobj);

   if (anchor_point)
      ctx->sib.anchor_point = anchor_point;

   /* Work on the context's own queue after this batch is ordered after it,
    * and through it after the sibling work it waited for. */
   if (sib_waited && ctx->sib.pending_point == sib_waited)
      ctx->sib.pending_point = 0;

   if (sib_target) {
      batch_debug(batch, "Ran on sibling queue %u at point %" PRIu64,
                  sib_target, anchor_point);
      ctx->sib.pending_point = anchor_point;
   }

   /* Add the screen point held back above. Failing that, finish the batch on
    * the CPU and keep the older point: later work is ordered after it anyway. */
   bool point_published = true;
   if (late_point && drmSyncobjTransfer(dev->fd, screen->flush_syncobj, seqid,
                                        batch->syncobj, 0, 0)) {
      agx_msg("timeline point transfer failed; waiting for the batch\n");
      int wait_ret = agx_syncobj_wait_retry(dev->fd, &batch->syncobj, 1,
                                            INT64_MAX,
                                            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                            NULL);
      if (wait_ret) {
         agx_msg("timeline transfer fallback wait failed: %s\n",
                 strerror(agx_drm_error(wait_ret)));
         agx_batch_mark_context_fault(ctx);
      }
      point_published = false;
   }

   /* Now stash our batch fence into any shared BOs. */
   if (shared_bo_count) {
      /* Convert our handle to a sync file */
      int out_sync_fd = -1;
      int ret = drmSyncobjExportSyncFile(dev->fd, batch->syncobj, &out_sync_fd);
      bool transfer_failed = ret || out_sync_fd < 0;

      for (unsigned i = 0; i < shared_bo_count; i++) {
         batch_debug(batch, "Signals shared BO @ 0x%" PRIx64 " (%s)",
                     shared_bos[i].bo->va->addr,
                     shared_bos[i].written ? "w" : "r");

         /* Recycle the pooled in_sync handle we just submitted. */
         if (shared_bos[i].in_syncobj) {
            agx_recycle_submit_syncobj(screen, shared_bos[i].in_syncobj);
            shared_bos[i].in_syncobj = 0;
         }

         /* And then import the out_sync sync file into it */
         if (out_sync_fd >= 0 &&
             agx_import_shared_sync_file(shared_bos[i].bo, out_sync_fd,
                                         shared_bos[i].written))
            transfer_failed = true;
      }

      if (out_sync_fd >= 0)
         close(out_sync_fd);

      /* Once submitted, a missing implicit release fence cannot be repaired
       * by dropping the batch. Wait for completion before returning so every
       * dma-buf is safe for its next owner even when sync-file transfer runs
       * out of kernel resources. */
      if (transfer_failed) {
         ret = agx_syncobj_wait_retry(dev->fd, &batch->syncobj, 1, INT64_MAX,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
         if (ret) {
            agx_msg("shared BO release-fence fallback wait failed: %s\n",
                    strerror(agx_drm_error(ret)));
            agx_batch_mark_context_fault(ctx);
         }
      }
   }

   /* Record the syncobj on each BO we write, so it can be added post-facto as a
    * fence if the BO is exported later...
    */
   AGX_BATCH_FOREACH_BO(batch, entry) {
      struct agx_bo *bo = *entry;
      struct agx_batch *writer = agx_writer_get(ctx, bo->handle);

      if (!writer)
         continue;

      /* Skip BOs that are written by submitted batches, they're not ours */
      if (agx_batch_is_submitted(writer))
         continue;

      /* But any BOs written by active batches are ours */
      if (unlikely(writer != batch) && agx_chip_m5_paths(dev->chip)) {
         mesa_loge("aurora: batch %u lists BO %u (%s, %zu bytes @ 0x%" PRIx64
                   ") whose active writer is batch %u",
                   agx_batch_idx(batch), bo->handle,
                   bo->label ? bo->label : "unlabelled", bo->size,
                   bo->va->addr, agx_batch_idx(writer));
      }
      assert(writer == batch && "exclusive writer");
      p_atomic_set(&bo->writer, agx_bo_writer(ctx->queue_id, batch->syncobj));
      batch_debug(batch, "Writes to BO @ 0x%" PRIx64, bo->va->addr);
   }

   free(syncs);
   free(shared_bos);

   if (dev->debug & (AGX_DBG_TRACE | AGX_DBG_SYNC | AGX_DBG_SCRATCH)) {
      if (dev->debug & AGX_DBG_TRACE) {
         agxdecode_drm_cmdbuf(dev->agxdecode, &dev->params, &cmdbuf, true);
         agxdecode_next_frame();
      }

      /* Wait so we can get errors reported back */
      int ret = agx_syncobj_wait_retry(dev->fd, &batch->syncobj, 1, INT64_MAX,
                                       0, NULL);
      if (ret)
         agx_msg("sync batch wait failed: %s\n", strerror(agx_drm_error(ret)));

      agx_batch_print_stats(dev, batch);

      if (dev->debug & AGX_DBG_SCRATCH) {
         if (compute) {
            fprintf(stderr, "CS scratch:\n");
            agx_scratch_debug_post(&ctx->scratch_cs);
         }
         if (render) {
            fprintf(stderr, "VS scratch:\n");
            agx_scratch_debug_post(&ctx->scratch_vs);
            fprintf(stderr, "FS scratch:\n");
            agx_scratch_debug_post(&ctx->scratch_fs);
         }
      }
   }

   util_dynarray_fini(&cmdbuf);
   batch->submitted_has_cdm = compute != NULL;
   batch->submitted_has_vdm = render != NULL;
   batch->barrier_untracked = agx_batch_untracked(batch);
   batch->submit_seq = seqid;
   batch->waited_flush_seqid = wait_seqid;
   batch->waited_flush_gen = wait_gen;
   agx_batch_mark_submitted(batch);

   agx_publish_batch_query_state(ctx, batch, false);

   free(virt.extres);

   /* Record the last syncobj for fence creation */
   ctx->syncobj = batch->syncobj;
   if (ctx->last_submit_fence)
      agx_recycle_submit_syncobj(screen, ctx->last_submit_fence);
   ctx->last_submit_fence = submit_syncobj;
   ctx->last_submit_batch = batch;
   ctx->last_submit_complete = false;

   /* Update the last seqid in the context (must only happen if the submit
    * succeeded, otherwise the timeline point would not be valid).
    */
   if (point_published)
      ctx->flush_last_seqid = seqid;

   if (ctx->batch == batch)
      ctx->batch = NULL;

   /* Reap all already-completed batches so retired encoders, pools, and BO
    * references return to the BO cache promptly without accumulating. */
   agx_reap_completed_batches(ctx);
}

static void
agx_retire_failed_pending(struct agx_context *ctx,
                          struct agx_pending_batch *entries, unsigned count,
                          struct drm_asahi_sync *syncs,
                          struct agx_shared_bo_sync *shared_bos,
                          unsigned shared_bo_count, void *extres,
                          struct util_dynarray *cmdbuf, int error,
                          uint32_t error_syncobj)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   for (unsigned i = 0; i < shared_bo_count; ++i) {
      if (shared_bos[i].in_syncobj)
         agx_recycle_submit_syncobj(screen, shared_bos[i].in_syncobj);
   }

   free(syncs);
   free(shared_bos);
   free(extres);
   util_dynarray_fini(cmdbuf);

   const bool refused = (error == 524);
   const bool g17 = agx_m5_render_resources(dev);
   const bool g17_refused = g17 && error == EINVAL;
   const bool untouched = agx_submit_refused_untouched(dev, error);
   const bool too_big = agx_submit_refused_too_big(ctx, error, 0);
   const bool complete =
      refused || agx_wait_failed_submit(dev, error_syncobj, false);

   for (unsigned k = 0; k < count; ++k) {
      struct agx_batch *batch = entries[k].batch;
      if (ctx->batch == batch)
         ctx->batch = NULL;
      agx_batch_mark_submitted(batch);

      if (complete) {
         if ((g17 && (refused || g17_refused)) || untouched || too_big)
            drmSyncobjSignal(dev->fd, &batch->syncobj, 1);
         agx_batch_cleanup(ctx, batch, false);
      } else {
         batch->submit_quarantined = true;
         if (k == 0)
            batch->failed_syncobjs[1] = error_syncobj;
         agx_publish_batch_query_state(ctx, batch, true);
      }
   }

   if (complete) {
      if (error_syncobj)
         drmSyncobjDestroy(dev->fd, error_syncobj);
   } else {
      ctx->submit_quarantined = true;
      p_atomic_set(&agx_screen(ctx->base.screen)->submit_quarantined, true);
      agx_msg("submit completion unknown; quarantining context resources\n");
   }

   if (untouched && complete) {
      mesa_loge("aurora: the kernel refused %u batches twice (%s); their work "
                "is dropped, reporting unknown context reset",
                count, strerror(error));
      agx_context_mark_reset(ctx, PIPE_UNKNOWN_CONTEXT_RESET);
   } else if (too_big && complete) {
      mesa_loge("aurora: one of %u batches exceeds the GPU's limits (%s); their "
                "work is dropped, reporting unknown context reset",
                count, strerror(error));
      agx_context_mark_reset(ctx, PIPE_UNKNOWN_CONTEXT_RESET);
   } else if (!refused && !(g17_refused && complete)) {
      agx_batch_mark_context_fault(ctx);
   }

   errno = error;
}

void
agx_submit_pending(struct agx_context *ctx)
{
   if (!ctx->pending.batches.size)
      return;

   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   /* Detach the pending queue up front so cleanup or error paths see it empty. */
   struct util_dynarray pending = ctx->pending.batches;
   util_dynarray_init(&ctx->pending.batches, ctx);
   ctx->pending.hw_cmds = 0;

   struct agx_pending_batch *entries = pending.data;
   const unsigned count =
      util_dynarray_num_elements(&pending, struct agx_pending_batch);
   assert(count > 0);

   unsigned total_bo_count = 0;
   for (unsigned k = 0; k < count; ++k) {
      total_bo_count += util_dynarray_num_elements(
         &entries[k].batch->bo_list.list, struct agx_bo *);
   }

   const unsigned sync_capacity = total_bo_count + 2 + count + 2;
   unsigned in_sync_count = 0;
   unsigned shared_bo_count = 0;
   struct drm_asahi_sync *syncs = malloc(sync_capacity * sizeof(*syncs));
   struct agx_shared_bo_sync *shared_bos =
      malloc(MAX2(total_bo_count, 1) * sizeof(*shared_bos));
   struct util_dynarray cmdbuf = UTIL_DYNARRAY_INIT;

   const int queue_error = agx_context_queue(ctx);
   if (!syncs || !shared_bos || ctx->any_faults || queue_error) {
      agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos, 0, NULL,
                                &cmdbuf,
                                queue_error ? queue_error :
                                ctx->any_faults ? EIO : ENOMEM, 0);
      util_dynarray_fini(&pending);
      return;
   }

   const uint64_t wait_seqid = ctx->pending.wait_seqid;
   const uint64_t wait_gen = ctx->pending.wait_gen;
   struct agx_submit_virt virt = {.ring_idx = ctx->virt_ring_idx};

   uint64_t seqid = p_atomic_inc_return(&screen->flush_cur_seqid);
   assert(seqid > wait_seqid);

   u_rwlock_rdlock(&screen->destroy_lock);

   int merged_shared_in_fd = -1;
   for (unsigned k = 0; k < count; ++k) {
      struct agx_batch *batch = entries[k].batch;

      AGX_BATCH_FOREACH_BO(batch, entry) {
         struct agx_bo *bo = *entry;

         if (agx_bo_is_shared(bo)) {
            bool seen = false;
            for (unsigned s = 0; s < shared_bo_count; ++s) {
               if (shared_bos[s].bo == bo) {
                  seen = true;
                  break;
               }
            }
            if (seen)
               continue;

            const bool written = agx_pending_bo_is_written(entries, count, bo);
            batch_debug(batch, "Waits on shared BO @ 0x%" PRIx64 " (%s)",
                        bo->va->addr, written ? "rw" : "ro");

            uint32_t sync_handle = 0;
            if (!agx_collect_shared_bo_in_sync(screen, dev, bo, written,
                                               &merged_shared_in_fd,
                                               &sync_handle)) {
               const int sync_errno = errno ? errno : EIO;
               if (merged_shared_in_fd >= 0)
                  close(merged_shared_in_fd);
               u_rwlock_rdunlock(&screen->destroy_lock);
               agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos,
                                         shared_bo_count, virt.extres, &cmdbuf,
                                         sync_errno, 0);
               util_dynarray_fini(&pending);
               return;
            }

            if (sync_handle)
               agx_add_sync(syncs, &in_sync_count, sync_handle);

            shared_bos[shared_bo_count++] = (struct agx_shared_bo_sync){
               .bo = bo,
               .in_syncobj = sync_handle,
               .written = written,
            };
            if (dev->is_virtio)
               virt.extres_count++;
         } else {
            uint64_t writer = p_atomic_read_relaxed(&bo->writer);
            uint32_t queue_id = agx_bo_writer_queue(writer);
            if (writer && queue_id != ctx->queue_id) {
               batch_debug(batch,
                           "Waits on inter-context BO @ 0x%" PRIx64
                           " from queue %u",
                           bo->va->addr, queue_id);

               agx_add_sync_unique(syncs, &in_sync_count,
                                   agx_bo_writer_syncobj(writer));
            }
         }
      }
   }

   if (!agx_import_merged_shared_in_sync(screen, dev, &merged_shared_in_fd,
                                         syncs, &in_sync_count, shared_bos,
                                         shared_bo_count)) {
      const int sync_errno = errno ? errno : EIO;
      u_rwlock_rdunlock(&screen->destroy_lock);
      agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos,
                                shared_bo_count, virt.extres, &cmdbuf,
                                sync_errno, 0);
      util_dynarray_fini(&pending);
      return;
   }

   if (dev->is_virtio && virt.extres_count) {
      virt.extres =
         malloc(virt.extres_count * sizeof(struct asahi_ccmd_submit_res));
      if (!virt.extres) {
         u_rwlock_rdunlock(&screen->destroy_lock);
         agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos,
                                   shared_bo_count, NULL, &cmdbuf, ENOMEM, 0);
         util_dynarray_fini(&pending);
         return;
      }

      for (unsigned i = 0; i < virt.extres_count; i++) {
         virt.extres[i].res_id = shared_bos[i].bo->uapi_handle;
         virt.extres[i].flags = ASAHI_EXTRES_READ | ASAHI_EXTRES_WRITE;
      }
   }

   /* Explicit acquires drain the pending queue before being installed.
    * While one is outstanding, every new batch takes the direct path. */
   if (wait_seqid) {
      syncs[in_sync_count++] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = screen->flush_syncobj,
         .timeline_value = wait_seqid,
      };
   }

   uint32_t submit_syncobj = 0;
   int create_ret = agx_acquire_submit_syncobj(screen, &submit_syncobj);
   if (create_ret) {
      const int error = create_ret < -1 ? -create_ret : (errno ? errno : EIO);
      u_rwlock_rdunlock(&screen->destroy_lock);
      agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos,
                                shared_bo_count, virt.extres, &cmdbuf, error,
                                0);
      util_dynarray_fini(&pending);
      return;
   }

   const bool late_point = agx_m5_render_resources(dev);
   struct drm_asahi_sync *out_syncs = syncs + in_sync_count;
   const unsigned out_sync_count = count + (late_point ? 1 : 2);
   assert(in_sync_count + out_sync_count <= sync_capacity);

   for (unsigned k = 0; k < count; ++k) {
      out_syncs[k] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
         .handle = entries[k].batch->syncobj,
      };
   }

   if (!late_point) {
      out_syncs[count] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
         .handle = screen->flush_syncobj,
         .timeline_value = seqid,
      };
      out_syncs[count + 1] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
         .handle = submit_syncobj,
      };
   } else {
      out_syncs[count] = (struct drm_asahi_sync){
         .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
         .handle = submit_syncobj,
      };
   }

   /* Shared BOs whose dma-buf fences were already cleanly signaled (or waited
    * synchronously) leave in_sync_count == 0; local RAW/WAR/WAW hazards across
    * those BOs still go through agx_batch_conflicts() and vertex-stage shared
    * reads already set vtx_needs_*_barrier. */
   const bool untracked_submit = in_sync_count > 0;
   unsigned nr_vdm = 0, nr_cdm = 0;
   bool prev_frag_att = false;
   bool prev_m5_comp_res = false;
   unsigned mixed_batches = 0;

   for (unsigned k = 0; k < count; ++k) {
      struct agx_pending_batch *entry = &entries[k];
      struct agx_batch *batch = entry->batch;
      unsigned batch_compute_cmds = 0;

      entry->untracked |= untracked_submit || agx_batch_untracked(batch);
      uint16_t vdm, cdm;
      agx_batch_compute_barriers(ctx, batch, entry->untracked, entries, k, &vdm,
                                 &cdm);

      mixed_batches += entry->has_compute && entry->has_render;

      if (entry->has_compute) {
         if (agx_m5_render_resources(dev)) {
            batch_compute_cmds = agx_m5_compute_command_count(batch);
            ASSERTED bool encoded = agx_append_m5_compute_resources(
               dev, batch, &cmdbuf, prev_m5_comp_res);
            assert(encoded);
            prev_m5_comp_res = batch->m5_compute_programs.size > 0;
            agx_append_m5_compute_commands(
               batch, &entry->compute, 0, batch_compute_cmds,
               batch_compute_cmds, vdm, cdm, nr_cdm, &cmdbuf);
            nr_cdm += batch_compute_cmds;
         } else {
            struct drm_asahi_cmd_header header = agx_cmd_header(true, vdm, cdm);
            util_dynarray_append(&cmdbuf, header);
            util_dynarray_append(&cmdbuf, entry->compute);
            batch_compute_cmds = 1;
            nr_cdm += 1;
         }
      }

      if (entry->has_render) {
         const bool att_complete =
            agx_append_render_attachments(dev, batch, &cmdbuf, &prev_frag_att);

         if (agx_m5_render_resources(dev)) {
            ASSERTED bool encoded =
               agx_append_m5_render_resources(dev, batch, &cmdbuf);
            assert(encoded);
         }

         agx_apply_render_tracking_flags(dev, ctx, batch, &entry->render,
                                         att_complete);

         struct drm_asahi_cmd_header header = agx_cmd_header(
            false, batch_compute_cmds ? DRM_ASAHI_BARRIER_NONE : vdm,
            batch_compute_cmds ? nr_cdm : cdm);
         agx_append_render_command(dev, batch, &cmdbuf, &entry->render, header,
                                   !batch_compute_cmds && !in_sync_count,
                                   entries, k);
         nr_vdm += 1;
      }

      entry->vdm_end = nr_vdm;
      entry->cdm_end = nr_cdm;
   }

   if (unlikely(dev->debug & AGX_DBG_PERF)) {
      ctx->submit_perf.batches += count;
      ctx->submit_perf.mixed_batches += mixed_batches;
      ctx->submit_perf.submits++;
   }

   struct drm_asahi_submit submit = {
      .flags = 0,
      .queue_id = ctx->queue_id,
      .in_sync_count = in_sync_count,
      .out_sync_count = out_sync_count,
      .syncs = (uint64_t)(uintptr_t)syncs,
      .cmdbuf = (uint64_t)(uintptr_t)cmdbuf.data,
      .cmdbuf_size = cmdbuf.size,
   };

   int ret = agx_submit_ioctl(ctx, &submit, &virt, 0);
   if (unlikely((dev->debug & AGX_DBG_PERF) && ret))
      ctx->submit_perf.failures++;
   const int submit_errno =
      ret < -1 ? -ret : (ret ? (errno ? errno : EIO) : 0);

   u_rwlock_rdunlock(&screen->destroy_lock);

   if (ret) {
      fprintf(stderr,
              "DRM_IOCTL_ASAHI_SUBMIT coalesced (%u batches, %u renders, "
              "%u computes) failed: %s\n",
              count, nr_vdm, nr_cdm, strerror(submit_errno));
      agx_retire_failed_pending(ctx, entries, count, syncs, shared_bos,
                                shared_bo_count, virt.extres, &cmdbuf,
                                submit_errno, submit_syncobj);
      util_dynarray_fini(&pending);
      return;
   }

   struct agx_batch *last_batch = entries[count - 1].batch;
   bool point_published = true;
   if (late_point && drmSyncobjTransfer(dev->fd, screen->flush_syncobj, seqid,
                                        last_batch->syncobj, 0, 0)) {
      agx_msg("timeline point transfer failed; waiting for the batch\n");
      int wait_ret = agx_syncobj_wait_retry(dev->fd, &last_batch->syncobj, 1,
                                            INT64_MAX,
                                            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                            NULL);
      if (wait_ret) {
         agx_msg("timeline transfer fallback wait failed: %s\n",
                 strerror(agx_drm_error(wait_ret)));
         agx_batch_mark_context_fault(ctx);
      }
      point_published = false;
   }

   if (shared_bo_count) {
      int out_sync_fd = -1;
      int exp_ret =
         drmSyncobjExportSyncFile(dev->fd, last_batch->syncobj, &out_sync_fd);
      bool transfer_failed = exp_ret || out_sync_fd < 0;

      for (unsigned i = 0; i < shared_bo_count; i++) {
         if (shared_bos[i].in_syncobj) {
            agx_recycle_submit_syncobj(screen, shared_bos[i].in_syncobj);
            shared_bos[i].in_syncobj = 0;
         }

         if (out_sync_fd >= 0 &&
             agx_import_shared_sync_file(shared_bos[i].bo, out_sync_fd,
                                         shared_bos[i].written))
            transfer_failed = true;
      }

      if (out_sync_fd >= 0)
         close(out_sync_fd);

      if (transfer_failed) {
         int wait_ret = agx_syncobj_wait_retry(
            dev->fd, &last_batch->syncobj, 1, INT64_MAX,
            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
         if (wait_ret) {
            agx_msg("shared BO release-fence fallback wait failed: %s\n",
                    strerror(agx_drm_error(wait_ret)));
            agx_batch_mark_context_fault(ctx);
         }
      }
   }

   for (unsigned k = 0; k < count; ++k) {
      struct agx_batch *batch = entries[k].batch;
      util_dynarray_foreach(&batch->bo_list.written, struct agx_bo *, entry) {
         struct agx_bo *bo = *entry;
         p_atomic_set(&bo->writer, agx_bo_writer(ctx->queue_id, batch->syncobj));
         batch_debug(batch, "Writes to BO @ 0x%" PRIx64, bo->va->addr);
      }

      batch->submitted_has_cdm = entries[k].has_compute;
      batch->submitted_has_vdm = entries[k].has_render;
      batch->barrier_untracked = agx_batch_untracked(batch);
      batch->storage_only = entries[k].has_compute && !entries[k].has_render &&
                            !entries[k].untracked && agx_storage_only(dev, batch);
      batch->submit_seq = seqid;
      batch->waited_flush_seqid = wait_seqid;
      batch->waited_flush_gen = wait_gen;
      agx_batch_mark_submitted(batch);
      agx_publish_batch_query_state(ctx, batch, false);
      if (ctx->batch == batch)
         ctx->batch = NULL;
   }

   free(syncs);
   free(shared_bos);
   free(virt.extres);
   util_dynarray_fini(&cmdbuf);
   util_dynarray_fini(&pending);

   ctx->syncobj = last_batch->syncobj;
   if (ctx->last_submit_fence)
      agx_recycle_submit_syncobj(screen, ctx->last_submit_fence);
   ctx->last_submit_fence = submit_syncobj;
   ctx->last_submit_batch = last_batch;
   ctx->last_submit_complete = false;
   if (point_published)
      ctx->flush_last_seqid = seqid;

   agx_reap_completed_batches(ctx);
}

/* Return true if every shared dma-buf fd in @pfds has all fences relevant to
 * its requested access mode (POLLOUT = DMA_RESV_USAGE_READ / rw, POLLIN =
 * DMA_RESV_USAGE_WRITE / ro) already signaled. A non-blocking poll avoids
 * allocating sync_file fds while avoiding stalls on foreign fences visible at
 * queue time (any fence attached later is still exported and serialized at
 * submit time). */
static bool
agx_poll_shared_bos_ready(struct pollfd *pfds, unsigned count)
{
   int ret;
   do {
      ret = poll(pfds, count, 0);
   } while (ret < 0 && errno == EINTR);

   if (ret != (int)count)
      return false;

   for (unsigned i = 0; i < count; ++i) {
      if (!(pfds[i].revents & pfds[i].events) ||
          (pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)))
         return false;
   }

   return true;
}

static bool
agx_can_queue_batch(const struct agx_device *dev, const struct agx_batch *batch,
                    bool compute_only, bool *has_shared_out)
{
   const struct agx_context *ctx = batch->ctx;
   *has_shared_out = false;

   /* The anchor is allocated eagerly. Only a potential first sibling and
    * subsequent anchored work need direct submission, which drains pending
    * work before checking independence and publishing the anchor. */
   if (ctx->sib.anchored ||
       (ctx->sib.anchor && compute_only && agx_storage_only(dev, batch) &&
        batch->storage_min_threads >= AGX_SIBLING_COMPUTE_MIN_THREADS))
      return false;

   /* Don't apply an explicit acquire, unsignaled shared dma-buf, or foreign
    * writer's acquire to earlier passes. Recheck BO writers and dma-buf fences
    * under destroy_lock at submit in case they changed. */
   if (ctx->in_sync_fd >= 0)
      return false;

   if (dev->params.max_commands_per_submission < 2)
      return false;

   if (dev->debug & (AGX_DBG_TRACE | AGX_DBG_SYNC | AGX_DBG_SCRATCH |
                     AGX_DBG_FAULTTRACE | AGX_DBG_ASYNCTRACE))
      return false;

   if (agx_chip_m5_paths(dev->chip) && !agx_m5_render_resources(dev))
      return false;

   if (batch->g18.scratch)
      return false;

   struct pollfd shared_pfds[16];
   unsigned shared_pfd_count = 0;

   AGX_BATCH_FOREACH_BO(batch, entry) {
      struct agx_bo *bo = *entry;
      uint64_t writer = p_atomic_read(&bo->writer);
      if (writer && agx_bo_writer_queue(writer) != ctx->queue_id)
         return false;

      if (agx_bo_is_shared(bo)) {
         /* A shared batch closes its submission immediately so trailing
          * private passes cannot delay its dma-buf release fence. When nothing
          * is queued ahead of it, submit directly via agx_batch_submit() to
          * skip the queue-time poll() and preserve direct-path optimizations. */
         if (!ctx->pending.batches.size)
            return false;

         /* On virtio, guest poll() cannot observe host-side fences carried via
          * virt.extres, so keep shared batches isolated to avoid delaying
          * earlier private passes on an invisible host dependency. */
         if (dev->is_virtio || bo->prime_fd < 0)
            return false;

         *has_shared_out = true;

         const bool written = agx_batch_bo_is_written(batch, bo);
         shared_pfds[shared_pfd_count++] = (struct pollfd){
            .fd = bo->prime_fd,
            .events = written ? POLLOUT : POLLIN,
         };

         if (shared_pfd_count == ARRAY_SIZE(shared_pfds)) {
            if (!agx_poll_shared_bos_ready(shared_pfds, shared_pfd_count))
               return false;
            shared_pfd_count = 0;
         }
      }
   }

   if (shared_pfd_count &&
       !agx_poll_shared_bos_ready(shared_pfds, shared_pfd_count))
      return false;

   return true;
}

/* Keep short clear and post-processing runs together, but feed geometry
 * promptly and let completed batches retire before the frame ends. */
#define AGX_COALESCE_MAX_DRAWS 16
#define AGX_COALESCE_MAX_CMDS  24

void
agx_batch_queue_or_submit(struct agx_context *ctx, struct agx_batch *batch,
                          struct drm_asahi_cmd_compute *compute,
                          struct drm_asahi_cmd_render *render)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   bool has_shared = false;
   if (!agx_can_queue_batch(dev, batch, compute && !render, &has_shared)) {
      agx_batch_submit(ctx, batch, compute, render);
      return;
   }

   if (!agx_validate_batch_for_submit(ctx, batch, &compute, &render))
      return;

   const unsigned compute_cmds =
      !compute ? 0
      : agx_m5_render_resources(dev) ? agx_m5_compute_command_count(batch) : 1;
   const unsigned batch_cmds = compute_cmds + (render ? 1 : 0);
   const unsigned limit = dev->params.max_commands_per_submission;

   /* Batches whose own commands exceed the per-submission limit (e.g. M5
    * compute chunking) go through agx_batch_submit() directly. */
   if (batch_cmds > limit) {
      agx_batch_submit(ctx, batch, compute, render);
      return;
   }

   /* A foreign publication starts a new group. Keep even a late flush at
    * the same timeline point distinct by including its generation. */
   uint64_t wait_gen;
   uint64_t wait_seqid = agx_context_flush_wait_seqid(ctx, NULL, &wait_gen);
   if (ctx->pending.batches.size &&
       (ctx->pending.hw_cmds + batch_cmds > limit ||
        ctx->pending.wait_seqid != wait_seqid ||
        ctx->pending.wait_gen != wait_gen)) {
      agx_submit_pending(ctx);
      wait_seqid = agx_context_flush_wait_seqid(ctx, NULL, &wait_gen);
   }

   ctx->pending.wait_seqid = wait_seqid;
   ctx->pending.wait_gen = wait_gen;

   /* Bindings may change before the group is submitted. */
   if (ctx->global_buffers.size) {
      batch->barrier_untracked = true;
      agx_batch_require_vtx_barriers(batch);
   }

   struct agx_pending_batch entry = {
      .batch = batch,
      .has_compute = compute != NULL,
      .has_render = render != NULL,
      .untracked = agx_batch_untracked(batch),
      .barriers = agx_batch_effective_barriers(ctx, batch),
   };
   if (compute)
      entry.compute = *compute;
   if (render)
      entry.render = *render;

   util_dynarray_append(&ctx->pending.batches, entry);
   ctx->pending.hw_cmds += batch_cmds;

   if (ctx->batch == batch)
      ctx->batch = NULL;

   agx_batch_mark_queued(batch);

   /* Submit immediately after queueing a shared-BO batch so trailing private
    * passes cannot join the group and delay its dma-buf release fence. */
   if (has_shared ||
       batch->draws >= AGX_COALESCE_MAX_DRAWS ||
       ctx->pending.hw_cmds >= AGX_COALESCE_MAX_CMDS)
      agx_submit_pending(ctx);
}

bool
agx_poll_batch(struct agx_context *ctx, struct agx_batch *batch)
{
   /* Polling must never submit an active or queued batch. Once a submitted
    * batch has completed, retire it together with any coalesced siblings
    * sharing its submit_seq so callers do not pay redundant waits or fence
    * status checks. */
   if (agx_batch_is_active(batch) || agx_batch_is_queued(batch) ||
       batch->submit_quarantined)
      return false;

   if (!agx_batch_is_submitted(batch))
      return true;

   if (batch->exported_fence && p_atomic_read(&batch->exported_fence->signaled)) {
      agx_retire_batch_group(ctx, batch, true);
      return true;
   }

   struct agx_device *dev = agx_device(ctx->base.screen);
   int ret = agx_syncobj_wait_retry(dev->fd, &batch->syncobj, 1, 0, 0, NULL);
   if (ret)
      return false;

   agx_retire_batch_group(ctx, batch, true);
   return true;
}

void
agx_sync_batch(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   if (agx_batch_is_active(batch))
      agx_flush_batch(ctx, batch);

   if (agx_batch_is_queued(batch))
      agx_submit_pending(ctx);

   /* Empty batch case, already cleaned up */
   if (!agx_batch_is_submitted(batch))
      return;

   if (batch->submit_quarantined)
      return;

   if (batch->exported_fence && p_atomic_read(&batch->exported_fence->signaled)) {
      agx_retire_batch_group(ctx, batch, true);
      return;
   }

   assert(batch->syncobj);
   int ret =
      agx_syncobj_wait_retry(dev->fd, &batch->syncobj, 1, INT64_MAX, 0, NULL);
   if (ret) {
      agx_msg("batch sync wait failed (%s); quarantining context resources\n",
              strerror(agx_drm_error(ret)));
      batch->submit_quarantined = true;
      ctx->submit_quarantined = true;
      p_atomic_set(&agx_screen(ctx->base.screen)->submit_quarantined, true);
      agx_publish_batch_query_state(ctx, batch, true);
      agx_batch_mark_context_fault(ctx);
      return;
   }
   agx_retire_batch_group(ctx, batch, true);
}

void
agx_sync_batch_for_reason(struct agx_context *ctx, struct agx_batch *batch,
                          const char *reason)
{
   if (reason)
      perf_debug_ctx(ctx, "Syncing due to: %s\n", reason);

   agx_sync_batch(ctx, batch);
}

void
agx_sync_all(struct agx_context *ctx, const char *reason)
{
   if (reason)
      perf_debug_ctx(ctx, "Syncing all due to: %s\n", reason);

   unsigned idx;
   foreach_active(ctx, idx) {
      agx_flush_batch(ctx, &ctx->batches.slots[idx]);
   }

   agx_submit_pending(ctx);

   foreach_submitted(ctx, idx) {
      agx_sync_batch(ctx, &ctx->batches.slots[idx]);
   }
}

void
agx_batch_reset(struct agx_context *ctx, struct agx_batch *batch)
{
   batch_debug(batch, "RESET");

   assert(!batch->initialized);

   /* Reset an empty batch. Like submit, but does nothing. */
   agx_batch_mark_submitted(batch);

   if (ctx->batch == batch)
      ctx->batch = NULL;

   agx_batch_cleanup(ctx, batch, true);
}

/*
 * Timestamp queries record the time after all current work is finished,
 * which we handle as the time after all current batches finish (since we're a
 * tiler and would rather not split the batch). Attach to all active batches,
 * the tail of any queued submission, and any still-in-flight submitted batches
 * (e.g. after glFlush() or an EGL native-fence flush).
 */
void
agx_add_timestamp_end_query(struct agx_context *ctx, struct agx_query *q)
{
   unsigned idx;
   foreach_active(ctx, idx) {
      agx_batch_add_timestamp_query(&ctx->batches.slots[idx], q);
   }

   if (ctx->pending.batches.size) {
      struct agx_pending_batch *last =
         util_dynarray_top_ptr(&ctx->pending.batches, struct agx_pending_batch);
      agx_batch_add_timestamp_query(last->batch, q);

      if (__atomic_load_n(&ctx->timestamps, __ATOMIC_ACQUIRE)) {
         if (last->has_compute) {
            last->compute.ts.start.handle = ctx->timestamp_handle;
            last->compute.ts.end.handle = ctx->timestamp_handle;
            last->compute.ts.start.offset =
               agx_timestamp_offset(last->batch, comp_start);
            last->compute.ts.end.offset =
               agx_timestamp_offset(last->batch, comp_end);
            last->batch->has_cdm_end_ts = true;
         }
         if (last->has_render) {
            last->render.ts_vtx.start.handle = ctx->timestamp_handle;
            last->render.ts_frag.end.handle = ctx->timestamp_handle;
            last->render.ts_vtx.start.offset =
               agx_timestamp_offset(last->batch, vtx_start);
            last->render.ts_frag.end.offset =
               agx_timestamp_offset(last->batch, frag_end);
            last->batch->has_vdm_end_ts = true;
         }
      }
   }

   foreach_submitted(ctx, idx) {
      struct agx_batch *slot = &ctx->batches.slots[idx];
      if (slot->submit_quarantined)
         continue;
      agx_batch_add_submitted_timestamp_query(slot, q);
   }
}

/* Until compute overlap is active, keep read-only passes open across
 * shader barriers. Close them before recording the next shader store, even
 * to a different BO, so it cannot be merged into a pre-barrier reader. */
void
agx_flush_shader_readers(struct agx_context *ctx)
{
   ctx->pending_shader_readers = false;
   unsigned i;
   foreach_active(ctx, i) {
      struct agx_batch *batch = &ctx->batches.slots[i];
      if (batch->barrier_epoch < ctx->shader_barrier_epoch)
         agx_flush_batch_for_reason(ctx, batch, "Shader write after barrier");
   }
}

static bool
agx_batch_upgrade_cdm_barrier(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   /* Close any overlapping precomp sequence on M5/G18G so the next dispatch in
    * this batch receives an explicit firmware CDM barrier. */
   if (batch->cdm_dispatch.size) {
      util_dynarray_top_ptr(&batch->cdm_dispatch, struct agx_cdm_dispatch)
         ->overlap_end = true;
   }

   if (!agx_chip_native_agx3(dev->chip))
      return true;

   /* Already upgraded to a full memory-scoped visibility flush by an earlier
    * back-to-back memory_barrier(). */
   if (batch->cdm.bo && batch->cdm.current == batch->cdm_strong_barrier_end)
      return true;

   if (!batch->cdm.bo || batch->cdm.current != batch->cdm_barrier_end ||
       !agx_chip_has_record(dev->chip, AGX_RECORD_CDM_STANDALONE_FLUSH))
      return false;

   uint8_t *cdm_base = agx_bo_map(batch->cdm.bo);
   if (!cdm_base ||
       (size_t)(batch->cdm.current - cdm_base) < AGX3_CDM_BARRIER_SIZE)
      return false;

   const struct agx3_cdm_barrier_info strong = {
      .chip = dev->chip,
      .flags = 0x5,
      .wide_visibility = agx_chip_cdm_memory_scope_wide_vis(dev->chip),
      .flush_memory =
         agx_chip_has_record(dev->chip, AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY) &&
         agx3_cdm_barrier_flush_memory_flags(dev->chip, 0x5),
   };
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   if (!agx3_cdm_barrier_pack(&strong, packed))
      return false;

   /* Upgrade the trailing barrier in place rather than appending a second
    * adjacent barrier record, matching Apple's CDM emitter contract. */
   memcpy(batch->cdm.current - sizeof(packed), packed, sizeof(packed));
   batch->cdm_strong_barrier_end = batch->cdm.current;
   return true;
}

void
agx_memory_barrier(struct pipe_context *pctx, unsigned flags)
{
   struct agx_context *ctx = agx_context(pctx);
   agx_finish_late_resolve(ctx);

   const bool shader =
      flags & (PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   const bool order_accesses = ctx->sib.anchored && shader;
   const unsigned gfx_or_cmd_flags =
      PIPE_BARRIER_VERTEX_BUFFER | PIPE_BARRIER_INDEX_BUFFER |
      PIPE_BARRIER_FRAMEBUFFER | PIPE_BARRIER_INDIRECT_BUFFER |
      PIPE_BARRIER_STREAMOUT_BUFFER | PIPE_BARRIER_QUERY_BUFFER;

   unsigned i;
   foreach_active(ctx, i) {
      struct agx_batch *batch = &ctx->batches.slots[i];

      /* Keep the current compute batch open across compute-to-compute memory
       * barriers so consecutive dispatches (such as OpenCL kernels bracketed
       * by rusticl barriers) stay in a single CDM stream instead of flushing a
       * batch per dispatch. Flush instead when timer queries are attached or
       * active so per-pass GL_TIME_ELAPSED / GL_TIMESTAMP measurements stay
       * separated across the barrier. */
      if (!order_accesses && batch == ctx->batch && batch->incoherent_writes &&
          agx_batch_is_compute(batch) && !(flags & gfx_or_cmd_flags) &&
          !batch->timestamps.size && !ctx->time_elapsed &&
          agx_batch_upgrade_cdm_barrier(ctx, batch)) {
         batch->cdm_kept_barrier = true;
         continue;
      }

      if (order_accesses || batch->incoherent_writes)
         agx_flush_batch_for_reason(ctx, batch, "Memory barrier");
      else if (shader)
         ctx->pending_shader_readers = true;
   }

   /* Tracked BO barriers (SSBO, image, texture, FBO, VBO, IBO, UBO, indirect)
    * are already ordered per-BO by agx_batch_conflicts() for RAW/WAR/WAW
    * hazards. Only bump the global barrier sequence/epochs when untracked
    * domains, sibling contexts, or global buffers are active so disjoint
    * passes do not stall behind unrelated pre-barrier work. */
   const unsigned tracked_flags =
      PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_VERTEX_BUFFER |
      PIPE_BARRIER_INDEX_BUFFER | PIPE_BARRIER_CONSTANT_BUFFER |
      PIPE_BARRIER_INDIRECT_BUFFER | PIPE_BARRIER_TEXTURE |
      PIPE_BARRIER_IMAGE | PIPE_BARRIER_FRAMEBUFFER |
      PIPE_BARRIER_UPDATE_BUFFER | PIPE_BARRIER_UPDATE_TEXTURE;
   const bool untracked_flags = (flags & ~tracked_flags) != 0;
   const bool global_order =
      untracked_flags || ctx->sib.anchored || ctx->global_buffers.size > 0;

   /* Preserve the epoch even if the very next dispatch starts the anchor. */
   ctx->memory_barrier_epoch++;
   if (shader)
      ctx->shader_barrier_epoch = ctx->memory_barrier_epoch;
   if (global_order) {
      ctx->global_memory_barrier_epoch = ctx->memory_barrier_epoch;
      if (shader)
         ctx->global_shader_barrier_epoch = ctx->memory_barrier_epoch;
      ctx->batches.barrier_seqnum = ctx->batches.seqnum;
   }
}
