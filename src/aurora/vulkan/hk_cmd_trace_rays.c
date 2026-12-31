/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdTraceRaysKHR and its indirect forms.
 *
 * Every form publishes the same record, VkTraceRaysIndirectCommand2KHR, and
 * dispatches the pipeline's kernels with the record's address in the compute
 * root descriptor table.  The direct form fills the record on the host; the
 * indirect forms let one GPU invocation fill in the launch size, because that
 * is the only part that is not known until the command executes.
 *
 * Elsewhere a pipeline is one megakernel; on G17P and M5 it has one kernel per
 * ray-generation group.  Which group a trace runs
 * is named by the raygen shader binding table record, and that record is
 * application memory whose contents are only required to be valid when the
 * command executes -- not when it is recorded.  So for a pipeline with several
 * raygen groups the selection is made on the GPU: a setup kernel reads the
 * record's group handle and publishes one VkDispatchIndirectCommand per kernel
 * (the real threadgroup count for the matching kernel, zero for the others),
 * and one indirect dispatch is recorded per kernel.  A single-raygen pipeline
 * needs no selection and keeps the previous direct dispatch.
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_frame_anatomy.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx3b_grid_helper_core.h"
#include "util/u_debug.h"
#include <inttypes.h>
#include <stdio.h>
#include "libagx_shaders.h"

static VkTraceRaysIndirectCommand2KHR
hk_trace_rays_record(const VkStridedDeviceAddressRegionKHR *raygen,
                     const VkStridedDeviceAddressRegionKHR *miss,
                     const VkStridedDeviceAddressRegionKHR *hit,
                     const VkStridedDeviceAddressRegionKHR *callable,
                     uint32_t width, uint32_t height, uint32_t depth)
{
   return (VkTraceRaysIndirectCommand2KHR){
      .raygenShaderRecordAddress = raygen->deviceAddress,
      .raygenShaderRecordSize = raygen->size,

      .missShaderBindingTableAddress = miss->deviceAddress,
      .missShaderBindingTableSize = miss->size,
      .missShaderBindingTableStride = miss->stride,

      .hitShaderBindingTableAddress = hit->deviceAddress,
      .hitShaderBindingTableSize = hit->size,
      .hitShaderBindingTableStride = hit->stride,

      .callableShaderBindingTableAddress = callable->deviceAddress,
      .callableShaderBindingTableSize = callable->size,
      .callableShaderBindingTableStride = callable->stride,

      .width = width,
      .height = height,
      .depth = depth,
   };
}

static struct hk_ray_tracing_pipeline *
hk_bound_rt_pipeline(struct hk_cmd_buffer *cmd)
{
   struct hk_ray_tracing_pipeline *pipeline = cmd->rt.pipeline;
   /* Ray kernels bypass the graphics/compute shader bind hook; only escalate
    * to device-wide physical writes when a stage is not proven free of
    * physical pointer stores. */
   if (!pipeline || !pipeline->cover_no_physical_writes)
      hk_cover_note_physical_write(hk_cmd_buffer_device(cmd),
                                   HK_COVER_PHYS_TRACE_RAYS);

   if (pipeline == NULL ||
       (pipeline->shader == NULL && pipeline->kernel_count == 0)) {
      /* A pipeline library is never executable and a failed create returns
       * VK_NULL_HANDLE.  Recording a trace against either is application
       * error; report it rather than dispatching nothing silently. */
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return NULL;
   }

   return pipeline;
}

static size_t
hk_rt_global_stack_bytes_for_stride(uint32_t stride)
{
   if (!stride)
      return 0;

   const size_t slots = (size_t)HK_G18G_RT_GLOBAL_STACK_SLOTS;
   return ALIGN_POT(slots * stride, AIL_PAGESIZE);
}

static bool
hk_rt_prepare_global_stack_stride(struct hk_cmd_buffer *cmd, uint32_t stride,
                                  uint64_t *rt_stack_addr_out,
                                  uint32_t *replay_bytes_out)
{
   *rt_stack_addr_out = 0;
   *replay_bytes_out = 0;

   const size_t needed = hk_rt_global_stack_bytes_for_stride(stride);
   if (!needed)
      return true;

   /* Simultaneous-use recordings may execute concurrently with themselves on
    * separate queues or across overlapping submissions.  Isolate each launch
    * into its own sealed control stream and materialize a fresh submission-
    * owned stack BO at vkQueueSubmit() time. */
   if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) {
      if (needed > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      if (vk_command_buffer_has_error(&cmd->vk))
         return false;
      *replay_bytes_out = (uint32_t)needed;
      return true;
   }

   /* Non-simultaneous recordings cannot execute concurrently with themselves,
    * and launches within one G18G CDM stream are serialized by each launch's
    * inline strong barrier.  Allocate per control stream so neither separate
    * queues nor separate CDM streams within one command buffer share a stack. */
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return false;

   if (!cs->rt_global_stack_bo || cs->rt_global_stack_bo->size < needed) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct agx_bo *bo =
         agx_bo_create(&dev->dev, needed, AIL_PAGESIZE,
                       hk_device_gpu_only_bo_flags(dev), "RT global stack");
      if (!bo) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      hk_cmd_buffer_retain_bo(cmd, bo);
      agx_bo_unreference(&dev->dev, bo);
      if (vk_command_buffer_has_error(&cmd->vk))
         return false;
      cs->rt_global_stack_bo = bo;
   }

   *rt_stack_addr_out = cs->rt_global_stack_bo->va->addr;
   return true;
}

static bool
hk_rt_prepare_global_stack(struct hk_cmd_buffer *cmd,
                           const struct hk_ray_tracing_pipeline *pipeline,
                           uint64_t *rt_stack_addr_out,
                           uint32_t *replay_bytes_out)
{
   return hk_rt_prepare_global_stack_stride(cmd, pipeline->global_stack_stride,
                                            rt_stack_addr_out,
                                            replay_bytes_out);
}

/* The one kernel a trace dispatches without a GPU-side selection: the
 * megakernel, or the only per-raygen kernel of a G17P/M5 pipeline. */
static struct hk_api_shader *
hk_rt_single_kernel(const struct hk_ray_tracing_pipeline *pipeline)
{
   return pipeline->shader ? pipeline->shader : pipeline->kernels[0].shader;
}

enum hk_rt_rq_profile
hk_rt_pipeline_agx3b_rq_profile(const struct hk_ray_tracing_pipeline *pipeline)
{
   bool saw_compact = false;
   bool saw_candidate = false;
   for (uint32_t k = 0; k < pipeline->kernel_count; ++k) {
      const struct hk_api_shader *api = pipeline->kernels[k].shader;
      if (!api)
         continue;
      const unsigned num_variants = hk_api_num_variants(api);
      for (unsigned v = 0; v < num_variants; ++v) {
         const struct hk_shader *s = &api->variants[v];
         if (!s->b.info.uses_ray_traversal)
            continue;
         if (s->info.agx3b_gen1_rq_compact)
            saw_compact = true;
         else
            saw_candidate = true;
         if (saw_compact && saw_candidate)
            return HK_RT_RQ_PROFILE_MIXED;
      }
   }
   if (saw_compact)
      return HK_RT_RQ_PROFILE_COMPACT;
   if (saw_candidate)
      return HK_RT_RQ_PROFILE_CANDIDATE;
   return HK_RT_RQ_PROFILE_NONE;
}

static bool
hk_rt_pipeline_writes_images_for_cdm(
   const struct hk_cmd_buffer *cmd,
   const struct hk_ray_tracing_pipeline *pipeline)
{
   for (uint32_t k = 0; k < pipeline->kernel_count; ++k) {
      const struct hk_api_shader *api = pipeline->kernels[k].shader;
      if (!api)
         return true;
      const unsigned num_variants = hk_api_num_variants(api);
      for (unsigned v = 0; v < num_variants; ++v) {
         if (hk_agx3_shader_writes_images_for_cdm(cmd, &api->variants[v]))
            return true;
      }
   }
   return false;
}

static inline bool
hk_trace_rays_single_kick_supported(const struct agx_device *dev)
{
   const enum agx_chip chip = dev->chip;
   if (!agx_dev_cdm_returning_link(dev))
      return false;
   if (agx_chip_g17_m5(chip))
      return true;
   return (agx_chip_native_hal200(chip) || agx_dev_g15_spill_launch(dev)) &&
          agx3_cdm_barrier_flags_grounded(chip, 5);
}

/*
 * Single-kick form of the per-raygen selection, used on M5, HAL200/G16G, and
 * G15 with the HAL200-layout spill-carrying launch (agx_dev_g15_spill_launch()),
 * where the kernel runs a returning Stream Link (agx_dev_cdm_returning_link():
 * on G15 and G16G only drm/aurora does).
 * It is shaped like Metal's indirect command buffers: the host encodes each
 * kernel's direct launch as a template, one select invocation writes the chosen
 * launch into a slot, and the control stream reaches the slot through a
 * grounded strong CDM barrier (flags 5 / 0x60001560, followed on M5 by flags
 * 2 / 0x60000960) and a Stream Link with return, so the CDM sees exactly one
 * launch instead of K indirect ones. Returns false (and records nothing) if a
 * kernel could not be templated.
 */
static bool
hk_trace_rays_single_kick(struct hk_cmd_buffer *cmd,
                          struct hk_ray_tracing_pipeline *pipeline,
                          uint64_t record_addr, uint64_t record_dims_addr,
                          uint64_t dims_addr, uint64_t handles_addr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t count = pipeline->kernel_count;
   const unsigned T = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   if (T != 44)
      return false;

   enum hk_rt_rq_profile rq_profile = HK_RT_RQ_PROFILE_NONE;
   if (dev->gen1_native_rq) {
      rq_profile = hk_rt_pipeline_agx3b_rq_profile(pipeline);
      if (rq_profile == HK_RT_RQ_PROFILE_MIXED)
         return false;
   }

   struct agx_ptr templates = hk_pool_alloc(cmd, count * T, 64);
   struct agx_ptr slot = hk_pool_alloc_rt_launch(cmd);
   struct agx_ptr groups =
      hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
   if (!templates.cpu || !slot.cpu || !groups.cpu)
      return false;
   memset(templates.cpu, 0, count * T);
   memset(groups.cpu, 0, sizeof(VkDispatchIndirectCommand));

   /* On HAL200/G16G, switch to a compatible ray-query SCS profile stream once
    * before capturing any kernel so the capture loop can never split
    * cmd->current_cs.cs mid-way across kernels. */
   if (rq_profile != HK_RT_RQ_PROFILE_NONE) {
      struct hk_cs *rq_cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
      if (!rq_cs)
         return false;
      rq_cs = hk_cmd_buffer_agx3b_rq_profile_cs(
         cmd, &cmd->current_cs.cs, rq_cs, true,
         rq_profile == HK_RT_RQ_PROFILE_COMPACT);
      if (!rq_cs)
         return false;
   }

   /* Template every kernel first: this records no stream words, only each
    * kernel's IOTO program and resource profile. */
   bool ok = true;
   for (uint32_t k = 0; k < count && ok; ++k) {
      cmd->m5_rt_capture = (uint8_t *)templates.cpu + T * k;
      cmd->m5_rt_captured = false;
      hk_cmd_dispatch_rays(cmd, pipeline->kernels[k].shader, record_addr, 0,
                           groups.gpu, agx_3d(1, 1, 1));
      ok = cmd->m5_rt_captured;
   }
   cmd->m5_rt_capture = NULL;
   cmd->m5_rt_captured = false;
   if (!ok)
      return false;

   uint32_t *words = slot.cpu;
   memset(words, 0, HK_RT_LAUNCH_SLOT_B);
   words[0] = 0x60000000; /* the empty barrier slot Metal leads a record with */
   words[12] = 0x80000000; /* Stream Return */

   /* The strong tail of an M5 precompiled launch always has memory scope,
    * which is for the host and for memory reached through a second address.
    * The select launch writes the slot, the record and the group counts:
    * driver allocations that only this trace reads, at the address they were
    * written at. Launch it with a weak tail there and strengthen that below,
    * with memory scope only where every dependency takes it. */
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   const bool writes_images =
      hk_rt_pipeline_writes_images_for_cdm(cmd, pipeline);
   struct hk_cs *cs_pre = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs_pre)
      return true;
   /* Retroactively coalesce consecutive unbarriered AGX3B and M5 single-kick
    * traces: downgrade the previous select launch's strong tail to its chip
    * ordering record (0x60000160 on single-die, 0x60000170 on multi-die M5),
    * rewind past the previous returning Stream Links (and M5's 0x60000960
    * link barrier), emit the new select launch (which ends with one shared
    * strong flush covering all queued disjoint slots, with full memory scope
    * whenever required), then pack all returning Stream Links back to back. */
   const bool m5_can_coalesce = m5 && !HK_PERF(dev, FULLCDMBARRIER);
   /* Match hk_ensure_cs_has_space(0x2000)'s hk_cs_space_fits() threshold plus
    * the post-launch barrier + batched Stream Link tail so coalescing never
    * rolls over to a new chunk after downgrading rt_batch_tail and rewinding. */
   const size_t min_space =
      (m5 ? 0x2000u : 0x200u) + HK_CS_SPACE_PADDING + AGX_CDM_STREAM_LINK_LENGTH +
      0x40u + (size_t)(cs_pre->rt_batch_count + 1u) * AGX3_CDM_STREAM_LINK_SIZE;
   const bool coalesce =
      (m5_can_coalesce ||
       (!m5 && !hk_cmd_alias_scope(cmd) && !HK_PERF(dev, FULLCDMBARRIER))) &&
      cs_pre == cmd->current_cs.cs &&
      cs_pre->rt_batch_count > 0 &&
      cs_pre->rt_batch_count < ARRAY_SIZE(cs_pre->rt_batch_slots) &&
      cs_pre->current == cs_pre->rt_batch_end &&
      cs_pre->current != cs_pre->alias_pin &&
      cs_pre->rt_batch_links_start != cs_pre->alias_pin &&
      cs_pre->rt_batch_rq_profile == (uint8_t)rq_profile &&
      !cs_pre->pending_ssbo_barrier_end &&
      !cs_pre->pending_ssbo_image_flush &&
      !cs_pre->pending_image_write_flush &&
      !cs_pre->pending_gfx_visibility_flush &&
      !cs_pre->pending_xfer_visibility_flush &&
      !cs_pre->pending_att_flush &&
      !cs_pre->pending_memory_read_flush &&
      !cs_pre->has_unflushed_sparse_xfer_dst &&
      (size_t)((uint8_t *)cs_pre->end -
               (uint8_t *)cs_pre->rt_batch_links_start) >= min_space;
   if (coalesce) {
      const struct agx3_cdm_barrier_info weak_bar = {
         .chip = dev->dev.chip,
         .flags = 0,
         .flush_memory = agx_cdm_ordering_memory_scope(&dev->dev),
      };
      uint8_t weak_packed[AGX3_CDM_BARRIER_SIZE];
      if (agx3_cdm_barrier_pack(&weak_bar, weak_packed)) {
         memcpy(cs_pre->rt_batch_tail, weak_packed, sizeof(weak_packed));
         cs_pre->current = cs_pre->rt_batch_links_start;
         if (m5 && cs_pre->stats.flushes)
            cs_pre->stats.flushes--;
         cs_pre->strong_flush_end = NULL;
         cs_pre->memory_flush_end = NULL;
         cs_pre->weak_barrier_end = NULL;
         cs_pre->link_weak_end = NULL;
         cs_pre->link_tail = NULL;
         cs_pre->link_template_tails = NULL;
         cs_pre->link_template_count = 0;
         cs_pre->app_dispatch_end = NULL;
         cs_pre->overlap_precomp_end = NULL;
      } else {
         cs_pre->rt_batch_end = NULL;
         cs_pre->rt_batch_count = 0;
         cs_pre->rt_batch_memory_scope = false;
      }
   }
   const bool coalescing = coalesce && cs_pre->rt_batch_count > 0;
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_trace_rays_select_launch(cmd, agx_1d(1),
                                   m5 ? AGX_BARRIER_NONE : AGX_BARRIER_ALL,
                                   record_addr, record_dims_addr, groups.gpu,
                                   dims_addr, handles_addr, templates.gpu,
                                   slot.gpu, count);
   cmd->state.xfer_global_store_recording = was_xfer;

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return true;
   assert(!coalescing || cs == cs_pre);
   cs->sync.reads_images = true;
   cs->sync.writes_images = true;
   hk_cs_note_bda_access(cmd, cs, true);
   const unsigned batch_n = coalescing ? cs->rt_batch_count + 1u : 1u;
   hk_ensure_cs_has_space(cmd, cs,
                          0x40u + batch_n * AGX3_CDM_STREAM_LINK_SIZE);
   const bool flush_mem =
      hk_cmd_alias_scope(cmd) || (coalescing && cs->rt_batch_memory_scope);
   if (m5)
      hk_cdm_visibility_flush(dev, cs, flush_mem);
   const bool flush_had_memory_scope =
      cs->strong_flush_end == cs->current &&
      cs->memory_flush_end == cs->current;
   /* On HAL200/G16G, the select precomp with AGX_BARRIER_ALL already terminates
    * with an inline flags=5 strong tail (0x60001560, tracked by
    * cs->strong_flush_end == cs->current); avoid emitting two strong barriers
    * back to back before the Stream Link. */
   const bool need_barrier = m5 || cs->strong_flush_end != cs->current;
   /* The strong barrier that will precede the link: the one written below,
    * or the tail of the select launch (M5's link barrier is not a flush). */
   uint32_t *link_tail =
      need_barrier && !m5 ? cs->current
      : cs->strong_flush_end == cs->current
         ? (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE)
         : NULL;
   uint8_t *out = (uint8_t *)cs->current;
   size_t written = 0;
   if (need_barrier) {
      const struct agx3_cdm_barrier_info barrier = {
         .chip = dev->dev.chip,
         /* 0x60000960 on M5; grounded strong barrier 0x60001560 on HAL200/G16G. */
         .flags = m5 ? 2 : 5,
      };
      if (!agx3_cdm_barrier_pack(&barrier, out)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return true;
      }
      written += AGX3_CDM_BARRIER_SIZE;
   }
   if (coalescing) {
      cs->rt_batch_slots[cs->rt_batch_count++] = slot.gpu;
      cs->rt_batch_writes_images |= writes_images;
   } else {
      cs->rt_batch_slots[0] = slot.gpu;
      cs->rt_batch_count = 1;
      cs->rt_batch_rq_profile = (uint8_t)rq_profile;
      cs->rt_batch_writes_images = writes_images;
   }
   for (unsigned s = 0; s < cs->rt_batch_count; ++s) {
      const struct agx3_cdm_stream_link_info link = {
         .chip = dev->dev.chip,
         .target = cs->rt_batch_slots[s],
         .with_return = true,
      };
      if (!agx3_cdm_stream_link_pack(&link, out + written)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return true;
      }
      written += AGX3_CDM_STREAM_LINK_SIZE;
   }
   cs->current = (uint32_t *)(out + written);
   cs->strong_flush_end = NULL;
   cs->memory_flush_end = NULL;
   /* The launch in the slot ends in its template's weak tail, so a buffer-only
    * barrier needs no more than it does after an ordinary launch. When
    * multiple single-kick links are batched, leave link_weak_end cleared so
    * any subsequent barrier explicitly covers every batched trace. */
   if (cs->rt_batch_count == 1) {
      cs->link_weak_end = link_tail ? cs->current : NULL;
      cs->link_tail = link_tail;
      cs->link_template_tails =
         (uint32_t *)((uint8_t *)templates.cpu + T - AGX3_CDM_BARRIER_SIZE);
      cs->link_template_count = count;
   } else {
      cs->link_weak_end = NULL;
      cs->link_tail = NULL;
      cs->link_template_tails = NULL;
      cs->link_template_count = 0;
   }
   uint32_t *links_start =
      link_tail ? (uint32_t *)((uint8_t *)link_tail + AGX3_CDM_BARRIER_SIZE)
                : NULL;
   if (link_tail && links_start != cs->alias_pin && cs == cmd->current_cs.cs &&
       !HK_PERF(dev, FULLCDMBARRIER) &&
       (m5 || !hk_cmd_alias_scope(cmd))) {
      cs->rt_batch_end = cs->current;
      cs->rt_batch_links_start = links_start;
      cs->rt_batch_tail = link_tail;
      cs->rt_batch_memory_scope =
         (coalescing && cs->rt_batch_memory_scope) || flush_had_memory_scope;
   } else {
      cs->rt_batch_end = NULL;
      cs->rt_batch_count = 0;
      cs->rt_batch_memory_scope = false;
   }
   /* The select launch's strong tail cleared cdm_stream_has_images before the
    * returning Stream Link executes the raygen kernel; restore it when any
    * kernel variant can write images so a later SSBO-only barrier still flushes
    * raygen PBE writes, while pure-SSBO RT pipelines keep weak CDM barriers. */
   if (cs == cmd->current_cs.cs && cs->rt_batch_writes_images) {
      hk_cdm_note_image_write(cmd, cs, true);
   }
   /* Likewise, the select launch's strong tail on G15 (or a deferred
    * memory-scoped flush before the link on M5) clears may_write_ro_shadow_buf
    * before the returning Stream Link runs the raygen kernel; restore it so
    * later indirect-dispatch prep, events, and stream tails flush it. */
   cs->may_write_ro_shadow_buf = true;
   cs->calls_stream = true;
   cs->stats.cmds++;
   if (unlikely(dev->frame_anatomy))
      hk_frame_anatomy_note_m5_rt(cs, true, false, 0);
   return true;
}

static enum agx_barrier
hk_trace_rays_setup_barrier(struct hk_cmd_buffer *cmd, bool indirect_consumer)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_chip chip = dev->dev.chip;

   if (hk_cmd_alias_scope(cmd) || HK_PERF(dev, FULLCDMBARRIER))
      return AGX_BARRIER_ALL;

   if (indirect_consumer) {
      /* Single-die AGX3B/AGX3C chips read Mode-1 indirect group counts (or
       * legacy G15 grid-helper global loads) coherently under the weak
       * 0x60000160 CDM barrier, except G15 with native Mode-1 GROUPS_MODE
       * where direct CDM fetch requires the wide-visibility flush. */
      const bool g15_native_groups =
         agx_chip_indirect_geometry_flush(chip) &&
         agx_dev_native_indirect_groups(&dev->dev);
      return agx_chip_cdm_indirect_arg_weak(chip) && !g15_native_groups
                ? AGX_BARRIER_NONE
                : AGX_BARRIER_ALL;
   }

   if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
      return AGX_BARRIER_ALL;

   return agx_chip_cdm_pure_ssbo_weak(chip) ? AGX_BARRIER_NONE
                                            : AGX_BARRIER_ALL;
}

/*
 * Publish the per-kernel threadgroup counts from the GPU and record one
 * indirect dispatch per kernel.  `record_addr` is the record the kernels will
 * read; `dims_addr` is where the three launch dimensions live right now;
 * `record_dims_addr` is where they must be copied to, or zero when the record
 * already contains them.
 *
 * Where hk_trace_rays_single_kick_supported() allows it, this is done in a
 * single kick (hk_trace_rays_single_kick()); the indirect dispatches remain for
 * the other devices, among them G15 and G16G on drm/asahi, and for a pipeline
 * whose kernels could not be templated.
 */
static void
hk_trace_rays_select_and_dispatch(struct hk_cmd_buffer *cmd,
                                  struct hk_ray_tracing_pipeline *pipeline,
                                  uint64_t record_addr,
                                  uint64_t record_dims_addr,
                                  uint64_t dims_addr)
{
   const uint32_t count = pipeline->kernel_count;

   uint32_t handles[count];
   for (uint32_t k = 0; k < count; ++k)
      handles[k] = pipeline->kernels[k].raygen_handle_index;

   const uint64_t handles_addr =
      hk_pool_upload(cmd, handles, sizeof(handles), 4);
   if (!handles_addr)
      return;

   if (hk_trace_rays_single_kick_supported(&hk_cmd_buffer_device(cmd)->dev) &&
       hk_trace_rays_single_kick(cmd, pipeline, record_addr, record_dims_addr,
                                 dims_addr, handles_addr))
      return;

   const uint64_t groups_addr =
      hk_pool_alloc(cmd, count * sizeof(VkDispatchIndirectCommand), 8).gpu;
   if (!groups_addr)
      return;

   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_trace_rays_select_setup(cmd, agx_1d(1),
                                  hk_trace_rays_setup_barrier(cmd, true),
                                  record_addr, record_dims_addr, groups_addr,
                                  dims_addr, handles_addr, count);
   cmd->state.xfer_global_store_recording = was_xfer;
   if (cmd->current_cs.cs)
      hk_cs_note_bda_access(cmd, cmd->current_cs.cs, false);

   /* Exactly one kernel gets threadgroups; the others are empty dispatches. */
   for (uint32_t k = 0; k < count; ++k) {
      const uint64_t group_count_addr =
         groups_addr + k * sizeof(VkDispatchIndirectCommand);

      hk_cmd_dispatch_rays(cmd, pipeline->kernels[k].shader, record_addr, 0,
                           group_count_addr,
                           agx_grid_indirect(group_count_addr));
   }
}

/*
 * Multi-raygen G18G pipeline where at least one kernel uses the device-global
 * RT stack (stride > 0).  TPS-backed kernels still select on the GPU via
 * libagx_trace_rays_select_setup(); global-stack kernels are direct-dispatched
 * with the bounded grid and retire immediately on a raygen handle mismatch
 * before entering their grid-stride loop or touching stack memory.
 */
static void
hk_trace_rays_dispatch_multi_global_stack(
   struct hk_cmd_buffer *cmd, struct hk_ray_tracing_pipeline *pipeline,
   uint64_t record_addr, uint64_t record_dims_addr, uint64_t dims_addr,
   uint32_t direct_groups_x)
{
   const uint32_t count = pipeline->kernel_count;
   uint32_t tps_idx[count];
   uint32_t tps_handles[count];
   uint32_t gs_idx[count];
   uint32_t gs_strides[count];
   uint32_t tps_count = 0, gs_count = 0;

   for (uint32_t k = 0; k < count; ++k) {
      const uint32_t stride = pipeline->kernels[k].global_stack_stride;
      if (stride) {
         gs_idx[gs_count] = k;
         gs_strides[gs_count] = stride;
         gs_count++;
      } else {
         tps_idx[tps_count] = k;
         tps_handles[tps_count] = pipeline->kernels[k].raygen_handle_index;
         tps_count++;
      }
   }

   /* Synthetic pipeline with only pipeline->global_stack_stride set. */
   if (gs_count == 0) {
      tps_count = 0;
      for (uint32_t k = 0; k < count; ++k) {
         gs_idx[k] = k;
         gs_strides[k] = pipeline->global_stack_stride;
      }
      gs_count = count;
   }

   if (tps_count > 0) {
      const uint64_t handles_addr =
         hk_pool_upload(cmd, tps_handles, tps_count * sizeof(tps_handles[0]), 4);
      const uint64_t groups_addr =
         hk_pool_alloc(cmd, tps_count * sizeof(VkDispatchIndirectCommand), 8).gpu;
      if (!handles_addr || !groups_addr)
         return;

      const bool was_xfer = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      libagx_trace_rays_select_setup(cmd, agx_1d(1),
                                     hk_trace_rays_setup_barrier(cmd, true),
                                     record_addr, record_dims_addr, groups_addr,
                                     dims_addr, handles_addr, tps_count);
      cmd->state.xfer_global_store_recording = was_xfer;
      if (cmd->current_cs.cs)
         hk_cs_note_bda_access(cmd, cmd->current_cs.cs, false);

      for (uint32_t j = 0; j < tps_count; ++j) {
         const uint64_t group_count_addr =
            groups_addr + j * sizeof(VkDispatchIndirectCommand);
         hk_cmd_dispatch_rays(cmd, pipeline->kernels[tps_idx[j]].shader,
                              record_addr, 0, group_count_addr,
                              agx_grid_indirect(group_count_addr));
      }
   } else if (!direct_groups_x) {
      const uint64_t group_count_addr =
         hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8).gpu;
      if (!group_count_addr)
         return;

      const bool was_xfer = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      libagx_trace_rays_indirect_setup(cmd, agx_1d(1),
                                       hk_trace_rays_setup_barrier(cmd, false),
                                       record_dims_addr, group_count_addr, 0,
                                       dims_addr);
      cmd->state.xfer_global_store_recording = was_xfer;
   }

   if ((cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
       (tps_count > 0 || !direct_groups_x))
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);

   const uint32_t gx =
      direct_groups_x ? direct_groups_x : HK_G18G_RT_GLOBAL_STACK_GROUPS;
   const VkDispatchIndirectCommand fixed_groups = {.x = gx, .y = 1, .z = 1};
   const uint64_t fixed_group_count_addr =
      hk_pool_upload(cmd, &fixed_groups, sizeof(fixed_groups), 8);
   if (!fixed_group_count_addr)
      return;

   const bool simultaneous =
      (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0;
   uint64_t shared_stack_addr = 0;
   uint32_t shared_replay_bytes = 0;
   if (!simultaneous &&
       !hk_rt_prepare_global_stack(cmd, pipeline, &shared_stack_addr,
                                   &shared_replay_bytes))
      return;

   for (uint32_t j = 0; j < gs_count; ++j) {
      uint64_t rt_stack_addr = shared_stack_addr;
      uint32_t replay_bytes = shared_replay_bytes;
      if (simultaneous &&
          !hk_rt_prepare_global_stack_stride(cmd, gs_strides[j], &rt_stack_addr,
                                             &replay_bytes))
         return;
      cmd->rt_stack_replay_size = replay_bytes;
      hk_cmd_dispatch_rays(cmd, pipeline->kernels[gs_idx[j]].shader,
                           record_addr, rt_stack_addr, fixed_group_count_addr,
                           agx_3d(gx, 1, 1));
      cmd->rt_stack_replay_size = 0;
   }
}

static void
hk_trace_rays_note_sbt_qcopy(
   struct hk_cmd_buffer *cmd,
   const VkStridedDeviceAddressRegionKHR *raygen,
   const VkStridedDeviceAddressRegionKHR *miss,
   const VkStridedDeviceAddressRegionKHR *hit,
   const VkStridedDeviceAddressRegionKHR *callable)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const VkStridedDeviceAddressRegionKHR *regions[] = {
      raygen, miss, hit, callable,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(regions); ++i) {
      if (regions[i] && regions[i]->size && regions[i]->deviceAddress)
         hk_device_memory_note_qcopy_gpu_bound_addr(dev,
                                                    regions[i]->deviceAddress);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysKHR(VkCommandBuffer commandBuffer,
                   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                   uint32_t width, uint32_t height, uint32_t depth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   hk_trace_rays_note_sbt_qcopy(cmd, pRaygenShaderBindingTable,
                                pMissShaderBindingTable,
                                pHitShaderBindingTable,
                                pCallableShaderBindingTable);

   if (width == 0 || height == 0 || depth == 0)
      return;

   const VkTraceRaysIndirectCommand2KHR record = hk_trace_rays_record(
      pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable, width, height,
      depth);

   const uint64_t record_addr =
      hk_pool_upload(cmd, &record, sizeof(record), 8);
   if (!record_addr)
      return;

   if (pipeline->kernel_count > 1) {
      if (pipeline->global_stack_stride) {
         const uint64_t total_rays = (uint64_t)width * height * depth;
         const uint64_t needed_groups =
            DIV_ROUND_UP(total_rays, HK_RT_WORKGROUP_SIZE_X);
         const uint32_t gx =
            (uint32_t)MIN2(needed_groups, HK_G18G_RT_GLOBAL_STACK_GROUPS);
         hk_trace_rays_dispatch_multi_global_stack(
            cmd, pipeline, record_addr, 0, record_addr + HK_RT_CMD_WIDTH, gx);
         return;
      }
      /* The record already holds the dimensions; only the selection is
       * execution-time work. */
      hk_trace_rays_select_and_dispatch(cmd, pipeline, record_addr, 0,
                                        record_addr + HK_RT_CMD_WIDTH);
      return;
   }

   uint64_t rt_stack_addr = 0;
   uint32_t replay_bytes = 0;
   if (!hk_rt_prepare_global_stack(cmd, pipeline, &rt_stack_addr,
                                   &replay_bytes))
      return;

   uint32_t groups[3];
   if (pipeline->global_stack_stride) {
      const uint64_t total_rays = (uint64_t)width * height * depth;
      const uint64_t needed_groups =
         DIV_ROUND_UP(total_rays, HK_RT_WORKGROUP_SIZE_X);
      groups[0] = (uint32_t)MIN2(needed_groups, HK_G18G_RT_GLOBAL_STACK_GROUPS);
      groups[1] = 1;
      groups[2] = 1;
   } else {
      hk_rt_launch_group_count(width, height, depth, groups);
   }

   const VkDispatchIndirectCommand group_count = {
      .x = groups[0],
      .y = groups[1],
      .z = groups[2],
   };
   const uint64_t group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   if (!group_count_addr)
      return;

   /* hk_cmd_dispatch_rays() takes the same grid every API dispatch takes:
    * threadgroups, which the compute path multiplies by the workgroup size. */
   cmd->rt_stack_replay_size = replay_bytes;
   hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr,
                        rt_stack_addr, group_count_addr,
                        agx_3d(groups[0], groups[1], groups[2]));
   cmd->rt_stack_replay_size = 0;
}

/*
 * The shared tail of both indirect forms.  `record_addr` is the record the
 * kernels will read; `dims_addr` is where the three launch dimensions live
 * right now; `record_dims_addr` is where they must be copied to, or zero when
 * the record already contains them.
 */
static void
hk_trace_rays_indirect(struct hk_cmd_buffer *cmd,
                       struct hk_ray_tracing_pipeline *pipeline,
                       uint64_t record_addr, uint64_t record_dims_addr,
                       uint64_t dims_addr)
{
   if (pipeline->kernel_count > 1) {
      if (pipeline->global_stack_stride) {
         hk_trace_rays_dispatch_multi_global_stack(
            cmd, pipeline, record_addr, record_dims_addr, dims_addr, 0);
         return;
      }
      hk_trace_rays_select_and_dispatch(cmd, pipeline, record_addr,
                                        record_dims_addr, dims_addr);
      return;
   }

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint64_t group_count_addr =
      hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8).gpu;
   if (!group_count_addr)
      return;

   /* A native AGX3 launch takes its grid in threads, so an indirect dispatch
    * needs a helper launch to multiply the group counts. The setup kernel has
    * them at hand and writes that block itself. */
   if (agx_chip_native_agx3(dev->dev.chip) && !pipeline->global_stack_stride) {
      const struct agx_ptr geometry =
         hk_pool_alloc(cmd, AGX3_G17P_INDIRECT_GEOMETRY_SIZE,
                       AGX3_G17P_INDIRECT_GEOMETRY_ALIGNMENT);
      if (!geometry.cpu)
         return;

      static_assert(HK_RT_WORKGROUP_SIZE_X == 32 &&
                       HK_RT_WORKGROUP_SIZE_Y == 1 &&
                       HK_RT_WORKGROUP_SIZE_Z == 1,
                    "libagx_trace_rays_indirect_setup() writes this size");

      /* As in hk_g17p_prepare_indirect_helper(): never launchable unless the
       * kernel ran. */
      memset(geometry.cpu, 0, AGX3_G17P_INDIRECT_GEOMETRY_SIZE);

      const bool had_cmds =
         cmd->current_cs.cs && cmd->current_cs.cs->stats.cmds > 0;
      const bool was_xfer = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      libagx_trace_rays_indirect_setup(cmd, agx_1d(1), AGX_BARRIER_NONE,
                                       record_dims_addr, group_count_addr,
                                       geometry.gpu, dims_addr);
      cmd->state.xfer_global_store_recording = was_xfer;

      /* The CDM fetches the block itself, which on G15 needs the wide
       * visibility flush (agx_chip_indirect_geometry_flush()). Make the tail
       * of the setup launch the flush this chip has. */
      struct hk_cs *cs = cmd->current_cs.cs;
      if (!cs || vk_command_buffer_has_error(&cmd->vk))
         return;
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      hk_cdm_cache_flush(dev, cs);
      if (!had_cmds && cs->stats.cmds == 1)
         cs->gen1_rq_setup_only = true;

      hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr, 0,
                           group_count_addr,
                           agx_grid_indirect_local(geometry.gpu));
      return;
   }

   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_trace_rays_indirect_setup(
      cmd, agx_1d(1),
      hk_trace_rays_setup_barrier(cmd, !pipeline->global_stack_stride),
      record_dims_addr, group_count_addr, 0, dims_addr);
   cmd->state.xfer_global_store_recording = was_xfer;

   if (pipeline->global_stack_stride) {
      /* When simultaneous use isolates the megakernel launch into its own
       * stream, order it after the indirect setup launch that writes
       * record_dims_addr. */
      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      uint64_t rt_stack_addr = 0;
      uint32_t replay_bytes = 0;
      if (!hk_rt_prepare_global_stack(cmd, pipeline, &rt_stack_addr,
                                      &replay_bytes))
         return;

      const VkDispatchIndirectCommand fixed_groups = {
         .x = HK_G18G_RT_GLOBAL_STACK_GROUPS,
         .y = 1,
         .z = 1,
      };
      const uint64_t fixed_group_count_addr =
         hk_pool_upload(cmd, &fixed_groups, sizeof(fixed_groups), 8);
      if (!fixed_group_count_addr)
         return;
      cmd->rt_stack_replay_size = replay_bytes;
      hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr,
                           rt_stack_addr, fixed_group_count_addr,
                           agx_3d(HK_G18G_RT_GLOBAL_STACK_GROUPS, 1, 1));
      cmd->rt_stack_replay_size = 0;
      return;
   }

   hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr, 0,
                        group_count_addr, agx_grid_indirect(group_count_addr));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   hk_device_memory_note_qcopy_gpu_bound_addr(hk_cmd_buffer_device(cmd),
                                              indirectDeviceAddress);
   hk_trace_rays_note_sbt_qcopy(cmd, pRaygenShaderBindingTable,
                                pMissShaderBindingTable,
                                pHitShaderBindingTable,
                                pCallableShaderBindingTable);

   /* The application's buffer holds only a VkTraceRaysIndirectCommandKHR, so
    * the shader binding tables are assembled here and the three dimensions are
    * copied in by the setup kernel. */
   const VkTraceRaysIndirectCommand2KHR record = hk_trace_rays_record(
      pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable, 0, 0, 0);

   const uint64_t record_addr =
      hk_pool_upload(cmd, &record, sizeof(record), 8);
   if (!record_addr)
      return;

   cmd->sync.indirect = true;
   hk_trace_rays_indirect(cmd, pipeline, record_addr,
                          record_addr + HK_RT_CMD_WIDTH, indirectDeviceAddress);
   cmd->sync.indirect = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   hk_device_memory_note_qcopy_gpu_bound_addr(hk_cmd_buffer_device(cmd),
                                              indirectDeviceAddress);

   /* The application supplied the whole record, so the kernels can read it
    * where it is; only the threadgroup counts still have to be derived. */
   cmd->sync.indirect = true;
   hk_trace_rays_indirect(cmd, pipeline, indirectDeviceAddress, 0,
                          indirectDeviceAddress + HK_RT_CMD_WIDTH);
   cmd->sync.indirect = false;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   /* Each kernel's stack is static scratch inside its compiled binary, sized
    * at pipeline creation for maxPipelineRayRecursionDepth.  A dynamic size
    * cannot shrink it and must not grow it, so this is deliberately a no-op
    * rather than a partial implementation. */
}
