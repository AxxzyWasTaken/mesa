/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_tess_batch.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/libagx/tessellator.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"

/* Bound per-launch job-array uploads below the 64 KiB pool-alloc comfort
 * ceiling (and well under HK_CMD_BO_SIZE = 128 KiB) while still collapsing
 * thousands of draws into a single batched precompiled dispatch. */
#define HK_TESS_SETUP_MAX_BATCH      1024u /* 1024 * 56 B = 57344 B */
#define HK_TESS_PREFIX_SUM_MAX_BATCH 4096u /* 4096 * 8 B  = 32768 B */
#define HK_GS_SETUP_MAX_BATCH        512u  /* 512 * 72 B  = 36864 B */

static bool
stage_batch_open(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                 unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (!stages[i])
         stages[i] = hk_cs_create(cmd, true);

      if (!stages[i]) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
   }

   return true;
}

/* No launch followed the last drop (an empty grid): the barrier, still in
 * place behind current, comes back before anything else follows. */
static void
stage_batch_restore(struct hk_device *dev, struct hk_cs **stages,
                    void **dropped, bool *dropped_mem, unsigned stage)
{
   struct hk_cs *cs = stages[stage];
   if (dropped[stage] &&
       (uint8_t *)cs->current + AGX3_CDM_BARRIER_SIZE == dropped[stage]) {
      cs->current = dropped[stage];
      if (agx_chip_is_agx3d(dev->dev.chip)) {
         cs->strong_flush_end = cs->current;
         if (dropped_mem && dropped_mem[stage])
            cs->memory_flush_end = cs->current;
      } else {
         cs->weak_barrier_end = cs->current;
      }
   }
   dropped[stage] = NULL;
   if (dropped_mem)
      dropped_mem[stage] = false;
}

static bool
stage_batch_g18_needs_flush(struct hk_cs **stages, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *cs = stages[i];
      if (!cs || !cs->stats.cmds)
         continue;
      /* Keep every G18G side stream strictly below HK_AGX3D_BATCH_LAUNCHES
       * and within its single root chunk so neither hk_dispatch_g17g_native()
       * nor hk_dispatch_precomp() appends a mid-stream terminate record or
       * emits a chunk link. */
      if (cs->stats.cmds + 1 >= HK_AGX3D_BATCH_LAUNCHES ||
          (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current) <= 0x2000)
         return true;
   }
   return false;
}

static struct hk_cs *
stage_batch_prepare(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                    void **dropped, bool *dropped_mem, unsigned stage,
                    bool allow_drop)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *cs = stages[stage];
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);

   stage_batch_restore(dev, stages, dropped, dropped_mem, stage);

   if (cmd->state.pre_gfx_reads_ro_shadow)
      cs->reads_ro_shadow = true;

   /* stage_batch_prepare() solely controls intra-stage barrier elision;
    * clear dispatch-level overlap markers so a non-overlapping launch
    * cannot have its trailing barrier rewound by the emitter. */
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = NULL;

   if (agx2) {
      /* On AGX2, overlapping launches defer their trailing 0x1ff flush via
       * cs->cdm_flush_pending. Flush before any chunk link or non-overlapping
       * launch so chunk links always follow a barrier and non-overlapping
       * shaders never overlap prior launches. */
      if (cs->cdm_flush_pending &&
          !hk_cs_space_fits(
             (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current), 0x2000,
             AGX_CDM_STREAM_LINK_LENGTH)) {
         hk_cdm_cache_flush(dev, cs);
      }
      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      if (!allow_drop && cs->cdm_flush_pending) {
         hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
         hk_cdm_cache_flush(dev, cs);
      }
      return cs;
   }

   if (g18) {
      if (allow_drop && cs->stats.cmds &&
          cs->current == cs->strong_flush_end &&
          cs->current != cs->alias_pin) {
         dropped[stage] = cs->current;
         if (dropped_mem)
            dropped_mem[stage] = (cs->current == cs->memory_flush_end);
         cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
         cs->strong_flush_end = NULL;
         cs->memory_flush_end = NULL;
      }
      return cs;
   }

   /* Before the tail goes: a chunk link must still follow a barrier. */
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   if (allow_drop && cs->stats.cmds && cs->current == cs->weak_barrier_end &&
       cs->current != cs->alias_pin) {
      dropped[stage] = cs->current;
      cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
      cs->weak_barrier_end = NULL;
   }

   return cs;
}

static void
stage_batch_flush(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                  void **dropped, bool *dropped_mem, bool *last_overlap,
                  bool *last_indirect, unsigned count, bool weak_inter_stage,
                  uint32_t strong_stage_mask)
{
   /* Created by the first batched draw, and kept open until after this. */
   struct hk_cs *cs = cmd->current_cs.pre_gfx;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);

   int last_nonempty = -1;
   for (unsigned i = 0; i < count; ++i) {
      if (stages[i] && stages[i]->stats.cmds)
         last_nonempty = (int)i;
   }

   /* Flush deferred DGC root-table patches accumulated across batched draws
    * before materializing any visibility flush and splicing stage 0, so all
    * patched root tables are visible to every SW VS/TCS/GS/setup stage. */
   if (cs && last_nonempty >= 0 && unlikely(hk_cs_has_dgc_pending(cs))) {
      const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
      cmd->state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
      hk_flush_dgc_patch_pending(cmd, cs);
      cmd->state.pre_gfx_overlap_class = saved_cls;
      cs = vk_command_buffer_has_error(&cmd->vk) ? NULL
                                                 : cmd->current_cs.pre_gfx;
   }

   /* Batched stages are merged directly onto pre_gfx without calling
    * hk_agx3_prepare_cdm_launch(). Materialize any deferred overlapping pre-gfx
    * visibility flush (e.g. conditional rendering or DGC root patching
    * preceding a batched tess/GS draw) before merging stage 0 so its consumer
    * sees the written records. */
   if (cs && last_nonempty >= 0 && agx2 && cs->cdm_flush_pending) {
      hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
      hk_cdm_cache_flush(dev, cs);
   } else if (cs && last_nonempty >= 0 && !g18 && !agx2 &&
              (cs->pending_robust_index_flush ||
               cs->pending_indirect_vdm_flush || cs->pending_dgc_prep_flush ||
               cs->pending_pre_gfx_overlap_class != HK_PRE_GFX_OVERLAP_NONE)) {
      const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
      const bool saved_robust = cmd->state.robust_index_recording;
      const bool saved_indirect = cmd->state.indirect_vdm_recording;
      const bool saved_dgc = cmd->state.dgc_prep_recording;
      cmd->state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
      cmd->state.robust_index_recording = false;
      cmd->state.indirect_vdm_recording = false;
      cmd->state.dgc_prep_recording = false;
      hk_agx3_prepare_cdm_launch(cmd, cs, false, false, false);
      cmd->state.pre_gfx_overlap_class = saved_cls;
      cmd->state.robust_index_recording = saved_robust;
      cmd->state.indirect_vdm_recording = saved_indirect;
      cmd->state.dgc_prep_recording = saved_dgc;
   }

   for (unsigned i = 0; i < count; ++i) {
      /* Stages are only opened once they are used. */
      if (!stages[i])
         continue;

      /* Every stage then ends in its last launch's trailing barrier, which the
       * flush below either strengthens in place or keeps (inline flags=5 on
       * G18G, 0x1ff on AGX2, or weak pure-SSBO ordering on coherent single-die
       * AGX3B/C). */
      stage_batch_restore(dev, stages, dropped, dropped_mem, i);
      if (last_overlap)
         last_overlap[i] = false;
      if (last_indirect)
         last_indirect[i] = false;
      struct hk_cs *stage = stages[i];
      stages[i] = NULL;

      /* An empty stream has no barrier at its end to take over. */
      if (stage->stats.cmds) {
         if (g18) {
            const size_t stage_bytes =
               (size_t)((uint8_t *)stage->current - (uint8_t *)stage->start);
            const bool need_rotate =
               !cs || cs->g18_dispatch_sealed || cs->stream_linked ||
               cs->stats.cmds + stage->stats.cmds > HK_AGX3D_BATCH_LAUNCHES ||
               !hk_cs_space_fits(
                  (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current),
                  stage_bytes, AGX_CDM_STREAM_LINK_LENGTH);
            if (need_rotate) {
               if (cs)
                  hk_cmd_buffer_end_compute_internal(cmd,
                                                     &cmd->current_cs.pre_gfx);
               cs = hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx,
                                                 true);
            }
            if (cs) {
               assert(!stage->stream_linked && !stage->g18_dispatch_sealed);
               if (!hk_cs_merge_cdm(cs, stage))
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
               assert(cs->current == cs->strong_flush_end);
               if (hk_cmd_alias_scope(cmd)) {
                  if (cs->current != cs->memory_flush_end)
                     hk_cdm_cache_flush(dev, cs);
               } else {
                  hk_cdm_note_alias_site(cmd, cs);
               }
               if (cs->stats.cmds >= HK_AGX3D_BATCH_LAUNCHES) {
                  hk_cmd_buffer_end_compute_internal(cmd,
                                                     &cmd->current_cs.pre_gfx);
                  cs = NULL;
               }
            }
         } else if (agx2) {
            if (cs) {
               /* Emit one 0x1ff cache flush for the stage before splicing into
                * pre_gfx so downstream stages (or VDM) observe every overlapped
                * launch in this stage without leaking cdm_flush_pending. */
               if (stage->cdm_flush_pending) {
                  hk_ensure_cs_has_space(cmd, stage, AGX_CDM_BARRIER_LENGTH);
                  hk_cdm_cache_flush(dev, stage);
               }
               const bool copy = !stage->stream_linked;
               if (copy)
                  hk_ensure_cs_has_space(
                     cmd, cs,
                     (uint8_t *)stage->current - (uint8_t *)stage->start);
               const bool linked = cs->stream_linked;
               cs->stream_linked &= !copy;
               if (!hk_cs_merge_cdm(cs, stage))
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
               cs->stream_linked |= linked;
            }
         } else if (cs) {
            /* Copy a one-chunk stage into the current chunk, so its root takes
             * the next batch instead of fresh roots on every flush.
             * hk_cs_merge_cdm() copies only into an unlinked stream, but the
             * copy needs no more than room in the chunk being written. */
            const bool copy = !stage->stream_linked;
            if (copy)
               hk_ensure_cs_has_space(
                  cmd, cs, (uint8_t *)stage->current - (uint8_t *)stage->start);
            const bool linked = cs->stream_linked;
            cs->stream_linked &= !copy;
            if (!hk_cs_merge_cdm(cs, stage))
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_HOST_MEMORY);
            cs->stream_linked |= linked;

            /* The next stage reads what this one wrote. No chunk link may come
             * between the copy and this, which needs no room. Stages writing
             * CDM indirect grids (strong_stage_mask) and the final stage
             * always end in a strong cache flush. */
            const bool force_strong =
               (strong_stage_mask & BITFIELD_BIT(i)) != 0;
            assert(cs->current == cs->weak_barrier_end ||
                   cs->current == cs->strong_flush_end);
            if (!weak_inter_stage || force_strong || (int)i == last_nonempty) {
               hk_cdm_cache_flush(dev, cs);
            } else if (cs->current == cs->weak_barrier_end) {
               cs->app_dispatch_end = NULL;
               cs->overlap_precomp_end = NULL;
               hk_cdm_note_alias_site(cmd, cs);
            }
         }
      }

      /* A stage the merge linked to instead is part of cs now. */
      const struct agx_ptr root = stage->chunk;
      const bool reuse =
         !stage->stream_linked && (!cs || root.cpu != cs->chunk.cpu);
      hk_cs_destroy(stage);
      if (reuse)
         stages[i] = hk_cs_create_at(cmd, true, root);
   }
}

static void
stage_batch_reset(struct hk_cs **stages, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (stages[i])
         hk_cs_destroy(stages[i]);
   }
}

bool
hk_tess_batch_open(struct hk_cmd_buffer *cmd)
{
   return stage_batch_open(cmd, cmd->tess_batch.stages, HK_TESS_STAGES);
}

struct hk_cs *
hk_tess_batch_stage(struct hk_cmd_buffer *cmd, enum hk_tess_stage stage)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_tess_batch *batch = &cmd->tess_batch;
   const bool allow_drop = !HK_PERF(dev, FULLCDMBARRIER);
   return stage_batch_prepare(cmd, batch->stages, batch->dropped,
                              batch->dropped_mem, stage, allow_drop);
}

static void
stage_batch_dispatch_shader(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                            void **dropped, bool *dropped_mem,
                            bool *last_overlap, bool *last_indirect,
                            unsigned stage, struct hk_shader *shader,
                            struct agx_grid grid, struct agx_workgroup wg,
                            bool m5)
{
   if (agx_is_shader_empty(&shader->b) || hk_grid_is_empty_direct(grid))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   const bool direct = !agx_is_indirect(grid);
   const struct hk_linked_shader *linked =
      (shader->info.stage == MESA_SHADER_VERTEX &&
       cmd->state.gfx.linked[MESA_SHADER_VERTEX])
         ? cmd->state.gfx.linked[MESA_SHADER_VERTEX]
         : shader->only_linked;
   const uint32_t scratch =
      MAX2(MAX2(shader->b.info.scratch_size,
                shader->b.info.agx3_spectpr_scratch_size),
           linked ? MAX2(linked->b.scratch_size,
                         linked->b.agx3_spectpr_scratch_size)
                  : 0);
   const bool mode_ok =
      agx2 || direct ||
      (!g18 && grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL &&
       agx_chip_elide_app_dispatch_barrier(dev->dev.chip));
   const bool can_overlap =
      mode_ok && !HK_PERF(dev, FULLCDMBARRIER) &&
      !shader->b.info.uses_ray_traversal &&
      scratch <= HK_M5_OVERLAP_MAX_SCRATCH_B;

   /* AGX3B/C forbid placing compact Mode-2 indirect launches back to back with
    * direct launches without an intervening barrier; preserve the barrier at
    * direct <-> indirect transitions inside a mixed batch. */
   const bool mode_match =
      agx2 || !last_indirect || (last_indirect[stage] == !direct);
   struct hk_cs *cs = stage_batch_prepare(
      cmd, stages, dropped, dropped_mem, stage,
      can_overlap && last_overlap[stage] && mode_match);
   const uint32_t cmds_before = cs->stats.cmds;
   if (agx2) {
      hk_reserve_scratch(cmd, cs, shader);
      struct agx_cdm_launch_word_0_packed launch;
      agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
         cfg.texture_state_register_count = shader->b.info.texture_state_count;
         cfg.sampler_state_register_count =
            agx_translate_sampler_state_count(
               shader->b.info.sampler_state_count, false);
         cfg.uniform_register_count = shader->b.info.push_count;
         cfg.preshader_register_count = shader->b.info.nr_preamble_gprs;
      }
      const uint64_t uploaded = hk_upload_usc_words(
         cmd, shader, (struct hk_linked_shader *)linked);
      if (uploaded > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      struct hk_cs *saved_pre_gfx = cmd->current_cs.pre_gfx;
      const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
      cmd->current_cs.pre_gfx = cs;
      cmd->state.pre_gfx_overlap_class =
         can_overlap ? HK_PRE_GFX_OVERLAP_VDM : HK_PRE_GFX_OVERLAP_NONE;
      hk_dispatch_with_usc_launch(dev, cs, launch, (uint32_t)uploaded, grid, wg,
                                  can_overlap);
      cmd->current_cs.pre_gfx = saved_pre_gfx;
      cmd->state.pre_gfx_overlap_class = saved_cls;
   } else if (g18) {
      hk_dispatch_g17g_native(cmd, cs, shader, grid, wg);
   } else if (m5) {
      hk_dispatch_m5_native(cmd, cs, shader, grid, wg);
   } else {
      hk_reserve_scratch(cmd, cs, shader);
      hk_dispatch_g17p_native(cmd, cs, shader, grid, wg);
   }
   /* Only update last_overlap/last_indirect when a launch actually landed, so
    * an early-return error or empty dispatch cannot overwrite a preceding
    * non-overlapping launch's state and drop its required trailing barrier. */
   if (cs->stats.cmds != cmds_before) {
      last_overlap[stage] = can_overlap;
      if (last_indirect)
         last_indirect[stage] = !direct;
   }
}

void
hk_launch_tess_batched(struct hk_cmd_buffer *cmd,
                       const struct libagx_tess_setup_indirect_args *tsi,
                       struct hk_shader *vs, struct hk_shader *tcs,
                       struct agx_grid grid_vs, struct agx_grid grid_tcs,
                       struct agx_grid grid_tess, struct hk_tess_info info,
                       uint64_t state)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_tess_batch *batch = &cmd->tess_batch;
   if (g18 && batch->draws &&
       (batch->draws >= HK_AGX3D_BATCH_LAUNCHES ||
        stage_batch_g18_needs_flush(batch->stages, HK_TESS_STAGES)))
      hk_tess_batch_flush(cmd);
   if (!hk_tess_batch_open(cmd))
      return;

   if (tsi) {
      struct libagx_tess_setup_indirect_job *job = util_dynarray_grow(
         &batch->setup_jobs, struct libagx_tess_setup_indirect_job, 1);
      if (unlikely(job == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      *job = (struct libagx_tess_setup_indirect_job){
         .p = tsi->p,
         .grids = tsi->grids,
         .vp = tsi->vp,
         .indirect = tsi->indirect,
         .in_index_buffer = tsi->in_index_buffer,
         .vertex_outputs = tsi->vertex_outputs,
         .in_index_buffer_range_el = tsi->in_index_buffer_range_el,
         .in_index_size_B = tsi->in_index_size_B,
      };
   }

   uint64_t *ps_param =
      util_dynarray_grow(&batch->prefix_sum_params, uint64_t, 1);
   if (unlikely(ps_param == NULL)) {
      if (tsi)
         batch->setup_jobs.size -=
            sizeof(struct libagx_tess_setup_indirect_job);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *ps_param = state;

   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   /* As hk_dispatch_with_local_size(), without its flush. */
   if (!agx_is_shader_empty(&vs->b)) {
      if (vs->info.writes_images || vs->b.info.uses_ray_traversal)
         batch->writes_images = true;
      stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                                  batch->dropped_mem, batch->last_overlap,
                                  batch->last_indirect, HK_TESS_STAGE_VS, vs,
                                  grid_vs, agx_workgroup(64, 1, 1), m5);
   }
   if (!agx_is_shader_empty(&tcs->b)) {
      if (tcs->info.writes_images || tcs->b.info.uses_ray_traversal)
         batch->writes_images = true;
      const struct agx_workgroup wg =
         agx_workgroup(tcs->info.tess.tcs_output_patch_size, 1, 1);
      stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                                  batch->dropped_mem, batch->last_overlap,
                                  batch->last_indirect, HK_TESS_STAGE_TCS, tcs,
                                  grid_tcs, wg, m5);
   }

   /* Precompiled kernels record into the pre-graphics stream: stand each
    * stage's side stream in for it. On G15 (agx_chip_indirect_geometry_flush),
    * hk_dispatch_precomp_g17p() upgrades the trailing barrier before each
    * indirect-local launch, so keep the barrier intact there rather than
    * dropping it. Batched draws count nothing, so prefix sums are deferred and
    * dispatched together in hk_tess_batch_flush(). */
   const bool tess_indirect = agx_is_indirect(grid_tess);
   const bool tess_can_overlap =
      !HK_PERF(dev, FULLCDMBARRIER) &&
      (agx2 || !tess_indirect ||
       (!g18 && grid_tess.mode == AGX_CDM_MODE_INDIRECT_LOCAL &&
        agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
        !agx_chip_indirect_geometry_flush(dev->dev.chip)));
   const enum agx_barrier precomp_barrier =
      (agx2 && tess_can_overlap) ? (AGX_BARRIER_OVERLAP | AGX_PREGFX)
                                 : AGX_PREGFX;

   struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
   const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
   batch->recording = true;
   if (agx2) {
      cmd->state.pre_gfx_overlap_class =
         tess_can_overlap ? HK_PRE_GFX_OVERLAP_VDM : HK_PRE_GFX_OVERLAP_NONE;
   }

   const enum hk_tess_stage tess_stages[2] = {
      HK_TESS_STAGE_COUNT,
      HK_TESS_STAGE_TESSELLATE,
   };
   const enum poly_tess_mode tess_modes[2] = {
      POLY_TESS_MODE_COUNT,
      POLY_TESS_MODE_WITH_COUNTS,
   };
   for (unsigned k = 0; k < 2; ++k) {
      const enum hk_tess_stage st = tess_stages[k];
      const bool mode_match =
         agx2 || (batch->last_indirect[st] == tess_indirect);
      struct hk_cs *st_cs = stage_batch_prepare(
         cmd, batch->stages, batch->dropped, batch->dropped_mem, st,
         tess_can_overlap && batch->last_overlap[st] && mode_match);
      const uint32_t cmds_before = st_cs->stats.cmds;
      cmd->current_cs.pre_gfx = st_cs;
      libagx_tessellate(cmd, grid_tess, precomp_barrier, info.mode,
                        tess_modes[k], state);
      if (st_cs->stats.cmds != cmds_before) {
         batch->last_overlap[st] = tess_can_overlap;
         batch->last_indirect[st] = tess_indirect;
      }
   }

   cmd->current_cs.pre_gfx = pre_gfx;
   cmd->state.pre_gfx_overlap_class = saved_cls;
   batch->recording = false;
   batch->draws++;
}

void
hk_launch_gs_batched(struct hk_cmd_buffer *cmd,
                     const struct libagx_gs_setup_indirect_args *gsi,
                     struct hk_shader *vs, struct hk_shader *xfb,
                     struct hk_shader *main,
                     struct agx_grid grid_vs, struct agx_grid grid_gs,
                     struct agx_workgroup wg)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_gs_batch *batch = &cmd->gs_batch;
   /* Pack 2-stage direct GS batches at HK_AGX3D_BATCH_LAUNCHES / 2 draws so
    * VS + GS fit together in a single 64-launch G18G CDM stream without
    * splitting across an extra submit. */
   if (g18 && batch->draws &&
       (batch->draws >= HK_AGX3D_BATCH_LAUNCHES / 2 ||
        stage_batch_g18_needs_flush(batch->stages, HK_GS_STAGES)))
      hk_tess_batch_flush(cmd);

   /* A draw continues where the one before it in the same transform feedback
    * ended, so their kernels cannot overlap. */
   if (xfb && batch->xfb_draw)
      hk_tess_batch_flush(cmd);
   if (!stage_batch_open(cmd, &batch->stages[HK_GS_STAGE_SETUP], 1) ||
       !stage_batch_open(cmd, &batch->stages[HK_GS_STAGE_VS], 1) ||
       (xfb && !stage_batch_open(cmd, &batch->stages[HK_GS_STAGE_XFB], 1)) ||
       !stage_batch_open(cmd, &batch->stages[HK_GS_STAGE_GS], 1))
      return;

   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   if (gsi) {
      struct libagx_gs_setup_indirect_job *job = util_dynarray_grow(
         &batch->setup_jobs, struct libagx_gs_setup_indirect_job, 1);
      if (unlikely(job == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      *job = (struct libagx_gs_setup_indirect_job){
         .index_buffer = gsi->index_buffer,
         .draw = gsi->draw,
         .vp = gsi->vp,
         .p = gsi->p,
         .heap = gsi->heap,
         .vs_outputs = gsi->vs_outputs,
         .index_size_B = gsi->index_size_B,
         .index_buffer_range_el = gsi->index_buffer_range_el,
         .prim = gsi->prim,
         .is_prefix_summing = gsi->is_prefix_summing,
         .max_indices = gsi->max_indices,
         .shape = gsi->shape,
      };
   }

   if (vs->info.writes_images || vs->b.info.uses_ray_traversal)
      batch->writes_images = true;

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                               batch->dropped_mem, batch->last_overlap,
                               batch->last_indirect, HK_GS_STAGE_VS, vs,
                               grid_vs, wg, m5);
   if (xfb) {
      stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                                  batch->dropped_mem, batch->last_overlap,
                                  batch->last_indirect, HK_GS_STAGE_XFB, xfb,
                                  agx_1d(1), agx_workgroup(1, 1, 1), m5);
      batch->xfb = true;
      batch->xfb_draw = true;
   }
   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                               batch->dropped_mem, batch->last_overlap,
                               batch->last_indirect, HK_GS_STAGE_GS, main,
                               grid_gs, wg, m5);

   batch->draws++;
}

void
hk_gs_batch_copy_xfb_counters(struct hk_cmd_buffer *cmd, enum hk_gs_stage stage,
                              unsigned copies, uint64_t params)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_gs_batch *batch = &cmd->gs_batch;
   assert(hk_xfb_counters_batchable(dev->dev.chip));
   if (!stage_batch_open(cmd, &batch->stages[stage], 1))
      return;

   const bool overlap = !HK_PERF(dev, FULLCDMBARRIER);
   struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
   const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
   const bool saved_recording = batch->recording;

   batch->recording = true;
   cmd->state.pre_gfx_overlap_class =
      overlap ? HK_PRE_GFX_OVERLAP_VDM : HK_PRE_GFX_OVERLAP_NONE;
   cmd->current_cs.pre_gfx =
      stage_batch_prepare(cmd, batch->stages, batch->dropped,
                          batch->dropped_mem, stage,
                          overlap && batch->last_overlap[stage]);
   libagx_copy_xfb_counters(cmd, agx_1d(copies),
                            overlap ? (AGX_BARRIER_OVERLAP | AGX_PREGFX)
                                    : (AGX_BARRIER_ALL | AGX_PREGFX),
                            params);
   batch->last_overlap[stage] = overlap;
   batch->last_indirect[stage] = false;

   cmd->current_cs.pre_gfx = pre_gfx;
   cmd->state.pre_gfx_overlap_class = saved_cls;
   batch->recording = saved_recording;

   /* Pending work, even if no draw joins it. */
   batch->xfb = true;
   batch->draws++;
}

void
hk_launch_mesh_cons_batched(
   struct hk_cmd_buffer *cmd,
   const struct libagx_mesh_conservative_prep_job *prep_job,
   const struct libagx_mesh_conservative_finish_job *finish_job,
   struct hk_shader *mesh_sw, struct hk_shader *cons_main,
   struct agx_grid grid_mesh, struct agx_workgroup wg_mesh,
   struct agx_grid grid_gs)
{
   struct hk_mesh_cons_batch *batch = &cmd->mesh_cons_batch;
   if (!stage_batch_open(cmd, batch->stages, HK_MESH_CONS_STAGES))
      return;

   struct libagx_mesh_conservative_prep_job *pj = util_dynarray_grow(
      &batch->prep_jobs, struct libagx_mesh_conservative_prep_job, 1);
   if (unlikely(pj == NULL)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct libagx_mesh_conservative_finish_job *fj = util_dynarray_grow(
      &batch->finish_jobs, struct libagx_mesh_conservative_finish_job, 1);
   if (unlikely(fj == NULL)) {
      batch->prep_jobs.size -= sizeof(*pj);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *pj = *prep_job;
   *fj = *finish_job;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped, NULL,
                               batch->last_overlap, batch->last_indirect,
                               HK_MESH_CONS_STAGE_MESH, mesh_sw, grid_mesh,
                               wg_mesh, m5);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped, NULL,
                               batch->last_overlap, batch->last_indirect,
                               HK_MESH_CONS_STAGE_GS, cons_main, grid_gs,
                               agx_workgroup(64, 1, 1), m5);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   batch->draws++;
}

void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const enum agx_barrier precomp_barrier =
      (agx2 && !HK_PERF(dev, FULLCDMBARRIER))
         ? (AGX_BARRIER_OVERLAP | AGX_PREGFX)
         : AGX_PREGFX;

   struct hk_tess_batch *tess = &cmd->tess_batch;
   if (tess->draws && !tess->recording) {
      const bool weak_inter_stage =
         agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) && !hk_cmd_alias_scope(cmd) &&
         !tess->writes_images;
      tess->draws = 0;
      tess->writes_images = false;

      const uint32_t setup_count = util_dynarray_num_elements(
         &tess->setup_jobs, struct libagx_tess_setup_indirect_job);
      const uint32_t prefix_sum_count =
         util_dynarray_num_elements(&tess->prefix_sum_params, uint64_t);
      if (setup_count || prefix_sum_count) {
         struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
         const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
         tess->recording = true;
         if (agx2) {
            cmd->state.pre_gfx_overlap_class =
               !HK_PERF(dev, FULLCDMBARRIER) ? HK_PRE_GFX_OVERLAP_VDM
                                             : HK_PRE_GFX_OVERLAP_NONE;
         }

         if (setup_count) {
            const struct libagx_tess_setup_indirect_job *all_jobs =
               tess->setup_jobs.data;
            for (uint32_t off = 0; off < setup_count;
                 off += HK_TESS_SETUP_MAX_BATCH) {
               const uint32_t chunk =
                  MIN2(setup_count - off, HK_TESS_SETUP_MAX_BATCH);
               cmd->current_cs.pre_gfx =
                  hk_tess_batch_stage(cmd, HK_TESS_STAGE_SETUP);
               if (chunk == 1) {
                  const struct libagx_tess_setup_indirect_job *j =
                     &all_jobs[off];
                  const struct libagx_tess_setup_indirect_args single = {
                     .p = j->p,
                     .grids = j->grids,
                     .vp = j->vp,
                     .indirect = j->indirect,
                     .in_index_buffer = j->in_index_buffer,
                     .in_index_buffer_range_el = j->in_index_buffer_range_el,
                     .in_index_size_B = j->in_index_size_B,
                     .vertex_outputs = j->vertex_outputs,
                     .tcs_statistic = 0,
                  };
                  libagx_tess_setup_indirect_struct(cmd, agx_1d(1),
                                                    precomp_barrier, single);
               } else {
                  const size_t bytes =
                     (size_t)chunk *
                     sizeof(struct libagx_tess_setup_indirect_job);
                  const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
                  if (!jobs.cpu) {
                     vk_command_buffer_set_error(&cmd->vk,
                                                 VK_ERROR_OUT_OF_DEVICE_MEMORY);
                     break;
                  }
                  memcpy(jobs.cpu, &all_jobs[off], bytes);
                  libagx_tess_setup_indirect_batch(
                     cmd, agx_1d(chunk), precomp_barrier, jobs.gpu, chunk);
               }
            }
            util_dynarray_clear(&tess->setup_jobs);
         }

         if (prefix_sum_count) {
            const uint64_t *all_params = tess->prefix_sum_params.data;
            for (uint32_t off = 0; off < prefix_sum_count;
                 off += HK_TESS_PREFIX_SUM_MAX_BATCH) {
               const uint32_t chunk =
                  MIN2(prefix_sum_count - off, HK_TESS_PREFIX_SUM_MAX_BATCH);
               cmd->current_cs.pre_gfx =
                  hk_tess_batch_stage(cmd, HK_TESS_STAGE_PREFIX_SUM);
               if (chunk == 1) {
                  libagx_prefix_sum_tess(cmd, agx_1d(1024), precomp_barrier,
                                         all_params[off], 0, 0, 0, false);
               } else {
                  const size_t bytes = (size_t)chunk * sizeof(uint64_t);
                  const struct agx_ptr params = hk_pool_alloc(cmd, bytes, 8);
                  if (!params.cpu) {
                     vk_command_buffer_set_error(&cmd->vk,
                                                 VK_ERROR_OUT_OF_DEVICE_MEMORY);
                     break;
                  }
                  memcpy(params.cpu, &all_params[off], bytes);
                  libagx_prefix_sum_tess_batch(cmd, agx_1d(chunk * 1024u),
                                               precomp_barrier, params.gpu,
                                               chunk);
               }
            }
            util_dynarray_clear(&tess->prefix_sum_params);
         }

         cmd->current_cs.pre_gfx = pre_gfx;
         cmd->state.pre_gfx_overlap_class = saved_cls;
         tess->recording = false;
      }

      stage_batch_flush(cmd, tess->stages, tess->dropped, tess->dropped_mem,
                        tess->last_overlap, tess->last_indirect, HK_TESS_STAGES,
                        weak_inter_stage, BITFIELD_BIT(HK_TESS_STAGE_SETUP));
   }

   struct hk_gs_batch *gs = &cmd->gs_batch;
   if (gs->draws && !gs->recording) {
      const bool weak_inter_stage =
         agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) && !hk_cmd_alias_scope(cmd) &&
         !gs->writes_images;
      gs->draws = 0;
      gs->writes_images = false;
      gs->xfb = false;
      gs->xfb_draw = false;
      const uint32_t setup_count = util_dynarray_num_elements(
         &gs->setup_jobs, struct libagx_gs_setup_indirect_job);
      if (setup_count) {
         struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
         const uint8_t saved_cls = cmd->state.pre_gfx_overlap_class;
         gs->recording = true;
         if (agx2) {
            cmd->state.pre_gfx_overlap_class =
               !HK_PERF(dev, FULLCDMBARRIER) ? HK_PRE_GFX_OVERLAP_VDM
                                             : HK_PRE_GFX_OVERLAP_NONE;
         }
         const struct libagx_gs_setup_indirect_job *all_jobs =
            gs->setup_jobs.data;
         for (uint32_t off = 0; off < setup_count;
              off += HK_GS_SETUP_MAX_BATCH) {
            const uint32_t chunk =
               MIN2(setup_count - off, HK_GS_SETUP_MAX_BATCH);
            cmd->current_cs.pre_gfx = stage_batch_prepare(
               cmd, gs->stages, gs->dropped, gs->dropped_mem,
               HK_GS_STAGE_SETUP, !HK_PERF(dev, FULLCDMBARRIER));
            if (chunk == 1) {
               const struct libagx_gs_setup_indirect_job *j = &all_jobs[off];
               const struct libagx_gs_setup_indirect_args single = {
                  .index_buffer = j->index_buffer,
                  .draw = j->draw,
                  .vp = j->vp,
                  .p = j->p,
                  .heap = j->heap,
                  .vs_outputs = j->vs_outputs,
                  .index_size_B = j->index_size_B,
                  .index_buffer_range_el = j->index_buffer_range_el,
                  .prim = j->prim,
                  .is_prefix_summing = j->is_prefix_summing,
                  .max_indices = j->max_indices,
                  .shape = j->shape,
               };
               libagx_gs_setup_indirect_struct(cmd, agx_1d(1), precomp_barrier,
                                               single);
            } else {
               const size_t bytes =
                  (size_t)chunk * sizeof(struct libagx_gs_setup_indirect_job);
               const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
               if (!jobs.cpu) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_DEVICE_MEMORY);
                  break;
               }
               memcpy(jobs.cpu, &all_jobs[off], bytes);
               libagx_gs_setup_indirect_batch(cmd, agx_1d(chunk),
                                              precomp_barrier, jobs.gpu, chunk);
            }
         }
         cmd->current_cs.pre_gfx = pre_gfx;
         cmd->state.pre_gfx_overlap_class = saved_cls;
         gs->recording = false;
         util_dynarray_clear(&gs->setup_jobs);
      }
      stage_batch_flush(cmd, gs->stages, gs->dropped, gs->dropped_mem,
                        gs->last_overlap, gs->last_indirect, HK_GS_STAGES,
                        weak_inter_stage, BITFIELD_BIT(HK_GS_STAGE_SETUP));
   }

   struct hk_mesh_cons_batch *mc = &cmd->mesh_cons_batch;
   if (mc->draws && !mc->recording) {
      mc->draws = 0;
      struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
      mc->recording = true;

      const uint32_t prep_count = util_dynarray_num_elements(
         &mc->prep_jobs, struct libagx_mesh_conservative_prep_job);
      if (prep_count) {
         cmd->current_cs.pre_gfx = mc->stages[HK_MESH_CONS_STAGE_PREP];
         if (prep_count == 1) {
            const struct libagx_mesh_conservative_prep_job *j =
               mc->prep_jobs.data;
            libagx_mesh_conservative_prep(cmd, agx_1d(1), AGX_PREGFX,
                                          j->params, j->vp, j->out_dispatch,
                                          j->heap, j->info);
         } else {
            const size_t bytes =
               (size_t)prep_count *
               sizeof(struct libagx_mesh_conservative_prep_job);
            const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
            if (!jobs.cpu) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            } else {
               memcpy(jobs.cpu, mc->prep_jobs.data, bytes);
               libagx_mesh_conservative_prep_batch(cmd, agx_1d(prep_count),
                                                   AGX_PREGFX, jobs.gpu,
                                                   prep_count);
            }
         }
         util_dynarray_clear(&mc->prep_jobs);
      }

      const uint32_t finish_count = util_dynarray_num_elements(
         &mc->finish_jobs, struct libagx_mesh_conservative_finish_job);
      if (finish_count) {
         cmd->current_cs.pre_gfx = mc->stages[HK_MESH_CONS_STAGE_FINISH];
         if (finish_count == 1) {
            const struct libagx_mesh_conservative_finish_job *j =
               mc->finish_jobs.data;
            libagx_mesh_conservative_finish(cmd, agx_1d(1), AGX_PREGFX,
                                            j->draw_cmd, j->vp, j->p, j->heap,
                                            j->max_indices, j->shape_u32,
                                            j->prim_u32);
         } else {
            const size_t bytes =
               (size_t)finish_count *
               sizeof(struct libagx_mesh_conservative_finish_job);
            const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
            if (!jobs.cpu) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            } else {
               memcpy(jobs.cpu, mc->finish_jobs.data, bytes);
               libagx_mesh_conservative_finish_batch(cmd, agx_1d(finish_count),
                                                     AGX_PREGFX, jobs.gpu,
                                                     finish_count);
            }
         }
         util_dynarray_clear(&mc->finish_jobs);
      }

      cmd->current_cs.pre_gfx = pre_gfx;
      mc->recording = false;
      stage_batch_flush(cmd, mc->stages, mc->dropped, NULL, mc->last_overlap,
                        mc->last_indirect, HK_MESH_CONS_STAGES, false,
                        BITFIELD_BIT(HK_MESH_CONS_STAGE_PREP) |
                           BITFIELD_BIT(HK_MESH_CONS_STAGE_FINISH));
   }
}

void
hk_tess_batch_reset(struct hk_cmd_buffer *cmd)
{
   util_dynarray_fini(&cmd->tess_batch.setup_jobs);
   util_dynarray_fini(&cmd->tess_batch.prefix_sum_params);
   stage_batch_reset(cmd->tess_batch.stages, HK_TESS_STAGES);
   cmd->tess_batch = (struct hk_tess_batch){0};

   util_dynarray_fini(&cmd->gs_batch.setup_jobs);
   stage_batch_reset(cmd->gs_batch.stages, HK_GS_STAGES);
   cmd->gs_batch = (struct hk_gs_batch){0};

   util_dynarray_fini(&cmd->mesh_cons_batch.prep_jobs);
   util_dynarray_fini(&cmd->mesh_cons_batch.finish_jobs);
   stage_batch_reset(cmd->mesh_cons_batch.stages, HK_MESH_CONS_STAGES);
   cmd->mesh_cons_batch = (struct hk_mesh_cons_batch){0};
}
