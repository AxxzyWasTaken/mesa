/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include "aurora/lib/agx_chip.h"
#include "libagx_dgc.h"
#include "util/u_dynarray.h"

struct hk_cmd_buffer;
struct hk_cs;
struct hk_shader;
struct hk_tess_info;
struct libagx_gs_setup_indirect_args;
struct libagx_tess_setup_indirect_args;

/*
 * Batch the pre-graphics software tessellation compute stages
 * (hk_launch_tess()) across independent draws in a render pass: optional
 * batched indirect setup, SW VS, SW TCS, tessellator count, batched prefix
 * sum, and tessellator output. Each stage records into its own side stream,
 * and hk_tess_batch_flush() splices the stages into the pre-graphics stream
 * with one barrier per stage (strong after SETUP so indirect grids are visible
 * to CDM, weak pure-SSBO barriers between internal stages on coherent
 * single-die AGX3B/C, strong after the final stage for VDM/TA).
 *
 * Consecutive overlap-eligible launches of the same launch kind within a side
 * stream omit the separating barrier so independent draws overlap (tessellator
 * heap allocations are atomic, and the stage-end barrier waits for all
 * launches before the next stage starts). Any other pre-graphics work
 * (hk_cmd_buffer_get_cs_general()) or render end flushes the batch first.
 */
enum hk_tess_stage {
   HK_TESS_STAGE_SETUP,
   HK_TESS_STAGE_VS,
   HK_TESS_STAGE_TCS,
   HK_TESS_STAGE_COUNT,
   HK_TESS_STAGE_PREFIX_SUM,
   HK_TESS_STAGE_TESSELLATE,
   HK_TESS_STAGES,
};

struct hk_tess_batch {
   struct hk_cs *stages[HK_TESS_STAGES];

   /* Draws recorded into the side streams since the last flush. */
   unsigned draws;

   /* Where the trailing barrier hk_tess_batch_stage() last dropped from each
    * stage ended, so it can come back if no launch takes its place. */
   void *dropped[HK_TESS_STAGES];
   bool dropped_mem[HK_TESS_STAGES];
   bool last_overlap[HK_TESS_STAGES];
   bool last_indirect[HK_TESS_STAGES];

   /* Indirect setup jobs (libagx_tess_setup_indirect_job) and poly_tess_params
    * GPU addresses (uint64_t) flushed as batched precompiled launches in
    * HK_TESS_STAGE_SETUP and HK_TESS_STAGE_PREFIX_SUM. */
   struct util_dynarray setup_jobs;
   struct util_dynarray prefix_sum_params;

   /* The pre-graphics stream is being fetched for a batched draw, which must
    * not flush the batch. */
   bool recording;

   /* Any batched VS/TCS shader writes storage images or uses ray traversal,
    * requiring strong inter-stage CDM cache flushes. */
   bool writes_images;
};

/*
 * Tessellation draws without primitive restart, geometry shaders (which
 * consume tessellation immediately), or non-atomic
 * pipeline/clipper/primitives-generated counters may join the batch.
 * Admitted: AGX2 (M1/M2), native AGX3B (G15/G16/G17P), and AGX3C (M5) for both
 * direct and indirect draws; AGX3D (G18G) for direct draws (indirect G18G
 * launches emit helper+exec stream pairs directly onto pre_gfx and stay
 * unbatched).
 */
static inline bool
hk_tess_batchable(enum agx_chip chip, struct agx_draw draw, bool geometry,
                  bool counters)
{
   return (agx_chip_agx3bc_path(chip) || agx_chip_is_agx2(chip) ||
           (agx_chip_is_agx3d(chip) && !agx_is_indirect(draw.b))) &&
          !draw.restart && !geometry && !counters;
}

/* Create the side streams that are missing. False, with the command buffer
 * error set, if they cannot be allocated. */
bool hk_tess_batch_open(struct hk_cmd_buffer *cmd);

/* The side stream of a stage, ready for the next draw's launch: the weak
 * ordering barrier of the launch before it is dropped. */
struct hk_cs *hk_tess_batch_stage(struct hk_cmd_buffer *cmd,
                                  enum hk_tess_stage stage);

/* Record a draw's tessellation stages into the side streams (from
 * hk_launch_tess()). The flushes between the stages come when the batch is
 * spliced into the pre-graphics stream. */
void hk_launch_tess_batched(struct hk_cmd_buffer *cmd,
                            const struct libagx_tess_setup_indirect_args *tsi,
                            struct hk_shader *vs, struct hk_shader *tcs,
                            struct agx_grid grid_vs, struct agx_grid grid_tcs,
                            struct agx_grid grid_tess,
                            struct hk_tess_info info, uint64_t state);

/* Splice the batched stages into the pre-graphics stream. The side streams
 * it copies keep their roots for the next batch. */
void hk_tess_batch_flush(struct hk_cmd_buffer *cmd);

/* Drop the side streams of a command buffer being reset or freed. */
void hk_tess_batch_reset(struct hk_cmd_buffer *cmd);

/*
 * Batch the three pre-graphics software geometry stages (optional
 * libagx_gs_setup_indirect, SW VS, SW GS) across independent draws in a render
 * pass so consecutive GS draws emit all setups -> 1 flush -> all SW VS ->
 * 1 barrier -> all SW GS -> 1 flush instead of flushing after every stage of
 * every draw.
 *
 * Transform feedback adds a kernel between the VS and the GS, which places the
 * draw's output at the counter and advances it. The counters are loaded along
 * with the VS stage and saved along with the GS stage, which only reads what
 * that kernel latched.
 *
 * Consecutive overlap-eligible launches of the same launch kind within a stage
 * omit the separating barrier so they overlap across cores.
 */
enum hk_gs_stage {
   HK_GS_STAGE_SETUP,
   HK_GS_STAGE_VS,
   HK_GS_STAGE_XFB,
   HK_GS_STAGE_GS,
   HK_GS_STAGES,
};

struct hk_gs_batch {
   struct hk_cs *stages[HK_GS_STAGES];
   unsigned draws;
   void *dropped[HK_GS_STAGES];
   bool dropped_mem[HK_GS_STAGES];
   bool last_overlap[HK_GS_STAGES];
   bool last_indirect[HK_GS_STAGES];
   struct util_dynarray setup_jobs;
   bool recording;
   bool writes_images;

   /* The batch has transform feedback draws or counter copies. */
   bool xfb;

   /* The last batched transform feedback draw may belong to the same transform
    * feedback as the next one, which then needs its results. */
   bool xfb_draw;
};

/* Whether counter copies join the batch. AGX3 streams leave out barriers in
 * another way (stage_batch_prepare()), which this has not been tested with. */
static inline bool
hk_xfb_counters_batchable(enum agx_chip chip)
{
   return agx_chip_is_agx2(chip);
}

/*
 * Geometry-shader draws without pipeline/primitives counters or ray traversal
 * may join the batch. Transform feedback joins only if its counter copies do,
 * and only without a count pass. Admitted: AGX2 (M1/M2),
 * native AGX3B (G15/G16/G17P), and AGX3C (M5) for direct and indirect draws,
 * and direct GS draws on AGX3D (G18G; indirect G18G launches emit helper+exec
 * stream pairs directly onto pre_gfx and stay unbatched).
 */
static inline bool
hk_gs_batchable(enum agx_chip chip, bool indirect, bool xfb, bool counters,
                bool ray_traversal)
{
   return (agx_chip_agx3bc_path(chip) || agx_chip_is_agx2(chip) ||
           (agx_chip_is_agx3d(chip) && !indirect)) &&
          (!xfb || hk_xfb_counters_batchable(chip)) && !counters &&
          !ray_traversal;
}

void hk_launch_gs_batched(struct hk_cmd_buffer *cmd,
                          const struct libagx_gs_setup_indirect_args *gsi,
                          struct hk_shader *vs, struct hk_shader *xfb,
                          struct hk_shader *main,
                          struct agx_grid grid_vs, struct agx_grid grid_gs,
                          struct agx_workgroup wg);

/* Record a counter load (stage VS) or save (stage GS) into the batch. */
void hk_gs_batch_copy_xfb_counters(struct hk_cmd_buffer *cmd,
                                   enum hk_gs_stage stage, unsigned copies,
                                   uint64_t params);

/*
 * Batch the four pre-graphics software conservative-mesh stages
 * (libagx_mesh_conservative_prep, SW mesh compute, libagx_mesh_conservative_finish,
 * conservative-rasterizer expansion GS) across independent draws in a render
 * pass so consecutive draws emit one batched prep -> 1 flush -> all SW mesh ->
 * 1 flush -> one batched finish -> 1 flush -> all expansion GS -> 1 flush
 * instead of two serial 1-thread setup launches and strong flushes per draw.
 */
enum hk_mesh_cons_stage {
   HK_MESH_CONS_STAGE_PREP,
   HK_MESH_CONS_STAGE_MESH,
   HK_MESH_CONS_STAGE_FINISH,
   HK_MESH_CONS_STAGE_GS,
   HK_MESH_CONS_STAGES,
};

struct hk_mesh_cons_batch {
   struct hk_cs *stages[HK_MESH_CONS_STAGES];
   unsigned draws;
   void *dropped[HK_MESH_CONS_STAGES];
   bool last_overlap[HK_MESH_CONS_STAGES];
   bool last_indirect[HK_MESH_CONS_STAGES];
   struct util_dynarray prep_jobs;
   struct util_dynarray finish_jobs;
   bool recording;
};

/*
 * Software conservative-mesh draws without a task stage or ray traversal may
 * join the batch. Admitted: native AGX3 (G15/G16/G17P) and M5 HAL300 (AGX3C),
 * matching hk_gs_batchable(). Closed: AGX3D (separate dispatch path, untested).
 */
static inline bool
hk_mesh_cons_batchable(enum agx_chip chip, bool has_task, bool ray_traversal)
{
   return agx_chip_agx3bc_path(chip) && !has_task && !ray_traversal;
}

void hk_launch_mesh_cons_batched(
   struct hk_cmd_buffer *cmd,
   const struct libagx_mesh_conservative_prep_job *prep_job,
   const struct libagx_mesh_conservative_finish_job *finish_job,
   struct hk_shader *mesh_sw, struct hk_shader *cons_main,
   struct agx_grid grid_mesh, struct agx_workgroup wg_mesh,
   struct agx_grid grid_gs);
